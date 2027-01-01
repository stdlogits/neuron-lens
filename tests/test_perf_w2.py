"""Unit and strict numerical parity tests for Perf-W2 optimizations and fixes."""
from __future__ import annotations

import importlib.util
import itertools
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from neuron_lens.data import ngrams, stats


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, Path(rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# P0.2: ops scripts (ram_plan, fit_queue.sh custom config, multi_gpu_queue.sh)
# ---------------------------------------------------------------------------


def _run_catalog_ram_plan(L, d, mlp_w, sparse, has_dn, layer_mb, non_layer_mb, vram_gb, host_ram_gb,
                          firings_non_layer_mb=None, par_mult=1, t_bytes=2):
    script = Path("scripts/ops/catalog_queue.sh").read_text()
    # Extract the ram_plan() function definition cleanly and run it.
    start = script.index("ram_plan() {")
    end = script.index("\ncompute_offload() {", start)
    fn_src = script[start:end]
    extra = ""
    if firings_non_layer_mb is not None or par_mult != 1 or t_bytes != 2:
        fnl = non_layer_mb if firings_non_layer_mb is None else firings_non_layer_mb
        extra = f" {fnl} {par_mult} {t_bytes}"
    cmd = f"{fn_src}\nram_plan {L} {d} {mlp_w} {sparse} {has_dn} {layer_mb} {non_layer_mb} {vram_gb} {host_ram_gb}{extra}\n"
    res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True)
    return tuple(int(x) for x in res.stdout.strip().split())


def test_p02_ram_plan_does_not_split_small_to_9b_on_128gb_h100():
    # On 8xH100 (80 GB VRAM, 128 GB/GPU host RAM), 70M..4B models should not split fit_lenses or firings_fused;
    # 8B/9B keep split_fit=0 and fgroups=L while unit-count ram_plan safely caps fused_lpg <= L.
    for L, d, mlp_w, sp, dn, lmb, nlmb in [
        (6, 512, 2048, 0, 0, 100, 40),       # pythia-70m
        (12, 512, 1536, 0, 1, 100, 50),      # sprout-1.1-nano
        (28, 1024, 3072, 0, 0, 900, 300),    # qwen3-0.6b
        (36, 2560, 9728, 0, 0, 7200, 800),   # qwen3-4b
        (36, 4096, 12288, 0, 0, 14000, 2400),  # qwen3-8b
        (32, 4096, 12288, 0, 1, 15000, 3000),  # qwen3.5-9b
    ]:
        split_fit, fg_lpg, fused_lpg = _run_catalog_ram_plan(L, d, mlp_w, sp, dn, lmb, nlmb, 80, 128)
        assert split_fit == 0, f"unexpected split_fit for L={L} d={d}"
        assert fg_lpg == L, f"unexpected fgroups split for L={L} d={d}"
        if d <= 2560:
            assert fused_lpg == L, f"unexpected fused_groups split for L={L} d={d}"
        else:
            assert 8 <= fused_lpg <= L, f"unexpected fused_groups split for L={L} d={d}: {fused_lpg}"


def test_p02_ram_plan_32b_and_35b_moe_stay_within_ram():
    # Qwen3-32B on 128 GB/GPU: splits fit_lenses, fgroups=8, fused=8
    sf, fg, fu = _run_catalog_ram_plan(64, 5120, 25600, 0, 0, 60000, 3000, 80, 128)
    assert sf == 1 and fg == 8 and fu == 8

    # Qwen3.5-35B-A3B on 128 GB/GPU: with 56k*mlp_w overhead and unit-count fused_per_layer_gb, fg=4 and fu=20
    sf_128, fg_128, fu_128 = _run_catalog_ram_plan(40, 2048, 131584, 1, 1, 66500, 2000, 80, 128)
    assert sf_128 == 0 and fg_128 == 4 and fu_128 == 20

    # Qwen3.5-35B-A3B on tight 64 GB/GPU: scales all the way down to 1 layer/group (no mandatory floor of 2)
    _, fg_64, _ = _run_catalog_ram_plan(40, 2048, 131584, 1, 1, 66500, 2000, 80, 64)
    assert fg_64 == 1

    # Qwen3-32B on tight 64 GB/GPU with large fp32 firings_non_layer_mb allows fgroups < 4 and fused < 8 (max(1, ...))
    sf_32_64, fg_32_64, fu_32_64 = _run_catalog_ram_plan(64, 5120, 25600, 0, 0, 60000, 3000, 80, 64, firings_non_layer_mb=12000)
    assert sf_32_64 == 1 and 1 <= fg_32_64 <= 3 and 1 <= fu_32_64 <= 7

    # Higher fp32 firings_non_layer_mb increases f_offload_gb vs bf16 non_layer_mb
    _, fg_bf16, _ = _run_catalog_ram_plan(64, 5120, 25600, 0, 0, 60000, 3000, 80, 64, firings_non_layer_mb=3000)
    assert fg_32_64 < fg_bf16

    # Qwen3-8B on tight 64 GB/GPU: flips split_fit=1 and splits fused_groups
    sf_8b_64, fg_8b_64, fu_8b_64 = _run_catalog_ram_plan(36, 4096, 12288, 0, 0, 14000, 2400, 80, 64)
    assert sf_8b_64 == 1 and fg_8b_64 < 36 and fu_8b_64 < 36

    # Parallel fp32-tangent (par_mult=2, t_bytes=4) vs non-parallel bf16 (par_mult=1, t_bytes=2) on 100 GB VRAM, 85 GB/GPU host RAM:
    # non-parallel keeps R+S on GPU within the 55% host RAM cap (split_fit=0), while parallel pushes all accs to CPU (split_fit=1)!
    sf_bf, _, _ = _run_catalog_ram_plan(32, 4096, 16384, 0, 0, 12500, 800, 100, 85, par_mult=1, t_bytes=2)
    sf_py, _, _ = _run_catalog_ram_plan(32, 4096, 16384, 0, 0, 12500, 800, 100, 85, par_mult=2, t_bytes=4)
    assert sf_bf == 0 and sf_py == 1


def test_p02_fit_queue_uses_registry_text_config_and_bash_syntax():
    fit_sh = Path("scripts/ops/fit_queue.sh").read_text()
    assert "registry.text_config" in fit_sh
    assert "HOST_RAM_PER_GPU_GB\" -lt 220" not in fit_sh
    cat_sh = Path("scripts/ops/catalog_queue.sh").read_text()
    assert "HOST_RAM_PER_GPU_GB\" -lt 220" not in cat_sh
    assert "--cond-batch 64 --ctx-batch 128" in cat_sh
    mg_sh = Path("scripts/ops/multi_gpu_queue.sh").read_text()
    assert "OMP_NUM_THREADS < 16" in mg_sh
    for path in ("scripts/ops/fit_queue.sh", "scripts/ops/catalog_queue.sh", "scripts/ops/multi_gpu_queue.sh"):
        subprocess.run(["bash", "-n", path], check=True)


# ---------------------------------------------------------------------------
# P1.1: ngrams.mine_multi, activations.py count int32, h_count, merge_every, bGDN dedup
# ---------------------------------------------------------------------------


def _make_fake_saved(flat: torch.Tensor, start: torch.Tensor, seed: int, nl: int = 2, f: int = 12, k: int = 8) -> dict:
    rng = np.random.default_rng(seed)
    n_docs = len(start) - 1
    doc = np.zeros((nl, 2, k, f), dtype=np.int32)
    pos = np.zeros((nl, 2, k, f), dtype=np.int16)
    val = np.zeros((nl, 2, k, f), dtype=np.float32)
    for li in range(nl):
        for p in range(2):
            for u in range(f):
                # Inject recurring triggers so candidates survive MIN_COUNT=2
                d_choices = rng.integers(0, n_docs, size=k)
                for j in range(k):
                    d = int(d_choices[j])
                    dlen = int(start[d + 1] - start[d])
                    doc[li, p, j, u] = d
                    pos[li, p, j, u] = rng.integers(3, max(4, dlen))
                    val[li, p, j, u] = float(rng.uniform(0.5, 5.0))
    return {
        "tokens": flat,
        "doc_start": start,
        "state": {
            "top": {
                "val": torch.from_numpy(val),
                "doc": torch.from_numpy(doc),
                "pos": torch.from_numpy(pos),
            }
        },
    }


def test_p11_ngrams_mine_multi_exact_parity_single_scan():
    rng = np.random.default_rng(42)
    vocab = 32
    lens = rng.integers(12, 30, size=40)
    flat = torch.from_numpy(rng.integers(0, vocab, size=int(lens.sum()), dtype=np.int32))
    start = torch.cat([torch.zeros(1, dtype=torch.int64), torch.from_numpy(lens.cumsum())])

    sites = {
        "mlp": _make_fake_saved(flat, start, seed=1, nl=2, f=10, k=12),
        "ov": _make_fake_saved(flat, start, seed=2, nl=2, f=8, k=12),
        "k": _make_fake_saved(flat, start, seed=3, nl=2, f=6, k=12),
        "q": _make_fake_saved(flat, start, seed=4, nl=2, f=6, k=12),
    }
    specs = {
        s: (sv, [0, 1], [(sv["state"]["top"]["val"].shape[-1], np.arange(sv["state"]["top"]["val"].shape[-1]))] * 2)
        for s, sv in sites.items()
    }

    # Reference: 4 separate mine_pass calls
    refs = {s: ngrams.mine_pass(*spec, vocab) for s, spec in specs.items()}

    # Optimized: 1 mine_multi call should invoke corpus_counts exactly ONCE
    calls = 0
    orig_cc = ngrams.corpus_counts

    def counting_cc(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_cc(*args, **kwargs)

    with patch.object(ngrams, "corpus_counts", side_effect=counting_cc):
        got = ngrams.mine_multi(specs, vocab)
    assert calls == 1

    dec = lambda i: f"t{i}"  # noqa: E731
    dec_seq = lambda seq: " ".join(f"t{i}" for i in seq)  # noqa: E731
    for s in sites:
        assert got[s]["total"] == refs[s]["total"]
        assert got[s]["v_stride"] == refs[s]["v_stride"]
        for li in (0, 1):
            t_ref, m_ref, l_ref = ngrams.format_layer(
                refs[s]["per_layer"][li], refs[s]["corp"], refs[s]["total"], refs[s]["v_stride"], dec, dec_seq
            )
            t_got, m_got, l_got = ngrams.format_layer(
                got[s]["per_layer"][li], got[s]["corp"], got[s]["total"], got[s]["v_stride"], dec, dec_seq
            )
            assert t_got == t_ref
            np.testing.assert_array_equal(m_got, m_ref)
            np.testing.assert_array_equal(l_got, l_ref)


def test_p11_activations_count_int32_h_count_and_merge_every():
    act_mod = _load_script("activations_mod", "scripts/pipeline/activations.py")

    # 1. _pending_budget on simulated 80 GB H100 gives 8 GiB total (merge_every = 4..8 instead of 1)
    #    and tight VRAM has NO mandatory 1 GiB floor, cleanly falling back to merge_every = 1.
    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.mem_get_info", return_value=(64 * 2**30, 80 * 2**30)):
        b_cuda = act_mod._pending_budget("cuda:0", 1)
        assert b_cuda == 8 * 2**30
        b_cuda_4 = act_mod._pending_budget("cuda:0", 4)
        assert b_cuda_4 == 2 * 2**30
    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.mem_get_info", return_value=(200 * 2**20, 80 * 2**30)):
        b_tight = act_mod._pending_budget("cuda:0", 1)
        assert b_tight == int(0.15 * 200 * 2**20)  # 30 MiB (no 1 GiB floor!)
        dummy_col = SimpleNamespace(dev="cuda:0", E=0, bytes_per_batch=100 * 2**20, pending_budget=0, merge_every=8)
        assert act_mod.Collector.set_pending_budget(dummy_col, b_tight) == 1
        assert dummy_col.merge_every == 1
        assert act_mod.Collector.set_pending_budget(dummy_col, 8 * 2**30) == act_mod.MERGE_EVERY
    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.mem_get_info", return_value=(0, 80 * 2**30)):
        assert act_mod._pending_budget("cuda:0", 1) == 0
    assert act_mod._pending_budget("cpu", 1) == 2**30

    # 2. Vectorized h_count matches reference Collector.count bit-for-bit (both H == self.H and H < self.H)
    torch.manual_seed(7)
    edges = act_mod.EDGES
    NB = act_mod.NB
    for H, max_H in ((4, 4), (4, 8)):
        nv = torch.cat([torch.zeros(10, H), torch.randn(5000, H).abs() * 20.0, torch.full((5, H), 5000.0)], dim=0)
        # Reference using Collector.count
        ref_cnt = torch.zeros(NB, max_H, dtype=torch.int32)
        dummy = SimpleNamespace(edges=edges, bins=act_mod.bf16_bins())
        act_mod.Collector.count(dummy, ref_cnt, torch.nn.functional.pad(nv, (0, max_H - H)))
        # Vectorized path
        got_cnt = torch.zeros(NB, max_H, dtype=torch.int32)
        b = torch.bucketize(nv, edges, out_int32=True)
        idx = (b * max_H + torch.arange(H, dtype=torch.int32)).reshape(-1)
        got_cnt.view(-1).add_(torch.bincount(idx, minlength=NB * max_H).to(got_cnt.dtype))
        if H < max_H:
            got_cnt[0, H:] += len(nv)
        assert torch.equal(got_cnt, ref_cnt)

    # 3. total["count"] is int32 while seg["count"] flushes cleanly into it
    spec = act_mod.buffers(L=2, nl=2, f=8, E=0, I=0, H=2, kvh=2, hd=4, V=16, dn=0, C=0)
    total = {
        k: torch.zeros((2 if per else 1,) + shape if per else shape,
                       dtype=(torch.int32 if k == "count" else torch.int64) if integer else torch.float64)
        for k, (shape, integer, per) in spec.items()
    }
    assert total["count"].dtype == torch.int32
    assert total["n"].dtype == torch.int64


def test_p11_bgdn_dedup_matches_bgdn_side_acts():
    """Stashed normalized qn/kn from delta_pattern match kq_neurons.bgdn_side_acts identically."""
    from relp.layers import delta_pattern
    from neuron_lens.units import kq as kq_neurons
    from sprout.hf import SproutConfig, SproutModel

    torch.manual_seed(11)
    cfg = SproutConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_conv_kernel_dim=4,
        qk_silu=True, qk_bilinear=True, gdn_qk_bilinear=True,
    )
    model = SproutModel(cfg).eval()
    la = model.layers[0].linear_attn
    x = torch.randn(2, 10, 32)
    with torch.inference_mode():
        p = delta_pattern(la, x, need_gate=True)
        rq = torch.rsqrt(p.q0.pow(2).sum(-1) + 1e-6)
        rk = torch.rsqrt(p.k0.pow(2).sum(-1) + 1e-6)
        q_stashed = (p.q0 * rq[..., None]).reshape(2, 10, -1)
        k_stashed = (p.k0 * rk[..., None]).reshape(2, 10, -1)
        q_ref = kq_neurons.bgdn_side_acts(la, x, "q")
        k_ref = kq_neurons.bgdn_side_acts(la, x, "k")
    assert torch.allclose(q_stashed, q_ref, atol=1e-6)
    assert torch.allclose(k_stashed, k_ref, atol=1e-6)

    # Also verify kq_hook consumes shared_dn in mode="main" with zero bgdn_side_acts calls,
    # and falls back to bgdn_side_acts in mode="first".
    act_mod = _load_script("activations_mod", "scripts/pipeline/activations.py")
    shared_dn = {(0, "q"): q_stashed.clone()}
    got_neurons = []
    fake_col = SimpleNamespace(
        f=32,
        site="q",
        mode="main",
        geo=[SimpleNamespace(deltanet=True)],
        shared_dn=shared_dn,
        neuron=lambda l, a: got_neurons.append((l, a.clone())),
    )
    with patch.object(act_mod.kq_neurons, "width", return_value=32), \
         patch.object(act_mod.kq_neurons, "bgdn_side_acts", side_effect=AssertionError("should not recompute in main")):
        hook = act_mod.Collector.kq_hook(fake_col, 0, model.layers[0])
        try:
            with torch.inference_mode():
                model.layers[0].linear_attn(x)
        finally:
            hook.remove()
    assert len(got_neurons) == 1 and got_neurons[0][0] == 0
    assert torch.allclose(got_neurons[0][1], q_stashed, atol=1e-6)
    assert (0, "q") not in shared_dn

    # In mode="first", shared_dn is ignored and bgdn_side_acts is called
    fake_col.mode = "first"
    called = []
    orig_bgdn = act_mod.kq_neurons.bgdn_side_acts
    with patch.object(act_mod.kq_neurons, "width", return_value=32), \
         patch.object(act_mod.kq_neurons, "bgdn_side_acts", side_effect=lambda m, x_, s: (called.append(s), orig_bgdn(m, x_, s))[1]):
        hook = act_mod.Collector.kq_hook(fake_col, 0, model.layers[0])
        try:
            with torch.inference_mode():
                model.layers[0].linear_attn(x)
        finally:
            hook.remove()
    assert called == ["q"] and len(got_neurons) == 2
    assert torch.allclose(got_neurons[1][1], q_ref, atol=1e-6)

    # Perf P0.1: publish_dn is a set[(layer, side)] strictly populated from pending k/q on DeltaNet layers.
    # 1) Qwen3.5-style model where k/q only hook full-attention layer 1 (not DeltaNet layer 0) -> set() (0 leaked tensors!)
    geo_q35 = [SimpleNamespace(deltanet=True), SimpleNamespace(deltanet=False)]
    specs_q35 = {"mlp": ([0, 1], None, True), "k": ([1], None, False), "q": ([1], None, False)}
    pub_q35 = act_mod._publish_dn_set(["mlp", "k", "q"], specs_q35, geo_q35)
    assert pub_q35 == set()

    # 2) Single-side bGDN run (only "q" pending on DeltaNet layer 0) -> {(0, "q")} only, never (0, "k")!
    specs_bgdn = {"mlp": ([0, 1], None, True), "q": ([0, 1], None, False)}
    pub_single = act_mod._publish_dn_set(["mlp", "q"], specs_bgdn, geo_q35)
    assert pub_single == {(0, "q")}

    # Verify Collector.delta stashes ONLY keys in self.publish_dn
    def _run_delta_with_publish(pub_set):
        stashed = {}
        fake_delta_col = SimpleNamespace(
            mode="main",
            geo=[SimpleNamespace(q_heads=2, kv_heads=2, kd=16, head_dim=16)],
            ctx={"qv": torch.ones(2, 10), "kv": torch.ones(2, 10), "inv_rho": torch.ones(2, 10)},
            seg={
                "q": torch.zeros(1, 2, 16),
                "q_r": torch.zeros(1, 2),
                "q_m": torch.zeros(1, 2, 16, 16),
                "k_r": torch.zeros(1, 2),
                "k_m": torch.zeros(1, 2, 16, 16),
                "sig": torch.zeros(1, la.conv_dim),
                "og": torch.zeros(1, 2, 16),
                "a_sign": torch.zeros(1, 2),
                "qk_sign": torch.zeros(1, 2),
            },
            shared_dn=stashed,
            publish_dn=pub_set,
            attention=lambda l, a, out, inplace_a=False: None,
        )
        with torch.inference_mode():
            act_mod.Collector.delta(fake_delta_col, 0, la, x, torch.zeros_like(x))
        return stashed

    assert _run_delta_with_publish(pub_q35) == {}
    stashed_single = _run_delta_with_publish(pub_single)
    assert set(stashed_single.keys()) == {(0, "q")}
    assert torch.allclose(stashed_single[(0, "q")], q_ref, atol=1e-6)
    stashed_both = _run_delta_with_publish({(0, "q"), (0, "k")})
    assert set(stashed_both.keys()) == {(0, "q"), (0, "k")}


# ---------------------------------------------------------------------------
# P1.3: causal_lens.py (steer lm_head batching, vectorized ablate, prefix cache)
# ---------------------------------------------------------------------------


def test_p13_steer_mean_lsm_matches_per_condition_loop():
    cl = _load_script("causal_lens_mod", "scripts/checks/causal_lens.py")
    torch.manual_seed(12)
    V, d = 64, 16
    lm_head = torch.nn.Linear(d, V, bias=False)
    for n_cond, n_pos, chunk in ((5, 12, 24), (5, 12, 17), (4, 30, 16)):
        hs = torch.randn(n_cond, n_pos, d)
        # Reference per-condition loop
        ref = torch.zeros(n_cond, V)
        for c in range(n_cond):
            for _, lsm in cl.lsm_chunks(lm_head, hs[c], chunk=16):
                ref[c] += lsm.sum(0)
        ref /= n_pos
        got = cl._steer_mean_lsm(lm_head, hs, V, chunk=chunk)
        assert torch.allclose(got, ref, atol=1e-5)


def test_p13_ablate_vectorized_matches_loop_reference():
    torch.manual_seed(13)
    V = 32
    P_picks, NP, K = 3, 2, 4
    # Jobs with repeated (i, p) keys and a sequence ending right at pos (no next token)
    part = [
        (0, 0, 0, 0, 5),
        (0, 0, 1, 1, 3),
        (0, 1, 0, 2, 4),
        (2, 1, 2, 3, 6),  # ends at pos (len == pos + 1 -> no next token)
        (2, 1, 3, 4, 2),
    ]
    seqs = [
        torch.randint(0, V, (12,)),
        torch.randint(0, V, (10,)),
        torch.randint(0, V, (9,)),
        torch.randint(0, V, (7,)),  # pos=6 -> pos+1 == len
        torch.randint(0, V, (8,)),
    ]
    WINDOW = 8
    ends = [min(pos + 1 + WINDOW, len(seqs[r])) for r, (*_, pos) in enumerate(part)]
    lens = [ends[r] - pos for r, (*_, pos) in enumerate(part)]
    n_tok = sum(lens)
    lsm_all = torch.randn(2 * n_tok, V)

    # Reference per-job loop
    ref_pos, ref_win, ref_cnt = {}, {}, {}
    ref_dlogp = torch.full((P_picks, NP, K), float("nan"))
    lc_all, la_all = lsm_all[:n_tok].split(lens), lsm_all[n_tok:].split(lens)
    for r, (i, p, j, _, pos) in enumerate(part):
        diff = lc_all[r] - la_all[r]
        ref_pos[(i, p)] = ref_pos.get((i, p), 0) + diff[0]
        ref_win[(i, p)] = ref_win.get((i, p), 0) + diff.sum(0)
        ref_cnt[(i, p)] = ref_cnt.get((i, p), 0) + 1
        if pos + 1 < len(seqs[r]):
            ref_dlogp[i, p, j] = diff[0, seqs[r][pos + 1]].item()

    # Vectorized path (exact mirror of causal_lens.py)
    layer_picks = [0, 1, 2]
    pick_slot = {i: idx for idx, i in enumerate(layer_picks)}
    n_keys = len(layer_picks) * NP
    sums_pos = torch.zeros(n_keys, V)
    sums_win = torch.zeros(n_keys, V)
    counts = torch.zeros(n_keys, dtype=torch.long)
    got_dlogp = torch.full((P_picks, NP, K), float("nan"))

    diff_all = lsm_all[:n_tok] - lsm_all[n_tok:]
    starts_t = torch.tensor([0] + list(itertools.accumulate(lens[:-1])), dtype=torch.long)
    lens_t = torch.tensor(lens, dtype=torch.long)
    key_ids = [pick_slot[i] * NP + p for i, p, *_ in part]
    key_t = torch.tensor(key_ids, dtype=torch.long)
    diff_pos = diff_all[starts_t]
    sums_pos.index_add_(0, key_t, diff_pos)
    sums_win.index_add_(0, key_t.repeat_interleave(lens_t), diff_all)
    for kid in key_ids:
        counts[kid] += 1
    has_next = [r for r, (*_, pos) in enumerate(part) if pos + 1 < len(seqs[r])]
    if has_next:
        hn_t = torch.tensor(has_next, dtype=torch.long)
        nxt_tok = torch.tensor([int(seqs[r][part[r][4] + 1]) for r in has_next], dtype=torch.long)
        vals = diff_pos[hn_t, nxt_tok]
        for val_i, r in enumerate(has_next):
            i, p, j, _, _ = part[r]
            got_dlogp[i, p, j] = vals[val_i]

    for (i, p), c in ref_cnt.items():
        kid = pick_slot[i] * NP + p
        assert int(counts[kid]) == c
        assert torch.allclose(sums_pos[kid] / c, ref_pos[(i, p)] / c, atol=1e-6)
        assert torch.allclose(sums_win[kid] / c, ref_win[(i, p)] / c, atol=1e-6)
    assert torch.equal(got_dlogp.isnan(), ref_dlogp.isnan())
    ok = ~ref_dlogp.isnan()
    assert torch.allclose(got_dlogp[ok], ref_dlogp[ok], atol=1e-6)


def test_p13_prefix_cache_parity_and_bar_guard():
    from transformers import Qwen3Config, Qwen3Model, Qwen3_5TextConfig, Qwen3_5TextModel
    from sprout.hf import SproutConfig, SproutModel

    cl = _load_script("causal_lens_mod", "scripts/checks/causal_lens.py")
    torch.manual_seed(14)

    # BAR / Sprout must be excluded from prefix caching
    sp = SproutModel(SproutConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=4, intermediate_size=64,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        num_attention_heads=2, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_conv_kernel_dim=4,
        routing_block_size=2,
    )).eval()
    assert not cl._can_prefix_cache(sp)

    # Gemma-4-like KV-shared or PLE model is now supported by prefix caching (with shared_kv_states capture)
    fake_ple = SimpleNamespace(layers=torch.nn.ModuleList([torch.nn.Identity()]), config=SimpleNamespace(), hidden_size_per_layer_input=16)
    fake_kv = SimpleNamespace(layers=torch.nn.ModuleList([torch.nn.Identity()]), config=SimpleNamespace(num_kv_shared_layers=4))
    assert cl._can_prefix_cache(fake_ple)
    assert cl._can_prefix_cache(fake_kv)

    # Standard decoder stacks (Qwen3 and Qwen3.5) get exact steering parity with prefix cache
    models = [
        Qwen3Model(Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                               num_attention_heads=2, num_key_value_heads=2, head_dim=16)).eval(),
        Qwen3_5TextModel(Qwen3_5TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=2, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
            linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        )).eval(),
    ]
    ctx = torch.randint(0, 64, (2, 12))
    for m in models:
        assert cl._can_prefix_cache(m)
        pref = cl._capture_prefix(m, ctx, [1, 2, 3])
        assert set(pref.keys()) == {1, 2, 3}
        for layer in (1, 2, 3):
            delta = torch.randn(3, 1, 32)
            delta[0].zero_()
            rows = delta.repeat_interleave(2, 0)
            hook = m.layers[layer].mlp.register_forward_hook(lambda mod, a, o, rows=rows: o + rows)
            try:
                with torch.inference_mode():
                    ref = m(input_ids=ctx.repeat(3, 1), use_cache=False).last_hidden_state
                    got = cl._forward_from(m, layer, ctx.repeat(3, 1), pref[layer].repeat(3, 1, 1))
            finally:
                hook.remove()
            assert torch.allclose(got, ref, atol=1e-6), f"layer {layer} max diff {(got - ref).abs().max()}"


# ---------------------------------------------------------------------------
# P1.4: stats.average_ranks 2D, edges_in_context batched Spearman, _batch_size, Bug #11
# ---------------------------------------------------------------------------


def test_p14_average_ranks_2d_exact_parity_with_1d():
    edge_rows = torch.tensor([
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],   # all equal
        [1.0, 1.0, 2.0, 3.0, 4.0, 5.0],   # ties at start
        [1.0, 2.0, 2.0, 2.0, 5.0, 6.0],   # ties in middle
        [1.0, 2.0, 3.0, 4.0, 4.0, 4.0],   # ties at end
        [4.0, 1.0, 4.0, 1.0, 2.0, 2.0],   # unsorted ties
        [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],   # strictly descending
        [-0.0, 0.0, -1.0, 0.0, 2.0, 2.0], # +/- 0 ties
    ], dtype=torch.float64)
    got = stats.average_ranks(edge_rows)
    assert got.shape == edge_rows.shape and got.dtype == torch.float64
    for r in range(len(edge_rows)):
        assert torch.equal(got[r], stats.average_ranks(edge_rows[r]))

    # Random float32 with heavy discrete ties
    torch.manual_seed(15)
    rnd = torch.randint(-5, 6, (32, 128)).float()
    got_rnd = stats.average_ranks(rnd)
    for r in range(len(rnd)):
        assert torch.equal(got_rnd[r], stats.average_ranks(rnd[r]))

    # Boundary shapes: N=1, N=0, B=0
    one = stats.average_ranks(torch.tensor([[42.0], [-7.0]]))
    assert torch.equal(one, torch.tensor([[1.0], [1.0]], dtype=torch.float64))
    assert stats.average_ranks(torch.empty((3, 0))).shape == (3, 0)
    assert stats.average_ranks(torch.empty((0, 5))).shape == (0, 5)
    with pytest.raises(ValueError):
        stats.average_ranks(torch.zeros((2, 3, 4)))


def test_p14_edges_in_context_batched_spearman_batch_size_and_bug11():
    eic = _load_script("edges_in_context_mod", "scripts/checks/edges_in_context.py")

    # 1. Batched Spearman via 2D average_ranks + _batched_pearson matches 1D loop + torch.corrcoef
    torch.manual_seed(16)
    B, N = 16, 200
    a = torch.randint(-4, 5, (B, N)).float()
    b = torch.randint(-4, 5, (B, N)).float()
    a[0] = 3.0  # constant row -> NaN
    b[1] = 0.0  # constant row -> NaN
    ref = torch.empty(B, dtype=torch.float32)
    for r in range(B):
        ref[r] = torch.corrcoef(torch.stack([stats.average_ranks(a[r]), stats.average_ranks(b[r])]))[0, 1]
    got = eic._batched_pearson(stats.average_ranks(a), stats.average_ranks(b))
    assert torch.equal(got.isnan(), ref.isnan())
    assert got[0].isnan() and got[1].isnan()
    ok = ~ref.isnan()
    assert torch.allclose(got[ok], ref[ok], atol=1e-6)

    # 2. _batch_size raises to 64 on H100 (vram_gb >= 70) for dense f <= 16384
    assert eic._batch_size("cuda", sparse=False, width=12288, vram_gb=80) == 64
    assert eic._batch_size("cuda", sparse=False, width=16384, vram_gb=70) == 64
    assert eic._batch_size("cuda", sparse=False, width=17408, vram_gb=80) == 32
    assert eic._batch_size("cuda", sparse=False, width=12288, vram_gb=48) == 32
    assert eic._batch_size("cuda", sparse=False, width=25600, vram_gb=80) == 16
    assert eic._batch_size("cuda", sparse=True, width=12288, vram_gb=80) == 16
    assert eic._batch_size("cuda", sparse=False, width=12288, vram_gb=24) == 16
    assert eic._batch_size("cpu", sparse=False, width=12288, vram_gb=80) == 16

    # 3. Catalog Bug #11: unlabelled entry/head_entry dicts must not raise KeyError
    assert eic._fmt_label({"layer": 1, "unit": 2, "pole": 1}) == ""
    assert eic._fmt_label({"fires": "numbers"}) == "numbers"
    assert eic._fmt_head_label({"layer": 1, "unit": 0}) == ""
    assert eic._fmt_head_label({"attends": "prev token", "writes": "copy"}) == "attends: prev token | writes: copy"


# ---------------------------------------------------------------------------
# R3-Fix-1: Perf P0 #1 (activations.py)
# ---------------------------------------------------------------------------


def _make_fake_sparse_layer(E: int, I: int, d: int, *, k: int = 2, Is: int = 0, seed: int = 0):
    """Minimal sparse MoE decoder layer compatible with ``experts.Tap``, ``experts.outputs``,
    ``experts.layer_rows``, and ``anatomy.parts``."""
    import torch.nn as nn
    import torch.nn.functional as F

    g = torch.Generator().manual_seed(seed)

    class FakeExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = E
            self.intermediate_dim = I
            self.act_fn = nn.SiLU()
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, d, generator=g) * 0.2)
            self.down_proj = nn.Parameter(torch.randn(E, d, I, generator=g) * 0.2)

        def forward(self, hidden_states, top_k_index, top_k_weights):
            # hidden_states: [n, d], top_k_index: [n, k], top_k_weights: [n, k]
            n = hidden_states.shape[0]
            out = torch.zeros_like(hidden_states)
            for r in range(n):
                for j in range(top_k_index.shape[1]):
                    e = int(top_k_index[r, j])
                    w = top_k_weights[r, j]
                    gu = F.linear(hidden_states[r], self.gate_up_proj[e])
                    gv, uv = gu[:I], gu[I:]
                    act = self.act_fn(gv) * uv
                    out[r] += w * F.linear(act, self.down_proj[e])
            return out

    class FakeShared(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(d, Is, bias=False)
            self.up_proj = nn.Linear(d, Is, bias=False)
            self.down_proj = nn.Linear(Is, d, bias=False)
            with torch.no_grad():
                self.gate_proj.weight.copy_(torch.randn(Is, d, generator=g) * 0.2)
                self.up_proj.weight.copy_(torch.randn(Is, d, generator=g) * 0.2)
                self.down_proj.weight.copy_(torch.randn(d, Is, generator=g) * 0.2)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class FakeSparseMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(d, E, bias=False)
            with torch.no_grad():
                self.gate.weight.copy_(torch.randn(E, d, generator=g) * 0.3)
            self.experts = FakeExperts()
            if Is > 0:
                self.shared_expert = FakeShared()
                self.shared_expert_gate = nn.Linear(d, 1, bias=False)
                with torch.no_grad():
                    self.shared_expert_gate.weight.copy_(torch.randn(1, d, generator=g) * 0.3)

        def forward(self, x):
            B, T, D = x.shape
            xf = x.reshape(-1, D)
            probs = F.softmax(self.gate(xf), dim=-1)
            w, idx = probs.topk(k, dim=-1)
            w = w / w.sum(-1, keepdim=True)
            out = self.experts(xf, idx, w).view(B, T, D)
            if hasattr(self, "shared_expert"):
                out = out + torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
            return out

    class FakeLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = FakeSparseMLP()

    return FakeLayer().eval()


def test_r3_activations_neuron_and_attention_all_full_and_padded_parity():
    act_mod = _load_script("activations_mod", "scripts/pipeline/activations.py")
    torch.manual_seed(101)
    B, T, f, H, max_H, hd, d = 3, 22, 10, 2, 4, 4, 8
    NB = act_mod.NB

    def _make_col(has_gate: bool):
        col = SimpleNamespace(
            nl={0: 0},
            dev=torch.device("cpu"),
            mode="main",
            has_gate=has_gate,
            signs=(1, -1),
            edges=act_mod.EDGES,
            bins=act_mod.bf16_bins(),
            merge_every=1,
            pending_top={},
            stash={},
            ctx={},
            heads=True,
            H=max_H,
            d=d,
            geo=[SimpleNamespace(q_heads=H, head_dim=hd)],
            gram=[torch.eye(hd).unsqueeze(0).expand(H, -1, -1).clone()],
            layers=[SimpleNamespace()],
            seg={
                "n": torch.zeros((), dtype=torch.int32),
                "h_n": torch.zeros((), dtype=torch.int32),
                "n_q": torch.zeros(()),
                "n_k": torch.zeros(()),
                "pairs": torch.zeros(64),
                "occ": torch.zeros(64),
                "sum": torch.zeros(1, f),
                "sumsq": torch.zeros(1, f),
                "count": torch.zeros(1, 2, NB, f, dtype=torch.int32),
                "h_sum": torch.zeros(1, max_H),
                "h_sumsq": torch.zeros(1, max_H),
                "h_count": torch.zeros(1, NB, max_H, dtype=torch.int32),
                "sink": torch.zeros(1, max_H),
                "self": torch.zeros(1, max_H),
                "prev": torch.zeros(1, max_H),
                "recv": torch.zeros(1, max_H, 64),
                "offset": torch.zeros(1, max_H, act_mod.SEQ),
            },
            top={
                "val": torch.full((1, 2, act_mod.TOP, f), -torch.inf),
                "doc": torch.zeros((1, 2, act_mod.TOP, f), dtype=torch.int32),
                "pos": torch.zeros((1, 2, act_mod.TOP, f), dtype=torch.int16),
                **({"gate": torch.zeros((1, 2, act_mod.TOP, f))} if has_gate else {}),
                "h_val": torch.full((1, max_H, act_mod.TOP), -torch.inf),
                "h_doc": torch.zeros((1, max_H, act_mod.TOP), dtype=torch.int32),
                "h_pos": torch.zeros((1, max_H, act_mod.TOP), dtype=torch.int16),
                "h_src": torch.zeros((1, max_H, act_mod.TOP), dtype=torch.int16),
                "h_out": torch.zeros((1, max_H, act_mod.TOP, d), dtype=torch.float16),
            },
        )
        col.count = lambda cnt, x: act_mod.Collector.count(col, cnt, x)
        col._merge_now = lambda li, p, ext, pos, g, doc: act_mod.Collector._merge_now(col, li, p, ext, pos, g, doc)
        col.queue_top = lambda li, p, ext, pos, g, every=None: act_mod.Collector.queue_top(col, li, p, ext, pos, g, every)
        col.flush_top = lambda key=None: act_mod.Collector.flush_top(col, key)
        col._head_out = lambda l, zh_sel: torch.zeros(H, zh_sel.shape[0], d)
        return col

    # Test both all_full=True and padded all_full=False, and both gated and ungated
    for padded in (False, True):
        ids = torch.randint(0, 64, (B, T))
        mask = torch.ones(B, T, dtype=torch.long)
        if padded:
            mask[1, 18:] = 0
            mask[2, 12:] = 0  # doc 2 has NO positions >= HEAD_FROM (16)
        docs = torch.tensor([10, 11, 12], dtype=torch.int32)
        a = torch.randn(B, T, f)
        g = torch.randn(B, T, f)
        z = torch.randn(B, T, H * hd)
        attn_w = torch.softmax(torch.randn(B, H, T, T), dim=-1)

        # New path with CPU-precomputed all_full, n_idx, h_idx
        col_new = _make_col(has_gate=True)
        all_full = bool(mask.all())
        ar = torch.arange(T)
        n_idx = None if all_full else (mask.bool() & (ar >= act_mod.NEURON_FROM)).reshape(-1).nonzero(as_tuple=False).squeeze(1)
        h_idx = None if all_full else (mask.bool() & (ar >= act_mod.HEAD_FROM)).reshape(-1).nonzero(as_tuple=False).squeeze(1)
        act_mod.Collector.batch(col_new, ids, mask, docs, all_full=all_full, n_idx=n_idx, h_idx=h_idx)
        col_new.stash[("gate", 0)] = g
        col_new.stash[0] = z
        act_mod.Collector.neuron(col_new, 0, a)
        with patch.object(act_mod.projections, "attn_scale", return_value=None):
            act_mod.Collector.attention(col_new, 0, attn_w, None)

        # Reference path forcing old boolean-mask branch (all_full=False, n_idx=None, h_idx=None)
        col_ref = _make_col(has_gate=True)
        act_mod.Collector.batch(col_ref, ids, mask, docs, all_full=False, n_idx=None, h_idx=None)
        col_ref.ctx["n_idx"] = None
        col_ref.ctx["h_idx"] = None
        col_ref.stash[("gate", 0)] = g
        col_ref.stash[0] = z
        act_mod.Collector.neuron(col_ref, 0, a)
        with patch.object(act_mod.projections, "attn_scale", return_value=None):
            act_mod.Collector.attention(col_ref, 0, attn_w, None)

        for k in ("sum", "sumsq", "count", "h_sum", "h_sumsq", "h_count", "sink", "self", "prev", "recv", "offset"):
            assert torch.allclose(col_new.seg[k].float(), col_ref.seg[k].float(), atol=1e-6), f"padded={padded} seg[{k}]"
        for k in ("val", "doc", "pos", "gate", "h_val", "h_doc", "h_pos", "h_src", "h_out"):
            assert torch.equal(col_new.top[k], col_ref.top[k]), f"padded={padded} top[{k}]"


def test_r3_activations_sparse_neuron_and_expert_parity():
    from neuron_lens.models import experts as exp_mod

    act_mod = _load_script("activations_mod", "scripts/pipeline/activations.py")
    torch.manual_seed(102)
    E, I, d, k_top = 6, 8, 12, 2
    NB = act_mod.NB

    for Is in (4, 0):
        f = E * I + Is
        lay = _make_fake_sparse_layer(E, I, d, k=k_top, Is=Is, seed=102 + Is)

        def _make_sparse_col():
            col = SimpleNamespace(
                nl={0: 0},
                dev=torch.device("cpu"),
                mode="main",
                has_gate=True,
                signs=(1, -1),
                edges=act_mod.EDGES,
                bins=act_mod.bf16_bins(),
                merge_every=1,
                pending_top={},
                stash={},
                ctx={},
                heads=True,
                E=E,
                I=I,
                f=f,
                d=d,
                layers=[lay],
                seg={
                    "n": torch.zeros((), dtype=torch.int32),
                    "h_n": torch.zeros((), dtype=torch.int32),
                    "n_q": torch.zeros(()),
                    "n_k": torch.zeros(()),
                    "pairs": torch.zeros(64),
                    "occ": torch.zeros(64),
                    "sum": torch.zeros(1, f),
                    "sumsq": torch.zeros(1, f),
                    "count": torch.zeros(1, 2, NB, f, dtype=torch.int32),
                    "e_n": torch.zeros(1, E, dtype=torch.int32),
                    "e_w": torch.zeros(1, E),
                    "e_cg": torch.zeros(1, E * I),
                    "e_cu": torch.zeros(1, E * I),
                    "e_sum": torch.zeros(1, E),
                    "e_sumsq": torch.zeros(1, E),
                    "e_count": torch.zeros(1, NB, E, dtype=torch.int32),
                },
                top={
                    "val": torch.full((1, 2, act_mod.TOP, f), -torch.inf),
                    "doc": torch.zeros((1, 2, act_mod.TOP, f), dtype=torch.int32),
                    "pos": torch.zeros((1, 2, act_mod.TOP, f), dtype=torch.int16),
                    "gate": torch.zeros((1, 2, act_mod.TOP, f)),
                    "e_val": torch.full((1, E, act_mod.TOP), -torch.inf),
                    "e_doc": torch.zeros((1, E, act_mod.TOP), dtype=torch.int32),
                    "e_pos": torch.zeros((1, E, act_mod.TOP), dtype=torch.int16),
                    "e_weight": torch.zeros((1, E, act_mod.TOP)),
                    "e_out": torch.zeros((1, E, act_mod.TYPICAL, d), dtype=torch.float16),
                },
            )
            col.count_at = lambda cnt, x, cols: act_mod.Collector.count_at(col, cnt, x, cols)
            col.count_experts = lambda cnt, x, e, I_: act_mod.Collector.count_experts(col, cnt, x, e, I_)
            col._merge_now = lambda li, p, ext, pos, g, doc: act_mod.Collector._merge_now(col, li, p, ext, pos, g, doc)
            col.queue_top = lambda li, p, ext, pos, g, every=None: act_mod.Collector.queue_top(col, li, p, ext, pos, g, every)
            col.flush_top = lambda key=None: act_mod.Collector.flush_top(col, key)
            col._sparse_rows = lambda shape: act_mod.Collector._sparse_rows(col, shape)
            col.sparse_neuron = lambda l, r, filtered=False: act_mod.Collector.sparse_neuron(col, l, r, filtered=filtered)
            col.expert = lambda l, r, filtered=False: act_mod.Collector.expert(col, l, r, filtered=filtered)
            col.sparse = lambda l, r, filtered=False: act_mod.Collector.sparse(col, l, r, filtered=filtered)
            return col

        def _old_sparse_neuron_and_expert(col, l, r):
            # Reference pre-R3 implementation for exact parity check
            li = col.nl[l]
            m = col.ctx["n_mask"]
            B, T = m.shape
            valid = m.flatten()
            keep = valid[r.rows]
            rows, act, gate, e, w = r.rows[keep], r.act[keep], r.gate[keep], r.expert[keep], r.weight[keep]
            cols = r.cols()[keep]
            col.seg["sum"][li].index_add_(0, cols.flatten(), act.flatten())
            col.seg["sumsq"][li].index_add_(0, cols.flatten(), act.pow(2).flatten())
            cnt = col.seg["count"][li]
            col.count_at(cnt, act, cols)
            routed_e = torch.bincount(e, minlength=E)
            cnt[0, 0, :E * I] += (valid.sum() - routed_e).repeat_interleave(I).to(cnt.dtype)
            sh = None if r.shared is None else r.shared.view(B, T, -1)
            if sh is not None:
                sv = sh[m]
                col.seg["sum"][li, E * I:] += sv.sum(0)
                col.seg["sumsq"][li, E * I:] += sv.pow(2).sum(0)
                col.count_at(cnt, sv, (E * I + torch.arange(sv.shape[1])).expand_as(sv))
            doc_row, t = rows // T, rows % T
            key = (doc_row[:, None] * f + cols).flatten()
            tk = t[:, None].expand_as(cols).flatten()
            for p, sign in enumerate(col.signs):
                v = (sign * act).flatten()
                ext = torch.full((B * f,), -torch.inf).scatter_reduce_(0, key, v, "amax")
                pos = torch.zeros(B * f, dtype=torch.long)
                g_at = torch.zeros(B * f)
                hit = v == ext[key]
                pos[key[hit]], g_at[key[hit]] = tk[hit], gate.flatten()[hit]
                ext, pos, g_at = ext.view(B, f), pos.view(B, f), g_at.view(B, f)
                if sh is not None:
                    se, sp = (sign * sh).masked_fill(~m[..., None], -torch.inf).max(1)
                    ext[:, E * I:], pos[:, E * I:] = se, sp
                    g_at[:, E * I:] = r.shared_gate.view(B, T, -1).gather(1, sp[:, None]).squeeze(1)
                col.queue_top(li, p, ext, pos, g_at)
            # Reference expert()
            mlp = col.layers[l].mlp
            norm = exp_mod.outputs(mlp, e, act, norms=True)
            col.seg["e_n"][l] += routed_e.to(torch.int32)
            col.seg["e_w"][l].index_add_(0, e, w)
            fc, cg, cu = exp_mod.factors(r, valid, mlp.experts.act_fn)
            col.seg["e_cg"][l].index_add_(0, fc.flatten(), cg.flatten())
            col.seg["e_cu"][l].index_add_(0, fc.flatten(), cu.flatten())
            col.seg["e_sum"][l].index_add_(0, e, norm)
            col.seg["e_sumsq"][l].index_add_(0, e, norm.pow(2))
            ecnt = col.seg["e_count"][l]
            b = torch.bucketize(norm, col.edges, out_int32=True)
            ecnt.view(-1).index_add_(0, b * E + e.int(), torch.ones_like(b))
            ecnt[0] += (valid.sum() - routed_e).to(ecnt.dtype)
            ekey = (rows // T) * E + e
            ev = torch.full((B * E,), -torch.inf).scatter_reduce_(0, ekey, norm, "amax")
            ehit = (norm == ev[ekey]).nonzero().squeeze(1)
            pair = torch.full((B * E,), -1, dtype=torch.long)
            epos = torch.zeros(B * E, dtype=torch.int16)
            ew = torch.zeros(B * E)
            pair[ekey[ehit]], epos[ekey[ehit]], ew[ekey[ehit]] = ehit, (rows[ehit] % T).to(torch.int16), w[ehit]
            ev, pair, epos, ew = (x.view(B, E).T for x in (ev, pair, epos, ew))
            sel = torch.cat([col.top["e_val"][l], ev], 1).topk(act_mod.TOP, dim=1).indices
            for kk, new in (("e_val", ev), ("e_doc", col.ctx["doc"][None, :].expand(E, -1)), ("e_pos", epos), ("e_weight", ew)):
                col.top[kk][l] = torch.cat([col.top[kk][l], new.to(col.top[kk].dtype)], 1).gather(1, sel)
            s = sel[:, :act_mod.TYPICAL]
            new_m = s >= act_mod.TOP
            p_idx = pair.gather(1, (s - act_mod.TOP).clamp_min(0)).masked_fill(~new_m, -1)
            out = col.top["e_out"][l].gather(1, s.clamp_max(act_mod.TYPICAL - 1)[..., None].expand(-1, -1, col.d))
            out[new_m] = 0
            if (p_idx >= 0).any():
                out[p_idx >= 0] = exp_mod.outputs(mlp, e[p_idx[p_idx >= 0]], act[p_idx[p_idx >= 0]]).half()
            col.top["e_out"][l] = out

        col_new = _make_sparse_col()
        col_ref = _make_sparse_col()
        tap_new = exp_mod.Tap(lay.mlp, lambda r: col_new.sparse(0, r, filtered=True), rows=col_new._sparse_rows)
        tap_ref = exp_mod.Tap(lay.mlp, lambda r: _old_sparse_neuron_and_expert(col_ref, 0, r))
        try:
            # Two batches: batch 0 all_full=True, batch 1 padded (all_full=False)
            for bi, (B, T, padded) in enumerate(((4, 8, False), (3, 7, True))):
                ids = torch.randint(0, 64, (B, T))
                mask = torch.ones(B, T, dtype=torch.long)
                if padded:
                    mask[1, 4:] = 0
                    mask[2, 2:] = 0
                docs = torch.arange(bi * 10, bi * 10 + B, dtype=torch.int32)
                all_full = bool(mask.all())
                ar = torch.arange(T)
                n_idx = None if all_full else (mask.bool() & (ar >= act_mod.NEURON_FROM)).reshape(-1).nonzero(as_tuple=False).squeeze(1)
                h_idx = None if all_full else (mask.bool() & (ar >= act_mod.HEAD_FROM)).reshape(-1).nonzero(as_tuple=False).squeeze(1)
                act_mod.Collector.batch(col_new, ids, mask, docs, all_full=all_full, n_idx=n_idx, h_idx=h_idx)
                act_mod.Collector.batch(col_ref, ids, mask, docs, all_full=all_full, n_idx=n_idx, h_idx=h_idx)
                x = torch.randn(B, T, d)
                with torch.inference_mode():
                    lay.mlp(x)
        finally:
            tap_new.remove()
            tap_ref.remove()

        for kk in ("sum", "sumsq", "count", "e_n", "e_w", "e_cg", "e_cu", "e_sum", "e_sumsq", "e_count"):
            assert torch.allclose(col_new.seg[kk].float(), col_ref.seg[kk].float(), atol=1e-5), f"Is={Is} seg[{kk}]"
        for kk in ("doc", "pos", "e_doc", "e_pos"):
            assert torch.equal(col_new.top[kk], col_ref.top[kk]), f"Is={Is} top[{kk}]"
        for kk in ("val", "gate", "e_val", "e_weight"):
            a_t, b_t = col_new.top[kk], col_ref.top[kk]
            assert torch.equal(torch.isinf(a_t), torch.isinf(b_t)), f"Is={Is} top[{kk}] inf mask"
            fin = torch.isfinite(a_t)
            assert torch.allclose(a_t[fin], b_t[fin], atol=1e-6), f"Is={Is} top[{kk}] max diff {(a_t[fin] - b_t[fin]).abs().max()}"
        assert torch.allclose(col_new.top["e_out"].float(), col_ref.top["e_out"].float(), atol=1e-3), f"Is={Is} top[e_out]"

        # Also verify bit-for-bit equality when fed the exact same Routed tensor
        col_eq_new = _make_sparse_col()
        col_eq_ref = _make_sparse_col()
        cap_r = {}
        tap_eq = exp_mod.Tap(lay.mlp, lambda r: cap_r.__setitem__("r", r))
        try:
            ids = torch.randint(0, 64, (4, 8))
            mask = torch.ones(4, 8, dtype=torch.long)
            mask[2, 5:] = 0
            docs = torch.arange(4, dtype=torch.int32)
            act_mod.Collector.batch(col_eq_new, ids, mask, docs)
            act_mod.Collector.batch(col_eq_ref, ids, mask, docs)
            with torch.inference_mode():
                lay.mlp(torch.randn(4, 8, d))
            r_same = cap_r.pop("r")
            col_eq_new.sparse(0, r_same, filtered=False)
            _old_sparse_neuron_and_expert(col_eq_ref, 0, r_same)
        finally:
            tap_eq.remove()
        for kk in ("val", "doc", "pos", "gate", "e_val", "e_doc", "e_pos", "e_weight"):
            assert torch.equal(col_eq_new.top[kk], col_eq_ref.top[kk]), f"same-Routed Is={Is} top[{kk}]"


# ---------------------------------------------------------------------------
# R3-Fix-1: Perf P1 #7 (fit_bases.py)
# ---------------------------------------------------------------------------


def test_r3_fit_bases_default_ram_gb_and_capture_parity(monkeypatch):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    fb = _load_script("fit_bases_mod", "scripts/pipeline/fit_bases.py")

    # 1. Auto-sized --ram-gb from HOST_RAM_PER_GPU_GB / sysconf
    monkeypatch.setenv("HOST_RAM_PER_GPU_GB", "32")
    assert fb._default_ram_gb() == 8.0
    monkeypatch.setenv("HOST_RAM_PER_GPU_GB", "64")
    assert fb._default_ram_gb() == 16.8
    monkeypatch.setenv("HOST_RAM_PER_GPU_GB", "128")
    assert fb._default_ram_gb() == 45.6
    monkeypatch.setenv("HOST_RAM_PER_GPU_GB", "256")
    assert fb._default_ram_gb() == 96.0
    monkeypatch.delenv("HOST_RAM_PER_GPU_GB", raising=False)
    with patch("os.sysconf", side_effect=lambda name: 4096 if name == "SC_PAGE_SIZE" else (128 * 2**30) // 4096):
        assert fb._default_ram_gb() == 45.6

    # 2. _capture_group staging + boundary resume parity on tiny Qwen3
    torch.manual_seed(107)
    cfg = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16,
    )
    lm = Qwen3ForCausalLM(cfg).eval()
    stack = lm.model
    docs = [torch.randint(0, 64, (L_d,)) for L_d in (10, 7, 12, 8, 9)]
    geo = [SimpleNamespace(head_dim=16, kv_heads=2, q_heads=2, gated=False, deltanet=False) for _ in range(4)]

    with patch.object(fb.kq_neurons, "fitted_layers", return_value=[0, 1, 2, 3]), \
         patch.object(fb.geometry, "layout", return_value=geo), \
         patch.object(fb.geometry, "inv_freq", return_value=stack.rotary_emb.inv_freq), \
         patch.object(fb.geometry, "layer_inv_freq", return_value=stack.rotary_emb.inv_freq), \
         patch.object(fb.kq_neurons, "rotary_mask", return_value=torch.ones(16, dtype=torch.bool)), \
         patch.object(fb.registry, "is_bar", return_value=False):
        full_res, full_par, _ = fb._capture_group(1, "cpu", 2, ["k", "q", "ov"], docs=docs, model=(lm, stack))
        g1_res, g1_par, bnd = fb._capture_group(1, "cpu", 2, ["k", "q", "ov"], docs=docs, only_layers={0, 1},
                                                model=(lm, stack), save_boundary=True)
        assert bnd is not None and bnd[0] == 1 and len(bnd[1]) == 3
        g2_res, g2_par, _ = fb._capture_group(1, "cpu", 2, ["k", "q", "ov"], docs=docs, only_layers={2, 3},
                                              model=(lm, stack), boundary=bnd, save_boundary=False)

    assert torch.equal(g1_par, full_par) and torch.equal(g2_par, full_par)
    for side in ("k", "q", "ov"):
        for l in (0, 1):
            assert torch.equal(g1_res[(side, l)], full_res[(side, l)])
        for l in (2, 3):
            assert torch.allclose(g2_res[(side, l)], full_res[(side, l)], atol=1e-6)


# ---------------------------------------------------------------------------
# R3-Fix-1: Perf P1 #8 (ngrams.py thread-parallel parity)
# ---------------------------------------------------------------------------


def test_r3_ngrams_threaded_bit_identical_to_serial():
    rng = np.random.default_rng(108)
    vocab = 48
    lens = rng.integers(14, 32, size=60)
    flat = torch.from_numpy(rng.integers(0, vocab, size=int(lens.sum()), dtype=np.int32))
    start = torch.cat([torch.zeros(1, dtype=torch.int64), torch.from_numpy(lens.cumsum())])

    sites = {
        "mlp": _make_fake_saved(flat, start, seed=11, nl=3, f=16, k=12),
        "ov": _make_fake_saved(flat, start, seed=12, nl=3, f=12, k=12),
        "k": _make_fake_saved(flat, start, seed=13, nl=3, f=8, k=12),
        "q": _make_fake_saved(flat, start, seed=14, nl=3, f=8, k=12),
    }
    specs = {
        s: (sv, [0, 1, 2], [(sv["state"]["top"]["val"].shape[-1], np.arange(sv["state"]["top"]["val"].shape[-1]))] * 3)
        for s, sv in sites.items()
    }

    serial = ngrams.mine_multi(specs, vocab, max_workers=1)
    threaded = ngrams.mine_multi(specs, vocab, max_workers=4)
    assert set(threaded) == set(serial)
    for s in sites:
        assert threaded[s]["v_stride"] == serial[s]["v_stride"]
        assert threaded[s]["total"] == serial[s]["total"]
        assert threaded[s]["corp"] == serial[s]["corp"]
        assert threaded[s]["per_layer"] == serial[s]["per_layer"]

    # Also test multi-chunk corpus_counts directly (chunk_tokens=150 forces ~9 chunks)
    all_cands = {pat: set(serial["mlp"]["corp"][pat].keys()) for pat in ngrams.PATTERNS}
    c_ser, t_ser = ngrams.corpus_counts(flat.numpy(), start.numpy(), all_cands, vocab, chunk_tokens=150, max_workers=1)
    c_thr, t_thr = ngrams.corpus_counts(flat.numpy(), start.numpy(), all_cands, vocab, chunk_tokens=150, max_workers=4)
    assert c_thr == c_ser and t_thr == t_ser


# ---------------------------------------------------------------------------
# R3-Fix-1: Perf P1 #9 (drivers.py: expert_drivers + GDN shared projections)
# ---------------------------------------------------------------------------


def test_r3_drivers_expert_drivers_parity_and_gdn_shared_proj_qwen35():
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
    from relp.layers import delta_pattern_prefix, delta_pattern_suffix_key
    from neuron_lens.models import experts as exp_mod
    from neuron_lens.units import qk as qk_neurons

    drv = _load_script("drivers_mod", "scripts/pipeline/drivers.py")
    torch.manual_seed(109)

    # 1. expert_drivers without .nonzero() matches reference exactly
    D, B, Tp, E, I, d = 3, 5, 7, 6, 8, 12
    lay = _make_fake_sparse_layer(E, I, d, k=2, Is=0, seed=109)
    x = torch.randn(D * B, Tp, d)
    got_r = {}
    tap = exp_mod.Tap(lay.mlp, lambda r: got_r.__setitem__("r", r))
    try:
        with torch.inference_mode():
            lay.mlp(x)
    finally:
        tap.remove()
    r = got_r["r"]

    # Old reference
    at = (r.rows % Tp == 0).nonzero().squeeze(1)
    e_ref, key_ref = r.expert[at], (r.rows[at] // Tp) % B * r.E + r.expert[at]
    norm_ref = exp_mod.outputs(lay.mlp, e_ref, r.act[at], norms=True)
    ref_out = torch.zeros(B * r.E).index_add_(0, key_ref, norm_ref).view(B, r.E).T / D
    ref_w = torch.zeros(B * r.E).index_add_(0, key_ref, r.weight[at]).view(B, r.E).T / D

    got_out, got_w = drv.expert_drivers(lay.mlp, r, D, B)
    assert torch.allclose(got_out, ref_out, atol=1e-6)
    assert torch.allclose(got_w, ref_w, atol=1e-6)

    # 2. Shared QKV/conv/L2/beta/g projections on tiny Qwen3.5 GDN layer (<1e-5 parity)
    cfg = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"],
    )
    m = Qwen3_5TextModel(cfg).eval()
    la = m.layers[0].linear_attn
    D_q, B_q, P_q, S_q = 2, 3, 6, 5
    x_pre = torch.randn(D_q, P_q, 32)
    x_suf = torch.randn(D_q * B_q, S_q, 32)
    with torch.inference_mode():
        pre_q = qk_neurons.sides(la, x_pre, final=True)["state"]
        pre_dn = delta_pattern_prefix(la, x_pre)

        ref_sides = qk_neurons.sides(la, x_suf, state=pre_q)
        ref_key = delta_pattern_suffix_key(la, pre_dn, x_suf)

        got_sides, proj = drv._qk_sides_with_proj(la, x_suf, state=pre_q)
        got_key = drv._delta_suffix_key_from_proj(pre_dn, *proj)

    assert torch.allclose(got_sides["key"], ref_sides["key"], atol=1e-6)
    assert torch.allclose(got_sides["read"], ref_sides["read"], atol=1e-6)
    assert torch.allclose(got_key, ref_key, atol=1e-5), f"max diff {(got_key - ref_key).abs().max()}"


# ---------------------------------------------------------------------------
# R3-Fix-1: Perf P1 #5 + P2 #11 (causal_lens.py)
# ---------------------------------------------------------------------------


def test_r3_causal_lens_ablate_prefix_cache_and_sparse_ablation_parity():
    from transformers import Qwen3Config, Qwen3Model, Qwen3_5TextConfig, Qwen3_5TextModel
    from neuron_lens.models import experts as exp_mod

    cl = _load_script("causal_lens_mod", "scripts/checks/causal_lens.py")
    torch.manual_seed(111)

    # 1. ablate() prefix cache parity on Qwen3 and Qwen3.5 with variable-length padded sequences
    models = [
        Qwen3Model(Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                               num_attention_heads=2, num_key_value_heads=2, head_dim=16)).eval(),
        Qwen3_5TextModel(Qwen3_5TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=2, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
            linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        )).eval(),
    ]
    clean_ids = torch.randint(0, 64, (4, 12))
    clean_attn = torch.ones_like(clean_ids)
    clean_attn[1, 9:] = 0
    clean_attn[3, 7:] = 0
    pos_t = torch.tensor([3, 5, 4, 2])
    neu_t = torch.tensor([7, 15, 23, 41])

    for m in models:
        for layer in (0, 1, 2, 3):
            with torch.inference_mode():
                ref = cl._ablate_batch_forward(m, layer, clean_ids, clean_attn, pos_t, neu_t, can_cache=False)
                got = cl._ablate_batch_forward(m, layer, clean_ids, clean_attn, pos_t, neu_t, can_cache=True)
            assert torch.allclose(got, ref, atol=1e-6), f"layer={layer} max diff {(got - ref).abs().max()}"

    # 2. Targeted sparse _ablation parity (routed hits, routed misses, and shared expert neurons)
    E, I, d = 6, 8, 12
    for Is in (4, 0):
        blk = _make_fake_sparse_layer(E, I, d, k=2, Is=Is, seed=112 + Is)
        x = torch.randn(4, 10, d)
        rows = torch.tensor([0, 1, 2, 3])
        pos = torch.tensor([2, 5, 1, 7])
        # Mix routed neurons (some hit, some miss) and shared neurons when Is > 0
        neu = torch.tensor([3, 2 * I + 5, 4 * I + 1, E * I + 2 if Is > 0 else 5 * I + 7])

        # Reference dense r.at() ablation
        got_ref = {}
        tap_ref = exp_mod.Tap(blk.mlp, lambda r: got_ref.__setitem__("r", r))
        write = exp_mod.layer_rows(blk)["write"]

        def sub_ref(mod, a, o):
            T = o.shape[1]
            r = got_ref.pop("r")
            act = r.at(rows * T + pos).gather(1, neu[:, None].long())
            o = o.clone()
            o[rows, pos] -= (act * write[neu]).to(o.dtype)
            return o

        h_ref = blk.mlp.register_forward_hook(sub_ref)
        try:
            with torch.inference_mode():
                y_ref = blk.mlp(x)
        finally:
            tap_ref.remove()
            h_ref.remove()

        # New targeted _ablation (also verify Tap only receives the 4 target rows, not all 40!)
        seen_rows = []
        orig_routed = exp_mod.routed

        def spy_routed(*a, **kw):
            r = orig_routed(*a, **kw)
            seen_rows.append(r.rows.clone())
            return r

        hooks = cl._ablation(blk, rows, pos, neu)
        try:
            with patch.object(exp_mod, "routed", side_effect=spy_routed), torch.inference_mode():
                y_got = blk.mlp(x)
        finally:
            for h in hooks:
                h.remove()

        assert torch.allclose(y_got, y_ref, atol=1e-6), f"Is={Is} max diff {(y_got - y_ref).abs().max()}"
        assert len(seen_rows) == 1
        assert set(seen_rows[0].tolist()) == set((rows * 10 + pos).tolist())


def test_r3_causal_lens_layer_offload_prefetch_stream_lifecycle():
    """Verify ``_LayerOffload`` schedules async prefetch of layer ``i+1``, waits on the event + records stream
    on ``enter(i+1)``, and synchronizes + clears ``_prefetched`` on ``restore()``."""
    from contextlib import nullcontext
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cl = _load_script("causal_lens_mod", "scripts/checks/causal_lens.py")
    torch.manual_seed(113)
    cfg = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16,
    )
    lm = Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
    stack = lm.model
    events_log: list[str] = []

    class FakeStream:
        def __init__(self, device=None):
            self.device = device

        def wait_event(self, ev):
            events_log.append(f"wait:{ev.tag}")

        def synchronize(self):
            events_log.append("sync_prefetch")

    class FakeEvent:
        _n = 0

        def __init__(self):
            FakeEvent._n += 1
            self.tag = FakeEvent._n

        def record(self, s):
            events_log.append(f"record:{self.tag}")

    cur_stream = FakeStream("cpu")
    orig_to = torch.Tensor.to

    def _cpu_to(self, *a, **kw):
        if a and isinstance(a[0], (torch.device, str)) and str(a[0]).startswith("cuda"):
            a = ("cpu", *a[1:])
        return orig_to(self, *a, **kw)

    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.Stream", FakeStream), \
         patch("torch.cuda.Event", FakeEvent), \
         patch("torch.cuda.stream", side_effect=lambda s: nullcontext()), \
         patch("torch.cuda.current_stream", return_value=cur_stream), \
         patch.object(torch.Tensor, "pin_memory", lambda self: self), \
         patch.object(torch.Tensor, "record_stream", lambda self, s: events_log.append("record_stream")), \
         patch.object(torch.Tensor, "to", _cpu_to):
        mgr = cl._LayerOffload(lm, stack, "cuda:0", keep=1)
        try:
            assert isinstance(mgr.prefetch_stream, FakeStream)
            assert sorted(mgr.saved.keys()) == [1, 2, 3]
            # Layer 1 enters -> copies L1, prefetches L2
            mgr.enter(1)
            assert 2 in mgr._prefetched
            # Layer 1 exits, Layer 2 enters -> consumes prefetched L2 (wait_event + record_stream), prefetches L3
            mgr.exit(1)
            mgr.enter(2)
            assert 2 not in mgr._prefetched and 3 in mgr._prefetched
            assert any(e.startswith("wait:") for e in events_log)
            assert "record_stream" in events_log
            # Early restore while L3 is still prefetched must sync prefetch_stream and clear _prefetched
            mgr.restore()
            assert mgr.active is None and mgr._prefetched == {}
            assert "sync_prefetch" in events_log
        finally:
            mgr.remove()
            assert mgr.prefetch_stream is None and not mgr.hooks


# ---------------------------------------------------------------------------
# R3-Fix-1: Perf P2 #12 (experts.py: fp32 SM80+ grouped_mm + int rows + factor_values)
# ---------------------------------------------------------------------------


def test_r3_experts_int_rows_factor_values_and_fp32_grouped_mm_dispatch():
    from neuron_lens.models import experts as exp_mod

    torch.manual_seed(112)
    E, I, d = 4, 6, 8
    lay = _make_fake_sparse_layer(E, I, d, k=2, Is=2, seed=112)
    x = torch.randn(10, d)
    probs = torch.softmax(lay.mlp.gate(x), dim=-1)
    w, idx = probs.topk(2, dim=-1)
    mask = torch.tensor([False, True, False, True, True, False, True, False, True, False])
    row_idx = mask.nonzero(as_tuple=False).squeeze(1)

    r_bool = exp_mod.routed(lay.mlp, x, idx, w, rows=mask)
    r_int = exp_mod.routed(lay.mlp, x, idx, w, rows=row_idx)
    assert torch.equal(r_int.rows, r_bool.rows)
    assert torch.equal(r_int.expert, r_bool.expert)
    assert torch.equal(r_int.weight, r_bool.weight)
    assert torch.equal(r_int.gate, r_bool.gate)
    assert torch.equal(r_int.act, r_bool.act)

    # factor_values matches factors bit-for-bit
    cols_f, cg_f, cu_f = exp_mod.factors(r_bool, None, lay.mlp.experts.act_fn)
    cg_v, cu_v = exp_mod.factor_values(r_bool.gate, r_bool.act, r_bool.weight, lay.mlp.experts.act_fn)
    assert torch.equal(cols_f, r_bool.cols())
    assert torch.equal(cg_v, cg_f)
    assert torch.equal(cu_v, cu_f)

    # outputs() dispatches to F.grouped_mm for fp32 on SM80+ CUDA, falls back on SM75
    def _fake_grouped_mm(a, b, offs):
        outs = []
        prev = 0
        for e_i, end in enumerate(offs.tolist()):
            if end > prev:
                outs.append(a[prev:end] @ b[e_i])
            prev = end
        return torch.cat(outs, dim=0)

    ref_o = exp_mod.outputs(lay.mlp, r_bool.expert, r_bool.act, norms=False)
    ref_n = exp_mod.outputs(lay.mlp, r_bool.expert, r_bool.act, norms=True)
    calls = []

    def _spy_gmm(a, b, offs):
        calls.append(a.dtype)
        return _fake_grouped_mm(a, b, offs)

    with patch.object(torch.Tensor, "is_cuda", property(lambda self: True)), \
         patch("torch.cuda.get_device_capability", return_value=(8, 0)), \
         patch.object(exp_mod.F, "grouped_mm", side_effect=_spy_gmm):
        got_o = exp_mod.outputs(lay.mlp, r_bool.expert, r_bool.act, norms=False)
        got_n = exp_mod.outputs(lay.mlp, r_bool.expert, r_bool.act, norms=True)
    assert calls == [torch.float32, torch.float32]
    assert torch.allclose(got_o, ref_o, atol=1e-6)
    assert torch.allclose(got_n, ref_n, atol=1e-6)

    calls.clear()
    with patch.object(torch.Tensor, "is_cuda", property(lambda self: True)), \
         patch("torch.cuda.get_device_capability", return_value=(7, 5)), \
         patch.object(exp_mod.F, "grouped_mm", side_effect=_spy_gmm):
        got_sm75 = exp_mod.outputs(lay.mlp, r_bool.expert, r_bool.act, norms=True)
    assert calls == []
    assert torch.allclose(got_sm75, ref_n, atol=1e-6)


# ---------------------------------------------------------------------------
# R5-Fix-1: Perf P1 #6 (activations.py shared_dn heads+qk), Perf P2 #11 (sparse_drivers),
#           Correctness P1 #4 (catalog_queue.sh upload gated on model_ok)
# ---------------------------------------------------------------------------


def test_r5_activations_shared_dn_heads_qk_parity_and_no_leak():
    """Perf P1 #6: when both ``heads`` and ``qk`` run on a standard DeltaNet layer of ``Qwen3_5TextModel``,
    ``shared_dn`` shares one pre-computation with <1e-5 parity, zero ``qk_neurons.sides`` recomputation in
    ``mode='main'``, clean fallback in ``first``/``skip``, and zero VRAM leak."""
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
    from relp.layers import delta_pattern
    from neuron_lens.units import qk as qk_neurons

    act_mod = _load_script("activations_mod_r5", "scripts/pipeline/activations.py")
    torch.manual_seed(506)
    cfg = Qwen3_5TextConfig(
        vocab_size=48, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"],
    )
    model = Qwen3_5TextModel(cfg).float().eval()
    la = model.layers[0].linear_attn
    B, T = 2, 20
    x = torch.randn(B, T, 32)

    # 1. Direct helper parity vs delta_pattern + qk_neurons.sides
    with torch.inference_mode():
        ref_p = delta_pattern(la, x, need_gate=True)
        ref_s = qk_neurons.sides(la, x)
        got_p, prep = act_mod._delta_pattern_and_qk_prep(la, x)
        got_s = act_mod._qk_sides_from_prep(prep)

    assert (got_p.A - ref_p.A).abs().max().item() < 1e-5
    assert (got_p.c - ref_p.c).abs().max().item() < 1e-5
    assert (got_p.q0 - ref_p.q0).abs().max().item() < 1e-5
    assert (got_p.k0 - ref_p.k0).abs().max().item() < 1e-5
    assert (got_p.gate - ref_p.gate).abs().max().item() < 1e-5
    for k in ("key", "read", "beta", "qc"):
        assert (got_s[k] - ref_s[k]).abs().max().item() < 1e-5, k

    # 2. _publish_dn_set includes (0, "qk") ONLY for DeltaNet layers in qk spec
    geo = [SimpleNamespace(deltanet=True, q_heads=4, kv_heads=2, kd=8, head_dim=8),
           SimpleNamespace(deltanet=False, q_heads=2, kv_heads=2, kd=16, head_dim=16)]
    specs = {"mlp": ([0, 1], None, True), "qk": ([0], None, False)}
    pub = act_mod._publish_dn_set(["mlp", "qk"], specs, geo)
    assert pub == {(0, "qk")}

    # 3. Full hooked forward pass: heads (delta) + qk sharing shared_dn vs standalone, zero leak!
    W = 16  # 2 key heads * 8 dk
    shared_dn = {}
    qk_shared_acts, qk_shared_gates = [], []
    qk_ref_acts, qk_ref_gates = [], []

    def _make_delta_col(stashed_dict, pub_set):
        return SimpleNamespace(
            mode="main",
            geo=geo,
            ctx={"qv": torch.ones(B, T), "kv": torch.ones(B, T), "inv_rho": torch.ones(B, T)},
            seg={
                "q": torch.zeros(2, 4, 8), "q_r": torch.zeros(2, 4), "q_m": torch.zeros(2, 4, 8, 8),
                "k_r": torch.zeros(2, 2), "k_m": torch.zeros(2, 2, 8, 8),
                "sig": torch.zeros(2, la.conv_dim), "og": torch.zeros(2, 4, 8),
                "a_sign": torch.zeros(2, 4), "qk_sign": torch.zeros(2, 4),
            },
            shared_dn=stashed_dict,
            publish_dn=pub_set,
            attention=lambda l, a, out, inplace_a=False: None,
        )

    def _make_qk_col(stashed_dict, acts_out, gates_out):
        c = SimpleNamespace(
            f=2 * W,
            mode="main",
            shared_dn=stashed_dict,
            stash={},
        )
        c.neuron = lambda l, a: (acts_out.append(a.clone()), gates_out.append(c.stash.pop(("gate", l), None)))
        return c

    d_shared = _make_delta_col(shared_dn, pub)
    d_ref = _make_delta_col(None, set())
    q_shared = _make_qk_col(shared_dn, qk_shared_acts, qk_shared_gates)
    q_ref = _make_qk_col(None, qk_ref_acts, qk_ref_gates)

    with patch.object(act_mod.qk_neurons, "width", return_value=W):
        # Standalone reference pass
        h_d_ref = la.register_forward_hook(
            lambda m, a, kw, o: act_mod.Collector.delta(d_ref, 0, m, a[0] if a else kw["hidden_states"], o),
            with_kwargs=True,
        )
        h_q_ref = act_mod.Collector.qk_hooks(q_ref, 0, model.layers[0])
        try:
            with torch.inference_mode():
                la(x)
        finally:
            h_d_ref.remove()
            h_q_ref.remove()

        # Shared pass: qk_neurons.sides MUST NOT be called in mode="main"!
        h_d_sh = la.register_forward_hook(
            lambda m, a, kw, o: act_mod.Collector.delta(d_shared, 0, m, a[0] if a else kw["hidden_states"], o),
            with_kwargs=True,
        )
        h_q_sh = act_mod.Collector.qk_hooks(q_shared, 0, model.layers[0])
        try:
            with patch.object(act_mod.qk_neurons, "sides", side_effect=AssertionError("should reuse shared_dn")), \
                 torch.inference_mode():
                la(x)
            assert shared_dn == {}  # popped immediately on layer 0 — ZERO VRAM leak!
            for k in d_ref.seg:
                assert (d_shared.seg[k] - d_ref.seg[k]).abs().max().item() < 1e-5, k
            assert (qk_shared_acts[0] - qk_ref_acts[0]).abs().max().item() < 1e-5
            assert (qk_shared_gates[0] - qk_ref_gates[0]).abs().max().item() < 1e-5

            # When qk is in mode="skip", it still pops and frees shared_dn so nothing leaks across layers
            q_shared.mode = "skip"
            with torch.inference_mode():
                la(x)
            assert shared_dn == {}

            # In mode="first" (or when delta is in mode="skip"), qk cleanly falls back to qk_neurons.sides
            d_shared.mode = "skip"
            q_shared.mode = "main"
            fb_calls = []
            orig_sides = act_mod.qk_neurons.sides
            with patch.object(act_mod.qk_neurons, "sides", side_effect=lambda m, x_: (fb_calls.append(1), orig_sides(m, x_))[1]), \
                 torch.inference_mode():
                la(x)
            assert fb_calls == [1]
        finally:
            h_d_sh.remove()
            h_q_sh.remove()


def test_r5_drivers_sparse_drivers_at_parity_and_catalog_queue_upload_gate():
    """Perf P2 #11 (``sparse_drivers`` indexed ``at`` scatter) + Correctness P1 #4 (``upload_all`` gated on ``model_ok``)."""
    from neuron_lens.models import experts as exp_mod

    drv = _load_script("drivers_mod_r5", "scripts/pipeline/drivers.py")
    torch.manual_seed(511)
    D, B, Tp, E, I, d = 3, 4, 7, 6, 8, 12

    for Is in (4, 0):
        lay = _make_fake_sparse_layer(E, I, d, k=2, Is=Is, seed=511 + Is)
        x = torch.randn(D * B, Tp, d)
        got_r = {}
        tap = exp_mod.Tap(lay.mlp, lambda r: got_r.__setitem__("r", r))
        try:
            with torch.inference_mode():
                lay.mlp(x)
        finally:
            tap.remove()
        r = got_r["r"]
        got = drv.sparse_drivers(r, D, B)
        ref = drv.pole_drivers(r.dense().view(D, B, Tp, r.width))
        assert torch.allclose(got["at"], ref["at"], atol=1e-6), f"Is={Is} at"
        assert torch.allclose(got["sum"], ref["sum"], atol=1e-6), f"Is={Is} sum"

        # Empty t == 0 mask edge case (no routed pairs at position 0)
        keep_nz = (r.rows % Tp) != 0
        r_no_at0 = exp_mod.Routed(
            r.rows[keep_nz], r.expert[keep_nz], r.weight[keep_nz],
            None if r.gate is None else r.gate[keep_nz], r.act[keep_nz],
            r.shared, r.shared_gate, r.shared_weight, r.n, r.E, r.I,
        )
        got_empty = drv.sparse_drivers(r_no_at0, D, B)
        assert (got_empty["at"][:, :E * I] == 0).all()

    # Correctness P1 #4: upload_all must be gated on model_ok=1
    cat_sh = Path("scripts/ops/catalog_queue.sh").read_text()
    assert 'if [ "$UPLOAD" = 1 ] && [ "$model_ok" = 1 ]; then' in cat_sh
    subprocess.run(["bash", "-n", "scripts/ops/catalog_queue.sh"], check=True)


# ---------------------------------------------------------------------------
# R6-Fix-1: Perf P0 #2 (drivers SharedLinearScratch + catalog_queue),
#           Perf P1 #4 & #5 (activations --mlp-layers, inplace int64 past, chunked _neuron_layer, worker cap)
# ---------------------------------------------------------------------------


def test_r6_drivers_shared_linear_scratch_parity_and_vram():
    """Perf P0 #2: ``SharedLinearScratch`` shares ONE ``[D·B, ...]`` conv/recurrent scratch tensor across all
    DeltaNet layers of the same shape, matches full replicated cache to <1e-6 on tiny ``Qwen3_5TextModel``
    (across multiple full batches, tail batch, and early ``_Stop``) and on ``SproutCache``."""
    import copy
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    drv = _load_script("drivers_mod_r6", "scripts/pipeline/drivers.py")
    torch.manual_seed(602)
    cfg = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=24, intermediate_size=36, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=6,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=6, linear_value_head_dim=6,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention"],
    )
    model = Qwen3_5TextModel(cfg).float().eval()
    D, AT_l, SUF_l, B = 2, 6, 5, 4
    prefix_ids = torch.randint(0, 64, (D, AT_l))

    with torch.inference_mode():
        prefix = model(input_ids=prefix_ids, use_cache=True).past_key_values

        # Full replicated reference cache (allocates 3x [D*B, ...] DeltaNet states)
        ref_cache = copy.deepcopy(prefix)
        drv.repeat(ref_cache, B, skip_linear=False)
        ref_snap = drv.snapshot_cache(ref_cache, prefix)

        # Shared single-scratch cache (allocates ONLY 1x [D*B, ...] conv + 1x [D*B, ...] rec across all 3 DeltaNet layers!)
        opt_cache = copy.deepcopy(prefix)
        drv.repeat(opt_cache, B, skip_linear=True)
        opt_snap = drv.snapshot_cache(opt_cache, prefix)
        scratch = drv.SharedLinearScratch(opt_cache, prefix, B).attach(model)
        try:
            for l in (0, 1, 3):
                assert opt_cache.layers[l].conv_states[0] is None
                assert opt_cache.layers[l].recurrent_states[0] is None
            for step in range(3):
                suf = torch.randint(0, 64, (D * B, SUF_l))
                drv.restore_cache(ref_cache, ref_snap, B, skip_linear=False)
                y_ref = model(input_ids=suf, past_key_values=ref_cache, use_cache=True).last_hidden_state.clone()

                drv.restore_cache(opt_cache, opt_snap, B, skip_linear=True)
                y_opt = model(input_ids=suf, past_key_values=opt_cache, use_cache=True).last_hidden_state.clone()

                max_diff = (y_opt - y_ref).abs().max().item()
                assert max_diff < 1e-6, f"step {step} diff {max_diff}"
                # Only ONE shared scratch tensor per state kind across all 3 DeltaNet layers!
                assert len(scratch._conv) == 1 and len(scratch._rec) == 1
                # All layer cache refs cleared after forward!
                for l in (0, 1, 3):
                    assert opt_cache.layers[l].conv_states[0] is None
                    assert opt_cache.layers[l].recurrent_states[0] is None

            # Early _Stop halt leaves all cache refs cleared via clear_cache_refs()
            class _Halt(Exception):
                pass

            h_stop = model.layers[1].register_forward_hook(lambda *_: (_ for _ in ()).throw(_Halt()))
            try:
                drv.restore_cache(opt_cache, opt_snap, B, skip_linear=True)
                try:
                    model(input_ids=suf, past_key_values=opt_cache, use_cache=True)
                except _Halt:
                    scratch.clear_cache_refs()
                for l in (0, 1, 3):
                    assert opt_cache.layers[l].conv_states[0] is None
                    assert opt_cache.layers[l].recurrent_states[0] is None
            finally:
                h_stop.remove()
        finally:
            scratch.remove()

        # Tail batch (B_tail = 2 < B) exact parity
        B_tail = 2
        suf_tail = torch.randint(0, 64, (D * B_tail, SUF_l))
        ref_tail = copy.deepcopy(prefix)
        drv.repeat(ref_tail, B_tail, skip_linear=False)
        y_tail_ref = model(input_ids=suf_tail, past_key_values=ref_tail, use_cache=True).last_hidden_state.clone()

        opt_tail = copy.deepcopy(prefix)
        drv.repeat(opt_tail, B_tail, skip_linear=True)
        tail_scratch = drv.SharedLinearScratch(opt_tail, prefix, B_tail).attach(model)
        try:
            y_tail_opt = model(input_ids=suf_tail, past_key_values=opt_tail, use_cache=True).last_hidden_state.clone()
            assert (y_tail_opt - y_tail_ref).abs().max().item() < 1e-6
            assert len(tail_scratch._conv) == 1 and len(tail_scratch._rec) == 1
        finally:
            tail_scratch.remove()

    # SproutCache parity with SharedLinearScratch on tiny Sprout bGDN+bTGA
    tiny_lm = _load_script("test_sprout_r6_w2", "tests/test_sprout.py").tiny_lm
    sp = tiny_lm(bilinear=True, seed=62).model
    sp_pre_ids = torch.randint(0, 48, (2, 6))
    sp_suf_ids = torch.randint(0, 48, (2 * 3, 5))
    with torch.inference_mode():
        sp_prefix = sp(input_ids=sp_pre_ids, use_cache=True).past_key_values
        sp_ref = copy.deepcopy(sp_prefix)
        drv.repeat(sp_ref, 3, skip_linear=False)
        sp_ref_snap = drv.snapshot_cache(sp_ref, sp_prefix)
        drv.restore_cache(sp_ref, sp_ref_snap, 3, skip_linear=False)
        y_sp_ref = sp(input_ids=sp_suf_ids, past_key_values=sp_ref, use_cache=True).last_hidden_state.clone()

        sp_opt = copy.deepcopy(sp_prefix)
        drv.repeat(sp_opt, 3, skip_linear=True)
        sp_opt_snap = drv.snapshot_cache(sp_opt, sp_prefix)
        sp_scratch = drv.SharedLinearScratch(sp_opt, sp_prefix, 3).attach(sp)
        try:
            drv.restore_cache(sp_opt, sp_opt_snap, 3, skip_linear=True)
            y_sp_opt = sp(input_ids=sp_suf_ids, past_key_values=sp_opt, use_cache=True).last_hidden_state.clone()
            assert (y_sp_opt - y_sp_ref).abs().max().item() < 1e-6
            assert len(sp_scratch._conv) == 1 and len(sp_scratch._rec) == 1
            assert all(s is None for s in sp_opt.recurrent_states)
        finally:
            sp_scratch.remove()


def test_r6_catalog_queue_drivers_batch_groups_and_mlp_layers():
    """Perf P0 #2 & P1 #4 in ``scripts/ops/catalog_queue.sh``:
    - ``drivers_groups_plan`` gives 1 pass on 30B-A3B and 2 passes on 35B-A3B on 80 GB GPUs.
    - ``DRIVERS_BATCH`` raises to 32 on >= 70 GB GPUs for sparse DeltaNet models (35B-A3B) and 30B-A3B.
    - Sparse group 0 fuses ``mlp`` + ``extra_sites`` via ``--mlp-layers`` with no separate 5th pass."""
    script = Path("scripts/ops/catalog_queue.sh").read_text()
    start = script.index("drivers_groups_plan() {")
    end = script.index("\ndl_model() {", start)
    fn_src = script[start:end]

    def _run_dgp(n, mlp_w, sparse, has_dn, layer_mb, non_layer_mb, vram_gb):
        cmd = f"{fn_src}\ndrivers_groups_plan {n} {mlp_w} {sparse} {has_dn} {layer_mb} {non_layer_mb} {vram_gb}\n"
        return int(subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True).stdout.strip())

    # Qwen3-30B-A3B on 80 GB H100: 1 pass (48 layers)!
    assert _run_dgp(48, 98304, 1, 0, 57000, 1200, 80) == 48
    # Qwen3.5-35B-A3B on 80 GB H100: 2 passes (20 layers/group)!
    assert _run_dgp(40, 131584, 1, 1, 66500, 2000, 80) == 20
    # OLMoE-1B-7B on 80 GB H100: 1 pass (16 layers)
    assert _run_dgp(16, 65536, 1, 0, 13000, 500, 80) == 16
    # 35B-A3B on 141 GB H200: 1 pass (40 layers)
    assert _run_dgp(40, 131584, 1, 1, 66500, 2000, 141) == 40
    # Dense Qwen3-8B: 1 pass (36 layers)
    assert _run_dgp(36, 12288, 0, 0, 14000, 2400, 80) == 36

    # Verify DRIVERS_BATCH selection directly from catalog_queue.sh
    b_start = script.index('    if [ -n "$DRIVERS_BATCH_USER" ]; then')
    b_end = script.index('    if [ -n "$FIRINGS_BATCH_USER" ]; then', b_start)
    batch_src = script[b_start:b_end]

    def _run_db(vram_gb, has_dn, sparse, n, d, qk):
        cmd = (f'DRIVERS_BATCH_USER="" VRAM_GB={vram_gb} has_dn={has_dn} sparse={sparse} '
               f'n={n} d={d} qk={qk}\n{batch_src}\necho "$DRIVERS_BATCH"\n')
        return int(subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True).stdout.strip())

    assert _run_db(80, 1, 1, 40, 2048, 1) == 32   # 35B-A3B on 80 GB: 8 -> 32!
    assert _run_db(80, 0, 1, 48, 2048, 0) == 32   # 30B-A3B on 80 GB: 16 -> 32!
    assert _run_db(48, 1, 1, 40, 2048, 1) == 8    # 35B-A3B on 48 GB stays 8
    assert _run_db(80, 0, 0, 64, 5120, 0) == 16   # Qwen3-32B on 80 GB stays 16
    assert _run_db(80, 0, 0, 36, 4096, 0) == 128  # Qwen3-8B on 80 GB stays 128

    # Verify sparse group 0 uses --mlp-layers and drivers loop uses drivers_groups
    assert '--site "$sites_csv" --mlp-layers "$g"' in script
    assert 'for g in "${drivers_groups[@]}"; do' in script
    subprocess.run(["bash", "-n", "scripts/ops/catalog_queue.sh"], check=True)


def test_r6_activations_mlp_layers_inplace_past_chunked_tables_and_worker_cap(tmp_path, monkeypatch):
    """Perf P1 #4 & #5 in ``scripts/pipeline/activations.py``:
    1. ``_past_inplace_i64`` matches ``past(c.double())`` bit-for-bit.
    2. Chunked ``_neuron_layer`` (forced to ``POLE_CHUNK=3``) matches unchunked reference bit-for-bit on all columns.
    3. ``_cap_table_workers`` safely caps wide MoE (35B-A3B) workers on 64-128 GB/GPU hosts without throttling 8B.
    4. ``--mlp-layers`` scopes only ``mlp`` while ``ov``/``qk``/``k``/``q`` cover all layers."""
    import pyarrow.parquet as pq

    act_mod = _load_script("activations_mod_r6_w2", "scripts/pipeline/activations.py")

    # 1. _past_inplace_i64 exact parity vs past()
    g = torch.Generator().manual_seed(605)
    cnt = torch.randint(0, 500, (act_mod.NB, 37), dtype=torch.int32, generator=g)
    ref_p = act_mod.past(cnt.double())
    buf = cnt.to(torch.int64).clone()
    got_p = act_mod._past_inplace_i64(buf)
    assert got_p.dtype == torch.int64
    assert torch.equal(got_p.double(), ref_p)

    # 2. _cap_table_workers RAM bounds
    assert act_mod._cap_table_workers(16, 10, 131584, 2, avail_bytes=64 * 2**30) == 4
    assert act_mod._cap_table_workers(16, 10, 131584, 2, avail_bytes=128 * 2**30) == 9
    assert act_mod._cap_table_workers(16, 10, 131584, 2, avail_bytes=16 * 2**30) == 1
    assert act_mod._cap_table_workers(16, 36, 12288, 2, avail_bytes=64 * 2**30) == 16
    assert act_mod._cap_table_workers(1, 10, 131584, 2, avail_bytes=128 * 2**30) == 1

    # 3. _neuron_layer chunked (POLE_CHUNK=3) vs unchunked (POLE_CHUNK=1000) bit-for-bit parity
    class _FakeTok:
        def __init__(self, n=32):
            self._t = [f"tok{i}" for i in range(n)]

        def decode(self, ids):
            return "".join(self._t[i] for i in ids)

        def batch_decode(self, seqs):
            return [self.decode(s) for s in seqs]

    tok = _FakeTok()
    S, f, K, n_docs, doc_len = 2, 10, act_mod.TOP, 12, 20
    flat = torch.randint(0, 32, (n_docs * doc_len,), dtype=torch.int32, generator=g)
    start = torch.arange(0, (n_docs + 1) * doc_len, doc_len, dtype=torch.int64)
    count_t = torch.randint(0, 20, (S, 1, 2, act_mod.NB, f), dtype=torch.int32, generator=g)
    n_t = count_t[:, 0, :, :, 0].sum((-1, -2)).to(torch.int64)
    val_t = torch.rand(1, 2, K, f, generator=g).sort(dim=2, descending=True).values
    val_t[0, 1, -4:, 3] = -torch.inf  # padded tail
    doc_t = torch.randint(0, n_docs, (1, 2, K, f), dtype=torch.int32, generator=g)
    pos_t = torch.randint(1, doc_len, (1, 2, K, f), dtype=torch.int16, generator=g)
    gate_t = torch.randn(1, 2, K, f, generator=g)
    saved = {
        "meta": {"model": "test/r6-chunk", "layers": [0, 0]},
        "tokens": flat,
        "doc_start": start,
        "state": {
            "total": {
                "n": n_t,
                "count": count_t,
                "sum": torch.randn(S, 1, f, dtype=torch.float64, generator=g),
                "sumsq": torch.rand(S, 1, f, dtype=torch.float64, generator=g) * 10.0 + 5.0,
            },
            "top": {"val": val_t, "doc": doc_t, "pos": pos_t, "gate": gate_t},
            "extra": {
                "first_val": torch.rand(1, 2, act_mod.FIRST_K, f, generator=g),
                "first_tok": torch.randint(0, 32, (1, 2, act_mod.FIRST_K, f), dtype=torch.int32, generator=g),
                "first_chat": torch.randn(1, f, generator=g),
            },
        },
    }
    monkeypatch.setattr(act_mod, "SLICES", ("s0", "s1"))
    monkeypatch.setattr(act_mod, "MODEL", "test/r6-chunk")
    monkeypatch.setattr(act_mod, "tokenizer", lambda m=None: tok)
    monkeypatch.setattr(act_mod, "vocab", lambda m=None: tok._t)
    monkeypatch.setattr(act_mod.geometry, "layout", lambda m: [SimpleNamespace(gated=False, deltanet=False, gate_act="silu")])
    monkeypatch.setattr(act_mod, "site_signs", lambda m, s: (1, -1))
    monkeypatch.setattr(act_mod.ngrams, "format_layer", lambda *a: ([""] * (2 * f), np.zeros(2 * f, np.float32), np.zeros(2 * f, np.float32)))
    monkeypatch.setattr(act_mod, "neuron_keys", lambda l, fw, site="mlp": {"unit": __import__("pyarrow").array(list(range(2 * fw)))})

    out_paths = []
    monkeypatch.setattr(act_mod, "neuron_table", lambda kind, l, site="mlp": out_paths[-1])

    tables = []
    for chunk_sz in (1000, 3):
        p_out = tmp_path / f"acts_c{chunk_sz}.parquet"
        out_paths.append(p_out)
        monkeypatch.setattr(act_mod, "POLE_CHUNK", chunk_sz)
        act_mod._SAVED.clear()
        act_mod._SAVED["s"] = saved
        act_mod._SAVED["ng"] = {"per_layer": [None], "corp": None, "total": 1, "v_stride": 32}
        act_mod._SAVED["vocab"] = tok._t
        act_mod._SAVED["vocab_repr"] = [repr(x) for x in tok._t]
        try:
            act_mod._neuron_layer(0)
        finally:
            act_mod._SAVED.clear()
        tables.append(pq.read_table(p_out))
    import pyarrow as pa
    assert tables[0].column_names == tables[1].column_names
    for cname in tables[0].column_names:
        a_col, b_col = tables[0].column(cname).combine_chunks(), tables[1].column(cname).combine_chunks()
        if pa.types.is_fixed_size_list(a_col.type) and pa.types.is_floating(a_col.type.value_type):
            a_np = np.stack(a_col.to_numpy(zero_copy_only=False))
            b_np = np.stack(b_col.to_numpy(zero_copy_only=False))
            np.testing.assert_array_equal(a_np, b_np)
        elif pa.types.is_floating(a_col.type):
            np.testing.assert_array_equal(a_col.to_numpy(zero_copy_only=False), b_col.to_numpy(zero_copy_only=False))
        else:
            assert a_col.equals(b_col), cname

    # 4. --mlp-layers scopes mlp while keeping ov/qk on all layers
    monkeypatch.setattr(act_mod.registry, "text_config", lambda m: SimpleNamespace(num_hidden_layers=4, max_position_embeddings=128))
    monkeypatch.setattr(act_mod.ov_neurons, "layers", lambda m: [0, 1, 2, 3])
    monkeypatch.setattr(act_mod.qk_neurons, "layers", lambda m: [0, 2])
    monkeypatch.setattr(act_mod, "ACTS", tmp_path / "acts.pt")
    monkeypatch.setattr(act_mod, "SEQ", 128)
    # Pre-seed done state files for mlp L0-1, ov (all 4), qk (0, 2) so collect() short-circuits and verifies exact specs!
    docs_dummy = [(0, 0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])]
    torch.save({"stage": "done", "meta": {"model": "test/r6-chunk", "docs": 1, "seq_len": 128, "layers": [0, 1]}},
               tmp_path / "acts.pt")
    torch.save({"stage": "done", "meta": {"model": "test/r6-chunk", "docs": 1, "seq_len": 128, "site": "ov", "unit_layers": [0, 1, 2, 3]}},
               tmp_path / "acts-ov.pt")
    torch.save({"stage": "done", "meta": {"model": "test/r6-chunk", "docs": 1, "seq_len": 128, "site": "qk", "unit_layers": [0, 2]}},
               tmp_path / "acts-qk.pt")
    args = SimpleNamespace(device="cpu", layers=None, mlp_layers="0-1", site="mlp,ov,qk", batch_docs=4, save_minutes=10, docs=None)
    res = act_mod.collect(args, docs_dummy)
    assert set(res.keys()) == {"mlp", "ov", "qk"}
    assert res["mlp"]["meta"]["layers"] == [0, 1]
    assert res["ov"]["meta"]["unit_layers"] == [0, 1, 2, 3]
    assert res["qk"]["meta"]["unit_layers"] == [0, 2]


# ---------------------------------------------------------------------------
# R7-Fix-1: Perf P0 #2 (fit_bases H-chunking), Perf P0 #3 (ops work_gb + Gemma 4 PLE),
#           Perf P2 #7 (activations CPU h_out/e_out, post-flush reclaim, ACTS_BATCH=16, _neuron_layer closure)
# ---------------------------------------------------------------------------


def test_r7_fit_bases_head_chunking_bit_identical_and_vram_sizing(monkeypatch):
    """Perf P0 #2: ``_head_chunk_size`` sizes chunks from free CUDA VRAM and ``_fit_heads_chunked``
    matches unchunked ``kq_neurons.fit_heads`` bit-for-bit across full and split-mask fits."""
    fb = _load_script("fit_bases_mod_r7", "scripts/pipeline/fit_bases.py")

    # 1. VRAM chunk sizing formula
    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.mem_get_info", return_value=(40 * 2**30, 80 * 2**30)):
        # N=500000, hd=512 -> N*hd*12 = 3.072e9, 0.45*40GiB = 19.33e9 -> floor = 6
        assert fb._head_chunk_size(500_000, 32, 512, "cuda:0") == 6
        # Ample VRAM -> capped at min(H, 16)
        assert fb._head_chunk_size(50_000, 32, 64, "cuda:0") == 16
        assert fb._head_chunk_size(50_000, 8, 64, "cuda:0") == 8
    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.mem_get_info", return_value=(100 * 2**20, 80 * 2**30)):
        # Tight VRAM -> clamps to 1
        assert fb._head_chunk_size(500_000, 32, 512, "cuda:0") == 1
    assert fb._head_chunk_size(500_000, 32, 512, "cpu") == 16
    assert fb._head_chunk_size(500_000, 6, 512, "cpu") == 6

    # 2. Bit-identical output vs unchunked fit_heads (both full and partial-rotary split_mask)
    g = torch.Generator().manual_seed(702)
    N, H, hd = 240, 8, 8
    X = torch.randn(N, H, hd, generator=g).pow(3)  # heavy-tailed non-Gaussian for fast ICA convergence
    parity = torch.arange(N) % 2
    rot_mask = torch.tensor([True, True, False, False, True, True, False, False])

    orig_fit = fb.kq_neurons.fit_heads
    for fit_kw in ({}, {"split_mask": rot_mask, "split_name": "rotary"}):
        ref = orig_fit(X, parity, dev="cpu", **fit_kw)
        calls = []
        monkeypatch.setattr(fb, "_head_chunk_size", lambda n, h, d, dev: 3)
        monkeypatch.setattr(fb.kq_neurons, "fit_heads", lambda x_, p_, **kw: (calls.append(x_.shape[1]), orig_fit(x_, p_, **kw))[1])
        got = fb._fit_heads_chunked(X, parity, "cpu", **fit_kw)
        assert calls == [3, 3, 2]
        assert len(got) == len(ref) == H
        for h_i, (a, b) in enumerate(zip(got, ref)):
            assert set(a.keys()) == set(b.keys())
            assert a["rank"] == b["rank"] and a["iters"] == b["iters"]
            for k in ("live",):
                assert torch.equal(a[k], b[k]), f"head {h_i} key {k}"
            for k in ("filters", "patterns", "mean", "stability", "kurtosis", "skew"):
                assert torch.allclose(a[k], b[k], atol=1e-12, rtol=1e-12), f"head {h_i} key {k} max diff {(a[k] - b[k]).abs().max()}"
                assert torch.equal(a[k].float(), b[k].float()), f"head {h_i} fp32 {k} mismatch"
            if "rotary" in b:
                assert torch.equal(a["rotary"], b["rotary"])


def test_r7_ops_work_gb_formula_gemma4_ple_and_sparse_acts_batch():
    """Perf P0 #3 + P2 #7 in ``scripts/ops/{fit_queue,multi_gpu_queue,catalog_queue}.sh``:
    - Exact ``work_gb`` formula replaces hardcoded ``26/13`` in all 3 scripts.
    - Gemma 4 PLE (``vocab_size_per_layer_input * hidden_size_per_layer_input * L * bpe``) is included in
      ``non_layer_gb`` in ``fit_queue.sh`` and ``multi_gpu_queue.sh``.
    - ``ACTS_BATCH`` drops to ``16`` for ``sparse=1`` on ``< 100 GB`` GPUs in ``catalog_queue.sh``."""
    fit_sh = Path("scripts/ops/fit_queue.sh").read_text()
    mg_sh = Path("scripts/ops/multi_gpu_queue.sh").read_text()
    cat_sh = Path("scripts/ops/catalog_queue.sh").read_text()

    for name, src in (("fit_queue.sh", fit_sh), ("catalog_queue.sh", cat_sh)):
        assert "26.0 if d >= 5120 else 13.0" not in src, name
        assert "model_d >= 5120 ? 26 : 13" not in src, name
        assert "367.0 + 96.0" in src, name
    assert "vocab_size_per_layer_input" in fit_sh and "hidden_size_per_layer_input" in fit_sh
    assert "--offload {keep}" not in mg_sh  # multi_gpu_queue delegates exact offload to fit_queue.sh
    # Execute multi_gpu_queue.sh --all Python LPT block directly (catches missing imports on uncached models)
    mg_py = mg_sh[mg_sh.index("<<'EOF'\n") + 8:mg_sh.index("\nEOF\n)", mg_sh.index("<<'EOF'\n"))]
    mg_out = subprocess.check_output(["python", "-c", mg_py], text=True).strip().splitlines()
    assert len(mg_out) >= 45 and mg_out[0].startswith("Qwen/Qwen3.5-35B-A3B:")

    for path in ("scripts/ops/fit_queue.sh", "scripts/ops/multi_gpu_queue.sh", "scripts/ops/catalog_queue.sh"):
        subprocess.run(["bash", "-n", path], check=True)

    # Verify fit_queue.sh compute_offload() directly across Gemma 4 PLE, E4B, Pythia ungated, and BAR Sprout
    fq_co = fit_sh[fit_sh.index("compute_offload() {"):fit_sh.index("\nfit() {")]
    py_body = fq_co[fq_co.index("<<'EOF'\n") + 8:fq_co.index("\nEOF")]

    def _run_fq(cfg_repr: str, half_dt: str, vram: int) -> str:
        drv = (
            "import sys, torch\n"
            "from types import SimpleNamespace\n"
            "from neuron_lens.models import registry\n"
            f"cfg = {cfg_repr}\n"
            "registry.text_config = lambda m: cfg\n"
            f"registry.half_dtype = lambda tc: {half_dt}\n"
            f"sys.argv = ['t', 'test/model', 'main', '{vram}', '']\n"
            + py_body
        )
        return subprocess.check_output(["python", "-c", drv], text=True).strip()

    # Gemma 4 12B with PLE (6.0 GiB) on 48 GB -> 44; without PLE on 40 GB -> 39, on 48 GB -> "" (fits)
    assert _run_fq(
        "SimpleNamespace(num_hidden_layers=48, hidden_size=3840, intermediate_size=15360, vocab_size=262144, "
        "tie_word_embeddings=True, vocab_size_per_layer_input=262144, hidden_size_per_layer_input=256, "
        "use_parallel_residual=False, model_type='gemma4')", "torch.bfloat16", 48) == "44"
    assert _run_fq(
        "SimpleNamespace(num_hidden_layers=48, hidden_size=3840, intermediate_size=15360, vocab_size=262144, "
        "tie_word_embeddings=True, vocab_size_per_layer_input=262144, hidden_size_per_layer_input=0, "
        "use_parallel_residual=False, model_type='gemma4')", "torch.bfloat16", 40) == "39"
    assert _run_fq(
        "SimpleNamespace(num_hidden_layers=48, hidden_size=3840, intermediate_size=15360, vocab_size=262144, "
        "tie_word_embeddings=True, vocab_size_per_layer_input=262144, hidden_size_per_layer_input=0, "
        "use_parallel_residual=False, model_type='gemma4')", "torch.bfloat16", 48) == ""
    # Gemma 4 E4B on 24 GB -> offloads cleanly
    e4b_out = _run_fq(
        "SimpleNamespace(num_hidden_layers=42, hidden_size=2560, intermediate_size=10240, vocab_size=262144, "
        "tie_word_embeddings=True, vocab_size_per_layer_input=262144, hidden_size_per_layer_input=256, "
        "use_parallel_residual=False, model_type='gemma4')", "torch.bfloat16", 24)
    assert e4b_out.isdigit() and 0 < int(e4b_out) < 42
    # Pythia-6.9B (par_mult=2, bf16-tangent t_bytes=2, ungated mlp_mult=2): fits on 48 GB, offloads on 40 GB;
    # Pythia-12B (par_mult=2, t_bytes=2) fits on 80 GB and offloads to 0 on 48 GB.
    assert _run_fq(
        "SimpleNamespace(num_hidden_layers=32, hidden_size=4096, intermediate_size=16384, vocab_size=50432, "
        "tie_word_embeddings=False, use_parallel_residual=True, model_type='gpt_neox')", "torch.float16", 48) == ""
    assert _run_fq(
        "SimpleNamespace(num_hidden_layers=32, hidden_size=4096, intermediate_size=16384, vocab_size=50432, "
        "tie_word_embeddings=False, use_parallel_residual=True, model_type='gpt_neox')", "torch.float16", 40) == "14"
    assert _run_fq(
        "SimpleNamespace(num_hidden_layers=36, hidden_size=5120, intermediate_size=20480, vocab_size=50688, "
        "tie_word_embeddings=False, use_parallel_residual=True, model_type='gpt_neox')", "torch.float16", 80) == ""
    assert _run_fq(
        "SimpleNamespace(num_hidden_layers=36, hidden_size=5120, intermediate_size=20480, vocab_size=50688, "
        "tie_word_embeddings=False, use_parallel_residual=True, model_type='gpt_neox')", "torch.float16", 48) == "0"
    # BAR Sprout (routing_block_size=4 -> par_mult=7): wider hypothetical BAR model triggers BAR work_gb cleanly
    assert "routing_block_size" in fq_co and "mlp_mult" in fq_co

    # Verify catalog_queue.sh ACTS_BATCH drops to 16 for sparse=1 on < 100 GB GPUs
    a_start = cat_sh.index('    if [ -n "$ACTS_BATCH_USER" ]; then')
    a_end = cat_sh.index('    if [ -n "$DRIVERS_BATCH_USER" ]; then', a_start)
    acts_src = cat_sh[a_start:a_end]

    def _run_ab(vram_gb, sparse, n, d, layer_mb=10000, non_layer_mb=1000):
        cmd = (f'ACTS_BATCH_USER="" VRAM_GB={vram_gb} sparse={sparse} n={n} d={d} '
               f'layer_mb={layer_mb} non_layer_mb={non_layer_mb}\n{acts_src}\necho "$ACTS_BATCH"\n')
        return int(subprocess.check_output(["bash", "-c", cmd], text=True).strip())

    assert _run_ab(80, 1, 40, 2048) == 16    # 35B-A3B / 30B-A3B on 80 GB: 32 -> 16!
    assert _run_ab(48, 1, 40, 2048) == 16    # sparse on 48 GB: 16!
    assert _run_ab(141, 1, 40, 2048) == 64   # sparse on >= 100 GB H200: 64
    assert _run_ab(80, 0, 36, 4096) == 64    # dense 8B on 80 GB: 64
    assert _run_ab(80, 0, 28, 2560) == 128   # small dense on 80 GB: 128


def test_r7_activations_cpu_out_buffers_post_flush_reclaim_and_ngram_closure(tmp_path, monkeypatch):
    """Perf P2 #7 + ``_neuron_layer`` closure regression test:
    1. ``h_out`` and ``e_out`` stay on CPU; ``attention()`` / ``expert()`` skip ``_head_out`` /
       ``experts.outputs`` when no candidate beats the top threshold, and update identically when beaten.
    2. ``activations.py`` moves ``top`` to CPU and clears ``seg`` right after ``flush_top()`` before ``first``.
    3. ``_neuron_layer`` with real non-empty ``ngrams.mine_pass`` + ``ngrams.format_layer`` decodes valid
       vocab IDs cleanly without closure shadowing from ``for k, v in acc.items()``."""
    import pyarrow.parquet as pq
    from neuron_lens.models import experts as exp_mod

    act_mod = _load_script("activations_mod_r7", "scripts/pipeline/activations.py")

    # 1. Source check: post-flush CPU offload & seg clear happen BEFORE the first-position pass
    src = Path("scripts/pipeline/activations.py").read_text()
    pos_reclaim = src.index('cols[s].seg.clear()')
    pos_first = src.index('c.mode = "first"')
    assert pos_reclaim < pos_first
    assert '_CPU_TOP = ("h_out", "e_out")' in src

    # 2. attention() skips _head_out when no batch doc beats top-TOP, and updates h_out when beaten
    torch.manual_seed(707)
    B, T, H, hd, d = 2, 20, 2, 4, 8
    head_out_calls = []
    col = SimpleNamespace(
        dev=torch.device("cpu"),
        mode="main",
        heads=True,
        H=H,
        d=d,
        edges=act_mod.EDGES,
        geo=[SimpleNamespace(q_heads=H, head_dim=hd)],
        gram=[torch.eye(hd).unsqueeze(0).expand(H, -1, -1).clone()],
        layers=[SimpleNamespace()],
        stash={},
        ctx={},
        seg={
            "n": torch.zeros((), dtype=torch.int32),
            "h_n": torch.zeros((), dtype=torch.int32),
            "n_q": torch.zeros(()), "n_k": torch.zeros(()),
            "pairs": torch.zeros(64), "occ": torch.zeros(64),
            "h_sum": torch.zeros(1, H), "h_sumsq": torch.zeros(1, H),
            "h_count": torch.zeros(1, act_mod.NB, H, dtype=torch.int32),
            "sink": torch.zeros(1, H), "self": torch.zeros(1, H), "prev": torch.zeros(1, H),
            "recv": torch.zeros(1, H, 64), "offset": torch.zeros(1, H, act_mod.SEQ),
        },
        top={
            "h_val": torch.full((1, H, act_mod.TOP), 100.0),  # already very high threshold!
            "h_doc": torch.zeros((1, H, act_mod.TOP), dtype=torch.int32),
            "h_pos": torch.zeros((1, H, act_mod.TOP), dtype=torch.int16),
            "h_src": torch.zeros((1, H, act_mod.TOP), dtype=torch.int16),
            "h_out": torch.zeros((1, H, act_mod.TOP, d), dtype=torch.float16),
        },
    )
    col._head_out = lambda l, zh_sel: (head_out_calls.append(l), torch.ones(H, zh_sel.shape[0], d))[1]
    ids = torch.randint(0, 64, (B, T))
    mask = torch.ones(B, T, dtype=torch.long)
    act_mod.Collector.batch(col, ids, mask, torch.tensor([1, 2], dtype=torch.int32), all_full=True)
    col.stash[0] = torch.randn(B, T, H * hd) * 0.1  # norm << 100.0 -> will NOT beat threshold
    attn_w = torch.softmax(torch.randn(B, H, T, T), dim=-1)
    with patch.object(act_mod.projections, "attn_scale", return_value=None):
        act_mod.Collector.attention(col, 0, attn_w, None)
    assert head_out_calls == []  # skipped _head_out completely!
    # Now lower threshold so new batch DOES beat top-TOP -> _head_out is called and CPU h_out updated
    col.top["h_val"].fill_(-torch.inf)
    col.stash[0] = torch.randn(B, T, H * hd)
    with patch.object(act_mod.projections, "attn_scale", return_value=None):
        act_mod.Collector.attention(col, 0, attn_w, None)
    assert head_out_calls == [0]
    assert col.top["h_out"].device.type == "cpu"
    assert (col.top["h_out"][0, :, :B] == 1.0).all()

    # 3. expert() skips experts.outputs(norms=False) when no expert beats top-TYPICAL
    E, I = 4, 6
    lay = _make_fake_sparse_layer(E, I, d, k=2, Is=0, seed=708)
    ecol = SimpleNamespace(
        dev=torch.device("cpu"), mode="main", heads=True, E=E, I=I, d=d,
        edges=act_mod.EDGES, layers=[lay], ctx={},
        seg={
            "n": torch.zeros((), dtype=torch.int32), "h_n": torch.zeros((), dtype=torch.int32),
            "n_q": torch.zeros(()), "n_k": torch.zeros(()),
            "pairs": torch.zeros(64), "occ": torch.zeros(64),
            "e_n": torch.zeros(1, E, dtype=torch.int32), "e_w": torch.zeros(1, E),
            "e_cg": torch.zeros(1, E * I), "e_cu": torch.zeros(1, E * I),
            "e_sum": torch.zeros(1, E), "e_sumsq": torch.zeros(1, E),
            "e_count": torch.zeros(1, act_mod.NB, E, dtype=torch.int32),
        },
        top={
            "e_val": torch.full((1, E, act_mod.TOP), 1e6),
            "e_doc": torch.zeros((1, E, act_mod.TOP), dtype=torch.int32),
            "e_pos": torch.zeros((1, E, act_mod.TOP), dtype=torch.int16),
            "e_weight": torch.zeros((1, E, act_mod.TOP)),
            "e_out": torch.zeros((1, E, act_mod.TYPICAL, d), dtype=torch.float16),
        },
    )
    act_mod.Collector.batch(ecol, ids, mask, torch.tensor([1, 2], dtype=torch.int32), all_full=True)
    cap_r = {}
    tap = exp_mod.Tap(lay.mlp, lambda r: cap_r.__setitem__("r", r))
    try:
        with torch.inference_mode():
            lay.mlp(torch.randn(B, T, d))
    finally:
        tap.remove()
    out_full_calls = []
    orig_outputs = exp_mod.outputs
    with patch.object(act_mod.experts, "outputs", side_effect=lambda m, e_, a_, norms=False: (
            out_full_calls.append(norms), orig_outputs(m, e_, a_, norms=norms))[1]):
        act_mod.Collector.expert(ecol, 0, cap_r["r"], filtered=False)
    assert out_full_calls == [True]  # only norms=True called; vector projection skipped!

    # 4. _neuron_layer with REAL non-empty ng (ngrams.mine_pass + ngrams.format_layer) regression test!
    class _VocabTok:
        def __init__(self, n=32):
            self._t = [f"w{i}" for i in range(n)]

        def decode(self, ids):
            return "".join(self._t[i] for i in ids)

        def batch_decode(self, seqs):
            return [self.decode(s) for s in seqs]

    tok = _VocabTok(32)
    S, f, K, n_docs, doc_len = 2, 6, act_mod.TOP, 20, 16
    g = torch.Generator().manual_seed(709)
    # Build docs where motif [5, 6, 7] recurs at pos 6 of docs 0..7 so ngrams.mine_pass finds a real trigger!
    doc_rows = torch.randint(10, 30, (n_docs, doc_len), dtype=torch.int32, generator=g)
    for di in range(8):
        doc_rows[di, 4:7] = torch.tensor([5, 6, 7], dtype=torch.int32)
    flat = doc_rows.reshape(-1)
    start = torch.arange(0, (n_docs + 1) * doc_len, doc_len, dtype=torch.int64)
    count_t = torch.randint(1, 15, (S, 1, 2, act_mod.NB, f), dtype=torch.int32, generator=g)
    n_t = count_t[:, 0, :, :, 0].sum((-1, -2)).to(torch.int64)
    val_t = torch.full((1, 2, K, f), -torch.inf)
    doc_t = torch.zeros((1, 2, K, f), dtype=torch.int32)
    pos_t = torch.zeros((1, 2, K, f), dtype=torch.int16)
    gate_t = torch.ones((1, 2, K, f))
    for u in range(f):
        for j in range(8):
            val_t[0, 0, j, u] = 5.0 - 0.1 * j
            doc_t[0, 0, j, u] = j
            pos_t[0, 0, j, u] = 6  # fires on token 7 right after [5, 6]
    saved = {
        "meta": {"model": "test/r7-ng-closure", "layers": [0, 0]},
        "tokens": flat,
        "doc_start": start,
        "state": {
            "total": {
                "n": n_t,
                "count": count_t,
                "sum": torch.randn(S, 1, f, dtype=torch.float64, generator=g),
                "sumsq": torch.rand(S, 1, f, dtype=torch.float64, generator=g) * 10.0 + 5.0,
            },
            "top": {"val": val_t, "doc": doc_t, "pos": pos_t, "gate": gate_t},
            "extra": {
                "first_val": torch.rand(1, 2, act_mod.FIRST_K, f, generator=g),
                "first_tok": torch.randint(0, 32, (1, 2, act_mod.FIRST_K, f), dtype=torch.int32, generator=g),
                "first_chat": torch.randn(1, f, generator=g),
            },
        },
    }
    real_ng = ngrams.mine_pass(saved, [0], [(f, np.arange(f))], 32)
    p_out = tmp_path / "acts_r7_ng.parquet"
    monkeypatch.setattr(act_mod, "SLICES", ("s0", "s1"))
    monkeypatch.setattr(act_mod, "MODEL", "test/r7-ng-closure")
    monkeypatch.setattr(act_mod, "tokenizer", lambda m=None: tok)
    monkeypatch.setattr(act_mod, "vocab", lambda m=None: tok._t)
    monkeypatch.setattr(act_mod.geometry, "layout", lambda m: [SimpleNamespace(gated=False, deltanet=False, gate_act="silu")])
    monkeypatch.setattr(act_mod, "site_signs", lambda m, s: (1, -1))
    monkeypatch.setattr(act_mod, "neuron_keys", lambda l, fw, site="mlp": {"unit": __import__("pyarrow").array(list(range(2 * fw)))})
    monkeypatch.setattr(act_mod, "neuron_table", lambda kind, l, site="mlp": p_out)

    act_mod._SAVED.clear()
    act_mod._SAVED["s"] = saved
    act_mod._SAVED["ng"] = real_ng
    act_mod._SAVED["vocab"] = tok._t
    act_mod._SAVED["vocab_repr"] = [repr(x) for x in tok._t]
    try:
        act_mod._neuron_layer(0)
    finally:
        act_mod._SAVED.clear()

    tbl = pq.read_table(p_out)
    ng_strs = tbl.column("peak_ngrams").to_pylist()
    ng_modes = tbl.column("ngram_mode").to_numpy()
    ng_lifts = tbl.column("ngram_lift").to_numpy()
    # Every + pole (rows 0..f-1) must have a real non-empty formatted n-gram containing decoded vocab tokens!
    for u in range(f):
        assert ng_strs[u], f"unit {u} got empty peak_ngrams"
        assert "w7" in ng_strs[u] and ("w5" in ng_strs[u] or "w6" in ng_strs[u]), ng_strs[u]
        assert ng_modes[u] > 0.5 and ng_lifts[u] > 1.0


# ---------------------------------------------------------------------------
# Round 8 Wave 2: dynamic acts_groups_plan + uncapped fgroups_lpg, in-place
# softcap fp64 reduction + antisymmetric mean_z, dense bf16 layer_write_reads
# ---------------------------------------------------------------------------


def _run_acts_groups_plan(L, mlp_w, sparse, has_dn, layer_mb, non_layer_mb, vram_gb,
                          fnl_mb=None, sum_ov=0, sum_k=0, sum_q=0, sum_qk=0, gated=None):
    script = Path("scripts/ops/catalog_queue.sh").read_text()
    start = script.index("acts_groups_plan() {")
    end = script.index("\ndrivers_groups_plan() {", start)
    fn_src = script[start:end]
    fnl = non_layer_mb if fnl_mb is None else fnl_mb
    gt = has_dn if gated is None else gated
    cmd = (
        f"{fn_src}\n"
        f"acts_groups_plan {L} {mlp_w} {sparse} {has_dn} {layer_mb} {non_layer_mb} {vram_gb} "
        f"{fnl} {sum_ov} {sum_k} {sum_q} {sum_qk} {gt}\n"
    )
    out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True).stdout.strip()
    return out.split()


def test_r8_catalog_queue_acts_groups_plan_and_uncapped_fgroups():
    """Round 8 W2 #1:
    - ``acts_groups_plan`` dynamically packs sparse ``activations.py`` passes from VRAM + weight/collector sizes.
    - ``ram_plan`` drops the hardcoded ``min(5, ...)`` cap on sparse ``fgroups_lpg`` when host RAM is known
      (keeping 5 as unknown-RAM fallback) and balances groups cleanly across passes."""
    subprocess.run(["bash", "-n", "scripts/ops/catalog_queue.sh"], check=True)
    script = Path("scripts/ops/catalog_queue.sh").read_text()
    assert "acts_groups_plan" in script
    assert 'groups_of "$n" $(( (n + 3) / 4 ))' not in script

    def _assert_covers(groups, L):
        covered = []
        for g in groups:
            a, b = (int(x) for x in g.split("-"))
            assert 0 <= a <= b < L
            covered.extend(range(a, b + 1))
        assert covered == list(range(L)), f"bad coverage {groups} for L={L}"

    # Qwen3-30B-A3B exact skeleton stats (L=48, mlp_w=98304, layer_mb=57048, non_layer_mb=1187, fnl_mb=1187)
    q30 = (48, 98304, 1, 0, 57048, 1187, 1187, 196608, 24576, 196608, 0, 0)
    # Qwen3.5-35B-A3B exact skeleton stats (L=40, mlp_w=131584, layer_mb=64169, non_layer_mb=1940, fnl_mb=1940)
    q35 = (40, 131584, 1, 1, 64169, 1940, 1940, 163840, 5120, 40960, 61440, 1)
    # OLMoE-1B-7B (~13 GB)
    olmoe = (16, 65536, 1, 0, 13000, 400, 400, 32768, 32768, 32768, 0, 0)

    for vram in (24, 48, 80, 141, 192):
        for spec in (q30, q35, olmoe):
            L, mlp_w, sp, dn, lmb, nlmb, fnl, sov, sk, sq, sqk, gt = spec
            gs = _run_acts_groups_plan(L, mlp_w, sp, dn, lmb, nlmb, vram, fnl, sov, sk, sq, sqk, gt)
            _assert_covers(gs, L)

    # 30B-A3B: 1 pass on 80/141/192 GB H100/H200/B200; 4-group fallback when model exceeds 24/48 GB
    for vram in (80, 141, 192):
        L, mlp_w, sp, dn, lmb, nlmb, fnl, sov, sk, sq, sqk, gt = q30
        assert _run_acts_groups_plan(L, mlp_w, sp, dn, lmb, nlmb, vram, fnl, sov, sk, sq, sqk, gt) == ["0-47"]
    for vram in (24, 48):
        L, mlp_w, sp, dn, lmb, nlmb, fnl, sov, sk, sq, sqk, gt = q30
        assert len(_run_acts_groups_plan(L, mlp_w, sp, dn, lmb, nlmb, vram, fnl, sov, sk, sq, sqk, gt)) == 4

    # 35B-A3B: 2 passes on 80 GB H100 (gi=0 holds non-MLP collectors + MLP layers; gi=1 holds rest), 1 pass on 141/192 GB
    L, mlp_w, sp, dn, lmb, nlmb, fnl, sov, sk, sq, sqk, gt = q35
    g35_80 = _run_acts_groups_plan(L, mlp_w, sp, dn, lmb, nlmb, 80, fnl, sov, sk, sq, sqk, gt)
    assert len(g35_80) == 2
    g0_sz = int(g35_80[0].split("-")[1]) + 1
    g1_sz = int(g35_80[1].split("-")[1]) - int(g35_80[1].split("-")[0]) + 1
    assert g0_sz <= g1_sz  # gi=0 carries non-MLP collector overhead so holds <= gi=1 MLP layers
    for vram in (141, 192):
        assert _run_acts_groups_plan(L, mlp_w, sp, dn, lmb, nlmb, vram, fnl, sov, sk, sq, sqk, gt) == ["0-39"]

    # OLMoE-1B-7B fits in 1 pass even on 24 GB / 48 GB GPUs
    L, mlp_w, sp, dn, lmb, nlmb, fnl, sov, sk, sq, sqk, gt = olmoe
    for vram in (24, 48, 80):
        assert _run_acts_groups_plan(L, mlp_w, sp, dn, lmb, nlmb, vram, fnl, sov, sk, sq, sqk, gt) == ["0-15"]

    # Dense models always stay 1 pass
    assert _run_acts_groups_plan(36, 12288, 0, 0, 14000, 2400, 24) == ["0-35"]

    # Uncapped & balanced sparse fgroups_lpg in ram_plan
    _, fg_30_192, _ = _run_catalog_ram_plan(48, 2048, 98304, 1, 0, 57048, 1187, 80, 192, firings_non_layer_mb=1187)
    assert fg_30_192 == 10  # 5 balanced passes instead of 10!
    _, fg_30_128, _ = _run_catalog_ram_plan(48, 2048, 98304, 1, 0, 57048, 1187, 80, 128, firings_non_layer_mb=1187)
    assert fg_30_128 == 6   # 8 passes instead of 10!
    _, fg_35_192, _ = _run_catalog_ram_plan(40, 2048, 131584, 1, 1, 64169, 1940, 80, 192, firings_non_layer_mb=1940)
    assert fg_35_192 == 7   # 6 balanced passes instead of 8!
    _, fg_35_128, _ = _run_catalog_ram_plan(40, 2048, 131584, 1, 1, 64169, 1940, 80, 128, firings_non_layer_mb=1940)
    assert fg_35_128 == 4   # stays safely bounded at 128 GB/GPU
    # Unknown host RAM (0) preserves fallback of 5
    _, fg_30_unk, _ = _run_catalog_ram_plan(48, 2048, 98304, 1, 0, 57048, 1187, 80, 0, firings_non_layer_mb=1187)
    assert fg_30_unk == 5


def test_r8_softcap_inplace_fp64_reduction_and_antisymmetric_mean_z(monkeypatch):
    """Round 8 W2 #2:
    - ``reads_at_firings.mean_z`` eliminates full ``[chunk, V]`` fp64 copies via in-place softcap + direct
      fp64 reduction, halves moment work when ``antisymmetric=True`` with symmetric ``live``, and falls back
      to full moments when ``live`` is asymmetric.
    - ``readout.layer_reads`` eliminates full ``[chunk, V]`` fp64 copies for ``softcap is not None`` while
      preserving ``logits`` (when materialized) and exact parity against a naive fp64 reference."""
    import importlib.util
    from neuron_lens.units import readout as readout_mod

    spec = importlib.util.spec_from_file_location("reads_at_firings_r8", "scripts/checks/reads_at_firings.py")
    raf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(raf)

    def _naive_mean_z(vecs, table, tok, ok, perm, cap):
        live = torch.isfinite(vecs).all(1) & (vecs.float().norm(dim=1) > 0)
        vecs_c = torch.where(live[:, None], vecs, 0)
        sc = (vecs_c[live].float() @ table.float().T).double()
        if cap is not None:
            sc = torch.tanh(sc / cap) * cap
        mean = sc.mean(0).float()
        std = sc.var(0, unbiased=False).clamp_min(1e-12).sqrt().float()
        t = tok.clamp_min(0)
        n_ok = ok.sum(1)
        denom = n_ok.clamp_min(1)
        enough = n_ok >= raf.MIN_FIRINGS
        out = []
        for v, lv in ((vecs_c, live), (vecs_c[perm], live[perm])):
            g = torch.einsum("ckd,cd->ck", table[t].float(), v.float())
            if cap is not None:
                g = torch.tanh(g / cap) * cap
            stat = (((g - mean[t]) / std[t]) * ok).sum(1) / denom
            out.append(torch.where(enough & lv, stat, torch.nan))
        return out[0], out[1]

    g = torch.Generator().manual_seed(802)
    N_half, D, V, K = 32, 24, 96, 8
    N = 2 * N_half
    table = torch.randn(V, D, generator=g)
    tok = torch.randint(0, V, (N, K), generator=g)
    ok = torch.rand(N, K, generator=g) > 0.2
    ok[:, :4] = True
    perm = torch.cat([torch.randperm(N_half, generator=g), N_half + torch.randperm(N_half, generator=g)])

    # Force multi-chunk moment accumulation
    monkeypatch.setattr(raf, "CHUNK", 11)

    # 1a. General non-antisymmetric vectors with dead/NaN rows, softcap=30.0
    vecs_gen = torch.randn(N, D, generator=g) * 5.0
    vecs_gen[3] = 0.0
    vecs_gen[19, 0] = float("nan")
    rm, rn = _naive_mean_z(vecs_gen, table, tok, ok, perm, cap=30.0)
    gm, gn = raf.mean_z(vecs_gen, table, tok, ok, perm, cap=30.0, antisymmetric=False)
    assert torch.allclose(gm, rm, atol=1e-5, equal_nan=True)
    assert torch.allclose(gn, rn, atol=1e-5, equal_nan=True)

    # 1b. Antisymmetric vectors with symmetric live mask (cap=30.0 and cap=None)
    v_pos = torch.randn(N_half, D, generator=g) * 5.0
    v_pos[5] = 0.0
    v_pos[11, 2] = float("nan")
    vecs_sym = torch.cat([v_pos, -v_pos], dim=0)
    for cap in (30.0, None):
        rm, rn = _naive_mean_z(vecs_sym, table, tok, ok, perm, cap=cap)
        gm, gn = raf.mean_z(vecs_sym, table, tok, ok, perm, cap=cap, antisymmetric=True)
        assert torch.allclose(gm, rm, atol=1e-5, equal_nan=True), f"sym cap={cap}"
        assert torch.allclose(gn, rn, atol=1e-5, equal_nan=True), f"sym cap={cap}"

    # 1c. Antisymmetric=True with ASYMMETRIC live mask (row 2 dead, row N_half+2 live): must fall back to full moments!
    vecs_asym = torch.cat([v_pos, -v_pos], dim=0)
    vecs_asym[2] = 0.0
    for cap in (30.0, None):
        rm, rn = _naive_mean_z(vecs_asym, table, tok, ok, perm, cap=cap)
        gm, gn = raf.mean_z(vecs_asym, table, tok, ok, perm, cap=cap, antisymmetric=True)
        assert torch.allclose(gm, rm, atol=1e-5, equal_nan=True), f"asym fallback cap={cap}"
        assert torch.allclose(gn, rn, atol=1e-5, equal_nan=True), f"asym fallback cap={cap}"

    # 1d. Small-VRAM (<= 28 GB) chunk cap path still matches exactly
    monkeypatch.setattr(raf.dev_util, "total_memory", lambda d: 24 << 30)
    gm_sm, gn_sm = raf.mean_z(vecs_sym, table, tok, ok, perm, cap=30.0, antisymmetric=True)
    rm_sm, rn_sm = _naive_mean_z(vecs_sym, table, tok, ok, perm, cap=30.0)
    assert torch.allclose(gm_sm, rm_sm, atol=1e-5, equal_nan=True)
    assert torch.allclose(gn_sm, rn_sm, atol=1e-5, equal_nan=True)

    # 2. readout.layer_reads with softcap=30.0 (both materialized logits and streaming WHOLE=0 paths)
    vecs_r = torch.randn(D, 28, generator=g) * 4.0
    vecs_r[:, 7] = 0.0  # dead column
    unembed = torch.randn(V, D, generator=g)
    gamma = torch.ones(D) + 0.1 * torch.randn(D, generator=g)
    t_norm = readout_mod.rms_norm_columns(vecs_r, gamma)
    live_r = torch.isfinite(t_norm).all(0) & (t_norm.norm(dim=0) > 0)
    lg_ref = torch.tanh((t_norm.T @ unembed.T).double() / 30.0) * 30.0
    mean_r = lg_ref[live_r].mean(0).float()
    std_r = lg_ref[live_r].var(0, unbiased=False).clamp_min(1e-8).sqrt().float()
    lg_f32 = lg_ref.float()
    z_ref = (lg_f32 - mean_r) / std_r
    c_ref = lg_f32 - lg_f32.mean(1, keepdim=True)
    c2_ref = c_ref * c_ref
    var_ref = c2_ref.mean(1)
    skew_ref = (c2_ref * c_ref).mean(1) / var_ref.pow(1.5)
    kurt_ref = (c2_ref * c2_ref).mean(1) / (var_ref * var_ref)

    for whole_cap in (2**32, 0):
        monkeypatch.setattr(readout_mod, "WHOLE", whole_cap)
        res = readout_mod.layer_reads(
            vecs_r, unembed, gamma, signs=(1, -1), k=5, kz=4, chunk=9, softcap=30.0, moments=True,
        )
        for sign in (1, -1):
            zt = z_ref.topk(4, dim=1, largest=(sign == 1))
            z_vals = zt.values if sign == 1 else -zt.values
            assert torch.equal(res["zids"][sign], zt.indices)
            assert torch.allclose(res["z"][sign], z_vals, atol=1e-5)
            slg = lg_f32 if sign == 1 else -lg_f32
            top, idx = slg.topk(5, dim=1)
            probs_ref = (top - slg.logsumexp(1, keepdim=True)).exp()
            assert torch.equal(res["ids"][sign], idx)
            assert torch.allclose(res["probs"][sign], probs_ref, atol=1e-5)
        assert torch.allclose(res["skew"][live_r], skew_ref[live_r], atol=1e-5)
        assert torch.allclose(res["kurt"][live_r], kurt_ref[live_r], atol=1e-5)

    # 3. MPS (not same_f64) parity for both mean_z and layer_reads (fp16 unembed) when MPS is available
    if torch.backends.mps.is_available():
        mps = torch.device("mps")
        gm_m, gn_m = raf.mean_z(vecs_sym.to(mps), table.to(mps), tok, ok, perm, cap=30.0, antisymmetric=True)
        rm_m, rn_m = _naive_mean_z(vecs_sym, table, tok, ok, perm, cap=30.0)
        assert torch.allclose(gm_m, rm_m, atol=1e-4, equal_nan=True)
        assert torch.allclose(gn_m, rn_m, atol=1e-4, equal_nan=True)
        for whole_cap in (2**32, 0):
            monkeypatch.setattr(readout_mod, "WHOLE", whole_cap)
            res_m = readout_mod.layer_reads(
                vecs_r.to(mps), unembed.to(mps, torch.float16), gamma.to(mps),
                signs=(1, -1), k=5, kz=4, chunk=9, softcap=30.0, moments=True,
            )
            assert torch.allclose(res_m["z"][1], z_ref.topk(4, dim=1, largest=True).values, atol=2e-2)
            assert torch.allclose(res_m["skew"][live_r], skew_ref[live_r], atol=2e-2)

    # 4. Callsite audit: poled / cat([cs, -cs]) / cat([rr, -rr]) pass antisymmetric, while asymmetric read_R/signed do not
    raf_src = Path("scripts/checks/reads_at_firings.py").read_text()
    assert 'mean_z(poled(r), unembed, k_nxt, ok_nxt, perm, cap=CAP, antisymmetric=anti)' in raf_src
    assert 'mean_z(poled(ro), unembed, k_nxt, ok_nxt, perm, cap=CAP, antisymmetric=anti)' in raf_src
    assert 'mean_z(poled(r), unembed, fr["nxt"], fr["ok_nxt"], perm, cap=CAP, antisymmetric=True)' in raf_src
    assert 'mean_z(half(torch.cat([rr, -rr])), unembed, k_drv, k_drv >= 0, perm, cap=CAP, antisymmetric=True)' in raf_src
    assert 'mean_z(half(rr), unembed, k_drv, k_drv >= 0, perm, cap=CAP)' in raf_src


def test_r8_experts_layer_write_reads_dense_bf16_mm_parity(monkeypatch):
    """Round 8 W2 #3: ``experts.layer_write_reads`` replaces E-fold input expansion + ``F.grouped_mm``
    with packed ``[d, ne * I]`` dense two-half bf16 ``torch.mm(..., out_dtype=torch.float32)`` (and bounded
    fp32 block ``r @ W_blk`` fallback), matching an explicit per-expert fp32 loop."""
    from neuron_lens.models import experts as experts_mod

    g = torch.Generator().manual_seed(803)
    E, D, I, n_r = 8, 32, 12, 10

    def _ref_loop(lay, r):
        pw = None if not hasattr(lay, "post_attention_layernorm") else lay.post_attention_layernorm.weight.float()
        rr = r.float() if pw is None else r.float() * pw
        W = lay.mlp.experts.down_proj.float()
        parts = [rr @ W[e] for e in range(W.shape[0])]
        sh = getattr(lay.mlp, "shared_expert", None)
        if sh is not None:
            parts.append(rr @ sh.down_proj.weight.float())
        return torch.cat(parts, dim=1)

    for Is in (6, 0):
        ex = torch.nn.Module()
        ex.num_experts = E
        ex.intermediate_dim = I
        ex.down_proj = torch.nn.Parameter((torch.randn(E, D, I, generator=g) / (D ** 0.5)).bfloat16())
        mlp_m = torch.nn.Module()
        mlp_m.experts = ex
        if Is > 0:
            sh_m = torch.nn.Module()
            sh_m.down_proj = torch.nn.Linear(Is, D, bias=False)
            with torch.no_grad():
                sh_m.down_proj.weight.copy_(torch.randn(D, Is, generator=g) / (D ** 0.5))
            sh_m.down_proj.weight.data = sh_m.down_proj.weight.data.bfloat16()
            mlp_m.shared_expert = sh_m
        lay = torch.nn.Module()
        lay.mlp = mlp_m
        # Unit-scaled read rows so two-half bf16 matches fp32 to <= 1e-5
        r = torch.randn(n_r, D, generator=g) / (D ** 0.5)
        ref = _ref_loop(lay, r)

        # 1. Dense bf16 two-half torch.mm path (force 3 experts/block via _DOWN_SCRATCH_BYTES)
        calls = []
        orig_mm = torch.mm

        def _spy_mm(a, b, *, out_dtype=None, **kw):
            if out_dtype is not None:
                calls.append((a.dtype, tuple(a.shape), b.dtype, tuple(b.shape), b.is_contiguous(), out_dtype))
                return (a.float() @ b.float()).to(out_dtype)
            return orig_mm(a, b, **kw)

        monkeypatch.setattr(experts_mod, "_mm_bf16_fp32_out", lambda dev: True)
        monkeypatch.setattr(experts_mod, "_DOWN_SCRATCH_BYTES", 3 * 2 * D * I)
        monkeypatch.setattr(torch, "mm", _spy_mm)

        got = experts_mod.layer_write_reads(lay, r, w_down=None)
        assert got.shape == ref.shape and got.dtype == torch.float32
        max_err = (got - ref).abs().max().item()
        assert max_err <= 1e-5, f"Is={Is} dense bf16 mm max_err={max_err}"
        # 8 experts / 3 per block = 3 blocks (3, 3, 2) * 2 halves = 6 dense mm calls, zero E-fold r expansion!
        assert len(calls) == 6
        assert all(
            adt == torch.bfloat16 and ash == (n_r, D) and bdt == torch.bfloat16
            and bsh[0] == D and b_contig and odt == torch.float32
            for adt, ash, bdt, bsh, b_contig, odt in calls
        )
        assert [c[3][1] for c in calls] == [3 * I, 3 * I, 3 * I, 3 * I, 2 * I, 2 * I]

        # Empty r returns [0, E*I + Is] without calling torch.mm
        calls.clear()
        empty = experts_mod.layer_write_reads(lay, r[:0], w_down=None)
        assert empty.shape == (0, E * I + Is) and empty.dtype == torch.float32
        assert calls == []

        # 2. Fallback bounded fp32 block path (_mm_bf16_fp32_out=False)
        monkeypatch.setattr(experts_mod, "_mm_bf16_fp32_out", lambda dev: False)
        monkeypatch.setattr(experts_mod, "_DOWN_SCRATCH_BYTES", 2 * 4 * D * I)
        got_fb = experts_mod.layer_write_reads(lay, r, w_down=None)
        assert got_fb.shape == ref.shape and got_fb.dtype == torch.float32
        assert (got_fb - ref).abs().max().item() < 1e-6


# ---------------------------------------------------------------------------
# Round 9 Wave 2: reads_at_firings, head_seek, causal_lens, edges P1, ExpertAccumulator
# ---------------------------------------------------------------------------


def test_r9_reads_at_firings_mlp_seq_free_and_zero_copy_perm_parity(monkeypatch, tmp_path):
    """P0-3: ``reads_at_firings.mean_z`` zero-copy ``vecs[perm[s:e]]`` and ``mlp()`` sequential freeing
    (``poles(..., J=None)``) match the eager-materialization reference identically."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from neuron_lens.units import mlp as mlp_units
    from neuron_lens.units.readout import rms_norm_columns, transport

    raf = _load_script("r9_raf", "scripts/checks/reads_at_firings.py")
    g = torch.Generator().manual_seed(901)

    # 1. Zero-copy vecs[perm[s:e]] parity across multi-chunk linear + softcapped + dead rows
    N, D, V, K = 36, 16, 48, 6
    vecs_half = torch.randn(N // 2, D, generator=g)
    vecs = torch.cat([vecs_half, -vecs_half], dim=0)
    vecs[3].zero_()
    vecs[N // 2 + 3].zero_()
    table = torch.randn(V, D, generator=g)
    tok = torch.randint(0, V, (N, K), generator=g)
    ok = torch.ones(N, K, dtype=torch.bool)
    ok[0, 4:] = False
    ok[5, 2:] = False  # fewer than MIN_FIRINGS
    perm = torch.cat([torch.randperm(N // 2, generator=g), N // 2 + torch.randperm(N // 2, generator=g)])

    def _ref_mean_z(vecs_, table_, tok_, ok_, perm_, cap_):
        live = torch.isfinite(vecs_).all(1) & (vecs_.float().norm(dim=1) > 0)
        v0 = torch.where(live[:, None], vecs_, 0.0)
        sc = (v0 @ table_.T).float()
        if cap_ is not None:
            sc = torch.tanh(sc / cap_) * cap_
        mu = sc[live].mean(0)
        sd = sc[live].var(0, unbiased=False).clamp_min(1e-12).sqrt()
        z = (sc - mu) / sd
        n_ok = ok_.sum(1)
        enough = n_ok >= raf.MIN_FIRINGS
        denom = n_ok.clamp_min(1)
        m = (z.gather(1, tok_.clamp_min(0)) * ok_).sum(1) / denom
        n = (z[perm_].gather(1, tok_.clamp_min(0)) * ok_).sum(1) / denom
        return torch.where(enough & live, m, torch.nan), torch.where(enough & live[perm_], n, torch.nan)

    monkeypatch.setattr(raf, "_mean_z_chunk", lambda _k, _d: 5)  # force 8 chunks
    for cap in (None, 30.0):
        for anti in (False, True):
            gm, gn = raf.mean_z(vecs, table, tok, ok, perm, cap=cap, antisymmetric=anti)
            rm, rn = _ref_mean_z(vecs, table, tok, ok, perm, cap)
            assert torch.allclose(gm, rm, atol=1e-5, equal_nan=True)
            assert torch.allclose(gn, rn, atol=1e-5, equal_nan=True)

    # 2. mlp() sequential-freeing parity (both gated P=2 and ungated P=1)
    L, f, d, V_m, K_m = 2, 16, 12, 40, 6
    unembed = torch.randn(V_m, d, generator=g)
    gamma = torch.ones(d) + 0.1 * torch.randn(d, generator=g)
    emb = torch.randn(V_m, d, generator=g)
    emb = emb - emb.mean(0)
    kidx = torch.arange(V_m, dtype=torch.long)

    J_out_all = [torch.randn(d, d, generator=g) / d**0.5 for _ in range(L)]
    J_mid_all = [torch.randn(d, d, generator=g) / d**0.5 for _ in range(L)]
    K_mid_all = [torch.randn(d, d, generator=g) / d**0.5 for _ in range(L)]
    K_out_all = [torch.randn(d, d, generator=g) / d**0.5 for _ in range(L)]

    def _spd(seed_off: int):
        a = torch.randn(d, d, generator=torch.Generator().manual_seed(910 + seed_off)) / d**0.5
        return a @ a.T + torch.eye(d) * 0.5

    s2_all = [_spd(l) for l in range(L)]
    R_mid_si_all = [_spd(10 + l) for l in range(L)]
    S_out_so_all = [_spd(20 + l) for l in range(L)]

    for signs in ((1, -1), (1,)):
        P_s = len(signs)
        raw_w = []
        lobes = []
        frs = []
        drv_paths = []
        for l in range(L):
            wd = torch.randn(d, f, generator=g)
            gate = torch.randn(f, d, generator=g)
            up = torch.randn(f, d, generator=g) if P_s == 2 else None
            raw_w.append((wd, gate, up))
            lobe = torch.where(torch.rand(P_s * f, generator=g) > 0.2, 1, -1)
            lobes.append(lobe)
            cur = torch.randint(0, V_m, (P_s * f, K_m), generator=g)
            nxt = torch.randint(0, V_m, (P_s * f, K_m), generator=g)
            frs.append({
                "cur": cur, "nxt": nxt,
                "ok_cur": torch.ones(P_s * f, K_m, dtype=torch.bool),
                "ok_nxt": torch.ones(P_s * f, K_m, dtype=torch.bool),
                "silent": torch.zeros(P_s * f, dtype=torch.bool),
                "cur_mode": torch.zeros(P_s * f),
                "next_mode": torch.zeros(P_s * f),
            })
            drv = torch.randint(0, V_m, (P_s * f, K_m), generator=g)
            p_drv = tmp_path / f"drv_{P_s}_{l}.parquet"
            pq.write_table(pa.table({"drivers_ids": pa.array(drv.tolist())}), p_drv)
            drv_paths.append(p_drv)

        poles_j_args = []

        def _fake_poles(_m, layer, lobe, dev="cpu", J=None, sigma_in=None):
            poles_j_args.append(J)
            wd, gate, up = raw_w[layer]
            s2 = s2_all[layer]
            a = gate / raf.metric.cov_norm(gate, s2).clamp_min(1e-30)
            b = None if up is None else up / raf.metric.cov_norm(up, s2).clamp_min(1e-30)
            cov = a if b is None else mlp_units.read_rows(a, b, lobe)
            out = {"write": wd.clone(), "a": a.clone(), "b": None if b is None else b.clone(), "cov": cov.clone(), "s2": s2.clone()}
            if J is not None:
                G = raf.metric.read_metric(_m, J, s2, sigma_in)
                unit = lambda x: x / ((x @ G) * x).sum(1, keepdim=True).clamp_min(1e-30).sqrt()
                rows = unit(gate) if b is None else mlp_units.read_rows(unit(gate), unit(up), lobe)
                out["vec"] = raf.metric.to_vector(rows, G)
            return out

        def _fake_polar(_m, K, sigma_out):
            return torch.linalg.inv(sigma_out)

        def _fake_read_metric(_m, J, s2, sigma_in):
            return 0.5 * (s2 + sigma_in)

        monkeypatch.setattr(raf, "SIGNS", signs)
        monkeypatch.setattr(raf, "CAP", None)
        monkeypatch.setattr(raf, "CENTRE", False)
        monkeypatch.setattr(raf, "BANDS", ((0, L - 1),))
        monkeypatch.setattr(raf, "_r_out_limit", lambda: L)
        monkeypatch.setattr(raf.registry, "text_config", lambda _m: SimpleNamespace(num_hidden_layers=L))
        monkeypatch.setattr(raf.experts, "width", lambda _m: f)
        monkeypatch.setattr(raf, "kept_index", lambda: kidx)
        monkeypatch.setattr(raf, "vocab", lambda _d: (unembed, gamma, emb))
        monkeypatch.setattr(raf, "flat_tokens", lambda: (None, None))
        monkeypatch.setattr(raf, "lobe_signs", lambda l: lobes[l])
        monkeypatch.setattr(raf, "firings", lambda _t, l, *_a, **_kw: frs[l])
        monkeypatch.setattr(raf, "neuron_table", lambda _name, l, **_kw: drv_paths[l])
        monkeypatch.setattr(raf, "poles", _fake_poles)
        monkeypatch.setattr(raf.metric, "polar", _fake_polar)
        monkeypatch.setattr(raf.metric, "read_metric", _fake_read_metric)
        monkeypatch.setattr(raf.lenses, "conditioned_lens",
                            lambda _m, kind, _fit, device=None, layers=None: [
                                (J_out_all if kind == "R_out" else K_mid_all)[l].clone() for l in layers
                            ])
        monkeypatch.setattr(raf.lenses, "raw_lens",
                            lambda _m, kind, _fit, layers=None: [
                                (J_mid_all if kind == "R_mid" else K_out_all)[l].clone() for l in layers
                            ])
        monkeypatch.setattr(raf.lenses, "hess_pair",
                            lambda _m, kind, _fit, layers=None, hess_side=None: (
                                [S_out_so_all[l].clone() for l in layers],
                                [R_mid_si_all[l].clone() for l in layers],
                            ))

        _, summary_got, units_got = raf.mlp("cpu")
        assert poles_j_args == [None] * L  # never passes J upfront!

        # Reference using eager poles(..., J=J_mid, sigma_in=R_mid_si)
        g_ref = torch.Generator().manual_seed(0)
        ref_q: dict[str, list[torch.Tensor]] = {}
        ref_rows = []
        for l in range(L):
            perm_l = torch.cat([i * f + torch.randperm(f, generator=g_ref) for i in range(P_s)])
            p_ref = _fake_poles(raf.MODEL, l, lobes[l], "cpu", J=J_mid_all[l], sigma_in=R_mid_si_all[l])
            wd = p_ref["write"]
            r = rms_norm_columns(transport(wd, J_out_all[l]), gamma, centre=False).T
            PK = _fake_polar(raf.MODEL, K_out_all[l], S_out_so_all[l]) @ K_out_all[l]
            sw = wd.T @ PK
            sw = sw / sw.norm(dim=1, keepdim=True).clamp_min(1e-30)
            orth = mlp_units.orthogonal_write(wd, p_ref["a"], p_ref["b"], p_ref["s2"])
            ro = rms_norm_columns(transport(orth, J_out_all[l]), gamma, centre=False).T
            so = orth.T @ PK
            so = so / so.norm(dim=1, keepdim=True).clamp_min(1e-30)
            rr = rms_norm_columns(transport(p_ref["vec"].T, J_mid_all[l]), gamma, centre=False).T
            cs = p_ref["cov"] @ K_mid_all[l]
            poled = lambda x: torch.cat([sg * x for sg in signs])
            anti = signs == (1, -1)
            fr = frs[l]
            drv_t = raf.column(pq.read_table(drv_paths[l], columns=["drivers_ids"]), "drivers_ids").long()
            k_drv = torch.where(drv_t >= 0, kidx[drv_t.clamp_min(0)], -1)
            st = {
                "write_R": raf.mean_z(poled(r), unembed, fr["nxt"], fr["ok_nxt"], perm_l, cap=None, antisymmetric=anti),
                "write_S": raf.mean_z(poled(sw), emb, fr["cur"], fr["ok_cur"], perm_l, antisymmetric=anti),
                "read_R": raf.mean_z(rr, unembed, k_drv, k_drv >= 0, perm_l, cap=None),
                "read_S": raf.mean_z(cs / cs.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, fr["cur"], fr["ok_cur"], perm_l),
                "write_orth_R": raf.mean_z(poled(ro), unembed, fr["nxt"], fr["ok_nxt"], perm_l, cap=None, antisymmetric=anti),
                "write_orth_S": raf.mean_z(poled(so), emb, fr["cur"], fr["ok_cur"], perm_l, antisymmetric=anti),
            }
            row_r = raf.detectors(l, fr)
            raf.score(st, row_r, fr["silent"], ref_q)
            ref_rows.append(row_r)

        for test_name in raf.TESTS:
            assert torch.allclose(units_got["q"][test_name], torch.stack(ref_q[test_name]), atol=1e-5)
        for l in range(L):
            for test_name in raf.TESTS:
                assert summary_got["layers"][l][test_name] == pytest.approx(ref_rows[l][test_name], abs=1e-6)


def test_r9_head_seek_diagonals_chunked_and_context_invariants(monkeypatch):
    """P0-4: ``head_seek._layer_diagonals`` bounded head chunking matches unchunked reference bit-for-bit across
    GQA/MQA/MHA + RoPE/NoPE, and ``diagonals()`` loads lenses in ``LENS_CHUNK`` batches."""
    from neuron_lens.units.heads import own_token_z

    hs = _load_script("r9_head_seek", "scripts/checks/head_seek.py")
    g = torch.Generator().manual_seed(902)
    V, d = 64, 24

    for hq, kvh, hd in ((8, 2, 8), (6, 1, 8), (4, 4, 8)):
        side = {"S": torch.randn(V, d, generator=g), "R": torch.randn(V, d, generator=g)}
        side = {k: v / v.norm(dim=1, keepdim=True) for k, v in side.items()}
        qk = {"Wq": torch.randn(hq * hd, d, generator=g), "Wk": torch.randn(kvh * hd, d, generator=g)}
        Aq = torch.randn(hq, hd, hd, generator=g)
        Ak = torch.randn(kvh, hd, hd, generator=g)
        for use_rope in (True, False):
            Rbar = torch.randn(hq, hd, hd, generator=g) if use_rope else None
            # Unchunked reference
            ref = {}
            for k_side in ("S", "R"):
                Kv = torch.einsum("gij,vgj->vgi", Ak, (side[k_side] @ qk["Wk"].T).view(V, kvh, hd)).repeat_interleave(hq // kvh, dim=1)
                K = torch.einsum("hij,vhj->vhi", Rbar, Kv) if Rbar is not None else Kv
                for name in hs.READS:
                    if name[1] == k_side:
                        Q = torch.einsum("hij,vhj->vhi", Aq, (side[name[0]] @ qk["Wq"].T).view(V, hq, hd))
                        ref[name] = own_token_z(K, Q).T.half().cpu()
            # Force h_chunk = 1, 2, 3, and full hq
            for hc_target in (1, 2, 3, hq):
                budget = max(1, V * hd * 4 * hc_target)
                got = hs._layer_diagonals(side, qk, Aq, Ak, Rbar, hq, kvh, hd, budget_bytes=budget)
                for name in hs.READS:
                    assert torch.allclose(got[name].float(), ref[name].float(), atol=1e-3, rtol=1e-3), (
                        f"hq={hq} kvh={kvh} rope={use_rope} hc={hc_target} {name}"
                    )

    # Verify diagonals() streams lenses in LENS_CHUNK chunks with hess_side="in"
    L, H_max, hd_m = 5, 4, 8
    geo_m = [SimpleNamespace(layer=l, deltanet=(l == 2), q_heads=4, kv_heads=2, head_dim=hd_m, kd=hd_m) for l in range(L)]
    lens_calls = []
    hess_sides = []
    keep_m = torch.arange(V)
    E_m = torch.randn(V, d, generator=g)
    Wu_m = torch.randn(V, d, generator=g)
    tot_m = {
        "q_r": torch.ones(L, H_max), "q_m": torch.zeros(L, H_max, hd_m, hd_m), "n_q": 10.0,
        "k_r": torch.ones(L, H_max), "k_m": torch.zeros(L, H_max, hd_m, hd_m), "n_k": 10.0,
        "offset": torch.ones(L, H_max, 4),
    }
    monkeypatch.setattr(hs, "LENS_CHUNK", 2)
    monkeypatch.setattr(hs.geometry, "layout", lambda _m: geo_m)
    monkeypatch.setattr(hs.geometry, "max_heads", lambda _m: H_max)
    monkeypatch.setattr(hs, "kept", lambda: keep_m)
    monkeypatch.setattr(hs.projections, "names", lambda _m: {"embed": "emb"})
    monkeypatch.setattr(hs, "tensors", lambda _m, _ks: {"emb": E_m})
    monkeypatch.setattr(hs.projections, "embed_rows", lambda _m, x: x)
    monkeypatch.setattr(hs, "unembed", lambda _d, _rows=None: Wu_m)
    monkeypatch.setattr(hs.lenses, "fits", lambda _m: ("r", "s"))
    monkeypatch.setattr(hs.lenses, "conditioned_lens",
                        lambda _m, _k, _f, device=None, layers=None: (
                            lens_calls.append(list(layers)), torch.stack([torch.eye(d) for _ in layers])
                        )[1])
    monkeypatch.setattr(hs.lenses, "raw_lens",
                        lambda _m, _k, _f, device=None, layers=None: torch.stack([torch.eye(d) for _ in layers]))
    monkeypatch.setattr(hs.lenses, "hess_pair",
                        lambda _m, _k, _f, layers=None, hess_side=None: (
                            hess_sides.append(hess_side),
                            (torch.stack([torch.eye(d) for _ in layers]), torch.stack([torch.eye(d) for _ in layers]))
                        )[1])
    monkeypatch.setattr(hs.metric, "s2", lambda _m, _s, _l, _d: torch.eye(d))
    monkeypatch.setattr(hs.metric, "read_metric", lambda _m, J, s2, si: torch.eye(d))
    monkeypatch.setattr(hs.projections, "qk", lambda _m, lay, _d: {
        "Wq": torch.randn(lay.q_heads * hd_m, d, generator=g),
        "Wk": torch.randn(lay.kv_heads * hd_m, d, generator=g),
        "q_norm": torch.ones(hd_m), "k_norm": torch.ones(hd_m), "q_width": hd_m, "k_width": hd_m,
    })
    z_out = hs.diagonals("cpu", tot_m, {})
    # L1..L4 with L2 deltanet skipped -> chunk [1] (prev [0]) and chunk [3, 4] (prev [2, 3])
    assert lens_calls == [[0], [2, 3]]
    assert hess_sides == ["in", "in"]
    assert torch.isnan(z_out["RS"][0]).all() and torch.isnan(z_out["RS"][2]).all()
    assert torch.isfinite(z_out["RS"][1]).all() and torch.isfinite(z_out["RS"][3]).all() and torch.isfinite(z_out["RS"][4]).all()

    # R11: bilinear B_h + query bias bq parity in _layer_diagonals, and q_norm=None (Pythia) no-crash in diagonals()
    B_h = torch.randn(2, 8, 8, generator=g)  # kvh=2 expanded to hq=4
    bq = torch.randn(4 * 8, generator=g)
    side_b = {"S": torch.randn(V, d, generator=g), "R": torch.randn(V, d, generator=g)}
    qk_b = {"Wq": torch.randn(4 * 8, d, generator=g), "Wk": torch.randn(2 * 8, d, generator=g), "B": B_h, "bq": bq}
    Aq_b, Ak_b = torch.eye(8).expand(4, 8, 8), torch.eye(8).expand(2, 8, 8)
    Rbar_b = torch.randn(4, 8, 8, generator=g)
    R_eff_ref = torch.einsum("hij,hjk->hik", B_h.repeat_interleave(2, dim=0), Rbar_b)
    got_b = hs._layer_diagonals(side_b, qk_b, Aq_b, Ak_b, Rbar_b, 4, 2, 8, budget_bytes=V * 8 * 4 * 2)
    Kv_ref = (side_b["S"] @ qk_b["Wk"].T).view(V, 2, 8).repeat_interleave(2, dim=1)
    K_ref = torch.einsum("hij,vhj->vhi", R_eff_ref, Kv_ref)
    Q_ref = (d ** 0.5 * (side_b["R"] @ qk_b["Wq"].T) + bq).view(V, 4, 8)
    assert torch.allclose(got_b["RS"].float(), own_token_z(K_ref, Q_ref).T.half().float(), atol=1e-3, rtol=1e-3)
    # Pythia q_norm=None in diagonals()
    tot_py = {**tot_m, "in_m": torch.zeros(L, d, d), "in_r": torch.ones(L)}
    monkeypatch.setattr(hs.projections, "qk", lambda _m, lay, _d: {
        "Wq": torch.randn(lay.q_heads * hd_m, d, generator=g),
        "Wk": torch.randn(lay.kv_heads * hd_m, d, generator=g),
        "bq": torch.randn(lay.q_heads * hd_m, generator=g),
        "q_norm": None, "k_norm": None, "q_width": None, "k_width": None, "B": None,
    })
    z_py = hs.diagonals("cpu", tot_py, {})
    assert torch.isfinite(z_py["RS"][1]).all()

    # Context invariants: CLI flags, TF32, SKIP_FIRST slice, SDPA pass 1, CPU-staged J/W_O
    hs_src = Path("scripts/checks/head_seek.py").read_text()
    assert "--device" in hs_src and "--offload" in hs_src
    assert "dev_util.enable_tf32" in hs_src
    assert "x[:, SKIP_FIRST:]" in hs_src
    assert 'c._attn_implementation = "sdpa"' in hs_src
    assert "use_cache=False" in hs_src


def test_r9_causal_lens_streaming_ablate_gemma4_prefix_cache_and_queue():
    """P1-1: streaming vocab-bounded ``_ablate_accumulate_lsm`` parity, text-only ``_to_text_device``,
    Gemma 4 (PLE + ``num_kv_shared_layers``) steering & ablation prefix-cache parity, and ``catalog_queue.sh``
    40-48 GB large-vocab ``causal_flags``."""
    from transformers.models.gemma4 import Gemma4TextConfig, Gemma4TextModel

    cl = _load_script("r9_causal_lens", "scripts/checks/causal_lens.py")
    g = torch.Generator().manual_seed(903)

    # 1. Vocab-bounded chunk size and streaming accumulation parity
    assert cl._ablate_lsm_chunk_size(262144) == 256
    assert cl._ablate_lsm_chunk_size(10_000_000) == 64

    V, d, n_keys = 48, 12, 4
    lm_head = torch.nn.Linear(d, V, bias=False)
    lens = [4, 7, 1, 5, 3]
    key_ids = [0, 0, 1, 3, 1]
    nxt_toks = [5, 11, -1, 0, 23]  # index 2 has no next token
    n_tok = sum(lens)
    h_clean = torch.randn(n_tok, d, generator=g)
    h_abl = torch.randn(n_tok, d, generator=g)

    with torch.inference_mode():
        # Materialized reference
        h_cat = torch.cat([h_clean, h_abl], dim=0)
        lsm_all = torch.empty((2 * n_tok, V))
        for off, lsm in cl.lsm_chunks(lm_head, h_cat, chunk=5):
            lsm_all[off:off + len(lsm)] = lsm
        diff_all = lsm_all[:n_tok] - lsm_all[n_tok:]
        starts = [0] + list(itertools.accumulate(lens[:-1]))
        ref_pos = torch.zeros(n_keys, V)
        ref_win = torch.zeros(n_keys, V)
        ref_pos.index_add_(0, torch.tensor(key_ids), diff_all[torch.tensor(starts)])
        ref_win.index_add_(0, torch.tensor(key_ids).repeat_interleave(torch.tensor(lens)), diff_all)
        ref_dlogp = torch.tensor([
            diff_all[starts[r], nxt_toks[r]].item() if nxt_toks[r] >= 0 else float("nan")
            for r in range(len(lens))
        ])

        for chunk in (1, 3, 6, 64):
            got_pos = torch.zeros(n_keys, V)
            got_win = torch.zeros(n_keys, V)
            got_dlogp = cl._ablate_accumulate_lsm(
                lm_head, h_clean, h_abl, lens, key_ids, nxt_toks, got_pos, got_win, V, chunk=chunk
            )
            assert torch.allclose(got_pos, ref_pos, atol=1e-5)
            assert torch.allclose(got_win, ref_win, atol=1e-5)
            assert torch.allclose(got_dlogp, ref_dlogp, atol=1e-5, equal_nan=True)

    # 2. _to_text_device moves ONLY text model + lm_head, leaving vision/audio towers untouched
    moved = []

    class _Tracked(torch.nn.Module):
        def __init__(self, tag: str):
            super().__init__()
            self.tag = tag
            self.p = torch.nn.Parameter(torch.zeros(1))

        def to(self, *args, **kwargs):
            moved.append(self.tag)
            return super().to(*args, **kwargs)

    class _FakeMultimodal(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = _Tracked("text")
            self.vision_tower = _Tracked("vision")
            self.audio_tower = _Tracked("audio")
            self.lm_head = _Tracked("lm_head")

        def get_output_embeddings(self):
            return self.lm_head

    fake_mm = _FakeMultimodal()
    cl._to_text_device(fake_mm, fake_mm.language_model, "cpu")
    assert moved == ["text", "lm_head"]

    # 3. Gemma 4 (PLE + num_kv_shared_layers + k_eq_v + sliding/full) prefix-cache steering & ablation parity
    cfg = Gemma4TextConfig(
        vocab_size=96,
        vocab_size_per_layer_input=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=16,
        num_global_key_value_heads=1,
        hidden_size_per_layer_input=8,
        num_kv_shared_layers=2,
        layer_types=["sliding_attention", "sliding_attention", "full_attention",
                     "sliding_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        sliding_window=4,
        use_cache=False,
    )
    torch.manual_seed(904)
    gm = Gemma4TextModel(cfg).eval()
    assert cl._can_prefix_cache(gm)

    ctx = torch.randint(0, 96, (2, 10))
    prefix_kv: dict = {}
    pref_h = cl._capture_prefix(gm, ctx, list(range(cfg.num_hidden_layers)), shared_kv_out=prefix_kv)
    assert set(pref_h.keys()) == {1, 2, 3, 4, 5}
    assert 3 in prefix_kv and 4 in prefix_kv and 5 in prefix_kv
    # Layers 4 and 5 observe the same stored KV tensors and deduplicate them on CPU
    for k_type in prefix_kv[4]:
        assert prefix_kv[4][k_type][0] is prefix_kv[5][k_type][0]

    for layer in range(cfg.num_hidden_layers):
        delta = torch.randn(3, 1, cfg.hidden_size)
        delta[0].zero_()
        rows = delta.repeat_interleave(len(ctx), 0)
        hk = gm.layers[layer].mlp.register_forward_hook(lambda mod, a, o, rows=rows: o + rows)
        try:
            with torch.inference_mode():
                ref = gm(input_ids=ctx.repeat(3, 1), use_cache=False).last_hidden_state
                ph = None if layer == 0 else pref_h[layer].repeat(3, 1, 1)
                pkv = None if layer not in prefix_kv else {
                    k: (ks.repeat(3, 1, 1, 1), vs.repeat(3, 1, 1, 1)) for k, (ks, vs) in prefix_kv[layer].items()
                }
                got = cl._forward_from(gm, layer, ctx.repeat(3, 1), ph, shared_kv_states=pkv)
        finally:
            hk.remove()
        assert torch.allclose(got, ref, atol=1e-5), f"Gemma4 steer L{layer} max diff {(got - ref).abs().max()}"

        # Ablation batch forward parity (clean + ablated) across all 6 layers
        mask = torch.ones_like(ctx)
        mask[1, 8:] = 0
        pos_t = torch.tensor([3, 5])
        neu_t = torch.tensor([2, 7])
        with torch.inference_mode():
            ref_ab = cl._ablate_batch_forward(gm, layer, ctx, mask, pos_t, neu_t, can_cache=False)
            got_ab = cl._ablate_batch_forward(gm, layer, ctx, mask, pos_t, neu_t, can_cache=True)
        assert torch.allclose(got_ab, ref_ab, atol=1e-5), f"Gemma4 ablate L{layer} max diff {(got_ab - ref_ab).abs().max()}"

    # 4. catalog_queue.sh causal_flags for 40-48 GB GPUs on large-vocab models
    cat_sh = Path("scripts/ops/catalog_queue.sh").read_text()
    assert "--cond-batch 8 --ctx-batch 32" in cat_sh
    assert "vocab_size" in cat_sh


@pytest.mark.parametrize("use_bf16", [False, True])
def test_r9_edges_compute_head_edges_phase1_tiled_parity(monkeypatch, use_bf16: bool, tmp_path):
    """P2: ``compute_head_edges`` Phase 1 (``attn -> MLP``) tiled with ``_HEAD_P1_R_BLK`` matches unchunked
    brute-force reference (<1e-5 fp32, <5e-3 bf16)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    edges = _load_script("r9_edges", "scripts/pipeline/edges.py")
    torch.manual_seed(905)
    L, H, d, f, hd, k = 3, 4, 48, 20, 8, 4
    signs = (1, -1)
    P_cnt = len(signs)
    geo = [SimpleNamespace(layer=l, q_heads=H, head_dim=hd, kd=hd) for l in range(L)]

    ops_by_l, s2_in_by_l, s2_mid_by_l, poles_by_l = [], [], [], []
    for l in range(L):
        a1 = torch.randn(d, d) * (0.15 / d**0.5)
        a2 = torch.randn(d, d) * (0.15 / d**0.5)
        s2_in = a1 @ a1.T + torch.eye(d) * (1.0 + 0.1 * l)
        s2_mid = a2 @ a2.T + torch.eye(d) * (1.1 + 0.1 * l)
        s2_in_by_l.append(s2_in)
        s2_mid_by_l.append(s2_mid)
        op = {"src": torch.randn(H, d, hd)}
        for c in edges.CHANNELS:
            op[c] = torch.randn(H, hd, d)
        ops_by_l.append(op)
        w = torch.randn(d, f)
        act = torch.rand(P_cnt * f) * 2.0 + 0.2
        read = torch.randn(P_cnt * f, d)
        read = read / edges.metric.cov_norm(read, s2_mid).clamp_min(1e-30)
        poles_by_l.append((w, act, read, s2_mid))

    head_acts_p = tmp_path / "head_acts_r9.parquet"
    pq.write_table(pa.table({"act_top": pa.array([1.2] * (L * H), pa.float32())}), head_acts_p)
    st_tuple = (
        torch.tensor([1.1, 1.3, 1.5]),
        torch.tensor([1.0, 1.2, 1.4]),
        torch.tensor([0.9, 1.0, 1.1]),
        torch.tensor([1.0, 1.0, 1.0]),
        torch.tensor([0.95, 1.05, 1.0]),
    )

    monkeypatch.setattr(edges, "SIGMAS", 1.5)
    monkeypatch.setattr(edges, "SIGNS", signs)
    monkeypatch.setattr(edges, "P", P_cnt)
    monkeypatch.setattr(edges, "_HEAD_P1_R_BLK", 7)  # force 6 row tiles (P*f = 40)
    monkeypatch.setattr(edges, "_bar_stats", lambda _dev: None)
    monkeypatch.setattr(edges, "acts_path", lambda: tmp_path / "no_acts.pt")
    monkeypatch.setattr(edges, "head_table", lambda _name: head_acts_p)
    monkeypatch.setattr(edges, "gridded", lambda arr: torch.from_numpy(arr).view(L, H))
    monkeypatch.setattr(edges.geometry, "layout", lambda _m: geo)
    monkeypatch.setattr(edges.geometry, "max_heads", lambda _m: H)
    monkeypatch.setattr(edges.geometry, "parallel", lambda _m: False)
    monkeypatch.setattr(edges.registry, "text_config", lambda _m: SimpleNamespace(hidden_size=d))
    monkeypatch.setattr(edges.experts, "width", lambda _m: f)
    monkeypatch.setattr(edges.head_ops, "operators",
                        lambda _m, g_, _st, _ex, _d: {kk: vv.clone() for kk, vv in ops_by_l[g_.layer].items()})
    monkeypatch.setattr(edges.metric, "s2", lambda _m, site, l, _d: (s2_in_by_l[l] if site == "in" else s2_mid_by_l[l]).clone())
    monkeypatch.setattr(edges, "poles", lambda l, _d: tuple(t.clone() for t in poles_by_l[l]))
    monkeypatch.setattr(edges, "write_poles", lambda l, _d: (poles_by_l[l][0].clone(), poles_by_l[l][1].clone()))
    monkeypatch.setattr(edges, "_use_bf16_gemm", lambda _d: use_bf16)

    got = edges.compute_head_edges(k, "cpu", st_tuple)

    # Brute-force Phase 1 reference (attn -> MLP)
    act_top = torch.full((L, H), 1.2)
    ref_n_in_head = [edges._empty(P_cnt * f, k, "cpu") for _ in range(L)]
    ref_h_out_pole = edges._empty(L * H, k, "cpu")
    for m in range(L):
        _, _, read, s2 = poles_by_l[m]
        in_m = edges._empty(P_cnt * f, k, "cpu")
        for l in range(m + 1):
            src = ops_by_l[l]["src"]
            unorm, p2 = edges._factor_stats(src, s2)
            num = (read @ src.permute(1, 0, 2).reshape(d, H * hd)).view(P_cnt * f, H, hd).norm(dim=-1)
            cos = num / unorm[None, :]
            fl = edges.cos_floor(p2, 1.0, d, edges.SIGMAS)[None, :]
            a_t = edges._head_write_lengths(src, s2, None, act_top, geo, l)
            gain = abs(edges._path_gain(l, "attn", m, "mid", st_tuple[2], st_tuple[3], st_tuple[4], None))
            push = cos * a_t[None, :] * gain / st_tuple[0][m].item()
            score = torch.where((cos >= fl) & (push > 0), push, -1.0)
            h_ids = l * H + torch.arange(H)
            top = score.topk(min(k, H), dim=1).indices
            in_m = edges.merge(in_m, (score.gather(1, top), h_ids[top], push.gather(1, top), cos.gather(1, top)), k)
            top2 = score.T.contiguous().topk(min(k, P_cnt * f), dim=1).indices
            pick = lambda t, top2=top2: t.T.gather(1, top2)
            h_rows = l * H + torch.arange(H)
            new = edges.merge(tuple(t[h_rows] for t in ref_h_out_pole),
                              (pick(score), m * P_cnt * f + top2, pick(push), pick(cos)), k)
            for t, v in zip(ref_h_out_pole, new):
                t[h_rows] = v
        ref_n_in_head[m] = in_m

    if use_bf16:
        for m in range(L):
            both = (got["n_in_head"][m][0] > 0) & (ref_n_in_head[m][0] > 0)
            assert both.any()
            assert torch.allclose(got["n_in_head"][m][0][both], ref_n_in_head[m][0][both], atol=5e-3, rtol=5e-3)
            assert torch.allclose(got["n_in_head"][m][3][both], ref_n_in_head[m][3][both], atol=5e-3, rtol=5e-3)
        both_h = (got["h_out_pole"][0] > 0) & (ref_h_out_pole[0] > 0)
        assert both_h.any()
        assert torch.allclose(got["h_out_pole"][0][both_h], ref_h_out_pole[0][both_h], atol=5e-3, rtol=5e-3)
        assert torch.allclose(got["h_out_pole"][3][both_h], ref_h_out_pole[3][both_h], atol=5e-3, rtol=5e-3)
    else:
        for m in range(L):
            assert torch.allclose(got["n_in_head"][m][0], ref_n_in_head[m][0], atol=1e-5, rtol=1e-5)
            assert torch.allclose(got["n_in_head"][m][3], ref_n_in_head[m][3], atol=1e-5, rtol=1e-5, equal_nan=True)
        assert torch.allclose(got["h_out_pole"][0], ref_h_out_pole[0], atol=1e-5, rtol=1e-5)
        assert torch.allclose(got["h_out_pole"][3], ref_h_out_pole[3], atol=1e-5, rtol=1e-5, equal_nan=True)


def test_r9_expert_accumulator_compact_tap_parity(monkeypatch):
    """P2: ``ExpertAccumulator.hooks`` passes ``compact=True`` to ``experts.Tap`` (omitting ``gate`` and
    ``shared_gate``) with bit-for-bit identical accumulated means vs ``compact=False``."""
    from neuron_lens.data import firings as firings_data
    from neuron_lens.models import experts as experts_mod

    torch.manual_seed(906)
    E, I, Is, d, k_top = 4, 8, 6, 16, 2
    B, T = 2, 5

    class _FakeExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = E
            self.intermediate_dim = I
            self.act_fn = torch.nn.SiLU()
            self.gate_up_proj = torch.nn.Parameter(torch.randn(E, 2 * I, d) * 0.2)
            self.down_proj = torch.nn.Parameter(torch.randn(E, d, I) * 0.2)

        def forward(self, hidden_states, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden_states)
            for r in range(len(hidden_states)):
                for j in range(top_k_index.shape[1]):
                    e = int(top_k_index[r, j])
                    gu = torch.nn.functional.linear(hidden_states[r], self.gate_up_proj[e])
                    act = self.act_fn(gu[:I]) * gu[I:]
                    out[r] += top_k_weights[r, j] * torch.nn.functional.linear(act, self.down_proj[e])
            return out

    class _FakeShared(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(d, Is, bias=False)
            self.up_proj = torch.nn.Linear(d, Is, bias=False)
            self.down_proj = torch.nn.Linear(Is, d, bias=False)

        def forward(self, x):
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class _FakeMoEMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = torch.nn.Linear(d, E, bias=False)
            self.experts = _FakeExperts()
            self.shared_expert = _FakeShared()
            self.shared_expert_gate = torch.nn.Linear(d, 1, bias=False)

        def forward(self, x):
            flat = x.reshape(-1, x.shape[-1])
            logits = self.gate(flat)
            probs = torch.softmax(logits, dim=-1)
            w, idx = probs.topk(k_top, dim=-1)
            y = self.experts(flat, idx, w).reshape_as(x)
            sh = self.shared_expert(x) * torch.sigmoid(self.shared_expert_gate(x))
            return y + sh

    class _FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.post_attention_layernorm = torch.nn.LayerNorm(d)
            self.mlp = _FakeMoEMLP()

        def forward(self, x):
            return x + self.mlp(self.post_attention_layernorm(x))

    class _FakeStack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_FakeLayer()])
            self.norm = torch.nn.LayerNorm(d)

        def forward(self, x):
            for lay in self.layers:
                x = lay(x)
            return self.norm(x)

    stack = _FakeStack().eval()
    x = torch.randn(B, T, d)
    # Find actually routed experts at two positions so hits are guaranteed
    with torch.inference_mode():
        flat_n = stack.layers[0].post_attention_layernorm(x).reshape(-1, d)
        _, top_idx = torch.softmax(stack.layers[0].mlp.gate(flat_n), dim=-1).topk(k_top, dim=-1)
    e0 = int(top_idx[1, 0])  # doc 0, pos 1
    e1 = int(top_idx[T + 3, 1])  # doc 1, pos 3
    plan = {0: (torch.tensor([0, 1], dtype=torch.int32),
                torch.tensor([1, 3], dtype=torch.int32),
                torch.tensor([e0, e1], dtype=torch.int32))}

    monkeypatch.setattr(experts_mod, "check_outputs", lambda _lay: None)
    monkeypatch.setattr(firings_data.projections, "mlp_output", lambda lay: (lay.mlp, None))
    monkeypatch.setattr(firings_data.projections, "mid_point", lambda lay: lay.post_attention_layernorm)
    monkeypatch.setattr(firings_data, "final_norm", lambda st: st.norm)

    seen_compact = []
    seen_rt = []
    orig_tap = experts_mod.Tap

    def _spy_tap(mlp, sink, rows=None, *, compact=False):
        seen_compact.append(compact)

        def _wrap_sink(rt):
            seen_rt.append(rt)
            return sink(rt)

        return orig_tap(mlp, _wrap_sink, rows, compact=compact)

    # 1. Default ExpertAccumulator.hooks must pass compact=True
    monkeypatch.setattr(experts_mod, "Tap", _spy_tap)
    with firings_data.ExpertAccumulator(plan, E=E, d=d, device="cpu") as acc_c:
        hks = acc_c.hooks(stack)
        try:
            acc_c.begin(0, B, T)
            with torch.inference_mode():
                stack(x)
            acc_c.flush()
        finally:
            for h in hks:
                h.remove()
        means_compact = acc_c.means(0)
    assert seen_compact == [True]
    assert len(seen_rt) == 1 and seen_rt[0].gate is None and seen_rt[0].shared_gate is None

    # 2. Reference with compact=False matches bit-for-bit
    monkeypatch.setattr(experts_mod, "Tap", lambda mlp, sink, rows=None, *, compact=False: orig_tap(mlp, sink, rows, compact=False))
    with firings_data.ExpertAccumulator(plan, E=E, d=d, device="cpu") as acc_f:
        hks = acc_f.hooks(stack)
        try:
            acc_f.begin(0, B, T)
            with torch.inference_mode():
                stack(x)
            acc_f.flush()
        finally:
            for h in hks:
                h.remove()
        means_full = acc_f.means(0)

    for site in firings_data.EXPERT_SITES:
        assert torch.equal(means_compact[site], means_full[site]), f"mismatch on site {site}"


def test_fit_lenses_async_checkpoint_saver_isolation_and_fallback(tmp_path, monkeypatch):
    import threading
    from rslens.transport import Accumulator

    fl = _load_script("fit_lenses_async_mod", "scripts/pipeline/fit_lenses.py")
    acc = Accumulator({"out": 2}, 4, device="cpu")
    acc.sums[("out", 0)].fill_(1.5)
    acc.n_docs[0] = 1
    acc.weights[0] = 10.0

    # 1. Async path when host RAM headroom is ample: mutating acc immediately must not corrupt snapshot.
    started = threading.Event()
    release = threading.Event()
    orig_save = fl._paired_atomic_save

    def _gated_save(items):
        started.set()
        release.wait(timeout=5.0)
        return orig_save(items)

    monkeypatch.setattr(fl, "_avail_host_ram_bytes", lambda: 128 << 30)
    monkeypatch.setattr(fl, "_paired_atomic_save", _gated_save)

    p1 = tmp_path / "r-test.pt"
    saver = fl._AsyncCheckpointSaver()
    try:
        saver.save(
            [(lambda clone: {"state": fl._cpu_state(acc, clone=clone), "next_doc": 1}, p1)],
            snap_bytes=fl._acc_nbytes(acc),
            label="test doc 1/2",
            async_ok=True,
        )
        assert started.wait(timeout=2.0)
        # Mutate live accumulator while background save is still blocked
        acc.sums[("out", 0)].fill_(99.0)
        acc.n_docs[0] = 2
        release.set()
        saver.wait()
    finally:
        saver.close()

    loaded = torch.load(p1, weights_only=False)
    assert loaded["next_doc"] == 1
    assert torch.allclose(loaded["state"]["sums"][("out", 0)], torch.full_like(acc.sums[("out", 0)], 1.5))

    # 2. Low-RAM fallback runs synchronously and still saves latest state cleanly.
    monkeypatch.setattr(fl, "_paired_atomic_save", orig_save)
    monkeypatch.setattr(fl, "_avail_host_ram_bytes", lambda: 1 << 30)
    p2 = tmp_path / "r-sync.pt"
    saver2 = fl._AsyncCheckpointSaver()
    try:
        saver2.save(
            [(lambda clone: {"state": fl._cpu_state(acc, clone=clone), "next_doc": 2}, p2)],
            snap_bytes=fl._acc_nbytes(acc),
            async_ok=True,
        )
        assert saver2._fut is None
    finally:
        saver2.close()
    loaded2 = torch.load(p2, weights_only=False)
    assert loaded2["next_doc"] == 2
    assert torch.allclose(loaded2["state"]["sums"][("out", 0)], torch.full_like(acc.sums[("out", 0)], 99.0))







