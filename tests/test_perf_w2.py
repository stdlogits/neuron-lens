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
    # On 8xH100 (80 GB VRAM, 128 GB/GPU host RAM), 70M..9B models should not split fit_lenses or firings_fused.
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
        assert fused_lpg == L, f"unexpected fused_groups split for L={L} d={d}"


def test_p02_ram_plan_32b_and_35b_moe_stay_within_ram():
    # Qwen3-32B on 128 GB/GPU: splits fit_lenses, fgroups=8, fused=8
    sf, fg, fu = _run_catalog_ram_plan(64, 5120, 25600, 0, 0, 60000, 3000, 80, 128)
    assert sf == 1 and fg == 8 and fu == 8

    # Qwen3.5-35B-A3B on 128 GB/GPU: with 56k*mlp_w overhead, uses 4 layers/group (still > 2)
    sf_128, fg_128, fu_128 = _run_catalog_ram_plan(40, 2048, 131584, 1, 1, 66500, 2000, 80, 128)
    assert sf_128 == 0 and fg_128 == 4 and fu_128 == 40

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

    # Pythia-6.9B (fp16 parallel: par_mult=2, t_bytes=4) on 80 GB VRAM, 80 GB/GPU host RAM:
    # bf16 non-parallel would keep accs on GPU (split_fit=0), while fp16 parallel pushes accs to CPU (split_fit=1)!
    sf_bf, _, _ = _run_catalog_ram_plan(32, 4096, 16384, 0, 0, 12500, 800, 80, 80, par_mult=1, t_bytes=2)
    sf_py, _, _ = _run_catalog_ram_plan(32, 4096, 16384, 0, 0, 12500, 800, 80, 80, par_mult=2, t_bytes=4)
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

    # Gemma-4-like KV-shared or PLE model must also be excluded
    fake_ple = SimpleNamespace(layers=torch.nn.ModuleList([torch.nn.Identity()]), config=SimpleNamespace(), hidden_size_per_layer_input=16)
    fake_kv = SimpleNamespace(layers=torch.nn.ModuleList([torch.nn.Identity()]), config=SimpleNamespace(num_kv_shared_layers=4))
    assert not cl._can_prefix_cache(fake_ple)
    assert not cl._can_prefix_cache(fake_kv)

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

