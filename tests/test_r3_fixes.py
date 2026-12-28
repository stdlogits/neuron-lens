"""Regression and numerical parity tests for R3-Fix-3:
1. Daughter KV-cache shifted-key tail keying by ``(layer_idx, seq_len)`` (autoregressive decode + cropped suffix reuse);
2. ``fit_lenses.py`` defaulting ``r_layers`` / ``layers`` to full depth for ``Sauers/daughter-eim1``;
3. ``edges.py`` Step 3a exact Gram Frobenius identity, SM80+ BF16 GEMM parity, and dead-expert ``act_top > 0`` mask;
4. ``reads.py`` chunked conditioned-lens CPU cache & 4-layer chunked ``lists()`` exact parity, plus
   ``reads_at_firings.py`` shared CPU cache, ``d``-scaled ``mean_z`` chunking, and per-side QK ``silent_floor``;
5. ``kq_matches.py`` ``k_local >= 1`` guard preventing cross-document induction false positives.
"""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from transformers.cache_utils import DynamicCache

from neuron_lens.data.catalog import TOP, fixed, silent_floor
from neuron_lens.models.custom.daughter import DaughterConfig, DaughterForCausalLM, DaughterModel

REPO = Path(__file__).resolve().parent.parent


def _load_script(rel_path: str, module_name: str):
    path = REPO / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_daughter(seed: int = 0) -> DaughterForCausalLM:
    torch.manual_seed(seed)
    cfg = DaughterConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=32,
        key_shift_dims=8,
    )
    lm = DaughterForCausalLM(cfg).float().eval().requires_grad_(False)
    torch.manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in lm.named_parameters():
            if "layernorm" in name and name.endswith("weight"):
                p.uniform_(0.6, 1.5)
            else:
                p.normal_(0.0, 0.25)
        for lay in lm.model.layers:
            lay.self_attn.pos_bias.copy_(torch.randn_like(lay.self_attn.pos_bias).tril() * 0.5)
    return lm


# ---------------------------------------------------------------------------
# 1. Daughter KV-cache shifted-key tail
# ---------------------------------------------------------------------------


def test_daughter_kv_cache_step_by_step_exact():
    """Full uncached forward vs step-by-step KV-cached decode (T0=2, total_len=8): max |diff| < 1e-6 at every pos."""
    lm = _tiny_daughter(seed=10)
    B, T0, total_len = 3, 2, 8
    g = torch.Generator().manual_seed(11)
    ids = torch.randint(0, lm.config.vocab_size, (B, total_len), generator=g)

    with torch.no_grad():
        full_h = lm.model(input_ids=ids, use_cache=False).last_hidden_state
        cache = DynamicCache(config=lm.config)
        step_h = torch.empty_like(full_h)
        out = lm.model(input_ids=ids[:, :T0], past_key_values=cache, use_cache=True)
        step_h[:, :T0] = out.last_hidden_state
        for t in range(T0, total_len):
            out = lm.model(input_ids=ids[:, t:t + 1], past_key_values=cache, use_cache=True)
            step_h[:, t:t + 1] = out.last_hidden_state

    for pos in range(total_len):
        diff = (full_h[:, pos] - step_h[:, pos]).abs().max().item()
        assert diff < 1e-6, f"pos {pos}: max |diff| = {diff}"


def test_daughter_kv_cache_suffix_reuse_after_crop():
    """Prefill T0=4, then run two distinct suffix continuations from the same cache cropped back to T0=4
    (including batch expansion via repeat_interleave as drivers.py does): exact match with full forward."""
    lm = _tiny_daughter(seed=20)
    D, B_rep, T0, T_suf = 2, 3, 4, 4
    g = torch.Generator().manual_seed(21)
    prefix_ids = torch.randint(0, lm.config.vocab_size, (D, T0), generator=g)
    suf1 = torch.randint(0, lm.config.vocab_size, (D * B_rep, T_suf), generator=g)
    suf2 = torch.randint(0, lm.config.vocab_size, (D * B_rep, T_suf), generator=g)
    prefix_rep = prefix_ids.repeat_interleave(B_rep, dim=0)

    with torch.no_grad():
        full1 = lm.model(input_ids=torch.cat([prefix_rep, suf1], dim=1), use_cache=False).last_hidden_state
        full2 = lm.model(input_ids=torch.cat([prefix_rep, suf2], dim=1), use_cache=False).last_hidden_state

        cache = DynamicCache(config=lm.config)
        lm.model(input_ids=prefix_ids, past_key_values=cache, use_cache=True)
        for lay_cache in cache.layers:
            lay_cache.batch_repeat_interleave(B_rep)

        out1 = lm.model(input_ids=suf1, past_key_values=cache, use_cache=True).last_hidden_state
        # Crop KV cache back to T0=4 (as drivers.py's restore_cache does) and run a different suffix
        cache.crop(-T_suf)
        assert cache.get_seq_length() == T0
        out2 = lm.model(input_ids=suf2, past_key_values=cache, use_cache=True).last_hidden_state

    assert (full1[:, T0:] - out1).abs().max().item() < 1e-6
    assert (full2[:, T0:] - out2).abs().max().item() < 1e-6


# ---------------------------------------------------------------------------
# 2. fit_lenses.py Daughter default r_layers = 2
# ---------------------------------------------------------------------------


def test_fit_lenses_daughter_defaults_full_r_layers(monkeypatch):
    """Sauers/daughter-eim1 defaults to r_layers = 2 (and layers = 2 for --lens R); standard models use n - 1."""
    fit_lenses = _load_script("scripts/pipeline/fit_lenses.py", "r3_fit_lenses")
    daughter_cfg = DaughterConfig()  # num_hidden_layers == 2
    std_cfg = SimpleNamespace(
        model_type="qwen3",
        num_hidden_layers=4,
        max_position_embeddings=512,
        get_text_config=lambda: std_cfg,
    )

    def _run(argv, cfg, is_d: bool):
        captured = {}

        def _fake_fit(args, model, tok, device, dtype, weight_dtype):
            captured["mode"] = "single"
            captured["r_layers"] = args.r_layers
            captured["layers"] = args.layers

        def _fake_joint(args, model, tok, device, dtype, weight_dtype):
            captured["mode"] = "joint"
            captured["r_layers"] = args.r_layers
            captured["layers"] = args.layers

        monkeypatch.setattr(sys, "argv", ["fit_lenses.py", *argv])
        monkeypatch.setattr(fit_lenses.AutoConfig, "from_pretrained", lambda *a, **kw: cfg)
        monkeypatch.setattr(fit_lenses, "is_daughter", lambda _m: is_d)
        monkeypatch.setattr(fit_lenses, "lens_corpus", lambda _m: "daughter" if is_d else "dclm")
        monkeypatch.setattr(fit_lenses.AutoTokenizer, "from_pretrained", lambda *a, **kw: None)
        monkeypatch.setattr(
            fit_lenses,
            "load_model",
            lambda _args: (SimpleNamespace(layers=[None] * cfg.get_text_config().num_hidden_layers), "cpu", torch.float32, torch.float32),
        )
        monkeypatch.setattr(fit_lenses, "fit", _fake_fit)
        monkeypatch.setattr(fit_lenses, "fit_joint", _fake_joint)
        fit_lenses.main()
        return captured

    r_single = _run(["--lens", "R", "--model", "Sauers/daughter-eim1"], daughter_cfg, True)
    assert r_single == {"mode": "single", "r_layers": 2, "layers": 2}

    r_joint = _run(["--lens", "cov,R,S", "--model", "Sauers/daughter-eim1"], daughter_cfg, True)
    assert r_joint == {"mode": "joint", "r_layers": 2, "layers": None}

    r_std = _run(["--lens", "R", "--model", "Qwen/Qwen3-0.6B"], std_cfg, False)
    assert r_std == {"mode": "single", "r_layers": 3, "layers": 3}


# ---------------------------------------------------------------------------
# 3. edges.py Step 3a Gram parity, BF16 GEMM parity, dead-expert alive mask
# ---------------------------------------------------------------------------


def test_edges_step3a_gram_parity():
    """Exact Gram identity ``<vec(G^O), vec(G^S)>`` matches brute-force ``||O_{e1} S_{e2}||_F`` to < 1e-5."""
    edges = _load_script("scripts/pipeline/edges.py", "r3_edges")
    torch.manual_seed(30)
    E_dst, E_src, I, I_l, d = 7, 9, 12, 10, 32
    O = torch.randn(E_dst, I, d)
    O = O / O.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
    src = torch.randn(E_src, d, I_l)
    src = src / src.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
    src[2].zero_()  # dead source expert

    o_flat = O.reshape(E_dst * I, d)
    src_flat = src.permute(1, 0, 2).reshape(d, E_src * I_l)
    ref = (o_flat @ src_flat).view(E_dst, I, E_src, I_l).pow(2).sum((1, 3)).sqrt()

    G_O = edges._expert_o_gram(O)
    got_full = edges._expert_frobenius_gram(G_O, src)
    got_chunked = edges._expert_frobenius_gram(G_O, src, chunk_size=3)

    assert (ref - got_full).abs().max().item() < 1e-5
    assert (ref - got_chunked).abs().max().item() < 1e-5
    assert (got_full[:, 2] == 0).all()


def test_edges_bf16_gemm_parity(monkeypatch):
    """BF16 GEMM helper matches fp32 within < 5e-3 (matching tf32 storage precision) and activates only on SM80+ CUDA."""
    edges = _load_script("scripts/pipeline/edges.py", "r3_edges")
    torch.manual_seed(31)
    d = 256
    # Normalized read/write matrices mimicking compute() (read @ w), Step 1 (o_flat @ w_u), Step 3b (read_m @ src_flat)
    read = torch.randn(64, d)
    read = read / read.norm(dim=1, keepdim=True)
    w = torch.randn(d, 48)
    w = w / w.norm(dim=0, keepdim=True)

    c_fp32 = edges._gemm(read, w, bf16=False)
    c_bf16 = edges._gemm(read, w, bf16=True)
    assert c_bf16.dtype == torch.float32
    max_diff = (c_fp32 - c_bf16).abs().max().item()
    assert max_diff < 5e-3, f"bf16 GEMM max diff = {max_diff}"

    # Step 1 / 3b Frobenius-normalized scores
    E, I = 8, 8
    O = torch.randn(E, I, d)
    rnorm = O.flatten(1).norm(dim=1)
    cos_fp32 = edges._gemm(O.reshape(E * I, d), w, bf16=False).view(E, I, -1).norm(dim=1) / rnorm[:, None]
    cos_bf16 = edges._gemm(O.reshape(E * I, d), w, bf16=True).view(E, I, -1).norm(dim=1) / rnorm[:, None]
    assert (cos_fp32 - cos_bf16).abs().max().item() < 5e-3

    assert edges._use_bf16_gemm("cpu") is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 9))
    assert edges._use_bf16_gemm(torch.device("cuda", 0)) is True
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (7, 5))
    assert edges._use_bf16_gemm(torch.device("cuda", 0)) is False


def test_edges_dead_expert_zero_act_top_excluded():
    """Never-routed experts (act_top == 0.0) are marked dead in compute_expert_edges."""
    src_text = (REPO / "scripts/pipeline/edges.py").read_text()
    assert "alive[m] = (out_top[m].isfinite() & (out_top[m] > 0)).to(dev)" in src_text
    out_top = torch.tensor([0.0, 1.5, float("nan"), float("inf"), -0.1, 0.01])
    alive = out_top.isfinite() & (out_top > 0)
    assert alive.tolist() == [False, True, False, False, False, True]


# ---------------------------------------------------------------------------
# 4. reads.py chunk cache & chunked lists() + reads_at_firings.py fixes
# ---------------------------------------------------------------------------


def test_reads_chunk_cond_cache_deduplicates_and_bounds(monkeypatch):
    """_CHUNK_COND_CACHE avoids recomputing conditioned_lens/head_write_lens on chunked models and bounds RAM."""
    reads = _load_script("scripts/pipeline/reads.py", "r3_reads")
    reads._clear_lens_caches()
    monkeypatch.setattr(reads, "_use_lens_chunks", lambda: True)
    calls = {"cond": [], "hw": []}

    def _fake_cond(_model, kind, _fit, device=None, layers=None):
        calls["cond"].append((kind, list(layers)))
        return torch.stack([torch.full((4, 4), float(l + 1)) for l in layers])

    def _fake_hw(_model, side, _fit, conditioned=True, device=None, layers=None):
        calls["hw"].append((side, conditioned, list(layers)))
        return torch.stack([torch.full((4, 4), float(l + 10)) for l in layers])

    monkeypatch.setattr(reads.lenses, "conditioned_lens", _fake_cond)
    monkeypatch.setattr(reads.lenses, "head_write_lens", _fake_hw)
    # Cap allows at most 3 tensors of 4x4 fp32 (64 bytes each -> 192 bytes)
    monkeypatch.setattr(reads, "_CHUNK_COND_MAX_BYTES", 3 * 4 * 4 * 4)

    try:
        # First call computes layers [0, 1] and caches both
        a = reads._fetch_cond_lens("S_out", "fit", [0, 1], "cpu")
        assert calls["cond"] == [("S_out", [0, 1])]
        # Second call hits cache with zero recomputation
        b = reads._fetch_cond_lens("S_out", "fit", [0, 1], "cpu")
        assert calls["cond"] == [("S_out", [0, 1])]
        for l in (0, 1):
            assert torch.equal(a[l], b[l])

        # hw_cond layer 0 fits (3rd slot), layer 1 exceeds cap and stays uncached without evicting existing entries
        h1 = reads._fetch_hw_lens("R", "fit", [0, 1], conditioned=True, dev="cpu")
        assert reads._CHUNK_COND_BYTES <= 3 * 4 * 4 * 4
        assert len(calls["hw"]) == 1
        h2 = reads._fetch_hw_lens("R", "fit", [0, 1], conditioned=True, dev="cpu")
        # Layer 0 was cached, only layer 1 had to be fetched again
        assert calls["hw"][-1] == ("R", True, [1])
        assert torch.equal(h1[0], h2[0]) and torch.equal(h1[1], h2[1])
    finally:
        reads._clear_lens_caches()
        assert len(reads._CHUNK_COND_CACHE) == 0
        assert reads._CHUNK_COND_BYTES == 0


def test_reads_lists_chunked_exact_parity():
    """Chunked reads.lists() (4 layers at a time) produces bit-exact fp32 output vs full-tensor computation."""
    reads = _load_script("scripts/pipeline/reads.py", "r3_reads")
    torch.manual_seed(40)
    L, H, V = 10, 6, 128
    keep = torch.arange(1000, 1000 + V, dtype=torch.int64)
    z = torch.randn(L, H, V, dtype=torch.float16)
    z[0] = float("nan")         # entire layer absent (e.g. L0 qk_self_R)
    z[3, 4:] = float("nan")     # partial layer (fewer heads than grid max)
    z[7, :2] = float("nan")     # another partial layer crossing a 4-layer chunk boundary

    for neg in (True, False):
        cols_chunked: dict = {}
        cols_full: dict = {}
        reads.lists(cols_chunked, "ov_R", z, keep, neg=neg, dev="cpu", chunk_layers=4)
        reads.lists(cols_full, "ov_R", z.float(), keep, neg=neg, dev="cpu", chunk_layers=L)
        assert set(cols_chunked) == set(cols_full)
        for k in cols_full:
            if k.endswith("_ids"):
                assert cols_chunked[k].equals(cols_full[k]), k
            elif k.endswith("_val"):
                a = np.asarray(cols_chunked[k].flatten().to_numpy(zero_copy_only=False), dtype=np.float32)
                b = np.asarray(cols_full[k].flatten().to_numpy(zero_copy_only=False), dtype=np.float32)
                np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
                np.testing.assert_array_equal(a[~np.isnan(a)], b[~np.isnan(b)])


def test_reads_at_firings_shared_cache_and_chunk_scaling(monkeypatch):
    """Shared CPU cache deduplicates S_out, hw_R, read_metric; _mean_z_chunk scales inversely with d."""
    raf = _load_script("scripts/checks/reads_at_firings.py", "r3_reads_at_firings")
    raf._clear_shared_cache()

    assert raf._mean_z_chunk(64, 5120) == 256
    assert raf._mean_z_chunk(64, 4096) == 256
    assert raf._mean_z_chunk(64, 2048) == 512
    assert raf._mean_z_chunk(64, 512) == 2048

    # Parity of mean_z across different chunk sizes
    torch.manual_seed(41)
    N, V, d, K = 300, 128, 32, 16
    vecs = torch.randn(N, d)
    table = torch.randn(V, d)
    tok = torch.randint(0, V, (N, K))
    ok = torch.ones(N, K, dtype=torch.bool)
    perm = torch.randperm(N)
    m1, n1 = raf.mean_z(vecs, table, tok, ok, perm)
    monkeypatch.setattr(raf, "_mean_z_chunk", lambda _k, _d: 64)
    m2, n2 = raf.mean_z(vecs, table, tok, ok, perm)
    assert torch.allclose(m1, m2, atol=1e-6, equal_nan=True)
    assert torch.allclose(n1, n2, atol=1e-6, equal_nan=True)

    # Shared cache deduplication
    counts = {"s_out": 0, "hw_r": 0, "rm": 0}

    def _fake_s_out(_model, _kind, _fit, device=None, layers=None):
        counts["s_out"] += len(layers)
        return torch.stack([torch.full((4, 4), float(l)) for l in layers])

    def _fake_hw_r(_model, _side, _fit, conditioned=True, device=None, layers=None):
        counts["hw_r"] += len(layers)
        return torch.stack([torch.full((4, 4), float(l + 10)) for l in layers])

    def _fake_rm(_model, J, s2, sigma_in):
        counts["rm"] += 1
        return J + 1.0

    monkeypatch.setattr(raf.lenses, "conditioned_lens", _fake_s_out)
    monkeypatch.setattr(raf.lenses, "head_write_lens", _fake_hw_r)
    monkeypatch.setattr(raf.metric, "read_metric", _fake_rm)
    monkeypatch.setattr(raf.metric, "s2", lambda _m, _s, _l, _d: torch.eye(4))

    try:
        k1, j1 = raf._shared_lenses([0, 1, 2], "cpu")
        k2, j2 = raf._shared_lenses([0, 1, 2], "cpu")
        k3 = raf._get_s_out_cond([0, 1], "cpu")
        assert counts["s_out"] == 2  # layers 0 and 1 computed once across 3 calls
        assert counts["hw_r"] == 3   # layers 0, 1, 2 computed once across 2 calls
        assert torch.equal(k1[0], k2[0]) and torch.equal(k1[0], k3[0])
        assert torch.equal(j1[2], j2[2])

        J = torch.eye(4)
        g1 = raf._get_read_metric_in(1, J, None, torch.eye(4))
        g2 = raf._get_read_metric_in(1, J, None, None)  # cache hit needs no sigma_in
        assert counts["rm"] == 1
        assert torch.equal(g1, g2)
    finally:
        raf._clear_shared_cache()
        assert len(raf._SHARED_CACHE) == 0
        assert raf._SHARED_CACHE_BYTES == 0


def test_reads_at_firings_qk_silent_floor_matches_metadata(tmp_path):
    """In reads_at_firings.firings(site='qk'), silent_floor is computed separately for side='k' and side='q',
    matching metadata.py / index.py when k and q have distinct medians < 1.0."""
    raf = _load_script("scripts/checks/reads_at_firings.py", "r3_reads_at_firings")

    # k has median 0.2 -> sf_k = 0.05 * 0.2 = 0.01
    # q has median 0.8 -> sf_q = 0.05 * 0.8 = 0.04
    # Pooled median is 0.4 -> sf_pooled = 0.02, misclassifying k=0.015 (live!) and q=0.03 (silent!).
    k_acts = [0.005, 0.015, 0.20, 0.20, 0.40, 0.40]
    q_acts = [0.030, 0.80, 0.80, 0.80, 0.80, 0.80]
    act_top = k_acts + q_acts
    sides = ["k"] * len(k_acts) + ["q"] * len(q_acts)
    n = len(act_top)

    tab = pa.table({
        "side": pa.array(sides, pa.string()),
        "top_doc": fixed(torch.zeros((n, TOP), dtype=torch.int32)),
        "top_pos": fixed(torch.zeros((n, TOP), dtype=torch.int32)),
        "top_val": fixed(torch.ones((n, TOP), dtype=torch.float32)),
        "act_top": pa.array(act_top, pa.float32()),
        "cur_mode": pa.array([0.0] * n, pa.float32()),
        "next_mode": pa.array([0.0] * n, pa.float32()),
    })
    p = tmp_path / "L00.parquet"
    pq.write_table(tab, p)

    flat = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    start = torch.tensor([0, 4], dtype=torch.long)
    kidx = torch.arange(4, dtype=torch.long)

    fr = raf.firings(lambda *_a, **_kw: p, 0, flat, start, kidx, site="qk")

    # Reference matching metadata.py / index.py
    sf_k = silent_floor(k_acts, 0, site="qk")
    sf_q = silent_floor(q_acts, 0, site="qk")
    expected = torch.tensor([v < sf_k for v in k_acts] + [v < sf_q for v in q_acts], dtype=torch.bool)
    assert sf_k == pytest.approx(0.01)
    assert sf_q == pytest.approx(0.04)
    assert expected.tolist() == [True, False, False, False, False, False, True, False, False, False, False, False]
    assert torch.equal(fr["silent"], expected)

    # Confirm the old pooled floor would have disagreed on both boundary poles
    pooled_sf = silent_floor(act_top, 0, site="qk")
    assert pooled_sf == pytest.approx(0.02)
    assert not torch.equal(torch.tensor(act_top) < pooled_sf, expected)


# ---------------------------------------------------------------------------
# 5. kq_matches.py cross-document induction boundary guard
# ---------------------------------------------------------------------------


def test_kq_matches_induction_no_cross_doc_leak():
    """A match at k_local == 0 in document d > 0 must not read the last token of document d - 1."""
    kqm = _load_script("scripts/checks/kq_matches.py", "r3_kq_matches")
    # Doc 0: [10, 20, 99] (len 3, ends with token 99 at flat index 2)
    # Doc 1: [30, 99, 40, 30] (starts at base=3; k_local=0 is flat index 3, whose preceding flat index 2 is 99!)
    flat = np.array([10, 20, 99, 30, 99, 40, 30], dtype=np.int64)
    base = np.array([3, 3, 3], dtype=np.int64)
    # Pair 0: q_local=1 (tok 99), k_local=0 (tok 30) -> flat[3-1]=99 == flat[4], MUST be False (cross-doc)!
    # Pair 1: q_local=3 (tok 30), k_local=1 (tok 99) -> flat[3+1-1]=30 == flat[6], MUST be True (true within-doc induction)!
    # Pair 2: q_local=2 (tok 40), k_local=1 (tok 99) -> flat[3+1-1]=30 != 40, False.
    q = np.array([1, 3, 2], dtype=np.int64)
    k = np.array([0, 1, 1], dtype=np.int64)

    r = kqm.rates(flat, base + q, base + k, k_local=k)
    assert r["induction"].tolist() == [False, True, False]
    assert r["previous"].tolist() == [True, False, True]
    assert r["near"].tolist() == [True, True, True]
    assert r["same"].tolist() == [False, False, False]
