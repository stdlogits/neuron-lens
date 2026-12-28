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


# ===========================================================================
# R4-Fix-2 tests
# ===========================================================================


# ---------------------------------------------------------------------------
# R4-Fix-2.1: edges.py compute() pre-filter + sparse extraction + dense fallback
# ---------------------------------------------------------------------------


def _brute_force_compute(edges, layer_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
                         stats: tuple, k: int, signs: tuple[int, ...]) -> tuple[list, list, torch.Tensor]:
    """Exact brute-force dense reference for ``edges.compute()`` (no column pre-filtering, no sparse path)."""
    rms, _rms_in, mlp_scale, scalars, attn_scale = stats
    L = len(layer_data)
    d, f = layer_data[0][0].shape
    P_cnt = len(signs)
    floor = edges.SIGMAS / d ** 0.5
    rot = torch.linalg.qr(torch.randn(d, d, dtype=torch.float32, generator=torch.Generator().manual_seed(0)))[0]
    ins = [edges._empty(P_cnt * f, k, "cpu") for _ in range(L)]
    outs = [edges._empty(P_cnt * f, k, "cpu") for _ in range(L)]
    prev = torch.full((L, 2, P_cnt * f), float("nan"))
    for m in range(1, L):
        _, _, read, s2 = layer_data[m]
        read_w = edges.metric.whiten_cov(read, s2)
        in_m = edges._empty(P_cnt * f, k, "cpu")
        for l in range(m):
            w_raw, act_l, _, _ = layer_data[l]
            norm = edges.metric.vec_norm(w_raw.T, s2).squeeze(1)
            w = w_raw / norm.clamp_min(1e-30)[None, :]
            size = act_l * torch.cat([norm] * P_cnt)
            g_scale = edges._path_gain(l, "mlp", m, "mid", mlp_scale, scalars, attn_scale, None) / rms[m].item()
            g_sgn = -1.0 if g_scale < 0 else 1.0
            g_abs = abs(g_scale)
            c = read @ w
            ac = c.abs()
            if l == m - 1:
                prev[m, 0] = ac.amax(1)
                prev[m, 1] = (read_w @ (rot @ edges.metric.whiten_vec(w, s2, dim=0))).abs().amax(1)
            ok = ac >= floor
            c_ok = torch.where(ok, ac, -1.0)
            top_out = c_ok.T.contiguous().topk(min(k, c.shape[0]), dim=1).indices
            c_out = c.T.gather(1, top_out)
            ok_out = c_out.abs() >= floor
            out_l = outs[l]
            for p_idx, sgn in enumerate(signs):
                cols_p = torch.arange(f) + p_idx * f
                sz_p = size[cols_p]
                sc_in = torch.where(ok & (sz_p > 0) & (g_abs > 0), ac * (sz_p * g_abs), -1.0)
                top_in = sc_in.topk(min(k, sc_in.shape[1]), dim=1).indices
                c_in = (sgn * g_sgn) * c.gather(1, top_in)
                p_in = c_in * (sz_p[top_in] * g_abs)
                in_m = edges.merge(in_m, (sc_in.gather(1, top_in), l * P_cnt * f + cols_p[top_in], p_in, c_in), k)
                cos_p = (sgn * g_sgn) * c_out
                push_p = cos_p * (sz_p[:, None] * g_abs)
                sc_out = torch.where(ok_out & (sz_p[:, None] > 0) & (g_abs > 0), push_p.abs(), -1.0)
                new = edges.merge(tuple(t[cols_p] for t in out_l), (sc_out, m * P_cnt * f + top_out, push_p, cos_p), k)
                for t, v in zip(out_l, new):
                    t[cols_p] = v
            outs[l] = out_l
        ins[m] = in_m
    return ins, outs, prev


def _assert_edge_lists_equal(got_list: list, ref_list: list, label: str, atol: float = 1e-5) -> None:
    assert len(got_list) == len(ref_list)
    for layer_idx, (g, r) in enumerate(zip(got_list, ref_list)):
        g_sc, g_id, g_push, g_cos = g
        r_sc, r_id, r_push, r_cos = r
        g_ok = g_sc > 0
        r_ok = r_sc > 0
        assert torch.equal(g_ok, r_ok), f"{label} L{layer_idx}: valid mask mismatch"
        if g_ok.any():
            assert torch.equal(g_id[g_ok], r_id[r_ok]), f"{label} L{layer_idx}: top-k ids mismatch"
            assert (g_sc[g_ok] - r_sc[r_ok]).abs().max().item() < atol, f"{label} L{layer_idx}: score diff"
            assert (g_push[g_ok] - r_push[r_ok]).abs().max().item() < atol, f"{label} L{layer_idx}: push diff"
            assert (g_cos[g_ok] - r_cos[r_ok]).abs().max().item() < atol, f"{label} L{layer_idx}: cos diff"


@pytest.mark.parametrize("regime", ["sparse", "dense"])
def test_r4_edges_compute_sparse_and_dense_parity(monkeypatch, regime: str):
    """Perf P0-2: edges.compute() pre-filtering + sparse extraction (~0.1% hits, dead cols, l == m-1 near)
    and dense fallback (>10% hits, no c_ok) match brute-force dense reference to <1e-5."""
    edges = _load_script("scripts/pipeline/edges.py", "r4_edges")
    torch.manual_seed(201 if regime == "sparse" else 202)

    L = 4
    k = 8
    signs = (1, -1)
    P_cnt = len(signs)
    if regime == "sparse":
        # High d -> floor = 5 / sqrt(256) = 0.3125; inject ~0.1-0.5% strong hits above floor
        d, f = 256, 64
        cb_tile = P_cnt * f * P_cnt * 24  # force multi-chunk tiling (cb = 24 < f = 64)
    else:
        # Small d -> floor = 5 / sqrt(16) = 1.25 (use sigmas=1.0 -> floor=0.25 so >10% of random cosines pass)
        d, f = 32, 40
        cb_tile = P_cnt * f * P_cnt * 16  # force multi-chunk tiling (cb = 16 < f = 40)
        monkeypatch.setattr(edges, "SIGMAS", 1.0)

    layer_data = []
    for l in range(L):
        a_m = torch.randn(d, d) * (0.2 / d ** 0.5)
        s2 = a_m @ a_m.T + torch.eye(d) * (1.0 + 0.1 * l)
        w = torch.randn(d, f)
        read = torch.randn(P_cnt * f, d)
        read = read / edges.metric.cov_norm(read, s2).clamp_min(1e-30)
        act = torch.rand(P_cnt * f) * 2.0 + 0.1
        # Dead-activation columns (both poles 0) — must be kept on l == m - 1 for `near`, skipped on l < m - 1!
        act[0] = 0.0
        act[f + 0] = 0.0
        act[5] = 0.0
        act[f + 5] = 0.0
        # One-sided dead column (+ pole 0, - pole live)
        act[7] = 0.0
        # Zero-norm write column (norm == 0, act > 0) — must be pre-filtered before GEMM on all layers
        w[:, 3] = 0.0
        if regime == "sparse":
            # Inject a sparse handful (~0.2%) of aligned pairs well above floor = 0.3125
            if l > 0:
                prev_w = layer_data[l - 1][0]
                for row_i, col_j in [(0, 1), (0, 2), (2, 7), (f + 4, 1), (f + 9, 10), (11, 20), (f + 15, 25)]:
                    v = prev_w[:, col_j]
                    if v.norm() > 0:
                        read[row_i] = 0.7 * (v / v.norm()) + 0.3 * read[row_i]
                        read[row_i] = read[row_i] / edges.metric.cov_norm(read[row_i:row_i + 1], s2).clamp_min(1e-30)
                # Make dead-act column 0 strongly aligned with row 1 so `near` on l == m - 1 detects if it was wrongly dropped!
                v0 = prev_w[:, 0]
                read[1] = v0 / v0.norm()
                read[1] = read[1] / edges.metric.cov_norm(read[1:2], s2).clamp_min(1e-30)
        layer_data.append((w, act, read, s2))

    # Include a negative layer scalar to verify g_sgn sign folding in both sparse and dense paths
    stats = (
        torch.tensor([1.2, 1.5, 1.8, 2.1]),
        torch.tensor([1.0, 1.0, 1.0, 1.0]),
        torch.tensor([0.9, 1.1, 0.8, 1.0]),
        torch.tensor([1.0, -0.95, 1.05, 1.0]),
        torch.tensor([1.0, 1.0, 1.0, 1.0]),
    )

    monkeypatch.setattr(edges, "SIGNS", signs)
    monkeypatch.setattr(edges, "P", P_cnt)
    monkeypatch.setattr(edges, "_bar_stats", lambda _dev: None)
    monkeypatch.setattr(edges, "_tile", lambda _dev: cb_tile)
    monkeypatch.setattr(edges, "poles", lambda layer, _dev: tuple(t.clone() for t in layer_data[layer]))

    # Track path invocations & GEMM column widths to prove sparse/dense branches and pre-filtering actually ran!
    path_hits = {"sparse": 0, "dense": 0, "gemm_cols": []}
    orig_sparse = edges._update_block_sparse
    orig_dense = edges._update_block_dense
    orig_gemm = edges._gemm

    def _spy_sparse(*a, **kw):
        path_hits["sparse"] += 1
        return orig_sparse(*a, **kw)

    def _spy_dense(*a, **kw):
        path_hits["dense"] += 1
        return orig_dense(*a, **kw)

    def _spy_gemm(a, b, **kw):
        path_hits["gemm_cols"].append(b.shape[1])
        return orig_gemm(a, b, **kw)

    monkeypatch.setattr(edges, "_update_block_sparse", _spy_sparse)
    monkeypatch.setattr(edges, "_update_block_dense", _spy_dense)
    monkeypatch.setattr(edges, "_gemm", _spy_gemm)

    got_ins, got_outs, _, _, got_prev = edges.compute(k, "cpu", stats=stats)
    ref_ins, ref_outs, ref_prev = _brute_force_compute(edges, layer_data, stats, k, signs)

    if regime == "sparse":
        assert path_hits["sparse"] > 0 and path_hits["dense"] == 0
    else:
        assert path_hits["dense"] > 0

    # Pre-filtering dropped at least the 1 norm==0 col on l==m-1 and 3 dead cols (2 zero-act + 1 zero-norm) on l<m-1
    assert sum(path_hits["gemm_cols"]) < L * (L - 1) // 2 * f

    _assert_edge_lists_equal(got_ins, ref_ins, f"{regime}-in")
    _assert_edge_lists_equal(got_outs, ref_outs, f"{regime}-out")
    # `prev` (including `near` with live-norm act==0 column 0 on l == m - 1!) must match exactly
    assert torch.allclose(got_prev[1:], ref_prev[1:], atol=1e-5)


# ---------------------------------------------------------------------------
# R4-Fix-2.2: drivers.py expert_drivers (l in nl & l not in nl) + _qk_sides_with_proj native dtype
# ---------------------------------------------------------------------------


def test_r4_drivers_expert_drivers_both_paths_and_compact_tap(monkeypatch):
    """Perf P1-1: expert_drivers filters t==0 BEFORE experts.outputs on l in nl (saving 16/17 work),
    and Tap(compact=True, rows=t==0) on experts-only layers (l in xl and l not in nl) produces exact parity."""
    from transformers import Qwen3MoeConfig, Qwen3MoeModel
    from neuron_lens.models import experts as exp_mod

    drv = _load_script("scripts/pipeline/drivers.py", "r4_drivers")
    torch.manual_seed(210)

    cfg = Qwen3MoeConfig(
        vocab_size=32, hidden_size=16, intermediate_size=24, moe_intermediate_size=12,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        num_experts=6, num_experts_per_tok=2, decoder_sparse_step=1,
    )
    model = Qwen3MoeModel(cfg).float().eval().requires_grad_(False)
    mlp = model.layers[0].mlp

    D, B, Tp = 3, 4, 17
    x = torch.randn(D * B, Tp, cfg.hidden_size)

    # Path A: l in xl and l in nl (Tap collects all Tp=17 tokens, compact=True)
    cap_all = {}
    tap_all = exp_mod.Tap(mlp, lambda r: cap_all.__setitem__("r", r), compact=True)
    with torch.inference_mode():
        mlp(x)
    tap_all.remove()
    r_all = cap_all["r"]
    assert r_all.gate is None and r_all.shared_gate is None and r_all.shared_weight is None
    assert len(r_all.rows) == D * B * Tp * cfg.num_experts_per_tok

    # Path B: l in xl and l not in nl (experts-only Tap filters rows to t == 0, compact=True)
    cap_at0 = {}
    rows_fn = lambda shape: (torch.arange(shape[1], device=x.device) == 0).expand(shape).reshape(-1)
    tap_at0 = exp_mod.Tap(mlp, lambda r: cap_at0.__setitem__("r", r), rows=rows_fn, compact=True)
    with torch.inference_mode():
        mlp(x)
    tap_at0.remove()
    r_at0 = cap_at0["r"]
    assert r_at0.gate is None
    assert len(r_at0.rows) == D * B * cfg.num_experts_per_tok  # 17x fewer routed pairs!
    assert (r_at0.rows % Tp == 0).all()

    # Reference computation on all rows then filtering t == 0
    at = (r_all.rows % Tp == 0).nonzero().squeeze(1)
    key_ref = ((r_all.rows[at] // Tp) % B) * r_all.E + r_all.expert[at]
    norm_ref = exp_mod.outputs(mlp, r_all.expert[at], r_all.act[at], norms=True)
    ref_out = torch.zeros(B * r_all.E).index_add_(0, key_ref, norm_ref).view(B, r_all.E).T / D
    ref_w = torch.zeros(B * r_all.E).index_add_(0, key_ref, r_all.weight[at]).view(B, r_all.E).T / D

    # Spy on experts.outputs to verify Path A only passes t == 0 pairs (D*B*k, NOT D*B*17*k)
    seen_lens = []
    orig_outputs = drv.experts.outputs

    def _spy_outputs(m_, e_, act_, norms=False):
        seen_lens.append(len(e_))
        return orig_outputs(m_, e_, act_, norms=norms)

    monkeypatch.setattr(drv.experts, "outputs", _spy_outputs)

    out_a, w_a = drv.expert_drivers(mlp, r_all, D, B, only_at0=False)
    out_b_fast, w_b_fast = drv.expert_drivers(mlp, r_at0, D, B, only_at0=True)
    out_b_safe, w_b_safe = drv.expert_drivers(mlp, r_at0, D, B, only_at0=False)

    expected_n = D * B * cfg.num_experts_per_tok
    assert seen_lens == [expected_n, expected_n, expected_n]

    for (got_o, got_w) in ((out_a, w_a), (out_b_fast, w_b_fast), (out_b_safe, w_b_safe)):
        assert torch.allclose(got_o, ref_out, atol=1e-6)
        assert torch.allclose(got_w, ref_w, atol=1e-6)


def test_r4_drivers_qk_sides_native_dtype_no_weight_upcast(monkeypatch):
    """Perf P2-1: _qk_sides_with_proj runs w.qkv and w.z in native checkpoint dtype (casting x if needed,
    never upcasting huge w.qkv/w.z to fp32) with exact fp32 parity and tight bf16 parity."""
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
    from relp.layers import delta_pattern_prefix, delta_pattern_suffix_key
    from neuron_lens.units import qk as qk_neurons

    drv = _load_script("scripts/pipeline/drivers.py", "r4_drivers")
    torch.manual_seed(211)

    cfg = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"],
    )
    m_f32 = Qwen3_5TextModel(cfg).float().eval().requires_grad_(False)
    la_f32 = m_f32.layers[0].linear_attn
    m_bf16 = Qwen3_5TextModel(cfg).eval().requires_grad_(False)
    m_bf16.load_state_dict(m_f32.state_dict())
    m_bf16.to(torch.bfloat16)
    la_bf16 = m_bf16.layers[0].linear_attn

    D_q, B_q, P_q, S_q = 2, 3, 6, 5
    x_pre = torch.randn(D_q, P_q, 32)
    x_suf = torch.randn(D_q * B_q, S_q, 32)

    with torch.inference_mode():
        pre_q = qk_neurons.sides(la_f32, x_pre, final=True)["state"]
        pre_dn = delta_pattern_prefix(la_f32, x_pre)
        ref_sides = qk_neurons.sides(la_f32, x_suf, state=pre_q)
        ref_key = delta_pattern_suffix_key(la_f32, pre_dn, x_suf)

        # 1. fp32 checkpoint: exact <1e-6 parity
        got_f32, proj_f32 = drv._qk_sides_with_proj(la_f32, x_suf, state=pre_q)
        key_f32 = drv._delta_suffix_key_from_proj(pre_dn, *proj_f32)
        assert torch.allclose(got_f32["key"], ref_sides["key"], atol=1e-6)
        assert torch.allclose(got_f32["read"], ref_sides["read"], atol=1e-6)
        assert torch.allclose(key_f32, ref_key, atol=1e-5)

        # 2. bf16 checkpoint with both bf16 x and fp32 x: w.qkv and w.z must stay bfloat16 in F.linear!
        seen_linear_dtypes: list[tuple[int, torch.dtype, torch.dtype]] = []
        orig_linear = drv.F.linear

        def _spy_linear(inp, weight, bias=None):
            seen_linear_dtypes.append((weight.shape[0], inp.dtype, weight.dtype))
            return orig_linear(inp, weight, bias)

        monkeypatch.setattr(drv.F, "linear", _spy_linear)
        qkv_out_dim = drv.delta_parts(la_bf16).qkv.shape[0]
        z_out_dim = drv.delta_parts(la_bf16).z.shape[0]

        for x_in in (x_suf.to(torch.bfloat16), x_suf.float()):
            seen_linear_dtypes.clear()
            got_bf16, proj_bf16 = drv._qk_sides_with_proj(la_bf16, x_in, state=pre_q)
            key_bf16 = drv._delta_suffix_key_from_proj(pre_dn, *proj_bf16)
            qkv_calls = [dt for out_d, _in_dt, dt in seen_linear_dtypes if out_d == qkv_out_dim]
            z_calls = [dt for out_d, _in_dt, dt in seen_linear_dtypes if out_d == z_out_dim]
            assert qkv_calls == [torch.bfloat16], f"expected bf16 w.qkv linear, got {seen_linear_dtypes}"
            assert z_calls == [torch.bfloat16], f"expected bf16 w.z linear, got {seen_linear_dtypes}"
            assert got_bf16["key"].dtype == torch.float32 and got_bf16["read"].dtype == torch.float32
            assert (got_bf16["key"] - ref_sides["key"]).abs().max().item() < 1e-2
            assert (got_bf16["read"] - ref_sides["read"]).abs().max().item() < 1e-2
            assert (key_bf16 - ref_key).abs().max().item() < 1e-2


# ---------------------------------------------------------------------------
# R4-Fix-2.3: edges_in_context.py sparse MoE piggybacked cos + norms
# ---------------------------------------------------------------------------


def test_r4_edges_in_context_sparse_piggyback_cos_parity(monkeypatch):
    """Perf P2-2: edges_in_context.Model.sources piggybacks cos (and norms on first batch) onto Stream.sources
    for sparse MoE stacks, avoiding a second layer_write_reads sweep with exact <1e-5 parity."""
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as q35_moe
    from neuron_lens.models import experts as exp_mod, geometry, registry
    from neuron_lens.sources import stream as stream_mod
    from neuron_lens.units import ov as ov_neurons

    eic = _load_script("scripts/checks/edges_in_context.py", "r4_edges_in_context")
    torch.manual_seed(220)

    cfg = Qwen3_5MoeTextConfig(
        vocab_size=48, hidden_size=24, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=2, head_dim=12,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=12, linear_value_head_dim=12,
        linear_conv_kernel_dim=4,
        layer_types=["full_attention", "full_attention", "full_attention"],
        num_experts=6, num_experts_per_tok=2,
        moe_intermediate_size=8, shared_expert_intermediate_size=6,
    )
    stack = q35_moe.Qwen3_5MoeTextModel(cfg).float().eval().requires_grad_(False)
    fake_id = "test/tiny-qwen35-moe"
    geo = [
        geometry.Layer(2, 2, 12, False, "full_attention", f"layers.{i}.", i, deltanet=False, gated=True)
        for i in range(3)
    ]

    monkeypatch.setattr(stream_mod, "MODEL", fake_id)
    monkeypatch.setattr(eic, "MODEL", fake_id)
    monkeypatch.setattr(eic, "P", 2)
    monkeypatch.setattr(eic, "SIGNS", (1, -1))
    monkeypatch.setattr(geometry, "layout", lambda _m: geo)
    monkeypatch.setattr(geometry, "max_heads", lambda _m: 2)
    monkeypatch.setattr(geometry, "centred", lambda _m: False)
    monkeypatch.setattr(geometry, "centre", lambda x, _m: x)
    monkeypatch.setattr(ov_neurons, "layers", lambda _m: [])
    monkeypatch.setattr(ov_neurons, "width", lambda _m, _l=None: 0)
    monkeypatch.setattr(ov_neurons, "fitted", lambda _m, _l=None: False)
    monkeypatch.setattr(registry, "text_config", lambda _m: cfg)

    a_s2 = torch.randn(cfg.hidden_size, cfg.hidden_size) * 0.1
    s2_fixed = a_s2 @ a_s2.T + torch.diag(torch.linspace(0.5, 2.0, cfg.hidden_size))
    monkeypatch.setattr(eic.metric, "s2", lambda _m, _site, _layer, _dev: s2_fixed.to(_dev))
    f = exp_mod.stack_width(stack)  # 6 * 8 + 6 = 54
    lobe_vec = torch.ones(2 * f)
    lobe_vec[3::7] = -1.0  # exercise SiLU negative-lobe read rows too
    monkeypatch.setattr(eic, "lobe_signs", lambda _layer: lobe_vec)

    flow = stream_mod.Stream(stack)
    assert flow.sparse is True

    m_obj = eic.Model.__new__(eic.Model)
    m_obj.stack = stack
    m_obj.dev = "cpu"
    m_obj.flow = flow
    m_obj.L = 3
    m_obj.f = f
    m_obj.H = flow.n_heads
    m_obj.act_top = torch.rand(3, 2 * f) + 0.1
    m_obj.mlp_scale = torch.tensor([1.0, 1.0, 1.0])
    m_obj._norms_M = None
    m_obj._norms = None
    m_obj._lobe = {}

    M = 2
    seqs1 = [torch.randint(0, cfg.vocab_size, (6,)), torch.randint(0, cfg.vocab_size, (8,)),
             torch.randint(0, cfg.vocab_size, (5,))]
    seqs2 = [torch.randint(0, cfg.vocab_size, (7,)), torch.randint(0, cfg.vocab_size, (6,))]
    neuron1 = torch.tensor([2, 19, 50])  # routed + shared expert neurons
    pole1 = torch.tensor([1, -1, 1])
    neuron2 = torch.tensor([5, 49])
    pole2 = torch.tensor([-1, 1])

    # Spy on experts.layer_write_reads to prove ONLY 1 sweep (M=2 calls per batch, not 2*M=4!)
    write_read_calls: list[int] = []
    orig_lwr = exp_mod.layer_write_reads

    def _spy_lwr(lay, r, w_down=None):
        write_read_calls.append(r.shape[0])
        return orig_lwr(lay, r, w_down=w_down)

    monkeypatch.setattr(exp_mod, "layer_write_reads", _spy_lwr)

    got1 = m_obj.sources(M, neuron1, pole1, seqs1)
    assert len(write_read_calls) == M, f"expected 1 sweep ({M} calls), got {len(write_read_calls)}"
    assert all(n == 2 * len(seqs1) for n in write_read_calls)

    write_read_calls.clear()
    got2 = m_obj.sources(M, neuron2, pole2, seqs2)
    assert len(write_read_calls) == M
    assert all(n == 2 * len(seqs2) for n in write_read_calls)

    # Compare both batches against the exact old two-pass reference (layer_rows.blocks() norms + separate layer_reads)
    monkeypatch.setattr(exp_mod, "layer_write_reads", orig_lwr)
    ref_norms = [
        torch.cat([eic.metric.vec_norm(w, s2_fixed).squeeze(1)
                   for _, w in exp_mod.layer_rows(stack.layers[l])["write"].blocks()])
        for l in range(M)
    ]
    for l in range(M):
        assert torch.allclose(m_obj._norms[l], ref_norms[l], atol=1e-6)

    for seqs, neuron, pole, got in ((seqs1, neuron1, pole1, got1), (seqs2, neuron2, pole2, got2)):
        B = len(seqs)
        t = torch.tensor([len(s) - 1 for s in seqs])
        ids = torch.zeros(B, max(map(len, seqs)), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r_i, s in enumerate(seqs):
            ids[r_i, :len(s)], mask[r_i, :len(s)] = s, 1
        cap = {}
        lay = stack.layers[M]
        hooks = flow.hooks(cap, lambda h, _B=B, _t=t: h[torch.arange(_B), _t], upto=M)
        hooks.append(lay.mlp.register_forward_pre_hook(lambda _m, _a: (_ for _ in ()).throw(eic.Stop)))
        try:
            with torch.inference_mode():
                stack(input_ids=ids, attention_mask=mask, use_cache=False)
        except eic.Stop:
            pass
        finally:
            for h in hooks:
                h.remove()
        u = torch.arange(B)
        acts = torch.cat([cap["a", l][u] for l in range(M)], 1)
        sign = acts.sign()
        g_rows, u_rows, _ = flow.read_rows(lay, M, neuron, 1.0)
        gamma = eic.anatomy.norm_scale(lay, eic.anatomy.parts(lay).n2, g_rows.shape[1])
        a_hat = (g_rows * gamma) / eic.metric.cov_norm(g_rows * gamma, s2_fixed)
        b_hat = (u_rows * gamma) / eic.metric.cov_norm(u_rows * gamma, s2_fixed)
        lobe = lobe_vec[neuron + f * (pole < 0)][:, None]
        c_b = torch.where(lobe < 0, -pole[:, None] * b_hat, a_hat + pole[:, None] * b_hat)
        c_b = c_b / eic.metric.cov_norm(c_b, s2_fixed)

        ref_got = flow.sources(cap, M, neuron, u, acts_raw=acts)
        ref_cos = torch.cat([flow.layer_reads(c_b, l) / ref_norms[l] for l in range(M)], 1) * sign
        size = m_obj.act_top[:M] * torch.stack(ref_norms).repeat(1, 2)
        gain = torch.stack([m_obj.mlp_scale[l] * flow.scalars[l:M].prod() for l in range(M)])
        ref_push = ref_cos * size.flatten()[got["pid"]] * gain[got["pid"].div(2 * f, rounding_mode="floor")]

        assert (got["cos"] - ref_cos).abs().max().item() < 1e-5
        assert (got["push"] - ref_push).abs().max().item() < 1e-5
        for key in ("emb", "heads", "mlp", "const", "g", "a"):
            assert (got[key] - ref_got[key]).abs().max().item() < 1e-5, key


# ---------------------------------------------------------------------------
# R4-Fix-2.4: graph.py incremental queries filter coalesced L<m>.parquet by coexisting stage shards
# ---------------------------------------------------------------------------


def _edge_row(src_site, src_layer, src_unit, src_pole, dst_site, dst_layer, dst_unit, dst_pole,
              channel, mechanism, value, aux=0.5, rank_in=0, rank_out=0) -> pa.Table:
    from neuron_lens.data import graph
    return graph.make_table(
        src_site=src_site, src_layer=np.array([src_layer], np.int16),
        src_unit=np.array([src_unit], np.int32), src_pole=np.array([src_pole], np.int8),
        dst_site=dst_site, dst_layer=np.array([dst_layer], np.int16),
        dst_unit=np.array([dst_unit], np.int32), dst_pole=np.array([dst_pole], np.int8),
        channel=channel, mechanism=mechanism,
        value=np.array([value], np.float32), aux=np.array([aux], np.float32),
        rank_in=np.array([rank_in], np.int16), rank_out=np.array([rank_out], np.int16),
    )


def _edge_keys(tab: pa.Table) -> list[tuple]:
    cols = ("src_site", "src_layer", "src_unit", "src_pole",
            "dst_site", "dst_layer", "dst_unit", "dst_pole",
            "channel", "mechanism")
    rows = [tuple(tab.column(c)[i].as_py() for c in cols) for i in range(tab.num_rows)]
    vals = [round(float(tab.column("value")[i].as_py()), 4) for i in range(tab.num_rows)]
    return sorted((*r, v) for r, v in zip(rows, vals))


def test_r4_graph_coexisting_coalesced_and_stage_shards_no_duplicates(tmp_path, monkeypatch):
    """Correctness P2 #5: when L<m>.parquet and <stage>_L<m>.parquet coexist, read_incoming, read_outgoing,
    for_unit, and read_part(None, ...) filter L<m>.parquet by the complement of stage_owned_mask so queries
    match coalesce() exactly with zero duplicates and zero stale rows."""
    import shutil
    from neuron_lens.data import graph

    cat_pre = tmp_path / "pre"
    cat_post = tmp_path / "post"
    (cat_pre / "graph").mkdir(parents=True)

    # Layer 1 coalesced only (no coexisting shard)
    l1_coal = _edge_row("mlp", 0, 1, 1, "mlp", 1, 2, 1, "read", "weight", 0.30)
    graph.write_graph(l1_coal, cat_pre / "graph" / "L01.parquet")

    # Layer 2: coalesced L02.parquet has weights_mlp (2 stale edges), context_mlp (1 kept), weights_ov (1 kept)
    l2_coal = pa.concat_tables([
        _edge_row("mlp", 0, 1, 1, "mlp", 2, 5, 1, "read", "weight", 0.11),        # replaced by fresh weights_mlp_L02
        _edge_row("mlp", 1, 2, 1, "mlp", 2, 6, 1, "read", "weight", 0.22),        # stale (removed in fresh weights_mlp_L02)
        _edge_row("mlp", 0, 1, 1, "mlp", 2, 5, 1, "read", "context_driven", 0.44), # untouched context_mlp
        _edge_row("ov", 1, 3, 1, "mlp", 2, 5, 1, "read", "weight", 0.55),         # untouched weights_ov
    ])
    graph.write_graph(l2_coal, cat_pre / "graph" / "L02.parquet")

    # Fresh weights_mlp_L02 shard updates value 0.11 -> 0.99 and drops (1,2 -> 2,6)
    l2_fresh_w = _edge_row("mlp", 0, 1, 1, "mlp", 2, 5, 1, "read", "weight", 0.99)
    graph.write_graph(l2_fresh_w, cat_pre / "graph" / "weights_mlp_L02.parquet")

    # Layer 3: coalesced L03.parquet has weights_mlp + context_mlp; fresh EMPTY context_mlp_L03 drops stale context_mlp
    l3_coal = pa.concat_tables([
        _edge_row("mlp", 2, 5, 1, "mlp", 3, 7, 1, "read", "weight", 0.70),
        _edge_row("mlp", 2, 5, 1, "mlp", 3, 7, 1, "read", "context_driven", 0.80),
    ])
    graph.write_graph(l3_coal, cat_pre / "graph" / "L03.parquet")
    graph.write_graph(graph.empty_table(), cat_pre / "graph" / "context_mlp_L03.parquet")

    # Duplicate directory and run coalesce() on `post` as ground truth
    shutil.copytree(cat_pre, cat_post)

    monkeypatch.setattr(graph, "catalog_dir", lambda m: cat_post if m == "post" else cat_pre)
    graph.coalesce("post")

    # 1. read_incoming on L2 (both unfiltered and mechanism-filtered)
    in_pre = graph.read_incoming(2, "mlp", model="pre")
    in_post = graph.read_incoming(2, "mlp", model="post")
    assert in_pre.num_rows == 3  # fresh weights_mlp + kept context_mlp + kept weights_ov (NO stale 0.11 or 0.22!)
    assert _edge_keys(in_pre) == _edge_keys(in_post)

    in_w_pre = graph.read_incoming(2, "mlp", model="pre", src_site="mlp", mechanism="weight")
    assert in_w_pre.num_rows == 1
    assert float(in_w_pre.column("value")[0].as_py()) == pytest.approx(0.99, abs=1e-3)

    # 2. read_outgoing from L0 (spans L1, L2+weights_mlp_L02, L3+empty context_mlp_L03) and from L2
    out0_pre = graph.read_outgoing(0, "mlp", model="pre")
    out0_post = graph.read_outgoing(0, "mlp", model="post")
    assert out0_pre.num_rows == 3  # L1 weight(0.30) + L2 fresh weight(0.99) + L2 context_driven(0.44)
    assert _edge_keys(out0_pre) == _edge_keys(out0_post)

    out2_pre = graph.read_outgoing(2, "mlp", model="pre")
    out2_post = graph.read_outgoing(2, "mlp", model="post")
    assert out2_pre.num_rows == 1  # L3 weight(0.70); stale L3 context_driven(0.80) shadowed by empty context_mlp_L03!
    assert _edge_keys(out2_pre) == _edge_keys(out2_post)

    # 3. for_unit on (mlp, 2, 5, +1): both "in" (shadowed weights_mlp_L02) and "out" (shadowed empty context_mlp_L03)
    fu_pre = graph.for_unit("mlp", 2, 5, 1, model="pre")
    fu_post = graph.for_unit("mlp", 2, 5, 1, model="post")
    assert _edge_keys(fu_pre["in"]) == _edge_keys(fu_post["in"])
    assert _edge_keys(fu_pre["out"]) == _edge_keys(fu_post["out"])
    assert fu_pre["in"].num_rows == 3
    assert fu_pre["out"].num_rows == 1

    # 4. read_part(None, 2) also filters shadowed rows cleanly
    rp_pre = graph.read_part(None, 2, model="pre")
    rp_post = graph.read_part(None, 2, model="post")
    assert _edge_keys(rp_pre) == _edge_keys(rp_post)

    # 5. Multiple coexisting stage shards (weights_mlp_L02 + context_mlp_L02) union their masks
    l2_fresh_ctx = _edge_row("mlp", 0, 1, 1, "mlp", 2, 5, 1, "read", "context_driven", 0.77)
    graph.write_graph(l2_fresh_ctx, cat_pre / "graph" / "context_mlp_L02.parquet")
    in_multi = graph.read_incoming(2, "mlp", model="pre")
    assert in_multi.num_rows == 3
    vals_by_mech = {
        (in_multi.column("src_site")[i].as_py(), in_multi.column("mechanism")[i].as_py()):
            round(float(in_multi.column("value")[i].as_py()), 2)
        for i in range(in_multi.num_rows)
    }
    assert vals_by_mech == {("mlp", "weight"): 0.99, ("mlp", "context_driven"): 0.77, ("ov", "weight"): 0.55}


# ===========================================================================
# R5-Fix-2 tests
# ===========================================================================


# ---------------------------------------------------------------------------
# R5-Fix-2.1: edges.py pair(), compute_head_edges(), compute_expert_edges()
# ---------------------------------------------------------------------------


def _brute_force_pair(edges, read: torch.Tensor, write: torch.Tensor, act: torch.Tensor,
                      signs: tuple[int, ...], s2: torch.Tensor | None, gain: float,
                      lists_in: tuple, lists_out: tuple, src0: int, tgt0: int, k: int,
                      stride: int | None = None, pre: tuple | None = None) -> tuple[tuple, tuple]:
    """Exact unoptimized reference for ``edges.pair()``."""
    floor = edges.SIGMAS / write.shape[0] ** 0.5
    if pre is None:
        norm = edges.metric.vec_norm(write.T, s2).squeeze(1)
        w = write / norm.clamp_min(1e-30)
    else:
        w, norm = pre
    n, T = write.shape[1], len(read)
    stride = n if stride is None else stride
    c = read.float() @ w.float()
    ac = c.abs()
    ok = ac >= floor
    c_ok = torch.where(ok, ac, -1.0)
    topo = c_ok.T.contiguous().topk(min(k, T), dim=1).indices
    c_out = c.T.gather(1, topo)
    ok_out = c_out.abs() >= floor
    g_sgn = -1.0 if gain < 0 else 1.0
    g_abs = abs(gain)
    outs = tuple(t.clone() for t in lists_out)
    ins = tuple(t.clone() for t in lists_in)
    for p_idx, sgn in enumerate(signs):
        rows = torch.arange(n) + p_idx * n
        sz_abs = act[rows] * norm * g_abs
        sc_in = torch.where(ok & (sz_abs > 0), ac * sz_abs, -1.0)
        top = sc_in.topk(min(k, n), dim=1).indices
        c_in = (sgn * g_sgn) * c.gather(1, top)
        p_in = c_in * sz_abs[top]
        ids = src0 + p_idx * stride + top
        ins = edges.merge(ins, (sc_in.gather(1, top), ids, p_in, c_in), k)
        cos_p = (sgn * g_sgn) * c_out
        push_p = cos_p * sz_abs[:, None]
        sc_out = torch.where(ok_out & (sz_abs[:, None] > 0), push_p.abs(), -1.0)
        new = edges.merge(tuple(t[rows] for t in outs), (sc_out, tgt0 + topo, push_p, cos_p), k)
        for t, v in zip(outs, new):
            t[rows] = v
    return ins, outs


@pytest.mark.parametrize("regime", ["sparse", "dense"])
@pytest.mark.parametrize("use_bf16", [False, True])
def test_r5_edges_pair_parity_sparse_dense_bf16(monkeypatch, regime: str, use_bf16: bool):
    """Perf P1 #4 / P2 #8: edges.pair() live-column filter, BF16 GEMM (pre-cast read once), and sparse/dense paths
    match exact brute-force reference (<1e-5 fp32, <5e-3 bf16) including stride > n and negative gain."""
    edges = _load_script("scripts/pipeline/edges.py", "r5_edges")
    torch.manual_seed(301 if regime == "sparse" else 302)

    k = 6
    signs = (1, -1)
    if regime == "sparse":
        d, n, T = 256, 48, 36
        stride = 64  # wider OV grid stride > n
        monkeypatch.setattr(edges, "_tile", lambda _dev: 4 * T * 16)  # force multi-chunk tiling
    else:
        d, n, T = 32, 30, 24
        stride = 30
        monkeypatch.setattr(edges, "SIGMAS", 1.0)
        monkeypatch.setattr(edges, "_tile", lambda _dev: 4 * T * 12)

    a_m = torch.randn(d, d) * (0.2 / d ** 0.5)
    s2 = a_m @ a_m.T + torch.eye(d) * 1.2
    write = torch.randn(d, n)
    write[:, 4] = 0.0  # zero-norm column
    write[:, 11] = 0.0
    read = torch.randn(T, d)
    read = read / edges.metric.cov_norm(read, s2).clamp_min(1e-30)
    act = torch.rand(len(signs) * n) * 2.0 + 0.1
    # Both poles dead on cols 0, 9
    act[0] = act[n + 0] = 0.0
    act[9] = act[n + 9] = 0.0
    # One-sided dead pole on col 2
    act[2] = 0.0

    if regime == "sparse":
        # Inject strong hits well above floor = 5/16 = 0.3125 (and well separated so bf16 rounding doesn't swap ranks)
        for ti, nj, w_mix in [(0, 1, 0.85), (0, 2, 0.70), (3, 1, 0.80), (5, 7, 0.75), (12, 15, 0.90)]:
            v = write[:, nj]
            read[ti] = w_mix * (v / v.norm()) + (1.0 - w_mix) * read[ti]
            read[ti] = read[ti] / edges.metric.cov_norm(read[ti:ti + 1], s2).clamp_min(1e-30)

    gain = -0.73  # negative gain tests sign folding
    src0, tgt0 = 1000, 2000
    in0 = edges._empty(T, k, "cpu")
    out0 = edges._empty(len(signs) * n, k, "cpu")

    hits = {"sparse": 0, "dense": 0, "gemm_cols": [], "read_dtypes": []}
    orig_sp, orig_dn, orig_gemm = edges._update_block_sparse, edges._update_block_dense, edges._gemm

    def _spy_sp(*a, **kw):
        hits["sparse"] += 1
        return orig_sp(*a, **kw)

    def _spy_dn(*a, **kw):
        hits["dense"] += 1
        return orig_dn(*a, **kw)

    def _spy_gemm(a, b, **kw):
        hits["gemm_cols"].append(b.shape[1])
        hits["read_dtypes"].append(a.dtype)
        return orig_gemm(a, b, **kw)

    monkeypatch.setattr(edges, "_update_block_sparse", _spy_sp)
    monkeypatch.setattr(edges, "_update_block_dense", _spy_dn)
    monkeypatch.setattr(edges, "_gemm", _spy_gemm)

    got_in, got_out = edges.pair(read, write, act, signs, s2, gain, in0, out0, src0, tgt0, k, stride, bf16=use_bf16)
    ref_in, ref_out = _brute_force_pair(edges, read, write, act, signs, s2, gain,
                                        edges._empty(T, k, "cpu"), edges._empty(len(signs) * n, k, "cpu"),
                                        src0, tgt0, k, stride)

    # 4 dead columns (2 zero-norm + 2 both-poles-zero) must be filtered out before GEMM
    assert sum(hits["gemm_cols"]) == n - 4
    if use_bf16:
        assert all(dt == torch.bfloat16 for dt in hits["read_dtypes"])
    if regime == "sparse":
        assert hits["sparse"] > 0 and hits["dense"] == 0
    else:
        assert hits["dense"] > 0

    if not use_bf16:
        _assert_edge_lists_equal([got_in], [ref_in], f"pair-{regime}-fp32-in", atol=1e-5)
        _assert_edge_lists_equal([got_out], [ref_out], f"pair-{regime}-fp32-out", atol=1e-5)
    else:
        # Compare valid edges' cosine (<5e-3 abs) & push/score (<5e-3 rel/abs, matching bf16 7-bit mantissa)
        for label, g, r in (("in", got_in, ref_in), ("out", got_out, ref_out)):
            g_ok = g[0] > 0
            r_ok = r[0] > 0
            if regime == "sparse":
                assert torch.equal(g_ok, r_ok), f"pair-bf16-{label}: mask mismatch"
                assert torch.equal(g[1][g_ok], r[1][r_ok]), f"pair-bf16-{label}: ids mismatch"
                assert (g[3][g_ok] - r[3][r_ok]).abs().max().item() < 5e-3
                assert torch.allclose(g[2][g_ok], r[2][r_ok], rtol=5e-3, atol=5e-3)
            else:
                # Top-1 score closely matches ref even in dense random bf16
                both = g_ok[:, 0] & r_ok[:, 0]
                assert both.any()
                assert torch.allclose(g[0][both, 0], r[0][both, 0], rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("use_bf16", [False, True])
def test_r5_edges_compute_head_edges_parity_fp32_and_bf16(monkeypatch, use_bf16: bool, tmp_path):
    """Perf P2 #8: compute_head_edges() live-column filtering, f-tiling, and BF16 GEMM match brute-force
    reference (<1e-5 fp32, <5e-3 bf16)."""
    edges = _load_script("scripts/pipeline/edges.py", "r5_edges")
    torch.manual_seed(310)

    L, H, d, f, r_dim, k = 3, 4, 64, 32, 8, 4
    signs = (1, -1)
    P_cnt = len(signs)
    geo = [SimpleNamespace(layer=l, q_heads=H, head_dim=r_dim, kd=r_dim) for l in range(L)]

    # Build synthetic head operators, metrics, poles, and acts table
    ops_by_l = []
    s2_in_by_l = []
    s2_mid_by_l = []
    poles_by_l = []
    for l in range(L):
        a1 = torch.randn(d, d) * (0.15 / d ** 0.5)
        a2 = torch.randn(d, d) * (0.15 / d ** 0.5)
        s2_in = a1 @ a1.T + torch.eye(d) * (1.0 + 0.1 * l)
        s2_mid = a2 @ a2.T + torch.eye(d) * (1.1 + 0.1 * l)
        s2_in_by_l.append(s2_in)
        s2_mid_by_l.append(s2_mid)
        op = {"src": torch.randn(H, d, r_dim)}
        for c in edges.CHANNELS:
            op[c] = torch.randn(H, r_dim, d)
        ops_by_l.append(op)

        w = torch.randn(d, f)
        w[:, 3] = 0.0  # zero-norm dead column
        act = torch.rand(P_cnt * f) * 2.0 + 0.2
        act[0] = act[f + 0] = 0.0  # dead both poles
        act[5] = act[f + 5] = 0.0  # dead both poles
        act[7] = 0.0               # one-sided dead pole
        read = torch.randn(P_cnt * f, d)
        read = read / edges.metric.cov_norm(read, s2_mid).clamp_min(1e-30)
        poles_by_l.append((w, act, read, s2_mid))

    # Write minimal head acts table
    head_acts_p = tmp_path / "head_acts.parquet"
    pq.write_table(pa.table({"act_top": pa.array([1.2] * (L * H), pa.float32())}), head_acts_p)

    stats = (
        torch.tensor([1.1, 1.3, 1.5]),
        torch.tensor([1.0, 1.2, 1.4]),
        torch.tensor([0.9, 1.0, 1.1]),
        torch.tensor([1.0, 1.0, 1.0]),
        torch.tensor([0.95, 1.05, 1.0]),
    )

    monkeypatch.setattr(edges, "SIGMAS", 1.5)  # ensure plenty of edges pass floor
    monkeypatch.setattr(edges, "SIGNS", signs)
    monkeypatch.setattr(edges, "P", P_cnt)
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
                        lambda _m, g, _st, _ex, _d: {kk: vv.clone() for kk, vv in ops_by_l[g.layer].items()})
    monkeypatch.setattr(edges.metric, "s2", lambda _m, site, l, _d: (s2_in_by_l[l] if site == "in" else s2_mid_by_l[l]).clone())
    monkeypatch.setattr(edges, "poles", lambda l, _d: tuple(t.clone() for t in poles_by_l[l]))
    monkeypatch.setattr(edges, "write_poles", lambda l, _d: (poles_by_l[l][0].clone(), poles_by_l[l][1].clone()))
    monkeypatch.setattr(edges, "_tile", lambda _d: H * r_dim * 10)  # force fc = 10 < n_live = 29
    monkeypatch.setattr(edges, "_use_bf16_gemm", lambda _d: use_bf16)

    gemm_cols = []
    orig_gemm = edges._gemm

    def _spy_gemm(a, b, **kw):
        gemm_cols.append(b.shape[1])
        return orig_gemm(a, b, **kw)

    monkeypatch.setattr(edges, "_gemm", _spy_gemm)
    got = edges.compute_head_edges(k, "cpu", stats)

    # 3 dead columns filtered out on every (l < m, channel) pair; max chunk width <= fc = 10
    assert gemm_cols and max(gemm_cols) <= 10
    assert sum(gemm_cols) == (L * (L - 1) // 2) * len(edges.CHANNELS) * (f - 3)

    # Brute-force reference for Phase 2a (MLP -> attn)
    ref_h_in_pole = {c: edges._empty(L * H, k, "cpu") for c in edges.CHANNELS}
    ref_n_out_head = {c: [edges._empty(P_cnt * f, k, "cpu") for _ in range(L)] for c in edges.CHANNELS}
    for l in range(L - 1):
        w_l, act_l = poles_by_l[l][0], poles_by_l[l][1]
        p_ids = l * P_cnt * f + torch.arange(P_cnt * f)
        for m in range(l + 1, L):
            s2 = s2_in_by_l[m]
            rm = stats[1][m].item()
            h_rows_m = m * H + torch.arange(H)
            wnorm = edges.metric.vec_norm(w_l.T, s2).squeeze(1).clamp_min(1e-30)
            w_u = w_l / wnorm[None, :]
            size = act_l * torch.cat([wnorm] * P_cnt)
            gain_n = abs(edges._path_gain(l, "mlp", m, "in", stats[2], stats[3], stats[4], None))
            for c in edges.CHANNELS:
                R = ops_by_l[m][c]
                rnorm, q2 = edges._recv_stats(R, s2)
                fl = edges.cos_floor(1.0, q2, d, edges.SIGMAS)[:, None]
                cos_n = (R.reshape(H * r_dim, d) @ w_u).view(H, r_dim, f).norm(dim=1) / rnorm[:, None]
                cos = cos_n.repeat(1, P_cnt)
                push = cos * size[None, :] * gain_n / rm
                score = torch.where((cos >= fl) & (push > 0), push, -1.0)
                top = score.topk(min(k, P_cnt * f), dim=1).indices
                new = edges.merge(tuple(t[h_rows_m] for t in ref_h_in_pole[c]),
                                  (score.gather(1, top), p_ids[top], push.gather(1, top), cos.gather(1, top)), k)
                for t, v in zip(ref_h_in_pole[c], new):
                    t[h_rows_m] = v
                top = score.T.contiguous().topk(min(k, H), dim=1).indices
                pick = lambda t, top=top: t.T.gather(1, top)
                ref_n_out_head[c][l] = edges.merge(ref_n_out_head[c][l],
                                                   (pick(score), h_rows_m[top], pick(push), pick(cos)), k)

    for c in edges.CHANNELS:
        if not use_bf16:
            _assert_edge_lists_equal([got["h_in_pole"][c]], [ref_h_in_pole[c]], f"head-h_in_pole-{c}", atol=1e-5)
            _assert_edge_lists_equal(got["n_out_head"][c], ref_n_out_head[c], f"head-n_out_head-{c}", atol=1e-5)
        else:
            g_sc, r_sc = got["h_in_pole"][c][0], ref_h_in_pole[c][0]
            both = (g_sc > 0) & (r_sc > 0)
            assert both.any()
            assert torch.allclose(g_sc[both], r_sc[both], rtol=5e-3, atol=5e-3)


def test_r5_edges_chunked_go_and_low_vram_policy(monkeypatch):
    """Perf P1 #4: 3D chunked G_O in _expert_frobenius_gram matches 2D G_O & brute-force to <1e-5,
    and _cache_expert_o_gram disables full G_O caching on <=32 GiB GPUs when G_O > 512 MiB."""
    edges = _load_script("scripts/pipeline/edges.py", "r5_edges")
    torch.manual_seed(320)
    E_dst, E_src, I, I_l, d = 9, 7, 10, 8, 32
    O = torch.randn(E_dst, I, d)
    O = O / O.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
    src = torch.randn(E_src, d, I_l)
    src = src / src.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
    src[3].zero_()

    ref = (O.reshape(E_dst * I, d) @ src.permute(1, 0, 2).reshape(d, E_src * I_l)).view(E_dst, I, E_src, I_l).pow(2).sum((1, 3)).sqrt()
    G_O = edges._expert_o_gram(O)
    got_2d = edges._expert_frobenius_gram(G_O, src, chunk_size=3)
    got_3d = edges._expert_frobenius_gram(O, src, chunk_size=3, o_chunk_size=2)
    assert (ref - got_2d).abs().max().item() < 1e-5
    assert (ref - got_3d).abs().max().item() < 1e-5
    assert (got_2d - got_3d).abs().max().item() < 1e-6

    # Policy checks: 256 experts x d=2048 -> G_O = 4 GiB > 512 MiB
    b_24 = edges._Budget("cpu", limit=12 << 30)
    b_24.is_cpu = False
    monkeypatch.setattr(edges.dev_util, "total_memory", lambda _d: 24 << 30)
    assert edges._cache_expert_o_gram("cuda:0", 256, 2048, b_24) is False
    monkeypatch.setattr(edges.dev_util, "total_memory", lambda _d: 32 << 30)
    assert edges._cache_expert_o_gram("cuda:0", 256, 2048, b_24) is False
    # 80 GiB GPU with sufficient remaining budget caches full G_O
    monkeypatch.setattr(edges.dev_util, "total_memory", lambda _d: 80 << 30)
    b_80 = edges._Budget("cpu", limit=44 << 30)
    b_80.is_cpu = False
    assert edges._cache_expert_o_gram("cuda:0", 256, 2048, b_80) is True
    # Small G_O (<= 512 MiB) always caches even on 24 GiB GPU
    monkeypatch.setattr(edges.dev_util, "total_memory", lambda _d: 24 << 30)
    assert edges._cache_expert_o_gram("cuda:0", 16, 1024, b_24) is True


@pytest.mark.parametrize("use_bf16,chunk_go", [(False, False), (False, True), (True, True)])
def test_r5_edges_compute_expert_edges_step1_step3b_parity(monkeypatch, tmp_path, use_bf16: bool, chunk_go: bool):
    """Perf P0 #3 + P1 #4: compute_expert_edges() Step 1 (live-col filter + accumulated cos_n),
    Step 3b (single cos + skip ~alive[l] + single _both), and chunked G_O match brute-force (<1e-5 fp32, <5e-3 bf16)."""
    edges = _load_script("scripts/pipeline/edges.py", "r5_edges")
    torch.manual_seed(330)

    L, H, E, I, d, k = 3, 2, 6, 4, 48, 4
    f = E * I + 4  # routed experts + 4 shared-expert neurons = 28
    signs = (1, -1)
    P_cnt = len(signs)
    geo = [SimpleNamespace(layer=l, q_heads=H, head_dim=8, kd=8) for l in range(L)]

    s2_by = {}
    ops_head = []
    ops_exp = []
    poles_by = []
    act_top_exp = {}
    for l in range(L):
        for site in ("in", "mid", "out"):
            a_m = torch.randn(d, d) * (0.15 / d ** 0.5)
            s2_by[(site, l)] = a_m @ a_m.T + torch.eye(d) * (1.0 + 0.05 * l)
        oh = {"src": torch.randn(H, d, 8)}
        for c in edges.CHANNELS:
            oh[c] = torch.randn(H, 8, d)
        ops_head.append(oh)
        ops_exp.append({"L_in": torch.randn(E, I, I), "o": torch.randn(E, I, d), "r": torch.randn(E, d)})
        w = torch.randn(d, f)
        w[:, 2] = 0.0  # zero-norm column
        act = torch.rand(P_cnt * f) * 2.0 + 0.2
        act[0] = act[f + 0] = 0.0  # both poles dead
        act[7] = act[f + 7] = 0.0  # both poles dead
        read = torch.randn(P_cnt * f, d)
        read = read / edges.metric.cov_norm(read, s2_by[("mid", l)]).clamp_min(1e-30)
        poles_by.append((w, act, read, s2_by[("mid", l)]))
        at_e = torch.tensor([1.5, 0.0, 2.0, float("nan"), 1.2, 0.8])  # experts 1 (0.0) & 3 (NaN) are DEAD!
        act_top_exp[l] = at_e

    # Write minimal expert & head acts tables
    exp_acts_p = tmp_path / "exp_acts.parquet"
    layers_col = [l for l in range(L) for _ in range(E)]
    at_col = [float(act_top_exp[l][e]) for l in range(L) for e in range(E)]
    cg_col = [[0.5] * I for _ in range(L * E)]
    pq.write_table(pa.table({
        "layer": pa.array(layers_col, pa.int16()),
        "act_top": pa.array(at_col, pa.float32()),
        "mean_cg": pa.array(cg_col, pa.list_(pa.float32(), I)),
        "mean_cu": pa.array(cg_col, pa.list_(pa.float32(), I)),
    }), exp_acts_p)
    head_acts_p = tmp_path / "head_acts.parquet"
    pq.write_table(pa.table({"act_top": pa.array([1.0] * (L * H), pa.float32())}), head_acts_p)

    stats = (
        torch.tensor([1.1, 1.3, 1.5]),
        torch.tensor([1.0, 1.2, 1.4]),
        torch.tensor([0.9, 1.0, 1.1]),
        torch.tensor([1.0, 1.0, 1.0]),
        torch.tensor([0.95, 1.05, 1.0]),
    )

    monkeypatch.setattr(edges, "SIGMAS", 1.2)
    monkeypatch.setattr(edges, "SIGNS", signs)
    monkeypatch.setattr(edges, "P", P_cnt)
    monkeypatch.setattr(edges, "_bar_stats", lambda _dev: None)
    monkeypatch.setattr(edges, "acts_path", lambda: tmp_path / "no_acts.pt")
    monkeypatch.setattr(edges, "expert_table", lambda _name: exp_acts_p)
    monkeypatch.setattr(edges, "head_table", lambda _name: head_acts_p)
    monkeypatch.setattr(edges, "gridded", lambda arr: torch.from_numpy(arr).view(L, H))
    monkeypatch.setattr(edges.geometry, "layout", lambda _m: geo)
    monkeypatch.setattr(edges.geometry, "max_heads", lambda _m: H)
    monkeypatch.setattr(edges.geometry, "parallel", lambda _m: False)
    monkeypatch.setattr(edges.anatomy, "layer_parts", lambda _m, _l: SimpleNamespace(sparse=True))
    monkeypatch.setattr(edges.registry, "text_config", lambda _m: SimpleNamespace(hidden_size=d))
    monkeypatch.setattr(edges.experts, "width", lambda _m: f)
    monkeypatch.setattr(edges.head_ops, "operators",
                        lambda _m, g, _st, _ex, _d: {kk: vv.clone() for kk, vv in ops_head[g.layer].items()})
    monkeypatch.setattr(edges, "expert_ops",
                        lambda l, _d, _cg, _cu: {kk: vv.clone() for kk, vv in ops_exp[l].items()})
    monkeypatch.setattr(edges.metric, "s2", lambda _m, site, l, _d: s2_by[(site, l)].clone())
    monkeypatch.setattr(edges, "poles", lambda l, _d: tuple(t.clone() for t in poles_by[l]))
    monkeypatch.setattr(edges, "write_poles", lambda l, _d: (poles_by[l][0].clone(), poles_by[l][1].clone()))
    # Small tile forces multi-chunk tiling in Step 1 (fc=8 < n_live=25) and Step 3b (ec=2 < n_live_e=4)
    monkeypatch.setattr(edges, "_tile", lambda _d: max(P_cnt * f * I * 2, E * I * 8))
    monkeypatch.setattr(edges, "_use_bf16_gemm", lambda _d: use_bf16)
    monkeypatch.setattr(edges, "_cache_expert_o_gram", lambda *_a: not chunk_go)

    # Spy on _both calls to prove Step 3b calls _both ONCE per (m, l) pair (not per expert chunk!)
    step3b_both_shapes = []
    orig_both = edges._both

    def _spy_both(score, *a, **kw):
        if score.shape == (P_cnt * f, E):
            step3b_both_shapes.append(tuple(score.shape))
        return orig_both(score, *a, **kw)

    monkeypatch.setattr(edges, "_both", _spy_both)

    got = edges.compute_expert_edges(k, "cpu", stats)
    # Exactly L*(L-1)//2 = 3 (m, l) pairs -> exactly 3 Step-3b _both calls!
    assert len(step3b_both_shapes) == L * (L - 1) // 2

    # Reference brute-force for Step 1 (o) and Step 3b (expert -> pole) and Step 3a (expert -> expert o)
    ref_x_in_o = {m: edges._empty(E, k, "cpu") for m in range(L)}
    ref_n_out_o = [edges._empty(P_cnt * f, k, "cpu") for _ in range(L)]
    ref_n_in_exp = [edges._empty(P_cnt * f, k, "cpu") for _ in range(L)]
    ref_x_out = {l: edges._empty(E, k, "cpu") for l in range(L)}
    ref_x_in_exp_o = {m: edges._empty(E, k, "cpu") for m in range(L)}
    for m in range(1, L):
        _, _, read_m, s2_mid = poles_by[m]
        o_m = ops_exp[m]["o"]
        o_flat = o_m.reshape(E * I, d)
        rnorm, q2 = edges._recv_stats(o_m, s2_mid)
        fl_o1 = edges.cos_floor(1.0, q2, d, edges.SIGMAS)[:, None]
        x_rows = m * E + torch.arange(E)
        p_rows = torch.arange(P_cnt * f)
        for l in range(m):
            w_l, act_l = poles_by[l][0], poles_by[l][1]
            gain = abs(edges._path_gain(l, "mlp", m, "mid", stats[2], stats[3], stats[4], None)) / stats[0][m].item()
            wnorm = edges.metric.vec_norm(w_l.T, s2_mid).squeeze(1)
            w_u = w_l / wnorm.clamp_min(1e-30)[None, :]
            size = act_l * torch.cat([wnorm] * P_cnt)
            cos_n = (o_flat @ w_u).view(E, I, f).norm(dim=1) / rnorm[:, None]
            for p_idx in range(P_cnt):
                cols = torch.arange(f) + p_idx * f
                push = cos_n * size[cols][None, :] * gain
                score = torch.where((cos_n >= fl_o1) & (push > 0), push, -1.0)
                orig_both(score, push, cos_n, x_rows, l * P_cnt * f + cols, ref_x_in_o[m],
                          torch.arange(E), ref_n_out_o[l], cols, k)

            alive_l = act_top_exp[l].isfinite() & (act_top_exp[l] > 0)
            # L_in_cache is stored in bfloat16 (R6-Fix-2 P1 #7); verify exact <1e-5 parity against bf16-cached L_in
            # and <5e-3 parity against unquantized fp32 L_in below.
            L_in_ref = ops_exp[l]["L_in"].to(torch.bfloat16).float() if not use_bf16 else ops_exp[l]["L_in"]
            src = torch.bmm(w_l[:, :E * I].view(d, E, I).permute(1, 0, 2), L_in_ref) * alive_l[:, None, None]
            src_flat = src.permute(1, 0, 2).reshape(d, E * I)
            src_ids = l * E + torch.arange(E)
            unorm, p2 = edges._factor_stats(src, s2_mid)
            a_t = edges._expert_write_lengths(None, None, act_top_exp[l], src, s2_mid, l)
            # Step 3a o
            num = (o_flat @ src_flat).view(E, I, E, I).pow(2).sum((1, 3)).sqrt()
            cos3a = num / (rnorm[:, None] * unorm[None, :])
            fl3a = edges.cos_floor(p2[None, :], q2[:, None], d, edges.SIGMAS)
            push3a = cos3a * a_t[None, :] * gain
            score3a = torch.where((cos3a >= fl3a) & (push3a > 0), push3a, -1.0)
            orig_both(score3a, push3a, cos3a, x_rows, src_ids, ref_x_in_exp_o[m], torch.arange(E),
                      edges._empty(E, k, "cpu"), torch.arange(E), k)
            # Step 3b
            fl3b = edges.cos_floor(p2, 1.0, d, edges.SIGMAS)
            cos3b = (read_m @ src_flat).view(P_cnt * f, E, I).norm(dim=-1) / unorm[None, :]
            push3b = cos3b * a_t[None, :] * gain
            score3b = torch.where((cos3b >= fl3b[None, :]) & (push3b > 0), push3b, -1.0)
            orig_both(score3b, push3b, cos3b, m * P_cnt * f + p_rows, src_ids, ref_n_in_exp[m], p_rows,
                      ref_x_out[l], torch.arange(E), k)

    if not use_bf16:
        _assert_edge_lists_equal([got["x_in"]["o"][m] for m in range(L)], [ref_x_in_o[m] for m in range(L)], "exp-x_in-o", atol=1e-5)
        _assert_edge_lists_equal(got["n_out_expert"]["o"], ref_n_out_o, "exp-n_out-o", atol=1e-5)
        _assert_edge_lists_equal(got["n_in_expert"], ref_n_in_exp, "exp-n_in", atol=1e-5)
        _assert_edge_lists_equal([got["x_out"][l] for l in range(L)], [ref_x_out[l] for l in range(L)], "exp-x_out", atol=1e-5)
        _assert_edge_lists_equal([got["x_in_expert"]["o"][m] for m in range(L)], [ref_x_in_exp_o[m] for m in range(L)], "exp-x_in_exp-o", atol=1e-5)
    else:
        for m in range(1, L):
            g_sc, r_sc = got["n_in_expert"][m][0], ref_n_in_exp[m][0]
            both = (g_sc > 0) & (r_sc > 0)
            assert both.any()
            assert (g_sc[both] - r_sc[both]).abs().max().item() < 5e-3
        # Dead experts 1 and 3 must have zero outgoing edges in x_out
        for l in range(L - 1):
            assert (got["x_out"][l][0][1] <= 0).all()
            assert (got["x_out"][l][0][3] <= 0).all()

    # Verify non_blocking=True transfers exist in edges.py for spilled writes
    src_text = (REPO / "scripts/pipeline/edges.py").read_text()
    assert "units[l][0].to(dev, non_blocking=True).float()" in src_text
    assert "n_writes[l].to(dev, non_blocking=True).float()" in src_text
    assert "n_writes[l][:, :E * I_l].to(dev, non_blocking=True).float()" in src_text


# ---------------------------------------------------------------------------
# R5-Fix-2.2: reads_at_firings.py heads() chunked ov_R & mean_z() GPU accum
# ---------------------------------------------------------------------------


def test_r5_reads_at_firings_heads_chunked_ov_r_parity():
    """Perf P1 #5: _head_ov_r_scores in-place centering + V-chunking matches unchunked [V, Hl, hd] to <1e-5."""
    raf = _load_script("scripts/checks/reads_at_firings.py", "r5_raf")
    torch.manual_seed(340)

    V, d, Hl, hd, K = 113, 32, 6, 8, 9
    Wu = torch.randn(V, d)
    M_wo = torch.randn(d, Hl * hd)
    Bh = torch.randn(Hl, K, Hl, hd)
    kn_flat = torch.randint(0, V, (Hl * K,))

    # Unchunked reference matching original lines 725-741
    A = (Wu @ M_wo).view(V, Hl, hd)
    abar = A.mean(0)
    cov = torch.einsum("vhi,vhj->hij", A - abar, A - abar) / V
    An = A[kn_flat].view(Hl, K, Hl, hd)
    num = ((An - abar) * Bh).sum(-1)
    var = torch.einsum("hkgi,gij,hkgj->hkg", Bh, cov, Bh)
    ref = (num / var.clamp_min(1e-30).sqrt()).permute(0, 2, 1)

    # Test with small chunk_size (hits both V-chunking AND kn_flat chunking) and default 32_768
    for cs in (17, 32, raf._HEAD_OV_CHUNK):
        got = raf._head_ov_r_scores(Wu, M_wo, Bh, kn_flat, Hl, hd, chunk_size=cs)
        assert got.shape == ref.shape
        assert (got - ref).abs().max().item() < 1e-5, f"chunk_size={cs}: diff={(got - ref).abs().max().item()}"


def test_r5_reads_at_firings_mean_z_gpu_accum_parity(monkeypatch):
    """Perf P2 #7: mean_z() on-device accumulation matches unchunked fp32 reference with cap=None and cap=30.0."""
    raf = _load_script("scripts/checks/reads_at_firings.py", "r5_raf")
    torch.manual_seed(341)

    N, V, d, K = 150, 96, 24, 16
    vecs = torch.randn(N, d)
    vecs[5] = 0.0                # dead row
    vecs[12, 0] = float("nan")   # non-finite row
    table = torch.randn(V, d)
    tok = torch.randint(-1, V, (N, K))
    ok = (tok >= 0) & (torch.rand(N, K) > 0.25)
    ok[20] = False  # fewer than MIN_FIRINGS
    perm = torch.randperm(N)

    for cap in (None, 30.0):
        # Exact reference
        live = torch.isfinite(vecs).all(1) & (vecs.float().norm(dim=1) > 0)
        vc = torch.where(live[:, None], vecs, 0)
        sc = (vc @ table.T).float()
        if cap is not None:
            sc = torch.tanh(sc / cap) * cap
        sc_live = sc[live].double()
        mean = sc_live.mean(0).float()
        std = (sc_live.pow(2).mean(0) - sc_live.mean(0).pow(2)).clamp_min(1e-12).sqrt().float()
        ref_pair = []
        for v in (vc, vc[perm]):
            tt = tok.clamp_min(0)
            g = torch.einsum("ckd,cd->ck", table[tt], v).float()
            if cap is not None:
                g = torch.tanh(g / cap) * cap
            z = (g - mean[tt]) / std[tt]
            stat = (z * ok).sum(1) / ok.sum(1).clamp_min(1)
            live_v = v.float().norm(dim=1) > 0
            ref_pair.append(torch.where((ok.sum(1) >= raf.MIN_FIRINGS) & live_v, stat, torch.nan))

        monkeypatch.setattr(raf, "_mean_z_chunk", lambda _k, _d: 29)  # non-dividing chunk size
        got_m, got_n = raf.mean_z(vecs, table, tok, ok, perm, cap=cap)
        assert torch.allclose(got_m, ref_pair[0], atol=1e-6, equal_nan=True)
        assert torch.allclose(got_n, ref_pair[1], atol=1e-6, equal_nan=True)


# ---------------------------------------------------------------------------
# R5-Fix-2.3: reads.py dead expert eigvals skip, OMP_NUM_THREADS, non_blocking
# ---------------------------------------------------------------------------


def test_r5_reads_omp_threads_dead_experts_and_non_blocking(monkeypatch, tmp_path):
    """Perf P2 #10: _eigvals_workers respects OMP_NUM_THREADS, experts_reads skips dead experts before CPU fp64
    eigvals, and reads.lists() transfers with non_blocking=True."""
    reads = _load_script("scripts/pipeline/reads.py", "r5_reads")
    reads._clear_lens_caches()

    # 1. OMP_NUM_THREADS handling
    monkeypatch.setattr(reads.os, "cpu_count", lambda: 12)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert reads._eigvals_workers() == 12
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    assert reads._eigvals_workers() == 4
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    assert reads._eigvals_workers() == 1
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    assert reads._eigvals_workers() == 12
    monkeypatch.setenv("OMP_NUM_THREADS", "not_a_number")
    assert reads._eigvals_workers() == 12
    monkeypatch.setattr(reads.os, "cpu_count", lambda: 32)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert reads._eigvals_workers() == 16

    # 2. non_blocking=True in reads.lists()
    reads_src = (REPO / "scripts/pipeline/reads.py").read_text()
    assert "z[l0:l1].to(dev, non_blocking=True).float()" in reads_src

    # 3. experts_reads skips dead experts before CPU fp64 eigvals and outputs exact NaN for dead / exact values for live
    torch.manual_seed(350)
    E, I, d, V = 5, 4, 16, 40
    # Experts 1 and 3 are dead (all-zero cg and cu)
    cg = torch.randn(E, I).abs() + 0.1
    cu = torch.randn(E, I).abs() + 0.1
    cg[1].zero_()
    cu[1].zero_()
    cg[3].zero_()
    cu[3].zero_()

    exp_acts_p = tmp_path / "experts_acts.parquet"
    exp_reads_p = tmp_path / "experts_reads.parquet"
    pq.write_table(pa.table({
        "layer": pa.array([0] * E, pa.int16()),
        "unit": pa.array(list(range(E)), pa.int32()),
        "mean_cg": pa.array(cg.tolist(), pa.list_(pa.float32(), I)),
        "mean_cu": pa.array(cu.tolist(), pa.list_(pa.float32(), I)),
    }), exp_acts_p)

    keep = torch.arange(V, dtype=torch.int64)
    unembed = torch.randn(V, d).half()
    gamma = torch.ones(d)
    emb = torch.randn(V, d).half()
    w_dict = {
        "gate": torch.randn(E * I, d),
        "up": torch.randn(E * I, d),
        "write": torch.randn(d, E * I),
    }
    router_w = torch.randn(E, d)
    eye_d = torch.eye(d)

    monkeypatch.setattr(reads, "readout", lambda _dev, with_null=False: (keep, unembed, gamma, None, emb))
    monkeypatch.setattr(reads, "expert_table", lambda name: exp_acts_p if name == "acts" else exp_reads_p)
    monkeypatch.setattr(reads.geometry, "layout", lambda _m: [SimpleNamespace(q_heads=2)])
    monkeypatch.setattr(reads.geometry, "centre", lambda x, _m: x)
    monkeypatch.setattr(reads.anatomy, "skeleton", lambda _m: (None, SimpleNamespace(layers=[SimpleNamespace()])))
    monkeypatch.setattr(reads.anatomy, "layer_parts", lambda _m, _l: SimpleNamespace(n2="post_attention_layernorm"))
    monkeypatch.setattr(reads.anatomy, "module", lambda _lay, _name: None)
    monkeypatch.setattr(reads.projections, "_weights", lambda *_a, **_kw: {"r": router_w.clone()})
    monkeypatch.setattr(reads.projections, "norm_scale", lambda *_a, **_kw: None)
    monkeypatch.setattr(reads, "directions", lambda _m, _l, _d: {k: v.clone() for k, v in w_dict.items()})
    monkeypatch.setattr(reads, "_r_out_count", lambda _fit: 1)
    monkeypatch.setattr(reads, "_use_lens_chunks", lambda: False)
    monkeypatch.setattr(reads, "_fetch_cond_lens", lambda _k, _f, layers, _d: {l: eye_d.clone() for l in layers})
    monkeypatch.setattr(reads, "_fetch_raw_lens", lambda _k, _f, layers: {l: eye_d.clone() for l in layers})
    monkeypatch.setattr(reads, "_fetch_hess", lambda _k, _f, layers, hess_side="in": {l: eye_d.clone() for l in layers})
    monkeypatch.setattr(reads, "_read_metric", lambda *_a, **_kw: eye_d.clone())
    monkeypatch.setattr(reads, "_polar", lambda *_a, **_kw: eye_d.clone())
    monkeypatch.setattr(reads, "TOP", 4)
    monkeypatch.setattr(reads, "put", lambda cols, name, ids, vals: cols.__setitem__(f"{name}_ids", pa.array(ids.tolist())))

    eig_calls = []
    orig_eigvals = torch.linalg.eigvals

    def _spy_eigvals(mat):
        eig_calls.append(mat.shape)
        return orig_eigvals(mat)

    monkeypatch.setattr(torch.linalg, "eigvals", _spy_eigvals)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    reads.experts_reads([0], "cpu")

    # 3 live experts x 2 reads (ov_R, ov_S) = 6 eigvals calls (NOT 5 x 2 = 10!)
    assert len(eig_calls) == 6
    tab = pq.read_table(exp_reads_p)
    for col_name in ("ov_R_copy", "ov_S_copy"):
        vals = tab.column(col_name).to_numpy()
        assert np.isnan(vals[1]) and np.isnan(vals[3])
        assert np.isfinite(vals[0]) and np.isfinite(vals[2]) and np.isfinite(vals[4])


# ---------------------------------------------------------------------------
# R5-Fix-2.4: graph.py sort_table() bit-for-bit exactness across all paths
# ---------------------------------------------------------------------------


def test_r5_graph_sort_table_bit_exact_all_paths():
    """Perf P2 #9: packed sort_table() is 100% bit-for-bit identical to tab.sort_by(GRAPH_SORT_ORDER) across
    all sites, mechanisms, channels, negative poles, nullable ranks, ties (stability), 2-key (hi, lo), and fallback."""
    from neuron_lens.data import graph

    rng = np.random.default_rng(360)
    all_sites = list(graph.SITES)
    all_mechs = list(graph.MECHANISMS)
    all_chans = list(graph.CHANNELS)

    def _make_random_tab(n: int, *, sites=all_sites, mechs=all_mechs, chans=all_chans,
                         layers=(-1, 0), units=(0, 50), poles=(-1, 0, 1),
                         rank_vals=(0, 1, 2, 63, None)) -> pa.Table:
        dl = rng.integers(layers[0], layers[1] + 1, size=n, dtype=np.int16)
        du = rng.integers(units[0], units[1] + 1, size=n, dtype=np.int32)
        dp = rng.choice(np.array(poles, dtype=np.int8), size=n)
        ri_raw = [rank_vals[i] for i in rng.integers(0, len(rank_vals), size=n)]
        ro_raw = [rank_vals[i] for i in rng.integers(0, len(rank_vals), size=n)]
        return pa.table({
            "src_site": pa.array(rng.choice(all_sites, size=n), pa.string()),
            "src_layer": pa.array(rng.integers(0, 8, size=n, dtype=np.int16), pa.int16()),
            "src_unit": pa.array(np.arange(n, dtype=np.int32), pa.int32()),  # unique payload to verify tie stability!
            "src_pole": pa.array(rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=n), pa.int8()),
            "dst_site": pa.array(rng.choice(sites, size=n), pa.string()),
            "dst_layer": pa.array(dl, pa.int16()),
            "dst_unit": pa.array(du, pa.int32()),
            "dst_pole": pa.array(dp, pa.int8()),
            "channel": pa.array(rng.choice(chans, size=n), pa.string()),
            "mechanism": pa.array(rng.choice(mechs, size=n), pa.string()),
            "value": pa.array(rng.normal(size=n).astype(np.float32), pa.float32()),
            "aux": pa.array(rng.normal(size=n).astype(np.float32), pa.float32()),
            "rank_in": pa.array(ri_raw, pa.int16()),
            "rank_out": pa.array(ro_raw, pa.int16()),
        }, schema=graph.GRAPH_SCHEMA)

    ref_keys = [(c, "ascending") for c in graph.GRAPH_SORT_ORDER]

    # 1. Single-key 60-bit path: all 7 sites, 7 mechanisms, 12 channels, poles {-1, 0, +1}, nullable ranks,
    #    chunked table + deliberate heavy ties (low cardinality dst_unit -> many exact ties to test stability!)
    t1a = _make_random_tab(600, layers=(0, 3), units=(0, 4), poles=(-1, 0, 1), rank_vals=(0, 1, 63, None))
    t1b = _make_random_tab(400, layers=(0, 3), units=(0, 4), poles=(-1, 0, 1), rank_vals=(0, 1, 63, None))
    t1 = pa.concat_tables([t1a, t1b])  # multi-chunk table
    got1 = graph.sort_table(t1)
    ref1 = t1.sort_by(ref_keys)
    assert got1.equals(ref1), "60-bit single-key sort_table differed from Arrow sort_by"

    # Already-sorted table fast-path returns bit-identical result
    assert graph.sort_table(got1).equals(ref1)

    # Constant dst_site / mechanism / channel (coalesce group shape)
    t_const = _make_random_tab(300, sites=["mlp"], mechs=["weight"], chans=["read"],
                               layers=(5, 5), units=(0, 8), poles=(-1, 1), rank_vals=(0, 5, None))
    assert graph.sort_table(t_const).equals(t_const.sort_by(ref_keys))

    # 2. Full-range 106-bit (hi, lo) path: negative & large layers, negative & >2^24 units, extreme poles, ranks >126 & <0
    t2 = _make_random_tab(
        500,
        layers=(-5, 2000),
        units=(-100, (1 << 25)),
        poles=(-128, -1, 0, 1, 127),
        rank_vals=(-10, 0, 63, 200, 32767, None),
    )
    # Inject exact ties in the (hi, lo) path too
    t2 = pa.concat_tables([t2, t2.slice(0, 50)])
    got2 = graph.sort_table(t2)
    ref2 = t2.sort_by(ref_keys)
    assert got2.equals(ref2), "106-bit (hi, lo) sort_table differed from Arrow sort_by"

    # 3. Fallback path: unknown site / mechanism / channel strings
    t3 = _make_random_tab(
        100,
        sites=all_sites + ["zzz_custom", "aaa_custom"],
        mechs=all_mechs + ["custom_mech"],
        chans=all_chans + ["custom_chan"],
        layers=(0, 4),
        units=(0, 10),
    )
    got3 = graph.sort_table(t3)
    ref3 = t3.sort_by(ref_keys)
    assert got3.equals(ref3), "fallback sort_table differed from Arrow sort_by"


# ---------------------------------------------------------------------------
# R5-Fix-2.5: index.py site=="expert" live=np.ones(n, dtype=bool)
# ---------------------------------------------------------------------------


def test_r5_index_expert_units_live_always_true(tmp_path, monkeypatch):
    """Catalog P1 #4: units.parquet sets live=True for all expert rows (including silent/never-routed experts),
    matching the uniform contract across all 7 sites."""
    idx_mod = _load_script("scripts/pipeline/index.py", "r5_index")

    cat = tmp_path / "cat"
    (cat / "experts").mkdir(parents=True)
    # 3 experts at layer 0: unit 0 live & active, unit 1 act_top == 0 (silent), unit 2 act_top == NaN (silent)
    pq.write_table(pa.table({
        "layer": pa.array([0, 0, 0], pa.int16()),
        "unit": pa.array([0, 1, 2], pa.int32()),
        "act_top": pa.array([2.5, 0.0, float("nan")], pa.float32()),
        "act_max": pa.array([5.0, 0.0, float("nan")], pa.float32()),
        "rate": pa.array([0.1, 0.0, 0.0], pa.float32()),
        "cur_mode": pa.array([0.2, float("nan"), float("nan")], pa.float32()),
        "next_mode": pa.array([0.1, float("nan"), float("nan")], pa.float32()),
        "peak_tokens": pa.array(["foo", "", ""], pa.string()),
    }), cat / "experts" / "acts.parquet")

    fake_model = "test/tiny-moe"
    monkeypatch.setattr(idx_mod, "catalog_dir", lambda _m: cat)
    monkeypatch.setattr(idx_mod, "expert_table", lambda name, _m=fake_model: cat / "experts" / f"{name}.parquet")
    monkeypatch.setattr(idx_mod, "head_table", lambda name, _m=fake_model: cat / "heads" / f"{name}.parquet")
    monkeypatch.setattr(idx_mod, "neuron_table", lambda name, l, _m=fake_model, site="mlp": cat / f"{site}_neurons" / name / f"L{l:02d}.parquet")
    monkeypatch.setattr(idx_mod.geometry, "layout", lambda _m: [SimpleNamespace(q_heads=2)])
    monkeypatch.setattr(idx_mod.plans, "depth_bands", lambda _m: {"early": (0, 0)})
    monkeypatch.setattr(idx_mod.plans, "plan", lambda _m: None)
    monkeypatch.setattr(idx_mod.ov_neurons, "layers", lambda _m: [])
    monkeypatch.setattr(idx_mod.kq_neurons, "layers", lambda _m: [])
    monkeypatch.setattr(idx_mod.qk_neurons, "layers", lambda _m: [])
    monkeypatch.setattr(idx_mod.graph, "graph_dir", lambda _m: cat / "graph")

    out_path = idx_mod.build_units_index(fake_model)
    tab = pq.read_table(out_path)
    assert tab.num_rows == 3
    assert tab.column("site").to_pylist() == ["expert", "expert", "expert"]
    assert tab.column("silent").to_pylist() == [False, True, True]
    assert tab.column("live").to_pylist() == [True, True, True]


# ===========================================================================
# R6-Fix-2 tests
# ===========================================================================


# ---------------------------------------------------------------------------
# R6-Fix-2.1: edges.py _path_gain omits redundant BAR branch gains
# ---------------------------------------------------------------------------


def test_r6_edges_path_gain_no_bar_double_count():
    """Catalog P1 #1: _path_gain() on BAR models multiplies only by post-norm scale and BAR router weight,
    not by bar['mlp_gains'] / bar['attn_gains'] (already baked into mlp.writes / projections.ov / h_out)."""
    edges = _load_script("scripts/pipeline/edges.py", "r6_edges")
    mlp_scale = torch.tensor([1.2, 0.8, 1.5, 0.9])
    attn_scale = torch.tensor([0.7, 1.1, 0.6, 1.3])
    scalars = torch.tensor([1.0, 0.9, 1.1, 0.8])
    bar = {
        "rbs": 2,
        "mlp_gains": [0.35, 0.42, 0.51, 0.63],   # deliberately != 1.0 to catch double-counting
        "attn_gains": [1.75, 0.25, 1.40, 0.85],  # deliberately != 1.0 to catch double-counting
        "rw_a": [None, [0.5, 0.3, 0.2], [0.4, 0.35, 0.25], [0.2, 0.45, 0.35]],
        "rw_m": [[0.6, 0.4], [0.3, 0.7], [0.25, 0.5, 0.25], [0.1, 0.6, 0.3]],
    }
    # src_l=0 -> slot = 1 + 0//2 = 1; dst_m=2, mid -> rw_m[2][1] = 0.5
    assert edges._path_gain(0, "mlp", 2, "mid", mlp_scale, scalars, attn_scale, bar) == pytest.approx(1.2 * 0.5)
    assert edges._path_gain(0, "attn", 2, "mid", mlp_scale, scalars, attn_scale, bar) == pytest.approx(0.7 * 0.5)
    # src_l=2 -> slot = 1 + 2//2 = 2; dst_m=3, in -> rw_a[3][2] = 0.35
    assert edges._path_gain(2, "mlp", 3, "in", mlp_scale, scalars, attn_scale, bar) == pytest.approx(1.5 * 0.35)
    assert edges._path_gain(2, "attn", 3, "in", mlp_scale, scalars, attn_scale, bar) == pytest.approx(0.6 * 0.35)
    # rw_a[0] is None -> router weight defaults to 1.0
    assert edges._path_gain(0, "attn", 0, "in", mlp_scale, scalars, attn_scale, bar) == pytest.approx(0.7 * 1.0)
    # Non-BAR path unchanged
    assert edges._path_gain(0, "mlp", 3, "mid", mlp_scale, scalars, attn_scale, None) == pytest.approx(1.2 * 0.9 * 1.1)
    assert edges._path_gain(1, "attn", 3, "in", mlp_scale, scalars, attn_scale, None) == pytest.approx(1.1 * 0.9 * 1.1)


# ---------------------------------------------------------------------------
# R6-Fix-2.2: heads.py own_token_z/copy_score + reads.py chunked GQA OV/QK parity
# ---------------------------------------------------------------------------


def test_r6_heads_own_token_z_copy_score_and_gqa_chunked_parity(monkeypatch):
    """Perf P0 #1: chunked own_token_z, copy_score, and GQA unexpanded Bv/Kv head-chunking match
    unchunked einsum references to < 1e-5 on Gemma-4-12B-like GQA (Hl=16, kv=1, hd=512)."""
    from neuron_lens.units import heads as head_ops

    reads = _load_script("scripts/pipeline/reads.py", "r6_reads")

    def _ref_own_token_z(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        abar = A.mean(0)
        Ac = A - abar
        cov = torch.einsum("vhi,vhj->hij", Ac, Ac) / len(A)
        var = torch.einsum("vhi,hij,vhj->vh", B, cov, B)
        return ((A * B).sum(-1) - (B * abar).sum(-1)) / var.clamp_min(1e-30).sqrt()

    def _ref_copy_score(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        lam = torch.linalg.eigvals(torch.einsum("vhi,vhj->hij", B.float(), A.float()).cpu().double())
        return (lam.real.sum(-1) / lam.abs().sum(-1)).float()

    torch.manual_seed(601)
    # Force multi-chunk V loop inside own_token_z / copy_score (64 KiB scratch -> ~32 tokens/chunk for hd=512)
    monkeypatch.setattr(head_ops, "_HEAD_SCRATCH_BYTES", 64 * 1024)
    V, Hl, kvh, hd = 96, 16, 1, 512
    A_big = torch.randn(V, Hl, hd)
    B_kv = torch.randn(V, kvh, hd)
    B_full = B_kv.repeat_interleave(Hl // kvh, dim=1)

    A_snap = A_big[:, :1, :].clone()
    z_single = head_ops.own_token_z(A_big[:, :1, :], B_kv)
    assert torch.equal(A_big[:, :1, :], A_snap), "own_token_z must not mutate A in place when H==1"

    z_ref = _ref_own_token_z(A_big, B_full)
    c_ref = _ref_copy_score(A_big, B_full)
    z_got = head_ops.own_token_z(A_big, B_full)
    c_got = head_ops.copy_score(A_big, B_full)
    assert (z_got - z_ref).abs().max().item() < 1e-5
    assert (z_single - z_ref[:, :1]).abs().max().item() < 1e-5
    assert (c_got - c_ref).abs().max().item() < 1e-5

    # Verify _head_chunk sizing (Gemma 4 12B global layer: V=262144, Hl=16, hd=512 -> h_chunk=1)
    assert reads._head_chunk(16, 262144, 512) == 1
    assert reads._head_chunk(16, 65536, 128) == 8
    # Verify _gather_kv_chunk zero-copy when single head or rep==1, and exact indexing for GQA
    g1 = reads._gather_kv_chunk(B_kv, 5, 6, 16)
    assert g1.data_ptr() == B_kv.data_ptr() and torch.equal(g1, B_full[:, 5:6, :])
    g3 = reads._gather_kv_chunk(B_kv, 3, 6, 16)
    assert torch.equal(g3, B_full[:, 3:6, :])

    # Synthetic end-to-end chunked OV + QK parity (non-dividing h_chunk=3 and h_chunk=1, with B_h and bq)
    torch.manual_seed(602)
    V2, d, Hl2, kvh2, hd2 = 128, 48, 16, 1, 64
    Wu = torch.randn(V2, d)
    Xu = torch.randn(V2, d)
    Xu = Xu / Xu.norm(dim=1, keepdim=True)
    Ru = torch.randn(V2, d)
    Ru = Ru / Ru.norm(dim=1, keepdim=True)
    M_ov = torch.randn(d, Hl2 * hd2)
    Bv = torch.randn(V2, kvh2, hd2)
    Wk = torch.randn(kvh2 * hd2, d)
    Wq = torch.randn(Hl2 * hd2, d)
    bq = torch.randn(Hl2 * hd2)
    Ak = torch.randn(kvh2, hd2, hd2) * 0.2
    Aq = torch.randn(Hl2, hd2, hd2) * 0.2
    Rbar = torch.randn(Hl2, hd2, hd2) * 0.2
    B_h = torch.randn(Hl2, hd2, hd2) * 0.2
    q_mean = torch.randn(Hl2, hd2)

    # Unchunked reference
    A_ref = (Wu @ M_ov).view(V2, Hl2, hd2)
    B_ov_ref = Bv.repeat_interleave(Hl2 // kvh2, dim=1)
    ov_z_ref = _ref_own_token_z(A_ref, B_ov_ref).T
    ov_c_ref = _ref_copy_score(A_ref, B_ov_ref)
    Kv_ref = torch.einsum("gij,vgj->vgi", Ak, (Xu @ Wk.T).view(V2, kvh2, hd2)).repeat_interleave(Hl2 // kvh2, dim=1)
    Kr_ref = torch.einsum("hij,vhj->vhi", B_h, torch.einsum("hij,vhj->vhi", Rbar, Kv_ref))
    Qv_ref = torch.einsum("hij,vhj->vhi", Aq, (d ** 0.5 * (Xu @ Wq.T) + bq).view(V2, Hl2, hd2))
    Qr_ref = torch.einsum("hij,vhj->vhi", Aq, (d ** 0.5 * (Ru @ Wq.T) + bq).view(V2, Hl2, hd2))
    a_ref = torch.einsum("vhi,hi->vh", Kr_ref, q_mean)
    qk_s_ref = ((a_ref - a_ref.mean(0)) / a_ref.std(0).clamp_min(1e-6)).T
    qk_self_s_ref = _ref_own_token_z(Kr_ref, Qv_ref).T
    qk_self_r_ref = _ref_own_token_z(Kr_ref, Qr_ref).T

    # Chunked computation matching reads.py:heads()
    R_eff = torch.einsum("hij,hjk->hik", B_h, Rbar)
    Kv_u = torch.einsum("gij,vgj->vgi", Ak, (Xu @ Wk.T).view(V2, kvh2, hd2))
    M_ov_3 = M_ov.view(d, Hl2, hd2)
    for hc in (1, 3):
        ov_z_got = torch.empty(Hl2, V2)
        ov_c_got = torch.empty(Hl2)
        qk_s_got = torch.empty(Hl2, V2)
        qk_self_s_got = torch.empty(Hl2, V2)
        qk_self_r_got = torch.empty(Hl2, V2)
        for h0 in range(0, Hl2, hc):
            h1 = min(h0 + hc, Hl2)
            A_blk = (Wu @ M_ov_3[:, h0:h1, :].reshape(d, -1)).view(V2, h1 - h0, hd2)
            B_blk = reads._gather_kv_chunk(Bv, h0, h1, Hl2 // kvh2)
            ov_z_got[h0:h1] = head_ops.own_token_z(A_blk, B_blk).T
            ov_c_got[h0:h1] = head_ops.copy_score(A_blk, B_blk)

            Kv_blk = reads._gather_kv_chunk(Kv_u, h0, h1, Hl2 // kvh2)
            Kr_blk = torch.einsum("hij,vhj->vhi", R_eff[h0:h1], Kv_blk)
            a_blk = torch.einsum("vhi,hi->vh", Kr_blk, q_mean[h0:h1])
            qk_s_got[h0:h1] = ((a_blk - a_blk.mean(0)) / a_blk.std(0).clamp_min(1e-6)).T
            Wq_b, bq_b = Wq[h0 * hd2:h1 * hd2], bq[h0 * hd2:h1 * hd2]
            Qv_blk = torch.einsum("hij,vhj->vhi", Aq[h0:h1], (d ** 0.5 * (Xu @ Wq_b.T) + bq_b).view(V2, h1 - h0, hd2))
            Qr_blk = torch.einsum("hij,vhj->vhi", Aq[h0:h1], (d ** 0.5 * (Ru @ Wq_b.T) + bq_b).view(V2, h1 - h0, hd2))
            qk_self_s_got[h0:h1] = head_ops.own_token_z(Kr_blk, Qv_blk).T
            qk_self_r_got[h0:h1] = head_ops.own_token_z(Kr_blk, Qr_blk).T
        assert (ov_z_got - ov_z_ref).abs().max().item() < 1e-5
        assert (ov_c_got - ov_c_ref).abs().max().item() < 1e-5
        assert (qk_s_got - qk_s_ref).abs().max().item() < 1e-5
        assert (qk_self_s_got - qk_self_s_ref).abs().max().item() < 1e-5
        assert (qk_self_r_got - qk_self_r_ref).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# R6-Fix-2.3: stats.bh / average_ranks fp32 sort + edges_in_context 2-row chunks & prepare_down
# ---------------------------------------------------------------------------


def test_r6_stats_bh_average_ranks_fp32_sort_and_eic_prepare_down(monkeypatch):
    """Perf P0 #3 + Correctness P2 #4:
    - stats.bh preserves device & dtype;
    - stats.average_ranks sorts float32 inputs in float32 and float64 in float64 with exact tie parity;
    - edges_in_context 2-row Spearman matches full-batch to < 1e-6;
    - edges_in_context sparse MoE uses prepare_down (never down_fp32) on bf16 weights with exact parity."""
    from neuron_lens.data import stats

    # 1. stats.bh preserves dtype & device (CPU + MPS if available)
    for dt in (torch.float32, torch.float64, torch.float16):
        p = torch.tensor([0.04, 0.001, 0.2, 0.01, 0.5], dtype=dt)
        q = stats.bh(p)
        assert q.dtype == dt and q.device == p.device
        # Compare against fp64 reference
        order = p.double().argsort()
        ranked = p.double()[order] * len(p) / torch.arange(1, len(p) + 1, dtype=torch.float64)
        ref = torch.empty_like(ranked)
        ref[order] = ranked.flip(0).cummin(0).values.flip(0).clamp_max(1)
        assert torch.allclose(q.double(), ref, atol=1e-3 if dt == torch.float16 else 1e-6)
    if torch.backends.mps.is_available():
        p_mps = torch.tensor([0.04, 0.001, 0.2, 0.01], dtype=torch.float32, device="mps")
        q_mps = stats.bh(p_mps)
        assert q_mps.device.type == "mps" and q_mps.dtype == torch.float32
        assert torch.allclose(q_mps.cpu(), stats.bh(p_mps.cpu()), atol=1e-6)

    # 2. average_ranks sorts fp32 in fp32 and fp64 in fp64, matching exact fp64 reference
    sort_dtypes: list[torch.dtype] = []
    orig_sort = torch.sort

    def _spy_sort(t, *a, **kw):
        sort_dtypes.append(t.dtype)
        return orig_sort(t, *a, **kw)

    monkeypatch.setattr(torch, "sort", _spy_sort)
    torch.manual_seed(603)
    x32 = torch.randint(-6, 7, (7, 300)).float()
    x32[0] = 2.5  # constant row
    x32[1, :4] = torch.tensor([-0.0, 0.0, -0.0, 0.0])
    r32 = stats.average_ranks(x32)
    r64 = stats.average_ranks(x32.double())
    assert sort_dtypes == [torch.float32, torch.float64]
    assert torch.equal(r32, r64)

    # 1D parity too
    sort_dtypes.clear()
    r1_32 = stats.average_ranks(x32[2])
    r1_64 = stats.average_ranks(x32[2].double())
    assert sort_dtypes == [torch.float32, torch.float64]
    assert torch.equal(r1_32, r1_64)
    monkeypatch.setattr(torch, "sort", orig_sort)

    # 3. 2-row chunked Spearman matches full-batch to < 1e-6 (including odd B)
    eic = _load_script("scripts/checks/edges_in_context.py", "r6_edges_in_context")
    y32 = torch.randint(-6, 7, (7, 300)).float()
    y32[2] = 0.0
    ref_rho = eic._batched_pearson(stats.average_ranks(y32), stats.average_ranks(x32))
    chunk_rho = torch.empty(len(x32), dtype=torch.float32)
    for s in range(0, len(x32), 2):
        e = min(s + 2, len(x32))
        rc = stats.average_ranks(x32[s:e])
        rp = stats.average_ranks(y32[s:e])
        chunk_rho[s:e] = eic._batched_pearson(rp, rc)
    assert torch.equal(chunk_rho.isnan(), ref_rho.isnan())
    ok = ~ref_rho.isnan()
    assert (chunk_rho[ok] - ref_rho[ok]).abs().max().item() < 1e-6

    # Confirm measure() pops push/cos and chunks in rows of 2
    eic_src = (REPO / "scripts/checks/edges_in_context.py").read_text()
    assert 'src.pop("push")' in eic_src and 'src.pop("cos")' in eic_src
    assert "for s in range(0, B, 2):" in eic_src
    assert "experts.prepare_down(lay, r.device)" in eic_src

    # 4. Sparse MoE with bfloat16 down_proj uses prepare_down (returns None, never calls down_fp32)
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as q35_moe
    from neuron_lens.models import experts as exp_mod, geometry, registry
    from neuron_lens.sources import stream as stream_mod
    from neuron_lens.units import ov as ov_neurons

    torch.manual_seed(604)
    cfg = Qwen3_5MoeTextConfig(
        vocab_size=32, hidden_size=24, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=12,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=12, linear_value_head_dim=12,
        linear_conv_kernel_dim=4, layer_types=["full_attention", "full_attention"],
        num_experts=6, num_experts_per_tok=2, moe_intermediate_size=8, shared_expert_intermediate_size=6,
    )
    stack_f32 = q35_moe.Qwen3_5MoeTextModel(cfg).float().eval().requires_grad_(False)
    # Put down_proj in bfloat16 (keeping other params fp32 so forward runs in fp32 while down_proj triggers prepare_down -> None)
    with torch.no_grad():
        for lay in stack_f32.layers:
            lay.mlp.experts.down_proj.data = lay.mlp.experts.down_proj.data.to(torch.bfloat16)

    fake_id = "test/tiny-qwen35-bf16-down"
    geo = [geometry.Layer(2, 2, 12, False, "full_attention", f"layers.{i}.", i, deltanet=False, gated=True)
           for i in range(2)]
    monkeypatch.setattr(stream_mod, "MODEL", fake_id)
    monkeypatch.setattr(eic, "MODEL", fake_id)
    monkeypatch.setattr(eic, "P", 2)
    monkeypatch.setattr(eic, "SIGNS", (1, -1))
    monkeypatch.setattr(geometry, "layout", lambda _m: geo)
    monkeypatch.setattr(geometry, "max_heads", lambda _m: 2)
    monkeypatch.setattr(geometry, "centred", lambda _m: False)
    monkeypatch.setattr(geometry, "centre", lambda x, _m: x)
    monkeypatch.setattr(ov_neurons, "layers", lambda _m: [])
    monkeypatch.setattr(ov_neurons, "width", lambda _m, _l=None: 0)
    monkeypatch.setattr(ov_neurons, "fitted", lambda _m, _l=None: False)
    monkeypatch.setattr(registry, "text_config", lambda _m: cfg)
    s2_fixed = torch.eye(cfg.hidden_size)
    monkeypatch.setattr(eic.metric, "s2", lambda _m, _site, _layer, _dev: s2_fixed)
    f = exp_mod.stack_width(stack_f32)
    monkeypatch.setattr(eic, "lobe_signs", lambda _layer: torch.ones(2 * f))
    monkeypatch.setattr(exp_mod, "down_fp32", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("down_fp32 called!")))

    # Exercise the _layer_reads_with_cos norm & cos path directly on bf16 down_proj via prepare_down -> None
    assert exp_mod.prepare_down(stack_f32.layers[0], "cpu") is None
    lay0 = stack_f32.layers[0]
    w_src = lay0.mlp.experts.down_proj
    E_l, d_l, I_l = w_src.shape
    ref_norms = torch.cat([
        eic.metric.vec_norm(w_src.float().transpose(1, 2).reshape(-1, d_l), s2_fixed).squeeze(1),
        eic.metric.vec_norm(lay0.mlp.shared_expert.down_proj.weight.float().T, s2_fixed).squeeze(1),
    ])
    # Stream in 2-expert chunks (matching edges_in_context.py)
    parts = [eic.metric.vec_norm(w_src[e0:e0 + 2].to("cpu", torch.float32).transpose(1, 2).reshape(-1, d_l), s2_fixed).squeeze(1)
             for e0 in range(0, E_l, 2)]
    parts.append(eic.metric.vec_norm(lay0.mlp.shared_expert.down_proj.weight.to("cpu", torch.float32).T, s2_fixed).squeeze(1))
    assert torch.allclose(torch.cat(parts), ref_norms, atol=1e-6)


# ---------------------------------------------------------------------------
# R6-Fix-2.4: reads.py experts_reads fp32 eigvals + single persistent ThreadPoolExecutor
# ---------------------------------------------------------------------------


def test_r6_reads_experts_fp32_eigvals_async_pool_parity(monkeypatch, tmp_path):
    """Perf P1 #6: experts_reads runs CPU torch.linalg.eigvals in float32 via one persistent ThreadPoolExecutor
    across layers, matching fp64 eigvals to < 1e-4."""
    reads = _load_script("scripts/pipeline/reads.py", "r6_reads_exp")
    reads._clear_lens_caches()

    # 1. Direct fp32 vs fp64 copying-score parity on realistic BA = W_eff @ (X^T R @ W_down) matrices (I=64)
    torch.manual_seed(610)
    E_p, I_p, d_p, V_p = 8, 64, 96, 160
    X_p = torch.randn(V_p, d_p)
    X_p = X_p / X_p.norm(dim=1, keepdim=True)
    R_p = torch.randn(V_p, d_p)
    We_p = torch.randn(E_p, I_p, d_p) * 0.1
    Wd_p = torch.randn(E_p, d_p, I_p) * 0.1
    C_XR = X_p.T @ R_p
    BA = torch.bmm(We_p, torch.einsum("ab,ebi->eai", C_XR, Wd_p))
    lam64 = torch.linalg.eigvals(BA.double())
    ref_sc = (lam64.real.sum(-1) / lam64.abs().sum(-1)).float()
    got_sc = torch.tensor([reads._expert_copy_score_1(m) for m in BA.float().unbind(0)], dtype=torch.float32)
    assert (got_sc - ref_sc).abs().max().item() < 1e-4

    # 2. Multi-layer experts_reads uses ONE persistent ThreadPoolExecutor, fp32 eigvals, restores num_threads
    torch.manual_seed(611)
    E, I, d, V = 4, 8, 16, 40
    cg0 = torch.randn(E, I).abs() + 0.1
    cu0 = torch.randn(E, I).abs() + 0.1
    cg0[2].zero_()
    cu0[2].zero_()
    cg1 = torch.randn(E, I).abs() + 0.1
    cu1 = torch.randn(E, I).abs() + 0.1

    exp_acts_p = tmp_path / "experts_acts.parquet"
    exp_reads_p = tmp_path / "experts_reads.parquet"
    pq.write_table(pa.table({
        "layer": pa.array([0] * E + [1] * E, pa.int16()),
        "unit": pa.array(list(range(E)) * 2, pa.int32()),
        "mean_cg": pa.array(cg0.tolist() + cg1.tolist(), pa.list_(pa.float32(), I)),
        "mean_cu": pa.array(cu0.tolist() + cu1.tolist(), pa.list_(pa.float32(), I)),
    }), exp_acts_p)

    keep = torch.arange(V, dtype=torch.int64)
    unembed = torch.randn(V, d).half()
    gamma = torch.ones(d)
    emb = torch.randn(V, d).half()
    w_by_l = {
        l: {"gate": torch.randn(E * I, d), "up": torch.randn(E * I, d), "write": torch.randn(d, E * I)}
        for l in (0, 1)
    }
    router_w = torch.randn(E, d)
    eye_d = torch.eye(d)

    monkeypatch.setattr(reads, "readout", lambda _dev, with_null=False: (keep, unembed, gamma, None, emb))
    monkeypatch.setattr(reads, "expert_table", lambda name: exp_acts_p if name == "acts" else exp_reads_p)
    monkeypatch.setattr(reads.geometry, "layout", lambda _m: [SimpleNamespace(q_heads=2), SimpleNamespace(q_heads=2)])
    monkeypatch.setattr(reads.geometry, "centre", lambda x, _m: x)
    monkeypatch.setattr(reads.anatomy, "skeleton", lambda _m: (None, SimpleNamespace(layers=[SimpleNamespace(), SimpleNamespace()])))
    monkeypatch.setattr(reads.anatomy, "layer_parts", lambda _m, _l: SimpleNamespace(n2="post_attention_layernorm"))
    monkeypatch.setattr(reads.anatomy, "module", lambda _lay, _name: None)
    monkeypatch.setattr(reads.projections, "_weights", lambda *_a, **_kw: {"r": router_w.clone()})
    monkeypatch.setattr(reads.projections, "norm_scale", lambda *_a, **_kw: None)
    monkeypatch.setattr(reads, "directions", lambda _m, l, _d: {k: v.clone() for k, v in w_by_l[l].items()})
    monkeypatch.setattr(reads, "_r_out_count", lambda _fit: 2)
    monkeypatch.setattr(reads, "_use_lens_chunks", lambda: False)
    monkeypatch.setattr(reads, "_fetch_cond_lens", lambda _k, _f, layers, _d: {l: eye_d.clone() for l in layers})
    monkeypatch.setattr(reads, "_fetch_raw_lens", lambda _k, _f, layers: {l: eye_d.clone() for l in layers})
    monkeypatch.setattr(reads, "_fetch_hess", lambda _k, _f, layers, hess_side="in": {l: eye_d.clone() for l in layers})
    monkeypatch.setattr(reads, "_read_metric", lambda *_a, **_kw: eye_d.clone())
    monkeypatch.setattr(reads, "_polar", lambda *_a, **_kw: eye_d.clone())
    monkeypatch.setattr(reads, "TOP", 4)
    monkeypatch.setattr(reads, "put", lambda cols, name, ids, vals: cols.__setitem__(f"{name}_ids", pa.array(ids.tolist())))

    pool_creations = 0
    orig_tpe = reads.ThreadPoolExecutor

    def _spy_tpe(*a, **kw):
        nonlocal pool_creations
        pool_creations += 1
        return orig_tpe(*a, **kw)

    seen_dtypes: list[torch.dtype] = []
    orig_eigvals = torch.linalg.eigvals

    def _spy_eigvals(mat):
        seen_dtypes.append(mat.dtype)
        return orig_eigvals(mat)

    monkeypatch.setattr(reads, "ThreadPoolExecutor", _spy_tpe)
    monkeypatch.setattr(torch.linalg, "eigvals", _spy_eigvals)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    threads_before = torch.get_num_threads()
    reads.experts_reads([0, 1], "cpu")

    assert torch.get_num_threads() == threads_before
    assert pool_creations == 1, f"expected 1 persistent ThreadPoolExecutor across 2 layers, got {pool_creations}"
    # Layer 0 has 3 live experts, Layer 1 has 4 live experts -> (3 + 4) * 2 reads = 14 fp32 eigvals calls
    assert len(seen_dtypes) == 14 and all(dt == torch.float32 for dt in seen_dtypes)
    tab = pq.read_table(exp_reads_p)
    assert tab.num_rows == 2 * E
    for col_name in ("ov_R_copy", "ov_S_copy"):
        vals = tab.column(col_name).to_numpy()
        assert np.isnan(vals[2])
        assert np.all(np.isfinite(np.delete(vals, 2)))


# ---------------------------------------------------------------------------
# R6-Fix-2.5: edges.py compute_expert_edges 2D tiling + bfloat16 L_in_cache
# ---------------------------------------------------------------------------


def test_r6_edges_expert_2d_tiling_and_bf16_lin_cache_parity():
    """Perf P1 #7: _tile_2d achieves balanced 2D tiling within <= 1 GiB scratch budget (>10x fewer HBM reads on
    35B-A3B Step 3b), and Step 1 / Step 3b 2D tiling + bfloat16 L_in_cache match fp32 references to < 5e-3."""
    edges = _load_script("scripts/pipeline/edges.py", "r6_edges_p17")

    # 1. 35B-A3B geometry: verify balanced 2D tile stays <= 1 GiB and cuts HBM reads >10x vs 1D ec=1
    R_35b, E_35b, I_35b = 263_168, 256, 512
    scratch_bf16 = (1 << 30) // 6
    r_blk, ec = edges._tile_2d(R_35b, E_35b, I_35b, scratch_bf16)
    assert r_blk * ec * I_35b <= scratch_bf16
    assert r_blk < R_35b and ec >= 16
    hbm_1d = E_35b * R_35b + E_35b * I_35b
    hbm_2d = ((E_35b + ec - 1) // ec) * R_35b + ((R_35b + r_blk - 1) // r_blk) * (E_35b * I_35b)
    assert hbm_1d / hbm_2d > 10.0

    fc_s1, e_blk_s1 = edges._tile_2d(131_584, E_35b, I_35b, scratch_bf16)
    assert fc_s1 * e_blk_s1 * I_35b <= scratch_bf16
    assert fc_s1 > 4096 and e_blk_s1 < E_35b

    # 2. Step 1 & Step 3b 2D tiling exact fp32 + <5e-3 bf16 parity (forcing multiple tiles in BOTH dims)
    torch.manual_seed(620)
    E, I, d, n_live, P_f = 10, 8, 64, 50, 60
    O = torch.randn(E, I, d)
    rnorm = O.flatten(1).norm(dim=1)
    o_flat = O.reshape(E * I, d)
    w_u = torch.randn(d, n_live)
    w_u = w_u / w_u.norm(dim=0, keepdim=True)

    ref_s1 = (o_flat @ w_u).view(E, I, n_live).norm(dim=1) / rnorm[:, None]
    fc, e_blk = edges._tile_2d(n_live, E, I, 512)  # forces multiple tiles in both E and n_live!
    assert fc < n_live and e_blk < E
    for use_bf16, tol in ((False, 1e-5), (True, 5e-3)):
        o_g = o_flat.to(torch.bfloat16) if use_bf16 else o_flat
        got_s1 = torch.empty((E, n_live), dtype=torch.float32)
        for c0 in range(0, n_live, fc):
            c1 = min(c0 + fc, n_live)
            wb = w_u[:, c0:c1].to(torch.bfloat16) if use_bf16 else w_u[:, c0:c1]
            for e0 in range(0, E, e_blk):
                e1 = min(e0 + e_blk, E)
                got_s1[e0:e1, c0:c1] = (edges._gemm(o_g[e0 * I:e1 * I], wb, bf16=use_bf16)
                                        .view(e1 - e0, I, c1 - c0).norm(dim=1) / rnorm[e0:e1, None])
        assert (got_s1 - ref_s1).abs().max().item() < tol

    # 3. bfloat16 L_in_cache via _build_expert_src + Step 3b 2D tiling (both all-live and with dead experts)
    W_slice = torch.randn(d, E * I)
    A_psd = torch.randn(E, I, d)
    L_in_fp32 = edges._chol(torch.bmm(A_psd, A_psd.transpose(1, 2)))
    L_in_bf16 = L_in_fp32.to(torch.bfloat16)
    alive_mask = torch.ones(E, dtype=torch.bool)
    alive_mask[3] = False
    alive_mask[7] = False

    src_ref = torch.bmm(W_slice.view(d, E, I).permute(1, 0, 2), L_in_fp32) * alive_mask[:, None, None]
    src_bf16 = edges._build_expert_src(W_slice, L_in_bf16, alive_mask, d, E, I)
    assert (src_bf16[3] == 0).all() and (src_bf16[7] == 0).all()

    read_m = torch.randn(P_f, d)
    read_m = read_m / read_m.norm(dim=1, keepdim=True)
    unorm_ref = src_ref.flatten(1).norm(dim=1).clamp_min(1e-30)
    unorm_bf16 = src_bf16.flatten(1).norm(dim=1).clamp_min(1e-30)
    src_ref_flat = src_ref.permute(1, 0, 2).reshape(d, E * I)
    ref_s3b = (read_m @ src_ref_flat).view(P_f, E, I).norm(dim=-1) / unorm_ref[None, :]
    ref_s3b[:, ~alive_mask] = 0.0

    live_e = alive_mask.nonzero(as_tuple=True)[0]
    r_blk, ec = edges._tile_2d(P_f, len(live_e), I, 512)  # forces multiple tiles in both rows & experts!
    assert r_blk < P_f and ec < len(live_e)
    for use_bf16, tol in ((False, 5e-3), (True, 5e-3)):
        rm_g = read_m.to(torch.bfloat16) if use_bf16 else read_m
        got_s3b = torch.zeros((P_f, E), dtype=torch.float32)
        for e0 in range(0, len(live_e), ec):
            e1 = min(e0 + ec, len(live_e))
            ce = live_e[e0:e1]
            ne = len(ce)
            sb = src_bf16[ce].permute(1, 0, 2).reshape(d, ne * I)
            if use_bf16:
                sb = sb.to(torch.bfloat16)
            for r0 in range(0, P_f, r_blk):
                r1 = min(r0 + r_blk, P_f)
                got_s3b[r0:r1, ce] = (edges._gemm(rm_g[r0:r1], sb, bf16=use_bf16)
                                      .view(r1 - r0, ne, I).norm(dim=-1) / unorm_bf16[None, ce])
        assert (got_s3b[:, ~alive_mask] == 0).all()
        assert (got_s3b - ref_s3b).abs().max().item() < tol


# ---------------------------------------------------------------------------
# R6-Fix-2.6: index.py _graph_degrees refuses overlapping coalesced + shard files
# ---------------------------------------------------------------------------


def test_r6_index_graph_degrees_rejects_mixed_coalesced_and_shards(tmp_path, monkeypatch):
    """Correctness P2 #1: _graph_degrees raises a clear RuntimeError if both L<m>.parquet and
    <stage>_L<m>.parquet exist for the same destination layer instead of double-counting."""
    from neuron_lens.data import graph

    idx_mod = _load_script("scripts/pipeline/index.py", "r6_index")
    gdir = tmp_path / "graph"
    gdir.mkdir()
    monkeypatch.setattr(idx_mod.graph, "graph_dir", lambda _m: gdir)
    monkeypatch.setattr(idx_mod, "expert_table", lambda name, _m="test/m": tmp_path / f"no_{name}.parquet")
    monkeypatch.setattr(idx_mod, "neuron_table", lambda name, l, _m="test/m", site="mlp": tmp_path / f"no_{site}_{name}_{l}.parquet")
    monkeypatch.setattr(idx_mod.geometry, "layout", lambda _m: [SimpleNamespace(q_heads=2), SimpleNamespace(q_heads=2)])
    monkeypatch.setattr(idx_mod.geometry, "n_poles", lambda _m: 2)
    monkeypatch.setattr(idx_mod.ov_neurons, "layers", lambda _m: [])
    monkeypatch.setattr(idx_mod.qk_neurons, "layers", lambda _m: [])
    monkeypatch.setattr(idx_mod.kq_neurons, "layers", lambda _m: [])

    def _edge_tab(dst_l: int) -> pa.Table:
        return graph.make_table(
            src_site="mlp", src_layer=np.array([0], np.int16), src_unit=np.array([0], np.int32), src_pole=np.array([1], np.int8),
            dst_site="mlp", dst_layer=np.array([dst_l], np.int16), dst_unit=np.array([1], np.int32), dst_pole=np.array([1], np.int8),
            channel="read", mechanism="weight", value=np.array([0.5], np.float32),
            rank_in=np.array([0], np.int16), rank_out=np.array([0], np.int16),
        )

    # 1. Coalesced L00 + disjoint stage shard for L01 -> allowed (different destination layers)
    pq.write_table(_edge_tab(0), gdir / "L00.parquet")
    pq.write_table(_edge_tab(1), gdir / "weights_mlp_L01.parquet")
    deg_ok = idx_mod._graph_degrees("test/m")
    c0, _ = deg_ok.lookup(idx_mod.SITE_CODE["mlp"], 0, np.array([1]), np.array([1]))
    c1, _ = deg_ok.lookup(idx_mod.SITE_CODE["mlp"], 1, np.array([1]), np.array([1]))
    assert c0[0, 0] == 1 and c1[0, 0] == 1  # deg_in_weight == 1 on both layers

    # 2. Adding weights_mlp_L00.parquet alongside L00.parquet -> raises clear RuntimeError!
    pq.write_table(_edge_tab(0), gdir / "weights_mlp_L00.parquet")
    with pytest.raises(RuntimeError, match=r"coalesce.*L00|L00.*coalesce"):
        idx_mod._graph_degrees("test/m")


# ===========================================================================
# R7-Fix-2 tests
# ===========================================================================


# ---------------------------------------------------------------------------
# R7-Fix-2.1: edges.py wnorm cache + dead-col skip + CPU outs no ping-pong + expert OutSpool
# ---------------------------------------------------------------------------


def test_r7_edges_wnorm_cache_and_dead_col_skip(monkeypatch, tmp_path):
    """Perf P1 #4a: _WnormCache shares 1D fp32 vec_norm arrays across sites (compute -> compute_expert_edges
    for 'mid', compute_head_edges -> compute_ov_edges / compute_read_edges for 'in') and skips ~has_act
    columns before calling vec_norm (except l == m - 1 in compute where near needs all live-norm columns)."""
    edges = _load_script("scripts/pipeline/edges.py", "r7_edges_wnorm")
    torch.manual_seed(701)

    L, H, d, f, E, I, k = 3, 2, 48, 28, 6, 4, 4
    signs = (1, -1)
    P_cnt = len(signs)
    geo = [SimpleNamespace(layer=l, q_heads=H, head_dim=8, kd=8) for l in range(L)]

    s2_by = {}
    poles_by = []
    ops_head = []
    ops_exp = []
    ov_by = []
    read_by = []
    act_top_exp = {}
    for l in range(L):
        for site in ("in", "mid", "out"):
            a_m = torch.randn(d, d) * (0.15 / d ** 0.5)
            s2_by[(site, l)] = a_m @ a_m.T + torch.eye(d) * (1.0 + 0.1 * l)
        w = torch.randn(d, f)
        w[:, 3] = 0.0
        act = torch.rand(P_cnt * f) * 2.0 + 0.1
        # 5 dead-activation columns (both poles 0) -> skipped before vec_norm when need_all=False!
        for col_dead in (0, 2, 5, 11, 17):
            act[col_dead] = act[f + col_dead] = 0.0
        read = torch.randn(P_cnt * f, d)
        read = read / edges.metric.cov_norm(read, s2_by[("mid", l)]).clamp_min(1e-30)
        poles_by.append((w, act, read, s2_by[("mid", l)]))

        oh = {"src": torch.randn(H, d, 8)}
        for c in edges.CHANNELS:
            oh[c] = torch.randn(H, 8, d)
        ops_head.append(oh)
        ops_exp.append({"L_in": torch.randn(E, I, I), "o": torch.randn(E, I, d), "r": torch.randn(E, d)})
        act_top_exp[l] = torch.tensor([1.5, 0.0, 2.0, 1.1, 1.3, 0.9])

        n_ov = 8
        w_ov = torch.randn(d, n_ov)
        act_ov = torch.rand(2 * n_ov) + 0.1
        r_ov = {"v": torch.randn(n_ov, d)}
        r_ov["v"] = r_ov["v"] / edges.metric.cov_norm(r_ov["v"], s2_by[("in", l)]).clamp_min(1e-30)
        ov_by.append((w_ov, act_ov, r_ov, s2_by[("in", l)]))

        rq = {s: torch.randn(8, d) for s in "kq"}
        rq = {s: v / edges.metric.cov_norm(v, s2_by[("in", l)]).clamp_min(1e-30) for s, v in rq.items()}
        read_by.append((rq, s2_by[("in", l)]))

    exp_acts_p = tmp_path / "exp_acts.parquet"
    pq.write_table(pa.table({
        "layer": pa.array([l for l in range(L) for _ in range(E)], pa.int16()),
        "act_top": pa.array([float(act_top_exp[l][e]) for l in range(L) for e in range(E)], pa.float32()),
        "mean_cg": pa.array([[0.5] * I for _ in range(L * E)], pa.list_(pa.float32(), I)),
        "mean_cu": pa.array([[0.5] * I for _ in range(L * E)], pa.list_(pa.float32(), I)),
    }), exp_acts_p)
    head_acts_p = tmp_path / "head_acts.parquet"
    pq.write_table(pa.table({"act_top": pa.array([1.0] * (L * H), pa.float32())}), head_acts_p)

    stats = (
        torch.tensor([1.1, 1.3, 1.5]),
        torch.tensor([1.0, 1.2, 1.4]),
        torch.tensor([0.9, 1.0, 1.1]),
        torch.tensor([1.0, 1.0, 1.0]),
        torch.tensor([0.95, 1.05, 1.0]),
    )
    monkeypatch.setattr(edges, "SIGMAS", 1.2)
    monkeypatch.setattr(edges, "SIGNS", signs)
    monkeypatch.setattr(edges, "P", P_cnt)
    monkeypatch.setattr(edges, "_bar_stats", lambda _dev: None)
    monkeypatch.setattr(edges, "acts_path", lambda: tmp_path / "no_acts.pt")
    monkeypatch.setattr(edges, "expert_table", lambda _name: exp_acts_p)
    monkeypatch.setattr(edges, "head_table", lambda _name: head_acts_p)
    monkeypatch.setattr(edges, "gridded", lambda arr: torch.from_numpy(arr).view(L, H))
    monkeypatch.setattr(edges.geometry, "layout", lambda _m: geo)
    monkeypatch.setattr(edges.geometry, "max_heads", lambda _m: H)
    monkeypatch.setattr(edges.geometry, "parallel", lambda _m: False)
    monkeypatch.setattr(edges.anatomy, "layer_parts", lambda _m, _l: SimpleNamespace(sparse=True))
    monkeypatch.setattr(edges.registry, "text_config", lambda _m: SimpleNamespace(hidden_size=d))
    monkeypatch.setattr(edges.experts, "width", lambda _m: f)
    monkeypatch.setattr(edges.head_ops, "operators",
                        lambda _m, g, _st, _ex, _d: {kk: vv.clone() for kk, vv in ops_head[g.layer].items()})
    monkeypatch.setattr(edges, "expert_ops",
                        lambda l, _d, _cg, _cu: {kk: vv.clone() for kk, vv in ops_exp[l].items()})
    monkeypatch.setattr(edges.metric, "s2", lambda _m, site, l, _d: s2_by[(site, l)].clone())
    monkeypatch.setattr(edges, "poles", lambda l, _d: tuple(t.clone() for t in poles_by[l]))
    monkeypatch.setattr(edges, "write_poles", lambda l, _d: (poles_by[l][0].clone(), poles_by[l][1].clone()))
    monkeypatch.setattr(edges, "ov_units", lambda l, _d: (ov_by[l][0].clone(), ov_by[l][1].clone(),
                                                          {kk: vv.clone() for kk, vv in ov_by[l][2].items()},
                                                          ov_by[l][3].clone()))
    monkeypatch.setattr(edges, "read_units", lambda _kind, l, _d: ({kk: vv.clone() for kk, vv in read_by[l][0].items()},
                                                                   read_by[l][1].clone()))
    monkeypatch.setattr(edges.ov_neurons, "layers", lambda _m: [0, 1, 2])
    monkeypatch.setattr(edges.ov_neurons, "width", lambda _m, _l=None: 8)
    monkeypatch.setattr(edges.ov_neurons, "fitted", lambda _m, _l=None: True)
    monkeypatch.setattr(edges.kq_neurons, "layers", lambda _m: [0, 1, 2])
    monkeypatch.setattr(edges.kq_neurons, "width", lambda _m, _s, _l=None: 8)
    monkeypatch.setattr(edges, "_use_bf16_gemm", lambda _d: False)

    # Spy on metric.vec_norm and _vec_norm_linv to verify column counts and cross-site cache hits!
    vec_norm_rows: list[int] = []
    linv_rows: list[int] = []
    orig_vn = edges.metric.vec_norm
    orig_linv = edges._vec_norm_linv

    def _spy_vn(w_T, s2):
        vec_norm_rows.append(w_T.shape[0])
        return orig_vn(w_T, s2)

    def _spy_linv(w_T, L_inv):
        linv_rows.append(w_T.shape[0])
        return orig_linv(w_T, L_inv)

    monkeypatch.setattr(edges.metric, "vec_norm", _spy_vn)
    monkeypatch.setattr(edges, "_vec_norm_linv", _spy_linv)

    cache = edges._WnormCache(keep_mid=True, keep_in=True)

    # 1. compute() populates 'mid': (0,1) l==m-1 needs all f=28 cols; (0,2) l<m-1 skips 5 dead cols -> 23; (1,2) -> 28!
    vec_norm_rows.clear()
    ins_c, outs_c, _, _, prev_c = edges.compute(k, "cpu", stats=stats, wnorm_cache=cache)
    assert vec_norm_rows == [f, f - 5, f], f"expected [28, 23, 28], got {vec_norm_rows}"
    assert set(cache.mid.keys()) == {(0, 1), (0, 2), (1, 2)}

    # 2. compute_expert_edges() hits 'mid' cache on EVERY (l, m) -> ZERO vec_norm calls!
    vec_norm_rows.clear()
    exp_cached = edges.compute_expert_edges(k, "cpu", stats, wnorm_cache=cache)
    assert vec_norm_rows == [], f"expected 0 vec_norm calls in compute_expert_edges, got {vec_norm_rows}"

    # Verify cached compute_expert_edges matches uncached bit-for-bit
    exp_uncached = edges.compute_expert_edges(k, "cpu", stats, wnorm_cache=None)
    for c_ch in ("o", "r"):
        _assert_edge_lists_equal([exp_cached["x_in"][c_ch][m] for m in range(L)],
                                 [exp_uncached["x_in"][c_ch][m] for m in range(L)], f"exp-cache-x_in-{c_ch}")
        _assert_edge_lists_equal(exp_cached["n_out_expert"][c_ch], exp_uncached["n_out_expert"][c_ch], f"exp-cache-n_out-{c_ch}")

    # 3. compute_head_edges() populates 'in' skipping 5 dead cols (23 each across 3 pairs)
    vec_norm_rows.clear()
    he_cached = edges.compute_head_edges(k, "cpu", stats, wnorm_cache=cache)
    assert vec_norm_rows == [f - 5, f - 5, f - 5]
    assert set(cache.in_.keys()) == {(0, 1), (0, 2), (1, 2)}

    # 4. compute_ov_edges() and compute_read_edges("kq") hit 'in' cache for ALL MLP writes (only OV's 8 cols call linv!)
    linv_rows.clear()
    ov_cached = edges.compute_ov_edges(k, "cpu", stats, wnorm_cache=cache)
    assert linv_rows == [8, 8, 8], f"expected only OV 8-col linv calls, got {linv_rows}"
    linv_rows.clear()
    kq_cached = edges.compute_read_edges("kq", k, "cpu", stats, wnorm_cache=cache)
    assert linv_rows == [8, 8, 8], f"expected only OV 8-col linv calls, got {linv_rows}"

    # Verify cached ov and kq match uncached bit-for-bit
    ov_uncached = edges.compute_ov_edges(k, "cpu", stats, wnorm_cache=None)
    kq_uncached = edges.compute_read_edges("kq", k, "cpu", stats, wnorm_cache=None)
    _assert_edge_lists_equal([ov_cached["a_in"]["v"][m] for m in range(L)],
                             [ov_uncached["a_in"]["v"][m] for m in range(L)], "ov-cache-a_in")
    for s in "kq":
        _assert_edge_lists_equal([kq_cached["q_in"][s][m] for m in range(L)],
                                 [kq_uncached["q_in"][s][m] for m in range(L)], f"kq-cache-q_in-{s}")
        _assert_edge_lists_equal(kq_cached["n_out"][s], kq_uncached["n_out"][s], f"kq-cache-n_out-{s}")


@pytest.mark.parametrize("regime", ["sparse", "dense"])
def test_r7_edges_compute_cpu_outs_no_pingpong(monkeypatch, regime: str):
    """Perf P1 #4b: when outs_store == 'cpu' on a non-CPU device (MPS when available), compute() keeps outs[l]
    on CPU for sparse blocks (updating touched rows in place with zero full-tensor GPU transfers), promotes lazily
    only on dense blocks, and matches brute-force reference to <1e-5."""
    edges = _load_script("scripts/pipeline/edges.py", "r7_edges_outs_cpu")
    torch.manual_seed(710 if regime == "sparse" else 711)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    L, k = 3, 6
    signs = (1, -1)
    P_cnt = len(signs)
    if regime == "sparse":
        d, f = 256, 48
        cb_tile = P_cnt * f * P_cnt * 20
    else:
        d, f = 32, 32
        cb_tile = P_cnt * f * P_cnt * 16
        monkeypatch.setattr(edges, "SIGMAS", 1.0)

    layer_data = []
    for l in range(L):
        a_m = torch.randn(d, d) * (0.2 / d ** 0.5)
        s2 = a_m @ a_m.T + torch.eye(d) * (1.0 + 0.1 * l)
        w = torch.randn(d, f)
        read = torch.randn(P_cnt * f, d)
        read = read / edges.metric.cov_norm(read, s2).clamp_min(1e-30)
        act = torch.rand(P_cnt * f) * 2.0 + 0.1
        act[0] = act[f + 0] = 0.0
        w[:, 2] = 0.0
        if regime == "sparse" and l > 0:
            prev_w = layer_data[l - 1][0]
            for ri, cj in [(0, 1), (3, 4), (f + 2, 1), (f + 7, 9)]:
                v = prev_w[:, cj]
                read[ri] = 0.75 * (v / v.norm()) + 0.25 * read[ri]
                read[ri] = read[ri] / edges.metric.cov_norm(read[ri:ri + 1], s2).clamp_min(1e-30)
        layer_data.append((w, act, read, s2))

    stats = (
        torch.tensor([1.1, 1.3, 1.5]),
        torch.tensor([1.0, 1.0, 1.0]),
        torch.tensor([0.9, 1.1, 1.0]),
        torch.tensor([1.0, 1.0, 1.0]),
        torch.tensor([1.0, 1.0, 1.0]),
    )

    monkeypatch.setattr(edges, "SIGNS", signs)
    monkeypatch.setattr(edges, "P", P_cnt)
    monkeypatch.setattr(edges, "_bar_stats", lambda _d: None)
    monkeypatch.setattr(edges, "_tile", lambda _d: cb_tile)
    # Force outs_store == "cpu" via tiny budget (limit = 0)
    monkeypatch.setattr(edges, "_store_budget", lambda _d: 0)
    monkeypatch.setattr(edges, "poles", lambda l, d_: tuple(t.to(d_) for t in layer_data[l]))

    seen_out_devs: list[str] = []
    orig_sp = edges._update_block_sparse
    orig_dn = edges._update_block_dense

    def _spy_sp(*a, **kw):
        seen_out_devs.append(("sparse", a[11][0].device.type))
        return orig_sp(*a, **kw)

    def _spy_dn(*a, **kw):
        seen_out_devs.append(("dense", a[13][0].device.type))
        return orig_dn(*a, **kw)

    monkeypatch.setattr(edges, "_update_block_sparse", _spy_sp)
    monkeypatch.setattr(edges, "_update_block_dense", _spy_dn)

    got_ins, got_outs, _, _, got_prev = edges.compute(k, dev, stats=stats)
    ref_ins, ref_outs, ref_prev = _brute_force_compute(edges, layer_data, stats, k, signs)

    assert seen_out_devs
    if regime == "sparse":
        # out_l stayed on CPU through every sparse block — zero full-tensor GPU transfers!
        assert all(kind == "sparse" and dt == "cpu" for kind, dt in seen_out_devs)
    else:
        # dense fallback promoted out_l to dev
        assert any(kind == "dense" and dt == torch.device(dev).type for kind, dt in seen_out_devs)

    _assert_edge_lists_equal(got_ins, ref_ins, f"r7-outs-cpu-{regime}-in", atol=1e-5)
    _assert_edge_lists_equal(got_outs, ref_outs, f"r7-outs-cpu-{regime}-out", atol=1e-5)
    assert torch.allclose(got_prev[1:], ref_prev[1:], atol=1e-5)


@pytest.mark.parametrize("use_bf16,use_stream", [(False, False), (False, True), (True, False)])
def test_r7_edges_expert_spool_parity_and_cleanup(monkeypatch, tmp_path, use_bf16: bool, use_stream: bool):
    """Perf P1 #4c: _OutSpool in compute_expert_edges keeps n_out_expert at 1 layer at a time, flushes to disk
    and cleans up temp files, and matches brute-force Step 1 ('o' & 'r') to <1e-5 (fp32) / <5e-3 (bf16)."""
    edges = _load_script("scripts/pipeline/edges.py", "r7_edges_spool")
    torch.manual_seed(720)

    L, H, E, I, d, k = 3, 2, 6, 4, 48, 4
    f = E * I + 4
    signs = (1, -1)
    P_cnt = len(signs)
    geo = [SimpleNamespace(layer=l, q_heads=H, head_dim=8, kd=8) for l in range(L)]

    s2_by = {}
    ops_head, ops_exp, poles_by = [], [], []
    act_top_exp = {}
    for l in range(L):
        for site in ("in", "mid", "out"):
            a_m = torch.randn(d, d) * (0.15 / d ** 0.5)
            s2_by[(site, l)] = a_m @ a_m.T + torch.eye(d) * (1.0 + 0.05 * l)
        oh = {"src": torch.randn(H, d, 8)}
        for c in edges.CHANNELS:
            oh[c] = torch.randn(H, 8, d)
        ops_head.append(oh)
        ops_exp.append({"L_in": torch.randn(E, I, I), "o": torch.randn(E, I, d), "r": torch.randn(E, d)})
        w = torch.randn(d, f)
        w[:, 2] = 0.0
        act = torch.rand(P_cnt * f) * 2.0 + 0.2
        act[0] = act[f + 0] = 0.0
        read = torch.randn(P_cnt * f, d)
        read = read / edges.metric.cov_norm(read, s2_by[("mid", l)]).clamp_min(1e-30)
        poles_by.append((w, act, read, s2_by[("mid", l)]))
        act_top_exp[l] = torch.tensor([1.5, 0.0, 2.0, 1.2, 0.8, 1.4])

    exp_acts_p = tmp_path / "exp_acts.parquet"
    pq.write_table(pa.table({
        "layer": pa.array([l for l in range(L) for _ in range(E)], pa.int16()),
        "act_top": pa.array([float(act_top_exp[l][e]) for l in range(L) for e in range(E)], pa.float32()),
        "mean_cg": pa.array([[0.5] * I for _ in range(L * E)], pa.list_(pa.float32(), I)),
        "mean_cu": pa.array([[0.5] * I for _ in range(L * E)], pa.list_(pa.float32(), I)),
    }), exp_acts_p)
    head_acts_p = tmp_path / "head_acts.parquet"
    pq.write_table(pa.table({"act_top": pa.array([1.0] * (L * H), pa.float32())}), head_acts_p)

    stats = (
        torch.tensor([1.1, 1.3, 1.5]),
        torch.tensor([1.0, 1.2, 1.4]),
        torch.tensor([0.9, 1.0, 1.1]),
        torch.tensor([1.0, -0.95, 1.0]),  # negative scalar exercises signed r channel too
        torch.tensor([0.95, 1.05, 1.0]),
    )
    monkeypatch.setattr(edges, "SIGMAS", 1.2)
    monkeypatch.setattr(edges, "SIGNS", signs)
    monkeypatch.setattr(edges, "P", P_cnt)
    monkeypatch.setattr(edges, "_bar_stats", lambda _dev: None)
    monkeypatch.setattr(edges, "acts_path", lambda: tmp_path / "no_acts.pt")
    monkeypatch.setattr(edges, "expert_table", lambda _name: exp_acts_p)
    monkeypatch.setattr(edges, "head_table", lambda _name: head_acts_p)
    monkeypatch.setattr(edges, "gridded", lambda arr: torch.from_numpy(arr).view(L, H))
    monkeypatch.setattr(edges.geometry, "layout", lambda _m: geo)
    monkeypatch.setattr(edges.geometry, "max_heads", lambda _m: H)
    monkeypatch.setattr(edges.geometry, "parallel", lambda _m: False)
    monkeypatch.setattr(edges.anatomy, "layer_parts", lambda _m, _l: SimpleNamespace(sparse=True))
    monkeypatch.setattr(edges.registry, "text_config", lambda _m: SimpleNamespace(hidden_size=d))
    monkeypatch.setattr(edges.experts, "width", lambda _m: f)
    monkeypatch.setattr(edges.head_ops, "operators",
                        lambda _m, g, _st, _ex, _d: {kk: vv.clone() for kk, vv in ops_head[g.layer].items()})
    monkeypatch.setattr(edges, "expert_ops",
                        lambda l, _d, _cg, _cu: {kk: vv.clone() for kk, vv in ops_exp[l].items()})
    monkeypatch.setattr(edges.metric, "s2", lambda _m, site, l, _d: s2_by[(site, l)].clone())
    monkeypatch.setattr(edges, "poles", lambda l, _d: tuple(t.clone() for t in poles_by[l]))
    monkeypatch.setattr(edges, "write_poles", lambda l, _d: (poles_by[l][0].clone(), poles_by[l][1].clone()))
    monkeypatch.setattr(edges, "_use_bf16_gemm", lambda _d: use_bf16)
    # Tiny spool buffer forces Parquet disk flushes during the m loop!
    monkeypatch.setattr(edges, "_SPOOL_BUF_BYTES", 256)

    # Brute-force reference for Step 1 ('o' and 'r')
    ref_x_in = {c: {m: edges._empty(E, k, "cpu") for m in range(L)} for c in ("o", "r")}
    ref_n_out = {c: [edges._empty(P_cnt * f, k, "cpu") for _ in range(L)] for c in ("o", "r")}
    for m in range(1, L):
        s2_mid = s2_by[("mid", m)]
        o_m, r_m = ops_exp[m]["o"], ops_exp[m]["r"]
        o_flat = o_m.reshape(E * I, d)
        rnorm, q2 = edges._recv_stats(o_m, s2_mid)
        r_unit = r_m / edges.metric.cov_norm(r_m, s2_mid).clamp_min(1e-30)
        fl_o1 = edges.cos_floor(1.0, q2, d, edges.SIGMAS)[:, None]
        x_rows = m * E + torch.arange(E)
        for l in range(m):
            w_l, act_l = poles_by[l][0], poles_by[l][1]
            gain = edges._path_gain(l, "mlp", m, "mid", stats[2], stats[3], stats[4], None) / stats[0][m].item()
            wnorm = edges.metric.vec_norm(w_l.T, s2_mid).squeeze(1)
            w_u = w_l / wnorm.clamp_min(1e-30)[None, :]
            size = act_l * torch.cat([wnorm] * P_cnt)
            cos_n = (o_flat @ w_u).view(E, I, f).norm(dim=1) / rnorm[:, None]
            for p_idx in range(P_cnt):
                cols = torch.arange(f) + p_idx * f
                push = cos_n * size[cols][None, :] * abs(gain)
                score = torch.where((cos_n >= fl_o1) & (push > 0), push, -1.0)
                edges._both(score, push, cos_n, x_rows, l * P_cnt * f + cols, ref_x_in["o"][m],
                            torch.arange(E), ref_n_out["o"][l], cols, k)
            ref_x_in["r"][m], ref_n_out["r"][l] = _brute_force_pair(
                edges, r_unit, w_l, act_l, signs, s2_mid, gain,
                ref_x_in["r"][m], ref_n_out["r"][l], l * P_cnt * f, m * E, k, pre=(w_u, wnorm),
            )

    if use_stream:
        st_dir = tmp_path / "stream"
        st_dir.mkdir()
        stream = edges._EdgeStream(st_dir)
        try:
            got = edges.compute_expert_edges(k, "cpu", stats, stream=stream)
            assert got["n_out_expert"] is None
            # Spool parquet files must all be unlinked after reduce()!
            assert list(st_dir.glob("n_out_*.parquet")) == []
            # Verify streamed mlp->expert outgoing rows match ref_n_out exactly
            for m in range(1, L):
                tab_m = stream.take(m)
                for c in ("o", "r"):
                    sub = tab_m.filter(edges.pa.compute.and_(
                        edges.pa.compute.equal(tab_m.column("src_site"), "mlp"),
                        edges.pa.compute.and_(
                            edges.pa.compute.equal(tab_m.column("dst_site"), "expert"),
                            edges.pa.compute.equal(tab_m.column("channel"), c),
                        ),
                    ))
                    ref_parts = []
                    mlp_u, mlp_p = edges._pole_arrays(f, signs)
                    for l in range(m):
                        s_, ids, push, cos = ref_n_out[c][l]
                        ref_parts.append(edges.graph.from_unsigned_out(
                            "mlp", l, mlp_u, mlp_p, "expert", ids, push, E,
                            channel=c, mechanism="weight", aux=cos, valid=s_ > 0, filter_dst_layer=m,
                        ))
                    ref_tab = pa.concat_tables([t for t in ref_parts if t.num_rows > 0]) if any(t.num_rows > 0 for t in ref_parts) else edges.graph.empty_table()
                    assert _edge_keys(sub) == _edge_keys(ref_tab)
        finally:
            stream.close()
    else:
        got = edges.compute_expert_edges(k, "cpu", stats)
        for c in ("o", "r"):
            if not use_bf16:
                _assert_edge_lists_equal([got["x_in"][c][m] for m in range(L)],
                                         [ref_x_in[c][m] for m in range(L)], f"spool-x_in-{c}", atol=1e-5)
                _assert_edge_lists_equal(got["n_out_expert"][c], ref_n_out[c], f"spool-n_out-{c}", atol=1e-5)
            else:
                for l in range(L - 1):
                    g_sc, g_id, _, g_cos = got["n_out_expert"][c][l]
                    r_sc, r_id, _, r_cos = ref_n_out[c][l]
                    both = (g_sc > 0) & (r_sc > 0) & (g_id == r_id)
                    assert both.any()
                    assert (g_cos[both] - r_cos[both]).abs().max().item() < 5e-3
                    assert torch.allclose(g_sc[both], r_sc[both], rtol=5e-3, atol=5e-3)


# ---------------------------------------------------------------------------
# R7-Fix-2.2: edges_in_context.py sparse MoE single-sweep measure_layer_sparse
# ---------------------------------------------------------------------------


def test_r7_edges_in_context_sparse_single_sweep_parity(monkeypatch):
    """Perf P1 #5: measure_layer_sparse sweeps upstream layers l=0..M-1 ONCE per layer M (not once per batch!),
    evaluates unique c_b @ W_down[l] ([<= 64, f]) once and r_eff via active_write_reads on k active experts only,
    matching batch-by-batch Model.sources() reference across all 16 PER_FIRING metrics to <1e-5."""
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as q35_moe
    from neuron_lens.models import experts as exp_mod, geometry, registry
    from neuron_lens.sources import stream as stream_mod
    from neuron_lens.units import ov as ov_neurons

    eic = _load_script("scripts/checks/edges_in_context.py", "r7_edges_in_context")
    torch.manual_seed(730)

    cfg = Qwen3_5MoeTextConfig(
        vocab_size=48, hidden_size=24, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=2, head_dim=12,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=12, linear_value_head_dim=12,
        linear_conv_kernel_dim=4,
        layer_types=["full_attention", "full_attention", "full_attention"],
        num_experts=6, num_experts_per_tok=2,
        moe_intermediate_size=8, shared_expert_intermediate_size=6,
    )
    stack = q35_moe.Qwen3_5MoeTextModel(cfg).float().eval().requires_grad_(False)
    fake_id = "test/tiny-qwen35-moe-r7"
    geo = [
        geometry.Layer(2, 2, 12, False, "full_attention", f"layers.{i}.", i, deltanet=False, gated=True)
        for i in range(3)
    ]

    monkeypatch.setattr(stream_mod, "MODEL", fake_id)
    monkeypatch.setattr(eic, "MODEL", fake_id)
    monkeypatch.setattr(eic, "P", 2)
    monkeypatch.setattr(eic, "SIGNS", (1, -1))
    monkeypatch.setattr(geometry, "layout", lambda _m: geo)
    monkeypatch.setattr(geometry, "max_heads", lambda _m: 2)
    monkeypatch.setattr(geometry, "centred", lambda _m: False)
    monkeypatch.setattr(geometry, "centre", lambda x, _m: x)
    monkeypatch.setattr(ov_neurons, "layers", lambda _m: [])
    monkeypatch.setattr(ov_neurons, "width", lambda _m, _l=None: 0)
    monkeypatch.setattr(ov_neurons, "fitted", lambda _m, _l=None: False)
    monkeypatch.setattr(registry, "text_config", lambda _m: cfg)

    a_s2 = torch.randn(cfg.hidden_size, cfg.hidden_size) * 0.1
    s2_fixed = a_s2 @ a_s2.T + torch.diag(torch.linspace(0.5, 2.0, cfg.hidden_size))
    monkeypatch.setattr(eic.metric, "s2", lambda _m, _site, _layer, _dev: s2_fixed.to(_dev))
    f = exp_mod.stack_width(stack)  # 6*8 + 6 = 54
    lobe_vec = torch.ones(2 * f)
    lobe_vec[3::7] = -1.0
    monkeypatch.setattr(eic, "lobe_signs", lambda _layer: lobe_vec)

    flow = stream_mod.Stream(stack)
    m_obj = eic.Model.__new__(eic.Model)
    m_obj.stack = stack
    m_obj.dev = "cpu"
    m_obj.flow = flow
    m_obj.L = 3
    m_obj.f = f
    m_obj.H = flow.n_heads
    m_obj.act_top = torch.rand(3, 2 * f) + 0.05
    # Include a dead neuron (act_top == 0.0) to test exact fires_batch parity on inactive zeros!
    m_obj.act_top[0, 1] = 0.0
    m_obj.mlp_scale = torch.tensor([0.9, 1.1, 1.0])
    m_obj._norms_M = None
    m_obj._norms = None
    m_obj._lobe = {}

    M = 2
    K = 8
    n_docs = 12
    docs = [torch.randint(0, cfg.vocab_size, (9,)) for _ in range(n_docs)]
    neurons = [2, 19, 50]  # routed + shared expert neurons
    # 3 neurons x 2 poles x 3 contexts, with some val == 0 skipped -> 11 active firings across 4 batches (batch_size=3)
    doc = torch.randint(0, n_docs, (len(neurons), 2, 3))
    pos = torch.randint(3, 9, (len(neurons), 2, 3))
    val = torch.rand(len(neurons), 2, 3) + 0.1
    val[0, 1, 2] = 0.0
    val[2, 0, 1] = 0.0
    val[1, 0, :] = 0.0  # makes unique (j, p) count U = 5 < 6!
    rows = [(j, p, kk) for j in range(len(neurons)) for p in range(2) for kk in range(3) if val[j, p, kk] > 0]
    assert len(rows) == 13
    # Build listed edges with mix of layer 0, layer 1, shared expert, routed expert, dead neuron 1, and -1 pads
    listed = torch.randint(0, M * 2 * f, (len(neurons), 2, K))
    listed[0, 0, 0] = 1          # dead neuron act_top == 0 in L0 +pole
    listed[0, 0, 1] = 50         # shared expert in L0 +pole
    listed[0, 0, 2] = -1         # padded -1 slot
    listed[2, 1, :] = -1         # all -1 slots (fire should be NaN!)

    # Spy on prepare_down, layer_write_reads, active_write_reads
    calls = {"prepare_down": 0, "layer_write_reads": [], "active_write_reads": []}
    orig_pd = exp_mod.prepare_down
    orig_lwr = exp_mod.layer_write_reads
    orig_awr = exp_mod.active_write_reads

    def _spy_pd(lay, dev):
        calls["prepare_down"] += 1
        return orig_pd(lay, dev)

    def _spy_lwr(lay, r, w_down=None):
        calls["layer_write_reads"].append(r.shape[0])
        return orig_lwr(lay, r, w_down=w_down)

    def _spy_awr(lay, r, exp, w_down=None):
        calls["active_write_reads"].append(r.shape[0])
        return orig_awr(lay, r, exp, w_down=w_down)

    monkeypatch.setattr(exp_mod, "prepare_down", _spy_pd)
    monkeypatch.setattr(exp_mod, "layer_write_reads", _spy_lwr)
    monkeypatch.setattr(exp_mod, "active_write_reads", _spy_awr)

    gen_sparse = torch.Generator().manual_seed(42)
    j_s, p_s, k_s, got = m_obj.measure_layer_sparse(
        M, neurons, doc, pos, val, listed, rows, docs, batch_size=3, gen=gen_sparse, K=K,
    )

    # Verify ONCE per upstream layer l=0..M-1 (M=2 calls total across 5 batches, NOT 5*2=10!)
    assert calls["prepare_down"] == M
    assert calls["layer_write_reads"] == [5, 5]  # U = 5 unique (neuron, pole) pairs, NOT N = 13!
    assert calls["active_write_reads"] == [13, 13]

    # Exact batch-by-batch reference using Model.sources() with identical RNG seed & batch_size=3
    monkeypatch.setattr(exp_mod, "prepare_down", orig_pd)
    monkeypatch.setattr(exp_mod, "layer_write_reads", orig_lwr)
    monkeypatch.setattr(exp_mod, "active_write_reads", orig_awr)
    gen_ref = torch.Generator().manual_seed(42)
    ref_out = {name: torch.full((len(neurons), 2, 3), float("nan")) for name in eic.PER_FIRING}
    for batch, seqs in eic.batches(rows, doc, pos, docs, batch_size=3):
        B = len(batch)
        j_idx = [j for j, _, _ in batch]
        p_idx = [p for _, p, _ in batch]
        k_idx = [kk for _, _, kk in batch]
        pole = torch.tensor([float(eic.SIGNS[p]) for p in p_idx])
        src = m_obj.sources(M, torch.tensor([neurons[j] for j in j_idx]), pole, seqs)
        rand = torch.randint(0, M * 2 * f, (B, K), generator=gen_ref)
        j_t, p_t = torch.tensor(j_idx), torch.tensor(p_idx)
        val_t = val[j_idx, p_idx, k_idx].float()
        c = src["mlp"]
        heads_sum = src["heads"].sum(1)
        mlp_sum = c.sum(1)
        lst = listed[j_t, p_t]
        ctrl = listed[(j_t + 1) % len(neurons), p_t]
        in_l, fire_l, n_l = m_obj.fires_batch(src, lst)
        in_r, fire_r, n_r = m_obj.fires_batch(src, rand)
        big = c.abs().topk(K, dim=1).indices
        big_pid = src["pid"].gather(1, big)
        _, fire_big, _ = m_obj.fires_batch(src, big_pid)
        rc = eic.average_ranks(c)
        rho = eic._batched_pearson(eic.average_ranks(src["push"]), rc)
        rho_cos = eic._batched_pearson(eic.average_ranks(src["cos"]), rc)
        v = {
            "emb": src["emb"], "heads": heads_sum, "mlp": mlp_sum,
            "top": c.topk(K, dim=1).values.sum(1), "fire_top": fire_big.float().mean(1),
            "listed": torch.where(in_l, c.gather(1, n_l), 0.0).sum(1),
            "random": torch.where(in_r, c.gather(1, n_r), 0.0).sum(1),
            "fire": fire_l.float().sum(1) / (lst >= 0).float().sum(1),
            "fire_random": fire_r.float().mean(1),
            "recall": (big_pid[:, :, None] == lst[:, None, :]).any(2).float().sum(1) / K,
            "recall_ctrl": (big_pid[:, :, None] == ctrl[:, None, :]).any(2).float().sum(1) / K,
            "rho": rho, "rho_cos": rho_cos, "gate_neg": (src["g"] < 0).float(),
            "err": (src["emb"] + src["const"] + heads_sum + mlp_sum - 1).abs(),
            "a_cat": pole * src["a"] / val_t,
        }
        for name in eic.PER_FIRING:
            ref_out[name][j_idx, p_idx, k_idx] = v[name]

    got_out = {name: torch.full((len(neurons), 2, 3), float("nan")) for name in eic.PER_FIRING}
    for name in eic.PER_FIRING:
        got_out[name][j_s, p_s, k_s] = got[name]

    for name in eic.PER_FIRING:
        g_t, r_t = got_out[name], ref_out[name]
        assert torch.equal(g_t.isnan(), r_t.isnan()), f"{name}: NaN mask mismatch"
        ok = ~r_t.isnan()
        if ok.any():
            diff = (g_t[ok] - r_t[ok]).abs().max().item()
            assert diff < 1e-5, f"{name}: max diff = {diff}"


# ---------------------------------------------------------------------------
# R7-Fix-2.3: reads.py bounded eig_pool + vocab-tiled experts_reads + mlp_reads dead-col compaction
# ---------------------------------------------------------------------------


def test_r7_reads_experts_bounded_eig_pool_and_vocab_tiling_parity(monkeypatch, tmp_path):
    """Perf P1 #6:
    1. Vocab-tiled _expert_ov_z (v_chunk=17, step=3, dead + all-dead blocks) matches step=1, v_chunk=V to <1e-5;
    2. experts_reads bounds pending eig_pool layers by draining oldest whenever len(pending) >= 3."""
    reads = _load_script("scripts/pipeline/reads.py", "r7_reads_exp")
    reads._clear_lens_caches()

    # 1. Direct vocab-tiling parity vs step=1, full V
    torch.manual_seed(740)
    n_exp, I, d, V = 11, 12, 24, 67  # prime V and n_exp to exercise partial tail tiles!
    X = torch.randn(V, d)
    X = X / X.norm(dim=1, keepdim=True)
    W_eff = torch.randn(n_exp, I, d) * 0.2
    W_down = torch.randn(n_exp, d, I) * 0.2
    dead_all = torch.zeros(n_exp, dtype=torch.bool)
    dead_all[2] = True
    dead_all[6:9] = True  # entire expert block [6:9] dead -> hits all-dead fast skip!
    W_eff[dead_all] = 0.0

    read_stats = {}
    for k in ("ov_R", "ov_S"):
        R = torch.randn(V, d)
        R_bar = R.mean(0)
        Rc = R - R_bar
        G_R = (Rc.T @ Rc) / V
        read_stats[k] = (R, R_bar, G_R)

    z_ref = reads._expert_ov_z(X, W_eff, W_down, dead_all, read_stats, "cpu", v_chunk=V, step=1)
    z_tiled = reads._expert_ov_z(X, W_eff, W_down, dead_all, read_stats, "cpu", v_chunk=17, step=3)
    for k in ("ov_R", "ov_S"):
        a, b = z_tiled[k].float(), z_ref[k].float()
        assert torch.equal(a.isnan(), b.isnan())
        ok = ~b.isnan()
        # fp16 output precision (~1e-3 at large z, <1e-5 in fp32 -> compare fp16 directly or relative)
        assert torch.allclose(a[ok], b[ok], rtol=2e-3, atol=1e-3)
        # Also verify fp32 pre-half accuracy is < 1e-5 by checking exact formula on live slice
        e_idx = 0
        R, R_bar, G_R = read_stats[k]
        B_ref = X @ W_eff[e_idx].T
        A_ref = R @ W_down[e_idx]
        abar = R_bar @ W_down[e_idx]
        cov = W_down[e_idx].T @ G_R @ W_down[e_idx]
        ze_ref = ((A_ref * B_ref).sum(-1) - B_ref @ abar) / ((B_ref @ cov) * B_ref).sum(-1).clamp_min(1e-30).sqrt()
        assert (z_tiled[k][e_idx].float() - ze_ref.half().float()).abs().max().item() < 1e-5

    # 2. Verify experts_reads bounds in-flight pending layers to < _EIG_MAX_PENDING (draining whenever len >= 3)
    torch.manual_seed(741)
    n_layers, E, I2, d2, V2 = 6, 4, 6, 16, 32
    exp_acts_p = tmp_path / "exp_acts.parquet"
    exp_reads_p = tmp_path / "exp_reads.parquet"
    pq.write_table(pa.table({
        "layer": pa.array([l for l in range(n_layers) for _ in range(E)], pa.int16()),
        "unit": pa.array(list(range(E)) * n_layers, pa.int32()),
        "mean_cg": pa.array([[0.3] * I2 for _ in range(n_layers * E)], pa.list_(pa.float32(), I2)),
        "mean_cu": pa.array([[0.2] * I2 for _ in range(n_layers * E)], pa.list_(pa.float32(), I2)),
    }), exp_acts_p)

    keep = torch.arange(V2, dtype=torch.int64)
    unembed = torch.randn(V2, d2).half()
    gamma = torch.ones(d2)
    emb = torch.randn(V2, d2).half()
    w_by_l = {
        l: {"gate": torch.randn(E * I2, d2), "up": torch.randn(E * I2, d2), "write": torch.randn(d2, E * I2)}
        for l in range(n_layers)
    }
    router_w = torch.randn(E, d2)
    eye_d = torch.eye(d2)

    monkeypatch.setattr(reads, "readout", lambda _dev, with_null=False: (keep, unembed, gamma, None, emb))
    monkeypatch.setattr(reads, "expert_table", lambda name: exp_acts_p if name == "acts" else exp_reads_p)
    monkeypatch.setattr(reads.geometry, "layout", lambda _m: [SimpleNamespace(q_heads=2)] * n_layers)
    monkeypatch.setattr(reads.geometry, "centre", lambda x, _m: x)
    monkeypatch.setattr(reads.anatomy, "skeleton", lambda _m: (None, SimpleNamespace(layers=[SimpleNamespace()] * n_layers)))
    monkeypatch.setattr(reads.anatomy, "layer_parts", lambda _m, _l: SimpleNamespace(n2="post_attention_layernorm"))
    monkeypatch.setattr(reads.anatomy, "module", lambda _lay, _name: None)
    monkeypatch.setattr(reads.projections, "_weights", lambda *_a, **_kw: {"r": router_w.clone()})
    monkeypatch.setattr(reads.projections, "norm_scale", lambda *_a, **_kw: None)
    monkeypatch.setattr(reads, "directions", lambda _m, l, _d: {k: v.clone() for k, v in w_by_l[l].items()})
    monkeypatch.setattr(reads, "_r_out_count", lambda _fit: n_layers)
    monkeypatch.setattr(reads, "_use_lens_chunks", lambda: False)
    monkeypatch.setattr(reads, "_fetch_cond_lens", lambda _k, _f, layers, _d: {l: eye_d.clone() for l in layers})
    monkeypatch.setattr(reads, "_fetch_raw_lens", lambda _k, _f, layers: {l: eye_d.clone() for l in layers})
    monkeypatch.setattr(reads, "_fetch_hess", lambda _k, _f, layers, hess_side="in": {l: eye_d.clone() for l in layers})
    monkeypatch.setattr(reads, "_read_metric", lambda *_a, **_kw: eye_d.clone())
    monkeypatch.setattr(reads, "_polar", lambda *_a, **_kw: eye_d.clone())
    monkeypatch.setattr(reads, "TOP", 4)
    monkeypatch.setattr(reads, "put", lambda cols, name, ids, vals: cols.__setitem__(f"{name}_ids", pa.array(ids.tolist())))

    # Instrument deque in reads.py to track peak pending length across the 6 layers
    max_pending_seen = 0
    popleft_calls = 0

    class _TrackedDeque(reads.deque):
        def append(self, x):
            nonlocal max_pending_seen
            super().append(x)
            max_pending_seen = max(max_pending_seen, len(self))

        def popleft(self):
            nonlocal popleft_calls
            popleft_calls += 1
            return super().popleft()

    monkeypatch.setattr(reads, "deque", _TrackedDeque)
    reads.experts_reads(list(range(n_layers)), "cpu")
    assert max_pending_seen == reads._EIG_MAX_PENDING == 3
    assert popleft_calls == n_layers
    tab = pq.read_table(exp_reads_p)
    assert tab.num_rows == n_layers * E
    assert np.all(np.isfinite(tab.column("ov_R_copy").to_numpy()))
    assert np.all(np.isfinite(tab.column("ov_S_copy").to_numpy()))


def test_r7_reads_mlp_dead_column_compaction_exact_parity(monkeypatch, tmp_path):
    """Perf P2 #8 part 2: mlp_reads compacts ~dead columns before layer_reads / s_tops / vocab_moments and
    scatters back into full [P*f, ...] buffers with bit-exact parity vs uncompacted computation."""
    reads = _load_script("scripts/pipeline/reads.py", "r7_reads_mlp")
    reads._clear_lens_caches()
    torch.manual_seed(750)

    d, f, V = 24, 16, 48
    signs = (1, -1)
    P_cnt = len(signs)
    keep = torch.arange(100, 100 + V, dtype=torch.int64)
    unembed = torch.randn(V, d).half()
    gamma = torch.ones(d)
    null = torch.randn(d, 2)
    emb = torch.randn(V, d).half()
    eye_d = torch.eye(d)
    a_m = torch.randn(d, d) * 0.1
    s2 = a_m @ a_m.T + torch.eye(d)
    # Isolate dims 0, 1 in s2 so an axis-aligned column 5 projects to exact 0.0 under orthogonal_write
    s2[:2, :] = 0.0
    s2[:, :2] = 0.0
    s2[0, 0] = 1.0
    s2[1, 1] = 1.0

    wd = torch.randn(d, f)
    a = torch.randn(f, d)
    b = torch.randn(f, d)
    # Dead write columns (0, 3, 9), dead read neurons (0, 3, 12), and orth-dead column (5: exact e_0 in span{e_0, e_1})
    for j in (0, 3, 9):
        wd[:, j] = 0.0
    for j in (0, 3, 12):
        a[j] = 0.0
        b[j] = 0.0
    a[5] = 0.0
    a[5, 0] = 1.0
    b[5] = 0.0
    b[5, 1] = 1.0
    wd[:, 5] = 0.0
    wd[0, 5] = 1.0
    lobe = torch.ones(P_cnt * f)
    lobe[4] = -1.0
    a_u = a / reads.metric.cov_norm(a, s2).clamp_min(1e-30)
    b_u = b / reads.metric.cov_norm(b, s2).clamp_min(1e-30)
    cov = reads.read_rows(a_u, b_u, lobe)
    # Mark one extra read pole non-finite (only - pole of neuron 7)
    cov[f + 7] = float("nan")

    J_out = torch.randn(d, d) * 0.2 + eye_d
    K_mid = torch.randn(d, d) * 0.2 + eye_d
    J_mid = torch.randn(d, d) * 0.2 + eye_d
    K_out = torch.randn(d, d) * 0.2 + eye_d
    vocab_list = [f"t{i}" for i in range(100 + V)]

    from neuron_lens.data import catalog as cat_mod
    monkeypatch.setattr(cat_mod, "vocab", lambda _m=cat_mod.MODEL: vocab_list)
    monkeypatch.setattr(reads, "SIGNS", signs)
    monkeypatch.setattr(reads, "CAP", None)
    monkeypatch.setattr(reads, "CENTRE", False)
    monkeypatch.setattr(reads, "TOP", 6)
    monkeypatch.setattr(reads, "readout", lambda _dev, with_null=True: (keep, unembed, gamma, null, emb))
    monkeypatch.setattr(reads, "_r_out_count", lambda _fit: 2)
    monkeypatch.setattr(reads, "_use_lens_chunks", lambda: False)
    monkeypatch.setattr(reads, "_fetch_cond_lens", lambda kind, _f, layers, _d: {l: (J_out if kind == "R_out" else K_mid).clone() for l in layers})
    monkeypatch.setattr(reads, "_fetch_raw_lens", lambda kind, _f, layers: {l: (J_mid if kind == "R_mid" else K_out).clone() for l in layers})
    monkeypatch.setattr(reads, "_fetch_hess", lambda _k, _f, layers, hess_side="in": {l: eye_d.clone() for l in layers})
    monkeypatch.setattr(reads, "_read_metric", lambda *_a, **_kw: eye_d.clone())
    monkeypatch.setattr(reads, "_polar", lambda *_a, **_kw: eye_d.clone())
    monkeypatch.setattr(reads, "lobe_signs", lambda _l: lobe.clone())
    monkeypatch.setattr(reads, "poles", lambda _m, _l, _lb, _d: {
        "write": wd.clone(), "a": a.clone(), "b": b.clone(), "s2": s2.clone(), "cov": cov.clone(),
    })
    monkeypatch.setattr(reads, "neuron_keys", lambda layer, width: {
        "site": pa.array(["mlp"] * (P_cnt * width), pa.string()),
        "layer": pa.array([layer] * (P_cnt * width), pa.int16()),
        "unit": pa.array(list(range(width)) * P_cnt, pa.int32()),
        "pole": pa.array([s for s in signs for _ in range(width)], pa.int8()),
    })

    out_path = tmp_path / "mlp_L00.parquet"
    monkeypatch.setattr(reads, "neuron_table", lambda _t, _l: out_path)

    seen_widths = {"layer_reads": [], "s_tops": [], "vocab_moments": []}
    orig_lr, orig_st, orig_vm = reads.layer_reads, reads.s_tops, reads.vocab_moments

    def _spy_lr(vecs, *a, **kw):
        seen_widths["layer_reads"].append(vecs.shape[1])
        return orig_lr(vecs, *a, **kw)

    def _spy_st(cv, *a, **kw):
        seen_widths["s_tops"].append(cv.shape[0])
        return orig_st(cv, *a, **kw)

    def _spy_vm(vecs, *a, **kw):
        seen_widths["vocab_moments"].append(vecs.shape[1])
        return orig_vm(vecs, *a, **kw)

    monkeypatch.setattr(reads, "layer_reads", _spy_lr)
    monkeypatch.setattr(reads, "s_tops", _spy_st)
    monkeypatch.setattr(reads, "vocab_moments", _spy_vm)

    reads.mlp_reads([0], "cpu")
    got_tab = pq.read_table(out_path)

    # Verify compaction actually ran: write has 13 live cols, orth has 12 live cols, read_R has 13 live per pole,
    # read_S has 2*16 - 7 = 25 live rows!
    assert seen_widths["vocab_moments"] == [13]
    assert seen_widths["layer_reads"] == [13, 12, 13, 13]
    assert seen_widths["s_tops"] == [13, 12, 25]

    # Exact uncompacted reference
    ref_cols = {}
    dead_w = torch.cat([(wd.norm(dim=0) == 0).cpu()] * P_cnt)[:, None]
    r_ref = orig_lr(wd, unembed, gamma, J_out, signs=signs, k=6, kz=6, softcap=None, centre=False)
    sk_ref, ku_ref = orig_vm(wd, unembed, gamma, softcap=None, centre=False)
    ref_cols["vocab_skew"] = torch.cat([s * sk_ref for s in signs]).numpy()
    ref_cols["vocab_kurt"] = torch.cat([ku_ref] * P_cnt).numpy()
    reads.put_live(ref_cols, "write_R", keep[reads.by_sign(r_ref["ids"], signs)], reads.by_sign(r_ref["probs"], signs), dead_w)
    reads.put_live(ref_cols, "write_R_z", keep[reads.by_sign(r_ref["zids"], signs)], reads.by_sign(r_ref["z"], signs), dead_w)
    PK = K_out
    sw = wd.T @ PK
    s_ref = orig_st(sw / sw.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, signs, 6)
    for kind, name in (("raw", "write_S"), ("z", "write_S_z")):
        reads.put_live(ref_cols, name, keep[torch.cat([s_ref[kind, x][0] for x in signs])],
                       torch.cat([s_ref[kind, x][1] for x in signs]), dead_w)
    orth = reads.orthogonal_write(wd, a, b, s2)
    dead_o = dead_w | torch.cat([(orth.norm(dim=0) == 0).cpu()] * P_cnt)[:, None]
    ro_ref = orig_lr(orth, unembed, gamma, J_out, signs=signs, k=6, kz=6, softcap=None, centre=False)
    reads.put_live(ref_cols, "write_orth_R", keep[reads.by_sign(ro_ref["ids"], signs)], reads.by_sign(ro_ref["probs"], signs), dead_o)
    reads.put_live(ref_cols, "write_orth_R_z", keep[reads.by_sign(ro_ref["zids"], signs)], reads.by_sign(ro_ref["z"], signs), dead_o)
    so = orth.T @ PK
    so_ref = orig_st(so / so.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, signs, 6)
    for kind, name in (("raw", "write_orth_S"), ("z", "write_orth_S_z")):
        reads.put_live(ref_cols, name, keep[torch.cat([so_ref[kind, x][0] for x in signs])],
                       torch.cat([so_ref[kind, x][1] for x in signs]), dead_o)
    a_g = a / ((a @ eye_d) * a).sum(1, keepdim=True).clamp_min(1e-30).sqrt()
    b_g = b / ((b @ eye_d) * b).sum(1, keepdim=True).clamp_min(1e-30).sqrt()
    v_ref = reads.metric.to_vector(reads.read_rows(a_g, b_g, lobe), eye_d)
    dead_r = ((~torch.isfinite(cov).all(1)) | (cov.norm(dim=1) == 0)).cpu()[:, None]
    rr_ref = [orig_lr(v_ref[i * f:(i + 1) * f].T, unembed, gamma, J_mid, signs=(1,), k=6, kz=6, softcap=None, centre=False)
              for i in range(P_cnt)]
    reads.put_live(ref_cols, "read_R", keep[torch.cat([r["ids"][1] for r in rr_ref])],
                   torch.cat([r["probs"][1] for r in rr_ref]), dead_r)
    reads.put_live(ref_cols, "read_R_z", keep[torch.cat([r["zids"][1] for r in rr_ref])],
                   torch.cat([r["z"][1] for r in rr_ref]), dead_r)
    cs = cov @ K_mid
    sr_ref = orig_st(cs / cs.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, (1,), 6)
    for kind, name in (("raw", "read_S"), ("z", "read_S_z")):
        reads.put_live(ref_cols, name, keep[sr_ref[kind, 1][0]], sr_ref[kind, 1][1], dead_r)

    for col in ("vocab_skew", "vocab_kurt"):
        g_np = got_tab.column(col).to_numpy()
        r_np = ref_cols[col]
        np.testing.assert_array_equal(np.isnan(g_np), np.isnan(r_np))
        np.testing.assert_allclose(g_np[~np.isnan(r_np)], r_np[~np.isnan(r_np)], atol=1e-6)
    for base in ("write_R", "write_R_z", "write_S", "write_S_z",
                 "write_orth_R", "write_orth_R_z", "write_orth_S", "write_orth_S_z",
                 "read_R", "read_R_z", "read_S", "read_S_z"):
        assert got_tab.column(f"{base}_ids").combine_chunks().equals(ref_cols[f"{base}_ids"]), base
        assert got_tab.column(f"{base}_str").combine_chunks().equals(ref_cols[f"{base}_str"]), base
        gv = got_tab.column(f"{base}_val").combine_chunks().flatten().to_numpy(zero_copy_only=False)
        rv = ref_cols[f"{base}_val"].flatten().to_numpy(zero_copy_only=False)
        np.testing.assert_array_equal(np.isnan(gv), np.isnan(rv))
        np.testing.assert_allclose(gv[~np.isnan(rv)], rv[~np.isnan(rv)], atol=1e-6)

    # All-dead layer edge case must not crash (vocab_moments skipped cleanly, all -1 / NaN)
    monkeypatch.setattr(reads, "poles", lambda _m, _l, _lb, _d: {
        "write": torch.zeros(d, f), "a": torch.zeros(f, d), "b": torch.zeros(f, d),
        "s2": s2.clone(), "cov": torch.zeros(P_cnt * f, d),
    })
    out_dead = tmp_path / "mlp_dead.parquet"
    monkeypatch.setattr(reads, "neuron_table", lambda _t, _l: out_dead)
    reads.mlp_reads([0], "cpu")
    dead_tab = pq.read_table(out_dead)
    assert np.all(np.isnan(dead_tab.column("vocab_skew").to_numpy()))
    assert all(s == "" for s in dead_tab.column("write_R_str").to_pylist())


# ---------------------------------------------------------------------------
# R7-Fix-2.4: catalog.joined vectorized PyArrow bit-for-bit exactness
# ---------------------------------------------------------------------------


def test_r7_catalog_joined_vectorized_bit_exact(monkeypatch):
    """Perf P2 #8 part 1: vectorized catalog.joined is 100% bit-for-bit identical to the Python reference
    across all edge cases (all -1, mixed -1, empty rows, k=0, k=1, empty string/Unicode/whitespace/pipe tokens)."""
    from neuron_lens.data import catalog as cat_mod

    v_test = [
        "hello",
        " world",
        "⏎",
        "␍",
        "",            # empty token string
        " ",           # single space
        "\t  ",        # tabs + spaces
        "中文",         # CJK
        "a | b",       # literal separator inside token
        "🚀λ∑",        # multi-byte Unicode / emoji
    ]
    fake_model = "test/joined-edge-cases"
    monkeypatch.setattr(cat_mod, "vocab", lambda _m=cat_mod.MODEL: v_test)

    def _ref(ids: torch.Tensor, k: int = 8) -> pa.Array:
        return pa.array([" | ".join(v_test[i] for i in row if i >= 0) for row in ids[:, :k].tolist()], type=pa.string())

    cases = [
        # Mixed valid, all -1, single valid, leading/middle/trailing -1, empty token, whitespace, Unicode, pipe token
        (torch.tensor([
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, 0, -1, 7, -1, 9, -1, -1, -1, -1],
            [4, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [4, 4, -1, -1, -1, -1, -1, -1, -1, -1],
            [8, 5, 6, 2, -1, 3, 7, 9, 0, 1],
            [-1, -1, -1, -1, -1, -1, -1, 0, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, 0, 1],  # all -1 in first k=8, valid past k=8!
        ], dtype=torch.int64), 8),
        # int32 tensor + non-contiguous slice
        (torch.tensor([[9, -1, 7, 2], [-1, -1, -1, -1], [0, 8, -1, 5]], dtype=torch.int32)[:, ::2], 8),
        # k == 1 (mix of valid and -1)
        (torch.tensor([[0, 1], [-1, 2], [4, -1], [9, 8]], dtype=torch.int64), 1),
        # k == 0
        (torch.tensor([[0, 1], [-1, -1]], dtype=torch.int64), 0),
        # zero columns
        (torch.empty((3, 0), dtype=torch.int64), 8),
        # zero rows (with width 8 and width 0)
        (torch.empty((0, 8), dtype=torch.int64), 8),
        (torch.empty((0, 0), dtype=torch.int64), 8),
        # single row all -1
        (torch.tensor([[-1, -1, -1]], dtype=torch.int64), 3),
        # no -1 at all (fast path skipping all_neg if_else)
        (torch.tensor([[0, 1, 7], [9, 8, 2]], dtype=torch.int64), 3),
    ]

    for ids, k in cases:
        got = cat_mod.joined(ids, k=k, model=fake_model)
        ref = _ref(ids, k=k)
        assert got.type == pa.string()
        assert got.null_count == 0
        assert got.equals(ref), f"mismatch for shape={tuple(ids.shape)}, k={k}: got={got.to_pylist()} vs ref={ref.to_pylist()}"

    # Cache invalidation when vocab() returns a new list object for the same model key
    v_test2 = ["NEW0", "NEW1"]
    monkeypatch.setattr(cat_mod, "vocab", lambda _m=cat_mod.MODEL: v_test2)
    got2 = cat_mod.joined(torch.tensor([[0, -1, 1]], dtype=torch.int64), k=3, model=fake_model)
    assert got2.to_pylist() == ["NEW0 | NEW1"]



