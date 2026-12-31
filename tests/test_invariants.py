"""Silent numerical and data-integrity invariants across the estimator, readout and catalog helpers."""
import pytest
import torch

from rslens.transport import Accumulator

from neuron_lens.data import firings, stats
from neuron_lens.units import kq as kq_neurons, qk as qk_neurons, readout


def test_accumulator_weighted_merge_roundtrip():
    a = Accumulator({"mid": 2}, 4)
    b = Accumulator({"mid": 2}, 4)
    x = torch.ones(2, 4, 4)
    a.sums[("mid", 0)] += 10.0 * x
    a.n_docs[0] += 1
    a.weights[0] += 10.0
    b.sums[("mid", 1)] += 30.0 * (2 * x)
    b.n_docs[1] += 1
    b.weights[1] += 30.0
    assert "weights" in a.state()

    merged = Accumulator.from_state(a.state())
    merged.merge(b)
    assert merged.weights == [10.0, 30.0]
    assert torch.allclose(merged.mean("mid"), torch.full((2, 4, 4), 1.75))


def test_readout_linear_and_softcap_ignore_dead_and_nan_columns():
    torch.manual_seed(0)
    V, d, n_live = 64, 16, 12
    unembed = torch.randn(V, d)
    gamma = torch.ones(d)
    live_vecs = torch.randn(d, n_live)
    dirty_vecs = torch.cat([live_vecs, torch.zeros(d, 2), torch.full((d, 2), float("nan"))], dim=1)

    m0, s0 = readout.layer_logit_stats(live_vecs, unembed, gamma)
    m1, s1 = readout.layer_logit_stats(dirty_vecs, unembed, gamma)
    assert torch.isfinite(m1).all() and torch.isfinite(s1).all()
    assert torch.allclose(m0, m1, atol=1e-5) and torch.allclose(s0, s1, atol=1e-5)

    for softcap in (None, 30.0):
        r0 = readout.layer_reads(live_vecs, unembed, gamma, k=5, signs=(1,), softcap=softcap)
        r1 = readout.layer_reads(dirty_vecs, unembed, gamma, k=5, signs=(1,), softcap=softcap)
        for key in ("z", "zids", "probs", "ids"):
            assert torch.allclose(r0[key][1][:n_live], r1[key][1][:n_live], atol=1e-4)
        assert torch.isfinite(r1["z"][1][:n_live]).all()


def test_modal_share_matches_naive_reference():
    torch.manual_seed(1)
    tok = torch.randint(0, 6, (25, 16))
    ok = torch.rand(25, 16) > 0.35
    ok[0] = False
    ok[1] = True
    tok[1] = 3
    got = stats.modal_share(tok, ok)
    # Naive O(N·K^2) reference
    eq = (tok.unsqueeze(-1) == tok.unsqueeze(-2)) & ok.unsqueeze(-1) & ok.unsqueeze(-2)
    want = eq.sum(-1).max(-1).values.float() / ok.sum(-1).clamp_min(1).float()
    assert torch.allclose(got, want, atol=1e-6)
    empty = stats.modal_share(torch.empty((4, 0), dtype=torch.long), torch.empty((4, 0), dtype=torch.bool))
    assert empty.shape == (4,) and (empty == 0).all()


def test_self_map_zero_preactivation_is_finite():
    d, f = 8, 6
    acc = firings.Accumulator({0: (torch.zeros(0, dtype=torch.long),) * 3}, f, d, "cpu")
    acc.weights[0] = {
        "centred": False, "up": None, "act": torch.nn.GELU(),
        "gate": torch.randn(f, d), "norm": torch.ones(d), "gm": torch.zeros(f),
        "b": torch.zeros(f), "gw": torch.randn(f), "gg": torch.ones(f), "ww": torch.ones(f),
    }
    x = torch.zeros(f, d)
    out = acc.self_map(0, x, torch.arange(f), torch.ones(f))
    assert torch.isfinite(out).all()


def test_whiten_heads_matches_single_head():
    torch.manual_seed(2)
    N, H, d = 64, 4, 12
    X = torch.randn(N, H, d)
    # Force one head to have rank deficiency
    X[:, 2, -2:] = X[:, 2, :2]
    got = kq_neurons._whiten_heads(X, 1e-4, torch.device("cpu"))
    if torch.backends.mps.is_available():
        got_mps = kq_neurons._whiten_heads(X.to("mps"), 1e-4, torch.device("mps"))
        for g0, g1 in zip(got, got_mps):
            assert g0.rank == g1.rank and torch.allclose(g0.scale, g1.scale, atol=1e-5)
    for h in range(H):
        Xd = X[:, h].double()
        mu = Xd.mean(0)
        Xc = Xd - mu
        e, U = torch.linalg.eigh((Xc.T @ Xc) / (N - 1))
        e, U = e.flip(0), U.flip(1)
        rank = max(1, int((e > 1e-4 * e[0].clamp_min(1e-30)).sum().item()))
        s = e[:rank].sqrt()
        Z = (Xc @ (U[:, :rank] / s)).float()
        g_h = got[h]
        assert g_h.rank == rank
        assert torch.allclose(g_h.mean, mu, atol=1e-6)
        assert torch.allclose(g_h.scale, s, atol=1e-6)
        assert torch.allclose(g_h.Z.abs(), Z.abs(), atol=1e-5)


def test_key_writes_and_k_feeds_respect_lens_padding():
    torch.manual_seed(3)
    B, T, Hk, Hv, dk, dv = 2, 10, 2, 4, 4, 6
    lens = torch.tensor([6, 8])

    # DeltaNet key_writes: changing padded tokens >= lens must not change writes
    def make_un(pad_scale: float) -> qk_neurons.Unrolled:
        torch.manual_seed(4)
        q = torch.randn(B, T, Hk * dk)
        k = torch.randn(B, T, Hk * dk)
        u = torch.randn(B, Hv, T, dv)
        gc = -torch.rand(B, Hv, T).cumsum(-1) * 0.2
        gate = torch.randn(B, T, Hv, dv)
        for b, L in enumerate(lens.tolist()):
            q[b, L:] *= pad_scale
            gate[b, L:] *= pad_scale
        return qk_neurons.Unrolled(torch.zeros(1), torch.zeros(1), q, k, u, gc, gate, Hv // Hk, dk)

    b = torch.tensor([0, 1])
    t = torch.tensor([2, 3])
    n = torch.tensor([1, 5])
    w1 = qk_neurons.key_writes(make_un(1.0), b, t, n, lens=lens)
    w2 = qk_neurons.key_writes(make_un(99.0), b, t, n, lens=lens)
    assert torch.allclose(w1, w2, atol=1e-6)

    # Softmax k_feeds: changing padded positions >= lens must not change feeds
    H, G, hd = 4, 2, 6
    rep = H // G

    def make_state(pad_scale: float) -> kq_neurons.State:
        torch.manual_seed(5)
        p = torch.tril(torch.rand(B, H, T, T) + 0.1)
        p = p / p.sum(-1, keepdim=True)
        v = torch.randn(B, T, G, hd)
        o = torch.randn(B, T, H, hd)
        K = torch.randn(B, T, G, hd)
        Q = torch.randn(B, T, H, hd)
        lam = torch.randn(B, T, H, hd)
        kap = torch.randn(B, T, H, hd)
        Kbar = K.cumsum(1) / torch.arange(1, T + 1)[None, :, None, None]
        for bi, L in enumerate(lens.tolist()):
            v[bi, L:] *= pad_scale
            o[bi, L:] *= pad_scale
            lam[bi, L:] *= pad_scale
        return kq_neurons.State(Q, K, None, None, p, v, None, o, K, Q, lam, kap, Kbar, rep, K, 0, False)

    g = torch.tensor([0, 1])
    c = torch.tensor([2, 4])
    f1 = kq_neurons.k_feeds(make_state(1.0), b, t, g, c, lens=lens)
    f2 = kq_neurons.k_feeds(make_state(99.0), b, t, g, c, lens=lens)
    assert torch.allclose(f1, f2, atol=1e-6)


def test_fp16_mlp_vjp_and_jvp_zero_tangents_stay_finite():
    from relp import layers
    from relp.layers.mlp import _contract_rows
    d, f, n = 8, 12, 4
    mlp = layers.DenseMLP(
        wg=torch.randn(f, d, dtype=torch.float16),
        wu=None,
        wd=torch.randn(d, f, dtype=torch.float16),
        cg=torch.randn(n, f, dtype=torch.float16),
        cu=None,
    )
    chunk = layers.MLPChunk(n2=None, mlp=mlp, post2=None, s=None)
    zeros = torch.zeros(d, n, d, dtype=torch.float16)
    M = _contract_rows(mlp, None)
    assert torch.isfinite(layers.mlp_bmm_vjp(chunk, M, zeros)).all()
    assert torch.isfinite(layers.mlp_bmm_jvp(chunk, M, zeros)).all()
    assert torch.isfinite(layers.mlp_chunk_vjp(chunk, zeros)).all()
    assert torch.isfinite(layers.mlp_chunk_jvp(chunk, zeros)).all()


def test_drivers_cache_restore_resets_deltanet_cumulative_length():
    import importlib.util
    from pathlib import Path
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    spec = importlib.util.spec_from_file_location("drivers_mod", Path("scripts/pipeline/drivers.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    torch.manual_seed(6)
    cfg = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"],
    )
    model = Qwen3_5TextModel(cfg).eval()
    prefix_ids = torch.randint(0, 64, (2, 6))
    suffix_ids = torch.randint(0, 64, (2, 4)).repeat_interleave(3, 0)
    with torch.inference_mode():
        pre = model(input_ids=prefix_ids, use_cache=True).past_key_values
        cache = model(input_ids=prefix_ids, use_cache=True).past_key_values
        mod.repeat(cache, 3)
        snap = mod.snapshot_cache(cache, pre)
        y0 = model(input_ids=suffix_ids, past_key_values=cache, use_cache=True).last_hidden_state.clone()
        mod.restore_cache(cache, snap, 3)
        y1 = model(input_ids=suffix_ids, past_key_values=cache, use_cache=True).last_hidden_state.clone()
    assert torch.allclose(y0, y1, atol=1e-6)


def test_edges_unit_columns_sign_grid_and_imports(tmp_path):
    import importlib.util
    from pathlib import Path
    import numpy as np
    import pyarrow.parquet as pq
    from neuron_lens.data import graph

    spec = importlib.util.spec_from_file_location("edges_mod", Path("scripts/pipeline/edges.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "experts")

    # 3 units in layer 0: unit 0 normal (+1,-1), unit 1 neg-A (-1,+1), unit 2 one-sided (+1,+1)
    sign_grid = torch.tensor([[[1, -1, 1], [-1, 1, 1]]], dtype=torch.int8)  # [L=1, 2, n=3]
    lists = (
        torch.tensor([[0.5, 0.4, 0.3, 0.2]]),
        torch.tensor([[0, 1, 1, 2]]),
        torch.tensor([[1.0, 2.0, -3.0, -4.0]]),
        torch.tensor([[0.5, 0.6, -0.7, -0.8]]),
    )
    out_tab = graph.from_unit_out("mlp", 0, np.array([7], dtype=np.int32), np.array([1], dtype=np.int8),
                                  "ov", lists, 3, "v", sign_grid)
    assert out_tab.schema == graph.GRAPH_SCHEMA
    # Shared-sign unit 2 emits BOTH dst_pole=+1 and dst_pole=-1 (never 0 on a signed site)
    assert out_tab.column("dst_pole").to_pylist() == [1, -1, 1, 1, -1]
    assert torch.allclose(torch.tensor(out_tab.column("aux").to_pylist()),
                          torch.tensor([0.5, 0.6, 0.7, -0.8, -0.8]), atol=1e-3, rtol=1e-3)
    assert out_tab.column("rank_out").to_pylist() == [0, 1, 2, 3, 3]
    assert out_tab.column("rank_in").to_pylist() == [None, None, None, None, None]

    # Verify _unit_in_graph matches from_unit_out on all three sign cases and deduplicates bidirectionally!
    in_lists = (
        torch.tensor([[0.5], [0.4], [0.2]]),
        torch.tensor([[7], [7], [7]]),
        torch.tensor([[1.0], [2.0], [-4.0]]),
        torch.tensor([[0.5], [0.6], [-0.8]]),
    )
    in_tab = mod._unit_in_graph("mlp", "ov", 0, in_lists, f_src=10, p_src=2, channel="v",
                                sign_pair=(sign_grid[0, 0], sign_grid[0, 1]))
    # Also test dedup_bidirectional with 3+ duplicate copies of the same edge key
    dup_extra = graph.make_table(
        src_site="mlp", src_layer=np.array([0]), src_unit=np.array([7]), src_pole=np.array([1]),
        dst_site="ov", dst_layer=np.array([0]), dst_unit=np.array([0]), dst_pole=np.array([1]),
        channel="v", mechanism="weight", value=np.array([0.5]), aux=np.array([0.5]),
        rank_in=np.array([5]), rank_out=np.array([4]),
    )
    p = tmp_path / "weights_ov_L00.parquet"
    graph.write_graph(graph.dedup_bidirectional([in_tab, out_tab, dup_extra]), p)
    got = pq.read_table(p)
    assert got.schema == graph.GRAPH_SCHEMA
    # Check zstd compression and BYTE_STREAM_SPLIT on float columns
    meta = pq.read_metadata(p)
    assert meta.row_group(0).column(0).compression == "ZSTD"
    col_encs = {meta.row_group(0).column(i).path_in_schema: set(meta.row_group(0).column(i).encodings)
                for i in range(meta.row_group(0).num_columns)}
    assert "BYTE_STREAM_SPLIT" in col_encs["value"]
    assert "BYTE_STREAM_SPLIT" in col_encs["aux"]
    # Every signed edge must have non-zero dst_pole, and min valid rank is kept across 3 duplicates!
    by_dst = {(r["dst_unit"], r["dst_pole"]): (r["rank_in"], r["rank_out"], r["value"], r["aux"]) for r in got.to_pylist()}
    assert by_dst[0, 1][:2] == (0, 0) and abs(by_dst[0, 1][3] - 0.5) < 1e-3
    assert by_dst[1, -1][:2] == (0, 1) and abs(by_dst[1, -1][3] - 0.6) < 1e-3
    assert by_dst[2, 1][:2] == (0, 3) and abs(by_dst[2, 1][3] - (-0.8)) < 1e-3
    assert by_dst[2, -1][:2] == (0, 3) and abs(by_dst[2, -1][3] - (-0.8)) < 1e-3
    assert (2, 0) not in by_dst


def test_full_covariance_metric_invariants():
    from neuron_lens.estimator import metric

    torch.manual_seed(7)
    d = 12
    # 1. Sums full-covariance accumulation matches exact centred covariance
    acc = metric.Sums(n_layers=2, d=d)
    x0 = torch.randn(40, d) * torch.linspace(0.5, 5.0, d)
    x1 = torch.randn(40, d) * torch.linspace(0.5, 5.0, d)
    acc.add("in", 0, x0, 0)
    acc.add("in", 0, x1, 1)
    acc.sums["n"][0] += len(x0)
    acc.sums["n"][1] += len(x1)
    v_all = torch.cat([x0, x1])
    v_all = v_all * torch.rsqrt(v_all.pow(2).mean(-1, keepdim=True))
    vc = v_all - v_all.mean(0)
    want_cov = (vc.T @ vc) / len(v_all)
    got_cov = acc.cov()["in"][0]
    assert torch.allclose(got_cov, want_cov, atol=1e-5)
    assert torch.allclose(acc.sigma()["in"][0], want_cov.diagonal().sqrt(), atol=1e-5)
    assert len(acc.split_half("in")) == 3 and acc.split_half("in")[0] > 0

    # 2. Diagonal covariance reduces to s2 = sigma / |gamma| (with COV_FLOOR on Σ_y)
    sigma = torch.linspace(0.5, 4.0, d)
    gamma = torch.linspace(0.5, 3.0, d)
    S_diag, L_d, Li_d = metric.from_cov(torch.diag(sigma.pow(2)), gamma)
    lam_d = (sigma * gamma).pow(2)
    want_s2 = (lam_d + metric.COV_FLOOR * lam_d.mean()).sqrt() / gamma.pow(2)
    assert torch.allclose(S_diag.diagonal(), want_s2, atol=1e-5)
    assert (S_diag - torch.diag(S_diag.diagonal())).abs().max() < 1e-6

    # 3. Correlated covariance + Gemma-4-style 10^4x coordinate rescaling covariance
    A = torch.randn(d, d)
    cov = A @ A.T / d + 0.1 * torch.eye(d)
    S, L, L_inv = metric.from_cov(cov, gamma)
    S._metric_pack = (int(S._version), L, L_inv)
    assert torch.allclose(L @ L.T, S, atol=1e-4)
    assert torch.allclose(L_inv @ L, torch.eye(d), atol=1e-4)
    c = torch.randn(5, d)
    v = torch.randn(5, d)
    assert torch.allclose(metric.vector(metric.covector(v, S), S), v, atol=1e-4)
    assert torch.allclose(metric.cov_norm(c, S).pow(2), ((c @ S) * c).sum(-1, keepdim=True), atol=1e-4)
    assert torch.allclose(metric.whiten_cov(c, S) @ metric.whiten_vec(v.T, S, dim=0), c @ v.T, atol=1e-4)

    # Coordinate rescaling x -> K x, gamma -> K^-1 gamma (spanning 10^4x!), both cached and unpacked fallback
    K = torch.logspace(-2, 2, d)
    cov_k = K[:, None] * cov * K[None, :]
    S_k, L_k, Li_k = metric.from_cov(cov_k, gamma / K)
    S_k_raw = S_k.clone()  # without _metric_pack: tests scale-covariant _unpack fallback
    S_k._metric_pack = (int(S_k._version), L_k, Li_k)
    for Sk in (S_k, S_k_raw):
        assert torch.allclose(metric.cov_norm(c / K, Sk), metric.cov_norm(c, S), rtol=1e-3, atol=1e-4)
        assert torch.allclose(metric.vec_norm(v * K, Sk), metric.vec_norm(v, S), rtol=1e-3, atol=1e-4)

    if torch.backends.mps.is_available():
        acc_m = metric.Sums(n_layers=1, d=d, device="mps")
        acc_m.add("in", 0, x0.to("mps"), 0)
        acc_m.add("in", 0, x1.to("mps"), 1)
        acc_m.sums["n"][0] += len(x0)
        acc_m.sums["n"][1] += len(x1)
        assert torch.allclose(acc_m.cov()["in"][0].cpu(), want_cov, atol=1e-4)
        assert acc_m.split_half("in")[0] > 0

    # 4. Exact rotation covariance when gamma = 1
    R = torch.linalg.qr(torch.randn(d, d))[0]
    S_1, _, _ = metric.from_cov(cov, torch.ones(d))
    S_r, _, _ = metric.from_cov(R @ cov @ R.T, torch.ones(d))
    assert torch.allclose(S_r, R @ S_1 @ R.T, atol=1e-4)


def test_metric_build_factors_forwards_default_device(monkeypatch):
    """_build_factors passes device=_dev.default() to rslens.metric.from_cov and returns CPU FP32 factors."""
    from neuron_lens.estimator import metric

    d = 8
    g = torch.Generator().manual_seed(71)
    A = torch.randn((d, d), generator=g)
    cov_mat = (A @ A.T) / d + 0.1 * torch.eye(d)
    gamma = torch.ones(d)
    seen_devices = []
    real_from_cov = metric.from_cov

    def _spy_from_cov(cov, gam, *, floor_frac=metric.COV_FLOOR, device=None):
        seen_devices.append(device)
        return real_from_cov(cov, gam, floor_frac=floor_frac, device=device)

    metric.clear_cache()
    try:
        monkeypatch.setattr(metric, "cov_layer", lambda _mid, _pt, _lay: cov_mat)
        monkeypatch.setattr(metric, "norm_weight", lambda _mid, _pt, _lay: gamma)
        monkeypatch.setattr(metric, "from_cov", _spy_from_cov)
        monkeypatch.setattr(metric._dev, "default", lambda: "cpu")

        S, L, L_inv = metric._build_factors("fake/model", "in", 0)
        assert seen_devices == ["cpu"]
        assert S.device.type == "cpu" and S.dtype == torch.float32
        assert L.device.type == "cpu" and L.dtype == torch.float32
        assert L_inv.device.type == "cpu" and L_inv.dtype == torch.float32
        assert getattr(S, "_metric_pack", None) is not None
    finally:
        metric._build_factors.cache_clear()


def test_ngrams_exact_corpus_counts_and_dedup():
    import numpy as np
    from neuron_lens.data import ngrams

    # 3 short documents with deliberate boundary tokens to verify zero cross-doc bleed
    docs = [
        [10, 20, 30, 40, 20, 30, 50],
        [30, 40, 10, 20, 30, 99],
        [40, 10, 20, 30, 77, 88, 10, 20, 30],
    ]
    flat = np.array([t for d in docs for t in d], dtype=np.int32)
    lens = [len(d) for d in docs]
    start = np.array([0, *np.cumsum(lens)], dtype=np.int64)
    vocab = 128

    # Brute-force per-doc counts for all 5 patterns
    brute = {pat: {} for pat in ngrams.PATTERNS}
    for d in docs:
        for p in range(len(d)):
            for pat in ngrams.PATTERNS:
                if p >= max(pat):
                    key = tuple(d[p - lag] for lag in pat)
                    pk = int(ngrams._pack([np.array([x]) for x in key], vocab)[0])
                    brute[pat][pk] = brute[pat].get(pk, 0) + 1

    cand_sets = {pat: set(brute[pat].keys()) for pat in ngrams.PATTERNS}
    # Force tiny chunk_tokens=5 so chunks split inside and across doc boundaries
    got_counts, got_total = ngrams.corpus_counts(flat, start, cand_sets, vocab, chunk_tokens=5)
    for pat in ngrams.PATTERNS:
        assert got_total[pat] == sum(max(0, L - max(pat)) for L in lens)
        assert got_counts[pat] == brute[pat]

    # End-to-end mine_pass + format_layer: pole 0 fires on (10, 20, 30) 3 times, pole 1 is silent
    saved = {
        "tokens": torch.from_numpy(flat),
        "doc_start": torch.from_numpy(start),
        "state": {
            "top": {
                "val": torch.tensor([[[[5.0, -1.0], [4.0, -1.0], [3.0, -1.0]]]]),  # [nl=1, P=1, K=3, f=2]
                "doc": torch.tensor([[[[0, 0], [1, 0], [2, 0]]]], dtype=torch.int32),
                "pos": torch.tensor([[[[2, 0], [4, 0], [3, 0]]]], dtype=torch.int16),
            }
        },
    }
    mined = ngrams.mine_pass(saved, [0], [(2, np.arange(2))], vocab)
    dec = lambda i: f"t{i}"
    dec_seq = lambda seq: "+".join(f"t{i}" for i in seq)
    texts, modes, lifts = ngrams.format_layer(mined["per_layer"][0], mined["corp"], mined["total"], mined["v_stride"], dec, dec_seq)
    assert "t10+t20+t30" in texts[0] and "×3" in texts[0]
    # Sub-grams (20,30), (10,20), (10,30) should be deduplicated out once trigram (10,20,30) wins
    assert "'t20+t30'" not in texts[0] and "'t10+t20'" not in texts[0] and "'t10'…'t30'" not in texts[0]
    assert "'t40'……'t30'×2" in texts[0]
    assert abs(float(modes[0]) - 1.0) < 1e-6 and float(lifts[0]) > 1.0
    assert texts[1] == "" and float(modes[1]) == 0.0 and np.isnan(lifts[1])

    # Empty corpus edge case
    empty_saved = {"tokens": torch.zeros(0, dtype=torch.int32), "doc_start": torch.tensor([0], dtype=torch.int64),
                   "state": {"top": {"val": torch.full((1, 1, 2, 2), -1.0), "doc": torch.zeros((1, 1, 2, 2), dtype=torch.int32),
                                     "pos": torch.zeros((1, 1, 2, 2), dtype=torch.int16)}}}
    em = ngrams.mine_pass(empty_saved, [0], [(2, np.arange(2))], vocab)
    et, emo, eli = ngrams.format_layer(em["per_layer"][0], em["corp"], em["total"], em["v_stride"], dec, dec_seq)
    assert et == ["", ""] and (emo == 0).all() and np.isnan(eli).all()


def test_kq_split_mask_block_invariants():
    """Block-split FastICA on contiguous partial RoPE, non-contiguous proportional RoPE (Gemma 4), full RoPE,
    and NoPE: exact W @ A = I, exact reconstruction, zero cross-subspace mixing, and rotary flag placement."""
    torch.manual_seed(11)
    N, H, hd = 400, 2, 16
    parity = torch.arange(N) % 2
    # Heavy-tailed signal so ICA is well-conditioned
    X = torch.randn(N, H, hd).sign() * torch.randn(N, H, hd).abs().pow(1.8)

    # Non-contiguous proportional RoPE mask (like Gemma 4 global: [0..2) U [8..10) = 4 rotary, 12 free)
    inv_prop = torch.cat([torch.tensor([1.0, 0.25]), torch.zeros(6)])
    prop_mask = kq_neurons.rotary_mask_from_inv_freq(inv_prop, hd)
    assert prop_mask.tolist() == [True, True, False, False, False, False, False, False,
                                  True, True, False, False, False, False, False, False]

    for mask in (
        torch.tensor([True] * 4 + [False] * 12),  # contiguous partial RoPE (Qwen3.5 / Pythia)
        prop_mask,                                 # non-contiguous proportional RoPE (Gemma 4 full)
        torch.ones(hd, dtype=torch.bool),          # full RoPE (Qwen3 / OLMo 3 / Gemma 4 sliding)
        torch.zeros(hd, dtype=torch.bool),         # NoPE (Olmicro / Olmo Hybrid)
    ):
        heads = kq_neurons.fit_heads(X, parity, split_mask=mask, split_name="rotary")
        n_rot = int(mask.sum())
        idx_r = mask.nonzero().squeeze(1)
        idx_f = (~mask).nonzero().squeeze(1)
        for h, b in enumerate(heads):
            W, A, mu, rot = b["filters"], b["patterns"], b["mean"], b["rotary"]
            assert torch.allclose(W @ A, torch.eye(hd, dtype=W.dtype), atol=1e-5)
            assert torch.allclose(A @ W, torch.eye(hd, dtype=W.dtype), atol=1e-5)
            assert int(rot.sum()) == n_rot
            assert rot[:n_rot].all() and (~rot[n_rot:]).all()
            if 0 < n_rot < hd:
                # Zero cross-subspace weights: rotary components only touch idx_r, free only touch idx_f
                assert (W[:n_rot, idx_f] == 0).all() and (W[n_rot:, idx_r] == 0).all()
                assert (A[idx_f, :n_rot] == 0).all() and (A[idx_r, n_rot:] == 0).all()
            # Exact reconstruction X - mu == K @ A^T
            Xc = X[:, h].double() - mu
            K = Xc @ W.T
            assert torch.allclose(K @ A.T, Xc, atol=1e-4)


def test_kq_rope_exact_attend_feeds_drivers_and_pairs():
    """Exact RoPE attention decomposition across partial-RoPE gated attention (Qwen3.5), non-contiguous proportional-RoPE
    + v_norm (Gemma 4), full-RoPE sliding window (Olmo 3), and partial-RoPE fused QKV with biases (GPT-NeoX):
    1. ``attend`` matches exact HF forward attention weights and ``side_hook_target`` matches ``attend``'s pre-RoPE q/k;
    2. ``q_feeds``, ``k_feeds``, and ``ov_drivers`` (``qp``, ``kp``, ``q_mean``) match exact ``autograd.functional.jvp``;
    3. ``pair_row`` / ``pair_col`` satisfy exact symmetry, sum identities, and zero rot-free cross-coupling;
    4. ``heads.rope_mean`` is strictly identity on all free dims (including non-contiguous proportional RoPE)."""
    from transformers import (
        Gemma4TextConfig,
        Gemma4TextModel,
        GPTNeoXConfig,
        GPTNeoXModel,
        Olmo3Config,
        Olmo3Model,
        Qwen3_5TextConfig,
        Qwen3_5TextModel,
    )
    from relp.layers import norms as L
    from neuron_lens.units import heads as head_ops

    def rand_split_basis(n_heads: int, hd: int, mask: torch.Tensor, seed: int):
        g = torch.Generator().manual_seed(seed)
        n_r = int(mask.sum())
        idx_r = mask.nonzero().squeeze(1)
        idx_f = (~mask).nonzero().squeeze(1)
        Ws, As, mus = [], [], []
        for _ in range(n_heads):
            if 0 < n_r < hd:
                W = torch.zeros(hd, hd)
                A = torch.zeros(hd, hd)
                for idx, lo, hi in ((idx_r, 0, n_r), (idx_f, n_r, hd)):
                    m = hi - lo
                    R = torch.randn(m, m, generator=g) + 2.5 * torch.eye(m)
                    W[lo:hi, idx] = R
                    A[idx, lo:hi] = torch.linalg.inv(R)
            else:
                W = torch.randn(hd, hd, generator=g) + 2.5 * torch.eye(hd)
                A = torch.linalg.inv(W)
            Ws.append(W)
            As.append(A)
            mus.append(torch.randn(hd, generator=g) * 0.3)
        return {"W": torch.stack(Ws), "A": torch.stack(As), "mu": torch.stack(mus)}

    B, T = 2, 10
    cases = [
        ("qwen35_partial_gated",
         Qwen3_5TextModel(Qwen3_5TextConfig(
             vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
             num_attention_heads=4, num_key_value_heads=2, head_dim=16,
             layer_types=["full_attention"],
             rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25},
         )).eval(), 0, False),
        ("gemma4_proportional_vnorm",
         Gemma4TextModel(Gemma4TextConfig(
             vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
             num_attention_heads=4, num_key_value_heads=2, head_dim=16, global_head_dim=16,
             num_global_key_value_heads=2, layer_types=["full_attention"], sliding_window=6,
             rope_parameters={
                 "full_attention": {"rope_type": "proportional", "rope_theta": 10000.0, "partial_rotary_factor": 0.25},
                 "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
             },
         )).eval(), 0, True),
        ("olmo3_full_sliding",
         Olmo3Model(Olmo3Config(
             vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
             num_attention_heads=4, num_key_value_heads=2, head_dim=16,
             layer_types=["sliding_attention"], sliding_window=5,
         )).eval(), 0, True),
        ("pythia_partial_fused_qkv",
         GPTNeoXModel(GPTNeoXConfig(
             vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
             num_attention_heads=4, rotary_pct=0.25,
         )).eval(), 0, True),
    ]

    for name, stack, layer_idx, use_ov_basis in cases:
        torch.manual_seed(42)
        lay = stack.layers[layer_idx]
        at = getattr(lay, "self_attn", None) or lay.attention
        hd = getattr(at, "head_dim", None) or at.head_size
        x = torch.randn(B, T, stack.config.hidden_size)
        cos, sin = kq_neurons.rope_tables(stack, layer_idx, x)
        assert cos is not None and sin is not None

        # Determine exact rotary mask from the model's inv_freq
        rot_mod = stack.rotary_emb
        lt = getattr(stack.config, "layer_types", None)
        inv = getattr(rot_mod, f"{lt[layer_idx]}_inv_freq", None) if lt else None
        if inv is None:
            inv = rot_mod.inv_freq
        rmask = kq_neurons.rotary_mask_from_inv_freq(inv, hd)
        n_rot = int(rmask.sum())

        # Check rope_mean is strictly identity on all free dims (even non-contiguous Gemma 4!)
        off = torch.softmax(torch.randn(4, T), dim=-1)
        Rbar = head_ops.rope_mean(off, inv.float(), hd)
        if n_rot < hd:
            idx_f = (~rmask).nonzero().squeeze(1)
            eye_f = torch.eye(len(idx_f)).expand(4, -1, -1)
            assert torch.allclose(Rbar[:, idx_f][:, :, idx_f], eye_f, atol=1e-6), name

        H = stack.config.num_attention_heads
        G = getattr(stack.config, "num_key_value_heads", H)
        if hasattr(at, "k_proj"):
            G = at.k_proj.weight.shape[0] // hd
        b_kq = {"k": rand_split_basis(G, hd, rmask, seed=1), "q": rand_split_basis(H, hd, rmask, seed=2)}
        b_ov = rand_split_basis(H, hd, torch.zeros(hd, dtype=torch.bool), seed=3) if use_ov_basis else None

        # Verify side_hook_target captures the exact same pre-RoPE q/k as attend
        captured = {}
        hooks = []
        for side in ("k", "q"):
            mod, ex = kq_neurons.side_hook_target(at, side, hd)
            hooks.append(mod.register_forward_hook(lambda m, a, out, s=side, ex=ex: captured.__setitem__(s, ex(out).detach().float())))
        pos_ids = torch.arange(T)[None].expand(B, T)
        with torch.no_grad():
            if lt and "layer_type" in __import__("inspect").signature(rot_mod.forward).parameters:
                pe = rot_mod(x, pos_ids, lt[layer_idx])
            else:
                pe = rot_mod(x, pos_ids)
            kw = {"shared_kv_states": {}} if "shared_kv_states" in __import__("inspect").signature(at.forward).parameters else {}
            at(x, position_embeddings=pe, attention_mask=None, **kw)
        for hk in hooks:
            hk.remove()

        s = kq_neurons.attend(at, x, b_kq, need_ov=True, ov_basis=b_ov, cos=cos, sin=sin)
        assert torch.allclose(captured["q"], s.q, atol=1e-5), name
        assert torch.allclose(captured["k"], s.k, atol=1e-5), name

        # Verify exact RoPE logit decomposition and pair_row / pair_col identities
        h0, g0, t_q, s_k = 2, 2 // s.rep, T - 1, T - 3
        row_m = kq_neurons.pair_row(s, torch.tensor([h0]), torch.tensor([0]), torch.tensor([t_q]), torch.tensor([s_k]))[0]
        col_m = kq_neurons.pair_col(s, torch.tensor([h0]), torch.tensor([g0]), torch.tensor([0]), torch.tensor([t_q]), torch.tensor([s_k]))[0]
        assert torch.allclose(row_m[0], col_m[0], atol=1e-5), name
        if 0 < n_rot < hd:
            # Rotary Q unit (0) has zero coupling to free K units (n_rot..hd-1) and vice versa
            assert torch.allclose(row_m[n_rot:], torch.zeros(hd - n_rot), atol=1e-6), name
            row_free = kq_neurons.pair_row(s, torch.tensor([h0]), torch.tensor([n_rot]), torch.tensor([t_q]), torch.tensor([s_k]))[0]
            assert torch.allclose(row_free[:n_rot], torch.zeros(n_rot), atol=1e-6), name
            # Free-block M is strictly lag-independent!
            row_free_other = kq_neurons.pair_row(s, torch.tensor([h0]), torch.tensor([n_rot]), torch.tensor([t_q]), torch.tensor([1]))[0]
            assert torch.allclose(row_free, row_free_other, atol=1e-6), name

        # Autograd JVP check of q_feeds, k_feeds, and ov_drivers against exact RoPE softmax!
        mask = kq_neurons._causal_mask(T, x.device)
        win = getattr(at, "sliding_window", None)
        if win is not None:
            ar = torch.arange(T)
            mask = mask & (ar[None] > ar[:, None] - win)

        q_rot_h = s.q_rot[0, :, h0]  # [T, hd]
        k_rot_g = s.k_rot[0, :, g0]  # [T, hd]
        base_logits = (q_rot_h @ k_rot_g.T) * s.scale

        def ov_from_logits(lg):
            p_h = lg.masked_fill(~mask, -torch.inf).softmax(-1)
            v_src = s.v[0, :, h0 if s.v_per_head else g0]
            out_h = p_h @ v_src
            return out_h if s.sg is None else out_h * s.sg[0, :, h0]

        # Test both a rotary channel (0) and a free channel (hd - 1)
        for c in (0, hd - 1):
            qf = kq_neurons.q_feeds(s, torch.tensor([0]), torch.tensor([t_q]), torch.tensor([h0]), torch.tensor([c]))[0]
            kap_t = kq_neurons.kap_at(s, torch.tensor([0]), torch.tensor([t_q]), torch.tensor([h0]), torch.tensor([c]))[0]
            dl = torch.zeros_like(base_logits)
            dl[t_q] = s.Q[0, t_q, h0, c] * kap_t
            _, jvp_q = torch.autograd.functional.jvp(ov_from_logits, (base_logits,), (dl,))
            assert torch.allclose(qf, jvp_q[t_q], atol=1e-4, rtol=1e-4), (name, "q_feeds", c, (qf - jvp_q[t_q]).abs().max().item())

            t_k = T - 4
            kf = kq_neurons.k_feeds(s, torch.tensor([0]), torch.tensor([t_k]), torch.tensor([g0]), torch.tensor([c]))[0, h0 % s.rep]
            lam_all = kq_neurons.lam_at(s, torch.tensor([0]), torch.tensor([t_k]), torch.tensor([g0]), torch.tensor([c]))[0, h0 % s.rep]
            # Verify lam_for_query at query t_q agrees with lam_at at key t_k!
            lam_q_all_s = kq_neurons.lam_for_query(s, torch.tensor([0]), torch.tensor([t_q]), torch.tensor([h0]), torch.tensor([c]))[0]
            assert torch.allclose(lam_q_all_s[t_k], lam_all[t_q], atol=1e-5), (name, "lam_for_query", c)
            dl_k = torch.zeros_like(base_logits)
            dl_k[:, t_k] = lam_all * (s.K_raw[0, t_k, g0, c] - s.Kbar[0, :, g0, c])
            _, jvp_k = torch.autograd.functional.jvp(ov_from_logits, (base_logits,), (dl_k,))
            assert torch.allclose(kf, jvp_k.sum(0), atol=1e-4, rtol=1e-4), (name, "k_feeds", c, (kf - jvp_k.sum(0)).abs().max().item())

        # ov_drivers: qp.sum() + q_mean matches exact total RoPE logit JVP; kp.sum() matches centered-key RoPE logit JVP!
        ch = 3
        qp, kp, q_mean = kq_neurons.ov_drivers(s, torch.tensor([0]), torch.tensor([t_q]), torch.tensor([h0]), torch.tensor([ch]))
        dl_tot = torch.zeros_like(base_logits)
        dl_tot[t_q] = base_logits[t_q]
        _, jvp_tot = torch.autograd.functional.jvp(ov_from_logits, (base_logits,), (dl_tot,))
        assert torch.allclose(qp.sum() + q_mean, jvp_tot[t_q, ch], atol=1e-4, rtol=1e-4), (name, "ov_drivers Q+mean")

        k_c_rot = L._rope(s.k[0, :, g0] - b_kq["k"]["mu"][g0], cos, sin)
        dl_kc = torch.zeros_like(base_logits)
        dl_kc[t_q] = (q_rot_h[t_q] @ k_c_rot.T) * s.scale
        _, jvp_kc = torch.autograd.functional.jvp(ov_from_logits, (base_logits,), (dl_kc,))
        assert torch.allclose(kp.sum(), jvp_kc[t_q, ch], atol=1e-4, rtol=1e-4), (name, "ov_drivers K")


def test_joint_rs_cov_matches_separate_passes():
    """Joint ``rslens.transport.joint_doc`` (sharing one ``relp.layers.linearize`` for cov + penultimate R + full S)
    matches separate ``metric.scale_docs``, ``r_lens_doc``, and ``s_lens_doc`` to fp32 precision on both
    RMSNorm hybrid (Qwen3.5) and parallel LayerNorm (GPT-NeoX) stacks."""
    from rslens import transport
    from transformers import GPTNeoXConfig, GPTNeoXModel, Qwen3_5TextConfig, Qwen3_5TextModel
    from neuron_lens.estimator import metric

    torch.manual_seed(19)
    models = [
        ("qwen35", Qwen3_5TextModel(Qwen3_5TextConfig(
            vocab_size=64, hidden_size=24, intermediate_size=48, num_hidden_layers=3,
            num_attention_heads=2, num_key_value_heads=2, head_dim=12,
            linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=12, linear_value_head_dim=12,
            linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention", "linear_attention"],
        )).eval()),
        ("pythia", GPTNeoXModel(GPTNeoXConfig(
            vocab_size=64, hidden_size=24, intermediate_size=48, num_hidden_layers=3,
            num_attention_heads=2, rotary_pct=0.25,
        )).eval()),
    ]
    docs = [torch.randint(0, 64, (20,)), torch.randint(0, 64, (24,))]

    for name, stack in models:
        d, n = stack.config.hidden_size, len(stack.layers)
        r_n = n - 1
        # Joint pass
        cov_j = metric.Sums(n, d)
        acc_r_j = transport.Accumulator({t: transport.target_layers("R", t, r_n) for t in ("out", "mid")}, d)
        acc_s_j = transport.Accumulator({t: transport.target_layers("S", t, n) for t in ("mid", "out")}, d)
        for i, ids in enumerate(docs):
            transport.joint_doc(stack, ids, i % 2, acc_r=acc_r_j, acc_s=acc_s_j, acc_cov=cov_j, r_layers=r_n)

        # Separate passes
        cov_s = metric.Sums(n, d)
        metric.scale_docs(stack, docs, [i % 2 for i in range(len(docs))], cov_s, transport.SKIP_FIRST, batch_docs=2)
        acc_r_s = transport.Accumulator({t: transport.target_layers("R", t, r_n) for t in ("out", "mid")}, d)
        acc_s_s = transport.Accumulator({t: transport.target_layers("S", t, n) for t in ("mid", "out")}, d)
        # Cut stack for standalone R-lens
        orig_layers = stack.layers
        try:
            stack.layers = orig_layers[:r_n]
            for i, ids in enumerate(docs):
                transport.r_lens_doc(stack, ids, acc_r_s, i % 2)
        finally:
            stack.layers = orig_layers
        for i, ids in enumerate(docs):
            transport.s_lens_doc(stack, ids, acc_s_s, i % 2)

        for k in acc_r_j.sums:
            assert torch.allclose(acc_r_j.sums[k], acc_r_s.sums[k], atol=1e-5), (name, "R", k)
        for k in acc_s_j.sums:
            assert torch.allclose(acc_s_j.sums[k], acc_s_s.sums[k], atol=1e-5), (name, "S", k)
        for pt in ("in", "mid"):
            assert torch.allclose(cov_j.cov()[pt], cov_s.cov()[pt], atol=1e-4), (name, "cov", pt)


def test_run_fused_matches_standalone_sources(monkeypatch):
    """``sources.run_fused`` sharing one forward pass + one ``attend`` / ``unrolled`` across ``ov``, ``qk``, ``kq``
    and ``heads`` produces identical accumulators, source splits, writes, and matches as standalone passes."""
    from types import SimpleNamespace
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
    from neuron_lens import sources
    from neuron_lens.models import geometry, projections, registry
    from neuron_lens.sources import fused as fused_mod, heads as heads_mod, ov as ov_mod, qk as qk_mod, stream as stream_mod

    torch.manual_seed(23)
    cfg = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=24, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=12,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=12, linear_value_head_dim=12,
        linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
    )
    stack = Qwen3_5TextModel(cfg).eval().requires_grad_(False)
    docs = [torch.randint(0, 64, (14,)) for _ in range(6)]
    geo = [
        geometry.Layer(2, 2, 12, False, "linear_attention", "layers.0.", 0, deltanet=True, key_dim=12, gated=True),
        geometry.Layer(2, 2, 12, False, "full_attention", "layers.1.", 1, deltanet=False, gated=True),
    ]
    W_k = torch.stack([torch.eye(12) for _ in range(2)])
    kq_b = {"k": {"W": W_k, "A": W_k, "mu": torch.zeros(2, 12)},
            "q": {"W": W_k, "A": W_k, "mu": torch.zeros(2, 12)}}
    fake_id = "test/tiny-qwen35"

    # Patch catalog/model helpers to point at our tiny synthetic 2-layer hybrid stack
    for mod in (fused_mod, heads_mod, ov_mod, qk_mod, stream_mod):
        if hasattr(mod, "MODEL"):
            monkeypatch.setattr(mod, "MODEL", fake_id)
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(registry, "text_config", lambda m: SimpleNamespace(num_hidden_layers=2, vocab_size=10))
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(geometry, "centred", lambda m: False)
    monkeypatch.setattr(geometry, "max_heads", lambda m: 2)
    monkeypatch.setattr(projections, "qk", lambda m, g, dev="cpu": {
        "Wq": stack.layers[1].self_attn.q_proj.weight.view(2, 24, -1)[:, :12].reshape(24, -1).float(),
        "Wk": stack.layers[1].self_attn.k_proj.weight.float(),
        "q_norm": (1 + stack.layers[1].self_attn.q_norm.weight.float()).expand(2, 12),
        "k_norm": (1 + stack.layers[1].self_attn.k_norm.weight.float()).expand(2, 12),
    })
    monkeypatch.setattr(kq_neurons, "layers", lambda m: [1])
    monkeypatch.setattr(kq_neurons, "built", lambda m: True)
    monkeypatch.setattr(kq_neurons, "width", lambda m, side, layer=None: 0 if layer == 0 else 24)
    monkeypatch.setattr(kq_neurons, "basis", lambda m, layer, dev="cpu": {
        s: {k: v.to(dev) for k, v in kq_b[s].items()} for s in ("k", "q")
    })
    monkeypatch.setattr(qk_neurons, "layers", lambda m: [0])
    monkeypatch.setattr(qk_neurons, "width", lambda m, layer=None: 0 if layer == 1 else 24)
    from neuron_lens.units import ov as ov_neurons
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [0, 1])
    monkeypatch.setattr(ov_neurons, "has_ov", lambda m, layer: True)
    monkeypatch.setattr(ov_neurons, "fitted", lambda m, layer: False)
    monkeypatch.setattr(ov_neurons, "width", lambda m, layer=None: 24)
    monkeypatch.setattr(heads_mod, "acts_column", lambda l, col: torch.ones(64))
    monkeypatch.setattr(ov_mod, "acts_column", lambda l, col: torch.ones(64)) if hasattr(ov_mod, "acts_column") else None

    def make_ov_src(flow=None):
        s = sources.OVSources.__new__(sources.OVSources)
        s.setup(stack, "cpu", sum(len(d) for d in docs), flow=flow)
        s.layers = [0, 1]
        s.channels = ("v", "g")
        s.W, s.QW = 24, 24
        s.by_qk, s.by_k, s.by_q = __import__("collections").defaultdict(list), __import__("collections").defaultdict(list), __import__("collections").defaultdict(list)
        s.kq, s.kq_layers, s.KW, s.NQ = True, {1}, 24, 24
        s.q_mean = torch.zeros(2 * 48)
        s.bases = {}
        s.doc = torch.tensor([0, 1, 2, 4, 5])
        s.pos = torch.tensor([4, 6, 5, 7, 8])
        s.row = torch.tensor([3, 48 + 5, 10, 48 + 2, 48 + 25])
        s.rank = torch.tensor([0, 0, 1, 0, 1])
        s.accumulators(48)
        s.src_pos = torch.full((96, 64), -1, dtype=torch.int32)
        s.src_share = torch.full((96, 64), float("nan"))
        s.v_pos = torch.zeros(96)
        s.v_tot = torch.zeros(96)
        s.looked = torch.zeros(2, 4)
        s.docs, s.buf = None, []
        s.sc = torch.cat([torch.ones(1), s.flow.scalars.cumprod(0)])
        return s

    def make_qk_src(flow=None):
        s = sources.QKSources.__new__(sources.QKSources)
        s.setup(stack, "cpu", sum(len(d) for d in docs), flow=flow)
        s.layers = [0]
        s.W, s.QW = 24, 24
        s.doc = torch.tensor([0, 2, 3, 5])
        s.pos = torch.tensor([5, 6, 7, 8])
        s.row = torch.tensor([2, 24 + 3, 48 + 4, 72 + 1])
        s.rank = torch.tensor([0, 0, 1, 0])
        s.accumulators(96)
        s.src_pos = torch.full((192, 64), -1, dtype=torch.int32)
        s.src_share = torch.full((192, 64), float("nan"))
        s.looked = torch.zeros(2, 4)
        s.feeds = __import__("collections").defaultdict(list)
        s.write = {0: torch.zeros(96, 24)}
        s.wcard = {0: torch.zeros(96, 24)}
        s.docs, s.buf, s.wbuf = None, [], []
        s.sc = torch.cat([torch.ones(1), s.flow.scalars.cumprod(0)])
        return s

    def make_kq_src(flow=None):
        s = sources.KQSources.__new__(sources.KQSources)
        s.setup(stack, "cpu", sum(len(d) for d in docs), flow=flow)
        s.layers = [1]
        s.W = 24
        s.QW, s.kq, s.kq_layers, s.bases = 0, False, {1}, {}
        s.nw = {"k": 24, "q": 24}
        s.off = {"k": 0, "q": 48}
        per = 96
        s.read, s.const, s.const_pre = {}, {}, {}
        s.doc = torch.tensor([1, 2, 4, 5])
        s.pos = torch.tensor([5, 6, 7, 9])
        s.row = torch.tensor([per + 3, per + 48 + 4, per + 24 + 1, per + 48 + 24 + 2])
        s.rank = torch.tensor([0, 0, 1, 0])
        s.accumulators(per)
        s.feeds = __import__("collections").defaultdict(list)
        s.write = {1: torch.zeros(per, 24)}
        s.docs, s.buf, s.wbuf = None, [], []
        s.sc = torch.cat([torch.ones(1), s.flow.scalars.cumprod(0)])
        s.at = None
        return s

    def make_head_src(flow=None):
        s = sources.HeadSources.__new__(sources.HeadSources)
        s.setup(stack, "cpu", sum(len(d) for d in docs), flow=flow)
        s.doc = torch.tensor([0, 3, 4])
        s.pos = torch.tensor([5, 6, 8])
        s.row = torch.tensor([0, 2, 3])
        s.accumulators(2)
        return s

    # Standalone runs
    ov_solo, qk_solo, kq_solo, hd_solo = make_ov_src(), make_qk_src(), make_kq_src(), make_head_src()
    ov_solo.run(docs, batch_docs=2)
    qk_solo.run(docs, batch_docs=2)
    kq_solo.run(docs, batch_docs=2)
    hd_solo.run(docs, batch_docs=2)

    # Fused run sharing ONE Stream and ONE forward pass (including QK HeadAccumulator with "src" site!)
    flow = sources.Stream(stack)
    ov_f, qk_f, kq_f, hd_f = make_ov_src(flow), make_qk_src(flow), make_kq_src(flow), make_head_src(flow)
    empty = (torch.empty(0, dtype=torch.int32),) * 4
    qk_acc = firings.HeadAccumulator({0: empty}, {0: 96}, 24, "cpu")
    hd_acc = firings.HeadAccumulator({0: empty, 1: empty}, {0: 2, 1: 2}, 24, "cpu")
    hd_plan = {0: (torch.tensor([0]), torch.tensor([5]), torch.tensor([2]), torch.tensor([0])),
               1: (torch.tensor([3, 4]), torch.tensor([6, 8]), torch.tensor([1, -1]), torch.tensor([0, 1]))}
    sources.run_fused(docs, 2, stack, "cpu",
                      ov={"src": ov_f}, qk={"src": qk_f, "acc": qk_acc}, kq={"src": kq_f},
                      heads={"src": hd_f, "acc": hd_acc, "plan": hd_plan})

    # Assert exact parity across all four consumers!
    for name, solo, fused_s in (("ov", ov_solo, ov_f), ("qk", qk_solo, qk_f), ("kq", kq_solo, kq_f), ("heads", hd_solo, hd_f)):
        assert torch.equal(solo.count, fused_s.count), name
        for ch in solo.channels:
            assert torch.allclose(solo.weight[ch], fused_s.weight[ch], atol=1e-5), (name, ch, "weight")
            for k in ("emb", "mlp", "const", "heads"):
                assert torch.allclose(solo.dense[ch][k], fused_s.dense[ch][k], atol=1e-5), (name, ch, k)
    assert torch.equal(ov_solo.src_pos, ov_f.src_pos)
    assert torch.allclose(ov_solo.q_mean, ov_f.q_mean, atol=1e-5)
    assert torch.equal(qk_solo.src_pos, qk_f.src_pos)
    assert torch.allclose(qk_solo.write[0], qk_f.write[0], atol=1e-5)
    assert torch.allclose(kq_solo.write[1], kq_f.write[1], atol=1e-5)
    assert kq_solo.write[1].abs().sum() > 0
    assert int(qk_acc.src_count[0].sum()) == int((qk_f.src_pos >= 0).sum())
    assert hd_acc.count[0][0] == 1 and hd_acc.count[1].sum() == 2 and hd_acc.src_count[1][0] == 1 and hd_acc.src_count[1][1] == 0


def test_dead_head_ica_and_rope_mean_and_sums_merge():
    """Dead (rank-0) heads stay finite with live=False, rope_mean handles zero/NaN offsets and attn_scale,
    and metric.Sums.merge + layer-by-layer split_half match single-accumulator sums exactly."""
    from rslens import ica
    from neuron_lens.estimator import metric
    from neuron_lens.units import heads as head_ops

    # 1. Dead head ICA (all zeros and constant vectors)
    X = torch.zeros(64, 2, 8)
    X[:, 1, :] = torch.randn(64, 8, generator=torch.Generator().manual_seed(0))
    parity = torch.arange(64) % 2
    res = ica.fit_heads(X, parity, dev="cpu")
    assert res[0]["rank"] == 0 and not res[0]["live"].any()
    assert torch.isfinite(res[0]["filters"]).all() and torch.isfinite(res[0]["patterns"]).all()
    assert res[1]["rank"] == 8 and res[1]["live"].all()

    # 2. rope_mean zero-sum, NaN, and attn_scale
    inv = torch.tensor([1.0, 0.25])
    off = torch.tensor([[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0], [1.0, 2.0, 1.0]])
    R = head_ops.rope_mean(off, inv, hd=6, attn_scale=1.5)
    assert torch.isfinite(R).all()
    eye_scaled = torch.eye(6)
    eye_scaled[:4, :4] *= 2.25
    assert torch.allclose(R[0], eye_scaled) and torch.allclose(R[1], eye_scaled)
    assert torch.allclose(R[2, 4:, 4:], torch.eye(2))

    # 3. metric.Sums.merge + layer-by-layer split_half + empty-half guard
    a, b, both = metric.Sums(2, 6), metric.Sums(2, 6), metric.Sums(2, 6)
    g = torch.Generator().manual_seed(7)
    for half in (0, 1):
        xs_in = [torch.randn(10, 6, generator=g) for _ in range(3)]
        xs_mid = [torch.randn(10, 6, generator=g) for _ in range(2)]
        dst = a if half == 0 else b
        for acc in (dst, both):
            for l, x in enumerate(xs_in):
                acc.sums["in"][half, l] += x.sum(0)
                acc.sums["in_xx"][half, l] += x.T @ x
            for l, x in enumerate(xs_mid):
                acc.sums["mid"][half, l] += x.sum(0)
                acc.sums["mid_xx"][half, l] += x.T @ x
            acc.sums["n"][half] += 10
            acc.n_docs[half] += 1
    assert all(torch.isnan(torch.tensor(v)) for v in a.split_half("in"))  # empty half -> NaN
    a.merge(b)
    assert torch.allclose(a.cov()["in"], both.cov()["in"], atol=1e-6)
    assert torch.allclose(a.cov()["mid"], both.cov()["mid"], atol=1e-6)
    sh = a.split_half("in")
    c0, c1, cm = a.cov((0,))["in"], a.cov((1,))["in"], a.cov((0, 1))["in"]
    ref = ((c0 - c1).flatten(1).norm(dim=1) / cm.flatten(1).norm(dim=1)).tolist()
    assert all(abs(x - y) < 1e-6 for x, y in zip(sh, ref))


def test_stream_layer_write_matches_mlp_write_without_double_layer_scale(monkeypatch):
    """Stream.layer_write must match projections.mlp_write (not multiply Gemma 4's layer_scale, which callers apply)."""
    import torch.nn as nn
    from neuron_lens.models import anatomy, geometry, projections
    from neuron_lens.sources import Stream

    class FakeNorm(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.weight = nn.Parameter(torch.linspace(0.5, 2.0, d))

    class FakeLayer(nn.Module):
        def __init__(self, d, f):
            super().__init__()
            self.layer_scalar = nn.Parameter(torch.tensor([0.3]))
            self.post_feedforward_layernorm = FakeNorm(d)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(f, d, bias=False)
            with torch.no_grad():
                self.mlp.down_proj.weight.copy_(torch.randn(d, f, generator=torch.Generator().manual_seed(3)))

    from types import SimpleNamespace
    lay = FakeLayer(8, 12)
    parts = SimpleNamespace(post2="post_feedforward_layernorm", down="mlp.down_proj", norms=())
    monkeypatch.setattr(anatomy, "parts", lambda _: parts)
    monkeypatch.setattr(geometry, "centred", lambda _: False)
    s = Stream.__new__(Stream)
    s.neurons = None
    s.layers = [lay]
    got = s.layer_write(0, "cpu")
    want = projections.mlp_write(lay)
    assert torch.allclose(got, want, atol=1e-6)
    assert not torch.allclose(got, want * 0.3, atol=1e-4)


def test_graph_roundtrip_kq_matcher_and_metadata(tmp_path, monkeypatch):
    """Verify graph.top_in_ids, graph.for_unit, graph.coalesce, KQMatcher.graph aggregation,
    and round_tf32 + BYTE_STREAM_SPLIT Parquet invariants."""
    import importlib.util
    from pathlib import Path
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from neuron_lens.data import catalog, graph

    monkeypatch.setattr(graph, "catalog_dir", lambda m=catalog.MODEL: tmp_path)
    # 1. top_in_ids & for_unit (before and after graph.coalesce)
    t_mlp = graph.make_table(
        src_site="mlp", src_layer=np.array([0, 1]), src_unit=np.array([3, 5]), src_pole=np.array([1, -1]),
        dst_site="mlp", dst_layer=np.array([2, 2]), dst_unit=np.array([4, 4]), dst_pole=np.array([1, 1]),
        channel="read", mechanism="weight", value=np.array([0.8, -0.4]), aux=np.array([0.3, -0.2]),
        rank_in=np.array([0, 1]), rank_out=np.array([2, -1]),
    )
    graph.write_graph(t_mlp, graph.graph_path("weights_mlp", 2))
    assert pq.read_table(graph.graph_path("weights_mlp", 2)).column("rank_out").to_pylist() == [2, None]
    ids = graph.top_in_ids("weights_mlp", 2, n_units=8, p_dst=2, f_src=10, p_src=2, k=4)
    assert ids[4].tolist() == [0 * 20 + 3, 1 * 20 + 10 + 5, -1, -1]
    assert ids[8 + 4].tolist() == [-1, -1, -1, -1]

    t_ov = graph.make_table(
        src_site="mlp", src_layer=np.array([0, 0]), src_unit=np.array([1, 2]), src_pole=np.array([1, 1]),
        dst_site="ov", dst_layer=np.array([1, 1]), dst_unit=np.array([3, 3]), dst_pole=np.array([1, 1]),
        channel=np.array(["v", "g"]), mechanism="weight", value=np.array([0.7, 0.5]),
        rank_in=np.array([0, 0]), rank_out=np.array([0, 1]),
    )
    graph.write_graph(t_ov, graph.graph_path("weights_ov", 1))
    ov_in = graph.for_unit("ov", 1, 3, 1)["in"]
    assert set(ov_in.column("channel").to_pylist()) == {"v", "g"}

    # Coalesce per-stage shards into graph/L<m>.parquet and verify all readers still work identically
    written = graph.coalesce()
    assert {p.name for p in written} == {"L01.parquet", "L02.parquet"}
    assert not graph.graph_path("weights_mlp", 2).exists()
    assert not graph.graph_path("weights_ov", 1).exists()
    ids_c = graph.top_in_ids("weights_mlp", 2, n_units=8, p_dst=2, f_src=10, p_src=2, k=4)
    assert torch.equal(ids, ids_c)
    assert set(graph.for_unit("ov", 1, 3, 1)["in"].column("channel").to_pylist()) == {"v", "g"}

    # 2. round_tf32 precision/exponent/NaN/Inf & catalog.write_table encoding
    vals = torch.tensor([0.0, -0.0, 1.5e-24, -1.234567, float("nan"), float("inf"), float("-inf")])
    r = catalog.round_tf32(vals)
    assert r[0] == 0.0 and r[1] == 0.0
    assert abs(r[2].item() - 1.5e-24) / 1.5e-24 < 1e-3  # full fp32 exponent preserved!
    assert abs(r[3].item() - (-1.234567)) / 1.234567 < 1e-3
    assert torch.isnan(r[4]) and torch.isposinf(r[5]) and torch.isneginf(r[6])
    tp = tmp_path / "enc.parquet"
    tbl = pa.table({
        "u": pa.array([0, 1], pa.int32()),
        "x": pa.array([1.25, 2.5], pa.float32()),
        "v": catalog.fixed(catalog.round_tf32(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))),
        "ctx": pa.array([["a", "b"], []], pa.list_(pa.string())),
    })
    catalog.write_table(tbl, tp)
    meta = pq.read_metadata(tp)
    encs = {meta.row_group(0).column(i).path_in_schema: set(meta.row_group(0).column(i).encodings)
            for i in range(meta.row_group(0).num_columns)}
    assert "BYTE_STREAM_SPLIT" in encs["x"]
    assert "BYTE_STREAM_SPLIT" in encs["v.list.element"]
    assert pq.read_table(tp).column("ctx").to_pylist() == [["a", "b"], []]

    # 3. KQMatcher.graph aggregation for k_match and q_match
    spec = importlib.util.spec_from_file_location("firings_mod", Path("scripts/pipeline/firings.py"))
    fmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fmod)
    monkeypatch.setattr(fmod.kq_neurons, "width", lambda m, s, l=None: 4)
    matcher = fmod.KQMatcher.__new__(fmod.KQMatcher)
    matcher.out = {
        ("q", 0): {
            "partner": torch.tensor([[2, 2, 1, -1]] + [[-1] * 4] * 7, dtype=torch.int32),
            "partner_pole": torch.tensor([[1, 1, -1, 0]] + [[0] * 4] * 7, dtype=torch.int8),
            "partner_share": torch.tensor([[0.6, 0.3, 0.9, float("nan")]] + [[float("nan")] * 4] * 7),
        },
        ("k", 0): {
            "partner": torch.tensor([[0, 0, -1, -1]] + [[-1] * 4] * 7, dtype=torch.int32),
            "partner_pole": torch.tensor([[1, 1, 0, 0]] + [[0] * 4] * 7, dtype=torch.int8),
            "partner_share": torch.tensor([[0.8, 0.4, float("nan"), float("nan")]] + [[float("nan")] * 4] * 7),
        },
    }
    qg = matcher.graph("q", 0)
    assert qg.schema == graph.GRAPH_SCHEMA and qg.num_rows == 2
    q_rows = qg.to_pylist()
    # Both partner (k=2+, sum=0.9/3=0.3, hit=2/3) and (k=1-, sum=0.9/3=0.3, hit=1/3) appear with dst=q0+
    assert all(r["src_site"] == "k" and r["dst_site"] == "q" and r["channel"] == "q_match" and r["mechanism"] == "context_match" for r in q_rows)
    assert {r["src_unit"] for r in q_rows} == {1, 2}
    assert all(r["rank_out"] is None for r in q_rows)
    kg = matcher.graph("k", 0)
    assert kg.schema == graph.GRAPH_SCHEMA and kg.num_rows == 1
    kr = kg.to_pylist()[0]
    assert (kr["src_site"], kr["src_unit"], kr["dst_site"], kr["dst_unit"], kr["channel"], kr["rank_out"], kr["rank_in"]) == ("k", 0, "q", 0, "k_match", 0, None)
    assert abs(kr["value"] - 0.6) < 1e-3 and abs(kr["aux"] - 1.0) < 1e-3

    # 4. Partition-aware graph.coalesce replacement (no zombie rows) + B2 sort order + scalar qk.sided + HF Image metadata
    t_mlp_v2 = graph.make_table(
        src_site="mlp", src_layer=np.array([1]), src_unit=np.array([9]), src_pole=np.array([1]),
        dst_site="mlp", dst_layer=np.array([2]), dst_unit=np.array([4]), dst_pole=np.array([1]),
        channel="read", mechanism="weight", value=np.array([0.9]), aux=np.array([0.5]),
        rank_in=np.array([0]), rank_out=np.array([0]),
    )
    graph.write_graph(t_mlp_v2, graph.graph_path("weights_mlp", 2))
    graph.coalesce()
    got_l2 = pq.read_table(tmp_path / "graph" / "L02.parquet")
    assert got_l2.num_rows == 1 and got_l2.column("src_unit").to_pylist() == [9]
    # Variable-length list column + scalar qk.sided + silent_floor zero-median guard + HF Image metadata
    var_t = pa.table({"m": pa.ListArray.from_arrays(pa.array([0, 3, 6], pa.int32()), pa.array([1, 2, 3, 4, 5, 6], pa.float32()))})
    assert catalog.column(var_t, "m").shape == (2, 3)
    qk_sc = pa.table({"s": pa.array([1.0, 2.0, 3.0, 4.0], pa.float32())})
    assert qk_neurons.sided(qk_sc, "s").shape == (2, 2, 1)
    assert catalog.silent_floor([0.0, 0.0, 0.0, 1.0], 0) > 0.0
    import datasets
    img_t = catalog.with_hf_image_metadata(
        pa.table({"read_png": pa.array([{"bytes": b"x", "path": None}], pa.struct([("bytes", pa.binary()), ("path", pa.string())]))}),
        ("read_png",),
    )
    assert datasets.Features.from_arrow_schema(img_t.schema)["read_png"] == datasets.Image()


def test_index_stage_units_and_token_units(tmp_path, monkeypatch):
    """End-to-end check of scripts/pipeline/index.py: graph.coalesce, units.parquet (with reverse-hubness
    and combined QK slot rows), and tokens/units.parquet inverted token index."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from neuron_lens.data import catalog, graph
    from neuron_lens.models import geometry, plans, registry
    from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons

    spec = importlib.util.spec_from_file_location("index_mod", Path("scripts/pipeline/index.py"))
    imod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(imod)

    fake = "test/tiny-index"
    for mod in (catalog, graph, imod):
        monkeypatch.setattr(mod, "catalog_dir", lambda m=fake: tmp_path)
    geo = [
        geometry.Layer(1, 1, 1, False, "linear_attention", "layers.0.", 0, deltanet=True, key_dim=1, gated=True),
        geometry.Layer(2, 2, 4, False, "full_attention", "layers.1.", 1, deltanet=False, gated=False),
    ]
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(registry, "text_config", lambda m: SimpleNamespace(num_hidden_layers=2, vocab_size=10))
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(plans, "plan", lambda m: None)
    monkeypatch.setattr(geometry, "head_grid", lambda m: [[True, True], [True, True]])
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [])
    monkeypatch.setattr(kq_neurons, "layers", lambda m: [])
    monkeypatch.setattr(qk_neurons, "layers", lambda m: [0])
    monkeypatch.setattr(catalog, "silent_floor", lambda act_top, l, m, s="mlp": 0.1)
    monkeypatch.setattr(catalog, "vocab", lambda m: [f"tok{i}" for i in range(10)])
    monkeypatch.setattr(catalog, "kept", lambda m: torch.tensor([1, 2, 3], dtype=torch.long))
    monkeypatch.setattr(imod, "silent_floor", lambda act_top, l, m, s="mlp": 0.1)

    # Write minimal MLP L0 acts + reads + drivers + graph
    mlp_keys = catalog.neuron_keys(0, 2, fake, site="mlp")
    catalog.write_table(pa.table(mlp_keys | {
        "act_top": pa.array([1.0, 0.05, 0.5, 0.0], pa.float32()),
        "act_max": pa.array([2.0, 0.1, 1.0, float("nan")], pa.float32()),
        "rate": pa.array([0.2, 0.01, 0.1, 0.0], pa.float32()),
        "cur_mode": pa.array([0.5, 0.1, 0.2, 0.0], pa.float32()),
        "next_mode": pa.array([0.3, 0.1, 0.1, 0.0], pa.float32()),
        "peak_tokens": pa.array(["tok1", "", "tok2", ""], pa.string()),
        "peak_ngrams": pa.array(["", "", "", ""], pa.string()),
        "ngram_lift": pa.array([float("nan")] * 4, pa.float32()),
    }), tmp_path / "mlp_neurons" / "acts" / "L00.parquet")
    catalog.write_table(pa.table(mlp_keys | {
        "w_norm": pa.array([1.0, 1.0, 1.0, 1.0], pa.float32()),
        "read_S_str": pa.array(["tok1", "tok2", "tok3", ""], pa.string()),
        "read_R_str": pa.array(["tok2", "", "", ""], pa.string()),
        "write_R_str": pa.array(["tok3", "", "", ""], pa.string()),
        "write_S_str": pa.array(["", "", "", ""], pa.string()),
        "write_R_ids": catalog.fixed(torch.tensor([[3, -1], [2, -1], [1, -1], [-1, -1]], dtype=torch.int32)),
        "write_R_val": catalog.fixed(torch.tensor([[0.9, float("nan")], [0.4, float("nan")], [0.2, float("nan")], [float("nan"), float("nan")]])),
        "write_R_z_ids": catalog.fixed(torch.tensor([[3, -1], [-1, -1], [-1, -1], [-1, -1]], dtype=torch.int32)),
        "write_R_z_val": catalog.fixed(torch.tensor([[5.0, float("nan")], [float("nan")] * 2, [float("nan")] * 2, [float("nan")] * 2])),
        "read_S_ids": catalog.fixed(torch.tensor([[1, -1], [2, -1], [-1, -1], [-1, -1]], dtype=torch.int32)),
        "read_S_val": catalog.fixed(torch.tensor([[0.7, float("nan")], [0.3, float("nan")], [float("nan")] * 2, [float("nan")] * 2])),
    }), tmp_path / "mlp_neurons" / "reads" / "L00.parquet")

    # Write minimal long-format QK L0 acts + reads (4*1 = 4 rows -> 2 slot poles in units.parquet)
    qk_keys = catalog.qk_sided_keys(0, 1, fake)
    catalog.write_table(pa.table(qk_keys | {
        "act_top": pa.array([0.8, 0.0, 0.6, 0.0], pa.float32()),
        "act_max": pa.array([1.2, float("nan"), 0.9, float("nan")], pa.float32()),
        "rate": pa.array([0.1, 0.0, 0.2, 0.0], pa.float32()),
        "cur_mode": pa.array([0.4, 0.0, 0.3, 0.0], pa.float32()),
        "next_mode": pa.array([0.2, 0.0, 0.5, 0.0], pa.float32()),
        "peak_tokens": pa.array(["tok1", "", "tok2", ""], pa.string()),
        "peak_ngrams": pa.array(["", "", "", ""], pa.string()),
        "ngram_lift": pa.array([float("nan")] * 4, pa.float32()),
    }), tmp_path / "qk_neurons" / "acts" / "L00.parquet")

    # Write minimal graph edges out of mlp 0:0+ (2 weight edges, 1 context_driven edge)
    g = graph.make_table(
        src_site="mlp", src_layer=np.array([0, 0, 0]), src_unit=np.array([0, 0, 0]), src_pole=np.array([1, 1, 1]),
        dst_site="mlp", dst_layer=np.array([1, 1, 1]), dst_unit=np.array([0, 1, 0]), dst_pole=np.array([1, 1, 1]),
        channel="read", mechanism=np.array(["weight", "weight", "context_driven"]),
        value=np.array([0.5, 0.4, 0.3]), rank_in=np.array([0, 1, 0]), rank_out=np.array([0, 1, -1]),
    )
    graph.write_graph(g, graph.graph_path("weights_mlp", 1, fake))
    graph.coalesce(fake)

    imod.build_units_index(fake)
    ut = pq.read_table(tmp_path / "units.parquet")
    assert ut.num_rows == 6  # 4 MLP poles + 2 QK slot poles
    # Verify viewer-first column order, split src_mode, and folded lineage columns
    assert ut.column_names[:10] == ["unit_id", "site", "layer", "unit", "pole", "depth_band", "plan_in_str", "plan_out_str", "label_in", "label_out"]
    assert "src_mode" in ut.column_names and "parent_unit" in ut.column_names and "child_status" in ut.column_names
    by_key = {(r["site"], r["layer"], r["unit"], r["pole"]): r for r in ut.to_pylist()}
    assert by_key[("mlp", 0, 0, 1)]["hub_weight_out"] == 2
    assert by_key[("mlp", 0, 0, 1)]["hub_ctx_out"] == 1
    assert by_key[("mlp", 0, 0, 1)]["silent"] is False
    assert by_key[("mlp", 0, 1, 1)]["silent"] is True
    assert by_key[("qk", 0, 0, 1)]["silent"] is False and abs(by_key[("qk", 0, 0, 1)]["act_max"] - 1.2) < 1e-6
    assert by_key[("qk", 0, 0, -1)]["silent"] is True

    imod.build_token_units_index(fake)
    tu = pq.read_table(tmp_path / "tokens" / "units.parquet")
    assert tu.column_names == ["token", "token_str", "role", "site", "rank", "layer", "unit", "pole", "value"]
    from neuron_lens.data import metadata
    assert ut.schema.equals(metadata.UNITS_SCHEMA, check_metadata=False)
    assert tu.schema.equals(metadata.TOKENS_UNITS_SCHEMA, check_metadata=False)
    assert tuple(imod.TOKEN_ROLES) == tuple(metadata.TOKENS_UNITS_ROLES)
    assert tu.num_rows == 6
    by_tr = {(r["token"], r["role"], r["site"], r["rank"]): r for r in tu.to_pylist()}
    assert by_tr[(3, "write_R", "mlp", 0)]["token_str"] == "tok3"
    assert (by_tr[(3, "write_R", "mlp", 0)]["unit"], by_tr[(3, "write_R", "mlp", 0)]["pole"]) == (0, 1)
    assert abs(by_tr[(3, "write_R_z", "mlp", 0)]["value"] - 5.0) < 1e-2
    assert by_tr[(1, "read_S", "mlp", 0)]["unit"] == 0 and by_tr[(2, "read_S", "mlp", 0)]["unit"] == 1
    assert by_tr[(1, "write_R", "mlp", 0)]["pole"] == -1


def test_modular_models_layout():
    """Verify the modular ``neuron_lens.models`` split and removal of legacy ``arch`` / top-level custom modules."""
    import importlib

    from neuron_lens.models import geometry, plans, projections, registry
    from neuron_lens.models.custom import daughter, olmicro
    from neuron_lens.models.custom.daughter import modeling as daughter_modeling, reads as daughter_reads

    assert callable(registry.stem) and callable(registry.load_model) and callable(registry.text_config)
    assert callable(geometry.layout) and callable(geometry.head_id) and hasattr(geometry, "Layer")
    assert callable(projections.ov) and callable(projections.qk) and callable(projections.mlp_write)
    assert callable(plans.plan) and callable(plans.bands) and isinstance(plans.PLANS, dict)
    assert hasattr(olmicro, "OlmicroConfig") and hasattr(olmicro, "OlmicroModel")
    assert hasattr(daughter, "DaughterConfig") and hasattr(daughter_modeling, "DaughterForCausalLM")
    assert hasattr(daughter_reads, "CopyAccumulator") and callable(daughter_reads.copy_r_lens_doc)

    for removed in ("arch", "olmicro", "daughter", "daughter_reads"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("neuron_lens.models." + removed)


def test_canonical_lenses_and_metric_api(monkeypatch):
    """Verify canonical 3-rule readout API on ``estimator.lenses`` and ``estimator.metric``."""
    from rslens.hessian import HessianAccumulator, condition_trace_floor

    from neuron_lens.estimator import lenses, metric

    # 1. metric exports zero-tuning primitives and has NO legacy FLOOR constant
    assert not hasattr(metric, "FLOOR")
    for name in ("embed_gram", "readout_gram", "polar", "read_metric", "polar_matrix", "read_metric_matrix"):
        assert callable(getattr(metric, name)), name

    # 2. hess_fit_stem mapping & error guard
    assert lenses.hess_fit_stem("r-qwen3-8b-L35-dclm") == "hess-r-qwen3-8b-L35-dclm"
    assert lenses.hess_fit_stem("s-qwen3-8b-L36-dclm") == "hess-s-qwen3-8b-L36-dclm"
    assert lenses.hess_fit_stem("hess-r-foo") == "hess-r-foo"
    with pytest.raises(ValueError):
        lenses.hess_fit_stem("cov-qwen3-8b-L36-dclm")

    # 3. hess_means_from_acc zero-padding outside span (including R_out penultimate padding and source > 0)
    d = 6
    acc = HessianAccumulator({"out": 2}, d)
    g = torch.Generator().manual_seed(41)
    for layer in range(2):
        A = torch.randn((d, d), generator=g)
        B = torch.randn((d, d), generator=g)
        acc.sums[("out", "out", 0)][layer] = A @ A.T
        acc.sums[("out", "in", 0)][layer] = B @ B.T
    acc.weights[0] = 4.0
    meta = {"lens": "hess_r", "model_layers": 4, "source": 1}
    so, si = lenses.hess_means_from_acc(acc, meta, "out")
    assert so.shape == (3, d, d) and si.shape == (3, d, d)  # want = model_layers - 1 for non-BAR R_out
    assert torch.equal(so[0], torch.zeros(d, d)) and torch.equal(si[0], torch.zeros(d, d))  # source=1 zeroed
    assert torch.allclose(so[1], acc.mean("out", "out")[1]) and torch.allclose(si[1], acc.mean("out", "in")[1])
    assert torch.equal(so[2], torch.zeros(d, d)) and torch.equal(si[2], torch.zeros(d, d))  # padded tail zeroed

    # 4. conditioned_lens applies two-sided trace_floor (sides="both", power=0.5) to raw_lens + hess_pair
    from types import SimpleNamespace
    raw = torch.randn((2, d, d), generator=g)
    A = torch.randn((2, d, d), generator=g)
    B = torch.randn((2, d, d), generator=g)
    so_in = A @ A.mT * 0.1
    si_in = B @ B.mT * 0.1
    monkeypatch.setattr(lenses.registry, "text_config", lambda m: SimpleNamespace(num_hidden_layers=3, hidden_size=d))
    monkeypatch.setattr(lenses.registry, "is_bar", lambda m: False)
    monkeypatch.setattr(lenses.registry, "is_daughter", lambda m: False)
    monkeypatch.setattr(lenses, "raw_lens", lambda m, k, fit=None, **kw: raw[kw["layers"]] if kw.get("layers") is not None else raw)
    monkeypatch.setattr(lenses, "hess_pair", lambda m, k, fit=None, **kw: (
        (so_in[kw["layers"]], si_in[kw["layers"]]) if kw.get("layers") is not None else (so_in, si_in)))
    got = lenses.conditioned_lens("fake/model", "R_out")
    want = condition_trace_floor(raw, so_in, si_in, sides="both", power=0.5)
    assert torch.allclose(got, want, atol=1e-6)


def test_lenses_layer_slicing_and_hess_side(tmp_path, monkeypatch):
    """Verify ``layers=`` slicing (int/list/None), ``hess_side=`` filtering, and ``load_hess('home', sides=...)``."""
    from types import SimpleNamespace
    from rslens.hessian import HessianAccumulator, condition_trace_floor

    from neuron_lens.estimator import lenses

    model_id = "test/tiny-lens"
    n_layers, d = 4, 6
    g = torch.Generator().manual_seed(53)

    acc = Accumulator({"out": n_layers - 1, "mid": n_layers}, d)
    hacc = HessianAccumulator({"out": n_layers - 1, "mid": n_layers}, d)
    for tgt, cnt in (("out", n_layers - 1), ("mid", n_layers)):
        for h in (0, 1):
            acc.sums[(tgt, h)] = torch.randn((cnt, d, d), generator=g)
            A = torch.randn((cnt, d, d), generator=g)
            B = torch.randn((cnt, d, d), generator=g)
            hacc.sums[(tgt, "out", h)] = A @ A.mT * 0.2
            hacc.sums[(tgt, "in", h)] = B @ B.mT * 0.2
    acc.weights = [2.0, 3.0]
    acc.n_docs = [2, 3]
    hacc.weights = [2.0, 3.0]
    hacc.n_docs = [2, 3]

    r_stem = "r-tiny-L3-dclm"
    hr_stem = "hess-r-tiny-L3-dclm"
    meta_r = {"lens": "R", "model": model_id, "layers": n_layers - 1, "model_layers": n_layers, "seq_len": 16}
    meta_hr = {"lens": "hess_r", "model": model_id, "layers": n_layers - 1, "model_layers": n_layers, "seq_len": 16}
    torch.save({"meta": meta_r, "state": acc.state()}, tmp_path / f"{r_stem}.pt")
    torch.save({"meta": meta_hr, "state": hacc.state()}, tmp_path / f"{hr_stem}.pt")

    # Synthetic Hub hess.pt payload for load_hess("home", sides=...)
    hub_hess = {
        "out": {
            "out": {l: hacc.mean("out", "out")[l] for l in range(n_layers - 1)},
            "in": {l: hacc.mean("out", "in")[l] for l in range(n_layers - 1)},
        },
        "mid": {
            "out": {l: hacc.mean("mid", "out")[l] for l in range(n_layers)},
            "in": {l: hacc.mean("mid", "in")[l] for l in range(n_layers)},
        },
    }
    hub_hess_path = tmp_path / "hub_hess.pt"
    torch.save(hub_hess, hub_hess_path)

    lenses.clear_cache()
    try:
        monkeypatch.setattr(lenses, "FITS", tmp_path)
        monkeypatch.setattr(lenses.registry, "text_config", lambda m: SimpleNamespace(num_hidden_layers=n_layers, hidden_size=d))
        monkeypatch.setattr(lenses.registry, "is_bar", lambda m: False)
        monkeypatch.setattr(lenses.registry, "is_daughter", lambda m: False)
        monkeypatch.setattr(lenses.registry, "homes", lambda m: ("org/rs-lenses-test", "org/neuron-lens-test"))
        monkeypatch.setattr(lenses.registry, "stem", lambda m: "tiny")
        monkeypatch.setattr(lenses, "hf_hub_download", lambda repo, fname: str(hub_hess_path))

        # 1. raw_lens with layers=None, int, negative int, list, empty list
        raw_all = lenses.raw_lens(model_id, "R_out", r_stem)
        assert raw_all.shape == (n_layers - 1, d, d)
        assert torch.allclose(lenses.raw_lens(model_id, "R_out", r_stem, layers=1), raw_all[1])
        assert torch.allclose(lenses.raw_lens(model_id, "R_out", r_stem, layers=-1), raw_all[-1])
        assert torch.allclose(lenses.raw_lens(model_id, "R_out", r_stem, layers=[2, 0]), raw_all[[2, 0]])
        assert lenses.raw_lens(model_id, "R_out", r_stem, layers=[]).shape == (0, d, d)

        # 2. hess_pair with hess_side="both" / "out" / "in" and layers=
        so_all, si_all = lenses.hess_pair(model_id, "R_mid", r_stem, hess_side="both")
        assert so_all.shape == (n_layers, d, d) and si_all.shape == (n_layers, d, d)
        so_sub, si_none = lenses.hess_pair(model_id, "R_mid", r_stem, layers=[1, 3], hess_side="out")
        assert si_none is None and torch.allclose(so_sub, so_all[[1, 3]])
        so_none, si_one = lenses.hess_pair(model_id, "R_mid", r_stem, layers=2, hess_side="in")
        assert so_none is None and si_one.shape == (d, d) and torch.allclose(si_one, si_all[2])
        with pytest.raises(ValueError):
            lenses.hess_pair(model_id, "R_mid", r_stem, hess_side="bad")

        # 3. conditioned_lens with layers=None, int, list
        cond_all = lenses.conditioned_lens(model_id, "R_out", r_stem, device="cpu")
        so_o, si_o = lenses.hess_pair(model_id, "R_out", r_stem)
        assert torch.allclose(cond_all, condition_trace_floor(raw_all, so_o, si_o, sides="both", power=0.5, device="cpu"), atol=1e-6)
        cond_one = lenses.conditioned_lens(model_id, "R_out", r_stem, device="cpu", layers=1)
        assert cond_one.shape == (d, d) and torch.allclose(cond_one, cond_all[1], atol=1e-6)
        cond_sub = lenses.conditioned_lens(model_id, "R_out", r_stem, device="cpu", layers=[2, 0])
        assert cond_sub.shape == (2, d, d) and torch.allclose(cond_sub, cond_all[[2, 0]], atol=1e-6)

        # 4. load_hess("home", sides=...) filters returned sides
        h_both = lenses.load_hess("home", model_id, side="R", sides="both")
        assert set(h_both.keys()) == {"out", "in"} and len(h_both["out"]) == n_layers - 1
        h_out = lenses.load_hess("home", model_id, side="R", sides="out")
        assert set(h_out.keys()) == {"out"} and len(h_out["out"]) == n_layers - 1
        h_in = lenses.load_hess("home@mid", model_id, side="R", sides="in")
        assert set(h_in.keys()) == {"in"} and len(h_in["in"]) == n_layers
    finally:
        lenses.clear_cache()


def test_lens_ends_monkeypatch_signatures(monkeypatch):
    """Verify ``lens_ends.run()``'s monkey-patched ``lenses.*`` honor ``layers=``, ``hess_side=``, and ``device=``
    on both ``composite`` and non-composite fits, and restore originals on exit."""
    import importlib.util
    import runpy
    from pathlib import Path

    from neuron_lens.estimator import lenses

    spec = importlib.util.spec_from_file_location("lens_ends_mod", Path("scripts/checks/lens_ends.py"))
    le = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(le)

    n_layers, d = 4, 6
    model_id = "test/tiny-le"
    g = torch.Generator().manual_seed(61)

    def _psd(cnt):
        A = torch.randn((cnt, d, d), generator=g)
        return A @ A.mT * 0.1

    raw_store = {
        ("R_out", "whole"): torch.randn((n_layers, d, d), generator=g),
        ("R_mid", "whole"): torch.randn((n_layers, d, d), generator=g),
        ("R_out", "pen"): torch.randn((n_layers - 1, d, d), generator=g),
        ("R_mid", "pen"): torch.randn((n_layers, d, d), generator=g),
        ("S_out", "sfit"): torch.randn((n_layers, d, d), generator=g),
    }
    hess_store = {k: (_psd(v.shape[0]), _psd(v.shape[0])) for k, v in raw_store.items()}

    def stub_raw(m, kind, fit=None, *, layers=None):
        return le._slice_layers(raw_store[(kind, fit)], layers)

    def stub_hp(m, kind, fit=None, *, layers=None, hess_side="both"):
        so, si = hess_store[(kind, fit)]
        return (
            le._slice_layers(so, layers) if hess_side in ("out", "both") else None,
            le._slice_layers(si, layers) if hess_side in ("in", "both") else None,
        )

    def stub_cond(m, kind, fit=None, *, device=None, layers=None):
        return stub_raw(m, kind, fit, layers=layers) * 0.5

    def stub_lens(m, kind, fit=None, *, conditioned=False, device=None, layers=None):
        return stub_cond(m, kind, fit, device=device, layers=layers) if conditioned else stub_raw(m, kind, fit, layers=layers)

    def stub_lh(spec_s, m, *, side="R", sides="both"):
        return {sd: {0: torch.zeros(d, d)} for sd in (("out", "in") if sides == "both" else (sides,))}

    def stub_ll(spec_s, m, **kw):
        return {0: torch.eye(d)}

    monkeypatch.setattr(le, "MODEL", model_id)
    monkeypatch.setattr(le, "N", n_layers)
    monkeypatch.setattr(lenses, "raw_lens", stub_raw)
    monkeypatch.setattr(lenses, "hess_pair", stub_hp)
    monkeypatch.setattr(lenses, "conditioned_lens", stub_cond)
    monkeypatch.setattr(lenses, "lens", stub_lens)
    monkeypatch.setattr(lenses, "load_hess", stub_lh)
    monkeypatch.setattr(lenses, "load_lens", stub_ll)

    ran = []

    def fake_run_path(path, run_name=None):
        ran.append(path)
        # Composite raw_lens
        r_all = lenses.raw_lens(model_id, "R_out", "composite")
        assert r_all.shape == (n_layers - 1, d, d)
        assert torch.allclose(lenses.raw_lens(model_id, "R_out", "composite", layers=1), r_all[1])
        assert torch.allclose(lenses.raw_lens(model_id, "R_out", "composite", layers=[0, 2]), r_all[[0, 2]])
        assert lenses.raw_lens(model_id, "R_mid", "composite", layers=[1, 3]).shape == (2, d, d)
        # Non-composite raw_lens forwards layers=
        assert lenses.raw_lens(model_id, "S_out", "sfit", layers=[0, 2]).shape == (2, d, d)
        assert lenses.raw_lens(model_id, "S_out", "sfit", layers=1).shape == (d, d)

        # Composite hess_pair with hess_side= and layers=
        so_all, si_all = lenses.hess_pair(model_id, "R_out", "composite", hess_side="both")
        assert so_all.shape == (n_layers - 1, d, d) and si_all.shape == (n_layers - 1, d, d)
        so_1, si_none = lenses.hess_pair(model_id, "R_out", "composite", layers=1, hess_side="out")
        assert si_none is None and so_1.shape == (d, d) and torch.allclose(so_1, so_all[1])
        so_none, si_sub = lenses.hess_pair(model_id, "R_mid", "composite", layers=[0, 3], hess_side="in")
        assert so_none is None and si_sub.shape == (2, d, d)
        # Non-composite hess_pair forwards hess_side= and layers=
        s_so, s_si = lenses.hess_pair(model_id, "S_out", "sfit", layers=[1], hess_side="out")
        assert s_si is None and s_so.shape == (1, d, d)

        # Composite conditioned_lens with device= and layers=
        c_all = lenses.conditioned_lens(model_id, "R_out", "composite", device="cpu")
        assert c_all.shape == (n_layers - 1, d, d)
        c_1 = lenses.conditioned_lens(model_id, "R_out", "composite", device="cpu", layers=1)
        assert c_1.shape == (d, d) and torch.allclose(c_1, c_all[1], atol=1e-6)
        c_sub = lenses.conditioned_lens(model_id, "R_mid", "composite", device="cpu", layers=[0, 2])
        assert c_sub.shape == (2, d, d)
        # Non-composite conditioned_lens forwards device= and layers=
        assert lenses.conditioned_lens(model_id, "S_out", "sfit", device="cpu", layers=[0, 1]).shape == (2, d, d)

        # Composite and non-composite lens()
        assert torch.allclose(
            lenses.lens(model_id, "R_out", "composite", conditioned=False, layers=[0, 2]),
            r_all[[0, 2]],
        )
        assert torch.allclose(
            lenses.lens(model_id, "R_out", "composite", conditioned=True, device="cpu", layers=2),
            c_all[2],
            atol=1e-6,
        )
        assert lenses.lens(model_id, "S_out", "sfit", conditioned=True, device="cpu", layers=[1, 2]).shape == (2, d, d)

        # load_hess / load_lens on composite
        lh_out = lenses.load_hess("composite", model_id, side="R", sides="out")
        assert set(lh_out.keys()) == {"out"} and len(lh_out["out"]) == n_layers - 1
        lh_in = lenses.load_hess("composite@mid", model_id, side="R", sides="in")
        assert set(lh_in.keys()) == {"in"} and len(lh_in["in"]) == n_layers
        ll = lenses.load_lens("composite", model_id, condition=True, condition_sides="both", condition_device="cpu")
        assert len(ll) == n_layers - 1 and torch.allclose(ll[1], c_all[1], atol=1e-6)

    monkeypatch.setattr(runpy, "run_path", fake_run_path)
    le.run("whole", "pen", ["dummy_target.py"])
    assert ran == ["dummy_target.py"]
    assert lenses.raw_lens is stub_raw and lenses.hess_pair is stub_hp


def test_causal_lens_layer_offload_multimodal_and_causal_lm():
    """Verify ``causal_lens._LayerOffload`` keeps multimodal towers on CPU, moves text stack non-layer modules
    and kept layers to ``device``, preserves forward parity across ``restore()``, and restores all tensors on ``remove()``."""
    import importlib.util
    from pathlib import Path
    import torch.nn as nn
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Qwen3Config, Qwen3ForCausalLM
    from relp.adapters import decoder_stack

    spec = importlib.util.spec_from_file_location("causal_lens_mod", Path("scripts/checks/causal_lens.py"))
    cl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cl)

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    # 1. Mock multimodal wrapper with dummy vision_tower & audio_tower + standard Qwen3 causal LM
    torch.manual_seed(73)
    q_cfg = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16,
    )
    q_lm = Qwen3ForCausalLM(q_cfg).eval().requires_grad_(False)

    class MockMultimodalLM(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.model = inner.model
            self.lm_head = inner.lm_head
            self.vision_tower = nn.Linear(16, 16)
            self.audio_tower = nn.Linear(12, 12)

        def get_output_embeddings(self):
            return self.lm_head

    # 2. Real tiny Gemma4 multimodal model (vision_tower + embed_vision + language_model)
    g_cfg = Gemma4Config(
        text_config=dict(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2, head_dim=16, global_head_dim=16,
            num_global_key_value_heads=2, layer_types=["sliding_attention", "full_attention"],
            sliding_window=4,
        ),
        vision_config=dict(
            hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=2, head_dim=8, patch_size=4, pooling_kernel_size=2,
        ),
    )
    g_lm = Gemma4ForConditionalGeneration(g_cfg).eval().requires_grad_(False)

    ids = torch.randint(0, 64, (2, 6))
    for name, lm, towers in (
        ("standard_causal_lm", q_lm, ()),
        ("mock_multimodal", MockMultimodalLM(Qwen3ForCausalLM(q_cfg).eval().requires_grad_(False)),
         ("vision_tower", "audio_tower")),
        ("gemma4_multimodal", g_lm, ("model.vision_tower", "model.embed_vision")),
    ):
        stack = decoder_stack(lm)
        lm_head = lm.get_output_embeddings()
        with torch.inference_mode():
            ref = lm_head(stack(input_ids=ids, use_cache=False).last_hidden_state)

        tower_mods = []
        for path in towers:
            m = lm
            for part in path.split("."):
                m = getattr(m, part)
            tower_mods.append(m)
        tower_ids = {id(t) for m in tower_mods for t in (*m.parameters(), *m.buffers())}

        mgr = cl._LayerOffload(lm, stack, dev, keep=1)
        try:
            moved_ids = {id(t) for t, _ in mgr._moved}
            assert not (moved_ids & tower_ids), (name, "multimodal tower should not be moved")
            for m in tower_mods:
                for t in (*m.parameters(), *m.buffers()):
                    assert t.device.type == "cpu", (name, "multimodal tower left CPU")
            assert next(stack.embed_tokens.parameters()).device.type == dev
            assert next(lm_head.parameters()).device.type == dev
            assert next(stack.layers[0].parameters()).device.type == dev
            assert next(stack.layers[1].parameters()).device.type == "cpu"

            # Two consecutive forward passes with restore() in between must match CPU reference
            for _ in range(2):
                with torch.inference_mode():
                    out = lm_head(stack(input_ids=ids.to(dev), use_cache=False).last_hidden_state).cpu()
                mgr.restore()
                assert torch.allclose(out, ref, atol=1e-4), name
                assert next(stack.layers[1].parameters()).device.type == "cpu"
        finally:
            mgr.remove()
        assert not mgr.hooks and not mgr._moved
        for t in (*lm.parameters(), *lm.buffers()):
            assert t.device.type == "cpu", (name, "tensor not restored to CPU on remove()")


def test_head_sources_raw_pole_sign(monkeypatch):
    """Verify ``HeadSources.finish_batch`` assigns dense MLP and OV pole signs from raw activations before
    multiplying by negative ``sc_a`` / ``sc_m`` gains."""
    from types import SimpleNamespace
    from neuron_lens.sources import heads as heads_mod
    from neuron_lens.units import ov as ov_neurons

    d, f, H, W = 4, 4, 1, 4
    L = 2

    class _FakeFlow:
        bar = False
        sparse = False
        scalars = torch.tensor([-1.5, 1.0])  # sc[1] / sc[0] = -1.5 < 0
        bias_in = torch.zeros(L, d)
        head_end = [W, 2 * W]
        all_heads = torch.cat([torch.eye(d, W), torch.eye(d, W)], dim=1)
        head_of = torch.tensor([0] * W + [1] * W, dtype=torch.long)
        ov_mu_post1 = {}
        _w = torch.eye(d, f)

        def layer_write(self, l, device):
            return self._w.to(device)

        def layer_reads(self, R, l, write=None):
            return R @ (self._w if write is None else write)

    monkeypatch.setattr(ov_neurons, "has_ov", lambda m, l: l == 0)

    src = heads_mod.HeadSources.__new__(heads_mod.HeadSources)
    src.flow = _FakeFlow()
    src.dev = torch.device("cpu")
    src.L, src.f, src.H, src.P, src.ov_width = L, f, H, 2, W
    src.thresh_pos = torch.full((L * f,), 1e6)
    src.inv_rate_pos = torch.ones(L * f)
    src.thresh_neg = torch.full((L * f,), 1e6)
    src.inv_rate_neg = torch.ones(L * f)
    src.accumulators(H)

    # Raw activations at layer 0, doc 0, pos 0:
    # unit 0 has POSITIVE raw activation (+2 MLP, +3 OV); unit 1 has NEGATIVE raw activation (-1 MLP, -2 OV).
    # With sc_m = sc_a = -1.5, signed contributions are (-3, +1.5) for MLP and (-4.5, +3.0) for OV,
    # while poles MUST remain (+ pole 0, - pole f+1) and (+ pole 0, - pole W+1)!
    cap = {
        "emb": torch.zeros(1, 2, d),
        ("a", 0): torch.tensor([[[2.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]),
        ("z", 0): torch.tensor([[[3.0, -2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]),
    }
    state = src.new_batch_state()
    state["fw_M"].append(1)
    state["fw_b"].append(0)
    state["fw_t"].append(0)
    state["fw_r"].append(1)
    state["it_R"].append(torch.tensor([[1.0, 1.0, 0.0, 0.0]]))
    state["it_pos"].append(torch.tensor([0]))
    state["it_doc"].append(torch.tensor([0]))
    state["it_M"].append(1)
    state["it_r"].append(1)
    state["it_c"].append(0)  # "v" channel
    state["it_own"].append(torch.tensor(0.0))
    state["it_len"].append(1)

    src.finish_batch(cap, state, T=2)

    _, ni, nv = src.sparse["v"][1][0]
    mlp_map = {int(i): float(v) for i, v in zip(ni[0], nv[0]) if v != 0}
    assert mlp_map == {0: pytest.approx(-3.0), f + 1: pytest.approx(1.5)}, f"got {mlp_map}"

    _, ai, av = src.ov["v"][1][0]
    ov_map = {int(i): float(v) for i, v in zip(ai[0], av[0]) if v != 0}
    assert ov_map == {0: pytest.approx(-4.5), W + 1: pytest.approx(3.0)}, f"got {ov_map}"


def test_no_invalid_dev_util_clear_cache():
    """Verify no file under ``neuron_lens/`` or ``scripts/`` calls ``clear_cache`` on the device helper."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    bad: list[str] = []
    for folder in ("neuron_lens", "scripts"):
        for path in sorted((root / folder).rglob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            aliases = {"dev_util", "_dev"}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "neuron_lens":
                    for alias in node.names:
                        if alias.name == "device":
                            aliases.add(alias.asname or alias.name)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "neuron_lens.device" and alias.asname:
                            aliases.add(alias.asname)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and node.attr == "clear_cache"
                    and isinstance(node.value, ast.Name)
                    and node.value.id in aliases
                ):
                    bad.append(f"{path.relative_to(root)}:{node.lineno} ({node.value.id}.clear_cache)")
    assert not bad, f"Use empty_cache instead of clear_cache on device helper: {bad}"


def test_lens_ends_fit_composite_spec(monkeypatch):
    """Verify ``lens_ends.run()`` handles ``composite``, ``fit:composite``, and ``record`` under
    ``NEURON_LENS_FITS=composite,home`` for both ``load_lens`` and ``load_hess``."""
    import importlib.util
    import runpy
    from pathlib import Path

    from neuron_lens.estimator import lenses

    spec = importlib.util.spec_from_file_location("lens_ends_fit_mod", Path("scripts/checks/lens_ends.py"))
    le = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(le)

    n_layers, d = 4, 6
    model_id = "test/tiny-le-fit"
    g = torch.Generator().manual_seed(83)

    def _psd(cnt):
        A = torch.randn((cnt, d, d), generator=g)
        return A @ A.mT * 0.1

    raw_store = {
        ("R_out", "whole"): torch.randn((n_layers, d, d), generator=g),
        ("R_mid", "whole"): torch.randn((n_layers, d, d), generator=g),
        ("R_out", "pen"): torch.randn((n_layers - 1, d, d), generator=g),
        ("R_mid", "pen"): torch.randn((n_layers, d, d), generator=g),
    }
    hess_store = {k: (_psd(v.shape[0]), _psd(v.shape[0])) for k, v in raw_store.items()}

    monkeypatch.setenv("NEURON_LENS_FITS", "composite,home")
    monkeypatch.setattr(le, "MODEL", model_id)
    monkeypatch.setattr(le, "N", n_layers)
    monkeypatch.setattr(lenses, "raw_lens", lambda m, kind, fit=None, *, layers=None: le._slice_layers(raw_store[(kind, fit)], layers))
    monkeypatch.setattr(
        lenses,
        "hess_pair",
        lambda m, kind, fit=None, *, layers=None, hess_side="both": (
            le._slice_layers(hess_store[(kind, fit)][0], layers) if hess_side in ("out", "both") else None,
            le._slice_layers(hess_store[(kind, fit)][1], layers) if hess_side in ("in", "both") else None,
        ),
    )

    def fake_run_path(path, run_name=None):
        ref_out = lenses.load_lens("composite", model_id, condition=True, condition_device="cpu")
        ref_mid = lenses.load_lens("composite@mid", model_id, condition=True, condition_device="cpu")
        ref_raw = lenses.load_lens("composite", model_id, condition=False)
        assert len(ref_out) == n_layers - 1 and len(ref_mid) == n_layers

        for sp, ref, cond in (
            ("fit:composite", ref_out, True),
            ("record", ref_out, True),
            ("fit:composite@mid", ref_mid, True),
            ("record@mid", ref_mid, True),
            ("fit:composite", ref_raw, False),
            ("record", ref_raw, False),
        ):
            got = lenses.load_lens(sp, model_id, condition=cond, condition_device="cpu")
            assert set(got.keys()) == set(ref.keys()), sp
            for l in ref:
                assert torch.allclose(got[l], ref[l], atol=1e-6), (sp, l)

        h_out = lenses.load_hess("composite", model_id, side="R", sides="both")
        h_mid = lenses.load_hess("composite@mid", model_id, side="R", sides="in")
        for sp, ref, sides in (
            ("fit:composite", h_out, "both"),
            ("record", h_out, "both"),
            ("fit:composite@mid", h_mid, "in"),
            ("record@mid", h_mid, "in"),
        ):
            got = lenses.load_hess(sp, model_id, side="R", sides=sides)
            assert set(got.keys()) == set(ref.keys()), sp
            for sd in ref:
                assert set(got[sd].keys()) == set(ref[sd].keys()), (sp, sd)
                for l in ref[sd]:
                    assert torch.allclose(got[sd][l], ref[sd][l], atol=1e-6), (sp, sd, l)

    monkeypatch.setattr(runpy, "run_path", fake_run_path)
    le.run("whole", "pen", ["dummy_target.py"])


def test_edges_in_context_batch_cap(monkeypatch):
    """Verify ``edges_in_context._batch_size`` caps CUDA batches on sparse, wide, or <=28 GiB GPUs."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("edges_in_context_mod", Path("scripts/checks/edges_in_context.py"))
    eic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eic)

    assert eic._batch_size("cpu", False, 12288) == eic.BATCH
    assert eic._batch_size("mps", False, 12288) == eic.BATCH
    assert eic._batch_size("cuda", False, 12288, vram_gb=80.0) == 64
    assert eic._batch_size("cuda", False, 12288, vram_gb=48.0) == 32
    assert eic._batch_size("cuda", False, 18000, vram_gb=80.0) == 32
    assert eic._batch_size("cuda", True, 4096, vram_gb=80.0) == 16
    assert eic._batch_size("cuda", False, 20000, vram_gb=80.0) == 16
    assert eic._batch_size("cuda", False, 25600, vram_gb=80.0) == 16
    assert eic._batch_size("cuda", False, 12288, vram_gb=24.0) == 16
    assert eic._batch_size("cuda", False, 12288, vram_gb=28.0) == 16

    monkeypatch.setattr(eic.dev_util, "total_memory", lambda dev: 24 * 1024**3)
    assert eic._batch_size("cuda", False, 12288) == 16
    monkeypatch.setattr(eic.dev_util, "total_memory", lambda dev: 80 * 1024**3)
    assert eic._batch_size("cuda", False, 12288) == 64


def test_corpus_rows_batched_matches_single_row(tmp_path):
    """Verify ``corpus._rows`` batches at 2048 rows and matches single-row tokenization across empty lines,
    JSONL rows, raw text lines, character capping, and ``seq_len`` truncation."""
    import json
    from neuron_lens.data import corpus

    seq_len = 12
    long_text = "word " * 1000  # exceeds DOC_CHARS=4000 and seq_len=12
    lines = ["", "   "]
    for i in range(2055):
        if i == 0:
            lines.append(json.dumps({"text": long_text}))
        elif i == 2047:
            lines.append("")
            lines.append(f"raw boundary line {i} with extra tokens " + "x " * 20)
            lines.append("   \t  ")
        elif i % 3 == 0:
            lines.append(json.dumps({"text": f"json row {i} payload " + ("tok " * (i % 15))}))
        else:
            lines.append(f"raw row {i} payload " + ("tok " * (i % 15)))
    lines.append("")

    p = tmp_path / "sample.jsonl"
    p.write_text("\n".join(lines), encoding="utf-8")

    def encode_one(s: str) -> list[int]:
        return [len(s)] + [ord(c) for c in s[:30]]

    class SingleTok:
        def __call__(self, text):
            assert isinstance(text, str)
            return {"input_ids": encode_one(text)}

    class BatchTok:
        """Mimics transformers v5 tokenizers (``batch_decode`` without legacy ``batch_encode_plus``)."""
        def __init__(self):
            self.batch_sizes = []

        def batch_decode(self, seqs):
            return ["" for _ in seqs]

        def __call__(self, texts):
            assert isinstance(texts, list)
            self.batch_sizes.append(len(texts))
            return {"input_ids": [encode_one(t) for t in texts]}

    single = list(corpus._rows(p, SingleTok(), seq_len))
    btok = BatchTok()
    batched = list(corpus._rows(p, btok, seq_len))

    assert len(single) == 2055
    assert batched == single
    assert btok.batch_sizes == [2048, 7]
    # First row exceeded DOC_CHARS and seq_len: length cap applied before encoding, token cap after
    assert single[0][0] == corpus.DOC_CHARS
    assert len(single[0]) == seq_len


def test_catalog_queue_bash_syntax():
    import subprocess
    res = subprocess.run(["bash", "-n", "scripts/ops/catalog_queue.sh"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr





