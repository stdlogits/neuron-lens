"""Silent numerical and data-integrity invariants across the estimator, readout and catalog helpers."""
import pytest
import torch

from neuron_lens import firings, kq_neurons, qk_neurons, readout, stats
from neuron_lens.transport import Accumulator


def test_accumulator_weighted_vs_legacy_merge():
    a = Accumulator({"mid": 2}, 4)
    b = Accumulator({"mid": 2}, 4)
    x = torch.ones(2, 4, 4)
    a.sums[("mid", 0)] += 10.0 * x
    a.n_docs[0] += 1
    a.weights[0] += 10.0
    b.sums[("mid", 1)] += 30.0 * (2 * x)
    b.n_docs[1] += 1
    b.weights[1] += 30.0
    assert a.weighted and "weights" in a.state()

    merged = Accumulator.from_state(a.state())
    merged.merge(b)
    assert merged.weighted and merged.weights == [10.0, 30.0]
    assert torch.allclose(merged.mean("mid"), torch.full((2, 4, 4), 1.75))

    legacy = Accumulator.from_state({"sums": a.sums, "n_docs": a.n_docs})
    assert not legacy.weighted and "weights" not in legacy.state()
    with pytest.raises(ValueError, match="legacy"):
        legacy.merge(b)
    with pytest.raises(ValueError, match="legacy"):
        a.merge(legacy)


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
    got = kq_neurons._whiten_heads(X, 1e-4, "cpu")
    if torch.backends.mps.is_available():
        got_mps = kq_neurons._whiten_heads(X.to("mps"), 1e-4, "mps")
        for (_, s0, _, r0, _), (_, s1, _, r1, _) in zip(got, got_mps):
            assert r0 == r1 and torch.allclose(s0, s1, atol=1e-5)
    for h in range(H):
        Xd = X[:, h].double()
        mu = Xd.mean(0)
        Xc = Xd - mu
        e, U = torch.linalg.eigh((Xc.T @ Xc) / (N - 1))
        e, U = e.flip(0), U.flip(1)
        rank = max(1, int((e > 1e-4 * e[0].clamp_min(1e-30)).sum().item()))
        s = e[:rank].sqrt()
        Z = (Xc @ (U[:, :rank] / s)).float()
        g_mu, g_s, g_U, g_rank, g_Z = got[h]
        assert g_rank == rank
        assert torch.allclose(g_mu, mu, atol=1e-6)
        assert torch.allclose(g_s, s, atol=1e-6)
        assert torch.allclose(g_Z.abs(), Z.abs(), atol=1e-5)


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
    from neuron_lens import layers
    d, f, n = 8, 12, 4
    mlp = layers.DenseMLP(
        wg=torch.randn(f, d, dtype=torch.float16),
        wu=None,
        wd=torch.randn(d, f, dtype=torch.float16),
        cg=torch.randn(n, f, dtype=torch.float16),
        cu=None,
    )
    chunk = layers.MLPChunk(n2=None, mlp=mlp, post2=None, s=1.0)
    zeros = torch.zeros(d, n, d, dtype=torch.float16)
    M = layers._contract_rows(mlp, None)
    assert torch.isfinite(layers.mlp_bmm_vjp(chunk, M, zeros)).all()
    assert torch.isfinite(layers.mlp_bmm_jvp(chunk, M, zeros)).all()
    assert torch.isfinite(layers.mlp_chunk_vjp(chunk, zeros)).all()
    assert torch.isfinite(layers.mlp_chunk_jvp(chunk, zeros)).all()


def test_drivers_cache_restore_resets_deltanet_cumulative_length():
    import importlib.util
    from pathlib import Path
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    spec = importlib.util.spec_from_file_location("drivers_mod", Path("scripts/07_drivers.py"))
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


def test_edges_unit_columns_sign_grid_and_imports():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("edges_mod", Path("scripts/16_edges.py"))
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
    cols = {}
    mod.unit_columns(cols, "v_out_ov", lists, 3, "v", sign_grid)
    poles = cols["v_out_ov_pole"].to_pylist()[0]
    cos = cols["v_out_ov_cos"].to_pylist()[0]
    assert poles == [1, -1, 1, 0]
    assert torch.allclose(torch.tensor(cos), torch.tensor([0.5, 0.6, 0.7, -0.8]))
