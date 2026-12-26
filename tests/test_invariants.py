"""Silent numerical and data-integrity invariants across the estimator, readout and catalog helpers."""
import pytest
import torch

from neuron_lens.data import firings, stats
from neuron_lens.units import kq as kq_neurons, qk as qk_neurons, readout
from neuron_lens.estimator.transport import Accumulator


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
    from neuron_lens.estimator import layers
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


def test_edges_unit_columns_sign_grid_and_imports():
    import importlib.util
    from pathlib import Path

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
    cols = {}
    mod.unit_columns(cols, "v_out_ov", lists, 3, "v", sign_grid)
    poles = cols["v_out_ov_pole"].to_pylist()[0]
    cos = cols["v_out_ov_cos"].to_pylist()[0]
    assert poles == [1, -1, 1, 0]
    assert torch.allclose(torch.tensor(cos), torch.tensor([0.5, 0.6, 0.7, -0.8]))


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
    S._metric_pack = (L, L_inv)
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
    S_k._metric_pack = (L_k, Li_k)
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
    from neuron_lens.estimator import layers as L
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
    """Joint ``transport.rs_lens_doc`` (sharing one ``layers.linearize`` for cov + penultimate R + full S)
    matches separate ``metric.scale_docs``, ``r_lens_doc``, and ``s_lens_doc`` to fp32 precision on both
    RMSNorm hybrid (Qwen3.5) and parallel LayerNorm (GPT-NeoX) stacks."""
    from transformers import GPTNeoXConfig, GPTNeoXModel, Qwen3_5TextConfig, Qwen3_5TextModel
    from neuron_lens.estimator import metric, transport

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
            transport.rs_lens_doc(stack, ids, i % 2, acc_r=acc_r_j, acc_s=acc_s_j, acc_cov=cov_j, r_layers=r_n)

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
    from neuron_lens.models import arch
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
        arch.Layer(2, 2, 12, False, "linear_attention", "layers.0.", 0, deltanet=True, key_dim=12, gated=True),
        arch.Layer(2, 2, 12, False, "full_attention", "layers.1.", 1, deltanet=False, gated=True),
    ]
    W_k = torch.stack([torch.eye(12) for _ in range(2)])
    kq_b = {"k": {"W": W_k, "A": W_k, "mu": torch.zeros(2, 12)},
            "q": {"W": W_k, "A": W_k, "mu": torch.zeros(2, 12)}}
    fake_id = "test/tiny-qwen35"

    # Patch catalog/arch helpers to point at our tiny synthetic 2-layer hybrid stack
    for mod in (fused_mod, heads_mod, ov_mod, qk_mod, stream_mod):
        if hasattr(mod, "MODEL"):
            monkeypatch.setattr(mod, "MODEL", fake_id)
    monkeypatch.setattr(arch, "layout", lambda m: geo)
    monkeypatch.setattr(arch, "n_poles", lambda m: 2)
    monkeypatch.setattr(arch, "centred", lambda m: False)
    monkeypatch.setattr(arch, "max_heads", lambda m: 2)
    monkeypatch.setattr(arch, "qk", lambda m, g, dev="cpu": {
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
        s.docs, s.buf = None, []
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
    assert int(qk_acc.src_count[0].sum()) == int((qk_f.src_pos >= 0).sum())
    assert hd_acc.count[0][0] == 1 and hd_acc.count[1].sum() == 2 and hd_acc.src_count[1][0] == 1 and hd_acc.src_count[1][1] == 0


def test_dead_head_ica_and_rope_mean_and_sums_merge():
    """Dead (rank-0) heads stay finite with live=False, rope_mean handles zero/NaN offsets and attn_scale,
    and metric.Sums.merge + layer-by-layer split_half match single-accumulator sums exactly."""
    from neuron_lens.estimator import metric
    from neuron_lens.units import heads as head_ops, ica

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
    """Stream.layer_write must match arch.mlp_write (not multiply Gemma 4's layer_scale, which callers apply)."""
    import torch.nn as nn
    from neuron_lens.models import anatomy, arch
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
    monkeypatch.setattr(arch, "centred", lambda _: False)
    s = Stream.__new__(Stream)
    s.neurons = None
    s.layers = [lay]
    got = s.layer_write(0, "cpu")
    want = arch.mlp_write(lay)
    assert torch.allclose(got, want, atol=1e-6)
    assert not torch.allclose(got, want * 0.3, atol=1e-4)
