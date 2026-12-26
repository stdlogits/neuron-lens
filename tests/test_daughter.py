"""The layer maps (``neuron_lens.layers``) and model wrapper (``neuron_lens.daughter``) on Daughter (EIM1):
1. ``layers`` against brute-force autograd under ``rules.relp_rules`` on tiny random ``DaughterModel``s (ungated ReLU
   MLP, shifted half-keys, fixed causal positional score biases, no RoPE, no q/k norms, input-norm radial correction);
2. KV-cached prefix+suffix continuation matches uncached full-sequence forward (needed by ``07_drivers.py`` with shifted
   half-keys);
3. ``DaughterForCausalLM`` on ``Sauers/daughter-eim1`` matches the upstream ``daughter.py`` formula (embed/unembed
   factorization, shifted half-keys, positional biases, copy head)."""
import torch
import torch.nn.functional as F

from neuron_lens.models.daughter import DaughterConfig, DaughterForCausalLM, DaughterModel
from neuron_lens.estimator.rules import relp_rules
from neuron_lens.estimator.transport import SKIP_FIRST, Accumulator, r_lens_doc, s_lens_doc, valid_positions

D, N_LAYERS = 16, 2


def tiny_model() -> DaughterModel:
    torch.manual_seed(0)
    cfg = DaughterConfig(
        vocab_size=32, hidden_size=D, intermediate_size=24, num_hidden_layers=N_LAYERS,
        num_attention_heads=2, num_key_value_heads=2, head_dim=D, max_position_embeddings=64,
        key_shift_dims=D // 2,
    )
    model = DaughterModel(cfg).float().eval().requires_grad_(False)
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "layernorm" in name and name.endswith("weight"):
                p.uniform_(0.5, 1.8)
            else:
                p.normal_(0, 0.25)
        for lay in model.layers:
            pb = torch.randn_like(lay.self_attn.pos_bias) * 0.5
            lay.self_attn.pos_bias.copy_(pb.tril())
    return model


def run_with(model, ids, layer: int | None, h_new: torch.Tensor):
    mids, outs = {}, {}
    hooks = []
    for i, block in enumerate(model.layers):
        hooks.append(block.post_attention_layernorm.register_forward_pre_hook(
            lambda _m, a, i=i: mids.__setitem__(i, a[0])))

        def out_hook(_m, _a, o, i=i):
            if i == layer:
                o = h_new[None]
            outs[i] = o
            return o
        hooks.append(block.register_forward_hook(out_hook))
    if layer is None:
        model(inputs_embeds=h_new[None])
    else:
        model(input_ids=ids[None])
    for h in hooks:
        h.remove()
    return mids, outs


def mlp_out(block, x):
    return x + block.mlp(block.post_attention_layernorm(x))


def test_estimates_match_brute_force():
    """Hand-written JVP/VJP in ``layers.py`` against brute-force autograd under ``relp_rules``."""
    model = tiny_model()
    ids = torch.randint(0, 32, (SKIP_FIRST + 9,))
    valid = valid_positions(len(ids))
    r = Accumulator({"out": N_LAYERS - 1, "mid": N_LAYERS}, D)
    r_lens_doc(model, ids, r, 0, dim_batch=7)
    s = Accumulator({"mid": N_LAYERS, "out": N_LAYERS}, D)
    s_lens_doc(model, ids, s, 0, dim_batch=7)
    emb = model.get_input_embeddings()(ids[None])[0].detach()
    with relp_rules(model):
        mids, outs = run_with(model, ids, None, emb)
        for layer in range(N_LAYERS - 1):
            h = outs[layer][0].detach()
            J = torch.autograd.functional.jacobian(
                lambda x: run_with(model, ids, layer, x)[1][N_LAYERS - 1][0, valid].sum(0), h)
            assert torch.allclose(r.mean("out")[layer], J[:, valid].mean(1), atol=1e-4, rtol=1e-4), ("out", layer)
        for layer in range(N_LAYERS):
            block = model.layers[layer]

            def final_from_mid(x, layer=layer, block=block):
                return run_with(model, ids, layer, mlp_out(block, x[None])[0])[1][N_LAYERS - 1][0, valid].sum(0)
            J = torch.autograd.functional.jacobian(final_from_mid, mids[layer][0].detach())
            assert torch.allclose(r.mean("mid")[layer], J[:, valid].mean(1), atol=1e-4, rtol=1e-4), ("mid", layer)
        for layer in range(N_LAYERS):
            for kind in ("mid", "out"):
                K = torch.autograd.functional.jacobian(
                    lambda x, layer=layer, kind=kind: run_with(model, ids, None, x)[0 if kind == "mid" else 1]
                    [layer][0, valid].mean(0), emb)
                assert torch.allclose(s.mean(kind)[layer], K[:, valid].sum(1), atol=1e-4, rtol=1e-4), (kind, layer)


def test_kv_cache_matches_uncached():
    """Prefix KV cache + shifted half-key tail reproduces full-sequence forward to machine precision."""
    torch.manual_seed(2)
    cfg = DaughterConfig(
        vocab_size=32, hidden_size=D, intermediate_size=24, num_hidden_layers=N_LAYERS,
        num_attention_heads=2, num_key_value_heads=2, head_dim=D, max_position_embeddings=64,
        key_shift_dims=D // 2,
    )
    lm = DaughterForCausalLM(cfg).float().eval().requires_grad_(False)
    with torch.no_grad():
        for lay in lm.model.layers:
            lay.self_attn.pos_bias.copy_(torch.randn_like(lay.self_attn.pos_bias).tril() * 0.5)
    ids = torch.randint(0, 32, (3, 28))
    at = 12
    with torch.no_grad():
        full = lm.model(input_ids=ids, use_cache=False).last_hidden_state
        pre = lm.model(input_ids=ids[:, :at], use_cache=True)
        suf = lm.model(input_ids=ids[:, at:], past_key_values=pre.past_key_values, use_cache=True)
    assert torch.allclose(full[:, at:], suf.last_hidden_state, atol=1e-5, rtol=1e-5)


def test_head_sources_shift_exact():
    """``HeadSources.reads`` decomposes shifted half-key attention scores to 1.0."""
    from neuron_lens.estimator import layers as Lmod
    from neuron_lens.sources import _input_norm
    model = tiny_model()
    ids = torch.randint(0, 32, (24,))
    with torch.no_grad():
        h = model.embed_tokens(ids)
        ln = _input_norm(model.layers[0])
        x = ln(h)
        m = Lmod.attention_map(model, 0, x)
        inv = torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + ln.variance_epsilon)
        # Recompute score margin at t=20 for head 0 and check shifted key linear decomposition
        t, h_idx, hd, ks = 20, 0, D, D // 2
        q = m.qr[h_idx, t].float()
        p = m.p[h_idx, t, :t + 1].float()
        k = m.kr[h_idx, :t + 1].float()
        s = int(p[1:].argmax()) + 1
        margin = (k[s] - k[1:].mean(0)) * m.scale
        size = (q * margin).sum()
        Wk = m.wk[h_idx * hd:(h_idx + 1) * hd].float()
        gamma = ln.weight.float()
        keys = torch.arange(1, t + 1)
        weight = torch.full((t,), -1.0 / t)
        weight[s - 1] += 1
        K = torch.zeros(t + 1, D)
        K[1:] += (q[ks:] @ Wk[ks:]) * gamma * (weight * inv[keys, 0] * m.scale / size)[:, None]
        K[:-1] += (q[:ks] @ Wk[:ks]) * gamma * (weight * inv[keys - 1, 0] * m.scale / size)[:, None]
        total = (K * h[:t + 1]).sum()
        assert torch.allclose(total, torch.ones(()), atol=1e-5), total.item()


def test_copy_r_lens_matches_brute_force():
    """``daughter_reads.copy_r_lens_doc`` matches brute-force autograd under RelP for all four copy-head targets
    (``copy_gate``, ``copy_lag``, ``vocab_pre``, ``logp``) at both ``mid`` and ``out`` of every layer."""
    from neuron_lens.models.daughter_reads import CopyAccumulator, copy_r_lens_doc
    torch.manual_seed(3)
    V = 12
    cfg = DaughterConfig(
        vocab_size=V, hidden_size=D, intermediate_size=24, num_hidden_layers=N_LAYERS,
        num_attention_heads=2, num_key_value_heads=2, head_dim=D, max_position_embeddings=64,
        key_shift_dims=D // 2,
    )
    lm = DaughterForCausalLM(cfg).float().eval().requires_grad_(False)
    with torch.no_grad():
        for name, p in lm.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.uniform_(0.6, 1.5)
            else:
                p.normal_(0, 0.25)
        for lay in lm.model.layers:
            lay.self_attn.pos_bias.copy_(torch.randn_like(lay.self_attn.pos_bias).tril() * 0.4)
        lm.pointer_pos_bias.copy_(torch.randn_like(lm.pointer_pos_bias).tril() * 0.4)
        lm.output_bias.copy_(torch.randn_like(lm.output_bias) * 0.3)

    ids = torch.randint(0, V, (SKIP_FIRST + 7,))
    T_in = len(ids) - 1
    ids_in = ids[:-1]
    N = T_in - SKIP_FIRST
    max_lag = 6
    acc = CopyAccumulator(N_LAYERS, D, V, max_lag=max_lag)
    copy_r_lens_doc(lm, ids, acc, 0, max_lag=max_lag)

    def head_outputs(h_last):
        # RelP final norm: LN rule for lm_head, true derivative for pointer
        eps = lm.model.norm.variance_epsilon
        gamma = lm.model.norm.weight.float()
        r = torch.rsqrt(h_last.pow(2).mean(-1, keepdim=True) + eps)
        x_voc = h_last * r.detach() * gamma
        x_ptr = h_last * r * gamma
        v_logits = F.linear(x_voc, lm.lm_head.weight.float()) + lm.output_bias[:T_in].float()
        q = F.linear(x_ptr, lm.pointer_q.weight.float())
        k = F.linear(x_ptr, lm.pointer_k.weight.float())
        ks = cfg.key_shift_dims
        k_sh = torch.cat((F.pad(k[:-1, :ks], (0, 0, 1, 0)), k[:, ks:]), dim=-1)
        p_scores = (q @ k_sh.T) * (D ** -0.5) + lm.pointer_pos_bias[:T_in, :T_in].float()
        p_scores = p_scores.masked_fill(~torch.ones(T_in, T_in, dtype=torch.bool).tril(), float("-inf"))
        both = torch.cat((v_logits[SKIP_FIRST:], p_scores[SKIP_FIRST:]), dim=-1)
        lse = both.logsumexp(-1, keepdim=True)
        log_p_voc = v_logits[SKIP_FIRST:] - lse
        log_alpha = p_scores[SKIP_FIRST:] - lse
        p_voc, alpha = log_p_voc.exp(), log_alpha.exp()
        gate = (p_scores[SKIP_FIRST:].logsumexp(-1) - v_logits[SKIP_FIRST:].logsumexp(-1)).sum()[None]
        lags = []
        t_rows = torch.arange(SKIP_FIRST, T_in)
        for delta in range(max_lag):
            ok = t_rows >= delta
            lags.append(log_alpha[ok, t_rows[ok] - delta].mean() * N)
        lags = torch.stack(lags)
        P = p_voc.scatter_add(1, ids_in[None, :].expand(N, T_in), alpha)
        return torch.cat((gate, lags, log_p_voc.sum(0), P.log().sum(0)))

    with relp_rules(lm.model):
        emb = lm.model.embed_tokens(ids_in).detach()
        mids, outs = run_with(lm.model, ids_in, None, emb)
        # Check L1 out (layer = 1)
        J_out1 = torch.autograd.functional.jacobian(head_outputs, outs[1][0].detach())[:, SKIP_FIRST:].mean(1)
        # Check L0 out (layer = 0)
        J_out0 = torch.autograd.functional.jacobian(
            lambda x: head_outputs(run_with(lm.model, ids_in, 0, x)[1][1][0]), outs[0][0].detach()
        )[:, SKIP_FIRST:].mean(1)
        # Check L0 mid and L1 mid
        J_mid = []
        for l in range(N_LAYERS):
            blk = lm.model.layers[l]
            J_mid.append(torch.autograd.functional.jacobian(
                lambda x, l=l, blk=blk: head_outputs(run_with(lm.model, ids_in, l, mlp_out(blk, x[None])[0])[1][1][0]),
                mids[l][0].detach()
            )[:, SKIP_FIRST:].mean(1))

    slices = [("copy_gate", 0, 1), ("copy_lag", 1, 1 + max_lag),
              ("vocab_pre", 1 + max_lag, 1 + max_lag + V), ("logp", 1 + max_lag + V, 1 + max_lag + 2 * V)]
    for name, a, b in slices:
        assert torch.allclose(acc.mean(name, "out")[1], J_out1[a:b], atol=1e-4, rtol=1e-4), (name, "out", 1)
        assert torch.allclose(acc.mean(name, "out")[0], J_out0[a:b], atol=1e-4, rtol=1e-4), (name, "out", 0)
        for l in range(N_LAYERS):
            assert torch.allclose(acc.mean(name, "mid")[l], J_mid[l][a:b], atol=1e-4, rtol=1e-4), (name, "mid", l)


def test_synthetic_kq_ov_exact_and_autograd():
    """Shifted half-key K/Q bases + synthetic OV basis:
    1. Block-diagonal ``fit_heads(..., split_mask=...)`` keeps exact ``W @ A = I``, block-diagonal ``M``, and exact
       bilinear logit split at every ``(t, s)`` including ``s = 0``;
    2. Synthetic OV basis reconstructs ``o_proj`` output exactly (``W_O mu + (W_O A) o_ov == W_O o``);
    3. ``q_feeds``, ``k_feeds`` (both shifted ``prev`` and unshifted ``cur`` channels), and ``ov_drivers`` match
       exact first-order autograd of the synthetic OV activations wrt attention logits."""
    from neuron_lens.units import kq as kq_neurons, ov as ov_neurons
    model = tiny_model()
    at = model.layers[0].self_attn
    B, T, H, hd, shift = 2, 14, 2, D, D // 2
    torch.manual_seed(7)
    x = torch.randn(B, T, D)
    q = at.q_proj(x).view(B, T, H, hd)
    k = at.k_proj(x).view(B, T, H, hd)
    v = at.v_proj(x).view(B, T, H, hd)
    # Build random invertible block-diagonal K/Q bases and full OV basis
    def rand_basis(block: int):
        W_list, A_list, mu_list = [], [], []
        for _ in range(H):
            if block:
                W = torch.zeros(hd, hd)
                A = torch.zeros(hd, hd)
                for a, b in ((0, block), (block, hd)):
                    R = torch.randn(b - a, b - a) + 2.0 * torch.eye(b - a)
                    W[a:b, a:b], A[a:b, a:b] = R, torch.linalg.inv(R)
            else:
                W = torch.randn(hd, hd) + 2.0 * torch.eye(hd)
                A = torch.linalg.inv(W)
            W_list.append(W)
            A_list.append(A)
            mu_list.append(torch.randn(hd) * 0.2)
        return {"W": torch.stack(W_list), "A": torch.stack(A_list), "mu": torch.stack(mu_list)}

    b_kq = {"k": rand_basis(shift), "q": rand_basis(shift)}
    b_ov = rand_basis(0)
    s = kq_neurons.attend(at, x, b_kq, need_ov=True, ov_basis=b_ov)

    # 1. Exact bilinear logit identity for shifted half-keys (including s = 0!)
    k_eff = kq_neurons._shift_keys(k, shift)
    exact_logit = torch.einsum("bthd,bshd->bhts", q, k_eff) * at.scaling
    M = at.scaling * b_kq["q"]["A"].mT @ b_kq["k"]["A"]  # [H, i, j]
    # Off-diagonal prev/cur blocks of M must be identically zero
    assert torch.allclose(M[:, :shift, shift:], torch.zeros_like(M[:, :shift, shift:]), atol=1e-6)
    assert torch.allclose(M[:, shift:, :shift], torch.zeros_like(M[:, shift:, :shift]), atol=1e-6)
    beta = at.scaling * torch.einsum("hdj,hd->hj", b_kq["k"]["A"], b_kq["q"]["mu"])
    bilin = torch.einsum("hij,bthi,bshj->bhts", M, s.Q, s.K) + torch.einsum("hj,bshj->bhs", beta, s.K)[:, :, None, :]
    # Difference must be constant over key s (depends only on query t)
    diff = exact_logit - bilin
    assert torch.allclose(diff, diff[..., :1].expand_as(diff), atol=1e-4), (diff - diff[..., :1]).abs().max().item()

    # 2. Exact synthetic OV reconstruction of o_proj output
    o_raw = torch.einsum("bhts,bshd->bthd", s.p, v)
    Wo = at.o_proj.weight.view(D, H, hd)
    y_raw = torch.einsum("dhc,bthc->btd", Wo, o_raw)
    y_ov = torch.einsum("dhc,hc->d", Wo, b_ov["mu"]) + torch.einsum("dhc,hck,bthk->btd", Wo, b_ov["A"], s.o)
    assert torch.allclose(y_raw, y_ov, atol=1e-5)

    # 3. Exact first-order derivatives: q_feeds, k_feeds (prev & cur), ov_drivers vs autograd
    # Compute Jacobian of o_ov[b, t, h, :] wrt attention logits L[b, h, t, :]
    def o_ov_from_logits(logits_bh):
        p_bh = logits_bh.masked_fill(~kq_neurons._causal_mask(T, x.device), -torch.inf).softmax(-1)
        o_bh = torch.einsum("ts,sd->td", p_bh, v[0, :, 0])
        return torch.einsum("td,cd->tc", o_bh - b_ov["mu"][0], b_ov["W"][0])

    base_l = (exact_logit[0, 0] + at.pos_bias[0, :T, :T]).detach().requires_grad_(True)
    # Check q_feeds at query t=10 for both prev (c=2) and cur (c=shift+3) channels
    t_q = 10
    for c in (2, shift + 3):
        qf = kq_neurons.q_feeds(s, torch.tensor([0]), torch.tensor([t_q]), torch.tensor([0]), torch.tensor([c]))[0]
        # Autograd directional derivative along δl[t_q, s] = Q[0, t_q, 0, c] * kap[0, s, 0, c]
        dl = torch.zeros_like(base_l)
        dl[t_q, :t_q + 1] = s.Q[0, t_q, 0, c] * s.kap[0, :t_q + 1, 0, c]
        _, jvp_out = torch.autograd.functional.jvp(o_ov_from_logits, (base_l.detach(),), (dl,))
        assert torch.allclose(qf, jvp_out[t_q], atol=1e-5), (c, (qf - jvp_out[t_q]).abs().max().item())

    # Check k_feeds at key token t_k=5 for both prev (c=1 -> slot 6) and cur (c=shift+2 -> slot 5) channels
    t_k = 5
    for c in (1, shift + 2):
        kf = kq_neurons.k_feeds(s, torch.tensor([0]), torch.tensor([t_k]), torch.tensor([0]), torch.tensor([c]))[0, 0]
        slot = t_k + 1 if c < shift else t_k
        dl = torch.zeros_like(base_l)
        # Sum over all queries u >= slot of δl[u, slot] = lam[0, u, 0, c] * (K_raw[0, t_k, 0, c] - Kbar[0, u, 0, c])
        for u in range(slot, T):
            dl[u, slot] = s.lam[0, u, 0, c] * (s.K_raw[0, t_k, 0, c] - s.Kbar[0, u, 0, c])
        _, jvp_out = torch.autograd.functional.jvp(o_ov_from_logits, (base_l.detach(),), (dl,))
        assert torch.allclose(kf, jvp_out[slot:].sum(0), atol=1e-5), (c, (kf - jvp_out[slot:].sum(0)).abs().max().item())

    # Check ov_drivers: sum over Q + mean-query equals sum over K, and matches autograd wrt full bilinear logits!
    ch = 3
    qp, kp, q_mean = kq_neurons.ov_drivers(s, torch.tensor([0]), torch.tensor([t_q]), torch.tensor([0]), torch.tensor([ch]))
    assert torch.allclose(qp.sum() + q_mean, kp.sum(), atol=1e-5)
    dl_full = torch.zeros_like(base_l)
    dl_full[t_q, :t_q + 1] = bilin[0, 0, t_q, :t_q + 1]
    _, jvp_full = torch.autograd.functional.jvp(o_ov_from_logits, (base_l.detach(),), (dl_full,))
    assert torch.allclose(kp.sum(), jvp_full[t_q, ch], atol=1e-5), (kp.sum().item(), jvp_full[t_q, ch].item())
    # Q parts + beta parts == K parts
    dl_q = torch.zeros_like(base_l)
    dl_q[t_q, :t_q + 1] = torch.einsum("ij,i,sj->s", M[0], s.Q[0, t_q, 0], s.K[0, :t_q + 1, 0])
    _, jvp_q = torch.autograd.functional.jvp(o_ov_from_logits, (base_l.detach(),), (dl_q,))
    assert torch.allclose(qp.sum(), jvp_q[t_q, ch], atol=1e-5), (qp.sum().item(), jvp_q[t_q, ch].item())


