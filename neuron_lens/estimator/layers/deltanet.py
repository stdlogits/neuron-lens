"""Gated DeltaNet RelP linear map, primal, chunked JVP/VJP, and unrolled patterns."""
from typing import NamedTuple

import torch
import torch.nn.functional as F

from neuron_lens.estimator.layers.norms import (
    CHUNK, HALF_RULE_BETA, DeltaNet, _lin, _lin8, _norm_jvp, _norm_vjp, delta_parts, is_centred, kernels, mps_kernels, norm_eps, norm_weight,
)


def _l2(x):
    r = torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)
    return x * r, r


def _decay_mask(gc1, gc, S):
    """``Γ`` at valid rows, ``[Hv, N, T]``: ``e^{gc_t − gc_s}`` for ``s ≤ t``, else 0."""
    N, T = gc1.shape[-1], gc.shape[-1]
    t = torch.arange(S, S + N, device=gc.device)[:, None]
    s = torch.arange(T, device=gc.device)[None]
    diff = (gc1[..., :, None] - gc[..., None, :]).masked_fill(s > t, float("-inf"))
    return diff.exp(), (s < t)


def _unit_tril_inv(L: torch.Tensor) -> torch.Tensor:
    """Invert batched unit lower-triangular matrices ``L`` ``[..., T, T]``: by block doubling on CUDA
    (``kernels.unit_tril_inv``, full fp32) and MPS (``mps_kernels.unit_tril_inv``),
    ``torch.linalg.solve_triangular`` on CPU."""
    if kernels is not None and L.is_cuda:
        return kernels.unit_tril_inv(L)
    if L.is_mps and mps_kernels.available():
        return mps_kernels.unit_tril_inv(L)
    T = L.shape[-1]
    return torch.linalg.solve_triangular(L, torch.eye(T, device=L.device, dtype=L.dtype).expand_as(L),
                                         upper=False, unitriangular=True)


def _conv_eager(x: torch.Tensor, wc: torch.Tensor, tail: torch.Tensor | None = None) -> torch.Tensor:
    """Causal depthwise convolution ``[B, T, C]`` for eager DeltaNet passes (``delta_pattern`` and
    prefix/suffix helpers): Triton on CUDA, native ``F.conv1d`` on MPS (3.9× faster than shifted sums),
    shifted sums on CPU (where ``F.conv1d`` takes a slow FFT path). ``tail``: optional ``[D, K-1, C]``
    prefix tail broadcast document-major to ``B``."""
    if kernels is not None and x.is_cuda:
        return kernels.causal_conv1d_ntc(x, wc, tail)
    xf = x.float()
    K, S = wc.shape[-1], xf.shape[1]
    if tail is not None:
        D = tail.shape[0]
        if D != xf.shape[0]:
            tail = tail[:, None].expand(D, xf.shape[0] // D, K - 1, -1).reshape(xf.shape[0], K - 1, -1)
        xp = torch.cat((tail.float(), xf), 1)
    else:
        xp = None
    if xf.is_mps:
        inp = (F.pad(xf.transpose(1, 2), (K - 1, 0)) if xp is None else xp.transpose(1, 2))
        return F.conv1d(inp, wc.unsqueeze(1), groups=wc.shape[0]).transpose(1, 2)
    if xp is None:
        return _conv(xf, wc)
    return sum(wc[:, j] * xp[:, j:j + S] for j in range(K))


def _delta_primal(la, x, S):
    """The DeltaNet mixer over a document; its output ``[T, d]`` and map."""
    T, dt = x.shape[0], x.dtype
    hk, hv, dk, dv = la.num_k_heads, la.num_v_heads, la.head_k_dim, la.head_v_dim
    wc = la.conv1d.weight.squeeze(1)  # [C, K]
    w = delta_parts(la)
    mixed = F.linear(x, w.qkv)  # [T, C]
    c = _conv(mixed[None].float(), wc.float())[0]
    qkv = F.silu(c)  # [T, C] fp32
    q0, k0, v = qkv.split([la.key_dim, la.key_dim, la.value_dim], -1)
    q0, k0, v = q0.view(T, hk, dk), k0.view(T, hk, dk), v.view(T, hv, dv)
    z = F.linear(x, w.z).view(T, hv, dv).float()
    b = F.linear(x, w.b).float()
    a = F.linear(x, w.a).float()
    sb = torch.sigmoid(b)
    beta = w.beta * sb
    g = -la.A_log.float().exp() * F.softplus(a + la.dt_bias.float())
    (qn, rq0), (kn, rk0) = _l2(q0), _l2(k0)
    B_f = None if w.B is None else w.B.float()
    q_use = qn if B_f is None else torch.einsum("thk,hke->the", qn, B_f)
    rep = hv // hk
    qh = (q_use * dk ** -0.5).repeat_interleave(rep, 1).transpose(0, 1)  # [Hv, T, dk]
    kh = kn.repeat_interleave(rep, 1).transpose(0, 1)
    vh, beta, g = v.transpose(0, 1), beta.T, g.T  # [Hv, T, dv], [Hv, T]
    gc = g.cumsum(-1)
    gam, strict = _decay_mask(gc, gc, 0)  # [Hv, T, T]
    W = (qh @ kh.mT) * gam
    Cm = (kh @ kh.mT) * gam * strict
    L = torch.eye(T, device=x.device) + beta[..., None] * Cm
    u = torch.linalg.solve_triangular(L, beta[..., None] * vh, upper=False, unitriangular=True)
    o = W @ u  # [Hv, T, dv]
    o_t = o.transpose(0, 1)
    on, ao = _gated_norm(w.norm, o_t)
    gate_sig = w.gate_act == "sigmoid"
    if gate_sig:
        sz = torch.sigmoid(z)
        y = (on * sz).reshape(T, -1).to(dt)
        zo = (ao[S:] * w.norm.weight.float() * sz[S:]).contiguous()
        zg = (on[S:] * sz[S:] * (1.0 - sz[S:])).contiguous()
    else:
        y = (on * F.silu(z)).reshape(T, -1).to(dt)
        zo = (HALF_RULE_BETA * ao[S:] * w.norm.weight.float() * F.silu(z[S:])).contiguous()
        zg = (on[S:] * torch.sigmoid(z[S:])).contiguous()
    out = F.linear(y, w.out)
    tp = -(-T // CHUNK) * CHUNK
    pad = lambda t: F.pad(t, (0, 0, 0, tp - T)).contiguous()  # (rows first, as the kernels read them)
    gp = torch.cat((gc, gc[:, -1:].expand(hv, tp - T)), -1)  # no decay in the padding
    bp = F.pad(beta, (0, tp - T)).contiguous()
    m = DeltaNet(w_qkv=w.qkv, w_z=w.z, w_b=w.b, w_a=w.a, w_out=w.out, wc=wc.float(),
              sc=torch.sigmoid(c[S:]),
              q0=q0[S:].contiguous(), rq0=rq0[S:], k0=k0[S:].contiguous(), rk0=rk0[S:],
              q=pad(qh), k=pad(kh), u=pad(u), vmc=pad(vh - Cm @ u), beta=bp, gc=gp,
              **_chunks(gp, pad(qh), pad(kh), pad(u), bp),
              db=(w.beta * sb * (1 - sb))[S:], dga=-la.A_log.float().exp() * torch.sigmoid(a + la.dt_bias.float())[S:],
              oh=(o_t[S:] * ao[S:]).contiguous(),
              zo=zo, zg=zg, s0=S, B=B_f, gate_sigmoid=gate_sig)
    return out, m


def _delta_scores_norm(m: DeltaNet, norm, h: torch.Tensor, r: torch.Tensor, S: int) -> DeltaNet:
    """The scores' input norm for DeltaNet's un-normed mixing controls (``w_a``, ``w_b``, and ``w_z`` when
    ``gate_sigmoid``): as ``_scores_norm``, their tangents lose ``W u (x · dx / d)`` with ``u = a x r²``."""
    w = norm_weight(norm)
    x = h[S:].float()
    if is_centred(norm):
        x = x - x.mean(-1, keepdim=True)
    rr = r[S:].float()
    u = (1 if w is None else w.float()) * x * rr
    zu = F.linear(u, m.w_z.float()).view(len(x), m.u.shape[0], m.u.shape[-1]) if m.gate_sigmoid else None
    return m._replace(rx=x * rr.square(), bu=F.linear(u, m.w_b.float()), au=F.linear(u, m.w_a.float()), zu=zu)


class DeltaPattern(NamedTuple):
    """A Gated DeltaNet's mixing over documents, for the catalog (``delta_pattern``), fp32."""
    A: torch.Tensor  # [B, Hv, T, T]: o_t = Σ_s A_ts v_s, exactly
    c: torch.Tensor  # [B, T, C]: the convolution's output, before its SiLU
    q0: torch.Tensor  # [B, T, Hk, dk]: queries and keys before their L2 norms
    k0: torch.Tensor
    gate: torch.Tensor | None  # [B, T, Hv, dv]: what multiplies o on its way to the output projection, the output
    # norm's scale and rsqrt times silu(z); None from ``delta_pattern(..., need_gate=False)``
    u: torch.Tensor | None = None  # [B, Hv, T, dv]: the pseudo-values U = L⁻¹ diag(β) V, what each position writes
    # (``delta_pattern(..., need_u=True)``; neuron_lens.qk_neurons)
    gc: torch.Tensor | None = None  # [B, Hv, T]: the cumulative log decay, with ``u``


def delta_pattern(la, x: torch.Tensor, *, need_gate: bool = True, need_u: bool = False) -> DeltaPattern:
    """The DeltaNet mixer ``la``'s mixing matrix over documents ``x`` ``[B, T, d]`` (the mixer's input), unrolled as in the
    module docstring: ``A = W L⁻¹ diag(β)``, each head's attention-like pattern, and the parts the catalog's statistics
    read (``DeltaPattern``). Causal: padding after a document's end changes none of its rows. The products with the
    queries and keys run per key head (value heads share them), and ``L`` and ``W`` are built in one kernel on CUDA."""
    B, T = x.shape[:2]
    hk, hv, dk, dv = la.num_k_heads, la.num_v_heads, la.head_k_dim, la.head_v_dim
    w = delta_parts(la)
    wc = la.conv1d.weight.squeeze(1).float()
    mixed = F.linear(x, w.qkv)
    c = _conv_eager(mixed, wc)  # [B, T, C]
    q0, k0, v = F.silu(c).split([la.key_dim, la.key_dim, la.value_dim], -1)
    q0, k0 = q0.view(B, T, hk, dk), k0.view(B, T, hk, dk)
    beta = (w.beta * torch.sigmoid(F.linear(x, w.b).float())).transpose(1, 2)  # [B, Hv, T]
    gc = (-la.A_log.float().exp() * F.softplus(F.linear(x, w.a).float() + la.dt_bias.float())).transpose(1, 2).cumsum(-1)
    qn = _l2(q0)[0]
    if w.B is not None:
        qn = torch.einsum("bthk,hke->bthe", qn, w.B.float())
    qh = (qn * dk ** -0.5).transpose(1, 2)  # [B, Hk, T, dk]
    kh = _l2(k0)[0].transpose(1, 2)
    qk, kk = qh @ kh.mT, kh @ kh.mT  # [B, Hk, T, T]
    if kernels is not None and x.is_cuda:
        L, W = kernels.delta_lw(qk, kk, gc, beta, w_dtype=torch.float32)
    elif x.is_mps and mps_kernels.available():
        L, W = mps_kernels.delta_lw(qk, kk, gc, beta)
    else:
        rep = hv // hk
        gam, strict = _decay_mask(gc, gc, 0)  # [B, Hv, T, T]
        L = torch.eye(T, device=x.device) + beta[..., None] * (kk.repeat_interleave(rep, 1) * gam * strict)
        W = qk.repeat_interleave(rep, 1) * gam
    M = _unit_tril_inv(L) * beta[..., None, :]
    A = W @ M
    vh = v.view(B, T, hv, dv).transpose(1, 2)
    u = (M @ vh, gc) if need_u else (None, None)
    if not need_gate:
        return DeltaPattern(A, c, q0, k0, None, *u)
    o = (A @ vh).transpose(1, 2)  # [B, T, Hv, dv]
    r = torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + w.norm.variance_epsilon)
    z = F.linear(x, w.z).float().view(B, T, hv, dv)
    g_act = torch.sigmoid(z) if w.gate_act == "sigmoid" else F.silu(z)
    return DeltaPattern(A, c, q0, k0, w.norm.weight.float() * r * g_act, *u)


def _decays(gc):
    """Per chunk, from the cumulative log decay ``[Hv, Tp]``: ``Γ`` within it (``[Hv, n, C, C]``,
    ``s ≤ t``), ``e^{gc_t − gc at the previous chunk's end}`` and ``e^{gc at its end − gc_s}``
    (``[Hv, n, C]``), and ``e^{gc at its end − gc at the previous one's}`` (``[Hv, n]``). Each
    is ``e^{x}`` for some ``x ≤ 0``, as the decay only shrinks."""
    hv = gc.shape[0]
    g = gc.view(hv, -1, CHUNK)
    end = g[..., -1]
    prev = F.pad(end[:, :-1], (1, 0))  # 0 before the first chunk
    lower = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=gc.device).tril()
    dec = (g[..., :, None] - g[..., None, :]).masked_fill(~lower, float("-inf")).exp()
    return dec, (g - prev[..., None]).exp(), (end[..., None] - g).exp(), (end - prev).exp()


def _chunks(gc, q, k, u, beta) -> dict:
    """``DeltaNet``'s per-document chunk constants (``hku`` to ``kh``) from the padded decay,
    queries, keys, pseudo-values and β."""
    hv, tp = gc.shape
    n = tp // CHUNK
    dec, qd, kd, cd = _decays(gc)
    qc, kc, uc = (x.unflatten(1, (n, CHUNK)) for x in (q, k, u))
    D = (kc * kd[..., None]).mT @ uc  # [Hv, n, dk, dv]: each chunk's own writes, at its end
    hku = [torch.zeros_like(D[:, 0])]
    for c in range(n - 1):
        hku.append(cd[:, c, None, None] * hku[-1] + D[:, c])
    hku = torch.stack(hku, 1)
    kkd = ((kc @ kc.mT) * dec).tril(-1)
    eye = torch.eye(CHUNK, device=gc.device)
    tinv = torch.linalg.solve_triangular(eye + beta.view(hv, n, CHUNK, 1) * kkd, eye.expand_as(kkd),
                                         upper=False, unitriangular=True)
    return dict(hku=hku, tinv=tinv.contiguous(), qkd=(qc @ kc.mT) * dec, kkd=kkd,  # (the solve may return columns first)
                qh=((qc * qd[..., None]) @ hku).flatten(1, 2), kh=((kc * qd[..., None]) @ hku).flatten(1, 2))


def delta_pattern_prefix(la, x_pre: torch.Tensor) -> dict:
    """Precompute a DeltaNet layer's prefix state over ``D`` documents ``x_pre`` ``[D, P, d]`` for
    ``delta_pattern_suffix_key`` (``07_drivers.py``): avoids recomputing the prefix for every token batch."""
    D, P = x_pre.shape[:2]
    hk, hv, dk = la.num_k_heads, la.num_v_heads, la.head_k_dim
    rep = hv // hk
    w = delta_parts(la)
    kd = la.key_dim
    w_qk = w.qkv[:2 * kd].contiguous()
    wc_qk = la.conv1d.weight.squeeze(1)[:2 * kd].float().contiguous()
    K = wc_qk.shape[-1]
    mixed_p = F.linear(x_pre, w_qk).float()  # [D, P, 2·kd]
    c_p = _conv_eager(mixed_p, wc_qk)
    k0_p = F.silu(c_p)[..., kd:].view(D, P, hk, dk)
    kh_p = _l2(k0_p)[0].transpose(1, 2)  # [D, Hk, P, dk]
    beta_p = (w.beta * torch.sigmoid(F.linear(x_pre, w.b).float())).transpose(1, 2)  # [D, Hv, P]
    g_p = (-la.A_log.float().exp() * F.softplus(F.linear(x_pre, w.a).float() + la.dt_bias.float())).transpose(1, 2)
    gc_p = g_p.cumsum(-1)
    gam_p, strict_p = _decay_mask(gc_p, gc_p, 0)
    kk_p = (kh_p @ kh_p.mT).repeat_interleave(rep, 1)
    L_pp = torch.eye(P, device=x_pre.device) + beta_p[..., None] * (kk_p * gam_p * strict_p)
    Linv_beta_p = _unit_tril_inv(L_pp) * beta_p[..., None, :]  # [D, Hv, P, P]
    return {"conv_tail": mixed_p[:, -(K - 1):].contiguous(), "kh_p": kh_p, "gc_p": gc_p,
            "Linv_beta_p": Linv_beta_p, "w_qk": w_qk, "wc_qk": wc_qk, "w": w}


def delta_pattern_suffix_key(la, pre: dict, x_suf: torch.Tensor) -> torch.Tensor:
    """Exact mean normalized ``|A|`` received by the token at ``P`` from the ``S − 1`` positions after it
    (``[D·B, Hv]``), given ``delta_pattern_prefix``'s cached prefix and suffix inputs ``x_suf`` ``[D·B, S, d]``."""
    D, hk, P, dk = pre["kh_p"].shape
    DB, S = x_suf.shape[:2]
    B = DB // D
    hv = la.num_v_heads
    rep = hv // hk
    wc_qk, w = pre["wc_qk"], pre["w"]
    K = wc_qk.shape[-1]
    mixed_s = F.linear(x_suf, pre["w_qk"])  # [DB, S, 2·kd]
    c_s = _conv_eager(mixed_s, wc_qk, pre["conv_tail"])
    q0_s, k0_s = F.silu(c_s).split([la.key_dim, la.key_dim], -1)
    qn_s = _l2(q0_s.view(DB, S, hk, dk))[0]
    if w.B is not None:
        qn_s = torch.einsum("bthk,hke->bthe", qn_s, w.B.float())
    qh_s = (qn_s * dk ** -0.5).transpose(1, 2)  # [DB, Hk, S, dk]
    kh_s = _l2(k0_s.view(DB, S, hk, dk))[0].transpose(1, 2)
    beta_s = (w.beta * torch.sigmoid(F.linear(x_suf, w.b).float())).transpose(1, 2)  # [DB, Hv, S]
    g_s = (-la.A_log.float().exp() * F.softplus(F.linear(x_suf, w.a).float() + la.dt_bias.float())).transpose(1, 2)
    gc_p = pre["gc_p"][:, None].expand(D, B, hv, P).reshape(DB, hv, P)
    gc_s = gc_p[..., -1:] + g_s.cumsum(-1)
    gam_ss, strict_ss = _decay_mask(gc_s, gc_s, 0)
    kk_ss = (kh_s @ kh_s.mT).repeat_interleave(rep, 1)
    L_ss = torch.eye(S, device=x_suf.device) + beta_s[..., None] * (kk_ss * gam_ss * strict_ss)
    Linv_ss = _unit_tril_inv(L_ss)
    W_as = (qh_s[:, :, 1:] @ kh_s.mT).repeat_interleave(rep, 1) * gam_ss[:, :, 1:]  # [DB, Hv, S-1, S]
    M_as = W_as @ Linv_ss
    A_as = M_as * beta_s[:, :, None, :]
    # Multiply directly against [D, H, P, ...] without 128x expansion of kh_p or Linv_beta_p
    kh_p_t = pre["kh_p"].mT  # [D, Hk, dk, P]
    qh_d = qh_s[:, :, 1:].view(D, B, hk, S - 1, dk).transpose(1, 2).reshape(D, hk, B * (S - 1), dk)
    kh_d = kh_s.view(D, B, hk, S, dk).transpose(1, 2).reshape(D, hk, B * S, dk)
    qk_ap = (qh_d @ kh_p_t).view(D, hk, B, S - 1, P).transpose(1, 2).reshape(DB, hk, S - 1, P)
    kk_sp = (kh_d @ kh_p_t).view(D, hk, B, S, P).transpose(1, 2).reshape(DB, hk, S, P)
    gam_sp = (gc_s[..., :, None] - gc_p[..., None, :]).exp()  # [DB, Hv, S, P]
    L_sp = beta_s[..., None] * (kk_sp.repeat_interleave(rep, 1) * gam_sp)
    W_ap = qk_ap.repeat_interleave(rep, 1) * gam_sp[:, :, 1:]
    rhs = (W_ap - M_as @ L_sp).view(D, B, hv, S - 1, P).transpose(1, 2).reshape(D, hv, B * (S - 1), P)
    A_ap = (rhs @ pre["Linv_beta_p"]).view(D, hv, B, S - 1, P).transpose(1, 2).reshape(DB, hv, S - 1, P)
    return (A_as[..., 0].abs() / (A_ap.abs().sum(-1) + A_as.abs().sum(-1)).clamp_min(1e-30)).mean(-1)


def _gated_norm(norm, o):
    """``RMSNormGated``'s norm (before its gate), per head: ``(w · o · r, r)``."""
    r = torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
    return norm.weight.float() * (o * r), r



def _conv(x: torch.Tensor, wc: torch.Tensor) -> torch.Tensor:
    """The causal depthwise convolution over rows (``[b, N, C]``), zero before the first row:
    ``Σ_j wc[:, j] · x[t − K + 1 + j]``, as K shifted products (``F.conv1d`` takes an FFT path on
    CPU that is orders of magnitude slower)."""
    K, N = wc.shape[-1], x.shape[1]
    xp = F.pad(x, (0, 0, K - 1, 0))
    return sum(wc[:, j] * xp[:, j:j + N] for j in range(K))


def _conv_t(g: torch.Tensor, wc: torch.Tensor) -> torch.Tensor:
    """``_conv``'s transpose: ``Σ_j wc[:, j] · g[t + K − 1 − j]``."""
    K, N = wc.shape[-1], g.shape[1]
    gp = F.pad(g, (0, 0, 0, K - 1))
    return sum(wc[:, j] * gp[:, K - 1 - j:K - 1 - j + N] for j in range(K))


def _l2_jvp(dx, x, r):
    return r * (dx - x * r.square() * (x * dx).sum(-1, keepdim=True))


def _delta_core_jvp(m: DeltaNet, dq, dk, dv, db, dg) -> torch.Tensor:
    """The delta rule's map: tangents of the queries and keys (``[b, N, Hk, dk]``, normed, the
    queries scaled), values (``[b, N, Hv, dv]``), β and the cumulative log decay (``[b, N, Hv]``)
    to the output's, ``[b, N, Hv, dv]``, before its norm:

        do = dW U + W L⁻¹ r,   r = dβ (V − C U) + β (dv − dC U),

    with ``dW = (dQ Kᵀ + Q dKᵀ) ⊙ Γ + (Q Kᵀ) ⊙ dΓ``, ``dΓ_ts = Γ_ts (dgc_t − dgc_s)``, and ``dC``
    alike (strictly lower). One pass forward over the chunks: within each, ``Γ``-weighted
    ``C×C`` blocks; before it, the memory ``H_ku`` (fixed) and one tangent state
    ``Σ Γ ((dk_s − dgc_s k_s) u_sᵀ + k_s x_sᵀ)``, which carries the keys' and the decay's moves
    and ``x = L⁻¹ r`` (forward substitution: ``x = tinv (r − β (k ⊙ qd) state)`` per chunk).
    ``neuron_lens.kernels.delta_jvp`` runs the same pass on CUDA."""
    b, N, hv, dvd = dv.shape
    _, tp, dkd = m.q.shape
    n, S = tp // CHUNK, m.s0
    chunks = lambda x: F.pad(x.repeat_interleave(hv // x.shape[2], 2).transpose(1, 2),
                             (0, 0, S, tp - S - N)).unflatten(2, (n, CHUNK))  # [b, Hv, n, C, ·]
    dq, dk, dv, db, dg = chunks(dq), chunks(dk), chunks(dv), chunks(db[..., None]), chunks(dg[..., None])
    q, k, u, vmc, qh, kh = (x.unflatten(1, (n, CHUNK)) for x in (m.q, m.k, m.u, m.vmc, m.qh, m.kh))
    beta = m.beta.view(hv, n, CHUNK, 1)
    dec, qd, kd, cd = _decays(m.gc)
    H = dv.new_zeros(b, hv, dkd, dvd)
    out = []
    for c in range(n):
        qc, kc, uc, d, qdc, kdc = q[:, c], k[:, c], u[:, c], dec[:, c], qd[:, c, :, None], kd[:, c, :, None]
        dqc, dkc, dgc, hku = dq[:, :, c], dk[:, :, c], dg[:, :, c], m.hku[:, c]
        e = dgc - dgc.mT  # dgc_t − dgc_s
        a0 = (torch.einsum("bhcd,hed->bhce", dqc, kc) + torch.einsum("hcd,bhed->bhce", qc, dkc)) * d + e * m.qkd[:, c]
        dk_kt = torch.einsum("bhcd,hed->bhce", dkc, kc)
        a1 = (dk_kt + dk_kt.mT) * d.tril(-1) + e * m.kkd[:, c]
        dcu = (torch.einsum("bhce,hef->bhcf", a1, uc) + torch.einsum("bhcd,hdf->bhcf", dkc * qdc, hku) + dgc * kh[:, c]
               + torch.einsum("hcd,bhdf->bhcf", kc * qdc, H))  # dC U, and C's part of the substitution
        x = torch.einsum("hce,bhef->bhcf", m.tinv[:, c], db[:, :, c] * vmc[:, c] + beta[:, c] * (dv[:, :, c] - dcu))
        out.append(torch.einsum("bhce,hef->bhcf", a0, uc) + torch.einsum("bhcd,hdf->bhcf", dqc * qdc, hku)
                   + dgc * qh[:, c] + torch.einsum("hcd,bhdf->bhcf", qc * qdc, H)
                   + torch.einsum("hce,bhef->bhcf", m.qkd[:, c], x))
        H = cd[:, c, None, None] * H + torch.einsum("bhcd,hcf->bhdf", (dkc - dgc * kc) * kdc, uc) \
            + torch.einsum("hcd,bhcf->bhdf", kc * kdc, x)
    return torch.stack(out, 2).flatten(2, 3)[:, :, S:S + N].transpose(1, 2)


def _delta_core_vjp(m: DeltaNet, go: torch.Tensor):
    """``_delta_core_jvp``'s transpose: the output's cotangents ``[b, N, Hv, dv]`` to the
    queries' and keys' (``[b, N, Hv, dk]``, per value head), values', β's and the cumulative
    decay's. With
    ``gr = L⁻ᵀ Wᵀ go`` and ``gbl = −β gr`` (dC U's cotangent), one pass back over the chunks
    through ``A = Σ_{later} Γ (q_t go_tᵀ + k_t gbl_tᵀ)``, which ``gr`` reads through the keys and
    the keys' cotangent as writers (``gkt``) through the pseudo-values; as readers (``gq`` through
    W, ``gkh`` through C) they need only ``H_ku``. ``dΓ`` gives the decay's,
    ``gq·q + (gkh − gkt)·k``. ``neuron_lens.kernels.delta_vjp`` on CUDA."""
    b, N, hv, dvd = go.shape
    _, tp, dkd = m.q.shape
    n, S = tp // CHUNK, m.s0
    go = F.pad(go.transpose(1, 2), (0, 0, S, tp - S - N)).unflatten(2, (n, CHUNK))  # [b, Hv, n, C, dv]
    valid = torch.zeros(tp, 1, device=go.device)
    valid[S:S + N] = 1
    valid = valid.view(n, CHUNK, 1)
    q, k, u, vmc = (x.unflatten(1, (n, CHUNK)) for x in (m.q, m.k, m.u, m.vmc))
    beta = m.beta.view(hv, n, CHUNK, 1)
    dec, qd, kd, cd = _decays(m.gc)
    A = go.new_zeros(b, hv, dkd, dvd)
    grads = [None] * n
    for c in reversed(range(n)):
        qc, kc, uc, d, qdc, kdc, goc = q[:, c], k[:, c], u[:, c], dec[:, c], qd[:, c, :, None], kd[:, c, :, None], go[:, :, c]
        rhs = torch.einsum("hts,bhtf->bhsf", m.qkd[:, c], goc) \
            + torch.einsum("hsd,bhdf->bhsf", kc * kdc, A)
        gr = torch.einsum("hts,bhtf->bhsf", m.tinv[:, c], rhs) * valid[c]  # Tᵀ rhs
        gbl = -beta[:, c] * gr
        p, pb = torch.einsum("bhtf,hsf->bhts", goc, uc) * d, torch.einsum("bhtf,hsf->bhts", gbl, uc) * d.tril(-1)
        gq = torch.einsum("bhts,hsd->bhtd", p, kc) + torch.einsum("bhtf,hdf->bhtd", goc * qdc, m.hku[:, c])
        gkh = torch.einsum("bhts,hsd->bhtd", pb, kc) + torch.einsum("bhtf,hdf->bhtd", gbl * qdc, m.hku[:, c])
        gkt = torch.einsum("bhts,htd->bhsd", p, qc) + torch.einsum("bhts,htd->bhsd", pb, kc) \
            + torch.einsum("hsf,bhdf->bhsd", uc * kdc, A)
        grads[c] = (gq, gkh + gkt, (gq * qc).sum(-1) + ((gkh - gkt) * kc).sum(-1), beta[:, c] * gr,
                    (gr * vmc[:, c]).sum(-1))
        A = cd[:, c, None, None] * A + torch.einsum("htd,bhtf->bhdf", qc * qdc, goc) \
            + torch.einsum("htd,bhtf->bhdf", kc * qdc, gbl)
    rows = lambda i: torch.stack([g[i] for g in grads], 2).flatten(2, 3)[:, :, S:S + N].transpose(1, 2)
    return rows(0), rows(1), rows(3), rows(4), rows(2)


def _delta_jvp(m: DeltaNet, xn: torch.Tensor, fp8_w: dict | None = None, seed: torch.Tensor | None = None,
               c: torch.Tensor | None = None) -> torch.Tensor:
    """Tangents at the mixer's (normed) input to tangents at its output, ``[b, N, d]`` fp32. Where ``a`` and ``b``
    read the input norm's true derivative (``m.rx``), ``c`` carries ``x · dx / d`` (or, if omitted, the last channel
    of ``xn``). With ``fp8_w`` (``quantize_mix_fp8``), the input, gate and output projections run as SR-FP8 products."""
    dt = m.w_qkv.dtype
    if m.rx is not None and c is None:
        xn, c = xn[..., :-1], xn[..., -1:].float()  # [b, N, 1]
    b, N, _ = xn.shape
    hv, dv = m.u.shape[0], m.u.shape[-1]
    hk, dk = m.q0.shape[1:]
    if fp8_w is not None:
        x8, sx = kernels.sr_fp8_quant(xn, seed)
        mixed, z = _lin8(x8, sx, fp8_w["w_qkv"], dt), _lin8(x8, sx, fp8_w["w_z"], dt)
    else:
        mixed, z = F.linear(xn, m.w_qkv), F.linear(xn, m.w_z)
    cuda = kernels is not None and xn.is_cuda and kernels.supports(dk, dv)
    if cuda:  # the convolution and L2 norms in one kernel
        dq, dkk, dvv = kernels.delta_conv_in(m, mixed)
    else:
        dc = _conv(mixed.float(), m.wc) * m.sc  # [b, N, C] (identity rule)
        dq0, dk0, dvv = dc.split([hk * dk, hk * dk, hv * dv], -1)
        dq = _l2_jvp(dq0.view(b, N, hk, dk), m.q0, m.rq0) * dk ** -0.5
        dkk = _l2_jvp(dk0.view(b, N, hk, dk), m.k0, m.rk0)
    if m.B is not None:
        dq = torch.einsum("bnhk,hke->bnhe", dq, m.B).contiguous()
    lb = F.linear(xn, m.w_b).float()
    la = F.linear(xn, m.w_a).float()
    zf = z.float().view(b, N, hv, dv)
    if c is not None:
        lb, la = lb - c * m.bu, la - c * m.au
        if m.zu is not None:
            zf = zf - c[..., None] * m.zu
    db = m.db * lb  # [b, N, Hv]
    dg = (m.dga * la).cumsum(1)
    do = (kernels.delta_jvp if cuda else _delta_core_jvp)(m, dq, dkk, dvv.view(b, N, hv, dv), db, dg)
    do = do - (m.oh * do).mean(-1, keepdim=True) * m.oh  # o_norm's true derivative
    dy = do * m.zo + zf * m.zg  # the output norm and gate
    return _lin(dy.reshape(b, N, -1).to(dt), m.w_out, None if fp8_w is None else fp8_w["w_out"], seed).float()


def _delta_vjp(m: DeltaNet, G: torch.Tensor, fp8_w: dict | None = None, seed: torch.Tensor | None = None,
               split_rx: bool = False):
    """Cotangents at the mixer's output to cotangents at its (normed) input (FP8 products as ``_delta_jvp``'s);
    where ``m.rx``, returns ``(gx, e)`` when ``split_rx=True`` else concatenated ``[b, N, d+1]``."""
    dt = m.w_qkv.dtype
    b, N, _ = G.shape
    hv, dv = m.u.shape[0], m.u.shape[-1]
    hk, dk = m.q0.shape[1:]
    w8 = (lambda name: None if fp8_w is None else fp8_w[name])
    gy = _lin(G.to(dt), m.w_out.T, w8("w_out_t"), seed).view(b, N, hv, dv)
    gz = gy * m.zg
    gx = _lin(gz.reshape(b, N, -1).to(dt), m.w_z.T, w8("w_z_t"), seed).float()
    go = gy * m.zo
    go = go - (m.oh * go).mean(-1, keepdim=True) * m.oh  # o_norm's true derivative
    cuda = kernels is not None and G.is_cuda and kernels.supports(dk, dv)
    gdq, gdk, gdv, gbeta, gdgc = (kernels.delta_vjp if cuda else _delta_core_vjp)(m, go)
    if m.B is not None:
        gdq = torch.einsum("bnhre,hke->bnhrk", gdq.unflatten(2, (hk, hv // hk)), m.B).flatten(2, 3).contiguous()
    gdg = gdgc.flip(1).cumsum(1).flip(1)
    gb, ga = gbeta * m.db, gdg * m.dga
    gx = gx + (gb.to(dt) @ m.w_b + ga.to(dt) @ m.w_a).float()
    e = None
    if m.rx is not None:
        e = -((gb * m.bu).sum(-1) + (ga * m.au).sum(-1))[..., None]  # [b, N, 1]
        if m.zu is not None:
            e = e - (gz * m.zu).sum((-2, -1))[..., None]
    if cuda:  # the L2 norms and the convolution in one kernel
        gx = gx + _lin(kernels.delta_conv_out(m, gdq, gdk, gdv, dt), m.w_qkv.T, w8("w_qkv_t"), seed).float()
    else:
        unheads = lambda x: x.unflatten(2, (hk, hv // hk)).sum(3)  # value heads → their key head
        gq0 = _l2_jvp(unheads(gdq) * dk ** -0.5, m.q0, m.rq0).reshape(b, N, -1)
        gk0 = _l2_jvp(unheads(gdk), m.k0, m.rk0).reshape(b, N, -1)
        gc = torch.cat((gq0, gk0, gdv.reshape(b, N, -1)), -1) * m.sc
        gx = gx + _lin(_conv_t(gc, m.wc).to(dt), m.w_qkv.T, w8("w_qkv_t"), seed).float()
    if split_rx:
        return gx, e
    return gx if e is None else torch.cat((gx, e), -1)


# --------------------------------------------------------------------------------- the MLPs

