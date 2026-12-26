"""Triton kernels for the layer maps' hot spots on CUDA: Gated DeltaNet's derivative (its delta
rule, and the convolution with the L2 norms around it), the parts of DeltaNet's mixing matrix the catalog
builds (its convolution, ``L`` and ``W``, and the inverse of ``L``), the sparse MLP's experts (the first
product, gathering its rows, and the sum over each row's experts), the dense MLP's contraction (bf16 and
stochastic-rounded FP8), fused bf16 activation histograms, and the QK neurons' delta rule a position at a time
(``delta_sides``, with ``qk_neurons._rule`` its reference).

DeltaNet: ``delta_jvp`` and ``delta_vjp`` run
``layers._delta_core_jvp`` and ``layers._delta_core_vjp`` (the reference, and the path off CUDA).
The map walks the chunks forward, one program per tangent copy, value head and block of value
features, its state in registers; the transpose walks them back for ``gr`` (``_vjp_r``), then takes the
queries' and keys' cotangents chunk by chunk in parallel (``_vjp_k``). The document's
constants are shared by every tangent copy, so they mostly come from L2. Products take TF32, as
``02_fit.py`` sets for torch's.

Tangents arrive in the layout the projections give, ``[b, N, H, ·]`` at valid rows, and leave the
same way; a chunk's rows before the first valid one or past the last load as zeros.

Kernels called inside ``transport``'s compiled steps are registered with ``torch.library.custom_op``,
so the steps compile without graph breaks."""
import math

import torch
import triton
import triton.language as tl

# the experts' first product: rows, columns and inner block, num_warps, num_stages (jvp, vjp)
MOE = {"jvp": (64, 256, 64, 8, 3), "vjp": (128, 256, 64, 8, 4)}
# per DeltaNet kernel: key and value feature blocks, num_warps, num_stages (tuned on an H100; a
# register cap, maxnreg, only slowed them)
CONFIG = {"jvp": (32, 128, 4, 1), "vjp_r": (128, 128, 8, 2), "vjp_k": (64, 64, 4, 1)}
VJPK_COPIES = 16  # tangent copies per program in the chunk-parallel ``_vjp_k``
# the convolution kernels: rows per program, num_warps, tangent copies per program
CONV = {"in": (16, 4, 8), "out": (16, 4, 16)}


# ------------------------------------------------------------ fast unit lower-triangular inverse

@triton.jit
def _tril_inv_16(L_ptr, out_ptr, stride_m, stride_r, T, NB, C: tl.constexpr):
    """Exact fp32 inverse of each ``C × C`` (``C=16``) diagonal block of a unit lower-triangular
    matrix ``L`` ``[M, T, T]``, entirely in registers (one CTA per ``(m, blk)``)."""
    pid = tl.program_id(0)
    m = pid // NB
    blk = pid % NB
    oc = tl.arange(0, C)
    r = blk * C + oc
    in_b = (r[:, None] < T) & (r[None, :] < T)
    base = m.to(tl.int64) * stride_m + r[:, None] * stride_r + r[None, :]
    L = tl.load(L_ptr + base, mask=in_b, other=0.0).to(tl.float32)
    L = tl.where(oc[:, None] > oc[None, :], L, tl.where(oc[:, None] == oc[None, :], 1.0, 0.0))
    inv = tl.where(oc[:, None] == oc[None, :], 1.0, 0.0)
    for i in tl.static_range(1, C):
        l_i = tl.sum(tl.where((oc[:, None] == i) & (oc[None, :] < i), L, 0.0), axis=0)
        row_i = -tl.sum(l_i[:, None] * inv, axis=0)
        row_i = tl.where(oc == i, 1.0, row_i)
        inv = tl.where(oc[:, None] == i, row_i[None, :], inv)
    tl.store(out_ptr + base, inv, mask=in_b)


def unit_tril_inv(L: torch.Tensor) -> torch.Tensor:
    """Invert batched unit lower-triangular matrices ``L`` ``[..., T, T]`` on CUDA: exact ``16 × 16``
    diagonal inverses in registers, then block doubling (``L⁻¹ = [[A11, 0], [-A22 L21 A11, A22]]``)
    with full fp32 products whatever the caller's matmul precision (the stages set TF32), as
    ``torch.linalg.solve_triangular`` computes."""
    shape = L.shape
    T = shape[-1]
    if T <= 1:
        return torch.ones_like(L) if T == 1 else L.clone()
    Lc = L.contiguous().view(-1, T, T)
    M = Lc.shape[0]
    C = 16
    nb = (T + C - 1) // C
    out = torch.zeros_like(Lc)
    _tril_inv_16[(M * nb,)](Lc, out, T * T, T, T, nb, C=C, num_warps=2)
    was = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        s = C
        while s < T:
            n_pairs = T // (2 * s)
            if n_pairs > 0:
                # Zero-copy 4D strided views of all full (2k, 2k+1) block pairs: [M, n_pairs, s, s]
                st = (T * T, 2 * s * (T + 1), T, 1)
                A11 = out.as_strided((M, n_pairs, s, s), st, 0)
                A22 = out.as_strided((M, n_pairs, s, s), st, s * (T + 1))
                L21 = Lc.as_strided((M, n_pairs, s, s), st, s * T)
                out21 = out.as_strided((M, n_pairs, s, s), st, s * T)
                out21.copy_(-(A22 @ (L21 @ A11)))
            rem0 = n_pairs * 2 * s
            rem1 = rem0 + s
            if rem1 < T:
                A11 = out[:, rem0:rem1, rem0:rem1]
                A22 = out[:, rem1:T, rem1:T]
                L21 = Lc[:, rem1:T, rem0:rem1]
                out[:, rem1:T, rem0:rem1] = -(A22 @ (L21 @ A11))
            s *= 2
    finally:
        torch.set_float32_matmul_precision(was)
    return out.view(shape)


@triton.jit
def _causal_conv1d_ntc(x_ptr, tail_ptr, wc_ptr, out_ptr, B, T, C, TAIL_REP,
                       K: tl.constexpr, HAS_TAIL: tl.constexpr,
                       BT: tl.constexpr, BC: tl.constexpr):
    """Causal depthwise 1D conv on ``[B, T, C]`` -> fp32 ``[B, T, C]``, with optional ``tail`` ``[B // TAIL_REP, K-1, C]``."""
    i_t, i_c, i_b = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
    c = (i_c * BC + tl.arange(0, BC)).to(tl.int64)
    tm, cm = t < T, c < C
    acc = tl.zeros([BT, BC], dtype=tl.float32)
    tb = i_b // TAIL_REP
    for j in tl.static_range(K):
        w = tl.load(wc_ptr + c * K + j, mask=cm, other=0.0).to(tl.float32)
        src = t - (K - 1) + j
        in_x = (src >= 0) & (src < T) & tm
        xv = tl.load(x_ptr + (i_b * T + src[:, None]) * C + c[None, :],
                     mask=in_x[:, None] & cm[None, :], other=0.0).to(tl.float32)
        if HAS_TAIL:
            in_tail = (src < 0) & tm
            tsrc = src + (K - 1)
            tv = tl.load(tail_ptr + (tb * (K - 1) + tsrc[:, None]) * C + c[None, :],
                         mask=in_tail[:, None] & cm[None, :], other=0.0).to(tl.float32)
            xv = tl.where(in_tail[:, None], tv, xv)
        acc += xv * w[None, :]
    tl.store(out_ptr + (i_b * T + t[:, None]) * C + c[None, :], acc, mask=tm[:, None] & cm[None, :])


def causal_conv1d_ntc(x: torch.Tensor, wc: torch.Tensor, tail: torch.Tensor | None = None) -> torch.Tensor:
    """Fast CUDA causal depthwise conv on ``x`` ``[B, T, C]`` with weights ``wc`` ``[C, K]``, returning fp32.
    ``tail`` may have batch ``B`` or ``D`` dividing ``B`` (document-major broadcast without copying)."""
    xc = x.contiguous()
    B, T, C = xc.shape
    K = wc.shape[-1]
    out = torch.empty(B, T, C, device=xc.device, dtype=torch.float32)
    tc = xc if tail is None else tail.contiguous()
    tail_rep = 1 if tail is None else B // tc.shape[0]
    BT, BC = 32, 64
    _causal_conv1d_ntc[(triton.cdiv(T, BT), triton.cdiv(C, BC), B)](
        xc, tc, wc.contiguous(), out, B, T, C, tail_rep, K=K, HAS_TAIL=(tail is not None), BT=BT, BC=BC, num_warps=4)
    return out


@triton.jit
def _delta_lw(qk_ptr, kk_ptr, gc_ptr, beta_ptr, L_ptr, W_ptr,
              T, HK: tl.constexpr, HV: tl.constexpr, REP: tl.constexpr,
              BT: tl.constexpr, BS: tl.constexpr):
    """Build ``L`` (fp32) and ``W = qk * gam`` (``W_ptr`` dtype) ``[B, HV, T, T]`` in one pass
    from ``HK``-head ``qk``, ``kk`` ``[B, HK, T, T]`` and ``HV``-head ``gc``, ``beta`` ``[B, HV, T]``."""
    i_s, i_t, bhv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    t = i_t * BT + tl.arange(0, BT)
    s = i_s * BS + tl.arange(0, BS)
    tm, sm = t < T, s < T
    in_b = tm[:, None] & sm[None, :]
    out_off = bhv.to(tl.int64) * T * T + t[:, None] * T + s[None, :]
    if i_s * BS > (i_t + 1) * BT - 1:
        z = tl.zeros([BT, BS], dtype=tl.float32)
        tl.store(L_ptr + out_off, z, mask=in_b)
        tl.store(W_ptr + out_off, z.to(W_ptr.dtype.element_ty), mask=in_b)
        return
    b = bhv // HV
    hv = bhv % HV
    bhk = b * HK + (hv // REP)
    gc_t = tl.load(gc_ptr + bhv * T + t, mask=tm, other=0.0).to(tl.float32)
    beta_t = tl.load(beta_ptr + bhv * T + t, mask=tm, other=0.0).to(tl.float32)
    gc_s = tl.load(gc_ptr + bhv * T + s, mask=sm, other=0.0).to(tl.float32)
    causal = (s[None, :] <= t[:, None]) & in_b
    strict = (s[None, :] < t[:, None]) & in_b
    diag = (s[None, :] == t[:, None]) & in_b
    diff = tl.where(causal, gc_t[:, None] - gc_s[None, :], -1e9)
    gam = tl.where(causal, tl.exp(diff), 0.0)
    in_off = bhk.to(tl.int64) * T * T + t[:, None] * T + s[None, :]
    qk = tl.load(qk_ptr + in_off, mask=causal, other=0.0).to(tl.float32)
    kk = tl.load(kk_ptr + in_off, mask=strict, other=0.0).to(tl.float32)
    W_val = qk * gam
    L_val = tl.where(diag, 1.0, tl.where(strict, beta_t[:, None] * kk * gam, 0.0))
    tl.store(L_ptr + out_off, L_val, mask=in_b)
    tl.store(W_ptr + out_off, W_val.to(W_ptr.dtype.element_ty), mask=in_b)


def delta_lw(qk_k: torch.Tensor, kk_k: torch.Tensor, gc: torch.Tensor, beta: torch.Tensor,
             w_dtype: torch.dtype | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused CUDA builder for DeltaNet's ``L`` (fp32) and ``W = (qk * gam)`` (``w_dtype`` or ``qk_k.dtype``),
    reading ``Hk``-head ``qk_k, kk_k`` ``[B, Hk, T, T]`` without ``repeat_interleave``."""
    B, hk, T, _ = qk_k.shape
    hv = gc.shape[1]
    L = torch.empty(B, hv, T, T, device=qk_k.device, dtype=torch.float32)
    W = torch.empty(B, hv, T, T, device=qk_k.device, dtype=qk_k.dtype if w_dtype is None else w_dtype)
    BT, BS = 32, 64
    _delta_lw[(triton.cdiv(T, BS), triton.cdiv(T, BT), B * hv)](
        qk_k.contiguous(), kk_k.contiguous(), gc.contiguous(), beta.contiguous(), L, W,
        T, HK=hk, HV=hv, REP=hv // hk, BT=BT, BS=BS, num_warps=4)
    return L, W


# ------------------------------------------------- Gated DeltaNet: the derivative of the delta rule

@triton.jit
def _jvp(q, k, u, vmc, beta, gc, hku, tinv, qkd, kkd, qh, kh, dq, dk, dv, db, dg, out,
         sqb, sqn, sqh, skb, skn, skh, svb, svn, svh, sbb, sbn, sgb, sgn, sob, son, soh,
         S, N, HV: tl.constexpr, REP: tl.constexpr, NT: tl.constexpr, C: tl.constexpr,
         DK: tl.constexpr, DV: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr):
    i_v, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // HV, i_bh % HV
    i_hk = i_h // REP
    NK: tl.constexpr = DK // BK
    TP: tl.constexpr = NT * C
    oc = tl.arange(0, C)
    obk = tl.arange(0, BK)
    ov = i_v * BV + tl.arange(0, BV)
    lower = oc[:, None] >= oc[None, :]
    strict = oc[:, None] > oc[None, :]
    # the tangent state, Σ Γ ((dk − dgc k) uᵀ + k xᵀ), by blocks of key features
    h0 = tl.zeros([BK, BV], dtype=tl.float32)
    if NK > 1:
        h1 = tl.zeros([BK, BV], dtype=tl.float32)
    if NK > 2:
        h2 = tl.zeros([BK, BV], dtype=tl.float32)
    if NK > 3:
        h3 = tl.zeros([BK, BV], dtype=tl.float32)
    for c in range(NT):
        t = c * C + oc
        r = t - S
        ok = (r >= 0) & (r < N)
        g = tl.load(gc + i_h * TP + t)
        g_end = tl.load(gc + i_h * TP + c * C + C - 1)
        g_prev = tl.load(gc + i_h * TP + c * C - 1, mask=c > 0, other=0.)
        qd = tl.exp(g - g_prev)
        kd = tl.exp(g_end - g)
        cd = tl.exp(g_end - g_prev)
        dec = tl.exp(tl.where(lower, g[:, None] - g[None, :], float("-inf")))
        dgv = tl.load(dg + i_b * sgb + r * sgn + i_h, mask=ok, other=0.)
        dbv = tl.load(db + i_b * sbb + r * sbn + i_h, mask=ok, other=0.)
        a0 = tl.zeros([C, C], dtype=tl.float32)
        a1 = tl.zeros([C, C], dtype=tl.float32)
        o = tl.zeros([C, BV], dtype=tl.float32)
        dcu = tl.zeros([C, BV], dtype=tl.float32)
        for kb in tl.static_range(NK):
            ck = kb * BK + obk
            qq = tl.load(q + (i_h * TP + t[:, None]) * DK + ck[None, :])
            kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :])
            dqq = tl.load(dq + i_b * sqb + r[:, None] * sqn + i_hk * sqh + ck[None, :], mask=ok[:, None], other=0.)
            dkk = tl.load(dk + i_b * skb + r[:, None] * skn + i_hk * skh + ck[None, :], mask=ok[:, None], other=0.)
            a0 += tl.dot(dqq, tl.trans(kk)) + tl.dot(qq, tl.trans(dkk))
            dk_kt = tl.dot(dkk, tl.trans(kk))
            a1 += dk_kt + tl.trans(dk_kt)
            hs = tl.load(hku + ((i_h * NT + c) * DK + ck[:, None]) * DV + ov[None, :])
            o += tl.dot(dqq * qd[:, None], hs)
            dcu += tl.dot(dkk * qd[:, None], hs)
            if kb == 0:
                hb = h0
            elif kb == 1:
                hb = h1
            elif kb == 2:
                hb = h2
            else:
                hb = h3
            o += tl.dot(qq * qd[:, None], hb)
            dcu += tl.dot(kk * qd[:, None], hb)
        sq = (i_h * NT + c) * C * C + oc[:, None] * C + oc[None, :]
        e = dgv[:, None] - dgv[None, :]  # the decay's move, Γ_ts (dgc_t − dgc_s)
        qk = tl.load(qkd + sq)
        a0 = a0 * dec + e * qk
        a1 = tl.where(strict, a1 * dec, 0.) + e * tl.load(kkd + sq)
        fv = (i_h * TP + t[:, None]) * DV + ov[None, :]
        uu = tl.load(u + fv)
        o += dgv[:, None] * tl.load(qh + fv) + tl.dot(a0, uu)
        dcu += dgv[:, None] * tl.load(kh + fv) + tl.dot(a1, uu)
        dvv = tl.load(dv + i_b * svb + r[:, None] * svn + i_h * svh + ov[None, :], mask=ok[:, None], other=0.)
        bt = tl.load(beta + i_h * TP + t)
        x = tl.dot(tl.load(tinv + sq), dbv[:, None] * tl.load(vmc + fv) + bt[:, None] * (dvv - dcu))
        o += tl.dot(qk, x)
        tl.store(out + i_b * sob + r[:, None] * son + i_h * soh + ov[None, :], o, mask=ok[:, None])
        for kb in tl.static_range(NK):
            ck = kb * BK + obk
            kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :]) * kd[:, None]
            dkk = tl.load(dk + i_b * skb + r[:, None] * skn + i_hk * skh + ck[None, :], mask=ok[:, None], other=0.)
            upd = tl.dot(tl.trans(dkk * kd[:, None] - dgv[:, None] * kk), uu) + tl.dot(tl.trans(kk), x)
            if kb == 0:
                h0 = h0 * cd + upd
            elif kb == 1:
                h1 = h1 * cd + upd
            elif kb == 2:
                h2 = h2 * cd + upd
            else:
                h3 = h3 * cd + upd


@triton.jit
def _vjp_r(q, k, u, vmc, beta, gc, tinv, qkd, go, gdv, gbp, gks,
           sgb, sgn, sgh, sdb, sdn, sdh, spv, spb, spn, ssv, ssb, ssn, ssh,
           S, N, HV: tl.constexpr, NT: tl.constexpr, C: tl.constexpr,
           DK: tl.constexpr, DV: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr):
    """``gr = L⁻ᵀ Wᵀ go``, back over the chunks: stores ``β gr`` (the values' cotangent), this
    value block's part of β's, ``gr · (V − C U)``, and its part of the keys' cotangent through the
    state, ``(u ⊙ kd) Aᵀ``, into ``gks[i_v]``."""
    i_v, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // HV, i_bh % HV
    NK: tl.constexpr = DK // BK
    TP: tl.constexpr = NT * C
    oc = tl.arange(0, C)
    obk = tl.arange(0, BK)
    ov = i_v * BV + tl.arange(0, BV)
    # A = Σ_{later} Γ (q goᵀ + k gblᵀ), by blocks of key features
    a0 = tl.zeros([BK, BV], dtype=tl.float32)
    if NK > 1:
        a1 = tl.zeros([BK, BV], dtype=tl.float32)
    if NK > 2:
        a2 = tl.zeros([BK, BV], dtype=tl.float32)
    if NK > 3:
        a3 = tl.zeros([BK, BV], dtype=tl.float32)
    for i in range(NT):
        c = NT - 1 - i
        t = c * C + oc
        r = t - S
        ok = (r >= 0) & (r < N)
        g = tl.load(gc + i_h * TP + t)
        g_end = tl.load(gc + i_h * TP + c * C + C - 1)
        g_prev = tl.load(gc + i_h * TP + c * C - 1, mask=c > 0, other=0.)
        qd = tl.exp(g - g_prev)
        kd = tl.exp(g_end - g)
        cd = tl.exp(g_end - g_prev)
        goc = tl.load(go + i_b * sgb + r[:, None] * sgn + i_h * sgh + ov[None, :], mask=ok[:, None], other=0.)
        sq = (i_h * NT + c) * C * C + oc[:, None] * C + oc[None, :]
        rhs = tl.dot(tl.trans(tl.load(qkd + sq)), goc)
        fv = (i_h * TP + t[:, None]) * DV + ov[None, :]
        uu = tl.load(u + fv) * kd[:, None]
        for kb in tl.static_range(NK):
            ck = kb * BK + obk
            kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :]) * kd[:, None]
            if kb == 0:
                ab = a0
            elif kb == 1:
                ab = a1
            elif kb == 2:
                ab = a2
            else:
                ab = a3
            rhs = tl.dot(kk, ab, rhs)
            gs = gks + i_v * ssv + i_b * ssb + r[:, None] * ssn + i_h * ssh + ck[None, :]
            tl.store(gs, tl.dot(uu, tl.trans(ab)), mask=ok[:, None])
        x = tl.where(ok[:, None], tl.dot(tl.trans(tl.load(tinv + sq)), rhs), 0.)
        bt = tl.load(beta + i_h * TP + t)
        tl.store(gdv + i_b * sdb + r[:, None] * sdn + i_h * sdh + ov[None, :], bt[:, None] * x, mask=ok[:, None])
        tl.store(gbp + i_v * spv + i_b * spb + r * spn + i_h, tl.sum(x * tl.load(vmc + fv), 1), mask=ok)
        xb = bt[:, None] * x
        for kb in tl.static_range(NK):
            ck = kb * BK + obk
            qq = tl.load(q + (i_h * TP + t[:, None]) * DK + ck[None, :]) * qd[:, None]
            kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :]) * qd[:, None]
            upd = tl.dot(tl.trans(kk), -xb, tl.dot(tl.trans(qq), goc))
            if kb == 0:
                a0 = a0 * cd + upd
            elif kb == 1:
                a1 = a1 * cd + upd
            elif kb == 2:
                a2 = a2 * cd + upd
            else:
                a3 = a3 * cd + upd


@triton.jit
def _vjp_k(q, k, u, gc, hku, go, gdv, gks, gq, gk, gcp,
           sgb, sgn, sgh, sdb, sdn, sdh, ssb, ssn, ssh, sqb, sqn, sqh, spk, spb, spn,
           S, N, HV: tl.constexpr, NT: tl.constexpr, C: tl.constexpr,
           DK: tl.constexpr, DV: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
           B, CB: tl.constexpr):
    """One chunk's cotangents of the queries (``gq``, through W) and keys (through C as readers,
    ``gkh``; as writers, ``gkt``, with ``_vjp_r``'s state term) on a block of key features, per
    value head (adding into key heads in the kernel, with atomics, was slower), and this block's
    part of the cumulative decay's."""
    i_k, c, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_bb, i_h = i_bh // HV, i_bh % HV
    TP: tl.constexpr = NT * C
    oc = tl.arange(0, C)
    obv = tl.arange(0, BV)
    ck = i_k * BK + tl.arange(0, BK)
    t = c * C + oc
    r = t - S
    ok = (r >= 0) & (r < N)
    g = tl.load(gc + i_h * TP + t)
    g_prev = tl.load(gc + i_h * TP + c * C - 1, mask=c > 0, other=0.)
    qd = tl.exp(g - g_prev)
    dec = tl.exp(tl.where(oc[:, None] >= oc[None, :], g[:, None] - g[None, :], float("-inf")))
    qq = tl.load(q + (i_h * TP + t[:, None]) * DK + ck[None, :])
    kk = tl.load(k + (i_h * TP + t[:, None]) * DK + ck[None, :])
    for i_b in range(i_bb * CB, tl.minimum(i_bb * CB + CB, B)):  # CB copies: the chunk's constants stay in L1
        p = tl.zeros([C, C], dtype=tl.float32)
        pb = tl.zeros([C, C], dtype=tl.float32)
        gqc = tl.zeros([C, BK], dtype=tl.float32)
        gkh = tl.zeros([C, BK], dtype=tl.float32)
        for vb in tl.static_range(DV // BV):
            cv = vb * BV + obv
            goc = tl.load(go + i_b * sgb + r[:, None] * sgn + i_h * sgh + cv[None, :], mask=ok[:, None], other=0.)
            gbl = -tl.load(gdv + i_b * sdb + r[:, None] * sdn + i_h * sdh + cv[None, :], mask=ok[:, None], other=0.)
            uu = tl.load(u + (i_h * TP + t[:, None]) * DV + cv[None, :])
            hs = tl.load(hku + ((i_h * NT + c) * DK + ck[None, :]) * DV + cv[:, None])  # [BV, BK]
            p = tl.dot(goc, tl.trans(uu), p)
            pb = tl.dot(gbl, tl.trans(uu), pb)
            gqc = tl.dot(goc * qd[:, None], hs, gqc)
            gkh = tl.dot(gbl * qd[:, None], hs, gkh)
        p = p * dec
        pb = tl.where(oc[:, None] > oc[None, :], pb * dec, 0.)
        gqc = tl.dot(p, kk, gqc)
        gkh = tl.dot(pb, kk, gkh)
        gkt = tl.load(gks + i_b * ssb + r[:, None] * ssn + i_h * ssh + ck[None, :], mask=ok[:, None], other=0.)
        gkt = tl.dot(tl.trans(pb), kk, tl.dot(tl.trans(p), qq, gkt))
        rows = i_b * sqb + r[:, None] * sqn + i_h * sqh + ck[None, :]
        tl.store(gq + rows, gqc, mask=ok[:, None])
        tl.store(gk + rows, gkh + gkt, mask=ok[:, None])
        tl.store(gcp + i_k * spk + i_b * spb + r * spn + i_h, tl.sum(gqc * qq + (gkh - gkt) * kk, 1), mask=ok)


@triton.jit
def _conv_rows(x, wc, sc, i_b, t, ch, okc, N, CH: tl.constexpr, K: tl.constexpr):
    """The causal convolution of rows ``t`` on channels ``ch``, times σ: ``[len(t), len(ch)]`` fp32."""
    acc = tl.zeros([t.shape[0], ch.shape[0]], dtype=tl.float32)
    for j in tl.static_range(K):
        src = t - (K - 1) + j
        xs = tl.load(x + (i_b * N + src[:, None]) * CH + ch[None, :],
                     mask=((src >= 0) & (src < N))[:, None] & okc[None, :], other=0.)
        acc += xs.to(tl.float32) * tl.load(wc + ch * K + j, mask=okc, other=0.)[None, :]
    return acc * tl.load(sc + t[:, None] * CH + ch[None, :], mask=(t < N)[:, None] & okc[None, :], other=0.)


@triton.jit
def _l2(g, x0, r):
    """An L2 norm's derivative (symmetric, so its own transpose) on rows: ``r (g − x0 r² (x0·g))``."""
    return r * (g - x0 * r * r * tl.sum(x0 * g, 1)[:, None])


@triton.jit
def _conv_in(x, wc, sc, q0, rq0, k0, rk0, oq, okk, ov, N, SCALE: tl.constexpr, CH: tl.constexpr, HK: tl.constexpr,
             HV: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, PK: tl.constexpr, PV: tl.constexpr,
             K: tl.constexpr, BT: tl.constexpr, B, CB: tl.constexpr):
    """DeltaNet's convolution of the projected tangents ``x`` (``[b, N, CH]``), times σ (identity
    rule), on one head's channels for ``BT`` rows; the queries' and keys' heads then through their
    L2 norm's derivative (the queries scaled)."""
    i_t, i_c, i_bb = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    t = i_t * BT + tl.arange(0, BT)
    okr = (t < N)[:, None]
    for i_b in range(i_bb * CB, tl.minimum(i_bb * CB + CB, B)):  # CB copies: the factors stay in L1
        if i_c < 2 * HK:
            h = i_c % HK
            od = tl.arange(0, PK)
            okd = od < DK
            m = okr & okd[None, :]
            g = _conv_rows(x, wc, sc, i_b, t, i_c * DK + od, okd, N, CH, K)
            rows = (t[:, None] * HK + h) * DK + od[None, :]
            out = ((i_b * N + t[:, None]) * HK + h) * DK + od[None, :]
            if i_c < HK:
                y = _l2(g, tl.load(q0 + rows, mask=m, other=0.), tl.load(rq0 + t * HK + h, mask=t < N, other=0.)[:, None])
                tl.store(oq + out, y * SCALE, mask=m)
            else:
                y = _l2(g, tl.load(k0 + rows, mask=m, other=0.), tl.load(rk0 + t * HK + h, mask=t < N, other=0.)[:, None])
                tl.store(okk + out, y, mask=m)
        else:  # (names apart from the branch above: dk and dv tiles may differ in shape)
            hv_ = i_c - 2 * HK
            odv = tl.arange(0, PV)
            okdv = odv < DV
            mv = okr & okdv[None, :]
            gv_ = _conv_rows(x, wc, sc, i_b, t, 2 * HK * DK + hv_ * DV + odv, okdv, N, CH, K)
            tl.store(ov + ((i_b * N + t[:, None]) * HV + hv_) * DV + odv[None, :], gv_, mask=mv)


@triton.jit
def _conv_out(gq, gk, gv, wc, sc, q0, rq0, k0, rk0, out, N, SCALE: tl.constexpr, CH: tl.constexpr, HK: tl.constexpr,
              HV: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, PK: tl.constexpr, PV: tl.constexpr,
              K: tl.constexpr, BT: tl.constexpr, B, CB: tl.constexpr):
    """``_conv_in``'s transpose, from the queries', keys' (per value head, summed into their key
    head here) and values' cotangents to the projection's, in ``out``'s dtype."""
    i_t, i_c, i_bb = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    REP: tl.constexpr = HV // HK
    t = i_t * BT + tl.arange(0, BT)
    for i_b in range(i_bb * CB, tl.minimum(i_bb * CB + CB, B)):  # CB copies: the factors stay in L1
        if i_c < 2 * HK:
            h = i_c % HK
            od = tl.arange(0, PK)
            okd = od < DK
            ch = i_c * DK + od
            acc = tl.zeros([BT, PK], dtype=tl.float32)
            for j in tl.static_range(K):
                src = t + (K - 1) - j
                oks = (src < N)[:, None] & okd[None, :]
                g = tl.zeros([BT, PK], dtype=tl.float32)
                for rr in tl.static_range(REP):
                    vrows = ((i_b * N + src[:, None]) * HV + h * REP + rr) * DK + od[None, :]
                    if i_c < HK:
                        g += tl.load(gq + vrows, mask=oks, other=0.)
                    else:
                        g += tl.load(gk + vrows, mask=oks, other=0.)
                rows = (src[:, None] * HK + h) * DK + od[None, :]
                if i_c < HK:
                    g = _l2(g, tl.load(q0 + rows, mask=oks, other=0.), tl.load(rq0 + src * HK + h, mask=src < N, other=0.)[:, None]) * SCALE
                else:
                    g = _l2(g, tl.load(k0 + rows, mask=oks, other=0.), tl.load(rk0 + src * HK + h, mask=src < N, other=0.)[:, None])
                g *= tl.load(sc + src[:, None] * CH + ch[None, :], mask=oks, other=0.)
                acc += g * tl.load(wc + ch * K + j, mask=okd, other=0.)[None, :]
            tl.store(out + (i_b * N + t[:, None]) * CH + ch[None, :], acc.to(out.dtype.element_ty), mask=(t < N)[:, None] & okd[None, :])
        else:  # (names apart from the branch above: dk and dv tiles may differ in shape)
            hv_ = i_c - 2 * HK
            odv = tl.arange(0, PV)
            okdv = odv < DV
            chv = 2 * HK * DK + hv_ * DV + odv
            accv = tl.zeros([BT, PV], dtype=tl.float32)
            for j in tl.static_range(K):
                src = t + (K - 1) - j
                oksv = (src < N)[:, None] & okdv[None, :]
                gv_ = tl.load(gv + ((i_b * N + src[:, None]) * HV + hv_) * DV + odv[None, :], mask=oksv, other=0.)
                gv_ *= tl.load(sc + src[:, None] * CH + chv[None, :], mask=oksv, other=0.)
                accv += gv_ * tl.load(wc + chv * K + j, mask=okdv, other=0.)[None, :]
            tl.store(out + (i_b * N + t[:, None]) * CH + chv[None, :], accv.to(out.dtype.element_ty), mask=(t < N)[:, None] & okdv[None, :])


def delta_conv_in(m, x):
    """``layers._delta_jvp``'s convolution and L2 norms on CUDA: the projected tangents ``x``
    (``[b, N, CH]``) to the queries' and keys' (``[b, N, Hk, dk]``, normed, the queries scaled)
    and values' (``[b, N, Hv, dv]``) tangents, fp32."""
    b, N, CH = x.shape
    _, hk, DK = m.q0.shape
    hv, DV = m.u.shape[0], m.u.shape[-1]
    assert CH == 2 * hk * DK + hv * DV and all(t.is_contiguous() for t in (x, m.wc, m.sc, m.q0, m.rq0, m.k0, m.rk0))
    f32 = dict(device=x.device, dtype=torch.float32)
    oq, ok_, ov = torch.empty(b, N, hk, DK, **f32), torch.empty(b, N, hk, DK, **f32), torch.empty(b, N, hv, DV, **f32)
    BT, nw, CB = CONV["in"]
    _conv_in[(triton.cdiv(N, BT), 2 * hk + hv, triton.cdiv(b, CB))](
        x, m.wc, m.sc, m.q0, m.rq0, m.k0, m.rk0, oq, ok_, ov, N, SCALE=DK ** -0.5,
        CH=CH, HK=hk, HV=hv, DK=DK, DV=DV, PK=triton.next_power_of_2(DK), PV=triton.next_power_of_2(DV),
        K=m.wc.shape[-1], BT=BT, B=b, CB=CB, num_warps=nw)
    return oq, ok_, ov


def delta_conv_out(m, gq, gk, gv, dtype):
    """``_conv_in``'s transpose on CUDA: the queries' and keys' cotangents (``[b, N, Hv, dk]``, per
    value head) and values' (``[b, N, Hv, dv]``) to the projection's, ``[b, N, CH]`` in ``dtype``."""
    b, N, hv, DV = gv.shape
    _, hk, DK = m.q0.shape
    CH = 2 * hk * DK + hv * DV
    assert all(t.is_contiguous() for t in (gq, gk, gv, m.wc, m.sc, m.q0, m.rq0, m.k0, m.rk0))
    out = torch.empty(b, N, CH, device=gv.device, dtype=dtype)
    BT, nw, CB = CONV["out"]
    _conv_out[(triton.cdiv(N, BT), 2 * hk + hv, triton.cdiv(b, CB))](
        gq, gk, gv, m.wc, m.sc, m.q0, m.rq0, m.k0, m.rk0, out, N, SCALE=DK ** -0.5,
        CH=CH, HK=hk, HV=hv, DK=DK, DV=DV, PK=triton.next_power_of_2(DK), PV=triton.next_power_of_2(DV),
        K=m.wc.shape[-1], BT=BT, B=b, CB=CB, num_warps=nw)
    return out


def _rows(x):
    """``x`` with unit stride along features (the kernels' loads assume it)."""
    return x if x.stride(-1) == 1 else x.contiguous()


def _shapes(m):
    assert all(x.is_contiguous() for x in (m.q, m.k, m.u, m.vmc, m.beta, m.gc, m.hku, m.tinv, m.qkd, m.kkd, m.qh, m.kh))
    hv, tp, dk = m.q.shape
    C = m.tinv.shape[-1]
    return hv, tp // C, C, dk, m.u.shape[-1]


def supports(DK: int, DV: int) -> bool:
    """Whether the DeltaNet kernels take heads of this size: multiples of 16 (Qwen3.5's 128/128 and Olmo Hybrid's
    96/192) whose largest power-of-two key divisor covers ``DK`` in at most 4 register blocks."""
    bk, bv = DK & -DK, DV & -DV
    return DK > 0 and DV > 0 and bk >= 16 and bv >= 16 and DK // min(32, bk) <= 4


def _config(name, DK, DV):
    BK, BV, nw, ns = CONFIG[name]
    BK, BV = min(BK, DK & -DK), min(BV, DV & -DV)
    assert DK % BK == 0 and DV % BV == 0 and DK // BK <= 4, (DK, DV, BK, BV)  # states in at most 4 key blocks
    return BK, BV, dict(num_warps=nw, num_stages=ns)


def delta_jvp(m, dq, dk, dv, db, dg):
    """``layers._delta_core_jvp`` on CUDA."""
    dq, dk, dv, db, dg = map(_rows, (dq, dk, dv, db, dg))
    b, N, hv, DV = dv.shape
    _, NT, C, DK, _ = _shapes(m)
    BK, BV, launch = _config("jvp", DK, DV)
    out = torch.empty(b, N, hv, DV, device=dv.device, dtype=torch.float32)
    _jvp[(DV // BV, b * hv)](
        m.q, m.k, m.u, m.vmc, m.beta, m.gc, m.hku, m.tinv, m.qkd, m.kkd, m.qh, m.kh, dq, dk, dv, db, dg, out,
        *dq.stride()[:3], *dk.stride()[:3], *dv.stride()[:3], *db.stride()[:2], *dg.stride()[:2], *out.stride()[:3],
        m.s0, N, HV=hv, REP=hv // dq.shape[2], NT=NT, C=C, DK=DK, DV=DV, BK=BK, BV=BV, **launch)
    return out


def delta_vjp(m, go):
    """``layers._delta_core_vjp`` on CUDA."""
    go = _rows(go)
    b, N, hv, DV = go.shape
    _, NT, C, DK, _ = _shapes(m)
    f32 = dict(device=go.device, dtype=torch.float32)
    BK, BV, launch = _config("vjp_r", DK, DV)
    nv = DV // BV
    gdv, gbp = torch.empty(b, N, hv, DV, **f32), torch.empty(nv, b, N, hv, **f32)
    gks_p = torch.empty(nv, b, N, hv, DK, **f32)
    _vjp_r[(nv, b * hv)](
        m.q, m.k, m.u, m.vmc, m.beta, m.gc, m.tinv, m.qkd, go, gdv, gbp, gks_p,
        *go.stride()[:3], *gdv.stride()[:3], *gbp.stride()[:3], *gks_p.stride()[:4],
        m.s0, N, HV=hv, NT=NT, C=C, DK=DK, DV=DV, BK=BK, BV=BV, **launch)
    gks = gks_p[0] if nv == 1 else gks_p.sum(0)
    BK, BV, launch = _config("vjp_k", DK, DV)
    gq, gk, gcp = torch.empty(b, N, hv, DK, **f32), torch.empty(b, N, hv, DK, **f32), torch.empty(DK // BK, b, N, hv, **f32)
    CB = VJPK_COPIES
    _vjp_k[(DK // BK, NT, triton.cdiv(b, CB) * hv)](
        m.q, m.k, m.u, m.gc, m.hku, go, gdv, gks, gq, gk, gcp,
        *go.stride()[:3], *gdv.stride()[:3], *gks.stride()[:3], *gq.stride()[:3], *gcp.stride()[:3],
        m.s0, N, HV=hv, NT=NT, C=C, DK=DK, DV=DV, BK=BK, BV=BV, B=b, CB=CB, **launch)
    return gq, gk, gdv, gbp.sum(0), gcp.sum(0)


# --------------------------------------------- the QK neurons' delta rule, a position at a time (qk_neurons.sides)

SIDES = (32, 4)  # value features per program and num_warps: a [DK, 32] block of one value head's memory in registers


@triton.jit
def _sides(k, q, v, beta, decay, s0, gr, o, u, sT, rsq, T, S0_REP,
           HV: tl.constexpr, REP: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
           INIT: tl.constexpr, READ: tl.constexpr, KEEP: tl.constexpr, FINAL: tl.constexpr):
    """One value head's memory, a block of its value features, a position at a time (a memory's columns evolve apart):
    without ``READ`` the read ``o`` (with ``KEEP`` the pseudo-values ``u``, with ``FINAL`` the last state ``sT``); with
    ``READ`` the query side's square over the block, ``q_c² Σ_j S[c, j]² gr_j²``, added onto ``rsq`` ``[B, T, HK, DK]``,
    which sums it over the key head's value heads and the blocks. Products are summed in fp32, no TF32."""
    i_bh, i_v = tl.program_id(0), tl.program_id(1)
    b, h = (i_bh // HV).to(tl.int64), i_bh % HV
    HK: tl.constexpr = HV // REP
    hk = h // REP
    c, j = tl.arange(0, BK), i_v * BV + tl.arange(0, BV)
    mc, mj = c < DK, j < DV
    at = ((b * HV + h) * DK + c[:, None]) * DV + j[None, :]
    if INIT:
        b0 = b // S0_REP
        at0 = ((b0 * HV + h) * DK + c[:, None]) * DV + j[None, :]
        S = tl.load(s0 + at0, mask=mc[:, None] & mj[None, :], other=0.)
    else:
        S = tl.zeros([BK, BV], dtype=tl.float32)
    for t in range(T):
        kq, hv = (b * T + t) * HK + hk, (b * T + t) * HV + h
        kk = tl.load(k + kq * DK + c, mask=mc, other=0.)
        S = S * tl.load(decay + hv)
        uu = (tl.load(v + hv * DV + j, mask=mj, other=0.) - tl.sum(kk[:, None] * S, 0)) * tl.load(beta + hv)
        S += kk[:, None] * uu[None, :]
        qq = tl.load(q + kq * DK + c, mask=mc, other=0.)
        if READ:
            x = S * tl.load(gr + hv * DV + j, mask=mj, other=0.)[None, :]
            tl.atomic_add(rsq + kq * DK + c, qq * qq * tl.sum(x * x, 1), mask=mc)
        else:
            tl.store(o + hv * DV + j, tl.sum(qq[:, None] * S, 0), mask=mj)
            if KEEP:
                tl.store(u + hv * DV + j, uu, mask=mj)
    if FINAL:
        tl.store(sT + at, S, mask=mc[:, None] & mj[None, :])


def delta_sides(k, q, v, beta, decay, gate, eps, s0=None, keep=False, final=False):
    """``qk_neurons._rule`` on CUDA: unit keys ``k`` and scaled queries ``q`` ``[B, T, Hk, dk]``, values ``v``
    ``[B, T, Hv, dv]``, ``beta`` and ``decay`` ``[B, T, Hv]``, the output norm's ``gate`` ``[B, T, Hv, dv]`` and ``eps``,
    the memory to start from ``s0`` ``[B or D, Hv, dk, dv]`` (zeros if None; ``D`` dividing ``B`` broadcasts
    document-major without copying). Two passes over the positions, the state in registers: the reads ``o`` (and
    pseudo-values, and the last state), then, the rms known, the query sides' sizes. Returns ``o``, the query side's
    size unsigned ``[B, T, Hk·dk]``, ``u`` (with ``keep``), ``gr`` and the last state (with ``final``); the sizes are
    summed by atomic adds, so they are exact to fp32's rounding but not bitwise repeatable."""
    k, q, v, beta, decay = (x.float().contiguous() for x in (k, q, v, beta, decay))
    B, T, HK, DK = k.shape
    HV, DV = v.shape[2:]
    BV, nw = SIDES
    BV = min(BV, triton.next_power_of_2(DV))
    f32 = dict(device=v.device, dtype=torch.float32)
    o = torch.empty(B, T, HV, DV, **f32)
    u = torch.empty(B, T, HV, DV, **f32) if keep else o
    sT = torch.empty(B, HV, DK, DV, **f32) if final else o
    init = s0 is not None
    s0 = s0.float().contiguous() if init else o
    s0_rep = (B // s0.shape[0]) if init else 1
    grid = (B * HV, triton.cdiv(DV, BV))
    meta = dict(HV=HV, REP=HV // HK, DK=DK, DV=DV, BK=triton.next_power_of_2(DK), BV=BV, INIT=init, num_warps=nw)
    _sides[grid](k, q, v, beta, decay, s0, o, o, u, sT, o, T, s0_rep, READ=False, KEEP=keep, FINAL=final, **meta)
    gr = (gate * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)).contiguous()
    rsq = torch.zeros(B, T, HK, DK, **f32)
    _sides[grid](k, q, v, beta, decay, s0, gr, o, o, o, rsq, T, s0_rep, READ=True, KEEP=False, FINAL=False, **meta)
    return o, rsq.view(B, T, HK * DK).sqrt(), u if keep else None, gr, sT if final else None


# ------------------------------------------------------------------------ sparse MLP (MoE)

@triton.jit
def _combine(y, inv, w, out, N, B: tl.constexpr, D: tl.constexpr, K: tl.constexpr, KP: tl.constexpr,
             BD: tl.constexpr):
    """``out[j, n] = Σ_slot w[n, slot] · y[inv[n, slot], j]`` for one row ``n`` and copy ``j``."""
    n, j = tl.program_id(0), tl.program_id(1)
    os_ = tl.arange(0, KP)
    on = os_ < K
    pairs = tl.load(inv + n * K + os_, mask=on, other=0)
    ws = tl.load(w + n * K + os_, mask=on, other=0.)
    for d0 in tl.static_range(0, D, BD):
        od = d0 + tl.arange(0, BD)
        ys = tl.load(y + (pairs[:, None] * B + j) * D + od[None, :], mask=on[:, None], other=0.)
        tl.store(out + (j * N + n) * D + od, tl.sum(ys.to(tl.float32) * ws[:, None], 0))


@torch.library.custom_op("neuron_lens::moe_combine", mutates_args=())
def moe_combine(inv: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``layers._combine`` on CUDA: pairs' outputs ``y`` (``[M, b, d]``, any dtype) summed into rows
    with the routing weights, ``[b, N, d]`` fp32."""
    N, K = inv.shape
    _, b, D = y.shape
    y, inv, w = y.contiguous(), inv.contiguous(), w.contiguous()
    out = torch.empty(b, N, D, device=y.device, dtype=torch.float32)
    _combine[(N, b)](y, inv, w, out, N, B=b, D=D, K=K, KP=triton.next_power_of_2(K), BD=math.gcd(D, 1024), num_warps=4)
    return out


@moe_combine.register_fake
def _(inv, w, y):
    return y.new_empty(y.shape[1], inv.shape[0], y.shape[2], dtype=torch.float32)


@triton.jit
def _moe_up(x, w, tile_e, tile_r0, rend, pos, cg, cu, h, sxb, sxn, swe, swr, swc, B,
            D: tl.constexpr, I: tl.constexpr, JVP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
            BK: tl.constexpr):
    """The experts' first product on one tile of rows (``pair·B + copy``, in expert order, one
    expert per tile), gathering each row from ``x`` (``[B, N, D]``). JVP: ``h = cg ⊙ (x W_gateᵀ) +
    cu ⊙ (x W_upᵀ)`` (``[·, I]``). VJP (``w`` the down projection, ``[E, D, I]``):
    ``h = (cg ⊙ x W, cu ⊙ x W)`` (``[·, 2I]``)."""
    t, i_n = tl.program_id(0), tl.program_id(1)
    e = tl.load(tile_e + t)
    live = e >= 0
    e = tl.maximum(e, 0)
    r = tl.load(tile_r0 + t) + tl.arange(0, BM)
    okm = live & (r < tl.load(rend + e))
    p, j = r // B, r % B
    a_row = x + j * sxb + tl.load(pos + p, mask=okm, other=0) * sxn
    on = i_n * BN + tl.arange(0, BN)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    if JVP:
        acc_u = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, D, BK):
        ok_ = k0 + tl.arange(0, BK)
        a = tl.load(a_row[:, None] + ok_[None, :], mask=okm[:, None], other=0.)
        if JVP:  # w: [E, 2I, D], gate rows then up rows
            acc = tl.dot(a, tl.load(w + e * swe + on[None, :] * swr + ok_[:, None] * swc), acc)
            acc_u = tl.dot(a, tl.load(w + e * swe + (I + on)[None, :] * swr + ok_[:, None] * swc), acc_u)
        else:  # w: [E, D, I]
            acc = tl.dot(a, tl.load(w + e * swe + ok_[:, None] * swr + on[None, :] * swc), acc)
    f = p[:, None] * I + on[None, :]
    g_ = tl.load(cg + f, mask=okm[:, None], other=0.).to(tl.float32)
    u_ = tl.load(cu + f, mask=okm[:, None], other=0.).to(tl.float32)
    if JVP:
        tl.store(h + r[:, None] * I + on[None, :], (g_ * acc + u_ * acc_u).to(h.dtype.element_ty), mask=okm[:, None])
    else:
        tl.store(h + r[:, None] * (2 * I) + on[None, :], (g_ * acc).to(h.dtype.element_ty), mask=okm[:, None])
        tl.store(h + r[:, None] * (2 * I) + I + on[None, :], (u_ * acc).to(h.dtype.element_ty), mask=okm[:, None])


@torch.library.custom_op("neuron_lens::moe_up", mutates_args=())
def moe_up(pos: torch.Tensor, offs: torch.Tensor, cg: torch.Tensor, cu: torch.Tensor,
           x: torch.Tensor, w: torch.Tensor, jvp: bool) -> torch.Tensor:
    """``layers._experts_fwd``'s (``jvp``) or ``_experts_bwd``'s first product on CUDA: tangents
    ``x`` (``[b, N, d]``) at each pair's row, through its expert's ``w`` (``w_gu``, or ``w_dn``)
    and the SwiGLU rule's factors; ``[M·b, I]`` (or ``[M·b, 2I]``) in ``x``'s dtype, rows
    ``pair·b + copy`` in expert order."""
    b, N, D = x.shape
    M, I = cg.shape
    E = offs.shape[0]
    BM, BN, BK, nw, ns = MOE["jvp" if jvp else "vjp"]
    BN, BK = math.gcd(BN, I), math.gcd(BK, D)
    assert x.stride(-1) == 1 and w.is_contiguous() and cg.is_contiguous() and cu.is_contiguous()
    rend = offs.long() * b
    rstart = torch.cat((rend.new_zeros(1), rend[:-1]))
    nt = (rend - rstart + BM - 1) // BM
    cum = nt.cumsum(0)
    T = -(-M * b // BM) + E
    t = torch.arange(T, device=x.device)
    te = torch.searchsorted(cum, t, right=True)
    ec = te.clamp(max=E - 1)
    tile_r0 = (rstart[ec] + (t - cum[ec] + nt[ec]) * BM).to(torch.int32)
    tile_e = torch.where(te < E, ec, -1).to(torch.int32)
    h = torch.empty(M * b, I if jvp else 2 * I, device=x.device, dtype=x.dtype)
    _moe_up[(T, I // BN)](x, w, tile_e, tile_r0, rend.to(torch.int32), pos, cg, cu, h, x.stride(0), x.stride(1),
                          *w.stride(), b, D=D, I=I, JVP=jvp, BM=BM, BN=BN, BK=BK, num_warps=nw, num_stages=ns)
    return h


@moe_up.register_fake
def _(pos, offs, cg, cu, x, w, jvp):
    return x.new_empty(cg.shape[0] * x.shape[0], cg.shape[1] if jvp else 2 * cg.shape[1])


# ----------------------------------------------------------- dense MLP contraction & SR-FP8

@triton.jit
def _build_rows_bf16(wg_ptr, wu_ptr, cg_ptr, cu_ptr, n2_ptr, out_ptr,
                     F, N, D, HAS_U: tl.constexpr, HAS_N2: tl.constexpr,
                     BF: tl.constexpr, BD: tl.constexpr):
    """Build ``rows`` ``[F, N·D]`` (bf16) reading ``wg``/``wu`` once across all ``N`` rows (coalesced along ``D``)."""
    od = tl.program_id(0) * BD + tl.arange(0, BD)
    of = tl.program_id(1) * BF + tl.arange(0, BF)
    dm, fm = od < D, of < F
    mask = fm[:, None] & dm[None, :]
    wg = tl.load(wg_ptr + of[:, None] * D + od[None, :], mask=mask, other=0.0).to(tl.float32)
    if HAS_U:
        wu = tl.load(wu_ptr + of[:, None] * D + od[None, :], mask=mask, other=0.0).to(tl.float32)
    for r in range(N):
        cg = tl.load(cg_ptr + r * F + of, mask=fm, other=0.0).to(tl.float32)
        val = wg * cg[:, None]
        if HAS_U:
            cu = tl.load(cu_ptr + r * F + of, mask=fm, other=0.0).to(tl.float32)
            val = val + wu * cu[:, None]
        if HAS_N2:
            n2 = tl.load(n2_ptr + r * D + od, mask=dm, other=0.0).to(tl.float32)
            val = val * n2[None, :]
        tl.store(out_ptr + (of[:, None].to(tl.int64) * N + r) * D + od[None, :], val.to(tl.bfloat16), mask=mask)


@torch.library.custom_op("neuron_lens::build_rows_bf16", mutates_args=())
def build_rows_bf16(wg: torch.Tensor, wu: torch.Tensor | None, cg: torch.Tensor,
                    cu: torch.Tensor | None, n2_a: torch.Tensor | None) -> torch.Tensor:
    """Coalesced CUDA kernel building ``[F, n·D]`` bf16 for ``layers._contract_rows``."""
    n, (F, D) = cg.shape[0], wg.shape
    out = torch.empty(F, n * D, device=wg.device, dtype=torch.bfloat16)
    BD, BF = 64, 64
    _build_rows_bf16[(triton.cdiv(D, BD), triton.cdiv(F, BF))](
        wg, wu if wu is not None else wg, cg.contiguous(),
        cu.contiguous() if cu is not None else cg,
        n2_a.contiguous() if n2_a is not None else cg,
        out, F, n, D, HAS_U=(wu is not None), HAS_N2=(n2_a is not None), BF=BF, BD=BD, num_warps=4)
    return out


@build_rows_bf16.register_fake
def _(wg, wu, cg, cu, n2_a):
    return wg.new_empty(wg.shape[0], cg.shape[0] * wg.shape[1], dtype=torch.bfloat16)


@triton.jit
def _sr_fp8_1d(x_ptr, y_ptr, inv_s_ptr, n_elements, seed_ptr, BLOCK: tl.constexpr):
    """Unbiased stochastic rounding of fp32/bf16 values to float8_e4m3fn (normal + subnormal)."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_elements
    inv_s = tl.load(inv_s_ptr)
    seed = tl.load(seed_ptr).to(tl.uint32)
    x = tl.clamp(tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32) * inv_s, -448.0, 448.0)
    sign = tl.where(x < 0.0, -1.0, 1.0)
    ax = tl.abs(x)
    h = ((offs.to(tl.uint32) * 2654435761) ^ seed) * 2246822519
    h = (h ^ (h >> 16)) * 3266489917
    rv = h & 0xFFFFF
    bits = ax.to(tl.uint32, bitcast=True)
    rn = ((bits + rv) & 0xFFF00000).to(tl.float32, bitcast=True)
    u = rv.to(tl.float32) * (1.0 / 1048576.0)
    rs = tl.floor(ax * 512.0 + u) * (1.0 / 512.0)
    q = tl.minimum(tl.where(ax >= 0.015625, rn, rs), 448.0) * sign
    tl.store(y_ptr + offs, q.to(tl.float8e4nv), mask=mask)


@triton.jit
def _build_rows_fp8_sr(wg_ptr, wu_ptr, cg_ptr, cu_ptr, n2_ptr, out_ptr, inv_s_ptr,
                       F, N, D, HAS_U: tl.constexpr, HAS_N2: tl.constexpr, seed_ptr,
                       BF: tl.constexpr, BD: tl.constexpr):
    """Coalesced build + register transpose + unbiased stochastic FP8 rounding of ``rows`` directly
    into ``[N·D, F]`` row-major float8_e4m3fn (so ``out.T`` is col-major for ``torch._scaled_mm``)."""
    od = tl.program_id(0) * BD + tl.arange(0, BD)
    of = tl.program_id(1) * BF + tl.arange(0, BF)
    dm, fm = od < D, of < F
    m_fd = fm[:, None] & dm[None, :]
    m_df = dm[:, None] & fm[None, :]
    inv_s = tl.load(inv_s_ptr)
    seed = tl.load(seed_ptr).to(tl.uint32)
    wg = tl.load(wg_ptr + of[:, None] * D + od[None, :], mask=m_fd, other=0.0).to(tl.float32)
    if HAS_U:
        wu = tl.load(wu_ptr + of[:, None] * D + od[None, :], mask=m_fd, other=0.0).to(tl.float32)
    base_h = (of[:, None].to(tl.uint32) * 2654435761) ^ (od[None, :].to(tl.uint32) * 2246822519) ^ seed
    for r in range(N):
        cg = tl.load(cg_ptr + r * F + of, mask=fm, other=0.0).to(tl.float32)
        val = wg * cg[:, None]
        if HAS_U:
            cu = tl.load(cu_ptr + r * F + of, mask=fm, other=0.0).to(tl.float32)
            val = val + wu * cu[:, None]
        if HAS_N2:
            n2 = tl.load(n2_ptr + r * D + od, mask=dm, other=0.0).to(tl.float32)
            val = val * n2[None, :]
        x = tl.clamp(val * inv_s, -448.0, 448.0)
        sign = tl.where(x < 0.0, -1.0, 1.0)
        ax = tl.abs(x)
        h = (base_h ^ (r.to(tl.uint32) * 3266489917)) * 2246822519
        h = (h ^ (h >> 16)) * 3266489917
        rv = h & 0xFFFFF
        bits = ax.to(tl.uint32, bitcast=True)
        rn = ((bits + rv) & 0xFFF00000).to(tl.float32, bitcast=True)
        u = rv.to(tl.float32) * (1.0 / 1048576.0)
        rs = tl.floor(ax * 512.0 + u) * (1.0 / 512.0)
        q = tl.minimum(tl.where(ax >= 0.015625, rn, rs), 448.0) * sign
        qt = tl.trans(q.to(tl.float8e4nv))
        tl.store(out_ptr + (r.to(tl.int64) * D + od[:, None]) * F + of[None, :], qt, mask=m_df)


def sr_fp8(x: torch.Tensor, seed: torch.Tensor, scale: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Stochastically round ``x`` to ``float8_e4m3fn`` with a per-tensor scale ``s`` (unbiased)."""
    seed.add_(1)
    xc = x.contiguous()
    s = (xc.abs().amax().float().clamp_min(1e-12) / 448.0) if scale is None else scale
    y = torch.empty(xc.shape, device=xc.device, dtype=torch.float8_e4m3fn)
    _sr_fp8_1d[(triton.cdiv(xc.numel(), 4096),)](xc, y, 1.0 / s, xc.numel(), seed, BLOCK=4096, num_warps=8)
    return y, s


@torch.library.custom_op("neuron_lens::sr_fp8_quant", mutates_args=("seed",))
def sr_fp8_quant(x: torch.Tensor, seed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Custom-op wrapper for ``sr_fp8`` so ``torch.compile`` quantizes an input once across projections."""
    return sr_fp8(x, seed)


@sr_fp8_quant.register_fake
def _(x, seed):
    return x.new_empty(x.shape, dtype=torch.float8_e4m3fn), x.new_empty((), dtype=torch.float32)


def _mm_fp8_pad(x2: torch.Tensor, w8_t: torch.Tensor, sx: torch.Tensor, sw: torch.Tensor,
                out_dtype: torch.dtype) -> torch.Tensor:
    """``torch._scaled_mm`` with automatic 16-row padding when ``M % 16 != 0`` (cuBLASLt FP8 alignment)."""
    M = x2.shape[0]
    rem = M & 15
    if rem == 0:
        return torch._scaled_mm(x2, w8_t, scale_a=sx, scale_b=sw, out_dtype=out_dtype, use_fast_accum=False)
    pad = 16 - rem
    xp = torch.cat((x2, x2.new_zeros((pad, x2.shape[1]))), 0)
    return torch._scaled_mm(xp, w8_t, scale_a=sx, scale_b=sw, out_dtype=out_dtype, use_fast_accum=False)[:M]


@torch.library.custom_op("neuron_lens::scaled_linear_fp8", mutates_args=())
def scaled_linear_fp8(x8: torch.Tensor, sx: torch.Tensor, w8: torch.Tensor, sw: torch.Tensor,
                      out_dtype: torch.dtype) -> torch.Tensor:
    """Pre-quantized FP8 ``F.linear`` (``x8`` ``[..., K]`` × ``w8.T`` ``[K, N]``, ``use_fast_accum=False``)."""
    shape = x8.shape[:-1]
    return _mm_fp8_pad(x8.reshape(-1, x8.shape[-1]), w8.T, sx, sw, out_dtype).view(*shape, w8.shape[0])


@scaled_linear_fp8.register_fake
def _(x8, sx, w8, sw, out_dtype):
    return x8.new_empty(*x8.shape[:-1], w8.shape[0], dtype=out_dtype)


def contract_fp8_sr(wg: torch.Tensor, wu: torch.Tensor | None, wd: torch.Tensor,
                    cg: torch.Tensor, cu: torch.Tensor | None,
                    n2_a: torch.Tensor | None, post2_a: torch.Tensor | None,
                    seed: torch.Tensor, wd8: tuple[torch.Tensor, torch.Tensor] | None = None,
                    w_max: tuple[torch.Tensor, torch.Tensor | None] | None = None) -> torch.Tensor:
    """Unbiased stochastically rounded FP8 ``layers._contract_rows`` (``use_fast_accum=False``).
    ``w_max`` may be per-neuron row maxima ``([F], [F])`` (tight bound) or scalars."""
    n, (F, D) = cg.shape[0], wg.shape
    wg_m = wg.abs().amax(1).float() if w_max is None else w_max[0]
    bound = cg.abs().float() * wg_m
    if wu is not None:
        wu_m = wu.abs().amax(1).float() if w_max is None else w_max[1]
        bound = bound + cu.abs().float() * wu_m
    s_row = bound.amax()
    if n2_a is not None:
        s_row = s_row * n2_a.abs().amax().float()
    s_row = s_row.clamp_min(1e-12) / 448.0
    seed.add_(1)
    rows8 = torch.empty(n * D, F, device=wd.device, dtype=torch.float8_e4m3fn)
    BD, BF = 64, 64
    _build_rows_fp8_sr[(triton.cdiv(D, BD), triton.cdiv(F, BF))](
        wg, wu if wu is not None else wg, cg.contiguous(),
        cu.contiguous() if cu is not None else cg,
        n2_a.contiguous() if n2_a is not None else cg,
        rows8, 1.0 / s_row, F, n, D, HAS_U=(wu is not None), HAS_N2=(n2_a is not None),
        seed_ptr=seed, BF=BF, BD=BD, num_warps=8)
    w8, sw = sr_fp8(wd, seed) if wd8 is None else wd8
    M = torch._scaled_mm(w8, rows8.T, scale_a=sw, scale_b=s_row, out_dtype=wd.dtype, use_fast_accum=False)
    M = M.unflatten(1, (n, D)).transpose(0, 1)
    if post2_a is not None:
        M = M * post2_a[:, :, None]
    return M


@torch.library.custom_op("neuron_lens::linear_fp8_sr", mutates_args=("seed",))
def linear_fp8_sr(x: torch.Tensor, w8: torch.Tensor, sw: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
    """``F.linear(x, w)`` using pre-quantized ``(w8, sw)`` (``[N, K]`` row-major) and unbiased SR-FP8 on ``x``."""
    shape = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    x8, sx = sr_fp8(x2, seed)
    return _mm_fp8_pad(x8, w8.T, sx, sw, x.dtype).view(*shape, w8.shape[0])


@linear_fp8_sr.register_fake
def _(x, w8, sw, seed):
    return x.new_empty(*x.shape[:-1], w8.shape[0])


# ----------------------------------------------------------- fused activation statistics & histogram

@triton.jit
def _bf16_stats_hist(x_ptr, bins_ptr, sum_ptr, sumsq_ptr, cnt_ptr, P, N, P_PER_CTA,
                     BP: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr):
    """One-pass bf16 column sum, sum-of-squares and lookup-table histogram over ``x`` ``[P, N]``."""
    c0 = tl.program_id(0) * BN
    p_start = tl.program_id(1) * P_PER_CTA
    p_end = tl.minimum(p_start + P_PER_CTA, P)
    col = c0 + tl.arange(0, BN)
    cm = col < N
    s = tl.zeros([BN], dtype=tl.float32)
    sq = tl.zeros([BN], dtype=tl.float32)
    po = tl.arange(0, BP)
    for p0 in range(p_start, p_end, BP):
        p = (p0 + po).to(tl.int64)
        mask = (p[:, None] < p_end) & cm[None, :]
        xv = tl.load(x_ptr + p[:, None] * N + col[None, :], mask=mask, other=0.0)
        xf = xv.to(tl.float32)
        s += tl.sum(xf, 0)
        sq += tl.sum(xf * xf, 0)
        bits = xv.to(tl.uint16, bitcast=True).to(tl.int32)
        b = tl.load(bins_ptr + bits, mask=mask, other=0).to(tl.int64)
        tl.atomic_add(cnt_ptr + b * N + col[None, :], 1, mask=mask)
    if SPLIT:
        tl.atomic_add(sum_ptr + col, s, mask=cm)
        tl.atomic_add(sumsq_ptr + col, sq, mask=cm)
    else:
        tl.store(sum_ptr + col, tl.load(sum_ptr + col, mask=cm) + s, mask=cm)
        tl.store(sumsq_ptr + col, tl.load(sumsq_ptr + col, mask=cm) + sq, mask=cm)


@triton.jit
def _float_stats_hist(x_ptr, edges_ptr, sum_ptr, sumsq_ptr, cnt_ptr, P, N, P_PER_CTA,
                      NB: tl.constexpr, OFFSET: tl.constexpr, SIGNED: tl.constexpr,
                      BP: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr):
    """One-pass fp32/fp16 column sum, sum-of-squares and exact quarter-octave histogram over ``x`` ``[P, N]``.
    Matches ``torch.bucketize(x.abs().float(), EDGES)`` (+ ``NB`` for negative if ``SIGNED``) bit for bit."""
    c0 = tl.program_id(0) * BN
    p_start = tl.program_id(1) * P_PER_CTA
    p_end = tl.minimum(p_start + P_PER_CTA, P)
    col = c0 + tl.arange(0, BN)
    cm = col < N
    s = tl.zeros([BN], dtype=tl.float32)
    sq = tl.zeros([BN], dtype=tl.float32)
    po = tl.arange(0, BP)
    n_edges: tl.constexpr = NB - 1
    for p0 in range(p_start, p_end, BP):
        p = (p0 + po).to(tl.int64)
        mask = (p[:, None] < p_end) & cm[None, :]
        xf = tl.load(x_ptr + p[:, None] * N + col[None, :], mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(xf, 0)
        sq += tl.sum(xf * xf, 0)
        ax = tl.abs(xf)
        est = tl.ceil(tl.log2(tl.maximum(ax, 1e-30)) * 4.0 + OFFSET)
        b = tl.minimum(tl.maximum(est, 1.0), float(n_edges)).to(tl.int32)
        e_hi = tl.load(edges_ptr + b, mask=mask & (b < n_edges), other=float("inf"))
        b = tl.where((b < n_edges) & (ax > e_hi), b + 1, b)
        e_lo = tl.load(edges_ptr + b - 1, mask=mask & (b > 1), other=0.0)
        b = tl.where((b > 1) & (ax <= e_lo), b - 1, b)
        b = tl.where(ax == 0.0, 0, b)
        if SIGNED:
            b = tl.where(xf < 0.0, b + NB, b)
        tl.atomic_add(cnt_ptr + b.to(tl.int64) * N + col[None, :], 1, mask=mask)
    if SPLIT:
        tl.atomic_add(sum_ptr + col, s, mask=cm)
        tl.atomic_add(sumsq_ptr + col, sq, mask=cm)
    else:
        tl.store(sum_ptr + col, tl.load(sum_ptr + col, mask=cm) + s, mask=cm)
        tl.store(sumsq_ptr + col, tl.load(sumsq_ptr + col, mask=cm) + sq, mask=cm)


def stats_and_hist(x: torch.Tensor, bins: torch.Tensor, edges: torch.Tensor, sum_out: torch.Tensor,
                   sumsq_out: torch.Tensor, cnt_out: torch.Tensor, offset: float = 41.0) -> None:
    """Fused CUDA pass for ``06_activations.py``: add ``x`` ``[P, N]`` (bf16, fp16 or fp32) into ``sum_out``,
    ``sumsq_out`` (``[N]`` fp32) and ``cnt_out`` (``[2, NB, N]`` or ``[NB, N]`` int32) in a single HBM read of ``x``.
    ``offset`` is ``1 - log2(edges[1]) * 4`` (41.0 for ``06_activations.py``'s ``range(-40, 41)`` grid)."""
    x = x.contiguous()
    P, N = x.shape
    if P == 0:
        return
    BN, BP = 32, 64
    n_blocks = triton.cdiv(N, BN)
    split_p = max(1, min(triton.cdiv(P, 256), 256 // max(1, n_blocks)))
    p_per_cta = triton.cdiv(P, split_p)
    grid = (n_blocks, split_p)
    if x.dtype == torch.bfloat16 and cnt_out.dim() == 3:
        _bf16_stats_hist[grid](
            x, bins, sum_out, sumsq_out, cnt_out.view(-1), P, N, p_per_cta,
            BP=BP, BN=BN, SPLIT=(split_p > 1), num_warps=4)
    else:
        _float_stats_hist[grid](
            x, edges.contiguous(), sum_out, sumsq_out, cnt_out.view(-1), P, N, p_per_cta,
            NB=len(edges) + 1, OFFSET=offset, SIGNED=(cnt_out.dim() == 3), BP=BP, BN=BN, SPLIT=(split_p > 1), num_warps=4)


def bf16_stats_and_hist(x: torch.Tensor, bins: torch.Tensor, sum_out: torch.Tensor,
                        sumsq_out: torch.Tensor, cnt_out: torch.Tensor) -> None:
    """Fused CUDA pass for bf16 ``x`` ``[P, N]`` (wrapper over ``stats_and_hist``)."""
    x = x.contiguous()
    P, N = x.shape
    if P == 0:
        return
    BN, BP = 32, 64
    n_blocks = triton.cdiv(N, BN)
    split_p = max(1, min(triton.cdiv(P, 256), 256 // max(1, n_blocks)))
    _bf16_stats_hist[(n_blocks, split_p)](
        x, bins, sum_out, sumsq_out, cnt_out.view(-1), P, N, triton.cdiv(P, split_p),
        BP=BP, BN=BN, SPLIT=(split_p > 1), num_warps=4)
