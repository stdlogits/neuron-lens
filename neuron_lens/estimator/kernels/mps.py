"""Metal kernels for the catalog's hot spots on Apple Silicon MPS (``torch.mps.compile_shader``):

- ``stats_and_hist``: fused one-pass column sum, sum-of-squares and exact quarter-octave histogram
  for ``06_activations.py`` (bf16 lookup table, plus fp16 and fp32 signed/unsigned);
- ``unit_tril_inv``: exact ``16 × 16`` diagonal-block inverse in Metal threadgroup memory plus
  block doubling for ``layers._unit_tril_inv`` (DeltaNet mixing matrices);
- ``delta_lw``: fused builder of DeltaNet's ``L`` and ``W`` matrices for ``layers.delta_pattern``;
- ``delta_sides``: two-pass Gated DeltaNet recurrence for ``qk_neurons.sides``, keeping each column
  or row of the state ``S`` in registers with zero atomics.

Shaders compile lazily on first use, so importing this module on non-MPS machines has no cost.
"""
from __future__ import annotations

import functools

import torch


def available() -> bool:
    return bool(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"))


# ------------------------------------------------------------ fused activation statistics & histogram

_STATS_HIST_SRC = r"""
#include <metal_stdlib>
using namespace metal;

inline void atomic_add_f32(device float* ptr, float val) {
    device atomic_uint* a = (device atomic_uint*)ptr;
    uint old = atomic_load_explicit(a, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(
        a, &old, as_type<uint>(as_type<float>(old) + val),
        memory_order_relaxed, memory_order_relaxed)) {}
}

kernel void stats_hist_bf16(
    device const ushort* x        [[buffer(0)]],
    device const int*    bins     [[buffer(1)]],
    device float*        sum_out  [[buffer(2)]],
    device float*        sumsq    [[buffer(3)]],
    device atomic_int*   cnt_out  [[buffer(4)]],
    constant uint&       P        [[buffer(5)]],
    constant uint&       N        [[buffer(6)]],
    constant uint&       p_chunk  [[buffer(7)]],
    constant uint&       use_atom [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint split = gid.y;
    if (col >= N) return;
    uint p0 = split * p_chunk;
    uint p1 = min(p0 + p_chunk, P);
    if (p0 >= p1) return;
    float s = 0.0f;
    float s2 = 0.0f;
    for (uint p = p0; p < p1; ++p) {
        ushort bits = x[p * N + col];
        float val = as_type<float>(uint(bits) << 16);
        s += val;
        s2 += val * val;
        int b = bins[bits];
        atomic_fetch_add_explicit(&cnt_out[uint(b) * N + col], 1, memory_order_relaxed);
    }
    if (use_atom != 0) {
        atomic_add_f32(&sum_out[col], s);
        atomic_add_f32(&sumsq[col], s2);
    } else {
        sum_out[col] += s;
        sumsq[col] += s2;
    }
}

inline int exact_bin(float xf, device const float* edges, uint n_edges, float offset, uint nb, bool is_signed) {
    float ax = fabs(xf);
    int b;
    if (ax == 0.0f) {
        b = 0;
    } else {
        float est = ceil(log2(max(ax, 1e-30f)) * 4.0f + offset);
        b = int(clamp(est, 1.0f, float(n_edges)));
        if (uint(b) < n_edges && ax > edges[b]) b += 1;
        if (b > 1 && ax <= edges[b - 1]) b -= 1;
    }
    if (is_signed && xf < 0.0f) b += int(nb);
    return b;
}

template <typename T>
inline void stats_hist_float_impl(
    device const T*      x,
    device const float*  edges,
    device float*        sum_out,
    device float*        sumsq,
    device atomic_int*   cnt_out,
    uint P, uint N, uint nb, float offset, uint p_chunk, uint flags,
    uint2 gid)
{
    uint col = gid.x;
    uint split = gid.y;
    if (col >= N) return;
    uint p0 = split * p_chunk;
    uint p1 = min(p0 + p_chunk, P);
    if (p0 >= p1) return;
    bool is_signed = (flags & 1u) != 0;
    bool use_atom  = (flags & 2u) != 0;
    uint n_edges = nb - 1;
    float s = 0.0f;
    float s2 = 0.0f;
    for (uint p = p0; p < p1; ++p) {
        float xf = float(x[p * N + col]);
        s += xf;
        s2 += xf * xf;
        int b = exact_bin(xf, edges, n_edges, offset, nb, is_signed);
        atomic_fetch_add_explicit(&cnt_out[uint(b) * N + col], 1, memory_order_relaxed);
    }
    if (use_atom) {
        atomic_add_f32(&sum_out[col], s);
        atomic_add_f32(&sumsq[col], s2);
    } else {
        sum_out[col] += s;
        sumsq[col] += s2;
    }
}

kernel void stats_hist_fp32(
    device const float*  x       [[buffer(0)]],
    device const float*  edges   [[buffer(1)]],
    device float*        sum_out [[buffer(2)]],
    device float*        sumsq   [[buffer(3)]],
    device atomic_int*   cnt_out [[buffer(4)]],
    constant uint&       P       [[buffer(5)]],
    constant uint&       N       [[buffer(6)]],
    constant uint&       nb      [[buffer(7)]],
    constant float&      offset  [[buffer(8)]],
    constant uint&       p_chunk [[buffer(9)]],
    constant uint&       flags   [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]])
{
    stats_hist_float_impl<float>(x, edges, sum_out, sumsq, cnt_out, P, N, nb, offset, p_chunk, flags, gid);
}

kernel void stats_hist_fp16(
    device const half*   x       [[buffer(0)]],
    device const float*  edges   [[buffer(1)]],
    device float*        sum_out [[buffer(2)]],
    device float*        sumsq   [[buffer(3)]],
    device atomic_int*   cnt_out [[buffer(4)]],
    constant uint&       P       [[buffer(5)]],
    constant uint&       N       [[buffer(6)]],
    constant uint&       nb      [[buffer(7)]],
    constant float&      offset  [[buffer(8)]],
    constant uint&       p_chunk [[buffer(9)]],
    constant uint&       flags   [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]])
{
    stats_hist_float_impl<half>(x, edges, sum_out, sumsq, cnt_out, P, N, nb, offset, p_chunk, flags, gid);
}

kernel void stats_hist_bf16_unsigned(
    device const bfloat* x       [[buffer(0)]],
    device const float*  edges   [[buffer(1)]],
    device float*        sum_out [[buffer(2)]],
    device float*        sumsq   [[buffer(3)]],
    device atomic_int*   cnt_out [[buffer(4)]],
    constant uint&       P       [[buffer(5)]],
    constant uint&       N       [[buffer(6)]],
    constant uint&       nb      [[buffer(7)]],
    constant float&      offset  [[buffer(8)]],
    constant uint&       p_chunk [[buffer(9)]],
    constant uint&       flags   [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]])
{
    stats_hist_float_impl<bfloat>(x, edges, sum_out, sumsq, cnt_out, P, N, nb, offset, p_chunk, flags, gid);
}
"""


@functools.cache
def _stats_lib():
    return torch.mps.compile_shader(_STATS_HIST_SRC)


def stats_and_hist(x: torch.Tensor, bins: torch.Tensor, edges: torch.Tensor, sum_out: torch.Tensor,
                   sumsq_out: torch.Tensor, cnt_out: torch.Tensor, offset: float = 41.0) -> None:
    """Fused MPS pass for ``06_activations.py``: add ``x`` ``[P, N]`` (bf16, fp16 or fp32) into ``sum_out``,
    ``sumsq_out`` (``[N]`` fp32) and ``cnt_out`` (``[2, NB, N]`` or ``[NB, N]`` int32) in one read of ``x``."""
    x = x.contiguous()
    P, N = x.shape
    if P == 0 or N == 0:
        return
    # Split along P so GPU occupancy stays high even for narrower layers, capping splits to limit atomic contention.
    splits = max(1, min(8, (P + 255) // 256))
    p_chunk = (P + splits - 1) // splits
    lib = _stats_lib()
    cnt_flat = cnt_out.view(-1)
    if x.dtype == torch.bfloat16 and cnt_out.dim() == 3:
        lib.stats_hist_bf16(x, bins.contiguous(), sum_out, sumsq_out, cnt_flat,
                            P, N, p_chunk, 1 if splits > 1 else 0, threads=(N, splits))
    else:
        nb = len(edges) + 1
        flags = (1 if cnt_out.dim() == 3 else 0) | (2 if splits > 1 else 0)
        fn = {torch.float32: lib.stats_hist_fp32, torch.float16: lib.stats_hist_fp16,
              torch.bfloat16: lib.stats_hist_bf16_unsigned}[x.dtype]
        fn(x, edges.contiguous(), sum_out, sumsq_out, cnt_flat,
           P, N, nb, float(offset), p_chunk, flags, threads=(N, splits))


# ------------------------------------------------------------ fast unit lower-triangular inverse & delta_lw

_DELTA_PATTERN_SRC = r"""
#include <metal_stdlib>
using namespace metal;

kernel void tril_inv_16(
    device const float* L   [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant uint&      T   [[buffer(2)]],
    constant uint&      NB  [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]])
{
    uint m = tg / NB;
    uint blk = tg % NB;
    uint r0 = blk * 16;
    uint base = m * T * T;
    threadgroup float l_blk[16][16];
    for (uint r = 0; r < 16; ++r) {
        uint gr = r0 + r;
        uint gc = r0 + tid;
        float v = (gr < T && gc < T) ? L[base + gr * T + gc] : 0.0f;
        l_blk[r][tid] = (r > tid) ? v : ((r == tid) ? 1.0f : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float col[16];
    for (uint r = 0; r < 16; ++r) col[r] = (r == tid) ? 1.0f : 0.0f;
    for (uint r = tid + 1; r < 16; ++r) {
        float acc = 0.0f;
        for (uint k = tid; k < r; ++k) acc += l_blk[r][k] * col[k];
        col[r] = -acc;
    }
    uint gc = r0 + tid;
    if (gc < T) {
        for (uint r = 0; r < 16; ++r) {
            uint gr = r0 + r;
            if (gr < T) out[base + gr * T + gc] = col[r];
        }
    }
}

kernel void delta_lw_f32(
    device const float* qk   [[buffer(0)]],
    device const float* kk   [[buffer(1)]],
    device const float* gc   [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device float*       L    [[buffer(4)]],
    device float*       W    [[buffer(5)]],
    constant uint&      T    [[buffer(6)]],
    constant uint&      HV   [[buffer(7)]],
    constant uint&      HK   [[buffer(8)]],
    constant uint&      REP  [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint s = gid.x;
    uint t = gid.y;
    uint bh = gid.z;
    if (s >= T || t >= T) return;
    uint b = bh / HV;
    uint h = bh % HV;
    uint hk = h / REP;
    uint out_idx = (bh * T + t) * T + s;
    if (s > t) {
        L[out_idx] = 0.0f;
        W[out_idx] = 0.0f;
        return;
    }
    uint k_idx = ((b * HK + hk) * T + t) * T + s;
    float gam = exp(gc[bh * T + t] - gc[bh * T + s]);
    W[out_idx] = qk[k_idx] * gam;
    L[out_idx] = (s == t) ? 1.0f : (beta[bh * T + t] * kk[k_idx] * gam);
}
"""


@functools.cache
def _delta_pattern_lib():
    return torch.mps.compile_shader(_DELTA_PATTERN_SRC)


def unit_tril_inv(L: torch.Tensor) -> torch.Tensor:
    """Invert batched unit lower-triangular matrices ``L`` ``[..., T, T]`` on MPS: exact ``16 × 16``
    diagonal inverses in Metal threadgroup memory, then block doubling."""
    shape = L.shape
    T = shape[-1]
    if T <= 1:
        return torch.ones_like(L) if T == 1 else L.clone()
    Lc = L.float().contiguous().view(-1, T, T)
    M = Lc.shape[0]
    C = 16
    nb = (T + C - 1) // C
    out = torch.zeros_like(Lc)
    _delta_pattern_lib().tril_inv_16(Lc, out, T, nb, threads=(M * nb * 16,), group_size=(16,))
    s = C
    while s < T:
        n_pairs = T // (2 * s)
        if n_pairs > 0:
            st = (T * T, 2 * s * (T + 1), T, 1)
            A11 = out.as_strided((M, n_pairs, s, s), st, 0)
            A22 = out.as_strided((M, n_pairs, s, s), st, s * (T + 1))
            L21 = Lc.as_strided((M, n_pairs, s, s), st, s * T)
            out21 = out.as_strided((M, n_pairs, s, s), st, s * T)
            out21.copy_(-(A22 @ (L21 @ A11)))
        rem0 = n_pairs * 2 * s
        rem1 = rem0 + s
        if rem1 < T:
            out[:, rem1:T, rem0:rem1] = -(
                out[:, rem1:T, rem1:T] @ (Lc[:, rem1:T, rem0:rem1] @ out[:, rem0:rem1, rem0:rem1])
            )
        s *= 2
    return out.to(L.dtype).view(shape)


def delta_lw(qk: torch.Tensor, kk: torch.Tensor, gc: torch.Tensor, beta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused MPS builder of ``L`` and ``W`` (``[B, Hv, T, T]`` fp32) for ``layers.delta_pattern``."""
    B, HK, T, _ = qk.shape
    HV = gc.shape[1]
    L = torch.empty(B, HV, T, T, device=qk.device, dtype=torch.float32)
    W = torch.empty(B, HV, T, T, device=qk.device, dtype=torch.float32)
    _delta_pattern_lib().delta_lw_f32(
        qk.float().contiguous(), kk.float().contiguous(), gc.float().contiguous(), beta.float().contiguous(),
        L, W, T, HV, HK, HV // HK, threads=(T, T, B * HV),
    )
    return L, W


# ------------------------------------------------------------ QK neurons' delta rule (qk_neurons.sides)

def _delta_sides_src(max_d: int) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;

kernel void delta_sides_p1(
    device const float* k      [[buffer(0)]],
    device const float* q      [[buffer(1)]],
    device const float* v      [[buffer(2)]],
    device const float* beta   [[buffer(3)]],
    device const float* decay  [[buffer(4)]],
    device const float* s0     [[buffer(5)]],
    device float*       o      [[buffer(6)]],
    device float*       u_out  [[buffer(7)]],
    device float*       sT     [[buffer(8)]],
    constant uint&      T      [[buffer(9)]],
    constant uint&      HV     [[buffer(10)]],
    constant uint&      HK     [[buffer(11)]],
    constant uint&      REP    [[buffer(12)]],
    constant uint&      DK     [[buffer(13)]],
    constant uint&      DV     [[buffer(14)]],
    constant uint&      S0_REP [[buffer(15)]],
    constant uint&      FLAGS  [[buffer(16)]],
    uint j   [[thread_position_in_threadgroup]],
    uint bh  [[threadgroup_position_in_grid]])
{{
    uint b = bh / HV;
    uint h = bh % HV;
    uint hk = h / REP;
    bool init = (FLAGS & 1u) != 0;
    bool fin  = (FLAGS & 4u) != 0;
    threadgroup float sh_k[{max_d}];
    threadgroup float sh_q[{max_d}];
    float S[{max_d}];
    if (j < DV) {{
        if (init) {{
            uint b0 = b / S0_REP;
            uint base0 = (b0 * HV + h) * DK * DV + j;
            for (uint c = 0; c < DK; ++c) S[c] = s0[base0 + c * DV];
        }} else {{
            for (uint c = 0; c < DK; ++c) S[c] = 0.0f;
        }}
    }}
    for (uint t = 0; t < T; ++t) {{
        uint kq_base = ((b * T + t) * HK + hk) * DK;
        for (uint c = j; c < DK; c += DV) {{
            sh_k[c] = k[kq_base + c];
            sh_q[c] = q[kq_base + c];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j < DV) {{
            uint hv_idx = (b * T + t) * HV + h;
            float dec = decay[hv_idx];
            float bet = beta[hv_idx];
            float ks = 0.0f;
            for (uint c = 0; c < DK; ++c) {{
                float sc = S[c] * dec;
                S[c] = sc;
                ks += sh_k[c] * sc;
            }}
            float uu = (v[hv_idx * DV + j] - ks) * bet;
            float ot = 0.0f;
            for (uint c = 0; c < DK; ++c) {{
                float sc = S[c] + sh_k[c] * uu;
                S[c] = sc;
                ot += sh_q[c] * sc;
            }}
            o[hv_idx * DV + j] = ot;
            u_out[hv_idx * DV + j] = uu;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (fin && j < DV) {{
        uint baseT = (b * HV + h) * DK * DV + j;
        for (uint c = 0; c < DK; ++c) sT[baseT + c * DV] = S[c];
    }}
}}

kernel void delta_sides_p2(
    device const float* k      [[buffer(0)]],
    device const float* q      [[buffer(1)]],
    device const float* u      [[buffer(2)]],
    device const float* decay  [[buffer(3)]],
    device const float* s0     [[buffer(4)]],
    device const float* gr     [[buffer(5)]],
    device float*       rsq_vh [[buffer(6)]],
    constant uint&      T      [[buffer(7)]],
    constant uint&      HV     [[buffer(8)]],
    constant uint&      HK     [[buffer(9)]],
    constant uint&      REP    [[buffer(10)]],
    constant uint&      DK     [[buffer(11)]],
    constant uint&      DV     [[buffer(12)]],
    constant uint&      S0_REP [[buffer(13)]],
    constant uint&      INIT   [[buffer(14)]],
    uint c   [[thread_position_in_threadgroup]],
    uint bh  [[threadgroup_position_in_grid]])
{{
    uint b = bh / HV;
    uint h = bh % HV;
    uint hk = h / REP;
    threadgroup float sh_u[{max_d}];
    threadgroup float sh_gr[{max_d}];
    float S[{max_d}];
    if (c < DK) {{
        if (INIT != 0) {{
            uint b0 = b / S0_REP;
            uint base0 = ((b0 * HV + h) * DK + c) * DV;
            for (uint j = 0; j < DV; ++j) S[j] = s0[base0 + j];
        }} else {{
            for (uint j = 0; j < DV; ++j) S[j] = 0.0f;
        }}
    }}
    for (uint t = 0; t < T; ++t) {{
        uint hv_idx = (b * T + t) * HV + h;
        uint base_v = hv_idx * DV;
        for (uint j = c; j < DV; j += DK) {{
            sh_u[j] = u[base_v + j];
            sh_gr[j] = gr[base_v + j];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c < DK) {{
            uint kq_idx = ((b * T + t) * HK + hk) * DK + c;
            float dec = decay[hv_idx];
            float kc = k[kq_idx];
            float qc = q[kq_idx];
            float acc = 0.0f;
            for (uint j = 0; j < DV; ++j) {{
                float sc = S[j] * dec + kc * sh_u[j];
                S[j] = sc;
                float g = sc * sh_gr[j];
                acc += g * g;
            }}
            rsq_vh[hv_idx * DK + c] = qc * qc * acc;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
}}
"""


@functools.cache
def _delta_sides_lib(max_d: int):
    return torch.mps.compile_shader(_delta_sides_src(max_d))


def supports_delta_sides(dk: int, dv: int) -> bool:
    return dk <= 256 and dv <= 256


def delta_sides(k, q, v, beta, decay, gate, eps, s0=None, keep=False, final=False):
    """``qk_neurons._rule`` on MPS: two-pass Metal recurrence (zero atomics, deterministic)."""
    k, q, v, beta, decay = (x.float().contiguous() for x in (k, q, v, beta, decay))
    B, T, HK, DK = k.shape
    HV, DV = v.shape[2:]
    max_d = 128 if max(DK, DV) <= 128 else 256
    lib = _delta_sides_lib(max_d)
    f32 = dict(device=v.device, dtype=torch.float32)
    o = torch.empty(B, T, HV, DV, **f32)
    u = torch.empty(B, T, HV, DV, **f32)
    sT = torch.empty(B, HV, DK, DV, **f32) if final else o
    init = s0 is not None
    s0_c = s0.float().contiguous() if init else o
    s0_rep = (B // s0_c.shape[0]) if init else 1
    flags = (1 if init else 0) | 2 | (4 if final else 0)
    lib.delta_sides_p1(
        k, q, v, beta, decay, s0_c, o, u, sT, T, HV, HK, HV // HK, DK, DV, s0_rep, flags,
        threads=(B * HV * DV,), group_size=(DV,),
    )
    gr = (gate * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)).contiguous()
    rsq_vh = torch.empty(B, T, HV, DK, **f32)
    lib.delta_sides_p2(
        k, q, u, decay, s0_c, gr, rsq_vh, T, HV, HK, HV // HK, DK, DV, s0_rep, 1 if init else 0,
        threads=(B * HV * DK,), group_size=(DK,),
    )
    rsq = rsq_vh.view(B, T, HK, HV // HK, DK).sum(3)
    return o, rsq.view(B, T, HK * DK).sqrt(), u if keep else None, gr, sT if final else None
