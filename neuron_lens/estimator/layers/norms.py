"""Layer map dataclasses, norm derivatives, RoPE helpers, and shared linear primitives."""
from typing import NamedTuple

import torch
import torch.nn.functional as F

from neuron_lens.estimator.kernels import mps as mps_kernels
from neuron_lens.estimator.rules import (
    HALF_RULE_BETA, act_factor, attention, check_layer, delta_parts,
    gate_in_q, gate_proj, is_centred, is_gated, mlp_act, norm_eps, norm_weight,
)

try:
    from neuron_lens.estimator.kernels import cuda as kernels
except ImportError:  # no Triton (macOS): the cores run in torch (or Metal on MPS)
    kernels = None

CHUNK = 32  # DeltaNet's chunk length (positions) for the derivative's chunked passes
MLP_CHUNK = 16  # rows per tiled contracted-MLP chunk (keeps [chunk, d, d] small and BMMs compute-bound)


class Norm(NamedTuple):
    """A norm's map at the valid rows: ``a`` ``[N, d]``, its scale times its rsqrt (the LN rule),
    after the centring where ``c`` (a LayerNorm); for the true derivative (``rules="true"``) also
    its (centred) input ``x`` and rsqrt ``r``."""
    a: torch.Tensor
    x: torch.Tensor | None
    r: torch.Tensor | None
    c: bool


class RouterMap(NamedTuple):
    """A Block Attention Residual (BAR) router's exact linearization map at valid positions:
    softmax weights ``w`` ``[N, S_n]``, stacked source values ``vals`` ``[N, S_n, d]``, and key-norm
    logit derivatives ``u`` ``[N, S_n, d]`` = ``ρ q − (ρ³ (q·v)/d) v`` (all fp32)."""
    w: torch.Tensor
    vals: torch.Tensor
    u: torch.Tensor


class Attention(NamedTuple):
    """A softmax-attention mixer's map. Optional parts are ``None`` where the layer lacks them."""
    wq: torch.Tensor | None  # [Hq·hd, d]; [Hq·2hd, d] with an output gate (per head the query rows, then the gate's,
    # Qwen3.5's q_proj as it is, Olmicro's q_proj and attn_gate interleaved so)
    wk: torch.Tensor | None
    wv: torch.Tensor | None  # None: the value is the raw key
    wqkv: torch.Tensor | None  # [H·3hd, d]: one fused projection (per head the query, key, value rows); then wq, wk, wv are None
    wo: torch.Tensor
    q: torch.Tensor | None  # [N, Hq, hd], [N, Hq, 1], [hd]: queries before q_norm, its rsqrt and scale (OLMo's over
    # the whole projection: [N, Hq·hd], [N, 1], [Hq·hd])
    rq: torch.Tensor | None
    wqn: torch.Tensor | None
    k: torch.Tensor | None  # the same for keys
    rk: torch.Tensor | None
    wkn: torch.Tensor | None
    v: torch.Tensor | None  # [N, Hk, hd], [N, Hk, 1]: values before their weightless norm, its rsqrt
    rv: torch.Tensor | None
    cos: torch.Tensor  # [N, 1, rd]: RoPE on the first rd dims of each head
    sin: torch.Tensor
    qr: torch.Tensor  # [Hk, g·N, hd]: normed, rotated queries, grouped by key head
    kr: torch.Tensor  # [Hk, Tp, hd]: normed, rotated keys
    vn: torch.Tensor  # [Hk, Tp, hd]: the values mixed
    kc: torch.Tensor  # [Hk, Tp, hd]: the keys and values centred over the T positions (the derivative's: see Precision)
    vc: torch.Tensor
    p: torch.Tensor  # [Hk, g·N, Tp]: attention probabilities
    o: torch.Tensor | None  # [N, Hq·hd]: the output before its gate, σ(gate), σ'(gate)
    sg: torch.Tensor | None
    dsg: torch.Tensor | None
    scale: float
    s0: int
    rx: torch.Tensor | None = None  # [N, d]: the input norm's (centred) input (scores' norm: q/k without q/k norms, or output gate)
    qu: torch.Tensor | None = None  # [N, Hq, hd], [N, Hk, hd]: the projections of the input norm's radial direction
    ku: torch.Tensor | None = None  # (a x̂ r, no bias); the queries' and keys' tangents lose it (the scores' norm)
    gu: torch.Tensor | None = None  # [N, Hq·hd]: the output gate's radial direction (gated attention)
    key_shift: int = 0  # first key_shift dims of each key come from position t − 1 (Daughter)
    p_valid: torch.Tensor | None = None  # [Hk, g·N, N] contiguous slice p[..., s0:s0+N]
    q_silu_d: torch.Tensor | None = None  # [N, Hq, hd] fp32: σ(q_pre) for TGA/bTGA Q SiLU identity rule
    k_silu_d: torch.Tensor | None = None  # [N, Hk, hd] fp32: σ(k_pre) for TGA/bTGA K SiLU identity rule
    B: torch.Tensor | None = None  # [Hq, hd, hd] fp32: per-head bilinear routing matrix B_h (bTGA)


class DeltaNet(NamedTuple):
    """A Gated DeltaNet mixer's map. Head tensors are ``[Hv, ·, ·]`` (key heads repeated to value
    heads); ``1`` marks valid rows, no suffix all ``T`` positions, ``Tp`` all positions padded to
    whole chunks of ``CHUNK`` (``n`` chunks)."""
    w_qkv: torch.Tensor  # [C, d]: q, k, v channels
    w_z: torch.Tensor  # [Hv·dv, d]
    w_b: torch.Tensor  # [Hv, d]
    w_a: torch.Tensor  # [Hv, d]
    w_out: torch.Tensor  # [d, Hv·dv]
    wc: torch.Tensor  # [C, K]: the depthwise convolution
    sc: torch.Tensor  # [N, C]: σ of the convolution's output (identity rule for its SiLU)
    q0: torch.Tensor  # [N, Hk, dk], [N, Hk, 1]: queries before their L2 norm, and its rsqrt
    rq0: torch.Tensor
    k0: torch.Tensor
    rk0: torch.Tensor
    q: torch.Tensor  # [Hv, Tp, dk]: normed, scaled queries
    k: torch.Tensor  # [Hv, Tp, dk]: normed keys
    u: torch.Tensor  # [Hv, Tp, dv]: pseudo-values
    vmc: torch.Tensor  # [Hv, Tp, dv]: V − C U, C = (K Kᵀ) ⊙ Γ (strictly lower): β's move
    beta: torch.Tensor  # [Hv, Tp]
    gc: torch.Tensor  # [Hv, Tp]: cumulative log decay (constant over the padding)
    hku: torch.Tensor  # [Hv, n, dk, dv]: the memory at each chunk's start, Σ Γ k_s u_sᵀ
    tinv: torch.Tensor  # [Hv, n, C, C]: each chunk's (I + diag(β) C)⁻¹
    qkd: torch.Tensor  # [Hv, n, C, C]: (Q Kᵀ) ⊙ Γ within each chunk; (K Kᵀ) ⊙ Γ, strictly lower
    kkd: torch.Tensor
    qh: torch.Tensor  # [Hv, Tp, dv]: queries, keys through the memory at their chunk's start
    kh: torch.Tensor
    db: torch.Tensor  # [N, Hv]: σ'(b), dβ/db
    dga: torch.Tensor  # [N, Hv]: dg/da
    oh: torch.Tensor  # [N, Hv, dv]: o · r (unit-rms output before the output norm's scale), for o_norm's true derivative
    zo: torch.Tensor  # [N, Hv, dv]: ½ · r · w_norm · silu(z): o's way to y (after o_norm's projection)
    zg: torch.Tensor  # [N, Hv, dv]: norm(o) · σ(z): z's way (β_z = 1 for Euler degree 1; identity rule for silu)
    s0: int
    rx: torch.Tensor | None = None  # [N, d]: the input norm's (centred) input (the scores' norm for a and b)
    bu: torch.Tensor | None = None  # [N, Hv]: w_b (a x̂ r), the radial part subtracted from w_b x_n
    au: torch.Tensor | None = None  # [N, Hv]: w_a (a x̂ r), the radial part subtracted from w_a x_n
    B: torch.Tensor | None = None  # [Hk, dk, dk] fp32: per-head bilinear routing matrix B_h (bGDN)
    zu: torch.Tensor | None = None  # [N, Hv, dv] fp32: w_z (a x̂ r), radial part for sigmoid output gate
    gate_sigmoid: bool = False  # True for Sprout's sigmoid output gate (true product rule + _scores_norm)


class MoE(NamedTuple):
    """A sparse MLP's map: experts (``[E, 2I, d]`` gate and up rows, ``[E, d, I]`` down) at the
    ``M = N·k`` (position, slot) pairs, sorted by expert; an optional shared expert behind an
    optional sigmoid gate."""
    w_gu: torch.Tensor
    w_dn: torch.Tensor
    w_r: torch.Tensor  # [E, d]: the router
    pos: torch.Tensor  # [M]: each pair's row, in expert order
    inv: torch.Tensor  # [N, k]: each (row, slot)'s pair in that order
    offs: torch.Tensor  # [E]: int32, where each expert's pairs end
    slot_w: torch.Tensor  # [N, k], [N, k]: routing weights, and the experts
    idx: torch.Tensor
    cg: torch.Tensor  # [M, I], [M, I]: SwiGLU's gate and up factors (identity, half rules)
    cu: torch.Tensor
    eo: torch.Tensor  # [N, k, d]: each chosen expert's output (the router's term)
    sh: tuple | None  # the shared expert's (w_gate, w_up, w_down, cg [N, Is], cu [N, Is])
    ws: torch.Tensor | None  # [1, d]: the shared expert's gate
    sg: torch.Tensor | None  # [N, 1], [N, 1]: σ(s), σ'(s)
    dsg: torch.Tensor | None
    so: torch.Tensor | None  # [N, d]: the shared expert's output before its gate
    p_all: torch.Tensor | None  # [N, E]: the router's softmax over every expert, where the chosen ones' weights are its
    # values, not renormalised over the top k (OLMoE); None where they are
    rx: torch.Tensor | None = None  # [N, d]: the MLP input norm's (centred) input (the scores' norm for router & shared gate)
    ru: torch.Tensor | None = None  # [N, E]: w_r (a x̂ r), the radial part subtracted from w_r x_n
    su: torch.Tensor | None = None  # [N, 1]: w_s (a x̂ r), the radial part subtracted from w_s x_n (shared gate)


class DenseMLP(NamedTuple):
    """A dense MLP's map: ``W_d (cg ⊙ W_g x + cu ⊙ W_u x)``, gated, or ``W_d (cg ⊙ W_g x)`` (``wu``, ``cu`` None)."""
    wg: torch.Tensor
    wu: torch.Tensor | None
    wd: torch.Tensor
    cg: torch.Tensor  # [N, d_ff]: the gate's factor (identity, half rules; or act'(g)·up); ungated: φ(g) or act'(g)
    cu: torch.Tensor | None  # [N, d_ff]: the up projection's factor (β·act(g); or act(g))


class MLPChunk(NamedTuple):
    """A slice of rows of a layer's dense MLP and its surrounding norms (for tiled contracted sweeps)."""
    mlp: DenseMLP
    n2: Norm | None
    post2: Norm | None
    s: torch.Tensor | None
    fp8: bool = False


class Layer(NamedTuple):
    n1: Norm | None  # None: the mixer reads the residual itself (OLMo 2 and 3 norm only the sublayers' outputs)
    mix: Attention | DeltaNet
    post1: Norm | None
    n2: Norm | None
    mlp: DenseMLP | MoE
    post2: Norm | None
    s: torch.Tensor | None  # []: the layer scalar
    parallel: bool  # both sublayers read the layer's input (GPT-NeoX)
    fp8: bool = False  # unbiased stochastic-rounded FP8 on Hopper+ GPUs (use_fast_accum=False)
    r_attn: RouterMap | None = None  # BAR router feeding mixer input (None at L0 or non-BAR)
    r_mlp: RouterMap | None = None  # BAR router feeding MLP input (None for non-BAR)
    opens: bool = False  # BAR: layer opens a new cell partial
    closes: bool = False  # BAR: layer closes its cell partial into the bank
    attn_gain: float = 1.0  # BAR: branch_scale * attn_scale
    mlp_gain: float = 1.0  # BAR: branch_scale * mlp_scale
    r_readout: RouterMap | None = None  # BAR: final readout_router map (attached to maps[-1])


# ------------------------------------------------------------------------------------ primal


def _route_primal(router, srcs: list[torch.Tensor], S: int) -> tuple[torch.Tensor, RouterMap | None]:
    """Primal Block Attention Residual (BAR) router + exact linearization map at valid positions ``S:``."""
    if router is None:
        return srcs[0], None
    vals = torch.stack(srcs, dim=0).float()  # [S_n, T, d]
    q = router.query.float()
    b = router.bias.float()
    dots = (vals * q).sum(dim=-1)  # [S_n, T]
    inv_r = torch.rsqrt(vals.square().mean(dim=-1) + router.eps)
    w = (dots * inv_r + b[:, None]).softmax(dim=0)  # [S_n, T]
    out = (w.unsqueeze(-1) * vals).sum(dim=0)  # [T, d]
    vs, ds, ir, ws = vals[:, S:], dots[:, S:], inv_r[:, S:], w[:, S:]
    u = ir.unsqueeze(-1) * q - ((ir.pow(3) * ds) / vs.shape[-1]).unsqueeze(-1) * vs
    return out, RouterMap(w=ws.T.contiguous(), vals=vs.transpose(0, 1).contiguous(), u=u.transpose(0, 1).contiguous())


def _router_jvp(rmap: RouterMap | None, dv_list: list[torch.Tensor]) -> torch.Tensor:
    """Exact forward derivative through a BAR router over ``dv_list`` (each ``[b, N, d]``), without stacking a 4D copy."""
    if rmap is None or len(dv_list) == 1:
        return dv_list[0].float()
    w, vals, u = rmap.w, rmap.vals, rmap.u
    out = w[:, 0][None, :, None] * dv_list[0].float()
    dls = [(dv_list[0].float() * u[:, 0][None]).sum(dim=-1)]
    for s in range(1, len(dv_list)):
        t = dv_list[s].float()
        out = out + w[:, s][None, :, None] * t
        dls.append((t * u[:, s][None]).sum(dim=-1))
    wdl = w[:, 0][None] * dls[0]
    for s in range(1, len(dv_list)):
        wdl = wdl + w[:, s][None] * dls[s]
    for s in range(len(dv_list)):
        out = out + (w[:, s][None] * (dls[s] - wdl)).unsqueeze(-1) * vals[:, s][None]
    return out


def _router_vjp(rmap: RouterMap | None, g: torch.Tensor, dst_list: list[torch.Tensor],
                sl: slice | None = None) -> None:
    """Exact reverse derivative through a BAR router, accumulating into ``dst_list[s][sl]`` (each ``[B_all, N, d]``)."""
    gf = g.float()
    if rmap is None:
        if sl is None:
            dst_list[0] = (dst_list[0].float() + gf).to(dst_list[0].dtype)
        else:
            dst_list[0][sl] = (dst_list[0][sl].float() + gf).to(dst_list[0].dtype)
        return
    w, vals, u = rmap.w, rmap.vals, rmap.u
    gws = [(gf * vals[:, s][None]).sum(dim=-1) for s in range(w.shape[1])]
    wgw = w[:, 0][None] * gws[0]
    for s in range(1, w.shape[1]):
        wgw = wgw + w[:, s][None] * gws[s]
    for s in range(w.shape[1]):
        coeff = w[:, s][None] * (gws[s] - wgw)
        delta = w[:, s][None, :, None] * gf + coeff.unsqueeze(-1) * u[:, s][None]
        if sl is None:
            dst_list[s] = (dst_list[s].float() + delta).to(dst_list[s].dtype)
        else:
            dst_list[s][sl] = (dst_list[s][sl].float() + delta).to(dst_list[s].dtype)

def _normed(norm, x: torch.Tensor):
    """A norm as HF runs it (fp32, centred for a LayerNorm, scaled by ``norm_weight``, shifted by a
    LayerNorm's bias, then the input's dtype), and its rsqrt; no norm (``None``) leaves ``x``."""
    if norm is None:
        return x, None
    xf = x.float()
    if is_centred(norm):
        xf = xf - xf.mean(-1, keepdim=True)
    r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm_eps(norm))
    w, b = norm_weight(norm), getattr(norm, "bias", None)
    y = xf * r
    if w is not None:
        y = y * w.float()
    return (y if b is None else y + b.float()).to(x.dtype), r


def _norm_map(norm, x, r, S: int, exact: bool) -> Norm | None:
    if norm is None:
        return None
    w, c = norm_weight(norm), is_centred(norm)
    a = r[S:] if w is None else w.float() * r[S:]
    xs = x[S:].float() if exact else None
    if exact and c:
        xs = xs - xs.mean(-1, keepdim=True)
    return Norm(a, xs, r[S:] if exact else None, c)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), -1)


def _rope(x, cos, sin):
    """RoPE on the first ``cos.shape[-1]`` dims of the last axis (all of them, or Qwen3.5's
    quarter); ``_rope(x, cos, -sin)`` is its transpose."""
    rd = cos.shape[-1]
    if rd == 0:
        return x
    if rd == x.shape[-1]:
        return x * cos + _rotate_half(x) * sin
    return torch.cat((x[..., :rd] * cos + _rotate_half(x[..., :rd]) * sin, x[..., rd:]), -1)


def _norm_jvp(dx, x, r, w):
    """The true derivative of the RMSNorm ``w·x·r`` over the last dim, applied to ``dx``."""
    return w * r * (dx - x * r.square() * (x * dx).mean(-1, keepdim=True))


def _norm_vjp(gy, x, r, w):
    a = w * gy
    return r * (a - x * r.square() * (x * a).mean(-1, keepdim=True))


def _out_proj(at):
    return at.o_proj if hasattr(at, "o_proj") else at.dense


def _f32(x: torch.Tensor, lin) -> torch.Tensor:
    """``lin`` (a linear layer) applied in fp32."""
    return F.linear(x.float(), lin.weight.float(), None if lin.bias is None else lin.bias.float())


def _qk_normed(norm, t: torch.Tensor):
    """A query or key norm over ``t`` (``[T, H, hd]``): per head (Qwen3, Gemma 4, Sprout 2D/weightless) or over the
    whole projection (OLMo: 1D weight of size ``H·hd``, one rsqrt a position across its heads); ``(normed t, rsqrt, t
    as the map keeps it)``, ``t`` flat for the latter."""
    if norm is None:
        return t, None, t
    w = norm_weight(norm)
    if w is not None and w.ndim == 1 and t.shape[-2] > 1 and w.numel() == t.shape[-2] * t.shape[-1]:
        y, r = _normed(norm, t.flatten(-2))
        return y.view_as(t), r, t.flatten(-2)
    y, r = _normed(norm, t)
    return y, r, t


def _qk_jvp(d, x, r, w):
    """A query or key norm's true derivative on tangents ``[b, N, H, hd]``: per head, or with ``x`` flat (``[N, H·hd]``)
    over the whole projection."""
    return _norm_jvp(d.flatten(-2), x, r, w).view_as(d) if x.dim() == 2 else _norm_jvp(d, x, r, w)


def _qk_vjp(g, x, r, w):
    return _norm_vjp(g.flatten(-2), x, r, w).view_as(g) if x.dim() == 2 else _norm_vjp(g, x, r, w)



def _lin(x: torch.Tensor, w: torch.Tensor, w8=None, seed=None) -> torch.Tensor:
    """``F.linear(x, w)``, or unbiased SR-FP8 ``kernels.linear_fp8_sr`` when ``w8`` is provided."""
    if w8 is not None:
        return kernels.linear_fp8_sr(x, w8[0], w8[1], seed)
    return F.linear(x, w)


def _lin8(x8: torch.Tensor, sx: torch.Tensor, w8, out_dtype: torch.dtype) -> torch.Tensor:
    return kernels.scaled_linear_fp8(x8, sx, w8[0], w8[1], out_dtype)



def _nj(n: Norm | None, dx: torch.Tensor) -> torch.Tensor:
    """A norm's map: the LN rule's scaling, or the true derivative; after the centring ``P = I − 11ᵀ/d``
    for a LayerNorm; the identity where there is no norm."""
    if n is None:
        return dx
    if n.c:
        dx = dx - dx.mean(-1, keepdim=True)
    if n.x is None:
        return dx * n.a
    return n.a * (dx - n.x * n.r.square() * (n.x * dx).mean(-1, keepdim=True))


def _nt(n: Norm | None, gy: torch.Tensor) -> torch.Tensor:
    """``_nj``'s transpose (the true derivative ``a·(I − x̂x̂ᵀ/d)·r`` is symmetric up to the scale's side;
    ``P`` is symmetric and comes last)."""
    if n is None:
        return gy
    g = gy * n.a
    if n.x is not None:
        g = g - n.x * n.r.square() * (n.x * g).mean(-1, keepdim=True)
    return g - g.mean(-1, keepdim=True) if n.c else g


def _dtype(m: Layer) -> torch.dtype:
    return (m.mix.wo if isinstance(m.mix, Attention) else m.mix.w_qkv).dtype



def _scaled(f, x: torch.Tensor, dt: torch.dtype | None = None, *, rescale: bool = True) -> torch.Tensor:
    """``f(x)`` for a linear ``f``: when ``rescale`` (fp16, whose range ends at 65,504), each tangent
    ``x[i]`` enters at unit maximum (cast to ``dt`` if given; the transposes cast their own) and its
    output is scaled back. Skipped on bf16/fp32, which share fp32's exponent range."""
    if not rescale:
        return f(x if dt is None else x.to(dt))
    s = x.abs().amax(dim=tuple(range(1, x.dim())), keepdim=True).clamp_min(1e-30)
    x = x / s
    return f(x if dt is None else x.to(dt)) * s



def _pure_scale(n: Norm | None, rescale: bool) -> bool:
    return n is not None and n.x is None and not n.c and not rescale
