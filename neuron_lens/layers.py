"""Decoder layers as linear maps for the lens estimators (``neuron_lens.transport``), one
implementation per component, composed per layer from what the model's layer holds: a new
architecture built from these parts needs no new map. Qwen3 (dense and MoE), Gemma 4, Qwen3.5 (dense and
MoE), GPT-NeoX (Pythia), OLMo 2 and 3, OLMoE, Olmo Hybrid and Olmicro are covered; ``check`` refuses what is not.

A layer is read as

    a = mix(n1(h));  h_mid = h + post1(a)                                       (mid: h_mid)
    z = mlp(n2(h_mid));  h_out = (h_mid + post2(z)) · s

with ``post1``, ``post2`` (norms on the sublayers' outputs) and the layer scalar ``s`` optional
(Gemma 4 has them, Olmicro the norms), and ``n1``, ``n2`` optional too (OLMo 2 and 3 norm only the sublayers' outputs, so each sublayer
reads the residual itself; Olmo Hybrid's attention layers are built so, its DeltaNet layers pre-norm), or as a
parallel block (GPT-NeoX's ``use_parallel_residual``), where both
sublayers read the layer's input and write its output:

    h_out = h + mix(n1(h)) + mlp(n2(h))                                         (mid: h)

so ``mid``, the residual the MLP reads, is the layer's input. Projections may carry biases, which
enter the primal only. On a document every part becomes a fixed linear map under RelP's rules,
applied by operation wherever the operation sits (``neuron_lens.rules`` states them for autograd,
the tests' reference):

- **norms** (RMSNorm, scale ``w``, ``1 + w`` for zero-centred norms, or none; LayerNorm, which
  centres first and adds a bias) take the LN rule, their rsqrt held (a LayerNorm's centring is
  linear and stays); ``rules="true"`` keeps their true derivative, and the dense MLP's (media fits);
- **activations** ``x · g(x)`` (SiLU, GELU-tanh, GELU) take the identity rule, ``g(x) dx``;
- **elementwise feature products**, two feature-like factors multiplied elementwise, take the
  half rule: SwiGLU's ``act(g) · up`` (β = 0.5 on both); DeltaNet's ``norm(o) · silu(z)`` takes
  β_o = 0.5 on ``norm(o)`` (damping the recurrent-state Jacobian) and β_z = 1.0 on ``silu(z)``
  (exact Euler degree-1 conservation, since ``norm(o)`` is degree 0 and ``silu(z)`` under the
  identity rule is degree 1);
- **scalar/sigmoid gates and mixing weights** keep their true derivative: softmax attention's,
  gated attention's ``o · σ(gate)`` (true product rule and σ's true derivative), DeltaNet's ``A``
  (through q, k, β and the decay), a router's weights over its chosen experts, a shared expert's
  sigmoid gate (a router for one expert); so do per-head/score norms: q/k norms, a value norm,
  DeltaNet's L2 norms and DeltaNet's per-head output norm.
- **the scores' input norm:** the LN rule holds a norm's scale so that what reads it linearly decomposes the
  forward pass (``f(x) = A x``); un-normed mixing and routing controls that keep their true derivative — softmax
  attention's queries and keys without q/k norms (GPT-NeoX), gated attention's output gate (Qwen3.5, Olmicro),
  DeltaNet's ``a_proj``/``b_proj`` (decay and write strength), and a sparse MLP's router and shared-expert gate —
  would otherwise answer to a radial rescaling the model ignores, which in Pythia-1.4B compounded 400× through the
  stack. So those controls read their input norm's true derivative, ``a (I − x̂x̂ᵀ/d)``, while the values and feature
  paths keep the LN rule (``Attention.rx``, ``DeltaNet.rx``, ``MoE.rx``). With q/k norms (Qwen3, Gemma 4, Qwen3.5)
  the scores are already scale-free, their norms' true derivative removes the same radial part, and nothing extra is
  needed for queries and keys.

Mixers:

- **Softmax attention:** grouped query heads, q/k norms per head or over the whole projection (OLMo: one rsqrt
  a position across its heads), a weightless value norm (Gemma 4), keys as values (Gemma 4's full layers), RoPE on
  all or the first part of each head (the model's own tables, one per layer type where it has several: Gemma 4,
  OLMo 3), or none (Olmo Hybrid, Olmicro), an output gate (Qwen3.5: ``q_proj`` gives per head the query, then the gate;
  Olmicro: its own projection, ``attn_gate``), or one
  fused projection (GPT-NeoX's ``query_key_value``: per head the query, key and value rows). Masks are
  causal, within a sliding window where the layer has one (key ``s`` seen from ``t`` if
  ``s > t − window``, as HF's), and both ways inside a ``block`` of positions in sliding layers
  (an image, as Gemma 4's vision mask). Masks enter the forward pass only: a masked key's weight is
  0, and so is its derivative.
- **Gated DeltaNet** (Qwen3.5's ``linear_attention``): ``qkv = silu(conv(W_qkv x))`` (a causal
  depthwise convolution of width 4), q and k L2-normed, q scaled by ``d_k^-½``; per value head (two
  per key head) a delta-rule memory ``S_t = e^{g_t} S_{t−1} (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ``,
  read as ``o_t = S_t q_t``, with write strength ``β = σ(W_b x)`` and log decay
  ``g = −e^{A_log} softplus(W_a x + dt_bias)``; then ``norm(o) · silu(W_z x)`` per head, and
  ``W_out``. Olmo Hybrid's has separate projections (``rules.delta_parts``), as many value heads as key heads, values
  wider than keys, and ``β = 2σ(W_b x)`` (``allow_neg_eigval``: the memory's update ``I − β k kᵀ`` may flip ``k``). Unrolled, ``o = A v`` with ``A = W L⁻¹ diag(β)``, ``W = (Q Kᵀ) ⊙ Γ`` (lower
  triangle with its diagonal), ``L = I + diag(β) ((K Kᵀ) ⊙ Γ)`` (strictly lower) and
  ``Γ_ts = e^{gc_t − gc_s}`` for the cumulative log decay ``gc``: attention with a structured
  matrix that does not depend on v. The pseudo-values ``U = L⁻¹ diag(β) V`` are the memory's
  columns: ``S_t = Σ_{s≤t} Γ_ts u_s k_sᵀ``. The derivative runs in chunks of ``CHUNK``
  positions, as flash-linear-attention's kernels run the delta rule: within a chunk as small
  ``Γ``-weighted matrices, across chunks through one ``[d_k, d_v]`` state per tangent and head,
  so no ``[b, Hv, N, T]`` matrix is formed. The decay's tangent ``dgc`` moves the queries and
  keys (``Γ_ts`` moves by ``Γ_ts (dgc_t − dgc_s)``), and ``L⁻¹`` is a forward substitution
  over chunks with each chunk's ``(I + diag(β) C)⁻¹`` (``tinv``) held, so the map is one pass
  forward over the chunks and its transpose one pass back (``_delta_core_jvp``,
  ``_delta_core_vjp``; Triton kernels on CUDA, ``neuron_lens.kernels``).

MLPs: **dense**, gated (SwiGLU or GELU-tanh) or not (GPT-NeoX's GELU), or **sparse**: routed experts weighted by the router's softmax
renormalised over its top k (Qwen3.5's 256 experts, top 8; Qwen3-MoE's 128, top 8) or not (OLMoE's 64, top 8,
whose chosen experts keep their softmax weights, so the weights' derivative runs through every expert's logit), plus an
optional shared expert behind an optional sigmoid gate (Qwen3.5 has one, Qwen3-MoE and OLMoE none).

**Precision.** The primal runs in fp32 at full precision (no TF32: the residual, the norms, softmax attention and
dense MLPs, each layer's weights upcast while it runs; DeltaNet and the sparse MLP take their input in the model's
dtype), and the maps keep the model's dtype for the tangents' products. Each tangent enters a sublayer's map scaled
to unit maximum and leaves it scaled back (the maps are linear), so fp16 (Pythia's own dtype) cannot overflow. Keys and values enter the scores and the derivative centred
over positions: a component every position shares (Pythia's key and value biases) cancels in the softmax and
in its derivative, whose rows sum to zero, but in bf16 its rounding swamps the part that varies (Pythia-160M's
attention flipped outright, and its R-lens was off by 500× at L0).

Rows are the ``N`` valid positions, as in ``transport``; keys (and DeltaNet's memory) run over all
``T`` positions, padded with masked ones to a multiple of 8 (``Tp``) so that rows of the attention
products stay 16-byte aligned, which cuBLAS's fast kernels need. Tangents enter at valid positions
only, so the convolution and the delta rule's tangents start from zero at the first valid position.

A stack too large to sit on one GPU beside a fit's working set can hold its upper layers in host
memory (``offload``): each moves to the GPU while a pass is at it (``resident``).
"""
import inspect
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F

from neuron_lens import anatomy
from neuron_lens.rules import (
    HALF_RULE_BETA,
    act_factor,
    attention,
    check_layer,
    delta_parts,
    gate_in_q,
    gate_proj,
    is_centred,
    is_gated,
    mlp_act,
    norm_eps,
    norm_weight,
)

from neuron_lens import mps_kernels
try:
    from neuron_lens import kernels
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


# ------------------------------------------------------------------------------------ primal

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
    """A query or key norm over ``t`` (``[T, H, hd]``): per head (Qwen3, Gemma 4) or over the whole projection (OLMo:
    one rsqrt a position across its heads); ``(normed t, rsqrt, t as the map keeps it)``, ``t`` flat for the latter."""
    if norm is None:
        return t, None, t
    if t.shape[-2] > 1 and norm_weight(norm).numel() == t.shape[-2] * t.shape[-1]:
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


def _attention(at, x, cos, sin, mask, S: int, exact: bool):
    """A softmax-attention mixer over a document, in fp32; its output ``[T, d]`` and map (in the model's dtype)."""
    T = x.shape[0]
    tp = mask.shape[1]
    wo = _out_proj(at)
    dt = wo.weight.dtype
    fused = getattr(at, "query_key_value", None)
    gated, wv = is_gated(at), None
    wq = None if fused is not None else at.q_proj.weight
    if fused is not None:  # GPT-NeoX: per head the query, key and value rows, no grouping
        hd, g = at.head_size, 1
        hk = fused.weight.shape[0] // (3 * hd)
        q, k, v = _f32(x, fused).view(T, hk, 3, hd).unbind(2)
    else:
        hd, g = at.head_dim, at.num_key_value_groups
        hk = at.k_proj.weight.shape[0] // hd
        if gated and exact:
            raise ValueError("true derivatives are not written out for gated attention")
        qp = _f32(x, at.q_proj)
        if gate_in_q(at):
            qp = qp.view(T, hk * g, 2 * hd)
            q, gate = qp[..., :hd], qp[..., hd:].reshape(T, -1)
        else:
            q = qp.view(T, hk * g, hd)
            if gated:  # its own projection (Olmicro): the map takes it as Qwen3.5's, its rows after each head's query's
                gate = _f32(x, gate_proj(at))
                wq = torch.cat((at.q_proj.weight.view(hk * g, hd, -1), gate_proj(at).weight.view(hk * g, hd, -1)), 1).reshape(-1, at.q_proj.weight.shape[-1])
        k = _f32(x, at.k_proj).view(T, hk, hd)
        wv = getattr(at, "v_proj", None)
        v = k if wv is None else _f32(x, wv).view(T, hk, hd)
    ks = getattr(at, "key_shift_dims", 0)
    if ks:
        k = torch.cat((F.pad(k[:-1, :, :ks], (0, 0, 0, 0, 1, 0)), k[:, :, ks:]), -1)
    qn_, kn_, vn_ = (getattr(at, n, None) for n in ("q_norm", "k_norm", "v_norm"))
    qn, rq, q = _qk_normed(qn_, q)
    kn, rk, k = _qk_normed(kn_, k)
    vn, rv = (v, None) if vn_ is None else _normed(vn_, v)
    cos, sin = cos.float(), sin.float()
    qr = _rope(qn, cos, sin).transpose(0, 1).reshape(hk, g, T, hd)
    kt, vt = _rope(kn, cos, sin).transpose(0, 1), vn.transpose(0, 1)  # [Hk, T, hd]
    pad = lambda t: F.pad(t, (0, 0, 0, tp - T))  # to [Hk, Tp, hd]
    kc, vc = pad(kt - kt.mean(1, keepdim=True)), pad(vt - vt.mean(1, keepdim=True))
    scores = (qr @ kc[:, None].mT) * at.scaling + mask
    pb = getattr(at, "pos_bias", None)
    if pb is not None:
        scores = scores + F.pad(pb[:, :T, :T].float().view(hk, g, T, T), (0, tp - T))
    p = torch.softmax(scores, -1)
    o = (p @ pad(vt)[:, None]).reshape(hk * g, T, hd).transpose(0, 1).reshape(T, -1)
    sg = torch.sigmoid(gate) if gated else None
    out = _f32(o if sg is None else o * sg, wo)
    part = lambda t: None if t is None else t[S:]
    m = Attention(wq=wq, wk=None if fused is not None else at.k_proj.weight,
                  wv=None if wv is None else wv.weight, wqkv=None if fused is None else fused.weight,
                  wo=wo.weight,
                  q=None if rq is None else q[S:].float(), rq=part(rq),
                  wqn=None if qn_ is None else norm_weight(qn_).float(),
                  k=None if rk is None else k[S:].float(), rk=part(rk),
                  wkn=None if kn_ is None else norm_weight(kn_).float(),
                  v=None if rv is None else v[S:].float(), rv=part(rv),
                  cos=cos[S:].float(), sin=sin[S:].float(),
                  qr=qr[:, :, S:].reshape(hk, -1, hd).to(dt), kr=pad(kt).to(dt), vn=pad(vt).to(dt),
                  kc=kc.to(dt), vc=vc.to(dt), p=p[:, :, S:].reshape(hk, -1, tp).to(dt),
                  o=None if sg is None else o[S:], sg=part(sg),
                  dsg=None if sg is None else sg[S:] * (1 - sg[S:]), scale=float(at.scaling), s0=S,
                  key_shift=ks)
    return out, m


def _scores_norm(m: Attention, norm, h: torch.Tensor, r: torch.Tensor, S: int) -> Attention:
    """The scores' input norm (module docstring): its true derivative is the LN rule's map less a rank-one part per
    position, ``u (x · dx) / d`` with ``u = a x r²`` (``x`` the centred input, ``a`` the scale times ``r``), so
    un-normed queries/keys (without q/k norms) and/or gated attention's output gate lose ``W u · (x · dx / d)``."""
    w = norm_weight(norm)
    x = h[S:].float()
    if is_centred(norm):
        x = x - x.mean(-1, keepdim=True)
    rr = r[S:].float()
    u = (1 if w is None else w.float()) * x * rr
    rx = x * rr.square()
    N, hk, _, hd = len(x), m.qr.shape[0], m.qr.shape[1], m.qr.shape[2]
    qu = ku = gu = None
    if m.wqn is None:
        if m.wqkv is not None:
            qu, ku = F.linear(u, m.wqkv.float()).view(N, hk, 3, hd)[:, :, :2].unbind(2)
        elif m.sg is None:
            qu, ku = F.linear(u, m.wq.float()).view(N, -1, hd), F.linear(u, m.wk.float()).view(N, hk, hd)
        else:
            qgu = F.linear(u, m.wq.float()).view(N, -1, 2 * hd)
            qu, gu = qgu[..., :hd], qgu[..., hd:].reshape(N, -1)
            ku = F.linear(u, m.wk.float()).view(N, hk, hd)
    elif m.sg is not None:
        gu = F.linear(u, m.wq.float()).view(N, -1, 2 * hd)[..., hd:].reshape(N, -1)
    return m._replace(rx=rx, qu=qu, ku=ku, gu=gu)


def attention_map(model, i: int, x: torch.Tensor) -> Attention:
    """Layer ``i``'s attention over a whole document, ``x`` ``[T, d]`` its normalized input, every position a
    query: for reading what a head did at one position (``sources.HeadSources``)."""
    T, dev, at = x.shape[0], x.device, attention(model.layers[i])
    tp = -(-T // 8) * 8
    mask = torch.full((T, tp), float("-inf"), device=dev).triu(1)
    window = getattr(at, "sliding_window", None)
    if window is not None:
        mask = mask.masked_fill(torch.arange(tp, device=dev)[None] <= torch.arange(T, device=dev)[:, None] - window, float("-inf"))
    rot = getattr(model, "rotary_emb", None)
    if rot is None:  # no RoPE (Olmo Hybrid)
        c = s = x.new_ones(1, T, 0)
    else:
        typed = "layer_type" in inspect.signature(rot.forward).parameters  # Gemma 4, OLMo 3: one table per layer type
        c, s = rot(x[None], torch.arange(T, device=dev)[None], *((model.config.layer_types[i],) if typed else ()))
    return _attention(at, x, c[0, :, None], s[0, :, None], mask, 0, False)[1]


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
    rep = hv // hk
    qh = (qn * dk ** -0.5).repeat_interleave(rep, 1).transpose(0, 1)  # [Hv, T, dk]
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
    y = (on * F.silu(z)).reshape(T, -1).to(dt)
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
              zo=(HALF_RULE_BETA * ao[S:] * w.norm.weight.float() * F.silu(z[S:])).contiguous(),
              zg=(on[S:] * torch.sigmoid(z[S:])).contiguous(), s0=S)
    return out, m


def _delta_scores_norm(m: DeltaNet, norm, h: torch.Tensor, r: torch.Tensor, S: int) -> DeltaNet:
    """The scores' input norm for DeltaNet's un-normed mixing controls (``w_a``, ``w_b``): as ``_scores_norm``,
    their tangents lose ``W u (x · dx / d)`` with ``u = a x r²``."""
    w = norm_weight(norm)
    x = h[S:].float()
    if is_centred(norm):
        x = x - x.mean(-1, keepdim=True)
    rr = r[S:].float()
    u = (1 if w is None else w.float()) * x * rr
    return m._replace(rx=x * rr.square(), bu=F.linear(u, m.w_b.float()), au=F.linear(u, m.w_a.float()))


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
    qh = (_l2(q0)[0] * dk ** -0.5).transpose(1, 2)  # [B, Hk, T, dk]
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
    return DeltaPattern(A, c, q0, k0, w.norm.weight.float() * r * F.silu(z), *u)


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
    qh_s = (_l2(q0_s.view(DB, S, hk, dk))[0] * dk ** -0.5).transpose(1, 2)  # [DB, Hk, S, dk]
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


def _gmm(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Rows of ``x`` (``[S, in]``, grouped by expert) times their expert's ``w`` (``[E, out, in]``,
    as HF stores expert weights); ``offs`` (``[E]``, int32) ends each expert's rows."""
    return F.grouped_mm(x, w.transpose(1, 2), offs=offs)


def _moe(mlp, x, S: int):
    """The sparse MLP over a document; its output ``[T, d]`` and map."""
    T, d, dt = *x.shape, x.dtype
    ex, router = mlp.experts, mlp.gate
    logits, w_slot, idx = router(x)  # [T, k]: the chosen experts' weights (renormalised, or not: OLMoE), experts
    I, k, E = ex.intermediate_dim, idx.shape[-1], ex.num_experts
    flat = idx.flatten()
    order = torch.argsort(flat, stable=True)  # pairs (position·k + slot) in expert order
    pos_all = order // k
    offs = torch.bincount(flat, minlength=E).cumsum(0).to(torch.int32)
    gu = _gmm(x[pos_all], ex.gate_up_proj, offs)
    gate, up = gu[:, :I], gu[:, I:]
    eo = _gmm(ex.act_fn(gate) * up, ex.down_proj, offs)
    w_all = w_slot.flatten()[order]
    out = torch.zeros(T, d, device=x.device, dtype=torch.float32)
    out.index_add_(0, pos_all, eo.float() * w_all[:, None].float())
    sh, ws, sg1, dsg, so1 = None, None, None, None, None
    shared = getattr(mlp, "shared_expert", None)
    if shared is not None:
        so, sm = _dense(shared, x, S, False)
        gate_s = getattr(mlp, "shared_expert_gate", None)
        sg = torch.ones(T, 1, device=x.device) if gate_s is None else \
            torch.sigmoid(F.linear(x, gate_s.weight).float())  # [T, 1]
        out = out + sg * so.float()
        sh = (sm.wg, sm.wu, sm.wd, sm.cg, sm.cu)
        ws, sg1, so1 = None if gate_s is None else gate_s.weight, sg[S:], so[S:].float()
        dsg = sg1 * (1 - sg1)
    # The valid rows' pairs, still in expert order.
    keep = pos_all >= S
    g, u = gate[keep].float(), up[keep].float()
    eo_slot = torch.empty(T * k, d, device=x.device, dtype=torch.float32)
    eo_slot[order] = eo.float()
    inv = torch.empty(len(order) - S * k, dtype=torch.long, device=x.device)
    inv[order[keep] - S * k] = torch.arange(len(inv), device=x.device)
    m = MoE(w_gu=ex.gate_up_proj, w_dn=ex.down_proj, w_r=router.weight,
            pos=pos_all[keep] - S, inv=inv.view(-1, k),
            offs=torch.bincount(flat[order[keep]], minlength=E).cumsum(0).to(torch.int32),
            slot_w=w_slot[S:].float(), idx=idx[S:],
            cg=(HALF_RULE_BETA * act_factor(ex.act_fn, g) * u).to(dt), cu=(HALF_RULE_BETA * ex.act_fn(g)).to(dt),
            eo=eo_slot.view(T, k, d)[S:], sh=sh, ws=ws, sg=sg1, dsg=dsg, so=so1,
            p_all=None if getattr(router, "norm_topk_prob", True) else torch.softmax(logits[S:].float(), -1))
    return out.to(dt), m


def _moe_scores_norm(m: MoE, norm, h: torch.Tensor, r: torch.Tensor, S: int) -> MoE:
    """The scores' input norm for a sparse MLP's un-normed router and shared-expert gate: as ``_scores_norm``,
    their tangents lose ``W u (x · dx / d)`` with ``u = a x r²``."""
    w = norm_weight(norm)
    x = h[S:].float()
    if is_centred(norm):
        x = x - x.mean(-1, keepdim=True)
    rr = r[S:].float()
    u = (1 if w is None else w.float()) * x * rr
    su = None if m.ws is None else F.linear(u, m.ws.float())
    return m._replace(rx=x * rr.square(), ru=F.linear(u, m.w_r.float()), su=su)


def _dense(mlp, x, S: int, exact: bool):
    """A dense MLP's output ``[T, d]`` (in fp32) and map, its factors at rows ``S:``. Gated: the identity and
    half rules' (``β·φ(g)·up``, ``β·act(g)``), or the true derivative's (``act'(g)·up``, ``act(g)``);
    ungated (GPT-NeoX's ``dense_h_to_4h``, ``dense_4h_to_h``): ``φ(g)``, or ``act'(g)``."""
    act = mlp_act(mlp)
    gated = hasattr(mlp, "gate_proj")
    wg, wu, wd = (mlp.gate_proj, mlp.up_proj, mlp.down_proj) if gated else (mlp.dense_h_to_4h, None, mlp.dense_4h_to_h)
    dt = wd.weight.dtype
    gate = _f32(x, wg)
    up = None if wu is None else _f32(x, wu)
    out = _f32(act(gate) if up is None else act(gate) * up, wd)
    g = gate[S:].float()
    u = None if up is None else up[S:].float()
    if exact:
        g = g.requires_grad_(True)
        with torch.enable_grad():
            dact = torch.autograd.grad(act(g).sum(), g)[0]
        cg, cu = (dact, None) if u is None else (dact * u, act(g.detach()))
    elif u is None:
        cg, cu = act_factor(act, g), None
    else:
        cg, cu = HALF_RULE_BETA * act_factor(act, g) * u, HALF_RULE_BETA * act(g)
    return out, DenseMLP(wg.weight, None if wu is None else wu.weight, wd.weight, cg.detach().to(dt),
                         None if cu is None else cu.detach().to(dt))


_checked = set()


def check(model) -> None:
    """Refuse a decoder stack with parts ``linearize`` does not write out."""
    if id(model) in _checked:
        return
    c = model.config
    for name, ok in (("num_kv_shared_layers", 0), ("hidden_size_per_layer_input", 0),
                     ("enable_moe_block", False)):
        if getattr(c, name, ok) not in (ok, None):
            raise ValueError(f"{name}={getattr(c, name)} is not supported")
    for layer in model.layers:
        check_layer(layer)
        if hasattr(layer, "linear_attn"):
            la = layer.linear_attn
            if not (hasattr(la, "in_proj_qkv") or hasattr(la, "q_proj")):
                raise ValueError("fused DeltaNet projections (Qwen3-Next's) are not supported")
            if la.conv1d.bias is not None:
                raise ValueError("convolution biases are not supported")
        elif not getattr(attention(layer), "is_causal", True):
            raise ValueError("bidirectional text attention is not supported")
    _checked.add(id(model))


def rows(maps: list) -> tuple[int, int, torch.device]:
    """``(N, d, device)``: the valid rows and the residual's width of a document's maps (``linearize``)."""
    m = maps[0]
    n = next(x for x in (m.n1, m.post1, m.n2, m.post2) if x is not None)
    return *n.a.shape, n.a.device


def _run(model, ids: torch.Tensor, embeds=None, block=None, first=None, rules: str = "relp",
         cov_acc=None, half: int = 0):
    """The primal over a document: each layer's map, and the last layer's output ``[T, d]``."""
    from neuron_lens.transport import SKIP_FIRST, valid_positions

    if rules not in ("relp", "true"):
        raise ValueError(f"rules must be relp or true, not {rules}")
    exact = rules == "true"
    check(model)
    valid_positions(len(ids))
    embed = model.get_input_embeddings()
    dev, dt = embed.weight.device, embed.weight.dtype
    ids = ids[:-1].to(dev)
    T, S = len(ids), SKIP_FIRST if first is None else first
    if S < SKIP_FIRST or S >= T:
        raise ValueError(f"first valid position {S} outside [{SKIP_FIRST}, {T})")
    tp = -(-T // 8) * 8
    # Gemma scales text embeddings by √d in its embedding module; image and audio embeddings come
    # in unscaled, as the model scatters them. Olmicro's pass an RMSNorm (anatomy.embed).
    h = (anatomy.embed(model, ids) if embeds is None else embeds[:-1].to(dev)).float()  # the residual, in fp32
    pos = torch.arange(T, device=dev)[None]
    types = getattr(model.config, "layer_types", None) or ["full_attention"] * len(model.layers)
    rot = getattr(model, "rotary_emb", None)  # None: no RoPE anywhere (Olmo Hybrid's attention layers)
    by_type = rot is not None and "layer_type" in inspect.signature(rot.forward).parameters  # Gemma 4, OLMo 3: per type
    tables = {}
    t_idx = torch.arange(T, device=dev)[:, None]
    s_idx = torch.arange(tp, device=dev)[None]
    causal = torch.full((T, tp), float("-inf"), device=dev).triu(1)  # masks the padding too
    both = None
    if block is not None:
        b = block[:-1].to(dev)
        if b[:S].any():
            raise ValueError(f"the bidirectional block starts before position {S}")
        both = F.pad(b[:, None] & b[None, :], (0, tp - T))
    maps = []
    for i, layer in enumerate(model.layers):
        resident(model, i)
        if i + 1 < len(model.layers):
            prefetch(model, i + 1)
        p = anatomy.parts(layer)
        n1, post1, n2, post2 = (anatomy.module(layer, n) for n in (p.n1, p.post1, p.n2, p.post2))
        parallel = p.parallel
        if cov_acc is not None:
            cov_acc.add("in", i, h[S:], half, n1 is not None and is_centred(n1))
        x, r1 = _normed(n1, h)
        if p.deltanet:
            if exact:
                raise ValueError("true derivatives are not written out for DeltaNet")
            a, mix = _delta_primal(layer.linear_attn, x.to(dt), S)
            if n1 is not None:
                mix = _delta_scores_norm(mix, n1, h, r1, S)
        else:
            at = attention(layer)
            key = types[i] if by_type else None
            if key not in tables:
                if rot is None:  # rotating no dims (``_rope``)
                    c_ = s_ = h.new_ones(1, T, 0)
                else:
                    c_, s_ = rot(h[None], pos, key) if by_type else rot(h[None], pos)
                tables[key] = (c_[0, :, None], s_[0, :, None])  # [T, 1, rd]
            window = getattr(at, "sliding_window", None)
            mask = causal
            if window is not None:
                if both is not None:
                    mask = mask.masked_fill(both, 0.0)
                mask = mask.masked_fill(s_idx <= t_idx - window, float("-inf"))
            a, mix = _attention(at, x, *tables[key], mask, S, exact)
            if (mix.wqn is None or mix.sg is not None) and n1 is not None and not exact:
                mix = _scores_norm(mix, n1, h, r1, S)
        a_in = a = a.float()
        if post1 is not None:
            a, rp1 = _normed(post1, a_in)
        h_mid = h if parallel else h + a  # the residual the MLP reads
        if cov_acc is not None:
            cov_acc.add("mid", i, h_mid[S:], half, n2 is not None and is_centred(n2))
        x2, r2 = _normed(n2, h_mid)
        if p.sparse:
            if exact:
                raise ValueError("true derivatives are not written out for sparse MLPs")
            z, mlp = _moe(layer.mlp, x2.to(dt), S)
            if n2 is not None:
                mlp = _moe_scores_norm(mlp, n2, h_mid, r2, S)
        else:
            z, mlp = _dense(layer.mlp, x2, S, exact)
        z_in = z
        if post2 is not None:
            z, rp2 = _normed(post2, z_in)
        h_out = h_mid + z.float()
        if parallel:
            h_out = h_out + a
        scalar = anatomy.module(layer, p.scalar)
        if scalar is not None:
            h_out = h_out * scalar
        maps.append(Layer(
            n1=_norm_map(n1, h, r1, S, exact), mix=mix,
            post1=None if post1 is None else _norm_map(post1, a_in, rp1, S, exact),
            n2=_norm_map(n2, h_mid, r2, S, exact), mlp=mlp,
            post2=None if post2 is None else _norm_map(post2, z_in, rp2, S, exact),
            s=None if scalar is None else scalar.float().reshape(()), parallel=parallel,
            fp8=bool(getattr(model, "_fp8", False))))
        h = h_out
    if cov_acc is not None:
        from neuron_lens.rules import final_norm
        fn = final_norm(model)
        cov_acc.add("in", len(model.layers), h[S:], half, fn is not None and is_centred(fn))
        cov_acc.sums["n"][half] += T - S
        cov_acc.n_docs[half] += 1
    return maps, h


@torch.no_grad()
def linearize(model, ids: torch.Tensor, embeds: torch.Tensor | None = None, block: torch.Tensor | None = None,
              first: int | None = None, rules: str = "relp", cov_acc=None, half: int = 0) -> list[Layer]:
    """Run the primal over a document and keep each layer's linear map.

    ``embeds`` (``[len(ids), d]``) replaces the token embeddings, for documents with image or
    audio tokens (``media.multimodal_embeds``); ``block`` (``[len(ids)]`` bool) marks one image's
    tokens, which attend to each other both ways in sliding layers, as Gemma 4's vision mask has
    it. The block must lie in the valid positions, so that no earlier position attends to a later
    one that carries a tangent. ``first`` (default ``SKIP_FIRST``) moves the first valid position
    later: rows before it carry no tangent or cotangent (exact when every seed and read is at or
    after it), which saves their work. ``rules="true"`` keeps every norm's and the dense MLP's
    true derivative (audio documents read better so). With ``cov_acc`` (``metric.Sums``), also
    accumulates the residual's full covariance at every norm's input from the same primal pass."""
    was = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")  # the primal at full fp32 (TF32 moved Pythia-1.4B's R-lens by 20%)
    try:
        return _run(model, ids, embeds, block, first, rules, cov_acc=cov_acc, half=half)[0]
    finally:
        torch.set_float32_matmul_precision(was)


@dataclass
class _Offload:
    device: torch.device
    keep: int
    host: dict  # layer → [(parameter or buffer, its pinned host storage)]
    on: int | None = None  # the streamed layer on the GPU now
    stream: torch.cuda.Stream | None = None  # side stream overlapping H2D copies with compute
    prefetched: int | None = None  # next layer prefetched on GPU
    prefetched_ts: list | None = None
    ready: torch.cuda.Event | None = None


def offload(model, device, keep: int):
    """Place a decoder stack loaded on the CPU: everything on ``device`` except layers ``keep..``,
    which stay in pinned host memory and move to the GPU one at a time (``resident``, overlapped via
    ``prefetch`` on a side CUDA stream). For a model whose weights don't fit on one GPU beside a
    fit's working set (Qwen3-32B: 62 GB of layers, and about 45 GB of sums and tangents). The maps
    hold the layers' parameters, whose storage moves under them, so every pass calls ``resident``
    before it uses a layer: the primal (``_run``), and the fits' sweeps, which take each layer once
    per document (layer-major, ``transport``); a streamed layer crosses to the GPU twice a document.
    Returns the stack."""
    dev = torch.device(device)
    for child in model.children():
        if child is not model.layers:
            child.to(dev)
    host = {}
    for i, layer in enumerate(model.layers):
        if i < keep:
            layer.to(dev)
            continue
        ts = [*layer.parameters(), *layer.buffers()]
        if dev.type == "cuda":
            for t in ts:
                t.data = t.data.pin_memory()
        host[i] = [(t, t.data) for t in ts]
    stream = torch.cuda.Stream(dev) if dev.type == "cuda" else None
    model._offload = _Offload(dev, keep, host, stream=stream)
    return model


def prefetch(model, i: int) -> None:
    """Copy offloaded layer ``i`` onto the GPU asynchronously on the offload copy stream so it
    overlaps with the current layer's compute."""
    o = getattr(model, "_offload", None)
    if o is None or o.stream is None or i < o.keep or i not in o.host or o.on == i or o.prefetched == i:
        return
    if o.prefetched is not None:
        o.prefetched = o.prefetched_ts = o.ready = None
    ev = torch.cuda.Event()
    o.stream.wait_stream(torch.cuda.current_stream(o.device))
    with torch.cuda.stream(o.stream):
        ts = [h.to(o.device, non_blocking=True) for _, h in o.host[i]]
        ev.record(o.stream)
    o.prefetched, o.prefetched_ts, o.ready = i, ts, ev


def resident(model, i: int) -> None:
    """Layer ``i`` on the GPU, if the stack is offloaded (``offload``); the streamed layer before it
    goes back to host memory. Consumes a ``prefetch`` when available."""
    o = getattr(model, "_offload", None)
    if o is None or i < o.keep or o.on == i:
        return
    if o.on is not None:
        for t, h in o.host[o.on]:
            t.data = h
    if o.prefetched == i:
        cur = torch.cuda.current_stream(o.device)
        cur.wait_event(o.ready)
        for (t, _), g in zip(o.host[i], o.prefetched_ts):
            g.record_stream(cur)
            t.data = g
        o.prefetched = o.prefetched_ts = o.ready = None
    else:
        o.prefetched = o.prefetched_ts = o.ready = None
        for t, h in o.host[i]:
            t.data = h.to(o.device, non_blocking=True)
    o.on = i


# ------------------------------------------------------------------------------- attention

def _lin(x: torch.Tensor, w: torch.Tensor, w8=None, seed=None) -> torch.Tensor:
    """``F.linear(x, w)``, or unbiased SR-FP8 ``kernels.linear_fp8_sr`` when ``w8`` is provided."""
    if w8 is not None:
        return kernels.linear_fp8_sr(x, w8[0], w8[1], seed)
    return F.linear(x, w)


def _lin8(x8: torch.Tensor, sx: torch.Tensor, w8, out_dtype: torch.dtype) -> torch.Tensor:
    return kernels.scaled_linear_fp8(x8, sx, w8[0], w8[1], out_dtype)


def _attn_jvp(m: Attention, xn: torch.Tensor, fp8_w: dict | None = None, seed: torch.Tensor | None = None) -> torch.Tensor:
    """Tangents at the mixer's (normed) input to tangents at its output, ``[b, N, d]`` fp32. Where the scores read the
    input norm's true derivative (``m.rx``), ``xn`` carries one more channel, ``x · dx / d`` (``jvp``)."""
    dt = m.wo.dtype
    c = None
    if m.rx is not None:
        xn, c = xn[..., :-1], xn[..., -1:].float()  # [b, N, 1]
    b, N, _ = xn.shape
    hk, gn, hd = m.qr.shape
    g = gn // N
    w8 = (lambda name: None if fp8_w is None else fp8_w.get(name))
    x8, sx = (kernels.sr_fp8_quant(xn, seed) if fp8_w is not None else (None, None))
    if m.wqkv is not None:  # one fused projection, g = 1
        dq, dk, dv = (_lin8(x8, sx, fp8_w["wqkv"], dt) if fp8_w is not None else F.linear(xn, m.wqkv)).view(b, N, hk, 3, hd).float().unbind(3)
    else:
        qp = _lin8(x8, sx, fp8_w["wq"], dt) if fp8_w is not None else F.linear(xn, m.wq)
        if m.sg is None:
            dq = qp.view(b, N, hk * g, hd).float()
        else:
            qp = qp.view(b, N, hk * g, 2 * hd)
            dq, dgate = qp[..., :hd].float(), qp[..., hd:].reshape(b, N, -1).float()
        dk = (_lin8(x8, sx, fp8_w["wk"], dt) if fp8_w is not None else F.linear(xn, m.wk)).view(b, N, hk, hd).float()
        dv = dk if m.wv is None else (_lin8(x8, sx, fp8_w["wv"], dt) if fp8_w is not None else F.linear(xn, m.wv)).view(b, N, hk, hd).float()
    if c is not None:  # the scores' input norm's radial part (_scores_norm)
        if m.qu is not None:
            dq, dk = dq - c[..., None] * m.qu, dk - c[..., None] * m.ku
        if m.gu is not None:
            dgate = dgate - c * m.gu
    if m.key_shift:
        dk = torch.cat((F.pad(dk[:, :-1, :, :m.key_shift], (0, 0, 0, 0, 1, 0)), dk[:, :, :, m.key_shift:]), -1)
    if m.wqn is not None:
        dq = _qk_jvp(dq, m.q, m.rq, m.wqn)
    dq = _rope(dq, m.cos, m.sin).to(dt).view(b, N, hk, g, hd).permute(2, 0, 3, 1, 4).reshape(hk, b * gn, hd)
    if m.wkn is not None:
        dk = _qk_jvp(dk, m.k, m.rk, m.wkn)
    dk = _rope(dk, m.cos, m.sin)
    if m.rv is not None:
        dv = _norm_jvp(dv, m.v, m.rv, 1.0)
    dk_t = dk.to(dt).permute(2, 3, 0, 1).reshape(hk, hd, b * N)  # [Hk, hd, b·N]
    dv_t = dv.to(dt).permute(2, 1, 0, 3).reshape(hk, N, b * hd)  # [Hk, N, b·hd]
    keys = slice(m.s0, m.s0 + N)  # the valid positions, as keys
    tp = m.kr.shape[1]
    # Hk-batched BMMs: one huge GEMM per KV head across all b tangents
    ds = (torch.bmm(dq, m.kc.mT).view(hk, b, gn, tp).float()
          + F.pad(torch.bmm(m.qr, dk_t).view(hk, gn, b, N).transpose(1, 2).float(), (m.s0, tp - m.s0 - N)))
    p = m.p[:, None]
    dp = (p * m.scale * (ds - (p * ds).sum(-1, keepdim=True))).to(dt)
    do = (torch.bmm(dp.reshape(hk, b * gn, tp), m.vc).view(hk, b, gn, hd)
          + torch.bmm(m.p[..., keys], dv_t).view(hk, gn, b, hd).transpose(1, 2))
    do = do.view(hk, b, g, N, hd).permute(1, 3, 0, 2, 4).reshape(b, N, -1)
    if m.sg is not None:  # the output gate, true product rule
        do = do.float() * m.sg + m.o * m.dsg * dgate
    return _lin(do.to(dt), m.wo, w8("wo"), seed).float()


def _attn_vjp(m: Attention, G: torch.Tensor, fp8_w: dict | None = None, seed: torch.Tensor | None = None) -> torch.Tensor:
    """Cotangents at the mixer's output to cotangents at its (normed) input; where ``m.rx``, one more channel: the
    cotangent of ``x · dx / d`` (``vjp`` turns it into the input's)."""
    dt = m.wo.dtype
    b, N, _ = G.shape
    hk, gn, hd = m.qr.shape
    g = gn // N
    w8 = (lambda name: None if fp8_w is None else fp8_w.get(name))
    gy = _lin(G.to(dt), m.wo.T, w8("wo_t"), seed)  # [b, N, Hq·hd]
    if m.sg is not None:
        gy = gy.float()
        ggate = gy * m.o * m.dsg
        gy = gy * m.sg
    go = gy.to(dt).view(b, N, hk, g, hd).permute(2, 0, 3, 1, 4).reshape(hk, b * gn, hd)
    keys = slice(m.s0, m.s0 + N)
    tp = m.kr.shape[1]
    gp = torch.bmm(go, m.vc.mT).view(hk, b, gn, tp).float()  # [Hk, b, g·N, Tp]
    p = m.p[:, None]
    gs = (p * (gp - (p * gp).sum(-1, keepdim=True)) * m.scale).to(dt)
    gq = torch.bmm(gs.reshape(hk, b * gn, tp), m.kc).view(hk, b, g, N, hd).permute(1, 3, 0, 2, 4).reshape(b, N, hk * g, hd)
    gs_k = gs[..., keys].transpose(2, 3).reshape(hk, b * N, gn)
    gk = torch.bmm(gs_k, m.qr).view(hk, b, N, hd).permute(1, 2, 0, 3)  # [b, N, Hk, hd]
    go_t = go.view(hk, b, gn, hd).transpose(1, 2).reshape(hk, gn, b * hd)
    gv = torch.bmm(m.p[..., keys].mT, go_t).view(hk, N, b, hd).permute(2, 1, 0, 3).float()
    gq = _rope(gq.float(), m.cos, -m.sin)
    if m.wqn is not None:
        gq = _qk_vjp(gq, m.q, m.rq, m.wqn)
    gk = _rope(gk.float(), m.cos, -m.sin)
    if m.wkn is not None:
        gk = _qk_vjp(gk, m.k, m.rk, m.wkn)
    if m.key_shift:
        gk = torch.cat((F.pad(gk[:, 1:, :, :m.key_shift], (0, 0, 0, 0, 0, 1)), gk[:, :, :, m.key_shift:]), -1)
    if m.rv is not None:
        gv = _norm_vjp(gv, m.v, m.rv, 1.0)
    e = None
    if m.rx is not None:
        e = -(ggate * m.gu).sum(-1, keepdim=True) if m.qu is None else \
            -((gq * m.qu).sum((-2, -1)) + (gk * m.ku).sum((-2, -1)))[..., None]
        if m.qu is not None and m.gu is not None:
            e = e - (ggate * m.gu).sum(-1, keepdim=True)
    if m.wqkv is not None:  # the fused projection's rows: per head the query, key, value
        gx = _lin(torch.stack((gq, gk, gv), 3).to(dt).reshape(b, N, -1), m.wqkv.T, w8("wqkv_t"), seed).float()
        return gx if e is None else torch.cat((gx, e), -1)
    if m.sg is not None:
        gq = torch.cat((gq, ggate.view(b, N, hk * g, hd)), -1)
    gx = _lin(gq.to(dt).reshape(b, N, -1), m.wq.T, w8("wq_t"), seed).float()
    if m.wv is None:  # the value is the raw key: both cotangents reach k_proj
        gx = gx + _lin((gk + gv).to(dt).reshape(b, N, -1), m.wk.T, w8("wk_t"), seed).float()
    else:
        gx = gx + _lin(gk.to(dt).reshape(b, N, -1), m.wk.T, w8("wk_t"), seed).float() \
            + _lin(gv.to(dt).reshape(b, N, -1), m.wv.T, w8("wv_t"), seed).float()
    return gx if e is None else torch.cat((gx, e), -1)


# --------------------------------------------------------------------------- Gated DeltaNet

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


def _delta_jvp(m: DeltaNet, xn: torch.Tensor, fp8_w: dict | None = None, seed: torch.Tensor | None = None) -> torch.Tensor:
    """Tangents at the mixer's (normed) input to tangents at its output, ``[b, N, d]`` fp32. Where ``a`` and ``b``
    read the input norm's true derivative (``m.rx``), ``xn`` carries one more channel, ``x · dx / d`` (``mix_jvp``).
    With ``fp8_w`` (``quantize_mix_fp8``), the input, gate and output projections run as stochastic-rounded FP8 products."""
    dt = m.w_qkv.dtype
    c = None
    if m.rx is not None:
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
    lb = F.linear(xn, m.w_b).float()
    la = F.linear(xn, m.w_a).float()
    if c is not None:
        lb, la = lb - c * m.bu, la - c * m.au
    db = m.db * lb  # [b, N, Hv]
    dg = (m.dga * la).cumsum(1)
    do = (kernels.delta_jvp if cuda else _delta_core_jvp)(m, dq, dkk, dvv.view(b, N, hv, dv), db, dg)
    do = do - (m.oh * do).mean(-1, keepdim=True) * m.oh  # o_norm's true derivative
    dy = do * m.zo + z.view(b, N, hv, dv) * m.zg  # the output norm and gate
    return _lin(dy.reshape(b, N, -1).to(dt), m.w_out, None if fp8_w is None else fp8_w["w_out"], seed).float()


def _delta_vjp(m: DeltaNet, G: torch.Tensor, fp8_w: dict | None = None, seed: torch.Tensor | None = None) -> torch.Tensor:
    """Cotangents at the mixer's output to cotangents at its (normed) input (FP8 products as ``_delta_jvp``'s);
    where ``m.rx``, one more channel: the cotangent of ``x · dx / d`` (``mix_vjp`` turns it into the input's)."""
    dt = m.w_qkv.dtype
    b, N, _ = G.shape
    hv, dv = m.u.shape[0], m.u.shape[-1]
    hk, dk = m.q0.shape[1:]
    w8 = (lambda name: None if fp8_w is None else fp8_w[name])
    gy = _lin(G.to(dt), m.w_out.T, w8("w_out_t"), seed).view(b, N, hv, dv)
    gx = _lin((gy * m.zg).reshape(b, N, -1).to(dt), m.w_z.T, w8("w_z_t"), seed).float()
    go = gy * m.zo
    go = go - (m.oh * go).mean(-1, keepdim=True) * m.oh  # o_norm's true derivative
    cuda = kernels is not None and G.is_cuda and kernels.supports(dk, dv)
    gdq, gdk, gdv, gbeta, gdgc = (kernels.delta_vjp if cuda else _delta_core_vjp)(m, go)
    gdg = gdgc.flip(1).cumsum(1).flip(1)
    gb, ga = gbeta * m.db, gdg * m.dga
    gx = gx + (gb.to(dt) @ m.w_b + ga.to(dt) @ m.w_a).float()
    e = None if m.rx is None else -((gb * m.bu).sum(-1) + (ga * m.au).sum(-1))[..., None]  # [b, N, 1]
    if cuda:  # the L2 norms and the convolution in one kernel
        gx = gx + _lin(kernels.delta_conv_out(m, gdq, gdk, gdv, dt), m.w_qkv.T, w8("w_qkv_t"), seed).float()
        return gx if e is None else torch.cat((gx, e), -1)
    unheads = lambda x: x.unflatten(2, (hk, hv // hk)).sum(3)  # value heads → their key head
    gq0 = _l2_jvp(unheads(gdq) * dk ** -0.5, m.q0, m.rq0).reshape(b, N, -1)
    gk0 = _l2_jvp(unheads(gdk), m.k0, m.rk0).reshape(b, N, -1)
    gc = torch.cat((gq0, gk0, gdv.reshape(b, N, -1)), -1) * m.sc
    gx = gx + _lin(_conv_t(gc, m.wc).to(dt), m.w_qkv.T, w8("w_qkv_t"), seed).float()
    return gx if e is None else torch.cat((gx, e), -1)


# --------------------------------------------------------------------------------- the MLPs

def _slice_norm(n: Norm | None, s: int, e: int) -> Norm | None:
    if n is None:
        return None
    return Norm(n.a[s:e], None if n.x is None else n.x[s:e], None if n.r is None else n.r[s:e], n.c)


def slice_mlp(m: Layer, s: int, e: int) -> MLPChunk:
    """Views of a dense MLP's per-row constants and surrounding norms for rows ``s:e``."""
    g = m.mlp
    sub = DenseMLP(g.wg, g.wu, g.wd, g.cg[s:e], None if g.cu is None else g.cu[s:e])
    return MLPChunk(sub, _slice_norm(m.n2, s, e), _slice_norm(m.post2, s, e), m.s, m.fp8)


def _contract_rows(g: DenseMLP, n2_a: torch.Tensor | None = None) -> torch.Tensor:
    """Multiply out a dense MLP's map for its ``n`` rows: ``[n, d_out, d_in]``, ``W_d (diag(cg) W_g + diag(cu) W_u)``,
    optionally folding pure-scale input norm ``n2_a`` (``[n, d]``) right into the matrix."""
    n, d = g.cg.shape[0], g.wg.shape[1]
    if kernels is not None and g.wd.is_cuda and g.wd.dtype == torch.bfloat16:
        rows = kernels.build_rows_bf16(g.wg, g.wu, g.cg, g.cu, n2_a)
    else:
        rows = g.cg.T[..., None] * g.wg[:, None]  # [f, n, d]
        if g.wu is not None:
            rows = rows + g.cu.T[..., None] * g.wu[:, None]
        if n2_a is not None:
            rows = rows * n2_a[None]
        rows = rows.flatten(1)
    return (g.wd @ rows).unflatten(1, (n, d)).transpose(0, 1)  # [n, d, d]


def contract_chunk_fp8(c: MLPChunk, seed: torch.Tensor, wd8: tuple,
                       w_max: tuple[torch.Tensor, torch.Tensor | None] | None = None) -> torch.Tensor:
    """Build ``M`` ``[n, d, d]`` (bf16) for ``c`` via unbiased stochastic-rounded FP8 (``use_fast_accum=False``)."""
    dt = c.mlp.wd.dtype
    fold_in = _pure_scale(c.n2, dt == torch.float16)
    return kernels.contract_fp8_sr(
        c.mlp.wg, c.mlp.wu, c.mlp.wd, c.mlp.cg, c.mlp.cu,
        c.n2.a.to(dt) if fold_in else None, None,
        seed, wd8=wd8, w_max=w_max)


def mlp_bmm_jvp(c: MLPChunk, M: torch.Tensor, Xc: torch.Tensor) -> torch.Tensor:
    """Apply pre-contracted ``M`` ``[n, d, d]`` in JVP mode (compiled with residual add & reduction)."""
    dt = M.dtype
    rescale = dt == torch.float16
    fold_in = _pure_scale(c.n2, rescale)
    xm = Xc if fold_in else _nj(c.n2, Xc.float())
    xt = xm.transpose(0, 1)
    if rescale:
        xt = xt.float()
        sc = xt.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-30)
        z = torch.bmm((xt / sc).to(dt), M.mT).float() * sc
    else:
        z = torch.bmm(xt if xt.dtype == dt else xt.to(dt), M.mT).float()
    return _nj(c.post2, z.transpose(0, 1))


def mlp_bmm_vjp(c: MLPChunk, M: torch.Tensor, Gc: torch.Tensor) -> torch.Tensor:
    """Apply pre-contracted ``M`` ``[n, d, d]`` in VJP mode (compiled with residual add & reduction)."""
    dt = M.dtype
    rescale = dt == torch.float16
    fold_in = _pure_scale(c.n2, rescale)
    gz = Gc if c.post2 is None else _nt(c.post2, Gc.float())
    gt = gz.transpose(0, 1)
    if rescale:
        gt = gt.float()
        sc = gt.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-30)
        gm = torch.bmm((gt / sc).to(dt), M).float() * sc
    else:
        gm = torch.bmm(gt if gt.dtype == dt else gt.to(dt), M).float()
    gm = gm.transpose(0, 1)
    return gm if fold_in else _nt(c.n2, gm)


def _mlp_jvp(m: DenseMLP, xn):
    h = m.cg * F.linear(xn, m.wg)
    if m.wu is not None:
        h = h + m.cu * F.linear(xn, m.wu)
    return F.linear(h, m.wd).float()


def _mlp_vjp(m: DenseMLP, G):
    gp = G.to(m.wd.dtype) @ m.wd
    gx = (m.cg * gp) @ m.wg
    return (gx if m.wu is None else gx + (m.cu * gp) @ m.wu).float()


def _pure_scale(n: Norm | None, rescale: bool) -> bool:
    return n is not None and n.x is None and not n.c and not rescale


def mlp_chunk_jvp(c: MLPChunk, Xc: torch.Tensor) -> torch.Tensor:
    """Tiled contracted MLP JVP over all ``d`` tangents on ``n`` rows (``Xc``: ``[d, n, d]``).
    Builds ``M`` ``[n, d, d]`` once and runs one compute-bound ``[n, d, d] @ [n, d, d]`` BMM."""
    dt = c.mlp.wd.dtype
    rescale = dt == torch.float16
    fold_in = _pure_scale(c.n2, rescale)
    M = _contract_rows(c.mlp, c.n2.a.to(dt) if fold_in else None)
    xm = Xc if fold_in else _nj(c.n2, Xc.float())
    xt = xm.transpose(0, 1)  # [n, d, d]
    if rescale:
        xt = xt.float()
        sc = xt.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-30)
        z = torch.bmm((xt / sc).to(dt), M.mT).float() * sc
    else:
        z = torch.bmm(xt if xt.dtype == dt else xt.to(dt), M.mT).float()
    return _nj(c.post2, z.transpose(0, 1))


def mlp_chunk_vjp(c: MLPChunk, Gc: torch.Tensor) -> torch.Tensor:
    """Tiled contracted MLP VJP over all ``d`` cotangents on ``n`` rows (``Gc``: ``[d, n, d]``)."""
    dt = c.mlp.wd.dtype
    rescale = dt == torch.float16
    fold_in = _pure_scale(c.n2, rescale)
    M = _contract_rows(c.mlp, c.n2.a.to(dt) if fold_in else None)
    gz = Gc if c.post2 is None else _nt(c.post2, Gc.float())
    gt = gz.transpose(0, 1)  # [n, d, d]
    if rescale:
        gt = gt.float()
        sc = gt.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-30)
        gm = torch.bmm((gt / sc).to(dt), M).float() * sc
    else:
        gm = torch.bmm(gt if gt.dtype == dt else gt.to(dt), M).float()
    gm = gm.transpose(0, 1)
    return gm if fold_in else _nt(c.n2, gm)


def _experts_fwd(m: MoE, x: torch.Tensor) -> torch.Tensor:
    """Tangents ``x`` (``[b, N, d]``) through each (row, slot)'s expert's RelP map, weighted by the
    router and summed over slots; ``[b, N, d]`` fp32. The pairs run in expert order, the tangent
    copies inside each expert's group (``[M·b, d]``)."""
    b, N, d = x.shape
    I = m.cg.shape[-1]
    offs = m.offs * b
    if kernels is not None and x.is_cuda:  # the gather, product and rule in one kernel
        h = kernels.moe_up(m.pos, m.offs, m.cg, m.cu, x, m.w_gu, jvp=True)
    else:
        gu = _gmm(x.transpose(0, 1)[m.pos].reshape(-1, d), m.w_gu, offs).view(-1, b, 2 * I)
        h = (m.cg[:, None] * gu[..., :I] + m.cu[:, None] * gu[..., I:]).reshape(-1, I)
    return _combine(m, _gmm(h, m.w_dn, offs).view(-1, b, d))


def _experts_bwd(m: MoE, g: torch.Tensor) -> torch.Tensor:
    """``_experts_fwd``'s transpose (the router's weight scales each pair's output either side)."""
    b, N, d = g.shape
    I = m.cg.shape[-1]
    offs = m.offs * b
    if kernels is not None and g.is_cuda:
        h = kernels.moe_up(m.pos, m.offs, m.cg, m.cu, g, m.w_dn, jvp=False)
    else:
        gp = _gmm(g.transpose(0, 1)[m.pos].reshape(-1, d), m.w_dn.transpose(1, 2), offs).view(-1, b, I)
        h = torch.cat((m.cg[:, None] * gp, m.cu[:, None] * gp), -1).reshape(-1, 2 * I)
    return _combine(m, _gmm(h, m.w_gu.transpose(1, 2), offs).view(-1, b, d))


def _combine(m: MoE, y: torch.Tensor) -> torch.Tensor:
    """Pairs' outputs (``[M, b, d]``, expert order) to rows: ``Σ_slot w · y``, ``[b, N, d]`` fp32 (a
    gather, fused with the sum, where scattering into rows would take atomic adds;
    ``kernels.moe_combine`` on CUDA)."""
    if kernels is not None and y.is_cuda:
        return kernels.moe_combine(m.inv, m.slot_w, y)
    return (y[m.inv] * m.slot_w[..., None, None]).sum(1).transpose(0, 1)


def _moe_jvp(m: MoE, xn: torch.Tensor) -> torch.Tensor:
    c = None
    if m.rx is not None:
        xn, c = xn[..., :-1], xn[..., -1:].float()  # [b, N, 1]
    b, N, d = xn.shape
    out = _experts_fwd(m, xn)
    # the router's softmax: over the chosen experts, or (p_all) over all of them, at the chosen ones
    dl = F.linear(xn, m.w_r).float()  # [b, N, E]
    if c is not None:
        dl = dl - c * m.ru
    ds = dl.gather(-1, m.idx.expand(b, -1, -1))  # [b, N, k]
    mean = (m.slot_w * ds if m.p_all is None else m.p_all * dl).sum(-1, keepdim=True)
    dw = m.slot_w * (ds - mean)
    out = out + torch.einsum("bnk,nkd->bnd", dw, m.eo)
    if m.sh is not None:  # the shared expert, behind its gate (a one-expert router)
        wg, wu, wd, scg, scu = m.sh
        out = out + m.sg * F.linear(scg * F.linear(xn, wg) + scu * F.linear(xn, wu), wd).float()
        if m.ws is not None:
            ds_g = F.linear(xn, m.ws).float()
            if c is not None:
                ds_g = ds_g - c * m.su
            out = out + m.dsg * ds_g * m.so
    return out


def _moe_vjp(m: MoE, G: torch.Tensor) -> torch.Tensor:
    dt = m.w_gu.dtype
    b, N, d = G.shape
    gw = m.slot_w * torch.einsum("bnd,nkd->bnk", G, m.eo)  # the router's softmax (_moe_jvp)
    gl = torch.zeros(b, N, m.w_r.shape[0], device=G.device).scatter_add(
        -1, m.idx.expand(b, -1, -1), gw if m.p_all is not None else gw - m.slot_w * gw.sum(-1, keepdim=True))
    if m.p_all is not None:
        gl = gl - m.p_all * gw.sum(-1, keepdim=True)
    gx = (gl.to(dt) @ m.w_r).float()
    e = None if m.rx is None else -(gl * m.ru).sum(-1, keepdim=True)  # [b, N, 1]
    if m.sh is not None:
        wg, wu, wd, scg, scu = m.sh
        gp = (m.sg * G).to(dt) @ wd
        gx = gx + ((scg * gp) @ wg + (scu * gp) @ wu).float()
        if m.ws is not None:
            gs = m.dsg * (G * m.so).sum(-1, keepdim=True)  # [b, N, 1]
            gx = gx + (gs.to(dt) @ m.ws).float()
            if e is not None:
                e = e - gs * m.su
    gx = gx + _experts_bwd(m, G.to(dt))
    return gx if e is None else torch.cat((gx, e), -1)


# --------------------------------------------------------------------------------- the layer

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


def quantize_mix_fp8(m: Layer, seed: torch.Tensor, *, vjp: bool = False) -> dict:
    """A layer's mixer projections as stochastic-rounded FP8 (``kernels.sr_fp8``), once per layer and document: the
    weights for ``mix_jvp`` or, transposed, for ``mix_vjp``."""
    mix, q = m.mix, (lambda w: kernels.sr_fp8(w, seed))
    if isinstance(mix, DeltaNet):
        names = ("w_qkv", "w_z", "w_out")
    else:
        names = ("wo",) + (("wqkv",) if mix.wqkv is not None else ("wq", "wk") + (("wv",) if mix.wv is not None else ()))
    return {n + "_t" if vjp else n: q(getattr(mix, n).T if vjp else getattr(mix, n)) for n in names}


def _scaled(f, x: torch.Tensor, dt: torch.dtype | None = None, *, rescale: bool = True) -> torch.Tensor:
    """``f(x)`` for a linear ``f``: when ``rescale`` (fp16, whose range ends at 65,504), each tangent
    ``x[i]`` enters at unit maximum (cast to ``dt`` if given; the transposes cast their own) and its
    output is scaled back. Skipped on bf16/fp32, which share fp32's exponent range."""
    if not rescale:
        return f(x if dt is None else x.to(dt))
    s = x.abs().amax(dim=tuple(range(1, x.dim())), keepdim=True).clamp_min(1e-30)
    x = x / s
    return f(x if dt is None else x.to(dt)) * s


def mix_jvp(m: Layer, X: torch.Tensor, fp8_w: dict | None = None, seed: torch.Tensor | None = None) -> torch.Tensor:
    """Push tangents ``X`` (``[b, N, d]``, fp32) through a layer's mixer (``n1``, mixer, ``post1``)."""
    dt = _dtype(m)
    rescale = dt == torch.float16
    xn = _nj(m.n1, X)
    if m.mix.rx is not None:  # x · dx / d for the scores' input norm, x centred
        xn = torch.cat((xn, (m.mix.rx * X).mean(-1, keepdim=True)), -1)
    a = _scaled(lambda x: _attn_jvp(m.mix, x, fp8_w, seed) if isinstance(m.mix, Attention)
                else _delta_jvp(m.mix, x, fp8_w, seed), xn, dt, rescale=rescale)
    return a if m.post1 is None else _nj(m.post1, a)


def mix_vjp(m: Layer, G: torch.Tensor, fp8_w: dict | None = None, seed: torch.Tensor | None = None) -> torch.Tensor:
    """Pull cotangents ``G`` (``[b, N, d]``, fp32) back through a layer's mixer (``post1``, mixer, ``n1``)."""
    rescale = _dtype(m) == torch.float16
    g = G if m.post1 is None else _nt(m.post1, G)
    gx = _scaled(lambda x: (_attn_vjp if isinstance(m.mix, Attention) else _delta_vjp)(m.mix, x, fp8_w, seed),
                 g, rescale=rescale)
    if m.mix.rx is None:
        return _nt(m.n1, gx)
    return _nt(m.n1, gx[..., :-1]) + gx[..., -1:] * m.mix.rx / m.mix.rx.shape[-1]


def jvp(m: Layer, X: torch.Tensor):
    """Push tangents ``X`` (``[b, N, d]``, fp32) at a layer's input through its map; return
    them at its output and at the MLP's input (``mid``: the layer's input in a parallel block)."""
    dt = _dtype(m)
    rescale = dt == torch.float16
    a = mix_jvp(m, X)
    mid = X if m.parallel else X + a
    xm = _nj(m.n2, mid)
    if isinstance(m.mlp, MoE) and m.mlp.rx is not None:  # x · dx / d for the router and shared gate
        xm = torch.cat((xm, (m.mlp.rx * mid).mean(-1, keepdim=True)), -1)
    z = _scaled(lambda x: _moe_jvp(m.mlp, x) if isinstance(m.mlp, MoE) else _mlp_jvp(m.mlp, x),
                xm, dt, rescale=rescale)
    out = mid + (z if m.post2 is None else _nj(m.post2, z))
    if m.parallel:
        out = out + a
    return (out if m.s is None else out * m.s), mid


def vjp(m: Layer, G: torch.Tensor, mid_seed: torch.Tensor | None = None, row_w: torch.Tensor | None = None):
    """Pull cotangents ``G`` (``[b, N, d]``, fp32) at a layer's output back through its map;
    return them at its input, and their means over positions at the MLP's input (``mid``) and
    at the layer's input (weighted by ``row_w``, ``[N]`` summing to 1, if given). ``mid_seed``
    (``[b, N, d]``) joins the cotangents at the MLP's input (in a parallel block, the layer's input)."""
    rescale = _dtype(m) == torch.float16
    mean = lambda t: t.mean(1) if row_w is None else (t * row_w[:, None]).sum(1)
    if m.s is not None:
        G = G * m.s
    gz = G if m.post2 is None else _nt(m.post2, G)
    gm = _scaled(lambda x: _moe_vjp(m.mlp, x) if isinstance(m.mlp, MoE) else _mlp_vjp(m.mlp, x),
                 gz, rescale=rescale)
    if isinstance(m.mlp, MoE) and m.mlp.rx is not None:
        gm = _nt(m.n2, gm[..., :-1]) + gm[..., -1:] * m.mlp.rx / m.mlp.rx.shape[-1]
    else:
        gm = _nt(m.n2, gm)
    if m.parallel:  # both sublayers read the layer's input, from the output's cotangents
        G = G + gm + mix_vjp(m, G)
        if mid_seed is not None:
            G = G + mid_seed
        est = mean(G)
        return G, est, est
    G = G + gm
    if mid_seed is not None:
        G = G + mid_seed
    mid = mean(G)
    G = G + mix_vjp(m, G)
    return G, mid, mean(G)
