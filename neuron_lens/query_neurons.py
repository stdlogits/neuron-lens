"""Query neurons: the channels of a Gated DeltaNet's queries and keys as units (Qwen3.5's, Olmo Hybrid's and Olmicro's
``linear_attention`` layers).

A softmax head's query-key product has no channel basis: ``qᵀk`` is unchanged by ``q → A q``, ``k → A⁻ᵀ k``. A DeltaNet
key head's queries and keys each pass a causal convolution and a SiLU per channel before their L2 norms, which an
invertible ``A`` can't commute with, so each of its ``d_k`` channels is a unit: channel ``c`` of key head ``h`` is query
neuron ``n = h · d_k + c``. Its key ``k̂_c`` writes row ``c`` of each of the head's value heads' memories, its slot,
and its query ``q̂_c`` reads that row back:

``o_t = Σ_c q̂_{t,c} S_t[c, :]``,  ``S_t = Σ_{r≤t} Γ_tr k̂_r u_rᵀ``

with ``u`` the pseudo-values (``layers.py``: ``U = L⁻¹ diag(β) V``; one step at a time, ``u_t = β_t (v_t − e^{g_t}
S_{t−1}ᵀ k̂_t)``, the part of ``v_t`` the memory didn't already predict) and ``Γ_tr = e^{gc_t − gc_r}`` the decay. A
query neuron is a slot: written where its key fires, read where its query fires, carrying what its writers left.

Two poles, each with two sides, as a neuron's poles each have a read and a write: the key side (where the slot is
written) and the query side (where it is read), their activations signed. Each is a SiLU output through its head's L2
norm, which rescales SiLU's shallow negative lobe to full size wherever a head's channels are all small, so ``−``
firings are as large as ``+`` ones (in Olmicro-275M a side's ``−`` firings outsize its ``+`` ones in 7-38% of query
neurons, by layer and side). A slot's content is mostly written by its ``+`` key side, and reads of either sign
retrieve it: a ``−`` read retrieves the negation of what the ``+`` key side wrote, as a neuron's ``−`` pole writes its
``+`` pole's write negated (in Olmicro-275M, 47-80% of a ``+`` read's writers by exact share write with ``k̂ > 0``, and
66-83% of a ``−`` read's). The activations:

- **key side:** ``β̄_t k̂_{t,c}``, the write strength, ``β̄`` the mean of the key head's value heads' ``β``;
- **query side:** ``q̂_{t,c} ‖S_t[c, :] ⊙ gate_t / rms_t‖`` (in square summed over the key head's value heads), the size
  of what it adds to the attention neurons of those value heads (``attn_neurons``), signed by ``q̂``: a read counts only
  where the slot holds something.

A layer's tables have a row per pole, each column twice: ``k_*`` for the key side, ``q_*`` for the query side.

At a read, what the query neuron adds to attention neuron ``j`` of value head ``v`` is ``q̂_{t,c} S_t[c, j] ⊙ gate / rms``,
an exact share of that attention neuron's activation (the rms held), and it splits exactly over writers ``r ≤ t``:
``q̂_{t,c} Γ_tr k̂_{r,c} u_r[j] ⊙ gate / rms``. A write survives intact but for the decay; a later write that corrects it
is a negative term in a later ``u``.
"""
from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

from neuron_lens import arch
from neuron_lens.rules import delta_parts


def layers(model_id: str) -> list[int]:
    """The layers with query neurons: the Gated DeltaNet layers."""
    return [l for l, g in enumerate(arch.layout(model_id)) if g.deltanet]


@functools.cache
def width(model_id: str, layer: int | None = None) -> int:
    """The query neurons layer ``layer`` has (``key heads · d_k``, 0 for a layer without), or with no layer the grid's
    width ``W``, the widest layer's; pole ``n`` of a layer is id ``layer · 2W + n``, ``+ W`` for its query side, as
    ``attn_neurons.width``'s grid."""
    geo = arch.layout(model_id)
    if layer is not None:
        return geo[layer].kv_heads * geo[layer].kd if geo[layer].deltanet else 0
    return max((g.kv_heads * g.kd for g in geo if g.deltanet), default=0)


def head_channel(model_id: str, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(key head, channel)`` ``[n]`` of each query neuron of ``layer``."""
    kd = arch.layout(model_id)[layer].kd
    n = torch.arange(width(model_id, layer))
    return n // kd, n % kd


def sides(la, x: torch.Tensor, keep: bool = False) -> dict:
    """A DeltaNet mixer ``la``'s query neurons over documents ``x`` ``[B, T, d]`` (the mixer's input), the delta rule run
    exactly one position at a time in fp32: ``key``, ``read`` ``[B, T, C]`` (the two sides' activations), ``beta``
    (the key side's ``β̄``), ``qc`` (``q̂_c``, scaled), ``pre_k``,
    ``pre_q`` ``[B, T, C]`` (their convolutions' outputs before the SiLU) and ``o`` ``[B, T, Hv, dv]`` (the memory's
    read, before its norm and gate). With ``keep``, the parts that split a read over its writers: ``u`` (pseudo-values,
    ``[B, T, Hv, dv]``), ``gc`` (cumulative log decay, ``[B, T, Hv]``), ``k``, ``q`` (unit keys, scaled queries,
    ``[B, T, Hk, dk]``), ``gr`` (each channel's gate over the rms, ``[B, T, Hv, dv]``) and ``vb`` (``β v``)."""
    w = delta_parts(la)
    hk, hv, dk, dv = la.num_k_heads, la.num_v_heads, la.head_k_dim, la.head_v_dim
    C, rep = hk * dk, hv // hk
    B, T = x.shape[:2]
    x = x.float()
    mixed = F.linear(x, w.qkv.float()).transpose(1, 2)
    cw = la.conv1d.weight.float()
    c = F.conv1d(F.pad(mixed, (cw.shape[-1] - 1, 0)), cw, groups=cw.shape[0]).transpose(1, 2)  # [B, T, 2C + Hv·dv]
    a = F.silu(c)
    q = F.normalize(a[..., :C].reshape(B, T, hk, dk), dim=-1, eps=1e-6) * dk ** -0.5
    k = F.normalize(a[..., C:2 * C].reshape(B, T, hk, dk), dim=-1, eps=1e-6)
    v = a[..., 2 * C:].reshape(B, T, hv, dv)
    beta = w.beta * F.linear(x, w.b.float()).sigmoid()  # [B, T, Hv]
    g = -la.A_log.float().exp() * F.softplus(F.linear(x, w.a.float()) + la.dt_bias.float())
    gate = w.norm.weight.float() * F.silu(F.linear(x, w.z.float()).reshape(B, T, hv, dv))
    eps = getattr(w.norm, "variance_epsilon", getattr(w.norm, "eps", 1e-6))
    qh, kh = q.repeat_interleave(rep, 2), k.repeat_interleave(rep, 2)
    decay = g.exp()
    S = x.new_zeros(B, hv, dk, dv)
    o, read = x.new_empty(B, T, hv, dv), x.new_empty(B, T, C)
    U, GR = (x.new_empty(B, T, hv, dv), x.new_empty(B, T, hv, dv)) if keep else (None, None)
    for t in range(T):
        S.mul_(decay[:, t, :, None, None])
        u = (v[:, t] - torch.einsum("bvd,bvdj->bvj", kh[:, t], S)) * beta[:, t, :, None]
        S.add_(kh[:, t, :, :, None] * u[:, :, None, :])
        qS = qh[:, t, :, :, None] * S  # [B, Hv, dk, dv]: each query neuron's term in each channel of o
        ot = qS.sum(2)
        o[:, t] = ot
        gr = gate[:, t] * torch.rsqrt(ot.pow(2).mean(-1, keepdim=True) + eps)
        read[:, t] = (qS * gr[:, :, None, :]).pow(2).sum(-1).view(B, hk, rep, dk).sum(2).sqrt().view(B, C)
        if keep:
            U[:, t], GR[:, t] = u, gr
    read *= q.reshape(B, T, C).sign()
    bk = beta.view(B, T, hk, rep).mean(-1).repeat_interleave(dk, -1)
    out = {"key": bk * k.reshape(B, T, C), "read": read, "beta": bk, "qc": q.reshape(B, T, C),
           "pre_k": c[..., C:2 * C], "pre_q": c[..., :C], "o": o}
    if keep:
        out |= {"u": U, "gc": g.cumsum(1), "k": k, "q": q, "gr": GR, "vb": v * beta[..., None]}
    return out
