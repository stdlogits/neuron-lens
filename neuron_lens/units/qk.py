"""QK neurons: the channels of a Gated DeltaNet's queries and keys as units (Qwen3.5's, Olmo Hybrid's and Olmicro's
``linear_attention`` layers).

A softmax head's query-key product has no channel basis: ``qᵀk`` is unchanged by ``q → A q``, ``k → A⁻ᵀ k``. A DeltaNet
key head's queries and keys each pass a causal convolution and a SiLU per channel before their L2 norms, which an
invertible ``A`` can't commute with, so each of its ``d_k`` channels is a unit: channel ``c`` of key head ``h`` is QK
neuron ``n = h · d_k + c``. Its key ``k̂_c`` writes row ``c`` of each of the head's value heads' memories, its slot,
and its query ``q̂_c`` reads that row back:

``o_t = Σ_c q̂_{t,c} S_t[c, :]``,  ``S_t = Σ_{r≤t} Γ_tr k̂_r u_rᵀ``

with ``u`` the pseudo-values (``layers.py``: ``U = L⁻¹ diag(β) V``; one step at a time, ``u_t = β_t (v_t − e^{g_t}
S_{t−1}ᵀ k̂_t)``, the part of ``v_t`` the memory didn't already predict) and ``Γ_tr = e^{gc_t − gc_r}`` the decay. A
QK neuron is a slot: written where its key fires, read where its query fires, carrying what its writers left.

Two poles, each with two sides, as an MLP neuron's poles each have a read and a write: the key side (where the slot is
written) and the query side (where it is read), their activations signed. Each is a SiLU output through its head's L2
norm, which rescales SiLU's shallow negative lobe to full size wherever a head's channels are all small, so ``−``
firings are as large as ``+`` ones (in Olmicro-275M a side's ``−`` firings outsize its ``+`` ones in 7-38% of QK
neurons, by layer and side). A slot's content is mostly written by its ``+`` key side, and reads of either sign
retrieve it: a ``−`` read retrieves the negation of what the ``+`` key side wrote, as an MLP neuron's ``−`` pole writes its
``+`` pole's write negated (in Olmicro-275M, 47-80% of a ``+`` read's writers by exact share write with ``k̂ > 0``, and
66-83% of a ``−`` read's). The activations:

- **key side:** ``β̄_t k̂_{t,c}``, the write strength, ``β̄`` the mean of the key head's value heads' ``β``;
- **query side:** ``q̂_{t,c} ‖S_t[c, :] ⊙ gate_t / rms_t‖`` (in square summed over the key head's value heads), the size
  of what it adds to the OV neurons of those value heads (``ov_neurons``), signed by ``q̂``: a read counts only
  where the slot holds something.

A layer's tables have a row per pole, each column twice: ``k_*`` for the key side, ``q_*`` for the query side.

At a read, what the QK neuron adds to OV neuron ``j`` of value head ``v`` is ``q̂_{t,c} S_t[c, j] ⊙ gate / rms``,
an exact share of that OV neuron's activation (the rms held), and it splits exactly over writers ``r ≤ t``:
``q̂_{t,c} Γ_tr k̂_{r,c} u_r[j] ⊙ gate / rms``. A write survives intact but for the decay; a later write that corrects it
is a negative term in a later ``u``.

``unrolled`` gives a batch's parts in that form (``layers.delta_pattern``'s triangular solve, all positions at once), and
``read_parts``, ``writer_shares``, ``ov_split`` and ``key_writes`` take them apart at firings, for
``17_firings.py --parts qk`` and ``--parts ov``; ``sides`` runs the rule a position at a time, for
``06_activations.py``, which needs every position's state.
"""
from __future__ import annotations

import functools
from typing import NamedTuple

import torch
import torch.nn.functional as F

from relp import layers as _layers
from relp.kernels import cuda as cuda_kernels, mps as mps_kernels
from relp.layers.deltanet import _l2
from relp.rules import delta_parts

from neuron_lens.models import geometry, projections


def layers(model_id: str) -> list[int]:
    """The layers with QK neurons: unsplit Gated DeltaNet layers (bilinear GDN layers use separate K and Q neurons)."""
    return [l for l, g in enumerate(geometry.layout(model_id)) if g.deltanet and not g.bilinear]


@functools.cache
def width(model_id: str, layer: int | None = None) -> int:
    """The QK neurons layer ``layer`` has (``key heads · d_k``, 0 for a layer without), or with no layer the grid's
    width ``W``, the widest layer's. In a list of poles, pole ``n`` of a layer is id ``layer · 2W + n``, ``+ W`` for its
    ``−`` pole, as ``ov_neurons.width``'s grid; rows with sides (``rows``) are ``layer · 4W + pole · 2W + side · W + n``."""
    geo = geometry.layout(model_id)
    if layer is not None:
        g = geo[layer]
        return g.kv_heads * g.kd if (g.deltanet and not g.bilinear) else 0
    return max((g.kv_heads * g.kd for g in geo if g.deltanet and not g.bilinear), default=0)


def head_channel(model_id: str, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(key head, channel)`` ``[n]`` of each QK neuron of ``layer``."""
    kd = geometry.layout(model_id)[layer].kd
    n = torch.arange(width(model_id, layer))
    return n // kd, n % kd


def rows(model_id: str, layer: int) -> torch.Tensor:
    """``[2, 2, n]`` (pole, side, QK neuron): the rows of ``layer``'s sided poles on the grid, ``layer · 4W + pole · 2W
    + side · W + n``, the ``+`` pole and the key side first."""
    W, w = width(model_id), width(model_id, layer)
    return layer * 4 * W + (2 * W * torch.arange(2)).view(2, 1, 1) + (W * torch.arange(2)).view(1, 2, 1) + torch.arange(w)


def read_rows(model_id: str, layer: int, dev="cpu") -> dict:
    """Layer ``layer``'s QK neurons' rows, covectors at the mixer's input, fp32: ``k`` and ``q`` ``[n, d]``, each side's
    projection row times its convolution's taps summed (a token held over the window, as the heads' QK reads take them,
    ``projections.qk``) and the input norm's scale; ``k_lag``, ``q_lag`` ``[n]``, the lag of each side's largest tap (0 the
    position itself), and ``k_tap``, ``q_tap``, that tap's share of the taps' summed size."""
    geo = geometry.layout(model_id)[layer]
    r = projections.qk(model_id, geo, dev)
    rep = geo.q_heads // geo.kv_heads
    out = {"k": r["Wk"], "q": r["Wq"].view(geo.kv_heads, rep, geo.kd, -1)[:, 0].flatten(0, 1)}
    taps = projections._delta_rows(model_id, geo, dev)["taps"]
    n = width(model_id, layer)
    for side, rows in (("q", taps[:n]), ("k", taps[n:2 * n])):
        lag = rows.abs().argmax(-1)
        out[f"{side}_lag"] = lag
        out[f"{side}_tap"] = rows.abs().gather(1, lag[:, None])[:, 0] / rows.abs().sum(-1).clamp_min(1e-30)
    return out


def sided(table, name: str) -> torch.Tensor:
    """``[2, 2, n, ...]`` (pole, side, QK neuron): a long-format QK neuron table's column ``name``
    (rows ordered: side ``"k"`` ``+`` poles, ``"k"`` ``−`` poles, ``"q"`` ``+`` poles, ``"q"`` ``−`` poles).
    Works on both list columns (via ``catalog.column``) and scalar numeric/bool columns."""
    import pyarrow as pa
    from neuron_lens.data.catalog import column

    c = table.column(name).combine_chunks()
    if pa.types.is_fixed_size_list(c.type) or pa.types.is_list(c.type) or pa.types.is_large_list(c.type):
        x = column(table, name)
    else:
        x = torch.from_numpy(c.to_numpy(zero_copy_only=False).copy())
    return x.view(2, 2, -1, *x.shape[1:]).transpose(0, 1).contiguous()


class Unrolled(NamedTuple):
    """A DeltaNet mixer's parts over a batch of documents, fp32 (``unrolled``)."""
    A: torch.Tensor  # [B, Hv, T, T]: o_t = Σ_s A_ts v_s
    c: torch.Tensor  # [B, T, 2·C + Hv·dv]: the convolution's output before its SiLU (queries, keys, values)
    q: torch.Tensor  # [B, T, C]: q̂ (routed through B_h when bilinear) scaled by d_k^−½
    k: torch.Tensor  # [B, T, C]: k̂, unit
    u: torch.Tensor  # [B, Hv, T, dv]: the pseudo-values
    gc: torch.Tensor  # [B, Hv, T]: the cumulative log decay
    gate: torch.Tensor  # [B, T, Hv, dv]: the output norm's weight and rsqrt times gate activation
    rep: int  # value heads a key head
    dk: int
    q_raw: torch.Tensor | None = None  # [B, T, Hk, dk]: unrouted unit q̂ before B_h (bGDN)
    rq: torch.Tensor | None = None  # [B, T, Hk, 1]: query L2 norm rsqrt
    rk: torch.Tensor | None = None  # [B, T, Hk, 1]: key L2 norm rsqrt
    B: torch.Tensor | None = None  # [Hk, dk, dk]: bilinear routing matrix (bGDN)


def unrolled(la, x: torch.Tensor) -> Unrolled:
    """A DeltaNet mixer ``la``'s parts over documents ``x`` ``[B, T, d]`` (the mixer's input), all positions at once."""
    d = _layers.delta_pattern(la, x, need_u=True)
    B_sz, T, dk = x.shape[0], x.shape[1], la.head_k_dim
    qn, rq = _l2(d.q0)
    kn, rk = _l2(d.k0)
    B_mat = getattr(la, "qk_bilinear", None)
    B_f = None if B_mat is None else B_mat.float()
    q_use = qn if B_f is None else torch.einsum("bthk,hke->bthe", qn, B_f)
    q = (q_use * dk ** -0.5).reshape(B_sz, T, -1)
    k = kn.reshape(B_sz, T, -1)
    return Unrolled(d.A, d.c, q, k, d.u, d.gc, d.gate, la.num_v_heads // la.num_k_heads, dk,
                    q_raw=qn if B_f is not None else None, rq=rq, rk=rk, B=B_f)


def _docs(b: int | torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, list]:
    """Document ``b`` (one, or one per firing ``[F]``) as ``[F]``, and its documents with their firings' indices, for the
    products with a document's whole memory, taken a document at a time (one firing's copy of it is a document's size)."""
    if not torch.is_tensor(b) or b.dim() == 0:
        return torch.as_tensor(b, device=t.device).expand_as(t), [(int(b), slice(None))]
    ds = b.unique().tolist()
    return b, [(d, (b == d).nonzero().squeeze(1)) for d in ds] if len(ds) > 1 else [(ds[0], slice(None))]


def _decay(un: Unrolled, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """``Γ_tr`` at each firing's position ``t`` ``[F]`` of its document ``b`` ``[F]``, over writers ``r``: ``[F, Hv, T]``,
    0 past ``t``."""
    G = un.gc[b]  # [F, Hv, T]
    T = G.shape[-1]
    late = torch.arange(T, device=G.device)[None] > t[:, None]  # [F, T]
    g = G.gather(2, t[:, None, None].expand(-1, G.shape[1], 1)) - G
    return g.masked_fill(late[:, None], float("-inf")).exp()


def read_parts(un: Unrolled, b: int | torch.Tensor, t: torch.Tensor, n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reads by QK neurons ``n`` ``[F]`` at positions ``t`` of document ``b`` (one, or one per firing ``[F]``): ``coef``
    ``[F, Hv, T]``, each writer ``r``'s ``q̂_{t,c} Γ_tr k̂_{r,c}`` on the key head's value heads (0 on the others), and
    ``part`` ``[F, Hv, dv]``, the QK neuron's term in each OV neuron's activation there (0 off its value
    heads)."""
    b, docs = _docs(b, t)
    Hv = un.u.shape[1]
    own = (torch.arange(Hv, device=t.device)[None] // un.rep) == (n // un.dk)[:, None]  # [F, Hv]
    coef = un.q[b, t, n][:, None, None] * _decay(un, b, t) * un.k[b, :, n][:, None, :] * own[..., None]
    part = coef.new_empty(len(t), Hv, un.u.shape[-1])
    for d, i in docs:
        part[i] = torch.einsum("fvr,vrj->fvj", coef[i], un.u[d])
    return coef, part * un.gate[b, t]


def writer_shares(un: Unrolled, b: int | torch.Tensor, t: torch.Tensor, coef: torch.Tensor, part: torch.Tensor) -> torch.Tensor:
    """``[F, T]``: each writer's exact share of a read (``read_parts``, document ``b`` as there), its term projected on
    the read's part over the part's squared norm; they sum to 1 over ``r ≤ t``."""
    b, docs = _docs(b, t)
    gp, y = un.gate[b, t] * part, torch.empty_like(coef)
    for d, i in docs:
        y[i] = torch.einsum("vrj,fvj->fvr", un.u[d], gp[i])
    return (coef * y).sum(1) / part.pow(2).sum((1, 2)).clamp_min(1e-30)[:, None]


def ov_split(un: Unrolled, b: int | torch.Tensor, t: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """``[F, d_k]``: OV neurons ``a`` ``[F]`` (``v · dv + j``) at positions ``t`` of document ``b`` (one, or one per
    firing ``[F]``), each split exactly over its key head's QK neurons, ``q̂_{t,c} S_t[c, j] gate_j``; the terms sum to
    its activation."""
    dv, T = un.u.shape[-1], un.gc.shape[-1]
    v, j = a // dv, a % dv
    h = v // un.rep
    b = _docs(b, t)[0]
    G = un.gc[b, v]  # [F, T]
    late = torch.arange(T, device=t.device)[None] > t[:, None]
    gam = (G.gather(1, t[:, None]) - G).masked_fill(late, float("-inf")).exp()  # Γ_tr
    c = (h * un.dk)[:, None, None] + torch.arange(un.dk, device=t.device)  # [F, 1, dk]: the key head's channels
    kh = un.k[b[:, None, None], torch.arange(T, device=t.device)[None, :, None], c]  # [F, T, dk]
    S = torch.einsum("fr,frc->fc", gam * un.u[b, v, :, j], kh)
    return un.q[b[:, None], t[:, None], c[:, 0]] * S * un.gate[b, t, v, j][:, None]


def key_writes(un: Unrolled, b: int | torch.Tensor, t: torch.Tensor, n: torch.Tensor,
               lens: torch.Tensor | None = None) -> torch.Tensor:
    """``[F, Hv, dv]``: what keys ``n`` ``[F]`` at positions ``t`` of document ``b`` (one, or one per firing ``[F]``)
    write, as the document's reads of their slots take it: ``k̂_{t,c} u_t`` passed to the output projection by every
    later read, ``Σ_{t' ≥ t} q̂_{t',c} Γ_{t't} k̂_{t,c} u_t ⊙ gate_{t'}`` (0 off the key head's value heads, and masked
    past each document's real length ``lens`` when provided), each read's term in its OV neurons' activations, exactly."""
    b, docs = _docs(b, t)
    Hv, T = un.u.shape[1], un.u.shape[2]
    own = (torch.arange(Hv, device=t.device)[None] // un.rep) == (n // un.dk)[:, None]
    G = un.gc[b]  # [F, Hv, T]
    ar = torch.arange(T, device=t.device)[None]
    drop = ar < t[:, None]  # [F, T]
    if lens is not None:
        drop = drop | (ar >= lens[b][:, None])
    ahead = (G - G.gather(2, t[:, None, None].expand(-1, Hv, 1))).masked_fill(drop[:, None], float("-inf")).exp()  # Γ_{t't}
    w = un.q[b, :, n][:, None, :] * ahead * own[..., None]  # [F, Hv, T']
    gate = w.new_empty(len(t), Hv, un.u.shape[-1])
    for d, i in docs:
        gate[i] = torch.einsum("fvs,svj->fvj", w[i], un.gate[d])
    return un.k[b, t, n][:, None, None] * un.u[b, :, t] * gate


def _rule(k, q, v, beta, decay, gate, eps, s0=None, keep=False, final=False):
    """The delta rule a position at a time in torch (``kernels.delta_sides`` on CUDA, this its reference): unit keys
    ``k`` and scaled queries ``q`` ``[B, T, Hk, dk]``, values ``v`` ``[B, T, Hv, dv]``, ``beta`` and ``decay``
    ``[B, T, Hv]``, the output norm's ``gate`` ``[B, T, Hv, dv]`` and ``eps``, the memory to start from ``s0``. Returns
    the reads ``o``, the query side's size unsigned ``[B, T, Hk·dk]``, the pseudo-values and ``gr`` (with ``keep``) and
    the last state."""
    B, T, hk, dk = k.shape
    hv, dv = v.shape[2:]
    rep = hv // hk
    qh, kh = q.repeat_interleave(rep, 2), k.repeat_interleave(rep, 2)
    S = k.new_zeros(B, hv, dk, dv) if s0 is None else s0.float().clone()
    o, read = k.new_empty(B, T, hv, dv), k.new_empty(B, T, hk * dk)
    U, GR = (k.new_empty(B, T, hv, dv), k.new_empty(B, T, hv, dv)) if keep else (None, None)
    for t in range(T):
        S.mul_(decay[:, t, :, None, None])
        u = (v[:, t] - torch.einsum("bvd,bvdj->bvj", kh[:, t], S)) * beta[:, t, :, None]
        S.add_(kh[:, t, :, :, None] * u[:, :, None, :])
        qS = qh[:, t, :, :, None] * S  # [B, Hv, dk, dv]: each QK neuron's term in each channel of o
        ot = qS.sum(2)
        o[:, t] = ot
        gr = gate[:, t] * torch.rsqrt(ot.pow(2).mean(-1, keepdim=True) + eps)
        read[:, t] = (qS * gr[:, :, None, :]).pow(2).sum(-1).view(B, hk, rep, dk).sum(2).sqrt().view(B, -1)
        if keep:
            U[:, t], GR[:, t] = u, gr
    return o, read, U, GR, S


def sides(la, x: torch.Tensor, keep: bool = False, state: tuple | None = None, final: bool = False) -> dict:
    """A DeltaNet mixer ``la``'s QK neurons over documents ``x`` ``[B, T, d]`` (the mixer's input), the delta rule run
    exactly one position at a time in fp32 (``kernels.delta_sides`` on CUDA, ``_rule`` elsewhere): ``key``, ``read`` ``[B, T, C]`` (the two sides' activations), ``beta``
    (the key side's ``β̄``), ``qc`` (``q̂_c``, scaled), ``pre_k``,
    ``pre_q`` ``[B, T, C]`` (their convolutions' outputs before the SiLU) and ``o`` ``[B, T, Hv, dv]`` (the memory's
    read, before its norm and gate). With ``keep``, the parts that split a read over its writers: ``u`` (pseudo-values,
    ``[B, T, Hv, dv]``), ``gc`` (cumulative log decay, ``[B, T, Hv]``), ``k``, ``q`` (unit keys, scaled queries,
    ``[B, T, Hk, dk]``), ``gr`` (each channel's gate over the rms, ``[B, T, Hv, dv]``) and ``vb`` (``β v``).

    ``state``: where earlier positions left the documents, ``(S, tail)``, the memory ``[B, Hv, dk, dv]`` and the
    convolution's last ``K − 1`` inputs ``[B, 2C + Hv·dv, K − 1]``, to continue them (``07_drivers.py``: one prefix,
    many continuations); ``final`` adds ``state``, where these positions leave them."""
    w = delta_parts(la)
    hk, hv, dk, dv = la.num_k_heads, la.num_v_heads, la.head_k_dim, la.head_v_dim
    C, rep = hk * dk, hv // hk
    B, T = x.shape[:2]
    x = x.float()
    mixed = F.linear(x, w.qkv.float())  # [B, T, 2C + Hv·dv]
    cw = la.conv1d.weight.float()
    K = cw.shape[-1]
    if x.is_cuda and cuda_kernels.available():
        tail = None if state is None else state[1].float().transpose(1, 2)  # [B or D, K-1, C_all]
        c = cuda_kernels.causal_conv1d_ntc(mixed, cw.squeeze(1), tail)
    else:
        mt = mixed.transpose(1, 2)
        if state is None:
            head = F.pad(mt, (K - 1, 0))
        else:
            t0 = state[1].float()
            if t0.shape[0] != B:
                t0 = t0.repeat_interleave(B // t0.shape[0], 0)
            head = torch.cat([t0, mt], -1)
        c = F.conv1d(head, cw, groups=cw.shape[0]).transpose(1, 2)  # [B, T, 2C + Hv·dv]
    a = F.silu(c)
    qn = _l2(a[..., :C].reshape(B, T, hk, dk))[0]
    q_use = qn if w.B is None else torch.einsum("bthk,hke->bthe", qn, w.B.float())
    q = q_use * dk ** -0.5
    k = _l2(a[..., C:2 * C].reshape(B, T, hk, dk))[0]
    v = a[..., 2 * C:].reshape(B, T, hv, dv)
    beta = w.beta * F.linear(x, w.b.float()).sigmoid()  # [B, T, Hv]
    g = -la.A_log.float().exp() * F.softplus(F.linear(x, w.a.float()) + la.dt_bias.float())
    z_pre = F.linear(x, w.z.float()).reshape(B, T, hv, dv)
    gate = w.norm.weight.float() * (torch.sigmoid(z_pre) if w.gate_act == "sigmoid" else F.silu(z_pre))
    eps = getattr(w.norm, "variance_epsilon", getattr(w.norm, "eps", 1e-6))
    if x.is_cuda and cuda_kernels.available():
        rule = cuda_kernels.delta_sides
    elif x.is_mps and mps_kernels.available() and mps_kernels.supports_delta_sides(dk, dv):
        rule = mps_kernels.delta_sides
    else:
        rule = _rule
    s0 = None if state is None else state[0]
    if s0 is not None and rule is _rule and s0.shape[0] != B:
        s0 = s0.repeat_interleave(B // s0.shape[0], 0)
    o, read, U, GR, S = rule(k, q, v, beta, g.exp(), gate, eps, s0, keep, final)
    read = read * q.reshape(B, T, C).sign()
    bk = beta.view(B, T, hk, rep).mean(-1).repeat_interleave(dk, -1)
    out = {"key": bk * k.reshape(B, T, C), "read": read, "beta": bk, "qc": q.reshape(B, T, C),
           "pre_k": c[..., C:2 * C], "pre_q": c[..., :C], "o": o}
    if keep:
        out |= {"u": U, "gc": g.cumsum(1), "k": k, "q": q, "gr": GR, "vb": v * beta[..., None]}
    if final:
        tail_out = mixed[:, -(K - 1):].transpose(1, 2) if T >= K - 1 else (
            F.pad(mixed.transpose(1, 2), (K - 1 - T, 0)) if state is None else
            torch.cat([state[1].float() if state[1].shape[0] == B else state[1].float().repeat_interleave(B // state[1].shape[0], 0),
                       mixed.transpose(1, 2)], -1)[..., -(K - 1):])
        out["state"] = (S, tail_out.contiguous())
    return out
