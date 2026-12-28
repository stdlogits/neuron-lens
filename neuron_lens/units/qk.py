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


def is_qk_layer(g: geometry.Layer) -> bool:
    """Whether layer ``g`` has natural fused QK neurons: unsplit Gated DeltaNet or plain (non-bilinear) TGA."""
    return bool((g.deltanet or g.qk_silu) and not g.bilinear)


def layers(model_id: str) -> list[int]:
    """The layers with QK neurons: unsplit Gated DeltaNet layers and plain TGA layers (bilinear bTGA/bGDN layers
    split keys and queries into separate K and Q neurons)."""
    return [l for l, g in enumerate(geometry.layout(model_id)) if is_qk_layer(g)]


@functools.cache
def width(model_id: str, layer: int | None = None) -> int:
    """The QK neurons layer ``layer`` has (``key heads · d_k``, 0 for a layer without), or with no layer the grid's
    width ``W``, the widest layer's. In a list of poles, pole ``n`` of a layer is id ``layer · 2W + n``, ``+ W`` for its
    ``−`` pole, as ``ov_neurons.width``'s grid; rows with sides (``rows``) are ``layer · 4W + pole · 2W + side · W + n``."""
    geo = geometry.layout(model_id)
    if layer is not None:
        g = geo[layer]
        return g.kv_heads * g.kd if is_qk_layer(g) else 0
    return max((g.kv_heads * g.kd for g in geo if is_qk_layer(g)), default=0)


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
    projection row times its convolution's taps summed (DeltaNet) or direct projection row (plain TGA) and the input
    norm's scale; ``k_lag``, ``q_lag`` ``[n]`` (−1 on plain TGA without conv1d), and ``k_tap``, ``q_tap`` (NaN on TGA)."""
    geo = geometry.layout(model_id)[layer]
    r = projections.qk(model_id, geo, dev)
    rep = geo.q_heads // geo.kv_heads
    out = {"k": r["Wk"], "q": r["Wq"].view(geo.kv_heads, rep, geo.kd, -1)[:, 0].flatten(0, 1)}
    n = width(model_id, layer)
    if not geo.deltanet:
        neg1 = torch.full((n,), -1, dtype=torch.long, device=dev)
        nan = torch.full((n,), float("nan"), dtype=torch.float32, device=dev)
        out |= {"k_lag": neg1, "q_lag": neg1.clone(), "k_tap": nan, "q_tap": nan.clone()}
        return out
    taps = projections._delta_rows(model_id, geo, dev)["taps"]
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


def tga_attend(at, x: torch.Tensor):
    """Plain TGA softmax mixer ``at``'s parts over documents ``x`` ``[B, T, d]`` (post-input-norm), returning a
    ``kq.State`` with identity channel basis (no ICA needed)."""
    from neuron_lens.units import kq as kq_neurons
    hd = at.head_dim
    G = at.k_proj.weight.shape[0] // hd
    H = at.q_proj.weight.shape[0] // hd
    if getattr(at, "q_proj", None) is not None and H == 2 * G and getattr(at, "o_gate", None) is None and getattr(at, "g_proj", None) is None:
        H = H // 2
    b_id = {"k": kq_neurons._identity_basis(G, hd, x.device), "q": kq_neurons._identity_basis(H, hd, x.device)}
    return kq_neurons.attend(at, x, b_id, need_ov=True)


def tga_sides(at, x: torch.Tensor) -> dict:
    """Plain TGA softmax mixer ``at``'s fused QK neuron activations over ``x`` ``[B, T, d]`` (post-input-norm) in fp32:
    ``key`` = ``k̂`` and ``read`` = ``q̂`` ``[B, T, G·hd]`` after ``QK-SiLU`` and ``k_norm``/``q_norm`` (with ``beta`` = 1
    and ``qc`` = ``q̂`` for schema compatibility with DeltaNet QK neurons)."""
    from relp.adapters import norm_to_spec
    from relp.layers.norms import _qk_normed_spec
    B, T, _ = x.shape
    hd = at.head_dim
    xf = x.float()
    lin = lambda mod: F.linear(xf, mod.weight.float(), None if mod.bias is None else mod.bias.float())  # noqa: E731
    k = lin(at.k_proj).view(B, T, -1, hd)
    qp = lin(at.q_proj)
    G = k.shape[2]
    q = qp.view(B, T, -1, hd)
    if q.shape[2] == 2 * G and getattr(at, "o_gate", None) is None and getattr(at, "g_proj", None) is None:
        q = qp.view(B, T, G, 2 * hd)[..., :hd]
    if getattr(at, "qk_silu", False):
        q, k = F.silu(q), F.silu(k)
    qn = _qk_normed_spec(norm_to_spec(getattr(at, "q_norm", None)), q, torch.float32)[0].float()
    kn = _qk_normed_spec(norm_to_spec(getattr(at, "k_norm", None)), k, torch.float32)[0].float()
    if qn.shape[2] > G:
        qn = qn.view(B, T, G, qn.shape[2] // G, hd)[:, :, :, 0]
    kf, qf = kn.reshape(B, T, -1), qn.reshape(B, T, -1)
    return {"key": kf, "read": qf, "beta": torch.ones_like(kf), "qc": qf}


def _batch_idx(b: int | torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Normalize document index ``b`` (scalar or ``[F]``) to a ``[F]`` long tensor on ``t.device`` without syncing."""
    if not torch.is_tensor(b) or b.dim() == 0:
        return torch.as_tensor(b, dtype=torch.long, device=t.device).expand_as(t)
    return b.long()


def read_parts(un, b: int | torch.Tensor, t: torch.Tensor, n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reads by QK neurons ``n`` ``[F]`` at positions ``t`` of document ``b`` (one, or one per firing ``[F]``): ``coef``
    ``[F, Hv, T]``, each writer ``r``'s weight on the key head's value heads (DeltaNet exact ``q̂_{t,c} Γ_tr k̂_{r,c}`` or
    plain TGA first-order softmax ``scale · q̂_{t,c} p_{tr} (k̂_{r,c} − k̄_{t,c})``), and ``part`` ``[F, Hv, dv]``, the QK
    neuron's term in each OV neuron's activation there (0 off its value heads)."""
    b = _batch_idx(b, t)
    F_, dev = len(t), t.device
    if not isinstance(un, Unrolled):
        H, T = un.p.shape[1], un.p.shape[2]
        dk, dv, rep = un.k.shape[-1], un.v.shape[-1], un.rep
        if F_ == 0:
            return un.q.new_empty(0, H, T), un.q.new_empty(0, H, dv)
        gh, c = n // dk, n % dk
        vs = gh[:, None] * rep + torch.arange(rep, device=dev)  # [F, rep]
        b2 = b[:, None]
        p = un.p[b2, vs, t[:, None], :]  # [F, rep, T]
        q_val = un.q[b2, t[:, None], vs, c[:, None]]  # [F, rep]
        k_all = un.k[b, :, gh, c]  # [F, T]
        k_bar = (p * k_all[:, None, :]).sum(-1, keepdim=True)  # [F, rep, 1]
        coef_rep = un.scale * q_val[:, :, None] * p * (k_all[:, None, :] - k_bar)  # [F, rep, T]
        part_rep = coef_rep.new_empty(F_, rep, dv)
        chunk = max(1, (16 * 2**20) // max(1, rep * T * dv))
        for s0 in range(0, F_, chunk):
            s1 = min(s0 + chunk, F_)
            v_sel = un.v[b[s0:s1], :, gh[s0:s1], :]  # [c, T, dv]
            part_rep[s0:s1] = torch.einsum("fvr,frj->fvj", coef_rep[s0:s1], v_sel)
        if un.sg is not None:
            part_rep = part_rep * un.sg[b2, t[:, None], vs]
        fi = torch.arange(F_, device=dev)[:, None]
        coef = un.q.new_zeros(F_, H, T)
        part = un.q.new_zeros(F_, H, dv)
        coef[fi, vs] = coef_rep
        part[fi, vs] = part_rep
        return coef, part
    Hv, T, dv = un.u.shape[1:]
    rep = un.rep
    if F_ == 0:
        return un.q.new_empty(0, Hv, T), un.q.new_empty(0, Hv, dv)
    vs = (n // un.dk)[:, None] * rep + torch.arange(rep, device=dev)  # [F, rep]
    b2 = b[:, None]
    G = un.gc[b2, vs]  # [F, rep, T]
    late = torch.arange(T, device=dev)[None] > t[:, None]
    gam = (G.gather(2, t[:, None, None].expand(-1, rep, 1)) - G).masked_fill(late[:, None], float("-inf")).exp()
    coef_rep = (un.q[b, t, n][:, None] * un.k[b, :, n])[:, None, :] * gam  # [F, rep, T]
    part_rep = coef_rep.new_empty(F_, rep, dv)
    chunk = max(1, (16 * 2**20) // max(1, rep * T * dv))
    for s0 in range(0, F_, chunk):
        s1 = min(s0 + chunk, F_)
        u_sel = un.u[b2[s0:s1], vs[s0:s1]]  # [c, rep, T, dv]
        part_rep[s0:s1] = torch.einsum("fvr,fvrj->fvj", coef_rep[s0:s1], u_sel)
    part_rep = part_rep * un.gate[b2, t[:, None], vs]
    fi = torch.arange(F_, device=dev)[:, None]
    coef = un.q.new_zeros(F_, Hv, T)
    part = un.q.new_zeros(F_, Hv, dv)
    coef[fi, vs] = coef_rep
    part[fi, vs] = part_rep
    return coef, part


def writer_shares(un, b: int | torch.Tensor, t: torch.Tensor, coef: torch.Tensor, part: torch.Tensor,
                  *, n: torch.Tensor | None = None) -> torch.Tensor:
    """``[F, T]``: each writer's exact share of a read (``read_parts``, document ``b`` as there), its term projected on
    the read's part over the part's squared norm; they sum to 1 over ``r ≤ t``."""
    b = _batch_idx(b, t)
    F_, dev = len(t), t.device
    if F_ == 0:
        return coef.new_empty(0, coef.shape[-1])
    if not isinstance(un, Unrolled):
        H, T = un.p.shape[1], un.p.shape[2]
        dk, dv, rep = un.k.shape[-1], un.v.shape[-1], un.rep
        num = coef.new_empty(F_, T)
        if n is not None:
            gh = n // dk
            vs = gh[:, None] * rep + torch.arange(rep, device=dev)
            fi = torch.arange(F_, device=dev)[:, None]
            b2 = b[:, None]
            gp_rep = part[fi, vs] if un.sg is None else (un.sg[b2, t[:, None], vs] * part[fi, vs])
            coef_rep = coef[fi, vs]  # [F, rep, T]
            chunk = max(1, (16 * 2**20) // max(1, rep * T * dv))
            for s0 in range(0, F_, chunk):
                s1 = min(s0 + chunk, F_)
                v_sel = un.v[b[s0:s1], :, gh[s0:s1], :]  # [c, T, dv]
                p_sel = un.p[b2[s0:s1], vs[s0:s1], t[s0:s1, None], :]  # [c, rep, T]
                v_bar = torch.einsum("fvr,frj->fvj", p_sel, v_sel)  # [c, rep, dv]
                y_c = torch.einsum("frj,fvj->fvr", v_sel, gp_rep[s0:s1]) - (v_bar * gp_rep[s0:s1]).sum(-1, keepdim=True)
                num[s0:s1] = (coef_rep[s0:s1] * y_c).sum(1)
        else:
            gp = part if un.sg is None else (un.sg[b, t] * part)  # [F, H, dv]
            chunk = max(1, (16 * 2**20) // max(1, H * T * dv))
            for s0 in range(0, F_, chunk):
                s1 = min(s0 + chunk, F_)
                v_sel = un.v[b[s0:s1]].repeat_interleave(rep, dim=2) if rep > 1 else un.v[b[s0:s1]]  # [c, T, H, dv]
                p_sel = un.p[b[s0:s1], :, t[s0:s1], :]  # [c, H, T]
                v_bar = torch.einsum("fhr,frhj->fhj", p_sel, v_sel)
                y_c = torch.einsum("frhj,fhj->fhr", v_sel, gp[s0:s1]) - (v_bar * gp[s0:s1]).sum(-1, keepdim=True)
                num[s0:s1] = (coef[s0:s1] * y_c).sum(1)
        return num / part.pow(2).sum((1, 2)).clamp_min(1e-30)[:, None]
    Hv, T, dv = un.u.shape[1:]
    num = coef.new_empty(F_, T)
    if n is not None:
        rep = un.rep
        vs = (n // un.dk)[:, None] * rep + torch.arange(rep, device=dev)  # [F, rep]
        fi = torch.arange(F_, device=dev)[:, None]
        b2 = b[:, None]
        gp_rep = un.gate[b2, t[:, None], vs] * part[fi, vs]  # [F, rep, dv]
        coef_rep = coef[fi, vs]  # [F, rep, T]
        chunk = max(1, (16 * 2**20) // max(1, rep * T * dv))
        for s0 in range(0, F_, chunk):
            s1 = min(s0 + chunk, F_)
            u_sel = un.u[b2[s0:s1], vs[s0:s1]]  # [c, rep, T, dv]
            y_c = torch.einsum("fvrj,fvj->fvr", u_sel, gp_rep[s0:s1])
            num[s0:s1] = (coef_rep[s0:s1] * y_c).sum(1)
    else:
        gp = un.gate[b, t] * part  # [F, Hv, dv]
        chunk = max(1, (16 * 2**20) // max(1, Hv * T * dv))
        for s0 in range(0, F_, chunk):
            s1 = min(s0 + chunk, F_)
            u_sel = un.u[b[s0:s1]]  # [c, Hv, T, dv]
            y_c = torch.einsum("fvrj,fvj->fvr", u_sel, gp[s0:s1])
            num[s0:s1] = (coef[s0:s1] * y_c).sum(1)
    return num / part.pow(2).sum((1, 2)).clamp_min(1e-30)[:, None]


def ov_split(un, b: int | torch.Tensor, t: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """``[F, d_k]``: OV neurons ``a`` ``[F]`` (``v · dv + j``) at positions ``t`` of document ``b`` (one, or one per
    firing ``[F]``), each split over its key head's QK neurons (exact ``q̂_{t,c} S_t[c, j] gate_j`` on DeltaNet;
    first-order softmax ``gate_j · scale · q̂_{t,c} Σ_s p_{ts} k̂_{s,c} (v_{s,j} − v̄_{t,j})`` on plain TGA)."""
    b = _batch_idx(b, t)
    if not isinstance(un, Unrolled):
        dv = un.v.shape[-1]
        v, j = a // dv, a % dv
        h = v // un.rep
        p = un.p[b, v, t, :]  # [F, T]
        v_j = un.v[b, :, h, j]  # [F, T]
        v_bar = (p * v_j).sum(-1, keepdim=True)  # [F, 1]
        w_s = p * (v_j - v_bar)  # [F, T]
        k_all = un.k[b, :, h, :]  # [F, T, dk]
        out = un.scale * un.q[b, t, v, :] * torch.einsum("fr,frc->fc", w_s, k_all)
        return out if un.sg is None else out * un.sg[b, t, v, j][:, None]
    dv, T = un.u.shape[-1], un.gc.shape[-1]
    v, j = a // dv, a % dv
    h = v // un.rep
    G = un.gc[b, v]  # [F, T]
    late = torch.arange(T, device=t.device)[None] > t[:, None]
    gam = (G.gather(1, t[:, None]) - G).masked_fill(late, float("-inf")).exp()  # Γ_tr
    c = (h * un.dk)[:, None, None] + torch.arange(un.dk, device=t.device)  # [F, 1, dk]: the key head's channels
    kh = un.k[b[:, None, None], torch.arange(T, device=t.device)[None, :, None], c]  # [F, T, dk]
    S = torch.einsum("fr,frc->fc", gam * un.u[b, v, :, j], kh)
    return un.q[b[:, None], t[:, None], c[:, 0]] * S * un.gate[b, t, v, j][:, None]


def key_writes(un, b: int | torch.Tensor, t: torch.Tensor, n: torch.Tensor,
               lens: torch.Tensor | None = None) -> torch.Tensor:
    """``[F, Hv, dv]``: what keys ``n`` ``[F]`` at positions ``t`` of document ``b`` (one, or one per firing ``[F]``)
    write, as the document's reads of their slots take it (exact delta-rule sum on DeltaNet; first-order softmax
    OV push summed over later queries ``t' ≥ t`` on plain TGA)."""
    b = _batch_idx(b, t)
    F_, dev = len(t), t.device
    if not isinstance(un, Unrolled):
        H, T = un.p.shape[1], un.p.shape[2]
        dk, dv, rep = un.k.shape[-1], un.v.shape[-1], un.rep
        if F_ == 0:
            return un.q.new_empty(0, H, dv)
        gh, c = n // dk, n % dk
        vs = gh[:, None] * rep + torch.arange(rep, device=dev)  # [F, rep]
        b2 = b[:, None]
        ar = torch.arange(T, device=dev)[None]
        drop = ar < t[:, None]  # [F, T]
        if lens is not None:
            drop = drop | (ar >= lens[b][:, None])
        out_rep = un.q.new_empty(F_, rep, dv)
        chunk = max(1, (16 * 2**20) // max(1, rep * T * max(T, dv)))
        for s0 in range(0, F_, chunk):
            s1 = min(s0 + chunk, F_)
            bs_c, vs_c, gh_c, c_c, t_c = b[s0:s1], vs[s0:s1], gh[s0:s1], c[s0:s1], t[s0:s1]
            b2_c = bs_c[:, None]
            p_all = un.p[b2_c, vs_c]  # [c, rep, T', T_k]
            k_all = un.k[bs_c, :, gh_c, c_c]  # [c, T_k]
            k_bar = torch.einsum("fvtr,fr->fvt", p_all, k_all)  # [c, rep, T']
            k_s = un.k[bs_c, t_c, gh_c, c_c][:, None, None]  # [c, 1, 1]
            p_ts = p_all.gather(3, t_c[:, None, None, None].expand(-1, rep, T, 1)).squeeze(-1)  # [c, rep, T']
            q_all = un.q.permute(0, 2, 1, 3)[b2_c, vs_c].gather(3, c_c[:, None, None, None].expand(-1, rep, T, 1)).squeeze(-1)  # [c, rep, T']
            dp = (un.scale * q_all * p_ts * (k_s - k_bar)).masked_fill(drop[s0:s1, None, :], 0.0)  # [c, rep, T']
            v_all = un.v[bs_c, :, gh_c, :]  # [c, T_k, dv]
            v_s = un.v[bs_c, t_c, gh_c, :]  # [c, dv]
            v_bar = torch.einsum("fvtr,frj->fvtj", p_all, v_all)  # [c, rep, T', dv]
            if un.sg is not None:
                g_all = un.sg.permute(0, 2, 1, 3)[b2_c, vs_c]  # [c, rep, T', dv]
                dp_g = dp[..., None] * g_all
            else:
                dp_g = dp[..., None]
            out_rep[s0:s1] = (dp_g * (v_s[:, None, None, :] - v_bar)).sum(2)
        out = un.q.new_zeros(F_, H, dv)
        out[torch.arange(F_, device=dev)[:, None], vs] = out_rep
        return out
    Hv, T, dv = un.u.shape[1:]
    rep = un.rep
    if F_ == 0:
        return un.q.new_empty(0, Hv, dv)
    vs = (n // un.dk)[:, None] * rep + torch.arange(rep, device=dev)  # [F, rep]
    b2 = b[:, None]
    G = un.gc[b2, vs]  # [F, rep, T]
    ar = torch.arange(T, device=dev)[None]
    drop = ar < t[:, None]  # [F, T]
    if lens is not None:
        drop = drop | (ar >= lens[b][:, None])
    ahead = (G - G.gather(2, t[:, None, None].expand(-1, rep, 1))).masked_fill(drop[:, None], float("-inf")).exp()  # Γ_{t't}
    w = un.q[b, :, n][:, None, :] * ahead  # [F, rep, T']
    gate_t = un.gate.transpose(1, 2)  # [B, Hv, T, dv] (view)
    gsum = w.new_empty(F_, rep, dv)
    chunk = max(1, (16 * 2**20) // max(1, rep * T * dv))
    for s0 in range(0, F_, chunk):
        s1 = min(s0 + chunk, F_)
        g_sel = gate_t[b2[s0:s1], vs[s0:s1]]  # [c, rep, T, dv]
        gsum[s0:s1] = torch.einsum("fvs,fvsj->fvj", w[s0:s1], g_sel)
    out_rep = un.k[b, t, n][:, None, None] * un.u[b2, vs, t[:, None]] * gsum
    out = un.q.new_zeros(F_, Hv, dv)
    out[torch.arange(F_, device=dev)[:, None], vs] = out_rep
    return out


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
