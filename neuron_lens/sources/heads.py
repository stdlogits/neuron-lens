"""Attention and DeltaNet head source decomposition (``HeadSources``)."""
import bisect
from collections import defaultdict
from collections.abc import Callable, Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from relp import layers
from relp.adapters import probe_norm_offset
from relp.layers.deltanet import _conv_t
from relp.layers.norms import _rope
from relp.rules import attention, delta_parts, gate_in_q, norm_eps, norm_weight

from neuron_lens.data import corpus, graph
from neuron_lens.models import anatomy, experts, geometry
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons
from neuron_lens.data.catalog import (
    MODEL,
    N_CONTEXTS,
    column,
    head_rows,
    head_table,
)
from neuron_lens.data.firings import firing_plan
from neuron_lens.sources.fp32 import fp32_layer, restore_fp32
from neuron_lens.sources.stream import (
    CHANNELS,
    FIRE,
    PIECE,
    RANK,
    RANK_WITH,
    Stream,
    _input_norm,
    _normed,
    _per_head,
    acts_column,
    attention_map,
    fires_with,
    make_cap,
    mean_top,
    mixer_parts,
)


def keep_top(ids: torch.Tensor, vals: torch.Tensor, new_ids: torch.Tensor, new_vals: torch.Tensor, k: int) -> tuple:
    """A running top ``k`` by ``|value|``: ``(ids, vals)`` ``[N, k]`` merged with ``new_vals`` ``[N, n]``, whose ids are ``new_ids``
    (``[n]``, or ``[N, n]``)."""
    top = new_vals.abs().topk(min(k, new_vals.shape[1]), dim=1).indices
    ni = new_ids[top] if new_ids.dim() == 1 else new_ids.gather(1, top)
    ai, av = torch.cat([ids, ni], 1), torch.cat([vals, new_vals.gather(1, top)], 1)
    best = av.abs().topk(k, dim=1).indices
    return ai.gather(1, best), av.gather(1, best)


def append_with_compact(dst: dict, m_t: torch.Tensor, r_t: torch.Tensor,
                        wid: torch.Tensor, wl: torch.Tensor) -> None:
    """Append compact ``(rows_i32 [F_m], wid_i32 [F_m, K])`` per layer ``m`` to ``dst[m]`` (4 B/entry vs 12 B expanded)."""
    pos = wl > 0
    has_row = pos.any(1)
    if not has_row.any():
        return
    has_row_cpu = has_row.cpu()
    m_c = m_t[has_row_cpu] if m_t.device.type == "cpu" else m_t[has_row].cpu()
    r_c = (r_t[has_row_cpu] if r_t.device.type == "cpu" else r_t[has_row].cpu()).to(torch.int32)
    wid_c = torch.where(pos[has_row], wid[has_row], -1).to(torch.int32).cpu()
    for m in m_c.unique().tolist():
        at_m = m_c == m
        wm = wid_c[at_m]
        valid_cols = (wm >= 0).any(0).nonzero()
        if len(valid_cols):
            k_max = int(valid_cols[-1].item()) + 1
            dst[m].append((r_c[at_m], wm[:, :k_max].contiguous()))


def expand_with(wit: list[tuple[torch.Tensor, torch.Tensor]], lo: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand one layer's compact ``(rows_i32 [F_m], wid_i32 [F_m, K])`` (or legacy 1D ``(r, i)``) entries for ``fires_with``."""
    rs, ids = [], []
    for r_e, i_e in wit:
        if i_e.dim() == 2:
            n_idx, j_idx = (i_e >= 0).nonzero(as_tuple=True)
            if len(n_idx):
                rs.append((r_e[n_idx].long() - lo).to(torch.int32))
                ids.append(i_e[n_idx, j_idx].to(torch.int32))
        elif len(i_e):
            rs.append((r_e.long() - lo).to(torch.int32))
            ids.append(i_e.to(torch.int32))
    if not rs:
        return torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.int32)
    return (rs[0] if len(rs) == 1 else torch.cat(rs)), (ids[0] if len(ids) == 1 else torch.cat(ids))


class _DocPicked:
    """Zero-copy per-document view into a batch's ``experts.Picked`` (for batched ``HeadSources.run``)."""

    def __init__(self, picked: experts.Picked, off: int, length: int):
        self.picked, self.off, self.length, self.r = picked, off, length, picked.r
        self.E, self.I = picked.E, picked.I

    def active(self):
        exp, act, sh = self.picked.active()
        sl = slice(self.off, self.off + self.length)
        return exp[sl], act[sl], None if sh is None else sh[sl]

    def __getitem__(self, u):
        return self.picked[u + self.off]


class HeadSources:
    """Source columns folded into ``heads/firings.parquet`` and per-layer ``graph/context_heads_L<l>.parquet``: what
    drives each head at its first ``N_CONTEXTS`` top firings, per channel. ``run``, then ``table`` and ``summary``."""

    channels = CHANNELS

    def __init__(self, stack, dev, positions: int, flow=None):
        self.setup(stack, dev, positions, flow=flow)
        t = pq.read_table(head_table("acts"), columns=["top_doc", "top_pos", "top_val"])
        self.doc, self.pos, row = firing_plan(column(t, "top_doc", N_CONTEXTS).long(), column(t, "top_pos", N_CONTEXTS).long(), column(t, "top_val", N_CONTEXTS))
        self.row = head_rows()[row.long()]  # the table's rows on the grid
        self.accumulators(self.H)

    def setup(self, stack, dev, positions: int, flow=None) -> None:
        self.stack, self.dev, self.flow = stack, dev, (Stream(stack) if flow is None else flow)
        self.ov_width = self.flow.ov_width  # (the flow goes with the stack, before the tables)
        self.L, self.f, self.H = len(stack.layers), self.flow.f, self.flow.n_heads  # f: a sparse layer's experts' and shared
        # expert's neurons (the config's is a dense MLP's); heads on the grid
        self.P = geometry.n_poles(MODEL)
        self.rate_floor = 1 / positions
        act_top = torch.stack([acts_column(l, "act_top") for l in range(self.L)]).to(dev)  # [L, P·f]
        rate = torch.stack([acts_column(l, "rate") for l in range(self.L)]).to(dev)  # [L, P·f]
        at_p = act_top.view(self.L, self.P, self.f)
        rt_p = rate.view(self.L, self.P, self.f).clamp_min(self.rate_floor)
        self.thresh_pos = (FIRE * at_p[:, 0]).reshape(-1)
        self.inv_rate_pos = (1.0 / rt_p[:, 0]).reshape(-1)
        if self.P == 2:
            self.thresh_neg = (FIRE * at_p[:, 1]).reshape(-1)
            self.inv_rate_neg = (1.0 / rt_p[:, 1]).reshape(-1)
        self.act_top = act_top.flatten()
        self.rate = rate.flatten()

    def accumulators(self, per_layer: int, layers: Iterable[int] | None = None) -> None:
        """Sums over the firings of ``per_layer`` rows a layer (a head's, an OV neuron pole's).
        ``dense[c]["heads"]`` allocates rows only for active ``layers`` (defaulting to ``self.layers`` when set,
        else all ``0..L-1``), avoiding wasted zero rows on partial-layer runs."""
        n, self.per_layer = self.L * per_layer, per_layer
        active = getattr(self, "layers", None) if layers is None else layers
        self._head_layers = list(range(self.L)) if active is None else sorted(set(active))
        self._head_slot = {l: i for i, l in enumerate(self._head_layers)}
        self._head_slot_t = torch.full((self.L,), -1, dtype=torch.long)
        for l, i in self._head_slot.items():
            self._head_slot_t[l] = i
        n_head_rows = len(self._head_layers) * per_layer
        self.count = torch.zeros(n)
        self.dense = {c: {"emb": torch.zeros(n), "mlp": torch.zeros(n), "const": torch.zeros(n),
                          "heads": torch.zeros(n_head_rows, self.L * self.H)} for c in self.channels}
        # what each channel's parts sum to over a row's firings, the shares' denominator: a firing each, or (an OV
        # neuron's gate) its pre-activation's size, so a firing whose gate sits near σ(0) weighs what its gate does
        self.weight = {c: torch.zeros(n) for c in self.channels}
        # per layer, per batch: (rows, ids, values) of the neurons and OV neurons driving them; fires-with (rows, ids)
        self.sparse = {**{c: defaultdict(list) for c in self.channels}, "with": defaultdict(list)}
        self.ov = {c: defaultdict(list) for c in self.channels}
        self.err = {c: torch.zeros(self.L) for c in self.channels}  # per layer, the largest departure from the weight

    def add_heads(self, channel: str, rows: torch.Tensor, vals: torch.Tensor) -> None:
        """Accumulate ``vals`` ``[N, L·H]`` into ``dense[channel]['heads']`` for global grid rows ``rows``."""
        if not len(rows):
            return
        slot = self._head_slot_t[rows // self.per_layer]
        idx = slot * self.per_layer + (rows % self.per_layer)
        self.dense[channel]["heads"].index_add_(0, idx, vals)

    def heads_slice(self, channel: str, layer: int) -> torch.Tensor:
        """``[per_layer, L·H]``: ``dense[channel]['heads']`` slice for ``layer`` (zeros if ``layer`` is inactive)."""
        slot = self._head_slot.get(layer)
        if slot is None:
            return torch.zeros(self.per_layer, self.L * self.H)
        s = slot * self.per_layer
        return self.dense[channel]["heads"][s:s + self.per_layer]

    def input_hooks(self, cap: dict, at: Callable = lambda h: h[0], stream: bool = True,
                    only_layers: set[int] | list[int] | None = None) -> list:
        """The stream's hooks over a pass's every position (``at``: the first document, or the batch; not with ``stream``
        False), and ``("y", l)``, the residual the heads read: their input norm's input, or the layer's."""
        upto = max(only_layers) if only_layers else None
        hooks = self.flow.hooks(cap, at, upto=upto, need_x=False) if stream else []
        want = None if only_layers is None else set(only_layers)
        for l, lay in enumerate(self.flow.layers):
            if want is not None and l not in want:
                continue
            ln = _input_norm(lay)
            if ln is not None:
                # Prime relp's cached norm-offset probe before attaching a pre-hook to ``ln``,
                # otherwise the first later ``norm_weight(ln)`` call runs ``ln(probe)`` and fires this hook.
                probe_norm_offset(ln)
            hooks.append(ln.register_forward_pre_hook(lambda mod, a, l=l: cap.__setitem__(("y", l), at(a[0]).float())) if ln is not None
                         else lay.register_forward_pre_hook(lambda mod, a, kw, l=l: cap.__setitem__(
                             ("y", l), at(a[0] if a else kw["hidden_states"]).float()), with_kwargs=True))
        return hooks

    def input_scale(self, y: torch.Tensor, M: int) -> torch.Tensor:
        """``[..., T, 1]``: layer ``M``'s input norm's scale over the residual ``y`` ``[..., T, d]`` entering its mixer."""
        ln = _input_norm(self.flow.layers[M])
        yc = y - y.mean(-1, keepdim=True) if self.flow.centred else y
        return torch.ones_like(y[..., :1]) if ln is None else torch.rsqrt(yc.pow(2).mean(-1, keepdim=True) + norm_eps(ln))

    def reads(self, m: layers.Attention | kq_neurons.State, M: int, h: int, t: int, inv: torch.Tensor,
              *, bi: int = 0, xn: torch.Tensor | None = None) -> dict:
        """Per channel, ``(R [n, d], pos [n], const)``: the reads of the residual entering layer ``M``, each at its position,
        and the read's own constant (its projection's and the norm's biases), whose sum over the sources is 1. ``m``: the
        layer's ``attention_map`` or a shared ``kq_neurons.State`` (at batch item ``bi``; pass ``xn`` ``[T, d]`` when
        ``m.v_per_head`` projected ``v`` into an OV basis), ``inv`` ``[T, 1]`` the input norm's scale."""
        lay = self.flow.layers[M]
        at, ln = attention(lay), _input_norm(lay)
        gamma = 1.0 if ln is None else norm_weight(ln).float()
        hd = at.head_dim if hasattr(at, "head_dim") else at.head_size
        g = getattr(at, "num_key_value_groups", 1)
        kv, dev = h // g, self.dev
        keys = torch.arange(1, t + 1, device=dev)

        def back(w, y):  # a read y of a projection's output, as a read of its input (centred, where the norm centres)
            r = (y @ w.float()) * gamma
            return r - r.mean(-1, keepdim=True) if self.flow.centred else r

        if isinstance(m, kq_neurons.State):
            q = (m.q[bi, t, h] if m.B is None else m.q[bi, t, h] @ m.B[h]) if m.q_rot is None else m.q_rot[bi, t, h]
            q = q.float()
            p = m.p[bi, h, t, :t + 1].float()
            k = (kq_neurons._shift_keys(m.k[bi:bi + 1, :t + 1], m.shift)[0, :, kv] if m.shift else m.k[bi, :t + 1, kv]) if m.k_rot is None else m.k_rot[bi, :t + 1, kv]
            k = k.float()
            qkv_mod = getattr(at, "query_key_value", None)
            if qkv_mod is not None:
                W, B = qkv_mod.weight.view(-1, 3, hd, qkv_mod.weight.shape[-1]), qkv_mod.bias
                Wq, Wk, Wv = W[h, 0], W[kv, 1], W[kv, 2]
                bq, bk, bv = (None, None, None) if B is None else B.float().view(-1, 3, hd)[[h, kv, kv], [0, 1, 2]]
            else:
                rows_fn = lambda W, i: W[i * hd:(i + 1) * hd]
                giq = gate_in_q(at)
                Wq = at.q_proj.weight[2 * h * hd:(2 * h + 1) * hd] if giq else rows_fn(at.q_proj.weight, h)
                v_mod = getattr(at, "v_proj", None) or at.k_proj
                Wk, Wv = rows_fn(at.k_proj.weight, kv), rows_fn(v_mod.weight, kv)
                bias_fn = lambda mod, i: None if mod is None or mod.bias is None else rows_fn(mod.bias.float(), i)
                bq = (None if at.q_proj.bias is None else at.q_proj.bias.float()[2 * h * hd:(2 * h + 1) * hd]) if giq else bias_fn(at.q_proj, h)
                bk, bv = bias_fn(at.k_proj, kv), bias_fn(v_mod, kv)
            if m.v_per_head:
                v_h = F.linear(xn[:t + 1].float(), Wv.float(), bv)
                vn_mod = getattr(at, "v_norm", None)
                pv = p @ (_normed(vn_mod, v_h)[0] if vn_mod is not None else v_h)
            else:
                pv = m.o[bi, t, h].float()
            sg_row = None if m.sg is None else m.sg[bi, t, h]
            rv_t = None if m.rv is None else m.rv[bi]
            rq_t = None if m.rq is None else m.rq[bi]
            rk_t = None if m.rk is None else m.rk[bi]
            qn_mod, kn_mod = getattr(at, "q_norm", None), getattr(at, "k_norm", None)
            wqn = None if qn_mod is None else norm_weight(qn_mod)
            wkn = None if kn_mod is None else norm_weight(kn_mod)
            wqn = None if wqn is None else wqn.float()
            wkn = None if wkn is None else wkn.float()
            q_silu_d = None if m.q_silu_d is None else m.q_silu_d[bi]
            k_silu_d = None if m.k_silu_d is None else m.k_silu_d[bi]
            cos_t = None if m.cos is None else m.cos[t]
            sin_t = None if m.sin is None else m.sin[t]
            cos_k = None if m.cos is None else m.cos[keys]
            sin_k = None if m.sin is None else m.sin[keys]
            scale, B_mat, key_shift = m.scale, m.B, m.shift
        else:
            query = h % g * inv.shape[0] + t
            k_src = m.kr if hasattr(m, "kr") else m.kc
            q, p, k = m.qr[kv, query].float(), m.p[kv, query, :t + 1].float(), k_src[kv, :t + 1].float()
            if m.wqkv is not None:  # GPT-NeoX's fused projection: per head the query, key, value rows
                W, B = m.wqkv.view(-1, 3, hd, m.wqkv.shape[-1]), at.query_key_value.bias
                Wq, Wk, Wv = W[h, 0], W[kv, 1], W[kv, 2]
                bq, bk, bv = (None, None, None) if B is None else B.float().view(-1, 3, hd)[[h, kv, kv], [0, 1, 2]]
            else:
                rows_fn = lambda W, i: W[i * hd:(i + 1) * hd]
                Wq = m.wq[2 * h * hd:(2 * h + 1) * hd] if m.gate_in_q else rows_fn(m.wq, h)  # gated: the query rows, then the gate's
                Wk, Wv = rows_fn(m.wk, kv), rows_fn(m.wk if m.wv is None else m.wv, kv)
                bias_fn = lambda mod, i: None if mod is None or mod.bias is None else rows_fn(mod.bias.float(), i)
                bq = (None if at.q_proj.bias is None else at.q_proj.bias.float()[2 * h * hd:(2 * h + 1) * hd]) if m.gate_in_q else bias_fn(at.q_proj, h)
                bk, bv = bias_fn(at.k_proj, kv), bias_fn(getattr(at, "v_proj", None) or at.k_proj, kv)
            if hasattr(m, "vn"):
                pv = p @ m.vn[kv, :t + 1].float()
            elif m.o is not None:
                pv = m.o[t, h * hd:(h + 1) * hd].float()
            elif xn is not None:
                v_h = F.linear(xn[:t + 1].float(), Wv.float(), bv)
                vn_mod = getattr(at, "v_norm", None)
                pv = p @ (_normed(vn_mod, v_h)[0] if vn_mod is not None else v_h)
            else:
                raise ValueError("xn is required when m has no vn or o")
            sg_row = None if m.sg is None else m.sg[t, h * hd:(h + 1) * hd]
            rv_t, rq_t, rk_t, wqn, wkn = m.rv, m.rq, m.rk, m.wqn, m.wkn
            q_silu_d, k_silu_d = m.q_silu_d, m.k_silu_d
            cos_t = None if m.cos.shape[-1] == 0 else m.cos[t, 0]
            sin_t = None if m.sin.shape[-1] == 0 else m.sin[t, 0]
            cos_k = None if m.cos.shape[-1] == 0 else m.cos[keys, 0]
            sin_k = None if m.sin.shape[-1] == 0 else m.sin[keys, 0]
            scale, B_mat, key_shift = m.scale, m.B, m.key_shift

        start = self.flow.head_end[M - 1] if M else 0
        w = self.flow.all_heads[:, start + h * hd:start + (h + 1) * hd]
        if M in self.flow.ov_bases:
            w = w @ self.flow.ov_bases[M]["W"][h]
        if sg_row is not None:  # gated attention: the gate at the query, held
            w = w * sg_row
        o = w @ pv
        c = w.T @ o / o.pow(2).sum()
        beta = getattr(ln, "bias", None) if ln is not None else None

        def own(W, b):  # the projection's output for a zero residual: W β + b
            out = torch.zeros(hd, device=dev) if b is None else b
            return out if beta is None else out + W.float() @ beta.float()
        scaled = lambda r, *i: 1.0 if r is None else r[*i, 0]
        V = (p * scaled(rv_t, torch.arange(t + 1, device=dev), kv) * inv[:t + 1, 0])[:, None] * back(Wv, c)[None]
        s = p[1:].argmax() + 1  # the most attended key past the sink
        margin = (k[s] - k[1:].mean(0)) * scale
        size = (q * margin).sum()
        mq = margin if cos_t is None else _rope(margin, cos_t, -sin_t)  # the margin as a read of the query, before RoPE
        if B_mat is not None:
            mq = torch.einsum("de,e->d", B_mat[h], mq)
        wq, rq = _per_head(wqn, rq_t, h, t, hd)
        if q_silu_d is not None:
            wq = wq * q_silu_d[t, h]
        Q = back(Wq, mq * wq)[None] * rq * inv[t, 0] / size
        weight = torch.full((t,), -1.0 / t, device=dev)
        weight[s - 1] += 1
        qk = q.expand(t, -1) if cos_k is None else _rope(q.expand(t, -1), cos_k, -sin_k)  # the query as a read of each key, before RoPE
        wk, rk = _per_head(wkn, rk_t, kv, keys, hd)
        if k_silu_d is not None:
            wk = wk * k_silu_d[keys, kv]
        if key_shift:
            ks = key_shift
            K = torch.zeros(t + 1, Wk.shape[1], device=dev)
            w_cur = (weight * rk * inv[keys, 0] * scale / size)[:, None]
            w_prev = (weight * rk * inv[keys - 1, 0] * scale / size)[:, None]
            wk_prev = wk if isinstance(wk, float) else wk[..., :ks]
            wk_cur = wk if isinstance(wk, float) else wk[..., ks:]
            K[1:] += back(Wk[ks:], qk[:, ks:] * wk_cur) * w_cur
            K[:-1] += back(Wk[:ks], qk[:, :ks] * wk_prev) * w_prev
            k_pos = torch.arange(t + 1, device=dev)
        else:
            K = back(Wk, qk * wk)
            K = K * (weight * rk * inv[keys, 0] * scale / size)[:, None]
            k_pos = keys
        consts = ((c * own(Wv, bv)).sum(), (mq * own(Wq, bq)).sum() / size,  # (no biases, no LayerNorm: zero)
                  (weight * (qk @ own(Wk, bk))).sum() * scale / size)
        return {"v": (V, torch.arange(t + 1, device=dev), consts[0]), "q": (Q, torch.tensor([t], device=dev), consts[1]),
                "k": (K, k_pos, consts[2])}

    def delta_reads(self, d: layers.DeltaPattern | qk_neurons.Unrolled, M: int, h: int, t: int,
                    inv: torch.Tensor, *, bi: int = 0) -> dict:
        """A DeltaNet head's value channel (module docstring), as ``reads``'s: the reads of the residual entering layer
        ``M`` at every position up to ``t``. ``d``: the document's ``delta_pattern`` or a shared ``qk_neurons.Unrolled``
        (at batch item ``bi``), ``inv`` ``[T, 1]`` the input norm's scale."""
        lay = self.flow.layers[M]
        la, ln, g = anatomy.module(lay, anatomy.parts(lay).mixer), _input_norm(lay), geometry.layout(MODEL)[M]
        gamma = 1.0 if ln is None else norm_weight(ln).float()
        dv, kd2 = g.head_dim, 2 * la.key_dim
        start = self.flow.head_end[M - 1] if M else 0
        w = self.flow.all_heads[:, start + h * dv:start + (h + 1) * dv] * d.gate[bi, t, h]  # the gate at the query, held
        cols = slice(kd2 + h * dv, kd2 + (h + 1) * dv)  # the head's value channels of the convolution
        sv = torch.sigmoid(d.c[bi, :t + 1, cols])  # SiLU's ratio, held
        v = sv * d.c[bi, :t + 1, cols]
        o = w @ (d.A[bi, h, t, :t + 1] @ v)
        c = w.T @ o / o.pow(2).sum()
        coef = _conv_t((d.A[bi, h, t, :t + 1, None] * sv)[None], la.conv1d.weight.squeeze(1)[cols].float())[0]
        R = (coef * c) @ delta_parts(la).qkv[cols].float() * gamma * inv[:t + 1]
        return {"v": (R, torch.arange(t + 1, device=self.dev), torch.zeros((), device=self.dev))}

    def split(self, cap: dict, M: int, R: torch.Tensor, pos: torch.Tensor) -> tuple:
        """``(embedding, heads [M·H], neurons [M·P·f], ov, const)``: each source's part of a read ``R`` at ``pos``, the
        neurons in the pole their activation's sign gives, the OV neurons' largest (``Stream.ov_top``, or ``None``)
        and the residual's constant (its writes' biases)."""
        s = self.flow.scalars
        is_bar = self.flow.bar
        w_a = cap["rw_a", M][pos] if (is_bar and M > 0) else None
        if is_bar:
            e = (R * (cap["emb"][pos] if M == 0 else cap["emb"][pos] * w_a[:, 0:1])).sum()
        else:
            e = (R * cap["emb"][pos]).sum() * s[:M].prod()
        b = (R * self.flow.bias_in[M]).sum()
        for l, mu_v in self.flow.ov_mu_post1.items():
            if l < M:
                sc = w_a[:, self.flow.bar_slot(l)] * self.flow.attn_gains[l] if is_bar else s[l:M].prod()
                b = b + ((R @ mu_v) * cap["attn", l][pos] * sc).sum()
        if not M:
            return e, torch.zeros(0, device=self.dev), torch.zeros(0, device=self.dev), None, b

        def reach(key: str, scale: str, l: int) -> torch.Tensor:
            v = cap[key, l][pos]
            if is_bar:
                g = self.flow.attn_gains[l] if key == "z" else self.flow.mlp_gains[l]
                v = v * (w_a[:, self.flow.bar_slot(l)] * g)[:, None]
            else:
                v = v * s[l:M].prod()
            return v * cap[scale, l][pos][:, None] if (scale, l) in cap else v

        z = torch.cat([reach("z", "attn", l) for l in range(M)], 1)
        C = self.flow.head_end[M - 1]
        each = self.flow.head_reads(R, C) * z
        heads = torch.zeros(M * self.H, device=self.dev).index_add_(0, self.flow.head_of[:C], each.sum(0))
        if self.flow.ov_width:
            z_raw = torch.cat([cap["z", l][pos] for l in range(M)], 1) if (is_bar or (s[:M] < 0).any()) else z
            ov = self.flow.ov_top((each * (z_raw > 0)).sum(0)[None], (each * (z_raw < 0)).sum(0)[None], C)
        else:
            ov = None
        if self.flow.sparse:
            parts = []
            for l in range(M):
                lay = self.flow.layers[l]
                picked = cap["a", l]
                exp_u, act_u, sh_u = picked.active()
                exp_p, act_p = exp_u[pos], act_u[pos]
                if is_bar:
                    R_l = R * (w_a[:, self.flow.bar_slot(l)] * self.flow.mlp_gains[l])[:, None]
                else:
                    sc = s[l:M].prod()
                    R_l = R * sc if sc != 1.0 else R
                if ("mlp", l) in cap:
                    R_l = R_l * cap["mlp", l][pos][:, None]
                dots, sh_dots = experts.active_write_reads(lay, R_l, exp_p)
                E, I = picked.r.E, picked.r.I
                col = (exp_p[:, :, None] * I + torch.arange(I, device=self.dev)).reshape(-1)
                val = (dots * act_p).reshape(-1)
                act_f = act_p.reshape(-1)
                if self.P == 1:
                    buf = torch.zeros(self.f, device=self.dev)
                    buf.index_add_(0, col, val)
                    if sh_u is not None:
                        buf[E * I:] = (sh_dots * sh_u[pos]).sum(0)
                else:
                    buf = torch.zeros(2 * self.f, device=self.dev)
                    buf.index_add_(0, col + self.f * (act_f < 0).long(), val)
                    if sh_u is not None:
                        sh_a = sh_u[pos]
                        sh_c = sh_dots * sh_a
                        buf[E * I:self.f] = (sh_c * (sh_a > 0)).sum(0)
                        buf[self.f + E * I:] = (sh_c * (sh_a < 0)).sum(0)
                parts.append(buf)
            return e, heads, torch.cat(parts), ov, b
        if self.flow.all_neurons is None:  # a layer at a time: half-stored stacks don't materialize [d, L·f]
            parts = []
            for l in range(M):
                a_raw = cap["a", l][pos]
                a = reach("a", "mlp", l)
                each = self.flow.layer_reads(R, l) * a
                parts.append(each.sum(0) if self.P == 1 else torch.cat([(each * (a_raw > 0)).sum(0), (each * (a_raw < 0)).sum(0)]))
            return e, heads, torch.cat(parts), ov, b
        a_raw = torch.cat([cap["a", l][pos] for l in range(M)], 1) if (self.P == 2 and (is_bar or (s[:M] < 0).any())) else None
        a = torch.cat([reach("a", "mlp", l) for l in range(M)], 1)
        each = (R @ self.flow.all_neurons[:, :M * self.f]) * a
        if self.P == 1:
            return e, heads, each.sum(0), ov, b
        a_sign = a if a_raw is None else a_raw
        return e, heads, torch.cat([(each * (a_sign > 0)).sum(0).view(M, self.f), (each * (a_sign < 0)).sum(0).view(M, self.f)], 1).flatten(), ov, b

    def firing(self, cap: dict, m: layers.Attention | layers.DeltaPattern, M: int, r: int, t: int, inv: torch.Tensor) -> None:
        self.count[r] += 1
        reads = self.delta_reads if isinstance(m, layers.DeltaPattern) else self.reads
        for c, (R, pos, own) in reads(m, M, r % self.H, t, inv).items():
            e, heads, neurons, ov, b = self.split(cap, M, R, pos)
            d = self.dense[c]
            self.weight[c][r] += 1
            d["emb"][r] += e.cpu()
            d["mlp"][r] += neurons.sum().cpu()
            d["const"][r] += (b + own).cpu()
            slot = self._head_slot[r // self.per_layer]
            d["heads"][slot * self.per_layer + (r % self.per_layer), :M * self.H] += heads.cpu()
            self.err[c][M] = max(self.err[c][M].item(), (e + b + own + heads.sum() + neurons.sum() - 1).abs().item())
            if M:
                top = neurons.abs().topk(min(RANK, len(neurons))).indices
                self.sparse[c][M].append((torch.tensor([r]), top[None].cpu(), neurons[top][None].cpu()))
            if ov is not None:
                self.ov[c][M].append((torch.tensor([r]), ov[0].int().cpu(), ov[1].cpu()))
        if M:
            if self.flow.sparse:
                top_lifts, top_ids = [], []
                for l in range(M):
                    picked = cap["a", l]
                    exp_u, act_u, sh_u = picked.active()
                    E, I = picked.r.E, picked.r.I
                    col_l = (exp_u[t, :, None] * I + torch.arange(I, device=self.dev)).flatten()
                    act_l = act_u[t].flatten()
                    if sh_u is not None:
                        col_l = torch.cat([col_l, torch.arange(E * I, self.f, device=self.dev)])
                        act_l = torch.cat([act_l, sh_u[t]])
                    pid_l = l * self.P * self.f + col_l + (self.f * (act_l < 0).long() if self.P == 2 else 0)
                    sz_l = act_l.abs() if self.P == 2 else act_l
                    fires_l = (sz_l >= FIRE * self.act_top[pid_l]) & (self.act_top[pid_l] > 0)
                    if fires_l.any():
                        top_ids.append(pid_l[fires_l])
                        top_lifts.append(1.0 / self.rate[pid_l[fires_l]].clamp_min(self.rate_floor))
                if top_ids:
                    all_ids = torch.cat(top_ids)
                    all_lifts = torch.cat(top_lifts)
                    k_w = min(RANK_WITH, len(all_ids))
                    ids = all_ids[all_lifts.topk(k_w).indices].cpu()
                else:
                    ids = torch.empty(0, dtype=torch.long)
            else:
                a = torch.cat([cap["a", l][t] for l in range(M)])
                pid = (torch.arange(M, device=self.dev)[:, None] * self.P * self.f + torch.arange(self.f, device=self.dev)).flatten()
                pid, size = (pid + self.f * (a < 0), a.abs()) if self.P == 2 else (pid, a)
                fires = (size >= FIRE * self.act_top[pid]) & (self.act_top[pid] > 0)
                top = (fires / self.rate[pid].clamp_min(self.rate_floor)).topk(min(RANK_WITH, len(a))).indices
                ids = pid[top[fires[top]]].cpu()
            self.sparse["with"][M].append((torch.full_like(ids, r), ids))

    def new_batch_state(self) -> dict:
        """Accumulator dict for one batch of head firings, fed to ``collect_firing`` and ``finish_batch``."""
        return {"fw_M": [], "fw_b": [], "fw_t": [], "fw_r": [],
                "it_R": [], "it_pos": [], "it_doc": [], "it_M": [], "it_r": [], "it_c": [], "it_own": [], "it_len": []}

    def collect_firing(self, state: dict, m: layers.Attention | layers.DeltaPattern | kq_neurons.State | qk_neurons.Unrolled,
                       M: int, b: int, r: int, t: int, inv: torch.Tensor, *,
                       bi: int = 0, xn: torch.Tensor | None = None) -> None:
        """Collect one head firing's per-channel read rows into ``state`` for batched layer-major splitting."""
        if isinstance(m, (layers.DeltaPattern, qk_neurons.Unrolled)):
            rd = self.delta_reads(m, M, r % self.H, t, inv, bi=bi)
        else:
            rd = self.reads(m, M, r % self.H, t, inv, bi=bi, xn=xn)
        state["fw_M"].append(M)
        state["fw_b"].append(b)
        state["fw_t"].append(t)
        state["fw_r"].append(r)
        for c, name in enumerate(self.channels):
            if name not in rd:
                continue
            R_i, pos_i, own_i = rd[name]
            state["it_R"].append(R_i)
            state["it_pos"].append(pos_i)
            state["it_doc"].append(torch.full((len(pos_i),), b, dtype=torch.long, device=self.dev))
            state["it_M"].append(M)
            state["it_r"].append(r)
            state["it_c"].append(c)
            state["it_own"].append(own_i)
            state["it_len"].append(len(pos_i))

    def prepare_batch(self, state: dict) -> dict | None:
        """Sort and flatten a batch's collected head reads into contiguous tensors for layer-major splitting
        (shared between standalone ``finish_batch`` and fused ``OVSources.split_rows``)."""
        if not state["fw_r"]:
            return None
        dev = self.dev
        fw_M_py, fw_b_py, fw_t_py, fw_r_py = state["fw_M"], state["fw_b"], state["fw_t"], state["fw_r"]
        if any(a > b for a, b in zip(fw_M_py, fw_M_py[1:])):
            ord_fw = sorted(range(len(fw_M_py)), key=fw_M_py.__getitem__)
            fw_M_py = [fw_M_py[i] for i in ord_fw]
            fw_b_py = [fw_b_py[i] for i in ord_fw]
            fw_t_py = [fw_t_py[i] for i in ord_fw]
            fw_r_py = [fw_r_py[i] for i in ord_fw]
        it_R, it_pos, it_doc = state["it_R"], state["it_pos"], state["it_doc"]
        it_M_py, it_r_py, it_c_py, it_own, it_len = state["it_M"], state["it_r"], state["it_c"], state["it_own"], state["it_len"]
        if any(a > b for a, b in zip(it_M_py, it_M_py[1:])):
            ord_it = sorted(range(len(it_M_py)), key=it_M_py.__getitem__)
            it_R = [it_R[i] for i in ord_it]
            it_pos = [it_pos[i] for i in ord_it]
            it_doc = [it_doc[i] for i in ord_it]
            it_M_py = [it_M_py[i] for i in ord_it]
            it_r_py = [it_r_py[i] for i in ord_it]
            it_c_py = [it_c_py[i] for i in ord_it]
            it_own = [it_own[i] for i in ord_it]
            it_len = [it_len[i] for i in ord_it]

        N_fw, N_it = len(fw_r_py), len(it_r_py)
        fw_M_cpu = torch.tensor(fw_M_py, dtype=torch.long)
        fw_r_cpu = torch.tensor(fw_r_py, dtype=torch.long)
        fw_M = fw_M_cpu.to(dev)
        fw_b = torch.tensor(fw_b_py, dtype=torch.long, device=dev)
        fw_t = torch.tensor(fw_t_py, dtype=torch.long, device=dev)
        it_M_cpu = torch.tensor(it_M_py, dtype=torch.long)
        it_r_cpu = torch.tensor(it_r_py, dtype=torch.long)
        it_c_cpu = torch.tensor(it_c_py, dtype=torch.long)
        it_M = it_M_cpu.to(dev)
        it_own_t = torch.stack(it_own).float() if N_it else torch.empty(0, device=dev)
        it_starts_py, it_ends_py = [], []
        cur = 0
        for ln in it_len:
            it_starts_py.append(cur)
            cur += ln
            it_ends_py.append(cur)
        R_flat = torch.cat(it_R, 0) if N_it else torch.empty(0, self.flow.all_heads.shape[0], device=dev)
        pos_flat = torch.cat(it_pos, 0) if N_it else torch.empty(0, dtype=torch.long, device=dev)
        doc_flat = torch.cat(it_doc, 0) if N_it else torch.empty(0, dtype=torch.long, device=dev)
        item_flat = (torch.repeat_interleave(torch.arange(N_it, device=dev), torch.tensor(it_len, dtype=torch.long, device=dev))
                     if N_it else torch.empty(0, dtype=torch.long, device=dev))
        M_flat = it_M[item_flat] if N_it else torch.empty(0, dtype=torch.long, device=dev)
        max_M = max(it_M_py[-1] if it_M_py else 0, fw_M_py[-1] if fw_M_py else 0)
        return {
            "N_fw": N_fw, "N_it": N_it, "max_M": max_M,
            "fw_M_py": fw_M_py, "fw_M_cpu": fw_M_cpu, "fw_r_cpu": fw_r_cpu,
            "fw_M": fw_M, "fw_b": fw_b, "fw_t": fw_t,
            "it_M_py": it_M_py, "it_M_cpu": it_M_cpu, "it_r_cpu": it_r_cpu, "it_c_cpu": it_c_cpu,
            "it_M": it_M, "it_own_t": it_own_t, "it_starts_py": it_starts_py, "it_ends_py": it_ends_py,
            "R_flat": R_flat, "pos_flat": pos_flat, "doc_flat": doc_flat, "item_flat": item_flat, "M_flat": M_flat,
        }

    def scatter_batch(self, prep: dict, res: dict, wid: torch.Tensor, wl: torch.Tensor) -> None:
        """Single batched GPU -> CPU transfer and scatter of a batch's finished head split results."""
        W = self.ov_width
        it_own_t = prep["it_own_t"]
        it_c_cpu, it_r_cpu, it_M_cpu = prep["it_c_cpu"], prep["it_r_cpu"], prep["it_M_cpu"]
        fw_M_cpu, fw_r_cpu, N_fw = prep["fw_M_cpu"], prep["fw_r_cpu"], prep["N_fw"]
        emb_out, const_out, heads_out, mlp_out = res["emb"], res["const"], res["heads"], res["mlp"]
        nid, nval = res["ntop"]
        aid, aval = res["atop"]
        total = emb_out + const_out + it_own_t + heads_out.sum(1) + mlp_out
        err_c = (total - 1.0).abs().cpu()
        emb_c, mlp_c, const_c = emb_out.cpu(), mlp_out.cpu(), (const_out + it_own_t).cpu()
        heads_c = heads_out.cpu()
        ni_c, nv_c = nid.cpu().int(), nval.cpu()
        ai_c, av_c = (aid.cpu().int(), aval.cpu()) if W else (None, None)
        for c, name in enumerate(self.channels):
            sel = it_c_cpu == c
            if not sel.any():
                continue
            dd, rs = self.dense[name], it_r_cpu[sel]
            self.weight[name].index_add_(0, rs, torch.ones(len(rs)))
            dd["emb"].index_add_(0, rs, emb_c[sel])
            dd["mlp"].index_add_(0, rs, mlp_c[sel])
            dd["const"].index_add_(0, rs, const_c[sel])
            self.add_heads(name, rs, heads_c[sel])
            self.err[name].scatter_reduce_(0, it_M_cpu[sel], err_c[sel], "amax")
            for m in it_M_cpu[sel].unique().tolist():
                if m == 0:
                    continue
                at_m = sel & (it_M_cpu == m)
                self.sparse[name][m].append((it_r_cpu[at_m], ni_c[at_m], nv_c[at_m]))
                if W:
                    self.ov[name][m].append((it_r_cpu[at_m], ai_c[at_m], av_c[at_m]))
        self.count.index_add_(0, fw_r_cpu, torch.ones(N_fw))
        append_with_compact(self.sparse["with"], fw_M_cpu, fw_r_cpu, wid, wl)

    @torch.inference_mode()
    def finish_batch(self, cap: dict, state: dict, T: int) -> None:
        """Split a whole batch's collected head reads layer-major (hoisting each upstream layer's write matrix ONCE per
        batch for cast/offloaded/sparse stacks) and transfer all finished small results to CPU in one batched step."""
        prep = self.prepare_batch(state)
        if prep is None:
            return
        flow, dev, f, P, H, W = self.flow, self.dev, self.f, self.P, self.H, self.ov_width
        is_bar = flow.bar
        N_fw, N_it = prep["N_fw"], prep["N_it"]
        fw_M_py, fw_b, fw_t = prep["fw_M_py"], prep["fw_b"], prep["fw_t"]
        it_M_py, it_M = prep["it_M_py"], prep["it_M"]
        it_starts_py, it_ends_py = prep["it_starts_py"], prep["it_ends_py"]
        R_flat, pos_flat, doc_flat = prep["R_flat"], prep["pos_flat"], prep["doc_flat"]
        item_flat, M_flat = prep["item_flat"], prep["M_flat"]
        B, _, d = cap["emb"].shape

        sc = torch.cat([torch.ones(1, device=dev), flow.scalars.cumprod(0)])
        rw_a_all = None
        if is_bar:
            max_src = max((cap["rw_a", mv].shape[-1] for mv in range(1, self.L) if ("rw_a", mv) in cap), default=1)
            rw_a_all = torch.ones(self.L, B, T, max_src, device=dev)
            for mv in range(1, self.L):
                if ("rw_a", mv) in cap:
                    rw_m = cap["rw_a", mv]
                    rw_a_all[mv, :, :, :rw_m.shape[-1]] = rw_m

        emb_out = torch.zeros(N_it, device=dev)
        emb_terms = (R_flat * cap["emb"][doc_flat, pos_flat]).sum(-1)
        emb_terms = emb_terms * (rw_a_all[M_flat, doc_flat, pos_flat, 0] if is_bar else sc[M_flat])
        emb_out.index_add_(0, item_flat, emb_terms)

        R_sum = torch.zeros(N_it, d, device=dev).index_add_(0, item_flat, R_flat)
        const_out = (R_sum * flow.bias_in[it_M]).sum(-1)
        del R_sum, emb_terms

        mlp_out = torch.zeros(N_it, device=dev)
        heads_out = torch.zeros(N_it, self.L * H, device=dev)
        nid = torch.full((N_it, RANK), -1, dtype=torch.long, device=dev)
        nval = torch.zeros(N_it, RANK, device=dev)
        aid = torch.full((N_it, RANK), -1, dtype=torch.long, device=dev) if W else None
        aval = torch.zeros(N_it, RANK, device=dev) if W else None
        wid = torch.full((N_fw, RANK_WITH), -1, dtype=torch.long, device=dev)
        wl = torch.zeros(N_fw, RANK_WITH, device=dev)

        max_M = prep["max_M"]
        starts = [0, *flow.head_end[:-1]]
        f_arange = torch.arange(f, device=dev)
        for l in range(max_M):
            it0 = bisect.bisect_right(it_M_py, l)
            w0_idx = bisect.bisect_right(fw_M_py, l)
            slot_l = flow.bar_slot(l) if is_bar else -1

            # Upstream heads, OV neurons, and post-norm OV mean bias at layer l
            if it0 < N_it:
                a0, a1 = starts[l], flow.head_end[l]
                C_l = a1 - a0
                w_h = flow.all_heads[:, a0:a1]
                z_l = cap["z", l] * (cap["attn", l][..., None] if ("attn", l) in cap else 1)
                has_ov_l = bool(W and ov_neurons.has_ov(MODEL, l))
                has_mu_l = l in flow.ov_mu_post1
                h_it_step = max(1, (16 * 2**20) // max(1, C_l))
                h_row_step = max(1, PIECE // max(1, C_l))
                ids_ov = (l * 2 * W + torch.arange(C_l, device=dev)) if has_ov_l else None
                for ia in range(it0, N_it, h_it_step):
                    ib = min(ia + h_it_step, N_it)
                    ra, rb = it_starts_py[ia], it_ends_py[ib - 1]
                    n_it = ib - ia
                    if has_ov_l:
                        ov_p = torch.zeros(n_it, C_l, device=dev)
                        ov_n = torch.zeros(n_it, C_l, device=dev)
                    else:
                        h_buf = torch.zeros(n_it, C_l, device=dev)
                    for s in range(ra, rb, h_row_step):
                        e = min(s + h_row_step, rb)
                        loc_it = item_flat[s:e] - ia
                        ds_s, ps_s = doc_flat[s:e], pos_flat[s:e]
                        sc_a = (rw_a_all[M_flat[s:e], ds_s, ps_s, slot_l] * flow.attn_gains[l]) if is_bar else (sc[M_flat[s:e]] / sc[l])
                        z_raw = z_l[ds_s, ps_s]
                        z_s = z_raw * sc_a[:, None]
                        each_h = (R_flat[s:e] @ w_h) * z_s
                        if has_ov_l:
                            ov_p.index_add_(0, loc_it, each_h.where(z_raw > 0, 0.0))
                            ov_n.index_add_(0, loc_it, each_h.where(z_raw < 0, 0.0))
                        else:
                            h_buf.index_add_(0, loc_it, each_h)
                        if has_mu_l:
                            const_out.index_add_(0, item_flat[s:e], (R_flat[s:e] @ flow.ov_mu_post1[l]) * cap["attn", l][ds_s, ps_s] * sc_a)
                    if has_ov_l:
                        h_buf = ov_p + ov_n
                        aid[ia:ib], aval[ia:ib] = keep_top(aid[ia:ib], aval[ia:ib], torch.cat([ids_ov, ids_ov + W]), torch.cat([ov_p, ov_n], 1), RANK)
                    heads_out[ia:ib].index_add_(1, flow.head_of[a0:a1], h_buf)
                del z_l, w_h

            # Fires-with and upstream MLP neurons at layer l
            tp, irp = self.thresh_pos[l * f:(l + 1) * f], self.inv_rate_pos[l * f:(l + 1) * f]
            tn = self.thresh_neg[l * f:(l + 1) * f] if P == 2 else None
            irn = self.inv_rate_neg[l * f:(l + 1) * f] if P == 2 else None
            if flow.sparse:
                picked = cap["a", l]
                exp_u, act_u, sh_u = picked.active()
                E, I, k_ex = picked.r.E, picked.r.I, exp_u.shape[1]
                i_range = torch.arange(I, device=dev)
                if w0_idx < N_fw:
                    fw_step = max(1, (16 * 2**20) // max(1, k_ex * I + (0 if sh_u is None else sh_u.shape[1])))
                    for s in range(w0_idx, N_fw, fw_step):
                        e = min(s + fw_step, N_fw)
                        flat_w = fw_b[s:e] * T + fw_t[s:e]
                        Nw = e - s
                        exp_w = exp_u[flat_w]
                        col_w = (exp_w[:, :, None] * I + i_range).view(Nw, k_ex * I)
                        act_w = act_u[flat_w].view(Nw, k_ex * I)
                        if sh_u is not None:
                            col_w = torch.cat([col_w, torch.arange(E * I, f, device=dev).expand(Nw, -1)], 1)
                            act_w = torch.cat([act_w, sh_u[flat_w]], 1)
                        if P == 2:
                            neg_w = act_w < 0
                            th_w = torch.where(neg_w, tn[col_w], tp[col_w])
                            fires_w = (act_w.abs() >= th_w) & (th_w > 0)
                            ir_w = torch.where(neg_w, irn[col_w], irp[col_w])
                            pid_w = l * P * f + col_w + f * neg_w.long()
                        else:
                            th_w = tp[col_w]
                            fires_w = (act_w >= th_w) & (th_w > 0)
                            ir_w = irp[col_w]
                            pid_w = l * P * f + col_w
                        wid[s:e], wl[s:e] = keep_top(wid[s:e], wl[s:e], pid_w, torch.where(fires_w, ir_w, 0.0), RANK_WITH)
                if it0 < N_it:
                    w_down = experts.prepare_down(flow.layers[l], R_flat.device)
                    ms_l = cap.get(("mlp", l))
                    it_step = max(1, (16 * 2**20) // max(1, P * f))
                    sp_chunk = max(1, (16 * 2**20) // max(1, k_ex * I))
                    ids_l = l * P * f + torch.arange(P * f, device=dev)
                    for ia in range(it0, N_it, it_step):
                        ib = min(ia + it_step, N_it)
                        ra, rb = it_starts_py[ia], it_ends_py[ib - 1]
                        n_it = ib - ia
                        buf = torch.zeros(n_it, P * f, device=dev)
                        for s in range(ra, rb, sp_chunk):
                            e = min(s + sp_chunk, rb)
                            N = e - s
                            loc_it = item_flat[s:e] - ia
                            ds_s, ps_s = doc_flat[s:e], pos_flat[s:e]
                            flat_p = ds_s * T + ps_s
                            exp = exp_u[flat_p]
                            sc_m = (rw_a_all[M_flat[s:e], ds_s, ps_s, slot_l] * flow.mlp_gains[l]) if is_bar else (sc[M_flat[s:e]] / sc[l])
                            if ms_l is not None:
                                sc_m = sc_m * ms_l[ds_s, ps_s]
                            R_l = R_flat[s:e] * sc_m[:, None]
                            dots, sh_dots = experts.active_write_reads(flow.layers[l], R_l, exp, w_down=w_down)
                            act_p = act_u[flat_p]
                            col = (exp[:, :, None] * I + i_range).view(N, k_ex * I)
                            val = (dots * act_p).view(N, k_ex * I)
                            act_f = act_p.view(N, k_ex * I)
                            idx = col + (f * (act_f < 0).long() if P == 2 else 0)
                            buf.view(-1).index_add_(0, (loc_it[:, None] * (P * f) + idx).reshape(-1), val.reshape(-1))
                            if sh_u is not None:
                                sh_a = sh_u[flat_p]
                                sh_c = sh_dots * sh_a
                                if P == 1:
                                    buf[:, E * I:].index_add_(0, loc_it, sh_c)
                                else:
                                    buf[:, E * I:f].index_add_(0, loc_it, sh_c.where(sh_a > 0, 0.0))
                                    buf[:, f + E * I:].index_add_(0, loc_it, sh_c.where(sh_a < 0, 0.0))
                        mlp_out[ia:ib] += buf.sum(1)
                        nid[ia:ib], nval[ia:ib] = keep_top(nid[ia:ib], nval[ia:ib], ids_l, buf, RANK)
                        del buf
                    del w_down
            else:
                a_l = cap["a", l]
                if w0_idx < N_fw:
                    step_fw = max(1, PIECE // max(1, f))
                    for s in range(w0_idx, N_fw, step_fw):
                        e = min(s + step_fw, N_fw)
                        at_t = a_l[fw_b[s:e], fw_t[s:e]]
                        if P == 2:
                            neg = at_t < 0
                            th = torch.where(neg, tn, tp)
                            fires = (at_t.abs() >= th) & (th > 0)
                            lift = torch.where(fires, torch.where(neg, irn, irp), 0.0)
                            pid = l * P * f + f_arange + f * neg.long()
                        else:
                            fires = (at_t >= tp) & (tp > 0)
                            lift = torch.where(fires, irp, 0.0)
                            pid = l * P * f + f_arange
                        wid[s:e], wl[s:e] = keep_top(wid[s:e], wl[s:e], pid, lift, RANK_WITH)
                if it0 < N_it:
                    w_l = flow.layer_write(l, R_flat.device)
                    ms_l = cap.get(("mlp", l))
                    it_step = max(1, (16 * 2**20) // max(1, P * f))
                    row_step = max(1, PIECE // max(1, f))
                    ids_l = l * P * f + torch.arange(P * f, device=dev)
                    for ia in range(it0, N_it, it_step):
                        ib = min(ia + it_step, N_it)
                        ra, rb = it_starts_py[ia], it_ends_py[ib - 1]
                        n_it = ib - ia
                        buf = torch.zeros(n_it, P * f, device=dev)
                        for s in range(ra, rb, row_step):
                            e = min(s + row_step, rb)
                            loc_it = item_flat[s:e] - ia
                            ds_s, ps_s = doc_flat[s:e], pos_flat[s:e]
                            sc_m = (rw_a_all[M_flat[s:e], ds_s, ps_s, slot_l] * flow.mlp_gains[l]) if is_bar else (sc[M_flat[s:e]] / sc[l])
                            if ms_l is not None:
                                sc_m = sc_m * ms_l[ds_s, ps_s]
                            a_raw = a_l[ds_s, ps_s]
                            a_s = a_raw * sc_m[:, None]
                            each_m = flow.layer_reads(R_flat[s:e], l, write=w_l) * a_s
                            if P == 1:
                                buf.index_add_(0, loc_it, each_m)
                            else:
                                buf[:, :f].index_add_(0, loc_it, each_m.where(a_raw > 0, 0.0))
                                buf[:, f:].index_add_(0, loc_it, each_m.where(a_raw < 0, 0.0))
                        mlp_out[ia:ib] += buf.sum(1)
                        nid[ia:ib], nval[ia:ib] = keep_top(nid[ia:ib], nval[ia:ib], ids_l, buf, RANK)
                        del buf
                    del w_l
                del a_l

        res = {"emb": emb_out, "const": const_out, "heads": heads_out, "mlp": mlp_out,
               "ntop": (nid, nval), "atop": (aid, aval)}
        self.scatter_batch(prep, res, wid, wl)

    @torch.inference_mode()
    def run(self, docs: list[torch.Tensor], batch_docs: int = 8) -> None:
        flow, dev = self.flow, self.dev
        keep = self.doc < len(docs)
        doc, pos, row = self.doc[keep], self.pos[keep].tolist(), self.row[keep].tolist()
        uniq, counts = doc.unique_consecutive(return_counts=True)
        uniq_l, counts_l = uniq.tolist(), counts.tolist()
        max_t = max((len(docs[d]) for d in uniq_l), default=256)
        cap = make_cap(flow, dev, batch_docs, max_t, self.L, self.L)
        hooks = self.input_hooks(cap, lambda h: h)
        starts = [0]
        for k in counts_l:
            starts.append(starts[-1] + k)
        for i in range(0, len(uniq_l), batch_docs):
            ds = uniq_l[i:i + batch_docs]
            lens = [len(docs[d]) for d in ds]
            ids, mask = corpus.batch([docs[d] for d in ds])
            T = ids.shape[1]
            cap.clear()
            try:
                self.stack(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
            finally:
                restore_fp32(self.stack)
            # Group firings by layer across the batch so each layer upcasts once per batch instead of once per doc.
            by_layer: dict[int, list[tuple[int, int, int]]] = {}
            for b, idx in enumerate(range(i, i + len(ds))):
                a0, a1 = starts[idx], starts[idx + 1]
                for t, r in zip(pos[a0:a1], row[a0:a1]):
                    by_layer.setdefault(r // self.H, []).append((b, t, r))
            state = self.new_batch_state()
            for M in sorted(by_layer):
                by_doc: dict[int, list[tuple[int, int]]] = {}
                for b, t, r in by_layer[M]:
                    by_doc.setdefault(b, []).append((t, r))
                lay = flow.layers[M]
                is_dn = anatomy.parts(lay).deltanet
                with fp32_layer(self.stack, M, mixer_parts(lay)):
                    if is_dn:
                        bs_m = sorted(by_doc)
                        bs_t = torch.tensor(bs_m, device=dev)
                        xn_b = _normed(_input_norm(lay), cap["y", M][bs_t])[0]
                        mix = layers.delta_pattern(anatomy.module(lay, anatomy.parts(lay).mixer), xn_b)
                        for bi, b in enumerate(bs_m):
                            Lb = lens[b]
                            inv = self.input_scale(cap["y", M][b, :Lb], M)
                            for t, r in by_doc[b]:
                                self.collect_firing(state, mix, M, b, r, t, inv, bi=bi)
                    else:
                        for b, b_items in by_doc.items():
                            Lb = lens[b]
                            y = cap["y", M][b, :Lb]
                            inv = self.input_scale(y, M)
                            xn = _normed(_input_norm(lay), y)[0]
                            mix = attention_map(self.stack, M, xn)
                            for t, r in b_items:
                                self.collect_firing(state, mix, M, b, r, t, inv, xn=xn)
                cap.pop(("y", M), None)
            self.finish_batch(cap, state, T)
        for x in hooks:
            x.remove()

    def table(self) -> tuple[dict, dict[int, pa.Table]]:
        """Non-key scalar source columns (filtered to existing heads, matching ``heads/firings.parquet`` row order)
        and per-destination-layer canonical ``graph`` tables."""
        geo = geometry.layout(MODEL)
        delta = torch.tensor([g.deltanet for g in geo]).repeat_interleave(self.H)  # [L·H]: q, k not split
        grid_cols = self.columns(list(range(self.L)), lambda c: delta if c != "v" else None)
        ftab = pa.table(grid_cols).filter(pa.array(geometry.head_grid(MODEL).flatten().numpy()))
        cols = {name: ftab.column(name).combine_chunks() for name in ftab.column_names}
        by_layer: dict[int, pa.Table] = {}
        for l, g in enumerate(geo):
            Hl = g.q_heads
            row_idx = torch.arange(Hl, dtype=torch.long)
            dst_u = np.arange(Hl, dtype=np.int32)
            dst_p = np.zeros(Hl, dtype=np.int8)
            unsplit = (lambda c, dn=g.deltanet: torch.ones(self.L * self.per_layer, dtype=torch.bool) if (dn and c != "v") else None)
            by_layer[l] = self.graph_for_layer(l, "head", dst_u, dst_p, row_idx, unsplit=unsplit)
        return cols, by_layer

    def columns(self, layers: list[int], unsplit: Callable = lambda c: None) -> dict:
        """Slimmed scalar source columns of the rows of ``layers`` (consecutive): ``n_contexts`` and per-channel
        aggregate shares (``<c>_{emb,mlp,const,head}_share``). Unit-to-unit lists live in ``graph/``."""
        lo, hi = layers[0] * self.per_layer, (layers[-1] + 1) * self.per_layer
        cnt = self.count[lo:hi]
        cols = {"n_contexts": pa.array(cnt.to(torch.int16).numpy(), pa.int16())}
        for c in self.channels:
            d = self.dense[c]
            nc = self.weight[c][lo:hi].clamp_min(1e-12)
            none = torch.zeros(hi - lo, dtype=torch.bool) if unsplit(c) is None else unsplit(c)[lo:hi]
            share = lambda x, none=none, nc=nc: pa.array(torch.where(none, float("nan"), x / nc).numpy(), pa.float32())
            cols[f"{c}_emb_share"], cols[f"{c}_mlp_share"] = share(d["emb"][lo:hi]), share(d["mlp"][lo:hi])
            cols[f"{c}_const_share"] = share(d["const"][lo:hi])
            cols[f"{c}_head_share"] = share(torch.cat([self.heads_slice(c, l).sum(1) for l in layers]))
        return cols

    def graph_for_layer(
        self,
        layer: int,
        dst_site: str,
        dst_units: np.ndarray,
        dst_poles: np.ndarray,
        row_idx: torch.Tensor,
        *,
        unsplit: Callable = lambda c: None,
        channel_map: dict[str, str] | None = None,
        with_channel: str = "self",
    ) -> pa.Table:
        """Canonical ``GRAPH_SCHEMA`` table of ``context_driven`` (head, mlp, ov) and ``context_with`` (mlp) edges
        targeting ``row_idx`` (indices within ``layer``'s grid slice) of ``(dst_site, layer)``."""
        L, f, H, W, P = self.L, self.f, self.H, self.ov_width, self.P
        lo, hi = layer * self.per_layer, (layer + 1) * self.per_layer
        cnt = self.count[lo:hi]
        n, silent = cnt.clamp_min(1), cnt == 0
        parts = []
        for c in self.channels:
            ch = c if channel_map is None else channel_map.get(c, c)
            nc = self.weight[c][lo:hi].clamp_min(1e-12)
            none = torch.zeros(hi - lo, dtype=torch.bool) if unsplit(c) is None else unsplit(c)[lo:hi]
            sil_sub = (silent | none)[row_idx]
            mean_h = (self.heads_slice(c, layer) / nc[:, None])[row_idx]
            parts.append(graph.head_top_to_table(dst_site, layer, dst_units, dst_poles, mean_h, H, sil_sub, channel=ch))
            ids, vals = mean_top(self.sparse[c].get(layer, []), nc, L * P * f, lo)
            ids_s, vals_s = ids[row_idx], vals[row_idx]
            if sil_sub.any():
                ids_s = ids_s.masked_fill(sil_sub[:, None], -1)
                vals_s = vals_s.masked_fill(sil_sub[:, None], float("nan"))
            parts.append(graph.from_pole_in("mlp", dst_site, layer, dst_units, dst_poles, ids_s, vals_s,
                                            f, P, channel=ch, mechanism="context_driven"))
            if W:
                ids, vals = mean_top(self.ov[c].get(layer, []), nc, L * 2 * W, lo)
                ids_s, vals_s = ids[row_idx], vals[row_idx]
                if sil_sub.any():
                    ids_s = ids_s.masked_fill(sil_sub[:, None], -1)
                    vals_s = vals_s.masked_fill(sil_sub[:, None], float("nan"))
                parts.append(graph.from_pole_in("ov", dst_site, layer, dst_units, dst_poles, ids_s, vals_s,
                                                W, 2, channel=ch, mechanism="context_driven"))
        wit = self.sparse["with"].get(layer, [])
        if wit:
            r, i_w = expand_with(wit, lo)
            if len(i_w):
                ids, lift, co = fires_with(r, i_w, n, self.rate.cpu(), self.rate_floor, L * P * f, hi - lo)
                parts.append(graph.from_pole_in("mlp", dst_site, layer, dst_units, dst_poles,
                                                ids[row_idx], lift[row_idx], f, P,
                                                channel=with_channel, mechanism="context_with", aux=co[row_idx]))
        nonempty = [t for t in parts if t.num_rows > 0]
        return pa.concat_tables(nonempty) if nonempty else graph.empty_table()

    def summary(self) -> dict:
        """Per layer and channel: the firings, the largest error and each kind of source's mean share."""
        out = {}
        for M in range(self.L):
            rows = range(M * self.per_layer, (M + 1) * self.per_layer)
            out[M] = {"firings": int(self.count[rows].sum())}
            for c in self.channels:
                d, n = self.dense[c], self.weight[c][rows].sum().clamp_min(1e-12)
                h_sum = self.heads_slice(c, M).sum() if M in self._head_slot else 0.0
                out[M][c] = {"err": self.err[c][M].item(), "emb": float(d["emb"][rows].sum() / n), "mlp": float(d["mlp"][rows].sum() / n),
                             "heads": float(h_sum / n), "const": float(d["const"][rows].sum() / n)}
        return out
