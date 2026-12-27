"""Attention and DeltaNet head source decomposition (``HeadSources``)."""
from collections import defaultdict
from collections.abc import Callable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from relp import layers
from relp.adapters import probe_norm_offset
from relp.layers.deltanet import _conv_t
from relp.layers.norms import _rope
from relp.rules import attention, delta_parts, norm_eps, norm_weight

from neuron_lens.data import corpus, graph
from neuron_lens.models import anatomy, arch, experts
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
    RANK,
    RANK_WITH,
    Stream,
    _input_norm,
    _normed,
    _per_head,
    acts_column,
    attention_map,
    fires_with,
    mean_top,
    mixer_parts,
)


class _DocPicked:
    """Zero-copy per-document view into a batch's ``experts.Picked`` (for batched ``HeadSources.run``)."""

    def __init__(self, picked: experts.Picked, off: int, length: int):
        self.picked, self.off, self.length, self.r = picked, off, length, picked.r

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
        self.P = arch.n_poles(MODEL)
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

    def accumulators(self, per_layer: int) -> None:
        """Sums over the firings of ``per_layer`` rows a layer (a head's, an OV neuron pole's)."""
        n, self.per_layer = self.L * per_layer, per_layer
        self.count = torch.zeros(n)
        self.dense = {c: {"emb": torch.zeros(n), "mlp": torch.zeros(n), "const": torch.zeros(n),
                          "heads": torch.zeros(n, self.L * self.H)} for c in self.channels}
        # what each channel's parts sum to over a row's firings, the shares' denominator: a firing each, or (an OV
        # neuron's gate) its pre-activation's size, so a firing whose gate sits near σ(0) weighs what its gate does
        self.weight = {c: torch.zeros(n) for c in self.channels}
        # per layer, per batch: (rows, ids, values) of the neurons and OV neurons driving them; fires-with (rows, ids)
        self.sparse = {**{c: defaultdict(list) for c in self.channels}, "with": defaultdict(list)}
        self.ov = {c: defaultdict(list) for c in self.channels}
        self.err = {c: torch.zeros(self.L) for c in self.channels}  # per layer, the largest departure from the weight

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

    def reads(self, m: layers.Attention, M: int, h: int, t: int, inv: torch.Tensor) -> dict:
        """Per channel, ``(R [n, d], pos [n], const)``: the reads of the residual entering layer ``M``, each at its position,
        and the read's own constant (its projection's and the norm's biases), whose sum over the sources is 1. ``m``: the
        layer's ``attention_map``, ``inv`` ``[T, 1]`` the input norm's scale."""
        lay = self.flow.layers[M]
        at, ln = attention(lay), _input_norm(lay)
        gamma = 1.0 if ln is None else norm_weight(ln).float()
        hd = at.head_dim if hasattr(at, "head_dim") else at.head_size
        g = getattr(at, "num_key_value_groups", 1)
        kv, dev = h // g, self.dev
        query = h % g * inv.shape[0] + t
        q, p, k, v = m.qr[kv, query].float(), m.p[kv, query, :t + 1].float(), m.kr[kv, :t + 1].float(), m.vn[kv, :t + 1].float()

        def back(w, y):  # a read y of a projection's output, as a read of its input (centred, where the norm centres)
            r = (y @ w.float()) * gamma
            return r - r.mean(-1, keepdim=True) if self.flow.centred else r
        start = self.flow.head_end[M - 1] if M else 0
        w = self.flow.all_heads[:, start + h * hd:start + (h + 1) * hd]
        if M in self.flow.ov_bases:
            w = w @ self.flow.ov_bases[M]["W"][h]
        if m.sg is not None:  # gated attention: the gate at the query, held
            w = w * m.sg[t, h * hd:(h + 1) * hd]
        o = w @ (p @ v)
        c = w.T @ o / o.pow(2).sum()
        if m.wqkv is not None:  # GPT-NeoX's fused projection: per head the query, key, value rows
            W, B = m.wqkv.view(-1, 3, hd, m.wqkv.shape[-1]), at.query_key_value.bias
            Wq, Wk, Wv = W[h, 0], W[kv, 1], W[kv, 2]
            bq, bk, bv = (None, None, None) if B is None else B.float().view(-1, 3, hd)[[h, kv, kv], [0, 1, 2]]
        else:
            rows = lambda W, i: W[i * hd:(i + 1) * hd]
            Wq = m.wq[2 * h * hd:(2 * h + 1) * hd] if m.gate_in_q else rows(m.wq, h)  # gated: the query rows, then the gate's
            Wk, Wv = rows(m.wk, kv), rows(m.wk if m.wv is None else m.wv, kv)
            bias = lambda mod, i: None if mod is None or mod.bias is None else rows(mod.bias.float(), i)
            bq, bk, bv = bias(at.q_proj, h), bias(at.k_proj, kv), bias(getattr(at, "v_proj", None) or at.k_proj, kv)
        beta = getattr(ln, "bias", None) if ln is not None else None

        def own(W, b):  # the projection's output for a zero residual: W β + b
            out = torch.zeros(hd, device=dev) if b is None else b
            return out if beta is None else out + W.float() @ beta.float()
        scaled = lambda r, *i: 1.0 if r is None else r[*i, 0]
        V = (p * scaled(m.rv, torch.arange(t + 1, device=dev), kv) * inv[:t + 1, 0])[:, None] * back(Wv, c)[None]
        s = p[1:].argmax() + 1  # the most attended key past the sink
        margin = (k[s] - k[1:].mean(0)) * m.scale
        size = (q * margin).sum()
        mq = _rope(margin, m.cos[t, 0], -m.sin[t, 0])  # the margin as a read of the query, before RoPE
        if m.B is not None:
            mq = torch.einsum("de,e->d", m.B[h], mq)
        wq, rq = _per_head(m.wqn, m.rq, h, t, hd)
        if m.q_silu_d is not None:
            wq = wq * m.q_silu_d[t, h]
        Q = back(Wq, mq * wq)[None] * rq * inv[t, 0] / size
        keys = torch.arange(1, t + 1, device=dev)
        weight = torch.full((t,), -1.0 / t, device=dev)
        weight[s - 1] += 1
        qk = _rope(q.expand(t, -1), m.cos[keys, 0], -m.sin[keys, 0])  # the query as a read of each key, before RoPE
        wk, rk = _per_head(m.wkn, m.rk, kv, keys, hd)
        if m.k_silu_d is not None:
            wk = wk * m.k_silu_d[keys, kv]
        if m.key_shift:
            ks = m.key_shift
            K = torch.zeros(t + 1, Wk.shape[1], device=dev)
            w_cur = (weight * rk * inv[keys, 0] * m.scale / size)[:, None]
            w_prev = (weight * rk * inv[keys - 1, 0] * m.scale / size)[:, None]
            wk_prev = wk if isinstance(wk, float) else wk[..., :ks]
            wk_cur = wk if isinstance(wk, float) else wk[..., ks:]
            K[1:] += back(Wk[ks:], qk[:, ks:] * wk_cur) * w_cur
            K[:-1] += back(Wk[:ks], qk[:, :ks] * wk_prev) * w_prev
            k_pos = torch.arange(t + 1, device=dev)
        else:
            K = back(Wk, qk * wk)
            K = K * (weight * rk * inv[keys, 0] * m.scale / size)[:, None]
            k_pos = keys
        consts = ((c * own(Wv, bv)).sum(), (mq * own(Wq, bq)).sum() / size,  # (no biases, no LayerNorm: zero)
                  (weight * (qk @ own(Wk, bk))).sum() * m.scale / size)
        return {"v": (V, torch.arange(t + 1, device=dev), consts[0]), "q": (Q, torch.tensor([t], device=dev), consts[1]),
                "k": (K, k_pos, consts[2])}

    def delta_reads(self, d: layers.DeltaPattern, M: int, h: int, t: int, inv: torch.Tensor) -> dict:
        """A DeltaNet head's value channel (module docstring), as ``reads``'s: the reads of the residual entering layer
        ``M`` at every position up to ``t``. ``d``: the document's ``delta_pattern``, ``inv`` ``[T, 1]`` the input norm's
        scale."""
        lay = self.flow.layers[M]
        la, ln, g = anatomy.module(lay, anatomy.parts(lay).mixer), _input_norm(lay), arch.layout(MODEL)[M]
        gamma = 1.0 if ln is None else norm_weight(ln).float()
        dv, kd2 = g.head_dim, 2 * la.key_dim
        start = self.flow.head_end[M - 1] if M else 0
        w = self.flow.all_heads[:, start + h * dv:start + (h + 1) * dv] * d.gate[0, t, h]  # the gate at the query, held
        cols = slice(kd2 + h * dv, kd2 + (h + 1) * dv)  # the head's value channels of the convolution
        sv = torch.sigmoid(d.c[0, :t + 1, cols])  # SiLU's ratio, held
        v = sv * d.c[0, :t + 1, cols]
        o = w @ (d.A[0, h, t, :t + 1] @ v)
        c = w.T @ o / o.pow(2).sum()
        coef = _conv_t((d.A[0, h, t, :t + 1, None] * sv)[None], la.conv1d.weight.squeeze(1)[cols].float())[0]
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
        each = (R @ self.flow.all_heads[:, :C]) * z
        heads = torch.zeros(M * self.H, device=self.dev).index_add_(0, self.flow.head_of[:C], each.sum(0))
        ov = self.flow.ov_top((each * (z > 0)).sum(0)[None], (each * (z < 0)).sum(0)[None], C) if self.flow.ov_width else None
        if self.flow.sparse:
            parts = []
            for l in range(M):
                lay = self.flow.layers[l]
                picked = cap["a", l]
                exp_u, act_u, sh_u = picked.active()
                exp_p, act_p = exp_u[pos], act_u[pos]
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
                a = reach("a", "mlp", l)
                each = self.flow.layer_reads(R, l) * a
                parts.append(each.sum(0) if self.P == 1 else torch.cat([(each * (a > 0)).sum(0), (each * (a < 0)).sum(0)]))
            return e, heads, torch.cat(parts), ov, b
        a = torch.cat([reach("a", "mlp", l) for l in range(M)], 1)
        each = (R @ self.flow.all_neurons[:, :M * self.f]) * a
        if self.P == 1:
            return e, heads, each.sum(0), ov, b
        return e, heads, torch.cat([(each * (a > 0)).sum(0).view(M, self.f), (each * (a < 0)).sum(0).view(M, self.f)], 1).flatten(), ov, b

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
            d["heads"][r, :M * self.H] += heads.cpu()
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

    @torch.inference_mode()
    def run(self, docs: list[torch.Tensor], batch_docs: int = 8) -> None:
        cap, flow, dev = {}, self.flow, self.dev
        hooks = self.input_hooks(cap, lambda h: h)
        keep = self.doc < len(docs)
        doc, pos, row = self.doc[keep], self.pos[keep].tolist(), self.row[keep].tolist()
        uniq, counts = doc.unique_consecutive(return_counts=True)
        uniq_l, counts_l = uniq.tolist(), counts.tolist()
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
            doc_caps = {}
            for M, items in by_layer.items():
                by_doc: dict[int, list[tuple[int, int]]] = {}
                for b, t, r in items:
                    by_doc.setdefault(b, []).append((t, r))
                with fp32_layer(self.stack, M, mixer_parts(flow.layers[M])):
                    for b, b_items in by_doc.items():
                        if b not in doc_caps:
                            Lb = lens[b]
                            doc_caps[b] = {k: (_DocPicked(v, b * T, Lb) if isinstance(v, experts.Picked) else v[b, :Lb])
                                           for k, v in cap.items()}
                        cap_b = doc_caps[b]
                        y = cap_b["y", M]
                        inv = self.input_scale(y, M)
                        lay, xn = flow.layers[M], _normed(_input_norm(flow.layers[M]), y)[0]
                        mix = (layers.delta_pattern(anatomy.module(lay, anatomy.parts(lay).mixer), xn[None])
                               if anatomy.parts(lay).deltanet else attention_map(self.stack, M, xn))
                        for t, r in b_items:
                            self.firing(cap_b, mix, M, r, t, inv)
        for x in hooks:
            x.remove()

    def table(self) -> tuple[dict, dict[int, pa.Table]]:
        """Non-key scalar source columns (filtered to existing heads, matching ``heads/firings.parquet`` row order)
        and per-destination-layer canonical ``graph`` tables."""
        geo = arch.layout(MODEL)
        delta = torch.tensor([g.deltanet for g in geo]).repeat_interleave(self.H)  # [L·H]: q, k not split
        grid_cols = self.columns(list(range(self.L)), lambda c: delta if c != "v" else None)
        ftab = pa.table(grid_cols).filter(pa.array(arch.head_grid(MODEL).flatten().numpy()))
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
            d = {k: v[lo:hi] for k, v in self.dense[c].items()}
            nc = self.weight[c][lo:hi].clamp_min(1e-12)
            none = torch.zeros(hi - lo, dtype=torch.bool) if unsplit(c) is None else unsplit(c)[lo:hi]
            share = lambda x, none=none, nc=nc: pa.array(torch.where(none, float("nan"), x / nc).numpy(), pa.float32())
            cols[f"{c}_emb_share"], cols[f"{c}_mlp_share"] = share(d["emb"]), share(d["mlp"])
            cols[f"{c}_const_share"] = share(d["const"])
            cols[f"{c}_head_share"] = share(d["heads"].sum(1))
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
            d = {k: v[lo:hi] for k, v in self.dense[c].items()}
            nc = self.weight[c][lo:hi].clamp_min(1e-12)
            none = torch.zeros(hi - lo, dtype=torch.bool) if unsplit(c) is None else unsplit(c)[lo:hi]
            sil_sub = (silent | none)[row_idx]
            mean_h = (d["heads"] / nc[:, None])[row_idx]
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
            r = torch.cat([x[0].long() for x in wit]) - lo
            ids, lift, co = fires_with(r, torch.cat([x[1] for x in wit]), n, self.rate.cpu(), self.rate_floor,
                                       L * P * f, hi - lo)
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
                out[M][c] = {"err": self.err[c][M].item(), "emb": float(d["emb"][rows].sum() / n), "mlp": float(d["mlp"][rows].sum() / n),
                             "heads": float(d["heads"][rows].sum() / n), "const": float(d["const"][rows].sum() / n)}
        return out
