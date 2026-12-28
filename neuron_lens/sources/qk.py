"""DeltaNet QK neuron and softmax K/Q neuron source decomposition (``QKSources``, ``KQSources``)."""
import time
from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from relp.adapters import probe_norm_offset
from relp.rules import attention, delta_parts, norm_weight

from neuron_lens.data import corpus, graph
from neuron_lens.models import anatomy, geometry
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons
from neuron_lens.data.catalog import (
    MODEL,
    N_CONTEXTS,
    TOP,
    column,
    fixed,
    neuron_table,
)
from neuron_lens.sources.fp32 import fp32_layer, restore_fp32
from neuron_lens.sources.heads import HeadSources, append_with_compact, expand_with
from neuron_lens.sources.ov import OVSources, _prune_top
from neuron_lens.sources.stream import (
    RANK,
    _input_norm,
    _normed,
    fires_with,
    make_cap,
    mean_top,
    mixer_parts,
)


def _proj_by_head(f: torch.Tensor, h: torch.Tensor, Wo_h: torch.Tensor) -> torch.Tensor:
    """Project per-head vectors ``f`` ``[F, C]`` through ``Wo_h`` ``[d, n_h, C]`` at head indices ``h`` ``[F]``
    using chunked ``bmm`` (zero GPU→CPU syncs, bounded transient scratch)."""
    F_, d = len(h), Wo_h.shape[0]
    Wo_T = Wo_h.permute(1, 2, 0).contiguous()  # [n_h, C, d]
    out = torch.empty(F_, d, device=f.device, dtype=f.dtype)
    chunk = max(1, min(64, (40 * 2**20) // max(1, Wo_T.shape[1] * d)))
    for s in range(0, F_, chunk):
        e = min(s + chunk, F_)
        out[s:e] = torch.bmm(f[s:e, None], Wo_T[h[s:e]]).squeeze(1)
    return out


class QKSources(OVSources):
    """The ``qk_neurons/sources`` tables (``17_firings.py --parts qk``): what drives each QK neuron pole's two
    sides at their first ``N_CONTEXTS`` top firings (``neuron_lens.qk_neurons``), each side through its own input
    (channel ``x``): with SiLU's ratio, the head's L2 norm and the side's other factor held (``β̄``; the slot's size at the
    read), its activation is its channel of the convolution, linear in the residual at the window's positions, as a
    DeltaNet OV neuron's value is through its taps. A row of the grid is a pole's side (``qk_neurons.rows``).

    At every top firing of a query side, what it read: the read split exactly over writers ``r ≤ t``
    (``qk_neurons.writer_shares``), the writer with the largest share past the document's first position (``src_*``,
    as an OV neuron's looked-at position), and over its first ``N_CONTEXTS`` the OV neurons its part goes
    to (``feeds_ov_*``: each OV neuron's share of the part's squared norm, in the pole the part pushes it toward).
    At every top firing of either side, its write (``write``, a sum per row on the scale of the residual entering the
    layer), through the output projection, exactly: a read's part, and a key's term in every later read of its slot in the
    document (``qk_neurons.key_writes``); ``wcard``, the same over the first ``N_CONTEXTS``, which a card may show."""
    channels = ("x",)
    what = "QK neuron"

    def __init__(self, stack, dev, positions: int, layers: list[int], flow=None):
        self.setup(stack, dev, positions, flow=flow)
        self.layers = layers
        self.W = self.flow.ov_width  # OV neurons' grid (the feeds_ov lists)
        self.QW = QW = qk_neurons.width(MODEL)
        plans = []
        for l in layers:  # every top firing of each side, with its rank, on the grid
            t = pq.read_table(neuron_table("acts", l, site="qk"), columns=["top_doc", "top_pos", "top_val"])
            doc, pos, val = (qk_neurons.sided(t, f"top_{x}").flatten(0, 2) for x in ("doc", "pos", "val"))
            r, k = (val > 0).nonzero(as_tuple=True)
            plans.append((doc.long()[r, k], pos.long()[r, k], qk_neurons.rows(MODEL, l).flatten()[r], k))
        doc, pos, row, rank = (torch.cat(x) for x in zip(*plans))
        order = doc.argsort(stable=True)
        self.doc, self.pos, self.row, self.rank = doc[order], pos[order], row[order], rank[order]
        self.accumulators(4 * QW)
        self.src_pos = torch.full((self.L * 4 * QW, TOP), -1, dtype=torch.int32)
        self.src_share = torch.full((self.L * 4 * QW, TOP), float("nan"))
        self.looked = torch.zeros(self.L, 4, device=dev)  # per layer: reads, by their own position, 1-3 back, shares' sum
        self.feeds = defaultdict(list)  # per layer: (rows, OV neuron pole ids, shares)
        d = self.flow.all_heads.shape[0]
        self.write = {l: torch.zeros(4 * QW, d) for l in layers}  # per layer and row, the writes' sum
        self.wcard = {l: torch.zeros(4 * QW, d) for l in layers}  # ... over the first N_CONTEXTS firings, the cards'
        self.docs, self.buf, self.wbuf = None, [], []
        self._tga_read: dict[int, dict[str, torch.Tensor]] = {}
        self.sc = torch.cat([torch.ones(1, device=dev), self.flow.scalars.cumprod(0)])

    def prepare(self, m: int, bs: list[int], cap: dict):
        lay = self.flow.layers[m]
        y_m = cap["y", m]
        y_b = y_m if (len(bs) == y_m.shape[0] and bs[0] == 0 and bs[-1] == len(bs) - 1) else y_m[bs]
        xn = _normed(_input_norm(lay), y_b)[0]
        if geometry.layout(MODEL)[m].deltanet:
            return qk_neurons.unrolled(anatomy.module(lay, anatomy.parts(lay).mixer), xn)
        return qk_neurons.tga_attend(attention(lay), xn)

    def groups(self, m: int, bs: list[int], at: torch.Tensor, fb: torch.Tensor, cap: dict, lens: list[int]):
        """The batch's documents at once (a document at a time, the per-document launches were most of the pass's time):
        ``(bi [F], firings, y [B, T, d], inv [B, T, 1])``, each firing's document's index in ``bs``."""
        y_m = cap["y", m]
        if len(bs) == y_m.shape[0] and bs[0] == 0 and bs[-1] == len(bs) - 1:
            yield fb[at], at, y_m, self.input_scale(y_m, m)
        else:
            b = torch.tensor(bs, device=self.dev)
            y = y_m[b]
            yield torch.searchsorted(b, fb[at]), at, y, self.input_scale(y, m)

    def doc_reads(self, m: int, prep, bi: torch.Tensor, j: torch.Tensor, t: torch.Tensor, y: torch.Tensor, inv: torch.Tensor) -> dict:
        """Per firing (its document ``bi`` among ``y``'s, ``[B, T, d]``), its side's channel as a read of the residual:
        for DeltaNet, through the K-tap convolution; for plain TGA, a 1-hot RelP read at its own position with
        ``q_silu_d``/``k_silu_d`` and ``q_norm``/``k_norm`` scales held."""
        side, n = (j // self.QW) % 2, j % self.QW
        F_ = len(j)
        if not isinstance(prep, qk_neurons.Unrolled):
            if m not in self._tga_read:
                rr = qk_neurons.read_rows(MODEL, m, self.dev)
                self._tga_read[m] = {"k": rr["k"].detach().float(), "q": rr["q"].detach().float()}
            r_m = self._tga_read[m]
            is_q = side == 1
            r = torch.where(is_q[:, None], r_m["q"][n], r_m["k"][n])
            r = r - r.mean(-1, keepdim=True) if self.flow.centred else r
            hd = prep.k.shape[-1]
            gh, c = n // hd, n % hd
            hq = gh * prep.rep
            pre = torch.where(is_q, prep.q[bi, t, hq, c], prep.k[bi, t, gh, c])
            side_rms = lambda x, h: 1.0 if x is None else (x[bi, t, h, 0] if x.dim() == 4 else x[bi, t, 0])  # noqa: E731
            rms = torch.where(is_q, side_rms(prep.rq, hq), side_rms(prep.rk, gh))
            if prep.q_silu_d is not None:
                rms = rms * torch.where(is_q, prep.q_silu_d[bi, t, hq, c], prep.k_silu_d[bi, t, gh, c])
            sg = torch.where(pre < 0, -1.0, 1.0)
            return {"x": (r, (t[:, None], (inv[bi, t, 0] * rms * sg)[:, None]), torch.zeros(F_, device=self.dev), pre.abs())}
        lay = self.flow.layers[m]
        mix = anatomy.module(lay, anatomy.parts(lay).mixer)
        ln = _input_norm(lay)
        gamma = 1.0 if ln is None else norm_weight(ln).float()
        col = torch.where(side == 0, mix.key_dim + n, n)  # the convolution's channels: queries, keys, values
        c = prep.c[bi, t, col]
        sv = torch.sigmoid(c)  # SiLU's ratio, held
        cw = mix.conv1d.weight.squeeze(1)[col].float()  # [F, K]
        K = cw.shape[-1]
        pos_k = t[:, None] - torch.arange(K, device=self.dev)[None, :]
        ok = pos_k >= 0
        pos_c = pos_k.clamp_min(0)
        # Causal conv transpose of a delta at t: tap lag d = 0..K-1 reads t - d with weight cw[:, K - 1 - d].
        wt_k = (sv[:, None] * cw.flip(-1) * ok) * inv[bi[:, None], pos_c, 0] / (sv * c)[:, None]
        r = delta_parts(mix).qkv[col].float() * gamma
        r = r - r.mean(-1, keepdim=True) if self.flow.centred else r
        one = torch.ones(F_, device=self.dev)
        return {"x": (r, (pos_c, wt_k), torch.zeros(F_, device=self.dev), one)}

    def look(self, m: int, prep, bi: torch.Tensor, rows: torch.Tensor, t: torch.Tensor, rank: torch.Tensor, reads: dict,
             y: torch.Tensor, *, keep_idx: torch.Tensor | None = None,
             doc_max_c: int | None = None, side_idx: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """At the batch's firings (their documents ``bi`` among ``y``'s): each read's top writer ``(position, share)`` (−1
        for keys), the OV neurons the reads split into sources feed, and every firing's write."""
        j = rows % self.per_layer
        side, n = (j // self.QW) % 2, j % self.QW
        at, sh = torch.full_like(t, -1), torch.full(t.shape, float("nan"), device=self.dev)
        a0 = 0 if m == 0 else self.flow.head_end[m - 1]
        Wo = self.flow.all_heads[:, a0:self.flow.head_end[m]]  # [d, Hv · dv]: the output projection's columns
        yt = y[bi, t]
        yc = yt - yt.mean(-1, keepdim=True) if self.flow.centred else yt
        rms = yc.pow(2).mean(-1).sqrt().clamp_min(1e-12)  # the writes on the scale of the residual entering the layer
        vec = torch.zeros(len(t), Wo.shape[0], device=self.dev)
        if side_idx is not None:
            q_idx, q_sp = side_idx["q"]
            k_idx = side_idx["k"]
            has_q, has_k = len(q_idx) > 0, len(k_idx) > 0
        else:
            q_mask = side == 1
            q_idx, k_idx = q_mask.nonzero().squeeze(1), (~q_mask).nonzero().squeeze(1)
            has_q, has_k = len(q_idx) > 0, len(k_idx) > 0
            q_sp = None
        if has_q:
            nq = n[q_idx]
            coef, part = qk_neurons.read_parts(prep, bi[q_idx], t[q_idx], nq)
            share = qk_neurons.writer_shares(prep, bi[q_idx], t[q_idx], coef, part, n=nq)
            share[:, 0] = torch.where(t[q_idx] > 0, -torch.inf, share[:, 0])  # past the first, as an OV neuron's
            a = share.argmax(1)
            at[q_idx], sh[q_idx] = a, share.gather(1, a[:, None])[:, 0]
            back = t[q_idx] - a
            self.looked[m] += torch.stack([torch.ones_like(back), back == 0, (back > 0) & (back <= 3), sh[q_idx]], 1).float().sum(0)
            flat = part.flatten(1)  # [F, Hv · dv]: OV neurons
            vec[q_idx] = flat @ Wo.T
            if ov_neurons.has_ov(MODEL, m):
                if q_sp is not None:
                    has_q_sp = len(q_sp) > 0
                    keep_sel = q_sp
                else:
                    keep_sel = rank[q_idx] < N_CONTEXTS
                    has_q_sp = bool(keep_sel.any())
                if has_q_sp:
                    flat_k = flat[keep_sel]
                    p2 = flat_k.pow(2)
                    v, i = (p2 / p2.sum(1, keepdim=True).clamp_min(1e-30)).topk(min(RANK, p2.shape[1]), dim=1)
                    ids = m * 2 * self.W + i + self.W * (flat_k.gather(1, i) < 0)
                    self.buf.append((self.feeds[m], rows[q_idx][keep_sel], ids, v))
        if has_k:
            vec[k_idx] = qk_neurons.key_writes(prep, bi[k_idx], t[k_idx], n[k_idx], lens=getattr(self, "_bs_lens", None)).flatten(1) @ Wo.T
        if self.flow.bar:
            vec = vec * self.flow.attn_gains[m]
        self.wbuf.append((m, j, vec / rms[:, None], rank < N_CONTEXTS))
        return at, sh

    def flush(self) -> None:
        super().flush()
        for m, j, v, card in self.wbuf:
            j, v, card = j.cpu(), v.cpu(), card.cpu()
            self.write[m].index_add_(0, j, v)
            self.wcard[m].index_add_(0, j[card], v[card])
        self.wbuf = []

    def table(self, layer: int) -> tuple[dict, pa.Table]:
        """Layer ``layer``'s non-key source scalar & query top-writer columns in long format (``4 * w_l`` rows:
        ``side="k"`` ``+``/``−`` then ``side="q"`` ``+``/``−``, matching ``catalog.qk_sided_keys``), plus canonical
        ``graph`` edges (``context_driven``, ``context_with``, and ``context_feed`` into OV neurons)."""
        lo = layer * self.per_layer
        cols = self.columns([layer])
        w_l = qk_neurons.width(MODEL, layer)
        R = qk_neurons.rows(MODEL, layer) - lo  # [2, 2, w_l]: [pole, side, n]
        take_4w = pa.array(torch.cat([R[:, 0].flatten(), R[:, 1].flatten()]).numpy())
        out = {k.removeprefix("x_"): v.take(take_4w) for k, v in cols.items()}
        t = pq.read_table(neuron_table("acts", layer, site="qk"), columns=["side", "top_doc", "top_pos"])
        t_q = t.filter(pc.equal(t.column("side"), "q"))
        rq = lo + R[:, 1].flatten()
        q_looked = self.looked_columns(column(t_q, "top_doc").long(), column(t_q, "top_pos").long(),
                                       self.src_pos[rq].long(), self.src_share[rq])
        nk = 2 * w_l
        out["src_pos"] = pa.concat_arrays([fixed(torch.full((nk, TOP), -1, dtype=torch.int16)), q_looked["src_pos"]])
        out["src_share"] = pa.concat_arrays([fixed(torch.full((nk, TOP), float("nan"), dtype=torch.float32)), q_looked["src_share"]])
        out["src_tokens"] = pa.concat_arrays([pa.array([""] * nk, pa.string()), q_looked["src_tokens"]])
        out["src_contexts"] = pa.concat_arrays([pa.array([[] for _ in range(nk)], pa.list_(pa.string())), q_looked["src_contexts"]])
        dst_u = np.tile(np.arange(w_l, dtype=np.int32), 2)
        dst_p = np.concatenate([np.ones(w_l, dtype=np.int8), -np.ones(w_l, dtype=np.int8)])
        parts = []
        for s, side in enumerate("kq"):
            r_idx = R[:, s].flatten()
            parts.append(self.graph_for_layer(layer, "qk", dst_u, dst_p, r_idx,
                                              channel_map={"x": side}, with_channel=side))
        if ov_neurons.has_ov(MODEL, layer):
            ids, values = mean_top(self.feeds[layer], self.count[lo:lo + self.per_layer].clamp_min(1), self.L * 2 * self.W, lo)
            q_idx = R[:, 1].flatten()
            parts.append(graph.from_pole_out("qk", layer, dst_u, dst_p, "ov",
                                             ids[q_idx], values[q_idx], self.W, 2,
                                             channel="q", mechanism="context_feed"))
        nonempty = [x for x in parts if x.num_rows > 0]
        return out, (pa.concat_tables(nonempty) if nonempty else graph.empty_table())

    def means(self, layer: int, count: torch.Tensor, card: bool = False) -> torch.Tensor:
        """``[4W, d]``: the layer's mean writes (``card``: over the first ``N_CONTEXTS`` firings), ``count`` ``[4W]`` each
        row's firings."""
        return (self.wcard if card else self.write)[layer] / count.clamp_min(1)[:, None]


class KQSources(OVSources):
    """The sources and feeds of the ``k_neurons/sources`` and ``q_neurons/sources`` tables (``17_firings.py --parts
    kq``), at each K and Q neuron pole's first ``N_CONTEXTS`` top firings (``neuron_lens.kq_neurons``).

    - **What drives it** (the channel ``x``, its prefix dropped): a K or Q neuron is a filter of its head's keys or
      queries after their norms; with the norms' scales held (the input norm's and the q/k norm's, per head or over the
      whole projection) it is linear in the residual at its own position, its row (``kq_neurons.read_rows``) less the
      constant ``w · mean``. Its parts are signed by its sign at the firing and weighed by its size, as an OV neuron's
      gate's are, so a firing near the head's mean weighs what it moves.
    - **What it moves** (``feeds_ov_*``): its first-order parts of the OV neurons it reaches (``kq_neurons.q_feeds``,
      ``k_feeds``), a Q neuron's in its head at its query, a K neuron's in the heads reading its key, summed over the
      later queries; each OV neuron's share of the parts' squared norm, in the pole the part pushes it toward, as a QK
      neuron's query side's.

    A layer's rows are its K neuron poles, then its Q neuron poles, ``+`` poles first, each side on its grid
    (``kq_neurons.width``)."""
    channels = ("x",)
    what = "K and Q neuron"
    summary = HeadSources.summary

    def __init__(self, stack, dev, positions: int, layers: list[int], flow=None):
        self.setup(stack, dev, positions, flow=flow)
        self.layers = layers
        self.W = self.flow.ov_width  # OV neurons' grid (the feeds_ov lists)
        self.QW, self.kq, self.kq_layers, self.bases = 0, False, set(layers), {}
        self.nw = {s: kq_neurons.width(MODEL, s) for s in "kq"}
        self.off = {"k": 0, "q": 2 * self.nw["k"]}
        per = 2 * (self.nw["k"] + self.nw["q"])
        self.read, self.const, self.const_pre = {}, {}, {}
        plans = []
        for l in layers:  # every top firing of each side, with its rank (the first N_CONTEXTS are split into sources)
            for s in "kq":
                t = pq.read_table(neuron_table("acts", l, site=s), columns=["top_doc", "top_pos", "top_val"])
                r, k = (column(t, "top_val") > 0).nonzero(as_tuple=True)
                plans.append((column(t, "top_doc").long()[r, k], column(t, "top_pos").long()[r, k],
                              self.grid_rows(l, s)[r] + l * per, k))
        doc, pos, row, rank = (torch.cat(x) for x in zip(*plans))
        order = doc.argsort(stable=True)
        self.doc, self.pos, self.row, self.rank = doc[order], pos[order], row[order], rank[order]
        self.accumulators(per)
        self.feeds = defaultdict(list)  # per layer: (rows, OV neuron pole ids, shares)
        d = self.flow.all_heads.shape[0]
        self._write_widths = {l: (kq_neurons.width(MODEL, "k", l), kq_neurons.width(MODEL, "q", l)) for l in layers}
        self.write = {l: torch.zeros(2 * (fk + fq), d) for l, (fk, fq) in self._write_widths.items()}  # per layer actual width
        self.docs, self.buf, self.wbuf = None, [], []
        self.sc = torch.cat([torch.ones(1, device=dev), self.flow.scalars.cumprod(0)])
        self.at = None

    def _layer_widths(self, layer: int) -> tuple[int, int]:
        lw = getattr(self, "_write_widths", None)
        if lw is not None and layer in lw:
            return lw[layer]
        return kq_neurons.width(MODEL, "k", layer), kq_neurons.width(MODEL, "q", layer)

    def _write_idx(self, layer: int, j: torch.Tensor) -> torch.Tensor:
        """Map grid row indices ``j`` of ``layer`` to compact ``self.write[layer]`` indices ``[0, 2*(f_k + f_q))``."""
        fk, fq = self._layer_widths(layer)
        nk, nq = max(self.nw["k"], 1), max(self.nw["q"], 1)
        is_q = j >= self.off["q"]
        jq = j - self.off["q"]
        idx_k = (j // nk) * fk + (j % nk)
        idx_q = 2 * fk + (jq // nq) * fq + (jq % nq)
        return torch.where(is_q, idx_q, idx_k)

    def grid_rows(self, layer: int, side: str) -> torch.Tensor:
        """``[2 f]``: a side's table rows (``+`` poles first) as rows of the layer's grid."""
        f = kq_neurons.width(MODEL, side, layer)
        r = torch.arange(2 * f)
        return self.off[side] + r % f + self.nw[side] * (r // f)

    def unit(self, j: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows ``j`` of a layer's grid as ``(is a Q neuron, unit)``."""
        q = j >= self.off["q"]
        n = torch.where(q, (j - self.off["q"]) % self.nw["q"], j % self.nw["k"])
        return q, n

    def doc_reads(self, m: int, prep, bi: torch.Tensor, j: torch.Tensor, t: torch.Tensor,
                  y: torch.Tensor, inv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Per firing (its document ``bi`` among ``y``'s, ``[B, T, d]``), its unit as a read of the residual:
        for softmax layers, a 1-hot read at its own position ``(r [F, d], wt_pos [F], own [F], wt [F])``; for bilinear
        GDN layers, a K-tap conv read ``(r [F, d], (pos_k [F, K], wt_k [F, K]), own [F], wt [F])``."""
        if isinstance(prep, kq_neurons.DeltaKQState):
            lay = self.flow.layers[m]
            mix = anatomy.module(lay, anatomy.parts(lay).mixer)
            ln = _input_norm(lay)
            gamma = 1.0 if ln is None else norm_weight(ln).float()
            q, n = self.unit(j)
            col = torch.where(q, n, mix.key_dim + n)  # conv1d order: queries, keys, values
            F_ = len(j)
            dk = prep.un.dk
            h, c_ch = n // dk, n % dk
            c = prep.un.c[bi, t, col]
            sv = torch.sigmoid(c)
            cw = mix.conv1d.weight.squeeze(1)[col].float()  # [F, K]
            K = cw.shape[-1]
            pos_k = t[:, None] - torch.arange(K, device=self.dev)[None, :]
            ok = pos_k >= 0
            pos_c = pos_k.clamp_min(0)
            pre = torch.where(q, prep.Q[bi, t, h, c_ch], prep.K[bi, t, h, c_ch])
            rms = torch.where(q, prep.rq[bi, t, h, 0], prep.rk[bi, t, h, 0])
            sg = torch.where(pre < 0, -1.0, 1.0)
            wt_k = (sv[:, None] * cw.flip(-1) * ok) * inv[bi[:, None], pos_c, 0] * (rms * sg)[:, None]
            r = delta_parts(mix).qkv[col].float() * gamma
            r = r - r.mean(-1, keepdim=True) if self.flow.centred else r
            return r, (pos_c, wt_k), torch.zeros(F_, device=self.dev), pre.abs()
        if m not in self.read:
            r, b = kq_neurons.read_rows(MODEL, m, self.dev), self.bases[m]
            self.read[m] = {s: (t.detach().cpu() if self.flow.cast else t.detach().float()) for s, t in r.items()}
            del r
            self.const[m] = {s: -torch.einsum("gcd,gd->gc", b[s]["W"], b[s]["mu"]).flatten() for s in "kq"}  # −w · mean
            lay = self.flow.layers[m]
            at = attention(lay)
            ln = _input_norm(lay)
            beta = None if ln is None or getattr(ln, "bias", None) is None else ln.bias.float()
            fused = getattr(at, "query_key_value", None)
            geo = geometry.layout(MODEL)[m]
            hd = geo.head_dim
            pre_c = {}
            for s, nh in (("k", geo.kv_heads), ("q", geo.q_heads)):
                if fused is not None:
                    slot = 0 if s == "q" else 1
                    W_raw = fused.weight.float().view(nh, 3, hd, -1)[:, slot]
                    pb = None if fused.bias is None else fused.bias.float().view(nh, 3, hd)[:, slot]
                else:
                    proj = getattr(at, f"{s}_proj")
                    W_raw = proj.weight.float()
                    pb = None if proj.bias is None else proj.bias.float()
                    if s == "q" and W_raw.shape[0] == 2 * nh * hd:
                        W_raw = W_raw.view(nh, 2 * hd, -1)[:, :hd]
                        pb = None if pb is None else pb.view(nh, 2 * hd)[:, :hd]
                    else:
                        W_raw = W_raw.view(nh, hd, -1)
                        pb = None if pb is None else pb.view(nh, hd)
                c_vec = torch.zeros(nh, hd, device=self.dev)
                if beta is not None:
                    c_vec = c_vec + torch.einsum("hdx,x->hd", W_raw, beta)
                if pb is not None:
                    c_vec = c_vec + pb
                norm = getattr(at, f"{s}_norm", None)
                if norm is not None:
                    g_s = norm_weight(norm)
                    if g_s is not None:
                        g_s = g_s.float()
                        c_vec = c_vec * (g_s.view(nh, hd) if g_s.numel() == nh * hd else g_s)
                pre_c[s] = torch.einsum("hcd,hd->hc", b[s]["W"], c_vec).flatten()
            self.const_pre[m] = pre_c
        q, n = self.unit(j)
        hd = prep.K.shape[-1]
        hk, hq, c = torch.where(q, 0, n // hd), torch.where(q, n // hd, 0), n % hd
        iq, ik = torch.where(q, n, 0), torch.where(q, 0, n)
        r_m = self.read[m]
        if r_m["q"].device == q.device:
            r = torch.where(q[:, None], r_m["q"][iq], r_m["k"][ik]).float()
        elif len(j) > r_m["q"].shape[0] + r_m["k"].shape[0]:
            rq_d = r_m["q"].to(q.device, torch.float32, non_blocking=True)
            rk_d = r_m["k"].to(q.device, torch.float32, non_blocking=True)
            r = torch.where(q[:, None], rq_d[iq], rk_d[ik])
            del rq_d, rk_d
        else:
            q_cpu, n_cpu = q.cpu(), n.cpu()
            r_cpu = torch.empty((len(j), r_m["q"].shape[1]), dtype=torch.float32)
            if q_cpu.any():
                r_cpu[q_cpu] = r_m["q"][n_cpu[q_cpu]]
            if (~q_cpu).any():
                r_cpu[~q_cpu] = r_m["k"][n_cpu[~q_cpu]]
            r = r_cpu.to(q.device, torch.float32, non_blocking=True)
        pre = torch.where(q, prep.Q[bi, t, hq, c], prep.K_raw[bi, t, hk, c])
        side_rms = lambda x, h: 1.0 if x is None else (x[bi, t, h, 0] if x.dim() == 4 else x[bi, t, 0])  # noqa: E731
        rms = torch.where(q, side_rms(prep.rq, hq), side_rms(prep.rk, hk))
        if prep.q_silu_d is not None:
            silu_d = torch.where(q, prep.q_silu_d[bi, t, hq, c], prep.k_silu_d[bi, t, hk, c])
            rms = rms * silu_d
        own = torch.where(q, self.const[m]["q"][iq], self.const[m]["k"][ik]) + rms * torch.where(
            q, self.const_pre[m]["q"][iq], self.const_pre[m]["k"][ik])
        sg = torch.where(pre < 0, -1.0, 1.0)
        return r, inv[bi, t, 0] * rms * sg, own * sg, pre.abs()

    def look(self, m: int, prep, bi: torch.Tensor, rows: torch.Tensor, t: torch.Tensor,
             rank: torch.Tensor, y: torch.Tensor, lens: torch.Tensor | None = None,
             *, bgdn_feeds: dict | None = None, side_idx: dict | None = None) -> None:
        """At every top firing of layer ``m``: project its first-order OV feeds through ``W_O`` into residual space
        (for ``write_R`` / ``write_S`` on ``k_neurons/firings`` and ``q_neurons/firings``), and for the first
        ``N_CONTEXTS`` firings record ``feeds_ov`` into ``self.feeds[m]``."""
        j = rows % self.per_layer
        q, n = self.unit(j)
        dev = self.dev
        a0 = 0 if m == 0 else self.flow.head_end[m - 1]
        Wo = self.flow.all_heads[:, a0:self.flow.head_end[m]]  # [d, H·hd] (or [d, Hv·dv] on DeltaNet)
        d = Wo.shape[0]
        yt = y[bi, t]
        yc = yt - yt.mean(-1, keepdim=True) if self.flow.centred else yt
        rms = yc.pow(2).mean(-1).sqrt().clamp_min(1e-12)
        vec = torch.zeros(len(t), d, device=dev)
        keep_rank = None if side_idx is not None else (rank < N_CONTEXTS)
        has_ov = ov_neurons.has_ov(MODEL, m)
        if isinstance(prep, kq_neurons.DeltaKQState):
            dk, dv, rep = prep.un.dk, prep.un.u.shape[-1], prep.rep
            Hk = prep.K.shape[2]
            Wo_h = Wo.view(d, Hk, rep * dv)
            units = torch.arange(dv, device=dev)
            for side, key in ((True, "q"), (False, "k")):
                if side_idx is not None:
                    at, sp_loc = side_idx[key]
                else:
                    at, sp_loc = (q == side).nonzero().squeeze(1), None
                if not len(at):
                    continue
                u, b_, t_ = n[at], bi[at], t[at]
                h, c_ch = u // dk, u % dk
                if bgdn_feeds is not None and bgdn_feeds.get(key) is not None:
                    f = bgdn_feeds[key]
                elif side:
                    f = kq_neurons.bgdn_q_feeds(prep, b_, t_, h, c_ch)  # [F, rep * dv]
                else:
                    f = kq_neurons.bgdn_k_feeds(prep, b_, t_, h, c_ch, lens=lens).flatten(1)
                vec[at] = _proj_by_head(f, h, Wo_h)
                if has_ov:
                    sp = sp_loc if sp_loc is not None else keep_rank[at]
                    if (len(sp) > 0) if sp_loc is not None else bool(sp.any()):
                        f_s, h_s = f[sp], h[sp]
                        heads = h_s[:, None] * rep + torch.arange(rep, device=dev)
                        ids = ((heads * dv)[..., None] + units).flatten(1)
                        p2 = f_s.pow(2)
                        f_ids, f_vals = _prune_top(m * 2 * self.W + ids + self.W * (f_s < 0),
                                                   p2 / p2.sum(1, keepdim=True).clamp_min(1e-30))
                        self.buf.append((self.feeds[m], rows[at[sp]], f_ids, f_vals))
            if self.flow.bar:
                vec = vec * self.flow.attn_gains[m]
            self.wbuf.append((m, j, vec / rms[:, None]))
            return
        hd = prep.o.shape[-1]
        H, G, rep = prep.Q.shape[2], prep.K.shape[2], prep.rep
        Wo_q = Wo.view(d, H, hd)
        Wo_k = Wo.view(d, G, rep * hd)
        units = torch.arange(hd, device=dev)
        for side, key in ((True, "q"), (False, "k")):
            if side_idx is not None:
                at, sp_loc = side_idx[key]
            else:
                at, sp_loc = (q == side).nonzero().squeeze(1), None
            if not len(at):
                continue
            u, b_, t_ = n[at], bi[at], t[at]
            h = u // hd
            if side:
                f = kq_neurons.q_feeds(prep, b_, t_, h, u % hd)  # [F, hd]
                vec[at] = _proj_by_head(f, h, Wo_q)
                if has_ov:
                    sp = sp_loc if sp_loc is not None else keep_rank[at]
                    if (len(sp) > 0) if sp_loc is not None else bool(sp.any()):
                        f_s = f[sp]
                        ids = (h[sp] * hd)[:, None] + units
                        p2 = f_s.pow(2)
                        f_ids, f_vals = _prune_top(m * 2 * self.W + ids + self.W * (f_s < 0),
                                                   p2 / p2.sum(1, keepdim=True).clamp_min(1e-30))
                        self.buf.append((self.feeds[m], rows[at[sp]], f_ids, f_vals))
            else:
                f = kq_neurons.k_feeds(prep, b_, t_, h, u % hd, lens=lens).flatten(1)  # [F, rep · hd]
                vec[at] = _proj_by_head(f, h, Wo_k)
                if has_ov:
                    sp = sp_loc if sp_loc is not None else keep_rank[at]
                    if (len(sp) > 0) if sp_loc is not None else bool(sp.any()):
                        f_s = f[sp]
                        heads = h[sp][:, None] * rep + torch.arange(rep, device=dev)
                        ids = ((heads * hd)[..., None] + units).flatten(1)
                        p2 = f_s.pow(2)
                        f_ids, f_vals = _prune_top(m * 2 * self.W + ids + self.W * (f_s < 0),
                                                   p2 / p2.sum(1, keepdim=True).clamp_min(1e-30))
                        self.buf.append((self.feeds[m], rows[at[sp]], f_ids, f_vals))
        if self.flow.bar:
            vec = vec * self.flow.attn_gains[m]
        self.wbuf.append((m, j, vec / rms[:, None]))

    def flush(self) -> None:
        super().flush()
        for m, j, v in self.wbuf:
            self.write[m].index_add_(0, self._write_idx(m, j.cpu()), v.cpu())
        self.wbuf = []

    def means(self, layer: int, side: str, count: torch.Tensor) -> torch.Tensor:
        """``[2f, d]``: mean residual writes of ``side`` (``"k"`` or ``"q"``) at layer ``layer`` over its top firings."""
        fk, fq = self._layer_widths(layer)
        w = self.write[layer]
        sl = slice(0, 2 * fk) if side == "k" else slice(2 * fk, 2 * (fk + fq))
        return w[sl] / count.clamp_min(1)[:, None]

    @torch.inference_mode()
    def run(self, docs: list[torch.Tensor], batch_docs: int = 32, accs: dict | None = None, matcher=None) -> None:
        """Single forward pass over the unique documents holding any K/Q top firing: accumulates ``before``/``pred``
        means (``accs``), exact pairings (``matcher``), and source splits + ``feeds_ov`` for the first ``N_CONTEXTS``
        firings, sharing one ``attend`` / ``attend_bgdn`` per layer per batch."""
        per, dev = self.per_layer, self.dev
        self.docs = docs
        keep = self.doc < len(docs)
        doc, pos, row, rank = self.doc[keep].long(), self.pos[keep].long(), self.row[keep].long(), self.rank[keep]
        uniq = doc.unique_consecutive()
        if not len(uniq):
            return
        geo = geometry.layout(MODEL)
        has_bgdn = any(geo[l].deltanet for l in self.layers)
        pick = (lambda h: h) if has_bgdn else (lambda h: h[self.at].unsqueeze(0))
        if has_bgdn:
            batch_docs = min(batch_docs, 8)
        max_t = max((len(docs[d]) for d in uniq.tolist()), default=256)
        upto = max(self.layers) if self.layers else 0
        cap = make_cap(self.flow, dev, batch_docs, max_t, len(self.layers), upto)
        hooks = self.flow.hooks(cap, pick, upto=max(self.layers) if self.layers else None, need_x=False)
        for l in self.layers:
            lay = self.flow.layers[l]
            ln = _input_norm(lay)
            if ln is not None:
                probe_norm_offset(ln)
            hooks.append(ln.register_forward_pre_hook(lambda mod, a, l=l: cap.__setitem__(("y", l), a[0].float())) if ln is not None
                         else lay.register_forward_pre_hook(lambda mod, a, kw, l=l: cap.__setitem__(
                             ("y", l), (a[0] if a else kw["hidden_states"]).float()), with_kwargs=True))
        if accs is not None:
            hooks += accs["k"].hooks(self.stack) + accs["q"].hooks(self.stack)
        widths = {s: {l: kq_neurons.width(MODEL, s, l) for l in self.layers} for s in "kq"}
        empty_idx = (torch.empty(0, dtype=torch.long, device=dev), torch.empty(0, dtype=torch.long, device=dev))
        t0 = time.perf_counter()
        for i in range(0, len(uniq), batch_docs):
            ds = uniq[i:i + batch_docs]
            lens_list = [len(docs[d]) for d in ds.tolist()]
            ids, mask = corpus.batch([docs[d] for d in ds.tolist()])
            B, T = ids.shape
            lens = torch.tensor(lens_list, device=dev)
            lo, hi = int(torch.searchsorted(doc, ds[0])), int(torch.searchsorted(doc, ds[-1], right=True))
            fb = torch.searchsorted(ds, doc[lo:hi]).to(dev)
            ft, fr, fk = pos[lo:hi].to(dev), row[lo:hi].to(dev), rank[lo:hi].to(dev)
            fM = fr // per
            order = fM.argsort(stable=True)
            fb, ft, fr, fM, fk = fb[order], ft[order], fr[order], fM[order], fk[order]
            split = fk < N_CONTEXTS
            if not has_bgdn:
                if split.any():
                    keys = fb[split] * T + ft[split]
                    u_keys, u_inv = keys.unique(return_inverse=True)
                    self.at = (u_keys // T, u_keys % T)
                    u_of = torch.full_like(fb, -1)
                    u_of[split] = u_inv
                else:
                    self.at = empty_idx
                    u_of = None
            else:
                u_of = None
            if accs is not None:
                bk, bq = {}, {}
                for m in fM.unique().tolist():
                    at_m = (fM == m).nonzero().squeeze(1)
                    j_m = fr[at_m] % per
                    is_q = j_m >= self.off["q"]
                    if (~is_q).any():
                        ik = at_m[~is_q]
                        jk = j_m[~is_q]
                        rk = (jk // self.nw["k"]) * widths["k"][m] + (jk % self.nw["k"])
                        bk[m] = (fb[ik], ft[ik], torch.full_like(ft[ik], -1), rk.long())
                    if is_q.any():
                        iq = at_m[is_q]
                        jq = j_m[is_q] - self.off["q"]
                        rq = (jq // self.nw["q"]) * widths["q"][m] + (jq % self.nw["q"])
                        bq[m] = (fb[iq], ft[iq], torch.full_like(ft[iq], -1), rq.long())
                accs["k"].set_batch(bk)
                accs["q"].set_batch(bq)
            cap.clear()
            try:
                self.stack(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
            finally:
                restore_fp32(self.stack)
            if accs is not None:
                accs["k"].flush()
                accs["q"].flush()
            R, Pos_s, Wt_s, own, wts, Ms, Db_s, Pos_w, Fr_s = [], [], [], [], [], [], [], [], []
            for m in fM.unique().tolist():
                at_m = (fM == m).nonzero().squeeze(1)
                bs = fb[at_m].unique()
                has_split = bool(split[at_m].any())
                lay = self.flow.layers[m]
                with fp32_layer(self.stack, m, mixer_parts(lay)):
                    y_m = cap["y", m]
                    all_docs_active = len(bs) == B
                    y_b = y_m if all_docs_active else y_m[bs]
                    xn = _normed(_input_norm(lay), y_b)[0]
                    if geo[m].deltanet:
                        prep = kq_neurons.attend_bgdn(anatomy.module(lay, anatomy.parts(lay).mixer), xn)
                    else:
                        if m not in self.bases:
                            self.bases[m] = kq_neurons.basis(MODEL, m, dev)
                        cos, sin = kq_neurons.rope_tables(self.stack, m, xn)
                        prep = kq_neurons.attend(attention(lay), xn, self.bases[m], need_ov=True,
                                                 ov_basis=self.flow.ov_bases.get(m), cos=cos, sin=sin)
                    bi_all = fb[at_m] if all_docs_active else torch.searchsorted(bs, fb[at_m])
                    lens_b = lens if all_docs_active else lens[bs]
                    bgdn_feeds = None
                    if matcher is not None:
                        bgdn_feeds = matcher.match_state(m, prep, lens_b, bi_all, ft[at_m], fr[at_m] % per, fk[at_m],
                                                         self.off["q"], self.nw["k"], self.nw["q"])
                    self.look(m, prep, bi_all, fr[at_m], ft[at_m], fk[at_m], y_b, lens=lens_b, bgdn_feeds=bgdn_feeds)
                    if has_split:
                        idx = at_m[split[at_m]]
                        bi_s = fb[idx] if all_docs_active else torch.searchsorted(bs, fb[idx])
                        inv_b = self.input_scale(y_b, m)
                        rr, wp, oo, wt = self.doc_reads(m, prep, bi_s, fr[idx] % per, ft[idx], y_b, inv_b)
                        R.append(rr), own.append(oo), wts.append(wt)
                        Ms.append(torch.full_like(idx, m)), Fr_s.append(fr[idx])
                        if isinstance(wp, tuple):
                            Pos_s.append(wp[0]), Wt_s.append(wp[1])
                            Db_s.append(fb[idx]), Pos_w.append(ft[idx])
                        else:
                            p_one = ft[idx] if has_bgdn else u_of[idx]
                            Pos_s.append(p_one[:, None]), Wt_s.append(wp[:, None])
                            Db_s.append(fb[idx] if has_bgdn else torch.zeros_like(idx)), Pos_w.append(p_one)
                cap.pop(("y", m), None)
            self.flush()
            if not R:
                if i // batch_docs % 50 == 0 or i + batch_docs >= len(uniq):
                    print(f"{time.strftime('%H:%M:%S')} {self.what} sources: {min(i + batch_docs, len(uniq))}/{len(uniq)} documents, "
                          f"{hi} firings, {time.perf_counter() - t0:.0f}s", flush=True)
                continue
            max_k = max(p.shape[1] for p in Pos_s)
            if any(p.shape[1] < max_k for p in Pos_s):
                Pos_s = [p if p.shape[1] == max_k else torch.cat([p, p[:, :1].expand(-1, max_k - p.shape[1])], 1) for p in Pos_s]
                Wt_s = [w if w.shape[1] == max_k else torch.nn.functional.pad(w, (0, max_k - w.shape[1])) for w in Wt_s]
            R, Pos_t, Wt_t, own, wts, Ms, Db_t, Pos_wt, Fr_s = (
                torch.cat(x) for x in (R, Pos_s, Wt_s, own, wts, Ms, Db_s, Pos_w, Fr_s)
            )
            Fs = len(Ms)
            s = self.split_rows(cap, Ms, R, Db_t, (Ms, Db_t, Pos_wt),
                                sparse=(torch.arange(Fs, device=dev), Pos_t, Wt_t))
            total = s["emb"] + s["const"] + own + s["heads"].sum(1) + s["mlp"]
            rows_c, Mc = Fr_s.cpu(), Ms.cpu()
            wts_c, err_c = wts.cpu(), (total - wts).abs().cpu()
            dd = self.dense["x"]
            self.weight["x"].index_add_(0, rows_c, wts_c)
            dd["emb"].index_add_(0, rows_c, s["emb"].cpu())
            dd["mlp"].index_add_(0, rows_c, s["mlp"].cpu())
            dd["const"].index_add_(0, rows_c, (s["const"] + own).cpu())
            self.add_heads("x", rows_c, s["heads"].cpu())
            self.err["x"].scatter_reduce_(0, Mc, err_c, "amax")
            ni_c, nv_c = s["ntop"][0].cpu().int(), s["ntop"][1].cpu()
            ai_c, av_c = s["atop"][0].cpu().int(), s["atop"][1].cpu()
            for m in Mc.unique().tolist():
                at_m = Mc == m
                self.sparse["x"][m].append((rows_c[at_m], ni_c[at_m], nv_c[at_m]))
                self.ov["x"][m].append((rows_c[at_m], ai_c[at_m], av_c[at_m]))
            self.count.index_add_(0, rows_c, torch.ones(Fs))
            wid, wl = s["with"]
            append_with_compact(self.sparse["with"], Ms, Fr_s, wid, wl)
            if i // batch_docs % 50 == 0 or i + batch_docs >= len(uniq):
                print(f"{time.strftime('%H:%M:%S')} {self.what} sources: {min(i + batch_docs, len(uniq))}/{len(uniq)} documents, "
                      f"{hi} firings, {time.perf_counter() - t0:.0f}s", flush=True)
        for x in hooks:
            x.remove()

    def tables_for_layer(self, layer: int) -> dict[str, tuple[dict, pa.Table]]:
        """Compute slimmed scalar ``sources`` columns and canonical ``graph`` edges for BOTH ``"k"`` and ``"q"``
        at ``layer`` in a single pass, computing ``mean_top`` and ``fires_with`` ONCE over the combined layer."""
        L, f, H, W, P = self.L, self.f, self.H, self.ov_width, self.P
        lo, hi = layer * self.per_layer, (layer + 1) * self.per_layer
        cols = self.columns([layer])
        cnt = self.count[lo:hi]
        n, silent = cnt.clamp_min(1), cnt == 0
        nc = self.weight["x"][lo:hi].clamp_min(1e-12)
        mean_h_all = self.heads_slice("x", layer) / nc[:, None]
        mlp_ids, mlp_vals = mean_top(self.sparse["x"].get(layer, []), nc, L * P * f, lo)
        ov_ids, ov_vals = mean_top(self.ov["x"].get(layer, []), nc, L * 2 * W, lo) if W else (None, None)
        wit = self.sparse["with"].get(layer, [])
        if wit:
            r_w, i_w = expand_with(wit, lo)
            if len(i_w):
                with_ids, with_lift, with_co = fires_with(
                    r_w, i_w, n, self.rate.cpu(), self.rate_floor, L * P * f, hi - lo
                )
            else:
                with_ids = with_lift = with_co = None
        else:
            with_ids = with_lift = with_co = None
        has_ov = ov_neurons.has_ov(MODEL, layer)
        feed_ids, feed_vals = mean_top(self.feeds[layer], n, L * 2 * self.W, lo) if has_ov else (None, None)

        res: dict[str, tuple[dict, pa.Table]] = {}
        for side in "kq":
            r_idx = self.grid_rows(layer, side)
            take = pa.array(r_idx.numpy())
            out = {k.removeprefix("x_"): v.take(take) for k, v in cols.items()}
            f_s = kq_neurons.width(MODEL, side, layer)
            dst_u = np.tile(np.arange(f_s, dtype=np.int32), 2)
            dst_p = np.concatenate([np.ones(f_s, dtype=np.int8), -np.ones(f_s, dtype=np.int8)])
            sil_sub = silent[r_idx]
            has_sil = bool(sil_sub.any())
            parts = [graph.head_top_to_table(side, layer, dst_u, dst_p, mean_h_all[r_idx], H, sil_sub, channel=side)]
            ids_s, vals_s = mlp_ids[r_idx], mlp_vals[r_idx]
            if has_sil:
                ids_s = ids_s.masked_fill(sil_sub[:, None], -1)
                vals_s = vals_s.masked_fill(sil_sub[:, None], float("nan"))
            parts.append(graph.from_pole_in("mlp", side, layer, dst_u, dst_p, ids_s, vals_s,
                                            f, P, channel=side, mechanism="context_driven"))
            if W:
                oids_s, ovals_s = ov_ids[r_idx], ov_vals[r_idx]
                if has_sil:
                    oids_s = oids_s.masked_fill(sil_sub[:, None], -1)
                    ovals_s = ovals_s.masked_fill(sil_sub[:, None], float("nan"))
                parts.append(graph.from_pole_in("ov", side, layer, dst_u, dst_p, oids_s, ovals_s,
                                                W, 2, channel=side, mechanism="context_driven"))
            if with_ids is not None:
                parts.append(graph.from_pole_in("mlp", side, layer, dst_u, dst_p,
                                                with_ids[r_idx], with_lift[r_idx], f, P,
                                                channel="self", mechanism="context_with", aux=with_co[r_idx]))
            if has_ov:
                parts.append(graph.from_pole_out(side, layer, dst_u, dst_p, "ov",
                                                 feed_ids[r_idx], feed_vals[r_idx], self.W, 2,
                                                 channel=side, mechanism="context_feed"))
            nonempty = [x for x in parts if x.num_rows > 0]
            res[side] = (out, pa.concat_tables(nonempty) if nonempty else graph.empty_table())
        return res

    def table(self, layer: int, side: str) -> tuple[dict, pa.Table]:
        """Slimmed scalar ``sources`` columns for ``side`` (``"k"`` or ``"q"``) at ``layer``, plus canonical ``graph``
        edges (``context_driven``, ``context_with``, and ``context_feed`` into OV neurons)."""
        return self.tables_for_layer(layer)[side]
