"""OV neuron source decomposition and looked-at positions (``OVSources``)."""
import bisect
import inspect
import time
from collections import Counter, defaultdict
from collections.abc import Callable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from relp import layers
from relp.adapters import attention_to_spec
from relp.layers.attention import _attention_primal
from relp.layers.deltanet import _conv_t
from relp.rules import attention, delta_parts, gate_proj, norm_weight

from neuron_lens.data import corpus, graph
from neuron_lens.models import anatomy, experts, geometry
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons
from neuron_lens.data.catalog import (
    MODEL,
    N_CONTEXTS,
    TOP,
    batch_contexts,
    column,
    fixed,
    flat_doc_index,
    neuron_table,
    round_tf32,
    tokenizer,
    vocab,
)
from neuron_lens.sources.fp32 import fp32_layer, restore_fp32
from neuron_lens.sources.heads import HeadSources, append_with_compact, keep_top
from neuron_lens.sources.stream import (
    PIECE,
    RANK,
    RANK_WITH,
    ROWS,
    _input_norm,
    _normed,
    attention_map,
    by_id,
    make_cap,
    mean_top,
    mixer_parts,
)


_GROUPED_MM_2D2D_FP32_CACHE: dict[tuple[str, int | None], bool] = {}
_GROUPED_MM_2D2D_BF16_FP32_CACHE: dict[tuple[str, int | None], bool] = {}


def _grouped_mm_2d2d_bf16_fp32(dev) -> bool:
    """Whether 2D×2D contracting-dim ``F.grouped_mm([n, M], [M, I], offs, out_dtype=fp32)`` works in bf16
    on ``dev`` (including empty groups and unaligned ``n``), cached per device."""
    if not experts._grouped_mm_bf16_fp32_out(dev):
        return False
    d = torch.device(dev)
    key = (d.type, d.index if d.index is not None else (torch.cuda.current_device() if d.type == "cuda" else None))
    cached = _GROUPED_MM_2D2D_BF16_FP32_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        a = torch.ones(3, 8, dtype=torch.bfloat16, device=d)
        b = torch.ones(8, 16, dtype=torch.bfloat16, device=d)
        offs = torch.tensor([2, 2, 6], dtype=torch.int32, device=d)
        out = F.grouped_mm(a, b, offs=offs, out_dtype=torch.float32)
        ok = (
            out.shape == (3, 3, 16)
            and out.dtype == torch.float32
            and bool((out[1] == 0).all())
            and bool(torch.allclose(out[0], torch.full((3, 16), 2.0, device=d)))
            and bool(torch.allclose(out[2], torch.full((3, 16), 4.0, device=d)))
        )
    except RuntimeError:
        ok = False
    _GROUPED_MM_2D2D_BF16_FP32_CACHE[key] = ok
    return ok


def _grouped_mm_2d2d_fp32(dev) -> bool:
    """Whether 2D×2D contracting-dim ``F.grouped_mm([n, M], [M, I], offs) -> [E, n, I]`` works in fp32 on ``dev``
    (including empty groups and unaligned ``n``), cached per device."""
    d = torch.device(dev)
    if d.type != "cuda" or not torch.cuda.is_available() or torch.cuda.get_device_capability(d)[0] < 8:
        return False
    key = (d.type, d.index if d.index is not None else torch.cuda.current_device())
    cached = _GROUPED_MM_2D2D_FP32_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        a = torch.ones(3, 8, dtype=torch.float32, device=d)
        b = torch.ones(8, 16, dtype=torch.float32, device=d)
        offs = torch.tensor([2, 2, 6], dtype=torch.int32, device=d)
        out = F.grouped_mm(a, b, offs=offs)
        ok = (
            out.shape == (3, 3, 16)
            and out.dtype == torch.float32
            and bool((out[1] == 0).all())
            and bool(torch.allclose(out[0], torch.full((3, 16), 2.0, device=d)))
            and bool(torch.allclose(out[2], torch.full((3, 16), 4.0, device=d)))
        )
    except RuntimeError:
        ok = False
    _GROUPED_MM_2D2D_FP32_CACHE[key] = ok
    return ok


def _sparse_doc_proj(
    wb: torch.Tensor,
    exp_b: torch.Tensor,
    act_b: torch.Tensor,
    sh_b: torch.Tensor | None,
    E: int,
    I: int,
    ms_b: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(wb @ Ap_b, wb @ An_b)`` ``([n_b, f], [n_b, f])`` for one document of a sparse MoE layer without
    materializing the dense ``[T, f]`` activation matrix (``Ap_b = A_b.clamp_min(0)``, ``An_b = A_b.clamp_max(0)``)."""
    n_b, T = wb.shape
    k_ex = exp_b.shape[1]
    dev = wb.device
    M = T * k_ex
    if ms_b is not None:
        act_b = act_b * ms_b[:, None, None]
        if sh_b is not None:
            sh_b = sh_b * ms_b[:, None]
    if M == 0:
        rp_pos = torch.zeros(n_b, E * I, device=dev, dtype=torch.float32)
        rp_neg = torch.zeros(n_b, E * I, device=dev, dtype=torch.float32)
    else:
        exp_flat = exp_b.reshape(-1)
        e_ord, order = exp_flat.sort(stable=True)
        t_ord = order // k_ex
        e_counts = torch.bincount(e_ord, minlength=E)
        e_offs = e_counts.cumsum(0).to(torch.int32)
        wb_ord = wb[:, t_ord]  # [n_b, M]
        act_ord = act_b.reshape(M, I)[order]  # [M, I]
        act_pos = act_ord.clamp_min(0)
        act_neg = act_ord.clamp_max(0)
        if I % 4 == 0 and _grouped_mm_2d2d_fp32(dev):
            pad_m = (-M) % 4
            if pad_m:
                wb_g = F.pad(wb_ord, (0, pad_m)).contiguous()
                ap_g = F.pad(act_pos, (0, 0, 0, pad_m)).contiguous()
                an_g = F.pad(act_neg, (0, 0, 0, pad_m)).contiguous()
            else:
                wb_g, ap_g, an_g = wb_ord.contiguous(), act_pos.contiguous(), act_neg.contiguous()
            rp_pos = F.grouped_mm(wb_g, ap_g, offs=e_offs).transpose(0, 1).reshape(n_b, E * I)
            rp_neg = F.grouped_mm(wb_g, an_g, offs=e_offs).transpose(0, 1).reshape(n_b, E * I)
        elif I % 8 == 0 and _grouped_mm_2d2d_bf16_fp32(dev):
            pad_m = (-M) % 8
            if pad_m:
                wb_g = F.pad(wb_ord, (0, pad_m)).contiguous()
                ap_g = F.pad(act_pos, (0, 0, 0, pad_m)).contiguous()
                an_g = F.pad(act_neg, (0, 0, 0, pad_m)).contiguous()
            else:
                wb_g, ap_g, an_g = wb_ord.contiguous(), act_pos.contiguous(), act_neg.contiguous()
            wb_hi = wb_g.bfloat16()
            wb_lo = (wb_g - wb_hi.float()).bfloat16()
            ap_hi = ap_g.bfloat16()
            ap_lo = (ap_g - ap_hi.float()).bfloat16()
            an_hi = an_g.bfloat16()
            an_lo = (an_g - an_hi.float()).bfloat16()
            rp_pos = (
                F.grouped_mm(wb_hi, ap_hi, offs=e_offs, out_dtype=torch.float32)
                + F.grouped_mm(wb_hi, ap_lo, offs=e_offs, out_dtype=torch.float32)
                + F.grouped_mm(wb_lo, ap_hi, offs=e_offs, out_dtype=torch.float32)
            ).transpose(0, 1).reshape(n_b, E * I)
            rp_neg = (
                F.grouped_mm(wb_hi, an_hi, offs=e_offs, out_dtype=torch.float32)
                + F.grouped_mm(wb_hi, an_lo, offs=e_offs, out_dtype=torch.float32)
                + F.grouped_mm(wb_lo, an_hi, offs=e_offs, out_dtype=torch.float32)
            ).transpose(0, 1).reshape(n_b, E * I)
        else:
            rp_pos_3d = torch.zeros(n_b, E, I, device=dev, dtype=torch.float32)
            rp_neg_3d = torch.zeros(n_b, E, I, device=dev, dtype=torch.float32)
            counts_list = e_counts.tolist()
            acc = 0
            active = []
            for e_i, c_i in enumerate(counts_list):
                if c_i > 0:
                    active.append((c_i, e_i, acc))
                acc += c_i
            active.sort()
            i0 = 0
            while i0 < len(active):
                c_min = active[i0][0]
                i1 = i0 + 1
                while i1 < len(active):
                    c_max = active[i1][0]
                    blk = i1 - i0 + 1
                    if c_max > max(c_min * 2, 8) or blk * c_max * (I + n_b) * 4 > 16 * 2**20:
                        break
                    i1 += 1
                grp = active[i0:i1]
                blk = len(grp)
                if blk == 1:
                    c_i, e_i, st_i = grp[0]
                    w_sl = wb_ord[:, st_i:st_i + c_i]
                    rp_pos_3d[:, e_i] = w_sl @ act_pos[st_i:st_i + c_i]
                    rp_neg_3d[:, e_i] = w_sl @ act_neg[st_i:st_i + c_i]
                else:
                    c_max = grp[-1][0]
                    e_ids = torch.tensor([g[1] for g in grp], dtype=torch.long, device=dev)
                    st_t = torch.tensor([g[2] for g in grp], dtype=torch.long, device=dev)[:, None]
                    c_t = torch.tensor([g[0] for g in grp], dtype=torch.long, device=dev)[:, None]
                    ar = torch.arange(c_max, device=dev)[None, :]
                    valid = ar < c_t
                    idx = (st_t + ar).clamp_max(M - 1)
                    w_pad = wb_ord[:, idx].permute(1, 0, 2) * valid[:, None, :]  # [blk, n_b, c_max]
                    rp_pos_3d[:, e_ids] = torch.bmm(w_pad, act_pos[idx]).transpose(0, 1)
                    rp_neg_3d[:, e_ids] = torch.bmm(w_pad, act_neg[idx]).transpose(0, 1)
                i0 = i1
            rp_pos = rp_pos_3d.reshape(n_b, E * I)
            rp_neg = rp_neg_3d.reshape(n_b, E * I)
    if sh_b is not None:
        sp_pos = wb @ sh_b.clamp_min(0)
        sp_neg = wb @ sh_b.clamp_max(0)
        return torch.cat([rp_pos, sp_pos], 1), torch.cat([rp_neg, sp_neg], 1)
    return rp_pos, rp_neg


def _prune_top(ids: torch.Tensor, vals: torch.Tensor, k: int = RANK) -> tuple[torch.Tensor, torch.Tensor]:
    """Prune ``(ids, vals)`` ``[N, C]`` to top ``k`` by ``|vals|`` on-device before D2H (no-op when ``C <= k``)."""
    if vals.shape[1] <= k:
        return ids, vals
    top = vals.abs().topk(k, dim=1).indices
    return ids.gather(1, top), vals.gather(1, top)


def acts_at(cap: dict, l: int, B: int, T: int) -> torch.Tensor:
    """``[B, T, f]``: layer ``l``'s activations at a batch's every position (a sparse layer's, dense)."""
    a = cap["a", l]
    return a if torch.is_tensor(a) else a[torch.arange(B * T, device=a.r.act.device)].view(B, T, -1)


def _attention_map_batch(model, i: int, x: torch.Tensor) -> layers.Attention:
    """Layer ``i``'s attention over a batch of documents ``x`` ``[B, T, d]`` (normalized input)."""
    T, dev, at = x.shape[1], x.device, attention(model.layers[i])
    spec = attention_to_spec(at, config=getattr(model, "config", None))
    tp = -(-T // 8) * 8
    mask = torch.full((T, tp), float("-inf"), device=dev).triu(1)
    if spec.sliding_window is not None:
        mask = mask.masked_fill(
            torch.arange(tp, device=dev)[None] <= torch.arange(T, device=dev)[:, None] - spec.sliding_window,
            float("-inf"),
        )
    rot = getattr(model, "rotary_emb", None)
    if rot is None:
        c = s = x.new_ones(1, T, 0)
    else:
        typed = "layer_type" in inspect.signature(rot.forward).parameters
        c, s = rot(x[:1], torch.arange(T, device=dev)[None], *((model.config.layer_types[i],) if typed else ()))
    return _attention_primal(spec, x, c[0, :, None], s[0, :, None], mask[None, None], 0, False)[1]


class OVSources(HeadSources):
    """The ``ov_neurons/sources`` tables (``17_firings.py --parts ov``): what drives each OV neuron pole at its first
    ``N_CONTEXTS`` top firings (``neuron_lens.ov_neurons``), through its two inputs.

    - **Value** (``v``): with the pattern, the norms' scales and its gate held, the activation is its channel of the head's
      mixed values, linear in the residual at every position the head attends to, as a head's value is (``HeadSources``),
      along the OV neuron's own channel; a Gated DeltaNet's through ``A`` and the convolution, SiLU's ratio held.
    - **Gate** (``g``): the gate's pre-activation at the firing's position (gated attention: ``q_proj``'s gate half,
      Olmicro's ``attn_gate``; DeltaNet: ``z``), linear in the residual there; exact for it, to first order for the gate.

    Each read is one row of the residual entering the layer, weighted by position, so a document's firings split
    together, in one pass over the layers upstream (``split_rows``); a source's part in each upstream head is also kept by
    OV neuron (``driven_ov``), as the MLP neurons' and heads' tables keep it.

    **Looked at**, at every top firing (the documents holding the first ``N_CONTEXTS`` are nearly all of them): the
    position whose residual gives the largest part of the channel's mixed value, ``w_v[s] · (r_v · y_s)`` (the value's
    shares, which sum to 1), past the document's first (a sink's, as a head's ``src_pos``); the firing's own position
    when the channel carries its own token (DeltaNet's ``β (k·q) v_t`` term, the convolution's window). A head's
    ``src_pos`` is where its pattern peaks; an OV neuron's weighs the pattern by what each position's value puts
    on its channel.

    **Read through** (``driven_qk_*``, a DeltaNet layer's, in a model with QK neurons): each firing split exactly
    over its key head's QK neurons, ``q̂_{t,c} S_t[c, j] gate_j`` (``neuron_lens.qk_neurons``), each in the pole
    its query's sign gives: which slots the activation came from. A softmax layer's in a model with K and Q neurons
    (``driven_k_*``, ``driven_q_*``): each firing's first-order parts by its head's Q neurons and its key-value head's K
    neurons (``kq_neurons.ov_drivers``), signed toward the firing and over the positive parts' sum, a Q neuron in the pole
    its query's sign gives, a K neuron's split over the keys where each pole is active; the mean query's part, which no
    Q neuron carries, is ``driven_q_mean_share``."""
    channels = ("v", "g")
    what = "OV neuron"

    def __init__(self, stack, dev, positions: int, layers: list[int], flow=None):
        self.setup(stack, dev, positions, flow=flow)
        self.layers = layers
        self.channels = ("v",) if all(ov_neurons.fitted(MODEL, l) for l in layers) else ("v", "g")
        self.W = W = self.flow.ov_width
        self.QW = qk_neurons.width(MODEL)  # 0 without QK neurons
        self.qk_layers = set(qk_neurons.layers(MODEL))
        self.by_qk = defaultdict(list)  # per layer: (rows, QK neuron pole ids, shares)
        self.kq = kq_neurons.built(MODEL)
        self.kq_layers = set(kq_neurons.layers(MODEL)) if self.kq else set()
        self.KW, self.NQ = (kq_neurons.width(MODEL, "k"), kq_neurons.width(MODEL, "q")) if self.kq else (0, 0)
        self.by_k, self.by_q = defaultdict(list), defaultdict(list)  # per layer: (rows, K or Q neuron pole ids, shares)
        self.q_mean = torch.zeros(self.L * 2 * W, device=dev)  # per row: the mean query's share, summed over its firings
        self.bases = {}
        plans = []
        for l in layers:  # every top firing, with its rank (the first N_CONTEXTS are split into sources), on the grid
            t = pq.read_table(neuron_table("acts", l, site="ov"), columns=["top_doc", "top_pos", "top_val"])
            r, k = (column(t, "top_val") > 0).nonzero(as_tuple=True)
            row = ov_neurons.grid_rows(MODEL, l)[r] + l * 2 * W
            plans.append((column(t, "top_doc").long()[r, k], column(t, "top_pos").long()[r, k], row, k))
        doc, pos, row, rank = (torch.cat(x) for x in zip(*plans))
        order = doc.argsort(stable=True)
        self.doc, self.pos, self.row, self.rank = doc[order], pos[order], row[order], rank[order]
        self.accumulators(2 * W)
        self.src_pos = torch.full((self.L * 2 * W, TOP), -1, dtype=torch.int32)
        self.src_share = torch.full((self.L * 2 * W, TOP), float("nan"))
        self.v_pos = torch.zeros(self.L * 2 * W, device=dev)  # DeltaNet: top firings with dominant SiLU(conv(v)) > 0
        self.v_tot = torch.zeros(self.L * 2 * W, device=dev)  # DeltaNet: top firings counted per row
        self.looked = torch.zeros(self.L, 4, device=dev)  # per layer: firings, at their own position, 1-3 back, shares' sum
        self.docs, self.buf = None, []
        self.sc = torch.cat([torch.ones(1, device=dev), self.flow.scalars.cumprod(0)])  # [L + 1]: the scalars' products up to a layer

    def prepare(self, m: int, bs: list[int], cap: dict):
        """What layer ``m``'s reads share over a batch's documents ``bs``: a DeltaNet layer's unrolled mixing
        (``kq_neurons.attend_bgdn`` if bilinear, else ``qk_neurons.unrolled``), a softmax layer's attention and its
        K and Q neurons where the model has them (``attend``), else nothing."""
        lay = self.flow.layers[m]
        g = geometry.layout(MODEL)[m]
        if g.deltanet:
            la = anatomy.module(lay, anatomy.parts(lay).mixer)
            y_m = cap["y", m]
            y_b = y_m if (len(bs) == y_m.shape[0] and bs[0] == 0 and bs[-1] == len(bs) - 1) else y_m[bs]
            xn = _normed(_input_norm(lay), y_b)[0]
            return kq_neurons.attend_bgdn(la, xn) if g.bilinear else qk_neurons.unrolled(la, xn)
        if m in self.kq_layers:
            return self.attend(m, bs, cap)
        if m in getattr(self, "qk_layers", ()):
            y_m = cap["y", m]
            y_b = y_m if (len(bs) == y_m.shape[0] and bs[0] == 0 and bs[-1] == len(bs) - 1) else y_m[bs]
            xn = _normed(_input_norm(lay), y_b)[0]
            return qk_neurons.tga_attend(attention(lay), xn)
        return None

    def attend(self, m: int, bs: list[int], cap: dict) -> kq_neurons.State:
        """``kq_neurons.attend`` over a batch's documents ``bs`` at softmax layer ``m``."""
        if m not in self.bases:
            self.bases[m] = kq_neurons.basis(MODEL, m, self.dev)
        lay = self.flow.layers[m]
        ov_b = self.flow.ov_bases.get(m)
        y_m = cap["y", m]
        y_b = y_m if (len(bs) == y_m.shape[0] and bs[0] == 0 and bs[-1] == len(bs) - 1) else y_m[bs]
        xn = _normed(_input_norm(lay), y_b)[0]
        cos, sin = kq_neurons.rope_tables(self.stack, m, xn)
        return kq_neurons.attend(attention(lay), xn, self.bases[m], ov_basis=ov_b, cos=cos, sin=sin)

    def groups(self, m: int, bs: list[int], at: torch.Tensor, fb: torch.Tensor, cap: dict, lens: list[int]):
        """Layer ``m``'s firings ``at`` (documents ``fb[at]``, among the batch's ``bs``) as ``run`` reads them: the
        batch's documents at once, ``(bi [F], firings, y [B, T, d], inv [B, T, 1])``, each firing's document's index in
        ``bs``, its firings, the residual entering the mixer and the norm's scale."""
        if not len(at):
            return
        y_m = cap["y", m]
        if len(bs) == y_m.shape[0] and bs[0] == 0 and bs[-1] == len(bs) - 1:
            yield fb[at], at, y_m, self.input_scale(y_m, m)
        else:
            b = torch.tensor(bs, device=self.dev)
            y = y_m[b]
            yield torch.searchsorted(b, fb[at]), at, y, self.input_scale(y, m)

    def doc_reads(self, m: int, prep, bi: int | torch.Tensor, j: torch.Tensor, t: torch.Tensor,
                  y: torch.Tensor, inv: torch.Tensor) -> dict:
        """``neuron_reads`` at a batch's (``bi`` ``[F]``, ``y`` ``[B, T, d]``) or one document's (``bi: int``,
        ``y`` ``[T, d]``) firings among ``prepare``'s documents."""
        delta = geometry.layout(MODEL)[m].deltanet
        un = prep.un if isinstance(prep, kq_neurons.DeltaKQState) else prep
        if y.dim() == 2:
            T = y.shape[0]
            state = (prep.p[bi, :, :T, :T], prep.o[bi, :T], None if prep.rv is None else prep.rv[bi, :T]) if isinstance(prep, kq_neurons.State) else None
            pattern = (un.A[bi], un.c[bi]) if delta else None
            return self.neuron_reads(m, j, t, y, inv, pattern=pattern, state=state)
        state = (prep.p, prep.o, prep.rv) if isinstance(prep, kq_neurons.State) else None
        pattern = (un.A, un.c) if delta else None
        return self.neuron_reads(m, j, t, y, inv, pattern=pattern, state=state, bi=bi)

    def look(self, m: int, prep, bi: int | torch.Tensor, rows: torch.Tensor, t: torch.Tensor, rank: torch.Tensor,
             reads: dict, y: torch.Tensor, *, keep_idx: torch.Tensor | None = None,
             doc_max_c: int | None = None, side_idx=None) -> tuple[torch.Tensor, torch.Tensor]:
        """At a batch's (``bi`` ``[F]``, ``y`` ``[B, T, d]``) or one document's (``bi: int``, ``y`` ``[T, d]``)
        firings (grid ``rows``, positions ``t``, ``rank`` among the row's top firings): what each looked at,
        ``(position, share)``, and the QK / K&Q neurons the firings split into sources read through."""
        r_v, w_v = reads["v"][:2]
        F_, dev = len(t), t.device
        if y.dim() == 2:
            y_b = y[None]
            bi_t = torch.zeros(F_, dtype=torch.long, device=dev)
            bi_prep = torch.full_like(t, bi) if isinstance(bi, int) else bi
        else:
            y_b = y
            bi_t = torch.full_like(t, bi) if isinstance(bi, int) else bi
            bi_prep = bi_t
        B_y, T, d_y = y_b.shape
        if F_ == 0:
            dots = r_v.new_empty(0, T)
        elif B_y == 1:
            dots = r_v @ y_b[0].T
        else:
            # Group r_v by doc into [B, max_c, d] and bmm against y_b^T once (zero copy of y_b).
            order = bi_t.argsort(stable=True)
            bi_s = bi_t[order]
            counts = torch.bincount(bi_s, minlength=B_y)
            starts_b = counts.cumsum(0) - counts
            pos_in_doc = torch.arange(F_, device=dev) - starts_b[bi_s]
            max_c = doc_max_c if doc_max_c is not None else int(counts.max())
            c_step = max(1, (32 * 2**20) // max(1, B_y * max(d_y, T)))
            y_t = y_b.transpose(1, 2)
            if max_c <= c_step:
                R_pad = r_v.new_zeros(B_y, max_c, d_y)
                R_pad[bi_s, pos_in_doc] = r_v[order]
                D_pad = torch.bmm(R_pad, y_t)  # [B, max_c, T]
                dots = torch.empty(F_, T, device=dev, dtype=r_v.dtype)
                dots[order] = D_pad[bi_s, pos_in_doc]
            else:
                dots = torch.empty(F_, T, device=dev, dtype=r_v.dtype)
                for c0 in range(0, max_c, c_step):
                    c1 = min(c0 + c_step, max_c)
                    m_c = (pos_in_doc >= c0) & (pos_in_doc < c1)
                    R_pad = r_v.new_zeros(B_y, c1 - c0, d_y)
                    b_c, p_c, o_c = bi_s[m_c], pos_in_doc[m_c] - c0, order[m_c]
                    R_pad[b_c, p_c] = r_v[o_c]
                    D_pad = torch.bmm(R_pad, y_t)
                    dots[o_c] = D_pad[b_c, p_c]
        part = w_v * dots  # [F, T]: each position's share of the channel's mixed value
        part = part.masked_fill(torch.arange(T, device=dev)[None] > t[:, None], -torch.inf)
        part[:, 0] = torch.where(t > 0, -torch.inf, part[:, 0])  # past the first, as a head's
        at = part.argmax(1)
        sh = part.gather(1, at[:, None])[:, 0]
        back = t - at
        self.looked[m] += torch.stack([torch.ones_like(back), back == 0, (back > 0) & (back <= 3), sh], 1).float().sum(0)
        if "v_pos" in reads:
            self.v_pos.index_add_(0, rows, reads["v_pos"])
            self.v_tot.index_add_(0, rows, torch.ones_like(reads["v_pos"]))
        if prep is not None:
            if keep_idx is not None:
                if len(keep_idx):
                    self.read_into(m, prep, bi_prep[keep_idx], t[keep_idx], rows[keep_idx])
            else:
                keep = rank < N_CONTEXTS
                if keep.any():
                    self.read_into(m, prep, bi_prep[keep], t[keep], rows[keep])
        return at, sh

    def read_into(self, m: int, prep, bi: torch.Tensor, t: torch.Tensor, rows: torch.Tensor) -> None:
        """Layer ``m``'s firings (documents ``bi`` among ``prepare``'s, positions ``t``, grid ``rows``) split over the units
        they read through: an unsplit DeltaNet layer's QK neurons exactly, a bilinear DeltaNet layer's K and Q neurons
        exactly, or a softmax layer's K and Q neurons to first order."""
        a, dev, F_ = rows % self.W, rows.device, len(rows)
        chunk = 1024
        if isinstance(prep, kq_neurons.DeltaKQState):
            dv, dk = prep.un.u.shape[-1], prep.un.dk
            v, ch = a // dv, a % dv
            h = v // prep.rep
            if F_ <= chunk:
                qp, kp = kq_neurons.bgdn_ov_drivers(prep, bi, t, v, ch)  # [F, dk], [F, 2, dk]
            else:
                qps, kps = zip(*(kq_neurons.bgdn_ov_drivers(prep, bi[s:s + chunk], t[s:s + chunk], v[s:s + chunk], ch[s:s + chunk])
                                 for s in range(0, F_, chunk)))
                qp, kp = torch.cat(qps), torch.cat(kps)
            tot = qp.sum(1, keepdim=True)
            den = torch.where(tot.abs() > 1e-30, tot, torch.ones_like(tot))
            units = torch.arange(dk, device=dev)
            iq = m * 2 * self.NQ + (h * dk)[:, None] + units + self.NQ * (prep.Q[bi, t, h] < 0)
            ik = m * 2 * self.KW + (h * dk)[:, None] + units
            self.buf.append((self.by_q[m], rows, *_prune_top(iq, qp / den)))
            self.buf.append((self.by_k[m], rows, *_prune_top(torch.cat([ik, ik + self.KW], 1), kp.flatten(1) / den)))
            return
        if isinstance(prep, qk_neurons.Unrolled) or m in getattr(self, "qk_layers", ()):
            if F_ <= chunk:
                terms = qk_neurons.ov_split(prep, bi, t, a)  # [F, dk]
            else:
                terms = torch.cat([qk_neurons.ov_split(prep, bi[s:s + chunk], t[s:s + chunk], a[s:s + chunk])
                                   for s in range(0, F_, chunk)])
            if isinstance(prep, qk_neurons.Unrolled):
                share = terms / terms.sum(1, keepdim=True)
                n = (a // prep.u.shape[-1] // prep.rep * prep.dk)[:, None] + torch.arange(prep.dk, device=dev)
                qs = prep.q[bi[:, None], t[:, None], n]
            else:
                hd = prep.o.shape[-1]
                h, ch = a // hd, a % hd
                sgn = torch.where(prep.o[bi, t, h, ch] < 0, -1.0, 1.0)[:, None]
                ts = terms * sgn
                share = ts / ts.clamp_min(0).sum(1, keepdim=True).clamp_min(1e-30)
                dk = prep.k.shape[-1]
                n = (h // prep.rep * dk)[:, None] + torch.arange(dk, device=dev)
                qs = prep.q[bi, t, h]
            self.buf.append((self.by_qk[m], rows, *_prune_top(m * 2 * self.QW + n + self.QW * (qs < 0), share)))
            return
        hd = prep.o.shape[-1]
        h, ch = a // hd, a % hd
        if F_ <= chunk:
            qp, kp, q_mean, k_mean = kq_neurons.ov_drivers(prep, bi, t, h, ch, return_k_mean=True)  # [F, hd], [F, 2, hd], [F], [F]
        else:
            parts = [kq_neurons.ov_drivers(prep, bi[s:s + chunk], t[s:s + chunk], h[s:s + chunk], ch[s:s + chunk], return_k_mean=True)
                     for s in range(0, F_, chunk)]
            qp, kp, q_mean, k_mean = (torch.cat(x) for x in zip(*parts))
        sgn = torch.where(prep.o[bi, t, h, ch] < 0, -1.0, 1.0)[:, None]  # toward the firing (σ > 0)
        qs, ks = qp * sgn, kp.flatten(1) * sgn
        mean = q_mean * sgn[:, 0]  # the mean query's first-order part (no Q neuron carries ν)
        km = k_mean * sgn[:, 0]  # rotated mean-key term under RoPE (zero under NoPE)
        dq = (qs.clamp_min(0).sum(1) + mean.clamp_min(0)).clamp_min(1e-30)
        dk = (ks.clamp_min(0).sum(1) + km.clamp_min(0)).clamp_min(1e-30)
        units = torch.arange(hd, device=dev)
        iq = m * 2 * self.NQ + (h * hd)[:, None] + units + self.NQ * (prep.Q[bi, t, h] < 0)
        ik = m * 2 * self.KW + (h // prep.rep * hd)[:, None] + units
        self.buf.append((self.by_q[m], rows, *_prune_top(iq, qs / dq[:, None])))
        self.buf.append((self.by_k[m], rows, *_prune_top(torch.cat([ik, ik + self.KW], 1), ks / dk[:, None])))
        self.q_mean.index_add_(0, rows, mean / dq)

    def flush(self) -> None:
        """Move a batch's lists to the host, one transfer each."""
        for lists, rows, ids, vals in self.buf:
            lists.append((rows.to(torch.int32).cpu(), ids.int().cpu(), vals.float().cpu()))
        self.buf = []

    def neuron_reads(self, M: int, j: torch.Tensor, t: torch.Tensor, y: torch.Tensor, inv: torch.Tensor,
                     pattern: tuple[torch.Tensor, torch.Tensor] | None = None,
                     state: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
                     bi: int | torch.Tensor | None = None) -> dict:
        """Layer ``M``'s OV neuron poles ``j`` (rows of the grid) firing at positions ``t`` of documents ``bi`` (or a
        single document when ``y`` is ``[T, d]``), ``y`` ``[B, T, d]`` (or ``[T, d]``) the residual entering the mixer
        and ``inv`` ``[B, T, 1]`` (or ``[T, 1]``) its norm's scale: per channel ``(r [F, d], w [F, T], own [F],
        wt [F])``, each firing's read row, its weight at each position, the read's own constant and what its parts over
        the sources sum to: 1 for the value (a share of the channel's mixed value, which a firing makes large), the
        pre-activation's size for the gate (its parts signed by it). A gated attention fires with its gate near ``σ(0)``
        often enough (some percent of top firings) that shares of the gate itself would be ratios of near-zero
        numbers."""
        flow, lay, g = self.flow, self.flow.layers[M], geometry.layout(MODEL)[M]
        n, F_ = j % self.W, len(j)
        if y.dim() == 2:
            y = y[None]
            inv = inv[None]
            bi = torch.zeros(F_, dtype=torch.long, device=self.dev)
            if pattern is not None and pattern[0].dim() == 3:
                pattern = (pattern[0][None], pattern[1][None])
            if state is not None and state[0].dim() == 3:
                state = (state[0][None], state[1][None], None if state[2] is None else state[2][None])
        elif bi is None:
            bi = torch.zeros(F_, dtype=torch.long, device=self.dev)
        elif isinstance(bi, int):
            bi = torch.full((F_,), bi, dtype=torch.long, device=self.dev)
        B, T = y.shape[:2]
        inv_b = inv[bi, :T, 0]  # [F, T]
        ln = _input_norm(lay)
        gamma = 1.0 if ln is None else norm_weight(ln).float()
        beta = None if ln is None or getattr(ln, "bias", None) is None else ln.bias.float()

        def back(rows):  # projection rows as reads of the residual (centred, where the norm centres)
            r = rows.float() * gamma
            return r - r.mean(-1, keepdim=True) if flow.centred else r
        mix = anatomy.module(lay, anatomy.parts(lay).mixer)
        zero = torch.zeros(F_, device=self.dev)
        if g.deltanet:
            dv = g.head_dim
            if pattern is None:
                d = layers.delta_pattern(mix, _normed(ln, y)[0], need_gate=False)
                A_all, c_all = d.A, d.c
            else:
                A_all, c_all = pattern
            h, col = n // dv, 2 * mix.key_dim + n  # the value's channel of the convolution
            c = c_all[bi, :T, col]  # [F, T]
            sv = torch.sigmoid(c)  # SiLU's ratio, held
            A = A_all[bi, h, t, :T]  # [F, T]
            v_sig = sv * c  # [F, T]: SiLU(c)
            o = (A * v_sig).sum(1)
            score = (A * v_sig) * torch.where(o < 0, -1.0, 1.0)[:, None]
            score = score.masked_fill(torch.arange(T, device=self.dev)[None] > t[:, None], -torch.inf)
            score[:, 0] = torch.where(t > 0, -torch.inf, score[:, 0])
            s_dom = score.argmax(1, keepdim=True)
            v_pos = (v_sig.gather(1, s_dom)[:, 0] > 0).float()
            coef = _conv_t((A * sv).T[None], mix.conv1d.weight.squeeze(1)[col].float())[0].T
            parts = delta_parts(mix)
            r_v, w_v, own_v = back(parts.qkv[col]), coef * inv_b / o[:, None], zero
            r_g, own_g = back(parts.z[n]), zero
        else:
            hd = g.head_dim
            at = attention(lay)
            h, ch = n // hd, n % hd
            grp = getattr(at, "num_key_value_groups", 1)
            kv = h // grp
            gp = gate_proj(at)  # the gate's own projection (Olmicro), or q_proj's gate rows (Qwen3.5); None if ungated
            qkv_mod = getattr(at, "query_key_value", None)
            v_mod = None if qkv_mod is not None else (getattr(at, "v_proj", None) or at.k_proj)
            own = lambda mod, i, W: (zero if mod is None or mod.bias is None else mod.bias.float()[i]) + (
                zero if beta is None else W.float() @ beta)
            if M in self.flow.ov_bases:
                bov = self.flow.ov_bases[M]
                if state is not None:
                    p_all, o_all, rv_all = state
                    p = p_all[bi, h, t, :T]
                    o = o_all[bi, t, h, ch]
                    rv = 1.0 if rv_all is None else rv_all[bi, :T, kv, 0]
                else:
                    w_row = bov["W"][h, ch]  # [F, hd]
                    xn = _normed(ln, y)[0]
                    m = _attention_map_batch(self.stack, M, xn)
                    bhk = bi * g.kv_heads + kv
                    p = m.p[bhk, (h % grp) * T + t, :T]
                    if hasattr(m, "vn"):
                        vn_b = m.vn
                    else:
                        if qkv_mod is not None:
                            v_lin = torch.nn.functional.linear(
                                xn.float(), qkv_mod.weight.float(),
                                None if qkv_mod.bias is None else qkv_mod.bias.float(),
                            ).view(B, T, g.kv_heads, 3, hd)[:, :, :, 2]
                        else:
                            v_lin = torch.nn.functional.linear(
                                xn.float(), v_mod.weight.float(),
                                None if v_mod.bias is None else v_mod.bias.float(),
                            ).view(B, T, g.kv_heads, hd)
                        vn_mod = getattr(at, "v_norm", None)
                        vn_b = (_normed(vn_mod, v_lin)[0] if vn_mod is not None else v_lin).permute(0, 2, 1, 3).reshape(B * g.kv_heads, T, hd)
                    o_raw = torch.empty(F_, hd, device=self.dev, dtype=p.dtype)
                    for s in range(0, F_, 256):
                        e = min(s + 256, F_)
                        o_raw[s:e] = torch.einsum("ft,ftd->fd", p[s:e], vn_b[bhk[s:e], :T])
                    o = (w_row * (o_raw - bov["mu"][h])).sum(-1)
                    rv = 1.0 if m.rv is None else m.rv.view(B, T, g.kv_heads, 1)[bi, :T, kv, 0]
                syn_cache = getattr(self, "_ov_syn_cache", None)
                if syn_cache is None:
                    syn_cache = {}
                    self._ov_syn_cache = syn_cache
                cached = syn_cache.get(M)
                if cached is None:
                    if qkv_mod is not None:
                        Wv_all = qkv_mod.weight.view(g.kv_heads, 3, hd, -1)[:, 2].float()  # [G, hd, d]
                        vb_all = None if qkv_mod.bias is None else qkv_mod.bias.view(g.kv_heads, 3, hd)[:, 2].float()
                    else:
                        Wv_all = v_mod.weight.view(g.kv_heads, hd, -1).float()  # [G, hd, d]
                        vb_all = None if v_mod.bias is None else v_mod.bias.view(g.kv_heads, hd).float()
                    W_g = bov["W"].view(g.kv_heads, grp, hd, hd)
                    Wv_basis = torch.einsum("grck,gkd->grcd", W_g, Wv_all).reshape(g.q_heads * hd, -1)
                    v_bias_all = (torch.zeros(g.q_heads * hd, device=self.dev) if vb_all is None
                                  else torch.einsum("grck,gk->grc", W_g, vb_all).reshape(-1))
                    mu_term_all = -(bov["W"] * bov["mu"][:, None, :]).sum(-1).reshape(-1)
                    own_num_all = mu_term_all + v_bias_all + (0.0 if beta is None else Wv_basis @ beta)
                    r_v_all = back(Wv_basis)
                    if flow.cast and len(self.layers) * r_v_all.numel() * 4 > 2**30:
                        r_v_all = r_v_all.cpu()
                    cached = (r_v_all, own_num_all)
                    syn_cache[M] = cached
                r_v_all, own_num_all = cached
                r_v = r_v_all[n] if r_v_all.device == n.device else r_v_all[n.cpu()].to(self.dev, non_blocking=True)
                own_v = own_num_all[n] / o
                w_v = p * rv * inv_b / o[:, None]
                return {"v": (r_v, w_v, own_v, torch.ones(F_, device=self.dev))}
            if state is not None:
                p_all, o_all, rv_all = state
                p = p_all[bi, h, t, :T]
                o = o_all[bi, t, h, ch]
                rv = 1.0 if rv_all is None else rv_all[bi, :T, kv, 0]
                Wv = v_mod.weight[kv * hd + ch]
                Wg = at.q_proj.weight[(2 * h + 1) * hd + ch] if gp is None else gp.weight[h * hd + ch]
            else:
                xn = _normed(ln, y)[0]
                m = _attention_map_batch(self.stack, M, xn)
                bhk = bi * g.kv_heads + kv
                p = m.p[bhk, (h % grp) * T + t, :T]  # [F, T]
                if hasattr(m, "vn"):
                    o = (p * m.vn[bhk, :T, ch]).sum(1)
                elif m.o is not None:
                    o = m.o.view(B, T, g.q_heads, hd)[bi, t, h, ch].float()
                else:
                    v_lin = torch.nn.functional.linear(
                        xn.float(), v_mod.weight.float(),
                        None if v_mod.bias is None else v_mod.bias.float(),
                    ).view(B, T, g.kv_heads, hd)
                    vn_mod = getattr(at, "v_norm", None)
                    vn_b = (_normed(vn_mod, v_lin)[0] if vn_mod is not None else v_lin).permute(0, 2, 1, 3).reshape(B * g.kv_heads, T, hd)
                    o = (p * vn_b[bhk, :T, ch]).sum(1)
                rv = 1.0 if m.rv is None else m.rv.view(B, T, g.kv_heads, 1)[bi, :T, kv, 0]
                Wv = (m.wk if m.wv is None else m.wv)[kv * hd + ch]
                Wg = m.wq[(2 * h + 1) * hd + ch] if m.gate_in_q else m.w_gate[h * hd + ch]
            r_v, w_v, own_v = back(Wv), p * rv * inv_b / o[:, None], own(v_mod, kv * hd + ch, Wv) / o
            r_g, own_g = back(Wg), (own(at.q_proj, (2 * h + 1) * hd + ch, Wg) if gp is None else own(gp, h * hd + ch, Wg))
        inv_t = inv[bi, t, 0]
        pre = (r_g * y[bi, t]).sum(-1) * inv_t + own_g  # the gate's pre-activation
        sg = torch.where(pre < 0, -1.0, 1.0)
        return {"v": (r_v, w_v, own_v, torch.ones(F_, device=self.dev)),
                "g": (r_g, (t[:, None], (inv_t * sg)[:, None]), own_g * sg, pre.abs()),
                **({"v_pos": v_pos} if g.deltanet else {})}

    def split_rows(self, cap: dict, Ms: torch.Tensor, r: torch.Tensor, db: torch.Tensor,
                   fw: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                   dense: tuple[torch.Tensor, torch.Tensor] | None = None,
                   sparse: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
                   *, cpu_meta: dict | None = None, ragged: dict | None = None) -> dict:
        """A batch's read rows ``r`` ``[F, d]`` of the residual entering their layers ``Ms`` (sorted), weighted over their
        document's (``db``, in the batch) positions either densely (``dense = (idx, w [Fd, T])``, e.g. OV values) or
        sparsely (``sparse = (idx, pos [Fs, K], wt [Fs, K])``, e.g. 1-hot OV gates / K&Q neurons, or 4-tap QK neurons):
        ``emb``, ``const``, ``mlp`` ``[F]`` and ``heads`` ``[F, L·H]``, ``ntop`` and ``atop`` ``(ids, parts)`` ``[F, RANK]``,
        and ``with`` ``(ids, lift)`` ``[F', RANK_WITH]``. Optional ``ragged`` merges ``HeadSources.prepare_batch`` into
        the same layer-outer sweep so ``cap['z', l]``, ``cap['a', l]`` and ``layer_write(l)`` are loaded once."""
        flow, dev, f, P, H, W, sc = self.flow, self.dev, self.f, self.P, self.H, self.W, self.sc
        is_bar = flow.bar
        F_, (B, T, d_cap) = len(Ms), cap["emb"].shape
        step = max(1, ROWS // f)
        out = {"emb": torch.zeros(F_, device=dev), "const": torch.zeros(F_, device=dev),
               "heads": torch.zeros(F_, self.L * H, device=dev), "mlp": torch.zeros(F_, device=dev)}
        nid, nval = torch.full((F_, RANK), -1, device=dev), torch.zeros(F_, RANK, device=dev)
        aid, aval = torch.full((F_, RANK), -1, device=dev), torch.zeros(F_, RANK, device=dev)
        Mw, dw, tw = fw
        wid, wl = torch.full((len(Mw), RANK_WITH), -1, device=dev), torch.zeros(len(Mw), RANK_WITH, device=dev)

        rw_a_all = None
        if is_bar:
            max_src = max((cap["rw_a", mv].shape[-1] for mv in range(1, self.L) if ("rw_a", mv) in cap), default=1)
            rw_a_all = torch.ones(self.L, B, T, max_src, device=dev)
            for mv in range(1, self.L):
                if ("rw_a", mv) in cap:
                    rw_m = cap["rw_a", mv]
                    rw_a_all[mv, :, :, :rw_m.shape[-1]] = rw_m

        def bar_rw_dense(Ms_sub, db_sub, slot: int, od: int = 0) -> torch.Tensor:
            """``[len(Ms_sub) - od, T]`` BAR router weights at ``slot`` for dense rows ``od:``."""
            return rw_a_all[Ms_sub[od:], db_sub[od:], :, slot]

        def bar_rw_sparse(Ms_sub, db_sub, pos_sub, slot: int, os_: int = 0) -> torch.Tensor:
            """``[len(Ms_sub) - os_, Ks]`` BAR router weights at ``slot`` for sparse rows ``os_:``."""
            return rw_a_all[Ms_sub[os_:][:, None], db_sub[os_:][:, None], pos_sub[os_:], slot]

        if dense is not None:
            d_idx, w_d = dense
            Ms_d, r_d, db_d = Ms[d_idx], r[d_idx], db[d_idx]
            Fd = len(d_idx)
            db_d_cpu = cpu_meta["db_d_cpu"] if (cpu_meta is not None and "db_d_cpu" in cpu_meta) else db_d.cpu()
            order_cpu = db_d_cpu.argsort(stable=True)
            ends = torch.bincount(db_d_cpu, minlength=B).cumsum(0).tolist()
            listed = order_cpu.tolist()
            order_dev = order_cpu.to(dev)
            by_doc = [(listed[a:z], order_dev[a:z]) for a, z in zip([0, *ends[:-1]], ends)]

            def pack_d(s: int, e: int, w_use=w_d, off: int = 0):
                """Precompute the per-span bmm/matmul packing plan once for reuse across z+/z- and Ap/An."""
                n_rows = e - s
                if n_rows == 0:
                    return (0, n_rows)
                spans = []
                max_c = 0
                for b, (rows_b, i_b) in enumerate(by_doc):
                    lo, hi = bisect.bisect_left(rows_b, s), bisect.bisect_left(rows_b, e)
                    if lo < hi:
                        spans.append((b, rows_b[lo:hi], i_b[lo:hi]))
                        if hi - lo > max_c:
                            max_c = hi - lo
                if len(spans) > 4 and B * max_c <= 4 * n_rows + 256:
                    W_pad = torch.zeros(B, max_c, T, device=dev)
                    dst_l, sb_l, sk_l = [], [], []
                    for b, rb_slice, idx_b in spans:
                        c = len(rb_slice)
                        W_pad[b, :c] = w_use[idx_b - off]
                        dst_l.extend(x - s for x in rb_slice)
                        sb_l.extend([b] * c)
                        sk_l.extend(range(c))
                    packed_idx = torch.tensor([dst_l, sb_l, sk_l], dtype=torch.long, device=dev)
                    return (1, n_rows, W_pad, packed_idx[0], packed_idx[1], packed_idx[2])
                return (2, n_rows, [(b, idx_b - s, w_use[idx_b - off]) for b, _, idx_b in spans])

            def apply_d(plan, X: torch.Tensor) -> torch.Tensor:
                kind = plan[0]
                if kind == 0:
                    return X.new_empty(0, X.shape[-1])
                if kind == 1:
                    _, n_rows, W_pad, dst_r, src_b, src_k = plan
                    Y_pad = torch.bmm(W_pad, X)  # [B, max_c, C] (zero copy of X!)
                    y = torch.empty(n_rows, X.shape[-1], device=dev)
                    y[dst_r] = Y_pad[src_b, src_k]
                    return y
                _, n_rows, span_w = plan
                y = torch.empty(n_rows, X.shape[-1], device=dev)
                for b, dst_b, wb in span_w:
                    y[dst_b] = wb @ X[b]
                return y

            if is_bar:
                w_d_emb = w_d * bar_rw_dense(Ms_d, db_d, 0, 0)
                out["emb"][d_idx] = (r_d * apply_d(pack_d(0, Fd, w_d_emb, 0), cap["emb"])).sum(-1)
            else:
                out["emb"][d_idx] = (r_d * apply_d(pack_d(0, Fd), cap["emb"])).sum(-1) * sc[Ms_d]
            out["const"][d_idx] = (r_d * flow.bias_in[Ms_d]).sum(-1) * w_d.sum(-1)

        sparse_list = [] if sparse is None else ([sparse] if isinstance(sparse, tuple) else list(sparse))
        sparse_infos = []
        for s_idx, pos_s, wt_s in sparse_list:
            Ms_s, r_s, db_s = Ms[s_idx], r[s_idx], db[s_idx]
            Fs, Ks = pos_s.shape
            if Ks == 1:
                p0, w0 = pos_s[:, 0], wt_s[:, 0]
                emb_w = (w0 * bar_rw_sparse(Ms_s, db_s, pos_s, 0, 0)[:, 0]) if is_bar else (w0 * sc[Ms_s])
                out["emb"][s_idx] = (r_s * cap["emb"][db_s, p0]).sum(-1) * emb_w
                out["const"][s_idx] = (r_s * flow.bias_in[Ms_s]).sum(-1) * w0
            else:
                p0 = w0 = None
                wt_emb = (wt_s * bar_rw_sparse(Ms_s, db_s, pos_s, 0, 0)) if is_bar else wt_s
                emb_s = torch.zeros(Fs, device=dev)
                for tap in range(Ks):
                    emb_s += (r_s * cap["emb"][db_s, pos_s[:, tap]]).sum(-1) * wt_emb[:, tap]
                out["emb"][s_idx] = emb_s if is_bar else emb_s * sc[Ms_s]
                out["const"][s_idx] = (r_s * flow.bias_in[Ms_s]).sum(-1) * wt_s.sum(-1)
            sparse_infos.append((s_idx, pos_s, wt_s, Ms_s, r_s, db_s, Fs, Ks, p0, w0))

        # Optional ragged head-sources state merged into the same layer-outer sweep
        if ragged is not None:
            r_N_it = ragged["N_it"]
            r_it_M_py = ragged["it_M_py"]
            r_it_starts, r_it_ends = ragged["it_starts_py"], ragged["it_ends_py"]
            r_R, r_pos, r_doc = ragged["R_flat"], ragged["pos_flat"], ragged["doc_flat"]
            r_item, r_Mflat, r_it_M = ragged["item_flat"], ragged["M_flat"], ragged["it_M"]
            r_emb = torch.zeros(r_N_it, device=dev)
            r_et = (r_R * cap["emb"][r_doc, r_pos]).sum(-1)
            r_et = r_et * (rw_a_all[r_Mflat, r_doc, r_pos, 0] if is_bar else sc[r_Mflat])
            r_emb.index_add_(0, r_item, r_et)
            r_Rsum = torch.zeros(r_N_it, d_cap, device=dev).index_add_(0, r_item, r_R)
            r_const = (r_Rsum * flow.bias_in[r_it_M]).sum(-1)
            del r_Rsum, r_et
            r_mlp = torch.zeros(r_N_it, device=dev)
            r_heads = torch.zeros(r_N_it, self.L * H, device=dev)
            r_nid = torch.full((r_N_it, RANK), -1, dtype=torch.long, device=dev)
            r_nval = torch.zeros(r_N_it, RANK, device=dev)
            r_aid = torch.full((r_N_it, RANK), -1, dtype=torch.long, device=dev) if W else None
            r_aval = torch.zeros(r_N_it, RANK, device=dev) if W else None
        else:
            r_N_it = 0

        starts = [0, *flow.head_end[:-1]]
        f_arange = torch.arange(f, device=dev)
        if cpu_meta is not None:
            max_M = cpu_meta["max_M"]
            od_all = cpu_meta["od_all"]
            os_all_list = cpu_meta["os_all_list"]
            w0_all = cpu_meta["w0_all"]
        else:
            max_M = max(int(Ms.max()) if F_ else 0, int(Mw.max()) if len(Mw) else 0,
                        ragged["max_M"] if ragged is not None else 0)
            l_grid = torch.arange(max_M, device=dev)
            od_all = torch.searchsorted(Ms_d, l_grid, right=True).tolist() if dense is not None else None
            os_all_list = [torch.searchsorted(info[3], l_grid, right=True).tolist() for info in sparse_infos]
            w0_all = torch.searchsorted(Mw, l_grid, right=True).tolist()

        cached_d_plan = None  # (od, plan) reused across layers when not is_bar and od is unchanged
        for l in range(max_M):
            a0, a1 = starts[l], flow.head_end[l]
            slot_l = flow.bar_slot(l) if is_bar else -1
            od = od_all[l] if dense is not None else 0
            r_it0 = bisect.bisect_right(r_it_M_py, l) if ragged is not None else 0
            need_d_l = dense is not None and od < Fd
            need_s_l = any(os_all[l] < info[6] for info, os_all in zip(sparse_infos, os_all_list))
            need_r_l = ragged is not None and r_it0 < r_N_it

            w_d_l = None
            if is_bar and need_d_l:
                w_d_l = w_d[od:] * bar_rw_dense(Ms_d, db_d, slot_l, od)
            w_s_l_list = [
                (info[2][os_all[l]:] * bar_rw_sparse(info[3], info[5], info[1], slot_l, os_all[l]))
                if (is_bar and os_all[l] < info[6]) else None
                for info, os_all in zip(sparse_infos, os_all_list)
            ]

            plan_z = None
            if need_d_l or need_s_l or need_r_l:
                w_h = flow.all_heads[:, a0:a1]
                z = cap["z", l] * (cap["attn", l][..., None] if ("attn", l) in cap else 1)
                has_ov_l = bool(W and ov_neurons.has_ov(MODEL, l))
                ids_ov = (l * 2 * W + torch.arange(a1 - a0, device=dev)) if has_ov_l else None
                if need_d_l:
                    kd = flow.attn_gains[l] if is_bar else (sc[Ms_d[od:]] / sc[l])[:, None]
                    rw = (r_d[od:] @ w_h) * kd
                    if is_bar:
                        plan_z = pack_d(od, Fd, w_d_l, od)
                    elif cached_d_plan is not None and cached_d_plan[0] == od:
                        plan_z = cached_d_plan[1]
                    else:
                        plan_z = pack_d(od, Fd, w_d, 0)
                        cached_d_plan = (od, plan_z)
                    pp, pn = rw * apply_d(plan_z, z.clamp_min(0)), rw * apply_d(plan_z, z.clamp_max(0))
                    di = d_idx[od:]
                    out["heads"][di] = out["heads"][di].index_add(1, flow.head_of[a0:a1], pp + pn)
                    if has_ov_l:
                        aid[di], aval[di] = keep_top(aid[di], aval[di], torch.cat([ids_ov, ids_ov + W]), torch.cat([pp, pn], 1), RANK)
                    if l in flow.ov_mu_post1:
                        kd_s = kd if is_bar else kd[:, 0]
                        out["const"][di] += (r_d[od:] @ flow.ov_mu_post1[l]) * apply_d(plan_z, cap["attn", l][..., None])[:, 0] * kd_s
                for (s_idx, pos_s, wt_s, Ms_s, r_s, db_s, Fs, Ks, p0, w0), os_all, w_s_l in zip(sparse_infos, os_all_list, w_s_l_list):
                    os_ = os_all[l]
                    if os_ < Fs:
                        ks = flow.attn_gains[l] if is_bar else (sc[Ms_s[os_:]] / sc[l])[:, None]
                        rw = (r_s[os_:] @ w_h) * ks
                        si = s_idx[os_:]
                        if Ks == 1:
                            zt = z[db_s[os_:], p0[os_:]]
                            w0_use = w_s_l[:, 0] if is_bar else w0[os_:]
                            each = rw * (zt * w0_use[:, None])
                            out["heads"][si] = out["heads"][si].index_add(1, flow.head_of[a0:a1], each)
                            if has_ov_l:
                                ov_ids = ids_ov[None] + W * (zt < 0)
                                aid[si], aval[si] = keep_top(aid[si], aval[si], ov_ids, each, RANK)
                            if l in flow.ov_mu_post1:
                                ks_s = ks if is_bar else ks[:, 0]
                                out["const"][si] += (r_s[os_:] @ flow.ov_mu_post1[l]) * cap["attn", l][db_s[os_:], p0[os_:]] * w0_use * ks_s
                        else:
                            zp = torch.zeros_like(rw)
                            zn = torch.zeros_like(rw)
                            wt_use = w_s_l if is_bar else wt_s[os_:]
                            for tap in range(Ks):
                                zt = z[db_s[os_:], pos_s[os_:, tap]]
                                wt_t = wt_use[:, tap:tap + 1]
                                zp += wt_t * zt.clamp_min(0)
                                zn += wt_t * zt.clamp_max(0)
                            pp, pn = rw * zp, rw * zn
                            out["heads"][si] = out["heads"][si].index_add(1, flow.head_of[a0:a1], pp + pn)
                            if has_ov_l:
                                aid[si], aval[si] = keep_top(aid[si], aval[si], torch.cat([ids_ov, ids_ov + W]), torch.cat([pp, pn], 1), RANK)
                            if l in flow.ov_mu_post1:
                                att = cap["attn", l]
                                aw = sum(att[db_s[os_:], pos_s[os_:, tap]] * wt_use[:, tap] for tap in range(Ks))
                                ks_s = ks if is_bar else ks[:, 0]
                                out["const"][si] += (r_s[os_:] @ flow.ov_mu_post1[l]) * aw * ks_s
                if need_r_l:
                    C_l = a1 - a0
                    has_mu_l = l in flow.ov_mu_post1
                    h_it_step = max(1, (16 * 2**20) // max(1, C_l))
                    h_row_step = max(1, PIECE // max(1, C_l))
                    for ia in range(r_it0, r_N_it, h_it_step):
                        ib = min(ia + h_it_step, r_N_it)
                        ra, rb = r_it_starts[ia], r_it_ends[ib - 1]
                        n_it = ib - ia
                        if has_ov_l:
                            ov_p = torch.zeros(n_it, C_l, device=dev)
                            ov_n = torch.zeros(n_it, C_l, device=dev)
                        else:
                            h_buf = torch.zeros(n_it, C_l, device=dev)
                        for s in range(ra, rb, h_row_step):
                            e = min(s + h_row_step, rb)
                            loc_it = r_item[s:e] - ia
                            ds_s, ps_s = r_doc[s:e], r_pos[s:e]
                            sc_a = (rw_a_all[r_Mflat[s:e], ds_s, ps_s, slot_l] * flow.attn_gains[l]) if is_bar else (sc[r_Mflat[s:e]] / sc[l])
                            z_raw = z[ds_s, ps_s]
                            z_s = z_raw * sc_a[:, None]
                            each_h = (r_R[s:e] @ w_h) * z_s
                            if has_ov_l:
                                ov_p.index_add_(0, loc_it, each_h.where(z_raw > 0, 0.0))
                                ov_n.index_add_(0, loc_it, each_h.where(z_raw < 0, 0.0))
                            else:
                                h_buf.index_add_(0, loc_it, each_h)
                            if has_mu_l:
                                r_const.index_add_(0, r_item[s:e], (r_R[s:e] @ flow.ov_mu_post1[l]) * cap["attn", l][ds_s, ps_s] * sc_a)
                        if has_ov_l:
                            h_buf = ov_p + ov_n
                            r_aid[ia:ib], r_aval[ia:ib] = keep_top(r_aid[ia:ib], r_aval[ia:ib], torch.cat([ids_ov, ids_ov + W]), torch.cat([ov_p, ov_n], 1), RANK)
                        r_heads[ia:ib].index_add_(1, flow.head_of[a0:a1], h_buf)
                del z, w_h

            # Fires-with at layer l
            w0_idx = w0_all[l]
            tp, irp = self.thresh_pos[l * f:(l + 1) * f], self.inv_rate_pos[l * f:(l + 1) * f]
            tn = self.thresh_neg[l * f:(l + 1) * f] if P == 2 else None
            irn = self.inv_rate_neg[l * f:(l + 1) * f] if P == 2 else None
            if flow.sparse:
                picked = cap["a", l]
                exp_u, act_u, sh_u = picked.active()
                E, I, k_ex = picked.r.E, picked.r.I, exp_u.shape[1]
                i_range = torch.arange(I, device=dev)
                if w0_idx < len(Mw):
                    fw_step = max(1, (16 * 2**20) // max(1, k_ex * I + (0 if sh_u is None else sh_u.shape[1])))
                    for s in range(w0_idx, len(Mw), fw_step):
                        e = min(s + fw_step, len(Mw))
                        flat_w = dw[s:e] * T + tw[s:e]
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
                w_down = experts.prepare_down(flow.layers[l], r.device) if (need_s_l or need_d_l or need_r_l) else None
                # Sparse-row MLP decomposition using active experts only (never materializes [B, T, E·I] or [N, P·f])
                if need_s_l:
                    ms_l = cap.get(("mlp", l))
                    m_tap = k_ex * I + (0 if sh_u is None else sh_u.shape[1])
                    for (s_idx, pos_s, wt_s, Ms_s, r_s, db_s, Fs, Ks, p0, w0), os_all, w_s_l in zip(sparse_infos, os_all_list, w_s_l_list):
                        os_ = os_all[l]
                        if os_ >= Fs:
                            continue
                        s_step = max(1, min(1024, (16 * 2**20) // max(1, Ks * m_tap))) if Ks > 1 else step
                        for s in range(os_, Fs, s_step):
                            e = min(s + s_step, Fs)
                            N = e - s
                            si = s_idx[s:e]
                            ks = flow.mlp_gains[l] if is_bar else (sc[Ms_s[s:e]] / sc[l])[:, None]
                            if Ks == 1:
                                flat_p = db_s[s:e] * T + p0[s:e]
                                exp = exp_u[flat_p]
                                w0_use = w_s_l[s - os_:e - os_, 0] if is_bar else w0[s:e]
                                r_sc = r_s[s:e] * (ks * w0_use[:, None] * (ms_l[db_s[s:e], p0[s:e]][:, None] if ms_l is not None else 1.0))
                                dots, sh_dots = experts.active_write_reads(flow.layers[l], r_sc, exp, w_down=w_down)
                                act_p = act_u[flat_p]
                                col = (exp[:, :, None] * I + i_range).view(N, k_ex * I)
                                contrib = (dots * act_p).view(N, k_ex * I)
                                act_f = act_p.view(N, k_ex * I)
                                if sh_u is not None:
                                    sh_a = sh_u[flat_p]
                                    col = torch.cat([col, torch.arange(E * I, f, device=dev).expand(N, -1)], 1)
                                    contrib = torch.cat([contrib, sh_dots * sh_a], 1)
                                    act_f = torch.cat([act_f, sh_a], 1)
                                out["mlp"][si] += contrib.sum(1)
                                pid = l * P * f + col + (f * (act_f < 0).long() if P == 2 else 0)
                                nid[si], nval[si] = keep_top(nid[si], nval[si], pid, contrib, RANK)
                            else:
                                tap_idx, tap_val = [], []
                                wt_use = w_s_l[s - os_:e - os_] if is_bar else wt_s[s:e]
                                for tap in range(Ks):
                                    pt = pos_s[s:e, tap]
                                    wt_t = wt_use[:, tap]
                                    flat_p = db_s[s:e] * T + pt
                                    exp = exp_u[flat_p]
                                    r_sc = r_s[s:e] * (ks * wt_t[:, None] * (ms_l[db_s[s:e], pt][:, None] if ms_l is not None else 1.0))
                                    dots, sh_dots = experts.active_write_reads(flow.layers[l], r_sc, exp, w_down=w_down)
                                    act_p = act_u[flat_p]
                                    col = (exp[:, :, None] * I + i_range).view(N, k_ex * I)
                                    c_tap = (dots * act_p).view(N, k_ex * I)
                                    a_tap = act_p.view(N, k_ex * I)
                                    if sh_u is not None:
                                        sh_a = sh_u[flat_p]
                                        col = torch.cat([col, torch.arange(E * I, f, device=dev).expand(N, -1)], 1)
                                        c_tap = torch.cat([c_tap, sh_dots * sh_a], 1)
                                        a_tap = torch.cat([a_tap, sh_a], 1)
                                    tap_idx.append((col + (f * (a_tap < 0).long() if P == 2 else 0)).to(torch.int32))
                                    tap_val.append(c_tap)
                                all_idx = torch.cat(tap_idx, 1)
                                all_val = torch.cat(tap_val, 1)
                                out["mlp"][si] += all_val.sum(1)
                                u_idx, u_val = by_id(all_idx, all_val)
                                u_pid = torch.where(u_idx >= 0, l * P * f + u_idx.long(), -1)
                                nid[si], nval[si] = keep_top(nid[si], nval[si], u_pid, u_val, RANK)
                if need_d_l:
                    # Group active rows by doc on CPU (zero GPU sync) and call layer_write_reads ONCE per outer chunk,
                    # then materialize only [T, f] (~134 MB on 35B-A3B) per doc while slicing into rn_chunk.
                    ids = l * P * f + torch.arange(P * f, device=dev)
                    ms_l = cap.get(("mlp", l))
                    doc_spans = []
                    off_i = 0
                    for b_i, (rows_b, i_b) in enumerate(by_doc):
                        lo = bisect.bisect_left(rows_b, od)
                        if lo < len(rows_b):
                            loc_b = i_b[lo:]
                            n_b = len(loc_b)
                            doc_spans.append((b_i, off_i, off_i + n_b, loc_b))
                            off_i += n_b
                    if doc_spans:
                        all_loc = torch.cat([s[3] for s in doc_spans])
                        for c0 in range(0, off_i, step):
                            c1 = min(c0 + step, off_i)
                            chunk_loc = all_loc[c0:c1]
                            ks = flow.mlp_gains[l] if is_bar else (sc[Ms_d[chunk_loc]] / sc[l])[:, None]
                            rn_chunk = experts.layer_write_reads(flow.layers[l], r_d[chunk_loc], w_down=w_down) * ks
                            for b_i, s_i, e_i, _ in doc_spans:
                                if e_i <= c0 or s_i >= c1:
                                    continue
                                o0, o1 = max(c0, s_i), min(c1, e_i)
                                sub = all_loc[o0:o1]
                                di = d_idx[sub]
                                sl = slice(b_i * T, (b_i + 1) * T)
                                rn = rn_chunk[o0 - c0:o1 - c0]
                                wb = w_d_l[sub - od] if is_bar else w_d[sub]
                                p_pos, p_neg = _sparse_doc_proj(
                                    wb, exp_u[sl], act_u[sl], None if sh_u is None else sh_u[sl], E, I,
                                    None if ms_l is None else ms_l[b_i],
                                )
                                pp, pn = p_pos.mul_(rn), p_neg.mul_(rn)
                                parts = torch.cat([pp, pn], 1) if P == 2 else pp.add_(pn)
                                out["mlp"][di] += parts.sum(1)
                                nid[di], nval[di] = keep_top(nid[di], nval[di], ids, parts, RANK)
                                del p_pos, p_neg, parts
                            del rn_chunk
                if need_r_l:
                    ms_l = cap.get(("mlp", l))
                    it_step = max(1, (16 * 2**20) // max(1, P * f))
                    sp_chunk = max(1, (16 * 2**20) // max(1, k_ex * I))
                    ids_l = l * P * f + torch.arange(P * f, device=dev)
                    for ia in range(r_it0, r_N_it, it_step):
                        ib = min(ia + it_step, r_N_it)
                        ra, rb = r_it_starts[ia], r_it_ends[ib - 1]
                        n_it = ib - ia
                        buf = torch.zeros(n_it, P * f, device=dev)
                        for s in range(ra, rb, sp_chunk):
                            e = min(s + sp_chunk, rb)
                            N = e - s
                            loc_it = r_item[s:e] - ia
                            ds_s, ps_s = r_doc[s:e], r_pos[s:e]
                            flat_p = ds_s * T + ps_s
                            exp = exp_u[flat_p]
                            sc_m = (rw_a_all[r_Mflat[s:e], ds_s, ps_s, slot_l] * flow.mlp_gains[l]) if is_bar else (sc[r_Mflat[s:e]] / sc[l])
                            if ms_l is not None:
                                sc_m = sc_m * ms_l[ds_s, ps_s]
                            R_l = r_R[s:e] * sc_m[:, None]
                            dots, sh_dots = experts.active_write_reads(flow.layers[l], R_l, exp, w_down=w_down)
                            act_p = act_u[flat_p]
                            col = (exp[:, :, None] * I + i_range).view(N, k_ex * I)
                            val = (dots * act_p).view(N, k_ex * I)
                            act_f = act_p.view(N, k_ex * I)
                            idx_p = col + (f * (act_f < 0).long() if P == 2 else 0)
                            buf.view(-1).index_add_(0, (loc_it[:, None] * (P * f) + idx_p).reshape(-1), val.reshape(-1))
                            if sh_u is not None:
                                sh_a = sh_u[flat_p]
                                sh_c = sh_dots * sh_a
                                if P == 1:
                                    buf[:, E * I:].index_add_(0, loc_it, sh_c)
                                else:
                                    buf[:, E * I:f].index_add_(0, loc_it, sh_c.where(sh_a > 0, 0.0))
                                    buf[:, f + E * I:].index_add_(0, loc_it, sh_c.where(sh_a < 0, 0.0))
                        r_mlp[ia:ib] += buf.sum(1)
                        r_nid[ia:ib], r_nval[ia:ib] = keep_top(r_nid[ia:ib], r_nval[ia:ib], ids_l, buf, RANK)
                        del buf
                del w_down
                continue

            # Dense model MLP at layer l (hoist write matrix once per layer for cast=True stacks)
            a = cap["a", l]
            for s in range(w0_idx, len(Mw), step):
                e = min(s + step, len(Mw))
                at_t = a[dw[s:e], tw[s:e]]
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

            if need_s_l or need_d_l or need_r_l:
                w_l = flow.layer_write(l, dev)
                ms_l = cap.get(("mlp", l))
                ids_pf = l * P * f + torch.arange(P * f, device=dev)
                for (s_idx, pos_s, wt_s, Ms_s, r_s, db_s, Fs, Ks, p0, w0), os_all, w_s_l in zip(sparse_infos, os_all_list, w_s_l_list):
                    os_ = os_all[l]
                    if os_ >= Fs:
                        continue
                    for s in range(os_, Fs, step):
                        e = min(s + step, Fs)
                        si = s_idx[s:e]
                        ks = flow.mlp_gains[l] if is_bar else (sc[Ms_s[s:e]] / sc[l])[:, None]
                        rn = flow.layer_reads(r_s[s:e], l, write=w_l) * ks
                        if Ks == 1:
                            at_s = a[db_s[s:e], p0[s:e]]
                            if ms_l is not None:
                                at_s = at_s * ms_l[db_s[s:e], p0[s:e]][:, None]
                            w0_use = w_s_l[s - os_:e - os_, 0] if is_bar else w0[s:e]
                            parts = rn * (at_s * w0_use[:, None])
                            out["mlp"][si] += parts.sum(1)
                            pid = l * P * f + f_arange + (f * (at_s < 0).long() if P == 2 else 0)
                            nid[si], nval[si] = keep_top(nid[si], nval[si], pid, parts, RANK)
                        else:
                            ap_s = torch.zeros_like(rn)
                            an_s = torch.zeros_like(rn)
                            wt_use = w_s_l[s - os_:e - os_] if is_bar else wt_s[s:e]
                            for tap in range(Ks):
                                pt = pos_s[s:e, tap]
                                at_t = a[db_s[s:e], pt]
                                if ms_l is not None:
                                    at_t = at_t * ms_l[db_s[s:e], pt][:, None]
                                wt_t = wt_use[:, tap:tap + 1]
                                ap_s += wt_t * at_t.clamp_min(0)
                                an_s += wt_t * at_t.clamp_max(0)
                            pp, pn = rn * ap_s, rn * an_s
                            parts = torch.cat([pp, pn], 1) if P == 2 else pp + pn
                            out["mlp"][si] += parts.sum(1)
                            nid[si], nval[si] = keep_top(nid[si], nval[si], ids_pf, parts, RANK)

                if need_d_l:
                    A = a * ms_l[..., None] if ms_l is not None else a
                    Ap, An = A.clamp_min(0), A.clamp_max(0)
                    del A
                    w_use, w_off = (w_d_l, od) if is_bar else (w_d, 0)
                    for s in range(od, Fd, step):
                        e = min(s + step, Fd)
                        di = d_idx[s:e]
                        kd = flow.mlp_gains[l] if is_bar else (sc[Ms_d[s:e]] / sc[l])[:, None]
                        rn = flow.layer_reads(r_d[s:e], l, write=w_l) * kd
                        plan_m = plan_z if (s == od and e == Fd and plan_z is not None) else pack_d(s, e, w_use, w_off)
                        pp, pn = rn * apply_d(plan_m, Ap), rn * apply_d(plan_m, An)
                        parts = torch.cat([pp, pn], 1) if P == 2 else pp + pn
                        out["mlp"][di] += parts.sum(1)
                        nid[di], nval[di] = keep_top(nid[di], nval[di], ids_pf, parts, RANK)
                    del Ap, An

                if need_r_l:
                    it_step = max(1, (16 * 2**20) // max(1, P * f))
                    row_step = max(1, PIECE // max(1, f))
                    for ia in range(r_it0, r_N_it, it_step):
                        ib = min(ia + it_step, r_N_it)
                        ra, rb = r_it_starts[ia], r_it_ends[ib - 1]
                        n_it = ib - ia
                        buf = torch.zeros(n_it, P * f, device=dev)
                        for s in range(ra, rb, row_step):
                            e = min(s + row_step, rb)
                            loc_it = r_item[s:e] - ia
                            ds_s, ps_s = r_doc[s:e], r_pos[s:e]
                            sc_m = (rw_a_all[r_Mflat[s:e], ds_s, ps_s, slot_l] * flow.mlp_gains[l]) if is_bar else (sc[r_Mflat[s:e]] / sc[l])
                            if ms_l is not None:
                                sc_m = sc_m * ms_l[ds_s, ps_s]
                            a_raw = a[ds_s, ps_s]
                            a_s = a_raw * sc_m[:, None]
                            each_m = flow.layer_reads(r_R[s:e], l, write=w_l) * a_s
                            if P == 1:
                                buf.index_add_(0, loc_it, each_m)
                            else:
                                buf[:, :f].index_add_(0, loc_it, each_m.where(a_raw > 0, 0.0))
                                buf[:, f:].index_add_(0, loc_it, each_m.where(a_raw < 0, 0.0))
                        r_mlp[ia:ib] += buf.sum(1)
                        r_nid[ia:ib], r_nval[ia:ib] = keep_top(r_nid[ia:ib], r_nval[ia:ib], ids_pf, buf, RANK)
                        del buf
                del w_l
            del a
        res = out | {"ntop": (nid, nval), "atop": (aid, aval), "with": (wid, wl)}
        if ragged is not None:
            res["ragged"] = {"emb": r_emb, "const": r_const, "heads": r_heads, "mlp": r_mlp,
                             "ntop": (r_nid, r_nval), "atop": (r_aid, r_aval)}
        return res

    @torch.inference_mode()
    def run(self, docs: list[torch.Tensor], batch_docs: int = 8, acc=None,
            acc_row: Callable | None = None) -> None:
        """The documents holding a firing, ``batch_docs`` at a time (padded to a multiple of 64, which no earlier
        position sees). With ``acc`` (a ``HeadAccumulator``), accumulates ``before``/``attn``/``pred`` (and ``src`` from
        ``look``) in the same forward pass, eliminating a second full pass over the corpus."""
        per, dev = self.per_layer, self.dev
        self.docs = docs
        keep = self.doc < len(docs)
        doc, pos, row, rank = self.doc[keep].long(), self.pos[keep].long(), self.row[keep].long(), self.rank[keep]
        uniq = doc.unique_consecutive()
        if not len(uniq):
            return
        max_t = max((len(docs[d]) for d in uniq.tolist()), default=256)
        upto = max(self.layers) if self.layers else 0
        cap = make_cap(self.flow, dev, batch_docs, max_t, len(self.layers), upto)
        hooks = self.input_hooks(cap, lambda h: h, only_layers=self.layers)
        if acc is not None:
            hooks += acc.hooks(self.stack)
        t0 = time.perf_counter()
        for i in range(0, len(uniq), batch_docs):
            ds = uniq[i:i + batch_docs]
            lens = [len(docs[d]) for d in ds.tolist()]
            ids, mask = corpus.batch([docs[d] for d in ds.tolist()])
            B, T = ids.shape
            lo, hi = int(torch.searchsorted(doc, ds[0])), int(torch.searchsorted(doc, ds[-1], right=True))
            fb = torch.searchsorted(ds, doc[lo:hi]).to(dev)  # each firing's document in the batch
            ft, fr, fk = pos[lo:hi].to(dev), row[lo:hi].to(dev), rank[lo:hi].to(dev)
            fM = fr // per
            order = fM.argsort(stable=True)
            fb, ft, fr, fM, fk = fb[order], ft[order], fr[order], fM[order], fk[order]
            if acc is not None:
                acc_batch = {}
                for m in fM.unique().tolist():
                    at_m = (fM == m).nonzero().squeeze(1)
                    j_m = fr[at_m] % per
                    r_m = j_m if acc_row is None else acc_row(m, j_m)
                    acc_batch[m] = (fb[at_m], ft[at_m], None, r_m.long())
                acc.set_batch(acc_batch)
            cap.clear()
            try:
                self.stack(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
            finally:
                restore_fp32(self.stack)
            split = fk < N_CONTEXTS  # the firings split into sources; every one gets its looked-at position
            R, own, wts, Ms, ch, fi, db, seen = [], [], [], [], [], [], [], []
            d_pos, d_wt, s_pos_i, s_pos, s_wt = [], [], [], [], []
            n_rows = 0
            for m in fM.unique_consecutive().tolist():
                at_m = (fM == m).nonzero().squeeze(1)
                seen_from = len(seen)
                with fp32_layer(self.stack, m, mixer_parts(self.flow.layers[m])):  # each layer's mixer upcast once a batch
                    bs = fb[at_m].unique().tolist()
                    self._bs_lens = torch.tensor([lens[b] for b in bs], device=dev)
                    prep = self.prepare(m, bs, cap)
                    for bi, idx, y, inv in self.groups(m, bs, at_m, fb, cap, lens):
                        reads = self.doc_reads(m, prep, bi, fr[idx] % per, ft[idx], y, inv)
                        seen.append((idx, *self.look(m, prep, bi, fr[idx], ft[idx], fk[idx], reads, y)))
                        keep_s = split[idx]
                        if not keep_s.any():
                            continue
                        idx = idx[keep_s]
                        k_len = len(idx)
                        for c, name in enumerate(self.channels):  # per layer, each channel's rows: sorted by layer
                            if name not in reads:
                                continue
                            rr, ww, oo, wt = reads[name]
                            rr, oo, wt = rr[keep_s], oo[keep_s], wt[keep_s]
                            row_ids = torch.arange(n_rows, n_rows + k_len, device=dev)
                            if isinstance(ww, tuple):
                                s_pos_i.append(row_ids)
                                s_pos.append(ww[0][keep_s])
                                s_wt.append(ww[1][keep_s])
                            else:
                                ww_k = ww[keep_s]
                                d_pos.append(row_ids)
                                d_wt.append(ww_k if ww_k.shape[1] == T else torch.nn.functional.pad(ww_k, (0, T - ww_k.shape[1])))
                            n_rows += k_len
                            R.append(rr), own.append(oo), wts.append(wt)
                            fi.append(idx), Ms.append(torch.full_like(idx, m)), ch.append(torch.full_like(idx, c))
                            db.append(fb[idx])
                if acc is not None and "src" in acc.sites and len(seen) > seen_from:
                    idx_m, at_pos, _ = (torch.cat(x) for x in zip(*seen[seen_from:]))
                    ok_m = at_pos >= 0
                    if ok_m.any():
                        idx_m, at_pos = idx_m[ok_m], at_pos[ok_m]
                        j_m = fr[idx_m] % per
                        r_m = j_m if acc_row is None else acc_row(m, j_m)
                        acc.add_src(m, cap["y", m], fb[idx_m], at_pos, r_m.long())
                cap.pop(("y", m), None)
            self.flush()
            idx, at, sh = (torch.cat(x) for x in zip(*seen))
            ok = at >= 0
            idx, at, sh = idx[ok], at[ok], sh[ok]
            if acc is not None:
                acc.flush()
            self.src_pos[fr[idx].cpu(), fk[idx].cpu()] = at.int().cpu()
            self.src_share[fr[idx].cpu(), fk[idx].cpu()] = sh.float().cpu()
            if not R:
                continue
            fb, ft, fr, fM = fb[split], ft[split], fr[split], fM[split]  # from here, the split firings alone
            fi = torch.searchsorted(split.nonzero().squeeze(1), torch.cat(fi))  # their indices among them
            R, own, wts, Ms, ch, db = (torch.cat(x) for x in (R, own, wts, Ms, ch, db))
            dense_arg = (torch.cat(d_pos), torch.cat(d_wt)) if d_pos else None
            sparse_arg = (torch.cat(s_pos_i), torch.cat(s_pos), torch.cat(s_wt)) if s_pos_i else None
            s = self.split_rows(cap, Ms, R, db, (fM, fb, ft), dense=dense_arg, sparse=sparse_arg)
            total = s["emb"] + s["const"] + own + s["heads"].sum(1) + s["mlp"]
            rows, Mc, ch_c = fr[fi].cpu(), Ms.cpu(), ch.cpu()
            wts_c, err_c = wts.cpu(), (total - wts).abs().cpu()
            emb_c, mlp_c, const_c = s["emb"].cpu(), s["mlp"].cpu(), (s["const"] + own).cpu()
            heads_c = s["heads"].cpu()
            ni_c, nv_c = s["ntop"][0].cpu().int(), s["ntop"][1].cpu()
            ai_c, av_c = s["atop"][0].cpu().int(), s["atop"][1].cpu()
            for c, name in enumerate(self.channels):
                sel = ch_c == c
                dd, rs = self.dense[name], rows[sel]
                self.weight[name].index_add_(0, rs, wts_c[sel])
                dd["emb"].index_add_(0, rs, emb_c[sel])
                dd["mlp"].index_add_(0, rs, mlp_c[sel])
                dd["const"].index_add_(0, rs, const_c[sel])
                self.add_heads(name, rs, heads_c[sel])
                self.err[name].scatter_reduce_(0, Mc[sel], err_c[sel], "amax")
                for m in Mc[sel].unique().tolist():
                    at_m = sel & (Mc == m)
                    self.sparse[name][m].append((rows[at_m], ni_c[at_m], nv_c[at_m]))
                    self.ov[name][m].append((rows[at_m], ai_c[at_m], av_c[at_m]))
            self.count.index_add_(0, fr.cpu(), torch.ones(len(fr)))
            wid, wl = s["with"]
            append_with_compact(self.sparse["with"], fM, fr, wid, wl)
            if i // batch_docs % 50 == 0 or i + batch_docs >= len(uniq):
                print(f"{time.strftime('%H:%M:%S')} {self.what} sources: {min(i + batch_docs, len(uniq))}/{len(uniq)} documents, "
                      f"{hi} firings, {time.perf_counter() - t0:.0f}s", flush=True)
        for x in hooks:
            x.remove()

    def table(self, layer: int) -> tuple[dict, pa.Table, pa.Table]:
        """Layer ``layer``'s non-key source & looked-at columns (folded into ``ov_neurons/firings``, uniform schema
        across gated and synthetic ICA layers), its ``context_ov`` graph table, and its ``context_ov_through``
        read-through graph table (empty when neither QK nor K/Q neurons exist)."""
        here = ov_neurons.grid_rows(MODEL, layer)  # the layer's own rows of the grid's
        f_l = ov_neurons.width(MODEL, layer)
        rows = layer * self.per_layer + here
        sp = self.src_pos[rows].long()
        unsplit = (lambda c: torch.ones(self.L * self.per_layer, dtype=torch.bool) if c == "g" else None) \
            if ov_neurons.fitted(MODEL, layer) else (lambda c: None)
        cols = self.columns([layer], unsplit=unsplit)
        if "g" not in self.channels:
            nan_grid = pa.array(np.full(self.per_layer, np.nan, dtype=np.float32), pa.float32())
            for k in ("g_emb_share", "g_mlp_share", "g_const_share", "g_head_share"):
                cols[k] = nan_grid
        rt_cols, through_tab = self.read_through_outputs(layer) if (self.QW or self.kq) else (
            {"driven_q_mean_share": pa.array(np.full(self.per_layer, np.nan, dtype=np.float32), pa.float32())},
            graph.empty_table(),
        )
        cols |= rt_cols
        cols = {k: v.take(pa.array(here.numpy())) for k, v in cols.items()}
        vp, vt = self.v_pos[rows].cpu(), self.v_tot[rows].cpu()
        cols["v_pos_share"] = pa.array(torch.where(vt > 0, vp / vt.clamp_min(1), float("nan")).numpy(), pa.float32())
        t = pq.read_table(neuron_table("acts", layer, site="ov"), columns=["top_doc", "top_pos"])
        cols |= self.looked_columns(column(t, "top_doc").long(), column(t, "top_pos").long(), sp, self.src_share[rows])
        dst_u = np.tile(np.arange(f_l, dtype=np.int32), 2)
        dst_p = np.concatenate([np.ones(f_l, dtype=np.int8), -np.ones(f_l, dtype=np.int8)])
        gtab = self.graph_for_layer(layer, "ov", dst_u, dst_p, here, unsplit=unsplit)
        return cols, gtab, through_tab

    def read_through_outputs(self, layer: int) -> tuple[dict, pa.Table]:
        """Return ``(scalar_cols_on_grid, through_graph_table)`` for layer ``layer``: ``driven_q_mean_share`` scalar
        (NaN when K/Q neurons don't exist at ``layer``) and canonical ``context_through`` (``channel="through"``) edges
        from ``qk``/``k``/``q`` into ``ov``."""
        lo = layer * self.per_layer
        cnt = self.count[lo:lo + self.per_layer]
        n = cnt.clamp_min(1)
        here = ov_neurons.grid_rows(MODEL, layer)
        f_l = ov_neurons.width(MODEL, layer)
        dst_u = np.tile(np.arange(f_l, dtype=np.int32), 2)
        dst_p = np.concatenate([np.ones(f_l, dtype=np.int8), -np.ones(f_l, dtype=np.int8)])
        lists = ((("qk", self.by_qk, self.QW),) if self.QW else ()) + (
            (("k", self.by_k, self.KW), ("q", self.by_q, self.NQ)) if self.kq else ())
        parts = []
        for src_site, by, w in lists:
            ids, values = mean_top(by[layer], n, self.L * 2 * w, lo)
            parts.append(graph.from_pole_in(src_site, "ov", layer, dst_u, dst_p,
                                            ids[here], values[here], w, 2,
                                            channel="through", mechanism="context_through"))
        if self.kq:
            mean = self.q_mean[lo:lo + self.per_layer].cpu() / n
            dq = pa.array(torch.where((cnt > 0) & (layer in self.kq_layers), mean, float("nan")).numpy(), pa.float32())
        else:
            dq = pa.array(np.full(self.per_layer, np.nan, dtype=np.float32), pa.float32())
        cols = {"driven_q_mean_share": dq}
        nonempty = [t for t in parts if t.num_rows > 0]
        return cols, (pa.concat_tables(nonempty) if nonempty else graph.empty_table())

    @torch.inference_mode()
    def read_through(self, docs: list[torch.Tensor], batch_docs: int = 32) -> None:
        """``by_qk``, ``by_k``, ``by_q``, ``q_mean`` and ``count`` alone, as ``run`` leaves them (``17_firings.py --parts
        ov_through``): the documents holding a firing that is split into sources, ``batch_docs`` at a time, each such
        firing at a DeltaNet layer split exactly over the QK neurons it read through, at a softmax layer with K and Q
        neurons over them to first order (``read_into``, over a layer's firings at once), without the sources."""
        per, dev = self.per_layer, self.dev
        self.docs = docs
        qk_l = getattr(self, "qk_layers", set(qk_neurons.layers(MODEL)))
        through = torch.tensor([l in qk_l or l in self.kq_layers for l in range(len(geometry.layout(MODEL)))])
        keep = (self.doc < len(docs)) & (self.rank < N_CONTEXTS) & through[self.row // per]
        doc, pos, row = self.doc[keep].long(), self.pos[keep].long(), self.row[keep].long()
        needed = sorted((row // per).unique().tolist())
        if not needed:
            return
        uniq = doc.unique_consecutive()
        max_t = max((len(docs[d]) for d in uniq.tolist()), default=256)
        cap = make_cap(self.flow, dev, batch_docs, max_t, len(needed), 0)
        hooks = self.input_hooks(cap, lambda h: h, stream=False, only_layers=needed)

        class _Stop(Exception):
            pass

        def _halt(*_):
            raise _Stop
        max_l = max(needed)
        if max_l < self.L - 1:
            hooks.append(self.flow.layers[max_l].register_forward_hook(_halt))
        t0 = time.perf_counter()
        for i in range(0, len(uniq), batch_docs):
            ds = uniq[i:i + batch_docs]
            ids, mask = corpus.batch([docs[d] for d in ds.tolist()])
            cap.clear()
            try:
                self.stack(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
            except _Stop:
                pass
            finally:
                restore_fp32(self.stack)
            lo, hi = int(torch.searchsorted(doc, ds[0])), int(torch.searchsorted(doc, ds[-1], right=True))
            fb = torch.searchsorted(ds, doc[lo:hi]).to(dev)
            ft, fr = pos[lo:hi].to(dev), row[lo:hi].to(dev)
            fM = fr // per
            for m in fM.unique().tolist():
                at_m = (fM == m).nonzero().squeeze(1)
                with fp32_layer(self.stack, m, mixer_parts(self.flow.layers[m])):
                    bs = fb[at_m].unique()
                    prep = self.prepare(m, bs.tolist(), cap)
                self.read_into(m, prep, torch.searchsorted(bs, fb[at_m]), ft[at_m], fr[at_m])
                cap.pop(("y", m), None)
            self.flush()
            self.count.index_add_(0, fr.cpu(), torch.ones(len(fr)))
            if i // batch_docs % 200 == 0 or i + batch_docs >= len(uniq):
                print(f"{time.strftime('%H:%M:%S')} read through: {min(i + batch_docs, len(uniq))}/{len(uniq)} documents, "
                      f"{hi} firings, {time.perf_counter() - t0:.0f}s", flush=True)
        for x in hooks:
            x.remove()

    def _flat_docs(self) -> tuple[np.ndarray, np.ndarray]:
        docs = self.docs or []
        if getattr(self, "_flat_docs_src", None) is not docs:
            self._flat_docs_cache = flat_doc_index(docs)
            self._flat_docs_src = docs
        return self._flat_docs_cache

    def looked_columns(self, doc: torch.Tensor, pos: torch.Tensor, sp: torch.Tensor, share: torch.Tensor, prefix: str = "") -> dict:
        """``src_pos`` (int16), ``src_share`` (tf32-rounded float32), ``src_tokens``, ``src_contexts`` (native
        ``list<string>``) from the acts table's ``top_doc`` and ``top_pos`` and each top firing's looked-at position
        ``sp`` and share (``[rows, TOP]``)."""
        cols = {f"{prefix}src_pos": fixed(sp.to(torch.int16)), f"{prefix}src_share": fixed(round_tf32(share))}
        docs = self.docs or []
        n_docs = len(docs)
        flat_np, start_np = self._flat_docs()
        v = vocab()
        doc_np, sp_np = doc.cpu().numpy(), sp.cpu().numpy()
        valid = (sp_np >= 0) & (doc_np >= 0) & (doc_np < n_docs)
        tok_ids = np.full(sp_np.shape, -1, dtype=np.int64)
        if valid.any():
            tok_ids[valid] = flat_np[start_np[doc_np[valid]] + sp_np[valid]]
        cols[f"{prefix}src_tokens"] = pa.array([
            " | ".join(f"{v[x]!r}×{c}" for x, c in Counter(x for x in row if x >= 0).most_common(5))
            for row in tok_ids.tolist()
        ])
        tok = tokenizer()
        entries, counts = [], []
        for dr, pr, sr in zip(doc[:, :N_CONTEXTS].tolist(), pos[:, :N_CONTEXTS].tolist(), sp[:, :N_CONTEXTS].tolist()):
            n0 = len(entries)
            for d, p, s_ in zip(dr, pr, sr):
                if 0 <= d < n_docs:
                    entries.append((d, p, s_ if s_ >= 0 else None))
            counts.append(len(entries) - n0)
        dec_ctx = batch_contexts(tok, docs, entries, flat_docs=(flat_np, start_np))
        ctxs, off = [], 0
        for c in counts:
            ctxs.append(dec_ctx[off:off + c])
            off += c
        cols[f"{prefix}src_contexts"] = pa.array(ctxs, pa.list_(pa.string()))
        return cols

    def summary(self) -> dict:
        """``HeadSources.summary``, and per layer what its top firings looked at (``looked``): how many, the share at
        their own position (``own``) and 1-3 back (``near``, a DeltaNet convolution's window), and the looked-at
        position's mean share of the channel's mixed value (``share``)."""
        out, lk = super().summary(), self.looked.cpu().double()
        for M in out:
            n = float(lk[M, 0])
            out[M]["looked"] = {"n": int(n), **{k: float(lk[M, i]) / max(n, 1) for i, k in ((1, "own"), (2, "near"), (3, "share"))}}
        return out
