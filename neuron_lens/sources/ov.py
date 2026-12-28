"""OV neuron source decomposition and looked-at positions (``OVSources``)."""
import bisect
import functools
import inspect
import time
from collections import Counter, defaultdict
from collections.abc import Callable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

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
    neuron_table,
    round_tf32,
    tokenizer,
)
from neuron_lens.sources.fp32 import fp32_layer, restore_fp32
from neuron_lens.sources.heads import HeadSources, keep_top
from neuron_lens.sources.stream import (
    RANK,
    RANK_WITH,
    ROWS,
    _input_norm,
    _normed,
    attention_map,
    make_cap,
    mean_top,
    mixer_parts,
)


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
            xn = _normed(_input_norm(lay), cap["y", m][bs])[0]
            return kq_neurons.attend_bgdn(la, xn) if g.bilinear else qk_neurons.unrolled(la, xn)
        return self.attend(m, bs, cap) if m in self.kq_layers else None

    def attend(self, m: int, bs: list[int], cap: dict) -> kq_neurons.State:
        """``kq_neurons.attend`` over a batch's documents ``bs`` at softmax layer ``m``."""
        if m not in self.bases:
            self.bases[m] = kq_neurons.basis(MODEL, m, self.dev)
        lay = self.flow.layers[m]
        ov_b = self.flow.ov_bases.get(m)
        xn = _normed(_input_norm(lay), cap["y", m][bs])[0]
        cos, sin = kq_neurons.rope_tables(self.stack, m, xn)
        return kq_neurons.attend(attention(lay), xn, self.bases[m], ov_basis=ov_b, cos=cos, sin=sin)

    def groups(self, m: int, bs: list[int], at: torch.Tensor, fb: torch.Tensor, cap: dict, lens: list[int]):
        """Layer ``m``'s firings ``at`` (documents ``fb[at]``, among the batch's ``bs``) as ``run`` reads them: the
        batch's documents at once, ``(bi [F], firings, y [B, T, d], inv [B, T, 1])``, each firing's document's index in
        ``bs``, its firings, the residual entering the mixer and the norm's scale."""
        if not len(at):
            return
        b = torch.tensor(bs, device=self.dev)
        y = cap["y", m][b]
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
             reads: dict, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
        T = y_b.shape[1]
        dots = torch.empty(F_, T, device=dev, dtype=r_v.dtype)
        for s in range(0, F_, 64):
            e = min(s + 64, F_)
            dots[s:e] = torch.bmm(y_b[bi_t[s:e]], r_v[s:e, :, None]).squeeze(-1)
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
        keep = rank < N_CONTEXTS
        if prep is not None and keep.any():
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
            self.buf.append((self.by_q[m], rows, iq, qp / den))
            self.buf.append((self.by_k[m], rows, torch.cat([ik, ik + self.KW], 1), kp.flatten(1) / den))
            return
        if not isinstance(prep, kq_neurons.State):
            if F_ <= chunk:
                terms = qk_neurons.ov_split(prep, bi, t, a)  # [F, dk]
            else:
                terms = torch.cat([qk_neurons.ov_split(prep, bi[s:s + chunk], t[s:s + chunk], a[s:s + chunk])
                                   for s in range(0, F_, chunk)])
            share = terms / terms.sum(1, keepdim=True)
            n = (a // prep.u.shape[-1] // prep.rep * prep.dk)[:, None] + torch.arange(prep.dk, device=dev)
            qs = prep.q[bi[:, None], t[:, None], n]
            self.buf.append((self.by_qk[m], rows, m * 2 * self.QW + n + self.QW * (qs < 0), share))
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
        self.buf.append((self.by_q[m], rows, iq, qs / dq[:, None]))
        self.buf.append((self.by_k[m], rows, torch.cat([ik, ik + self.KW], 1), ks / dk[:, None]))
        self.q_mean.index_add_(0, rows, mean / dq)

    def flush(self) -> None:
        """Move a batch's lists to the host, one transfer each."""
        for lists, rows, ids, vals in self.buf:
            lists.append((rows.cpu(), ids.int().cpu(), vals.float().cpu()))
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
                w_row = bov["W"][h, ch]  # [F, hd]
                if state is not None:
                    p_all, o_all, rv_all = state
                    p = p_all[bi, h, t, :T]
                    o = o_all[bi, t, h, ch]
                    rv = 1.0 if rv_all is None else rv_all[bi, :T, kv, 0]
                else:
                    xn = _normed(ln, y)[0]
                    m = _attention_map_batch(self.stack, M, xn)
                    bhk = bi * g.kv_heads + kv
                    p = m.p[bhk, (h % grp) * T + t, :T]
                    o_raw = torch.empty(F_, hd, device=self.dev, dtype=p.dtype)
                    for s in range(0, F_, 256):
                        e = min(s + 256, F_)
                        o_raw[s:e] = torch.einsum("ft,ftd->fd", p[s:e], m.vn[bhk[s:e], :T])
                    o = (w_row * (o_raw - bov["mu"][h])).sum(-1)
                    rv = 1.0 if m.rv is None else m.rv.view(B, T, g.kv_heads, 1)[bi, :T, kv, 0]
                if qkv_mod is not None:
                    Wv_all = qkv_mod.weight.view(g.kv_heads, 3, hd, -1)[:, 2].float()  # [G, hd, d]
                    vb = None if qkv_mod.bias is None else qkv_mod.bias.view(g.kv_heads, 3, hd)[kv, 2].float()
                else:
                    Wv_all = v_mod.weight.view(g.kv_heads, hd, -1).float()  # [G, hd, d]
                    vb = None if v_mod.bias is None else v_mod.bias.view(g.kv_heads, hd)[kv].float()
                Wv = torch.empty(F_, Wv_all.shape[-1], device=self.dev, dtype=torch.float32)
                w_chunk = max(1, (32 * 2**20) // max(1, hd * Wv_all.shape[-1]))
                for s in range(0, F_, w_chunk):
                    e = min(s + w_chunk, F_)
                    Wv[s:e] = torch.bmm(w_row[s:e, None], Wv_all[kv[s:e]]).squeeze(1)
                v_bias = zero if vb is None else (w_row * vb).sum(-1)
                mu_term = -(w_row * bov["mu"][h]).sum(-1)
                own_v = (mu_term + v_bias + (zero if beta is None else Wv @ beta)) / o
                r_v, w_v = back(Wv), p * rv * inv_b / o[:, None]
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
                o = (p * m.vn[bhk, :T, ch]).sum(1)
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
                   sparse: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None) -> dict:
        """A batch's read rows ``r`` ``[F, d]`` of the residual entering their layers ``Ms`` (sorted), weighted over their
        document's (``db``, in the batch) positions either densely (``dense = (idx, w [Fd, T])``, e.g. OV values) or
        sparsely (``sparse = (idx, pos [Fs, K], wt [Fs, K])``, e.g. 1-hot OV gates / K&Q neurons, or 4-tap QK neurons):
        ``emb``, ``const``, ``mlp`` ``[F]`` and ``heads`` ``[F, L·H]``, ``ntop`` and ``atop`` ``(ids, parts)`` ``[F, RANK]``,
        and ``with`` ``(ids, lift)`` ``[F', RANK_WITH]``."""
        flow, dev, f, P, H, W, sc = self.flow, self.dev, self.f, self.P, self.H, self.W, self.sc
        is_bar = flow.bar
        F_, (B, T) = len(Ms), cap["emb"].shape[:2]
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
            order = db_d.argsort(stable=True)
            ends = torch.bincount(db_d, minlength=B).cumsum(0).tolist()
            listed = order.tolist()
            by_doc = [(listed[a:z], order[a:z]) for a, z in zip([0, *ends[:-1]], ends)]

            def mix_d(X, s, e, w_use=w_d, off=0):  # [e - s, ·]: dense rows s:e's weighted sums of X [B, T, ·]
                n_rows = e - s
                if n_rows == 0:
                    return X.new_empty(0, X.shape[-1])
                spans = []
                max_c = 0
                for b, (rows_b, i_b) in enumerate(by_doc):
                    lo, hi = bisect.bisect_left(rows_b, s), bisect.bisect_left(rows_b, e)
                    if lo < hi:
                        spans.append((b, i_b[lo:hi]))
                        if hi - lo > max_c:
                            max_c = hi - lo
                if len(spans) > 4 and B * max_c <= 4 * n_rows + 256:
                    W_pad = torch.zeros(B, max_c, T, device=dev)
                    dst_r, src_b, src_k = [], [], []
                    for b, idx_b in spans:
                        c = len(idx_b)
                        W_pad[b, :c] = w_use[idx_b - off]
                        dst_r.append(idx_b - s)
                        src_b.append(torch.full((c,), b, dtype=torch.long, device=dev))
                        src_k.append(torch.arange(c, device=dev))
                    Y_pad = torch.bmm(W_pad, X)  # [B, max_c, C] (zero copy of X!)
                    y = torch.empty(n_rows, X.shape[-1], device=dev)
                    y[torch.cat(dst_r)] = Y_pad[torch.cat(src_b), torch.cat(src_k)]
                    return y
                y = torch.empty(n_rows, X.shape[-1], device=dev)
                for b, idx_b in spans:
                    y[idx_b - s] = w_use[idx_b - off] @ X[b]
                return y

            if is_bar:
                w_d_emb = w_d * bar_rw_dense(Ms_d, db_d, 0, 0)
                out["emb"][d_idx] = (r_d * mix_d(cap["emb"], 0, Fd, w_d_emb, 0)).sum(-1)
            else:
                out["emb"][d_idx] = (r_d * mix_d(cap["emb"], 0, Fd)).sum(-1) * sc[Ms_d]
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

        starts, geo = [0, *flow.head_end[:-1]], geometry.layout(MODEL)
        f_arange = torch.arange(f, device=dev)
        max_M = int(Ms.max())
        l_grid = torch.arange(max_M, device=dev)
        od_all = torch.searchsorted(Ms_d, l_grid, right=True).tolist() if dense is not None else None
        os_all_list = [torch.searchsorted(info[3], l_grid, right=True).tolist() for info in sparse_infos]
        w0_all = torch.searchsorted(Mw, l_grid, right=True).tolist()
        for l in range(max_M):
            a0, a1 = starts[l], flow.head_end[l]
            slot_l = flow.bar_slot(l) if is_bar else -1
            w_d_l = None
            if is_bar and dense is not None and od_all[l] < Fd:
                w_d_l = w_d[od_all[l]:] * bar_rw_dense(Ms_d, db_d, slot_l, od_all[l])
            w_s_l_list = [
                (info[2][os_all[l]:] * bar_rw_sparse(info[3], info[5], info[1], slot_l, os_all[l]))
                if (is_bar and os_all[l] < info[6]) else None
                for info, os_all in zip(sparse_infos, os_all_list)
            ]
            z = cap["z", l] * (cap["attn", l][..., None] if ("attn", l) in cap else 1)
            if dense is not None:
                od = od_all[l]
                if od < Fd:
                    kd = flow.attn_gains[l] if is_bar else (sc[Ms_d[od:]] / sc[l])[:, None]
                    rw = (r_d[od:] @ flow.all_heads[:, a0:a1]) * kd
                    w_use, w_off = (w_d_l, od) if is_bar else (w_d, 0)
                    pp, pn = rw * mix_d(z.clamp_min(0), od, Fd, w_use, w_off), rw * mix_d(z.clamp_max(0), od, Fd, w_use, w_off)
                    di = d_idx[od:]
                    out["heads"][di] = out["heads"][di].index_add(1, flow.head_of[a0:a1], pp + pn)
                    if ov_neurons.has_ov(MODEL, l):
                        ids = l * 2 * W + torch.arange(a1 - a0, device=dev)
                        aid[di], aval[di] = keep_top(aid[di], aval[di], torch.cat([ids, ids + W]), torch.cat([pp, pn], 1), RANK)
                    if l in flow.ov_mu_post1:
                        kd_s = kd if is_bar else kd[:, 0]
                        out["const"][di] += (r_d[od:] @ flow.ov_mu_post1[l]) * mix_d(cap["attn", l][..., None], od, Fd, w_use, w_off)[:, 0] * kd_s
            for (s_idx, pos_s, wt_s, Ms_s, r_s, db_s, Fs, Ks, p0, w0), os_all, w_s_l in zip(sparse_infos, os_all_list, w_s_l_list):
                os_ = os_all[l]
                if os_ < Fs:
                    ks = flow.attn_gains[l] if is_bar else (sc[Ms_s[os_:]] / sc[l])[:, None]
                    rw = (r_s[os_:] @ flow.all_heads[:, a0:a1]) * ks
                    si = s_idx[os_:]
                    if Ks == 1:
                        zt = z[db_s[os_:], p0[os_:]]
                        w0_use = w_s_l[:, 0] if is_bar else w0[os_:]
                        each = rw * (zt * w0_use[:, None])
                        out["heads"][si] = out["heads"][si].index_add(1, flow.head_of[a0:a1], each)
                        if ov_neurons.has_ov(MODEL, l):
                            ids = l * 2 * W + torch.arange(a1 - a0, device=dev)
                            ov_ids = ids[None] + W * (zt < 0)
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
                        if ov_neurons.has_ov(MODEL, l):
                            ids = l * 2 * W + torch.arange(a1 - a0, device=dev)
                            aid[si], aval[si] = keep_top(aid[si], aval[si], torch.cat([ids, ids + W]), torch.cat([pp, pn], 1), RANK)
                        if l in flow.ov_mu_post1:
                            att = cap["attn", l]
                            aw = sum(att[db_s[os_:], pos_s[os_:, tap]] * wt_use[:, tap] for tap in range(Ks))
                            ks_s = ks if is_bar else ks[:, 0]
                            out["const"][si] += (r_s[os_:] @ flow.ov_mu_post1[l]) * aw * ks_s
            del z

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
                    flat_w = dw[w0_idx:] * T + tw[w0_idx:]
                    Nw = len(flat_w)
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
                    wid[w0_idx:], wl[w0_idx:] = keep_top(wid[w0_idx:], wl[w0_idx:], pid_w, torch.where(fires_w, ir_w, 0.0), RANK_WITH)
                need_sparse = any(os_all[l] < info[6] for info, os_all in zip(sparse_infos, os_all_list))
                need_dense = dense is not None and od < Fd
                w_down = experts.down_fp32(flow.layers[l], r.device) if (need_sparse or need_dense) else None
                # Sparse-row MLP decomposition using active experts only (never materializes [B, T, E·I])
                if need_sparse:
                    ms_l = cap.get(("mlp", l))
                    for (s_idx, pos_s, wt_s, Ms_s, r_s, db_s, Fs, Ks, p0, w0), os_all in zip(sparse_infos, os_all_list):
                        os_ = os_all[l]
                        if os_ >= Fs:
                            continue
                        s_step = max(1, min(256, ROWS // (P * f))) if Ks > 1 else step
                        for s in range(os_, Fs, s_step):
                            e = min(s + s_step, Fs)
                            N = e - s
                            si = s_idx[s:e]
                            ks = (sc[Ms_s[s:e]] / sc[l])[:, None]
                            if Ks == 1:
                                flat_p = db_s[s:e] * T + p0[s:e]
                                exp = exp_u[flat_p]
                                r_sc = r_s[s:e] * (ks * w0[s:e][:, None] * (ms_l[db_s[s:e], p0[s:e]][:, None] if ms_l is not None else 1.0))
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
                                parts = torch.zeros(N, P * f, device=dev)
                                for tap in range(Ks):
                                    pt = pos_s[s:e, tap]
                                    wt_t = wt_s[s:e, tap]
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
                                    idx_p = col + (f * (a_tap < 0).long() if P == 2 else 0)
                                    parts.scatter_add_(1, idx_p, c_tap)
                                out["mlp"][si] += parts.sum(1)
                                ids = l * P * f + torch.arange(P * f, device=dev)
                                nid[si], nval[si] = keep_top(nid[si], nval[si], ids, parts, RANK)
                if need_dense:
                    # One document at a time: materializes [T, f] (~134 MB on 35B-A3B) instead of [B, T, f] × 3 (~6.5 GB).
                    ids = l * P * f + torch.arange(P * f, device=dev)
                    ms_l = cap.get(("mlp", l))
                    db_act = db_d[od:Fd]
                    for b_i in db_act.unique().tolist():
                        loc = (db_act == b_i).nonzero().squeeze(1) + od
                        sl = slice(b_i * T, (b_i + 1) * T)
                        A_b = torch.zeros(T, f, device=dev)
                        col_b = (exp_u[sl, :, None] * I + i_range).view(T, k_ex * I)
                        A_b.scatter_add_(1, col_b, act_u[sl].view(T, k_ex * I))
                        if sh_u is not None:
                            A_b[:, E * I:] = sh_u[sl]
                        if ms_l is not None:
                            A_b.mul_(ms_l[b_i, :, None])
                        Ap_b, An_b = A_b.clamp_min(0), A_b.clamp_max(0)
                        del A_b
                        for c0 in range(0, len(loc), step):
                            sub = loc[c0:c0 + step]
                            di = d_idx[sub]
                            rn = experts.layer_write_reads(flow.layers[l], r_d[sub], w_down=w_down) * (sc[Ms_d[sub]] / sc[l])[:, None]
                            wb = w_d[sub]
                            pp, pn = rn * (wb @ Ap_b), rn * (wb @ An_b)
                            parts = torch.cat([pp, pn], 1) if P == 2 else pp + pn
                            out["mlp"][di] += parts.sum(1)
                            nid[di], nval[di] = keep_top(nid[di], nval[di], ids, parts, RANK)
                        del Ap_b, An_b
                del w_down
                continue

            # Dense model MLP at layer l (hoist write matrix once per layer for cast=True stacks)
            w_l = flow.layer_write(l, dev)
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

            ms_l = cap.get(("mlp", l))
            for (s_idx, pos_s, wt_s, Ms_s, r_s, db_s, Fs, Ks, p0, w0), os_all, w_s_l in zip(sparse_infos, os_all_list, w_s_l_list):
                os_ = os_all[l]
                if os_ >= Fs:
                    continue
                ids = l * P * f + torch.arange(P * f, device=dev)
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
                        nid[si], nval[si] = keep_top(nid[si], nval[si], ids, parts, RANK)

            if dense is not None and od < Fd:
                A = a * ms_l[..., None] if ms_l is not None else a
                Ap, An = A.clamp_min(0), A.clamp_max(0)
                del A
                ids = l * P * f + torch.arange(P * f, device=dev)
                w_use, w_off = (w_d_l, od) if is_bar else (w_d, 0)
                for s in range(od, Fd, step):
                    e = min(s + step, Fd)
                    di = d_idx[s:e]
                    kd = flow.mlp_gains[l] if is_bar else (sc[Ms_d[s:e]] / sc[l])[:, None]
                    rn = flow.layer_reads(r_d[s:e], l, write=w_l) * kd
                    pp, pn = rn * mix_d(Ap, s, e, w_use, w_off), rn * mix_d(An, s, e, w_use, w_off)
                    parts = torch.cat([pp, pn], 1) if P == 2 else pp + pn
                    out["mlp"][di] += parts.sum(1)
                    nid[di], nval[di] = keep_top(nid[di], nval[di], ids, parts, RANK)
                del Ap, An
            del a, w_l
        return out | {"ntop": (nid, nval), "atop": (aid, aval), "with": (wid, wl)}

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
            n, j = (wl > 0).nonzero(as_tuple=True)
            if len(n):
                m_w = fM[n].cpu()
                r_w = fr[n].cpu()
                i_w = wid[n, j].int().cpu()
                for m in m_w.unique().tolist():
                    at_m = m_w == m
                    self.sparse["with"][m].append((r_w[at_m], i_w[at_m]))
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
        through = torch.tensor([(g.deltanet and self.QW > 0) or l in self.kq_layers for l, g in enumerate(geometry.layout(MODEL))])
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

    def looked_columns(self, doc: torch.Tensor, pos: torch.Tensor, sp: torch.Tensor, share: torch.Tensor, prefix: str = "") -> dict:
        """``src_pos`` (int16), ``src_share`` (tf32-rounded float32), ``src_tokens``, ``src_contexts`` (native
        ``list<string>``) from the acts table's ``top_doc`` and ``top_pos`` and each top firing's looked-at position
        ``sp`` and share (``[rows, TOP]``)."""
        cols = {f"{prefix}src_pos": fixed(sp.to(torch.int16)), f"{prefix}src_share": fixed(round_tf32(share))}
        docs = self.docs or []
        tok = tokenizer()
        dec = functools.cache(lambda i: tok.decode([i]))
        doc, pos, sp = doc.tolist(), pos.tolist(), sp.tolist()
        cols[f"{prefix}src_tokens"] = pa.array([" | ".join(f"{dec(x)!r}×{c}" for x, c in Counter(
            int(docs[d][s_]) for d, s_ in zip(dr, sr) if s_ >= 0).most_common(5)) for dr, sr in zip(doc, sp)])
        entries, counts = [], []
        n_docs = len(docs)
        for dr, pr, sr in zip(doc, pos, sp):
            n0 = len(entries)
            for d, p, s_ in zip(dr[:N_CONTEXTS], pr[:N_CONTEXTS], sr[:N_CONTEXTS]):
                if 0 <= d < n_docs:
                    entries.append((d, p, s_ if s_ >= 0 else None))
            counts.append(len(entries) - n0)
        dec_ctx = batch_contexts(tok, docs, entries)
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
