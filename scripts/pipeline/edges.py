"""Direct weight edges between MLP neuron poles and attention heads, and OV neurons, QK neurons and experts where a
model has them (pipeline stage 16; findings §12).

The residual stream is a sum: what a neuron or head writes reaches every later reader's input, so the direct
path between any two units is determined by their weights. Two tables are written:

- ``mlp_neurons/edges/L<layer>.parquet`` (a row per pole):
  - ``in_mlp_*``, ``out_mlp_*``: the ``TOP`` earlier/later MLP poles (``_layer``, ``_neuron``, ``_pole``, ``_push``,
    ``_cos``, signed);
  - ``in_head_*``: the ``TOP`` earlier/same-layer heads pushing this pole (``attn -> MLP``; same layer in sequential
    blocks, earlier only in parallel blocks);
  - ``{v,q,k}_out_head_*``: the ``TOP`` later heads this pole pushes per receiving channel (``MLP -> attn``).
- ``heads/edges.parquet`` (a row per query head, via ``head_keys`` / ``write_heads``):
  - ``{v,q,k}_in_mlp_*``: the ``TOP`` earlier MLP poles pushing this head's value, query or key channel
    (``MLP -> attn``);
  - ``out_mlp_*``: the ``TOP`` same/later MLP poles this head pushes (``attn -> MLP``);
  - ``{v,q,k}_in_head_*``, ``{v,q,k}_out_head_*``: the ``TOP`` earlier/later heads per receiving channel
    (``attn -> attn``).

``--site ov`` adds a gated mixer's OV neurons (``neuron_lens.ov_neurons``), rank one as an MLP neuron is: a write (its
output projection's column, landing at the layer's MLP input) and two reads at the mixer's input, its value row
(channel ``v``: what it copies from the positions its head attends to, signed by pole) and its gate row (channel ``g``:
what opens it at its own position, without its head's shared part, as ``08_reads.py``'s ``gate_*``; both poles alike, the
gate's activation being increasing). Pole edges as above, with each receiving metric (``in`` for OV neurons). A
unit's two poles read the same value row with opposite signs and share the gate row, so an edge into an OV neuron
is an edge into the unit: in a list of targets, a value edge names the pole it pushes (``_pole`` its sign, ``_cos`` and
``_push`` positive) and a gate edge has ``_pole`` 0 (it opens both, or closes both where negative); a pole's in-lists are
its unit's, the value's signed by the pole.

- ``ov_neurons/edges/L<layer>.parquet``: ``{v,g}_in_mlp_*`` (earlier MLP poles pushing a channel), ``{v,g}_in_ov_*``
  (earlier OV neurons), ``out_mlp_*`` (same-layer and later MLP poles it pushes), ``{v,g}_out_ov_*`` (later
  OV neurons' channels it pushes), each list ``_layer``, ``_neuron``, ``_pole``, ``_push``, ``_cos``;
- ``mlp_neurons/edges/L<layer>.parquet`` gains ``in_ov_*`` (OV neurons pushing a pole) and ``{v,g}_out_ov_*``.

``--site qk`` adds a Gated DeltaNet's QK neurons (``neuron_lens.qk_neurons``), rank one on each side: the key row
and the query row at the mixer's input (``qk_neurons.read_rows``, as ``08_reads.py``'s ``k_read_*`` and ``q_read_*``),
each signed by pole as an OV neuron's value row is. A QK neuron's write is filled by its context (its slot's
content), so it has no weight edges out; what it feeds is ``17_firings.py``'s ``q_feeds_ov_*``.

- ``qk_neurons/edges/L<layer>.parquet``: ``{k,q}_in_mlp_*`` (earlier MLP poles pushing a side's row) and
  ``{k,q}_in_ov_*`` (earlier OV neurons);
- ``mlp_neurons/edges/L<layer>.parquet`` and ``ov_neurons/edges/L<layer>.parquet`` gain ``{k,q}_out_qk_*``, the later
  QK neurons' sides they push, a list naming the pole pushed as a value edge does.

``--site kq`` adds a gated softmax attention's K and Q neurons (``neuron_lens.kq_neurons``) the same way: each a
filter of its head's keys or queries after their norms, rank one at the mixer's input (``kq_neurons.read_rows``),
signed by pole. Their writes are the attention they move, in context: ``17_firings.py``'s ``feeds_ov_*``.

- ``k_neurons/edges/L<layer>.parquet`` and ``q_neurons/edges/L<layer>.parquet``: ``in_mlp_*`` and ``in_ov_*``;
- ``mlp_neurons/edges/L<layer>.parquet`` and ``ov_neurons/edges/L<layer>.parquet`` gain ``out_k_*`` and ``out_q_*``.

``--site experts`` adds a sparse model's experts, read as heads are. An expert's mean map ``M_e = W_down,e (diag(cg)
W_gate,e + diag(cu) W_up,e)`` (its MLP neurons' RelP factors averaged where it is routed, ``08_reads.py``'s) is factored as a
head's OV is (``expert_ops``, full rank): a write factor with ``src srcᵀ = M S_in² Mᵀ`` and a receiving factor with
``oᵀ o = Mᵀ S_w⁻² M``. An expert receives on two channels: its output (``o``, unsigned, as a head's channels) and its
router (``r``: the router's row less the rows' mean, the margin that alone sets the routing; rank one, so signed from a
pole as a pole's read is, unsigned from a head or an expert). It writes into later poles, heads and experts as a head
does, its push from its typical write length (the median of its top ``TYPICAL`` outputs, the routing weight included).

- ``experts/edges.parquet`` (a row per expert): ``{o,r}_in_mlp_*`` (earlier MLP poles), ``{o,r}_in_head_*`` (heads up
  to its layer), ``{o,r}_in_expert_*`` (earlier experts), ``out_mlp_*`` (later MLP poles), ``{v,q,k}_out_head_*`` (later heads),
  ``{o,r}_out_expert_*`` (later experts); a list of experts is ``_layer``, the expert (the list's own name), ``_push``,
  ``_cos``, as a list of heads is;
- ``mlp_neurons/edges/L<layer>.parquet`` gains ``in_expert_*`` and ``{o,r}_out_expert_*``, ``heads/edges.parquet``
  ``{v,q,k}_in_expert_*`` and ``{o,r}_out_expert_*``;
- ``data/summary/edges_experts_<model>.log``: per band the share of units with an edge and the top |cos|, and the
  experts' effective ranks (their mean maps' in the metrics, ``(Σσ²)² / Σσ⁴``).

Every edge uses the residual's metric at the receiving site (``mid`` for MLPs, ``in`` for heads; ``neuron_lens.metric``,
findings §29). Pole→pole edges keep their signed cosine and ``|cos| ≥ SIGMAS/√d`` floor. Edges involving heads use
gauge-invariant, GQA-distinct effective operators (``neuron_lens.heads.operators``), the unsigned Frobenius
composition score ``cos = ‖B A‖_F / (‖B‖_F ‖A‖_F)``, a Haar-rotation tail-matched floor on ``cos²`` matching the
``SIGMAS`` upper-tail probability for each pair's effective ranks, and modeled RMS ``push = cos · a_t · gain / rms_t``.
Per band into ``data/summary/edges_<model>.{log,json}``.

    python scripts/pipeline/edges.py [--device mps] [--site ov|qk|kq|experts]
"""
import argparse
import functools
import json
import math
import time

import pyarrow.parquet as pq
import torch

from neuron_lens import device as dev_util
from neuron_lens.data import corpus
from neuron_lens.estimator import metric
from neuron_lens.models import anatomy, arch, experts
from neuron_lens.units import heads as head_ops, kq as kq_neurons, ov as ov_neurons, qk as qk_neurons
from neuron_lens.data.catalog import (
    MODEL,
    TOP,
    TYPICAL,
    acts_path,
    column,
    documents,
    expert_keys,
    expert_table,
    fixed,
    gridded,
    head_keys,
    head_table,
    lobe_signs,
    neuron_dtype,
    neuron_keys,
    neuron_table,
    ov_signs,
    write,
    write_heads,
)
from neuron_lens.units.mlp import directions, poles as layer_poles, writes as mlp_writes
from neuron_lens.paths import SUMMARY

STEM = arch.stem(MODEL)
SIGNS = arch.signs(MODEL)
P = len(SIGNS)  # an MLP neuron's poles
CHANNELS = ("v", "q", "k")
SIGMAS = 5.0
RMS_DOCS = 64
STORE = 2**34  # bytes of lists and writes kept on the device; past it (a sparse model's) they wait on the CPU


def _tile(dev) -> int:
    """Element budget for one fp32 cosine block, capped at ~1 GiB (or 1/16 of GPU memory) to avoid OOM spikes."""
    mem = dev_util.total_memory(dev)
    return min(2**28, max(2**23, mem // 64)) if mem else 2**28


@torch.inference_mode()
def residual_stats(dev) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(rms_mid, rms_in, mlp_scale, scalars, attn_scale)``, each ``[L]``: the median RMS of the residual entering each
    layer's MLP (``mid``) and mixer (``in``), the median scale of the norm after its MLP and after its mixer (1 where
    none follows), over ``RMS_DOCS`` documents spread through the catalog's (positions from 1), and each layer's scalar.
    Reuses the cached values recorded by ``activations.py`` when present in ``data/acts/<model>.pt`` (saving a full
    model load)."""
    if acts_path().exists():
        saved = torch.load(acts_path(), weights_only=False, map_location="cpu", mmap=True)
        rs = saved.get("state", {}).get("extra", {}).get("residual_stats")
        if rs is not None and len(rs) == 5:
            print(f"{time.strftime('%H:%M:%S')} residual_stats: loaded from {acts_path().name}", flush=True)
            return tuple(torch.as_tensor(t, dtype=torch.float32) for t in rs)
    lm, stack = arch.load_model(MODEL, dev, eager=False)
    seen_mid = [[] for _ in stack.layers]
    seen_in = [[] for _ in stack.layers]
    scales = [[] for _ in stack.layers]
    ascales = [[] for _ in stack.layers]
    valid = [None]  # [B, T - 1] bool mask of real positions from 1

    def keep_scale(mod, a, o, i, lay):
        s = arch.mlp_scale(lay, o)
        if s is not None:
            scales[i].append(s[:, 1:][valid[0]].cpu())

    def keep_attn_scale(mod, a, o, i, lay):
        t = o[0] if isinstance(o, tuple) else o
        s = arch.attn_scale(lay, t)
        if s is not None:
            ascales[i].append(s[:, 1:][valid[0]].cpu())
    hooks = []
    for i, lay in enumerate(stack.layers):
        p = anatomy.parts(lay)
        n1 = anatomy.module(lay, p.n1)
        if n1 is not None:
            hooks.append(n1.register_forward_pre_hook(
                lambda mod, a, i=i: seen_in[i].append(
                    arch.centre(a[0][:, 1:][valid[0]].float(), MODEL).pow(2).mean(-1).sqrt().cpu())))
        else:
            hooks.append(lay.register_forward_pre_hook(
                lambda mod, a, kw, i=i: seen_in[i].append(
                    arch.centre((a[0] if a else kw["hidden_states"])[:, 1:][valid[0]].float(), MODEL).pow(2).mean(-1).sqrt().cpu()),
                with_kwargs=True))
        hooks.append(arch.mid_point(lay).register_forward_pre_hook(
            lambda mod, a, i=i: seen_mid[i].append(
                arch.centre(a[0][:, 1:][valid[0]].float(), MODEL).pow(2).mean(-1).sqrt().cpu())))
        hooks.append(lay.mlp.register_forward_hook(lambda mod, a, o, i=i, lay=lay: keep_scale(mod, a, o, i, lay)))
        if p.post1 is not None:
            hooks.append(anatomy.module(lay, p.mixer).register_forward_hook(
                lambda mod, a, o, i=i, lay=lay: keep_attn_scale(mod, a, o, i, lay)))
    docs = documents()
    picked = docs[::max(1, len(docs) // RMS_DOCS)][:RMS_DOCS]
    bs = 16
    for s0 in range(0, len(picked), bs):
        batch = picked[s0:s0 + bs]
        ids, mask = corpus.batch(batch)
        ids, mask = ids.to(dev), mask.to(dev)
        valid[0] = mask[:, 1:].bool()
        stack(input_ids=ids, attention_mask=mask)
    for h in hooks:
        h.remove()
    scalars = torch.tensor([arch.layer_scale(lay) for lay in stack.layers])
    del lm, stack
    return (torch.stack([torch.cat(s).median() for s in seen_mid]),
            torch.stack([torch.cat(s).median() for s in seen_in]),
            torch.stack([torch.cat(s).median() if s else torch.tensor(1.0) for s in scales]),
            scalars,
            torch.stack([torch.cat(s).median() if s else torch.tensor(1.0) for s in ascales]))


@functools.cache
def _cos_floor_consts(sigmas: float) -> tuple[float, float]:
    alpha = math.erfc(sigmas / math.sqrt(2.0))
    z = float(math.sqrt(2.0) * torch.special.erfinv(torch.tensor(1.0 - 2.0 * alpha, dtype=torch.float64)).item())
    return math.log(alpha), z


def cos_floor(p2: torch.Tensor | float, q2: torch.Tensor | float, d: int, sigmas: float = SIGMAS) -> torch.Tensor:
    """Tail-matched significance floor on ``cos = ‖B A‖_F / (‖B‖_F ‖A‖_F)`` under Haar rotations of ``ℝ^d``,
    matching ``P(|Z| ≥ sigmas)`` for the exact null mean ``1/d`` and variance
    ``2 (p2 − 1/d)(q2 − 1/d) / ((d − 1)(d + 2))`` via moment-matched scaled χ²_ν (exact ``sigmas/√d`` at ν = 1)."""
    at = next((x.device for x in (p2, q2) if isinstance(x, torch.Tensor)), None)
    mps = lambda x: isinstance(x, torch.Tensor) and x.device.type == "mps"
    p2, q2 = (x.cpu() if mps(x) else x for x in (p2, q2))  # in fp64, which MPS lacks
    dev = next((x.device for x in (p2, q2) if isinstance(x, torch.Tensor)), None)
    p2 = torch.as_tensor(p2, dtype=torch.float64, device=dev)
    q2 = torch.as_tensor(q2, dtype=torch.float64, device=dev)
    p2, q2 = torch.broadcast_tensors(p2, q2)
    mu = 1.0 / d
    var = (2.0 * (p2 - mu).clamp_min(1e-12) * (q2 - mu).clamp_min(1e-12)) / ((d - 1.0) * (d + 2.0))
    nu = (2.0 * mu * mu / var).clamp_min(1.0)
    log_alpha, z = _cos_floor_consts(sigmas)
    a = 0.5 * nu
    x = torch.where(nu <= 1.001, torch.full_like(nu, 0.5 * sigmas * sigmas),
                    a * (1.0 - 2.0 / (9.0 * nu) + z * (2.0 / (9.0 * nu)).sqrt()).pow(3))
    lg = torch.lgamma(a)
    for _ in range(5):
        sf = torch.special.gammaincc(a, x).clamp_min(1e-300)
        log_pdf = (a - 1.0) * x.clamp_min(1e-30).log() - x - lg
        step = (sf.log() - log_alpha) * sf / log_pdf.exp().clamp_min(1e-300)
        x = (x + step).clamp_min(1e-12)
    floor = (2.0 * x / (nu * d)).sqrt().float()
    return floor if at is None else floor.to(at)


_BAR_STATS_CACHE: list[dict | None] = []


def _bar_stats(dev) -> dict | None:
    """Mean BAR routing weights and branch gains (for BAR models), cached from ``acts.pt`` or ``edges_<model>.json``."""
    if not arch.is_bar(MODEL):
        return None
    if _BAR_STATS_CACHE:
        return _BAR_STATS_CACHE[0]
    p = SUMMARY / f"edges_{STEM}.json"
    if p.exists():
        d = json.loads(p.read_text())
        if "bar_stats" in d and d["bar_stats"] is not None:
            _BAR_STATS_CACHE.append(d["bar_stats"])
            return d["bar_stats"]
    if acts_path().exists():
        saved = torch.load(acts_path(), weights_only=False, map_location="cpu", mmap=True)
        bs = saved.get("state", {}).get("extra", {}).get("bar_stats")
        if bs is not None:
            _BAR_STATS_CACHE.append(bs)
            return bs
    # Fallback: measure directly over RMS_DOCS documents
    lm, stack = arch.load_model(MODEL, dev, eager=False)
    L = len(stack.layers)
    bar_rwa, bar_rwm = [[] for _ in range(L)], [[] for _ in range(L)]
    valid = [None]
    hooks = []
    for i_l, lay in enumerate(stack.layers):
        if getattr(lay, "attn_router", None) is not None:
            hooks.append(lay.attn_router.register_forward_hook(
                lambda mod, a, o, i_l=i_l: bar_rwa[i_l].append(o[1].permute(1, 2, 0)[:, 1:][valid[0]].float().cpu())))
        if getattr(lay, "mlp_router", None) is not None:
            hooks.append(lay.mlp_router.register_forward_hook(
                lambda mod, a, o, i_l=i_l: bar_rwm[i_l].append(o[1].permute(1, 2, 0)[:, 1:][valid[0]].float().cpu())))
    docs = documents()
    picked = docs[::max(1, len(docs) // RMS_DOCS)][:RMS_DOCS]
    with torch.inference_mode():
        for s0 in range(0, len(picked), 16):
            ids, mask = corpus.batch(picked[s0:s0 + 16])
            ids, mask = ids.to(dev), mask.to(dev)
            valid[0] = mask[:, 1:].bool()
            stack(input_ids=ids, attention_mask=mask)
    for h in hooks:
        h.remove()
    bs = {
        "rbs": int(stack.config.routing_block_size),
        "attn_gains": [float(lay.attn_gain()) for lay in stack.layers],
        "mlp_gains": [float(lay.mlp_gain()) for lay in stack.layers],
        "rw_a": [None if not bar_rwa[i_l] else torch.cat(bar_rwa[i_l]).mean(0).tolist() for i_l in range(L)],
        "rw_m": [None if not bar_rwm[i_l] else torch.cat(bar_rwm[i_l]).mean(0).tolist() for i_l in range(L)],
    }
    del lm, stack
    _BAR_STATS_CACHE.append(bs)
    return bs


def _path_gain(src_l: int, src_kind: str, dst_m: int, dst_kind: str,
               mlp_scale: torch.Tensor, scalars: torch.Tensor, attn_scale: torch.Tensor,
               bar: dict | None) -> float:
    """Inter-layer path gain from source ``(src_l, 'mlp'|'attn')`` to destination ``(dst_m, 'mid'|'in')``."""
    if bar is not None:
        rw = bar["rw_m"][dst_m] if dst_kind == "mid" else bar["rw_a"][dst_m]
        slot = 1 + (src_l // bar["rbs"])
        w = 1.0 if rw is None else float(rw[slot])
        if src_kind == "mlp":
            return float(mlp_scale[src_l].item()) * float(bar["mlp_gains"][src_l]) * w
        return float(attn_scale[src_l].item()) * float(bar["attn_gains"][src_l]) * w
    if src_kind == "mlp":
        return float((mlp_scale[src_l] * scalars[src_l + 1:dst_m].prod()).item())
    return float((attn_scale[src_l] * scalars[src_l:dst_m].prod()).item())


def load_stats(dev) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``residual_stats`` from ``edges_<model>.json`` when saved there (``--site ov|qk|experts`` after ``mlp``), else
    computed once from the model."""
    p = SUMMARY / f"edges_{STEM}.json"
    if p.exists():
        d = json.loads(p.read_text())
        if all(k in d for k in ("rms", "rms_in", "mlp_scale", "scalars", "attn_scale")):
            return tuple(torch.tensor(d[k], dtype=torch.float32) for k in ("rms", "rms_in", "mlp_scale", "scalars", "attn_scale"))
    return residual_stats(dev)


def write_poles(layer: int, dev) -> tuple[torch.Tensor, torch.Tensor]:
    """A layer's writes ``[d, f]`` (loading only ``down_proj``) and each pole's ``act_top`` ``[P·f]``."""
    act = torch.from_numpy(pq.read_table(neuron_table("acts", layer), columns=["act_top"]).column(0).to_numpy().copy()).float()
    return mlp_writes(MODEL, layer, dev), act.to(dev)


def poles(layer: int, dev) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A layer's writes ``[d, f]``, each pole's ``act_top`` (``[P·f]``, ``+`` poles first), its read covectors at unit
    length in the metric at its MLP input ``[P·f, d]`` and that metric ``[d]``."""
    p = layer_poles(MODEL, layer, lobe_signs(layer), dev)
    act = torch.from_numpy(pq.read_table(neuron_table("acts", layer), columns=["act_top"]).column(0).to_numpy().copy()).float()
    read = p["cov"] / metric.cov_norm(p["cov"], p["s2"]).clamp_min(1e-30)
    return p["write"], act.to(dev), read, p["s2"]


def merge(best: tuple, new: tuple, k: int) -> tuple:
    """Keep the ``k`` highest scores of two ``(score, id, push, cos)`` lists, row by row."""
    cat = [torch.cat([a, b], 1) for a, b in zip(best, new)]
    top = cat[0].topk(k, dim=1).indices
    return tuple(c.gather(1, top) for c in cat)


def _empty(n: int, k: int, device) -> tuple:
    return (torch.full((n, k), -1.0, device=device), torch.full((n, k), -1, device=device),
            torch.full((n, k), float("nan"), device=device), torch.full((n, k), float("nan"), device=device))


def compute(k: int, dev, stats: tuple | None = None) -> tuple[list, list, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Every layer's pole→pole in- and out-lists, ``(score, id, push, cos)`` each ``[P·f, k]``; ids are
    ``layer · P·f + row`` (rows in table order), scores ``|push|`` or −1 below the floor. And the null,
    ``[L, 2, P·f]``: each pole's largest |cos| with the layer before's writes, and with them rotated at random."""
    dev_util.enable_tf32(dev)
    rms, _rms_in, mlp_scale, scalars, attn_scale = residual_stats(dev) if stats is None else stats
    bar = _bar_stats(dev)
    L = len(rms)
    tile = _tile(dev)
    first = poles(0, dev)
    d, f = first[0].shape
    store = "cpu" if L * P * f * (k * 20 + d * 2) > STORE else dev
    to = lambda x, where: tuple(t.to(where) for t in x)
    units = {0: to(first[:2], store)}
    del first

    def unit(w, s2):
        nrm = metric.vec_norm(w.T, s2).squeeze(1)
        return w / nrm.clamp_min(1e-30)[None, :], nrm
    floor = SIGMAS / d ** 0.5
    ins, outs = [_empty(P * f, k, store) for _ in range(L)], [_empty(P * f, k, store) for _ in range(L)]
    rot = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(0)))[0].to(dev)
    prev = torch.full((L, 2, P * f), float("nan"))
    cb = f if (P * f) ** 2 <= tile else max(1, tile // (P * f * P))
    t0 = time.perf_counter()
    for m in range(1, L):
        wm, am, read, s2 = poles(m, dev)
        units[m] = to((wm, am), store)
        del wm, am
        read_w = metric.whiten_cov(read, s2)
        in_m = to(ins[m], dev)
        for l in range(m):
            w, norm = unit(units[l][0].to(dev), s2)
            size = units[l][1].to(dev) * torch.cat([norm] * P)
            gain = _path_gain(l, "mlp", m, "mid", mlp_scale, scalars, attn_scale, bar), rms[m].item()
            out_l = to(outs[l], dev)
            near = torch.full((2, P * f), -torch.inf, device=dev)
            for c0 in range(0, f, cb):
                c1 = min(c0 + cb, f)
                g_scale = gain[0] / gain[1]
                c = read @ w[:, c0:c1]  # [P·f, c1-c0]
                ac = c.abs()
                if l == m - 1:
                    near[0] = torch.maximum(near[0], ac.amax(1))
                    near[1] = torch.maximum(near[1], (read_w @ (rot @ metric.whiten_vec(w[:, c0:c1], s2, dim=0))).abs().amax(1))
                ok = ac >= floor
                # Out-edges: for each source neuron n, |push[i, p·f+n]| = |c[i, n]| · size[p·f+n] · g_scale is
                # monotone in |c[i, n]| across all target rows i, so both poles share one contiguous dim=1 topk.
                c_ok = torch.where(ok, ac, -1.0)
                top_out = c_ok.T.contiguous().topk(min(k, c.shape[0]), dim=1).indices  # [c1-c0, k]
                c_out = c.T.gather(1, top_out)  # [c1-c0, k]
                ok_out = c_out.abs() >= floor
                g_sgn = -1.0 if g_scale < 0 else 1.0
                g_abs = abs(g_scale)
                for p_idx, sgn in enumerate(SIGNS):
                    cols_p = torch.arange(c0, c1, device=dev) + p_idx * f
                    sz_p = size[cols_p]  # [c1-c0]
                    # In-edges for this pole sign: fold sign(g_scale) into cos so cos and push always match in sign
                    sc_in = torch.where(ok & (sz_p > 0) & (g_abs > 0), ac * (sz_p * g_abs), -1.0)
                    top_in = sc_in.topk(min(k, sc_in.shape[1]), dim=1).indices
                    c_in = (sgn * g_sgn) * c.gather(1, top_in)
                    p_in = c_in * (sz_p[top_in] * g_abs)
                    in_m = merge(in_m, (sc_in.gather(1, top_in), l * P * f + cols_p[top_in], p_in, c_in), k)
                    # Out-edges for this pole sign
                    cos_p = (sgn * g_sgn) * c_out
                    push_p = cos_p * (sz_p[:, None] * g_abs)
                    sc_out = torch.where(ok_out & (sz_p[:, None] > 0) & (g_abs > 0), push_p.abs(), -1.0)
                    new = merge(tuple(t[cols_p] for t in out_l), (sc_out, m * P * f + top_out, push_p, cos_p), k)
                    for t, v in zip(out_l, new):
                        t[cols_p] = v
                del c, ac, ok, c_ok, top_out, c_out, ok_out
            if l == m - 1:
                prev[m] = near.cpu()
            outs[l] = to(out_l, store)
            del out_l, w
        ins[m] = to(in_m, store)
        del read
        print(f"{time.strftime('%H:%M:%S')} L{m}: in from L0-L{m - 1}, {time.perf_counter() - t0:.0f}s", flush=True)
    return [tuple(t.cpu() for t in x) for x in ins], [tuple(t.cpu() for t in x) for x in outs], rms, mlp_scale, prev


def _head_write_lengths(ops: list[dict], s2: torch.Tensor, h_out: torch.Tensor | None,
                        out_top: torch.Tensor, geo: list, l: int) -> torch.Tensor:
    """``[Hl]``: each head's typical high-firing write length in the receiving metric ``s2``."""
    Hl = geo[l].q_heads
    if h_out is not None:
        o = h_out[l, :Hl, :TYPICAL].to(s2.device, torch.float32)  # [Hl, TYPICAL, d]
        return metric.whiten_vec(o, s2).norm(dim=-1).median(dim=-1).values
    src = ops[l]["src"]  # [Hl, d, hd]
    raw_f = src.flatten(1).norm(dim=1).clamp_min(1e-30)
    met_f = metric.whiten_vec(src, s2, dim=1).flatten(1).norm(dim=1)
    return out_top[l, :Hl].to(s2.device) * (met_f / raw_f)


def compute_head_edges(k: int, dev, stats: tuple) -> dict:
    """Direct weight edges involving attention heads: ``attn -> MLP``, ``MLP -> attn`` and ``attn -> attn``,
    using gauge-invariant effective head operators (``neuron_lens.heads.operators``) and Haar tail-matched floors."""
    dev_util.enable_tf32(dev)
    rms_mid, rms_in, mlp_scale, scalars, attn_scale = stats
    bar = _bar_stats(dev)
    geo = arch.layout(MODEL)
    L, H = len(geo), arch.max_heads(MODEL)
    par = int(arch.parallel(MODEL))
    d, f = arch.text_config(MODEL).hidden_size, experts.width(MODEL)
    st = extra = h_out = None
    if acts_path().exists():
        saved = torch.load(acts_path(), weights_only=False, map_location="cpu", mmap=True)
        st, extra = saved["state"]["total"], saved["state"]["extra"]
        h_out = saved["state"]["top"]["h_out"]  # [L, H, TOP, d]
    out_top = gridded(pq.read_table(head_table("acts"), columns=["out_top"]).column(0).to_numpy().copy()).float()
    ops = [head_ops.operators(MODEL, g, st, extra, dev) for g in geo]
    store = "cpu" if L * P * f * (k * 20 + d * 2) > STORE else dev
    to = lambda x, where: tuple(t.to(where) for t in x)
    n_in_head = [_empty(P * f, k, store) for _ in range(L)]
    n_out_head = {c: [_empty(P * f, k, store) for _ in range(L)] for c in CHANNELS}
    h_in_pole = {c: _empty(L * H, k, dev) for c in CHANNELS}
    h_out_pole = _empty(L * H, k, dev)
    h_in_head = {c: _empty(L * H, k, dev) for c in CHANNELS}
    h_out_head = {c: _empty(L * H, k, dev) for c in CHANNELS}

    # Preload per-layer MLP neuron writes & act_top (on CPU if sparse).
    n_writes, n_acts = [], []
    for l in range(L):
        w, act = write_poles(l, dev)
        n_writes.append(w.to(store))
        n_acts.append(act.to(store))
    t0 = time.perf_counter()

    # 1. attn -> MLP: heads of layer l <= m - par into poles of layer m.
    for m in range(par, L):
        _, _, read, s2 = poles(m, dev)  # [P·f, d]
        in_m = to(n_in_head[m], dev)
        for l in range(m - par + 1):
            Hl, hd = geo[l].q_heads, geo[l].head_dim
            src = ops[l]["src"]  # [Hl, d, hd]
            unorm, p2 = _factor_stats(src, s2)
            num = (read @ src.permute(1, 0, 2).reshape(d, Hl * hd)).view(P * f, Hl, hd).norm(dim=-1)  # [P·f, Hl]
            cos = num / unorm[None, :]
            fl = cos_floor(p2, 1.0, d, SIGMAS)[None, :]
            a_t = _head_write_lengths(ops, s2, h_out, out_top, geo, l)
            gain = abs(_path_gain(l, "attn", m, "mid", mlp_scale, scalars, attn_scale, bar))
            push = cos * a_t[None, :] * gain / rms_mid[m].item()
            score = torch.where((cos >= fl) & (push > 0), push, -1.0)
            h_ids = l * H + torch.arange(Hl, device=dev)
            top = score.topk(min(k, Hl), dim=1).indices
            in_m = merge(in_m, (score.gather(1, top), h_ids[top], push.gather(1, top), cos.gather(1, top)), k)
            top = score.T.contiguous().topk(min(k, P * f), dim=1).indices  # [Hl, k]
            pick = lambda t, top=top: t.T.gather(1, top)
            h_rows = l * H + torch.arange(Hl, device=dev)
            new = merge(tuple(t[h_rows] for t in h_out_pole), (pick(score), m * P * f + top, pick(push), pick(cos)), k)
            for t, v in zip(h_out_pole, new):
                t[h_rows] = v
        n_in_head[m] = to(in_m, store)
        del read

    # 2. MLP -> attn and attn -> attn: precompute per-layer receiving head factors once, then iterate source layer l
    # outer so n_writes[l] and n_out_head[c][l] cross PCIe once instead of L - l times.
    recvs, s2_ins = {}, {}
    s2_store = "cpu" if L * 3 * d * d * 4 > STORE else dev
    for m in range(1, L):
        Hm = geo[m].q_heads
        s2_m = metric.s2(MODEL, "in", m, dev)
        recvs[m] = {}
        for c in CHANNELS:
            R = ops[m][c]  # [Hm, r, d]
            r = R.shape[1]
            rnorm, q2 = _recv_stats(R, s2_m)
            fl_mlp = cos_floor(1.0, q2, d, SIGMAS)[:, None]  # [Hm, 1]
            recvs[m][c] = (R.reshape(Hm * r, d), r, rnorm, q2, fl_mlp)
        s2_ins[m] = metric.to(s2_m, s2_store)
    for l in range(L - 1):
        # 2a. MLP[l] -> attn[m > l]
        w_l = n_writes[l].to(dev)
        act_l = n_acts[l].to(dev)
        out_l = {c: to(n_out_head[c][l], dev) for c in CHANNELS}
        p_ids = l * P * f + torch.arange(P * f, device=dev)
        for m in range(l + 1, L):
            Hm, s2, rm = geo[m].q_heads, metric.to(s2_ins[m], dev), rms_in[m].item()
            h_rows_m = m * H + torch.arange(Hm, device=dev)
            wnorm = metric.vec_norm(w_l.T, s2).squeeze(1).clamp_min(1e-30)
            w_u = w_l / wnorm[None, :]
            size = act_l * torch.cat([wnorm] * P)  # [P·f]
            gain_n = abs(_path_gain(l, "mlp", m, "in", mlp_scale, scalars, attn_scale, bar))
            for c in CHANNELS:
                R_flat, r, rnorm, q2, fl = recvs[m][c]
                cos_n = (R_flat @ w_u).view(Hm, r, f).norm(dim=1) / rnorm[:, None]  # [Hm, f]
                cos = cos_n.repeat(1, P)  # [Hm, P·f]
                push = cos * size[None, :] * gain_n / rm
                score = torch.where((cos >= fl) & (push > 0), push, -1.0)
                top = score.topk(min(k, P * f), dim=1).indices
                new = merge(tuple(t[h_rows_m] for t in h_in_pole[c]),
                            (score.gather(1, top), p_ids[top], push.gather(1, top), cos.gather(1, top)), k)
                for t, v in zip(h_in_pole[c], new):
                    t[h_rows_m] = v
                top = score.T.contiguous().topk(min(k, Hm), dim=1).indices  # [P·f, min(k, Hm)]
                pick = lambda t, top=top: t.T.gather(1, top)
                out_l[c] = merge(out_l[c], (pick(score), h_rows_m[top], pick(push), pick(cos)), k)
                del cos_n, cos, push, score
            del w_u
        for c in CHANNELS:
            n_out_head[c][l] = to(out_l[c], store)
        del w_l, act_l, out_l

        # 2b. attn[l] -> attn[m > l]
        Hl, hd1 = geo[l].q_heads, geo[l].head_dim
        src = ops[l]["src"]  # [Hl, d, hd1]
        src_flat = src.permute(1, 0, 2).reshape(d, Hl * hd1)
        h_rows_l = l * H + torch.arange(Hl, device=dev)
        for m in range(l + 1, L):
            Hm, s2, rm = geo[m].q_heads, metric.to(s2_ins[m], dev), rms_in[m].item()
            h_rows_m = m * H + torch.arange(Hm, device=dev)
            unorm, p2 = _factor_stats(src, s2)
            a_t = _head_write_lengths(ops, s2, h_out, out_top, geo, l)
            gain_h = abs(_path_gain(l, "attn", m, "in", mlp_scale, scalars, attn_scale, bar))
            for c in CHANNELS:
                R_flat, r, rnorm, q2, _ = recvs[m][c]
                num = (R_flat @ src_flat).view(Hm, r, Hl, hd1).pow(2).sum((1, 3)).sqrt()  # [Hm, Hl]
                cos = num / (rnorm[:, None] * unorm[None, :])
                fl = cos_floor(p2[None, :], q2[:, None], d, SIGMAS)
                push = cos * a_t[None, :] * gain_h / rm
                score = torch.where((cos >= fl) & (push > 0), push, -1.0)
                top = score.topk(min(k, Hl), dim=1).indices
                new = merge(tuple(t[h_rows_m] for t in h_in_head[c]),
                            (score.gather(1, top), h_rows_l[top], push.gather(1, top), cos.gather(1, top)), k)
                for t, v in zip(h_in_head[c], new):
                    t[h_rows_m] = v
                top = score.T.contiguous().topk(min(k, Hm), dim=1).indices
                pick = lambda t, top=top: t.T.gather(1, top)
                new = merge(tuple(t[h_rows_l] for t in h_out_head[c]),
                            (pick(score), h_rows_m[top], pick(push), pick(cos)), k)
                for t, v in zip(h_out_head[c], new):
                    t[h_rows_l] = v
    print(f"{time.strftime('%H:%M:%S')} head weight edges (attn↔MLP, attn→attn) in {time.perf_counter() - t0:.1f}s", flush=True)
    cpu = lambda tup: tuple(t.cpu() for t in tup)
    return {
        "n_in_head": [cpu(x) for x in n_in_head],
        "n_out_head": {c: [cpu(x) for x in v] for c, v in n_out_head.items()},
        "h_in_pole": {c: cpu(v) for c, v in h_in_pole.items()},
        "h_out_pole": cpu(h_out_pole),
        "h_in_head": {c: cpu(v) for c, v in h_in_head.items()},
        "h_out_head": {c: cpu(v) for c, v in h_out_head.items()},
        "H": H,
    }


def ov_units(layer: int, dev) -> tuple:
    """A gated or synthetic-OV layer's OV neurons as ``poles`` gives MLP neurons: writes ``[d, n]``, each pole's
    ``act_top`` ``[2n]`` (``+`` poles first) and per channel (``v``, and ``g`` when gated) the units' read covectors
    ``[n, d]`` (the value's as the ``+`` pole reads it) at unit length in the metric at the mixer's input, and that
    metric."""
    u = ov_neurons.units(MODEL, layer, dev)
    act = pq.read_table(neuron_table("acts", layer, site="ov"), columns=["act_top"]).column(0).to_numpy().copy()
    reads = {"v": u["value"]} | ({"g": u["gate"]} if u["gate"] is not None else {})
    return u["write"].to(dev), torch.from_numpy(act).float().to(dev), {c: r.to(dev) for c, r in reads.items()}, u["s2"].to(dev)


def pair(read: torch.Tensor, write: torch.Tensor, act: torch.Tensor, signs: tuple, s2: torch.Tensor, gain: float,
         lists_in: tuple, lists_out: tuple, src0: int, tgt0: int, k: int,
         stride: int | None = None, pre: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[tuple, tuple]:
    """One source layer's poles into one target layer's rows: ``read`` ``[T, d]`` the targets' unit covectors,
    ``write`` ``[d, n]`` the sources' writes, ``act`` ``[len(signs)·n]`` their poles' ``act_top``, ``s2`` the receiving
    metric, ``gain`` the scale between the write and the target's input over its RMS. Merges the edges above the floor
    into the targets' in-lists (ids ``src0 + pole · stride + unit``, ``stride`` ``n`` unless the ids sit on a wider
    grid, as OV neurons' do) and the sources' out-lists (ids ``tgt0 + row``)."""
    floor = SIGMAS / write.shape[0] ** 0.5
    if pre is None:
        norm = metric.vec_norm(write.T, s2).squeeze(1)
        w = write / norm.clamp_min(1e-30)
    else:
        w, norm = pre
    n, T = write.shape[1], len(read)
    stride = n if stride is None else stride
    cb = max(1, min(n, _tile(read.device) // max(1, 4 * T)))
    outs = list(lists_out)
    for c0 in range(0, n, cb):
        c1 = min(c0 + cb, n)
        c = read @ w[:, c0:c1]  # [T, c1 - c0]
        ac = c.abs()
        ok = ac >= floor
        # Out-edges: |push[i, j]| is monotone in |c[i, j]| across target rows i, so both poles share one transpose+topk.
        c_ok = torch.where(ok, ac, -1.0)
        topo = c_ok.T.contiguous().topk(min(k, T), dim=1).indices  # [c1 - c0, min(k, T)]
        c_out = c.T.gather(1, topo)
        ok_out = c_out.abs() >= floor
        g_sgn = -1.0 if gain < 0 else 1.0
        g_abs = abs(gain)
        for p_idx, sgn in enumerate(signs):
            rows = torch.arange(c0, c1, device=c.device) + p_idx * n
            sz_abs = act[rows] * norm[c0:c1] * g_abs
            sc_in = torch.where(ok & (sz_abs > 0), ac * sz_abs, -1.0)
            top = sc_in.topk(min(k, c1 - c0), dim=1).indices
            c_in = (sgn * g_sgn) * c.gather(1, top)
            p_in = c_in * sz_abs[top]
            ids = src0 + p_idx * stride + c0 + top
            lists_in = merge(lists_in, (sc_in.gather(1, top), ids, p_in, c_in), k)
            cos_p = (sgn * g_sgn) * c_out
            push_p = cos_p * sz_abs[:, None]
            sc_out = torch.where(ok_out & (sz_abs[:, None] > 0), push_p.abs(), -1.0)
            new = merge(tuple(t[rows.to(t.device)].to(c.device) for t in outs),
                        (sc_out, tgt0 + topo, push_p, cos_p), k)
            for t, v in zip(outs, new):
                t[rows.to(t.device)] = v.to(t.device)
    return lists_in, tuple(outs)


def compute_ov_edges(k: int, dev, stats: tuple) -> dict:
    """Edges into and out of OV neurons (MLP → OV, OV → MLP, OV → OV): per gated layer the OV neurons' lists, per
    layer the MLP poles' new ones."""
    dev_util.enable_tf32(dev)
    rms_mid, rms_in, mlp_scale, scalars, attn_scale = stats
    bar = _bar_stats(dev)
    L, A = len(rms_mid), ov_neurons.layers(MODEL)
    par = int(arch.parallel(MODEL))
    n = ov_neurons.width(MODEL)  # the grid's: ids layer · 2n + row as targets' (+ poles, then −), layer · n + unit
    w = {l: ov_neurons.width(MODEL, l) for l in A}  # each layer's own
    d, f = arch.text_config(MODEL).hidden_size, experts.width(MODEL)
    store = "cpu" if L * P * f * (k * 40 + d * 2) > STORE else dev
    to = lambda x, where: tuple(t.to(where) for t in x)  # noqa: E731
    na = 2 * n
    units = {l: ov_units(l, dev) for l in A}
    chs = ("v", "g") if any("g" in units[l][2] for l in A) else ("v",)
    a_in = {c: {m: _empty(w[m], k, dev) for m in A} for c in chs}            # units', from MLP poles
    a_in_ov = {c: {m: _empty(w[m], k, dev) for m in A} for c in chs}         # units', from OV neurons
    a_out = {l: _empty(2 * w[l], k, dev) for l in A}                         # into MLP poles
    a_out_ov = {c: {l: _empty(2 * w[l], k, dev) for l in A} for c in chs}    # into OV neurons
    n_in_ov = [_empty(P * f, k, store) for _ in range(L)]
    n_out_ov = {c: [_empty(P * f, k, store) for _ in range(L)] for c in chs}
    t0 = time.perf_counter()
    for m in range(L):
        w_m, act_m, read_m, s2_mid = poles(m, dev)
        # OV neurons of layer l <= m - par into layer m's MLP poles (a serial mixer writes before the MLP reads)
        lists = to(n_in_ov[m], dev)
        for l in (l for l in A if l <= m - par):
            gain = _path_gain(l, "attn", m, "mid", mlp_scale, scalars, attn_scale, bar) / rms_mid[m].item()
            lists, a_out[l] = pair(read_m, units[l][0], units[l][1], (1, -1), s2_mid, gain, lists, a_out[l],
                                   l * na, m * P * f, k, n)
        n_in_ov[m] = to(lists, store)
        # layer m's MLP poles into later OV neurons' channels (share w_m norm in each target's s2)
        outs = {c: to(n_out_ov[c][m], dev) for c in chs}
        for t in (t for t in A if t > m):
            s2 = units[t][3]
            norm = metric.vec_norm(w_m.T, s2).squeeze(1)
            pre = (w_m / norm.clamp_min(1e-30), norm)
            gain = _path_gain(m, "mlp", t, "in", mlp_scale, scalars, attn_scale, bar) / rms_in[t].item()
            for c in chs:
                if c in units[t][2]:
                    a_in[c][t], outs[c] = pair(units[t][2][c], w_m, act_m, SIGNS, s2, gain, a_in[c][t], outs[c],
                                               m * P * f, t * n, k, pre=pre)
        for c in chs:
            n_out_ov[c][m] = to(outs[c], store)
        del w_m, act_m, read_m, outs
        # layer m's OV neurons into later OV neurons' channels
        if m in A:
            for t in (t for t in A if t > m):
                s2 = units[t][3]
                norm = metric.vec_norm(units[m][0].T, s2).squeeze(1)
                pre = (units[m][0] / norm.clamp_min(1e-30), norm)
                gain = _path_gain(m, "attn", t, "in", mlp_scale, scalars, attn_scale, bar) / rms_in[t].item()
                for c in chs:
                    if c in units[t][2]:
                        a_in_ov[c][t], a_out_ov[c][m] = pair(units[t][2][c], units[m][0], units[m][1], (1, -1),
                                                             s2, gain, a_in_ov[c][t], a_out_ov[c][m],
                                                             m * na, t * n, k, n, pre=pre)
        print(f"{time.strftime('%H:%M:%S')} OV neuron edges L{m}, {time.perf_counter() - t0:.0f}s", flush=True)
    cpu = lambda x: tuple(t.cpu() for t in x)  # noqa: E731
    return {"n": n, "w": w, "f": f, "chs": chs, "a_in": {c: {m: cpu(v) for m, v in x.items()} for c, x in a_in.items()},
            "a_in_ov": {c: {m: cpu(v) for m, v in x.items()} for c, x in a_in_ov.items()},
            "a_out": {l: cpu(v) for l, v in a_out.items()},
            "a_out_ov": {c: {l: cpu(v) for l, v in x.items()} for c, x in a_out_ov.items()},
            "n_in_ov": [cpu(v) for v in n_in_ov], "n_out_ov": {c: [cpu(v) for v in x] for c, x in n_out_ov.items()}}


def ov_tables(e: dict) -> None:
    """``ov_neurons/edges`` and the MLP neuron tables' OV neuron columns from ``compute_ov_edges``."""
    n, f, chs = e["n"], e["f"], e["chs"]

    def by_pole(x: tuple, sgn: torch.Tensor) -> tuple:
        return tuple(torch.cat([t, t]) * (sgn[:, None] if i >= 2 else 1) for i, t in enumerate(x))

    L = len(arch.layout(MODEL))
    sign_grid = {c: torch.ones((L, 2, n), dtype=torch.int8) for c in chs}
    if "v" in sign_grid:
        sign_grid["v"][:, 1] = -1
    signs_by_m = {}
    for m in ov_neurons.layers(MODEL):
        val_sign, gate_sign = ov_signs(m)
        signs_by_m[m] = {"v": val_sign, "g": gate_sign}
        wm = e["w"][m]
        sign_grid["v"][m, 0, :wm] = val_sign[:wm].to(torch.int8)
        sign_grid["v"][m, 1, :wm] = val_sign[wm:].to(torch.int8)
        if "g" in sign_grid:
            sign_grid["g"][m, 0, :wm] = gate_sign[:wm].to(torch.int8)
            sign_grid["g"][m, 1, :wm] = gate_sign[wm:].to(torch.int8)

    for m in ov_neurons.layers(MODEL):
        cols = neuron_keys(m, e["w"][m], site="ov")
        signs_by = signs_by_m[m]
        for c in chs:  # a unit's in-lists on both its poles' rows, signed by ov_signs (DeltaNet A-sign, SiLU(v), neg_lobe)
            columns(cols, f"{c}_in_mlp", by_pole(e["a_in"][c][m], signs_by[c]), f)
            columns(cols, f"{c}_in_ov", by_pole(e["a_in_ov"][c][m], signs_by[c]), n, 2)
        columns(cols, "out_mlp", e["a_out"][m], f)
        for c in chs:
            unit_columns(cols, f"{c}_out_ov", e["a_out_ov"][c][m], n, c, sign_grid[c])
        write(cols, neuron_table("edges", m, site="ov"))
    for m in range(len(e["n_in_ov"])):
        t = pq.read_table(neuron_table("edges", m))
        keep = [c for c in t.column_names if not c.startswith(("in_ov_", "v_out_ov_", "g_out_ov_"))]
        cols = {c: t.column(c) for c in keep}
        columns(cols, "in_ov", e["n_in_ov"][m], n, 2)
        for c in chs:
            unit_columns(cols, f"{c}_out_ov", e["n_out_ov"][c][m], n, c, sign_grid[c])
        write(cols, neuron_table("edges", m))
    gated_m = {m for m in ov_neurons.layers(MODEL) if not ov_neurons.fitted(MODEL, m)}
    lines = [f"OV neuron edges, {MODEL}: share of OV neuron poles with an edge, median top |cos|"]
    pairs_log = ([(f"mlp_to_ov_{c}", {m: v for m, v in e["a_in"][c].items() if c != "g" or m in gated_m}) for c in chs]
                 + [(f"ov_to_ov_{c}", {m: v for m, v in e["a_in_ov"][c].items() if c != "g" or m in gated_m}) for c in chs]
                 + [("ov_to_mlp", e["a_out"])])
    for name, lists in pairs_log:
        if not lists:
            continue
        s_, _, _, cs = (torch.cat([v[i] for v in lists.values()]) for i in range(4))
        has = s_[:, 0] > 0
        lines.append(f"  {name:15s} {has.float().mean().item():5.2f}  "
                     f"{cs[has, 0].abs().median().item() if has.any() else float('nan'):6.3f}")
    print("\n".join(lines))
    (SUMMARY / f"edges_ov_{STEM}.log").write_text("\n".join(lines) + "\n")


def read_units(kind: str, layer: int, dev) -> tuple[dict, torch.Tensor]:
    """A layer's rank-one readers' rows by side, ``{"k": [n, d], "q": [n, d]}`` (as the ``+`` pole reads them; ``kind``
    ``qk``: a DeltaNet layer's QK neurons' key and query sides, ``kq``: a softmax layer's K and Q neurons), at unit length
    in the metric at the mixer's input, and that metric."""
    r = (qk_neurons if kind == "qk" else kq_neurons).read_rows(MODEL, layer, dev)
    s2 = metric.s2(MODEL, "in", layer, dev)
    return {s: (r[s] / metric.cov_norm(r[s], s2).clamp_min(1e-30)).to(dev) for s in "kq"}, s2.to(dev)


def compute_read_edges(kind: str, k: int, dev, stats: tuple) -> dict:
    """Edges into rank-one readers (``read_units``: QK neurons' sides, or K and Q neurons), from MLP poles and OV neurons:
    per target layer the readers' lists, per layer the MLP poles' new ones, per gated layer the OV neurons'."""
    dev_util.enable_tf32(dev)
    rms_mid, rms_in, mlp_scale, scalars, attn_scale = stats
    bar = _bar_stats(dev)
    qk = kind == "qk"
    L, Q, A = len(rms_mid), (qk_neurons if qk else kq_neurons).layers(MODEL), ov_neurons.layers(MODEL)
    width = lambda s, t=None: qk_neurons.width(MODEL, t) if qk else kq_neurons.width(MODEL, s, t)  # noqa: E731
    grid, na = {s: width(s) for s in "kq"}, ov_neurons.width(MODEL)  # the grids': a target's id layer · grid + unit
    w = {s: {t: width(s, t) for t in Q} for s in "kq"}
    d, f = arch.text_config(MODEL).hidden_size, experts.width(MODEL)
    store = "cpu" if L * P * f * (k * 40 + d * 2) > STORE else dev
    to = lambda x, where: tuple(t.to(where) for t in x)
    q_in = {s: {t: _empty(w[s][t], k, dev) for t in Q} for s in "kq"}     # readers', from MLP poles
    q_in_ov = {s: {t: _empty(w[s][t], k, dev) for t in Q} for s in "kq"}  # readers', from OV neurons
    n_out = {s: [_empty(P * f, k, store) for _ in range(L)] for s in "kq"}
    a_out = {s: {l: _empty(2 * ov_neurons.width(MODEL, l), k, dev) for l in A} for s in "kq"}
    units = {t: read_units(kind, t, dev) for t in Q}
    ov = {l: ov_units(l, dev) for l in A}
    t0 = time.perf_counter()
    for m in range(L):
        w_m, act_m = write_poles(m, dev)
        outs = {s: to(n_out[s][m], dev) for s in "kq"}
        for t in (t for t in Q if t > m):  # layer m's MLP poles into later readers (share w_m norm in s2)
            s2 = units[t][1]
            norm = metric.vec_norm(w_m.T, s2).squeeze(1)
            pre = (w_m / norm.clamp_min(1e-30), norm)
            gain = _path_gain(m, "mlp", t, "in", mlp_scale, scalars, attn_scale, bar) / rms_in[t].item()
            for s in "kq":
                q_in[s][t], outs[s] = pair(units[t][0][s], w_m, act_m, SIGNS, s2, gain, q_in[s][t], outs[s],
                                           m * P * f, t * grid[s], k, pre=pre)
        for s in "kq":
            n_out[s][m] = to(outs[s], store)
        del w_m, act_m, outs
        if m in A:  # layer m's OV neurons into later readers
            for t in (t for t in Q if t > m):
                s2 = units[t][1]
                norm = metric.vec_norm(ov[m][0].T, s2).squeeze(1)
                pre = (ov[m][0] / norm.clamp_min(1e-30), norm)
                gain = _path_gain(m, "attn", t, "in", mlp_scale, scalars, attn_scale, bar) / rms_in[t].item()
                for s in "kq":
                    q_in_ov[s][t], a_out[s][m] = pair(units[t][0][s], ov[m][0], ov[m][1], (1, -1), s2,
                                                      gain, q_in_ov[s][t], a_out[s][m], m * 2 * na, t * grid[s], k, na, pre=pre)
        print(f"{time.strftime('%H:%M:%S')} {'QK' if qk else 'K and Q'} neuron edges L{m}, {time.perf_counter() - t0:.0f}s", flush=True)
    cpu = lambda x: tuple(t.cpu() for t in x)
    return {"kind": kind, "grid": grid, "na": na, "w": w, "f": f,
            "q_in": {s: {t: cpu(v) for t, v in x.items()} for s, x in q_in.items()},
            "q_in_ov": {s: {t: cpu(v) for t, v in x.items()} for s, x in q_in_ov.items()},
            "n_out": {s: [cpu(v) for v in x] for s, x in n_out.items()},
            "a_out": {s: {l: cpu(v) for l, v in x.items()} for s, x in a_out.items()}}


def read_tables(e: dict) -> None:
    """The readers' edge tables and the MLP and OV neuron tables' columns naming them, from ``compute_read_edges``:
    ``qk_neurons/edges`` (``{k,q}_in_*``) and ``{k,q}_out_qk_*``, or ``k_neurons/edges`` and ``q_neurons/edges``
    (``in_*``) and ``out_k_*``, ``out_q_*``."""
    kind, grid, na, f = e["kind"], e["grid"], e["na"], e["f"]
    qk = kind == "qk"
    by_pole = lambda x: tuple(torch.cat([t, -t if i >= 2 else t]) for i, t in enumerate(x))  # − reads −row
    for t in (qk_neurons if qk else kq_neurons).layers(MODEL):
        for site in (("qk",) if qk else ("k", "q")):
            cols = neuron_keys(t, e["w"]["k" if qk else site][t], site=site)
            for s in ("kq" if qk else site):  # a unit's in-lists on both its poles' rows, signed by the pole
                pre = f"{s}_" if qk else ""
                columns(cols, f"{pre}in_mlp", by_pole(e["q_in"][s][t]), f)
                if na:
                    columns(cols, f"{pre}in_ov", by_pole(e["q_in_ov"][s][t]), na, 2)
            write(cols, neuron_table("edges", t, site=site))
    out = {s: f"{s}_out_qk" if qk else f"out_{s}" for s in "kq"}
    gone = tuple(f"{n}_" for n in out.values())
    for site, layers, lists in (("mlp", range(len(e["n_out"]["k"])), lambda s, m: e["n_out"][s][m]),
                                ("ov", ov_neurons.layers(MODEL), lambda s, m: e["a_out"][s][m])):
        for m in layers:
            t = pq.read_table(neuron_table("edges", m, site=site))
            cols = {c: t.column(c) for c in t.column_names if not c.startswith(gone)}
            for s in "kq":
                unit_columns(cols, out[s], lists(s, m), grid[s], "v")
            write(cols, neuron_table("edges", m, site=site))
    names = {"k": "qk_key", "q": "qk_query"} if qk else {"k": "k", "q": "q"}
    lines = [f"{'QK' if qk else 'K and Q'} neuron edges, {MODEL}: share of poles with an edge, median top |cos|"]
    for src, key in (("mlp", "q_in"), ("ov", "q_in_ov")):
        for s in "kq":
            s_, _, _, cs = (torch.cat([v[i] for v in e[key][s].values()]) for i in range(4))
            has = s_[:, 0] > 0
            lines.append(f"  {f'{src}_to_{names[s]}':15s} {has.float().mean().item():5.2f}  "
                         f"{cs[has, 0].abs().median().item() if has.any() else float('nan'):6.3f}")
    print("\n".join(lines))
    (SUMMARY / f"edges_{kind}_{STEM}.log").write_text("\n".join(lines) + "\n")


def _chol(G: torch.Tensor) -> torch.Tensor:
    """``L`` with ``L Lᵀ = G`` for batched PSD ``[..., r, r]`` (fp64, jittered at 1e-10 of the largest diagonal so that a
    neuron contributing nothing still factors; eigenvalues where Cholesky fails): any factor serves, an edge's
    composition reading only ``L Lᵀ``."""
    on = dev_util.f64_device(G.device)
    Gd = G.to(on, torch.float64)
    Gd = 0.5 * (Gd + Gd.mT)
    eps = 1e-10 * Gd.diagonal(dim1=-2, dim2=-1).amax(-1).clamp_min(1e-30)
    L, info = torch.linalg.cholesky_ex(Gd + eps[..., None, None] * torch.eye(G.shape[-1], dtype=torch.float64, device=on))
    bad = info != 0
    if bad.any():
        L[bad] = head_ops._sym_sqrt(Gd[bad]).to(on, torch.float64)
    return L.to(G.device, torch.float32)


@torch.inference_mode()
def expert_ops(layer: int, dev, cg: torch.Tensor, cu: torch.Tensor) -> dict:
    """A sparse layer's experts as ``heads.operators`` gives heads, from the mean map ``M_e = W_down,e W_eff,e`` (``W_eff =
    diag(cg) W_gate + diag(cu) W_up``, the RelP factors averaged where the expert is routed, ``08_reads.py``'s):
    ``L_in`` ``[E, I, I]`` with the write factor ``src_e = W_down,e L_in,e`` (``src srcᵀ = M S_in² Mᵀ``, residual vector
    coordinates), ``o`` ``[E, I, d]`` the output channel's receiving factor (``oᵀ o = Mᵀ S_w⁻² M``, covector coordinates;
    ``S_in`` the metric at the MLP input, ``S_w`` at the layer's output), and ``r`` ``[E, d]`` the router's rows as it
    reads the MLP input, less their mean (the margin, which alone sets the routing)."""
    w = directions(MODEL, layer, dev)
    E, I = cg.shape
    d = w["write"].shape[0]
    cg, cu = cg.to(dev), cu.to(dev)
    W_eff = cg[:, :, None] * w["gate"][:E * I].view(E, I, d) + cu[:, :, None] * w["up"][:E * I].view(E, I, d)
    W_down = w["write"][:, :E * I].view(d, E, I).permute(1, 0, 2)
    del w
    Ws = metric.whiten_cov(W_eff, metric.s2(MODEL, "mid", layer, dev))
    L_in = _chol(Ws @ Ws.mT)
    Ds = metric.whiten_vec(W_down, metric.s2(MODEL, "out", layer, dev), dim=1)
    o = _chol(Ds.mT @ Ds).mT @ W_eff
    del Ws, Ds, W_eff, W_down
    lay = arch.layout(MODEL)[layer]
    r = arch._weights(MODEL, lay, {"r": ("mlp.gate", "weight")}, dev)["r"].float()
    g = arch.norm_scale(MODEL, lay, anatomy.layer_parts(MODEL, layer).n2, dev)
    r = r if g is None else r * g
    return {"L_in": L_in, "o": o, "r": r - r.mean(0)}


def _factor_stats(src: torch.Tensor, s2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A write factor ``[n, d, r]`` in the receiving metric ``s2``: each unit's Frobenius length and
    ``p2 = ‖UᵀU‖²_F / ‖U‖⁴_F`` (one over its effective rank), ``U = whiten_vec(src, s2, dim=1)``."""
    U = metric.whiten_vec(src, s2, dim=1)
    unorm = U.flatten(1).norm(dim=1).clamp_min(1e-30)
    return unorm, (U.mT @ U).flatten(1).pow(2).sum(1) / unorm.pow(4)


def _recv_stats(R: torch.Tensor, s2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A receiving factor ``[n, r, d]`` in the metric ``s2``: each unit's Frobenius length and ``q2``."""
    Rs = metric.whiten_cov(R, s2)
    rnorm = Rs.flatten(1).norm(dim=1).clamp_min(1e-30)
    return rnorm, (Rs @ Rs.mT).flatten(1).pow(2).sum(1) / rnorm.pow(4)


def _expert_write_lengths(e_out: torch.Tensor | None, e_val: torch.Tensor | None, out_top: torch.Tensor,
                          src: torch.Tensor, s2: torch.Tensor, l: int) -> torch.Tensor:
    """``[E]``: each expert's typical high-firing write length in the receiving metric ``s2`` (its top ``TYPICAL``
    outputs' median, from ``06_activations.py``'s state), 0 for an expert never routed to."""
    if e_out is not None:
        o = e_out[l, :, :TYPICAL].to(s2.device, torch.float32)  # [E, TYPICAL, d]
        n = metric.whiten_vec(o, s2).norm(dim=-1).masked_fill(~torch.isfinite(e_val[l, :, :TYPICAL]).to(s2.device), float("nan"))
        return n.nanmedian(-1).values.nan_to_num(0.0)
    raw = src.flatten(1).norm(dim=1).clamp_min(1e-30)
    return (out_top.to(s2.device) * metric.whiten_vec(src, s2, dim=1).flatten(1).norm(dim=1) / raw).nan_to_num(0.0)


def _into(lists: tuple, rows: torch.Tensor, new: tuple, k: int) -> None:
    """Merge ``new`` (``(score, id, push, cos)``, a row per entry of ``rows``) into ``lists``' rows, in place."""
    got = merge(tuple(t[rows.to(t.device)].to(new[0].device) for t in lists), new, k)
    for t, v in zip(lists, got):
        t[rows.to(t.device)] = v.to(t.device)


def _both(score: torch.Tensor, push: torch.Tensor, cos: torch.Tensor, row_ids: torch.Tensor, col_ids: torch.Tensor,
          rows_in: tuple, rows: torch.Tensor, cols_out: tuple, cols: torch.Tensor, k: int) -> None:
    """One block of edges ``[targets, sources]``: the targets' in-lists (ids ``col_ids``) and the sources' out-lists (ids
    ``row_ids``), merged in place at ``rows`` and ``cols``."""
    top = score.topk(min(k, score.shape[1]), dim=1).indices
    _into(rows_in, rows, (score.gather(1, top), col_ids[top], push.gather(1, top), cos.gather(1, top)), k)
    sT = score.T.contiguous()
    top = sT.topk(min(k, sT.shape[1]), dim=1).indices
    _into(cols_out, cols, (sT.gather(1, top), row_ids[top], push.T.gather(1, top), cos.T.gather(1, top)), k)


def compute_expert_edges(k: int, dev, stats: tuple) -> dict:
    """Edges into and out of a sparse model's experts, read as heads are (``expert_ops``): into an expert's output
    channel (``o``, its mean map's receiving factor) and its router (``r``) from earlier poles, heads and experts; out of
    it (its write factor) into later poles, heads (``v``, ``q``, ``k``) and experts; with the reverse lists on the poles'
    and heads' rows."""
    dev_util.enable_tf32(dev)
    rms_mid, rms_in, mlp_scale, scalars, _attn_scale = stats
    tile = _tile(dev)
    geo = arch.layout(MODEL)
    L, H = len(geo), arch.max_heads(MODEL)
    par = int(arch.parallel(MODEL))
    X = [l for l in range(L) if anatomy.layer_parts(MODEL, l).sparse]
    acts = pq.read_table(expert_table("acts"), columns=["layer", "out_top", "mean_cg", "mean_cu"])
    at = acts.column("layer").to_numpy()
    E = int((at == X[0]).sum())
    sub = lambda l, name: column(acts.take((at == l).nonzero()[0]), name)
    d, f = arch.text_config(MODEL).hidden_size, experts.width(MODEL)
    st = extra = h_out = e_out = e_val = None
    if acts_path().exists():
        saved = torch.load(acts_path(), weights_only=False, map_location="cpu", mmap=True)
        st, extra, top = saved["state"]["total"], saved["state"]["extra"], saved["state"]["top"]
        h_out, e_out, e_val = top["h_out"], top["e_out"], top["e_val"]
    h_top = gridded(pq.read_table(head_table("acts"), columns=["out_top"]).column(0).to_numpy().copy()).float()
    ops = [head_ops.operators(MODEL, g, st, extra, dev) for g in geo]
    store = "cpu" if L * P * f * (k * 60 + d * 2) > STORE else dev
    to = lambda x, where: tuple(t.to(where) for t in x)
    XO = ("o", "r")
    x_in = {c: {m: _empty(E, k, dev) for m in X} for c in XO}            # experts', from poles
    x_in_head = {c: {m: _empty(E, k, dev) for m in X} for c in XO}       # from heads
    x_in_expert = {c: {m: _empty(E, k, dev) for m in X} for c in XO}     # from experts
    x_out = {l: _empty(E, k, dev) for l in X}                            # into poles
    x_out_head = {c: {l: _empty(E, k, dev) for l in X} for c in CHANNELS}
    x_out_expert = {c: {l: _empty(E, k, dev) for l in X} for c in XO}
    n_in_expert = [_empty(P * f, k, store) for _ in range(L)]
    n_out_expert = {c: [_empty(P * f, k, store) for _ in range(L)] for c in XO}
    h_in_expert = {c: _empty(L * H, k, dev) for c in CHANNELS}
    h_out_expert = {c: _empty(L * H, k, dev) for c in XO}
    n_writes, n_acts = [], []
    for l in range(L):
        w, act = write_poles(l, dev)
        n_writes.append(w.to(store))
        n_acts.append(act.to(store))
    L_in_cache, alive, out_top = {}, {}, {}
    eff = {}  # each layer's experts' effective ranks in their own write metric
    t0 = time.perf_counter()
    for m in range(L):
        s2_mid, s2_in = metric.s2(MODEL, "mid", m, dev), metric.s2(MODEL, "in", m, dev)
        if m in X:
            out_top[m] = torch.from_numpy(acts.column("out_top").to_numpy()[at == m].copy()).float()
            alive[m] = out_top[m].isfinite().to(dev)
            x = expert_ops(m, dev, sub(m, "mean_cg").float(), sub(m, "mean_cu").float())
            I = x["L_in"].shape[-1]
            src = torch.bmm(n_writes[m][:, :E * I].to(dev).view(d, E, I).permute(1, 0, 2), x["L_in"]) * alive[m][:, None, None]
            eff[m] = (1 / _factor_stats(src, metric.s2(MODEL, "out", m, dev))[1])[alive[m]].cpu()
            del src
            if m < L - 1:
                L_in_cache[m] = x["L_in"].to(store)
            o_flat = x["o"].reshape(E * I, d)
            rnorm, q2 = _recv_stats(x["o"], s2_mid)
            r_unit = x["r"] / metric.cov_norm(x["r"], s2_mid).clamp_min(1e-30)
            fl_o1 = cos_floor(1.0, q2, d, SIGMAS)[:, None]  # [E, 1]: o from a rank-one write
            del x
            x_rows = m * E + torch.arange(E, device=dev)
            # 1. poles of layer l < m into the experts of m
            for l in range(m):
                w_l = n_writes[l].to(dev)
                gain = (mlp_scale[l] * scalars[l + 1:m].prod() / rms_mid[m]).item()
                wnorm = metric.vec_norm(w_l.T, s2_mid).squeeze(1).clamp_min(1e-30)
                w_u = w_l / wnorm[None, :]
                size = n_acts[l].to(dev) * torch.cat([wnorm] * P)
                outs = to(n_out_expert["o"][l], dev)
                fc = max(1, tile // (E * I))
                for c0 in range(0, f, fc):
                    c1 = min(c0 + fc, f)
                    cos_n = (o_flat @ w_u[:, c0:c1]).view(E, I, c1 - c0).norm(dim=1) / rnorm[:, None]  # [E, c]
                    for p_idx in range(P):
                        cols = torch.arange(c0, c1, device=dev) + p_idx * f
                        push = cos_n * size[cols][None, :] * gain
                        score = torch.where((cos_n >= fl_o1) & (push > 0), push, -1.0)
                        _both(score, push, cos_n, x_rows, l * P * f + cols, x_in["o"][m],
                              torch.arange(E, device=dev), outs, cols, k)
                    del cos_n
                n_out_expert["o"][l] = to(outs, store)
                x_in["r"][m], n_out_expert["r"][l] = pair(r_unit, w_l, n_acts[l].to(dev), SIGNS, s2_mid, gain,
                                                          x_in["r"][m], n_out_expert["r"][l], l * P * f, m * E, k)
                del w_l, w_u
            # 2. heads of layer l <= m - par into the experts of m
            for l in range(m - par + 1):
                Hl, hd = geo[l].q_heads, geo[l].head_dim
                src = ops[l]["src"]
                unorm, p2 = _factor_stats(src, s2_mid)
                a_t = _head_write_lengths(ops, s2_mid, h_out, h_top, geo, l)
                gain = (scalars[l:m].prod() / rms_mid[m]).item()
                src_flat = src.permute(1, 0, 2).reshape(d, Hl * hd)
                h_ids = l * H + torch.arange(Hl, device=dev)
                num = (o_flat @ src_flat).view(E, I, Hl, hd).pow(2).sum((1, 3)).sqrt()
                cos = {"o": num / (rnorm[:, None] * unorm[None, :]),
                       "r": (r_unit @ src_flat).view(E, Hl, hd).norm(dim=-1) / unorm[None, :]}
                fl = {"o": cos_floor(p2[None, :], q2[:, None], d, SIGMAS), "r": cos_floor(p2, 1.0, d, SIGMAS)[None, :]}
                for c in XO:
                    push = cos[c] * a_t[None, :] * gain
                    score = torch.where((cos[c] >= fl[c]) & (push > 0), push, -1.0)
                    _both(score, push, cos[c], x_rows, h_ids, x_in_head[c][m], torch.arange(E, device=dev),
                          h_out_expert[c], h_ids, k)
        # 3. experts of layer l < m into the experts, poles and heads of m
        sources = [l for l in X if l < m]
        if not sources:
            continue
        _, _, read_m, _ = poles(m, dev)  # [P·f, d], unit covectors in the metric at the MLP input
        heads_m = {}
        Hm = geo[m].q_heads
        for c in CHANNELS:
            R = ops[m][c]
            heads_m[c] = (R.reshape(-1, d), R.shape[1], *_recv_stats(R, s2_in))
        h_rows_m = m * H + torch.arange(Hm, device=dev)
        n_in = to(n_in_expert[m], dev)
        for l in sources:
            L_in_l = L_in_cache[l].to(dev)
            I = L_in_l.shape[-1]
            src = torch.bmm(n_writes[l][:, :E * I].to(dev).view(d, E, I).permute(1, 0, 2), L_in_l) * alive[l][:, None, None]
            del L_in_l
            src_flat = src.permute(1, 0, 2).reshape(d, E * I)
            gain = (mlp_scale[l] * scalars[l + 1:m].prod()).item()
            src_ids = l * E + torch.arange(E, device=dev)
            unorm, p2 = _factor_stats(src, s2_mid)
            a_t = _expert_write_lengths(e_out, e_val, out_top[l], src, s2_mid, l)
            # 3a. into the experts of m
            if m in X:
                cos = {"o": torch.empty(E, E, device=dev),
                       "r": (r_unit @ src_flat).view(E, E, I).norm(dim=-1) / unorm[None, :]}
                ec = max(1, tile // (E * I * I))
                for e0 in range(0, E, ec):
                    e1 = min(e0 + ec, E)
                    num = (o_flat @ src_flat[:, e0 * I:e1 * I]).view(E, I, e1 - e0, I).pow(2).sum((1, 3)).sqrt()
                    cos["o"][:, e0:e1] = num / (rnorm[:, None] * unorm[None, e0:e1])
                fl = {"o": cos_floor(p2[None, :], q2[:, None], d, SIGMAS), "r": cos_floor(p2, 1.0, d, SIGMAS)[None, :]}
                for c in XO:
                    push = cos[c] * a_t[None, :] * gain / rms_mid[m].item()
                    score = torch.where((cos[c] >= fl[c]) & (push > 0), push, -1.0)
                    _both(score, push, cos[c], x_rows, src_ids, x_in_expert[c][m], torch.arange(E, device=dev),
                          x_out_expert[c][l], torch.arange(E, device=dev), k)
            # 3b. into the poles of m
            fl = cos_floor(p2, 1.0, d, SIGMAS)
            ec = max(1, tile // (P * f * I))
            p_rows = torch.arange(P * f, device=dev)
            for e0 in range(0, E, ec):
                e1 = min(e0 + ec, E)
                cos = (read_m @ src_flat[:, e0 * I:e1 * I]).view(P * f, e1 - e0, I).norm(dim=-1) / unorm[None, e0:e1]
                push = cos * a_t[None, e0:e1] * gain / rms_mid[m].item()
                score = torch.where((cos >= fl[None, e0:e1]) & (push > 0), push, -1.0)
                _both(score, push, cos, m * P * f + p_rows, src_ids[e0:e1], n_in, p_rows, x_out[l],
                      torch.arange(e0, e1, device=dev), k)
                del cos, push, score
            # 3c. into the heads of m
            unorm, p2 = _factor_stats(src, s2_in)
            a_t = _expert_write_lengths(e_out, e_val, out_top[l], src, s2_in, l)
            for c in CHANNELS:
                R_flat, r, hnorm, hq2 = heads_m[c]
                cos = torch.empty(Hm, E, device=dev)
                ec = max(1, tile // (Hm * r * I))
                for e0 in range(0, E, ec):
                    e1 = min(e0 + ec, E)
                    num = (R_flat @ src_flat[:, e0 * I:e1 * I]).view(Hm, r, e1 - e0, I).pow(2).sum((1, 3)).sqrt()
                    cos[:, e0:e1] = num / (hnorm[:, None] * unorm[None, e0:e1])
                push = cos * a_t[None, :] * gain / rms_in[m].item()
                score = torch.where((cos >= cos_floor(p2[None, :], hq2[:, None], d, SIGMAS)) & (push > 0), push, -1.0)
                _both(score, push, cos, h_rows_m, src_ids, h_in_expert[c], h_rows_m, x_out_head[c][l],
                      torch.arange(E, device=dev), k)
            del src, src_flat
        n_in_expert[m] = to(n_in, store)
        del read_m, n_in
        print(f"{time.strftime('%H:%M:%S')} expert edges L{m}, {time.perf_counter() - t0:.0f}s", flush=True)
    cpu = lambda x: tuple(t.cpu() for t in x)
    return {"layers": X, "E": E, "f": f, "H": H, "eff_rank": eff, "I": I,
            "x_in": {c: {m: cpu(v) for m, v in x.items()} for c, x in x_in.items()},
            "x_in_head": {c: {m: cpu(v) for m, v in x.items()} for c, x in x_in_head.items()},
            "x_in_expert": {c: {m: cpu(v) for m, v in x.items()} for c, x in x_in_expert.items()},
            "x_out": {l: cpu(v) for l, v in x_out.items()},
            "x_out_head": {c: {l: cpu(v) for l, v in x.items()} for c, x in x_out_head.items()},
            "x_out_expert": {c: {l: cpu(v) for l, v in x.items()} for c, x in x_out_expert.items()},
            "n_in_expert": [cpu(v) for v in n_in_expert],
            "n_out_expert": {c: [cpu(v) for v in x] for c, x in n_out_expert.items()},
            "h_in_expert": {c: cpu(v) for c, v in h_in_expert.items()},
            "h_out_expert": {c: cpu(v) for c, v in h_out_expert.items()}}


def expert_edge_tables(e: dict) -> None:
    """``experts/edges.parquet`` and the MLP neuron and head tables' expert columns from ``compute_expert_edges``."""
    X, E, f, H = e["layers"], e["E"], e["f"], e["H"]
    cat = lambda lists: tuple(torch.cat([lists[l][i] for l in X]) for i in range(4))
    cols = expert_keys(X, E)
    for c in ("o", "r"):
        columns(cols, f"{c}_in_mlp", cat(e["x_in"][c]), f)
        head_columns(cols, f"{c}_in_head", cat(e["x_in_head"][c]), H)
        head_columns(cols, f"{c}_in_expert", cat(e["x_in_expert"][c]), E)
    columns(cols, "out_mlp", cat(e["x_out"]), f)
    for c in CHANNELS:
        head_columns(cols, f"{c}_out_head", cat(e["x_out_head"][c]), H)
    for c in ("o", "r"):
        head_columns(cols, f"{c}_out_expert", cat(e["x_out_expert"][c]), E)
    write(cols, expert_table("edges"))
    ours = ("in_expert", "o_out_expert", "r_out_expert", "v_in_expert", "q_in_expert", "k_in_expert")
    for m in range(len(e["n_in_expert"])):
        t = pq.read_table(neuron_table("edges", m))
        cols = {c: t.column(c) for c in t.column_names if not c.startswith(ours)}
        head_columns(cols, "in_expert", e["n_in_expert"][m], E)
        for c in ("o", "r"):
            head_columns(cols, f"{c}_out_expert", e["n_out_expert"][c][m], E)
        write(cols, neuron_table("edges", m))
    grid = arch.head_grid(MODEL).flatten()
    t = pq.read_table(head_table("edges"))
    cols = {c: t.column(c) for c in t.column_names if not c.startswith(ours)}
    for c in CHANNELS:
        head_columns(cols, f"{c}_in_expert", tuple(x[grid] for x in e["h_in_expert"][c]), E)
    for c in ("o", "r"):
        head_columns(cols, f"{c}_out_expert", tuple(x[grid] for x in e["h_out_expert"][c]), E)
    write(cols, head_table("edges"))
    lines = [(f"expert edges, {MODEL}: share of experts (or of the receiving poles and heads) with an edge, median "
              "top |cos|, by band")]
    named = [*((f"mlp_to_expert_{c}", e["x_in"][c]) for c in ("o", "r")),
             *((f"attn_to_expert_{c}", e["x_in_head"][c]) for c in ("o", "r")),
             *((f"expert_to_expert_{c}", e["x_in_expert"][c]) for c in ("o", "r"))]
    for lo, hi in arch.bands(MODEL) + [(0, len(e["n_in_expert"]) - 1)]:
        lines.append(f"L{lo}-{hi}")
        rows = [(n, [v for m, v in x.items() if lo <= m <= hi]) for n, x in named]
        rows.append(("expert_to_mlp", [e["n_in_expert"][m] for m in range(lo, hi + 1)]))
        for name, lists in rows:
            if not lists:
                continue
            s_, _, _, cs = (torch.cat([v[i] for v in lists]) for i in range(4))
            has = s_[:, 0] > 0
            lines.append(f"  {name:19s} {has.float().mean().item():5.2f}  "
                         f"{cs[has, 0].abs().median().item() if has.any() else float('nan'):6.3f}")
        rk = [e["eff_rank"][l] for l in X if lo <= l <= hi and l in e["eff_rank"]]
        if rk:
            rk = torch.cat(rk)
            lines.append(f"  experts' effective rank (their mean map's, in the metrics): median {rk.median().item():.0f} "
                         f"(IQR {rk.quantile(0.25).item():.0f}-{rk.quantile(0.75).item():.0f}) of {e['I']}")
    print("\n".join(lines))
    (SUMMARY / f"edges_experts_{STEM}.log").write_text("\n".join(lines) + "\n")


def unit_columns(cols: dict, side: str, lists: tuple, n: int, channel: str,
                 sign_grid: torch.Tensor | None = None) -> None:
    """A list of OV or QK neurons (ids ``layer · n + unit``) as targets, ``side`` the list's name (``v_out_ov``): a value
    edge names the pole it pushes (its cos's sign, oriented by ``sign_grid`` ``[L, 2, n]`` when given) with ``_cos`` and
    ``_push`` positive; where both poles share a sign (a gate edge, or a one-sided DeltaNet value), pole is 0 and cos is
    signed toward that shared direction."""
    score, ids, push, cos = lists
    ok = score > 0
    ids = torch.where(ok, ids, -1)
    layer = ids.div(n, rounding_mode="floor")
    unit = ids % n
    if sign_grid is not None:
        sp = sign_grid[layer.clamp_min(0), 0, unit.clamp_min(0)].to(cos.dtype)
        sm = sign_grid[layer.clamp_min(0), 1, unit.clamp_min(0)].to(cos.dtype)
        opp = sp != sm
        pole = torch.where(opp, torch.where(cos >= 0, sp, sm), 0.0).to(torch.int8)
        sign = torch.where(opp, torch.where(cos >= 0, 1.0, -1.0), sp)
    else:
        pole = (torch.where(cos >= 0, 1, -1) if channel == "v" else torch.zeros_like(ids)).to(torch.int8)
        sign = pole.to(cos.dtype) if channel == "v" else torch.ones_like(cos)
    cols[f"{side}_layer"] = fixed(torch.where(ok, layer, -1).to(torch.int16))
    cols[f"{side}_neuron"] = fixed(torch.where(ok, unit, -1).to(neuron_dtype(n)))
    cols[f"{side}_pole"] = fixed(torch.where(ok, pole, 0).to(torch.int8))
    cols[f"{side}_push"] = fixed(torch.where(ok, sign * push, float("nan")))
    cols[f"{side}_cos"] = fixed(torch.where(ok, sign * cos, float("nan")))


def columns(cols: dict, side: str, lists: tuple, f: int, p: int = P) -> None:
    """A list of poles' columns from ``(score, id, push, cos)``, ids ``layer · p·f + row`` (``p`` poles a unit), ``side``
    the list's name, a relation and the listed poles' kind (``in_mlp``, ``v_in_ov``)."""
    score, ids, push, cos = lists
    ok = score > 0
    ids = torch.where(ok, ids, -1)
    layer, row = ids.div(p * f, rounding_mode="floor"), ids % (p * f)
    cols[f"{side}_layer"] = fixed(torch.where(ok, layer, -1).to(torch.int16))
    cols[f"{side}_neuron"] = fixed(torch.where(ok, row % f, -1).to(neuron_dtype(f)))
    cols[f"{side}_pole"] = fixed(torch.where(ok, 1 - 2 * (row // f), 0).to(torch.int8))
    cols[f"{side}_push"] = fixed(torch.where(ok, push, float("nan")))
    cols[f"{side}_cos"] = fixed(torch.where(ok, cos, float("nan")))


def head_columns(cols: dict, side: str, lists: tuple, H: int) -> None:
    score, ids, push, cos = lists
    ok = score > 0
    ids = torch.where(ok, ids, -1)
    cols[f"{side}_layer"] = fixed(torch.where(ok, ids.div(H, rounding_mode="floor"), -1).to(torch.int16))
    cols[side] = fixed(torch.where(ok, ids % H, -1).to(torch.int16))
    cols[f"{side}_push"] = fixed(torch.where(ok, push, float("nan")))
    cols[f"{side}_cos"] = fixed(torch.where(ok, cos, float("nan")))


def head_summary(he: dict) -> dict:
    grid = arch.head_grid(MODEL).flatten()
    out = {}
    for name, tup in (("attn_to_mlp", he["h_out_pole"]),
                      *((f"mlp_to_attn_{c}", he["h_in_pole"][c]) for c in CHANNELS),
                      *((f"attn_to_attn_{c}", he["h_in_head"][c]) for c in CHANNELS)):
        s, _, p, cs = tup
        s, p, cs = s[grid], p[grid], cs[grid]
        has = s[:, 0] > 0
        out[name] = {
            "edged": has.float().mean().item(),
            "median_edges": (s > 0).sum(1).float().median().item(),
            "top_cos": cs[has, 0].median().item() if has.any() else float("nan"),
            "top_push": p[has, 0].median().item() if has.any() else float("nan"),
        }
    return out


def summary(ins: list, outs: list, rms: torch.Tensor, mlp_scale: torch.Tensor, prev: torch.Tensor, k: int, d: int,
            he: dict | None = None, rms_in: torch.Tensor | None = None, scalars: torch.Tensor | None = None,
            attn_scale: torch.Tensor | None = None, bar_stats: dict | None = None) -> None:
    L, f = len(ins), ins[0][0].shape[0] // P
    lines = [f"direct weight edges, {MODEL}: top {k} in and out per pole by |push| among |cos| >= {SIGMAS}/sqrt(d) "
             f"= {SIGMAS / d ** 0.5:.3f}; residual RMS at the MLP input "
             + ", ".join(f"L{i} {r:.1f}" for i, r in enumerate(rms.tolist()) if i % 4 == 0 or i == L - 1), "",
             "band     prev  rotated  edged  top|cos|  top push  in-edges  gap1  gap  pos   hubs | out-edged  out-edges  out gap",
             "  (prev, rotated: median of each pole's largest |cos| with the layer before's writes, and with them rotated at random; edged: share of poles with an in-edge; top |cos|, top push: medians of the strongest in-edge's; "
             "in-edges: median count above the floor, of k; gap1: share of strongest in-edges from the layer before; "
             "gap: median layer gap; pos: share of strongest in-edges that drive the pole; hubs: share of the band's "
             "in-list entries held by the 1% most-listed sources; out-: the same for out-lists)"]
    table = {}
    for lo, hi in arch.bands(MODEL) + [(0, L - 1)]:
        cat = lambda lists, i, a=lo, b=hi: torch.cat([lists[m][i] for m in range(max(a, 0), b + 1)])
        s_in, id_in, p_in, c_in = (cat(ins, i) for i in range(4))
        s_out, id_out = cat(outs, 0), cat(outs, 1)
        own = torch.cat([torch.full((P * f,), m) for m in range(lo, hi + 1)])
        has, has_out = s_in[:, 0] > 0, s_out[:, 0] > 0
        listed = id_in[s_in > 0]
        counts = torch.bincount(listed - listed.min()).sort(descending=True).values if len(listed) else torch.zeros(1)
        n_hub = max(1, int(0.01 * (counts > 0).sum()))
        p = prev[max(lo, 1):hi + 1]
        row = {"poles": len(has), "prev": p[:, 0].median().item(), "rotated": p[:, 1].median().item(), "edged": has.float().mean().item(),
               "top_cos": c_in[has, 0].abs().median().item() if has.any() else float("nan"),
               "top_push": p_in[has, 0].abs().median().item() if has.any() else float("nan"),
               "in_edges": (s_in > 0).sum(1).float().median().item(),
               "gap1": (own[has] - id_in[has, 0] // (P * f) == 1).float().mean().item() if has.any() else float("nan"),
               "gap": (own[has] - id_in[has, 0] // (P * f)).float().median().item() if has.any() else float("nan"),
               "pos": (p_in[has, 0] > 0).float().mean().item() if has.any() else float("nan"),
               "hubs": (counts[:n_hub].sum() / counts.sum()).item() if len(listed) else float("nan"),
               "out_edged": has_out.float().mean().item(),
               "out_edges": (s_out > 0).sum(1).float().median().item(),
               "out_gap": (id_out[has_out, 0] // (P * f) - own[has_out]).float().median().item() if has_out.any() else float("nan")}
        table[f"L{lo}-{hi}"] = row
        lines.append(f"L{lo}-{hi}".ljust(8) + f" {row['prev']:4.3f}  {row['rotated']:7.3f}  {row['edged']:5.2f}  {row['top_cos']:8.3f}  {row['top_push']:8.3f}  "
                     f"{row['in_edges']:8.0f}  {row['gap1']:4.2f}  {row['gap']:3.0f}  {row['pos']:4.2f}  {row['hubs']:4.2f} | "
                     f"{row['out_edged']:9.2f}  {row['out_edges']:9.0f}  {row['out_gap']:7.0f}")
    hs = head_summary(he) if he is not None else None
    if hs is not None:
        lines += ["", "head weight edges (tail-matched floor): edged  median-edges  top-cos  top-push"]
        for name, r in hs.items():
            lines.append(f"  {name:18s}  {r['edged']:5.2f}  {r['median_edges']:12.0f}  {r['top_cos']:7.4f}  {r['top_push']:8.3f}")
    text = "\n".join(lines)
    print(text)
    (SUMMARY / f"edges_{STEM}.log").write_text(text + "\n")
    (SUMMARY / f"edges_{STEM}.json").write_text(json.dumps({
        "model": MODEL, "k": k, "sigmas": SIGMAS, "rms": rms.tolist(), "mlp_scale": mlp_scale.tolist(),
        **({"rms_in": rms_in.tolist()} if rms_in is not None else {}),
        **({"scalars": scalars.tolist()} if scalars is not None else {}),
        **({"attn_scale": attn_scale.tolist()} if attn_scale is not None else {}),
        **({"bar_stats": bar_stats} if bar_stats is not None else {}),
        "bands": table, **({"heads": hs} if hs is not None else {}),
    }))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=dev_util.default("mps"))
    ap.add_argument("--site", default="mlp",
                    help="comma-separated sites from mlp,ov,qk,kq,experts (run in order in one process): "
                         "mlp: MLP neurons and heads; ov: OV neurons; qk: QK neurons; kq: K and Q neurons; "
                         "experts: sparse model experts (each after mlp; qk/kq after ov)")
    args = ap.parse_args()
    order = ("mlp", "ov", "qk", "kq", "experts")
    req = {s.strip() for s in args.site.split(",") if s.strip()}
    if not req or req - set(order):
        raise SystemExit(f"invalid --site {args.site!r} (expected comma-separated from {list(order)})")
    sites = [s for s in order if s in req]
    stats = residual_stats(args.device) if "mlp" in sites else load_stats(args.device)
    for site in sites:
        if site == "mlp":
            ins, outs, rms, mlp_scale, prev = compute(TOP, args.device, stats=stats)
            he = compute_head_edges(TOP, args.device, stats)
            f, H = ins[0][0].shape[0] // P, he["H"]
            for layer, (i, o) in enumerate(zip(ins, outs)):
                cols = neuron_keys(layer, f)
                columns(cols, "in_mlp", i, f)
                columns(cols, "out_mlp", o, f)
                head_columns(cols, "in_head", he["n_in_head"][layer], H)
                for c in CHANNELS:
                    head_columns(cols, f"{c}_out_head", he["n_out_head"][c][layer], H)
                write(cols, neuron_table("edges", layer))
            hcols = head_keys()
            for c in CHANNELS:
                columns(hcols, f"{c}_in_mlp", he["h_in_pole"][c], f)
            columns(hcols, "out_mlp", he["h_out_pole"], f)
            for c in CHANNELS:
                head_columns(hcols, f"{c}_in_head", he["h_in_head"][c], H)
                head_columns(hcols, f"{c}_out_head", he["h_out_head"][c], H)
            write_heads(hcols, head_table("edges"))
            summary(ins, outs, rms, mlp_scale, prev, TOP, mlp_writes(MODEL, 0).shape[0], he,
                    rms_in=stats[1], scalars=stats[3], attn_scale=stats[4], bar_stats=_bar_stats(args.device))
            del ins, outs, he, prev
        elif site == "ov":
            ov_tables(compute_ov_edges(TOP, args.device, stats))
        elif site in ("qk", "kq"):
            read_tables(compute_read_edges(site, TOP, args.device, stats))
        elif site == "experts":
            expert_edge_tables(compute_expert_edges(TOP, args.device, stats))
        dev_util.empty_cache(args.device)


if __name__ == "__main__":
    main()
