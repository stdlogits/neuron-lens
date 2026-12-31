"""Direct weight edges between MLP neuron poles and attention heads, and OV neurons, QK neurons, K/Q neurons and
experts where a model has them (pipeline stage 16; findings §12).

The residual stream is a sum: what a neuron or head writes reaches every later reader's input, so the direct
path between any two units is determined by their weights. All edges are written in the canonical 14-column
unified graph schema (``neuron_lens.data.graph``) as disjoint destination-layer shards under
``<model>/graph/weights_<site>_L<m>.parquet``, coalesced by ``index.py`` / ``publish.py`` into ``graph/L<m>.parquet``:

- ``--site mlp`` (``graph/weights_mlp_L<m>.parquet``): ``mlp→mlp`` (channel ``read``, signed), ``head→mlp``
  (channel ``read``, unsigned Frobenius), ``mlp→head`` and ``head→head`` (channels ``v``, ``q``, ``k``, unsigned
  Frobenius; same layer in sequential blocks for ``head→mlp``, earlier only in parallel blocks).
- ``--site ov`` (``graph/weights_ov_L<m>.parquet``): a gated or ICA-basis mixer's OV neurons
  (``neuron_lens.units.ov``) — ``ov→mlp`` (``read``), ``mlp→ov`` and ``ov→ov`` (channels ``v`` and ``g``). Where both
  poles of an OV neuron share a read sign (shared gate ``g`` or one-sided DeltaNet ``v``), edges emit BOTH
  ``dst_pole = +1`` and ``dst_pole = -1`` (never ``0``, which is reserved strictly for unsigned ``head``/``expert``).
- ``--site qk`` (``graph/weights_qk_L<m>.parquet``): a Gated DeltaNet's QK neurons (``neuron_lens.units.qk``) —
  ``mlp→qk`` and ``ov→qk`` (channels ``k``, ``q``). A QK neuron's write is filled in context, so it has no weight
  edges out.
- ``--site kq`` (``graph/weights_kq_L<m>.parquet``): a softmax or bilinear DeltaNet layer's K and Q neurons
  (``neuron_lens.units.kq``) — ``mlp→k``, ``mlp→q``, ``ov→k``, ``ov→q`` (channels ``k``, ``q``), plus intra-layer
  ``k→q`` bilinear attention pairings (``mechanism="bilinear_M"``, ``channel="pair"``).
- ``--site experts`` (``graph/weights_experts_L<m>.parquet``): a sparse model's experts, factored from their mean
  maps as heads are (``expert_ops``) — ``mlp→expert``, ``head→expert``, ``expert→expert`` (channels ``o`` unsigned and
  ``r`` router margin), ``expert→mlp`` (``read``), and ``expert→head`` (``v``, ``q``, ``k``).

Every edge uses the residual's metric at the receiving site (``mid`` for MLPs/experts, ``in`` for heads/OV/QK/K/Q;
``neuron_lens.estimator.metric``, findings §29). Pole→pole edges keep their signed cosine and ``|cos| ≥ SIGMAS/√d``
floor. Edges involving heads or experts use gauge-invariant effective operators, unsigned Frobenius composition score
``cos = ‖B A‖_F / (‖B‖_F ‖A‖_F)``, a Haar-rotation tail-matched floor on ``cos²``, and modeled RMS
``push = cos · a_t · gain / rms_t``. Per-band summaries go to ``data/summary/edges_<model>.{log,json}`` (and
``edges_<site>_<model>.log``); ``layers.parquet`` and ``manifest.json`` are refreshed after every run.

    python scripts/pipeline/edges.py [--device mps] [--site ov|qk|kq|experts]
"""
import argparse
import functools
import gc
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neuron_lens import device as dev_util
from neuron_lens.data import corpus, graph, metadata
from neuron_lens.estimator import metric
from neuron_lens.models import anatomy, experts, geometry, plans, projections, registry
from neuron_lens.units import heads as head_ops, kq as kq_neurons, ov as ov_neurons, qk as qk_neurons
from neuron_lens.data.catalog import (
    MODEL,
    TOP,
    TYPICAL,
    acts_path,
    column,
    documents,
    expert_table,
    gridded,
    head_table,
    lobe_signs,
    neuron_table,
    ov_signs,
)
from neuron_lens.units.mlp import directions, poles as layer_poles, writes as mlp_writes
from neuron_lens.paths import SUMMARY

STEM = registry.stem(MODEL)
SIGNS = geometry.signs(MODEL)
P = len(SIGNS)  # an MLP neuron's poles
CHANNELS = ("v", "q", "k")
SIGMAS = 5.0
RMS_DOCS = 64
STORE = 2**34  # fallback bytes of lists and writes kept on the device (CPU/MPS or when VRAM is unavailable)


def _store_budget(dev) -> int:
    """Device memory budget in bytes for cached lists and writes: 55% of VRAM on CUDA, else ``STORE`` (16 GiB,
    clamped to 55% of device memory on MPS when smaller)."""
    dt = torch.device(dev).type
    mem = dev_util.total_memory(dev)
    if dt == "cuda" and mem:
        return int(0.55 * mem)
    if dt == "mps" and mem:
        return min(STORE, int(0.55 * mem))
    return STORE


def _nbytes(obj) -> int:
    """Exact byte footprint of a tensor (including ``_metric_pack`` on metrics) or nested tuple/list/dict."""
    if isinstance(obj, torch.Tensor):
        n = obj.numel() * obj.element_size()
        pack = getattr(obj, "_metric_pack", None)
        if pack is not None:
            n += sum(t.numel() * t.element_size() for t in pack if isinstance(t, torch.Tensor))
        return n
    if isinstance(obj, dict):
        return sum(_nbytes(v) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(_nbytes(v) for v in obj)
    return 0


def _on_device_bytes(obj, dev: torch.device) -> int:
    """Bytes of ``obj`` currently resident on ``dev`` (matched by device type)."""
    if isinstance(obj, torch.Tensor):
        n = obj.numel() * obj.element_size() if obj.device.type == dev.type else 0
        pack = getattr(obj, "_metric_pack", None)
        if pack is not None:
            n += sum(t.numel() * t.element_size() for t in pack if isinstance(t, torch.Tensor) and t.device.type == dev.type)
        return n
    if isinstance(obj, dict):
        return sum(_on_device_bytes(v, dev) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(_on_device_bytes(v, dev) for v in obj)
    return 0


def _move(obj, where):
    """Move a tensor (preserving ``_metric_pack``), tuple, list, or dict of tensors to ``where``."""
    if isinstance(obj, torch.Tensor):
        return metric.to(obj, where) if hasattr(obj, "_metric_pack") else obj.to(where)
    if isinstance(obj, dict):
        return {k: _move(v, where) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_move(v, where) for v in obj)
    if isinstance(obj, list):
        return [_move(v, where) for v in obj]
    return obj


class _Budget:
    """Shared device-memory budget across all cached operators, metrics and edge lists in one stage.

    Caps total pinned accelerator bytes at ``_store_budget(dev)``, spilling anything that does not fit to CPU
    and reclaiming bytes as tensors are evicted or freed."""

    def __init__(self, dev, limit: int | None = None):
        self.dev = torch.device(dev)
        self.is_cpu = self.dev.type == "cpu"
        self.limit = _store_budget(dev) if limit is None else int(limit)
        self.used = 0

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    def place(self, nbytes: int) -> torch.device | str:
        """Return ``self.dev`` and debit ``nbytes`` if it fits in remaining budget, else ``"cpu"``."""
        if self.is_cpu:
            return self.dev
        if nbytes <= self.remaining:
            self.used += nbytes
            return self.dev
        return "cpu"

    def reserve(self, nbytes: int) -> None:
        """Account for a small mandatory device allocation in the shared budget."""
        if not self.is_cpu and nbytes > 0:
            self.used += nbytes

    def release(self, nbytes: int) -> None:
        if not self.is_cpu and nbytes > 0:
            self.used = max(0, self.used - nbytes)

    def store(self, obj):
        """Keep ``obj`` on ``self.dev`` if it fits in remaining budget, else move it to CPU."""
        return _move(obj, self.place(_nbytes(obj)))

    def evict(self, obj):
        """Move ``obj`` to CPU and return any device bytes it held to the budget."""
        if self.is_cpu or obj is None:
            return obj
        n = _on_device_bytes(obj, self.dev)
        out = _move(obj, "cpu")
        self.release(n)
        return out

    def drop(self, obj) -> None:
        """Reclaim budget for ``obj`` about to be deleted."""
        if not self.is_cpu and obj is not None:
            self.release(_on_device_bytes(obj, self.dev))

    def try_promote(self, obj):
        """Move a CPU-resident ``obj`` onto ``self.dev`` if it fits in the remaining budget."""
        if self.is_cpu or obj is None or _on_device_bytes(obj, self.dev) > 0:
            return obj
        where = self.place(_nbytes(obj))
        return _move(obj, where) if where != "cpu" else obj


def _tile(dev) -> int:
    """Element budget for one fp32 cosine block: 1/16 of GPU memory in fp32 elements (``mem // 64``), capped at
    ``2**28`` (~1 GiB) on smaller/MPS devices and up to ``7 << 28`` (~7 GiB, < 2³¹ elements for 32-bit CUDA
    indexing) on 70+ GiB CUDA GPUs."""
    mem = dev_util.total_memory(dev)
    if not mem:
        return 2**28
    cap = 7 << 28 if (torch.device(dev).type == "cuda" and mem >= 70 << 30) else 2**28
    return min(cap, max(2**23, mem // 64))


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
    lm, stack = registry.load_model(MODEL, dev, eager=False)
    seen_mid = [[] for _ in stack.layers]
    seen_in = [[] for _ in stack.layers]
    scales = [[] for _ in stack.layers]
    ascales = [[] for _ in stack.layers]
    valid = [None]  # [B, T - 1] bool mask of real positions from 1

    def keep_scale(mod, a, o, i, lay):
        s = projections.mlp_scale(lay, o)
        if s is not None:
            scales[i].append(s[:, 1:][valid[0]].cpu())

    def keep_attn_scale(mod, a, o, i, lay):
        t = o[0] if isinstance(o, tuple) else o
        s = projections.attn_scale(lay, t)
        if s is not None:
            ascales[i].append(s[:, 1:][valid[0]].cpu())
    hooks = []
    for i, lay in enumerate(stack.layers):
        p = anatomy.parts(lay)
        n1 = anatomy.module(lay, p.n1)
        if n1 is not None:
            hooks.append(n1.register_forward_pre_hook(
                lambda mod, a, i=i: seen_in[i].append(
                    geometry.centre(a[0][:, 1:][valid[0]].float(), MODEL).pow(2).mean(-1).sqrt().cpu())))
        else:
            hooks.append(lay.register_forward_pre_hook(
                lambda mod, a, kw, i=i: seen_in[i].append(
                    geometry.centre((a[0] if a else kw["hidden_states"])[:, 1:][valid[0]].float(), MODEL).pow(2).mean(-1).sqrt().cpu()),
                with_kwargs=True))
        hooks.append(projections.mid_point(lay).register_forward_pre_hook(
            lambda mod, a, i=i: seen_mid[i].append(
                geometry.centre(a[0][:, 1:][valid[0]].float(), MODEL).pow(2).mean(-1).sqrt().cpu())))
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
    scalars = torch.tensor([projections.layer_scale(lay) for lay in stack.layers])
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
    if not registry.is_bar(MODEL):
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
    lm, stack = registry.load_model(MODEL, dev, eager=False)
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
    """Inter-layer path gain from source ``(src_l, 'mlp'|'attn')`` to destination ``(dst_m, 'mid'|'in')``.

    On BAR models, branch gains (``mlp_gain`` / ``attn_gain``) are already folded into the source write vectors
    (``mlp.writes``, ``projections.ov``) and head write lengths (``h_out``), so only the BAR router weight ``w``
    and post-norm scale apply here."""
    if bar is not None:
        rw = bar["rw_m"][dst_m] if dst_kind == "mid" else bar["rw_a"][dst_m]
        slot = 1 + (src_l // bar["rbs"])
        w = 1.0 if rw is None else float(rw[slot])
        if src_kind == "mlp":
            return float(mlp_scale[src_l].item()) * w
        return float(attn_scale[src_l].item()) * w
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


def _write_cache_dtype(w: torch.Tensor) -> torch.dtype:
    """Lossless half dtype (``bf16`` or ``fp16``) if ``w`` round-trips bit-identically, else ``w.dtype``."""
    if w.dtype != torch.float32:
        return w.dtype
    for dt in (torch.bfloat16, torch.float16):
        ok = True
        for c0 in range(0, w.shape[1], 4096):
            sl = w[:, c0:c0 + 4096]
            if not torch.equal(sl, sl.to(dt).float()):
                ok = False
                break
        if ok:
            return dt
    return w.dtype


def _cache_write(w: torch.Tensor, store) -> torch.Tensor:
    """Move a layer's ``down_proj`` writes to ``store`` in lossless half precision (on GPU as well as CPU)."""
    dt = _write_cache_dtype(w)
    wc = w.to(dt) if dt != w.dtype else w
    return wc.to(store)


def _store_write(w: torch.Tensor, act: torch.Tensor, budget: _Budget) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress ``w`` to its lossless half dtype (if any) before budgeting, then place ``(w, act)`` on GPU or CPU."""
    dt = _write_cache_dtype(w)
    wc = w.to(dt) if dt != w.dtype else w
    store = budget.place(_nbytes(wc) + _nbytes(act))
    return wc.to(store), act.to(store)


def _vec_norm_linv(w_T: torch.Tensor, L_inv: torch.Tensor) -> torch.Tensor:
    """``[n]``: ``metric.vec_norm(w_T, s2).squeeze(1)`` using only ``L_inv`` (``L_inv.T @ L_inv == S^{-1}``)."""
    return (w_T @ L_inv.to(w_T.device, w_T.dtype).T).norm(dim=-1)


class _WnormCache:
    """Shared 1D fp32 CPU cache of ``vec_norm(w_l.T, s2_{mid|in}[m])`` across sites inside ``edges.py:main()``."""

    def __init__(self, *, keep_mid: bool = True, keep_in: bool = True):
        self.mid: dict[tuple[int, int], tuple[torch.Tensor, bool]] = {}
        self.in_: dict[tuple[int, int], tuple[torch.Tensor, bool]] = {}
        self.keep_mid = keep_mid
        self.keep_in = keep_in

    def _bucket(self, site: str) -> tuple[dict[tuple[int, int], tuple[torch.Tensor, bool]], bool]:
        return (self.mid, self.keep_mid) if site == "mid" else (self.in_, self.keep_in)

    def get(self, site: str, l: int, m: int, *, need_all: bool = False) -> torch.Tensor | None:
        bucket, _ = self._bucket(site)
        entry = bucket.get((l, m))
        if entry is None:
            return None
        arr, is_full = entry
        if need_all and not is_full:
            return None
        return arr

    def put(self, site: str, l: int, m: int, norm: torch.Tensor, *, is_full: bool) -> None:
        bucket, keep = self._bucket(site)
        if keep:
            bucket[(l, m)] = (norm.detach().cpu(), is_full)

    def clear(self, site: str) -> None:
        bucket, _ = self._bucket(site)
        bucket.clear()


def _mlp_wnorm(
    cache: _WnormCache | None,
    site: str,
    l: int,
    m: int,
    w_l: torch.Tensor,
    has_act: torch.Tensor,
    *,
    s2: torch.Tensor | None = None,
    L_inv: torch.Tensor | None = None,
    need_all: bool = False,
) -> torch.Tensor:
    """1D fp32 ``vec_norm`` of MLP layer ``l``'s writes in layer ``m``'s ``site`` (``"mid"`` or ``"in"``) metric.
    Reuses ``cache`` when present, and skips dead columns (``~has_act``) before calling ``vec_norm`` unless
    ``need_all=True`` (``l == m - 1`` in ``compute`` where ``near`` needs live-norm columns with zero activation)."""
    dev = w_l.device
    if cache is not None:
        cached = cache.get(site, l, m, need_all=need_all)
        if cached is not None:
            return cached.to(dev, non_blocking=True)
    f = w_l.shape[1]
    all_cols = need_all or bool(has_act.all())
    if all_cols:
        norm = _vec_norm_linv(w_l.T, L_inv) if L_inv is not None else metric.vec_norm(w_l.T, s2).squeeze(1)
    else:
        norm = torch.zeros(f, device=dev, dtype=torch.float32)
        if has_act.any():
            w_sub = w_l[:, has_act].T
            norm[has_act] = _vec_norm_linv(w_sub, L_inv) if L_inv is not None else metric.vec_norm(w_sub, s2).squeeze(1)
    if cache is not None:
        cache.put(site, l, m, norm, is_full=all_cols)
    return norm


_SPOOL_SCHEMA = pa.schema([
    ("row", pa.int32()),
    ("id", pa.int32()),
    ("push", pa.float32()),
    ("cos", pa.float32()),
])
_SPOOL_BUF_BYTES = 4 << 20
_SPOOL_TOTAL_BYTES = 128 << 20


class _OutSpool:
    """Disk-backed sparse accumulator for outgoing ``mlp -> expert`` edges keyed by ``(channel, src_layer)``.
    Eliminates holding ``L`` layers of ``n_out_expert`` simultaneously (``21 GB`` on 35B-A3B) and ``840 GB``
    CPU<->GPU ping-pong: only surviving candidate edges are copied GPU->CPU and reduced one ``(c, l)`` at a time."""

    def __init__(self, tmp_dir: Path):
        self.tmp_dir = tmp_dir
        self._bufs: dict[tuple[str, int], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
        self._buf_bytes: dict[tuple[str, int], int] = {}
        self._total_bytes: int = 0
        self._writers: dict[tuple[str, int], pq.ParquetWriter] = {}

    def _path(self, key: tuple[str, int]) -> Path:
        c, l = key
        return self.tmp_dir / f"n_out_{c}_L{l:02d}.parquet"

    def _flush_key(self, key: tuple[str, int]) -> None:
        chunks = self._bufs.pop(key, None)
        nb = self._buf_bytes.pop(key, 0)
        self._total_bytes -= nb
        if not chunks:
            return
        rows = np.concatenate([x[0] for x in chunks]) if len(chunks) > 1 else chunks[0][0]
        eids = np.concatenate([x[1] for x in chunks]) if len(chunks) > 1 else chunks[0][1]
        push = np.concatenate([x[2] for x in chunks]) if len(chunks) > 1 else chunks[0][2]
        cos = np.concatenate([x[3] for x in chunks]) if len(chunks) > 1 else chunks[0][3]
        tab = pa.table({
            "row": pa.array(rows, pa.int32()),
            "id": pa.array(eids, pa.int32()),
            "push": pa.array(push, pa.float32()),
            "cos": pa.array(cos, pa.float32()),
        }, schema=_SPOOL_SCHEMA)
        w = self._writers.get(key)
        if w is None:
            w = pq.ParquetWriter(self._path(key), _SPOOL_SCHEMA, compression="zstd", compression_level=1)
            self._writers[key] = w
        w.write_table(tab, row_group_size=524_288)

    def add(self, channel: str, src_layer: int, rows: torch.Tensor, eid: torch.Tensor,
            push: torch.Tensor, cos: torch.Tensor) -> None:
        if rows.numel() == 0:
            return
        r_np = rows.detach().to("cpu", torch.int32).numpy()
        i_np = eid.detach().to("cpu", torch.int32).numpy()
        p_np = push.detach().to("cpu", torch.float32).numpy()
        c_np = cos.detach().to("cpu", torch.float32).numpy()
        key = (channel, src_layer)
        nb = r_np.nbytes + i_np.nbytes + p_np.nbytes + c_np.nbytes
        self._bufs.setdefault(key, []).append((r_np, i_np, p_np, c_np))
        self._buf_bytes[key] = self._buf_bytes.get(key, 0) + nb
        self._total_bytes += nb
        if self._buf_bytes[key] >= _SPOOL_BUF_BYTES:
            self._flush_key(key)
        elif self._total_bytes >= _SPOOL_TOTAL_BYTES:
            biggest = max(self._buf_bytes, key=self._buf_bytes.__getitem__)
            self._flush_key(biggest)

    def reduce(self, channel: str, src_layer: int, n_rows: int, k: int) -> tuple:
        """Reduce all spooled candidates for ``(channel, src_layer)`` into one CPU ``(score, id, push, cos)``
        ``[n_rows, k]`` tuple and delete its temporary file immediately."""
        key = (channel, src_layer)
        w = self._writers.pop(key, None)
        if w is not None:
            w.close()
        out = _empty(n_rows, k, "cpu")
        p = self._path(key)
        if p.exists():
            pf = pq.ParquetFile(p)
            for rg in range(pf.num_row_groups):
                tab = pf.read_row_group(rg)
                r_t = torch.from_numpy(tab.column("row").to_numpy(zero_copy_only=False).copy()).long()
                i_t = torch.from_numpy(tab.column("id").to_numpy(zero_copy_only=False).copy()).to(torch.int32)
                p_t = torch.from_numpy(tab.column("push").to_numpy(zero_copy_only=False).copy()).float()
                c_t = torch.from_numpy(tab.column("cos").to_numpy(zero_copy_only=False).copy()).float()
                _merge_sparse_rows(out, r_t, p_t.abs(), i_t, p_t, c_t, k)
            del pf
            p.unlink(missing_ok=True)
        chunks = self._bufs.pop(key, None)
        nb = self._buf_bytes.pop(key, 0)
        self._total_bytes -= nb
        if chunks:
            for r_np, i_np, p_np, c_np in chunks:
                r_t = torch.from_numpy(r_np).long()
                i_t = torch.from_numpy(i_np)
                p_t = torch.from_numpy(p_np)
                c_t = torch.from_numpy(c_np)
                _merge_sparse_rows(out, r_t, p_t.abs(), i_t, p_t, c_t, k)
        return out

    def close(self) -> None:
        for w in self._writers.values():
            w.close()
        self._writers.clear()
        self._bufs.clear()
        self._buf_bytes.clear()
        self._total_bytes = 0


class _EdgeStream:
    """Per-destination-layer temporary Parquet buffer for streaming large write-once edge lists off Host RAM."""

    def __init__(self, tmp_dir: Path):
        self.tmp_dir = tmp_dir
        self._writers: dict[int, pq.ParquetWriter] = {}

    def _path(self, dst_layer: int) -> Path:
        return self.tmp_dir / f"L{dst_layer:02d}.parquet"

    def add(self, dst_layer: int, tab: pa.Table) -> None:
        if tab.num_rows == 0:
            return
        w = self._writers.get(dst_layer)
        if w is None:
            w = pq.ParquetWriter(self._path(dst_layer), graph.GRAPH_SCHEMA, compression="zstd", compression_level=1)
            self._writers[dst_layer] = w
        w.write_table(tab, row_group_size=graph.GRAPH_ROW_GROUP_SIZE)

    def add_by_dst_layer(self, tab: pa.Table) -> None:
        if tab.num_rows == 0:
            return
        dl = tab.column("dst_layer").to_numpy(zero_copy_only=False)
        if int(dl.min()) == int(dl.max()):
            self.add(int(dl[0]), tab)
            return
        order = np.argsort(dl, kind="stable")
        dl_s = dl[order]
        uniq, starts, counts = np.unique(dl_s, return_index=True, return_counts=True)
        for u, s, c in zip(uniq.tolist(), starts.tolist(), counts.tolist()):
            self.add(int(u), tab.take(pa.array(order[s:s + c], pa.int64())))

    def take(self, dst_layer: int) -> pa.Table:
        w = self._writers.pop(dst_layer, None)
        if w is not None:
            w.close()
        p = self._path(dst_layer)
        if not p.exists():
            return graph.empty_table()
        tab = pq.read_table(p)
        p.unlink(missing_ok=True)
        return tab

    def close(self) -> None:
        for w in self._writers.values():
            w.close()
        self._writers.clear()


def merge(best: tuple, new: tuple, k: int) -> tuple:
    """Keep the ``k`` highest scores of two ``(score, id, push, cos)`` lists, row by row."""
    cat = [torch.cat([a, b.to(a.dtype)], 1) for a, b in zip(best, new)]
    top = cat[0].topk(k, dim=1).indices
    return tuple(c.gather(1, top) for c in cat)


def _use_bf16_gemm(dev) -> bool:
    """Use bfloat16 Tensor Core GEMMs (fp32 output, fp32 norms) on SM80+ CUDA."""
    d = torch.device(dev)
    return d.type == "cuda" and torch.cuda.get_device_capability(d)[0] >= 8


def _gemm(a: torch.Tensor, b: torch.Tensor, *, bf16: bool | None = None) -> torch.Tensor:
    """Matrix product returning fp32; casts operands to bfloat16 on SM80+ CUDA when ``bf16`` is enabled."""
    if bf16 is None:
        bf16 = _use_bf16_gemm(a.device)
    if bf16:
        return (a.to(torch.bfloat16) @ b.to(torch.bfloat16)).float()
    return a @ b


def _expert_o_gram(o: torch.Tensor) -> torch.Tensor:
    """Flattened receiving Gram matrices ``vec(O_e^T O_e)`` ``[E, d*d]`` for ``o`` ``[E, I, d]``."""
    return torch.bmm(o.transpose(1, 2), o).flatten(1)


def _expert_frobenius_gram(
    G_O: torch.Tensor,
    src: torch.Tensor,
    *,
    chunk_size: int | None = None,
    o_chunk_size: int | None = None,
) -> torch.Tensor:
    """Exact Frobenius norms ``||O_{e1} S_{e2}||_F`` via the Gram identity
    ``||O_{e1} S_{e2}||_F^2 = tr((O_{e1}^T O_{e1})(S_{e2} S_{e2}^T)) = <vec(G^O_{e1}), vec(G^S_{e2})>``.

    Accepts either precomputed ``G_O`` ``[E_dst, d*d]`` (from ``_expert_o_gram``) or raw ``O`` ``[E_dst, I, d]``
    (chunked over ``E_dst`` in ``<= 512 MiB`` blocks so low-VRAM GPUs never allocate a full ``[E, d*d]`` Gram).
    ``src`` is ``[E_src, d, I_l]``, chunked over ``E_src`` in ``<= 512 MiB`` blocks."""
    dev = src.device
    E_src, d, _ = src.shape
    ec_s = chunk_size if chunk_size is not None else max(1, min(E_src, (512 << 20) // max(1, d * d * 4)))
    if G_O.ndim == 2:
        E_dst = G_O.shape[0]
        num = torch.empty((E_dst, E_src), device=G_O.device, dtype=torch.float32)
        for e0 in range(0, E_src, ec_s):
            e1 = min(e0 + ec_s, E_src)
            s_chunk = src[e0:e1]
            G_S = torch.bmm(s_chunk, s_chunk.transpose(1, 2)).flatten(1)
            num[:, e0:e1] = (G_O @ G_S.T).clamp_min(0.0).sqrt()
            del G_S
        return num
    E_dst = G_O.shape[0]
    ec_o = o_chunk_size if o_chunk_size is not None else max(1, min(E_dst, (512 << 20) // max(1, d * d * 4)))
    num = torch.empty((E_dst, E_src), device=dev, dtype=torch.float32)
    for o0 in range(0, E_dst, ec_o):
        o1 = min(o0 + ec_o, E_dst)
        G_O_blk = _expert_o_gram(G_O[o0:o1].to(dev, non_blocking=True))
        for e0 in range(0, E_src, ec_s):
            e1 = min(e0 + ec_s, E_src)
            s_chunk = src[e0:e1]
            G_S = torch.bmm(s_chunk, s_chunk.transpose(1, 2)).flatten(1)
            num[o0:o1, e0:e1] = (G_O_blk @ G_S.T).clamp_min(0.0).sqrt()
            del G_S
        del G_O_blk
    return num


def _cache_expert_o_gram(dev, E: int, d: int, budget: _Budget) -> bool:
    """Keep full ``G_O`` ``[E, d*d]`` resident only when small (``<= 512 MiB``) or budgeted on ``> 32 GiB`` GPUs."""
    g_bytes = E * d * d * 4
    if g_bytes <= (512 << 20):
        return True
    mem = dev_util.total_memory(dev)
    if mem and mem <= (32 << 30):
        return False
    return budget.is_cpu or g_bytes <= budget.remaining


_SPARSE_EDGE_FRAC = 0.05


def _merge_sparse_rows(best: tuple, rows: torch.Tensor, sc: torch.Tensor, eid: torch.Tensor,
                       push: torch.Tensor, cos: torch.Tensor, k: int) -> None:
    """Merge sparse candidate entries ``(rows, sc, eid, push, cos)`` into ``best`` in place, touching only rows
    that have at least one surviving entry."""
    if rows.numel() == 0:
        return
    dev = rows.device
    ord1 = sc.argsort(descending=True, stable=True)
    order = ord1[rows[ord1].argsort(stable=True)]
    r_s = rows[order]
    u_rows, counts = torch.unique_consecutive(r_s, return_counts=True)
    U = int(u_rows.numel())
    ends = counts.cumsum(0)
    starts = ends - counts
    grp = torch.repeat_interleave(torch.arange(U, device=dev), counts)
    rnk = torch.arange(len(r_s), device=dev) - torch.repeat_interleave(starts, counts)
    keep = rnk < k
    g_k, rnk_k, ord_k = grp[keep], rnk[keep], order[keep]
    m_max = min(k, int(counts.max().item()))
    new_sc = torch.full((U, m_max), -1.0, device=dev, dtype=best[0].dtype)
    new_id = torch.full((U, m_max), -1, device=dev, dtype=best[1].dtype)
    new_push = torch.full((U, m_max), float("nan"), device=dev, dtype=best[2].dtype)
    new_cos = torch.full((U, m_max), float("nan"), device=dev, dtype=best[3].dtype)
    new_sc[g_k, rnk_k] = sc[ord_k]
    new_id[g_k, rnk_k] = eid[ord_k].to(best[1].dtype)
    new_push[g_k, rnk_k] = push[ord_k]
    new_cos[g_k, rnk_k] = cos[ord_k]
    merged = merge(tuple(t[u_rows] for t in best), (new_sc, new_id, new_push, new_cos), k)
    for t, v in zip(best, merged):
        t[u_rows] = v


def _update_block_sparse(c: torch.Tensor, ok: torch.Tensor, cols: torch.Tensor, size: torch.Tensor,
                         g_sgn: float, g_abs: float, l: int, m: int, f: int, k: int,
                         in_m: tuple, out_l: tuple | None, signs: tuple[int, ...] | None = None,
                         *, src0: int | None = None, tgt0: int | None = None, stride: int | None = None,
                         out_sink=None) -> tuple:
    """Update ``in_m`` and ``out_l`` (or emit surviving out-edges to ``out_sink``) from only ``ok`` entries of ``c``.
    When ``out_l`` lives on CPU and ``c`` on GPU, merges only touched rows directly on CPU without transferring ``out_l``."""
    if signs is None:
        signs = SIGNS
    p_cnt = len(signs)
    src_base = l * p_cnt * f if src0 is None else src0
    tgt_base = m * p_cnt * f if tgt0 is None else tgt0
    src_stride = f if stride is None else stride
    r_idx, c_idx = ok.nonzero(as_tuple=True)
    if r_idx.numel() == 0:
        return in_m
    dev = c.device
    out_dev = None if out_l is None else out_l[0].device
    id_dtype = torch.int32 if out_l is None else out_l[1].dtype
    c_nz = c[r_idx, c_idx]
    ac_nz = c_nz.abs()

    # Out-edges: for each source neuron n, |push| is monotone in |c|, so both poles share one ranking per column.
    ord_c1 = ac_nz.argsort(descending=True, stable=True)
    ord_c = ord_c1[c_idx[ord_c1].argsort(stable=True)]
    cs = c_idx[ord_c]
    u_c, cnt_c = torch.unique_consecutive(cs, return_counts=True)
    U_c = int(u_c.numel())
    ends_c = cnt_c.cumsum(0)
    starts_c = ends_c - cnt_c
    grp_c = torch.repeat_interleave(torch.arange(U_c, device=dev), cnt_c)
    rnk_c = torch.arange(len(cs), device=dev) - torch.repeat_interleave(starts_c, cnt_c)
    keep_c = rnk_c < k
    g_ck, rnk_ck, ord_ck = grp_c[keep_c], rnk_c[keep_c], ord_c[keep_c]
    m_c = min(k, int(cnt_c.max().item()))
    c_out_sp = torch.zeros((U_c, m_c), device=dev, dtype=c.dtype)
    r_out_sp = torch.full((U_c, m_c), -1, device=dev, dtype=id_dtype)
    ok_out_sp = torch.zeros((U_c, m_c), device=dev, dtype=torch.bool)
    c_out_sp[g_ck, rnk_ck] = c_nz[ord_ck]
    r_out_sp[g_ck, rnk_ck] = (tgt_base + r_idx[ord_ck]).to(id_dtype)
    ok_out_sp[g_ck, rnk_ck] = True

    in_rows, in_sc, in_id, in_push, in_cos = [], [], [], [], []
    for p_idx, sgn in enumerate(signs):
        cols_p = cols + p_idx * f
        sz_p = size[cols_p]
        sz_nz = sz_p[c_idx]
        v = sz_nz > 0
        if v.any():
            r_v, c_v, sz_v = r_idx[v], c_idx[v], sz_nz[v]
            cos_v = (sgn * g_sgn) * c_nz[v]
            push_v = cos_v * (sz_v * g_abs)
            in_rows.append(r_v)
            in_sc.append(push_v.abs())
            in_id.append((src_base + p_idx * src_stride + cols[c_v]).to(in_m[1].dtype))
            in_push.append(push_v)
            in_cos.append(cos_v)
        u_cols_p = cols_p[u_c]
        sz_u = size[u_cols_p]
        live_u = sz_u > 0
        if live_u.any():
            u_live = u_cols_p[live_u]
            cos_p = (sgn * g_sgn) * c_out_sp[live_u]
            push_p = cos_p * (sz_u[live_u, None] * g_abs)
            ok_l = ok_out_sp[live_u]
            if out_l is None:
                if out_sink is not None:
                    row_rep = u_live[:, None].expand_as(ok_l)[ok_l]
                    out_sink(row_rep, r_out_sp[live_u][ok_l], push_p[ok_l], cos_p[ok_l])
            else:
                sc_out = torch.where(ok_l, push_p.abs(), -1.0)
                u_live_out = u_live.to(out_dev)
                if out_dev != dev:
                    cand = (sc_out.to(out_dev), r_out_sp[live_u].to(out_dev), push_p.to(out_dev), cos_p.to(out_dev))
                    new = merge(tuple(t[u_live_out] for t in out_l), cand, k)
                    for t, val in zip(out_l, new):
                        t[u_live_out] = val
                else:
                    new = merge(tuple(t[u_live_out] for t in out_l), (sc_out, r_out_sp[live_u], push_p, cos_p), k)
                    for t, val in zip(out_l, new):
                        t[u_live_out] = val
    if in_rows:
        if len(in_rows) == 1:
            _merge_sparse_rows(in_m, in_rows[0], in_sc[0], in_id[0], in_push[0], in_cos[0], k)
        else:
            _merge_sparse_rows(in_m, torch.cat(in_rows), torch.cat(in_sc), torch.cat(in_id),
                               torch.cat(in_push), torch.cat(in_cos), k)
    return in_m


def _update_block_dense(c: torch.Tensor, ac: torch.Tensor, ok: torch.Tensor, cols: torch.Tensor,
                        size: torch.Tensor, floor: float, g_sgn: float, g_abs: float,
                        l: int, m: int, f: int, k: int, in_m: tuple, out_l: tuple | None,
                        signs: tuple[int, ...] | None = None,
                        *, src0: int | None = None, tgt0: int | None = None, stride: int | None = None,
                        out_sink=None) -> tuple:
    """Dense fallback for updating ``in_m`` and ``out_l`` (or emitting to ``out_sink``) when ``ok`` exceeds ``_SPARSE_EDGE_FRAC``."""
    if signs is None:
        signs = SIGNS
    p_cnt = len(signs)
    src_base = l * p_cnt * f if src0 is None else src0
    tgt_base = m * p_cnt * f if tgt0 is None else tgt0
    src_stride = f if stride is None else stride
    dev = c.device
    out_dev = None if out_l is None else out_l[0].device
    # Out-edges: ac >= 0 and floor > 0, so topk on ac directly selects the same top-k >= floor (ok_out filters below floor).
    top_out = ac.T.contiguous().topk(min(k, c.shape[0]), dim=1).indices  # [len(cols), k]
    c_out = c.T.gather(1, top_out)  # [len(cols), k]
    ok_out = c_out.abs() >= floor
    for p_idx, sgn in enumerate(signs):
        cols_p = cols + p_idx * f
        sz_p = size[cols_p]  # [len(cols)]
        # In-edges for this pole sign: fold sign(g_scale) into cos so cos and push always match in sign
        sc_in = torch.where(ok & (sz_p > 0), ac * (sz_p * g_abs), -1.0)
        top_in = sc_in.topk(min(k, sc_in.shape[1]), dim=1).indices
        c_in = (sgn * g_sgn) * c.gather(1, top_in)
        p_in = c_in * (sz_p[top_in] * g_abs)
        in_m = merge(in_m, (sc_in.gather(1, top_in), src_base + p_idx * src_stride + cols[top_in], p_in, c_in), k)
        # Out-edges for this pole sign
        cos_p = (sgn * g_sgn) * c_out
        push_p = cos_p * (sz_p[:, None] * g_abs)
        ok_p = ok_out & (sz_p[:, None] > 0)
        if out_l is None:
            if out_sink is not None and ok_p.any():
                row_rep = cols_p[:, None].expand_as(ok_p)[ok_p]
                out_sink(row_rep, (tgt_base + top_out)[ok_p], push_p[ok_p], cos_p[ok_p])
        else:
            sc_out = torch.where(ok_p, push_p.abs(), -1.0)
            cols_p_out = cols_p.to(out_dev)
            new = merge(tuple(t[cols_p_out].to(dev) for t in out_l), (sc_out, tgt_base + top_out, push_p, cos_p), k)
            for t, v in zip(out_l, new):
                t[cols_p_out] = v.to(out_dev)
    return in_m


def _empty(n: int, k: int, device) -> tuple:
    return (torch.full((n, k), -1.0, device=device), torch.full((n, k), -1, dtype=torch.int32, device=device),
            torch.full((n, k), float("nan"), device=device), torch.full((n, k), float("nan"), device=device))


def compute(k: int, dev, stats: tuple | None = None, *,
            wnorm_cache: _WnormCache | None = None) -> tuple[list, list, torch.Tensor, torch.Tensor, torch.Tensor]:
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
    budget = _Budget(dev)
    budget.reserve(d * d * 4)  # rot
    outs_store = budget.place(L * P * f * k * 16)
    dev_t = torch.device(dev)
    outs_store_dev = torch.device(outs_store)
    outs_is_cpu = outs_store_dev.type == "cpu" and dev_t.type != "cpu"
    to = lambda x, where: tuple(t.to(where) for t in x)
    cpu = lambda x: tuple(t.cpu() for t in x)
    units = {}
    if L > 1:
        units[0] = _store_write(first[0], first[1], budget)
    del first

    floor = SIGMAS / d ** 0.5
    ins = [_empty(P * f, k, "cpu") for _ in range(L)]  # write-once per m
    outs = [_empty(P * f, k, outs_store) for _ in range(L)]
    qr_dev = torch.device("cpu") if dev_t.type == "mps" else dev_t
    rot = torch.linalg.qr(torch.randn(d, d, device=qr_dev, dtype=torch.float32,
                                      generator=torch.Generator(device=qr_dev).manual_seed(0)))[0].to(dev)
    prev = torch.full((L, 2, P * f), float("nan"))
    cb = f if (P * f) ** 2 <= tile else max(1, tile // (P * f * P))
    use_bf16 = _use_bf16_gemm(dev)
    t0 = time.perf_counter()
    for m in range(1, L):
        wm, am, read, s2 = poles(m, dev)
        if m < L - 1:
            units[m] = _store_write(wm, am, budget)
        del wm, am
        read_w = metric.whiten_cov(read, s2)
        read_gemm = read.to(torch.bfloat16) if use_bf16 else read
        del read
        in_m = _empty(P * f, k, dev)
        for l in range(m):
            act_l = units[l][1].to(dev, non_blocking=True)
            has_act = (act_l.view(P, f) > 0).any(dim=0)
            gain = _path_gain(l, "mlp", m, "mid", mlp_scale, scalars, attn_scale, bar), rms[m].item()
            g_scale = gain[0] / gain[1]
            g_sgn = -1.0 if g_scale < 0 else 1.0
            g_abs = abs(g_scale)
            if l < m - 1 and (g_abs == 0 or not has_act.any()):
                continue
            w_raw = units[l][0].to(dev, non_blocking=True).float()
            norm = _mlp_wnorm(wnorm_cache, "mid", l, m, w_raw, has_act, s2=s2, need_all=(l == m - 1))
            w = w_raw / norm.clamp_min(1e-30)[None, :]
            del w_raw
            size = act_l * torch.cat([norm] * P)
            # Keep outs[l] on CPU when outs_store == "cpu": sparse blocks update only touched rows on CPU,
            # promoting out_l to GPU lazily only if a dense block fires.
            out_l = outs[l]
            out_on_dev = not outs_is_cpu
            near = torch.full((2, P * f), -torch.inf, device=dev)
            # Pre-filter dead source columns before GEMM; on l == m - 1 keep live-norm columns with act == 0 for exact near.
            if l == m - 1:
                col_mask = norm > 0
            else:
                col_mask = ((norm > 0) & has_act) if g_abs > 0 else torch.zeros(f, dtype=torch.bool, device=dev)
            live_cols = col_mask.nonzero(as_tuple=True)[0]
            n_live = int(live_cols.numel())
            all_live = (n_live == f)
            if l == m - 1 and n_live == 0 and f > 0:
                near.fill_(0.0)
            for c0 in range(0, n_live, cb):
                c1 = min(c0 + cb, n_live)
                if all_live:
                    cols = torch.arange(c0, c1, device=dev)
                    w_blk = w[:, c0:c1]
                else:
                    cols = live_cols[c0:c1]
                    w_blk = w[:, cols]
                c = _gemm(read_gemm, w_blk, bf16=use_bf16)  # [P·f, len(cols)]
                ac = c.abs()
                if l == m - 1:
                    near[0] = torch.maximum(near[0], ac.amax(1))
                    near[1] = torch.maximum(near[1], (read_w @ (rot @ metric.whiten_vec(w_blk, s2, dim=0))).abs().amax(1))
                if g_abs > 0:
                    ok = ac >= floor
                    nnz = int(ok.sum().item())
                    if nnz > 0:
                        if nnz <= int(_SPARSE_EDGE_FRAC * c.numel()):
                            in_m = _update_block_sparse(c, ok, cols, size, g_sgn, g_abs, l, m, f, k, in_m, out_l)
                        else:
                            if not out_on_dev:
                                out_l = to(out_l, dev)
                                out_on_dev = True
                            in_m = _update_block_dense(c, ac, ok, cols, size, floor, g_sgn, g_abs, l, m, f, k, in_m, out_l)
                    del ok
                del c, ac, w_blk
            if l == m - 1:
                prev[m] = near.cpu()
            if outs_is_cpu and out_on_dev:
                outs[l] = to(out_l, outs_store)
            del out_l, w
        ins[m] = cpu(in_m)
        del read_gemm, in_m
        print(f"{time.strftime('%H:%M:%S')} L{m}: in from L0-L{m - 1}, {time.perf_counter() - t0:.0f}s", flush=True)
    del units
    return ins, [cpu(x) for x in outs], rms, mlp_scale, prev


def _head_write_lengths(src: torch.Tensor, s2: torch.Tensor, h_out: torch.Tensor | None,
                        out_top: torch.Tensor, geo: list, l: int) -> torch.Tensor:
    """``[Hl]``: each head's typical high-firing write length in the receiving metric ``s2``."""
    Hl = geo[l].q_heads
    if h_out is not None:
        o = h_out[l, :Hl, :TYPICAL].to(s2.device, torch.float32)  # [Hl, TYPICAL, d]
        return metric.whiten_vec(o, s2).norm(dim=-1).median(dim=-1).values
    raw_f = src.flatten(1).norm(dim=1).clamp_min(1e-30)
    met_f = metric.whiten_vec(src, s2, dim=1).flatten(1).norm(dim=1)
    return out_top[l, :Hl].to(s2.device) * (met_f / raw_f)


_HEAD_P1_R_BLK = 16384


def compute_head_edges(k: int, dev, stats: tuple, *, stream: _EdgeStream | None = None,
                       wnorm_cache: _WnormCache | None = None) -> dict:
    """Direct weight edges involving attention heads: ``attn -> MLP``, ``MLP -> attn`` and ``attn -> attn``,
    using gauge-invariant effective head operators (``neuron_lens.heads.operators``) and Haar tail-matched floors."""
    dev_util.enable_tf32(dev)
    rms_mid, rms_in, mlp_scale, scalars, attn_scale = stats
    bar = _bar_stats(dev)
    geo = geometry.layout(MODEL)
    L, H = len(geo), geometry.max_heads(MODEL)
    par = int(geometry.parallel(MODEL))
    d, f = registry.text_config(MODEL).hidden_size, experts.width(MODEL)
    st = extra = h_out = None
    if acts_path().exists():
        saved = torch.load(acts_path(), weights_only=False, map_location="cpu", mmap=True)
        st, extra = saved["state"]["total"], saved["state"]["extra"]
        h_out = saved["state"]["top"]["h_out"]  # [L, H, TOP, d]
    act_top = gridded(pq.read_table(head_table("acts"), columns=["act_top"]).column(0).to_numpy().copy()).float()
    budget = _Budget(dev)
    cpu = lambda tup: tuple(t.cpu() for t in tup)
    # Write-once per outer layer: stream directly off Host RAM when a sink is provided, else keep on CPU.
    mlp_u, mlp_p = _pole_arrays(f, SIGNS) if stream is not None else (None, None)
    n_in_head = None if stream is not None else [_empty(P * f, k, "cpu") for _ in range(L)]
    n_out_head = None if stream is not None else {c: [_empty(P * f, k, "cpu") for _ in range(L)] for c in CHANNELS}
    budget.reserve(L * H * k * 16 * (1 + 3 * len(CHANNELS)))
    h_in_pole = {c: _empty(L * H, k, dev) for c in CHANNELS}
    h_out_pole = _empty(L * H, k, dev)
    h_in_head = {c: _empty(L * H, k, dev) for c in CHANNELS}
    h_out_head = {c: _empty(L * H, k, dev) for c in CHANNELS}
    t0 = time.perf_counter()

    # Build per-layer operators and receiving stats against one shared GPU budget.
    # If all srcs + recvs + s2_ins fit simultaneously, keep everything on GPU; otherwise prioritize srcs on GPU
    # for Phase 1, then evict srcs and promote the highest-reuse late recvs + s2_ins onto GPU for Phase 2.
    srcs_est = sum(geo[l].q_heads * d * geo[l].head_dim * 4 for l in range(L - (1 if par else 0)))
    recvs_est = sum(geo[m].q_heads * (geo[m].head_dim + 2 * geo[m].kd) * d * 4 + 3 * d * d * 4 for m in range(1, L))
    all_fit = budget.is_cpu or (srcs_est + recvs_est <= budget.remaining)
    srcs: list[torch.Tensor | None] = [None] * L
    recvs: dict[int, dict[str, tuple]] = {}
    s2_ins: dict[int, torch.Tensor] = {}
    for l, g in enumerate(geo):
        op = head_ops.operators(MODEL, g, st, extra, dev)
        src = op.pop("src")
        if l < L - 1 or par == 0:
            srcs[l] = budget.store(src)
        del src
        if l >= 1:
            Hm = g.q_heads
            s2_m = metric.s2(MODEL, "in", l, dev)
            recvs[l] = {}
            for c in CHANNELS:
                R = op.pop(c)  # [Hm, r, d]
                r = R.shape[1]
                rnorm, q2 = _recv_stats(R, s2_m)
                fl_mlp = cos_floor(1.0, q2, d, SIGMAS)[:, None]  # [Hm, 1]
                R_flat = R.reshape(Hm * r, d)
                R_stored = budget.store(R_flat) if all_fit else R_flat.cpu()
                recvs[l][c] = (R_stored, r, rnorm, q2, fl_mlp)
                del R, R_flat
            s2_ins[l] = budget.store(s2_m) if all_fit else metric.to(s2_m, "cpu")
            del s2_m
        del op

    # 1. attn -> MLP: heads of layer l <= m - par into poles of layer m.
    use_bf16 = _use_bf16_gemm(dev)
    r_blk = _HEAD_P1_R_BLK
    for m in range(par, L):
        _, _, read, s2 = poles(m, dev)  # [P·f, d]
        read_g = read.to(torch.bfloat16) if use_bf16 else read
        in_m = _empty(P * f, k, dev)
        for l in range(m - par + 1):
            Hl, hd = geo[l].q_heads, geo[l].head_dim
            src = srcs[l].to(dev)  # [Hl, d, hd]
            unorm, p2 = _factor_stats(src, s2)
            src_g = src.permute(1, 0, 2).reshape(d, Hl * hd)
            if use_bf16:
                src_g = src_g.to(torch.bfloat16)
            num = torch.empty((P * f, Hl), device=dev, dtype=torch.float32)
            for r0 in range(0, P * f, r_blk):
                r1 = min(r0 + r_blk, P * f)
                prod = read_g[r0:r1] @ src_g
                num[r0:r1] = (prod.float() if use_bf16 else prod).view(r1 - r0, Hl, hd).norm(dim=-1)
                del prod
            del src_g
            cos = num / unorm[None, :]
            fl = cos_floor(p2, 1.0, d, SIGMAS)[None, :]
            a_t = _head_write_lengths(src, s2, h_out, act_top, geo, l)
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
            del src
        if stream is not None:
            s_, ids, push, cos = cpu(in_m)
            stream.add(m, graph.from_unsigned_in("head", "mlp", m, mlp_u, mlp_p, ids, push, H,
                                                 channel="read", mechanism="weight", aux=cos, valid=s_ > 0))
            del s_, ids, push, cos
        else:
            n_in_head[m] = cpu(in_m)
        del read, read_g, s2, in_m

    # Transition Phase 1 -> Phase 2: drop srcs[L-1] (unused in Phase 2); if any Phase 2 targets spilled to CPU,
    # evict srcs (each visited only once in Phase 2) and promote the highest-reuse late layers onto GPU.
    budget.drop(srcs[L - 1])
    srcs[L - 1] = None
    if not budget.is_cpu and any(
        _on_device_bytes(s2_ins[m], budget.dev) == 0
        or any(_on_device_bytes(recvs[m][c][0], budget.dev) == 0 for c in CHANNELS)
        for m in range(1, L)
    ):
        for l in range(L - 1):
            srcs[l] = budget.evict(srcs[l])
        for m in range(L - 1, 0, -1):
            s2_ins[m] = budget.try_promote(s2_ins[m])
            for c in CHANNELS:
                R_raw, r, rnorm, q2, fl_mlp = recvs[m][c]
                recvs[m][c] = (budget.try_promote(R_raw), r, rnorm, q2, fl_mlp)

    # 2. MLP -> attn and attn -> attn: source layer l outer so write_poles(l) and srcs[l] are staged once,
    # and a single inner loop over m > l stages s2_ins[m] and recvs[m][c] at most once per (l, m) pair.
    tile = _tile(dev)
    for l in range(L - 1):
        w_l, act_l = write_poles(l, dev)
        out_l = {c: _empty(P * f, k, dev) for c in CHANNELS}
        p_ids = l * P * f + torch.arange(P * f, device=dev)
        has_act = (act_l.view(P, f) > 0).any(dim=0)
        Hl, hd1 = geo[l].q_heads, geo[l].head_dim
        src = srcs[l].to(dev)  # [Hl, d, hd1]
        budget.drop(srcs[l])
        srcs[l] = None
        src_flat = src.permute(1, 0, 2).reshape(d, Hl * hd1)
        h_rows_l = l * H + torch.arange(Hl, device=dev)
        for m in range(l + 1, L):
            Hm, s2, rm = geo[m].q_heads, metric.to(s2_ins[m], dev), rms_in[m].item()
            h_rows_m = m * H + torch.arange(Hm, device=dev)
            wnorm_raw = _mlp_wnorm(wnorm_cache, "in", l, m, w_l, has_act, s2=s2)
            live_cols = (has_act & (wnorm_raw > 0)).nonzero(as_tuple=True)[0]
            n_live = int(live_cols.numel())
            all_live = (n_live == f)
            wnorm = wnorm_raw.clamp_min(1e-30)
            size = act_l * torch.cat([wnorm_raw] * P)  # [P·f]
            if n_live > 0:
                w_u_live = (w_l / wnorm[None, :]) if all_live else (w_l[:, live_cols] / wnorm[live_cols][None, :])
                w_u_gemm = w_u_live.to(torch.bfloat16) if use_bf16 else w_u_live
                del w_u_live
                live_rows = (torch.arange(P * f, device=dev) if all_live
                             else torch.cat([live_cols + p_idx * f for p_idx in range(P)]))
            else:
                w_u_gemm = live_rows = None
            gain_n = abs(_path_gain(l, "mlp", m, "in", mlp_scale, scalars, attn_scale, bar))
            unorm, p2 = _factor_stats(src, s2)
            a_t = _head_write_lengths(src, s2, h_out, act_top, geo, l)
            gain_h = abs(_path_gain(l, "attn", m, "in", mlp_scale, scalars, attn_scale, bar))
            for c in CHANNELS:
                R_raw, r, rnorm, q2, fl = recvs[m][c]
                R_flat = R_raw.to(dev)
                # 2a. MLP[l] -> attn[m > l]
                if n_live > 0 and gain_n > 0:
                    R_gemm = R_flat.to(torch.bfloat16) if use_bf16 else R_flat
                    fc = max(1, tile // max(1, Hm * r))
                    cos_n = torch.empty((Hm, n_live), device=dev, dtype=torch.float32)
                    for c0 in range(0, n_live, fc):
                        c1 = min(c0 + fc, n_live)
                        cos_n[:, c0:c1] = (_gemm(R_gemm, w_u_gemm[:, c0:c1], bf16=use_bf16)
                                           .view(Hm, r, c1 - c0).norm(dim=1) / rnorm[:, None])
                    del R_gemm
                    cos = cos_n.repeat(1, P)  # [Hm, P·n_live]
                    push = cos * size[live_rows][None, :] * gain_n / rm
                    score = torch.where((cos >= fl) & (push > 0), push, -1.0)
                    top = score.topk(min(k, P * n_live), dim=1).indices
                    top_p_ids = p_ids[top] if all_live else p_ids[live_rows[top]]
                    new = merge(tuple(t[h_rows_m] for t in h_in_pole[c]),
                                (score.gather(1, top), top_p_ids, push.gather(1, top), cos.gather(1, top)), k)
                    for t, v in zip(h_in_pole[c], new):
                        t[h_rows_m] = v
                    top = score.T.contiguous().topk(min(k, Hm), dim=1).indices  # [P·n_live, min(k, Hm)]
                    pick = lambda t, top=top: t.T.gather(1, top)
                    if all_live:
                        out_l[c] = merge(out_l[c], (pick(score), h_rows_m[top], pick(push), pick(cos)), k)
                    else:
                        _into(out_l[c], live_rows, (pick(score), h_rows_m[top], pick(push), pick(cos)), k)
                    del cos_n, cos, push, score
                # 2b. attn[l] -> attn[m > l]
                num = (R_flat @ src_flat).view(Hm, r, Hl, hd1).pow(2).sum((1, 3)).sqrt()  # [Hm, Hl]
                cos = num / (rnorm[:, None] * unorm[None, :])
                fl_h = cos_floor(p2[None, :], q2[:, None], d, SIGMAS)
                push = cos * a_t[None, :] * gain_h / rm
                score = torch.where((cos >= fl_h) & (push > 0), push, -1.0)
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
                del R_flat, num, cos, fl_h, push, score
            del s2, w_u_gemm, live_rows
        if stream is not None:
            for c in CHANNELS:
                s_, ids, push, cos = cpu(out_l[c])
                stream.add_by_dst_layer(graph.from_unsigned_out("mlp", l, mlp_u, mlp_p, "head", ids, push, H,
                                                                channel=c, mechanism="weight", aux=cos, valid=s_ > 0))
                del s_, ids, push, cos
        else:
            for c in CHANNELS:
                n_out_head[c][l] = cpu(out_l[c])
        del w_l, act_l, out_l, src, src_flat
        # Layer m = l + 1 is never visited again in Phase 2 (future iterations have m > l' >= l + 1).
        budget.drop(s2_ins.pop(l + 1))
        budget.drop(recvs.pop(l + 1))
    print(f"{time.strftime('%H:%M:%S')} head weight edges (attn↔MLP, attn→attn) in {time.perf_counter() - t0:.1f}s", flush=True)
    return {
        "n_in_head": n_in_head,
        "n_out_head": n_out_head,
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


def pair(read: torch.Tensor, write: torch.Tensor, act: torch.Tensor, signs: tuple, s2: torch.Tensor | None, gain: float,
         lists_in: tuple, lists_out: tuple | None, src0: int, tgt0: int, k: int,
         stride: int | None = None, pre: tuple[torch.Tensor, torch.Tensor] | None = None,
         *, bf16: bool | None = None, out_sink=None) -> tuple[tuple, tuple | None]:
    """One source layer's poles into one target layer's rows: ``read`` ``[T, d]`` the targets' unit covectors,
    ``write`` ``[d, n]`` the sources' writes, ``act`` ``[len(signs)·n]`` their poles' ``act_top``, ``s2`` the receiving
    metric, ``gain`` the scale between the write and the target's input over its RMS. Merges the edges above the floor
    into the targets' in-lists (ids ``src0 + pole · stride + unit``, ``stride`` ``n`` unless the ids sit on a wider
    grid, as OV neurons' do) and the sources' out-lists (ids ``tgt0 + row``)."""
    g_abs = abs(gain)
    if g_abs == 0:
        return lists_in, lists_out
    g_sgn = -1.0 if gain < 0 else 1.0
    floor = SIGMAS / write.shape[0] ** 0.5
    dev = read.device
    n, T = write.shape[1], len(read)
    p_cnt = len(signs)
    has_act = (act.view(p_cnt, n) > 0).any(dim=0)
    if not has_act.any():
        return lists_in, lists_out
    if pre is None:
        if has_act.all():
            norm = metric.vec_norm(write.T, s2).squeeze(1)
        else:
            norm = torch.zeros(n, device=write.device, dtype=torch.float32)
            norm[has_act] = metric.vec_norm(write[:, has_act].T, s2).squeeze(1)
        w = write / norm.clamp_min(1e-30)
    else:
        w, norm = pre
    stride = n if stride is None else stride
    col_mask = has_act & (norm > 0)
    live_cols = col_mask.nonzero(as_tuple=True)[0]
    n_live = int(live_cols.numel())
    if n_live == 0:
        return lists_in, lists_out
    all_live = (n_live == n)
    size = act * torch.cat([norm] * p_cnt)
    use_bf16 = _use_bf16_gemm(dev) if bf16 is None else bf16
    read_gemm = read.to(torch.bfloat16) if (use_bf16 and read.dtype != torch.bfloat16) else read
    cb = max(1, min(n_live, _tile(dev) // max(1, 4 * T)))
    outs = None if lists_out is None else tuple(lists_out)
    for c0 in range(0, n_live, cb):
        c1 = min(c0 + cb, n_live)
        if all_live:
            cols = torch.arange(c0, c1, device=dev)
            w_blk = w[:, c0:c1]
        else:
            cols = live_cols[c0:c1]
            w_blk = w[:, cols]
        c = _gemm(read_gemm, w_blk, bf16=use_bf16)  # [T, c1 - c0]
        ac = c.abs()
        ok = ac >= floor
        nnz = int(ok.sum().item())
        if nnz > 0:
            if nnz <= int(_SPARSE_EDGE_FRAC * c.numel()):
                lists_in = _update_block_sparse(
                    c, ok, cols, size, g_sgn, g_abs, 0, 0, n, k, lists_in, outs,
                    signs=signs, src0=src0, tgt0=tgt0, stride=stride, out_sink=out_sink,
                )
            else:
                lists_in = _update_block_dense(
                    c, ac, ok, cols, size, floor, g_sgn, g_abs, 0, 0, n, k, lists_in, outs,
                    signs=signs, src0=src0, tgt0=tgt0, stride=stride, out_sink=out_sink,
                )
        del c, ac, ok, w_blk
    return lists_in, outs


def _ov_sign_grid(A: list[int], L: int, n: int, w: dict[int, int], chs: tuple[str, ...]) -> tuple[dict, dict]:
    sign_grid = {c: torch.ones((L, 2, n), dtype=torch.int8) for c in chs}
    if "v" in sign_grid:
        sign_grid["v"][:, 1] = -1
    signs_by_m = {}
    for m in A:
        val_sign, gate_sign = ov_signs(m)
        wm = w[m]
        signs_by_m[m] = {"v": (val_sign[:wm], val_sign[wm:]), "g": (gate_sign[:wm], gate_sign[wm:])}
        sign_grid["v"][m, 0, :wm] = val_sign[:wm].to(torch.int8)
        sign_grid["v"][m, 1, :wm] = val_sign[wm:].to(torch.int8)
        if "g" in sign_grid:
            sign_grid["g"][m, 0, :wm] = gate_sign[:wm].to(torch.int8)
            sign_grid["g"][m, 1, :wm] = gate_sign[wm:].to(torch.int8)
    return sign_grid, signs_by_m


def compute_ov_edges(k: int, dev, stats: tuple, *, stream: _EdgeStream | None = None,
                     wnorm_cache: _WnormCache | None = None) -> dict:
    """Edges into and out of OV neurons (MLP → OV, OV → MLP, OV → OV): per gated layer the OV neurons' lists, per
    layer the MLP poles' new ones."""
    dev_util.enable_tf32(dev)
    rms_mid, rms_in, mlp_scale, scalars, attn_scale = stats
    bar = _bar_stats(dev)
    L, A = len(rms_mid), ov_neurons.layers(MODEL)
    A_set = set(A)
    par = int(geometry.parallel(MODEL))
    n = ov_neurons.width(MODEL)  # the grid's: ids layer · 2n + row as targets' (+ poles, then −), layer · n + unit
    w = {l: ov_neurons.width(MODEL, l) for l in A}  # each layer's own
    d, f = registry.text_config(MODEL).hidden_size, experts.width(MODEL)
    budget = _Budget(dev)
    to = lambda x, where: tuple(t.to(where) for t in x)  # noqa: E731
    cpu = lambda x: tuple(t.cpu() for t in x)  # noqa: E731
    na = 2 * n
    chs = ("v", "g") if any(not ov_neurons.fitted(MODEL, l) for l in A) else ("v",)
    a_out_store = budget.place(sum(2 * w[l] * k * 16 for l in A))
    a_in_store = budget.place(len(chs) * sum(w[m] * k * 16 for m in A))
    a_in_ov_store = budget.place(len(chs) * sum(w[m] * k * 16 for m in A))
    a_in = {c: {m: _empty(w[m], k, a_in_store) for m in A} for c in chs}            # units', from MLP poles
    a_in_ov = {c: {m: _empty(w[m], k, a_in_ov_store) for m in A} for c in chs}      # units', from OV neurons
    a_out = {l: _empty(2 * w[l], k, a_out_store) for l in A}                        # into MLP poles
    # Write-once per outer layer m: stream off Host RAM when a sink is given, else keep on CPU.
    a_out_ov = {c: {l: _empty(2 * w[l], k, "cpu") for l in A} for c in chs}         # into OV neurons
    mlp_u, mlp_p = _pole_arrays(f, SIGNS) if stream is not None else (None, None)
    sign_grid = _ov_sign_grid(A, L, n, w, chs)[0] if stream is not None else None
    n_in_ov = None if stream is not None else [_empty(P * f, k, "cpu") for _ in range(L)]
    n_out_ov = None if stream is not None else {c: [_empty(P * f, k, "cpu") for _ in range(L)] for c in chs}
    # Budget source-side (u0, u1) in forward order (l = 0..L-2), and target-side (u2, L_inv) in reverse order
    # (t = L-1..1) storing ONLY L_inv (3x smaller than the full (S, L, L_inv) metric pack) so high-reuse late
    # target layers pin on GPU first.
    src_est = sum((d * w[l] + 2 * w[l]) * 4 for l in A if l < L - 1 or par == 0)
    tgt_est = sum((len(chs) * w[l] * d + d * d) * 4 for l in A if l > 0)
    all_fit = budget.is_cpu or (src_est + tgt_est <= budget.remaining)
    units = {}
    for l in A:
        u0, u1, u2, u3 = ov_units(l, dev)
        if l < L - 1 or par == 0:
            u0_dev = budget.place(_nbytes(u0) + _nbytes(u1))
            u0_s, u1_s = u0.to(u0_dev), u1.to(u0_dev)
        else:
            u0_s = u1_s = None
        if l > 0:
            _, li = metric._unpack(u3)
            if all_fit:
                u2_s = {c: budget.store(r) for c, r in u2.items()}
                li_s = budget.store(li)
            else:
                u2_s = {c: r.cpu() for c, r in u2.items()}
                li_s = li.cpu()
            del li
        else:
            u2_s = li_s = None
        units[l] = (u0_s, u1_s, u2_s, li_s)
        del u0, u1, u2, u3
    if not all_fit:
        for t in reversed(A):
            if t > 0:
                u0_s, u1_s, u2_s, li_s = units[t]
                li_s = budget.try_promote(li_s)
                u2_s = {c: budget.try_promote(r) for c, r in u2_s.items()}
                units[t] = (u0_s, u1_s, u2_s, li_s)
    use_bf16 = _use_bf16_gemm(dev)
    t0 = time.perf_counter()
    for m in range(L):
        w_m, act_m, read_m, s2_mid = poles(m, dev)
        read_m_gemm = read_m.to(torch.bfloat16) if use_bf16 else read_m
        del read_m
        # OV neurons of layer l <= m - par into layer m's MLP poles (a serial mixer writes before the MLP reads)
        lists = _empty(P * f, k, dev)
        for l in (l for l in A if l <= m - par):
            gain = _path_gain(l, "attn", m, "mid", mlp_scale, scalars, attn_scale, bar) / rms_mid[m].item()
            w_ov, act_ov = units[l][0].to(dev), units[l][1].to(dev)
            lists, a_out[l] = pair(read_m_gemm, w_ov, act_ov, (1, -1), s2_mid, gain, lists, a_out[l],
                                   l * na, m * P * f, k, n, bf16=use_bf16)
            del w_ov, act_ov
        if stream is not None:
            s_, ids, push, cos = cpu(lists)
            stream.add(m, graph.from_pole_in("ov", "mlp", m, mlp_u, mlp_p, ids, push, n, 2,
                                             channel="read", mechanism="weight", aux=cos, valid=s_ > 0))
            del s_, ids, push, cos
        else:
            n_in_ov[m] = cpu(lists)
        del lists, read_m_gemm, s2_mid
        # layer m's MLP poles (and OV neurons when m in A) into later OV neurons' channels, sharing each target's L_inv & reads
        targets = [t for t in A if t > m]
        if targets:
            outs = {c: _empty(P * f, k, dev) for c in chs}
            has_act_m = (act_m.view(P, f) > 0).any(dim=0)
            has_m = m in A_set
            if has_m:
                w_ov_m, act_ov_m = units[m][0].to(dev), units[m][1].to(dev)
                out_ov_m = {c: _empty(2 * w[m], k, dev) for c in chs}
            for t in targets:
                need_linv = has_m or wnorm_cache is None or wnorm_cache.get("in", m, t) is None
                L_inv = units[t][3].to(dev) if need_linv else None
                norm = _mlp_wnorm(wnorm_cache, "in", m, t, w_m, has_act_m, L_inv=L_inv)
                pre = (w_m / norm.clamp_min(1e-30), norm)
                gain = _path_gain(m, "mlp", t, "in", mlp_scale, scalars, attn_scale, bar) / rms_in[t].item()
                if has_m:
                    norm_ov = _vec_norm_linv(w_ov_m.T, L_inv)
                    pre_ov = (w_ov_m / norm_ov.clamp_min(1e-30), norm_ov)
                    gain_ov = _path_gain(m, "attn", t, "in", mlp_scale, scalars, attn_scale, bar) / rms_in[t].item()
                for c in chs:
                    if c in units[t][2]:
                        read_tc = units[t][2][c].to(dev)
                        read_tc_gemm = read_tc.to(torch.bfloat16) if use_bf16 else read_tc
                        del read_tc
                        in_t = to(a_in[c][t], dev)
                        in_t, outs[c] = pair(read_tc_gemm, w_m, act_m, SIGNS, None, gain, in_t, outs[c],
                                             m * P * f, t * n, k, pre=pre, bf16=use_bf16)
                        a_in[c][t] = to(in_t, a_in_store)
                        if has_m:
                            in_ov_t = to(a_in_ov[c][t], dev)
                            in_ov_t, out_ov_m[c] = pair(read_tc_gemm, w_ov_m, act_ov_m, (1, -1), None, gain_ov,
                                                        in_ov_t, out_ov_m[c], m * na, t * n, k, n, pre=pre_ov,
                                                        bf16=use_bf16)
                            a_in_ov[c][t] = to(in_ov_t, a_in_ov_store)
                        del read_tc_gemm
                del L_inv, pre
                if has_m:
                    del pre_ov
            if stream is not None:
                for c in chs:
                    stream.add_by_dst_layer(graph.from_unit_out("mlp", m, mlp_u, mlp_p, "ov", cpu(outs[c]),
                                                                n, c, sign_grid[c]))
            else:
                for c in chs:
                    n_out_ov[c][m] = cpu(outs[c])
            del outs
            if has_m:
                for c in chs:
                    a_out_ov[c][m] = cpu(out_ov_m[c])
                del w_ov_m, act_ov_m, out_ov_m
        del w_m, act_m
        # Target-side reads and L_inv for layer m + 1 are never visited again (future iterations have t > m' >= m + 1).
        if (m + 1) in units:
            u0_s, u1_s, u2_s, li_s = units[m + 1]
            budget.drop(u2_s)
            budget.drop(li_s)
            units[m + 1] = (u0_s, u1_s, None, None)
        print(f"{time.strftime('%H:%M:%S')} OV neuron edges L{m}, {time.perf_counter() - t0:.0f}s", flush=True)
    del units
    return {"n": n, "w": w, "f": f, "chs": chs, "a_in": {c: {m: cpu(v) for m, v in x.items()} for c, x in a_in.items()},
            "a_in_ov": {c: {m: cpu(v) for m, v in x.items()} for c, x in a_in_ov.items()},
            "a_out": {l: cpu(v) for l, v in a_out.items()},
            "a_out_ov": a_out_ov, "n_in_ov": n_in_ov, "n_out_ov": n_out_ov}


def _pole_arrays(n: int, signs: tuple[int, ...] = SIGNS) -> tuple[np.ndarray, np.ndarray]:
    """``(units, poles)`` arrays matching table row order (``+`` poles first, then ``−`` if present)."""
    return (np.tile(np.arange(n, dtype=np.int32), len(signs)),
            np.concatenate([np.full(n, s, dtype=np.int8) for s in signs]))


def _unit_in_graph(
    src_site: str,
    dst_site: str,
    dst_layer: int,
    lists: tuple,
    f_src: int,
    p_src: int,
    channel: str,
    sign_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> pa.Table:
    """Encode unit-level incoming lists ``(score, ids, push, cos)`` ``[n_units, k]`` into canonical edges.
    When ``sign_pair = (sp, sm)`` has ``sp[u] != sm[u]``, emits ``+1`` (times ``sp``) and ``-1`` (times ``sm``);
    when ``sp[u] == sm[u]`` (shared gate ``g`` or one-sided DeltaNet value ``v``), emits BOTH ``dst_pole = +1`` and
    ``dst_pole = -1`` (times ``sp``), matching ``graph.from_unit_out`` so ``pole == 0`` stays strictly reserved for
    unsigned blocks (``head``/``expert``) and bidirectional edges deduplicate identically."""
    score, ids, push, cos = lists
    n_u = len(score)
    if n_u == 0 or f_src <= 0:
        return graph.empty_table()
    if sign_pair is None:
        sp = torch.ones(n_u, dtype=torch.int8)
        sm = -torch.ones(n_u, dtype=torch.int8)
    else:
        sp, sm = sign_pair[0].to(torch.int8), sign_pair[1].to(torch.int8)
    opp = sp != sm
    parts = []
    if opp.any():
        idx = opp.nonzero().squeeze(1)
        u_np = idx.numpy().astype(np.int32)
        sp_f, sm_f = sp[idx].float()[:, None], sm[idx].float()[:, None]
        for pole_v, s_f in ((1, sp_f), (-1, sm_f)):
            p_np = np.full(len(u_np), pole_v, dtype=np.int8)
            parts.append(graph.from_pole_in(
                src_site, dst_site, dst_layer, u_np, p_np,
                ids[idx], push[idx] * s_f, f_src, p_src,
                channel=channel, mechanism="weight", aux=cos[idx] * s_f, valid=score[idx] > 0,
            ))
    if (~opp).any():
        idx = (~opp).nonzero().squeeze(1)
        u_np = idx.numpy().astype(np.int32)
        s_f = sp[idx].float()[:, None]
        for pole_v in (1, -1):
            p_np = np.full(len(u_np), pole_v, dtype=np.int8)
            parts.append(graph.from_pole_in(
                src_site, dst_site, dst_layer, u_np, p_np,
                ids[idx], push[idx] * s_f, f_src, p_src,
                channel=channel, mechanism="weight", aux=cos[idx] * s_f, valid=score[idx] > 0,
            ))
    nonempty = [t for t in parts if t.num_rows > 0]
    return pa.concat_tables(nonempty) if nonempty else graph.empty_table()


def ov_tables(e: dict, *, stream: _EdgeStream | None = None) -> None:
    """Write ``graph/weights_ov_L<m>.parquet`` (all ``mlp→ov``, ``ov→mlp``, ``ov→ov`` weight edges partitioned by
    destination layer, bidirectionally deduplicated)."""
    n, f, chs = e["n"], e["f"], e["chs"]
    L = len(geometry.layout(MODEL))
    A = ov_neurons.layers(MODEL)
    par = int(geometry.parallel(MODEL))
    sign_grid, signs_by_m = _ov_sign_grid(A, L, n, e["w"], chs)

    mlp_u, mlp_p = _pole_arrays(f, SIGNS)
    ov_up = {l: _pole_arrays(e["w"][l], (1, -1)) for l in A}
    for m in range(L):
        parts = []
        if stream is not None:
            parts.append(stream.take(m))
        else:
            # ov -> mlp targeting layer m
            s_, ids, push, cos = e["n_in_ov"][m]
            e["n_in_ov"][m] = None
            parts.append(graph.from_pole_in("ov", "mlp", m, mlp_u, mlp_p, ids, push, n, 2,
                                            channel="read", mechanism="weight", aux=cos, valid=s_ > 0))
        for l in A:
            if l <= m - par:
                s_, ids, push, cos = e["a_out"][l]
                parts.append(graph.from_pole_out("ov", l, *ov_up[l], "mlp", ids, push, f, P,
                                                 channel="read", mechanism="weight", aux=cos,
                                                 valid=s_ > 0, filter_dst_layer=m))
        # mlp -> ov and ov -> ov targeting layer m (when m in A)
        if m in A:
            for c in chs:
                sp_m = signs_by_m[m][c]
                parts.append(_unit_in_graph("mlp", "ov", m, e["a_in"][c][m], f, P, c, sp_m))
                parts.append(_unit_in_graph("ov", "ov", m, e["a_in_ov"][c][m], n, 2, c, sp_m))
                if stream is None:
                    for l in range(m):
                        parts.append(graph.from_unit_out("mlp", l, mlp_u, mlp_p, "ov", e["n_out_ov"][c][l],
                                                         n, c, sign_grid[c], filter_dst_layer=m))
                for l in A:
                    if l < m:
                        parts.append(graph.from_unit_out("ov", l, *ov_up[l], "ov", e["a_out_ov"][c][l],
                                                         n, c, sign_grid[c], filter_dst_layer=m))
        nonempty = [t for t in parts if t.num_rows > 0]
        graph.write_graph(pa.concat_tables(nonempty) if nonempty else graph.empty_table(),
                          graph.graph_path("weights_ov", m), dedup=True)

    e.pop("n_in_ov", None)
    e.pop("n_out_ov", None)
    gated_m = {m for m in A if not ov_neurons.fitted(MODEL, m)}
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


def compute_read_edges(kind: str, k: int, dev, stats: tuple, *, stream: _EdgeStream | None = None,
                       wnorm_cache: _WnormCache | None = None) -> dict:
    """Edges into rank-one readers (``read_units``: QK neurons' sides, or K and Q neurons), from MLP poles and OV neurons:
    per target layer the readers' lists, per layer the MLP poles' new ones, per gated layer the OV neurons'."""
    dev_util.enable_tf32(dev)
    rms_mid, rms_in, mlp_scale, scalars, attn_scale = stats
    bar = _bar_stats(dev)
    qk = kind == "qk"
    L, Q, A = len(rms_mid), (qk_neurons if qk else kq_neurons).layers(MODEL), ov_neurons.layers(MODEL)
    A_set = set(A)
    width = lambda s, t=None: qk_neurons.width(MODEL, t) if qk else kq_neurons.width(MODEL, s, t)  # noqa: E731
    grid, na = {s: width(s) for s in "kq"}, ov_neurons.width(MODEL)  # the grids': a target's id layer · grid + unit
    w = {s: {t: width(s, t) for t in Q} for s in "kq"}
    d, f = registry.text_config(MODEL).hidden_size, experts.width(MODEL)
    budget = _Budget(dev)
    to = lambda x, where: tuple(t.to(where) for t in x)
    cpu = lambda x: tuple(t.cpu() for t in x)
    q_in_store = budget.place(sum(w[s][t] * k * 16 for s in "kq" for t in Q))
    q_in_ov_store = budget.place(sum(w[s][t] * k * 16 for s in "kq" for t in Q))
    q_in = {s: {t: _empty(w[s][t], k, q_in_store) for t in Q} for s in "kq"}        # readers', from MLP poles
    q_in_ov = {s: {t: _empty(w[s][t], k, q_in_ov_store) for t in Q} for s in "kq"}  # readers', from OV neurons
    # Write-once per outer layer m: stream off Host RAM when a sink is given, else keep on CPU.
    mlp_u, mlp_p = _pole_arrays(f, SIGNS) if stream is not None else (None, None)
    n_out = None if stream is not None else {s: [_empty(P * f, k, "cpu") for _ in range(L)] for s in "kq"}
    a_out = {s: {l: _empty(2 * ov_neurons.width(MODEL, l), k, "cpu") for l in A} for s in "kq"}
    # Load target readers in reverse layer order (late layers are visited most often; t = 0 is never a target t > m),
    # storing ONLY L_inv (3x smaller than the full (S, L, L_inv) metric pack).
    units = {}
    for t in sorted((t for t in Q if t > 0), reverse=True):
        rows_t, s2_t = read_units(kind, t, dev)
        _, li_t = metric._unpack(s2_t)
        units[t] = ({s: budget.store(rows_t[s]) for s in "kq"}, budget.store(li_t))
        del rows_t, s2_t, li_t
    use_bf16 = _use_bf16_gemm(dev)
    t0 = time.perf_counter()
    for m in range(L):
        targets = [t for t in Q if t > m]
        if targets:
            w_m, act_m = write_poles(m, dev)
            has_act_m = (act_m.view(P, f) > 0).any(dim=0)
            outs = {s: _empty(P * f, k, dev) for s in "kq"}
            has_ov = m in A_set
            if has_ov:
                ov_w, ov_act, _, _ = ov_units(m, dev)
                ov_outs = {s: _empty(2 * ov_neurons.width(MODEL, m), k, dev) for s in "kq"}
            for t in targets:  # layer m's MLP poles and OV neurons into later readers (stage L_inv and rows once per (m, t))
                need_linv = has_ov or wnorm_cache is None or wnorm_cache.get("in", m, t) is None
                L_inv = units[t][1].to(dev) if need_linv else None
                norm = _mlp_wnorm(wnorm_cache, "in", m, t, w_m, has_act_m, L_inv=L_inv)
                pre = (w_m / norm.clamp_min(1e-30), norm)
                gain = _path_gain(m, "mlp", t, "in", mlp_scale, scalars, attn_scale, bar) / rms_in[t].item()
                if has_ov:
                    ov_norm = _vec_norm_linv(ov_w.T, L_inv)
                    ov_pre = (ov_w / ov_norm.clamp_min(1e-30), ov_norm)
                    gain_ov = _path_gain(m, "attn", t, "in", mlp_scale, scalars, attn_scale, bar) / rms_in[t].item()
                for s in "kq":
                    row_ts = units[t][0][s].to(dev)
                    row_ts_gemm = row_ts.to(torch.bfloat16) if use_bf16 else row_ts
                    del row_ts
                    in_t = to(q_in[s][t], dev)
                    in_t, outs[s] = pair(row_ts_gemm, w_m, act_m, SIGNS, None, gain, in_t, outs[s],
                                         m * P * f, t * grid[s], k, pre=pre, bf16=use_bf16)
                    q_in[s][t] = to(in_t, q_in_store)
                    if has_ov:
                        in_ov_t = to(q_in_ov[s][t], dev)
                        in_ov_t, ov_outs[s] = pair(row_ts_gemm, ov_w, ov_act, (1, -1), None, gain_ov, in_ov_t, ov_outs[s],
                                                   m * 2 * na, t * grid[s], k, na, pre=ov_pre, bf16=use_bf16)
                        q_in_ov[s][t] = to(in_ov_t, q_in_ov_store)
                    del row_ts_gemm
                del L_inv, pre
                if has_ov:
                    del ov_pre
            if stream is not None:
                for s in "kq":
                    dst_site = "qk" if qk else s
                    stream.add_by_dst_layer(graph.from_unit_out("mlp", m, mlp_u, mlp_p, dst_site, cpu(outs[s]),
                                                                grid[s], s))
            else:
                for s in "kq":
                    n_out[s][m] = cpu(outs[s])
            del w_m, act_m, outs
            if has_ov:
                for s in "kq":
                    a_out[s][m] = cpu(ov_outs[s])
                del ov_w, ov_act, ov_outs
        if (m + 1) in units:
            budget.drop(units.pop(m + 1))
        print(f"{time.strftime('%H:%M:%S')} {'QK' if qk else 'K and Q'} neuron edges L{m}, {time.perf_counter() - t0:.0f}s", flush=True)
    del units
    return {"kind": kind, "grid": grid, "na": na, "w": w, "f": f,
            "q_in": {s: {t: cpu(v) for t, v in x.items()} for s, x in q_in.items()},
            "q_in_ov": {s: {t: cpu(v) for t, v in x.items()} for s, x in q_in_ov.items()},
            "n_out": n_out, "a_out": a_out}


def _bilinear_m_graph(layer: int, st_off, extra_inv) -> pa.Table:
    """Canonical ``bilinear_M`` edges (``src_site="k", dst_site="q", channel="pair"``) for layer ``layer``,
    emitting both K's top-``TOP`` Q partners (``rank_out``) and Q's top-``TOP`` K partners (``rank_in``) so
    ``dedup_bidirectional`` merges mutual pairs into one row."""
    geo = geometry.layout(MODEL)[layer]
    hd = geo.kd
    inv = geometry.layer_inv_freq(extra_inv, MODEL, layer) if extra_inv is not None else None
    Rbar = None
    if inv is not None and st_off is not None:
        off = st_off[layer, :geo.q_heads].float()
        Rbar = head_ops.rope_mean(off, inv, hd, attn_scale=geometry.layer_rope_attn_scale(MODEL, layer))
    elif kq_neurons.rotary_mask(MODEL, layer).any():
        print(f"WARNING: edges bilinear_M L{layer} has RoPE but acts.pt lacks offset/inv_freq; falling back to Rbar=I",
              flush=True)
    M, _ = kq_neurons.pairs(MODEL, layer, Rbar=Rbar)
    b_lay = kq_neurons.basis(MODEL, layer)
    live_k, live_q = b_lay["k"]["live"].cpu(), b_lay["q"]["live"].cpu()
    qh = geo.kv_heads if geo.deltanet else geo.q_heads
    rep = qh // geo.kv_heads
    big = torch.zeros(qh * hd, geo.kv_heads * hd)
    for h in range(qh):
        g = h // rep
        big[h * hd:(h + 1) * hd, g * hd:(g + 1) * hd] = M[h].float()
    big = big.masked_fill(~live_q[:, None] | ~live_k[None, :], 0.0)
    parts = []
    # Q incoming top-TOP K partners (rank_in)
    kq_top = min(TOP, big.shape[1])
    vq, jk = big.abs().topk(kq_top, dim=1)
    sq = torch.sign(big.gather(1, jk))
    ok_q = vq > 0
    if ok_q.any():
        qi, rk = ok_q.nonzero(as_tuple=True)
        qi_np = qi.numpy().astype(np.int32)
        rk_np = rk.numpy().astype(np.int8)
        kj_np = jk[qi, rk].numpy().astype(np.int32)
        sgn_np = sq[qi, rk].numpy().astype(np.int8)
        val_np = vq[qi, rk].numpy().astype(np.float32)
        lay_np = np.full(len(qi_np), layer, dtype=np.int16)
        for q_pole in (1, -1):
            parts.append(graph.make_table(
                src_site="k", src_layer=lay_np, src_unit=kj_np, src_pole=(q_pole * sgn_np).astype(np.int8),
                dst_site="q", dst_layer=lay_np, dst_unit=qi_np, dst_pole=np.full(len(qi_np), q_pole, dtype=np.int8),
                channel="pair", mechanism="bilinear_M", value=val_np, rank_in=rk_np, rank_out=None,
            ))
    # K outgoing top-TOP Q partners (rank_out)
    bigT = big.T
    kk_top = min(TOP, bigT.shape[1])
    vk, iq = bigT.abs().topk(kk_top, dim=1)
    sk = torch.sign(bigT.gather(1, iq))
    ok_k = vk > 0
    if ok_k.any():
        kj, rk = ok_k.nonzero(as_tuple=True)
        kj_np = kj.numpy().astype(np.int32)
        rk_np = rk.numpy().astype(np.int8)
        qi_np = iq[kj, rk].numpy().astype(np.int32)
        sgn_np = sk[kj, rk].numpy().astype(np.int8)
        val_np = vk[kj, rk].numpy().astype(np.float32)
        lay_np = np.full(len(kj_np), layer, dtype=np.int16)
        for k_pole in (1, -1):
            parts.append(graph.make_table(
                src_site="k", src_layer=lay_np, src_unit=kj_np, src_pole=np.full(len(kj_np), k_pole, dtype=np.int8),
                dst_site="q", dst_layer=lay_np, dst_unit=qi_np, dst_pole=(k_pole * sgn_np).astype(np.int8),
                channel="pair", mechanism="bilinear_M", value=val_np, rank_in=None, rank_out=rk_np,
            ))
    nonempty = [t for t in parts if t.num_rows > 0]
    return pa.concat_tables(nonempty) if nonempty else graph.empty_table()


def read_tables(e: dict, *, stream: _EdgeStream | None = None) -> None:
    """Write ``graph/weights_qk_L<t>.parquet`` or ``graph/weights_kq_L<t>.parquet`` (including ``bilinear_M`` K↔Q
    pairings for ``kq``), bidirectionally deduplicated per destination layer."""
    kind, grid, na, f = e["kind"], e["grid"], e["na"], e["f"]
    qk = kind == "qk"
    A = ov_neurons.layers(MODEL)
    mlp_u, mlp_p = _pole_arrays(f, SIGNS)
    ov_up = {l: _pole_arrays(ov_neurons.width(MODEL, l), (1, -1)) for l in A}
    st_off = extra_inv = None
    if not qk and acts_path().exists():
        saved = torch.load(acts_path(), weights_only=False, map_location="cpu", mmap=True)
        st_off = saved["state"]["total"].get("offset")
        extra_inv = saved["state"]["extra"].get("inv_freq")

    for t in (qk_neurons if qk else kq_neurons).layers(MODEL):
        parts = []
        if stream is not None:
            parts.append(stream.take(t))
        for s in "kq":
            dst_site = "qk" if qk else s
            parts.append(_unit_in_graph("mlp", dst_site, t, e["q_in"][s][t], f, P, s))
            if na:
                parts.append(_unit_in_graph("ov", dst_site, t, e["q_in_ov"][s][t], na, 2, s))
            if stream is None:
                for m in range(t):
                    parts.append(graph.from_unit_out("mlp", m, mlp_u, mlp_p, dst_site, e["n_out"][s][m],
                                                     grid[s], s, filter_dst_layer=t))
            for m in A:
                if m < t:
                    parts.append(graph.from_unit_out("ov", m, *ov_up[m], dst_site, e["a_out"][s][m],
                                                     grid[s], s, filter_dst_layer=t))
        if not qk:
            parts.append(_bilinear_m_graph(t, st_off, extra_inv))
        nonempty = [x for x in parts if x.num_rows > 0]
        graph.write_graph(pa.concat_tables(nonempty) if nonempty else graph.empty_table(),
                          graph.graph_path(f"weights_{kind}", t), dedup=True)

    e.pop("n_out", None)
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
    Gd = G.to(on).to(torch.float64)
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
    lay = geometry.layout(MODEL)[layer]
    r = projections._weights(MODEL, lay, {"r": ("mlp.gate", "weight")}, dev)["r"].float()
    g = projections.norm_scale(MODEL, lay, anatomy.layer_parts(MODEL, layer).n2, dev)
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


def _tile_2d(rows: int, n_groups: int, group_size: int, scratch_elems: int) -> tuple[int, int]:
    """Balanced 2D tile ``(r_blk, g_blk)`` for a ``[rows, d] @ [d, n_groups * group_size]`` (or transposed)
    GEMM keeping ``r_blk * g_blk * group_size <= scratch_elems`` to minimize HBM operand traffic."""
    side = max(1, int(scratch_elems ** 0.5))
    g_blk = max(1, min(n_groups, side // max(1, group_size)))
    r_blk = max(1, min(rows, scratch_elems // max(1, g_blk * group_size)))
    if r_blk == rows:
        g_blk = max(1, min(n_groups, scratch_elems // max(1, rows * group_size)))
    elif g_blk == n_groups:
        r_blk = max(1, min(rows, scratch_elems // max(1, n_groups * group_size)))
    return r_blk, g_blk


def _build_expert_src(
    w_slice: torch.Tensor,
    L_in_cached: torch.Tensor,
    alive_l: torch.Tensor,
    d: int,
    E: int,
    I_l: int,
) -> torch.Tensor:
    """Form ``src`` ``[E, d, I_l]`` in fp32 from cached (bf16/CPU) ``L_in`` in ``<= 32 MiB`` expert chunks."""
    dev = w_slice.device
    w_e = w_slice.view(d, E, I_l).permute(1, 0, 2)
    src = torch.empty((E, d, I_l), device=dev, dtype=torch.float32)
    e_chunk = max(1, (32 << 20) // max(1, 4 * I_l * I_l))
    for e0 in range(0, E, e_chunk):
        e1 = min(e0 + e_chunk, E)
        L_blk = L_in_cached[e0:e1].to(dev, dtype=torch.float32, non_blocking=True)
        src[e0:e1] = torch.bmm(w_e[e0:e1], L_blk) * alive_l[e0:e1, None, None]
        del L_blk
    return src


def _both(score: torch.Tensor, push: torch.Tensor, cos: torch.Tensor, row_ids: torch.Tensor, col_ids: torch.Tensor,
          rows_in: tuple, rows: torch.Tensor, cols_out: tuple, cols: torch.Tensor, k: int) -> None:
    """One block of edges ``[targets, sources]``: the targets' in-lists (ids ``col_ids``) and the sources' out-lists (ids
    ``row_ids``), merged in place at ``rows`` and ``cols``."""
    top = score.topk(min(k, score.shape[1]), dim=1).indices
    _into(rows_in, rows, (score.gather(1, top), col_ids[top], push.gather(1, top), cos.gather(1, top)), k)
    sT = score.T.contiguous()
    top = sT.topk(min(k, sT.shape[1]), dim=1).indices
    _into(cols_out, cols, (sT.gather(1, top), row_ids[top], push.T.gather(1, top), cos.T.gather(1, top)), k)


def compute_expert_edges(k: int, dev, stats: tuple, *, stream: _EdgeStream | None = None,
                         wnorm_cache: _WnormCache | None = None) -> dict:
    """Edges into and out of a sparse model's experts, read as heads are (``expert_ops``): into an expert's output
    channel (``o``, its mean map's receiving factor) and its router (``r``) from earlier poles, heads and experts; out of
    it (its write factor) into later poles, heads (``v``, ``q``, ``k``) and experts; with the reverse lists on the poles'
    and heads' rows."""
    dev_util.enable_tf32(dev)
    rms_mid, rms_in, mlp_scale, scalars, attn_scale = stats
    bar = _bar_stats(dev)
    tile = _tile(dev)
    geo = geometry.layout(MODEL)
    L, H = len(geo), geometry.max_heads(MODEL)
    par = int(geometry.parallel(MODEL))
    X = [l for l in range(L) if anatomy.layer_parts(MODEL, l).sparse]
    X_set = set(X)
    acts = pq.read_table(expert_table("acts"), columns=["layer", "act_top", "mean_cg", "mean_cu"])
    at = acts.column("layer").to_numpy()
    E = int((at == X[0]).sum())
    sub = lambda l, name: column(acts.take((at == l).nonzero()[0]), name)
    d, f = registry.text_config(MODEL).hidden_size, experts.width(MODEL)
    st = extra = h_out = e_out = e_val = None
    if acts_path().exists():
        saved = torch.load(acts_path(), weights_only=False, map_location="cpu", mmap=True)
        st, extra, top = saved["state"]["total"], saved["state"]["extra"], saved["state"]["top"]
        h_out, e_out, e_val = top["h_out"], top["e_out"], top["e_val"]
    h_top = gridded(pq.read_table(head_table("acts"), columns=["act_top"]).column(0).to_numpy().copy()).float()
    budget = _Budget(dev)
    to = lambda x, where: tuple(t.to(where) for t in x)
    cpu = lambda x: tuple(t.cpu() for t in x)
    XO = ("o", "r")
    small_bytes = (len(X) * (1 + len(CHANNELS) + 4 * len(XO)) * E + L * H * (len(CHANNELS) + len(XO))) * k * 16
    small_store = budget.place(small_bytes)
    x_in = {c: {m: _empty(E, k, small_store) for m in X} for c in XO}            # experts', from poles
    x_in_head = {c: {m: _empty(E, k, small_store) for m in X} for c in XO}       # from heads
    x_in_expert = {c: {m: _empty(E, k, small_store) for m in X} for c in XO}     # from experts
    x_out = {l: _empty(E, k, small_store) for l in X}                            # into poles
    x_out_head = {c: {l: _empty(E, k, small_store) for l in X} for c in CHANNELS}
    x_out_expert = {c: {l: _empty(E, k, small_store) for l in X} for c in XO}
    mlp_u, mlp_p = _pole_arrays(f, SIGNS) if stream is not None else (None, None)
    n_in_expert = None if stream is not None else [_empty(P * f, k, "cpu") for _ in range(L)]
    n_in_top0 = ([(torch.full((P * f,), -1.0), torch.full((P * f,), float("nan"))) for _ in range(L)]
                 if stream is not None else None)
    # Spool surviving outgoing mlp -> expert edges per source layer l to disk so n_out_expert stays at 1 layer
    # (269 MB) instead of L layers (21 GB) and eliminates 840 GB CPU<->GPU ping-pong.
    spool_td = None if stream is not None else tempfile.TemporaryDirectory(prefix=".edges_exp_spool_")
    spool = _OutSpool(stream.tmp_dir if stream is not None else Path(spool_td.name))
    h_in_expert = {c: _empty(L * H, k, small_store) for c in CHANNELS}
    h_out_expert = {c: _empty(L * H, k, small_store) for c in XO}
    n_writes, n_acts, ops_src = {}, {}, {}
    L_in_cache, alive, out_top = {}, {}, {}
    eff = {}  # each layer's experts' effective ranks in their own write metric
    max_x = max(X)
    I = 0
    use_bf16 = _use_bf16_gemm(dev)
    t0 = time.perf_counter()
    try:
        for m in range(L):
            # Compute layer m's head operators lazily: retain only src (budgeted) for l <= m - par, and consume v/q/k once at m.
            op_m = head_ops.operators(MODEL, geo[m], st, extra, dev)
            src_m = op_m.pop("src")
            if m <= max_x - par:
                ops_src[m] = budget.store(src_m)
            del src_m
            sources = [l for l in X if l < m]
            has_src = bool(sources)
            in_X = m in X_set
            if has_src:
                w_m, act_m, read_m, s2_mid = poles(m, dev)
                read_m_gemm = read_m.to(torch.bfloat16) if use_bf16 else read_m
                del read_m
                s2_in = metric.s2(MODEL, "in", m, dev)
                heads_m = {}
                Hm = geo[m].q_heads
                for c in CHANNELS:
                    R = op_m.pop(c)
                    heads_m[c] = (R.reshape(-1, d), R.shape[1], *_recv_stats(R, s2_in))
                    del R
                h_rows_m = m * H + torch.arange(Hm, device=dev)
                n_in = _empty(P * f, k, dev)
            else:
                s2_mid = metric.s2(MODEL, "mid", m, dev)
                w_m, act_m = write_poles(m, dev) if (in_X or m < max_x) else (None, None)
                read_m_gemm = s2_in = heads_m = h_rows_m = n_in = None
            del op_m

            if in_X:
                out_top[m] = torch.from_numpy(acts.column("act_top").to_numpy()[at == m].copy()).float()
                alive[m] = (out_top[m].isfinite() & (out_top[m] > 0)).to(dev)
                x = expert_ops(m, dev, sub(m, "mean_cg").float(), sub(m, "mean_cu").float())
                I = x["L_in"].shape[-1]
                src_self = torch.bmm(w_m[:, :E * I].view(d, E, I).permute(1, 0, 2), x["L_in"]) * alive[m][:, None, None]
                eff[m] = (1 / _factor_stats(src_self, metric.s2(MODEL, "out", m, dev))[1])[alive[m]].cpu()
                del src_self
                if m < L - 1:
                    n_writes[m], n_acts[m] = _store_write(w_m, act_m, budget)
                    L_in_cache[m] = budget.store(x["L_in"].to(torch.bfloat16))
                o_flat = x["o"].reshape(E * I, d)
                if has_src:
                    if _cache_expert_o_gram(dev, E, d, budget):
                        G_O = _expert_o_gram(x["o"])
                        budget.reserve(_nbytes(G_O))
                    else:
                        G_O = budget.store(x["o"])
                else:
                    G_O = None
                rnorm, q2 = _recv_stats(x["o"], s2_mid)
                r_unit = x["r"] / metric.cov_norm(x["r"], s2_mid).clamp_min(1e-30)
                fl_o1 = cos_floor(1.0, q2, d, SIGMAS)[:, None]  # [E, 1]: o from a rank-one write
                del x
                x_rows = m * E + torch.arange(E, device=dev)
                # 2. heads of layer l <= m - par into the experts of m
                for l in range(m - par + 1):
                    Hl, hd = geo[l].q_heads, geo[l].head_dim
                    src = ops_src[l].to(dev)
                    unorm, p2 = _factor_stats(src, s2_mid)
                    a_t = _head_write_lengths(src, s2_mid, h_out, h_top, geo, l)
                    gain = abs(_path_gain(l, "attn", m, "mid", mlp_scale, scalars, attn_scale, bar)) / rms_mid[m].item()
                    src_flat = src.permute(1, 0, 2).reshape(d, Hl * hd)
                    h_ids = l * H + torch.arange(Hl, device=dev)
                    num = _expert_frobenius_gram(G_O if G_O is not None else o_flat.view(E, I, d), src)
                    cos = {"o": num / (rnorm[:, None] * unorm[None, :]),
                           "r": (r_unit @ src_flat).view(E, Hl, hd).norm(dim=-1) / unorm[None, :]}
                    fl = {"o": cos_floor(p2[None, :], q2[:, None], d, SIGMAS), "r": cos_floor(p2, 1.0, d, SIGMAS)[None, :]}
                    for c in XO:
                        push = cos[c] * a_t[None, :] * gain
                        score = torch.where((cos[c] >= fl[c]) & (push > 0), push, -1.0)
                        _both(score, push, cos[c], x_rows, h_ids, x_in_head[c][m], torch.arange(E, device=dev),
                              h_out_expert[c], h_ids, k)
                    del src, src_flat
                o_gemm = o_flat.to(torch.bfloat16) if use_bf16 else o_flat
                r_unit_gemm = r_unit.to(torch.bfloat16) if use_bf16 else r_unit
                del o_flat
            elif m < max_x:
                n_writes[m], n_acts[m] = _store_write(w_m, act_m, budget)
            del w_m, act_m

            # Fused Step 1 (poles[l] -> experts[m]) and Step 3 (experts[l] -> experts, poles, heads[m]):
            # each n_writes[l] is transferred to dev at most ONCE per (m, l) pair.
            if in_X or has_src:
                for l in range(m):
                    do_s1 = in_X
                    do_s3 = l in X_set
                    if not do_s1 and not do_s3:
                        continue
                    if do_s1:
                        w_l = n_writes[l].to(dev, non_blocking=True).float()
                        act_l = n_acts[l].to(dev, non_blocking=True)
                        has_act_l = (act_l.view(P, f) > 0).any(dim=0)
                        gain = _path_gain(l, "mlp", m, "mid", mlp_scale, scalars, attn_scale, bar) / rms_mid[m].item()
                        gain_o = abs(gain)
                        wnorm = _mlp_wnorm(wnorm_cache, "mid", l, m, w_l, has_act_l, s2=s2_mid)
                        w_u = w_l / wnorm.clamp_min(1e-30)[None, :]
                        size = act_l * torch.cat([wnorm] * P)
                        live_cols = (has_act_l & (wnorm > 0)).nonzero(as_tuple=True)[0]
                        n_live = int(live_cols.numel())
                        if n_live > 0 and gain_o > 0:
                            all_live = (n_live == f)
                            x_in_o = to(x_in["o"][m], dev)
                            scratch_s1 = min(tile, (1 << 30) // (6 if use_bf16 else 4))
                            fc, e_blk = _tile_2d(n_live, E, I, scratch_s1)
                            cos_n = torch.empty((E, n_live), device=dev, dtype=torch.float32)
                            for c0 in range(0, n_live, fc):
                                c1 = min(c0 + fc, n_live)
                                w_blk = w_u[:, c0:c1] if all_live else w_u[:, live_cols[c0:c1]]
                                if use_bf16:
                                    w_blk = w_blk.to(torch.bfloat16)
                                for e0 in range(0, E, e_blk):
                                    e1 = min(e0 + e_blk, E)
                                    cos_n[e0:e1, c0:c1] = (_gemm(o_gemm[e0 * I:e1 * I], w_blk, bf16=use_bf16)
                                                           .view(e1 - e0, I, c1 - c0).norm(dim=1) / rnorm[e0:e1, None])
                                del w_blk
                            e_rows = torch.arange(E, device=dev)
                            for p_idx in range(P):
                                cols = live_cols + p_idx * f
                                push = cos_n * size[cols][None, :] * gain_o
                                score = torch.where((cos_n >= fl_o1) & (push > 0), push, -1.0)
                                top_in = score.topk(min(k, score.shape[1]), dim=1).indices
                                _into(x_in_o, e_rows, (score.gather(1, top_in), (l * P * f + cols)[top_in],
                                                       push.gather(1, top_in), cos_n.gather(1, top_in)), k)
                                ok_o = score > 0
                                nnz_o = int(ok_o.sum().item())
                                if nnz_o > 0:
                                    if nnz_o <= int(_SPARSE_EDGE_FRAC * score.numel()):
                                        e_idx, c_idx = ok_o.nonzero(as_tuple=True)
                                        spool.add("o", l, cols[c_idx], x_rows[e_idx], push[e_idx, c_idx], cos_n[e_idx, c_idx])
                                    else:
                                        sT = score.T.contiguous()
                                        top_o = sT.topk(min(k, E), dim=1).indices
                                        sv = sT.gather(1, top_o)
                                        m_pos = sv > 0
                                        if m_pos.any():
                                            r_rep = cols[:, None].expand_as(m_pos)[m_pos]
                                            spool.add("o", l, r_rep, x_rows[top_o][m_pos],
                                                      push.T.gather(1, top_o)[m_pos], cos_n.T.gather(1, top_o)[m_pos])
                                del push, score, ok_o
                            del cos_n
                            x_in["o"][m] = to(x_in_o, small_store)
                            del x_in_o
                        x_in_r = to(x_in["r"][m], dev)
                        x_in_r, _ = pair(
                            r_unit_gemm, w_l, act_l, SIGNS, s2_mid, gain,
                            x_in_r, None, l * P * f, m * E, k, pre=(w_u, wnorm), bf16=use_bf16,
                            out_sink=lambda r_o, id_o, p_o, c_o, _l=l: spool.add("r", _l, r_o, id_o, p_o, c_o),
                        )
                        x_in["r"][m] = to(x_in_r, small_store)
                        del x_in_r, act_l, w_u, wnorm, size, live_cols
                    if do_s3:
                        L_in_l = L_in_cache[l]
                        I_l = L_in_l.shape[-1]
                        w_slice = w_l[:, :E * I_l] if do_s1 else n_writes[l][:, :E * I_l].to(dev, non_blocking=True).float()
                        src = _build_expert_src(w_slice, L_in_l, alive[l], d, E, I_l)
                        del L_in_l, w_slice
                        if do_s1:
                            del w_l
                        src_flat = src.permute(1, 0, 2).reshape(d, E * I_l)
                        gain_mid = abs(_path_gain(l, "mlp", m, "mid", mlp_scale, scalars, attn_scale, bar))
                        gain_in = abs(_path_gain(l, "mlp", m, "in", mlp_scale, scalars, attn_scale, bar))
                        src_ids = l * E + torch.arange(E, device=dev)
                        unorm, p2 = _factor_stats(src, s2_mid)
                        a_t = _expert_write_lengths(e_out, e_val, out_top[l], src, s2_mid, l)
                        # 3a. into the experts of m
                        if in_X:
                            num = _expert_frobenius_gram(G_O, src)
                            cos = {"o": num / (rnorm[:, None] * unorm[None, :]),
                                   "r": (r_unit @ src_flat).view(E, E, I_l).norm(dim=-1) / unorm[None, :]}
                            del num
                            fl = {"o": cos_floor(p2[None, :], q2[:, None], d, SIGMAS), "r": cos_floor(p2, 1.0, d, SIGMAS)[None, :]}
                            for c in XO:
                                push = cos[c] * a_t[None, :] * gain_mid / rms_mid[m].item()
                                score = torch.where((cos[c] >= fl[c]) & (push > 0), push, -1.0)
                                _both(score, push, cos[c], x_rows, src_ids, x_in_expert[c][m], torch.arange(E, device=dev),
                                      x_out_expert[c][l], torch.arange(E, device=dev), k)
                        # 3b. into the poles of m
                        live_e = alive[l].nonzero(as_tuple=True)[0]
                        n_live_e = int(live_e.numel())
                        if n_live_e > 0 and gain_mid > 0:
                            fl = cos_floor(p2, 1.0, d, SIGMAS)
                            all_live_e = (n_live_e == E)
                            scratch_elems = min(tile, (1 << 30) // (6 if use_bf16 else 4))  # <= 1 GB GEMM scratch
                            r_blk, ec = _tile_2d(P * f, n_live_e, I_l, scratch_elems)
                            cos = torch.zeros((P * f, E), device=dev, dtype=torch.float32)
                            for e0 in range(0, n_live_e, ec):
                                e1 = min(e0 + ec, n_live_e)
                                if all_live_e:
                                    ne = e1 - e0
                                    src_blk = src_flat[:, e0 * I_l:e1 * I_l]
                                    u_blk = unorm[None, e0:e1]
                                else:
                                    ce = live_e[e0:e1]
                                    ne = len(ce)
                                    src_blk = src[ce].permute(1, 0, 2).reshape(d, ne * I_l)
                                    u_blk = unorm[None, ce]
                                if use_bf16:
                                    src_blk = src_blk.to(torch.bfloat16)
                                for r0 in range(0, P * f, r_blk):
                                    r1 = min(r0 + r_blk, P * f)
                                    c_tile = (_gemm(read_m_gemm[r0:r1], src_blk, bf16=use_bf16)
                                              .view(r1 - r0, ne, I_l).norm(dim=-1) / u_blk)
                                    if all_live_e:
                                        cos[r0:r1, e0:e1] = c_tile
                                    else:
                                        cos[r0:r1, ce] = c_tile
                                    del c_tile
                                del src_blk
                            p_rows = torch.arange(P * f, device=dev)
                            push = cos * a_t[None, :] * gain_mid / rms_mid[m].item()
                            score = torch.where((cos >= fl[None, :]) & (push > 0), push, -1.0)
                            _both(score, push, cos, m * P * f + p_rows, src_ids, n_in, p_rows, x_out[l],
                                  torch.arange(E, device=dev), k)
                            del cos, push, score
                        # 3c. into the heads of m
                        unorm, p2 = _factor_stats(src, s2_in)
                        a_t = _expert_write_lengths(e_out, e_val, out_top[l], src, s2_in, l)
                        for c in CHANNELS:
                            R_flat, r, hnorm, hq2 = heads_m[c]
                            cos = torch.empty(Hm, E, device=dev)
                            ec = max(1, tile // (Hm * r * I_l))
                            for e0 in range(0, E, ec):
                                e1 = min(e0 + ec, E)
                                num = (R_flat @ src_flat[:, e0 * I_l:e1 * I_l]).view(Hm, r, e1 - e0, I_l).pow(2).sum((1, 3)).sqrt()
                                cos[:, e0:e1] = num / (hnorm[:, None] * unorm[None, e0:e1])
                            push = cos * a_t[None, :] * gain_in / rms_in[m].item()
                            score = torch.where((cos >= cos_floor(p2[None, :], hq2[:, None], d, SIGMAS)) & (push > 0), push, -1.0)
                            _both(score, push, cos, h_rows_m, src_ids, h_in_expert[c], h_rows_m, x_out_head[c][l],
                                  torch.arange(E, device=dev), k)
                        del src, src_flat
                    elif do_s1:
                        del w_l

            if has_src:
                if stream is not None:
                    n_in_cpu = cpu(n_in)
                    n_in_top0[m] = (n_in_cpu[0][:, 0].clone(), n_in_cpu[3][:, 0].clone())
                    s_, ids, push, cos = n_in_cpu
                    stream.add(m, graph.from_unsigned_in("expert", "mlp", m, mlp_u, mlp_p, ids, push, E,
                                                         channel="read", mechanism="weight", aux=cos, valid=s_ > 0))
                    del n_in_cpu, s_, ids, push, cos
                else:
                    n_in_expert[m] = cpu(n_in)
                del read_m_gemm, n_in, heads_m, s2_in
            if in_X:
                budget.drop(G_O)
                del o_gemm, r_unit_gemm, G_O, rnorm, q2, r_unit, fl_o1
            del s2_mid
            if m == max_x:
                for l_drop in list(ops_src):
                    budget.drop(ops_src.pop(l_drop))
                for l_drop in list(n_acts):
                    budget.drop(n_acts.pop(l_drop))
                for l_drop in [l for l in list(n_writes) if l not in X_set]:
                    budget.drop(n_writes.pop(l_drop))
            print(f"{time.strftime('%H:%M:%S')} expert edges L{m}, {time.perf_counter() - t0:.0f}s", flush=True)
        del n_writes, n_acts, L_in_cache, ops_src
        if stream is not None:
            for c in XO:
                for l in range(max_x):
                    s_, ids, push, cos = spool.reduce(c, l, P * f, k)
                    stream.add_by_dst_layer(graph.from_unsigned_out("mlp", l, mlp_u, mlp_p, "expert", ids, push, E,
                                                                    channel=c, mechanism="weight", aux=cos, valid=s_ > 0))
                    del s_, ids, push, cos
            n_out_ret = None
        else:
            n_out_ret = {c: [spool.reduce(c, l, P * f, k) if l < max_x else _empty(P * f, k, "cpu")
                             for l in range(L)] for c in XO}
    finally:
        spool.close()
        if spool_td is not None:
            spool_td.cleanup()
    return {"layers": X, "E": E, "f": f, "H": H, "L": L, "eff_rank": eff, "I": I,
            "x_in": {c: {m: cpu(v) for m, v in x.items()} for c, x in x_in.items()},
            "x_in_head": {c: {m: cpu(v) for m, v in x.items()} for c, x in x_in_head.items()},
            "x_in_expert": {c: {m: cpu(v) for m, v in x.items()} for c, x in x_in_expert.items()},
            "x_out": {l: cpu(v) for l, v in x_out.items()},
            "x_out_head": {c: {l: cpu(v) for l, v in x.items()} for c, x in x_out_head.items()},
            "x_out_expert": {c: {l: cpu(v) for l, v in x.items()} for c, x in x_out_expert.items()},
            "n_in_expert": n_in_expert,
            "n_in_expert_top0": n_in_top0,
            "n_out_expert": n_out_ret,
            "h_in_expert": {c: cpu(v) for c, v in h_in_expert.items()},
            "h_out_expert": {c: cpu(v) for c, v in h_out_expert.items()}}


def expert_edge_tables(e: dict, *, stream: _EdgeStream | None = None) -> None:
    """Write ``graph/weights_experts_L<m>.parquet`` (all expert-involving weight edges partitioned by destination
    layer, bidirectionally deduplicated)."""
    X, E, f, H = e["layers"], e["E"], e["f"], e["H"]
    geo = geometry.layout(MODEL)
    L = len(geo)
    par = int(geometry.parallel(MODEL))
    mlp_u, mlp_p = _pole_arrays(f, SIGNS)
    exp_u, exp_p = np.arange(E, dtype=np.int32), np.zeros(E, dtype=np.int8)
    X_set = set(X)
    max_x = max(X)

    for m in range(L):
        parts = []
        if stream is not None:
            parts.append(stream.take(m))
        Hm = geo[m].q_heads
        hm_u, hm_p = np.arange(Hm, dtype=np.int32), np.zeros(Hm, dtype=np.int8)
        if m in X_set:
            for c in ("o", "r"):
                s_, ids, push, cos = e["x_in"][c][m]
                parts.append(graph.from_pole_in("mlp", "expert", m, exp_u, exp_p, ids, push, f, P,
                                                channel=c, mechanism="weight", aux=cos, valid=s_ > 0))
                s_, ids, push, cos = e["x_in_head"][c][m]
                parts.append(graph.from_unsigned_in("head", "expert", m, exp_u, exp_p, ids, push, H,
                                                    channel=c, mechanism="weight", aux=cos, valid=s_ > 0))
                s_, ids, push, cos = e["x_in_expert"][c][m]
                parts.append(graph.from_unsigned_in("expert", "expert", m, exp_u, exp_p, ids, push, E,
                                                    channel=c, mechanism="weight", aux=cos, valid=s_ > 0))
                if stream is None:
                    for l in range(m):
                        s_, ids, push, cos = e["n_out_expert"][c][l]
                        parts.append(graph.from_unsigned_out("mlp", l, mlp_u, mlp_p, "expert", ids, push, E,
                                                             channel=c, mechanism="weight", aux=cos,
                                                             valid=s_ > 0, filter_dst_layer=m))
                for l in range(m - par + 1):
                    Hl = geo[l].q_heads
                    hl_u, hl_p = np.arange(Hl, dtype=np.int32), np.zeros(Hl, dtype=np.int8)
                    sl = slice(l * H, l * H + Hl)
                    s_, ids, push, cos = (t[sl] for t in e["h_out_expert"][c])
                    parts.append(graph.from_unsigned_out("head", l, hl_u, hl_p, "expert", ids, push, E,
                                                         channel=c, mechanism="weight", aux=cos,
                                                         valid=s_ > 0, filter_dst_layer=m))
                for l in X:
                    if l < m:
                        s_, ids, push, cos = e["x_out_expert"][c][l]
                        parts.append(graph.from_unsigned_out("expert", l, exp_u, exp_p, "expert", ids, push, E,
                                                             channel=c, mechanism="weight", aux=cos,
                                                             valid=s_ > 0, filter_dst_layer=m))
        if m == max_x and stream is None:
            e.pop("n_out_expert", None)
        # expert -> mlp targeting m
        if stream is None:
            s_, ids, push, cos = e["n_in_expert"][m]
            parts.append(graph.from_unsigned_in("expert", "mlp", m, mlp_u, mlp_p, ids, push, E,
                                                channel="read", mechanism="weight", aux=cos, valid=s_ > 0))
        for l in X:
            if l < m:
                s_, ids, push, cos = e["x_out"][l]
                parts.append(graph.from_pole_out("expert", l, exp_u, exp_p, "mlp", ids, push, f, P,
                                                 channel="read", mechanism="weight", aux=cos,
                                                 valid=s_ > 0, filter_dst_layer=m))
        # expert -> head targeting m
        sl_m = slice(m * H, m * H + Hm)
        for c in CHANNELS:
            s_, ids, push, cos = (t[sl_m] for t in e["h_in_expert"][c])
            parts.append(graph.from_unsigned_in("expert", "head", m, hm_u, hm_p, ids, push, E,
                                                channel=c, mechanism="weight", aux=cos, valid=s_ > 0))
            for l in X:
                if l < m:
                    s_, ids, push, cos = e["x_out_head"][c][l]
                    parts.append(graph.from_unsigned_out("expert", l, exp_u, exp_p, "head", ids, push, H,
                                                         channel=c, mechanism="weight", aux=cos,
                                                         valid=s_ > 0, filter_dst_layer=m))
        nonempty = [t for t in parts if t.num_rows > 0]
        graph.write_graph(pa.concat_tables(nonempty) if nonempty else graph.empty_table(),
                          graph.graph_path("weights_experts", m), dedup=True)

    e.pop("n_out_expert", None)
    lines = [(f"expert edges, {MODEL}: share of experts (or of the receiving poles and heads) with an edge, median "
              "top |cos|, by band")]
    named = [*((f"mlp_to_expert_{c}", e["x_in"][c]) for c in ("o", "r")),
             *((f"attn_to_expert_{c}", e["x_in_head"][c]) for c in ("o", "r")),
             *((f"expert_to_expert_{c}", e["x_in_expert"][c]) for c in ("o", "r"))]
    n_layers = e.get("L", len(e["n_in_expert"]) if e["n_in_expert"] is not None else len(e["n_in_expert_top0"]))
    for lo, hi in plans.bands(MODEL) + [(0, n_layers - 1)]:
        lines.append(f"L{lo}-{hi}")
        rows = [(n, [v for m, v in x.items() if lo <= m <= hi]) for n, x in named]
        for name, lists in rows:
            if not lists:
                continue
            s_, _, _, cs = (torch.cat([v[i] for v in lists]) for i in range(4))
            has = s_[:, 0] > 0
            lines.append(f"  {name:19s} {has.float().mean().item():5.2f}  "
                         f"{cs[has, 0].abs().median().item() if has.any() else float('nan'):6.3f}")
        if e["n_in_expert"] is not None:
            s0 = torch.cat([e["n_in_expert"][m][0][:, 0] for m in range(lo, hi + 1)])
            c0 = torch.cat([e["n_in_expert"][m][3][:, 0] for m in range(lo, hi + 1)])
        else:
            s0 = torch.cat([e["n_in_expert_top0"][m][0] for m in range(lo, hi + 1)])
            c0 = torch.cat([e["n_in_expert_top0"][m][1] for m in range(lo, hi + 1)])
        has = s0 > 0
        lines.append(f"  {'expert_to_mlp':19s} {has.float().mean().item():5.2f}  "
                     f"{c0[has].abs().median().item() if has.any() else float('nan'):6.3f}")
        rk = [e["eff_rank"][l] for l in X if lo <= l <= hi and l in e["eff_rank"]]
        if rk:
            rk = torch.cat(rk)
            lines.append(f"  experts' effective rank (their mean map's, in the metrics): median {rk.median().item():.0f} "
                         f"(IQR {rk.quantile(0.25).item():.0f}-{rk.quantile(0.75).item():.0f}) of {e['I']}")
    print("\n".join(lines))
    (SUMMARY / f"edges_experts_{STEM}.log").write_text("\n".join(lines) + "\n")


def mlp_head_graph(ins: list | None, outs: list | None, he: dict, *,
                   stream: _EdgeStream | None = None, f_override: int | None = None) -> None:
    """Write ``graph/weights_mlp_L<m>.parquet`` for every layer ``m`` (``mlp→mlp``, ``head→mlp``, ``mlp→head``,
    ``head→head``, bidirectionally deduplicated)."""
    geo = geometry.layout(MODEL)
    L, H = len(geo), he["H"]
    f = f_override if f_override is not None else ins[0][0].shape[0] // P
    par = int(geometry.parallel(MODEL))
    mlp_u, mlp_p = _pole_arrays(f, SIGNS)

    for m in range(L):
        parts = []
        if stream is not None:
            parts.append(stream.take(m))
        Hm = geo[m].q_heads
        hm_u, hm_p = np.arange(Hm, dtype=np.int32), np.zeros(Hm, dtype=np.int8)
        if stream is None:
            # mlp -> mlp
            s_, ids, push, cos = ins[m]
            parts.append(graph.from_pole_in("mlp", "mlp", m, mlp_u, mlp_p, ids, push, f, P,
                                            channel="read", mechanism="weight", aux=cos, valid=s_ > 0))
            for l in range(m):
                s_, ids, push, cos = outs[l]
                parts.append(graph.from_pole_out("mlp", l, mlp_u, mlp_p, "mlp", ids, push, f, P,
                                                 channel="read", mechanism="weight", aux=cos,
                                                 valid=s_ > 0, filter_dst_layer=m))
            # head -> mlp
            s_, ids, push, cos = he["n_in_head"][m]
            he["n_in_head"][m] = None  # consumed once for layer m; release ~257 MiB/layer on 35B MoE
            parts.append(graph.from_unsigned_in("head", "mlp", m, mlp_u, mlp_p, ids, push, H,
                                                channel="read", mechanism="weight", aux=cos, valid=s_ > 0))
        for l in range(m - par + 1):
            Hl = geo[l].q_heads
            hl_u, hl_p = np.arange(Hl, dtype=np.int32), np.zeros(Hl, dtype=np.int8)
            sl = slice(l * H, l * H + Hl)
            s_, ids, push, cos = (t[sl] for t in he["h_out_pole"])
            parts.append(graph.from_pole_out("head", l, hl_u, hl_p, "mlp", ids, push, f, P,
                                             channel="read", mechanism="weight", aux=cos,
                                             valid=s_ > 0, filter_dst_layer=m))
        # mlp -> head & head -> head
        sl_m = slice(m * H, m * H + Hm)
        for c in CHANNELS:
            s_, ids, push, cos = (t[sl_m] for t in he["h_in_pole"][c])
            parts.append(graph.from_pole_in("mlp", "head", m, hm_u, hm_p, ids, push, f, P,
                                            channel=c, mechanism="weight", aux=cos, valid=s_ > 0))
            if stream is None:
                for l in range(m):
                    s_, ids, push, cos = he["n_out_head"][c][l]
                    parts.append(graph.from_unsigned_out("mlp", l, mlp_u, mlp_p, "head", ids, push, H,
                                                         channel=c, mechanism="weight", aux=cos,
                                                         valid=s_ > 0, filter_dst_layer=m))
            s_, ids, push, cos = (t[sl_m] for t in he["h_in_head"][c])
            parts.append(graph.from_unsigned_in("head", "head", m, hm_u, hm_p, ids, push, H,
                                                channel=c, mechanism="weight", aux=cos, valid=s_ > 0))
            for l in range(m):
                Hl = geo[l].q_heads
                hl_u, hl_p = np.arange(Hl, dtype=np.int32), np.zeros(Hl, dtype=np.int8)
                sl = slice(l * H, l * H + Hl)
                s_, ids, push, cos = (t[sl] for t in he["h_out_head"][c])
                parts.append(graph.from_unsigned_out("head", l, hl_u, hl_p, "head", ids, push, H,
                                                     channel=c, mechanism="weight", aux=cos,
                                                     valid=s_ > 0, filter_dst_layer=m))
        nonempty = [t for t in parts if t.num_rows > 0]
        graph.write_graph(pa.concat_tables(nonempty) if nonempty else graph.empty_table(),
                          graph.graph_path("weights_mlp", m), dedup=True)


def _mlp_band_stats(ins: list, outs: list, prev: torch.Tensor, L: int, f: int) -> dict:
    table = {}
    for lo, hi in plans.bands(MODEL) + [(0, L - 1)]:
        cat = lambda lists, i, a=lo, b=hi: torch.cat([lists[m][i] for m in range(max(a, 0), b + 1)])
        s_in, id_in, p_in, c_in = (cat(ins, i) for i in range(4))
        s_out, id_out = cat(outs, 0), cat(outs, 1)
        own = torch.cat([torch.full((P * f,), m) for m in range(lo, hi + 1)])
        has, has_out = s_in[:, 0] > 0, s_out[:, 0] > 0
        listed = id_in[s_in > 0]
        counts = torch.bincount(listed - listed.min()).sort(descending=True).values if len(listed) else torch.zeros(1)
        n_hub = max(1, int(0.01 * (counts > 0).sum()))
        p = prev[max(lo, 1):hi + 1]
        table[f"L{lo}-{hi}"] = {
            "poles": len(has), "prev": p[:, 0].median().item(), "rotated": p[:, 1].median().item(),
            "edged": has.float().mean().item(),
            "top_cos": c_in[has, 0].abs().median().item() if has.any() else float("nan"),
            "top_push": p_in[has, 0].abs().median().item() if has.any() else float("nan"),
            "in_edges": (s_in > 0).sum(1).float().median().item(),
            "gap1": (own[has] - id_in[has, 0] // (P * f) == 1).float().mean().item() if has.any() else float("nan"),
            "gap": (own[has] - id_in[has, 0] // (P * f)).float().median().item() if has.any() else float("nan"),
            "pos": (p_in[has, 0] > 0).float().mean().item() if has.any() else float("nan"),
            "hubs": (counts[:n_hub].sum() / counts.sum()).item() if len(listed) else float("nan"),
            "out_edged": has_out.float().mean().item(),
            "out_edges": (s_out > 0).sum(1).float().median().item(),
            "out_gap": (id_out[has_out, 0] // (P * f) - own[has_out]).float().median().item() if has_out.any() else float("nan"),
        }
    return table


def head_summary(he: dict) -> dict:
    grid = geometry.head_grid(MODEL).flatten()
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


def summary(ins: list | None, outs: list | None, rms: torch.Tensor, mlp_scale: torch.Tensor,
            prev: torch.Tensor | None, k: int, d: int,
            he: dict | None = None, rms_in: torch.Tensor | None = None, scalars: torch.Tensor | None = None,
            attn_scale: torch.Tensor | None = None, bar_stats: dict | None = None,
            band_table: dict | None = None) -> None:
    L = len(rms)
    table = band_table if band_table is not None else _mlp_band_stats(ins, outs, prev, L, ins[0][0].shape[0] // P)
    lines = [f"direct weight edges, {MODEL}: top {k} in and out per pole by |push| among |cos| >= {SIGMAS}/sqrt(d) "
             f"= {SIGMAS / d ** 0.5:.3f}; residual RMS at the MLP input "
             + ", ".join(f"L{i} {r:.1f}" for i, r in enumerate(rms.tolist()) if i % 4 == 0 or i == L - 1), "",
             "band     prev  rotated  edged  top|cos|  top push  in-edges  gap1  gap  pos   hubs | out-edged  out-edges  out gap",
             "  (prev, rotated: median of each pole's largest |cos| with the layer before's writes, and with them rotated at random; edged: share of poles with an in-edge; top |cos|, top push: medians of the strongest in-edge's; "
             "in-edges: median count above the floor, of k; gap1: share of strongest in-edges from the layer before; "
             "gap: median layer gap; pos: share of strongest in-edges that drive the pole; hubs: share of the band's "
             "in-list entries held by the 1% most-listed sources; out-: the same for out-lists)"]
    for lo, hi in plans.bands(MODEL) + [(0, L - 1)]:
        row = table[f"L{lo}-{hi}"]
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
    bar_st = _bar_stats(args.device)
    graph.graph_dir(MODEL).mkdir(parents=True, exist_ok=True)
    in_sites = [s for s in ("mlp", "ov", "qk", "kq") if s in sites]
    last_in_site = in_sites[-1] if in_sites else None
    wnorm_cache = _WnormCache(keep_mid=("mlp" in sites and "experts" in sites), keep_in=(len(in_sites) >= 2))
    for site in sites:
        with tempfile.TemporaryDirectory(dir=graph.graph_dir(MODEL), prefix=f".edges_{site}_") as td:
            stream = _EdgeStream(Path(td))
            try:
                if site == "mlp":
                    ins, outs, rms, mlp_scale, prev = compute(TOP, args.device, stats=stats, wnorm_cache=wnorm_cache)
                    L_m = len(ins)
                    f_m = ins[0][0].shape[0] // P
                    mlp_table = _mlp_band_stats(ins, outs, prev, L_m, f_m)
                    del prev
                    mlp_u, mlp_p = _pole_arrays(f_m, SIGNS)
                    for m in range(L_m):
                        s_, ids, push, cos = ins[m]
                        ins[m] = None
                        stream.add(m, graph.from_pole_in("mlp", "mlp", m, mlp_u, mlp_p, ids, push, f_m, P,
                                                         channel="read", mechanism="weight", aux=cos, valid=s_ > 0))
                        del s_, ids, push, cos
                    del ins
                    for l in range(L_m):
                        s_, ids, push, cos = outs[l]
                        outs[l] = None
                        stream.add_by_dst_layer(graph.from_pole_out("mlp", l, mlp_u, mlp_p, "mlp", ids, push, f_m, P,
                                                                    channel="read", mechanism="weight", aux=cos,
                                                                    valid=s_ > 0))
                        del s_, ids, push, cos
                    del outs
                    gc.collect()
                    dev_util.empty_cache(args.device)
                    he = compute_head_edges(TOP, args.device, stats, stream=stream, wnorm_cache=wnorm_cache)
                    mlp_head_graph(None, None, he, stream=stream, f_override=f_m)
                    summary(None, None, rms, mlp_scale, None, TOP, mlp_writes(MODEL, 0).shape[0], he,
                            rms_in=stats[1], scalars=stats[3], attn_scale=stats[4], bar_stats=bar_st,
                            band_table=mlp_table)
                    del he
                elif site == "ov":
                    ov_tables(compute_ov_edges(TOP, args.device, stats, stream=stream, wnorm_cache=wnorm_cache), stream=stream)
                elif site in ("qk", "kq"):
                    read_tables(compute_read_edges(site, TOP, args.device, stats, stream=stream, wnorm_cache=wnorm_cache), stream=stream)
                elif site == "experts":
                    expert_edge_tables(compute_expert_edges(TOP, args.device, stats, stream=stream, wnorm_cache=wnorm_cache), stream=stream)
            finally:
                stream.close()
        if site == last_in_site:
            wnorm_cache.clear("in")
        if site == "experts":
            wnorm_cache.clear("mid")
        gc.collect()
        dev_util.empty_cache(args.device)
    metadata.write_layers_table(MODEL, residual_stats=stats, bar_stats=bar_st)
    metadata.write_manifest(MODEL)


if __name__ == "__main__":
    main()
