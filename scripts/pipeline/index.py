"""Post-stage CPU indexer for a model's catalog (fast, low-RAM streaming, zero GPU required, idempotent):

1. Coalesces per-stage graph shards (``graph/<stage>_L<m>.parquet``) into one canonical ``graph/L<m>.parquet`` per
   destination layer (``neuron_lens.data.graph.coalesce``).
2. Builds ``<model>/units.parquet``: a unified lightweight catalog index across all sites (1 row per unit), streamed
   layer-by-layer in canonical ``(site, layer, unit, pole)`` order via ``pq.ParquetWriter`` with activity scalars,
   pre-evaluated ``silent`` flags, compact top-8 string previews (including depth-plan reads), normalized labels and
   lineage links when present, and vectorized graph degrees + unbounded reverse-hubness counts
   (``hub_weight_out``, ``hub_ctx_out`` including ``context_through`` and ``context_feed``).
3. Builds ``<model>/tokens/units.parquet``: an inverted ``(token, role, site, rank) -> (layer, unit, pole, value)``
   index (default ``top_k=32``) across all sites for ``write_R``, ``write_R_z``, ``read_S``, ``read_R_z``, and
   ``drivers``, computed one ``(role, site)`` at a time in bounded RAM and streamed in canonical sort order.
4. Refreshes ``<model>/layers.parquet`` and ``<model>/manifest.json`` with complete table inventory and silent floors.

    NEURON_LENS_MODEL=... python scripts/pipeline/index.py
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import os
import queue
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from neuron_lens.data import catalog, graph, metadata
from neuron_lens.data.catalog import (
    MODEL,
    UNIT,
    _parquet_leaf_paths,
    catalog_dir,
    expert_table,
    head_table,
    neuron_table,
    round_tf32,
    silent_floor,
)
from neuron_lens.data.metadata import (
    TOKENS_UNITS_ROLES as TOKEN_ROLES,
    TOKENS_UNITS_SCHEMA as TOKEN_UNITS_SCHEMA,
    UNITS_SCHEMA,
)
from neuron_lens.models import geometry, plans, registry
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons

SITE_ORDER = ("expert", "head", "k", "mlp", "ov", "q", "qk")
SITE_CODE = {s: i for i, s in enumerate(SITE_ORDER)}
CODE_SITE = dict(enumerate(SITE_ORDER))

TOKEN_ROLES_SORTED = tuple(sorted(TOKEN_ROLES))
TOKEN_TOP_K = 32
INDEX_ROW_GROUP_SIZE = 65_536

_MECH_CODE = {
    "weight": 0,
    "bilinear_M": 0,
    "context_driven": 1,
    "context_through": 2,
    "context_feed": 3,
}


def _pack_unit(
    site_codes: int | np.ndarray,
    layer: np.ndarray,
    unit: np.ndarray,
    pole: np.ndarray,
) -> np.ndarray:
    """Vectorized 64-bit packed unit key: ``(site_code << 46) | (layer << 34) | ((pole + 1) << 32) | unit``."""
    sc = np.asarray(site_codes, dtype=np.int64) << 46
    ly = np.asarray(layer, dtype=np.int64) << 34
    pe = (np.asarray(pole, dtype=np.int64) + 1) << 32
    un = np.asarray(unit, dtype=np.int64) & np.int64(0xFFFFFFFF)
    return sc | ly | pe | un


def _encode_str_array(arr: pa.Array | pa.ChunkedArray, mapping: dict[str, int], default: int = -1) -> np.ndarray:
    """Map an Arrow string array to ``int8`` codes via dictionary encoding (zero per-row Python overhead)."""
    d = arr.dictionary_encode()
    if isinstance(d, pa.ChunkedArray):
        d = d.combine_chunks()
    lut = np.array([mapping.get(s, default) for s in d.dictionary.to_pylist()], dtype=np.int8)
    idx = d.indices.to_numpy(zero_copy_only=False)
    if d.null_count:
        out = np.full(len(idx), default, dtype=np.int8)
        ok = d.is_valid().to_numpy(zero_copy_only=False)
        out[ok] = lut[idx[ok]]
        return out
    return lut[idx]


def _valid_rank_mask(col: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """Boolean mask for non-null, non-negative rank entries."""
    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if arr.null_count == len(arr):
        return np.zeros(len(arr), dtype=bool)
    ok = arr.is_valid().to_numpy(zero_copy_only=False)
    vals = arr.fill_null(-1).to_numpy(zero_copy_only=False)
    return ok & (vals >= 0)


class _GraphDegrees:
    """O(1) dense unit-ID table of per-unit graph degree & reverse-hubness stats.

    ``counts`` rows: ``[deg_in_weight, deg_out_weight, hub_weight_out, deg_in_ctx, hub_ctx_out]`` (``int32[5, N]``).
    ``maxes`` rows: ``[max_push_in, max_push_out, max_share_in, max_share_out]`` (``float32[4, N]``).
    """

    def __init__(
        self,
        offsets: np.ndarray,
        strides: np.ndarray,
        site_poles: np.ndarray,
        counts: np.ndarray,
        maxes: np.ndarray,
        overflow: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    ):
        self.offsets = offsets
        self.strides = strides
        self.site_poles = site_poles
        self.counts = counts
        self.maxes = maxes
        self.overflow = {} if overflow is None else overflow

    @classmethod
    def empty(cls) -> _GraphDegrees:
        return cls(
            np.zeros((len(SITE_ORDER), 0), dtype=np.int64),
            np.zeros((len(SITE_ORDER), 0), dtype=np.int64),
            np.ones(len(SITE_ORDER), dtype=np.int8),
            np.empty((5, 0), dtype=np.int32),
            np.empty((4, 0), dtype=np.float32),
        )

    def lookup(
        self,
        site_code: int,
        layer: int,
        units: np.ndarray,
        poles: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(units)
        if n == 0 or (self.counts.shape[1] == 0 and not self.overflow):
            return np.zeros((n, 5), dtype=np.int32), np.zeros((n, 4), dtype=np.float32)
        if 0 <= layer < self.strides.shape[1] and self.strides[site_code, layer] > 0:
            stride = int(self.strides[site_code, layer])
            off = int(self.offsets[site_code, layer])
            np_s = int(self.site_poles[site_code])
            p_idx = (poles < 0).astype(np.int64)
            u64 = units.astype(np.int64)
            ok = (u64 >= 0) & (u64 < stride) & (p_idx < np_s)
            if ok.all():
                ids = off + p_idx * stride + u64
                return self.counts[:, ids].T, self.maxes[:, ids].T
            counts = np.zeros((n, 5), dtype=np.int32)
            maxes = np.zeros((n, 4), dtype=np.float32)
            if ok.any():
                ids = off + p_idx[ok] * stride + u64[ok]
                counts[ok] = self.counts[:, ids].T
                maxes[ok] = self.maxes[:, ids].T
            if self.overflow and (~ok).any():
                miss_i = np.flatnonzero(~ok)
                ly_arr = np.full(len(miss_i), layer, dtype=np.int16)
                pks = _pack_unit(site_code, ly_arr, units[miss_i], poles[miss_i])
                for pos_i, pk in zip(miss_i.tolist(), pks.tolist()):
                    got = self.overflow.get(pk)
                    if got is not None:
                        counts[pos_i] = got[0]
                        maxes[pos_i] = got[1]
            return counts, maxes
        counts = np.zeros((n, 5), dtype=np.int32)
        maxes = np.zeros((n, 4), dtype=np.float32)
        if self.overflow:
            ly_arr = np.full(n, layer, dtype=np.int16)
            pks = _pack_unit(site_code, ly_arr, units, poles)
            for pos_i, pk in enumerate(pks.tolist()):
                got = self.overflow.get(pk)
                if got is not None:
                    counts[pos_i] = got[0]
                    maxes[pos_i] = got[1]
        return counts, maxes


def _build_unit_layout(model: str, files: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute dense unit-ID layout ``(offsets[7, L], strides[7, L], site_poles[7], n_units)`` for O(1) indexing."""
    geo = geometry.layout(model)
    L = len(geo)
    try:
        n_poles_mlp = geometry.n_poles(model)
    except Exception:
        n_poles_mlp = 2
    site_poles = np.array([1, 1, 2, n_poles_mlp, 2, 2, 2], dtype=np.int8)

    max_layer = L - 1
    max_unit_footer = 0
    for p in files:
        pf = pq.ParquetFile(p)
        meta = pf.metadata
        if meta.num_rows == 0:
            continue
        sch = pf.schema_arrow
        sl_i = sch.get_field_index("src_layer")
        dl_i = sch.get_field_index("dst_layer")
        su_i = sch.get_field_index("src_unit")
        du_i = sch.get_field_index("dst_unit")
        for rg in range(meta.num_row_groups):
            rgm = meta.row_group(rg)
            for ci in (sl_i, dl_i):
                st = rgm.column(ci).statistics
                if st is not None and st.has_min_max and st.max is not None and int(st.max) > max_layer:
                    max_layer = int(st.max)
            for ci in (su_i, du_i):
                st = rgm.column(ci).statistics
                if st is not None and st.has_min_max and st.max is not None and int(st.max) > max_unit_footer:
                    max_unit_footer = int(st.max)

    L_eff = max(L, max_layer + 1)
    strides = np.zeros((len(SITE_ORDER), L_eff), dtype=np.int64)

    ov_set = set(ov_neurons.layers(model))
    qk_set = set(qk_neurons.layers(model))
    kq_set = set(kq_neurons.layers(model))
    for l, g in enumerate(geo):
        strides[SITE_CODE["head"], l] = g.q_heads
        if l in ov_set:
            strides[SITE_CODE["ov"], l] = g.q_heads * g.head_dim
        if l in qk_set:
            strides[SITE_CODE["qk"], l] = g.kv_heads * g.kd
        if l in kq_set:
            strides[SITE_CODE["k"], l] = g.kv_heads * g.kd
            strides[SITE_CODE["q"], l] = (g.kv_heads if g.deltanet else g.q_heads) * g.kd

    mlp_w = 0
    try:
        from neuron_lens.models import experts as _experts
        mlp_w = int(_experts.width(model))
    except Exception:
        pass
    if mlp_w <= 0:
        try:
            mlp_w = int(getattr(registry.text_config(model), "intermediate_size", 0) or 0)
        except Exception:
            pass
    if mlp_w <= 0:
        for l in range(L_eff):
            ap = neuron_table("acts", l, model, "mlp")
            if ap.exists():
                mlp_w = max(mlp_w, int(pq.ParquetFile(ap).metadata.num_rows) // max(1, n_poles_mlp))
    if mlp_w <= 0 and max_unit_footer > 0:
        mlp_w = max_unit_footer + 1
    strides[SITE_CODE["mlp"], :] = mlp_w

    n_exp = 0
    try:
        n_exp = int(getattr(registry.text_config(model), "num_experts", 0) or 0)
    except Exception:
        pass
    ep = expert_table("acts", model)
    if ep.exists():
        et = pq.read_table(ep, columns=["unit"])
        if et.num_rows > 0:
            n_exp = max(n_exp, int(et.column("unit").to_numpy(zero_copy_only=False).max()) + 1)
    if n_exp > 0:
        strides[SITE_CODE["expert"], :] = n_exp

    offsets = np.zeros_like(strides)
    cur = 0
    for sc in range(len(SITE_ORDER)):
        np_s = int(site_poles[sc])
        for l in range(L_eff):
            w = int(strides[sc, l])
            offsets[sc, l] = cur
            cur += np_s * w
    return offsets, strides, site_poles, cur


def _add_bincount(dst: np.ndarray, idx: np.ndarray) -> None:
    """Accumulate ``bincount(idx)`` into contiguous 1D ``int32`` array ``dst`` touching only ``[min(idx)..max(idx)]``."""
    if len(idx) == 0:
        return
    lo = int(idx.min())
    hi = int(idx.max()) + 1
    bc = np.bincount(idx - lo, minlength=hi - lo)
    np.add(dst[lo:hi], bc, out=dst[lo:hi], casting="unsafe")


def _accum_overflow(
    overflow: dict[int, tuple[np.ndarray, np.ndarray]],
    pks: np.ndarray,
    cnt_col: int,
    max_col: int | None,
    vals: np.ndarray | None,
) -> None:
    if len(pks) == 0:
        return
    for i, pk in enumerate(pks.tolist()):
        entry = overflow.get(pk)
        if entry is None:
            c = np.zeros(5, dtype=np.int32)
            m = np.zeros(4, dtype=np.float32)
            overflow[pk] = (c, m)
        else:
            c, m = entry
        c[cnt_col] += 1
        if max_col is not None and vals is not None:
            v = float(vals[i])
            if v > m[max_col]:
                m[max_col] = v


def _graph_degrees(model: str) -> _GraphDegrees:
    """O(1) dense unit-ID pass over ``graph/*.parquet`` computing per-unit degree & reverse-hubness statistics:
    ``deg_in_weight, deg_out_weight, hub_weight_out, deg_in_ctx, hub_ctx_out, max_push_in, max_push_out,
    max_share_in, max_share_out``.

    ``weight`` and ``bilinear_M`` both contribute to weight degree / push stats. ``deg_in_ctx`` and ``max_share_in``
    cover ``context_driven`` + ``context_through`` (edges with ``rank_in``), excluding out-only ``context_feed`` edges
    whose ``value`` is a share of ``src``'s squared output norm rather than ``dst``'s activation. ``hub_ctx_out`` and
    ``max_share_out`` cover ``context_driven`` + ``context_through`` + ``context_feed`` so ``qk``, ``k``, and ``q``
    units get accurate non-zero outgoing context stats."""
    gdir = graph.graph_dir(model)
    if not gdir.is_dir():
        return _GraphDegrees.empty()
    files = sorted(gdir.glob("*.parquet"))
    if not files:
        return _GraphDegrees.empty()
    coalesced_layers: set[int] = set()
    shard_layers: set[int] = set()
    for p in files:
        stem = p.stem
        if stem.startswith("L") and stem[1:].isdigit():
            coalesced_layers.add(int(stem[1:]))
        elif "_L" in stem and stem.rsplit("_L", 1)[1].isdigit():
            shard_layers.add(int(stem.rsplit("_L", 1)[1]))
    overlap = sorted(coalesced_layers & shard_layers)
    if overlap:
        sample = ", ".join(f"L{l:02d}" for l in overlap[:8])
        more = f" (+{len(overlap) - 8} more)" if len(overlap) > 8 else ""
        raise RuntimeError(
            f"graph directory {gdir} contains both coalesced L*.parquet and uncoalesced stage shards "
            f"for destination layer(s) {sample}{more}; coalesce the graph first (run graph.coalesce / "
            f"index.py without --skip-coalesce) to avoid double-counting edges."
        )

    offsets, strides, site_poles, n_units = _build_unit_layout(model, files)
    L_eff = strides.shape[1]
    cols = [
        "src_site", "src_layer", "src_unit", "src_pole",
        "dst_site", "dst_layer", "dst_unit", "dst_pole",
        "mechanism", "value", "rank_in", "rank_out",
    ]

    # Cap concurrent worker buffers so peak scratch stays bounded (~1.5 GiB even on 35B MoE).
    bytes_per_buf = max(1, n_units * (5 * 4 + 4 * 4))
    n_workers = min(8, os.cpu_count() or 4, len(files), max(1, (1536 << 20) // bytes_per_buf))
    buffers: list[tuple[np.ndarray, np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]] = [
        (np.zeros((5, n_units), dtype=np.int32), np.zeros((4, n_units), dtype=np.float32), {})
        for _ in range(n_workers)
    ]
    buf_pool: queue.SimpleQueue[int] = queue.SimpleQueue()
    for bi in range(n_workers):
        buf_pool.put(bi)

    def _process_file(p: Path) -> None:
        bi = buf_pool.get()
        try:
            w_counts, w_maxes, w_over = buffers[bi]
            pf = pq.ParquetFile(p)
            if pf.metadata.num_rows == 0:
                return
            for batch in pf.iter_batches(batch_size=1_048_576, columns=cols):
                if batch.num_rows == 0:
                    continue
                mech = _encode_str_array(batch.column("mechanism"), _MECH_CODE)
                keep = mech >= 0
                if not keep.any():
                    continue
                ss = _encode_str_array(batch.column("src_site"), SITE_CODE)
                ds = _encode_str_array(batch.column("dst_site"), SITE_CODE)
                keep &= (ss >= 0) & (ds >= 0)
                if not keep.any():
                    continue

                if not keep.all():
                    idx = np.flatnonzero(keep)
                    mech = mech[idx]
                    ss = ss[idx]
                    ds = ds[idx]
                    sl = batch.column("src_layer").to_numpy(zero_copy_only=False)[idx]
                    su = batch.column("src_unit").to_numpy(zero_copy_only=False)[idx]
                    sp = batch.column("src_pole").to_numpy(zero_copy_only=False)[idx]
                    dl = batch.column("dst_layer").to_numpy(zero_copy_only=False)[idx]
                    du = batch.column("dst_unit").to_numpy(zero_copy_only=False)[idx]
                    dp = batch.column("dst_pole").to_numpy(zero_copy_only=False)[idx]
                    raw_v = batch.column("value").to_numpy(zero_copy_only=False)[idx]
                    has_ri = _valid_rank_mask(batch.column("rank_in"))[idx]
                    has_ro = _valid_rank_mask(batch.column("rank_out"))[idx]
                else:
                    sl = batch.column("src_layer").to_numpy(zero_copy_only=False)
                    su = batch.column("src_unit").to_numpy(zero_copy_only=False)
                    sp = batch.column("src_pole").to_numpy(zero_copy_only=False)
                    dl = batch.column("dst_layer").to_numpy(zero_copy_only=False)
                    du = batch.column("dst_unit").to_numpy(zero_copy_only=False)
                    dp = batch.column("dst_pole").to_numpy(zero_copy_only=False)
                    raw_v = batch.column("value").to_numpy(zero_copy_only=False)
                    has_ri = _valid_rank_mask(batch.column("rank_in"))
                    has_ro = _valid_rank_mask(batch.column("rank_out"))

                val = np.abs(raw_v.astype(np.float32, copy=False))
                val = np.where(np.isfinite(val), val, np.float32(0.0))

                sp_idx = (sp < 0).astype(np.int64)
                dp_idx = (dp < 0).astype(np.int64)
                sl64 = sl.astype(np.int64)
                dl64 = dl.astype(np.int64)
                su64 = su.astype(np.int64)
                du64 = du.astype(np.int64)

                s_in = (sl64 >= 0) & (sl64 < L_eff) & (su64 >= 0) & (sp_idx < site_poles[ss])
                if s_in.any():
                    s_in[s_in] &= su64[s_in] < strides[ss[s_in], sl64[s_in]]
                d_in = (dl64 >= 0) & (dl64 < L_eff) & (du64 >= 0) & (dp_idx < site_poles[ds])
                if d_in.any():
                    d_in[d_in] &= du64[d_in] < strides[ds[d_in], dl64[d_in]]

                all_dense = bool(s_in.all() and d_in.all())
                if all_dense:
                    s_id = offsets[ss, sl64] + sp_idx * strides[ss, sl64] + su64
                    d_id = offsets[ds, dl64] + dp_idx * strides[ds, dl64] + du64
                else:
                    s_id = np.full(len(ss), -1, dtype=np.int64)
                    d_id = np.full(len(ds), -1, dtype=np.int64)
                    if s_in.any():
                        s_id[s_in] = offsets[ss[s_in], sl64[s_in]] + sp_idx[s_in] * strides[ss[s_in], sl64[s_in]] + su64[s_in]
                    if d_in.any():
                        d_id[d_in] = offsets[ds[d_in], dl64[d_in]] + dp_idx[d_in] * strides[ds[d_in], dl64[d_in]] + du64[d_in]

                is_w = mech == 0
                is_c = mech > 0
                w_in = is_w & has_ri
                w_out = is_w & has_ro
                c_in = is_c & has_ri
                c_out = is_c & (has_ri | has_ro)

                def _apply(mask: np.ndarray, is_src: bool, cnt_col: int, max_col: int | None) -> None:
                    if not mask.any():
                        return
                    if all_dense:
                        ids = s_id[mask] if is_src else d_id[mask]
                        _add_bincount(w_counts[cnt_col], ids)
                        if max_col is not None:
                            np.maximum.at(w_maxes[max_col], ids, val[mask])
                        return
                    in_ok = mask & (s_in if is_src else d_in)
                    if in_ok.any():
                        ids = s_id[in_ok] if is_src else d_id[in_ok]
                        _add_bincount(w_counts[cnt_col], ids)
                        if max_col is not None:
                            np.maximum.at(w_maxes[max_col], ids, val[in_ok])
                    oob = mask & ~(s_in if is_src else d_in)
                    if oob.any():
                        pks = (_pack_unit(ss[oob], sl[oob], su[oob], sp[oob]) if is_src
                               else _pack_unit(ds[oob], dl[oob], du[oob], dp[oob]))
                        _accum_overflow(w_over, pks, cnt_col, max_col, val[oob] if max_col is not None else None)

                _apply(w_in, False, 0, 0)
                _apply(w_in, True, 2, None)
                _apply(w_out, True, 1, 1)
                _apply(c_in, False, 3, 2)
                _apply(c_out, True, 4, 3)
        finally:
            buf_pool.put(bi)

    if n_workers == 1:
        for p in files:
            _process_file(p)
    else:
        # Largest files first (LPT) so heavy late layers start immediately.
        files_lpt = sorted(files, key=lambda p: p.stat().st_size, reverse=True)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_process_file, p) for p in files_lpt]
            for fut in futs:
                fut.result()

    counts, maxes, overflow = buffers[0]
    for c_i, m_i, o_i in buffers[1:]:
        counts += c_i
        np.maximum(maxes, m_i, out=maxes)
        for pk, (oc, om) in o_i.items():
            prev = overflow.get(pk)
            if prev is None:
                overflow[pk] = (oc, om)
            else:
                prev[0] += oc
                np.maximum(prev[1], om, out=prev[1])
    return _GraphDegrees(offsets, strides, site_poles, counts, maxes, overflow)


# ---------------------------------------------------------------- Arrow helpers for streaming units.parquet

class _AtomicParquetStream:
    """Buffered atomic ``pq.ParquetWriter`` with zstd level 3 and ``BYTE_STREAM_SPLIT`` on float columns."""

    def __init__(self, path: Path, schema: pa.Schema, *, row_group_size: int = INDEX_ROW_GROUP_SIZE):
        self.path = path
        self.schema = schema
        self.row_group_size = row_group_size
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        float_cols, other_cols = _parquet_leaf_paths(schema)
        self._writer = pq.ParquetWriter(
            self.tmp, schema,
            compression="zstd", compression_level=3,
            use_dictionary=other_cols if other_cols else False,
            use_byte_stream_split=float_cols if float_cols else False,
        )
        self._buf: list[pa.Table] = []
        self._buf_rows = 0
        self.num_rows = 0

    def write(self, tab: pa.Table) -> None:
        if tab.num_rows == 0:
            return
        self._buf.append(tab)
        self._buf_rows += tab.num_rows
        self.num_rows += tab.num_rows
        if self._buf_rows >= self.row_group_size:
            self._flush()

    def _flush(self) -> None:
        if not self._buf:
            return
        merged = pa.concat_tables(self._buf) if len(self._buf) > 1 else self._buf[0]
        self._writer.write_table(merged, row_group_size=self.row_group_size)
        self._buf.clear()
        self._buf_rows = 0

    def close(self) -> None:
        self._flush()
        if self.num_rows == 0:
            empty = pa.table({f.name: pa.array([], type=f.type) for f in self.schema}, schema=self.schema)
            self._writer.write_table(empty)
        self._writer.close()
        os.replace(self.tmp, self.path)

    def abort(self) -> None:
        try:
            self._writer.close()
        finally:
            self.tmp.unlink(missing_ok=True)


def _read_opt_table(path: Path, want: list[str], *, side: str | None = None) -> pa.Table | None:
    if not path.exists():
        return None
    avail = set(pq.read_schema(path).names)
    cols = [c for c in want if c in avail]
    if side is not None and "side" in avail and "side" not in cols:
        cols.append("side")
    if not cols:
        return None
    tab = pq.read_table(path, columns=cols)
    if side is not None and "side" in tab.column_names:
        tab = tab.filter(pc.equal(tab.column("side"), side))
    return tab


def _str_col(tab: pa.Table | None, name: str, n: int) -> pa.Array:
    if tab is None or name not in tab.column_names:
        return pa.array([""] * n, pa.string())
    arr = tab.column(name).combine_chunks()
    if arr.type != pa.string():
        arr = pc.cast(arr, pa.string())
    return arr.fill_null("") if arr.null_count else arr


def _f32_col(tab: pa.Table | None, name: str, n: int, default: float = float("nan")) -> np.ndarray:
    if tab is None or name not in tab.column_names:
        return np.full(n, default, dtype=np.float32)
    arr = tab.column(name).combine_chunks()
    if arr.null_count:
        arr = arr.fill_null(default)
    return arr.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)


def _i32_col(tab: pa.Table | None, name: str, n: int, default: int = -1) -> np.ndarray:
    if tab is None or name not in tab.column_names:
        return np.full(n, default, dtype=np.int32)
    arr = tab.column(name).combine_chunks()
    if arr.null_count:
        arr = arr.fill_null(default)
    return arr.to_numpy(zero_copy_only=False).astype(np.int32, copy=False)


def _i16_col(tab: pa.Table | None, name: str, n: int, default: int = -1) -> np.ndarray:
    if tab is None or name not in tab.column_names:
        return np.full(n, default, dtype=np.int16)
    arr = tab.column(name).combine_chunks()
    if arr.null_count:
        arr = arr.fill_null(default)
    return arr.to_numpy(zero_copy_only=False).astype(np.int16, copy=False)


def _bool_col(tab: pa.Table | None, name: str, n: int, default: bool = True) -> np.ndarray:
    if tab is None or name not in tab.column_names:
        return np.full(n, default, dtype=bool)
    arr = tab.column(name).combine_chunks()
    if arr.null_count:
        arr = arr.fill_null(default)
    return arr.to_numpy(zero_copy_only=False).astype(bool, copy=False)


def _coalesce_str(primary: pa.Array, fallback: pa.Array) -> pa.Array:
    """Elementwise ``primary if primary != "" else fallback`` in PyArrow."""
    return pc.if_else(pc.greater(pc.utf8_length(primary), 0), primary, fallback)


def _nanmean_confs(tab: pa.Table | None, names: tuple[str, ...], n: int) -> np.ndarray:
    total = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.int32)
    if tab is not None:
        for name in names:
            if name in tab.column_names:
                v = _f32_col(tab, name, n).astype(np.float64, copy=False)
                ok = np.isfinite(v)
                if ok.any():
                    total[ok] += v[ok]
                    cnt[ok] += 1
    out = np.full(n, np.nan, dtype=np.float32)
    has = cnt > 0
    if has.any():
        out[has] = (total[has] / cnt[has]).astype(np.float32)
    return out


def _align_to_keys(
    opt_tab: pa.Table | None,
    target_layer: np.ndarray,
    target_unit: np.ndarray,
) -> pa.Table | None:
    """Align a multi-layer table (``heads`` / ``experts``) to ``(target_layer, target_unit)`` rows."""
    if opt_tab is None or opt_tab.num_rows == 0:
        return None
    if opt_tab.num_rows == len(target_unit) and "layer" in opt_tab.column_names and "unit" in opt_tab.column_names:
        ol = opt_tab.column("layer").to_numpy(zero_copy_only=False)
        ou = opt_tab.column("unit").to_numpy(zero_copy_only=False)
        if np.array_equal(ol, target_layer) and np.array_equal(ou, target_unit):
            return opt_tab
    if "layer" not in opt_tab.column_names or "unit" not in opt_tab.column_names:
        return opt_tab if opt_tab.num_rows == len(target_unit) else None
    ol = opt_tab.column("layer").to_numpy(zero_copy_only=False).astype(np.int64)
    ou = opt_tab.column("unit").to_numpy(zero_copy_only=False).astype(np.int64)
    okey = (ol << 32) | (ou & np.int64(0xFFFFFFFF))
    order = np.argsort(okey, kind="mergesort")
    okey_s = okey[order]
    tkey = (target_layer.astype(np.int64) << 32) | (target_unit.astype(np.int64) & np.int64(0xFFFFFFFF))
    pos = np.searchsorted(okey_s, tkey)
    clamped = np.minimum(pos, len(okey_s) - 1)
    hit = (pos < len(okey_s)) & (okey_s[clamped] == tkey)
    idx = np.where(hit, order[clamped], 0)
    mask = ~hit
    take_idx = pa.array(idx, type=pa.int64(), mask=mask if mask.any() else None)
    return opt_tab.take(take_idx)


def _neuron_display_ids(site: str, layer: int, units: np.ndarray, poles: np.ndarray) -> pa.Array:
    prefix = f"L{layer} {UNIT[site]}"
    u_str = pc.cast(pa.array(units, pa.int32()), pa.string())
    p_str = pc.if_else(pa.array(poles > 0, pa.bool_()), " +", " −")
    return pc.binary_join_element_wise(prefix, u_str, p_str, "")


def _assemble_units_batch(
    *,
    unit_id: pa.Array,
    site: str,
    layer: int,
    units: np.ndarray,
    poles: np.ndarray,
    depth_band: str,
    plan_in_str: pa.Array,
    plan_out_str: pa.Array,
    label_in: pa.Array,
    label_out: pa.Array,
    peak_tokens: pa.Array,
    drivers_str: pa.Array,
    act_top: np.ndarray,
    rate: np.ndarray,
    silent: np.ndarray,
    act_max: np.ndarray,
    cur_mode: np.ndarray,
    next_mode: np.ndarray,
    src_mode: np.ndarray,
    in_S_str: pa.Array,
    in_R_str: pa.Array,
    out_R_str: pa.Array,
    out_S_str: pa.Array,
    aux_str: pa.Array,
    peak_ngrams: pa.Array,
    ngram_lift: np.ndarray,
    label_aux: pa.Array,
    label_conf: np.ndarray,
    labelled_on: pa.Array,
    live: np.ndarray,
    w_norm: np.ndarray,
    head: np.ndarray,
    channel: np.ndarray,
    kv_head: np.ndarray,
    parent_unit: np.ndarray,
    parent_status: pa.Array,
    child_unit: np.ndarray,
    child_status: pa.Array,
    deg: _GraphDegrees,
) -> pa.Table:
    n = len(units)
    ly_arr = np.full(n, layer, dtype=np.int16)
    d_cnt, d_max = deg.lookup(SITE_CODE[site], layer, units, poles)

    tab = pa.table({
        "unit_id": unit_id,
        "site": pa.array([site] * n, pa.string()),
        "layer": pa.array(ly_arr, pa.int16()),
        "unit": pa.array(units.astype(np.int32, copy=False), pa.int32()),
        "pole": pa.array(poles.astype(np.int8, copy=False), pa.int8()),
        "depth_band": pa.array([depth_band] * n, pa.string()),
        "plan_in_str": plan_in_str,
        "plan_out_str": plan_out_str,
        "label_in": label_in,
        "label_out": label_out,
        "peak_tokens": peak_tokens,
        "drivers_str": drivers_str,
        "act_top": pa.array(act_top.astype(np.float32, copy=False), pa.float32()),
        "rate": pa.array(rate.astype(np.float32, copy=False), pa.float32()),
        "silent": pa.array(silent.astype(bool, copy=False), pa.bool_()),
        "act_max": pa.array(act_max.astype(np.float32, copy=False), pa.float32()),
        "cur_mode": pa.array(cur_mode.astype(np.float32, copy=False), pa.float32()),
        "next_mode": pa.array(next_mode.astype(np.float32, copy=False), pa.float32()),
        "src_mode": pa.array(src_mode.astype(np.float32, copy=False), pa.float32()),
        "in_S_str": in_S_str,
        "in_R_str": in_R_str,
        "out_R_str": out_R_str,
        "out_S_str": out_S_str,
        "aux_str": aux_str,
        "peak_ngrams": peak_ngrams,
        "ngram_lift": pa.array(ngram_lift.astype(np.float32, copy=False), pa.float32()),
        "label_aux": label_aux,
        "label_conf": pa.array(label_conf.astype(np.float32, copy=False), pa.float32()),
        "labelled_on": labelled_on,
        "live": pa.array(live.astype(bool, copy=False), pa.bool_()),
        "w_norm": pa.array(w_norm.astype(np.float32, copy=False), pa.float32()),
        "head": pa.array(head.astype(np.int16, copy=False), pa.int16()),
        "channel": pa.array(channel.astype(np.int16, copy=False), pa.int16()),
        "kv_head": pa.array(kv_head.astype(np.int16, copy=False), pa.int16()),
        "parent_unit": pa.array(parent_unit.astype(np.int32, copy=False), pa.int32()),
        "parent_status": parent_status,
        "child_unit": pa.array(child_unit.astype(np.int32, copy=False), pa.int32()),
        "child_status": child_status,
        "deg_in_weight": pa.array(d_cnt[:, 0], pa.int32()),
        "deg_out_weight": pa.array(d_cnt[:, 1], pa.int32()),
        "hub_weight_out": pa.array(d_cnt[:, 2], pa.int32()),
        "deg_in_ctx": pa.array(d_cnt[:, 3], pa.int32()),
        "hub_ctx_out": pa.array(d_cnt[:, 4], pa.int32()),
        "max_push_in": pa.array(d_max[:, 0], pa.float32()),
        "max_push_out": pa.array(d_max[:, 1], pa.float32()),
        "max_share_in": pa.array(d_max[:, 2], pa.float32()),
        "max_share_out": pa.array(d_max[:, 3], pa.float32()),
    }, schema=UNITS_SCHEMA)

    # Sort within this single-layer batch by (unit asc, pole asc).
    if n > 1:
        order = np.lexsort((poles, units))
        if not np.array_equal(order, np.arange(n)):
            tab = tab.take(pa.array(order, pa.int64()))
    return tab


def build_units_index(model: str = MODEL) -> Path:
    """Stream-build ``<model>/units.parquet`` across all present sites in canonical ``(site, layer, unit, pole)`` order."""
    t0 = time.perf_counter()
    geo = geometry.layout(model)
    L = len(geo)
    band_of = [""] * L
    for role, (lo, hi) in plans.depth_bands(model).items():
        for l in range(max(0, lo), min(L, hi + 1)):
            band_of[l] = role
    plan = plans.plan(model)
    deg = _graph_degrees(model)

    out_path = catalog_dir(model) / "units.parquet"
    writer = _AtomicParquetStream(out_path, UNITS_SCHEMA, row_group_size=INDEX_ROW_GROUP_SIZE)
    try:
        # Emit sites in strict alphabetical SITE_ORDER: expert, head, k, mlp, ov, q, qk
        # 1. expert
        ep = expert_table("acts", model)
        if ep.exists():
            ea = _read_opt_table(ep, ["layer", "unit", "act_top", "act_max", "rate", "cur_mode", "next_mode", "peak_tokens"])
            if ea is not None and ea.num_rows > 0:
                el_all = ea.column("layer").to_numpy(zero_copy_only=False)
                eu_all = ea.column("unit").to_numpy(zero_copy_only=False)
                er = _align_to_keys(_read_opt_table(expert_table("reads", model),
                                                    ["layer", "unit", "router_S_str", "router_S_z_str",
                                                     "router_R_str", "ov_R_str", "ov_S_str"]),
                                    el_all, eu_all)
                ed = _align_to_keys(_read_opt_table(expert_table("drivers", model), ["layer", "unit", "drivers_str"]),
                                    el_all, eu_all)
                elb = _align_to_keys(_read_opt_table(expert_table("labels", model),
                                                     ["layer", "unit", "fires", "routed", "writes",
                                                      "fires_conf", "routed_conf", "writes_conf", "labelled_on"]),
                                     el_all, eu_all)
                for l in sorted(int(x) for x in np.unique(el_all)):
                    idx = pa.array(np.flatnonzero(el_all == l), pa.int64())
                    n = len(idx)
                    a_l = ea.take(idx)
                    r_l = er.take(idx) if er is not None else None
                    d_l = ed.take(idx) if ed is not None else None
                    lb_l = elb.take(idx) if elb is not None else None
                    units = a_l.column("unit").to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
                    poles = np.zeros(n, dtype=np.int8)
                    at = _f32_col(a_l, "act_top", n)
                    silent = np.isnan(at) | (at <= 0)
                    r_s_raw = _str_col(r_l, "router_S_str", n)
                    r_s = (_coalesce_str(_str_col(r_l, "router_S_z_str", n), r_s_raw)
                           if (plan and plan.s_read == "read_S_z") else r_s_raw)
                    r_r = _str_col(r_l, "router_R_str", n)
                    ov_r = _str_col(r_l, "ov_R_str", n)
                    ov_s = _str_col(r_l, "ov_S_str", n)
                    if plan:
                        pin = r_s if l <= plan.s_last else _coalesce_str(r_r, r_s)
                    else:
                        pin = _coalesce_str(r_s, r_r) if l == 0 else _coalesce_str(r_r, r_s)
                    pout = ov_s if plans.head_ov_read(model, l, plan) == "ov_S" else ov_r
                    empty_s = pa.array([""] * n, pa.string())
                    nan_f = np.full(n, np.nan, dtype=np.float32)
                    neg1_16 = np.full(n, -1, dtype=np.int16)
                    neg1_32 = np.full(n, -1, dtype=np.int32)
                    writer.write(_assemble_units_batch(
                        unit_id=pa.array([geometry.expert_id(l, int(u)) for u in units], pa.string()),
                        site="expert", layer=l, units=units, poles=poles, depth_band=band_of[l],
                        plan_in_str=pin, plan_out_str=pout,
                        label_in=_str_col(lb_l, "fires", n), label_out=_str_col(lb_l, "writes", n),
                        peak_tokens=_str_col(a_l, "peak_tokens", n), drivers_str=_str_col(d_l, "drivers_str", n),
                        act_top=at, rate=_f32_col(a_l, "rate", n), silent=silent,
                        act_max=_f32_col(a_l, "act_max", n), cur_mode=_f32_col(a_l, "cur_mode", n),
                        next_mode=_f32_col(a_l, "next_mode", n), src_mode=nan_f,
                        in_S_str=r_s, in_R_str=r_r, out_R_str=ov_r, out_S_str=ov_s, aux_str=empty_s,
                        peak_ngrams=empty_s, ngram_lift=nan_f,
                        label_aux=_str_col(lb_l, "routed", n),
                        label_conf=_nanmean_confs(lb_l, ("fires_conf", "routed_conf", "writes_conf"), n),
                        labelled_on=_str_col(lb_l, "labelled_on", n),
                        live=np.ones(n, dtype=bool), w_norm=nan_f, head=neg1_16, channel=neg1_16, kv_head=neg1_16,
                        parent_unit=neg1_32, parent_status=empty_s, child_unit=neg1_32, child_status=empty_s,
                        deg=deg,
                    ))

        # 2. head
        hp = head_table("acts", model)
        if hp.exists():
            ha = _read_opt_table(hp, ["layer", "unit", "kv_head", "act_top", "act_max", "rate",
                                      "cur_mode", "src_mode", "peak_tokens"])
            if ha is not None and ha.num_rows > 0:
                hl_all = ha.column("layer").to_numpy(zero_copy_only=False)
                hu_all = ha.column("unit").to_numpy(zero_copy_only=False)
                hr = _align_to_keys(_read_opt_table(head_table("reads", model),
                                                    ["layer", "unit", "qk_S_str", "qk_self_R_str", "ov_R_str", "ov_S_str"]),
                                    hl_all, hu_all)
                hd = _align_to_keys(_read_opt_table(head_table("drivers", model), ["layer", "unit", "drivers_str"]),
                                    hl_all, hu_all)
                hlb = _align_to_keys(_read_opt_table(head_table("labels", model),
                                                     ["layer", "unit", "fires", "attends", "writes",
                                                      "fires_conf", "attends_conf", "writes_conf", "labelled_on"]),
                                     hl_all, hu_all)
                for l in sorted(int(x) for x in np.unique(hl_all)):
                    idx = pa.array(np.flatnonzero(hl_all == l), pa.int64())
                    n = len(idx)
                    a_l = ha.take(idx)
                    r_l = hr.take(idx) if hr is not None else None
                    d_l = hd.take(idx) if hd is not None else None
                    lb_l = hlb.take(idx) if hlb is not None else None
                    units = a_l.column("unit").to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
                    poles = np.zeros(n, dtype=np.int8)
                    at = _f32_col(a_l, "act_top", n)
                    silent = np.isnan(at) | (at <= 0)
                    qk_s = _str_col(r_l, "qk_S_str", n)
                    qk_r = _str_col(r_l, "qk_self_R_str", n)
                    ov_r = _str_col(r_l, "ov_R_str", n)
                    ov_s = _str_col(r_l, "ov_S_str", n)
                    pout = ov_s if plans.head_ov_read(model, l, plan) == "ov_S" else ov_r
                    empty_s = pa.array([""] * n, pa.string())
                    nan_f = np.full(n, np.nan, dtype=np.float32)
                    neg1_16 = np.full(n, -1, dtype=np.int16)
                    neg1_32 = np.full(n, -1, dtype=np.int32)
                    writer.write(_assemble_units_batch(
                        unit_id=pa.array([geometry.head_id(model, l, int(u)) for u in units], pa.string()),
                        site="head", layer=l, units=units, poles=poles, depth_band=band_of[l],
                        plan_in_str=qk_s, plan_out_str=pout,
                        label_in=_str_col(lb_l, "fires", n), label_out=_str_col(lb_l, "writes", n),
                        peak_tokens=_str_col(a_l, "peak_tokens", n), drivers_str=_str_col(d_l, "drivers_str", n),
                        act_top=at, rate=_f32_col(a_l, "rate", n), silent=silent,
                        act_max=_f32_col(a_l, "act_max", n), cur_mode=_f32_col(a_l, "cur_mode", n),
                        next_mode=nan_f, src_mode=_f32_col(a_l, "src_mode", n),
                        in_S_str=qk_s, in_R_str=qk_r, out_R_str=ov_r, out_S_str=ov_s, aux_str=empty_s,
                        peak_ngrams=empty_s, ngram_lift=nan_f,
                        label_aux=_str_col(lb_l, "attends", n),
                        label_conf=_nanmean_confs(lb_l, ("fires_conf", "attends_conf", "writes_conf"), n),
                        labelled_on=_str_col(lb_l, "labelled_on", n),
                        live=np.ones(n, dtype=bool), w_norm=nan_f,
                        head=units.astype(np.int16), channel=neg1_16, kv_head=_i16_col(a_l, "kv_head", n),
                        parent_unit=neg1_32, parent_status=empty_s, child_unit=neg1_32, child_status=empty_s,
                        deg=deg,
                    ))

        # 3..6. Per-layer neuron sites in alphabetical order: k, mlp, ov, q
        per_layer_sites = (
            ("k", sorted(kq_neurons.layers(model))),
            ("mlp", list(range(L))),
            ("ov", sorted(ov_neurons.layers(model))),
            ("q", sorted(kq_neurons.layers(model))),
        )
        for site, layers in per_layer_sites:
            for l in layers:
                ap = neuron_table("acts", l, model, site)
                if not ap.exists():
                    continue
                acts = _read_opt_table(ap, ["unit", "pole", "head", "channel", "act_top", "act_max", "rate",
                                            "cur_mode", "next_mode", "peak_tokens", "peak_ngrams", "ngram_lift"])
                if acts is None or acts.num_rows == 0:
                    continue
                n = acts.num_rows
                units = acts.column("unit").to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
                poles = acts.column("pole").to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
                at = _f32_col(acts, "act_top", n)
                sf = silent_floor(at, l, model, site)
                silent = np.isnan(at) | (at <= 0) | (at < sf)

                reads = _read_opt_table(neuron_table("reads", l, model, site), [
                    "w_norm", "live", "read_S_str", "read_S_z_str", "read_R_str", "write_R_str", "write_S_str",
                    "value_S_str", "value_R_str", "gate_S_str", "gate_R_str",
                ])
                drvs = _read_opt_table(neuron_table("drivers", l, model, site), ["drivers_str"])
                firs = _read_opt_table(neuron_table("firings", l, model, site), ["write_R_str", "write_S_str"]) if site in ("k", "q") else None
                labs = _read_opt_table(neuron_table("labels", l, model, site), [
                    "fires", "attends", "writes", "matched",
                    "fires_conf", "attends_conf", "matched_conf", "writes_conf", "labelled_on",
                ])
                lin = _read_opt_table(neuron_table("lineage", l, model, site), [
                    "parent_unit", "parent_status", "child_unit", "child_status",
                ]) if site in ("mlp", "ov") else None

                empty_s = pa.array([""] * n, pa.string())
                nan_f = np.full(n, np.nan, dtype=np.float32)
                neg1_16 = np.full(n, -1, dtype=np.int16)

                if site == "mlp":
                    in_s_raw = _str_col(reads, "read_S_str", n)
                    in_s = (_coalesce_str(_str_col(reads, "read_S_z_str", n), in_s_raw)
                            if (plan and plan.s_read == "read_S_z") else in_s_raw)
                    in_r = _str_col(reads, "read_R_str", n)
                    out_r = _str_col(reads, "write_R_str", n)
                    out_s = _str_col(reads, "write_S_str", n)
                    aux_s = empty_s
                    if plan:
                        pin = in_s if l <= plan.s_last else in_r
                    else:
                        pin = _coalesce_str(in_s, in_r) if l == 0 else _coalesce_str(in_r, in_s)
                    pout = out_r
                    conf_cols = ("fires_conf", "writes_conf")
                elif site == "ov":
                    in_s = _str_col(reads, "value_S_str", n)
                    in_r = _str_col(reads, "value_R_str", n)
                    out_r = _str_col(reads, "write_R_str", n)
                    out_s = _str_col(reads, "write_S_str", n)
                    gs = _str_col(reads, "gate_S_str", n)
                    gr = _str_col(reads, "gate_R_str", n)
                    if plan:
                        ovr = plans.ov_reads(plan, l)
                        pin = in_s if ovr["value"][0] == "value_S" else in_r
                        aux_s = gs if ovr["gate"][0] == "gate_S" else gr
                    else:
                        pin = _coalesce_str(in_s, in_r) if l == 0 else _coalesce_str(in_r, in_s)
                        aux_s = _coalesce_str(gs, gr) if l == 0 else _coalesce_str(gr, gs)
                    pout = out_r
                    conf_cols = ("fires_conf", "attends_conf", "writes_conf")
                else:  # k, q
                    in_s = _str_col(reads, "read_S_str", n)
                    in_r = _str_col(reads, "read_R_str", n)
                    out_r = _str_col(firs, "write_R_str", n)
                    out_s = _str_col(firs, "write_S_str", n)
                    aux_s = empty_s
                    if plan:
                        pin = in_s if l <= plan.s_last else _coalesce_str(in_r, in_s)
                    else:
                        pin = _coalesce_str(in_s, in_r) if l == 0 else _coalesce_str(in_r, in_s)
                    pout = out_r
                    conf_cols = ("fires_conf", "attends_conf", "matched_conf", "writes_conf")

                if labs is not None and "writes" in labs.column_names:
                    l_out = _str_col(labs, "writes", n)
                elif labs is not None and "matched" in labs.column_names:
                    l_out = _str_col(labs, "matched", n)
                else:
                    l_out = empty_s

                writer.write(_assemble_units_batch(
                    unit_id=_neuron_display_ids(site, l, units, poles),
                    site=site, layer=l, units=units, poles=poles, depth_band=band_of[l],
                    plan_in_str=pin, plan_out_str=pout,
                    label_in=_str_col(labs, "fires", n), label_out=l_out,
                    peak_tokens=_str_col(acts, "peak_tokens", n), drivers_str=_str_col(drvs, "drivers_str", n),
                    act_top=at, rate=_f32_col(acts, "rate", n), silent=silent,
                    act_max=_f32_col(acts, "act_max", n), cur_mode=_f32_col(acts, "cur_mode", n),
                    next_mode=_f32_col(acts, "next_mode", n), src_mode=nan_f,
                    in_S_str=in_s, in_R_str=in_r, out_R_str=out_r, out_S_str=out_s, aux_str=aux_s,
                    peak_ngrams=_str_col(acts, "peak_ngrams", n), ngram_lift=_f32_col(acts, "ngram_lift", n),
                    label_aux=_str_col(labs, "attends", n), label_conf=_nanmean_confs(labs, conf_cols, n),
                    labelled_on=_str_col(labs, "labelled_on", n),
                    live=_bool_col(reads, "live", n, default=True), w_norm=_f32_col(reads, "w_norm", n),
                    head=_i16_col(acts, "head", n), channel=_i16_col(acts, "channel", n), kv_head=neg1_16,
                    parent_unit=_i32_col(lin, "parent_unit", n), parent_status=_str_col(lin, "parent_status", n),
                    child_unit=_i32_col(lin, "child_unit", n), child_status=_str_col(lin, "child_status", n),
                    deg=deg,
                ))

        # 7. qk (1 row per slot pole, combining k & q side previews)
        for l in sorted(qk_neurons.layers(model)):
            ap = neuron_table("acts", l, model, "qk")
            if not ap.exists():
                continue
            want_a = ["unit", "pole", "side", "head", "channel", "act_top", "act_max",
                      "rate", "cur_mode", "next_mode", "peak_tokens", "peak_ngrams", "ngram_lift"]
            atab = _read_opt_table(ap, want_a)
            if atab is None or atab.num_rows == 0:
                continue
            ak = atab.filter(pc.equal(atab.column("side"), "k"))
            aq = atab.filter(pc.equal(atab.column("side"), "q"))
            n = ak.num_rows
            if n == 0 or aq.num_rows != n:
                continue

            units = ak.column("unit").to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
            poles = ak.column("pole").to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
            at_k = _f32_col(ak, "act_top", n)
            at_q = _f32_col(aq, "act_top", n)
            sf_k = silent_floor(at_k, l, model, "qk")
            sf_q = silent_floor(at_q, l, model, "qk")
            sil_k = np.isnan(at_k) | (at_k <= 0) | (at_k < sf_k)
            sil_q = np.isnan(at_q) | (at_q <= 0) | (at_q < sf_q)
            silent = sil_k & sil_q
            act_top = np.fmax(at_k, at_q)
            act_max = np.fmax(_f32_col(ak, "act_max", n), _f32_col(aq, "act_max", n))
            rate = np.fmax(_f32_col(ak, "rate", n), _f32_col(aq, "rate", n))

            rtab = _read_opt_table(neuron_table("reads", l, model, "qk"), ["side", "read_S_str", "read_R_str"])
            rk = rtab.filter(pc.equal(rtab.column("side"), "k")) if rtab is not None else None
            rq = rtab.filter(pc.equal(rtab.column("side"), "q")) if rtab is not None else None
            fq = _read_opt_table(neuron_table("firings", l, model, "qk"), ["side", "write_R_str", "write_S_str"], side="q")
            dk = _read_opt_table(neuron_table("drivers", l, model, "qk"), ["side", "drivers_str"], side="k")
            labs = _read_opt_table(neuron_table("labels", l, model, "qk"), [
                "key", "query", "writes", "key_conf", "query_conf", "writes_conf", "labelled_on",
            ])
            lin = _read_opt_table(neuron_table("lineage", l, model, "qk"), [
                "parent_unit", "parent_status", "child_unit", "child_status",
            ])

            ks = _str_col(rk, "read_S_str", n)
            kr = _str_col(rk, "read_R_str", n)
            qs = _str_col(rq, "read_S_str", n)
            qr = _str_col(rq, "read_R_str", n)
            out_r = _str_col(fq, "write_R_str", n)
            out_s = _str_col(fq, "write_S_str", n)
            if plan:
                pin = ks if l <= plan.s_last else _coalesce_str(kr, ks)
                aux_s = qs if l <= plan.s_last else _coalesce_str(qr, qs)
            else:
                pin = _coalesce_str(ks, kr) if l == 0 else _coalesce_str(kr, ks)
                aux_s = _coalesce_str(qs, qr) if l == 0 else _coalesce_str(qr, qs)
            nan_f = np.full(n, np.nan, dtype=np.float32)
            neg1_16 = np.full(n, -1, dtype=np.int16)

            writer.write(_assemble_units_batch(
                unit_id=_neuron_display_ids("qk", l, units, poles),
                site="qk", layer=l, units=units, poles=poles, depth_band=band_of[l],
                plan_in_str=pin, plan_out_str=out_r,
                label_in=_str_col(labs, "key", n), label_out=_str_col(labs, "writes", n),
                peak_tokens=_str_col(ak, "peak_tokens", n), drivers_str=_str_col(dk, "drivers_str", n),
                act_top=act_top, rate=rate, silent=silent,
                act_max=act_max, cur_mode=_f32_col(ak, "cur_mode", n),
                next_mode=_f32_col(ak, "next_mode", n), src_mode=nan_f,
                in_S_str=ks, in_R_str=kr, out_R_str=out_r, out_S_str=out_s, aux_str=aux_s,
                peak_ngrams=_str_col(ak, "peak_ngrams", n), ngram_lift=_f32_col(ak, "ngram_lift", n),
                label_aux=_str_col(labs, "query", n),
                label_conf=_nanmean_confs(labs, ("key_conf", "query_conf", "writes_conf"), n),
                labelled_on=_str_col(labs, "labelled_on", n),
                live=np.ones(n, dtype=bool), w_norm=nan_f,
                head=_i16_col(ak, "head", n), channel=_i16_col(ak, "channel", n), kv_head=neg1_16,
                parent_unit=_i32_col(lin, "parent_unit", n), parent_status=_str_col(lin, "parent_status", n),
                child_unit=_i32_col(lin, "child_unit", n), child_status=_str_col(lin, "child_status", n),
                deg=deg,
            ))

        writer.close()
    except BaseException:
        writer.abort()
        raise

    print(f"{time.strftime('%H:%M:%S')} units.parquet: {writer.num_rows:,} units in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_path


# ---------------------------------------------------------------- Bounded-RAM streaming tokens/units.parquet

_TMP_SCHEMA = pa.schema([
    ("token", pa.int32()),
    ("pk", pa.int64()),
    ("value", pa.float32()),
    ("rank", pa.int16()),
])


def _fixed_2d_numpy(tab: pa.Table, name: str) -> np.ndarray:
    c = tab.column(name).combine_chunks()
    return c.flatten().to_numpy(zero_copy_only=False).reshape(len(c), -1)


def _topk_merge_rows(
    best_val: np.ndarray,
    best_pk: np.ndarray,
    u_tok: np.ndarray,
    cand_val: np.ndarray,
    cand_pk: np.ndarray,
    top_k: int,
) -> None:
    """Merge per-token candidate matrices ``cand_val, cand_pk`` (aligned to ``u_tok``) into
    ``(best_val, best_pk)`` in place via ``argpartition``.

    Maintains the exact invariant that column ``top_k - 1`` holds the worst kept ``(-val, pk)`` element (breaking any
    ties at the boundary deterministically by ascending ``pk``) so chunked parallel and serial execution produce
    bit-for-bit identical top-k states."""
    U = len(u_tok)
    if U == 0:
        return
    kth = top_k - 1
    step = 65_536
    for s0 in range(0, U, step):
        s1 = min(s0 + step, U)
        ut = u_tok[s0:s1]
        comb_val = np.concatenate([best_val[ut], cand_val[s0:s1]], axis=1)
        comb_pk = np.concatenate([best_pk[ut], cand_pk[s0:s1]], axis=1)
        part = np.argpartition(-comb_val, kth, axis=1)
        ri = np.arange(s1 - s0)[:, None]
        kth_val = comb_val[ri[:, 0], part[:, kth]]
        top = part[:, :top_k]
        tied = (kth_val > -np.inf) & ((comb_val == kth_val[:, None]).sum(axis=1) > 1)
        if tied.any():
            ti = np.flatnonzero(tied)
            top[ti] = np.lexsort((comb_pk[ti], -comb_val[ti]), axis=1)[:, :top_k]
        best_val[ut] = comb_val[ri, top]
        best_pk[ut] = comb_pk[ri, top]


def _merge_topk_states(
    best_val: np.ndarray,
    best_pk: np.ndarray,
    other_val: np.ndarray,
    other_pk: np.ndarray,
    top_k: int,
) -> None:
    """Merge another ``[V, top_k]`` top-k state into ``(best_val, best_pk)`` in place."""
    has = (other_pk >= 0).any(axis=1)
    if not has.any():
        return
    u_tok = np.flatnonzero(has)
    kth = top_k - 1
    o_max = other_val[u_tok].max(axis=1)
    thr = best_val[u_tok, kth]
    need = (o_max > thr) | ((o_max == thr) & (thr > -np.inf))
    if not need.any():
        return
    u_tok = u_tok[need]
    _topk_merge_rows(best_val, best_pk, u_tok, other_val[u_tok], other_pk[u_tok], top_k)


def _merge_shard_topk(
    best_val: np.ndarray,
    best_pk: np.ndarray,
    toks: np.ndarray,
    pks: np.ndarray,
    vals: np.ndarray,
    top_k: int,
) -> None:
    """Merge a chunk of ``(toks, pks, vals)`` into ``(best_val, best_pk)`` ``[V, top_k]`` in place.

    Maintains the ``argpartition`` invariant that ``(best_val[:, top_k - 1], best_pk[:, top_k - 1])`` is the exact
    boundary element of the current top-``top_k`` under ``(val desc, pk asc)``, avoiding full per-shard
    ``mergesort`` (final sort happens once per ``(role, site)`` before writing the temporary Parquet shard)."""
    if len(toks) == 0:
        return
    # Fast threshold filter: drop entries that cannot beat the current top_k-th entry for their token.
    thr_v = best_val[toks, top_k - 1]
    thr_pk = best_pk[toks, top_k - 1]
    above = (vals > thr_v) | ((vals == thr_v) & (pks < thr_pk))
    if not above.any():
        return
    if not above.all():
        toks = toks[above]
        pks = pks[above]
        vals = vals[above]

    # Single-pass uint64 sort by (token asc, value desc) via IEEE-754 order-preserving bit mapping (+0.0 canonicalizes -0.0).
    vals_c = np.asarray(vals, dtype=np.float32) + np.float32(0.0)
    u = vals_c.view(np.uint32)
    flip = np.where((u & np.uint32(0x80000000)) != 0, np.uint32(0xFFFFFFFF), np.uint32(0x80000000))
    f_desc = ~(u ^ flip)
    key = (toks.astype(np.uint64) << np.uint64(32)) | f_desc.astype(np.uint64)
    order = np.argsort(key)
    key_s = key[order]
    toks = toks[order]
    pks = pks[order]
    vals = vals_c[order]

    is_new = np.empty(len(toks), dtype=bool)
    is_new[0] = True
    is_new[1:] = toks[1:] != toks[:-1]
    starts = np.flatnonzero(is_new)
    counts = np.diff(np.append(starts, len(toks)))
    run_start = np.repeat(starts, counts)
    rnk = np.arange(len(toks), dtype=np.int32) - run_start

    # Break any ties that straddle the per-batch top_k cutoff deterministically by ascending pk.
    cut_ties = (rnk == top_k) & np.concatenate(([False], key_s[1:] == key_s[:-1]))
    if cut_ties.any():
        for k_val in np.unique(key_s[cut_ties]):
            lo = int(np.searchsorted(key_s, k_val, side="left"))
            hi = int(np.searchsorted(key_s, k_val, side="right"))
            pks[lo:hi].sort()

    keep = rnk < top_k
    toks, pks, vals, rnk = toks[keep], pks[keep], vals[keep], rnk[keep]

    is_first = rnk == 0
    u_tok = toks[is_first]
    U = len(u_tok)
    t_idx = np.cumsum(is_first, dtype=np.int32) - 1
    max_rnk = int(rnk.max()) + 1

    cand_val = np.full((U, max_rnk), -np.inf, dtype=np.float32)
    cand_pk = np.full((U, max_rnk), -1, dtype=np.int64)
    cand_val[t_idx, rnk] = vals
    cand_pk[t_idx, rnk] = pks

    _topk_merge_rows(best_val, best_pk, u_tok, cand_val, cand_pk, top_k)


def _site_table_groups(model: str, L: int) -> list[tuple[str, str | None, list[Path], list[tuple[str, str]]]]:
    """Group ``(role, site)`` sources by shared Parquet table family so each ``reads/L*.parquet`` and
    ``firings/L*.parquet`` file is opened and decoded strictly once across all roles of that site."""
    mlp_l = list(range(L))
    mlp_rev = list(range(L - 1, -1, -1))
    ov_l = sorted(ov_neurons.layers(model))
    ov_rev = list(reversed(ov_l))
    qk_l = sorted(qk_neurons.layers(model))
    qk_rev = list(reversed(qk_l))
    kq_l = sorted(kq_neurons.layers(model))
    kq_rev = list(reversed(kq_l))

    def _paths(table: str, site: str, layers: list[int]) -> list[Path]:
        return [neuron_table(table, l, model, site) for l in layers]

    groups = [
        ("mlp", None, _paths("reads", "mlp", mlp_rev),
         [("write_R", "write_R"), ("write_R_z", "write_R_z"), ("read_S", "read_S"), ("read_R_z", "read_R_z")]),
        ("mlp", None, _paths("drivers", "mlp", mlp_l), [("drivers", "drivers")]),
        ("ov", None, _paths("reads", "ov", ov_rev),
         [("write_R", "write_R"), ("write_R_z", "write_R_z"), ("read_S", "value_S"), ("read_R_z", "value_R_z")]),
        ("ov", None, _paths("drivers", "ov", ov_l), [("drivers", "drivers")]),
        ("qk", "q", _paths("firings", "qk", qk_rev), [("write_R", "write_R"), ("write_R_z", "write_R_z")]),
        ("qk", "k", _paths("reads", "qk", qk_rev), [("read_S", "read_S"), ("read_R_z", "read_R_z")]),
        ("qk", "k", _paths("drivers", "qk", qk_l), [("drivers", "drivers")]),
        ("k", None, _paths("firings", "k", kq_rev), [("write_R", "write_R"), ("write_R_z", "write_R_z")]),
        ("k", None, _paths("reads", "k", kq_rev), [("read_S", "read_S"), ("read_R_z", "read_R_z")]),
        ("k", None, _paths("drivers", "k", kq_l), [("drivers", "drivers")]),
        ("q", None, _paths("firings", "q", kq_rev), [("write_R", "write_R"), ("write_R_z", "write_R_z")]),
        ("q", None, _paths("reads", "q", kq_rev), [("read_S", "read_S"), ("read_R_z", "read_R_z")]),
        ("q", None, _paths("drivers", "q", kq_l), [("drivers", "drivers")]),
        ("head", None, [head_table("reads", model)],
         [("write_R_z", "ov_R"), ("read_S", "qk_S"), ("read_R_z", "qk_self_R")]),
        ("head", None, [head_table("drivers", model)], [("drivers", "drivers")]),
        ("expert", None, [expert_table("reads", model)],
         [("write_R_z", "ov_R"), ("read_S", "router_S"), ("read_R_z", "router_R_z")]),
        ("expert", None, [expert_table("drivers", model)], [("drivers", "drivers")]),
    ]
    return [(s, sf, [p for p in ps if p.exists()], rs) for s, sf, ps, rs in groups if any(p.exists() for p in ps)]


class _SortedPairReader:
    """Streaming cursor over one pre-sorted ``(token, pk, value, rank)`` temporary Parquet shard."""

    def __init__(self, path: Path, role: str, site: str):
        self.role = role
        self.site = site
        self._pf = pq.ParquetFile(path)
        self._rg = 0
        self._n_rg = self._pf.num_row_groups
        self._tok = np.empty(0, dtype=np.int32)
        self._pk = np.empty(0, dtype=np.int64)
        self._val = np.empty(0, dtype=np.float32)
        self._rnk = np.empty(0, dtype=np.int16)
        self._pos = 0
        self._advance()

    def _advance(self) -> bool:
        while self._pos >= len(self._tok):
            if self._rg >= self._n_rg:
                return False
            t = self._pf.read_row_group(self._rg)
            self._rg += 1
            self._tok = t.column("token").to_numpy(zero_copy_only=False)
            self._pk = t.column("pk").to_numpy(zero_copy_only=False)
            self._val = t.column("value").to_numpy(zero_copy_only=False)
            self._rnk = t.column("rank").to_numpy(zero_copy_only=False)
            self._pos = 0
        return True

    def take_below(self, t_hi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        toks, pks, vals, rnks = [], [], [], []
        while self._advance():
            if int(self._tok[self._pos]) >= t_hi:
                break
            end = int(np.searchsorted(self._tok, t_hi, side="left", sorter=None))
            if end <= self._pos:
                break
            toks.append(self._tok[self._pos:end])
            pks.append(self._pk[self._pos:end])
            vals.append(self._val[self._pos:end])
            rnks.append(self._rnk[self._pos:end])
            self._pos = end
        if not toks:
            return None
        if len(toks) == 1:
            return toks[0], pks[0], vals[0], rnks[0]
        return np.concatenate(toks), np.concatenate(pks), np.concatenate(vals), np.concatenate(rnks)


def _extract_paths_topk(
    site: str,
    side_filter: str | None,
    paths: list[Path],
    role_specs: list[tuple[str, str]],
    vocab_size: int,
    top_k: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, bool]]:
    """Read ``paths`` once across ``role_specs`` and return per-role ``(best_val, best_pk, any_data)`` states."""
    sc = SITE_CODE[site]
    best_val = {role: np.full((vocab_size, top_k), -np.inf, dtype=np.float32) for role, _ in role_specs}
    best_pk = {role: np.full((vocab_size, top_k), -1, dtype=np.int64) for role, _ in role_specs}
    any_data = {role: False for role, _ in role_specs}
    kth = top_k - 1

    for path in paths:
        avail = set(pq.read_schema(path).names)
        active = [
            (role, f"{pref}_ids", f"{pref}_val")
            for role, pref in role_specs
            if f"{pref}_ids" in avail and f"{pref}_val" in avail
        ]
        if not active:
            continue
        want = [c for c in ("layer", "unit", "pole", *(("side",) if side_filter else ())) if c in avail]
        for _, id_col, val_col in active:
            want.append(id_col)
            want.append(val_col)
        batch_rows = 32_768 if len(active) > 2 else 65_536
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=batch_rows, columns=want):
            tab = pa.Table.from_batches([batch])
            if side_filter is not None and "side" in tab.column_names:
                tab = tab.filter(pc.equal(tab.column("side"), side_filter))
            if tab.num_rows == 0:
                continue
            ly = tab.column("layer").to_numpy(zero_copy_only=False)
            un = tab.column("unit").to_numpy(zero_copy_only=False)
            pl = (tab.column("pole").to_numpy(zero_copy_only=False)
                  if "pole" in tab.column_names else np.zeros(tab.num_rows, dtype=np.int8))
            packed = _pack_unit(sc, ly, un, pl)

            for role, id_col, val_col in active:
                ids = _fixed_2d_numpy(tab, id_col)
                vals = _fixed_2d_numpy(tab, val_col)
                K = ids.shape[1]
                if K == 0:
                    continue
                ids_f = ids.ravel()
                vals_f = vals.ravel()
                valid = (ids_f >= 0) & (ids_f < vocab_size)
                if not valid.any():
                    continue
                bv = best_val[role]
                safe_ids = np.where(valid, ids_f, 0)
                thr_v = bv[safe_ids, kth]
                above = valid & ((vals_f > thr_v) | ((vals_f == thr_v) & (thr_v > -np.inf)))
                flat_idx = np.flatnonzero(above)
                if len(flat_idx) == 0:
                    continue
                v_sel = vals_f[flat_idx].astype(np.float32, copy=False)
                fin = np.isfinite(v_sel)
                if not fin.all():
                    flat_idx = flat_idx[fin]
                    v_sel = v_sel[fin]
                    if len(flat_idx) == 0:
                        continue
                any_data[role] = True
                _merge_shard_topk(
                    bv, best_pk[role],
                    ids_f[flat_idx].astype(np.int32, copy=False),
                    packed[flat_idx // K],
                    v_sel,
                    top_k,
                )
    return best_val, best_pk, any_data


def _write_role_shards(
    site: str,
    role_specs: list[tuple[str, str]],
    best_val: dict[str, np.ndarray],
    best_pk: dict[str, np.ndarray],
    any_data: dict[str, bool],
    tmp_dir: Path,
) -> list[tuple[str, str, Path]]:
    """Sort each role's top-k winners once by ``(val desc, pk asc)`` and write per-``(role, site)`` temp shards."""
    out: list[tuple[str, str, Path]] = []
    for role, _ in role_specs:
        bv = best_val.pop(role)
        bp = best_pk.pop(role)
        if not any_data[role]:
            continue
        has = (bp >= 0).any(axis=1)
        if not has.any():
            continue
        active_toks = np.flatnonzero(has)
        av = bv[active_toks]
        ap = bp[active_toks]
        del bv, bp
        # Single final descending sort per active token across its top_k winners, breaking ties by ascending pk.
        ord_f = np.lexsort((ap, -av), axis=1)
        ri = np.arange(len(active_toks))[:, None]
        av = av[ri, ord_f]
        ap = ap[ri, ord_f]
        ti, r_i = np.nonzero(ap >= 0)
        vals_out = round_tf32(torch.from_numpy(av[ti, r_i].copy())).numpy()
        tmp_p = tmp_dir / f"{role}__{site}.parquet"
        pq.write_table(
            pa.table({
                "token": pa.array(active_toks[ti].astype(np.int32), pa.int32()),
                "pk": pa.array(ap[ti, r_i], pa.int64()),
                "value": pa.array(vals_out, pa.float32()),
                "rank": pa.array(r_i.astype(np.int16), pa.int16()),
            }, schema=_TMP_SCHEMA),
            tmp_p,
            compression="zstd",
            compression_level=1,
            row_group_size=INDEX_ROW_GROUP_SIZE,
        )
        out.append((role, site, tmp_p))
    return out


def _extract_group_topk(
    site: str,
    side_filter: str | None,
    paths: list[Path],
    role_specs: list[tuple[str, str]],
    vocab_size: int,
    top_k: int,
    tmp_dir: Path,
) -> list[tuple[str, str, Path]]:
    """Read one ``(site, table)`` group once across all its roles, merge top-``top_k`` per token via
    ``argpartition``, sort each role's winners once, and write per-``(role, site)`` sorted temp Parquet shards."""
    best_val, best_pk, any_data = _extract_paths_topk(site, side_filter, paths, role_specs, vocab_size, top_k)
    return _write_role_shards(site, role_specs, best_val, best_pk, any_data, tmp_dir)


def _group_chunks(n_paths: int, group_bytes: int, total_bytes: int, n_workers: int) -> int:
    """Number of parallel layer-chunks to split one site/table group into."""
    if n_workers <= 1 or n_paths < 2:
        return 1
    if total_bytes <= 0:
        return min(n_workers, n_paths)
    return max(1, min(n_workers, n_paths, math.ceil(n_workers * group_bytes / total_bytes)))


def build_token_units_index(model: str = MODEL, top_k: int = TOKEN_TOP_K, *, max_workers: int | None = None) -> Path:
    """Build ``<model>/tokens/units.parquet``: inverted ``(token, role, site, rank) -> (layer, unit, pole, value)``
    index across all sites for ``write_R``, ``write_R_z``, ``read_S``, ``read_R_z``, and ``drivers``.

    Reads each site's ``reads/`` and ``firings/`` shards strictly once across all of its roles, splitting dominant
    multi-layer groups (such as ``mlp/reads``) into strided layer chunks across workers and merging their top-``top_k``
    states in bounded ``[vocab_size, top_k]`` arrays, then streams the final merged table in canonical
    ``(token, role, site, rank)`` order."""
    t0 = time.perf_counter()
    L = len(geometry.layout(model))
    vocab_size = int(registry.text_config(model).vocab_size)
    raw_vocab = catalog.vocab(model)
    if len(raw_vocab) < vocab_size:
        raw_vocab = list(raw_vocab) + [""] * (vocab_size - len(raw_vocab))
    vocab_pa = pa.array(raw_vocab[:vocab_size], pa.string())

    groups = _site_table_groups(model, L)
    out_path = catalog_dir(model) / "tokens" / "units.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=out_path.parent, prefix=".tok_units_") as tmp_dir_s:
        tmp_dir = Path(tmp_dir_s)
        produced: list[tuple[str, str, Path]] = []

        # Phase A: extract per-(role, site) top-k in parallel across shared-table groups (and strided layer chunks
        # for dominant groups like mlp/reads) with bounded host RAM.
        role_bytes = max(1, vocab_size * top_k * 12)
        max_roles_per_grp = max((len(rs) for _, _, _, rs in groups), default=1)
        host_ram = graph._host_ram_bytes()
        ram_budget = 1536 << 20 if host_ram is None else max(1536 << 20, min(8 << 30, int(0.10 * host_ram)))
        ram_cap = max(1, ram_budget // max(1, max_roles_per_grp * role_bytes))
        total_paths = sum(len(g[2]) for g in groups)
        auto_workers = min(8, os.cpu_count() or 4, total_paths, ram_cap) if total_paths else 1
        n_workers = max(1, min(max_workers, total_paths)) if max_workers is not None else auto_workers
        if n_workers <= 1:
            for site, side_filter, paths, role_specs in groups:
                produced.extend(_extract_group_topk(site, side_filter, paths, role_specs, vocab_size, top_k, tmp_dir))
        else:
            # Schedule largest total-byte table groups first (LPT) so mlp/reads chunks start immediately.
            group_sizes = [(g, sum(p.stat().st_size for p in g[2])) for g in groups]
            group_sizes.sort(key=lambda item: item[1], reverse=True)
            total_bytes = sum(sz for _, sz in group_sizes)
            chunk_acc: dict[int, dict] = {}
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                fut_meta: dict = {}
                for gid, ((site, side_filter, paths, role_specs), g_bytes) in enumerate(group_sizes):
                    n_chunks = _group_chunks(len(paths), g_bytes, total_bytes, n_workers)
                    if n_chunks <= 1:
                        fut = pool.submit(
                            _extract_group_topk, site, side_filter, paths, role_specs, vocab_size, top_k, tmp_dir,
                        )
                        fut_meta[fut] = ("whole", gid)
                    else:
                        chunk_acc[gid] = {
                            "site": site,
                            "role_specs": role_specs,
                            "remaining": n_chunks,
                            "state": None,
                        }
                        # Strided slicing gives every chunk early access to late layers (faster threshold warmup).
                        for c in range(n_chunks):
                            c_paths = paths[c::n_chunks]
                            fut = pool.submit(
                                _extract_paths_topk, site, side_filter, c_paths, role_specs, vocab_size, top_k,
                            )
                            fut_meta[fut] = ("chunk", gid)

                for fut in as_completed(fut_meta):
                    kind, gid = fut_meta[fut]
                    if kind == "whole":
                        produced.extend(fut.result())
                    else:
                        c_val, c_pk, c_any = fut.result()
                        rec = chunk_acc[gid]
                        if rec["state"] is None:
                            rec["state"] = (c_val, c_pk, c_any)
                        else:
                            acc_val, acc_pk, acc_any = rec["state"]
                            for role, _ in rec["role_specs"]:
                                if c_any[role]:
                                    acc_any[role] = True
                                    _merge_topk_states(acc_val[role], acc_pk[role], c_val[role], c_pk[role], top_k)
                            del c_val, c_pk
                        rec["remaining"] -= 1
                        if rec["remaining"] == 0:
                            acc_val, acc_pk, acc_any = rec["state"]
                            produced.extend(
                                _write_role_shards(rec["site"], rec["role_specs"], acc_val, acc_pk, acc_any, tmp_dir)
                            )
                            del chunk_acc[gid]

        # Order cursors strictly by (role asc, site asc) so Phase B's stable token sort yields canonical order.
        role_rank = {r: i for i, r in enumerate(TOKEN_ROLES_SORTED)}
        produced.sort(key=lambda item: (role_rank[item[0]], SITE_CODE[item[1]]))
        streams = [_SortedPairReader(tmp_p, role, site) for role, site, tmp_p in produced]

        # Phase B: stream token blocks across sorted (role, site) readers into final Parquet.
        writer = _AtomicParquetStream(out_path, TOKEN_UNITS_SCHEMA, row_group_size=INDEX_ROW_GROUP_SIZE)
        try:
            tok_block = 4096
            for t_lo in range(0, vocab_size, tok_block):
                t_hi = min(t_lo + tok_block, vocab_size)
                b_toks, b_pks, b_vals, b_rnks, b_roles, b_sites = [], [], [], [], [], []
                for st in streams:
                    got = st.take_below(t_hi)
                    if got is None:
                        continue
                    tk, pk, vl, rk = got
                    m = len(tk)
                    b_toks.append(tk)
                    b_pks.append(pk)
                    b_vals.append(vl)
                    b_rnks.append(rk)
                    b_roles.append(pa.array([st.role] * m, pa.string()))
                    b_sites.append(pa.array([st.site] * m, pa.string()))
                if not b_toks:
                    continue
                tok_cat = np.concatenate(b_toks)
                pk_cat = np.concatenate(b_pks)
                val_cat = np.concatenate(b_vals)
                rnk_cat = np.concatenate(b_rnks)
                role_cat = pa.concat_arrays(b_roles)
                site_cat = pa.concat_arrays(b_sites)

                # Streams are already in (role asc, site asc) order and each stream is sorted by (token asc, rank asc),
                # so a stable sort on token yields exact (token asc, role asc, site asc, rank asc) order.
                order = np.argsort(tok_cat, kind="stable")
                tok_s = tok_cat[order]
                pk_s = pk_cat[order]
                val_s = val_cat[order]
                rnk_s = rnk_cat[order]
                ord_pa = pa.array(order, pa.int64())

                tok_pa = pa.array(tok_s, pa.int32())
                ly_s = ((pk_s >> 34) & 0xFFF).astype(np.int16)
                pl_s = (((pk_s >> 32) & 0x3) - 1).astype(np.int8)
                un_s = (pk_s & 0xFFFFFFFF).astype(np.int32)

                writer.write(pa.table({
                    "token": tok_pa,
                    "token_str": vocab_pa.take(tok_pa),
                    "role": role_cat.take(ord_pa),
                    "site": site_cat.take(ord_pa),
                    "rank": pa.array(rnk_s, pa.int16()),
                    "layer": pa.array(ly_s, pa.int16()),
                    "unit": pa.array(un_s, pa.int32()),
                    "pole": pa.array(pl_s, pa.int8()),
                    "value": pa.array(val_s, pa.float32()),
                }, schema=TOKEN_UNITS_SCHEMA))
            writer.close()
        except BaseException:
            writer.abort()
            raise

    print(f"{time.strftime('%H:%M:%S')} tokens/units.parquet: {writer.num_rows:,} entries in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-coalesce", action="store_true", help="skip coalescing graph/*_L*.parquet into graph/L*.parquet")
    ap.add_argument("--top-k", type=int, default=TOKEN_TOP_K)
    args = ap.parse_args()
    if not args.no_coalesce:
        t0 = time.perf_counter()
        files = graph.coalesce(MODEL)
        print(f"{time.strftime('%H:%M:%S')} graph: coalesced {len(files)} layer shards in {time.perf_counter() - t0:.1f}s", flush=True)
    build_units_index(MODEL)
    build_token_units_index(MODEL, top_k=args.top_k)
    metadata.write_layers_table(MODEL)
    metadata.write_manifest(MODEL)
    print(f"{time.strftime('%H:%M:%S')} metadata refreshed -> {metadata.manifest_path(MODEL)}", flush=True)


if __name__ == "__main__":
    main()
