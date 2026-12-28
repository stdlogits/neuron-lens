"""First-class unified inter-unit circuit graph under ``<model>/graph/*.parquet``.

Every inter-unit link across the catalog — direct weight edges, K↔Q bilinear ``M`` pairings, in-context RelP
attributions (``context_driven``), intra-layer QK/K/Q → OV read-through (``context_through``), K/Q/QK → OV feeds
(``context_feed``), K↔Q in-context attention matches (``context_match``), and co-firing lift (``context_with``) —
lives in one canonical 14-column long-format schema partitioned by destination layer.

During pipeline runs, stages write disjoint per-layer shards (``weights_<site>_L<m>.parquet``,
``context_<site>_L<m>.parquet``); ``coalesce()`` (called by ``scripts/pipeline/index.py`` and ``publish.py``) merges
all shards of each destination layer into one canonical ``graph/L<m>.parquet`` file (skipping 0-row layers).

Canonical schema (identical across every file in ``graph/``):

- ``src_site`` (string): ``"mlp"``, ``"ov"``, ``"qk"``, ``"k"``, ``"q"``, ``"head"``, ``"expert"``
- ``src_layer`` (int16)
- ``src_unit`` (int32)
- ``src_pole`` (int8): ``+1`` or ``-1`` for signed sites, ``0`` iff ``site in ("head", "expert")``
- ``dst_site`` (string)
- ``dst_layer`` (int16)
- ``dst_unit`` (int32)
- ``dst_pole`` (int8): ``+1`` or ``-1`` for signed sites, ``0`` iff ``site in ("head", "expert")``
- ``channel`` (string): ``"read"``, ``"v"``, ``"g"``, ``"k"``, ``"q"``, ``"o"``, ``"r"``, ``"pair"``,
  ``"through"``, ``"k_match"``, ``"q_match"``, ``"self"``
- ``mechanism`` (string): ``"weight"``, ``"bilinear_M"``, ``"context_driven"``, ``"context_through"``,
  ``"context_feed"``, ``"context_match"``, ``"context_with"``
- ``value`` (float32): ``push`` / ``|M|`` / ``share`` / ``lift``
- ``aux`` (float32): ``cos`` / ``NaN`` / ``hit_rate`` / ``co_rate``
- ``rank_in`` (nullable int16): ``0..63`` in ``dst``'s incoming list, ``null`` if out-only
- ``rank_out`` (nullable int16): ``0..63`` in ``src``'s outgoing list, ``null`` if in-only
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from neuron_lens.data.catalog import MODEL, TOP, UNIT, _parquet_leaf_paths, catalog_dir, round_tf32, write_table

GRAPH_SCHEMA = pa.schema([
    ("src_site", pa.string()),
    ("src_layer", pa.int16()),
    ("src_unit", pa.int32()),
    ("src_pole", pa.int8()),
    ("dst_site", pa.string()),
    ("dst_layer", pa.int16()),
    ("dst_unit", pa.int32()),
    ("dst_pole", pa.int8()),
    ("channel", pa.string()),
    ("mechanism", pa.string()),
    ("value", pa.float32()),
    ("aux", pa.float32()),
    ("rank_in", pa.int16()),
    ("rank_out", pa.int16()),
])

SITES = ("mlp", "ov", "qk", "k", "q", "head", "expert")
MECHANISMS = ("weight", "bilinear_M", "context_driven", "context_through", "context_feed", "context_match", "context_with")
CHANNELS = ("read", "v", "g", "k", "q", "o", "r", "pair", "through", "k_match", "q_match", "self")
_SORT_SITE_CODE = {s: i for i, s in enumerate(sorted(SITES))}
_SORT_MECH_CODE = {m: i for i, m in enumerate(sorted(MECHANISMS))}
_SORT_CHAN_CODE = {c: i for i, c in enumerate(sorted(CHANNELS))}
GRAPH_SORT_ORDER = ("dst_site", "mechanism", "dst_layer", "dst_unit", "dst_pole", "channel", "rank_in", "rank_out")
_DEDUP_SORT_KEYS = (
    "dst_site", "dst_layer", "dst_unit", "dst_pole",
    "mechanism", "channel",
    "src_site", "src_layer", "src_unit", "src_pole",
    "rank_in", "rank_out",
)
STAGE_SHARDS = (
    "weights_mlp", "weights_ov", "weights_qk", "weights_kq", "weights_experts",
    "context_mlp", "context_heads", "context_experts",
    "context_ov", "context_ov_through", "context_qk", "context_kq",
)
GRAPH_ROW_GROUP_SIZE = 65_536
_RANK_SENTINEL = np.int32(32767)


def _tf32_np(arr) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if not a.flags.writeable or not a.flags.c_contiguous:
        a = np.array(a, dtype=np.float32, copy=True)
    return round_tf32(torch.from_numpy(a)).numpy()


def graph_dir(model: str = MODEL) -> Path:
    return catalog_dir(model) / "graph"


def graph_path(name: str | None, layer: int, model: str = MODEL) -> Path:
    """Path to a destination-layer graph shard: ``graph/L12.parquet`` (``name=None``) or ``graph/<name>_L12.parquet``."""
    fname = f"L{layer:02d}.parquet" if name is None else f"{name}_L{layer:02d}.parquet"
    return graph_dir(model) / fname


def empty_table() -> pa.Table:
    return pa.table({f.name: pa.array([], type=f.type) for f in GRAPH_SCHEMA}, schema=GRAPH_SCHEMA)


def _rank_array(arr: np.ndarray | None, n: int) -> pa.Array:
    """Convert optional rank array (where ``< 0`` marks absent) to a nullable ``pa.int16()`` Arrow array."""
    if arr is None:
        return pa.nulls(n, type=pa.int16())
    a = np.asarray(arr, dtype=np.int16)
    mask = a < 0
    return pa.array(a, type=pa.int16(), mask=mask if mask.any() else None)


def make_table(
    src_site: str | np.ndarray,
    src_layer: np.ndarray,
    src_unit: np.ndarray,
    src_pole: np.ndarray,
    dst_site: str | np.ndarray,
    dst_layer: np.ndarray,
    dst_unit: np.ndarray,
    dst_pole: np.ndarray,
    channel: str | np.ndarray,
    mechanism: str | np.ndarray,
    value: np.ndarray,
    aux: np.ndarray | None = None,
    rank_in: np.ndarray | None = None,
    rank_out: np.ndarray | None = None,
) -> pa.Table:
    """Construct a canonical ``GRAPH_SCHEMA`` Arrow table from numpy arrays (or scalar strings)."""
    n = len(src_layer)
    if n == 0:
        return empty_table()

    def _str(x):
        return pa.array([x] * n, pa.string()) if isinstance(x, str) else pa.array(x, pa.string())

    val_arr = _tf32_np(value)
    aux_arr = np.full(n, np.nan, dtype=np.float32) if aux is None else _tf32_np(aux)
    return pa.table({
        "src_site": _str(src_site),
        "src_layer": pa.array(np.asarray(src_layer, dtype=np.int16), pa.int16()),
        "src_unit": pa.array(np.asarray(src_unit, dtype=np.int32), pa.int32()),
        "src_pole": pa.array(np.asarray(src_pole, dtype=np.int8), pa.int8()),
        "dst_site": _str(dst_site),
        "dst_layer": pa.array(np.asarray(dst_layer, dtype=np.int16), pa.int16()),
        "dst_unit": pa.array(np.asarray(dst_unit, dtype=np.int32), pa.int32()),
        "dst_pole": pa.array(np.asarray(dst_pole, dtype=np.int8), pa.int8()),
        "channel": _str(channel),
        "mechanism": _str(mechanism),
        "value": pa.array(val_arr, pa.float32()),
        "aux": pa.array(aux_arr, pa.float32()),
        "rank_in": _rank_array(rank_in, n),
        "rank_out": _rank_array(rank_out, n),
    }, schema=GRAPH_SCHEMA)


def _rank_to_sentinel(col: pa.ChunkedArray) -> np.ndarray:
    """Nullable ``int16`` rank column -> ``int32`` numpy array with ``null`` (or ``< 0``) mapped to ``32767``."""
    arr = col.combine_chunks()
    vals = arr.fill_null(int(_RANK_SENTINEL)).to_numpy(zero_copy_only=False).astype(np.int32)
    return np.where(vals < 0, _RANK_SENTINEL, vals)


def _sentinel_to_rank(vals: np.ndarray) -> pa.Array:
    mask = vals >= _RANK_SENTINEL
    return pa.array(np.where(mask, 0, vals).astype(np.int16), type=pa.int16(), mask=mask if mask.any() else None)


def _dict_codes(col: pa.ChunkedArray) -> tuple[np.ndarray, int]:
    """Dictionary-encode a string column across all chunks into contiguous integer codes and cardinality."""
    d = pc.dictionary_encode(col).combine_chunks()
    n_dict = len(d.dictionary)
    if d.null_count:
        idx = d.indices.fill_null(n_dict).to_numpy(zero_copy_only=False)
        return idx, n_dict + 1
    return d.indices.to_numpy(zero_copy_only=False), n_dict


def _try_pack_keys(tab: pa.Table) -> tuple[np.ndarray, np.ndarray] | None:
    """Pack the 10 edge-key columns into two ``uint64`` arrays (``k_hi`` = 59 bits, ``k_lo`` = 50 bits) using
    dynamic dictionary codes, or return ``None`` if any cardinality or range exceeds the packed bit widths."""
    ds_c, n_ds = _dict_codes(tab.column("dst_site"))
    m_c, n_m = _dict_codes(tab.column("mechanism"))
    ch_c, n_ch = _dict_codes(tab.column("channel"))
    ss_c, n_ss = _dict_codes(tab.column("src_site"))
    dl = tab.column("dst_layer").to_numpy(zero_copy_only=False)
    dp = tab.column("dst_pole").to_numpy(zero_copy_only=False)
    sl = tab.column("src_layer").to_numpy(zero_copy_only=False)
    sp = tab.column("src_pole").to_numpy(zero_copy_only=False)

    if not (
        n_ds <= 16 and n_m <= 16 and n_ch <= 32 and n_ss <= 16
        and int(dl.min()) >= 0 and int(dl.max()) < 4096
        and int(sl.min()) >= 0 and int(sl.max()) < 4096
        and int(dp.min()) >= -1 and int(dp.max()) <= 1
        and int(sp.min()) >= -1 and int(sp.max()) <= 1
    ):
        return None

    # k_hi (59 bits): [chan:5 | mech:4 | dst_site:4 | dst_layer:12 | (dst_pole+1):2 | dst_unit:32]
    du = tab.column("dst_unit").to_numpy(zero_copy_only=False)
    k_hi = du.astype(np.uint32, copy=False).astype(np.uint64)
    k_hi |= (dp.astype(np.int64) + 1).astype(np.uint64) << np.uint64(32)
    k_hi |= dl.astype(np.uint64) << np.uint64(34)
    k_hi |= ds_c.astype(np.uint64) << np.uint64(46)
    k_hi |= m_c.astype(np.uint64) << np.uint64(50)
    k_hi |= ch_c.astype(np.uint64) << np.uint64(54)
    del du, dl, dp, ds_c, m_c, ch_c

    # k_lo (50 bits): [src_site:4 | src_layer:12 | (src_pole+1):2 | src_unit:32]
    su = tab.column("src_unit").to_numpy(zero_copy_only=False)
    k_lo = su.astype(np.uint32, copy=False).astype(np.uint64)
    k_lo |= (sp.astype(np.int64) + 1).astype(np.uint64) << np.uint64(32)
    k_lo |= sl.astype(np.uint64) << np.uint64(34)
    k_lo |= ss_c.astype(np.uint64) << np.uint64(46)
    del su, sl, sp, ss_c
    return k_hi, k_lo


def _same_keys_fallback(tab: pa.Table, order: np.ndarray) -> np.ndarray:
    """Exact 10-column duplicate-run mask in ``order`` when ``_try_pack_keys`` bounds are exceeded."""
    n = tab.num_rows
    same = np.zeros(n, dtype=bool)
    if n <= 1:
        return same
    same[1:] = True
    cols = [
        _dict_codes(tab.column("dst_site"))[0],
        tab.column("dst_layer").to_numpy(zero_copy_only=False),
        tab.column("dst_unit").to_numpy(zero_copy_only=False),
        tab.column("dst_pole").to_numpy(zero_copy_only=False),
        _dict_codes(tab.column("mechanism"))[0],
        _dict_codes(tab.column("channel"))[0],
        _dict_codes(tab.column("src_site"))[0],
        tab.column("src_layer").to_numpy(zero_copy_only=False),
        tab.column("src_unit").to_numpy(zero_copy_only=False),
        tab.column("src_pole").to_numpy(zero_copy_only=False),
    ]
    for arr in cols:
        a = arr[order]
        same[1:] &= (a[1:] == a[:-1])
        if not same.any():
            return same
    return same


def dedup_bidirectional(tables: list[pa.Table]) -> pa.Table:
    """Concatenate edge tables and deduplicate identical 10-tuple edge keys (including runs of >=3 rows) using
    multi-threaded Arrow ``pc.sort_indices`` on packed ``uint64`` edge keys and ``np.minimum.at``, keeping the
    minimum valid ``rank_in`` and ``rank_out`` (and preferring valid ``rank_in`` rows for ``value``/``aux``)."""
    nonempty = [t for t in tables if t.num_rows > 0]
    if not nonempty:
        return empty_table()
    tab = pa.concat_tables(nonempty) if len(nonempty) > 1 else nonempty[0]
    n = tab.num_rows
    if n <= 1:
        return tab

    ri = _rank_to_sentinel(tab.column("rank_in"))
    ro = _rank_to_sentinel(tab.column("rank_out"))
    packed = _try_pack_keys(tab)
    if packed is not None:
        k_hi, k_lo = packed
        del packed
        # Pack (rank_in, rank_out) into uint32 so valid rank_in (0..63) sorts before sentinel (32767).
        r_pack = (ri.astype(np.uint32) << np.uint32(16)) | ro.astype(np.uint32)
        key_tab = pa.table({"hi": pa.array(k_hi), "lo": pa.array(k_lo), "r": pa.array(r_pack)})
        order = pc.sort_indices(
            key_tab, sort_keys=[("hi", "ascending"), ("lo", "ascending"), ("r", "ascending")],
        ).to_numpy(zero_copy_only=False)
        del key_tab, r_pack
        k_hi_s = k_hi[order]
        del k_hi
        same_hi = k_hi_s[1:] == k_hi_s[:-1]
        del k_hi_s
        if not same_hi.any():
            return tab
        k_lo_s = k_lo[order]
        del k_lo
        same = np.zeros(n, dtype=bool)
        same[1:] = same_hi & (k_lo_s[1:] == k_lo_s[:-1])
        del same_hi, k_lo_s
    else:
        # Multi-threaded Arrow C++ sort; PyArrow places nulls at the end by default so valid rank_in
        # sorts before null and in-list rows become run heads.
        order = pc.sort_indices(
            tab, sort_keys=[(c, "ascending") for c in _DEDUP_SORT_KEYS],
        ).to_numpy(zero_copy_only=False)
        same = _same_keys_fallback(tab, order)

    if not same.any():
        return tab

    keep_mask = ~same
    # Map every row in sorted order to its compact unique-run index 0..U-1.
    run_id = np.cumsum(keep_mask) - 1
    U = int(run_id[-1]) + 1

    ri_s = ri[order]
    ro_s = ro[order]
    del ri, ro
    ri_min = np.full(U, _RANK_SENTINEL, dtype=np.int32)
    ro_min = np.full(U, _RANK_SENTINEL, dtype=np.int32)
    np.minimum.at(ri_min, run_id, ri_s)
    np.minimum.at(ro_min, run_id, ro_s)
    del ri_s, ro_s

    val_s = tab.column("value").to_numpy(zero_copy_only=False)[order]
    aux_s = tab.column("aux").to_numpy(zero_copy_only=False)[order]
    head_pos = np.flatnonzero(keep_mask)
    val_out = val_s[head_pos].copy()
    aux_out = aux_s[head_pos].copy()
    # Fill NaN value/aux on run head from the earliest non-NaN duplicate in the run.
    dup = np.flatnonzero(same)
    if len(dup):
        r_d = run_id[dup]
        need_v = np.isnan(val_out[r_d]) & ~np.isnan(val_s[dup])
        if need_v.any():
            idx_v = np.flatnonzero(need_v)[::-1]
            val_out[r_d[idx_v]] = val_s[dup[idx_v]]
        need_a = np.isnan(aux_out[r_d]) & ~np.isnan(aux_s[dup])
        if need_a.any():
            idx_a = np.flatnonzero(need_a)[::-1]
            aux_out[r_d[idx_a]] = aux_s[dup[idx_a]]
    del val_s, aux_s, same, keep_mask, run_id, dup

    out = tab.take(pa.array(order[head_pos], pa.int64()))
    del order, head_pos
    return out.set_column(
        GRAPH_SCHEMA.get_field_index("value"), "value", pa.array(val_out, pa.float32())
    ).set_column(
        GRAPH_SCHEMA.get_field_index("aux"), "aux", pa.array(aux_out, pa.float32())
    ).set_column(
        GRAPH_SCHEMA.get_field_index("rank_in"), "rank_in", _sentinel_to_rank(ri_min)
    ).set_column(
        GRAPH_SCHEMA.get_field_index("rank_out"), "rank_out", _sentinel_to_rank(ro_min)
    )


def _codebook_codes(col: pa.ChunkedArray, codebook: dict[str, int]) -> np.ndarray | int | None:
    """Map a string column to lexicographic ``uint64`` codebook IDs via C++ dictionary encoding.
    Returns a scalar ``int`` when all rows share one known value, a ``uint64`` numpy array when multiple known
    values appear, or ``None`` if any null or unknown string is present."""
    d = pc.dictionary_encode(col).combine_chunks()
    if d.null_count:
        return None
    dict_vals = d.dictionary.to_pylist()
    codes = []
    for v in dict_vals:
        c = codebook.get(v)
        if c is None:
            return None
        codes.append(c)
    if len(codes) == 1:
        return codes[0]
    lut = np.array(codes, dtype=np.uint64)
    return lut[d.indices.to_numpy(zero_copy_only=False)]


def _rank_sort_codes(col: pa.ChunkedArray) -> tuple[np.ndarray, bool]:
    """Encode nullable ``int16`` rank column into ascending ``uint64`` sort keys with nulls last.
    Returns ``(codes, fits_7bit)``: when ``fits_7bit`` is True, ``0..126`` map to ``0..126`` and ``null`` maps to
    ``127``; otherwise ``-32768..32767`` map to ``0..65535`` and ``null`` maps to ``65536``."""
    arr = col.combine_chunks()
    n = len(arr)
    if arr.null_count == n:
        return np.full(n, 127, dtype=np.uint64), True
    if arr.null_count == 0:
        vals = arr.to_numpy(zero_copy_only=False)
        if int(vals.min()) >= 0 and int(vals.max()) <= 126:
            return vals.astype(np.uint64), True
        return (vals.astype(np.int32) + 32768).astype(np.uint64), False
    is_null = arr.is_null().to_numpy(zero_copy_only=False)
    vals = arr.fill_null(0).to_numpy(zero_copy_only=False)
    valid = vals[~is_null]
    if int(valid.min()) >= 0 and int(valid.max()) <= 126:
        return np.where(is_null, np.uint64(127), vals.astype(np.uint64)), True
    return np.where(is_null, np.uint64(65536), (vals.astype(np.int32) + 32768).astype(np.uint64)), False


def sort_table(tab: pa.Table) -> pa.Table:
    """Canonical lexicographic sort by ``(dst_site, mechanism, dst_layer, dst_unit, dst_pole, channel, rank_in, rank_out)``
    with nulls placed at the end so valid ``rank_in = 0..63`` always precede out-only rows."""
    if tab.num_rows <= 1:
        return tab

    ds_c = _codebook_codes(tab.column("dst_site"), _SORT_SITE_CODE)
    m_c = _codebook_codes(tab.column("mechanism"), _SORT_MECH_CODE)
    ch_c = _codebook_codes(tab.column("channel"), _SORT_CHAN_CODE)
    dl_col = tab.column("dst_layer")
    du_col = tab.column("dst_unit")
    dp_col = tab.column("dst_pole")
    if (
        ds_c is None or m_c is None or ch_c is None
        or dl_col.null_count or du_col.null_count or dp_col.null_count
    ):
        return tab.sort_by([(col, "ascending") for col in GRAPH_SORT_ORDER])

    dl = dl_col.combine_chunks().to_numpy(zero_copy_only=False)
    du = du_col.combine_chunks().to_numpy(zero_copy_only=False)
    dp = dp_col.combine_chunks().to_numpy(zero_copy_only=False)
    ri, ri_7 = _rank_sort_codes(tab.column("rank_in"))
    ro, ro_7 = _rank_sort_codes(tab.column("rank_out"))

    dl_min, dl_max = int(dl.min()), int(dl.max())
    du_min, du_max = int(du.min()), int(du.max())
    dp_min, dp_max = int(dp.min()), int(dp.max())

    if (
        ri_7 and ro_7
        and dl_min >= 0 and dl_max < 1024
        and du_min >= 0 and du_max < (1 << 24)
        and dp_min >= -1 and dp_max <= 1
    ):
        # Single 60-bit uint64 key:
        # [dst_site:3 | mechanism:3 | dst_layer:10 | dst_unit:24 | (dst_pole+1):2 | channel:4 | rank_in:7 | rank_out:7]
        key = ro | (ri << np.uint64(7))
        key |= (np.uint64(ch_c) if isinstance(ch_c, int) else ch_c) << np.uint64(14)
        key |= (dp.astype(np.int16) + 1).astype(np.uint64) << np.uint64(18)
        key |= du.astype(np.uint64) << np.uint64(20)
        key |= dl.astype(np.uint64) << np.uint64(44)
        key |= (np.uint64(m_c) if isinstance(m_c, int) else m_c) << np.uint64(54)
        key |= (np.uint64(ds_c) if isinstance(ds_c, int) else ds_c) << np.uint64(57)
        if (key[1:] >= key[:-1]).all():
            return tab
        return tab.take(np.argsort(key, kind="stable"))

    # Full-range 106-bit (hi, lo) uint64 pair covering arbitrary int16/int32/int8/nullable-int16 values:
    # hi (56 bits): [dst_site:4 | mechanism:4 | (dst_layer+32768):16 | (dst_unit^0x80000000):32]
    # lo (50 bits): [(dst_pole+128):8 | channel:8 | rank_in_17:17 | rank_out_17:17]
    if ri_7:
        ri = np.where(ri == 127, np.uint64(65536), ri + np.uint64(32768))
    if ro_7:
        ro = np.where(ro == 127, np.uint64(65536), ro + np.uint64(32768))
    hi = (du.astype(np.uint32) ^ np.uint32(0x80000000)).astype(np.uint64)
    hi |= (dl.astype(np.int32) + 32768).astype(np.uint64) << np.uint64(32)
    hi |= (np.uint64(m_c) if isinstance(m_c, int) else m_c) << np.uint64(48)
    hi |= (np.uint64(ds_c) if isinstance(ds_c, int) else ds_c) << np.uint64(52)
    lo = ro | (ri << np.uint64(17))
    lo |= (np.uint64(ch_c) if isinstance(ch_c, int) else ch_c) << np.uint64(34)
    lo |= (dp.astype(np.int16) + 128).astype(np.uint64) << np.uint64(42)
    return tab.take(np.lexsort((lo, hi)))


def write_graph(tab: pa.Table, path: Path, *, dedup: bool = False) -> None:
    """Atomically write a canonical ``GRAPH_SCHEMA`` table (zstd L3 + BSS, ``row_group_size=65_536``)."""
    if dedup:
        tab = dedup_bidirectional([tab])
    tab = sort_table(tab)
    write_table(tab, path, row_group_size=GRAPH_ROW_GROUP_SIZE)


def _in_set(col: pa.ChunkedArray, vals: tuple[str, ...]) -> pa.ChunkedArray:
    if len(vals) == 1:
        return pc.equal(col, vals[0])
    return pc.is_in(col, value_set=pa.array(vals, pa.string()))


def stage_owned_mask(tab: pa.Table, stage: str) -> pa.ChunkedArray | None:
    """Boolean mask of rows in ``tab`` owned by per-stage shard ``<stage>_L<m>.parquet``,
    or ``None`` if ``stage`` is not a recognized pipeline stage shard."""
    if stage not in STAGE_SHARDS:
        return None
    if tab.num_rows == 0:
        return pa.chunked_array([pa.array([], pa.bool_())])
    mech = tab.column("mechanism")
    src = tab.column("src_site")
    dst = tab.column("dst_site")
    if stage == "weights_mlp":
        return pc.and_(pc.equal(mech, "weight"), pc.and_(_in_set(src, ("mlp", "head")), _in_set(dst, ("mlp", "head"))))
    if stage == "weights_ov":
        return pc.and_(
            pc.equal(mech, "weight"),
            pc.or_(
                pc.and_(pc.equal(src, "ov"), _in_set(dst, ("mlp", "ov"))),
                pc.and_(pc.equal(src, "mlp"), pc.equal(dst, "ov")),
            ),
        )
    if stage == "weights_qk":
        return pc.and_(pc.equal(mech, "weight"), pc.and_(_in_set(src, ("mlp", "ov")), pc.equal(dst, "qk")))
    if stage == "weights_kq":
        return pc.or_(
            pc.and_(pc.equal(mech, "weight"), pc.and_(_in_set(src, ("mlp", "ov")), _in_set(dst, ("k", "q")))),
            pc.equal(mech, "bilinear_M"),
        )
    if stage == "weights_experts":
        return pc.and_(pc.equal(mech, "weight"), pc.or_(pc.equal(src, "expert"), pc.equal(dst, "expert")))
    if stage == "context_mlp":
        return pc.and_(_in_set(mech, ("context_driven", "context_with")), pc.equal(dst, "mlp"))
    if stage == "context_heads":
        return pc.and_(_in_set(mech, ("context_driven", "context_with")), pc.equal(dst, "head"))
    if stage == "context_experts":
        return pc.and_(_in_set(mech, ("context_driven", "context_with")), pc.equal(dst, "expert"))
    if stage == "context_ov":
        return pc.and_(_in_set(mech, ("context_driven", "context_with")), pc.equal(dst, "ov"))
    if stage == "context_ov_through":
        return pc.and_(pc.equal(mech, "context_through"), pc.equal(dst, "ov"))
    if stage == "context_qk":
        return pc.or_(
            pc.and_(_in_set(mech, ("context_driven", "context_with")), pc.equal(dst, "qk")),
            pc.and_(pc.equal(mech, "context_feed"), pc.and_(pc.equal(src, "qk"), pc.equal(dst, "ov"))),
        )
    if stage == "context_kq":
        return pc.or_(
            pc.or_(
                pc.and_(_in_set(mech, ("context_driven", "context_with")), _in_set(dst, ("k", "q"))),
                pc.and_(pc.equal(mech, "context_feed"), pc.and_(_in_set(src, ("k", "q")), pc.equal(dst, "ov"))),
            ),
            pc.equal(mech, "context_match"),
        )
    return None


_MULTI_GROUP_INMEM_ROWS = 2_000_000


def _partition_table_by_dst_mech(tab: pa.Table) -> dict[tuple[str, str], pa.Table]:
    """Partition ``tab`` by ``(dst_site, mechanism)`` preserving within-group row order (zero-copy ``slice``
    for sorted contiguous runs)."""
    if tab.num_rows == 0:
        return {}
    ds_d = pc.dictionary_encode(tab.column("dst_site")).combine_chunks()
    m_d = pc.dictionary_encode(tab.column("mechanism")).combine_chunks()
    ds_dict = ds_d.dictionary.to_pylist()
    m_dict = m_d.dictionary.to_pylist()
    n_m = len(m_dict)
    if n_m == 0:
        return {}
    codes = (
        ds_d.indices.to_numpy(zero_copy_only=False).astype(np.int64) * n_m
        + m_d.indices.to_numpy(zero_copy_only=False).astype(np.int64)
    )
    n = len(codes)
    cuts = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [n]))
    runs: dict[tuple[str, str], list[pa.Table]] = {}
    for s, e in zip(starts.tolist(), ends.tolist()):
        c = int(codes[s])
        key = (ds_dict[c // n_m], m_dict[c % n_m])
        runs.setdefault(key, []).append(tab.slice(s, e - s))
    return {k: (parts[0] if len(parts) == 1 else pa.concat_tables(parts)) for k, parts in runs.items()}


class _ShardGroups:
    """Single-open reader over one graph Parquet shard for ``coalesce()``.

    - Reads multi-group shards up to ``_MULTI_GROUP_INMEM_ROWS`` rows once into memory and slices zero-copy by
      ``(dst_site, mechanism)`` so a shard is never reopened per group.
    - Keeps one ``pq.ParquetFile`` open for single-group shards or huge multi-group shards, reading only the
      row groups containing each ``(dst_site, mechanism)`` pair in ascending row-group order."""

    def __init__(self, path: Path):
        self._pf: pq.ParquetFile | None = pq.ParquetFile(path)
        meta = self._pf.metadata
        self.num_rows = int(meta.num_rows)
        self._pure_rgs: dict[tuple[str, str], list[int]] = {}
        self._mixed_rgs: dict[tuple[str, str], list[int]] = {}
        self._cached: dict[tuple[str, str], pa.Table] | None = None
        self.pairs: set[tuple[str, str]] = set()
        if self.num_rows == 0:
            self._pf = None
            return
        schema = self._pf.schema_arrow
        ds_i = schema.get_field_index("dst_site")
        m_i = schema.get_field_index("mechanism")
        mixed_all: list[int] = []
        for rg in range(meta.num_row_groups):
            rg_meta = meta.row_group(rg)
            if rg_meta.num_rows == 0:
                continue
            ds_st = rg_meta.column(ds_i).statistics
            m_st = rg_meta.column(m_i).statistics
            if (
                ds_st is not None and ds_st.has_min_max and ds_st.null_count == 0 and ds_st.min == ds_st.max
                and m_st is not None and m_st.has_min_max and m_st.null_count == 0 and m_st.min == m_st.max
            ):
                ds_v = ds_st.min.decode() if isinstance(ds_st.min, bytes) else ds_st.min
                m_v = m_st.min.decode() if isinstance(m_st.min, bytes) else m_st.min
                self._pure_rgs.setdefault((ds_v, m_v), []).append(rg)
            else:
                mixed_all.append(rg)
        for rg in mixed_all:
            sub = self._pf.read_row_group(rg, columns=["dst_site", "mechanism"])
            ds_d = pc.dictionary_encode(sub.column("dst_site")).combine_chunks()
            m_d = pc.dictionary_encode(sub.column("mechanism")).combine_chunks()
            ds_dict = ds_d.dictionary.to_pylist()
            m_dict = m_d.dictionary.to_pylist()
            n_m = len(m_dict)
            if n_m > 0:
                codes = np.unique(
                    ds_d.indices.to_numpy(zero_copy_only=False).astype(np.int64) * n_m
                    + m_d.indices.to_numpy(zero_copy_only=False).astype(np.int64)
                )
                for c in codes.tolist():
                    self._mixed_rgs.setdefault((ds_dict[c // n_m], m_dict[c % n_m]), []).append(rg)
        self.pairs = set(self._pure_rgs) | set(self._mixed_rgs)
        if len(self.pairs) > 1 and self.num_rows <= _MULTI_GROUP_INMEM_ROWS:
            self._cached = _partition_table_by_dst_mech(self._pf.read())
            self._pf = None

    def pop_group(self, ds: str, mech: str) -> pa.Table | None:
        key = (ds, mech)
        if key not in self.pairs:
            return None
        if self._cached is not None:
            return self._cached.pop(key, None)
        assert self._pf is not None
        if len(self.pairs) == 1:
            t = self._pf.read()
            self._pf = None
            return t if t.num_rows > 0 else None
        pure = self._pure_rgs.get(key, ())
        mixed = self._mixed_rgs.get(key, ())
        pure_set = set(pure)
        ordered = sorted((*pure, *mixed))
        parts: list[pa.Table] = []
        i = 0
        while i < len(ordered):
            rg = ordered[i]
            if rg in pure_set:
                run = [rg]
                i += 1
                while i < len(ordered) and ordered[i] in pure_set:
                    run.append(ordered[i])
                    i += 1
                sub = self._pf.read_row_groups(run)
                if sub.num_rows > 0:
                    parts.append(sub)
            else:
                sub = self._pf.read_row_group(rg)
                mask = pc.and_(pc.equal(sub.column("dst_site"), ds), pc.equal(sub.column("mechanism"), mech))
                sub = sub.filter(mask)
                if sub.num_rows > 0:
                    parts.append(sub)
                i += 1
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else pa.concat_tables(parts)

    def close(self) -> None:
        self._pf = None
        if self._cached is not None:
            self._cached.clear()


def _coalesce_layer(
    layer: int,
    fresh: list[tuple[str, Path]],
    target: Path,
    float_cols: list[str],
    other_cols: list[str],
) -> Path | None:
    """Coalesce all shards for a single destination ``layer`` into ``target``."""
    all_known = all(stage in STAGE_SHARDS for stage, _ in fresh)
    existing_reader = _ShardGroups(target) if target.exists() else None
    fresh_readers = [(stage, p, _ShardGroups(p)) for stage, p in fresh]
    try:
        all_pairs = sorted(
            (existing_reader.pairs if existing_reader is not None else set()).union(
                *(r.pairs for _, _, r in fresh_readers)
            )
        )
        if not all_pairs:
            if existing_reader is not None:
                existing_reader.close()
            if target.exists():
                target.unlink()
            for _, p, r in fresh_readers:
                r.close()
                p.unlink(missing_ok=True)
            return None

        tmp = target.with_name(f".{target.name}.{os.getpid()}.{layer}.tmp")
        total_rows = 0
        try:
            with pq.ParquetWriter(
                tmp, GRAPH_SCHEMA,
                compression="zstd", compression_level=3,
                use_dictionary=other_cols if other_cols else False,
                use_byte_stream_split=float_cols if float_cols else False,
            ) as writer:
                for ds, mech in all_pairs:
                    group_tabs: list[pa.Table] = []
                    if existing_reader is not None and (ds, mech) in existing_reader.pairs:
                        existing = existing_reader.pop_group(ds, mech)
                        if existing is not None and existing.num_rows > 0:
                            drop_mask = None
                            for stage, _ in fresh:
                                m = stage_owned_mask(existing, stage)
                                if m is not None:
                                    drop_mask = m if drop_mask is None else pc.or_(drop_mask, m)
                            if drop_mask is not None:
                                filtered = existing.filter(pc.invert(drop_mask))
                                del existing, drop_mask
                                existing = filtered
                                del filtered
                            if existing.num_rows > 0:
                                group_tabs.append(existing)
                        del existing
                    for _, _, r in fresh_readers:
                        if (ds, mech) not in r.pairs:
                            continue
                        t = r.pop_group(ds, mech)
                        if t is not None and t.num_rows > 0:
                            group_tabs.append(t)
                        del t
                    if not group_tabs:
                        continue
                    if all_known:
                        if len(group_tabs) == 1:
                            # Single shard already sorted by write_graph (and filter preserves order).
                            g = group_tabs[0]
                        else:
                            g = sort_table(pa.concat_tables(group_tabs))
                    else:
                        g = sort_table(dedup_bidirectional(group_tabs))
                    del group_tabs
                    writer.write_table(g, row_group_size=GRAPH_ROW_GROUP_SIZE)
                    total_rows += g.num_rows
                    del g
            if existing_reader is not None:
                existing_reader.close()
            for _, _, r in fresh_readers:
                r.close()
            if total_rows > 0:
                os.replace(tmp, target)
                res = target
            else:
                tmp.unlink(missing_ok=True)
                if target.exists():
                    target.unlink()
                res = None
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        for _, p in fresh:
            p.unlink(missing_ok=True)
        return res
    finally:
        if existing_reader is not None:
            existing_reader.close()
        for _, _, r in fresh_readers:
            r.close()


def _host_ram_bytes() -> int | None:
    """Available host RAM budget base in bytes: ``HOST_RAM_PER_GPU_GB`` env var if set, else ``psutil`` or
    ``os.sysconf`` physical RAM."""
    env = os.environ.get("HOST_RAM_PER_GPU_GB", "").strip()
    if env:
        try:
            gb = float(env)
            if gb > 0:
                return int(gb * (1 << 30))
        except ValueError:
            pass
    try:
        import psutil
        total = int(psutil.virtual_memory().total)
        if total > 0:
            return total
    except Exception:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (AttributeError, ValueError, OSError):
        pass
    return None


def _coalesce_ram_budget() -> int:
    """RAM budget (bytes) for concurrent layer coalescing: 15% of host RAM (or ``HOST_RAM_PER_GPU_GB``), clamped to
    ``[2 GiB, 16 GiB]``."""
    floor_bytes = 2 << 30
    ceil_bytes = 16 << 30
    host = _host_ram_bytes()
    if host is None:
        return floor_bytes
    return max(floor_bytes, min(ceil_bytes, int(0.15 * host)))


def coalesce(model: str = MODEL) -> list[Path]:
    """Partition-aware streaming merge of per-stage shards (``<stage>_L<m>.parquet``, plus any existing
    ``L<m>.parquet``) into one canonical ``graph/L<m>.parquet`` per destination layer.

    Streams one ``(dst_site, mechanism)`` group at a time in canonical sorted order through a single
    ``pq.ParquetWriter`` (skipping redundant re-sorts when a group comes from a single already-sorted shard and
    reading each multi-group shard once per layer), parallelized across destination layers with bounded RAM.
    When ``L<m>.parquet`` already exists alongside fresh ``<stage>_L<m>.parquet`` shards, rows owned by each present
    stage are filtered out of ``L<m>.parquet`` before merging the fresh shards so re-running a stage replaces its
    edges cleanly with zero zombie rows while leaving other stages untouched. Known disjoint stages concatenate
    directly; unrecognized shard names fall back to ``dedup_bidirectional``."""
    gdir = graph_dir(model)
    if not gdir.is_dir():
        return []
    by_layer: dict[int, list[tuple[str | None, Path]]] = {}
    for p in sorted(gdir.glob("*.parquet")):
        stem = p.stem
        if stem.startswith("L") and stem[1:].isdigit():
            by_layer.setdefault(int(stem[1:]), []).append((None, p))
        elif "_L" in stem and stem.rsplit("_L", 1)[1].isdigit():
            stage, l_str = stem.rsplit("_L", 1)
            by_layer.setdefault(int(l_str), []).append((stage, p))
    float_cols, other_cols = _parquet_leaf_paths(GRAPH_SCHEMA)
    written: list[tuple[int, Path]] = []
    work: list[tuple[int, list[tuple[str, Path]], Path, int]] = []
    for l, items in sorted(by_layer.items()):
        target = graph_path(None, l, model)
        fresh = [(stage, p) for stage, p in items if stage is not None]
        if not fresh:
            written.append((l, target))
            continue
        layer_bytes = sum(p.stat().st_size for _, p in items if p.exists())
        work.append((l, fresh, target, layer_bytes))

    if len(work) <= 1:
        for l, fresh, target, _ in work:
            res = _coalesce_layer(l, fresh, target, float_cols, other_cols)
            if res is not None:
                written.append((l, res))
    else:
        max_layer_bytes = max(b for _, _, _, b in work)
        # Bound concurrent layers to a safe fraction of host RAM so large MoE shards still coalesce in parallel.
        ram_cap = max(1, _coalesce_ram_budget() // max(1, max_layer_bytes * 4))
        n_workers = min(8, os.cpu_count() or 4, len(work), ram_cap)
        # Schedule largest layers first (LPT) so stragglers start immediately.
        work_lpt = sorted(work, key=lambda item: item[3], reverse=True)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [
                (l, pool.submit(_coalesce_layer, l, fresh, target, float_cols, other_cols))
                for l, fresh, target, _ in work_lpt
            ]
            for l, fut in futs:
                res = fut.result()
                if res is not None:
                    written.append((l, res))

    written.sort(key=lambda item: item[0])
    return [p for _, p in written]


# ---------------------------------------------------------------- encoders from dense [N, K] ranked tensors

def from_pole_in(
    src_site: str,
    dst_site: str,
    dst_layer: int,
    dst_units: np.ndarray,
    dst_poles: np.ndarray,
    ids: torch.Tensor,
    value: torch.Tensor,
    f_src: int,
    p_src: int,
    channel: str,
    mechanism: str,
    aux: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
) -> pa.Table:
    """Encode an incoming top-``K`` pole list ``[N, K]`` (``ids = layer * (p_src * f_src) + row``) into canonical edges."""
    if ids.numel() == 0 or f_src <= 0:
        return empty_table()
    ok = (ids >= 0) if valid is None else (valid & (ids >= 0))
    if not ok.any():
        return empty_table()
    row_i, rnk = ok.nonzero(as_tuple=True)
    row_np, rnk_np = row_i.cpu().numpy(), rnk.cpu().numpy().astype(np.int16)
    id_v = ids[row_i, rnk].long().cpu().numpy()
    pf = p_src * f_src
    sl = (id_v // pf).astype(np.int16)
    rem = id_v % pf
    su = (rem % f_src).astype(np.int32)
    sp = (1 - 2 * (rem // f_src)).astype(np.int8)
    val_np = value[row_i, rnk].float().cpu().numpy()
    aux_np = None if aux is None else aux[row_i, rnk].float().cpu().numpy()
    return make_table(
        src_site=src_site, src_layer=sl, src_unit=su, src_pole=sp,
        dst_site=dst_site, dst_layer=np.full(len(row_np), dst_layer, dtype=np.int16),
        dst_unit=dst_units[row_np], dst_pole=dst_poles[row_np],
        channel=channel, mechanism=mechanism, value=val_np, aux=aux_np,
        rank_in=rnk_np, rank_out=None,
    )


def from_pole_out(
    src_site: str,
    src_layer: int,
    src_units: np.ndarray,
    src_poles: np.ndarray,
    dst_site: str,
    ids: torch.Tensor,
    value: torch.Tensor,
    f_dst: int,
    p_dst: int,
    channel: str,
    mechanism: str,
    aux: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
    filter_dst_layer: int | None = None,
) -> pa.Table:
    """Encode an outgoing top-``K`` pole list ``[N, K]`` (``ids = layer * (p_dst * f_dst) + row``) into canonical edges."""
    if ids.numel() == 0 or f_dst <= 0:
        return empty_table()
    ok = (ids >= 0) if valid is None else (valid & (ids >= 0))
    if filter_dst_layer is not None:
        pf = p_dst * f_dst
        ok = ok & (ids.div(pf, rounding_mode="floor") == filter_dst_layer)
    if not ok.any():
        return empty_table()
    row_i, rnk = ok.nonzero(as_tuple=True)
    row_np, rnk_np = row_i.cpu().numpy(), rnk.cpu().numpy().astype(np.int16)
    id_v = ids[row_i, rnk].long().cpu().numpy()
    pf = p_dst * f_dst
    dl = (id_v // pf).astype(np.int16)
    rem = id_v % pf
    du = (rem % f_dst).astype(np.int32)
    dp = (1 - 2 * (rem // f_dst)).astype(np.int8)
    val_np = value[row_i, rnk].float().cpu().numpy()
    aux_np = None if aux is None else aux[row_i, rnk].float().cpu().numpy()
    return make_table(
        src_site=src_site, src_layer=np.full(len(row_np), src_layer, dtype=np.int16),
        src_unit=src_units[row_np], src_pole=src_poles[row_np],
        dst_site=dst_site, dst_layer=dl, dst_unit=du, dst_pole=dp,
        channel=channel, mechanism=mechanism, value=val_np, aux=aux_np,
        rank_in=None, rank_out=rnk_np,
    )


def from_unit_out(
    src_site: str,
    src_layer: int,
    src_units: np.ndarray,
    src_poles: np.ndarray,
    dst_site: str,
    lists: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    n_dst: int,
    channel: str,
    sign_grid: torch.Tensor | None = None,
    filter_dst_layer: int | None = None,
) -> pa.Table:
    """Encode an outgoing top-``K`` unit list ``(score, ids, push, cos)`` (``ids = layer * n_dst + unit``, for OV/QK/K/Q
    targets) into canonical weight edges.
    - When opposite poles read opposite signs (``sp != sm``), emits the pushed pole (``+1`` or ``-1``) with positive ``push``/``cos``.
    - When both poles share a sign (OV gate ``"g"`` or one-sided DeltaNet ``"v"``), emits BOTH ``dst_pole = +1`` and
      ``dst_pole = -1`` with ``sp * push`` / ``sp * cos`` so ``pole == 0`` stays strictly reserved for unsigned blocks
      (``head`` / ``expert``) and weight edges join 1-to-1 with ``context_driven``."""
    score, ids, push, cos = lists
    ok = score > 0
    if filter_dst_layer is not None:
        ok = ok & (ids.div(n_dst, rounding_mode="floor") == filter_dst_layer)
    if not ok.any():
        return empty_table()
    row_i, rnk = ok.nonzero(as_tuple=True)
    id_v = ids[row_i, rnk].long()
    dl = id_v.div(n_dst, rounding_mode="floor")
    du = id_v % n_dst
    c_v = cos[row_i, rnk].float()
    p_v = push[row_i, rnk].float()
    row_np = row_i.cpu().numpy()
    rnk_np = rnk.cpu().numpy().astype(np.int16)
    dl_np = dl.cpu().numpy().astype(np.int16)
    du_np = du.cpu().numpy().astype(np.int32)

    if sign_grid is not None:
        sp = sign_grid[dl, 0, du].to(c_v.dtype)
        sm = sign_grid[dl, 1, du].to(c_v.dtype)
        opp = (sp != sm).cpu().numpy()
        parts = []
        if opp.any():
            m = torch.from_numpy(opp)
            dp_opp = torch.where(c_v[m] >= 0, sp[m], sm[m]).to(torch.int8).cpu().numpy()
            sgn_opp = torch.where(c_v[m] >= 0, 1.0, -1.0)
            parts.append(make_table(
                src_site=src_site, src_layer=np.full(int(opp.sum()), src_layer, dtype=np.int16),
                src_unit=src_units[row_np[opp]], src_pole=src_poles[row_np[opp]],
                dst_site=dst_site, dst_layer=dl_np[opp], dst_unit=du_np[opp], dst_pole=dp_opp,
                channel=channel, mechanism="weight",
                value=(sgn_opp * p_v[m]).cpu().numpy(), aux=(sgn_opp * c_v[m]).cpu().numpy(),
                rank_in=None, rank_out=rnk_np[opp],
            ))
        if (~opp).any():
            sh = ~opp
            m = torch.from_numpy(sh)
            sgn_sh = sp[m]
            v_sh = (sgn_sh * p_v[m]).cpu().numpy()
            a_sh = (sgn_sh * c_v[m]).cpu().numpy()
            n_sh = int(sh.sum())
            for dp_v in (1, -1):
                parts.append(make_table(
                    src_site=src_site, src_layer=np.full(n_sh, src_layer, dtype=np.int16),
                    src_unit=src_units[row_np[sh]], src_pole=src_poles[row_np[sh]],
                    dst_site=dst_site, dst_layer=dl_np[sh], dst_unit=du_np[sh],
                    dst_pole=np.full(n_sh, dp_v, dtype=np.int8),
                    channel=channel, mechanism="weight", value=v_sh, aux=a_sh,
                    rank_in=None, rank_out=rnk_np[sh],
                ))
        return pa.concat_tables(parts) if len(parts) > 1 else parts[0]

    is_signed = channel in ("v", "k", "q")
    if is_signed:
        dp = torch.where(c_v >= 0, 1, -1).to(torch.int8)
        sgn = dp.to(c_v.dtype)
        return make_table(
            src_site=src_site, src_layer=np.full(len(row_np), src_layer, dtype=np.int16),
            src_unit=src_units[row_np], src_pole=src_poles[row_np],
            dst_site=dst_site, dst_layer=dl_np, dst_unit=du_np, dst_pole=dp.cpu().numpy(),
            channel=channel, mechanism="weight",
            value=(sgn * p_v).cpu().numpy(), aux=(sgn * c_v).cpu().numpy(),
            rank_in=None, rank_out=rnk_np,
        )
    # Shared unsigned channel (e.g. gate "g" without sign_grid): emit both +1 and -1 poles.
    parts = [make_table(
        src_site=src_site, src_layer=np.full(len(row_np), src_layer, dtype=np.int16),
        src_unit=src_units[row_np], src_pole=src_poles[row_np],
        dst_site=dst_site, dst_layer=dl_np, dst_unit=du_np, dst_pole=np.full(len(row_np), dp_v, dtype=np.int8),
        channel=channel, mechanism="weight", value=p_v.cpu().numpy(), aux=c_v.cpu().numpy(),
        rank_in=None, rank_out=rnk_np,
    ) for dp_v in (1, -1)]
    return pa.concat_tables(parts)


def from_unsigned_in(
    src_site: str,
    dst_site: str,
    dst_layer: int,
    dst_units: np.ndarray,
    dst_poles: np.ndarray,
    ids: torch.Tensor,
    value: torch.Tensor,
    stride_src: int,
    channel: str,
    mechanism: str,
    aux: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
) -> pa.Table:
    """Encode an incoming top-``K`` unsigned list (heads or experts: ``ids = layer * stride_src + unit``, ``pole = 0``)."""
    if ids.numel() == 0 or stride_src <= 0:
        return empty_table()
    ok = (ids >= 0) if valid is None else (valid & (ids >= 0))
    if not ok.any():
        return empty_table()
    row_i, rnk = ok.nonzero(as_tuple=True)
    row_np, rnk_np = row_i.cpu().numpy(), rnk.cpu().numpy().astype(np.int16)
    id_v = ids[row_i, rnk].long().cpu().numpy()
    sl = (id_v // stride_src).astype(np.int16)
    su = (id_v % stride_src).astype(np.int32)
    val_np = value[row_i, rnk].float().cpu().numpy()
    aux_np = None if aux is None else aux[row_i, rnk].float().cpu().numpy()
    return make_table(
        src_site=src_site, src_layer=sl, src_unit=su, src_pole=np.zeros(len(row_np), dtype=np.int8),
        dst_site=dst_site, dst_layer=np.full(len(row_np), dst_layer, dtype=np.int16),
        dst_unit=dst_units[row_np], dst_pole=dst_poles[row_np],
        channel=channel, mechanism=mechanism, value=val_np, aux=aux_np,
        rank_in=rnk_np, rank_out=None,
    )


def from_unsigned_out(
    src_site: str,
    src_layer: int,
    src_units: np.ndarray,
    src_poles: np.ndarray,
    dst_site: str,
    ids: torch.Tensor,
    value: torch.Tensor,
    stride_dst: int,
    channel: str,
    mechanism: str,
    aux: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
    filter_dst_layer: int | None = None,
) -> pa.Table:
    """Encode an outgoing top-``K`` unsigned list (heads or experts: ``ids = layer * stride_dst + unit``, ``pole = 0``)."""
    if ids.numel() == 0 or stride_dst <= 0:
        return empty_table()
    ok = (ids >= 0) if valid is None else (valid & (ids >= 0))
    if filter_dst_layer is not None:
        ok = ok & (ids.div(stride_dst, rounding_mode="floor") == filter_dst_layer)
    if not ok.any():
        return empty_table()
    row_i, rnk = ok.nonzero(as_tuple=True)
    row_np, rnk_np = row_i.cpu().numpy(), rnk.cpu().numpy().astype(np.int16)
    id_v = ids[row_i, rnk].long().cpu().numpy()
    dl = (id_v // stride_dst).astype(np.int16)
    du = (id_v % stride_dst).astype(np.int32)
    val_np = value[row_i, rnk].float().cpu().numpy()
    aux_np = None if aux is None else aux[row_i, rnk].float().cpu().numpy()
    return make_table(
        src_site=src_site, src_layer=np.full(len(row_np), src_layer, dtype=np.int16),
        src_unit=src_units[row_np], src_pole=src_poles[row_np],
        dst_site=dst_site, dst_layer=dl, dst_unit=du, dst_pole=np.zeros(len(row_np), dtype=np.int8),
        channel=channel, mechanism=mechanism, value=val_np, aux=aux_np,
        rank_in=None, rank_out=rnk_np,
    )


def head_top_to_table(
    dst_site: str,
    dst_layer: int,
    dst_units: np.ndarray,
    dst_poles: np.ndarray,
    mean_heads: torch.Tensor,
    H: int,
    silent: torch.Tensor,
    channel: str,
    mechanism: str = "context_driven",
) -> pa.Table:
    """Top-``TOP`` upstream head shares from ``mean_heads`` ``[N, nh*H]`` directly into canonical edges."""
    if mean_heads.numel() == 0:
        return empty_table()
    k = min(TOP, mean_heads.shape[1])
    v, idx = mean_heads.abs().topk(k, dim=1)
    share = mean_heads.gather(1, idx)
    ok = (v > 0) & (~silent[:, None])
    return from_unsigned_in(
        src_site="head", dst_site=dst_site, dst_layer=dst_layer,
        dst_units=dst_units, dst_poles=dst_poles,
        ids=idx, value=share, stride_src=H, channel=channel, mechanism=mechanism, valid=ok,
    )


# ---------------------------------------------------------------- query helpers

def _layer_files(layer: int, model: str = MODEL, name: str | None = None) -> list[Path]:
    """Files in ``graph/`` holding destination layer ``layer`` (supports both pre-coalesce and coalesced ``L<m>.parquet``)."""
    gdir = graph_dir(model)
    if not gdir.is_dir():
        return []
    if name is not None:
        specific = graph_path(name, layer, model)
        if specific.exists():
            return [specific]
        coalesced = graph_path(None, layer, model)
        return [coalesced] if coalesced.exists() else []
    paths = []
    coalesced = graph_path(None, layer, model)
    if coalesced.exists():
        paths.append(coalesced)
    paths += [p for p in sorted(gdir.glob(f"*_L{layer:02d}.parquet")) if p != coalesced]
    return paths


def _parse_graph_file(p: Path) -> tuple[str | None, int | None]:
    """Return ``(stage_or_None, dst_layer_or_None)`` for a Parquet file in ``graph/``."""
    stem = p.stem
    if stem.startswith("L") and stem[1:].isdigit():
        return None, int(stem[1:])
    if "_L" in stem and stem.rsplit("_L", 1)[1].isdigit():
        stage, l_str = stem.rsplit("_L", 1)
        return stage, int(l_str)
    return None, None


def _filter_coalesced(tab: pa.Table, stages: list[str]) -> pa.Table:
    """Filter out rows in coalesced ``L<m>.parquet`` owned by any coexisting ``<stage>_L<m>.parquet`` shard
    (matching ``coalesce()``'s ownership semantics so incremental queries never return duplicate edges)."""
    if tab.num_rows == 0 or not stages:
        return tab
    drop_mask = None
    for stage in stages:
        m = stage_owned_mask(tab, stage)
        if m is not None:
            drop_mask = m if drop_mask is None else pc.or_(drop_mask, m)
    return tab if drop_mask is None else tab.filter(pc.invert(drop_mask))


def _read_layer_filtered(layer: int, model: str = MODEL, *, filters=None) -> list[pa.Table]:
    """Read all graph rows for destination ``layer``, excluding rows from ``L<layer>.parquet`` shadowed by
    coexisting ``<stage>_L<layer>.parquet`` shards."""
    paths = _layer_files(layer, model)
    if not paths:
        return []
    coalesced: Path | None = None
    shards: list[tuple[str, Path]] = []
    for p in paths:
        stage, _ = _parse_graph_file(p)
        if stage is None:
            coalesced = p
        else:
            shards.append((stage, p))
    tabs: list[pa.Table] = []
    if coalesced is not None:
        t = pq.read_table(coalesced, filters=filters)
        if shards:
            t = _filter_coalesced(t, [s for s, _ in shards])
        if t.num_rows:
            tabs.append(t)
    for _, p in shards:
        t = pq.read_table(p, filters=filters)
        if t.num_rows:
            tabs.append(t)
    return tabs


def _read_layers_ge_filtered(min_layer: int, model: str = MODEL, *, filters=None) -> list[pa.Table]:
    """Read all graph rows across destination layers ``>= min_layer``, excluding rows from each ``L<dl>.parquet``
    shadowed by coexisting ``<stage>_L<dl>.parquet`` shards."""
    gdir = graph_dir(model)
    if not gdir.is_dir():
        return []
    by_layer: dict[int, tuple[Path | None, list[tuple[str, Path]]]] = {}
    extra: list[Path] = []
    for p in sorted(gdir.glob("*.parquet")):
        stage, dl = _parse_graph_file(p)
        if dl is None:
            extra.append(p)
            continue
        if dl < min_layer:
            continue
        coal, sh = by_layer.setdefault(dl, (None, []))
        if stage is None:
            by_layer[dl] = (p, sh)
        else:
            sh.append((stage, p))
    tabs: list[pa.Table] = []
    for dl in sorted(by_layer):
        coal, sh = by_layer[dl]
        if coal is not None:
            t = pq.read_table(coal, filters=filters)
            if sh:
                t = _filter_coalesced(t, [s for s, _ in sh])
            if t.num_rows:
                tabs.append(t)
        for _, p in sh:
            t = pq.read_table(p, filters=filters)
            if t.num_rows:
                tabs.append(t)
    for p in extra:
        t = pq.read_table(p, filters=filters)
        if t.num_rows:
            tabs.append(t)
    return tabs


def read_part(name: str | None, layer: int, model: str = MODEL, *, filters=None) -> pa.Table:
    """Read destination layer ``layer`` from ``graph/<name>_L<layer>.parquet`` (falling back to coalesced
    ``graph/L<layer>.parquet``), optionally with PyArrow filters."""
    if name is None:
        tabs = _read_layer_filtered(layer, model, filters=filters)
        return pa.concat_tables(tabs) if tabs else empty_table()
    paths = _layer_files(layer, model, name=name)
    tabs = [t for p in paths if (t := pq.read_table(p, filters=filters)).num_rows]
    return pa.concat_tables(tabs) if tabs else empty_table()


def read_incoming(layer: int, dst_site: str, model: str = MODEL, *,
                  src_site: str | None = None, mechanism: str | None = None,
                  channel: str | None = None) -> pa.Table:
    """Read all incoming edges targeting ``(dst_site, layer)``."""
    flts = [("dst_site", "=", dst_site), ("dst_layer", "=", layer)]
    if src_site is not None:
        flts.append(("src_site", "=", src_site))
    if mechanism is not None:
        flts.append(("mechanism", "=", mechanism))
    if channel is not None:
        flts.append(("channel", "=", channel))
    tabs = _read_layer_filtered(layer, model, filters=flts)
    return pa.concat_tables(tabs) if tabs else empty_table()


def read_outgoing(layer: int, src_site: str, model: str = MODEL, *,
                  dst_site: str | None = None, mechanism: str | None = None,
                  channel: str | None = None) -> pa.Table:
    """Read all outgoing edges originating from ``(src_site, layer)`` across destination layers ``>= layer``."""
    flts = [("src_site", "=", src_site), ("src_layer", "=", layer)]
    if dst_site is not None:
        flts.append(("dst_site", "=", dst_site))
    if mechanism is not None:
        flts.append(("mechanism", "=", mechanism))
    if channel is not None:
        flts.append(("channel", "=", channel))
    tabs = _read_layers_ge_filtered(layer, model, filters=flts)
    return pa.concat_tables(tabs) if tabs else empty_table()


def for_unit(site: str, layer: int, unit: int, pole: int = 0, model: str = MODEL) -> dict[str, pa.Table]:
    """Return ``{"in": Table, "out": Table}`` of all graph edges entering or leaving one unit."""
    in_flt = [("dst_site", "=", site), ("dst_layer", "=", layer), ("dst_unit", "=", unit), ("dst_pole", "=", pole)]
    out_flt = [("src_site", "=", site), ("src_layer", "=", layer), ("src_unit", "=", unit), ("src_pole", "=", pole)]
    in_tabs = _read_layer_filtered(layer, model, filters=in_flt)
    out_tabs = _read_layers_ge_filtered(layer, model, filters=out_flt)
    return {
        "in": pa.concat_tables(in_tabs) if in_tabs else empty_table(),
        "out": pa.concat_tables(out_tabs) if out_tabs else empty_table(),
    }


def top_in_ids(
    part: str | None,
    layer: int,
    n_units: int,
    p_dst: int,
    f_src: int,
    p_src: int,
    k: int = TOP,
    *,
    src_site: str = "mlp",
    dst_site: str = "mlp",
    mechanism: str = "weight",
    channel: str = "read",
    model: str = MODEL,
) -> torch.Tensor:
    """Reconstruct a dense ``[p_dst * n_units, k]`` tensor of incoming global pole ids
    ``src_layer * p_src * f_src + src_unit + f_src * (src_pole < 0)`` ordered by ``rank_in`` (−1 where none).
    Works seamlessly on both uncoalesced ``<part>_L<layer>.parquet`` and coalesced ``L<layer>.parquet``."""
    flts = [("src_site", "=", src_site), ("dst_site", "=", dst_site),
            ("dst_layer", "=", layer), ("mechanism", "=", mechanism),
            ("channel", "=", channel),
            ("rank_in", ">=", 0), ("rank_in", "<", k)]
    t = read_part(part, layer, model, filters=flts)
    out = torch.full((p_dst * n_units, k), -1, dtype=torch.long)
    if t.num_rows == 0:
        return out
    du = t.column("dst_unit").to_numpy(zero_copy_only=False).astype(np.int64)
    dp = t.column("dst_pole").to_numpy(zero_copy_only=False)
    ri = _rank_to_sentinel(t.column("rank_in")).astype(np.int64)
    sl = t.column("src_layer").to_numpy(zero_copy_only=False).astype(np.int64)
    su = t.column("src_unit").to_numpy(zero_copy_only=False).astype(np.int64)
    sp = t.column("src_pole").to_numpy(zero_copy_only=False)
    valid = ri < k
    du, dp, ri, sl, su, sp = du[valid], dp[valid], ri[valid], sl[valid], su[valid], sp[valid]
    pid = sl * (p_src * f_src) + su + (f_src * (sp < 0) if p_src == 2 else 0)
    row = du + (n_units * (dp < 0) if p_dst == 2 else 0)
    out[torch.from_numpy(row), torch.from_numpy(ri)] = torch.from_numpy(pid)
    return out


def format_unit(site: str, layer: int, unit: int, pole: int, model: str = MODEL) -> str:
    """Format a unit address as ``L12 mlp7934 −``, ``L20Q17``/``L21V19``, or ``L24MLP17``."""
    if site == "head":
        from neuron_lens.models import geometry
        return geometry.head_id(model, layer, unit)
    if site == "expert":
        return f"L{layer}MLP{unit}"
    mark = UNIT.get(site, site)
    ps = "+" if pole > 0 else "−" if pole < 0 else "±"
    return f"L{layer} {mark}{unit} {ps}"


def format_edges(tab: pa.Table, direction: str, k: int = 6, model: str = MODEL) -> str:
    """Format the top ``k`` rows of a single-mechanism/channel slice of ``for_unit``."""
    if tab.num_rows == 0:
        return ""
    rank_col = "rank_in" if direction == "in" else "rank_out"
    vals = np.abs(tab.column("value").to_numpy(zero_copy_only=False))
    rnk = _rank_to_sentinel(tab.column(rank_col))
    if (rnk < _RANK_SENTINEL).any():
        order = np.lexsort((-vals, rnk))[:k]
    else:
        order = np.argsort(-vals)[:k]
    pre = "src_" if direction == "in" else "dst_"
    sl = tab.column(f"{pre}site").to_pylist()
    ll = tab.column(f"{pre}layer").to_pylist()
    ul = tab.column(f"{pre}unit").to_pylist()
    pl = tab.column(f"{pre}pole").to_pylist()
    vl = tab.column("value").to_pylist()
    return " | ".join(f"{format_unit(sl[i], ll[i], ul[i], pl[i], model=model)} {vl[i]:.2f}" for i in order)
