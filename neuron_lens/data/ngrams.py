"""Zero-extra-forward-pass streaming n-gram and skip-bigram trigger mining for ``06_activations.py``.

Given a pass's collected top firings (``top_val``, ``top_doc``, ``top_pos``) and the flat activation
corpus (``tokens``, ``doc_start``), mines multi-token triggers ending at (or immediately preceding)
each pole's firing positions across five lag patterns:

- ``(1, 0)``: adjacent bigram ``(t_{p-1}, t_p)``
- ``(2, 0)``: 1-skip bigram ``(t_{p-2}, ·, t_p)``
- ``(3, 0)``: 2-skip bigram ``(t_{p-3}, ·, ·, t_p)``
- ``(2, 1)``: preceding bigram ``(t_{p-2}, t_{p-1}) →``
- ``(2, 1, 0)``: adjacent trigram ``(t_{p-2}, t_{p-1}, t_p)``

Candidate n-grams occurring at least ``MIN_COUNT`` times in a pole's top firings are scored against
their exact corpus frequencies (computed in one bounded-memory chunked scan over the flat corpus,
strictly respecting document boundaries) by enrichment lift ``(c_top / n_fired) / (c_corp / N_valid)``.
"""
from __future__ import annotations

import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

PATTERNS: tuple[tuple[int, ...], ...] = (
    (1, 0),
    (2, 0),
    (3, 0),
    (2, 1),
    (2, 1, 0),
)
MIN_COUNT = 2
MAX_INT64_TRIGRAM_VOCAB = 2_000_000  # 2_000_000^3 = 8e18 < 2^63 - 1


def _pack(cols: list[np.ndarray], v_stride: int) -> np.ndarray:
    """Pack ``k`` aligned int64 token columns into one sortable 1D ``int64`` key array."""
    vs = np.int64(v_stride)
    k = len(cols)
    if k == 2:
        return cols[0].astype(np.int64, copy=False) * vs + cols[1].astype(np.int64, copy=False)
    if k == 3:
        return (cols[0].astype(np.int64, copy=False) * vs + cols[1].astype(np.int64, copy=False)) * vs + cols[2].astype(np.int64, copy=False)
    raise ValueError(f"unsupported pattern width {k}")


def unpack_key(key: int, width: int, v_stride: int) -> tuple[int, ...]:
    """Decode a packed ``int64`` n-gram key into ``(tok_0, ..., tok_{width-1})``."""
    if width == 2:
        a, b = divmod(int(key), v_stride)
        return (a, b)
    if width == 3:
        ab, c = divmod(int(key), v_stride)
        a, b = divmod(ab, v_stride)
        return (a, b, c)
    raise ValueError(f"unsupported pattern width {width}")


def _extract_unit_cands(val: np.ndarray, doc: np.ndarray, pos: np.ndarray,
                        flat_np: np.ndarray, start_np: np.ndarray,
                        v_stride: int, min_count: int = MIN_COUNT) -> tuple[list[tuple[int, list[tuple[tuple[int, ...], int, int]]]], dict[tuple[int, ...], set[int]]]:
    """Extract per-pole ``(n_fired, [(pat, key, count), ...])`` from ``val, doc, pos`` ``[P, K, f]``."""
    P, K, f = val.shape
    if len(flat_np) == 0 or len(start_np) < 2:
        return [(0, []) for _ in range(P * f)], {pat: set() for pat in PATTERNS}
    use_int64 = v_stride <= MAX_INT64_TRIGRAM_VOCAB
    fired_mask = (val > 0) & (doc >= 0) & (pos >= 0)
    n_fired_arr = fired_mask.sum(axis=1)  # [P, f]
    cand_sets: dict[tuple[int, ...], set] = {pat: set() for pat in PATTERNS}
    if K < min_count:
        return [(int(nf), []) for nf in n_fired_arr.ravel().tolist()], cand_sets

    # Transpose to [P, f, K] contiguous along K once so per-pattern sorting runs in C without extra transposes
    pos_t = np.ascontiguousarray(pos.transpose(0, 2, 1))
    fired_t = np.ascontiguousarray(fired_mask.transpose(0, 2, 1))
    flat_base_t = start_np[doc.clip(0, len(start_np) - 2)].transpose(0, 2, 1) + pos_t  # [P, f, K]
    max_idx = len(flat_np) - 1
    toks_t = [np.ascontiguousarray(flat_np[(flat_base_t - lag).clip(0, max_idx)].astype(np.int64)) for lag in range(4)]

    if use_int64:
        # Per-pole candidate lists in standard pole-major order (p = 0..P-1, nn = 0..f-1)
        pole_entries: list[list[tuple[tuple[int, ...], int, int]]] = [[] for _ in range(P * f)]
        step = max(1, min_count - 1)
        for pat in PATTERNS:
            need = max(pat)
            ok_t = fired_t & (pos_t >= need)
            keys = _pack([toks_t[lag] for lag in pat], v_stride)
            s = np.where(ok_t, keys, np.int64(-1))
            s.sort(axis=-1)
            if min_count <= 1:
                has_cand = s[..., -1] >= 0
            else:
                has_cand = ((s[..., step:] == s[..., :-step]) & (s[..., step:] >= 0)).any(axis=-1)
            hits_p, hits_n = np.nonzero(has_cand)
            if len(hits_p) == 0:
                continue
            flat_idx = hits_p * f + hits_n
            rows = s[hits_p, hits_n]  # [M, K], sorted ascending per row, -1 for invalid
            m_hits = len(hits_p)
            # Pad each row with -2 sentinel so flattened runs never bleed across rows
            padded = np.full((m_hits, K + 1), -2, dtype=np.int64)
            padded[:, :K] = rows
            flat = padded.ravel()
            change = np.empty(flat.size + 1, dtype=bool)
            change[0] = True
            change[1:-1] = flat[1:] != flat[:-1]
            change[-1] = True
            idx = np.flatnonzero(change)
            starts = idx[:-1]
            counts = np.diff(idx)
            vals = flat[starts]
            keep = (vals >= 0) & (counts >= min_count)
            k_poles = flat_idx[starts[keep] // (K + 1)].tolist()
            k_vals = vals[keep].tolist()
            k_cnts = counts[keep].tolist()
            cand_sets[pat].update(k_vals)
            for pi, kv, cnt in zip(k_poles, k_vals, k_cnts):
                pole_entries[pi].append((pat, kv, cnt))
        return list(zip(n_fired_arr.ravel().tolist(), pole_entries)), cand_sets

    # Rare fallback for vocab > 2M (tuple keys)
    packed_by_pat = {
        pat: (np.stack([toks_t[lag] for lag in pat], axis=-1), fired_t & (pos_t >= max(pat)))
        for pat in PATTERNS
    }
    pole_out: list[tuple[int, list[tuple[tuple[int, ...], tuple[int, ...], int]]]] = []
    for p in range(P):
        for nn in range(f):
            nf = int(n_fired_arr[p, nn])
            if nf < min_count:
                pole_out.append((nf, []))
                continue
            entries = []
            for pat in PATTERNS:
                keys, ok_t = packed_by_pat[pat]
                m = ok_t[p, nn]
                if int(m.sum()) < min_count:
                    continue
                vals_t = [tuple(r) for r in keys[p, nn, m].tolist()]
                for k_val, cnt in Counter(vals_t).items():
                    if cnt >= min_count:
                        entries.append((pat, k_val, cnt))
                        cand_sets[pat].add(k_val)
            pole_out.append((nf, entries))
    return pole_out, cand_sets


def _default_workers(max_workers: int | None = None) -> int:
    if max_workers is not None:
        return max(1, int(max_workers))
    return min(8, os.cpu_count() or 1)


def _count_pat_chunk(pat: tuple[int, ...], ok: np.ndarray, seg: np.ndarray, halo: int,
                     arr: np.ndarray | None, v_stride: int) -> tuple[tuple[int, ...], int, np.ndarray | None]:
    n_ok = int(len(ok))
    if arr is None or n_ok == 0:
        return pat, n_ok, None
    base = ok + halo
    packed = _pack([seg[base - lag] for lag in pat], v_stride)
    idx = np.searchsorted(arr, packed)
    in_b = idx < len(arr)
    idx_c = np.where(in_b, idx, 0)
    hit = in_b & (arr[idx_c] == packed)
    cnt = np.bincount(idx_c[hit], minlength=len(arr)) if hit.any() else None
    return pat, n_ok, cnt


def corpus_counts(flat_np: np.ndarray, start_np: np.ndarray,
                  cand_sets: dict[tuple[int, ...], set], v_stride: int,
                  chunk_tokens: int = 2_000_000, *,
                  max_workers: int | None = None) -> tuple[dict[tuple[int, ...], dict], dict[tuple[int, ...], int]]:
    """Exact corpus occurrence counts for ``cand_sets`` in one bounded-memory chunked scan of ``flat_np``,
    strictly respecting document boundaries ``start_np``. Returns ``(counts_by_pat, total_valid_by_pat)``."""
    use_int64 = v_stride <= MAX_INT64_TRIGRAM_VOCAB
    n_toks = len(flat_np)
    # Build per-position distance from document start (clamped at 3) in O(N_docs + N_toks)
    # Only positions with dist >= max(pat) are valid for pattern `pat` (zero doc-boundary bleed).
    starts = start_np[:-1]
    starts = starts[starts < n_toks]
    counts_out: dict[tuple[int, ...], dict] = {}
    total_valid: dict[tuple[int, ...], int] = {}

    if not use_int64:
        # Rare fallback for vocab > 2M
        valid_dist = np.full(n_toks, 3, dtype=np.int8)
        for lag in range(3):
            idx = starts + lag
            idx = idx[idx < n_toks]
            valid_dist[idx] = np.minimum(valid_dist[idx], lag)
        for pat in PATTERNS:
            cset = cand_sets.get(pat, set())
            need = max(pat)
            ok = np.flatnonzero(valid_dist >= need)
            total_valid[pat] = int(len(ok))
            if not cset:
                counts_out[pat] = {}
                continue
            c = Counter()
            cols = [flat_np[ok - lag].tolist() for lag in pat]
            for tup in zip(*cols):
                if tup in cset:
                    c[tup] += 1
            counts_out[pat] = dict(c)
        return counts_out, total_valid

    # Fast int64 path: sorted candidate arrays + chunked np.searchsorted (~20 MB peak memory)
    sorted_cands = {pat: np.array(sorted(cand_sets[pat]), dtype=np.int64) for pat in PATTERNS if cand_sets.get(pat)}
    cand_cnts = {pat: np.zeros(len(arr), dtype=np.int64) for pat, arr in sorted_cands.items()}
    for pat in PATTERNS:
        total_valid[pat] = 0

    # Precompute boundary offsets per chunk using searchsorted on starts; thread-parallelize across the 5 patterns
    n_workers = min(len(PATTERNS), _default_workers(max_workers))
    pool = ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
    try:
        for s0 in range(0, n_toks, chunk_tokens):
            s1 = min(s0 + chunk_tokens, n_toks)
            m = s1 - s0
            dist = np.full(m, 3, dtype=np.int8)
            # Mark positions 0, 1, 2 of any doc starting in [max(0, s0 - 2), s1)
            lo_d = int(np.searchsorted(starts, max(0, s0 - 2), side="left"))
            hi_d = int(np.searchsorted(starts, s1, side="left"))
            for ds in starts[lo_d:hi_d].tolist():
                for lag in range(3):
                    p = ds + lag - s0
                    if 0 <= p < m and lag < dist[p]:
                        dist[p] = lag
            # Ensure global positions 0, 1, 2 never underflow even if starts[0] != 0
            for p_glob in range(min(3, s1)):
                if p_glob >= s0 and p_glob < dist[p_glob - s0]:
                    dist[p_glob - s0] = p_glob

            # Slice flat_np with 3-token left halo so [s0 - lag : s1 - lag] is a cheap view
            halo = min(3, s0)
            seg = flat_np[s0 - halo:s1].astype(np.int64, copy=False)
            ok_by_need = {need: np.flatnonzero(dist >= need) for need in (1, 2, 3)}
            if pool is not None:
                futs = [
                    pool.submit(_count_pat_chunk, pat, ok_by_need[max(pat)], seg, halo, sorted_cands.get(pat), v_stride)
                    for pat in PATTERNS
                ]
                results = [f.result() for f in futs]
            else:
                results = [
                    _count_pat_chunk(pat, ok_by_need[max(pat)], seg, halo, sorted_cands.get(pat), v_stride)
                    for pat in PATTERNS
                ]
            for pat, n_ok, cnt in results:
                total_valid[pat] += n_ok
                if cnt is not None:
                    cand_cnts[pat] += cnt
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    for pat in PATTERNS:
        arr = sorted_cands.get(pat)
        counts_out[pat] = dict(zip(arr.tolist(), cand_cnts[pat].tolist())) if arr is not None else {}
    return counts_out, total_valid


def _fmt_lift(lift: float) -> str:
    if lift >= 1000:
        return f"{lift / 1000:.1f}k×"
    if lift >= 10:
        return f"{lift:.0f}×"
    return f"{lift:.1f}×"


def format_layer(pole_cands: list, corp_counts: dict, total_valid: dict,
                 v_stride: int, dec, dec_seq, top_k: int = 5) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Score, sub-gram-deduplicate, and format a layer's ``peak_ngrams``, ``ngram_mode``, ``ngram_lift``."""
    use_int64 = v_stride <= MAX_INT64_TRIGRAM_VOCAB
    n_poles = len(pole_cands)
    texts: list[str] = []
    modes = np.zeros(n_poles, dtype=np.float32)
    lifts = np.full(n_poles, np.nan, dtype=np.float32)

    for i, (nf, entries) in enumerate(pole_cands):
        if not entries or nf <= 0:
            texts.append("")
            continue
        scored = []
        best_share = 0.0
        for pat, key, cnt in entries:
            share = cnt / nf
            if share > best_share:
                best_share = share
            c_corp = max(cnt, corp_counts[pat].get(key, cnt))
            tv = max(1, total_valid[pat])
            lift = share / (c_corp / tv)
            score = cnt * math.log1p(max(lift - 1.0, 0.0))
            toks = unpack_key(key, len(pat), v_stride) if use_int64 else key
            scored.append((score, len(pat), cnt, lift, pat, toks))
        modes[i] = best_share
        scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        # Keep top_k distinct triggers, suppressing bigrams/skip-bigrams already explained by a winning trigram
        chosen = []
        tri_subs: list[tuple[tuple[int, ...], int]] = []  # ((a, b, c), tri_cnt)
        for score, _, cnt, lift, pat, toks in scored:
            if len(pat) == 2 and tri_subs:
                subsumed = False
                for (a, b, c), tc in tri_subs:
                    if cnt <= tc / 0.75 and (
                        (pat == (1, 0) and toks == (b, c))
                        or (pat == (2, 1) and toks == (a, b))
                        or (pat == (2, 0) and toks == (a, c))
                    ):
                        subsumed = True
                        break
                if subsumed:
                    continue
            chosen.append((pat, toks, cnt, lift))
            if pat == (2, 1, 0):
                tri_subs.append((toks, cnt))
            if len(chosen) >= top_k:
                break
        if chosen:
            lifts[i] = chosen[0][3]
        parts = []
        clean = lambda s: s.replace("\n", "⏎").replace("\r", "␍")  # noqa: E731
        for pat, toks, cnt, lift in chosen:
            if pat in ((1, 0), (2, 1, 0)):
                label = repr(clean(dec_seq(toks)))
            elif pat == (2, 1):
                label = f"{clean(dec_seq(toks))!r}→"
            elif pat == (2, 0):
                label = f"{clean(dec(toks[0]))!r}…{clean(dec(toks[1]))!r}"
            else:  # (3, 0)
                label = f"{clean(dec(toks[0]))!r}……{clean(dec(toks[1]))!r}"
            parts.append(f"{label}×{cnt} ({_fmt_lift(lift)})")
        texts.append(" | ".join(parts))
    return texts, modes, lifts


def mine_multi(site_specs: dict[str, tuple[dict, list[int], list[tuple[int, np.ndarray]]]],
               vocab: int, *, max_workers: int | None = None) -> dict[str, dict]:
    """Mine candidate multi-token triggers across multiple sites sharing a corpus in ONE scan.

    ``site_specs`` maps ``site -> (saved, layer_indices, widths)``. Sites sharing the same token stream
    (checked by length/equality) share one ``corpus_counts`` pass; any site with a different stream runs its own.
    Returns ``{site: {"per_layer": {li: pole_cands}, "corp": corp_counts, "total": total_valid, "v_stride": v_stride}}``.
    """
    if not site_specs:
        return {}
    n_workers = _default_workers(max_workers)
    # Group sites that share the exact same corpus tokens & doc_start so each distinct corpus is scanned once.
    groups: list[tuple[np.ndarray, np.ndarray, list[str]]] = []
    for site, (saved, _, _) in site_specs.items():
        flat_np = saved["tokens"].numpy()
        start_np = saved["doc_start"].numpy()
        matched = False
        for g_flat, g_start, g_sites in groups:
            same = (
                (flat_np.ctypes.data == g_flat.ctypes.data and flat_np.shape == g_flat.shape and
                 start_np.ctypes.data == g_start.ctypes.data and start_np.shape == g_start.shape)
                or (flat_np.shape == g_flat.shape and start_np.shape == g_start.shape and
                    np.array_equal(flat_np, g_flat) and np.array_equal(start_np, g_start))
            )
            if same:
                g_sites.append(site)
                matched = True
                break
        if not matched:
            groups.append((flat_np, start_np, [site]))

    out: dict[str, dict] = {}
    for flat_np, start_np, g_sites in groups:
        v_stride = max(int(vocab), int(flat_np.max()) + 1 if len(flat_np) else 1)
        per_site_layers: dict[str, dict] = {site: {} for site in g_sites}
        all_cands: dict[tuple[int, ...], set] = {pat: set() for pat in PATTERNS}
        tasks = [
            (site, li, site_specs[site][0]["state"]["top"], own)
            for site in g_sites
            for li, (_, own) in zip(site_specs[site][1], site_specs[site][2])
        ]

        def _run_extract(task):
            site, li, top, own = task
            val = top["val"][li][..., own].numpy()
            doc = top["doc"][li][..., own].numpy()
            pos = top["pos"][li][..., own].numpy()
            pc, cs = _extract_unit_cands(val, doc, pos, flat_np, start_np, v_stride)
            return site, li, pc, cs

        if n_workers > 1 and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(n_workers, len(tasks))) as pool:
                extracted = list(pool.map(_run_extract, tasks))
        else:
            extracted = [_run_extract(t) for t in tasks]
        for site, li, pc, cs in extracted:
            per_site_layers[site][li] = pc
            for pat in PATTERNS:
                all_cands[pat].update(cs[pat])
        corp, total = corpus_counts(flat_np, start_np, all_cands, v_stride, max_workers=n_workers)
        for site in g_sites:
            out[site] = {"per_layer": per_site_layers[site], "corp": corp, "total": total, "v_stride": v_stride}
    return out


def mine_pass(saved: dict, layer_indices: list[int], widths: list[tuple[int, np.ndarray]],
              vocab: int) -> dict:
    """Mine candidate multi-token triggers across all layers of an ``06_activations.py`` pass with ONE corpus scan.

    ``widths`` is ``[(f, own_idx_np), ...]`` matching ``layer_indices``. Returns a compact dict
    ``{"per_layer": {li: pole_cands}, "corp": corp_counts, "total": total_valid, "v_stride": vocab}``.
    """
    return mine_multi({"_": (saved, layer_indices, widths)}, vocab)["_"]
