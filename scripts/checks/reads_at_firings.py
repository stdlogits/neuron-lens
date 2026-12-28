"""How often each weight-only read names what is counted at a unit's firings and drivers, by layer and band (findings §8,
§11, §15, §29, §6).

Each test scores a read on a list of tokens as a mean z, against mismatched pairs: another unit of the layer scored on this
unit's tokens. A unit's p-value on a test is the share of its layer's mismatched pairs that score as high; the summary gives
the share of each layer's units that pass at a false discovery rate of 5% (Benjamini-Hochberg over the layer's units for
MLP and OV neurons, over all heads for heads) and the share past the 99% point of mismatched pairs net of theirs. These are population
results about the reads, not verdicts on units: a firing is one context summarized by a token, and the targets are narrow
(the token under a firing, the token after it), so a read that misses them isn't wrong (§8), and the catalog keeps no
per-unit score. Units with fewer than 3 usable tokens, and near-silent poles (``acts``' ``act_top`` under 0.05), are not
scored.

**MLP neurons**, after ``07_drivers.py`` and ``08_reads.py``, z of each token across the layer's poles:

- ``read_S``: the read direction's S-lens read names the peak tokens of the top firings (``06_activations.py``: the strongest
  position in each of the pole's top documents);
- ``read_R``: its R-lens read (from the MLP input) names the pole's exact drivers (``07_drivers.py``, token swaps). An R-lens read
  reads forward, so it isn't scored on the token under a firing;
- ``write_R``: the write's R-lens read promotes the tokens that follow the firings;
- ``write_S``: the write's S-lens read names the peak tokens (early MLP neurons write back what they detect);
- ``write_orth_R``, ``write_orth_S``: the same of the write orthogonal to its neuron's gate and up rows (§6);
- the shares of near-silent poles, and of poles with a third of their top firings on one peak token or before one token
  (``acts``' ``cur_mode``, ``next_mode``).

**OV neurons** (a gated mixer's output channels, ``neuron_lens.ov_neurons``), after ``07_drivers.py``
(with the heads) and ``08_reads.py``'s, the directions as ``08_reads.py`` reads them, z across the layer's poles:

- ``value_S``, ``value_R``: the value row on the pole's sign, through the S-lens at the attention's input (L0: the
  embeddings) and the R-lens from there (from L1), names the tokens that drive the pole from the positions after them
  (``drivers_sum``);
- ``value_S_looked``, ``value_R_looked``: the same reads name the token each top firing looked at (``17_firings.py``'s
  ``src_pos``: the position with the largest share of the channel's mixed value), where the value reads; ``write_R_looked``:
  the write promotes it (the channel copies what it reads, as a head's ``ov_copy``). Where the firings tables hold ``src_pos``;
- ``gate_S``: the gate row's own part (its head's shared direction out) names the peak tokens of the top firings, where
  the gate reads; ``gate_R``: its R-lens read names the pole's exact drivers at their own position (``drivers``);
- ``write_R``, ``write_S``: the column through the R-lens from the MLP input promotes the tokens that follow the
  firings, and against the S-lens's footprints there names the peak tokens;
- the shares of near-silent poles and of token and next-token detectors, as the MLP neurons'.

**Heads**, each read's per-token z from ``08_reads.py`` (``data/heads/<model>-token-z.pt``), at the token the
firing attends to most (past the sink):

- ``ov_R``: the OV column of the attended token through the R-lens (what the head writes when it
  reads it) promotes the token that follows the query;
- ``ov_copy``: the attended token's z in its own ``ov_R`` column: the head promotes what it reads;
- ``ov_S``: the same through the S-lens: the write carries the attended token's footprint;
- ``qk_S``: the attended token's ``qk_S`` z: the QK read predicts what the head attends to;
- the shares with a third of firings on one query or attended token (``acts``' ``cur_mode``, ``src_mode``), and with an
  attention pattern score past a threshold (``prev`` or ``self`` past 0.5, ``induction`` or ``duplicate`` past 0.3);
- ``<test>_p05``: the share with an uncorrected p of 0.05 or less (5% by chance). A layer's H(H − 1) pairs bound p
  below by 1/(H(H − 1) + 1): with 16 heads a layer (Gemma 4), BH over all heads passes only if dozens sit at that
  floor, though a head can clearly stand out of its layer.

Per layer and band into ``data/summary/reads_at_firings_<model>.{log,json}``. Each unit's q-values (and the heads'
uncorrected p) go to ``data/checks/reads_at_firings-<model>.pt``, unreleased, for the checks that count a subgroup of units
(``library_crosscheck.py``'s coverage).

Gemma 4 12B (``NEURON_LENS_MODEL=google/gemma-4-12B``): the released lenses; each MLP neuron's write as
the residual sees it and its read rows times the pre-feedforward norm (``neuron_lens/mlp_neurons.py``);
embeddings × √d; each head's ``W_O`` times the post-attention norm weight, keys as values on the full
layers, and the values through ``v_norm``'s averaged true derivative, as ``08_reads.py`` reads them.

    python scripts/checks/reads_at_firings.py [--parts mlp,ov,heads]
    python scripts/checks/reads_at_firings.py --summary-only    # the saved census cut again by the model's bands

A census usually runs before its model has a reading plan, so it is cut into quarters; ``--summary-only`` cuts the saved
per-layer results again by the plan's bands, without the model or the catalog.
"""
import argparse
import gc
import json
import os
import time

import pyarrow.parquet as pq
import torch

from neuron_lens import device as dev_util
from neuron_lens.estimator import lenses, metric
from neuron_lens.models import experts, geometry, plans, projections, registry
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons
from neuron_lens.data.catalog import (
    MODEL,
    acts_path,
    column,
    firing_tokens,
    flat_tokens,
    gridded,
    head_table,
    kept,
    kept_index,
    lobe_signs,
    neuron_table,
    ov_signs,
    silent_floor,
)
from neuron_lens.units.heads import norm_derivative
from neuron_lens.units.heads import weights as head_weights
from neuron_lens.units.mlp import orthogonal_write, poles, read_rows, softcap
from neuron_lens.paths import DATA, SUMMARY
from neuron_lens.units.readout import _linear_stats, rms_norm_columns, transport
from neuron_lens.data.stats import bh, null_p
from neuron_lens.models.weights import tensors

R_FIT, S_FIT = lenses.fits(MODEL)
STEM = MODEL.split("/")[-1].lower()
ACTS = acts_path()
TOKEN_Z = DATA / "heads" / f"{STEM}-token-z.pt"
UNITS = DATA / "checks" / f"reads_at_firings-{STEM}.pt"
PAST = 1 / 3
MIN_FIRINGS = 3
FDR = 0.05
NULL_Q = 0.99
CHUNK = 2048
LENS_CHUNK = 8
BANDS = tuple(plans.bands(MODEL))
CAP = softcap(MODEL)
SIGNS, CENTRE = geometry.signs(MODEL), geometry.centred(MODEL)  # the poles; a LayerNorm's centring  # Qwen3-8B's five, else quarters
TESTS = ("read_R", "read_S", "write_R", "write_S", "write_orth_R", "write_orth_S")
OV_TESTS = ("value_R", "value_S", "gate_R", "gate_S", "write_R", "write_S", "value_R_looked", "value_S_looked",
            "write_R_looked")
KQ_TESTS = ("read_R", "read_S", "write_R")
PARTS = ("mlp", "ov", "qk", "k", "q", "heads")  # each part's key in the summary and the units file
HEAD_TESTS = ("ov_R", "ov_copy", "ov_S", "qk_S")
HEAD_MIN_POOL = 8  # layers with fewer heads pool mismatched pairs from their band (or model) so min p << 0.05
HEAD_MIN_NULL = HEAD_MIN_POOL * (HEAD_MIN_POOL - 1)
PATTERN = {"prev": 0.5, "self": 0.5, "induction": 0.3, "duplicate": 0.3}

_SHARED_CACHE: dict[tuple, torch.Tensor] = {}
_SHARED_CACHE_BYTES: int = 0


def _default_shared_cache_cap() -> int:
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return min(16 << 30, max(1 << 30, ram // 8))
    except (AttributeError, OSError, ValueError):
        return 4 << 30


_SHARED_CACHE_MAX_BYTES: int = _default_shared_cache_cap()


def _clear_shared_cache() -> None:
    global _SHARED_CACHE_BYTES
    _SHARED_CACHE.clear()
    _SHARED_CACHE_BYTES = 0


def _cache_put(key: tuple, t: torch.Tensor) -> torch.Tensor:
    global _SHARED_CACHE_BYTES
    cpu_t = t.detach().cpu()
    nb = cpu_t.numel() * cpu_t.element_size()
    if key not in _SHARED_CACHE and _SHARED_CACHE_BYTES + nb <= _SHARED_CACHE_MAX_BYTES:
        _SHARED_CACHE[key] = cpu_t
        _SHARED_CACHE_BYTES += nb
    return cpu_t


def _get_s_out_cond(layers: list[int], dev) -> dict[int, torch.Tensor]:
    out: dict[int, torch.Tensor] = {}
    missing: list[int] = []
    for l in layers:
        key = ("S_out", S_FIT, l)
        if key in _SHARED_CACHE:
            out[l] = _SHARED_CACHE[key]
        else:
            missing.append(l)
    if missing:
        fetched = lenses.conditioned_lens(MODEL, "S_out", S_FIT, device=dev, layers=missing)
        for i, l in enumerate(missing):
            out[l] = _cache_put(("S_out", S_FIT, l), fetched[i])
    return out


def _get_hw_r_cond(layers: list[int], dev) -> dict[int, torch.Tensor]:
    out: dict[int, torch.Tensor] = {}
    missing: list[int] = []
    for l in layers:
        key = ("hw_R", R_FIT, l)
        if key in _SHARED_CACHE:
            out[l] = _SHARED_CACHE[key]
        else:
            missing.append(l)
    if missing:
        fetched = lenses.head_write_lens(MODEL, "R", R_FIT, conditioned=True, device=dev, layers=missing)
        for i, l in enumerate(missing):
            out[l] = _cache_put(("hw_R", R_FIT, l), fetched[i])
    return out


def _get_read_metric_in(layer: int, J: torch.Tensor, s2: torch.Tensor | None,
                        sigma_in: torch.Tensor | None) -> torch.Tensor:
    key = ("read_metric", "in", layer)
    if key in _SHARED_CACHE:
        return _SHARED_CACHE[key].to(J.device)
    if s2 is None:
        s2 = metric.s2(MODEL, "in", layer, J.device)
    assert sigma_in is not None
    G = metric.read_metric(MODEL, J, s2, sigma_in.to(J.device))
    _cache_put(key, G)
    return G


def _mean_z_chunk(K: int, d: int) -> int:
    """Scale ``mean_z``'s gather chunk inversely with ``d`` so ``table[tt]`` stays ~128 MB even at ``d = 5120``."""
    return max(256, min(CHUNK, (128 * 2**20) // max(1, K * d * 2)))


def mean_z(vecs: torch.Tensor, table: torch.Tensor, tok: torch.Tensor, ok: torch.Tensor,
           perm: torch.Tensor, cap: float | None = None,
           antisymmetric: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's mean z over its usable tokens, where a token's score under a row is
    ``table[token] · vecs[row]`` (passed through ``cap · tanh(x / cap)`` when ``cap`` is given, as Gemma 4's
    logits), z-scored per token across the rows; and the same for the rows in ``perm`` order, scored on each
    row's own tokens (the mismatched pairs). When ``antisymmetric=True`` (``vecs[half:] == -vecs[:half]``) and
    the live mask is symmetric, moments run on the first half alone (mean is identically 0 for odd softcap or
    linear scores)."""
    # a zero row reads nothing (a DeltaNet channel's taps summing to zero; a dead neuron, 41% of Qwen3.5-35B-A3B's
    # layer-0 expert neurons, whose weights under 1e-30 underflow its norm), and normalising one gives NaN, which would poison every token's moments
    dev = vecs.device
    live = torch.isfinite(vecs).all(1) & (vecs.float().norm(dim=1) > 0)
    vecs = torch.where(live[:, None], vecs, 0)
    n = int(live.sum())
    if n == 0:
        nan = torch.full((len(vecs),), torch.nan)
        return nan, nan.clone()
    half_n = len(vecs) // 2
    use_anti = (
        antisymmetric
        and len(vecs) % 2 == 0
        and half_n > 0
        and bool(live[:half_n].equal(live[half_n:]))
    )
    if cap is None:
        if use_anti:
            tf = vecs[:half_n].float().T
            lh = live[:half_n]
            if not lh.all():
                tf = tf[:, lh]
            n_h = tf.shape[1]
            G = torch.zeros(table.shape[1], table.shape[1], device=dev, dtype=torch.float32)
            for s in range(0, n_h, 16384):
                tc = tf[:, s:s + 16384]
                G.addmm_(tc, tc.T)
            G.div_(n_h)
            mean = torch.zeros(len(table), device=dev, dtype=torch.float32)
            var = torch.empty(len(table), device=dev, dtype=torch.float32)
            for s in range(0, len(table), 16384):
                u = table[s:s + 16384].float()
                var[s:s + 16384] = ((u @ G) * u).sum(-1)
            std = var.clamp_min(1e-12).sqrt()
        else:
            mean, std = _linear_stats(vecs.T, table, floor=1e-12)
    else:
        f64 = dev_util.f64_device(dev)
        same_f64 = f64 == dev
        mem = dev_util.total_memory(dev)
        mom_chunk = min(CHUNK, 512) if (mem is not None and mem <= 28 << 30) or not same_f64 else CHUNK
        rows_end = half_n if use_anti else len(vecs)
        n_mom = int(live[:rows_end].sum())
        s1 = None if use_anti else torch.zeros(len(table), device=f64, dtype=torch.float64)
        s2 = torch.zeros(len(table), device=f64, dtype=torch.float64)
        for s in range(0, rows_end, mom_chunk):
            e = min(s + mom_chunk, rows_end)
            ls = live[s:e]
            if not ls.any():
                continue
            v_blk = vecs[s:e] if ls.all() else vecs[s:e][ls]
            sc = (v_blk @ table.T).float()
            sc.div_(cap).tanh_().mul_(cap)
            if same_f64:
                if s1 is not None:
                    s1.add_(sc.sum(0, dtype=torch.float64))
                sc.square_()
                s2.add_(sc.sum(0, dtype=torch.float64))
            else:
                if s1 is not None:
                    s1.add_(sc.sum(0).to(f64).double())
                sc.square_()
                s2.add_(sc.sum(0).to(f64).double())
            del sc
        if use_anti:
            mean = torch.zeros(len(table), device=dev, dtype=torch.float32)
            std = (s2 / n_mom).clamp_min(1e-12).sqrt().to(dev, torch.float32)
        else:
            mean64 = s1 / n_mom
            mean = mean64.to(dev, torch.float32)
            std = (s2 / n_mom - mean64.pow(2)).clamp_min(1e-12).sqrt().to(dev, torch.float32)
    t = tok.clamp_min(0)
    n_ok = ok.sum(1)
    denom = n_ok.clamp_min(1)
    enough = n_ok >= MIN_FIRINGS
    live_cpu = live.cpu()
    chunk = _mean_z_chunk(tok.shape[1], table.shape[1])
    n_rows = len(vecs)
    perm_cpu = perm.cpu()
    perm_dev = perm.to(dev)
    out = []
    for idx_map, live_v in ((None, live_cpu), (perm_dev, live_cpu[perm_cpu])):
        stat_gpu = torch.empty(n_rows, device=dev, dtype=torch.float32)
        for s in range(0, n_rows, chunk):
            e = min(s + chunk, n_rows)
            tt = t[s:e].to(dev, non_blocking=True)
            ok_c = ok[s:e].to(dev, non_blocking=True)
            v_blk = vecs[s:e] if idx_map is None else vecs[idx_map[s:e]]
            g = torch.einsum("ckd,cd->ck", table[tt], v_blk).float()
            if cap is not None:
                g.div_(cap).tanh_().mul_(cap)
            stat_gpu[s:e] = (((g - mean[tt]) / std[tt]) * ok_c).sum(1)
        stat = stat_gpu.cpu() / denom
        out.append(torch.where(enough & live_v, stat, torch.nan))
    return out[0], out[1]


def band_rows(per: list[dict], L: int) -> dict:
    out = {}
    for lo, hi in BANDS + ((0, L - 1),):
        rows = [r for r in per if lo <= r["layer"] <= hi]
        keys = {k for r in rows for k in r if k != "layer"}
        out[f"L{lo}-{hi}"] = {k: sum(r[k] for r in rows if k in r) / max(1, sum(k in r for r in rows)) for k in keys}
    return out


def half(x: torch.Tensor) -> torch.Tensor:
    """fp16 on an accelerator, fp32 on the CPU, whose fp16 matmuls run on one core about a hundred times slower."""
    return x.to(torch.float32 if x.device.type == "cpu" else torch.float16)


def vocab(dev) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The kept tokens' unembedding rows (``half``), the final norm's scale, and their centred embeddings (``half``)."""
    keep, nm = kept(), projections.names(MODEL)
    head = tensors(MODEL, sorted(set(nm.values())))
    unembed = half(head[nm["unembed"]][keep].to(dev))
    emb = projections.embed_rows(MODEL, head[nm["embed"]][keep])
    return unembed, projections.final_scale(MODEL, dev), half((emb - emb.mean(0)).to(dev))


def firings(table, layer: int, flat, start, kidx, site: str = "mlp") -> dict:
    """A layer's poles' top firings from its ``acts`` table (padding where a pole has fewer): which fired and in which
    document, the kept index of the token under each and of the token after it, and the near-silent and detector flags."""
    cols = ["top_doc", "top_pos", "top_val", "act_top", "cur_mode", "next_mode"]
    if site == "qk":
        cols.append("side")
    tt = pq.read_table(table("acts", layer, site=site), columns=cols)
    val, doc, pos = column(tt, "top_val").float(), column(tt, "top_doc").long(), column(tt, "top_pos").long()
    fired = val > 0
    doc, pos = doc.clamp_min(0), pos.clamp_min(0)
    cur, nxt = firing_tokens(flat, start, doc, pos).long(), firing_tokens(flat, start, doc, pos, 1).long()
    act_top = tt["act_top"].to_pylist()
    act_top_t = torch.tensor(act_top, dtype=torch.float32)
    if site == "qk":
        sides = tt["side"].to_pylist()
        k_mask = torch.tensor([s == "k" for s in sides], dtype=torch.bool)
        q_mask = torch.tensor([s == "q" for s in sides], dtype=torch.bool)
        sf_k = silent_floor(act_top_t[k_mask].numpy(), layer, site=site) if k_mask.any() else 0.0
        sf_q = silent_floor(act_top_t[q_mask].numpy(), layer, site=site) if q_mask.any() else 0.0
        floor = torch.where(k_mask, sf_k, sf_q)
        silent = (~torch.isfinite(act_top_t)) | (act_top_t < floor)
    else:
        silent = act_top_t < silent_floor(act_top, layer, site=site)
    k_cur, k_nxt = (torch.where(t >= 0, kidx[t.clamp_min(0)], -1) for t in (cur, nxt))
    return {"fired": fired, "doc": doc, "cur": k_cur, "nxt": k_nxt, "nxt_raw": nxt,
            "ok_cur": fired & (k_cur >= 0), "ok_nxt": fired & (k_nxt >= 0),
            "silent": silent,
            "cur_mode": torch.tensor(tt["cur_mode"].to_pylist()),
            "next_mode": torch.tensor(tt["next_mode"].to_pylist())}


def top_list_score(w_ids: torch.Tensor, w_val: torch.Tensor, tok: torch.Tensor, ok: torch.Tensor,
                   perm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's mean matched/mismatched score of a stored top-K token list (e.g. ``write_R_z`` from ``firings``)
    against its usable firing tokens ``tok`` (raw vocabulary IDs)."""
    n_ok = ok.sum(1)
    out = []
    for ids, vals in ((w_ids, w_val), (w_ids[perm], w_val[perm])):
        live = (ids >= 0).any(1)
        sc = torch.zeros(tok.shape, dtype=torch.float32)
        for s in range(0, len(ids), CHUNK):
            id_c = ids[s:s + CHUNK]
            eq = (tok[s:s + CHUNK, :, None] == id_c[:, None, :]) & (id_c[:, None, :] >= 0)
            v = vals[s:s + CHUNK].nan_to_num(0.0).clamp_min(0.0)
            sc[s:s + CHUNK] = (eq.float() * v[:, None, :]).sum(-1)
        stat = (sc * ok).sum(1) / n_ok.clamp_min(1)
        out.append(torch.where((n_ok >= MIN_FIRINGS) & live, stat, torch.nan))
    return out[0], out[1]


def score(stats: dict, row: dict, silent: torch.Tensor, unit_q: dict, rows: torch.Tensor | None = None,
          n_rows: int = 0) -> None:
    """Each test's share passing at the FDR, and past the null's 99% point net of the mismatched pairs, into ``row``;
    each pole's q-value into ``unit_q``, at its ``rows`` of ``n_rows`` (OV neurons: the grid's, 1 where none)."""
    for test, (m, n) in stats.items():
        ok = ~m.isnan() & ~silent
        q = torch.ones(len(m))
        q[ok] = bh(null_p(m[ok], n))
        unit_q.setdefault(test, []).append(q if rows is None else torch.ones(n_rows).index_copy_(0, rows, q))
        thr = n[~n.isnan()].quantile(NULL_Q).item() if (~n.isnan()).any() else float("inf")
        row[test] = (q <= FDR).float().mean().item()
        row[f"{test}_net"] = (((m > thr) & ~silent).float().mean() - ((n > thr) & ~silent).float().mean()).item()


def detectors(layer: int, fr: dict) -> dict:
    silent = fr["silent"]
    return {"layer": layer, "silent": silent.float().mean().item(),
            "token_detector": ((fr["cur_mode"] >= PAST) & ~silent).float().mean().item(),
            "next_detector": ((fr["next_mode"] >= PAST) & ~silent).float().mean().item()}


def summary(part: str, per: list[dict]) -> tuple[list[str], dict]:
    """A part's (``mlp``, ``ov``, ``heads``) log lines and band shares from its per-layer rows, cut by the model's current
    bands. An MLP or OV neuron band's share is the mean over its layers; a head band's is over its heads, each layer's
    share weighed by the heads it has."""
    L = registry.text_config(MODEL).num_hidden_layers
    if part == "mlp":
        bands = band_rows(per, L)
        return band_lines("MLP neurons", len(SIGNS) * experts.width(MODEL) * L, bands, TESTS), bands
    if part == "ov":
        bands = band_rows(per, L)
        poles = sum(2 * ov_neurons.width(MODEL, r["layer"]) for r in per)
        return band_lines("OV neurons", poles, bands, tuple(t for t in OV_TESTS if any(t in r for r in per))), bands
    if part == "qk":
        bands = band_rows(per, L)
        poles = sum(4 * qk_neurons.width(MODEL, r["layer"]) for r in per)
        return band_lines("QK neurons", poles, bands, tuple(t for t in KQ_TESTS if any(t in r for r in per))), bands
    if part in ("k", "q"):
        bands = band_rows(per, L)
        poles = sum(2 * kq_neurons.width(MODEL, part, r["layer"]) for r in per)
        return band_lines(f"{part.upper()} neurons", poles, bands, tuple(t for t in KQ_TESTS if any(t in r for r in per))), bands
    n = geometry.head_grid(MODEL).sum(1).tolist()
    keys = [k for k in per[0] if k != "layer"]
    bands = {}
    for lo, hi in BANDS + ((0, L - 1),):
        rows = [r for r in per if lo <= r["layer"] <= hi and n[r["layer"]]]
        w = sum(n[r["layer"]] for r in rows)
        bands[f"L{lo}-{hi}"] = {k: sum(r[k] * n[r["layer"]] for r in rows) / max(1, w) for k in keys}
    lines = [(f"heads, {MODEL}: {int(sum(n))} heads in {L} layers; share of each band's heads passing each test at a {FDR:.0%} false discovery "
              "rate (BH over all heads); detectors: a third of firings share a query or attended token; pattern: "
              f"{', '.join(f'{k} > {v}' for k, v in PATTERN.items())}"), "", "band     " + "  ".join(f"{k:>9s}" for k in keys)]
    lines += [b.ljust(8) + " " + "  ".join(f"{x:9.2f}" for x in r.values()) for b, r in bands.items()]
    return lines, bands


def band_lines(what: str, n: int, bands: dict, tests: tuple[str, ...]) -> list[str]:
    keys = ("silent", "token_detector", "next_detector", *tests)
    lines = [(f"{what}, {MODEL}: {n:,} poles; share of each band's poles (mean over layers) passing each test at "
              f"a {FDR:.0%} false discovery rate; in brackets, the share past the {NULL_Q:.0%} point of mismatched pairs net "
              "of theirs. Detectors: a third of top firings share a token."), "",
             "band     " + "  ".join(f"{k:>14s}" for k in keys)]
    for name, r in bands.items():
        lines.append(f"{name:8s} " + "  ".join(
            ("—" if k not in r else f"{r[k]:.2f} [{r[k + '_net']:.2f}]" if k + "_net" in r else f"{r[k]:.2f}").rjust(14)
            for k in keys))
    return lines


def _r_out_limit() -> int:
    n = registry.text_config(MODEL).num_hidden_layers
    if registry.is_bar(MODEL):
        return n
    if R_FIT not in ("home", "composite") and f"-L{n}-" in R_FIT:
        return n
    if registry.is_daughter(MODEL) and R_FIT == "home":
        return n
    return n - 1


def mlp(dev) -> tuple[list[str], dict]:
    cfg = registry.text_config(MODEL)
    L, f = cfg.num_hidden_layers, experts.width(MODEL)  # a sparse layer's experts' neurons, then its shared expert's
    r_out_lim = _r_out_limit()
    kidx = kept_index()
    unembed, gamma, emb = vocab(dev)
    flat, start = flat_tokens()
    g = torch.Generator().manual_seed(0)
    per, unit_q = [], {}
    for c0 in range(0, L, LENS_CHUNK):
        chunk = list(range(c0, min(c0 + LENS_CHUNK, L)))
        r_out_chunk = [l for l in chunk if l < r_out_lim]
        J_out_t = lenses.conditioned_lens(MODEL, "R_out", R_FIT, device=dev, layers=r_out_chunk) if r_out_chunk else None
        J_out = {l: J_out_t[i] for i, l in enumerate(r_out_chunk)}
        J_mid = lenses.raw_lens(MODEL, "R_mid", R_FIT, layers=chunk)
        _, R_mid_si = lenses.hess_pair(MODEL, "R_mid", R_FIT, layers=chunk, hess_side="in")
        K_mid = lenses.conditioned_lens(MODEL, "S_mid", S_FIT, device=dev, layers=chunk)
        K_out = lenses.raw_lens(MODEL, "S_out", S_FIT, layers=chunk)
        S_out_so, _ = lenses.hess_pair(MODEL, "S_out", S_FIT, layers=chunk, hess_side="out")
        for ci, layer in enumerate(chunk):
            t0 = time.perf_counter()
            P = len(SIGNS)
            # the top firings (+ poles, then −; a model collected in layer groups keeps each group's state apart, the
            # tables in one place), padding where a routed pole has fewer
            fr = firings(neuron_table, layer, flat, start, kidx)
            k_cur, k_nxt, ok_cur, ok_nxt, silent = fr["cur"], fr["nxt"], fr["ok_cur"], fr["ok_nxt"], fr["silent"]
            drivers = column(pq.read_table(neuron_table("drivers", layer), columns=["drivers_ids"]), "drivers_ids").long()
            k_drv = torch.where(drivers >= 0, kidx[drivers.clamp_min(0)], -1)
            perm = torch.cat([i * f + torch.randperm(f, generator=g) for i in range(P)])
            lobe = lobe_signs(layer)
            p = poles(MODEL, layer, lobe, dev)  # as 08_reads.py: omit J so vec is built after writes & cov are freed
            wd, a, b, cov, s2 = p["write"], p["a"], p["b"], p["cov"], p["s2"]
            del p
            poled = lambda x: half(torch.cat([sg * x for sg in SIGNS]))  # a write's poles
            anti = SIGNS == (1, -1)
            j_out_l = J_out.get(layer)
            K = K_out[ci].to(dev)
            PK = metric.polar(MODEL, K, S_out_so[ci].to(dev)) @ K  # as 08_reads.py: writes against the footprints' rotation
            del K
            stats = {}
            r = rms_norm_columns(transport(wd, j_out_l), gamma, centre=CENTRE).T  # [f, d]
            stats["write_R"] = mean_z(poled(r), unembed, k_nxt, ok_nxt, perm, cap=CAP, antisymmetric=anti)
            del r
            sw = wd.T @ PK
            sw = sw / sw.norm(dim=1, keepdim=True).clamp_min(1e-30)
            stats["write_S"] = mean_z(poled(sw), emb, k_cur, ok_cur, perm, antisymmetric=anti)
            del sw
            orth = orthogonal_write(wd, a, b, s2)
            del wd
            ro = rms_norm_columns(transport(orth, j_out_l), gamma, centre=CENTRE).T
            stats["write_orth_R"] = mean_z(poled(ro), unembed, k_nxt, ok_nxt, perm, cap=CAP, antisymmetric=anti)
            del ro
            so = orth.T @ PK
            del orth, PK
            so = so / so.norm(dim=1, keepdim=True).clamp_min(1e-30)
            stats["write_orth_S"] = mean_z(poled(so), emb, k_cur, ok_cur, perm, antisymmetric=anti)
            del so
            cs = cov @ K_mid[ci].to(dev)
            del cov
            stats["read_S"] = mean_z(half(cs / cs.norm(dim=1, keepdim=True).clamp_min(1e-30)), emb, k_cur, ok_cur, perm)
            del cs
            j_mid_l = J_mid[ci].to(dev)
            G = metric.read_metric(MODEL, j_mid_l, s2, R_mid_si[ci].to(dev))
            a_u = a / ((a @ G) * a).sum(1, keepdim=True).clamp_min(1e-30).sqrt()
            if b is None:
                rows = a_u
            else:
                b_u = b / ((b @ G) * b).sum(1, keepdim=True).clamp_min(1e-30).sqrt()
                rows = read_rows(a_u, b_u, lobe)
                del b_u
            del a_u, a, b, s2
            vec = metric.to_vector(rows, G)
            del rows, G
            rr = rms_norm_columns(transport(vec.T, j_mid_l), gamma, centre=CENTRE).T
            del vec, j_mid_l
            stats["read_R"] = mean_z(half(rr), unembed, k_drv, k_drv >= 0, perm, cap=CAP)
            del rr
            row = detectors(layer, fr)
            score(stats, row, silent, unit_q)
            per.append(row)
            print(f"{time.strftime('%H:%M:%S')} MLP neurons L{layer}: " + " ".join(f"{k} {row[k]:.2f}" for k in
                  ("silent", *TESTS)) + f" in {time.perf_counter() - t0:.0f}s", flush=True)
        del J_out_t, J_out, J_mid, R_mid_si, K_mid, K_out, S_out_so
    lines, bands = summary("mlp", per)
    return lines, {"layers": per, "bands": bands}, {"q": {t: torch.stack(v) for t, v in unit_q.items()}}


def _shared_lenses(chunk: list[int], dev) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Load conditioned ``S_out`` (keyed by ``l - 1``) and head-write ``R`` lenses (keyed by ``l``) for ``chunk``."""
    k_in = [l - 1 for l in chunk if l > 0]
    return (_get_s_out_cond(k_in, dev), _get_hw_r_cond(chunk, dev))


def ov(dev, shared: dict | None = None) -> tuple[list[str], dict]:
    """The OV neurons' tests, by gated layer (bands over those layers)."""
    kidx = kept_index()
    unembed, gamma, emb = vocab(dev)
    flat, start = flat_tokens()
    g = torch.Generator().manual_seed(0)
    layers = ov_neurons.layers(MODEL)
    is_bar = registry.is_bar(MODEL)
    per, unit_q, W = [], {}, ov_neurons.width(MODEL)
    for c0 in range(0, len(layers), LENS_CHUNK):
        chunk = layers[c0:c0 + LENS_CHUNK]
        K_out, J_w = _shared_lenses(chunk, dev)
        K_w = lenses.head_write_lens(MODEL, "S", S_FIT, conditioned=False, layers=chunk)
        S_w_so, _ = lenses.head_write_hess(MODEL, "S", S_FIT, layers=chunk, hess_side="out")
        in_r_layers = [l for l in chunk if l > 0 or is_bar]
        J_in_t = lenses.attn_in_lens(MODEL, "R", R_FIT, conditioned=False, layers=in_r_layers) if in_r_layers else None
        need_hess = [l for l in in_r_layers if ("read_metric", "in", l) not in _SHARED_CACHE]
        _, R_in_si_t = lenses.attn_in_hess(MODEL, "R", R_FIT, layers=need_hess, hess_side="in") if need_hess else (None, None)
        J_in = {l: J_in_t[i] for i, l in enumerate(in_r_layers)}
        R_in_si = {l: R_in_si_t[i] for i, l in enumerate(need_hess)}
        for ci, layer in enumerate(chunk):
            li = c0 + ci
            t0 = time.perf_counter()
            f = ov_neurons.width(MODEL, layer)
            fr = firings(neuron_table, layer, flat, start, kidx, site="ov")
            drv = pq.read_table(neuron_table("drivers", layer, site="ov"), columns=["drivers_ids", "drivers_sum_ids"])
            k_drv, k_sum = (torch.where(t >= 0, kidx[t.clamp_min(0)], -1) for t in
                            (column(drv, "drivers_ids").long(), column(drv, "drivers_sum_ids").long()))
            perm = torch.cat([i * f + torch.randperm(f, generator=g) for i in range(2)])
            u = ov_neurons.units(MODEL, layer, dev)  # as 08_reads.py
            wd, s2 = u["write"], u["s2"]
            val_sign, gate_sign = ov_signs(layer)
            poled = lambda x: half(torch.cat([x, -x]))  # noqa: E731  # both poles' rows of a signed write direction
            signed = lambda x, s: half(torch.cat([x, x]) * s[:, None].to(x.device))  # noqa: E731
            unit = lambda x: x / x.norm(dim=1, keepdim=True).clamp_min(1e-30)  # noqa: E731
            r = rms_norm_columns(transport(wd, J_w.get(layer)), gamma, centre=CENTRE).T
            K = K_w[ci].to(dev)
            sw = unit(wd.T @ (metric.polar(MODEL, K, S_w_so[ci].to(dev)) @ K))
            K_in = K_out[layer - 1].to(dev) if layer else None  # the S-lens to the attention's input (L0: the embeddings)
            sv = unit(u["value"] @ K_in) if K_in is not None else unit(u["value"])
            stats = {"value_S": mean_z(signed(sv, val_sign), emb, k_sum, k_sum >= 0, perm),
                     "write_R": mean_z(poled(r), unembed, fr["nxt"], fr["ok_nxt"], perm, cap=CAP, antisymmetric=True),
                     "write_S": mean_z(poled(sw), emb, fr["cur"], fr["ok_cur"], perm, antisymmetric=True)}
            if u["gate"] is not None:
                sg = unit(u["gate"] @ K_in) if K_in is not None else unit(u["gate"])
                stats["gate_S"] = mean_z(signed(sg, gate_sign), emb, fr["cur"], fr["ok_cur"], perm)
            fir = neuron_table("firings", layer, site="ov")
            looked = fir.exists()
            if looked:  # the token each top firing looked at
                sp = column(pq.read_table(fir, columns=["src_pos"]), "src_pos").long()
                t = torch.where(sp >= 0, firing_tokens(flat, start, fr["doc"], sp.clamp_min(0)), -1).long()
                k_look = torch.where(t >= 0, kidx[t.clamp_min(0)], -1)
                ok_look = fr["fired"] & (k_look >= 0)
                stats |= {"value_S_looked": mean_z(signed(sv, val_sign), emb, k_look, ok_look, perm),
                          "write_R_looked": mean_z(poled(r), unembed, k_look, ok_look, perm, cap=CAP, antisymmetric=True)}
            if layer or is_bar:  # the read rows as vectors in the metric through the R-lens from the attention's input
                J = J_in[layer].to(dev)
                G = _get_read_metric_in(layer, J, s2, R_in_si.get(layer))
                rv = rms_norm_columns(transport(metric.to_vector(u["value"], G).T, J), gamma, centre=CENTRE).T
                stats["value_R"] = mean_z(signed(rv, val_sign), unembed, k_sum, k_sum >= 0, perm, cap=CAP)
                if u["gate"] is not None:
                    rg = rms_norm_columns(transport(metric.to_vector(u["gate"], G).T, J), gamma, centre=CENTRE).T
                    stats["gate_R"] = mean_z(signed(rg, gate_sign), unembed, k_drv, k_drv >= 0, perm, cap=CAP)
                if looked:
                    stats["value_R_looked"] = mean_z(signed(rv, val_sign), unembed, k_look, ok_look, perm, cap=CAP)
            del u, wd, r, K, sw, sv
            row = detectors(layer, fr)
            step_q: dict[str, list[torch.Tensor]] = {}
            score(stats, row, fr["silent"], step_q, ov_neurons.grid_rows(MODEL, layer), 2 * W)
            for t_name, vals in step_q.items():
                if t_name not in unit_q:
                    unit_q[t_name] = [torch.ones(2 * W) for _ in layers]
                unit_q[t_name][li] = vals[0]
            per.append(row)
            print(f"{time.strftime('%H:%M:%S')} OV neurons L{layer}: " + " ".join(
                f"{k} {row[k]:.2f}" for k in ("silent", *OV_TESTS) if k in row) + f" in {time.perf_counter() - t0:.0f}s",
                flush=True)
        del K_out, J_w, K_w, S_w_so, J_in_t, R_in_si_t, J_in, R_in_si
    lines, bands = summary("ov", per)
    q = {t: torch.stack(v) for t, v in unit_q.items()}  # [layers, 2W]: rows on the grid (1.0 where absent, e.g. L0 R or ungated gate)
    return lines, {"layers": per, "bands": bands}, {"q": q, "layers": layers}


def kq_site(site: str, dev) -> tuple[list[str], dict, dict]:
    """Census of ``read_S``, ``read_R``, and (when ``firings`` exists) ``write_R`` for ``k``, ``q``, or ``qk`` neurons."""
    kidx = kept_index()
    unembed, gamma, emb = vocab(dev)
    flat, start = flat_tokens()
    g = torch.Generator().manual_seed(0)
    cand_layers = qk_neurons.layers(MODEL) if site == "qk" else kq_neurons.layers(MODEL)
    layers = [l for l in cand_layers if neuron_table("acts", l, site=site).exists()]
    if not layers:
        return [], {"layers": [], "bands": {}}, {"q": {}, "layers": []}
    is_bar = registry.is_bar(MODEL)
    W = qk_neurons.width(MODEL) if site == "qk" else kq_neurons.width(MODEL, site)
    n_grid = (4 if site == "qk" else 2) * W
    per, unit_q = [], {}
    unit = lambda x: x / x.norm(dim=1, keepdim=True).clamp_min(1e-30)  # noqa: E731

    for c0 in range(0, len(layers), LENS_CHUNK):
        chunk = layers[c0:c0 + LENS_CHUNK]
        k_in = [l - 1 for l in chunk if l > 0]
        K_out = _get_s_out_cond(k_in, dev)
        in_r_layers = [l for l in chunk if l > 0 or is_bar]
        J_in_t = lenses.attn_in_lens(MODEL, "R", R_FIT, conditioned=False, layers=in_r_layers) if in_r_layers else None
        need_hess = [l for l in in_r_layers if ("read_metric", "in", l) not in _SHARED_CACHE]
        _, R_in_si_t = lenses.attn_in_hess(MODEL, "R", R_FIT, layers=need_hess, hess_side="in") if need_hess else (None, None)
        J_in = {l: J_in_t[i] for i, l in enumerate(in_r_layers)}
        R_in_si = {l: R_in_si_t[i] for i, l in enumerate(need_hess)}

        for ci, layer in enumerate(chunk):
            li = c0 + ci
            t0 = time.perf_counter()
            fr = firings(neuron_table, layer, flat, start, kidx, site=site)
            drv_p = neuron_table("drivers", layer, site=site)
            k_drv = None
            if drv_p.exists():
                drv = column(pq.read_table(drv_p, columns=["drivers_ids"]), "drivers_ids").long()
                k_drv = torch.where(drv >= 0, kidx[drv.clamp_min(0)], -1)
            K_in = K_out[layer - 1].to(dev) if layer else None
            has_r_in = bool(layer or is_bar)
            stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

            if site == "qk":
                f = qk_neurons.width(MODEL, layer)
                perm = torch.cat([i * f + torch.randperm(f, generator=g) for i in range(4)])
                rr_raw = qk_neurons.read_rows(MODEL, layer, dev)
                ck, cq = rr_raw["k"], rr_raw["q"]
                sk = unit(ck @ K_in) if K_in is not None else unit(ck)
                sq = unit(cq @ K_in) if K_in is not None else unit(cq)
                stats["read_S"] = mean_z(half(torch.cat([sk, -sk, sq, -sq])), emb, fr["cur"], fr["ok_cur"], perm)
                if has_r_in and k_drv is not None:
                    J = J_in[layer].to(dev)
                    G = _get_read_metric_in(layer, J, None, R_in_si.get(layer))
                    rk = rms_norm_columns(transport(metric.to_vector(ck, G).T, J), gamma, centre=CENTRE).T
                    rq = rms_norm_columns(transport(metric.to_vector(cq, G).T, J), gamma, centre=CENTRE).T
                    stats["read_R"] = mean_z(half(torch.cat([rk, -rk, rq, -rq])), unembed, k_drv, k_drv >= 0, perm, cap=CAP)
                R = qk_neurons.rows(MODEL, layer) - layer * 4 * W
                grid_rows = torch.cat([R[:, 0].flatten(), R[:, 1].flatten()])
            else:
                f = kq_neurons.width(MODEL, site, layer)
                perm = torch.cat([i * f + torch.randperm(f, generator=g) for i in range(2)])
                c = kq_neurons.read_rows(MODEL, layer, dev)[site]
                live = kq_neurons.basis(MODEL, layer)[site]["live"].to(dev)
                c = torch.where(live[:, None], c, 0)
                cs = unit(c @ K_in) if K_in is not None else unit(c)
                stats["read_S"] = mean_z(half(torch.cat([cs, -cs])), emb, fr["cur"], fr["ok_cur"], perm, antisymmetric=True)
                if has_r_in and k_drv is not None:
                    J = J_in[layer].to(dev)
                    G = _get_read_metric_in(layer, J, None, R_in_si.get(layer))
                    rr = rms_norm_columns(transport(metric.to_vector(c, G).T, J), gamma, centre=CENTRE).T
                    stats["read_R"] = mean_z(half(torch.cat([rr, -rr])), unembed, k_drv, k_drv >= 0, perm, cap=CAP, antisymmetric=True)
                grid_rows = torch.cat([torch.arange(f), W + torch.arange(f)])

            fir_p = neuron_table("firings", layer, site=site)
            if fir_p.exists():
                avail = set(pq.read_schema(fir_p).names)
                pref = "write_R_z" if ("write_R_z_ids" in avail and "write_R_z_val" in avail) else "write_R"
                if f"{pref}_ids" in avail and f"{pref}_val" in avail:
                    ftab = pq.read_table(fir_p, columns=[f"{pref}_ids", f"{pref}_val"])
                    w_ids = column(ftab, f"{pref}_ids").long()
                    w_val = column(ftab, f"{pref}_val").float()
                    stats["write_R"] = top_list_score(w_ids, w_val, fr["nxt_raw"], fr["ok_nxt"], perm)

            row = detectors(layer, fr)
            step_q: dict[str, list[torch.Tensor]] = {}
            score(stats, row, fr["silent"], step_q, grid_rows, n_grid)
            for t_name, vals in step_q.items():
                if t_name not in unit_q:
                    unit_q[t_name] = [torch.ones(n_grid) for _ in layers]
                unit_q[t_name][li] = vals[0]
            per.append(row)
            print(f"{time.strftime('%H:%M:%S')} {site.upper()} neurons L{layer}: " + " ".join(
                f"{k} {row[k]:.2f}" for k in ("silent", *KQ_TESTS) if k in row) + f" in {time.perf_counter() - t0:.0f}s",
                flush=True)
        del K_out, J_in_t, R_in_si_t, J_in, R_in_si

    lines, bands = summary(site, per)
    q = {t: torch.stack(v) for t, v in unit_q.items()}
    return lines, {"layers": per, "bands": bands}, {"q": q, "layers": layers}


def _head_null_pool(
    layer: int,
    geo: list,
    bands: tuple[tuple[int, int], ...],
    layer_nulls: list[torch.Tensor],
) -> torch.Tensor:
    """Mismatched head–firing null distribution for ``layer``.

    Layers with ``Hl >= HEAD_MIN_POOL`` (8) keep their own within-layer mismatched pairs. Smaller layers (e.g.
    Sprout ``pico`` bTGA ``H=4``, Pythia-14M ``H=4``, Daughter ``H=2``) pool mismatched pairs across their depth band,
    falling back to the whole model when the band still has fewer than ``HEAD_MIN_POOL`` heads or fewer than
    ``HEAD_MIN_NULL`` (56) finite mismatched pairs so ``min p << 0.05`` and ``p05`` / ``BH`` stay valid."""
    if geo[layer].q_heads >= HEAD_MIN_POOL:
        return layer_nulls[layer]
    L = len(geo)
    band = next(((lo, hi) for lo, hi in bands if lo <= layer <= hi), (0, L - 1))
    lo, hi = max(0, band[0]), min(L - 1, band[1])
    band_layers = list(range(lo, hi + 1))
    if sum(geo[j].q_heads for j in band_layers) >= HEAD_MIN_POOL:
        pooled = torch.cat([layer_nulls[j] for j in band_layers])
        if int((~pooled.isnan()).sum()) >= HEAD_MIN_NULL:
            return pooled
    return torch.cat(layer_nulls)


_HEAD_OV_CHUNK = 32_768


def _head_ov_r_scores(
    Wu: torch.Tensor,
    M_wo: torch.Tensor,
    Bh: torch.Tensor,
    kn_flat: torch.Tensor,
    Hl: int,
    hd: int,
    *,
    chunk_size: int = _HEAD_OV_CHUNK,
) -> torch.Tensor:
    """Compute ``ov_R`` per-firing z-scores ``[Hl, Hl, K]`` without materializing the full ``[V, Hl, hd]`` tensor:
    chunks ``V`` in ``<= 32_768``-row slices (capped at ``<= 512 MiB`` per slice) and centers each slice in-place."""
    V = Wu.shape[0]
    dev = Wu.device
    abar = (Wu.mean(0) @ M_wo).view(Hl, hd)
    cov = torch.zeros((Hl, hd, hd), device=dev, dtype=torch.float32)
    v_step = min(chunk_size, max(1, (512 << 20) // max(1, Hl * hd * 4)))
    for v0 in range(0, V, v_step):
        v1 = min(v0 + v_step, V)
        A_blk = (Wu[v0:v1] @ M_wo).view(v1 - v0, Hl, hd)
        A_blk.sub_(abar)
        cov.add_(torch.einsum("vhi,vhj->hij", A_blk, A_blk))
        del A_blk
    cov.div_(V)
    K = Bh.shape[1]
    if len(kn_flat) <= v_step:
        An = (Wu[kn_flat] @ M_wo).view(Hl, K, Hl, hd)
        An.sub_(abar)
        num = (An * Bh).sum(-1)
        del An
    else:
        num = torch.empty((Hl * K, Hl), device=dev, dtype=torch.float32)
        Bh_flat = Bh.reshape(Hl * K, Hl, hd)
        for s0 in range(0, Hl * K, v_step):
            s1 = min(s0 + v_step, Hl * K)
            An_blk = (Wu[kn_flat[s0:s1]] @ M_wo).view(s1 - s0, Hl, hd)
            An_blk.sub_(abar)
            num[s0:s1] = (An_blk * Bh_flat[s0:s1]).sum(-1)
            del An_blk
        num = num.view(Hl, K, Hl)
    var = torch.einsum("hkgi,gij,hkgj->hkg", Bh, cov, Bh)
    return (num / var.clamp_min(1e-30).sqrt()).permute(0, 2, 1)


def heads(saved: dict, dev, shared: dict | None = None) -> tuple[list[str], dict]:
    geo = geometry.layout(MODEL)
    L, H = len(geo), geometry.max_heads(MODEL)  # heads on the grid, each layer's first (Qwen3.5's DeltaNet layers have more)
    grid = geometry.head_grid(MODEL)
    tot = saved["state"]["total"]  # (the scoring loop below uses `st` for its own statistics)
    tz = torch.load(TOKEN_Z, weights_only=False, mmap=True)
    keep = tz["keep"]
    V = len(keep)
    kidx = kept_index()
    top = saved["state"]["top"]
    doc, pos, src = top["h_doc"].long(), top["h_pos"].long(), top["h_src"].long()  # [L, H, K]
    flat, start = saved["tokens"], saved["doc_start"]
    att, nxt = firing_tokens(flat, start, doc, src).long(), firing_tokens(flat, start, doc, pos, 1).long()
    k_att, k_nxt = (torch.where(t >= 0, kidx[t.clamp_min(0)], -1) for t in (att, nxt))
    acts = pq.read_table(head_table("acts"), columns=[*PATTERN, "cur_mode", "src_mode"]).to_pydict()
    pattern = torch.stack([gridded(acts[k]) > v for k, v in PATTERN.items()]).any(0)
    cur_mode, src_mode = (gridded(acts[k]) for k in ("cur_mode", "src_mode"))
    nm = projections.names(MODEL)
    head = tensors(MODEL, sorted(set(nm.values())))
    E = projections.embed_rows(MODEL, head[nm["embed"]][keep])
    E = (E - E.mean(0)).to(dev)
    Wu = geometry.centre(head[nm["unembed"]][keep].float() * projections.final_scale(MODEL), MODEL).to(dev)
    del head
    stat, pval = {t: torch.full((L, H), torch.nan) for t in HEAD_TESTS}, {t: torch.ones(L, H) for t in HEAD_TESTS}
    layer_nulls: dict[str, list[torch.Tensor]] = {t: [] for t in HEAD_TESTS}

    for c0 in range(0, L, LENS_CHUNK):
        chunk = list(range(c0, min(c0 + LENS_CHUNK, L)))
        K_out, J_w = _shared_lenses(chunk, dev)  # J_w: where the heads write
        for l in chunk:
            Hl = geo[l].q_heads  # this layer's heads, the leading block of the grid's
            eye = torch.eye(Hl, dtype=torch.bool)
            ok_att = k_att[l, :Hl] >= 0  # [H, K]
            ka = k_att[l, :Hl].clamp_min(0)
            scores = {}  # test -> [H, H', K]: firing j of head h scored under head h'
            for test, name in (("ov_copy", "ov_R"), ("ov_S", "ov_S"), ("qk_S", "qk_S")):
                zl = tz[name][l, :Hl].float()  # [H', V]
                scores[test] = (zl[:, ka.flatten()].view(Hl, Hl, -1).transpose(0, 1), ok_att)
            # ov_R: z of the next token in the attended token's column, M[u, v] = A_u · B_v.
            nv, hd = geo[l].v_heads, geo[l].head_dim
            grp = Hl // nv
            w = head_weights(MODEL, geo[l], tot, dev)  # W_V (W_K where keys are values) × γ_in; W_O, × γ_post, as 08_reads.py
            Wv, Wo = w["Wv"], w["Wo"]
            M_wo = J_w[l].to(dev) @ Wo
            X = geometry.centre(
                (E[ka.flatten().to(dev)] @ K_out[l - 1].to(dev).T) if l else E[ka.flatten().to(dev)],
                MODEL,
            )  # [H·K, d]
            B = (X @ Wv.T).view(Hl, -1, nv, hd)  # [H, K, nv, hd]: each firing through every value head's W_V
            if "v_r" in tot and float(tot["v_r"][l, :nv].abs().sum()) > 0:  # Gemma's v_norm, as 08_reads.py
                Av = norm_derivative(torch.ones(hd, device=dev), tot["v_r"][l, :nv].float().to(dev),
                                     tot["v_m"][l, :nv, :hd, :hd].float().to(dev), float(tot["n_k"]))
                B = torch.einsum("gij,hkgj->hkgi", Av, B)
            Bh = B[:, :, torch.arange(Hl) // grp]  # [H, K, H', hd]
            kn_flat = k_nxt[l, :Hl].clamp_min(0).flatten().to(dev)
            ov_r_sc = _head_ov_r_scores(Wu, M_wo, Bh, kn_flat, Hl, hd)
            scores["ov_R"] = (ov_r_sc.cpu(), ok_att & (k_nxt[l, :Hl] >= 0))
            del M_wo, X, B, Bh, kn_flat, ov_r_sc
            for test, (sc, ok) in scores.items():  # sc [H, H', K]
                st = (sc * ok[:, None, :]).sum(-1) / ok.sum(-1, keepdim=True).clamp_min(1)
                m = st.diagonal().clone()
                m[ok.sum(-1) < MIN_FIRINGS] = torch.nan
                stat[test][l, :Hl] = m
                layer_nulls[test].append(st[~eye])
            print(f"{time.strftime('%H:%M:%S')} heads L{l}", flush=True)
        del K_out, J_w
    for l in range(L):
        Hl = geo[l].q_heads
        for test in HEAD_TESTS:
            pval[test][l, :Hl] = null_p(stat[test][l, :Hl], _head_null_pool(l, geo, BANDS, layer_nulls[test]))
    q = {t: gridded(bh(pval[t][grid]), fill=1.0) for t in HEAD_TESTS}  # BH over the heads that exist
    flags = {t: q[t] <= FDR for t in HEAD_TESTS} | {"cur_det": cur_mode >= PAST, "src_det": src_mode >= PAST,
                                                    "mode": (cur_mode >= PAST) | (src_mode >= PAST), "pattern": pattern}
    flags |= {f"{t}_p05": pval[t] <= 0.05 for t in HEAD_TESTS}  # uncorrected; 5% by chance
    layers = [{"layer": l, **{k: v[l, grid[l]].float().mean().item() for k, v in flags.items()}} for l in range(L)]
    lines, bands = summary("heads", layers)
    return lines, {"layers": layers, "bands": bands}, {"q": q, "p": pval}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="mlp,ov,qk,k,q,heads", help="mlp: MLP neurons; ov: OV neurons; qk: DeltaNet QK neurons; "
                    "k,q: K/Q neurons; heads (sites absent for the model are skipped)")
    ap.add_argument("--device", default=dev_util.default())
    ap.add_argument("--summary-only", action="store_true", help="cut the saved census again by the model's current bands")
    args = ap.parse_args()
    dev_util.enable_tf32(args.device)
    parts = set(args.parts.split(","))
    path = SUMMARY / f"reads_at_firings_{STEM}.json"
    if args.summary_only:
        table = json.loads(path.read_text())
        for part in PARTS:
            if part in parts and part in table:
                table[f"{part}_log"], table[part]["bands"] = summary(part, table[part]["layers"])
        text = "\n\n".join("\n".join(table[f"{k}_log"]) for k in PARTS if f"{k}_log" in table)
        print(text)
        (SUMMARY / f"reads_at_firings_{STEM}.log").write_text(text + "\n")
        path.write_text(json.dumps(table))
        return
    units_path = UNITS
    units = torch.load(units_path, weights_only=False) if units_path.exists() else {}
    table = json.loads(path.read_text()) if path.exists() else {}
    if not ov_neurons.layers(MODEL):
        parts.discard("ov")
    if not any(neuron_table("acts", l, site="qk").exists() for l in qk_neurons.layers(MODEL)):
        parts.discard("qk")
    for s in ("k", "q"):
        if not any(neuron_table("acts", l, site=s).exists() for l in kq_neurons.layers(MODEL)):
            parts.discard(s)
    try:
        for part, fn in (
            ("mlp", mlp),
            ("ov", ov),
            ("qk", lambda dev: kq_site("qk", dev)),
            ("k", lambda dev: kq_site("k", dev)),
            ("q", lambda dev: kq_site("q", dev)),
            ("heads", lambda dev: heads(
                torch.load(ACTS, weights_only=False, map_location="cpu", mmap=True), dev)),  # heads need 06's state
        ):
            if part in parts:
                lines, table[part], units[part] = fn(args.device)
                table[f"{part}_log"] = lines
                lenses.clear_cache()
                metric.clear_cache()
                dev_util.empty_cache(args.device)
                gc.collect()
    finally:
        _clear_shared_cache()
        dev_util.empty_cache(args.device)
        gc.collect()
    text = "\n\n".join("\n".join(table[f"{k}_log"]) for k in PARTS if f"{k}_log" in table)
    print(text)
    (SUMMARY / f"reads_at_firings_{STEM}.log").write_text(text + "\n")
    path.write_text(json.dumps(table))
    units_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(units, units_path)


if __name__ == "__main__":
    main()
