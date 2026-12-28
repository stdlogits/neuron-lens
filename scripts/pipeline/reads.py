"""Weight-only reads of every MLP neuron pole, OV neuron pole, QK neuron pole and attention head through the lenses
(pipeline stage 8).

The lens rule: ``out`` reads MLP outputs and attention inputs, ``mid`` reads MLP inputs and
attention outputs. Every read lists the top 64 kept tokens (``catalog.kept``), with a ``_z`` variant
that z-scores each token's score across the layer's poles or heads, which removes the hub tokens that
top most raw reads (findings §7).

A lens takes vectors or covectors as it was built: the R-lens transports a vector, the S-lens pulls back a
covector. A read row (what a unit applies to the residual) is a covector, a write a vector. A read that feeds a read
row to the R-lens goes through the R-lens's polar factor in the residual's metric (``metric.read_metric``:
``v = (S # Q⁻¹) c``, ``S = diag(σ / |γ|)`` the norm's frame, ``Q`` the lens's readout Gram), which keeps the read free
of the units each residual coordinate carries and whitens it under the lens; one that sets a vector against the
S-lens's footprints goes through the S-lens's polar factor (``metric.polar``: ``w · U ē``, the footprints with the
lens's stretch removed), which asks which input token would put it there (findings §29).

**MLP neurons** (``mlp_neurons/reads/L<layer>.parquet``), no forward pass:

- ``write_R``: the write ``±W_down[:, n]`` through the R-lens, ``softmax(W_U · norm(J_L w))``
  (``_val``: probabilities; the logit lens at the last layer);
- ``write_S``: the write against the S-lens's footprints at the layer's output, tokens ``v`` by
  ``±w · U (e_v − ē)``, ``K^out_L = (K Kᵀ)^½ U`` (``metric.polar``): the input tokens whose footprint the write
  imitates (legible to about L8 in Qwen3-8B, where early neurons write back the tokens they detect; §7, §8, §29);
- ``write_orth_R``, ``write_orth_S``: the same of the write minus its parts along the neuron's gate and up
  patterns, so that neither row reads it (``mlp_neurons.orthogonal_write``), what it adds beyond anything it reads (§6);
- ``read_R``: the read covector ``c = â ± b̂`` (gate and up rows times the MLP input norm's weight, each at
  unit length in the metric; the up row alone, ``∓b̂``, for the poles on SiLU's negative lobe, ``acts``'
  ``neg_lobe`` past a half, §7) as a vector, ``(S # Q⁻¹) c`` (``metric.read_metric``, each row at unit length in it),
  through the R-lens from the layer's MLP input (``J^mid_L``): what the residual says when it drives the pole (§29);
- ``read_S``: the read covector through the S-lens to the MLP input, ``c · K^mid_L (e_v − ē)``:
  input tokens that drive the pole (legible at L0-L8);
- weights: ``w_norm`` (``‖W_down[:, n]‖``), ``cos_gate_up``, ``cos_write_gate``, ``cos_write_up`` (cosines in the metric
  at the MLP input; the latter two of the pole's write with the gate and up sides of what it reads: positive where it
  writes toward them; §6), ``null_share`` (the share of the write's squared length in the bottom 1% of right-singular
  directions of ``W_U diag(γ)``, Euclidean as the final norm's rms takes it, where entropy neurons write; Stolfo et al.
  2024), and ``vocab_skew``, ``vocab_kurt`` of ``W_U · norm(w)`` over
  the vocabulary (Gurnee et al. 2024's prediction and suppression neurons).

**OV neurons** (``ov_neurons/reads/L<layer>.parquet``: gated mixers and fitted synthetic OV bases,
``neuron_lens.units.ov``), read as the MLP neurons are at the attention's points, its input (layer ``L − 1``'s output)
and the MLP input it writes. Every layer and model emits the same uniform schema:

- ``write_R``, ``write_S``: the column ``±W_O[:, n]`` through the R-lens from the MLP input and against the S-lens's
  footprints there (through its polar factor), as ``write_R`` and ``write_S`` read an MLP neuron's;
- ``value_R``, ``value_S``: the value row on the pole's sign, what the channel carries from the positions its head
  attends to, a covector at the attention's input: as a vector in the metric (``metric.read_metric``) through the R-lens
  from there (from L1; empty at L0), and through the S-lens there (L0: the embeddings);
- ``gate_R``, ``gate_S``: the gate row's own part (its head's shared direction projected out), the same way, on both
  poles: when the channel opens (empty on ungated layers);
- weights & basis stats: ``w_norm``, ``null_share``, ``vocab_skew``, ``vocab_kurt`` as an MLP neuron's;
  ``cos_write_value`` (positive where the channel writes toward what it carries, a copy), ``v_lag`` / ``v_tap``,
  ``gate_shared`` and ``cos_write_gate`` (``NaN`` on ungated layers), and ``live`` (``True`` on natural layers),
  ``stability``, ``kurtosis``, ``skew`` (``NaN`` on natural layers).

**QK neurons** (``qk_neurons/reads/L<layer>.parquet``: a Gated DeltaNet's query and key channels,
``neuron_lens.units.qk``), long-format with ``4f`` rows (``side="k"`` ``+``/``−`` poles, then ``side="q"`` ``+``/``−``
poles), each side's row of the mixer's input read as an OV neuron's value row:

- ``read_R``, ``read_S``: the side's row on the pole's sign (``qk_neurons.read_rows``: the projection row times the
  convolution's taps summed, as the heads' QK reads take it; the largest tap's sign differs from the sum's in 0-6% of
  Olmicro-275M's and Qwen3.5-2B's channels), through the R-lens from layer ``L − 1``'s output (from L1; empty at L0)
  and the S-lens there (L0: the embeddings) — what writes the slot on ``side="k"`` and what reads it on ``side="q"``
  (late in the model the query R side says what the position is about to say, as a head's ``qk_self_R`` does);
- ``lag`` (int8): the side's largest tap's lag (0 the position itself: a key commonly looks one token back), ``tap``:
  that tap's share of the taps' summed size, and ``cos_key_query``: the slot's key and query rows' cosine in the metric
  (positive where a slot is read where it is written, repeated on both sides).

**K neurons** and **Q neurons** (``k_neurons/reads/L<layer>.parquet``, ``q_neurons/reads/L<layer>.parquet``: a
softmax attention's or bilinear GDN's key and query channels, ``neuron_lens.units.kq``), each one's row of the
attention's input (``kq_neurons.read_rows``: its filter or pattern through the norm's gain and the projection), read as
a QK neuron's side is:

- ``read_R``, ``read_S``: the row on the pole's sign through the R-lens from layer ``L − 1``'s output (from L1) and the
  S-lens there (L0: the embeddings): what puts a key there, or what a query there seeks (late in the model the R side
  says what the position is about to say, as a head's ``qk_self_R`` does);
- basis stats ``live``, ``stability``, ``kurtosis``, ``skew`` (``skew`` signed by the pole), ``rotary`` (always
  emitted: whether the channel sits in the RoPE subspace, ``False`` on NoPE/bGDN layers), and a K neuron's ``beta``,
  its pull from the average query of the heads reading it (signed by the pole). K↔Q pairings through ``M`` live in the
  unified graph table (``edges.py --site kq``).

**Heads** (``heads/reads.parquet``; findings §10): a head reads token ``v`` as its S-lens
footprint at layer ``L − 1``'s output (the centred embedding at L0) and writes into layer ``L``'s
MLP input (``neuron_lens.heads``).

- ``ov_R``: the OV map read through the R-lens: each token's z in its own column, where ``v`` ranks
  in what the head makes the model say when it reads ``v``; the tokens it copies most, and
  ``ov_R_neg`` those it suppresses most. ``ov_S``: the same against the S-lens's footprints at the MLP input
  through its polar factor, as ``write_S``: whether the write makes the residual look as if ``v`` were there (the
  record through L8; §10, §29).
  ``ov_R_copy``, ``ov_S_copy``: Elhage et al.'s copying score Σλ/Σ|λ| of each map (§10);
- ``qk_S``: the QK map, ``q̃ᵀ R̄ k̃`` with the q/k norms' true derivative averaged over positions (without q/k
  norms, GPT-NeoX: the input norm's, which the scores read as the lenses do) and RoPE averaged over the head's own attention offsets (``06_activations.py``'s statistics),
  footprints at unit length: each key token's z over the vocabulary under the head's mean query,
  what it attends to (``qk_S_neg``: avoids); ``qk_self_S``: each token's z in its own row, where it
  ranks among the keys it favours as a query whose position holds it (its S-lens footprint as the query too),
  and the scalar ``qk_self_S_med`` the median of that z over tokens, which finds duplicate-token heads (§10);
  ``qk_self_R`` (with scalar median ``qk_self_R_med``): the same with the query the R-lens direction at ``L − 1``'s output that promotes the token
  (the covector ``W_U diag(γ_f) J^out_{L−1}`` as a vector through the R-lens's polar factor in the metric, ``S # Q⁻¹``
  as ``read_R``'s; the position is about to say it), which finds the late heads that look up
  earlier copies of what is about to be said, with a negative ``ov_R_copy`` the copy suppressors (§10; from L1,
  empty at L0);
- ``qk_ctx_rho``: Spearman over tokens between ``qk_S`` and the attention each key token receives
  in context (tokens seen as keys 10+ times); ``qk_ov_rho``: between ``qk_S`` and ``ov_R``'s z,
  whether a head attends to what it copies.

- ``gate_S``, ``gate_R`` (a gated head's: Qwen3.5's gated attention and DeltaNet; empty elsewhere): the head's shared
  gate direction, the mean of its channels' unit gate rows (``neuron_lens.ov_neurons``), read as ``beta``'s below:
  what opens the head's output (``_neg``: closes it); each channel's own part is its OV neuron's ``gate`` read;
- ``beta_S``, ``decay_S``, ``beta_R``, ``decay_R`` (a Gated DeltaNet's heads; empty for softmax heads): the head's
  write-strength row (``β = σ(W_b x̂)``: what makes the head write its value into its memory harder) and decay row
  (what makes its memory forget faster; ``_neg``: slower), through the S-lens (footprints at unit length, as for
  ``qk_S``) and from L1 through the R-lens at ``L − 1``'s output (the read covector as a vector in the metric, what the
  model is about to say), each token's z over the vocabulary.

**Gated DeltaNet heads** (Qwen3.5, Olmo Hybrid): a head is a value head, mixing through ``A`` (``o = A v``). Its OV
map runs through the value rows times the four-tap convolution summed over its taps (a token held over the window),
SiLU's ratio ``σ(c)`` and the output's gate (the output norm's scale and ``silu(z)``) averaged over positions
(``06_activations.py``), then its block of the output projection; its QK map, ``q̂ · k̂``, through its key head's query
and key rows the same way, their L2 norms' true derivative averaged over positions, no RoPE. ``A`` also carries the
decay and the delta rule's corrections, which a token map leaves out. Gated attention's output gate ``σ(gate)`` enters
its OV map the same way.

The per-token z of the head reads go to ``data/heads/<model>-token-z.pt`` for
the checks (``reads_at_firings.py``, ``head_seek.py``, ``head_census.py``); a summary to ``data/summary/reads_<model>.{log,json}``.

**Experts** (``experts/reads.parquet``, a sparse model's, a row per layer and expert; ``neuron_lens.experts``): the
router's row for the expert less the mean of its layer's experts' rows (the part that sets the routing: a vector added to
every row changes none), times the MLP input norm's scale, a read covector, read as a pole's (``router_R`` through the
metric and the R-lens from the MLP input, ``router_S`` through the S-lens there): what the residual says, and which input
tokens are there, where the router chooses the expert over the others (the margin ``17_firings.py``'s expert sources
split); and the expert's mean map, its MLP neurons' maps added at their mean
RelP factors over the positions routed to it (``06_activations.py``'s ``mean_cg``, ``mean_cu``, the routing weight
included), ``M = W_down (diag(cg) W_gate + diag(cu) W_up)``, read as a head's OV map is: each input token's footprint at
the MLP input (at unit length, as the norm takes it) through ``M``, against the R-lens's readout from the layer's
output (``ov_R``) or the S-lens's footprints there (``ov_S``, through its polar factor), each token's z in its own column,
the expert's copying score of each (``ov_R_copy``, ``ov_S_copy``). A mean over the routed positions, where a neuron's gate
varies from position to position: what the expert does on average where it is chosen, as a head's OV map is what the head
does per unit of attention. Where the layer has a gated shared expert (``mlp.shared_expert_gate``: Qwen3.5-35B-A3B),
``experts/shared.parquet`` (a row per layer) reads its single gate row the same way on both signs (``shared_R``,
``shared_S``, ``_neg``: what opens or closes the shared expert), z-scored against that layer's routed experts.

Gemma 4 12B (``NEURON_LENS_MODEL=google/gemma-4-12B``) reads its released lenses. An MLP neuron's write is
what reaches the residual, ``s · γ_post ⊙ W_down[:, n]``, and its read rows are times the
pre-feedforward norm (``neuron_lens/mlp_neurons.py``); probabilities and logit statistics are the
model's, after the final softcap; embeddings are × √d, the residual's input. A head's ``W_O`` is
times the post-attention norm weight, its full layers read keys as values, its values pass the
weightless ``v_norm`` (its true derivative averaged over positions, from ``06_activations.py``, as
for ``q_norm`` and ``k_norm``), and RoPE is per layer type.

    python scripts/pipeline/reads.py [--parts mlp,ov,qk,k,q,heads,experts] [--layers 0-35]
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
import time

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neuron_lens import device as dev_util
from neuron_lens.estimator import lenses, metric
from neuron_lens.models import anatomy, geometry, plans, projections, registry
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons
from neuron_lens.data.catalog import (
    MODEL,
    TOP,
    acts_path,
    column,
    expert_keys,
    expert_table,
    head_keys,
    head_table,
    kept,
    lobe_signs,
    neuron_keys,
    neuron_table,
    ov_signs,
    put,
    qk_sided_keys,
    write,
    write_heads,
    write_table,
)
from neuron_lens.units.heads import copy_score, norm_derivative, own_token_z, rope_mean
from neuron_lens.units.heads import weights as head_weights
from neuron_lens.units.mlp import (
    directions,
    orthogonal_write,
    poles,
    read_rows,
    softcap,
    write_cosines,
)
from neuron_lens.paths import DATA, SUMMARY
from neuron_lens.units.readout import _linear_stats, layer_logit_stats, layer_reads, load as load_readout, rms_norm_columns, s_tops, transport, vocab_moments
from neuron_lens.data.stats import auroc, spearman
from neuron_lens.models.weights import tensors

R_FIT, S_FIT = lenses.fits(MODEL)
STEM = MODEL.split("/")[-1].lower()
ACTS = acts_path()
TOKEN_Z = DATA / "heads" / f"{STEM}-token-z.pt"
NULL_SHARE = 0.01  # the bottom 1% of W_U diag(γ)'s singular directions
MIN_OCC = 10  # key occurrences for a token's in-context attention
CHUNK = 2048
BANDS = tuple(plans.bands(MODEL))  # the reading plan's bands (plans.depth_bands)
CAP = softcap(MODEL)
SIGNS, CENTRE = geometry.signs(MODEL), geometry.centred(MODEL)  # the poles; a LayerNorm's centring (the final norm's too)


def by_sign(x: dict, signs: tuple[int, ...] = SIGNS) -> torch.Tensor:
    """A per-sign read (``{sign: tensor}``) as the table's rows, poles in order."""
    return torch.cat([x[s] for s in signs])


_READOUT_CACHE: dict[str, tuple] = {}
_LENS_CACHE: dict[tuple, torch.Tensor] = {}
_CHUNK_COND_CACHE: dict[tuple, torch.Tensor] = {}
_CHUNK_COND_BYTES: int = 0


def _default_chunk_cond_cap() -> int:
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return min(16 << 30, max(1 << 30, ram // 8))
    except (AttributeError, OSError, ValueError):
        return 4 << 30


_CHUNK_COND_MAX_BYTES: int = _default_chunk_cond_cap()
_HESS_CACHE: dict[tuple, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
_POLAR_CACHE: dict[tuple[str, int], torch.Tensor] = {}
_READ_METRIC_CACHE: dict[tuple[str, int], torch.Tensor] = {}
_REUSE_COUNT: dict[tuple, int] = {}
_SHARED_GATE_CACHE: dict[int, torch.Tensor] = {}
_CACHE_SHARED_GATE: bool = False


def _use_lens_chunks() -> bool:
    """Chunk lens/Hessian loading on large models (``d >= 4096`` or one ``[L, d, d]`` fp32 stack > 1.5 GiB)
    so full ``[L, d, d]`` stacks never accumulate in Host RAM."""
    cfg = registry.text_config(MODEL)
    d, n = cfg.hidden_size, cfg.num_hidden_layers
    return d >= 4096 or n * d * d * 4 > (3 << 29)


def _lens_chunk_size(n_layers: int) -> int:
    """Number of layers per lens/Hessian chunk: caps each ``[chunk, d, d]`` fp32 tensor at <= 512 MiB
    (at most 8 layers) when chunking, else all ``n_layers`` at once."""
    if not _use_lens_chunks():
        return max(1, n_layers)
    d = registry.text_config(MODEL).hidden_size
    return min(8, max(1, (512 << 20) // (d * d * 4)))


def _r_out_count(fit: str) -> int:
    """Exact layer count of ``R_out`` for ``MODEL`` / ``fit`` (matches ``len(lenses.raw_lens(MODEL, 'R_out', fit))``)."""
    n = registry.text_config(MODEL).num_hidden_layers
    if fit and fit != "home" and (lenses.FITS / f"{fit}.pt").exists():
        metas, acc = lenses._load_cached_fit("R", fit, MODEL)
        meta = metas[0]
        n_fit = int(acc.sums[("out", 0)].shape[0])
        want = meta["model_layers"] - (not lenses._full_r_out(meta=meta))
        return max(n_fit, want)
    return n if lenses._full_r_out(MODEL) else n - 1


def _raw_lens(kind: str, fit: str) -> torch.Tensor:
    key = ("raw", kind, fit)
    if key not in _LENS_CACHE:
        _LENS_CACHE[key] = lenses.raw_lens(MODEL, kind, fit)
    return _LENS_CACHE[key]


def _cond_lens(kind: str, fit: str, dev=None) -> torch.Tensor:
    key = ("cond", kind, fit)
    if key not in _LENS_CACHE:
        _LENS_CACHE[key] = lenses.conditioned_lens(MODEL, kind, fit, device=dev)
    return _LENS_CACHE[key]


def _hess(kind: str, fit: str, *, hess_side: str = "both") -> tuple[torch.Tensor | None, torch.Tensor | None]:
    key = ("hess", kind, fit, hess_side)
    if key not in _HESS_CACHE:
        _HESS_CACHE[key] = lenses.hess_pair(MODEL, kind, fit, hess_side=hess_side)
    return _HESS_CACHE[key]


def _head_write_lens(side: str, fit: str, *, conditioned: bool, dev=None) -> torch.Tensor:
    key = ("hw", side, fit, conditioned)
    if key not in _LENS_CACHE:
        _LENS_CACHE[key] = lenses.head_write_lens(MODEL, side, fit, conditioned=conditioned, device=dev)
    return _LENS_CACHE[key]


def _head_write_hess(side: str, fit: str, *, hess_side: str = "both") -> tuple[torch.Tensor | None, torch.Tensor | None]:
    key = ("hw_hess", side, fit, hess_side)
    if key not in _HESS_CACHE:
        _HESS_CACHE[key] = lenses.head_write_hess(MODEL, side, fit, hess_side=hess_side)
    return _HESS_CACHE[key]


def _attn_in_lens(side: str, fit: str, *, conditioned: bool, dev=None) -> torch.Tensor:
    key = ("ai", side, fit, conditioned)
    if key not in _LENS_CACHE:
        _LENS_CACHE[key] = lenses.attn_in_lens(MODEL, side, fit, conditioned=conditioned, device=dev)
    return _LENS_CACHE[key]


def _attn_in_hess(side: str, fit: str, *, hess_side: str = "both") -> tuple[torch.Tensor | None, torch.Tensor | None]:
    key = ("ai_hess", side, fit, hess_side)
    if key not in _HESS_CACHE:
        _HESS_CACHE[key] = lenses.attn_in_hess(MODEL, side, fit, hess_side=hess_side)
    return _HESS_CACHE[key]


def _fetch_raw_lens(kind: str, fit: str, layers: list[int]) -> dict[int, torch.Tensor]:
    if not layers:
        return {}
    if _use_lens_chunks():
        t = lenses.raw_lens(MODEL, kind, fit, layers=layers)
        return {l: t[i] for i, l in enumerate(layers)}
    full = _raw_lens(kind, fit)
    return {l: full[l] for l in layers}


def _fetch_cond_cached(tag: tuple, layers: list[int], fetch_fn) -> dict[int, torch.Tensor]:
    """Fetch per-layer conditioned lenses through bounded CPU ``_CHUNK_COND_CACHE`` (no redundant fp64 ``eigh``
    across ``ov_reads``, ``qk_reads``, ``kq_reads``, ``heads``, and ``experts_reads`` on ``d >= 4096`` models)."""
    global _CHUNK_COND_BYTES
    out: dict[int, torch.Tensor] = {}
    missing: list[int] = []
    for l in layers:
        key = (*tag, l)
        if key in _CHUNK_COND_CACHE:
            rem = _REUSE_COUNT.get(key)
            if rem is not None and rem <= 1:
                _REUSE_COUNT.pop(key, None)
                t = _CHUNK_COND_CACHE.pop(key)
                _CHUNK_COND_BYTES -= t.numel() * t.element_size()
            else:
                if rem is not None:
                    _REUSE_COUNT[key] = rem - 1
                t = _CHUNK_COND_CACHE[key]
            out[l] = t
        else:
            missing.append(l)
    if missing:
        fetched = fetch_fn(missing)
        for i, l in enumerate(missing):
            t = fetched[i]
            out[l] = t
            key = (*tag, l)
            rem = _REUSE_COUNT.get(key)
            if rem is not None:
                if rem <= 1:
                    _REUSE_COUNT.pop(key, None)
                    continue
                _REUSE_COUNT[key] = rem - 1
            cpu_t = t.detach().cpu()
            nb = cpu_t.numel() * cpu_t.element_size()
            if _CHUNK_COND_BYTES + nb <= _CHUNK_COND_MAX_BYTES:
                _CHUNK_COND_CACHE[key] = cpu_t
                _CHUNK_COND_BYTES += nb
    return out


def _fetch_cond_lens(kind: str, fit: str, layers: list[int], dev=None) -> dict[int, torch.Tensor]:
    if not layers:
        return {}
    if _use_lens_chunks():
        return _fetch_cond_cached(
            ("cond", kind, fit),
            layers,
            lambda miss: lenses.conditioned_lens(MODEL, kind, fit, device=dev, layers=miss),
        )
    full = _cond_lens(kind, fit, dev)
    return {l: full[l] for l in layers}


def _fetch_hess(kind: str, fit: str, layers: list[int], *, hess_side: str) -> dict[int, torch.Tensor]:
    if not layers:
        return {}
    idx = 0 if hess_side == "out" else 1
    if _use_lens_chunks():
        mat = lenses.hess_pair(MODEL, kind, fit, layers=layers, hess_side=hess_side)[idx]
        return {l: mat[i] for i, l in enumerate(layers)}
    mat = _hess(kind, fit, hess_side=hess_side)[idx]
    return {l: mat[l] for l in layers}


def _fetch_hw_lens(side: str, fit: str, layers: list[int], *, conditioned: bool, dev=None) -> dict[int, torch.Tensor]:
    if not layers:
        return {}
    if _use_lens_chunks():
        if conditioned:
            return _fetch_cond_cached(
                ("hw_cond", side, fit),
                layers,
                lambda miss: lenses.head_write_lens(MODEL, side, fit, conditioned=True, device=dev, layers=miss),
            )
        t = lenses.head_write_lens(MODEL, side, fit, conditioned=False, device=dev, layers=layers)
        return {l: t[i] for i, l in enumerate(layers)}
    full = _head_write_lens(side, fit, conditioned=conditioned, dev=dev)
    return {l: full[l] for l in layers}


def _fetch_hw_hess(side: str, fit: str, layers: list[int], *, hess_side: str) -> dict[int, torch.Tensor]:
    if not layers:
        return {}
    idx = 0 if hess_side == "out" else 1
    if _use_lens_chunks():
        mat = lenses.head_write_hess(MODEL, side, fit, layers=layers, hess_side=hess_side)[idx]
        return {l: mat[i] for i, l in enumerate(layers)}
    mat = _head_write_hess(side, fit, hess_side=hess_side)[idx]
    return {l: mat[l] for l in layers}


def _fetch_ai_lens(side: str, fit: str, layers: list[int], *, conditioned: bool, dev=None) -> dict[int, torch.Tensor]:
    if not layers:
        return {}
    if _use_lens_chunks():
        t = lenses.attn_in_lens(MODEL, side, fit, conditioned=conditioned, device=dev, layers=layers)
        return {l: t[i] for i, l in enumerate(layers)}
    full = _attn_in_lens(side, fit, conditioned=conditioned, dev=dev)
    return {l: full[l] for l in layers}


def _fetch_ai_hess(side: str, fit: str, layers: list[int], *, hess_side: str) -> dict[int, torch.Tensor]:
    if not layers:
        return {}
    idx = 0 if hess_side == "out" else 1
    if _use_lens_chunks():
        mat = lenses.attn_in_hess(MODEL, side, fit, layers=layers, hess_side=hess_side)[idx]
        return {l: mat[i] for i, l in enumerate(layers)}
    mat = _attn_in_hess(side, fit, hess_side=hess_side)[idx]
    return {l: mat[l] for l in layers}


def _polar(site: str, layer: int, K: torch.Tensor, sigma_out: torch.Tensor | None) -> torch.Tensor:
    """Cached ``metric.polar(MODEL, K, sigma_out)`` on ``K.device``; retained on CPU fp32 only while reused."""
    key = (site, layer)
    ckey = ("polar", site, layer)
    rem = _REUSE_COUNT.get(ckey, 0)
    if key in _POLAR_CACHE:
        if rem <= 1:
            _REUSE_COUNT.pop(ckey, None)
            return _POLAR_CACHE.pop(key).to(K.device)
        _REUSE_COUNT[ckey] = rem - 1
        return _POLAR_CACHE[key].to(K.device)
    assert sigma_out is not None
    P = metric.polar(MODEL, K, sigma_out)
    if rem > 1:
        _POLAR_CACHE[key] = P.detach().cpu()
        _REUSE_COUNT[ckey] = rem - 1
    return P


def _read_metric(site: str, layer: int, J: torch.Tensor, s2: torch.Tensor | None, sigma_in: torch.Tensor | None) -> torch.Tensor:
    """Cached ``metric.read_metric(MODEL, J, s2, sigma_in)`` on ``J.device``; retained on CPU fp32 only while reused."""
    key = (site, layer)
    ckey = ("read_metric", site, layer)
    rem = _REUSE_COUNT.get(ckey, 0)
    if key in _READ_METRIC_CACHE:
        if rem <= 1:
            _REUSE_COUNT.pop(ckey, None)
            return _READ_METRIC_CACHE.pop(key).to(J.device)
        _REUSE_COUNT[ckey] = rem - 1
        return _READ_METRIC_CACHE[key].to(J.device)
    assert sigma_in is not None
    if s2 is None:
        s2 = metric.s2(MODEL, site, layer, J.device)
    G = metric.read_metric(MODEL, J, s2, sigma_in)
    if rem > 1:
        _READ_METRIC_CACHE[key] = G.detach().cpu()
        _REUSE_COUNT[ckey] = rem - 1
    return G


def _clear_lens_caches() -> None:
    global _CACHE_SHARED_GATE, _CHUNK_COND_BYTES
    _LENS_CACHE.clear()
    _CHUNK_COND_CACHE.clear()
    _CHUNK_COND_BYTES = 0
    _HESS_CACHE.clear()
    _POLAR_CACHE.clear()
    _READ_METRIC_CACHE.clear()
    _REUSE_COUNT.clear()
    _SHARED_GATE_CACHE.clear()
    _CACHE_SHARED_GATE = False
    lenses.clear_cache()
    metric.clear_cache()
    gc.collect()


def readout(dev, *, with_null: bool = True) -> tuple:
    """``(keep, unembed, gamma, null, emb)`` (cached per device across parts; ``null`` computed only when requested)."""
    key = str(dev)
    cached = _READOUT_CACHE.get(key)
    if cached is not None and (not with_null or cached[3] is not None):
        return cached
    loaded = load_readout(MODEL, dev, with_null=with_null, null_share=NULL_SHARE)
    res = loaded if with_null else (*loaded[:3], None, loaded[3])
    _READOUT_CACHE[key] = res
    return res


def write_columns(cols: dict, wd: torch.Tensor, signs: tuple[int, ...], null: torch.Tensor, unembed: torch.Tensor,
                  gamma: torch.Tensor) -> None:
    """A write's weight columns, ``w_norm``, ``null_share``, ``vocab_skew``, ``vocab_kurt``, per pole (``signs``)."""
    P = len(signs)
    cols["w_norm"] = pa.array(torch.cat([wd.norm(dim=0).cpu()] * P).numpy())
    cols["null_share"] = pa.array(torch.cat([((null.T @ wd).pow(2).sum(0) / wd.pow(2).sum(0).clamp_min(1e-30)).cpu()] * P).numpy())
    skew, kurt = vocab_moments(wd, unembed, gamma, softcap=CAP, centre=CENTRE)
    cols["vocab_skew"] = pa.array(torch.cat([s * skew.cpu() for s in signs]).numpy())
    cols["vocab_kurt"] = pa.array(torch.cat([kurt.cpu()] * P).numpy())


def put_live(cols: dict, name: str, ids: torch.Tensor, val: torch.Tensor, dead: torch.Tensor) -> None:
    """A token list (``put``), empty in the rows marked ``dead`` ([rows, 1]): a zero direction reads nothing (a zeroed
    neuron, its weights all 0, as 54,257 of Qwen3.5-35B-A3B's 131,072 layer-0 expert neurons are; a DeltaNet channel
    whose convolution's taps sum to zero), where its reads would be the lens's ties or a zero vector's."""
    put(cols, name, ids.masked_fill(dead, -1), val.masked_fill(dead, float("nan")))


def empty(cols: dict, name: str, n: int) -> None:
    """Empty token lists for ``n`` rows (a read without its lens: an input read's R side at L0)."""
    for x in (name, f"{name}_z"):
        put(cols, x, torch.full((n, TOP), -1, dtype=torch.int64), torch.full((n, TOP), float("nan")))


def _scatter_reads(res: dict, live_cpu: torch.Tensor, f: int, keep: torch.Tensor, signs: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
    """Scatter compacted ``layer_reads`` results over ``live_cpu`` into full ``[len(signs)*f, TOP]`` buffers."""
    P = len(signs)
    ids = torch.full((P * f, TOP), -1, dtype=keep.dtype)
    probs = torch.full((P * f, TOP), float("nan"), dtype=torch.float32)
    zids = torch.full((P * f, TOP), -1, dtype=keep.dtype)
    z = torch.full((P * f, TOP), float("nan"), dtype=torch.float32)
    if live_cpu.numel() > 0:
        for i, s in enumerate(signs):
            dst = live_cpu + i * f
            ids[dst] = keep[res["ids"][s]]
            probs[dst] = res["probs"][s]
            zids[dst] = keep[res["zids"][s]]
            z[dst] = res["z"][s]
    return ids, probs, zids, z


def _scatter_s_tops(res: dict, live_cpu: torch.Tensor, f: int, keep: torch.Tensor, signs: tuple[int, ...]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Scatter compacted ``s_tops`` results over ``live_cpu`` into full ``[len(signs)*f, TOP]`` buffers."""
    P = len(signs)
    out = {}
    for kind in ("raw", "z"):
        ids = torch.full((P * f, TOP), -1, dtype=keep.dtype)
        val = torch.full((P * f, TOP), float("nan"), dtype=torch.float32)
        if live_cpu.numel() > 0:
            for i, s in enumerate(signs):
                dst = live_cpu + i * f
                ids[dst] = keep[res[kind, s][0]]
                val[dst] = res[kind, s][1]
        out[kind] = (ids, val)
    return out


def mlp_reads(layers: list[int], dev) -> None:
    """The MLP neurons' reads (``mlp_neurons/reads/L<layer>.parquet``)."""
    dev_util.enable_tf32(dev)
    keep, unembed, gamma, null, emb = readout(dev)
    n_r_out = _r_out_count(R_FIT)
    chunked = _use_lens_chunks()
    chunk_sz = _lens_chunk_size(len(layers))
    for c0 in range(0, len(layers), chunk_sz):
        chunk = layers[c0:c0 + chunk_sz]
        r_out_layers = [l for l in chunk if l < n_r_out]
        J_out_cond = _fetch_cond_lens("R_out", R_FIT, r_out_layers, dev)
        K_mid_cond = _fetch_cond_lens("S_mid", S_FIT, chunk, dev)
        J_mid_raw = _fetch_raw_lens("R_mid", R_FIT, chunk)
        HR_mid_i = _fetch_hess("R_mid", R_FIT, [l for l in chunk if ("mid", l) not in _READ_METRIC_CACHE], hess_side="in")
        K_out_raw = _fetch_raw_lens("S_out", S_FIT, chunk)
        HS_out_o = _fetch_hess("S_out", S_FIT, [l for l in chunk if ("out", l) not in _POLAR_CACHE], hess_side="out")
        for layer in chunk:
            t0 = time.perf_counter()
            lobe = lobe_signs(layer)
            p = poles(MODEL, layer, lobe, dev)  # the write as the residual sees it; read covectors and metric
            wd, a, b, s2 = p["write"], p["a"], p["b"], p["s2"]
            f = wd.shape[1]
            cols = neuron_keys(layer, f)
            P = len(SIGNS)
            w_norm = wd.norm(dim=0).cpu()
            cos_gate_up = torch.full((f,), float("nan")) if b is None else (a * metric.vector(b, s2)).sum(1).cpu()
            cos_gate, cos_up = (x.cpu() for x in write_cosines(wd, a, b, lobe.to(dev), s2))
            dead_w = w_norm == 0
            dead = torch.cat([dead_w] * P)[:, None]  # a zero write, or a dead neuron's (weights under 1e-30: the norm underflows)
            cols["w_norm"] = pa.array(torch.cat([w_norm] * P).numpy())
            cols["cos_gate_up"] = pa.array(torch.cat([cos_gate_up] * P).numpy())
            cols["cos_write_gate"], cols["cos_write_up"] = pa.array(cos_gate.numpy()), pa.array(cos_up.numpy())
            cols["null_share"] = pa.array(torch.cat([((null.T @ wd).pow(2).sum(0) / wd.pow(2).sum(0).clamp_min(1e-30)).cpu()] * P).numpy())
            J_out_l = J_out_cond.get(layer)
            K = K_out_raw[layer].to(dev)
            PK = _polar("out", layer, K, HS_out_o.get(layer)) @ K  # [d, d_in]: the footprints' rotation, U (§29)
            if dead_w.any():
                live_w_cpu = (~dead_w).nonzero(as_tuple=True)[0]
                wd_live = wd[:, live_w_cpu.to(dev)]
                r = layer_reads(wd_live, unembed, gamma, J_out_l, signs=SIGNS, k=TOP, kz=TOP,
                                softcap=CAP, centre=CENTRE, moments=(J_out_l is None))
                skew = torch.full((f,), float("nan"), dtype=torch.float32)
                kurt = torch.full((f,), float("nan"), dtype=torch.float32)
                if live_w_cpu.numel() > 0:
                    if J_out_l is not None:
                        sk_l, ku_l = vocab_moments(wd_live, unembed, gamma, softcap=CAP, centre=CENTRE)
                    else:
                        sk_l, ku_l = r["skew"], r["kurt"]
                    skew[live_w_cpu] = sk_l
                    kurt[live_w_cpu] = ku_l
                w_ids, w_probs, w_zids, w_z = _scatter_reads(r, live_w_cpu, f, keep, SIGNS)
                put_live(cols, "write_R", w_ids, w_probs, dead)
                put_live(cols, "write_R_z", w_zids, w_z, dead)
                sw_live = wd_live.T @ PK  # [n_live, d_in]: live writes as covectors on the embeddings
                s_live = s_tops(sw_live / sw_live.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, SIGNS, TOP)
                s_sc = _scatter_s_tops(s_live, live_w_cpu, f, keep, SIGNS)
                for kind, name in (("raw", "write_S"), ("z", "write_S_z")):
                    put_live(cols, name, s_sc[kind][0], s_sc[kind][1], dead)
                del wd_live, sw_live
            else:
                r = layer_reads(wd, unembed, gamma, J_out_l, signs=SIGNS, k=TOP, kz=TOP,
                                softcap=CAP, centre=CENTRE, moments=(J_out_l is None))
                if J_out_l is not None:
                    skew, kurt = vocab_moments(wd, unembed, gamma, softcap=CAP, centre=CENTRE)
                else:
                    skew, kurt = r["skew"], r["kurt"]
                put_live(cols, "write_R", keep[by_sign(r["ids"])], by_sign(r["probs"]), dead)
                put_live(cols, "write_R_z", keep[by_sign(r["zids"])], by_sign(r["z"]), dead)
                sw = wd.T @ PK  # [f, d_in]: each write as a covector on the embeddings
                s = s_tops(sw / sw.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, SIGNS, TOP)
                for kind, name in (("raw", "write_S"), ("z", "write_S_z")):
                    put_live(cols, name, keep[torch.cat([s[kind, x][0] for x in SIGNS])], torch.cat([s[kind, x][1] for x in SIGNS]), dead)
            cols["vocab_skew"] = pa.array(torch.cat([s * skew for s in SIGNS]).numpy())
            cols["vocab_kurt"] = pa.array(torch.cat([kurt] * P).numpy())
            orth = orthogonal_write(wd, a, b, s2)
            del wd
            dead_o = dead_w | (orth.norm(dim=0) == 0).cpu()
            dead_orth = torch.cat([dead_o] * P)[:, None]
            if dead_o.any():
                live_o_cpu = (~dead_o).nonzero(as_tuple=True)[0]
                orth_live = orth[:, live_o_cpu.to(dev)]
                r = layer_reads(orth_live, unembed, gamma, J_out_l, signs=SIGNS, k=TOP, kz=TOP,
                                softcap=CAP, centre=CENTRE)
                o_ids, o_probs, o_zids, o_z = _scatter_reads(r, live_o_cpu, f, keep, SIGNS)
                put_live(cols, "write_orth_R", o_ids, o_probs, dead_orth)
                put_live(cols, "write_orth_R_z", o_zids, o_z, dead_orth)
                so_live = orth_live.T @ PK
                s_live = s_tops(so_live / so_live.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, SIGNS, TOP)
                s_sc = _scatter_s_tops(s_live, live_o_cpu, f, keep, SIGNS)
                for kind, name in (("raw", "write_orth_S"), ("z", "write_orth_S_z")):
                    put_live(cols, name, s_sc[kind][0], s_sc[kind][1], dead_orth)
                del orth_live, so_live
            else:
                r = layer_reads(orth, unembed, gamma, J_out_l, signs=SIGNS, k=TOP, kz=TOP,
                                softcap=CAP, centre=CENTRE)
                put_live(cols, "write_orth_R", keep[by_sign(r["ids"])], by_sign(r["probs"]), dead_orth)
                put_live(cols, "write_orth_R_z", keep[by_sign(r["zids"])], by_sign(r["z"]), dead_orth)
                so = orth.T @ PK
                s = s_tops(so / so.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, SIGNS, TOP)
                for kind, name in (("raw", "write_orth_S"), ("z", "write_orth_S_z")):
                    put_live(cols, name, keep[torch.cat([s[kind, x][0] for x in SIGNS])], torch.cat([s[kind, x][1] for x in SIGNS]), dead_orth)
                del so
            del orth, K, PK
            c = p["cov"]  # [P·f, d]: the read covectors, + poles then −
            del p
            J_mid = J_mid_raw[layer].to(dev)
            G = _read_metric("mid", layer, J_mid, s2, HR_mid_i.get(layer))
            a_u = a / ((a @ G) * a).sum(1, keepdim=True).clamp_min(1e-30).sqrt()
            if b is None:
                rows = a_u
            else:
                b_u = b / ((b @ G) * b).sum(1, keepdim=True).clamp_min(1e-30).sqrt()
                rows = read_rows(a_u, b_u, lobe)
                del b_u
            del a_u
            v = metric.to_vector(rows, G)
            del G, rows, a, b, s2
            dead_r = ((~torch.isfinite(c).all(1)) | (c.norm(dim=1) == 0)).cpu()  # a zero read
            dead = dead_r[:, None]
            if dead_r.any():
                r_ids_parts, r_probs_parts, r_zids_parts, r_z_parts = [], [], [], []
                for i in range(P):
                    vi = v[i * f:(i + 1) * f]
                    dead_vi = dead_r[i * f:(i + 1) * f] & ((~torch.isfinite(vi).all(1)) | (vi.norm(dim=1) == 0)).cpu()
                    if dead_vi.any():
                        live_vi_cpu = (~dead_vi).nonzero(as_tuple=True)[0]
                        ri = layer_reads(vi[live_vi_cpu.to(dev)].T, unembed, gamma, J_mid, signs=(1,), k=TOP, kz=TOP,
                                         softcap=CAP, centre=CENTRE)
                        p_ids, p_probs, p_zids, p_z = _scatter_reads(ri, live_vi_cpu, f, keep, (1,))
                    else:
                        ri = layer_reads(vi.T, unembed, gamma, J_mid, signs=(1,), k=TOP, kz=TOP, softcap=CAP, centre=CENTRE)
                        p_ids, p_probs, p_zids, p_z = keep[ri["ids"][1]], ri["probs"][1], keep[ri["zids"][1]], ri["z"][1]
                    r_ids_parts.append(p_ids)
                    r_probs_parts.append(p_probs)
                    r_zids_parts.append(p_zids)
                    r_z_parts.append(p_z)
                del v, J_mid
                put_live(cols, "read_R", torch.cat(r_ids_parts), torch.cat(r_probs_parts), dead)
                put_live(cols, "read_R_z", torch.cat(r_zids_parts), torch.cat(r_z_parts), dead)
                live_c_cpu = (~dead_r).nonzero(as_tuple=True)[0]
                cs_live = c[live_c_cpu.to(dev)] @ K_mid_cond[layer].to(dev)
                s_live = s_tops(cs_live / cs_live.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, (1,), TOP)
                s_sc = _scatter_s_tops(s_live, live_c_cpu, P * f, keep, (1,))
                for kind, name in (("raw", "read_S"), ("z", "read_S_z")):
                    put_live(cols, name, s_sc[kind][0], s_sc[kind][1], dead)
                del cs_live
            else:
                reads = [layer_reads(v[i * f:(i + 1) * f].T, unembed, gamma, J_mid, signs=(1,), k=TOP, kz=TOP, softcap=CAP,
                                     centre=CENTRE) for i in range(P)]
                del v, J_mid
                put_live(cols, "read_R", keep[torch.cat([r["ids"][1] for r in reads])], torch.cat([r["probs"][1] for r in reads]), dead)
                put_live(cols, "read_R_z", keep[torch.cat([r["zids"][1] for r in reads])], torch.cat([r["z"][1] for r in reads]), dead)
                cs = c @ K_mid_cond[layer].to(dev)
                s = s_tops(cs / cs.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, (1,), TOP)  # unit rows, as the R side's norm
                for kind, name in (("raw", "read_S"), ("z", "read_S_z")):
                    put_live(cols, name, keep[s[kind, 1][0]], s[kind, 1][1], dead)
            write(cols, neuron_table("reads", layer))
            print(f"{time.strftime('%H:%M:%S')} MLP neurons L{layer}: {len(SIGNS) * f} poles in {time.perf_counter() - t0:.0f}s", flush=True)
        del J_out_cond, K_mid_cond, J_mid_raw, HR_mid_i, K_out_raw, HS_out_o
        if chunked:
            gc.collect()


def ov_reads(layers: list[int], dev) -> None:
    """The OV neurons' reads (``ov_neurons/reads/L<layer>.parquet``), as the MLP neurons' are, at the attention's
    points: reads at its input (layer ``L − 1``'s output), the write at the MLP's input (``lenses.head_write_lens``)."""
    dev_util.enable_tf32(dev)
    keep, unembed, gamma, null, emb = readout(dev)
    signs = (1, -1)
    is_bar = registry.is_bar(MODEL)
    chunked = _use_lens_chunks()
    chunk_sz = _lens_chunk_size(len(layers))
    for c0 in range(0, len(layers), chunk_sz):
        chunk = layers[c0:c0 + chunk_sz]
        r_in_layers = [l for l in chunk if l or is_bar]
        J_w_cond = _fetch_hw_lens("R", R_FIT, chunk, conditioned=True, dev=dev)
        K_out_cond = _fetch_cond_lens("S_out", S_FIT, [l - 1 for l in chunk if l > 0], dev)
        J_in_raw = _fetch_ai_lens("R", R_FIT, r_in_layers, conditioned=False)
        HR_in_i = _fetch_ai_hess("R", R_FIT, [l for l in r_in_layers if ("in", l) not in _READ_METRIC_CACHE], hess_side="in")
        K_w_raw = _fetch_hw_lens("S", S_FIT, chunk, conditioned=False)
        HS_w_o = _fetch_hw_hess("S", S_FIT, [l for l in chunk if ("head_write", l) not in _POLAR_CACHE], hess_side="out")
        for layer in chunk:
            t0 = time.perf_counter()
            u = ov_neurons.units(MODEL, layer, dev)
            if _CACHE_SHARED_GATE and u["gate"] is not None:
                _SHARED_GATE_CACHE[layer] = u["shared"].detach().cpu()
            wd, s2 = u["write"], u["s2"]
            f = wd.shape[1]
            val_sign, gate_sign = ov_signs(layer)
            pole_sign = torch.cat([torch.ones(f), -torch.ones(f)])
            cols = neuron_keys(layer, f, site="ov")
            write_columns(cols, wd, signs, null, unembed, gamma)
            w = wd.T / metric.vec_norm(wd.T, s2).clamp_min(1e-30)
            cv = (w * u["value"]).sum(1).cpu()
            cols["cos_write_value"] = pa.array((pole_sign * val_sign * torch.cat([cv, cv])).float().numpy(), pa.float32())
            cols["v_lag"] = pa.array(torch.cat([u["v_lag"], u["v_lag"]]).to(torch.int8).cpu().numpy(), pa.int8())
            cols["v_tap"] = pa.array(torch.cat([u["v_tap"], u["v_tap"]]).float().cpu().numpy(), pa.float32())
            nan = pa.array(torch.full((2 * f,), float("nan"), dtype=torch.float32).numpy(), pa.float32())
            if u["gate"] is not None:
                cg = (w * u["gate"]).sum(1).cpu()
                cols["gate_shared"] = pa.array(torch.cat([u["gate_shared"].cpu()] * 2).float().numpy(), pa.float32())
                cols["cos_write_gate"] = pa.array((pole_sign * gate_sign * torch.cat([cg, cg])).float().numpy(), pa.float32())
            else:
                cols["gate_shared"], cols["cos_write_gate"] = nan, nan
            if ov_neurons.fitted(MODEL, layer):
                bov = ov_neurons.basis(MODEL, layer)
                cols["live"] = pa.array(torch.cat([bov["live"], bov["live"]]).bool().cpu().numpy(), pa.bool_())
                for k in ("stability", "kurtosis"):
                    cols[k] = pa.array(torch.cat([bov[k], bov[k]]).float().cpu().numpy(), pa.float32())
                sk = bov["skew"].float().cpu()
                cols["skew"] = pa.array(torch.cat([sk, -sk]).numpy(), pa.float32())
            else:
                cols["live"] = pa.array(torch.ones(2 * f, dtype=torch.bool).numpy(), pa.bool_())
                for k in ("stability", "kurtosis", "skew"):
                    cols[k] = nan
            dead_w = torch.cat([((~torch.isfinite(wd).all(0)) | (wd.norm(dim=0) == 0)).cpu()] * 2)[:, None]
            r = layer_reads(wd, unembed, gamma, J_w_cond[layer], signs=signs, k=TOP, kz=TOP,
                            softcap=CAP, centre=CENTRE)
            put_live(cols, "write_R", keep[by_sign(r["ids"], signs)], by_sign(r["probs"], signs), dead_w)
            put_live(cols, "write_R_z", keep[by_sign(r["zids"], signs)], by_sign(r["z"], signs), dead_w)
            K = K_w_raw[layer].to(dev)
            sw = wd.T @ (_polar("head_write", layer, K, HS_w_o.get(layer)) @ K)
            st = s_tops(sw / sw.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, signs, TOP)
            for kind, name in (("raw", "write_S"), ("z", "write_S_z")):
                put_live(cols, name, keep[torch.cat([st[kind, x][0] for x in signs])], torch.cat([st[kind, x][1] for x in signs]), dead_w)
            # the read rows: per-pole signed value and gate (ov_signs accounts for DeltaNet A-sign, SiLU(v), and silu(z) neg_lobe)
            has_r_in = bool(layer or is_bar)
            J_in = J_in_raw[layer].to(dev) if has_r_in else None
            K_in = K_out_cond[layer - 1].to(dev) if layer else None  # the S-lens to the attention's input (L0: the embeddings)
            G = _read_metric("in", layer, J_in, s2, HR_in_i.get(layer)) if has_r_in else None
            read_sides = (("value", u["value"], val_sign),) + ((("gate", u["gate"], gate_sign),) if u["gate"] is not None else ())
            for name, c, sgn in read_sides:
                dead = torch.cat([((~torch.isfinite(c).all(1)) | (c.norm(dim=1) == 0)).cpu()] * 2)[:, None]
                out = lambda x, ids, val: put_live(cols, x, ids, val, dead)  # noqa: E731
                if bool((sgn > 0).all()):
                    if has_r_in:
                        r = layer_reads(metric.to_vector(c, G).T, unembed, gamma, J_in, signs=(1,), k=TOP,
                                        kz=TOP, softcap=CAP, centre=CENTRE)
                        out(f"{name}_R", keep[torch.cat([r["ids"][1], r["ids"][1]])], torch.cat([r["probs"][1], r["probs"][1]]))
                        out(f"{name}_R_z", keep[torch.cat([r["zids"][1], r["zids"][1]])], torch.cat([r["z"][1], r["z"][1]]))
                    else:
                        empty(cols, f"{name}_R", 2 * f)
                    cs = c @ K_in if K_in is not None else c
                    st = s_tops(cs / cs.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, (1,), TOP)
                    for kind, x in (("raw", f"{name}_S"), ("z", f"{name}_S_z")):
                        out(x, keep[torch.cat([st[kind, 1][0], st[kind, 1][0]])], torch.cat([st[kind, 1][1], st[kind, 1][1]]))
                elif bool((sgn[:f] == -sgn[f:]).all()):
                    c_pos = c * sgn[:f, None].to(dev)
                    if has_r_in:
                        r = layer_reads(metric.to_vector(c_pos, G).T, unembed, gamma, J_in, signs=signs, k=TOP,
                                        kz=TOP, softcap=CAP, centre=CENTRE)
                        out(f"{name}_R", keep[by_sign(r["ids"], signs)], by_sign(r["probs"], signs))
                        out(f"{name}_R_z", keep[by_sign(r["zids"], signs)], by_sign(r["z"], signs))
                    else:
                        empty(cols, f"{name}_R", 2 * f)
                    cs = c_pos @ K_in if K_in is not None else c_pos
                    st = s_tops(cs / cs.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, signs, TOP)
                    for kind, x in (("raw", f"{name}_S"), ("z", f"{name}_S_z")):
                        out(x, keep[torch.cat([st[kind, s][0] for s in signs])], torch.cat([st[kind, s][1] for s in signs]))
                else:
                    csgn = torch.cat([c, c]) * sgn[:, None].to(dev)
                    if has_r_in:
                        r = layer_reads(metric.to_vector(csgn, G).T, unembed, gamma, J_in, signs=(1,), k=TOP,
                                        kz=TOP, softcap=CAP, centre=CENTRE)
                        out(f"{name}_R", keep[r["ids"][1]], r["probs"][1])
                        out(f"{name}_R_z", keep[r["zids"][1]], r["z"][1])
                    else:
                        empty(cols, f"{name}_R", 2 * f)
                    cs = csgn @ K_in if K_in is not None else csgn
                    st = s_tops(cs / cs.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, (1,), TOP)
                    for kind, x in (("raw", f"{name}_S"), ("z", f"{name}_S_z")):
                        out(x, keep[st[kind, 1][0]], st[kind, 1][1])
            if u["gate"] is None:
                empty(cols, "gate_R", 2 * f)
                empty(cols, "gate_S", 2 * f)
            write(cols, neuron_table("reads", layer, site="ov"))
            print(f"{time.strftime('%H:%M:%S')} OV neurons L{layer}: {2 * f} poles in {time.perf_counter() - t0:.0f}s",
                  flush=True)
        del J_w_cond, K_out_cond, J_in_raw, HR_in_i, K_w_raw, HS_w_o
        if chunked:
            gc.collect()


def qk_reads(layers: list[int], dev) -> None:
    """The QK neurons' reads (``qk_neurons/reads/L<layer>.parquet``): long-format ``4f`` rows (``side="k"`` ``+``/``−``
    poles, then ``side="q"`` ``+``/``−`` poles), each side's row at the mixer's input (layer ``L − 1``'s output)."""
    dev_util.enable_tf32(dev)
    keep, unembed, gamma, _, emb = readout(dev, with_null=False)
    signs = (1, -1)
    is_bar = registry.is_bar(MODEL)
    chunked = _use_lens_chunks()
    chunk_sz = _lens_chunk_size(len(layers))
    for c0 in range(0, len(layers), chunk_sz):
        chunk = layers[c0:c0 + chunk_sz]
        r_in_layers = [l for l in chunk if l or is_bar]
        K_out_cond = _fetch_cond_lens("S_out", S_FIT, [l - 1 for l in chunk if l > 0], dev)
        J_in_raw = _fetch_ai_lens("R", R_FIT, r_in_layers, conditioned=False)
        HR_in_i = _fetch_ai_hess("R", R_FIT, [l for l in r_in_layers if ("in", l) not in _READ_METRIC_CACHE], hess_side="in")
        for layer in chunk:
            t0 = time.perf_counter()
            r = qk_neurons.read_rows(MODEL, layer, dev)
            f, s2 = r["k"].shape[0], metric.s2(MODEL, "in", layer, dev)
            cols = qk_sided_keys(layer, f, MODEL)
            has_r_in = bool(layer or is_bar)
            J_in = J_in_raw[layer].to(dev) if has_r_in else None
            K_in = K_out_cond[layer - 1].to(dev) if layer else None  # the S-lens to the mixer's input (L0: the embeddings)
            G = _read_metric("in", layer, J_in, s2, HR_in_i.get(layer)) if has_r_in else None
            per = {k: [] for k in ("read_R", "read_R_z", "read_S", "read_S_z")}
            deads, lags, taps = [], [], []
            for side in "kq":
                c = r[side]
                deads.append(torch.cat([(c.norm(dim=1) == 0).cpu()] * 2)[:, None])  # a zero row (taps summing to zero)
                if has_r_in:
                    rr = layer_reads(metric.to_vector(c, G).T, unembed, gamma, J_in, signs=signs, k=TOP,
                                     kz=TOP, softcap=CAP, centre=CENTRE)
                    per["read_R"].append((keep[by_sign(rr["ids"], signs)], by_sign(rr["probs"], signs)))
                    per["read_R_z"].append((keep[by_sign(rr["zids"], signs)], by_sign(rr["z"], signs)))
                cs_s = c @ K_in if K_in is not None else c
                st = s_tops(cs_s / cs_s.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, signs, TOP)
                for kind, x in (("raw", "read_S"), ("z", "read_S_z")):
                    per[x].append((keep[torch.cat([st[kind, y][0] for y in signs])],
                                   torch.cat([st[kind, y][1] for y in signs])))
                lags.append(torch.cat([r[f"{side}_lag"]] * 2).to(torch.int8).cpu())
                taps.append(torch.cat([r[f"{side}_tap"]] * 2).float().cpu())
            dead = torch.cat(deads)
            if has_r_in:
                for x in ("read_R", "read_R_z"):
                    put_live(cols, x, torch.cat([p[0] for p in per[x]]), torch.cat([p[1] for p in per[x]]), dead)
            else:
                empty(cols, "read_R", 4 * f)
            for x in ("read_S", "read_S_z"):
                put_live(cols, x, torch.cat([p[0] for p in per[x]]), torch.cat([p[1] for p in per[x]]), dead)
            cols["lag"] = pa.array(torch.cat(lags).numpy(), pa.int8())
            cols["tap"] = pa.array(torch.cat(taps).numpy(), pa.float32())
            unit = {s: r[s] / metric.cov_norm(r[s], s2).clamp_min(1e-30) for s in "kq"}
            cos = (unit["k"] * metric.vector(unit["q"], s2)).sum(1).cpu()
            cols["cos_key_query"] = pa.array(torch.cat([cos] * 4).float().numpy(), pa.float32())  # slot-level cosine on both sides
            write(cols, neuron_table("reads", layer, site="qk"))
            print(f"{time.strftime('%H:%M:%S')} QK neurons L{layer}: {4 * f} sided poles in {time.perf_counter() - t0:.0f}s", flush=True)
        del K_out_cond, J_in_raw, HR_in_i
        if chunked:
            gc.collect()


def kq_reads(layers: list[int], dev) -> None:
    """The K and Q neurons' reads (``k_neurons/reads``, ``q_neurons/reads``, ``L<layer>.parquet``): each one's row on the
    pole's sign at the attention's input (layer ``L − 1``'s output), as a QK neuron's side, with its basis's stats and
    a K neuron's ``beta`` (its pull from the average query of the query heads reading it, signed by the pole).
    K↔Q pairings through ``M`` live in the unified graph table (``edges.py --site kq``)."""
    dev_util.enable_tf32(dev)
    keep, unembed, gamma, _, emb = readout(dev, with_null=False)
    st_off = extra_inv = None
    if ACTS.exists():
        saved = torch.load(ACTS, weights_only=False, map_location="cpu", mmap=True)
        st_off = saved["state"]["total"].get("offset")
        extra_inv = saved["state"]["extra"].get("inv_freq")
    signs = (1, -1)
    is_bar = registry.is_bar(MODEL)
    chunked = _use_lens_chunks()
    chunk_sz = _lens_chunk_size(len(layers))
    for c0 in range(0, len(layers), chunk_sz):
        chunk = layers[c0:c0 + chunk_sz]
        r_in_layers = [l for l in chunk if l or is_bar]
        K_out_cond = _fetch_cond_lens("S_out", S_FIT, [l - 1 for l in chunk if l > 0], dev)
        J_in_raw = _fetch_ai_lens("R", R_FIT, r_in_layers, conditioned=False)
        HR_in_i = _fetch_ai_hess("R", R_FIT, [l for l in r_in_layers if ("in", l) not in _READ_METRIC_CACHE], hess_side="in")
        for layer in chunk:
            r = kq_neurons.read_rows(MODEL, layer, dev)
            geo = geometry.layout(MODEL)[layer]
            hd = geo.kd
            inv = geometry.layer_inv_freq(extra_inv, MODEL, layer) if extra_inv is not None else None
            Rbar = None
            if inv is not None and st_off is not None:
                off = st_off[layer, :geo.q_heads].float()
                Rbar = rope_mean(off, inv, hd, attn_scale=geometry.layer_rope_attn_scale(MODEL, layer))
            elif kq_neurons.rotary_mask(MODEL, layer).any():
                print(f"WARNING: kq_reads L{layer} has RoPE but {ACTS} lacks offset/inv_freq; falling back to Rbar=I", flush=True)
            _, beta = kq_neurons.pairs(MODEL, layer, Rbar=Rbar)  # [H, j]
            b_lay = kq_neurons.basis(MODEL, layer)
            qh = geo.kv_heads if geo.deltanet else geo.q_heads
            rep = qh // geo.kv_heads
            has_r_in = bool(layer or is_bar)
            J_in = J_in_raw[layer].to(dev) if has_r_in else None
            K_in = K_out_cond[layer - 1].to(dev) if layer else None  # the S-lens to the attention's input (L0: the embeddings)
            G = _read_metric("in", layer, J_in, None, HR_in_i.get(layer)) if has_r_in else None
            for side in "kq":
                t0 = time.perf_counter()
                c = r[side]
                f = c.shape[0]
                bside = b_lay[side]
                cols = neuron_keys(layer, f, site=side)
                dead = torch.cat([((~bside["live"].cpu()) | (c.norm(dim=1) == 0).cpu())] * 2)[:, None]
                if has_r_in:
                    rr = layer_reads(metric.to_vector(c, G).T, unembed, gamma, J_in, signs=signs, k=TOP,
                                     kz=TOP, softcap=CAP, centre=CENTRE)
                    put_live(cols, "read_R", keep[by_sign(rr["ids"], signs)], by_sign(rr["probs"], signs), dead)
                    put_live(cols, "read_R_z", keep[by_sign(rr["zids"], signs)], by_sign(rr["z"], signs), dead)
                else:
                    empty(cols, "read_R", 2 * f)
                cs_s = c @ K_in if K_in is not None else c
                st = s_tops(cs_s / cs_s.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, signs, TOP)
                for kind, x in (("raw", "read_S"), ("z", "read_S_z")):
                    put_live(cols, x, keep[torch.cat([st[kind, y][0] for y in signs])], torch.cat([st[kind, y][1] for y in signs]), dead)
                cols["live"] = pa.array(torch.cat([bside["live"], bside["live"]]).bool().cpu().numpy(), pa.bool_())
                for k in ("stability", "kurtosis"):
                    cols[k] = pa.array(torch.cat([bside[k], bside[k]]).float().cpu().numpy(), pa.float32())
                sk = bside["skew"].float().cpu()
                cols["skew"] = pa.array(torch.cat([sk, -sk]).numpy(), pa.float32())
                rot = bside["rotary"].bool().cpu() if "rotary" in bside else kq_neurons.rotary_mask(MODEL, layer).repeat(f // hd)
                cols["rotary"] = pa.array(torch.cat([rot, rot]).numpy(), pa.bool_())
                if "shifted" in bside:
                    sh = bside["shifted"].bool().cpu()
                    cols["shifted"] = pa.array(torch.cat([sh, sh]).numpy(), pa.bool_())
                if side == "k":
                    b = beta.float().view(geo.kv_heads, rep, hd).mean(1).flatten()
                    b = b.masked_fill(~bside["live"].cpu(), float("nan"))
                    cols["beta"] = pa.array(torch.cat([b, -b]).numpy(), pa.float32())
                write(cols, neuron_table("reads", layer, site=side))
                print(f"{time.strftime('%H:%M:%S')} {side.upper()} neurons L{layer}: {2 * f} poles in "
                      f"{time.perf_counter() - t0:.0f}s", flush=True)
        del K_out_cond, J_in_raw, HR_in_i
        if chunked:
            gc.collect()


def lists(cols: dict, name: str, z: torch.Tensor, keep: torch.Tensor, neg: bool = True, dev=None,
          chunk_layers: int = 4) -> None:
    """A head read's token lists from its per-token z ``[L, H, V]`` (the grid of heads): the top tokens by z, by z
    z-scored across the layer's heads (``_z``), and with ``neg`` the bottom ones (``_neg``). A row without the read
    (NaN: L0's ``qk_self_R``, an attention head's β, a place in the grid with no head) gets empty lists.

    Processed in chunks of ``chunk_layers`` along dim 0 so transient device memory stays bounded (``<500 MB`` even
    for 64-layer models) without allocating a full fp32 copy of ``z``."""
    L, H = z.shape[0], z.shape[1]
    n = L * H
    specs = [(suffix, sign, tag, f"{name}{tag}{suffix}")
             for suffix in ("", "_z")
             for sign, tag in (((1, ""), (-1, "_neg")) if neg else ((1, ""),))]
    out_ids = {k: torch.full((n, TOP), -1, dtype=torch.int64) for _, _, _, k in specs}
    out_val = {k: torch.full((n, TOP), float("nan"), dtype=torch.float32) for _, _, _, k in specs}
    step = max(1, chunk_layers)
    for l0 in range(0, L, step):
        l1 = min(l0 + step, L)
        zl = z[l0:l1].to(dev, non_blocking=True).float() if dev is not None else z[l0:l1].float()
        has = ~zl.isnan().all(-1)  # [cl, H]
        if not has.any():
            del zl, has
            continue
        zc = (zl - zl.mean(1, keepdim=True)) / zl.std(1, keepdim=True).clamp_min(1e-6)
        part = has.any(1) & ~has.all(1)  # layers where some places lack the read: z across those that have it
        if part.any():
            w = has[part][..., None].float()
            cnt = w.sum(1, keepdim=True)
            zm = zl[part].nan_to_num(0.0)
            mu = (zm * w).sum(1, keepdim=True) / cnt
            sd = ((zm - mu).pow(2) * w).sum(1, keepdim=True).div((cnt - 1).clamp_min(1)).sqrt()
            zc[part] = (zl[part] - mu) / sd.clamp_min(1e-6)
        has_flat = has.flatten().cpu()
        r0, r1 = l0 * H, l1 * H
        for suffix, sign, _, key in specs:
            x = zl if suffix == "" else zc
            v, i = (sign * x).flatten(0, 1).nan_to_num(0.0).topk(TOP, dim=-1)
            ids_c, v_c = keep[i.cpu()], (sign * v).cpu()
            ids_c[~has_flat], v_c[~has_flat] = -1, float("nan")
            out_ids[key][r0:r1] = ids_c
            out_val[key][r0:r1] = v_c
        del zl, has, zc
    for _, _, _, key in specs:
        put(cols, key, out_ids[key], out_val[key])


def empty_head_lists(cols: dict, name: str, n: int, neg: bool = True) -> None:
    """Empty head-read token lists matching ``lists`` when a read is absent across the whole model."""
    for suffix in ("", "_z"):
        for tag in (("", "_neg") if neg else ("",)):
            put(cols, f"{name}{tag}{suffix}", torch.full((n, TOP), -1, dtype=torch.int64),
                torch.full((n, TOP), float("nan")))


_HEAD_CHUNK_BYTES = 256 << 20  # 256 MiB ceiling per [V, h_chunk, hd/kd] fp32 block in heads()


def _head_chunk(Hl: int, V: int, dim: int, budget_bytes: int = _HEAD_CHUNK_BYTES) -> int:
    """Number of query heads per chunk so ``V * h_chunk * dim * 4 <= budget_bytes``."""
    return max(1, min(Hl, budget_bytes // max(1, V * dim * 4)))


def _gather_kv_chunk(X_kv: torch.Tensor, h0: int, h1: int, rep: int) -> torch.Tensor:
    """Select the GQA-repeated ``[V, h1 - h0, dim]`` view/slice from unexpanded ``[V, kvh, dim]`` without full expansion."""
    if h1 - h0 == 1:
        g = h0 // rep
        return X_kv[:, g:g + 1, :]
    if rep == 1:
        return X_kv[:, h0:h1, :]
    idx = torch.arange(h0, h1, device=X_kv.device) // rep
    return X_kv[:, idx, :]


def heads(dev) -> None:
    dev_util.enable_tf32(dev)
    geo = geometry.layout(MODEL)
    L, H = len(geo), geometry.max_heads(MODEL)  # a grid of heads, each layer's first (Qwen3.5's DeltaNet layers have more)
    grid = geometry.head_grid(MODEL)
    keep, unembed, gamma, _, emb = readout(dev, with_null=False)
    V = len(keep)
    E = emb.float()
    Wu = geometry.centre(unembed.float() * gamma, MODEL)  # the readout, W_U diag(γ) (P)
    del unembed, gamma, emb
    _READOUT_CACHE.clear()
    dev_util.empty_cache(dev)
    saved = torch.load(ACTS, weights_only=False, map_location="cpu", mmap=True)
    st, extra = saved["state"]["total"], saved["state"]["extra"]
    n_q, n_k = float(st["n_q"]), float(st["n_k"])
    z_keys = ["ov_R", "ov_S", "qk_S", "qk_self_S", "qk_self_R"]
    if any(g.deltanet for g in geo):
        z_keys.extend(("beta_S", "decay_S", "beta_R", "decay_R"))
    if any(g.gated for g in geo):
        z_keys.extend(("gate_S", "gate_R"))
    z = {k: torch.full((L, H, V), float("nan"), dtype=torch.float16) for k in z_keys}
    score = {k: torch.full((L, H), float("nan")) for k in ("ov_R_copy", "ov_S_copy")}
    is_bar = registry.is_bar(MODEL)
    chunked = _use_lens_chunks()
    chunk_sz = _lens_chunk_size(L)
    all_layers = list(range(L))
    for c0 in range(0, L, chunk_sz):
        chunk = all_layers[c0:c0 + chunk_sz]
        r_in_layers = [l for l in chunk if l or is_bar]
        J_w_cond = _fetch_hw_lens("R", R_FIT, chunk, conditioned=True, dev=dev)
        K_out_cond = _fetch_cond_lens("S_out", S_FIT, [l - 1 for l in chunk if l > 0], dev)
        J_in_raw = _fetch_ai_lens("R", R_FIT, r_in_layers, conditioned=False)
        HR_in_i = _fetch_ai_hess("R", R_FIT, [l for l in r_in_layers if ("in", l) not in _READ_METRIC_CACHE], hess_side="in")
        K_w_raw = _fetch_hw_lens("S", S_FIT, chunk, conditioned=False)
        HS_w_o = _fetch_hw_hess("S", S_FIT, [l for l in chunk if ("head_write", l) not in _POLAR_CACHE], hess_side="out")
        for layer in chunk:
            g = geo[layer]
            Hl, kvh, hd, kd = g.q_heads, g.kv_heads, g.head_dim, g.kd
            qk = head_weights(MODEL, g, st, dev)  # a DeltaNet's SiLU ratio and an output gate averaged over positions
            Wq, Wk, bq = qk["Wq"], qk["Wk"], qk["bq"]  # times the input norm's weight; GPT-NeoX's query bias
            Wv, Wo = qk["Wv"], qk["Wo"]  # W_V (W_K where keys are values) × γ_in; [d, H·hd], × γ_post for Gemma
            X = geometry.centre(E @ K_out_cond[layer - 1].to(dev).T if layer else E, MODEL)  # [V, d]: each token's footprint where the head reads
            # OV: M[u, v] = A_u · B_v, A the output lens's token rows through W_O^h, B each input through W_V
            # (and Gemma's v_norm's true derivative, averaged over positions). Keep Bv unexpanded at v_heads and
            # stream bounded head chunks so global GQA layers (e.g. Gemma 4 12B: Hl=16, kv=1, hd=512) stay <4.5 GB.
            Bv = (X @ Wv.T).view(V, g.v_heads, hd)
            if "v_r" in st and float(st["v_r"][layer, :kvh].abs().sum()) > 0:  # Gemma's v_norm (Qwen3's files have none)
                Av = norm_derivative(torch.ones(hd, device=dev), st["v_r"][layer, :kvh].float().to(dev),
                                     st["v_m"][layer, :kvh, :hd, :hd].float().to(dev), n_k)
                Bv = torch.einsum("gij,vgj->vgi", Av, Bv)
            v_rep = Hl // g.v_heads
            h_chunk_ov = _head_chunk(Hl, V, hd)
            for name in ("ov_R", "ov_S"):
                if name == "ov_R":
                    M_ov = (J_w_cond[layer].to(dev) @ Wo).view(-1, Hl, hd)
                    base = Wu
                else:
                    Km = K_w_raw[layer].to(dev)
                    M_ov = (Km.T @ (_polar("head_write", layer, Km, HS_w_o.get(layer)) @ Wo)).view(-1, Hl, hd)
                    del Km
                    base = E
                d_src = M_ov.shape[0]
                for h0 in range(0, Hl, h_chunk_ov):
                    h1 = min(h0 + h_chunk_ov, Hl)
                    A_blk = (base @ M_ov[:, h0:h1, :].reshape(d_src, -1)).view(V, h1 - h0, hd)
                    B_blk = _gather_kv_chunk(Bv, h0, h1, v_rep)
                    z[name][layer, h0:h1] = own_token_z(A_blk, B_blk).T.half().cpu()
                    score[f"{name}_copy"][layer, h0:h1] = copy_score(A_blk, B_blk)
                    del A_blk, B_blk
                del M_ov
            del Bv
            # QK: logit q̃ᵀ R̄ k̃, footprints at unit length (a footprint's size would rank keys across tokens), Euclidean
            # as the input norm's rms takes it.
            Xu = X / X.norm(dim=1, keepdim=True)
            del X
            # per-layer blocks of the statistics (padded to the largest head size and key-head count); without q/k norms
            # (GPT-NeoX), the identity, the queries and keys reading the input norm's own true derivative averaged over
            # positions (as the lenses do, layers._scores_norm), at a footprint's unit rms: x̂ (I − E[r³ x xᵀ] / (d E[r])),
            # and a footprint's query at the input norm's unit rms, √d x̂, beside the query bias (the key bias adds one
            # score to every key of a query, and cancels)
            An = None
            if qk["q_norm"] is None:
                Aq, Ak = torch.eye(kd, device=dev).expand(Hl, kd, kd), torch.eye(kd, device=dev).expand(kvh, kd, kd)
                d = Xu.shape[1]
                An = torch.eye(d, device=dev) - st["in_m"][layer].float().to(dev) / (d * float(st["in_r"][layer]))
                Xu = Xu @ An  # symmetric
            else:
                Aq = norm_derivative(qk["q_norm"], st["q_r"][layer, :Hl].float().to(dev),
                                     st["q_m"][layer, :Hl, :kd, :kd].float().to(dev), n_q, qk["q_width"])
                Ak = norm_derivative(qk["k_norm"], st["k_r"][layer, :kvh].float().to(dev),
                                     st["k_m"][layer, :kvh, :kd, :kd].float().to(dev), n_k, qk["k_width"])

            def query_chunk(x, h0: int, h1: int, Wq=Wq, bq=bq, kd=kd):
                w = Wq[h0 * kd:h1 * kd]
                return x @ w.T if bq is None else x.shape[-1] ** 0.5 * (x @ w.T) + bq[h0 * kd:h1 * kd]

            inv = geometry.layer_inv_freq(extra["inv_freq"], MODEL, layer)
            if inv is None:  # no RoPE (a DeltaNet; Olmo Hybrid's attention)
                Rbar = torch.eye(kd, device=dev).expand(Hl, kd, kd)
            else:
                off = st["offset"][layer, :Hl].float().to(dev)
                Rbar = rope_mean(off, inv.to(dev), kd, attn_scale=geometry.layer_rope_attn_scale(MODEL, layer))
            R_eff = Rbar
            if qk.get("B") is not None:
                B_h = qk["B"].to(dev)
                if B_h.shape[0] != Hl:
                    B_h = B_h.repeat_interleave(Hl // B_h.shape[0], dim=0)
                R_eff = torch.einsum("hij,hjk->hik", B_h, Rbar)
                del B_h
            # Keep Kv unexpanded at [V, kvh, kd] and stream QK statistics in bounded head chunks.
            Kv = torch.einsum("gij,vgj->vgi", Ak, (Xu @ Wk.T).view(V, kvh, kd))
            q_mean = (st["q"][layer, :Hl, :kd] / n_q).float().to(dev)
            if g.deltanet:
                q_mean = q_mean * torch.where(st["qk_sign"][layer, :Hl].to(dev) < 0, -1.0, 1.0)[:, None]
            kv_rep = Hl // kvh
            h_chunk_qk = _head_chunk(Hl, V, kd)
            for h0 in range(0, Hl, h_chunk_qk):
                h1 = min(h0 + h_chunk_qk, Hl)
                Kv_blk = _gather_kv_chunk(Kv, h0, h1, kv_rep)
                Kr_blk = torch.einsum("hij,vhj->vhi", R_eff[h0:h1], Kv_blk)
                del Kv_blk
                a_blk = torch.einsum("vhi,hi->vh", Kr_blk, q_mean[h0:h1])
                z["qk_S"][layer, h0:h1] = ((a_blk - a_blk.mean(0)) / a_blk.std(0).clamp_min(1e-6)).T.half().cpu()
                del a_blk
                Qv_blk = torch.einsum("hij,vhj->vhi", Aq[h0:h1], query_chunk(Xu, h0, h1).view(V, h1 - h0, kd))
                z["qk_self_S"][layer, h0:h1] = own_token_z(Kr_blk, Qv_blk).T.half().cpu()
                del Kr_blk, Qv_blk
            # a DeltaNet's write strength's and decay's rows, a gated head's shared gate direction (the mean of its
            # channels' unit gate rows, ov_neurons.units): footprint z through S, and (from L1, or L0 on BAR) logit z through R
            gates = projections.delta_gates(MODEL, g, dev) if g.deltanet else {}
            if g.gated:
                sh = _SHARED_GATE_CACHE.pop(layer, None)
                gates["gate"] = ov_neurons.units(MODEL, layer, dev)["shared"] if sh is None else sh.to(dev)
            if gates:
                for name, w in gates.items():
                    a = Xu @ w.T  # [V, H]
                    z[f"{name}_S"][layer, :Hl] = ((a - a.mean(0)) / a.std(0).clamp_min(1e-6)).T.half().cpu()
            del Xu
            has_r_in = bool(layer or is_bar)
            Jl = J_in_raw[layer].to(dev) if has_r_in else None
            G_in = _read_metric("in", layer, Jl, None, HR_in_i.get(layer)) if has_r_in else None
            if has_r_in:  # the query the position's R-lens direction (what it says: a read row through the R-lens, as a vector
                # through the lens's polar factor in the metric, as read_R), the key its footprint
                Ru = geometry.centre(Wu @ (Jl @ G_in.to(Jl.device, Jl.dtype)), MODEL)
                Ru = Ru / Ru.norm(dim=1, keepdim=True).clamp_min(1e-30)
                if An is not None:
                    Ru = Ru @ An
                for h0 in range(0, Hl, h_chunk_qk):
                    h1 = min(h0 + h_chunk_qk, Hl)
                    Kv_blk = _gather_kv_chunk(Kv, h0, h1, kv_rep)
                    Kr_blk = torch.einsum("hij,vhj->vhi", R_eff[h0:h1], Kv_blk)
                    del Kv_blk
                    Qr_blk = torch.einsum("hij,vhj->vhi", Aq[h0:h1], query_chunk(Ru, h0, h1).view(V, h1 - h0, kd))
                    z["qk_self_R"][layer, h0:h1] = own_token_z(Kr_blk, Qr_blk).T.half().cpu()
                    del Kr_blk, Qr_blk
                del Ru
                if gates:
                    for name, w in gates.items():
                        v = metric.to_vector(w, G_in)
                        a = Wu @ (Jl @ v.T)  # [V, H]: R-lens logits (per-head norm factor cancels in z)
                        z[f"{name}_R"][layer, :Hl] = ((a - a.mean(0)) / a.std(0).clamp_min(1e-6)).T.half().cpu()
            del Kv, R_eff, Aq, Ak, Jl, G_in
            print(f"{time.strftime('%H:%M:%S')} heads L{layer}", flush=True)
        del J_w_cond, K_out_cond, J_in_raw, HR_in_i, K_w_raw, HS_w_o
        if chunked:
            gc.collect()
    del E, Wu
    dev_util.empty_cache(dev)
    TOKEN_Z.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"keep": keep, **z}, TOKEN_Z)

    # In context: attends-to against the attention each key token receives; alignment with OV.
    seen = st["occ"][keep] >= MIN_OCC
    recv = (st["recv"][:, :, keep][:, :, seen] / st["pairs"][keep][seen]).float()  # [L, H, seen]
    draw = torch.randint(1, max(2, H), (L, H), generator=torch.Generator().manual_seed(0))  # another head of the layer, a control
    ctx, ctx_ctl, align, align_ctl = (torch.full((L, H), float("nan")) for _ in range(4))
    rk = lambda x: x.argsort(-1).argsort(-1).float()
    for l, g in enumerate(geo):
        Hl = g.q_heads
        hh = torch.arange(Hl, device=dev)
        other = ((torch.arange(Hl) + 1 + (draw[l, :Hl] - 1) % max(1, Hl - 1)) % Hl).to(dev)  # (H heads in every layer: the draw itself)
        za, zo, rr = (rk(x[:Hl].to(dev).float()) for x in (z["qk_S"][l], z["ov_R"][l], recv[l]))
        za_s = rk(z["qk_S"][l, :Hl][:, seen].to(dev).float())
        za, zo, rr, za_s = (x - x.mean(-1, keepdim=True) for x in (za, zo, rr, za_s))
        nrm = lambda x: x / x.norm(dim=-1, keepdim=True)
        c1, c2 = nrm(za_s) @ nrm(rr).T, nrm(za) @ nrm(zo).T  # [H, H']
        ctx[l, :Hl], ctx_ctl[l, :Hl] = c1.diagonal().cpu(), c1[other, hh].cpu()
        align[l, :Hl], align_ctl[l, :Hl] = c2.diagonal().cpu(), c2[hh, other].cpu()
    med = {k: z[k].float().median(-1).values for k in ("qk_self_S", "qk_self_R")}

    cols = head_keys()
    cols |= {k: pa.array(v.flatten().numpy()) for k, v in score.items()}
    for k, v in med.items():
        cols[f"{k}_med"] = pa.array(v.flatten().numpy())
    cols["qk_ctx_rho"] = pa.array(ctx.flatten().numpy())
    cols["qk_ov_rho"] = pa.array(align.flatten().numpy())
    for name in ("ov_R", "ov_S", "qk_S", "beta_S", "decay_S", "beta_R", "decay_R", "gate_S", "gate_R"):
        if name in z:
            lists(cols, name, z[name], keep, dev=dev)
        else:
            empty_head_lists(cols, name, L * H, neg=True)
    lists(cols, "qk_self_S", z["qk_self_S"], keep, neg=False, dev=dev)
    lists(cols, "qk_self_R", z["qk_self_R"], keep, neg=False, dev=dev)  # L0 has no R-lens input on non-BAR
    write_heads(cols, head_table("reads"))

    dup = extra["duplicate"][grid]  # the heads that exist, layer-major
    is_dup = dup > 0.3
    late = grid.clone()
    if not is_bar:
        late[0] = False  # qk_self_R from L1 (from L0 on BAR)
    real = lambda x: x[grid]
    lines = [(f"head reads, {MODEL}: {int(grid.sum())} heads in {L} layers, {V} tokens; QK statistics over "
              f"{saved['meta']['docs']} documents, {int(seen.sum())} tokens seen {MIN_OCC}+ times as keys"), "",
             (f"qk_self_S against duplicate-token heads (duplicate > 0.3, {int(is_dup.sum())} heads): AUROC "
              f"{auroc(real(med['qk_self_S']), is_dup):.2f}, Spearman with the duplicate score "
              f"{spearman(real(med['qk_self_S']), dup):+.2f}; qk_self_R {auroc(med['qk_self_R'][late], extra['duplicate'][late] > 0.3):.2f} "
              f"{'(from L0)' if is_bar else '(from L1)'}"),
             "", ("by band: qk_ctx_rho mean (own / control head), share past +0.2 (own / control); qk_ov_rho mean "
                  "(own / control), share past +0.2 and under −0.2 (own / control); ov_R_copy and ov_S_copy medians; "
                  "qk_self_S and qk_self_R medians")]
    table = {"qk_self_S_auroc": auroc(real(med["qk_self_S"]), is_dup),
             "qk_self_R_auroc": auroc(med["qk_self_R"][late], extra["duplicate"][late] > 0.3), "bands": {}}
    for lo, hi in BANDS + ((0, L - 1),):
        s = slice(lo, hi + 1)
        b = lambda x, s=s: x[s][grid[s]]  # the band's heads
        row = {"ctx": [b(ctx).mean().item(), b(ctx_ctl).mean().item(), (b(ctx) > 0.2).float().mean().item(),
                       (b(ctx_ctl) > 0.2).float().mean().item()],
               "align": [b(align).mean().item(), b(align_ctl).mean().item(), (b(align) > 0.2).float().mean().item(),
                         (b(align_ctl) > 0.2).float().mean().item(), (b(align) < -0.2).float().mean().item(),
                         (b(align_ctl) < -0.2).float().mean().item()],
               "ov_R_copy": b(score["ov_R_copy"]).median().item(), "ov_S_copy": b(score["ov_S_copy"]).median().item(),
               **{k: b(v).nanmedian().item() for k, v in med.items()}}
        table["bands"][f"L{lo}-{hi}"] = row
        c, a_ = row["ctx"], row["align"]
        lines.append(f"  L{lo}-{hi}: ctx {c[0]:+.2f}/{c[1]:+.2f} ({c[2]:.2f}/{c[3]:.2f})  align {a_[0]:+.3f}/{a_[1]:+.3f} "
                     f"(+ {a_[2]:.2f}/{a_[3]:.2f}, − {a_[4]:.2f}/{a_[5]:.2f})  copy R {row['ov_R_copy']:+.2f} S {row['ov_S_copy']:+.2f}  "
                     f"self S {row['qk_self_S']:+.2f} R {row['qk_self_R']:+.2f}")
    text = "\n".join(lines)
    print(text)
    (SUMMARY / f"reads_{STEM}.log").write_text(text + "\n")
    (SUMMARY / f"reads_{STEM}.json").write_text(json.dumps(table))


EXPERT_BLOCK = 2**28  # max fp32 entries per [eb, v_chunk, I] buffer (~1 GiB; peak B + A <= 2 GiB)
EXPERT_V_CHUNK = 16384  # vocab tile width so eb=32 experts fit in <2 GB scratch at I=512 (32x fewer HBM reads)
_EIG_MAX_PENDING = 3  # bound in-flight eig_pool layers (~<= 1.5 GB Host RAM with full GPU/CPU overlap)


def _expert_ov_z(
    X: torch.Tensor,
    W_eff: torch.Tensor,
    W_down: torch.Tensor,
    dead_all: torch.Tensor,
    read_stats: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    dev,
    *,
    v_chunk: int | None = None,
    step: int | None = None,
) -> dict[str, torch.Tensor]:
    """Vocab-tiled per-token z ``[n_exp, V]`` fp16 for each read in ``read_stats``.
    Tiles ``V`` in chunks of ``v_chunk`` (default ``EXPERT_V_CHUNK = 16384``) so ``eb = 32`` experts fit in
    ``< 2 GB`` scratch, cutting ``X`` / ``ov_R`` / ``ov_S`` HBM reads 32x."""
    n_exp, I, d = W_eff.shape
    V = X.shape[0]
    vc_max = min(V, EXPERT_V_CHUNK if v_chunk is None else v_chunk)
    if step is None:
        mem = dev_util.total_memory(dev)
        eb_cap = min(EXPERT_BLOCK, mem // 64) if mem else EXPERT_BLOCK
        eb_step = min(n_exp, max(1, eb_cap // max(1, vc_max * I)))
    else:
        eb_step = min(n_exp, max(1, step))
    z = {k: torch.empty(n_exp, V, dtype=torch.float16) for k in read_stats}
    for e0 in range(0, n_exp, eb_step):
        e1 = min(e0 + eb_step, n_exp)
        eb = e1 - e0
        dead_e = dead_all[e0:e1]
        if dead_e.all():
            for k in read_stats:
                z[k][e0:e1] = float("nan")
            continue
        We, Wd = W_eff[e0:e1], W_down[e0:e1]
        We_T = We.reshape(eb * I, d).T
        Wd_flat = Wd.transpose(0, 1).reshape(d, eb * I)
        # Precompute per-expert-block mean/cov once across all vocab chunks.
        per_read = {
            k: (R, torch.einsum("d,edi->ei", R_bar, Wd),
                torch.bmm(Wd.transpose(1, 2), torch.einsum("ab,ebi->eai", G_R, Wd)))
            for k, (R, R_bar, G_R) in read_stats.items()
        }
        has_dead_e = bool(dead_e.any())
        for v0 in range(0, V, vc_max):
            v1 = min(v0 + vc_max, V)
            vc = v1 - v0
            B_v = (X[v0:v1] @ We_T).view(vc, eb, I)  # [vc, eb, I] contiguous
            B_t = B_v.transpose(0, 1)  # [eb, vc, I] strided view (zero-copy for bmm)
            for k, (R, abar, cov) in per_read.items():
                B_cov = torch.bmm(B_t, cov)
                B_cov.mul_(B_t)
                var = B_cov.sum(-1)  # [eb, vc]
                del B_cov
                A_v = (R[v0:v1] @ Wd_flat).view(vc, eb, I)
                A_v.mul_(B_v)
                num = A_v.sum(-1).T - torch.bmm(B_t, abar[:, :, None]).squeeze(-1)  # [eb, vc]
                del A_v
                ze = num / var.clamp_min(1e-30).sqrt()
                if has_dead_e:
                    ze = ze.masked_fill(dead_e[:, None], float("nan"))
                z[k][e0:e1, v0:v1] = ze.half().cpu()
                del var, num, ze
            del B_v, B_t
        del We_T, Wd_flat, per_read
    return z


def _eigvals_workers() -> int:
    """Thread count for CPU fp32 expert ``eigvals``: respects ``OMP_NUM_THREADS`` when set, else ``min(16, cores)``."""
    cap = os.cpu_count() or 1
    omp = os.environ.get("OMP_NUM_THREADS")
    if omp:
        try:
            n = int(omp)
            if n > 0:
                return min(n, cap)
        except ValueError:
            pass
    return min(16, cap)


def _expert_copy_score_1(m: torch.Tensor) -> float:
    """Copying score ``Σ Re(λ) / Σ |λ|`` for one ``[I, I]`` CPU fp32 ``Bᵀ A`` matrix."""
    lam = torch.linalg.eigvals(m)
    return float((lam.real.sum() / lam.abs().sum()).item())


def experts_reads(layers: list[int], dev) -> None:
    """``experts/reads.parquet`` (module docstring), the rows of ``layers`` in place of the file's rows for them."""
    if not layers:
        return
    dev_util.enable_tf32(dev)
    keep, unembed, gamma, _, emb = readout(dev, with_null=False)
    V = len(keep)
    Wu = geometry.centre(unembed.float() * gamma, MODEL)  # the readout, W_U diag(γ)
    E0 = emb.float()
    acts = pq.read_table(expert_table("acts"), columns=["layer", "unit", "mean_cg", "mean_cu"])
    geo = geometry.layout(MODEL)
    skel = anatomy.skeleton(MODEL)[1].layers
    n_r_out = _r_out_count(R_FIT)
    chunked = _use_lens_chunks()
    chunk_sz = _lens_chunk_size(len(layers))
    out, shared_out, pending = [], [], deque()

    def _drain_one() -> None:
        cols_p, n_exp_p, futs_p = pending.popleft()
        for k in ("ov_R", "ov_S"):
            sc = torch.full((n_exp_p,), float("nan"), dtype=torch.float32)
            item = futs_p[k]
            if item is not None:
                live_cpu_p, flist = item
                sc[live_cpu_p] = torch.tensor([f.result() for f in flist], dtype=torch.float32)
            cols_p[f"{k}_copy"] = pa.array(sc.numpy())
        out.append(pa.table(cols_p))

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=_eigvals_workers()) as eig_pool:
            for c0 in range(0, len(layers), chunk_sz):
                chunk = layers[c0:c0 + chunk_sz]
                r_out_layers = [l for l in chunk if l < n_r_out]
                J_out_cond = _fetch_cond_lens("R_out", R_FIT, r_out_layers, dev)
                K_mid_cond = _fetch_cond_lens("S_mid", S_FIT, chunk, dev)
                J_mid_raw = _fetch_raw_lens("R_mid", R_FIT, chunk)
                HR_mid_i = _fetch_hess("R_mid", R_FIT, [l for l in chunk if ("mid", l) not in _READ_METRIC_CACHE], hess_side="in")
                K_out_raw = _fetch_raw_lens("S_out", S_FIT, chunk)
                HS_out_o = _fetch_hess("S_out", S_FIT, [l for l in chunk if ("out", l) not in _POLAR_CACHE], hess_side="out")
                for layer in chunk:
                    t0 = time.perf_counter()
                    rows = (acts.column("layer").to_numpy() == layer).nonzero()[0]
                    sub = acts.take(rows)
                    n_exp = len(rows)
                    cg, cu = column(sub, "mean_cg").to(dev), column(sub, "mean_cu").to(dev)  # [E, I]
                    I = cg.shape[1]
                    p = anatomy.layer_parts(MODEL, layer)
                    router = projections._weights(MODEL, geo[layer], {"r": ("mlp.gate", "weight")}, dev)["r"]  # [E, d]
                    g = projections.norm_scale(MODEL, geo[layer], p.n2, dev)
                    router = router if g is None else router * g
                    router = router - router.mean(0)  # the margin over the experts' mean, which alone sets the routing
                    cols = expert_keys([layer], n_exp)
                    J_mid = J_mid_raw[layer].to(dev)
                    G = _read_metric("mid", layer, J_mid, None, HR_mid_i.get(layer))
                    vn = metric.to_vector(router, G)
                    r = layer_reads(vn.T, unembed, gamma, J_mid, signs=(1,), k=TOP, kz=TOP,
                                    softcap=CAP, centre=CENTRE)
                    put(cols, "router_R", keep[r["ids"][1]], r["probs"][1])
                    put(cols, "router_R_z", keep[r["zids"][1]], r["z"][1])
                    Km = K_mid_cond[layer].to(dev)
                    cs_r = router @ Km
                    csn = cs_r / cs_r.norm(dim=1, keepdim=True).clamp_min(1e-30)
                    s = s_tops(csn, emb, (1,), TOP)
                    for kind, name in (("raw", "router_S"), ("z", "router_S_z")):
                        put(cols, name, keep[s[kind, 1][0]], s[kind, 1][1])
                    if anatomy.module(skel[layer], "mlp.shared_expert_gate") is not None:
                        sg = projections._weights(MODEL, geo[layer], {"s": ("mlp.shared_expert_gate", "weight")}, dev)["s"]  # [1, d]
                        sg = sg if g is None else sg * g
                        scols = {
                            "site": pa.array(["shared_expert"], pa.string()),
                            "layer": pa.array([layer], pa.int16()),
                            "unit": pa.array([0], pa.int32()),
                            "pole": pa.array([0], pa.int8()),
                            "shared_start": pa.array([n_exp * I], pa.int32()),
                        }
                        vsn = metric.to_vector(sg, G)
                        if CAP:
                            tr = rms_norm_columns(transport(vn.T, J_mid), gamma.to(dev, torch.float32), centre=CENTRE)
                            live_r = torch.isfinite(tr).all(0) & (tr.norm(dim=0) > 0)
                            if live_r.any():
                                tr_l = tr[:, live_r] if not live_r.all() else tr
                                f64 = dev_util.f64_device(unembed.device)
                                tot_r = torch.zeros(unembed.shape[0], device=f64, dtype=torch.float64)
                                sq_r = torch.zeros_like(tot_r)
                                for s_i in range(0, tr_l.shape[1], CHUNK):
                                    lg_r = (tr_l[:, s_i:s_i + CHUNK].T.to(unembed.dtype) @ unembed.T).float()
                                    lg_r = (torch.tanh(lg_r / CAP) * CAP).to(f64).double()
                                    tot_r += lg_r.sum(0)
                                    sq_r += lg_r.pow(2).sum(0)
                                mean64 = tot_r / tr_l.shape[1]
                                mean_r = mean64.float().to(unembed.device)
                                std_r = (sq_r / tr_l.shape[1] - mean64.pow(2)).clamp_min(1e-8).sqrt().float().to(unembed.device)
                            else:
                                mean_r = torch.zeros(unembed.shape[0], device=unembed.device)
                                std_r = torch.ones_like(mean_r)
                            del tr
                        else:
                            mean_r, std_r = layer_logit_stats(vn.T, unembed, gamma, J_mid, centre=CENTRE)
                        ts = rms_norm_columns(transport(vsn.T, J_mid), gamma.to(dev, torch.float32), centre=CENTRE)
                        lgs = (ts.T.to(unembed.dtype) @ unembed.T).float()
                        if CAP:
                            lgs = torch.tanh(lgs / CAP) * CAP
                        zs_r = (lgs - mean_r) / std_r
                        for sign, tag in ((1, ""), (-1, "_neg")):
                            slg = lgs if sign == 1 else -lgs
                            top, idx = slg.topk(TOP, dim=1)
                            put(scols, f"shared_R{tag}", keep[idx.cpu()], (top - slg.logsumexp(1, keepdim=True)).exp().cpu())
                            zt = (zs_r if sign == 1 else -zs_r).topk(TOP, dim=1)
                            put(scols, f"shared_R{tag}_z", keep[zt.indices.cpu()], zt.values.cpu())
                        mean_s, std_s = _linear_stats(csn.T, emb, floor=1e-12)
                        cs_sh = sg @ Km
                        cs_sh = cs_sh / cs_sh.norm(dim=1, keepdim=True).clamp_min(1e-30)
                        sc_sh = (cs_sh.to(emb.dtype) @ emb.T).float()
                        zs_s = (sc_sh - mean_s) / std_s
                        for sign, tag in ((1, ""), (-1, "_neg")):
                            top = (sc_sh if sign == 1 else -sc_sh).topk(TOP, dim=1)
                            put(scols, f"shared_S{tag}", keep[top.indices.cpu()], top.values.cpu())
                            zt = (zs_s if sign == 1 else -zs_s).topk(TOP, dim=1)
                            put(scols, f"shared_S{tag}_z", keep[zt.indices.cpu()], zt.values.cpu())
                        shared_out.append(pa.table(scols))
                    del J_mid, G
                    # the mean map: M_e = R (W_down_e (diag(cg_e) W_gate_e + diag(cu_e) W_up_e)) X^T = (R W_down_e)(X W_eff_e^T)^T,
                    # rank at most I (not 2I). Precompute R's mean, covariance and X^T R once per read per layer.
                    w = directions(MODEL, layer, dev)
                    X = E0 @ Km.T
                    X = X / X.norm(dim=1, keepdim=True)
                    d = X.shape[1]
                    Jl = J_out_cond[layer].to(dev) if layer in J_out_cond else torch.eye(d, device=dev)
                    Ko = K_out_raw[layer].to(dev)
                    reads = {"ov_R": Wu @ Jl, "ov_S": E0 @ (Ko.T @ _polar("out", layer, Ko, HS_out_o.get(layer)))}  # [V, d]: each token's row on a write
                    del Jl, Ko
                    W_eff = (cg[:, :, None] * w["gate"][:n_exp * I].view(n_exp, I, d)
                             + cu[:, :, None] * w["up"][:n_exp * I].view(n_exp, I, d))  # [E, I, d]
                    W_down = w["write"][:, :n_exp * I].view(d, n_exp, I).permute(1, 0, 2).contiguous()  # [E, d, I]
                    del w
                    dead_all = (cg.abs().sum(1) + cu.abs().sum(1)) == 0
                    live_idx = (~dead_all).nonzero(as_tuple=True)[0]
                    has_dead = bool(dead_all.any())
                    We_live = W_eff[live_idx] if has_dead else W_eff
                    Wd_live = W_down[live_idx] if has_dead else W_down
                    live_cpu = live_idx.cpu()
                    read_stats = {}
                    score_futs = {}
                    for k, R in reads.items():
                        R_bar = R.mean(0)
                        Rc = R - R_bar
                        G_R = (Rc.T @ Rc) / V
                        del Rc
                        if live_idx.numel() > 0:
                            C_XR = X.T @ R
                            # Async CPU fp32 eigvals submitted to the persistent pool so CPU solves overlap GPU GEMMs across layers.
                            BA = torch.bmm(We_live, torch.einsum("ab,ebi->eai", C_XR, Wd_live)).float().cpu()  # [E_live, I, I]
                            score_futs[k] = (live_cpu, [eig_pool.submit(_expert_copy_score_1, m) for m in BA.unbind(0)])
                            del BA, C_XR
                        else:
                            score_futs[k] = None
                        read_stats[k] = (R, R_bar, G_R)
                    del We_live, Wd_live
                    z = _expert_ov_z(X, W_eff, W_down, dead_all, read_stats, dev)
                    del W_eff, W_down, read_stats, reads
                    for k in ("ov_R", "ov_S"):
                        lists(cols, k, z[k][None], keep, dev=dev)
                    pending.append((cols, n_exp, score_futs))
                    while len(pending) >= _EIG_MAX_PENDING:
                        _drain_one()
                    print(f"{time.strftime('%H:%M:%S')} experts L{layer}: {n_exp} in {time.perf_counter() - t0:.0f}s", flush=True)
                del J_out_cond, K_mid_cond, J_mid_raw, HR_mid_i, K_out_raw, HS_out_o
                if chunked:
                    gc.collect()
            while pending:
                _drain_one()
    finally:
        torch.set_num_threads(prev_threads)
    if not out:
        del Wu, E0
        return
    del Wu, E0
    table = pa.concat_tables(out)
    path = expert_table("reads")
    if path.exists():
        import pyarrow.compute as pc
        old = pq.read_table(path)
        table = pa.concat_tables([old.filter(pc.invert(pc.is_in(old.column("layer"), pa.array(layers, pa.int16())))),
                                  table]).sort_by([("layer", "ascending"), ("unit", "ascending")])
    write_table(table, path)
    if shared_out:
        stable = pa.concat_tables(shared_out)
        spath = expert_table("shared")
        if spath.exists():
            import pyarrow.compute as pc
            old = pq.read_table(spath)
            stable = pa.concat_tables([old.filter(pc.invert(pc.is_in(old.column("layer"), pa.array(layers, pa.int16())))),
                                       stable]).sort_by([("layer", "ascending")])
        write_table(stable, spath)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="mlp,ov,qk,k,q,heads,experts",
                    help="mlp: the MLP neurons; ov: a gated mixer's OV neurons; qk: a Gated DeltaNet's QK neurons; "
                         "k, q: a softmax attention's K and Q neurons (both, from either); experts: a sparse model's")
    ap.add_argument("--layers", default=None, help="MLP neuron and expert layers, a-b (default all)")
    ap.add_argument("--device", default=dev_util.default("mps"))
    args = ap.parse_args()
    dev_util.enable_tf32(args.device)
    parts = set(args.parts.split(","))
    n = registry.text_config(MODEL).num_hidden_layers
    lo, hi = (0, n - 1) if args.layers is None else map(int, args.layers.split("-"))
    mlp_layers = list(range(lo, hi + 1)) if "mlp" in parts else []
    exp_layers = ([l for l in range(lo, hi + 1) if anatomy.layer_parts(MODEL, l).sparse]
                  if ("experts" in parts and expert_table("acts").exists()) else [])
    if mlp_layers or exp_layers:
        n_r_out = _r_out_count(R_FIT)
        for ls in (mlp_layers, exp_layers):
            for l in ls:
                _REUSE_COUNT["cond", "S_mid", S_FIT, l] = _REUSE_COUNT.get(("cond", "S_mid", S_FIT, l), 0) + 1
                if l < n_r_out:
                    _REUSE_COUNT["cond", "R_out", R_FIT, l] = _REUSE_COUNT.get(("cond", "R_out", R_FIT, l), 0) + 1
        if mlp_layers and exp_layers:
            for l in set(mlp_layers) & set(exp_layers):
                _REUSE_COUNT["read_metric", "mid", l] = 2
                _REUSE_COUNT["polar", "out", l] = 2
        if mlp_layers:
            mlp_reads(mlp_layers, args.device)
        if exp_layers:
            experts_reads(exp_layers, args.device)
        _clear_lens_caches()
        dev_util.empty_cache(args.device)

    ov_layers = [l for l in ov_neurons.layers(MODEL) if lo <= l <= hi] if "ov" in parts else []
    qk_layers = [l for l in qk_neurons.layers(MODEL) if lo <= l <= hi] if "qk" in parts else []
    kq_layers = [l for l in kq_neurons.layers(MODEL) if lo <= l <= hi] if (parts & {"k", "q"} and kq_neurons.built(MODEL)) else []
    do_heads = "heads" in parts
    if ov_layers or qk_layers or kq_layers or do_heads:
        global _CACHE_SHARED_GATE
        is_bar = registry.is_bar(MODEL)
        head_layers = list(range(n)) if do_heads else []
        for ls in (ov_layers, qk_layers, kq_layers, head_layers):
            for l in ls:
                if l or is_bar:
                    _REUSE_COUNT["read_metric", "in", l] = _REUSE_COUNT.get(("read_metric", "in", l), 0) + 1
                if l > 0:
                    _REUSE_COUNT["cond", "S_out", S_FIT, l - 1] = _REUSE_COUNT.get(("cond", "S_out", S_FIT, l - 1), 0) + 1
        for ls in (ov_layers, head_layers):
            for l in ls:
                _REUSE_COUNT["polar", "head_write", l] = _REUSE_COUNT.get(("polar", "head_write", l), 0) + 1
                _REUSE_COUNT["hw_cond", "R", R_FIT, l] = _REUSE_COUNT.get(("hw_cond", "R", R_FIT, l), 0) + 1
        _CACHE_SHARED_GATE = bool(ov_layers and do_heads)
        if ov_layers:
            ov_reads(ov_layers, args.device)
        if qk_layers:
            qk_reads(qk_layers, args.device)
        if kq_layers:
            kq_reads(kq_layers, args.device)
        if do_heads:
            if _use_lens_chunks():
                need_in_all = [l for l in range(n) if l or is_bar]
                gated_all = [l for l, g in enumerate(geometry.layout(MODEL)) if g.gated]
                if (all(("in", l) in _READ_METRIC_CACHE for l in need_in_all)
                        and all(l in _SHARED_GATE_CACHE for l in gated_all)):
                    metric.clear_cache()
                    gc.collect()
            heads(args.device)
        _clear_lens_caches()
        _READOUT_CACHE.clear()
        dev_util.empty_cache(args.device)


if __name__ == "__main__":
    main()
