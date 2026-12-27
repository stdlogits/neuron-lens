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

**OV neurons** (``ov_neurons/reads/L<layer>.parquet``: a gated mixer's channels, Qwen3.5's,
``neuron_lens.ov_neurons``), read as the MLP neurons are at the attention's points, its input (layer ``L − 1``'s output)
and the MLP input it writes:

- ``write_R``, ``write_S``: the column ``±W_O[:, n]`` through the R-lens from the MLP input and against the S-lens's
  footprints there (through its polar factor), as ``write_R`` and ``write_S`` read an MLP neuron's;
- ``value_R``, ``value_S``: the value row on the pole's sign, what the channel carries from the positions its head
  attends to, a covector at the attention's input: as a vector in the metric (``metric.read_metric``) through the R-lens
  from there (from L1; empty at L0), and through the S-lens there (L0: the embeddings);
- ``gate_R``, ``gate_S``: the gate row's own part (its head's shared direction projected out), the same way, on both
  poles: when the channel opens;
- weights: ``w_norm``, ``null_share``, ``vocab_skew``, ``vocab_kurt`` as an MLP neuron's; ``gate_shared``, the gate row's
  cosine with its head's shared direction; ``cos_write_value`` (positive where the channel writes toward what it
  carries, a copy) and ``cos_write_gate``, cosines in the metric at the attention's input.

**QK neurons** (``qk_neurons/reads/L<layer>.parquet``: a Gated DeltaNet's query and key channels,
``neuron_lens.qk_neurons``), each side's row of the mixer's input, as an OV neuron's value row is read:

- ``k_read_R``, ``k_read_S``: the key row on the pole's sign (``qk_neurons.read_rows``: the projection row times the
  convolution's taps summed, as the heads' QK reads take it; the largest tap's sign differs from the sum's in 0-6% of
  Olmicro-275M's and Qwen3.5-2B's channels), what writes the slot: through the R-lens from layer ``L − 1``'s output (from
  L1) and the S-lens there (L0: the embeddings);
- ``q_read_R``, ``q_read_S``: the query row the same way, what reads it (late in the model the R side says what the
  position is about to say, as a head's ``qk_self_R`` does);
- ``k_lag``, ``q_lag``: each side's largest tap's lag (0 the position itself: a key commonly looks one token back), and
  ``k_tap``, ``q_tap``, that tap's share of the taps' summed size; ``cos_key_query``, the two rows' cosine in the metric
  (positive where a slot is read where it is written).

**K neurons** and **Q neurons** (``k_neurons/reads/L<layer>.parquet``, ``q_neurons/reads/L<layer>.parquet``: a
softmax attention's key and query channels in their fitted basis, ``neuron_lens.kq_neurons``), each one's row of the
attention's input (``kq_neurons.read_rows``: its filter or pattern through the norm's gain and the projection), read as a
QK neuron's side is:

- ``read_R``, ``read_S``: the row on the pole's sign through the R-lens from layer ``L − 1``'s output (from L1) and the
  S-lens there (L0: the embeddings): what puts a key there, or what a query there seeks (late in the model the R side
  says what the position is about to say, as a head's ``qk_self_R`` does);
- the fit's ``live``, ``stability``, ``kurtosis`` and ``skew`` (``skew`` signed by the pole), its strongest partners
  through ``M = scale · Bᵀ A`` (``pairs_q_*`` for K neurons, ``pairs_k_*`` for Q neurons: ``_layer``, ``_neuron``,
  ``_pole`` as ``int8`` padded with 0, ``_val``), and a K neuron's ``beta``, its pull from the average query of the
  heads reading it (signed by the pole).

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
  and the scalar ``qk_self_S`` the median of that z over tokens, which finds duplicate-token heads (§10);
  ``qk_self_R``: the same with the query the R-lens direction at ``L − 1``'s output that promotes the token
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
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neuron_lens import device as dev_util
from neuron_lens.estimator import metric
from neuron_lens.models import anatomy, arch
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons
from neuron_lens.data.catalog import (
    MODEL,
    TOP,
    acts_path,
    column,
    expert_keys,
    expert_table,
    fixed,
    head_keys,
    head_table,
    kept,
    lobe_signs,
    neuron_keys,
    neuron_table,
    neuron_type,
    ov_signs,
    put,
    write,
    write_heads,
)
from neuron_lens.units.heads import copy_score, norm_derivative, own_token_z, rope_mean
from neuron_lens.units.heads import weights as head_weights
from neuron_lens.units.mlp import (
    directions,
    orthogonal_write,
    poles,
    softcap,
    write_cosines,
)
from neuron_lens.paths import DATA, SUMMARY
from neuron_lens.units.readout import _linear_stats, layer_logit_stats, layer_reads, load as load_readout, rms_norm_columns, s_tops, transport, vocab_moments
from neuron_lens.data.stats import auroc, spearman
from neuron_lens.models.weights import tensors

R_FIT, S_FIT = arch.fits(MODEL)
STEM = MODEL.split("/")[-1].lower()
ACTS = acts_path()
TOKEN_Z = DATA / "heads" / f"{STEM}-token-z.pt"
NULL_SHARE = 0.01  # the bottom 1% of W_U diag(γ)'s singular directions
MIN_OCC = 10  # key occurrences for a token's in-context attention
CHUNK = 2048
BANDS = tuple(arch.bands(MODEL))  # the reading plan's bands (arch.depth_bands)
CAP = softcap(MODEL)
SIGNS, CENTRE = arch.signs(MODEL), arch.centred(MODEL)  # the poles; a LayerNorm's centring (the final norm's too)


def by_sign(x: dict, signs: tuple[int, ...] = SIGNS) -> torch.Tensor:
    """A per-sign read (``{sign: tensor}``) as the table's rows, poles in order."""
    return torch.cat([x[s] for s in signs])


_READOUT_CACHE: dict[str, tuple] = {}
_LENS_CACHE: dict[tuple[str, str], torch.Tensor] = {}


def _lens(kind: str, fit: str) -> torch.Tensor:
    key = (kind, fit)
    if key not in _LENS_CACHE:
        _LENS_CACHE[key] = arch.lens(MODEL, kind, fit)
    return _LENS_CACHE[key]


def _head_write_lens(side: str, fit: str) -> torch.Tensor:
    key = (f"hw_{side}", fit)
    if key not in _LENS_CACHE:
        _LENS_CACHE[key] = arch.head_write_lens(MODEL, side, fit)
    return _LENS_CACHE[key]


def _attn_in_lens(side: str, fit: str) -> torch.Tensor:
    key = (f"ai_{side}", fit)
    if key not in _LENS_CACHE:
        _LENS_CACHE[key] = arch.attn_in_lens(MODEL, side, fit)
    return _LENS_CACHE[key]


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


def mlp_reads(layers: list[int], dev) -> None:
    """The MLP neurons' reads (``mlp_neurons/reads/L<layer>.parquet``)."""
    dev_util.enable_tf32(dev)
    keep, unembed, gamma, null, emb = readout(dev)
    J_out, J_mid = _lens("R_out", R_FIT), _lens("R_mid", R_FIT)  # [L−1, d, d] (no Jacobian at the last layer), [L, d, d]
    K_mid, K_out = _lens("S_mid", S_FIT), _lens("S_out", S_FIT)  # [L, d_out, d_in]
    for layer in layers:
        t0 = time.perf_counter()
        lobe = lobe_signs(layer)
        p = poles(MODEL, layer, lobe, dev, J=J_mid[layer])  # the write as the residual sees it; read covectors and vectors
        wd, a, b, s2 = p["write"], p["a"], p["b"], p["s2"]
        f = wd.shape[1]
        cols = neuron_keys(layer, f)
        P = len(SIGNS)
        w_norm = wd.norm(dim=0).cpu()
        cos_gate_up = torch.full((f,), float("nan")) if b is None else (a * metric.vector(b, s2)).sum(1).cpu()
        cos_gate, cos_up = (x.cpu() for x in write_cosines(wd, a, b, lobe.to(dev), s2))
        dead = torch.cat([w_norm == 0] * P)[:, None]  # a zero write, or a dead neuron's (weights under 1e-30: the norm underflows)
        cols["w_norm"] = pa.array(torch.cat([w_norm] * P).numpy())
        cols["cos_gate_up"] = pa.array(torch.cat([cos_gate_up] * P).numpy())
        cols["cos_write_gate"], cols["cos_write_up"] = pa.array(cos_gate.numpy()), pa.array(cos_up.numpy())
        cols["null_share"] = pa.array(torch.cat([((null.T @ wd).pow(2).sum(0) / wd.pow(2).sum(0).clamp_min(1e-30)).cpu()] * P).numpy())
        r = layer_reads(wd, unembed, gamma, J_out[layer] if layer < len(J_out) else None, signs=SIGNS, k=TOP, kz=TOP,
                        softcap=CAP, centre=CENTRE, moments=(layer >= len(J_out)))
        if layer < len(J_out):
            skew, kurt = vocab_moments(wd, unembed, gamma, softcap=CAP, centre=CENTRE)
        else:
            skew, kurt = r["skew"], r["kurt"]
        cols["vocab_skew"] = pa.array(torch.cat([s * skew for s in SIGNS]).numpy())
        cols["vocab_kurt"] = pa.array(torch.cat([kurt] * P).numpy())
        put_live(cols, "write_R", keep[by_sign(r["ids"])], by_sign(r["probs"]), dead)
        put_live(cols, "write_R_z", keep[by_sign(r["zids"])], by_sign(r["z"]), dead)
        K = K_out[layer].to(dev)
        PK = metric.polar(K) @ K  # [d, d_in]: the footprints' rotation, U (§29)
        sw = wd.T @ PK  # [f, d_in]: each write as a covector on the embeddings
        s = s_tops(sw / sw.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, SIGNS, TOP)
        for kind, name in (("raw", "write_S"), ("z", "write_S_z")):
            put_live(cols, name, keep[torch.cat([s[kind, x][0] for x in SIGNS])], torch.cat([s[kind, x][1] for x in SIGNS]), dead)
        orth = orthogonal_write(wd, a, b, s2)
        dead_orth = dead | torch.cat([(orth.norm(dim=0) == 0).cpu()] * P)[:, None]
        r = layer_reads(orth, unembed, gamma, J_out[layer] if layer < len(J_out) else None, signs=SIGNS, k=TOP, kz=TOP,
                        softcap=CAP, centre=CENTRE)
        put_live(cols, "write_orth_R", keep[by_sign(r["ids"])], by_sign(r["probs"]), dead_orth)
        put_live(cols, "write_orth_R_z", keep[by_sign(r["zids"])], by_sign(r["z"]), dead_orth)
        so = orth.T @ PK
        s = s_tops(so / so.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, SIGNS, TOP)
        for kind, name in (("raw", "write_orth_S"), ("z", "write_orth_S_z")):
            put_live(cols, name, keep[torch.cat([s[kind, x][0] for x in SIGNS])], torch.cat([s[kind, x][1] for x in SIGNS]), dead_orth)
        del orth, so, K, PK
        c, v = p["cov"], p["vec"]  # [P·f, d]: the read covectors and their vectors, + poles then −
        del p
        dead = ((~torch.isfinite(c).all(1)) | (c.norm(dim=1) == 0)).cpu()[:, None]  # a zero read
        reads = [layer_reads(v[i * f:(i + 1) * f].T, unembed, gamma, J_mid[layer], signs=(1,), k=TOP, kz=TOP, softcap=CAP,
                             centre=CENTRE) for i in range(P)]
        put_live(cols, "read_R", keep[torch.cat([r["ids"][1] for r in reads])], torch.cat([r["probs"][1] for r in reads]), dead)
        put_live(cols, "read_R_z", keep[torch.cat([r["zids"][1] for r in reads])], torch.cat([r["z"][1] for r in reads]), dead)
        cs = c @ K_mid[layer].to(dev)
        s = s_tops(cs / cs.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, (1,), TOP)  # unit rows, as the R side's norm
        for kind, name in (("raw", "read_S"), ("z", "read_S_z")):
            put_live(cols, name, keep[s[kind, 1][0]], s[kind, 1][1], dead)
        write(cols, neuron_table("reads", layer))
        print(f"{time.strftime('%H:%M:%S')} MLP neurons L{layer}: {len(SIGNS) * f} poles in {time.perf_counter() - t0:.0f}s", flush=True)


def ov_reads(layers: list[int], dev) -> None:
    """The OV neurons' reads (``ov_neurons/reads/L<layer>.parquet``), as the MLP neurons' are, at the attention's
    points: reads at its input (layer ``L − 1``'s output), the write at the MLP's input (``arch.head_write_lens``)."""
    dev_util.enable_tf32(dev)
    keep, unembed, gamma, null, emb = readout(dev)
    J_in_all, K_out = _attn_in_lens("R", R_FIT), _lens("S_out", S_FIT)
    J_w, K_w = _head_write_lens("R", R_FIT), _head_write_lens("S", S_FIT)
    signs = (1, -1)
    all_ov = ov_neurons.layers(MODEL)
    any_gated = any(arch.layout(MODEL)[l].gated for l in all_ov)
    any_fitted = any(ov_neurons.fitted(MODEL, l) for l in all_ov)
    for layer in layers:
        t0 = time.perf_counter()
        u = ov_neurons.units(MODEL, layer, dev)
        wd, s2 = u["write"], u["s2"]
        f = wd.shape[1]
        val_sign, gate_sign = ov_signs(layer)
        pole_sign = torch.cat([torch.ones(f), -torch.ones(f)])
        cols = neuron_keys(layer, f, site="ov")
        write_columns(cols, wd, signs, null, unembed, gamma)
        w = wd.T / metric.vec_norm(wd.T, s2).clamp_min(1e-30)
        cv = (w * u["value"]).sum(1).cpu()
        cols["cos_write_value"] = pa.array((pole_sign * val_sign * torch.cat([cv, cv])).numpy())
        cols["v_lag"] = pa.array(torch.cat([u["v_lag"], u["v_lag"]]).to(torch.int8).cpu().numpy())
        cols["v_tap"] = pa.array(torch.cat([u["v_tap"], u["v_tap"]]).cpu().numpy())
        if u["gate"] is not None:
            cg = (w * u["gate"]).sum(1).cpu()
            cols["gate_shared"] = pa.array(torch.cat([u["gate_shared"].cpu()] * 2).numpy())
            cols["cos_write_gate"] = pa.array((pole_sign * gate_sign * torch.cat([cg, cg])).numpy())
        elif any_gated:
            nan = pa.array(torch.full((2 * f,), float("nan")).numpy())
            cols["gate_shared"], cols["cos_write_gate"] = nan, nan
        if ov_neurons.fitted(MODEL, layer):
            bov = ov_neurons.basis(MODEL, layer)
            for k in ("live", "stability", "kurtosis"):
                cols[k] = pa.array(torch.cat([bov[k], bov[k]]).numpy())
            sk = bov["skew"]
            cols["skew"] = pa.array(torch.cat([sk, -sk]).numpy())
        elif any_fitted:
            cols["live"] = pa.array(torch.ones(2 * f, dtype=torch.bool).numpy())
            nan = pa.array(torch.full((2 * f,), float("nan")).numpy())
            for k in ("stability", "kurtosis", "skew"):
                cols[k] = nan
        dead_w = torch.cat([((~torch.isfinite(wd).all(0)) | (wd.norm(dim=0) == 0)).cpu()] * 2)[:, None]
        r = layer_reads(wd, unembed, gamma, J_w[layer] if layer < len(J_w) else None, signs=signs, k=TOP, kz=TOP,
                        softcap=CAP, centre=CENTRE)
        put_live(cols, "write_R", keep[by_sign(r["ids"], signs)], by_sign(r["probs"], signs), dead_w)
        put_live(cols, "write_R_z", keep[by_sign(r["zids"], signs)], by_sign(r["z"], signs), dead_w)
        K = K_w[layer].to(dev)
        sw = wd.T @ (metric.polar(K) @ K)
        st = s_tops(sw / sw.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, signs, TOP)
        for kind, name in (("raw", "write_S"), ("z", "write_S_z")):
            put_live(cols, name, keep[torch.cat([st[kind, x][0] for x in signs])], torch.cat([st[kind, x][1] for x in signs]), dead_w)
        # the read rows: per-pole signed value and gate (ov_signs accounts for DeltaNet A-sign, SiLU(v), and silu(z) neg_lobe)
        J_in = J_in_all[layer].to(dev) if layer else None
        K_in = K_out[layer - 1].to(dev) if layer else None  # the S-lens to the attention's input (L0: the embeddings)
        G = metric.read_metric(MODEL, J_in, s2) if layer else None
        read_sides = (("value", u["value"], val_sign),) + ((("gate", u["gate"], gate_sign),) if u["gate"] is not None else ())
        for name, c, sgn in read_sides:
            dead = torch.cat([((~torch.isfinite(c).all(1)) | (c.norm(dim=1) == 0)).cpu()] * 2)[:, None]
            out = lambda x, ids, val: put_live(cols, x, ids, val, dead)  # noqa: E731
            if bool((sgn > 0).all()):
                if layer:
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
                if layer:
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
                if layer:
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
        if u["gate"] is None and any_gated:
            empty(cols, "gate_R", 2 * f)
            empty(cols, "gate_S", 2 * f)
        write(cols, neuron_table("reads", layer, site="ov"))
        print(f"{time.strftime('%H:%M:%S')} OV neurons L{layer}: {2 * f} poles in {time.perf_counter() - t0:.0f}s",
              flush=True)


def qk_reads(layers: list[int], dev) -> None:
    """The QK neurons' reads (``qk_neurons/reads/L<layer>.parquet``): each side's row on the pole's sign, at the
    mixer's input (layer ``L − 1``'s output), as an OV neuron's value row."""
    dev_util.enable_tf32(dev)
    keep, unembed, gamma, _, emb = readout(dev, with_null=False)
    J_in_all, K_out = _attn_in_lens("R", R_FIT), _lens("S_out", S_FIT)
    signs = (1, -1)
    for layer in layers:
        t0 = time.perf_counter()
        r = qk_neurons.read_rows(MODEL, layer, dev)
        f, s2 = r["k"].shape[0], metric.s2(MODEL, "in", layer, dev)
        cols = neuron_keys(layer, f, site="qk")
        J_in = J_in_all[layer].to(dev) if layer else None
        K_in = K_out[layer - 1].to(dev) if layer else None  # the S-lens to the mixer's input (L0: the embeddings)
        G = metric.read_metric(MODEL, J_in, s2) if layer else None
        for side in "kq":
            c = r[side]
            dead = torch.cat([(c.norm(dim=1) == 0).cpu()] * 2)[:, None]  # a zero row (taps summing to zero)
            name = f"{side}_read"
            if layer:
                rr = layer_reads(metric.to_vector(c, G).T, unembed, gamma, J_in, signs=signs, k=TOP,
                                 kz=TOP, softcap=CAP, centre=CENTRE)
                put_live(cols, f"{name}_R", keep[by_sign(rr["ids"], signs)], by_sign(rr["probs"], signs), dead)
                put_live(cols, f"{name}_R_z", keep[by_sign(rr["zids"], signs)], by_sign(rr["z"], signs), dead)
            else:
                empty(cols, f"{name}_R", 2 * f)
            cs = c @ K_in if K_in is not None else c
            st = s_tops(cs / cs.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, signs, TOP)
            for kind, x in (("raw", f"{name}_S"), ("z", f"{name}_S_z")):
                put_live(cols, x, keep[torch.cat([st[kind, y][0] for y in signs])], torch.cat([st[kind, y][1] for y in signs]), dead)
            cols[f"{side}_lag"] = pa.array(torch.cat([r[f"{side}_lag"]] * 2).to(torch.int8).cpu().numpy())
            cols[f"{side}_tap"] = pa.array(torch.cat([r[f"{side}_tap"]] * 2).cpu().numpy())
        unit = {s: r[s] / metric.cov_norm(r[s], s2).clamp_min(1e-30) for s in "kq"}
        cos = (unit["k"] * metric.vector(unit["q"], s2)).sum(1).cpu()
        cols["cos_key_query"] = pa.array(torch.cat([cos, cos]).numpy())  # a pole negates both rows: one cosine
        write(cols, neuron_table("reads", layer, site="qk"))
        print(f"{time.strftime('%H:%M:%S')} QK neurons L{layer}: {2 * f} poles in {time.perf_counter() - t0:.0f}s", flush=True)


def kq_pair_lists(cols: dict, M: torch.Tensor, live_self: torch.Tensor, live_other: torch.Tensor,
                  ids: torch.Tensor, side: str) -> None:
    """A K or Q neuron pole's partners through ``M`` (``kq_neurons.pairs``): ``pairs_<other>_layer``, ``_neuron``,
    ``_pole``, ``_val``, ``[TOP]``, the other side's poles that raise the logit with this one, strongest first, ``|M|``
    each. ``M`` ``[n, n_other]`` (rows this side's neurons, zero across heads that don't meet), ``ids`` ``[n_other]``
    the other side's neuron indices; a pole's partner has the sign of ``pole · M`` (``int8``, 0 where none)."""
    m = M.masked_fill(~live_other[None] | ~live_self[:, None], 0.0)
    v, j = m.abs().topk(min(TOP, m.shape[1]), dim=1)
    sgn = torch.sign(m.gather(1, j))
    layer_id = cols["layer"][0].as_py()
    out = {"layer": [], "neuron": [], "pole": [], "val": []}
    for pole in (1, -1):
        ok = v > 0
        out["layer"].append(torch.where(ok, layer_id, -1))
        out["neuron"].append(torch.where(ok, ids[j], -1))
        out["pole"].append(torch.where(ok, (pole * sgn).to(torch.int8), torch.zeros((), dtype=torch.int8)))
        out["val"].append(torch.where(ok, v, float("nan")))
    pad = TOP - v.shape[1]
    nt = torch.int16 if neuron_type(M.shape[1]) == pa.int16() else torch.int32
    dtypes = {"layer": torch.int16, "neuron": nt, "pole": torch.int8, "val": torch.float32}
    pads = {"layer": -1, "neuron": -1, "pole": 0, "val": float("nan")}
    for k, x in out.items():
        x = torch.cat(x).to(dtypes[k])
        if pad:
            x = torch.nn.functional.pad(x, (0, pad), value=pads[k])
        cols[f"pairs_{side}_{k}"] = fixed(x.cpu())


def kq_reads(layers: list[int], dev) -> None:
    """The K and Q neurons' reads (``k_neurons/reads``, ``q_neurons/reads``, ``L<layer>.parquet``): each one's row on the
    pole's sign at the attention's input (layer ``L − 1``'s output), as a QK neuron's side, with its basis's stats and
    its partners through ``M`` (``kq_pair_lists``); a K neuron's ``beta``, its pull from the average query of the query
    heads reading it (their mean ``β``, signed by the pole)."""
    dev_util.enable_tf32(dev)
    keep, unembed, gamma, _, emb = readout(dev, with_null=False)
    J_in_all, K_out = _attn_in_lens("R", R_FIT), _lens("S_out", S_FIT)
    st_off = extra_inv = None
    if ACTS.exists():
        saved = torch.load(ACTS, weights_only=False, map_location="cpu", mmap=True)
        st_off = saved["state"]["total"].get("offset")
        extra_inv = saved["state"]["extra"].get("inv_freq")
    signs = (1, -1)
    for layer in layers:
        r = kq_neurons.read_rows(MODEL, layer, dev)
        s2 = metric.s2(MODEL, "in", layer, dev)
        geo = arch.layout(MODEL)[layer]
        hd, rep = geo.kd, geo.q_heads // geo.kv_heads
        inv = arch.layer_inv_freq(extra_inv, MODEL, layer) if extra_inv is not None else None
        Rbar = None
        if inv is not None and st_off is not None:
            off = st_off[layer, :geo.q_heads].float()
            Rbar = rope_mean(off, inv, hd, attn_scale=arch.layer_rope_attn_scale(MODEL, layer))
        elif kq_neurons.rotary_mask(MODEL, layer).any():
            print(f"WARNING: kq_reads L{layer} has RoPE but {ACTS} lacks offset/inv_freq; falling back to Rbar=I", flush=True)
        M, beta = kq_neurons.pairs(MODEL, layer, Rbar=Rbar)  # [H, i, j], [H, j]
        b_lay = kq_neurons.basis(MODEL, layer)
        live = {x: b_lay[x]["live"] for x in "kq"}
        # M as one block matrix, Q neurons by K neurons, zero where a query head doesn't read a key-value head
        qh = geo.kv_heads if geo.deltanet else geo.q_heads
        rep = qh // geo.kv_heads
        big = torch.zeros(qh * hd, geo.kv_heads * hd)
        for h in range(qh):
            g = h // rep
            big[h * hd:(h + 1) * hd, g * hd:(g + 1) * hd] = M[h].float()
        J_in = J_in_all[layer].to(dev) if layer else None
        K_in = K_out[layer - 1].to(dev) if layer else None  # the S-lens to the attention's input (L0: the embeddings)
        G = metric.read_metric(MODEL, J_in, s2) if layer else None
        for side in "kq":
            t0 = time.perf_counter()
            c = r[side]
            f = c.shape[0]
            bside = b_lay[side]
            cols = neuron_keys(layer, f, site=side)
            dead = torch.cat([((~bside["live"].cpu()) | (c.norm(dim=1) == 0).cpu())] * 2)[:, None]
            if layer:
                rr = layer_reads(metric.to_vector(c, G).T, unembed, gamma, J_in, signs=signs, k=TOP,
                                 kz=TOP, softcap=CAP, centre=CENTRE)
                put_live(cols, "read_R", keep[by_sign(rr["ids"], signs)], by_sign(rr["probs"], signs), dead)
                put_live(cols, "read_R_z", keep[by_sign(rr["zids"], signs)], by_sign(rr["z"], signs), dead)
            else:
                empty(cols, "read_R", 2 * f)
            cs = c @ K_in if K_in is not None else c
            st = s_tops(cs / cs.norm(dim=1, keepdim=True).clamp_min(1e-30), emb, signs, TOP)
            for kind, x in (("raw", "read_S"), ("z", "read_S_z")):
                put_live(cols, x, keep[torch.cat([st[kind, y][0] for y in signs])], torch.cat([st[kind, y][1] for y in signs]), dead)
            for k in ("live", "stability", "kurtosis"):
                cols[k] = pa.array(torch.cat([bside[k], bside[k]]).numpy())
            sk = bside["skew"]
            cols["skew"] = pa.array(torch.cat([sk, -sk]).numpy())
            for flag in ("shifted", "rotary"):
                if flag in bside:
                    cols[flag] = pa.array(torch.cat([bside[flag], bside[flag]]).numpy())
            other = "q" if side == "k" else "k"
            kq_pair_lists(cols, big.T if side == "k" else big, live[side].cpu(), live[other].cpu(),
                          torch.arange(big.shape[0] if side == "k" else big.shape[1]), other)
            if side == "k":
                b = beta.float().view(geo.kv_heads, rep, hd).mean(1).flatten()
                b = b.masked_fill(~bside["live"].cpu(), float("nan"))
                cols["beta"] = pa.array(torch.cat([b, -b]).numpy())
            write(cols, neuron_table("reads", layer, site=side))
            print(f"{time.strftime('%H:%M:%S')} {side.upper()} neurons L{layer}: {2 * f} poles in "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)


def lists(cols: dict, name: str, z: torch.Tensor, keep: torch.Tensor, neg: bool = True, dev=None) -> None:
    """A head read's token lists from its per-token z ``[L, H, V]`` (the grid of heads): the top tokens by z, by z
    z-scored across the layer's heads (``_z``), and with ``neg`` the bottom ones (``_neg``). A row without the read
    (NaN: L0's ``qk_self_R``, an attention head's β, a place in the grid with no head) gets empty lists."""
    has = ~z.isnan().all(-1)  # [L, H]
    if not has.any():
        n = z.shape[0] * z.shape[1]
        for suffix in ("", "_z"):
            for tag in (("", "_neg") if neg else ("",)):
                put(cols, f"{name}{tag}{suffix}", torch.full((n, TOP), -1, dtype=torch.int64),
                    torch.full((n, TOP), float("nan")))
        return
    if dev is not None:
        z = z.to(dev)
        has = has.to(dev)
    zc = (z - z.mean(1, keepdim=True)) / z.std(1, keepdim=True).clamp_min(1e-6)
    part = has.any(1) & ~has.all(1)  # layers where some places lack the read: z across those that have it
    if part.any():
        w = has[part][..., None].float()
        n = w.sum(1, keepdim=True)
        zm = z[part].nan_to_num(0.0)
        mu = (zm * w).sum(1, keepdim=True) / n
        sd = ((zm - mu).pow(2) * w).sum(1, keepdim=True).div((n - 1).clamp_min(1)).sqrt()
        zc[part] = (z[part] - mu) / sd.clamp_min(1e-6)
    has_flat = has.flatten().cpu()
    for suffix, x in (("", z), ("_z", zc)):
        for sign, tag in ((1, ""), (-1, "_neg")) if neg else ((1, ""),):
            v, i = (sign * x).flatten(0, 1).nan_to_num(0.0).topk(TOP, dim=-1)
            ids, v = keep[i.cpu()], (sign * v).cpu()
            ids[~has_flat], v[~has_flat] = -1, float("nan")
            put(cols, f"{name}{tag}{suffix}", ids, v)


def heads(dev) -> None:
    _READOUT_CACHE.clear()
    dev_util.enable_tf32(dev)
    geo = arch.layout(MODEL)
    L, H = len(geo), arch.max_heads(MODEL)  # a grid of heads, each layer's first (Qwen3.5's DeltaNet layers have more)
    grid = arch.head_grid(MODEL)
    keep = kept()
    V = len(keep)
    nm = arch.names(MODEL)
    head = tensors(MODEL, sorted(set(nm.values())))
    E = arch.embed_rows(MODEL, head[nm["embed"]][keep])
    E = (E - E.mean(0)).to(dev)
    Wu = arch.centre(head[nm["unembed"]][keep].float() * arch.final_scale(MODEL), MODEL).to(dev)  # the readout, W_U diag(γ) (P)
    del head
    K_out, J_in_all = _lens("S_out", S_FIT), _attn_in_lens("R", R_FIT)
    K_w, J_w = _head_write_lens("S", S_FIT), _head_write_lens("R", R_FIT)  # where the heads write
    saved = torch.load(ACTS, weights_only=False, map_location="cpu", mmap=True)
    st, extra = saved["state"]["total"], saved["state"]["extra"]
    n_q, n_k = float(st["n_q"]), float(st["n_k"])
    z = {k: torch.full((L, H, V), float("nan"), dtype=torch.float16)
         for k in ("ov_R", "ov_S", "qk_S", "qk_self_S", "qk_self_R", "beta_S", "decay_S", "beta_R", "decay_R",
                   "gate_S", "gate_R")}
    score = {k: torch.full((L, H), float("nan")) for k in ("ov_R_copy", "ov_S_copy")}
    for layer, g in enumerate(geo):
        Hl, kvh, hd, kd = g.q_heads, g.kv_heads, g.head_dim, g.kd
        qk = head_weights(MODEL, g, st, dev)  # a DeltaNet's SiLU ratio and an output gate averaged over positions
        Wq, Wk, bq = qk["Wq"], qk["Wk"], qk["bq"]  # times the input norm's weight; GPT-NeoX's query bias
        Wv, Wo = qk["Wv"], qk["Wo"]  # W_V (W_K where keys are values) × γ_in; [d, H·hd], × γ_post for Gemma
        X = arch.centre(E @ K_out[layer - 1].to(dev).T if layer else E, MODEL)  # [V, d]: each token's footprint where the head reads
        # OV: M[u, v] = A_u · B_v, A the output lens's token rows through W_O^h, B each input through W_V
        # (and Gemma's v_norm's true derivative, averaged over positions).
        Bv = (X @ Wv.T).view(V, g.v_heads, hd)
        if "v_r" in st and float(st["v_r"][layer, :kvh].abs().sum()) > 0:  # Gemma's v_norm (Qwen3's files have none)
            Av = norm_derivative(torch.ones(hd, device=dev), st["v_r"][layer, :kvh].float().to(dev),
                                 st["v_m"][layer, :kvh, :hd, :hd].float().to(dev), n_k)
            Bv = torch.einsum("gij,vgj->vgi", Av, Bv)
        B = Bv.repeat_interleave(Hl // g.v_heads, dim=1)
        del Bv
        Km = K_w[layer].to(dev)
        for name, A in (("ov_R", Wu @ (J_w[layer].to(dev) @ Wo)), ("ov_S", E @ (Km.T @ (metric.polar(Km) @ Wo)))):
            A = A.view(V, Hl, hd)
            z[name][layer, :Hl] = own_token_z(A, B).T.half().cpu()
            score[f"{name}_copy"][layer, :Hl] = copy_score(A, B)
            del A
        del B, Km
        # QK: logit q̃ᵀ R̄ k̃, footprints at unit length (a footprint's size would rank keys across tokens), Euclidean
        # as the input norm's rms takes it.
        Xu = X / X.norm(dim=1, keepdim=True)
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
        def query(x, Wq=Wq, bq=bq):
            return x @ Wq.T if bq is None else x.shape[-1] ** 0.5 * x @ Wq.T + bq
        inv = arch.layer_inv_freq(extra["inv_freq"], MODEL, layer)
        if inv is None:  # no RoPE (a DeltaNet; Olmo Hybrid's attention)
            Rbar = torch.eye(kd, device=dev).expand(Hl, kd, kd)
        else:
            off = st["offset"][layer, :Hl].float().to(dev)
            Rbar = rope_mean(off, inv.to(dev), kd, attn_scale=arch.layer_rope_attn_scale(MODEL, layer))
        Kv = torch.einsum("gij,vgj->vgi", Ak, (Xu @ Wk.T).view(V, kvh, kd)).repeat_interleave(Hl // kvh, dim=1)
        Kr = torch.einsum("hij,vhj->vhi", Rbar, Kv)  # [V, H, hd]: R̄ K
        if qk.get("B") is not None:
            B_h = qk["B"].to(dev)
            if B_h.shape[0] != Hl:
                B_h = B_h.repeat_interleave(Hl // B_h.shape[0], dim=0)
            Kr = torch.einsum("hij,vhj->vhi", B_h, Kr)
        del Kv
        Qv = torch.einsum("hij,vhj->vhi", Aq, query(Xu).view(V, Hl, kd))
        q_mean = (st["q"][layer, :Hl, :kd] / n_q).float().to(dev)
        if g.deltanet:
            q_mean = q_mean * torch.where(st["qk_sign"][layer, :Hl].to(dev) < 0, -1.0, 1.0)[:, None]
        a = torch.einsum("vhi,hi->vh", Kr, q_mean)
        z["qk_S"][layer, :Hl] = ((a - a.mean(0)) / a.std(0).clamp_min(1e-6)).T.half().cpu()
        z["qk_self_S"][layer, :Hl] = own_token_z(Kr, Qv).T.half().cpu()
        del Qv
        Jl = J_in_all[layer].to(dev) if layer else None
        G_in = metric.read_metric(MODEL, Jl, metric.s2(MODEL, "in", layer, dev)) if layer else None
        if layer:  # the query the position's R-lens direction (what it says: a read row through the R-lens, as a vector
            # through the lens's polar factor in the metric, as read_R), the key its footprint
            Ru = arch.centre(metric.to_vector(Wu @ Jl, G_in), MODEL)
            Ru = Ru / Ru.norm(dim=1, keepdim=True).clamp_min(1e-30)
            if An is not None:
                Ru = Ru @ An
            Qr = torch.einsum("hij,vhj->vhi", Aq, query(Ru).view(V, Hl, kd))
            z["qk_self_R"][layer, :Hl] = own_token_z(Kr, Qr).T.half().cpu()
            del Ru, Qr
        # a DeltaNet's write strength's and decay's rows, a gated head's shared gate direction (the mean of its
        # channels' unit gate rows, ov_neurons.units): footprint z through S, and (from L1) logit z through R
        gates = arch.delta_gates(MODEL, g, dev) if g.deltanet else {}
        if g.gated:
            gates["gate"] = ov_neurons.units(MODEL, layer, dev)["shared"]
        if gates:
            for name, w in gates.items():
                a = Xu @ w.T  # [V, H]
                z[f"{name}_S"][layer, :Hl] = ((a - a.mean(0)) / a.std(0).clamp_min(1e-6)).T.half().cpu()
            if layer:
                for name, w in gates.items():
                    v = metric.to_vector(w, G_in)
                    a = Wu @ (Jl @ v.T)  # [V, H]: R-lens logits (per-head norm factor cancels in z)
                    z[f"{name}_R"][layer, :Hl] = ((a - a.mean(0)) / a.std(0).clamp_min(1e-6)).T.half().cpu()
        del Kr, X, Xu, Jl, G_in
        print(f"{time.strftime('%H:%M:%S')} heads L{layer}", flush=True)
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
        cols[k] = pa.array(v.flatten().numpy())
    cols["qk_ctx_rho"] = pa.array(ctx.flatten().numpy())
    cols["qk_ov_rho"] = pa.array(align.flatten().numpy())
    for name in ("ov_R", "ov_S", "qk_S", "beta_S", "decay_S", "beta_R", "decay_R", "gate_S", "gate_R"):
        lists(cols, name, z[name].float(), keep, dev=dev)
    lists(cols, "qk_self_S", z["qk_self_S"].float(), keep, neg=False, dev=dev)
    lists(cols, "qk_self_R", z["qk_self_R"].float(), keep, neg=False, dev=dev)  # L0 has no R-lens input
    write_heads(cols, head_table("reads"))

    dup = extra["duplicate"][grid]  # the heads that exist, layer-major
    is_dup = dup > 0.3
    late = grid.clone()
    late[0] = False  # qk_self_R from L1
    real = lambda x: x[grid]
    lines = [(f"head reads, {MODEL}: {int(grid.sum())} heads in {L} layers, {V} tokens; QK statistics over "
              f"{saved['meta']['docs']} documents, {int(seen.sum())} tokens seen {MIN_OCC}+ times as keys"), "",
             (f"qk_self_S against duplicate-token heads (duplicate > 0.3, {int(is_dup.sum())} heads): AUROC "
              f"{auroc(real(med['qk_self_S']), is_dup):.2f}, Spearman with the duplicate score "
              f"{spearman(real(med['qk_self_S']), dup):+.2f}; qk_self_R {auroc(med['qk_self_R'][late], extra['duplicate'][late] > 0.3):.2f} "
              "(from L1)"),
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


EXPERT_BLOCK = 2**27  # max fp32 entries per expert block (~512 MB), further bounded by device memory


def experts_reads(layers: list[int], dev) -> None:
    """``experts/reads.parquet`` (module docstring), the rows of ``layers`` in place of the file's rows for them."""
    _READOUT_CACHE.clear()
    dev_util.enable_tf32(dev)
    keep = kept()
    V = len(keep)
    nm = arch.names(MODEL)
    head = tensors(MODEL, sorted(set(nm.values())))
    unembed = head[nm["unembed"]][keep].to(dev, torch.float16)
    gamma = arch.final_scale(MODEL, dev)
    Wu = arch.centre(head[nm["unembed"]][keep].float() * arch.final_scale(MODEL), MODEL).to(dev)  # the readout, W_U diag(γ)
    E0 = arch.embed_rows(MODEL, head[nm["embed"]][keep])
    E0 = (E0 - E0.mean(0)).to(dev)
    del head
    J_out, J_mid = _lens("R_out", R_FIT), _lens("R_mid", R_FIT)
    K_mid, K_out = _lens("S_mid", S_FIT), _lens("S_out", S_FIT)
    acts = pq.read_table(expert_table("acts"), columns=["layer", "expert", "mean_cg", "mean_cu"])
    geo = arch.layout(MODEL)
    skel = anatomy.skeleton(MODEL)[1].layers
    out, shared_out = [], []
    for layer in layers:
        t0 = time.perf_counter()
        rows = (acts.column("layer").to_numpy() == layer).nonzero()[0]
        sub = acts.take(rows)
        n_exp = len(rows)
        cg, cu = column(sub, "mean_cg").to(dev), column(sub, "mean_cu").to(dev)  # [E, I]
        I = cg.shape[1]
        p = anatomy.layer_parts(MODEL, layer)
        router = arch._weights(MODEL, geo[layer], {"r": ("mlp.gate", "weight")}, dev)["r"]  # [E, d]
        g = arch.norm_scale(MODEL, geo[layer], p.n2, dev)
        router = router if g is None else router * g
        router = router - router.mean(0)  # the margin over the experts' mean, which alone sets the routing
        cols = expert_keys([layer], n_exp)
        G = metric.read_metric(MODEL, J_mid[layer].to(dev), metric.s2(MODEL, "mid", layer, dev))
        vn = metric.to_vector(router, G)
        r = layer_reads(vn.T, unembed, gamma, J_mid[layer], signs=(1,), k=TOP, kz=TOP,
                        softcap=CAP, centre=CENTRE)
        put(cols, "router_R", keep[r["ids"][1]], r["probs"][1])
        put(cols, "router_R_z", keep[r["zids"][1]], r["z"][1])
        Km = K_mid[layer].to(dev)
        cs = router @ Km
        csn = cs / cs.norm(dim=1, keepdim=True).clamp_min(1e-30)
        s = s_tops(csn, E0.half(), (1,), TOP)
        for kind, name in (("raw", "router_S"), ("z", "router_S_z")):
            put(cols, name, keep[s[kind, 1][0]], s[kind, 1][1])
        if anatomy.module(skel[layer], "mlp.shared_expert_gate") is not None:
            sg = arch._weights(MODEL, geo[layer], {"s": ("mlp.shared_expert_gate", "weight")}, dev)["s"]  # [1, d]
            sg = sg if g is None else sg * g
            scols = {"layer": pa.array([layer], pa.int16()), "shared_start": pa.array([n_exp * I], pa.int32())}
            vsn = metric.to_vector(sg, G)
            mean_r, std_r = layer_logit_stats(vn.T, unembed, gamma, J_mid[layer], centre=CENTRE)
            ts = rms_norm_columns(transport(vsn.T, J_mid[layer]), gamma.to(dev, torch.float32), centre=CENTRE)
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
            mean_s, std_s = _linear_stats(csn.T, E0.half(), floor=1e-12)
            cs_sh = sg @ Km
            cs_sh = cs_sh / cs_sh.norm(dim=1, keepdim=True).clamp_min(1e-30)
            sc_sh = (cs_sh.half() @ E0.half().T).float()
            zs_s = (sc_sh - mean_s) / std_s
            for sign, tag in ((1, ""), (-1, "_neg")):
                top = (sc_sh if sign == 1 else -sc_sh).topk(TOP, dim=1)
                put(scols, f"shared_S{tag}", keep[top.indices.cpu()], top.values.cpu())
                zt = (zs_s if sign == 1 else -zs_s).topk(TOP, dim=1)
                put(scols, f"shared_S{tag}_z", keep[zt.indices.cpu()], zt.values.cpu())
            shared_out.append(pa.table(scols))
        # the mean map: M_e = R (W_down_e (diag(cg_e) W_gate_e + diag(cu_e) W_up_e)) X^T = (R W_down_e)(X W_eff_e^T)^T,
        # rank at most I (not 2I). Precompute R's mean, covariance and X^T R once per read per layer.
        w = directions(MODEL, layer, dev)
        X = E0 @ Km.T
        X = X / X.norm(dim=1, keepdim=True)
        d = X.shape[1]
        Jl = J_out[layer].to(dev) if layer < len(J_out) else torch.eye(d, device=dev)
        Ko = K_out[layer].to(dev)
        reads = {"ov_R": Wu @ Jl, "ov_S": E0 @ (Ko.T @ metric.polar(Ko))}  # [V, d]: each token's row on a write
        W_eff = (cg[:, :, None] * w["gate"][:n_exp * I].view(n_exp, I, d)
                 + cu[:, :, None] * w["up"][:n_exp * I].view(n_exp, I, d))  # [E, I, d]
        W_down = w["write"][:, :n_exp * I].view(d, n_exp, I).permute(1, 0, 2).contiguous()  # [E, d, I]
        del w
        read_stats = {}
        score = {}
        for k, R in reads.items():
            R_bar = R.mean(0)
            Rc = R - R_bar
            G_R = (Rc.T @ Rc) / V
            del Rc
            C_XR = X.T @ R
            BA = torch.bmm(W_eff, torch.einsum("ab,ebi->eai", C_XR, W_down)).cpu().double()  # [E, I, I]
            with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as pool:
                lam = torch.stack(list(pool.map(torch.linalg.eigvals, BA.unbind(0))))
            score[k] = (lam.real.sum(-1) / lam.abs().sum(-1)).float()
            del BA, C_XR
            read_stats[k] = (R, R_bar, G_R)
        z = {k: torch.zeros(n_exp, V, dtype=torch.float16) for k in reads}
        mem = dev_util.total_memory(dev)
        eb_cap = min(EXPERT_BLOCK, mem // 64) if mem else EXPERT_BLOCK
        step = max(1, eb_cap // (V * I))
        for e0 in range(0, n_exp, step):
            e1 = min(e0 + step, n_exp)
            eb = e1 - e0
            We, Wd = W_eff[e0:e1], W_down[e0:e1]
            dead_e = (cg[e0:e1].abs().sum(1) + cu[e0:e1].abs().sum(1)) == 0
            B = (X @ We.reshape(-1, d).T).view(V, eb, I).transpose(0, 1).contiguous()  # [eb, V, I]
            Wd_flat = Wd.transpose(0, 1).reshape(d, eb * I)
            for k, (R, R_bar, G_R) in read_stats.items():
                abar = torch.einsum("d,edi->ei", R_bar, Wd)  # [eb, I]
                cov = torch.bmm(Wd.transpose(1, 2), torch.einsum("ab,ebi->eai", G_R, Wd))  # [eb, I, I]
                var = (torch.bmm(B, cov) * B).sum(-1)  # [eb, V]
                A = (R @ Wd_flat).view(V, eb, I).transpose(0, 1).contiguous()  # [eb, V, I]
                num = (A * B).sum(-1) - torch.bmm(B, abar[:, :, None]).squeeze(-1)
                ze = num / var.clamp_min(1e-30).sqrt()
                if dead_e.any():
                    ze = ze.masked_fill(dead_e[:, None], float("nan"))
                z[k][e0:e1] = ze.half().cpu()
                del A, var, num, ze
            del B, Wd_flat
        del W_eff, W_down, read_stats, reads
        for k in ("ov_R", "ov_S"):
            lists(cols, k, z[k][None].float(), keep, dev=dev)
            cols[f"{k}_copy"] = pa.array(score[k].numpy())
        out.append(pa.table(cols))
        print(f"{time.strftime('%H:%M:%S')} experts L{layer}: {n_exp} in {time.perf_counter() - t0:.0f}s", flush=True)
    table = pa.concat_tables(out)
    path = expert_table("reads")
    if path.exists():
        import pyarrow.compute as pc
        old = pq.read_table(path)
        table = pa.concat_tables([old.filter(pc.invert(pc.is_in(old.column("layer"), pa.array(layers, pa.int16())))),
                                  table]).sort_by([("layer", "ascending"), ("expert", "ascending")])
    pq.write_table(table, path)
    if shared_out:
        stable = pa.concat_tables(shared_out)
        spath = expert_table("shared")
        if spath.exists():
            import pyarrow.compute as pc
            old = pq.read_table(spath)
            stable = pa.concat_tables([old.filter(pc.invert(pc.is_in(old.column("layer"), pa.array(layers, pa.int16())))),
                                       stable]).sort_by([("layer", "ascending")])
        pq.write_table(stable, spath)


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
    n = arch.text_config(MODEL).num_hidden_layers
    lo, hi = (0, n - 1) if args.layers is None else map(int, args.layers.split("-"))
    if "mlp" in parts:
        mlp_reads(list(range(lo, hi + 1)), args.device)
    if "ov" in parts and ov_neurons.layers(MODEL):
        ov_reads([l for l in ov_neurons.layers(MODEL) if lo <= l <= hi], args.device)
    if "qk" in parts and qk_neurons.layers(MODEL):
        qk_reads([l for l in qk_neurons.layers(MODEL) if lo <= l <= hi], args.device)
    if parts & {"k", "q"} and kq_neurons.built(MODEL):
        kq_reads([l for l in kq_neurons.layers(MODEL) if lo <= l <= hi], args.device)
    if "heads" in parts:
        heads(args.device)
    if "experts" in parts and expert_table("acts").exists():
        experts_reads([l for l in range(lo, hi + 1) if anatomy.layer_parts(MODEL, l).sparse], args.device)


if __name__ == "__main__":
    main()
