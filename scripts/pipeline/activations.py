"""Activations of every MLP neuron, OV neuron and attention head over the activation corpora (pipeline stage 6).

One forward pass per batch of documents, eager attention in bf16, over every document of
``05_act_corpus.py``'s slices (web, Chinese, Python, chat), up to 256 tokens each. Collected:

- **MLP neurons,** at each layer's ``down_proj`` input (the activations ``silu(gate)·up``), from
  position 1 (position 0 is the attention sink, where activations are massive): per slice, the
  sum and sum of squares, and exact counts of each pole's activation (``±act``) past every point
  of a quarter-octave grid from 2⁻¹⁰ to 2¹⁰ (rates and quantiles interpolate between them); per
  pole, the top ``TOP`` documents by its extreme in the document, with the position and the gate
  pre-activation there (``neg_lobe``: the activation-weighted share of its firings on SiLU's negative lobe,
  below zero);
- **OV neurons** (``--site ov``, a pass of their own: a gated mixer's channels,
  ``neuron_lens.ov_neurons``, Qwen3.5's), at each gated layer's output projection input, the gate applied, collected
  as the MLP neurons are: per pole the same sums, counts and top documents, with the gate's pre-activation at each
  (``neg_lobe``: the share on ``silu(z)``'s negative lobe, DeltaNet's; 0 for gated attention, whose ``σ`` has none);
- **QK neurons** (``--site qk``, a pass of their own: a Gated DeltaNet's query and key channels,
  ``neuron_lens.qk_neurons``), at each DeltaNet layer's mixer, the delta rule run exactly beside the model's own:
  each QK neuron's key side (``β̄ k̂_c``, the write) and query side (``q̂_c ‖S[c, :] ⊙ gate‖ / rms``, the read), each
  signed, collected as ``2W`` sided channels (the key sides, then the query sides) as the MLP neurons are and written in
  long format (``side="k"`` `+`/`−`, then ``side="q"`` `+`/`−`) with the same column names as MLP/OV/K/Q neurons; at
  each top firing ``top_side_val`` holds the key side's ``β̄`` (how much of a write is its strength) on ``side="k"`` rows
  and the query side's ``q̂_c`` (how much of a read is the asking rather than the slot) on ``side="q"`` rows, and no
  ``neg_lobe``;
- **K neurons** and **Q neurons** (``--site k``, ``--site q``, a pass each: a softmax attention's key and query channels
  each in the basis ``19_kq_basis.py`` fitted to its side, ``neuron_lens.kq_neurons``), from the attention's key or query norm's output,
  collected as OV neurons are, without ``top_gate`` or ``neg_lobe``;
- **heads,** at each layer's ``o_proj`` input, from position 16 (where the lenses start; a head
  with few keys attends sharply): the norm of each head's output ``W_O^h z``, counted on the same
  grid, and its top ``TOP`` documents, each with the position it attends to most past the sink
  and the output vector. Also each head's mean attention from those queries to position 0
  (``sink``), the position before (``prev``) and itself (``self``);
- **QK statistics** for ``08_reads.py`` (findings §10): per head, the mean query after ``q_norm``;
  the sums giving the true derivative of the input norm's scaling and ``q_norm`` or ``k_norm``
  (Gemma 4: and the weightless ``v_norm``, for the OV reads; GPT-NeoX, without q/k norms: the input norm's own,
  ``in_r`` and ``in_m``) averaged over positions; attention by offset; and the attention each key token receives (from
  queries at 16+, renormalized without the sink, times the number of keys: 1 is uniform). Rows are
  renormalized by their non-sink weights' sum: ``1 − a₀`` rounds to 0 in bf16 where the sink takes
  nearly everything. The released Qwen3-8B and Gemma 4 passes predate this and inflate sink heads' rows,
  which understates late heads' ``qk_ctx_rho`` slightly (Qwen3-8B: by up to 0.03 in a band; findings §10).

Then two small passes: every kept token alone, the first position, where a causal model's
activations depend on the token alone (``first_max``, ``first_tokens``, ``first_chat`` on the chat
template's opening token); and ``REP_SEQS`` sequences of ``REP_LEN`` random kept tokens said twice,
for the heads' ``induction`` (attention from the second copy to the token after the first
occurrence) and ``duplicate`` (to the occurrence itself) scores.

**Gated DeltaNet heads** (Qwen3.5's ``linear_attention`` layers, Olmo Hybrid's): a head is a value head (its block of
the output projection), and a layer's heads may outnumber its attention layers' (Qwen3.5-0.8B: 16 against 8), so head
statistics sit in a grid of ``arch.max_heads`` a layer, each layer's in its leading entries, and the tables list the
heads that exist. A DeltaNet head mixes its values through ``A = W L⁻¹ diag(β)`` (``o = A v`` exactly,
``layers.delta_pattern``, computed from the mixer's input). The attention statistics read ``|A|`` with each row at
unit sum, a position's share of what its output mixes from each earlier position's value: ``sink``, ``prev``,
``self``, the attended position, the offsets, ``recv``, ``induction`` and ``duplicate`` mean the same as for softmax
heads, on that pattern (the value's four-tap convolution, which reaches three positions further back, stays out of
it). For ``08_reads.py``: the sums of the L2 norms' true derivative on the queries (per value head, as each reads its
key head's query) and keys, the mean query after its norm and scale, SiLU's ratio ``σ(c)`` per convolution channel,
and per channel the output's gate (the output norm's scale and rsqrt times ``silu(z)``); and gated attention's
``σ(gate)`` per channel (Qwen3.5's full layers), the gates the OV reads average.

Gemma 4 12B (``NEURON_LENS_MODEL=google/gemma-4-12B``): GELU-tanh activations; per-layer head
sizes and key heads (the QK statistics padded to the largest, 8 key heads of 512); each head's
output as it reaches the residual (the post-attention norm's weight and its scale per position);
every document starts with ``<bos>``, so the first-position and repeated-token passes put it
before their tokens (the token's position is 1); RoPE per layer type; the released R-lens.

A sparse MLP (Qwen3.5-35B-A3B, Qwen3-30B-A3B, OLMoE): its MLP neurons are its experts' side by side, then its shared
expert's, each activation ``ρ · silu(g) · u`` where the router chooses the neuron's expert (``ρ`` the routing weight)
and 0 where it doesn't (``neuron_lens.experts``). Only the routed pairs are computed and counted; a routed neuron's other
positions land in the grid's zero bin, and its top documents are those its expert is routed to at all (padded where
fewer than ``TOP``). Its experts are units as heads are, collected at every layer in the pass that collects the heads
(``expert_tables``): the norm of each one's output ``ρ · W_down,e (act(g) ⊙ u)``, counted on the grid as a head's (0
where it isn't chosen), its top documents by that norm (the position, the routing weight and, for the top ``TYPICAL``,
the output there), and its routing: the positions routed to it, its routing weights and its neurons' RelP factors
summed there.

**Layer groups** (``--layers a-b``): the MLP neurons of those layers alone, so a model whose top lists don't fit beside its
weights runs in several passes. The group from layer 0 collects the heads too and saves to the activations file; the
others save to ``data/acts/<model>-L<a>-<b>.pt`` and stop each forward pass after layer ``b``. Each pass writes its
layers' tables. The neuron buffers on the device take ``f · (P · TOP · 12 + 2 · NB · 4)`` bytes a layer (``P`` poles,
the top lists' value, document, position and gate, the grid counts): 290 MB for Qwen3.5-35B-A3B's 131,584 neurons,
11.6 GB for its 40 layers, which with its 67 GB of weights and the heads' statistics (``recv`` alone 1.3 GB) doesn't
fit an 80 GB GPU in one pass; four groups of ten layers do. On the CPU the totals take ``f · 2 · NB · 8 · 4`` bytes a
layer for the four slices' counts (700 MB for the 35B-A3B).

The state is saved to ``data/acts/<model>.pt`` every ``--save-minutes`` and resumes from there.
Once the pass is complete, the script writes the acts tables, ``mlp_neurons/acts/L<layer>.parquet``,
``ov_neurons/acts/L<layer>.parquet`` (their state in ``data/acts/<model>-ov.pt``; ``qk_neurons/``'s in
``<model>-qk.pt``) and ``heads/acts.parquet``, and ``docs.parquet`` (each document's slice and line in the slice's
corpus file); a rerun rebuilds them. ``cur_mode`` and ``next_mode``: the share of a pole's top firings on its
most common peak token, or before its most common next token; for a head, ``cur_mode`` and ``src_mode``,
on its most common query token, or attending most to its most common token (findings §8, §11).

    python scripts/pipeline/activations.py [--detach] [--docs N] [--layers a-b] [--site ov|qk|k|q]
"""
import argparse
import functools
import gc
import os
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from relp._device import promote_work_dtype
from relp.adapters import deltanet_to_spec
from relp.kernels import cuda as kernels, mps as mps_kernels
from relp.layers import delta_pattern
from relp.layers.deltanet import DeltaPattern, _conv_eager, _decay_mask, _l2, _unit_tril_inv
from relp.rules import attention, is_centred, norm_eps, norm_weight
from rslens.transport import SKIP_FIRST

from neuron_lens import device as dev_util
from neuron_lens.data import corpus, metadata, ngrams
from neuron_lens.models import anatomy, experts, geometry, projections, registry
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons
from neuron_lens.data.catalog import (
    CONTEXT_AFTER,
    CONTEXT_BEFORE,
    MODEL,
    N_CONTEXTS,
    TOP,
    TYPICAL,
    acts_path,
    batch_contexts,
    catalog_dir,
    context,
    expert_keys,
    expert_table,
    firing_tokens,
    fixed,
    head_keys,
    head_table,
    kept,
    neuron_keys,
    neuron_table,
    qk_sided_keys,
    round_tf32,
    site_signs,
    tokenizer,
    vocab,
    write,
    write_heads,
    write_table,
)
from neuron_lens.data.corpus import act_docs, act_slices
from neuron_lens.paths import atomic_save, detach
from neuron_lens.data.stats import modal_share

SLICES = act_slices(MODEL)
SEQ = min(256, getattr(registry.text_config(MODEL), "max_position_embeddings", 256))
NEURON_FROM, HEAD_FROM = 1, SKIP_FIRST
EDGES = torch.tensor([0.0] + [2.0 ** (k / 4) for k in range(-40, 41)])  # counts of |x| past each
NB = len(EDGES) + 1  # bins: 0 is x = 0, i is (EDGES[i-1], EDGES[i]], the last past 2¹⁰
FLUSH = 50  # batches between moving the device's running sums into the float64 totals
MERGE_EVERY = 8  # batches buffered before merging the units' top-k (cuts GPU→CPU .nonzero() syncs up to 8×)
MERGE_EVERY_SPARSE = 2  # smaller buffer for wide sparse MLPs to keep VRAM bounded
CHUNK = 2048  # positions per counting step
REP_SEQS, REP_LEN = 64, min(64, SEQ // 2)
FIRST_K = 3
ACTS = acts_path()


def _pending_budget(device, n_sites: int = 1) -> int:
    """Device memory budget (bytes) per site for buffering top-k merges across batches."""
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(dev)
        total = max(0, min(8 * 2**30, int(0.15 * free_b)))
    elif dev.type == "mps":
        total_b = dev_util.total_memory(dev) or 2**30
        total = max(2**29, min(2 * 2**30, int(0.10 * total_b)))
    else:
        total = 2**30
    return total // max(1, n_sites)


def _can_defer_bytes(device, n_bytes: int, max_tight_bytes: int = 512 * 2**20) -> bool:
    """Whether ``n_bytes`` of deferred GPU pre-projection buffers (``_h_zh`` / ``_e_act``) fit comfortably on ``device``."""
    if n_bytes <= 0:
        return False
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(dev)
        if total_b < 28 * 2**30 and n_bytes > max_tight_bytes:
            return False
        return n_bytes <= max(max_tight_bytes, free_b // 4) and n_bytes <= free_b // 2
    if dev.type == "mps":
        total_b = dev_util.total_memory(dev)
        return total_b is None or n_bytes <= total_b // 8
    return True


def _publish_dn_set(pending, specs: dict, geo: list) -> set[tuple[int, str]]:
    """``(layer, side)`` pairs a heads collector should publish into ``shared_dn`` for pending DeltaNet K/Q/QK collectors."""
    return {(l, s) for s in pending if s in ("k", "q", "qk") for l in specs[s][0] if geo[l].deltanet}


def _delta_pattern_and_qk_prep(la, x: torch.Tensor) -> tuple[DeltaPattern, tuple]:
    """Compute ``delta_pattern(la, x, need_gate=True)`` and the shared fp32 intermediates needed by ``qk_hooks``
    (``(k, q, v, beta, g, gate_pre, o_eps)``) in one pass so ``heads`` and ``qk`` do not duplicate projections,
    causal conv1d, SiLU, L2 norms, or gate activation on the same standard DeltaNet layer."""
    spec = deltanet_to_spec(la)
    B, T = x.shape[:2]
    dt = spec.w_qkv.dtype
    work = promote_work_dtype(dt)
    hk, hv, dk, dv = spec.num_k_heads, spec.num_v_heads, spec.head_k_dim, spec.head_v_dim
    rep = hv // hk
    xdt = x.to(dt)
    wc = spec.conv_w.to(work)
    mixed = F.linear(xdt, spec.w_qkv)
    c = _conv_eager(mixed, wc)
    q0, k0, v_flat = F.silu(c).split([spec.key_dim, spec.key_dim, spec.value_dim], dim=-1)
    q0, k0 = q0.view(B, T, hk, dk), k0.view(B, T, hk, dk)
    v = v_flat.view(B, T, hv, dv)
    beta = spec.beta_scale * torch.sigmoid(F.linear(xdt, spec.w_b).to(work))  # [B, T, Hv]
    g = -spec.A_log.to(work).exp() * F.softplus(F.linear(xdt, spec.w_a).to(work) + spec.dt_bias.to(work))  # [B, T, Hv]
    beta_t = beta.transpose(1, 2)
    gc = g.transpose(1, 2).cumsum(dim=-1)
    qn = _l2(q0, spec.eps)[0]
    if spec.B is not None:
        qn = torch.einsum("bthk,hke->bthe", qn, spec.B.to(work))
    q = qn * (dk ** -0.5)
    k = _l2(k0, spec.eps)[0]
    qh, kh = q.transpose(1, 2), k.transpose(1, 2)
    qk, kk = qh @ kh.mT, kh @ kh.mT
    if work == torch.float32 and kernels.available() and x.is_cuda:
        L_mat, W_mat = kernels.delta_lw(qk, kk, gc, beta_t, w_dtype=torch.float32)
    elif work == torch.float32 and x.is_mps and mps_kernels.available():
        L_mat, W_mat = mps_kernels.delta_lw(qk, kk, gc, beta_t)
    else:
        gam, strict = _decay_mask(gc, gc, 0)
        L_mat = torch.eye(T, device=x.device, dtype=work) + beta_t[..., None] * (
            kk.repeat_interleave(rep, 1) * gam * strict
        )
        W_mat = qk.repeat_interleave(rep, 1) * gam
    M = _unit_tril_inv(L_mat) * beta_t[..., None, :]
    A = W_mat @ M
    vh = v.transpose(1, 2)
    o = (A @ vh).transpose(1, 2)
    o_eps = spec.eps if spec.out_norm is None else spec.out_norm.eps
    o_w = None if spec.out_norm is None else spec.out_norm.effective_weight(work)
    r = torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + o_eps)
    z = F.linear(xdt, spec.w_z).to(work).view(B, T, hv, dv)
    g_act = torch.sigmoid(z) if spec.gate_act == "sigmoid" else F.silu(z)
    gate_pre = g_act if o_w is None else (o_w * g_act)
    gate = gate_pre * r
    return DeltaPattern(A, c, q0, k0, gate), (k, q, v, beta, g, gate_pre, o_eps)


def _qk_sides_from_prep(prep: tuple) -> dict[str, torch.Tensor]:
    """Run only the delta-rule recurrence on precomputed ``(k, q, v, beta, g, gate_pre, eps)`` from ``shared_dn``."""
    k, q, v, beta, g, gate_pre, eps = prep
    B, T, hk, dk = k.shape
    hv, dv = v.shape[2:]
    C, rep = hk * dk, hv // hk
    if k.is_cuda and kernels.available():
        rule = kernels.delta_sides
    elif k.is_mps and mps_kernels.available() and mps_kernels.supports_delta_sides(dk, dv):
        rule = mps_kernels.delta_sides
    else:
        rule = qk_neurons._rule
    _, read, _, _, _ = rule(k, q, v, beta, g.exp(), gate_pre, eps, None, False, False)
    read = read * q.reshape(B, T, C).sign()
    bk = beta.view(B, T, hk, rep).mean(-1).repeat_interleave(dk, -1)
    return {"key": bk * k.reshape(B, T, C), "read": read, "beta": bk, "qc": q.reshape(B, T, C)}


def bf16_bins() -> torch.Tensor:
    """Every bf16 bit pattern's bin in ``count``: its bin among ``EDGES``, plus ``NB`` if it is negative."""
    v = torch.from_numpy((np.arange(65536, dtype=np.uint32) << 16).view(np.float32).copy())  # a bf16 is the top half of a float
    return ((v < 0).int() * NB + torch.bucketize(v.abs(), EDGES)).int()


NEURON_BUFFERS = {"n", "sum", "sumsq", "count"}  # the rest are the heads' and experts', collected with the heads


def buffers(L: int, nl: int, f: int, E: int, I: int, H: int, kvh: int, hd: int, V: int, dn: int, C: int) -> dict:
    """Running sums: ``name: (shape, integer, per slice)``, the neurons' over ``nl`` layers (``--layers``). ``E``, ``I``:
    a sparse MLP's experts and their width (0: dense), for the expert tables, every layer's: the norm of each expert's
    output (``e_sum``, ``e_sumsq``, and counted on the grid, ``e_count``), the positions routed to it (``e_n``), their
    routing weights (``e_w``) and RelP's factors per neuron (``e_cg``, ``e_cu``: ``experts.factors``), summed. ``dn``: the
    residual's width where the scores read the input norm's own derivative (no q/k norms, GPT-NeoX), else 0; ``C``: a
    DeltaNet's convolution channels, else 0."""
    routed = {"e_n": ((L, E), True, True), "e_w": ((L, E), False, False), "e_cg": ((L, E * I), False, False),
              "e_cu": ((L, E * I), False, False), "e_sum": ((L, E), False, True), "e_sumsq": ((L, E), False, True),
              "e_count": ((L, NB, E), True, True)} if E else {}
    return {"n": ((), True, True), "sum": ((nl, f), False, True), "sumsq": ((nl, f), False, True),
            "count": ((nl, 2, NB, f), True, True), **routed,
            "h_n": ((), True, True), "h_sum": ((L, H), False, True), "h_sumsq": ((L, H), False, True),
            "h_count": ((L, NB, H), True, True),
            "sink": ((L, H), False, False), "prev": ((L, H), False, False), "self": ((L, H), False, False),
            "n_q": ((), False, False), "n_k": ((), False, False), "q": ((L, H, hd), False, False),
            "q_r": ((L, H), False, False), "q_m": ((L, H, hd, hd), False, False), "k_r": ((L, kvh), False, False),
            "k_m": ((L, kvh, hd, hd), False, False), "offset": ((L, H, SEQ), False, False),
            "v_r": ((L, kvh), False, False), "v_m": ((L, kvh, hd, hd), False, False),  # Gemma 4's v_norm (else 0)
            "in_r": ((L,), False, False), "in_m": ((L, dn, dn), False, False),  # the input norm, without q/k norms
            "og": ((L, H, hd), False, False),  # an output gate's factor per channel (gated attention, DeltaNet), else 0
            "sig": ((L, C), False, False),  # a DeltaNet's SiLU factor per convolution channel
            "a_sign": ((L, H), False, False),  # a DeltaNet head's |A|-weighted mean sign of A (for W_O orientation)
            "qk_sign": ((L, H), False, False),  # a DeltaNet head's |A|-weighted mean sign of q·k (for W_Q orientation)
            "recv": ((L, H, V), False, False), "pairs": ((V,), False, False), "occ": ((V,), False, False)}


class Collector:
    def __init__(self, model, n_slices: int, device, layers: list[int] | None = None, heads: bool = True,
                 site: str = "mlp", batch_docs: int = 32, pending_budget: int | None = None,
                 shared_dn: dict | None = None, publish_dn: set[tuple[int, str]] | None = None,
                 defer_out: bool | None = None):
        """``site``: the units the neuron buffers hold, the MLP neurons or (without the heads) a gated mixer's OV neurons
        (``ov``, ``neuron_lens.ov_neurons``) or a DeltaNet's QK neurons' sided channels (``qk``,
        ``neuron_lens.qk_neurons``: ``2W`` columns, the key sides then the query sides)."""
        cfg = model.config  # the decoder stack's (text) config
        L, H = cfg.num_hidden_layers, geometry.max_heads(MODEL)  # heads: a grid, each layer's first
        # a sparse layer's: its experts' MLP neurons side by side, then its shared expert's; OV neurons: the grid's
        f = {"mlp": lambda: experts.stack_width(model), "ov": lambda: ov_neurons.width(MODEL),
             "qk": lambda: 2 * qk_neurons.width(MODEL), "k": lambda: kq_neurons.width(MODEL, "k"),
             "q": lambda: kq_neurons.width(MODEL, "q")}[site]()
        layers = list(range(L)) if layers is None else layers
        self.nl, self.heads, self.site = {l: i for i, l in enumerate(layers)}, heads, site  # a layer's row in the neuron buffers
        self.has_gate = site not in ("k", "q") and not (site == "ov" and all(ov_neurons.fitted(MODEL, l) for l in ov_neurons.layers(MODEL)))
        sparse = [lay.mlp.experts for lay in model.layers if experts.sparse(lay)] if site == "mlp" else []
        self.E, self.I = (sparse[0].num_experts, sparse[0].intermediate_dim) if sparse else (0, 0)
        kvh, hd = geometry.padded(MODEL)  # per-layer statistics sit in the leading block of these
        d, V = cfg.hidden_size, cfg.vocab_size
        self.geo = geometry.layout(MODEL)
        self.L, self.f, self.H, self.hd, self.d, self.dev = L, f, H, hd, d, device
        self.dn = d if any(not hasattr(lay, "linear_attn") and getattr(attention(lay), "q_norm", None) is None
                           for lay in model.layers) else 0  # no q/k norms: the scores read the input norm's true derivative
        C = max(
            [m.linear_attn.conv_dim for m in model.layers if hasattr(m, "linear_attn")]
            + [(g.q_heads + g.kv_heads) * g.head_dim for g in self.geo if g.qk_silu],
            default=0,
        )
        self.spec = buffers(L, len(layers), f, self.E, self.I, H, kvh, hd, V, self.dn, C)
        if not heads:
            self.spec = {k: v for k, v in self.spec.items() if k in NEURON_BUFFERS}
        self.total = {k: torch.zeros(((n_slices,) if per else ()) + shape,
                                     dtype=(torch.int32 if k == "count" else torch.int64) if integer else torch.float64)
                      for k, (shape, integer, per) in self.spec.items()}
        self.seg = {k: torch.zeros(shape, dtype=torch.int32 if integer else torch.float32, device=device)
                    for k, (shape, integer, per) in self.spec.items()}
        self.signs = site_signs(MODEL, site)
        k, P = TOP, len(self.signs)
        nl = len(layers)
        self.top = {"val": torch.full((nl, P, k, f), -torch.inf, device=device),
                    "doc": torch.zeros((nl, P, k, f), dtype=torch.int32, device=device),
                    "pos": torch.zeros((nl, P, k, f), dtype=torch.int16, device=device),
                    **({"gate": torch.zeros((nl, P, k, f), dtype=torch.float32, device=device)} if self.has_gate else {})}
        if heads:
            self.top |= {"h_val": torch.full((L, H, k), -torch.inf, device=device),
                         "h_doc": torch.zeros((L, H, k), dtype=torch.int32, device=device),
                         "h_pos": torch.zeros((L, H, k), dtype=torch.int16, device=device),
                         "h_src": torch.zeros((L, H, k), dtype=torch.int16, device=device),
                         "h_out": torch.zeros((L, H, k, d), dtype=torch.float16)}
        if self.E and heads:  # each expert's top documents by its output's norm, the routing weight and output there
            self.top |= {"e_val": torch.full((L, self.E, k), -torch.inf, device=device),
                         "e_doc": torch.zeros((L, self.E, k), dtype=torch.int32, device=device),
                         "e_pos": torch.zeros((L, self.E, k), dtype=torch.int16, device=device),
                         "e_weight": torch.zeros((L, self.E, k), dtype=torch.float32, device=device),
                         "e_out": torch.zeros((L, self.E, TYPICAL, d), dtype=torch.float16)}
        self.extra = {**({"expert_width": self.I} if self.E else {}),"first_val": torch.full((nl, P, FIRST_K, f), -torch.inf), "first_tok": torch.zeros((nl, P, FIRST_K, f), dtype=torch.int32),
                      "first_chat": torch.zeros(nl, f), "induction": torch.zeros(L, H), "duplicate": torch.zeros(L, H)}
        self.layers = model.layers
        self.gram, self.wo_mod, self.wo_centred, self.wo_scale = [], [], [], []
        if heads:
            for layer, g in zip(model.layers, self.geo):
                w = projections.head_write(layer).view(d, g.q_heads, g.head_dim)
                if hasattr(layer, "attn_gain"):
                    w = w * float(layer.attn_gain())
                self.gram.append(torch.einsum("dhi,dhj->hij", w, w).float())  # |W_O^h z|² = zᵀ G_h z
                del w
                p = anatomy.parts(layer)
                self.wo_mod.append(anatomy.module(layer, p.out))
                self.wo_centred.append(any(is_centred(anatomy.module(layer, n)) for n in p.norms))
                norm = projections.attn_norm(layer)
                nw = None if norm is None else norm_weight(norm)
                sc = None if nw is None else nw.detach().float()
                if hasattr(layer, "attn_gain"):
                    ag = float(layer.attn_gain())
                    sc = ag if sc is None else sc * ag
                self.wo_scale.append(sc)
        self._h_zh: list[torch.Tensor] | None = None
        if heads:
            h_zh_bytes = sum(g.q_heads * TOP * g.head_dim * self.wo_mod[l].weight.element_size()
                             for l, g in enumerate(self.geo))
            if defer_out is True or (defer_out is None and _can_defer_bytes(device, h_zh_bytes)):
                self._h_zh = [torch.zeros((g.q_heads, TOP, g.head_dim), dtype=self.wo_mod[l].weight.dtype, device=device)
                              for l, g in enumerate(self.geo)]
        self._e_act: list[torch.Tensor | None] | None = None
        if self.E and heads:
            e_act_bytes = sum(self.E * TYPICAL * self.I * lay.mlp.experts.down_proj.element_size()
                              for lay in model.layers if experts.sparse(lay))
            if defer_out is True or (defer_out is None and _can_defer_bytes(device, e_act_bytes)):
                self._e_act = [
                    torch.zeros((self.E, TYPICAL, self.I), dtype=lay.mlp.experts.down_proj.dtype, device=device)
                    if experts.sparse(lay) else None
                    for lay in model.layers
                ]
        self.first_pos = 0  # the token's position in the first-position and repeated passes (1 after <bos>)
        self.edges, self.bins = EDGES.to(device), bf16_bins().to(device)
        self.batch_docs = batch_docs
        self.bytes_per_batch = nl * P * batch_docs * f * (10 if self.has_gate else 6)
        self.pending_budget = 0
        self.merge_every = 1
        self.set_pending_budget(pending_budget)
        self.pending_top: dict[tuple[int, int], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        self.shared_dn = shared_dn
        self.publish_dn: set[tuple[int, str]] = set(publish_dn) if publish_dn else set()
        self.ctx, self.stash = {}, {}
        self.mode = "main"

    def set_pending_budget(self, pending_budget: int | None) -> int:
        """Size ``merge_every`` from ``pending_budget`` (bytes) without exceeding it; returns ``merge_every``."""
        if pending_budget is None:
            pending_budget = _pending_budget(self.dev, 1)
        self.pending_budget = max(0, int(pending_budget))
        max_every = MERGE_EVERY_SPARSE if self.E else MERGE_EVERY
        self.merge_every = max(1, min(max_every, self.pending_budget // max(1, self.bytes_per_batch)))
        return self.merge_every

    @torch.inference_mode()
    def project_outputs(self, *, release: bool = False) -> None:
        """Project deferred GPU pre-projection buffers (``_h_zh``, ``_e_act``) into CPU ``top["h_out"]`` /
        ``top["e_out"]`` once per layer. Pass ``release=True`` after the main loop to free device buffers."""
        if self._h_zh is not None:
            for l, zh_l in enumerate(self._h_zh):
                H = self.geo[l].q_heads
                self.top["h_out"][l, :H] = self._head_out(l, zh_l.transpose(0, 1)).half().cpu()
            if release:
                self._h_zh = None
        if self._e_act is not None:
            for l, act_l in enumerate(self._e_act):
                if act_l is None:
                    continue
                E, K, I = act_l.shape
                e_ids = torch.arange(E, device=act_l.device).repeat_interleave(K)
                out = experts.outputs(self.layers[l].mlp, e_ids, act_l.reshape(E * K, I))
                self.top["e_out"][l] = out.view(E, K, self.d).half().cpu()
            if release:
                self._e_act = None

    def state(self) -> dict:
        self.flush_top()
        self.project_outputs(release=False)
        out = {"total": self.total, "top": {k: v.cpu() for k, v in self.top.items()}, "extra": self.extra}
        if self._h_zh is not None:
            out["h_zh"] = [t.cpu() for t in self._h_zh]
        if self._e_act is not None:
            out["e_act"] = [None if t is None else t.cpu() for t in self._e_act]
        return out

    _CPU_TOP = ("h_out", "e_out")

    def load(self, state: dict) -> None:
        self.total = state["total"]
        self.top = {k: (v.cpu() if k in self._CPU_TOP else v.to(self.dev)) for k, v in state["top"].items()}
        self.extra = state["extra"]
        if self._h_zh is not None:
            if "h_zh" in state:
                self._h_zh = [t.to(device=self.dev, dtype=cur.dtype) for t, cur in zip(state["h_zh"], self._h_zh)]
            else:
                self._h_zh = None
        if self._e_act is not None:
            if "e_act" in state:
                self._e_act = [None if cur is None else t.to(device=self.dev, dtype=cur.dtype)
                               for t, cur in zip(state["e_act"], self._e_act)]
            else:
                self._e_act = None

    def flush(self, slice_i: int) -> None:
        for k, (_, _, per) in self.spec.items():
            t = self.total[k][slice_i] if per else self.total[k]
            t += self.seg[k].cpu().to(t.dtype)
            self.seg[k].zero_()

    def count(self, cnt: torch.Tensor, x: torch.Tensor) -> None:
        """Add the grid counts of ``x`` ``[P, n]`` into ``cnt``: by sign and bin (``[2, NB, n]``; bf16 read off a table of
        every bit pattern), or by bin (``[NB, n]``)."""
        n = x.shape[1]
        cols = torch.arange(n, device=x.device, dtype=torch.int32)
        flat = cnt.view(-1)
        for s in range(0, len(x), CHUNK):
            xc = x[s:s + CHUNK]
            if xc.dtype == torch.bfloat16:
                b = self.bins[xc.view(torch.int16).int() & 0xFFFF]
            else:
                b = torch.bucketize(xc.abs().float(), self.edges, out_int32=True)
                if cnt.dim() == 3:  # signed (fp16 activations: Pythia)
                    b = b + NB * (xc < 0).int()
            flat.index_add_(0, (b * n + cols).flatten(), torch.ones(xc.numel(), dtype=flat.dtype, device=x.device))

    def count_at(self, cnt: torch.Tensor, x: torch.Tensor, cols: torch.Tensor) -> None:
        """``count`` of fp32 values ``x`` at the columns ``cols`` (as ``x``): by sign and bin, into ``cnt`` ``[2, NB, f]``."""
        n, flat = cnt.shape[-1], cnt.view(-1)
        for s in range(0, len(x), CHUNK):
            xc = x[s:s + CHUNK]
            b = torch.bucketize(xc.abs(), self.edges, out_int32=True) + NB * (xc < 0).int()
            flat.index_add_(0, (b * n + cols[s:s + CHUNK]).flatten(), torch.ones(xc.numel(), dtype=flat.dtype, device=x.device))

    def count_experts(self, cnt: torch.Tensor, x: torch.Tensor, e: torch.Tensor, I: int) -> None:
        """``count_at`` for routed expert activations ``x`` ``[M, I]`` at expert indices ``e`` ``[M]`` without
        allocating a full ``[M, I]`` int64 column-id matrix."""
        n, flat = cnt.shape[-1], cnt.view(-1)
        ar_i = torch.arange(I, device=x.device, dtype=torch.int32)
        for s in range(0, len(x), CHUNK):
            xc = x[s:s + CHUNK]
            ec = e[s:s + CHUNK].int()
            b = torch.bucketize(xc.abs(), self.edges, out_int32=True) + NB * (xc < 0).int()
            cols_c = ec[:, None] * I + ar_i
            flat.index_add_(0, (b * n + cols_c).flatten(), torch.ones(xc.numel(), dtype=flat.dtype, device=x.device))

    def first(self, li: int, x: torch.Tensor) -> None:
        """The first-position pass: ``x`` ``[B, f]``, each token's activations (NaN: a routed neuron whose expert isn't
        chosen, no entry). Runs along contiguous ``dim=1`` on GPU-resident ``first_val``/``first_tok`` buffers."""
        ids = self.ctx["ids"].int()[None, :].expand(x.shape[1], -1)  # [f, B]
        xt = x.T.contiguous()  # [f, B]
        nan = xt.isnan()
        fv, ft = self._first_val, self._first_tok
        for p, sign in enumerate(self.signs):
            sx = torch.where(nan, -torch.inf, xt if sign == 1 else -xt)
            v, i = torch.cat([fv[li, p], sx], dim=1).topk(FIRST_K, dim=1)
            cand = torch.cat([ft[li, p], ids], dim=1)
            fv[li, p], ft[li, p] = v, cand.gather(1, i)

    def _merge_now(self, li: int, p: int, ext: torch.Tensor, pos: torch.Tensor, gate_at: torch.Tensor | None,
                   doc: torch.Tensor) -> None:
        """Merge buffered extremes ``ext`` ``[B, f]``, ``pos`` ``[B, f]``, ``gate_at`` ``[B, f]`` (or None) and ``doc`` ``[B]``
        into ``self.top`` for ``(li, p)``."""
        cols = (ext.amax(0) > self.top["val"][li, p, -1]).nonzero().squeeze(1)
        if not len(cols):
            return
        v, i = torch.cat([self.top["val"][li, p][:, cols], ext[:, cols]]).topk(TOP, dim=0)
        self.top["val"][li, p][:, cols] = v
        new = {"doc": doc[:, None].expand(-1, len(cols)), "pos": pos[:, cols].to(torch.int16)}
        if self.has_gate:
            new["gate"] = (torch.full((ext.shape[0], len(cols)), float("nan"), dtype=torch.float32, device=ext.device)
                           if gate_at is None else gate_at[:, cols].float())
        for k, x in new.items():
            self.top[k][li, p][:, cols] = torch.cat([self.top[k][li, p][:, cols], x]).gather(0, i)

    def queue_top(self, li: int, p: int, ext: torch.Tensor, pos: torch.Tensor, gate_at: torch.Tensor | None,
                  every: int | None = None) -> None:
        """Buffer a batch's extremes and merge every ``every`` batches to amortize ``.nonzero()`` syncs."""
        if every is None:
            every = self.merge_every
        if every <= 1:
            self._merge_now(li, p, ext, pos.to(torch.int16), gate_at, self.ctx["doc"])
            return
        buf = self.pending_top.setdefault((li, p), [])
        buf.append((ext, pos.to(torch.int16), gate_at, self.ctx["doc"]))
        if len(buf) >= every:
            self.flush_top((li, p))

    def flush_top(self, key: tuple[int, int] | None = None) -> None:
        keys = [key] if key is not None else list(self.pending_top)
        for k in keys:
            buf = self.pending_top.get(k)
            if not buf:
                continue
            ext = torch.cat([x[0] for x in buf], 0)
            pos = torch.cat([x[1] for x in buf], 0)
            gate_at = None if buf[0][2] is None else torch.cat([x[2] for x in buf], 0)
            doc = torch.cat([x[3] for x in buf], 0)
            buf.clear()
            self._merge_now(k[0], k[1], ext, pos, gate_at, doc)

    def neuron(self, l: int, a: torch.Tensor) -> None:  # a: [B, T, f]
        li = self.nl[l]
        if self.mode == "first":
            x = a[:, self.first_pos].float()  # [B, f]
            if self.ctx["chat"]:
                self.extra["first_chat"][li] = x[0].cpu()
                return
            self.first(li, x)
            return
        if self.mode != "main":
            return
        m = self.ctx["n_mask"]
        all_full = self.ctx.get("all_full", False)
        T = a.shape[1]
        if all_full:
            xb = a[:, NEURON_FROM:].reshape(-1, a.shape[-1])  # [P, f], zero nonzero_cuda sync
        else:
            n_idx = self.ctx.get("n_idx")
            xb = a.reshape(-1, a.shape[-1]).index_select(0, n_idx) if n_idx is not None else a[m]
        if kernels.available() and xb.is_cuda and xb.dtype in (torch.bfloat16, torch.float16, torch.float32):
            kernels.stats_and_hist(xb, self.bins, self.edges, self.seg["sum"][li], self.seg["sumsq"][li], self.seg["count"][li])
        elif xb.is_mps and mps_kernels.available() and xb.dtype in (torch.bfloat16, torch.float16, torch.float32):
            mps_kernels.stats_and_hist(xb, self.bins, self.edges, self.seg["sum"][li], self.seg["sumsq"][li], self.seg["count"][li])
        else:
            for s in range(0, len(xb), CHUNK):
                xc = xb[s:s + CHUNK].float()
                self.seg["sum"][li] += xc.sum(0)
                self.seg["sumsq"][li] += xc.pow(2).sum(0)
            self.count(self.seg["count"][li], xb)
        gate = self.stash.pop(("gate", l), None) if self.has_gate else None  # [B, T, f]: the gate's pre-activation (None on ungated synthetic OV)
        if all_full and T > NEURON_FROM:
            a_v = a[:, NEURON_FROM:]
            for p, sign in enumerate(self.signs):
                if sign > 0:
                    ext, pos = a_v.max(1)
                else:
                    ext, pos = a_v.min(1)
                    ext = -ext
                pos = pos + NEURON_FROM
                gate_at = gate.gather(1, pos[:, None, :]).squeeze(1) if gate is not None else None
                self.queue_top(li, p, ext.float(), pos, gate_at)
        else:
            nm = ~m[..., None]
            for p, sign in enumerate(self.signs):
                if sign > 0:
                    ext, pos = a.masked_fill(nm, -torch.inf).max(1)
                else:
                    ext, pos = a.masked_fill(nm, torch.inf).min(1)
                    ext = -ext
                gate_at = gate.gather(1, pos[:, None, :]).squeeze(1) if gate is not None else None
                self.queue_top(li, p, ext.float(), pos, gate_at)

    def _sparse_rows(self, shape: tuple[int, ...]) -> torch.Tensor | None:
        """Row indices for ``experts.Tap``: precomputed valid positions in ``main``, empty in ``rep``/``skip``,
        all rows in ``first``."""
        if self.mode == "main":
            if self.ctx.get("all_full", False):
                B, T = shape
                if T <= NEURON_FROM:
                    return torch.empty(0, dtype=torch.long, device=self.dev)
                return (torch.arange(B, device=self.dev)[:, None] * T
                        + torch.arange(NEURON_FROM, T, device=self.dev)[None, :]).reshape(-1)
            n_idx = self.ctx.get("n_idx")
            return n_idx if n_idx is not None else self.ctx["n_mask"].flatten()
        if self.mode in ("rep", "skip"):
            return torch.empty(0, dtype=torch.long, device=self.dev)
        return None

    def sparse(self, l: int, r: experts.Routed, *, filtered: bool = False) -> None:
        """A sparse MLP's pass: its MLP neurons where the pass holds its layer, its experts where it collects the heads."""
        if l in self.nl:
            self.sparse_neuron(l, r, filtered=filtered)
        if self.heads:
            self.expert(l, r, filtered=filtered)

    def sparse_neuron(self, l: int, r: experts.Routed, *, filtered: bool = False) -> None:
        """``neuron`` for a sparse MLP's pass (``experts.Routed``): its routed pairs counted, summed and ranked where they
        are, every other valid position of a routed neuron in bin 0 (its activation, 0), the shared expert's neurons as a
        dense MLP's."""
        li, f, E, I = self.nl[l], self.f, self.E, self.I
        if self.mode == "first":
            T = self.first_pos + 1
            at = torch.arange(r.n, device=r.act.device) % T == self.first_pos
            if self.ctx["chat"]:
                self.extra["first_chat"][li] = r.dense(at)[0].cpu()
                return
            self.first(li, r.dense(at, float("nan")))
            return
        if self.mode != "main":
            return
        m = self.ctx["n_mask"]
        all_full = self.ctx.get("all_full", False)
        B, T = m.shape
        valid = m.flatten()
        if filtered:
            rows, act, gate, e = r.rows, r.act, r.gate, r.expert
        else:
            keep = valid[r.rows]
            rows, act, gate, e = r.rows[keep], r.act[keep], r.gate[keep], r.expert[keep]
        M = len(rows)
        if M > 0:
            self.seg["sum"][li, :E * I].view(E, I).index_add_(0, e, act)
            self.seg["sumsq"][li, :E * I].view(E, I).index_add_(0, e, act.pow(2))
            self.count_experts(self.seg["count"][li], act, e, I)
        cnt = self.seg["count"][li]
        routed_e = torch.bincount(e, minlength=E)
        cnt[0, 0, :E * I] += (valid.sum() - routed_e).repeat_interleave(I).to(cnt.dtype)  # the unrouted positions: 0
        sh = None if r.shared is None else r.shared.view(B, T, -1)
        if sh is not None:
            if all_full:
                sv = sh[:, NEURON_FROM:].reshape(-1, sh.shape[-1])
            else:
                n_idx = self.ctx.get("n_idx")
                sv = sh.reshape(-1, sh.shape[-1]).index_select(0, n_idx) if n_idx is not None else sh[m]
            if kernels.available() and sv.is_cuda and sv.dtype in (torch.bfloat16, torch.float16, torch.float32):
                scnt = torch.zeros(2, NB, sv.shape[1], dtype=cnt.dtype, device=sv.device)
                kernels.stats_and_hist(sv, self.bins, self.edges, self.seg["sum"][li, E * I:],
                                       self.seg["sumsq"][li, E * I:], scnt)
                cnt[:, :, E * I:] += scnt
            elif sv.is_mps and mps_kernels.available() and sv.dtype in (torch.bfloat16, torch.float16, torch.float32):
                scnt = torch.zeros(2, NB, sv.shape[1], dtype=cnt.dtype, device=sv.device)
                mps_kernels.stats_and_hist(sv, self.bins, self.edges, self.seg["sum"][li, E * I:],
                                           self.seg["sumsq"][li, E * I:], scnt)
                cnt[:, :, E * I:] += scnt
            else:
                for s in range(0, len(sv), CHUNK):
                    self.seg["sum"][li, E * I:] += sv[s:s + CHUNK].sum(0)
                    self.seg["sumsq"][li, E * I:] += sv[s:s + CHUNK].pow(2).sum(0)
                self.count_at(cnt, sv, (E * I + torch.arange(sv.shape[1], device=sv.device)).expand_as(sv))
        doc_row, t = rows // T, rows % T
        # each pole's extreme in each document, its position and gate there (zero [M, I] cols allocation, zero syncs)
        dev = act.device
        row_key = doc_row * E + e  # [M]
        rk = row_key[:, None].expand(-1, I)
        m_idx = torch.arange(M, dtype=torch.long, device=dev)[:, None]
        sh_gate = None if sh is None else r.shared_gate.view(B, T, -1)
        for p, sign in enumerate(self.signs):
            v = act if sign > 0 else -act
            ext_e = torch.full((B * E, I), -torch.inf, device=dev, dtype=act.dtype)
            if M > 0:
                ext_e.scatter_reduce_(0, rk, v, "amax")
                hit = v == ext_e[row_key]
                best_m = torch.full((B * E, I), -1, dtype=torch.long, device=dev)
                best_m.scatter_reduce_(0, rk, torch.where(hit, m_idx, -1), "amax")
                valid_m = best_m >= 0
                safe_m = best_m.clamp_min(0)
                pos_e = torch.where(valid_m, t[safe_m], 0)
                g_at_e = torch.where(valid_m, gate.gather(0, safe_m), 0.0)
            else:
                pos_e = torch.zeros((B * E, I), dtype=torch.long, device=dev)
                g_at_e = torch.zeros((B * E, I), dtype=act.dtype, device=dev)
            ext_e = ext_e.view(B, E * I)
            pos_e = pos_e.view(B, E * I)
            g_at_e = g_at_e.view(B, E * I)
            if sh is not None:
                if all_full and T > NEURON_FROM:
                    if sign > 0:
                        se, sp = sh[:, NEURON_FROM:].max(1)
                    else:
                        se, sp = sh[:, NEURON_FROM:].min(1)
                        se = -se
                    sp = sp + NEURON_FROM
                else:
                    se, sp = (sign * sh).masked_fill(~m[..., None], -torch.inf).max(1)  # [B, Is]
                sg = sh_gate.gather(1, sp[:, None]).squeeze(1)
                ext = torch.cat([ext_e, se], dim=1)
                pos = torch.cat([pos_e, sp], dim=1)
                g_at = torch.cat([g_at_e, sg], dim=1)
            else:
                ext, pos, g_at = ext_e, pos_e, g_at_e
            self.queue_top(li, p, ext, pos, g_at)

    def expert(self, l: int, r: experts.Routed, *, filtered: bool = False) -> None:
        """An expert's statistics, as a head's (``expert_tables``), at the positions the neurons count (from
        ``NEURON_FROM``): the norm of its output ``ρ · W_down,e (act(g) ⊙ u)``, 0 where the router doesn't choose it,
        summed and counted on the grid; its top documents by that norm, with the position, the routing weight and (the top
        ``TYPICAL``) the output there; and the routing's sums (positions, weights, RelP's factors)."""
        if self.mode != "main":
            return
        m = self.ctx["n_mask"]
        B, T = m.shape
        E, I, valid = self.E, self.I, m.flatten()
        if filtered:
            rows, e, w, act, gate = r.rows, r.expert, r.weight, r.act, r.gate
        else:
            keep = valid[r.rows]
            rows, e, w, act, gate = r.rows[keep], r.expert[keep], r.weight[keep], r.act[keep], r.gate[keep]
        mlp = self.layers[l].mlp
        norm = experts.outputs(mlp, e, act, norms=True)
        routed_e = torch.bincount(e, minlength=E)
        self.seg["e_n"][l] += routed_e.to(torch.int32)
        self.seg["e_w"][l].index_add_(0, e, w)
        M = len(norm)
        if M > 0:
            cg, cu = experts.factor_values(gate, act, w, mlp.experts.act_fn)
            self.seg["e_cg"][l].view(E, I).index_add_(0, e, cg)
            self.seg["e_cu"][l].view(E, I).index_add_(0, e, cu)
            self.seg["e_sum"][l].index_add_(0, e, norm)
            self.seg["e_sumsq"][l].index_add_(0, e, norm.pow(2))
            cnt = self.seg["e_count"][l]  # [NB, E]
            b = torch.bucketize(norm, self.edges, out_int32=True)
            cnt.view(-1).index_add_(0, b * E + e.int(), torch.ones_like(b))
        else:
            cnt = self.seg["e_count"][l]
        cnt[0] += (valid.sum() - routed_e).to(cnt.dtype)  # the positions it isn't chosen at: 0
        # each document's extreme per expert, its position, routing weight and pair (zero syncs)
        dev = norm.device
        ev = torch.full((B * E,), -torch.inf, device=dev)
        pair = torch.full((B * E,), -1, dtype=torch.long, device=dev)
        if M > 0:
            key = (rows // T) * E + e
            ev.scatter_reduce_(0, key, norm, "amax")
            m_idx = torch.arange(M, dtype=torch.long, device=dev)
            pair.scatter_reduce_(0, key, torch.where(norm == ev[key], m_idx, -1), "amax")
            valid_p = pair >= 0
            safe_p = pair.clamp_min(0)
            epos = torch.where(valid_p, (rows[safe_p] % T).to(torch.int16), torch.zeros(1, dtype=torch.int16, device=dev))
            ew = torch.where(valid_p, w[safe_p], 0.0)
        else:
            epos = torch.zeros(B * E, dtype=torch.int16, device=dev)
            ew = torch.zeros(B * E, device=dev)
        ev, pair, epos, ew = (x.view(B, E).T for x in (ev, pair, epos, ew))  # [E, B]
        sel = torch.cat([self.top["e_val"][l], ev], 1).topk(TOP, dim=1).indices
        for k, new in (("e_val", ev), ("e_doc", self.ctx["doc"][None, :].expand(E, -1)), ("e_pos", epos), ("e_weight", ew)):
            self.top[k][l] = torch.cat([self.top[k][l], new.to(self.top[k].dtype)], 1).gather(1, sel)
        # the outputs at the top TYPICAL: keep compact pre-projection act [E, TYPICAL, I] on GPU (0 syncs) and project
        # once at checkpoint/finalize, falling back to changed-row CPU updates when tight VRAM or resuming legacy state
        s = sel[:, :TYPICAL]
        new = s >= TOP
        p = pair.gather(1, (s - TOP).clamp_min(0)).masked_fill(~new, -1)
        e_act = getattr(self, "_e_act", None)
        if e_act is not None and e_act[l] is not None:
            act_l = e_act[l]
            out_act = act_l.gather(1, s.clamp_max(TYPICAL - 1)[..., None].expand(-1, -1, I))
            if M > 0:
                has_p = p >= 0
                new_act = act[p.clamp_min(0)].to(act_l.dtype)
                out_act = torch.where(has_p[..., None], new_act, out_act.masked_fill(new[..., None], 0))
            else:
                out_act = out_act.masked_fill(new[..., None], 0)
            e_act[l] = out_act
        else:
            sp_cpu = torch.stack([s, p], 0).cpu()
            s_cpu, p_cpu = sp_cpu[0], sp_cpu[1]
            changed = (s_cpu != torch.arange(TYPICAL)).any(1)
            if changed.any():
                ch_e = changed.nonzero(as_tuple=False).squeeze(1)
                s_ch, p_ch = s_cpu[ch_e], p_cpu[ch_e]
                new_ch = s_ch >= TOP
                out_ch = self.top["e_out"][l, ch_e].gather(
                    1, s_ch.clamp_max(TYPICAL - 1)[..., None].expand(-1, -1, self.d)
                )
                if new_ch.any():
                    out_ch = out_ch.masked_fill(new_ch[..., None], 0)
                    if M > 0:
                        has_p = p_ch >= 0
                        if has_p.any():
                            ei, ki = has_p.nonzero(as_tuple=True)
                            p_sel = p_ch[ei, ki].to(dev)
                            out_ch[ei, ki] = experts.outputs(mlp, e[p_sel], act[p_sel]).half().cpu()
                self.top["e_out"][l, ch_e] = out_ch

    def no_input_norm(self, x: torch.Tensor) -> None:
        if self.mode == "main":
            self.ctx["inv_rho"] = torch.ones(x.shape[:2], device=x.device)

    def input_norm(self, l: int, x: torch.Tensor, eps: float) -> None:
        if self.mode == "main":
            x = x.float()
            if geometry.centred(MODEL):
                x = x - x.mean(-1, keepdim=True)
            self.ctx["inv_rho"] = r = torch.rsqrt(x.pow(2).mean(-1) + eps)  # [B, T]
            if self.dn:  # the sums of its true derivative r I − r³ x xᵀ / d, at the queries' positions
                w = r * self.ctx["qv"]
                self.seg["in_r"][l] += w.sum()
                xf = x.flatten(0, 1)
                self.seg["in_m"][l] += (xf * (r.pow(2) * w).flatten()[:, None]).T @ xf

    def query(self, l: int, q_out: torch.Tensor, fused: bool = True) -> None:
        """The mean query without q/k norms (GPT-NeoX's fused QKV or Daughter's separate ``q_proj``, before RoPE),
        as ``qk_norm`` takes it after the q norm."""
        if self.mode != "main":
            return
        B, T = q_out.shape[:2]
        H = self.geo[l].q_heads
        q = (q_out.view(B, T, H, 3, -1)[..., 0, :] if fused else q_out.view(B, T, H, -1)).float()
        self.seg["q"][l, :H, :q.shape[-1]] += (q * self.ctx["qv"][..., None, None]).sum((0, 1))

    def qk_norm(self, l: int, side: str, x: torch.Tensor, out: torch.Tensor, eps: float) -> None:
        """A q/k norm's sums per head: over each head (``[B, T, heads, hd]``), or over the whole projection (OLMo's,
        ``[B, T, heads·hd]``: one rsqrt a position, the heads' blocks of its derivative; ``08_reads.py`` divides by the
        width the norm spans)."""
        if self.mode != "main":
            return
        x = x.float()  # before the norm
        if x.dim() == 3:  # over the whole projection
            g = self.geo[l]
            nh = g.q_heads if side == "q" else g.kv_heads
            r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps).expand(*x.shape[:2], nh)
            x, out = x.view(*x.shape[:2], nh, -1), out.view(*x.shape[:2], nh, -1)
        else:
            r = torch.rsqrt(x.pow(2).mean(-1) + eps)
        nh, hd = x.shape[-2:]  # this layer's heads and head size, the leading block of the buffers
        valid = self.ctx["qv"] if side == "q" else self.ctx["kv"]  # v: the values, at the keys
        w = (valid * self.ctx["inv_rho"])[..., None]  # positions, times the input norm's scaling
        self.seg[f"{side}_r"][l, :nh] += (r * w).sum((0, 1))
        xt = x.permute(2, 0, 1, 3).reshape(nh, -1, hd)
        rw = (r.pow(3) * w).permute(2, 0, 1).reshape(nh, -1, 1)
        self.seg[f"{side}_m"][l, :nh, :hd, :hd] += torch.bmm((xt * rw).mT, xt)
        if side == "q":
            self.seg["q"][l, :nh, :hd] += (out.float() * valid[..., None, None]).sum((0, 1))

    def out_gate(self, l: int, gate: torch.Tensor) -> None:
        """Gated attention's output gate (``ov_neurons.gate_of``: Qwen3.5's from ``q_proj``'s rows, Olmicro's from its own
        projection): ``σ(gate)`` per channel, summed over the queries, the factor the OV reads take on a head's output."""
        if self.mode != "main":
            return
        g = self.geo[l]
        gate = gate.view(*gate.shape[:2], g.q_heads, g.head_dim).float()
        self.seg["og"][l, :g.q_heads, :g.head_dim] += (torch.sigmoid(gate) * self.ctx["qv"][..., None, None]).sum((0, 1))

    def delta(self, l: int, la, x: torch.Tensor, out: torch.Tensor) -> None:
        """A Gated DeltaNet layer (its input ``x`` ``[B, T, d]``, its output ``out``, which a post-norm's scale reads):
        its mixing matrix ``A`` (``o = A v``, ``layers.delta_pattern``) as the attention statistics' pattern, ``|A|``
        with each row at unit sum (a position's share of what its output mixes, from each earlier position's value); the
        sums of its L2 norms' true derivative as ``qk_norm``'s (an L2 norm spans width 1: ``r I − r³ x xᵀ``,
        ``r = 1/‖x‖``), the queries' per value head, the keys' per key head; the SiLU's factor ``σ(c)`` per convolution
        channel (the identity rule's, at the queries for the query channels, at the keys for the rest); and the output's
        gate, the output norm's scale and rsqrt times ``silu(z)``, per channel."""
        if self.mode not in ("main", "rep"):
            return
        if self.mode == "main" and self.shared_dn is not None and (l, "qk") in self.publish_dn:
            p, qk_prep = _delta_pattern_and_qk_prep(la, x)
            self.shared_dn[(l, "qk")] = qk_prep
        else:
            p = delta_pattern(la, x, need_gate=(self.mode == "main"))
        if self.mode == "main":
            g, qv, kv, inv = self.geo[l], self.ctx["qv"], self.ctx["kv"], self.ctx["inv_rho"]
            hv, hk, dk = g.q_heads, g.kv_heads, g.kd
            rq_k = {}
            for side, x0, valid in (("q", p.q0, qv), ("k", p.k0, kv)):
                r = torch.rsqrt(x0.pow(2).sum(-1) + 1e-6)  # [B, T, Hk]: layers._l2's
                rq_k[side] = r
                w = (valid * inv)[..., None]
                xt = x0.permute(2, 0, 1, 3).reshape(hk, -1, dk)
                rw = (r.pow(3) * w).permute(2, 0, 1).reshape(hk, -1, 1)
                rs, ms = (r * w).sum((0, 1)), torch.bmm((xt * rw).mT, xt)
                if side == "q":  # per value head, as each reads its key head's query
                    rs, ms = rs.repeat_interleave(hv // hk), ms.repeat_interleave(hv // hk, 0)
                    mean = (x0 * (r * dk ** -0.5 * valid[..., None])[..., None]).sum((0, 1))
                    self.seg["q"][l, :hv, :dk] += mean.repeat_interleave(hv // hk, 0)
                nh = len(rs)
                self.seg[f"{side}_r"][l, :nh] += rs
                self.seg[f"{side}_m"][l, :nh, :dk, :dk] += ms
            s, kd = torch.sigmoid(p.c), la.key_dim
            self.seg["sig"][l, :kd] += (s[..., :kd] * qv[..., None]).sum((0, 1))
            self.seg["sig"][l, kd:s.shape[-1]] += (s[..., kd:] * kv[..., None]).sum((0, 1))
            self.seg["og"][l, :hv, :g.head_dim] += (p.gate * qv[..., None, None]).sum((0, 1))
            # Head-level sign orientation of A (for W_O) and q·k (for W_Q), weighted by |A| on non-sink valid pairs.
            pair_valid = qv[:, None, :, None] * kv[:, None, None, :]
            self.seg["a_sign"][l, :hv] += (p.A * pair_valid).sum((0, 2, 3))
            qh_raw = p.q0 * rq_k["q"][..., None]
            kh_raw = p.k0 * rq_k["k"][..., None]
            if self.shared_dn is not None and self.publish_dn:
                if (l, "q") in self.publish_dn:
                    self.shared_dn[(l, "q")] = qh_raw.reshape(x.shape[0], x.shape[1], -1)
                if (l, "k") in self.publish_dn:
                    self.shared_dn[(l, "k")] = kh_raw.reshape(x.shape[0], x.shape[1], -1)
            qh = qh_raw.transpose(1, 2)
            if getattr(la, "qk_bilinear", None) is not None:
                qh = torch.matmul(qh, la.qk_bilinear.float())
            kh = kh_raw.transpose(1, 2)
            qk_s = (qh @ kh.mT).sign().repeat_interleave(hv // hk, 1)
            self.seg["qk_sign"][l, :hv] += (qk_s * p.A.abs() * pair_valid).sum((0, 2, 3))
        a = p.A.abs()
        self.attention(l, a / a.sum(-1, keepdim=True).clamp_min(1e-30), out, inplace_a=True)

    def _head_out(self, l: int, zh_sel: torch.Tensor) -> torch.Tensor:
        """Per-head residual writes ``[H, B, d]`` in fp32 matching ``projections.head_write(layer)``, computed directly
        from the model's output-projection weight without retaining a permanent fp32 copy of ``W_O``."""
        H, hd = self.geo[l].q_heads, self.geo[l].head_dim
        w = self.wo_mod[l].weight.view(self.d, H, hd)
        o = torch.bmm(zh_sel.transpose(0, 1).to(w.dtype), w.permute(1, 2, 0)).float()
        if self.wo_centred[l]:
            o = o - o.mean(-1, keepdim=True)
        scale = self.wo_scale[l]
        if scale is not None:
            o = o * scale
        return o

    def attention(self, l: int, a: torch.Tensor, attn_out: torch.Tensor | None, *, inplace_a: bool = False) -> None:  # a: [B, H, T, T]
        H = self.geo[l].q_heads  # this layer's heads, the leading block of the grid's
        if self.mode == "rep":
            o = self.first_pos  # <bos> first, for Gemma
            t2 = torch.arange(o + REP_LEN, o + 2 * REP_LEN - 1, device=a.device)  # the second copy, with a successor
            self.extra["induction"][l, :H] += a[:, :, t2, t2 - REP_LEN + 1].float().mean(-1).sum(0).cpu()
            self.extra["duplicate"][l, :H] += a[:, :, t2, t2 - REP_LEN].float().mean(-1).sum(0).cpu()
            return
        if self.mode != "main":
            return
        z = self.stash.pop(l)  # [B, T, H·hd]
        B, T = z.shape[:2]
        hd = self.geo[l].head_dim
        hm = self.ctx["h_mask"]
        all_full = self.ctx.get("all_full", False)
        zh = z.view(B, T, H, hd).float()
        scale = projections.attn_scale(self.layers[l], attn_out)  # Gemma 4: the post-attention norm's scale
        if scale is not None:
            zh = zh * scale[..., None, None]
        zh_bmm = zh.permute(2, 0, 1, 3).reshape(H, B * T, hd)
        norm = (torch.bmm(zh_bmm, self.gram[l]) * zh_bmm).sum(-1).clamp_min(0).sqrt().view(H, B, T).permute(1, 2, 0)
        if all_full:
            nv = norm[:, HEAD_FROM:].reshape(-1, H)
        else:
            h_idx = self.ctx.get("h_idx")
            nv = norm.reshape(-1, H).index_select(0, h_idx) if h_idx is not None else norm[hm]
        self.seg["h_sum"][l, :H] += nv.sum(0)
        self.seg["h_sumsq"][l, :H] += nv.pow(2).sum(0)
        if len(nv):
            b = torch.bucketize(nv, self.edges, out_int32=True)
            hcnt = self.seg["h_count"][l]
            idx = (b * self.H + torch.arange(H, device=nv.device, dtype=torch.int32)).reshape(-1)
            hcnt.view(-1).add_(torch.bincount(idx, minlength=NB * self.H).to(hcnt.dtype))
            if H < self.H:
                hcnt[0, H:] += len(nv)
        if all_full and T > HEAD_FROM:
            v, t = norm[:, HEAD_FROM:].max(1)
            t = t + HEAD_FROM
        else:
            v, t = norm.masked_fill(~hm[..., None], -torch.inf).max(1)  # [B, H]
        bi, hi = torch.arange(B, device=a.device)[:, None], torch.arange(H, device=a.device)[None, :]
        rows = a[bi, hi, t].float()  # [B, H, T]: the attention rows there
        rows[..., 0] = -1.0
        src = rows.argmax(-1)
        vals = torch.cat([self.top["h_val"][l, :H], v.T], 1)  # [H, K + B]
        keep = vals.topk(TOP, dim=1).indices
        for k, new in (("h_val", v.T), ("h_doc", self.ctx["doc"][None, :].expand(H, -1)), ("h_pos", t.T.to(torch.int16)),
                       ("h_src", src.T.to(torch.int16))):
            self.top[k][l, :H] = torch.cat([self.top[k][l, :H], new], 1).gather(1, keep)
        h_zh = getattr(self, "_h_zh", None)
        if h_zh is not None:
            zh_new = zh[bi, t, hi].transpose(0, 1).to(h_zh[l].dtype)  # [H, B, hd]
            h_zh[l] = torch.cat([h_zh[l], zh_new], 1).gather(1, keep[..., None].expand(-1, -1, hd))
        else:
            keep_cpu = keep.cpu()
            changed = (keep_cpu != torch.arange(TOP)).any(1)
            if changed.any():
                ch_h = changed.nonzero(as_tuple=False).squeeze(1)
                if (keep_cpu >= TOP).any():
                    o = self._head_out(l, zh[bi, t, hi]).half().cpu()
                    cand_ch = torch.cat([self.top["h_out"][l, ch_h], o[ch_h]], 1)
                    self.top["h_out"][l, ch_h] = cand_ch.gather(1, keep_cpu[ch_h, :, None].expand(-1, -1, self.d))
                else:
                    self.top["h_out"][l, ch_h] = self.top["h_out"][l, ch_h].gather(
                        1, keep_cpu[ch_h, :, None].expand(-1, -1, self.d)
                    )
        qv, kv = self.ctx["qv"], self.ctx["kv"]  # [B, T] float
        af = a if (inplace_a and a.dtype == torch.float32) else a.to(torch.float32, copy=True)
        self.seg["sink"][l, :H] += (af[..., 0] * qv[:, None]).sum((0, 2))
        self.seg["self"][l, :H] += (af.diagonal(dim1=2, dim2=3) * qv[:, None]).sum((0, 2))
        self.seg["prev"][l, :H] += (af.diagonal(-1, dim1=2, dim2=3) * qv[:, None, 1:]).sum((0, 2))
        # Without the sink: divided by the rest's sum as stored, not 1 − a₀, which bf16 rounds to 0 for sink heads.
        rest = af[..., 1:].sum(-1, keepdim=True).clamp_min(1e-30)
        af.div_(rest)
        af.mul_(qv[:, None, :, None])
        af.mul_(kv[:, None, None, :])
        ar = torch.arange(T, device=a.device, dtype=torch.float32)
        recv = (ar[None, None, None, :] @ af).squeeze(2)  # [B, H, T]: per key, times t keys (avoids [B,H,T,T] temp)
        self.seg["recv"][l, :H].index_add_(1, self.ctx["ids"].flatten(), recv.transpose(0, 1).reshape(H, -1))
        self.seg["offset"][l, :H, :T].index_add_(1, self.ctx["delta"][:T, :T].flatten(), af.sum(0).reshape(H, -1))

    def hooks(self, model) -> list:
        if self.site == "ov":
            return [h for l, layer in enumerate(model.layers) if l in self.nl for h in self.ov_hooks(l, layer)]
        if self.site == "qk":
            return [self.qk_hooks(l, layer) for l, layer in enumerate(model.layers) if l in self.nl]
        if self.site in ("k", "q"):
            return [self.kq_hook(l, layer) for l, layer in enumerate(model.layers) if l in self.nl]
        hs = []
        for l, layer in enumerate(model.layers):
            p = anatomy.parts(layer)
            if p.sparse and (l in self.nl or self.heads):  # its MLP neurons, and its experts with the heads
                if self.heads:
                    experts.check_outputs(layer)
                hs += experts.Tap(
                    layer.mlp,
                    lambda r, l=l: self.sparse(l, r, filtered=(self.mode == "main")),
                    rows=self._sparse_rows,
                ).hooks
            elif l in self.nl:
                hs += self.mlp_hooks(l, layer, p)
            hs += self.mixer_hooks(l, layer, p) if self.heads else []
        return hs

    def mlp_hooks(self, l: int, layer, p) -> list:
        """A dense MLP's MLP neurons' activations (the down projection's input) and the gate's pre-activation."""
        gate, down = anatomy.module(layer, p.gate), anatomy.module(layer, p.down)
        return [gate.register_forward_hook(lambda m, x, out, l=l: self.stash.__setitem__(("gate", l), out) if self.mode == "main" else None),
                down.register_forward_pre_hook(lambda m, x, l=l: self.neuron(l, x[0]))]

    def ov_hooks(self, l: int, layer) -> list:
        """The OV neurons' activations (the output projection's input, projected through the fitted basis when ungated)
        and their gates' pre-activations (for gated mixers), a layer narrower than the grid (``ov_neurons.width``)
        padded with zeros, which its tables leave out."""
        g, pad = self.geo[l], self.f - ov_neurons.width(MODEL, l)
        grid = (lambda x: x) if not pad else (lambda x: torch.nn.functional.pad(x, (0, pad)))
        if ov_neurons.fitted(MODEL, l):
            b = ov_neurons.basis(MODEL, l, self.dev)
            nh, hd = b["W"].shape[:2]
            live_m = b["live"].view(nh, hd).to(self.dev, torch.float32)
            W_live = b["W"] * live_m[:, :, None]
            Wt = W_live.mT.contiguous()
            bias = (-torch.einsum("hcd,hd->hc", W_live, b["mu"])).reshape(1, 1, -1)

            def run_ov(m, x):
                if self.mode not in ("main", "first"):
                    return
                B, T = x[0].shape[:2]
                yf = x[0].reshape(B * T, nh, hd).float().transpose(0, 1)
                a = torch.bmm(yf, Wt).transpose(0, 1).reshape(B, T, nh * hd) + bias
                self.neuron(l, grid(a))
            return [anatomy.module(layer, anatomy.parts(layer).out).register_forward_pre_hook(run_ov)]
        stash = lambda m, x, out, l=l: self.stash.__setitem__(  # noqa: E731
            ("gate", l), grid(ov_neurons.gate_of(out, g))) if self.mode == "main" else None
        return [ov_neurons.gate_module(layer, g).register_forward_hook(stash),
                anatomy.module(layer, anatomy.parts(layer).out).register_forward_pre_hook(
                    lambda m, x, l=l: self.neuron(l, grid(x[0])))]

    def qk_hooks(self, l: int, layer):
        """The QK neurons' two sides from the mixer's input: for DeltaNet, ``qk_neurons.sides`` (the delta rule run
        exactly in fp32); for plain TGA, ``qk_neurons.tga_sides`` (``k̂`` and ``q̂`` after ``QK-SiLU`` and q/k norms).
        Each padded to the grid's width ``W`` (``qk_neurons.width``), the key sides then the query sides."""
        W = self.f // 2
        pad = W - qk_neurons.width(MODEL, l)
        grid = (lambda x: x) if not pad else (lambda x: torch.nn.functional.pad(x, (0, pad)))
        is_dn = anatomy.parts(layer).deltanet

        def run(m, args, kwargs, out):
            prep = self.shared_dn.pop((l, "qk"), None) if (is_dn and self.shared_dn is not None) else None
            if self.mode not in ("main", "first"):
                return
            if is_dn:
                if self.mode == "main" and prep is not None:
                    s = _qk_sides_from_prep(prep)
                else:
                    s = qk_neurons.sides(m, kwargs.get("hidden_states", args[0] if args else None))
            else:
                s = qk_neurons.tga_sides(m, kwargs.get("hidden_states", args[0] if args else None))
            if self.mode == "main":
                self.stash["gate", l] = torch.cat([grid(s["beta"]), grid(s["qc"])], -1)
            self.neuron(l, torch.cat([grid(s["key"]), grid(s["read"])], -1))
        return anatomy.module(layer, anatomy.parts(layer).mixer).register_forward_hook(run, with_kwargs=True)

    def kq_hook(self, l: int, layer):
        """The K or Q neurons' activations: for softmax layers, from the key or query norm's output (pre-RoPE) in its
        basis (``kq_neurons.basis``); for bilinear GDN layers, directly from causal conv + SiLU + L2 norm."""
        pad = self.f - kq_neurons.width(MODEL, self.site, l)
        if self.geo[l].deltanet:
            def run_dn(m, args, kwargs, out):
                if self.mode not in ("main", "first"):
                    return
                a = self.shared_dn.pop((l, self.site), None) if (self.mode == "main" and self.shared_dn is not None) else None
                if a is None:
                    x = kwargs.get("hidden_states", args[0] if args else None)
                    a = kq_neurons.bgdn_side_acts(m, x, self.site)
                a = torch.nn.functional.pad(a, (0, pad)) if pad else a
                self.neuron(l, a)
            return anatomy.module(layer, anatomy.parts(layer).mixer).register_forward_hook(run_dn, with_kwargs=True)
        at = attention(layer)
        if kq_neurons.natural(MODEL, l):
            hd = self.geo[l].kd
            mod, extract = kq_neurons.side_hook_target(at, self.site, hd)

            def run_nat(m, x, out):
                if self.mode not in ("main", "first"):
                    return
                z = extract(out)
                a = z.reshape(z.shape[0], z.shape[1], -1).float()
                a = torch.nn.functional.pad(a, (0, pad)) if pad else a
                self.neuron(l, a)
            return mod.register_forward_hook(run_nat)
        b = kq_neurons.basis(MODEL, l, self.dev)[self.site]
        nh, hd = b["W"].shape[:2]
        live_m = b["live"].view(nh, hd).to(self.dev, torch.float32)
        W_live = b["W"] * live_m[:, :, None]
        Wt = W_live.mT.contiguous()  # [H, hd, hd]
        bias = (-torch.einsum("hcd,hd->hc", W_live, b["mu"])).reshape(1, 1, -1)  # [1, 1, H*hd]
        mod, extract = kq_neurons.side_hook_target(at, self.site, hd)

        def run(m, x, out):
            if self.mode not in ("main", "first"):
                return
            z = extract(out)
            B, T = z.shape[:2]
            yf = z.reshape(B * T, nh, hd).float().transpose(0, 1)  # [H, B*T, hd]
            a = torch.bmm(yf, Wt).transpose(0, 1).reshape(B, T, nh * hd) + bias
            a = torch.nn.functional.pad(a, (0, pad)) if pad else a
            self.neuron(l, a)
        return mod.register_forward_hook(run)

    def mixer_hooks(self, l: int, layer, p) -> list:
        """The heads' outputs (the output projection's input), the input norm's scaling, the q/k norms' sums, an output
        gate's factor and the attention pattern (a DeltaNet's: ``delta``)."""
        n1 = anatomy.module(layer, p.n1)
        if n1 is not None:
            hs = [n1.register_forward_pre_hook(lambda m, x, l=l: self.input_norm(l, x[0], norm_eps(m)))]
        else:  # the heads read the residual itself (OLMo 2 and 3): no input norm's scaling
            hs = [layer.register_forward_pre_hook(lambda m, x, kw: self.no_input_norm(x[0] if x else kw["hidden_states"]),
                                                  with_kwargs=True)]
        hs.append(anatomy.module(layer, p.out).register_forward_pre_hook(
            lambda m, x, l=l: self.stash.__setitem__(l, x[0]) if self.mode == "main" else None))
        if p.deltanet:  # after the output projection has run: the hook sees the mixer's input and the heads' outputs
            hs.append(anatomy.module(layer, p.mixer).register_forward_hook(
                lambda m, x, kw, out, l=l: self.delta(l, m, x[0] if x else kw["hidden_states"],
                                                      out[0] if isinstance(out, tuple) else out), with_kwargs=True))
            return hs
        at = attention(layer)
        if self.geo[l].gated:
            g = self.geo[l]
            hs.append(ov_neurons.gate_module(layer, g).register_forward_hook(
                lambda m, x, out, l=l, g=g: self.out_gate(l, ov_neurons.gate_of(out, g))))
        if self.geo[l].qk_silu:
            g = self.geo[l]
            nq, nk = g.q_heads * g.head_dim, g.kv_heads * g.head_dim

            def _qk_sig_q(m, x, out, l=l, nq=nq):
                if self.mode == "main":
                    self.seg["sig"][l, :nq] += (torch.sigmoid(out.float()) * self.ctx["qv"][..., None]).sum((0, 1))

            def _qk_sig_k(m, x, out, l=l, nq=nq, nk=nk):
                if self.mode == "main":
                    self.seg["sig"][l, nq:nq + nk] += (torch.sigmoid(out.float()) * self.ctx["kv"][..., None]).sum((0, 1))

            hs.append(at.q_proj.register_forward_hook(_qk_sig_q))
            hs.append(at.k_proj.register_forward_hook(_qk_sig_k))
        if hasattr(at, "query_key_value"):  # no q/k norms (fused QKV: GPT-NeoX)
            hs.append(at.query_key_value.register_forward_hook(lambda m, x, out, l=l: self.query(l, out, fused=True)))
        elif getattr(at, "q_norm", None) is None:  # no q/k norms (separate q_proj: Daughter)
            hs.append(at.q_proj.register_forward_hook(lambda m, x, out, l=l: self.query(l, out, fused=False)))
        else:
            for side, norm in (("q", at.q_norm), ("k", at.k_norm)) + ((("v", at.v_norm),) if hasattr(at, "v_norm") else ()):
                hs.append(norm.register_forward_hook(
                    lambda m, x, out, l=l, side=side: self.qk_norm(l, side, x[0], out, norm_eps(m))))
        hs.append(at.register_forward_hook(lambda m, x, out, l=l: self.attention(l, out[1], out[0])))
        return hs

    def batch(self, ids: torch.Tensor, mask: torch.Tensor, docs: torch.Tensor, *,
              all_full: bool | None = None, n_idx: torch.Tensor | None = None,
              h_idx: torch.Tensor | None = None) -> None:
        """Per-batch context: masks, token ids, precomputed non-blocking flat indices, and the key-token pair counts
        for ``recv``."""
        dev, T = self.dev, ids.shape[1]
        ar = torch.arange(T, device=dev)
        real = mask.bool()
        n_mask = real & (ar >= NEURON_FROM)
        h_mask = real & (ar >= HEAD_FROM)
        if all_full is None:
            all_full = bool(mask.all())
        if not all_full:
            if n_idx is None:
                n_idx = n_mask.reshape(-1).nonzero(as_tuple=False).squeeze(1)
            if h_idx is None:
                h_idx = h_mask.reshape(-1).nonzero(as_tuple=False).squeeze(1)
        self.ctx.update(ids=ids, doc=docs, n_mask=n_mask, h_mask=h_mask,
                        all_full=all_full, n_idx=n_idx, h_idx=h_idx,
                        qv=h_mask.float(), kv=(real & (ar >= 1)).float())
        self.seg["n"] += self.ctx["n_mask"].sum().to(torch.int32)
        if not self.heads:
            return
        if "delta" not in self.ctx:
            ad = torch.arange(SEQ, device=dev)
            self.ctx["delta"] = (ad[:, None] - ad[None, :]).clamp_min(0)
        pairs = self.ctx["qv"].flip(1).cumsum(1).flip(1) * self.ctx["kv"]  # queries at or after each key
        self.seg["pairs"].index_add_(0, ids.flatten(), pairs.flatten())
        self.seg["occ"].index_add_(0, ids.flatten(), (pairs > 0).float().flatten())
        self.seg["n_q"] += self.ctx["qv"].sum()
        self.seg["n_k"] += self.ctx["kv"].sum()
        self.seg["h_n"] += self.ctx["h_mask"].sum().to(torch.int32)


def plan_batches(slice_of: list[int], lengths: list[int], batch_docs: int) -> list[tuple[int, list[int]]]:
    """Batches of document indices within each slice, sorted by length to minimize padding waste.
    Returns ``(slice_id, [doc_idx, ...])``; document ids and ``docs.parquet`` order stay unchanged."""
    out = []
    start = 0
    while start < len(slice_of):
        end = start
        s = slice_of[start]
        while end < len(slice_of) and slice_of[end] == s:
            end += 1
        order = sorted(range(start, end), key=lambda idx: lengths[idx], reverse=True)
        for i in range(0, len(order), batch_docs):
            out.append((s, order[i:i + batch_docs]))
        start = end
    return out


class _Stop(Exception):
    """Raised past the last layer a group without the heads reads (``--layers``), to end the pass there."""


def neuron_layers(saved: dict) -> list[int]:
    """The layers whose units a saved pass holds (``--layers``; all by default; an attention pass's gated layers)."""
    if "unit_layers" in saved["meta"]:
        return saved["meta"]["unit_layers"]
    lo, hi = saved["meta"].get("layers", (0, saved["state"]["top"]["val"].shape[0] - 1))
    return list(range(lo, hi + 1))


def site_path(path, site: str, lo: int = 0, hi: int | None = None, n_layers: int | None = None):
    """Where an OV or QK neuron pass's state saves, beside the pass from layer 0's (``<model>-ov.pt``,
    ``<model>-qk.pt``), with ``-L<lo>-<hi>`` when restricted to a layer subset."""
    suf = "" if (n_layers is None or (lo, hi) == (0, n_layers - 1)) else f"-L{lo}-{hi}"
    return path.with_name(f"{path.stem}-{site}{suf}.pt")


def group_path(lo: int, hi: int, n_layers: int):
    """Where a pass over the MLP neurons of layers ``lo..hi`` saves: the catalog's activations file (``acts_path``) for
    the group from layer 0, which holds the heads; ``<model>-L<lo>-<hi>.pt`` beside it for the others."""
    return ACTS if lo == 0 else ACTS.with_name(f"{ACTS.stem}-L{lo}-{hi}.pt")


SITES = ("mlp", "ov", "qk", "k", "q")


def collect(args, docs: list) -> dict[str, dict]:
    """The pass (``--site``, comma-separated: ``mlp`` and, from layer 0, the heads; ``ov``, a gated mixer's OV neurons;
    ``qk``, a DeltaNet's QK neurons; ``k``, ``q``, a softmax attention's K or Q neurons — multiple sites share one
    loaded model and one forward pass, each saving its own state file), resumed from its saved state; returns
    ``{site: saved}`` when done."""
    device = args.device
    tok = tokenizer()
    L = registry.text_config(MODEL).num_hidden_layers
    lo, hi = (0, L - 1) if args.layers is None else map(int, args.layers.split("-"))
    mlp_arg = getattr(args, "mlp_layers", None)
    mlp_lo, mlp_hi = (lo, hi) if mlp_arg is None else map(int, mlp_arg.split("-"))
    sites = args.site.split(",")
    for s in sites:
        if s not in SITES:
            raise SystemExit(f"unknown --site {s!r} (expected comma-separated values from {SITES})")
    unit_layers = {"mlp": lambda: range(L), "ov": lambda: ov_neurons.layers(MODEL), "qk": lambda: qk_neurons.layers(MODEL),
                   "k": lambda: kq_neurons.layers(MODEL), "q": lambda: kq_neurons.layers(MODEL)}
    rows = [r for _, _, r in docs]
    slice_of = [s for s, _, _ in docs]
    specs = {}
    site_bounds = {}
    for site in sites:
        s_lo, s_hi = (mlp_lo, mlp_hi) if site == "mlp" else (lo, hi)
        layers = [l for l in unit_layers[site]() if s_lo <= l <= s_hi]
        if not layers:
            raise SystemExit(
                f"{MODEL} has no {'gated mixer or fitted OV basis' if site == 'ov' else 'Gated DeltaNet' if site == 'qk' else 'natural bilinear/TGA attention or fitted K/Q basis'}: "
                f"no {site.upper()} neurons"
            )
        path = group_path(s_lo, s_hi, L) if site == "mlp" else site_path(ACTS, site, s_lo, s_hi, L)
        specs[site] = (layers, path, s_lo == 0 and site == "mlp")
        site_bounds[site] = (s_lo, s_hi)
    # Short-circuit sites already finished on disk (checking layers/unit_layers/seq_len too).
    done_saved: dict[str, dict] = {}
    pending = []
    need_eager = False
    for site in sites:
        layers, path, heads = specs[site]
        s_lo, s_hi = site_bounds[site]
        if path.exists():
            saved = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
            sm = saved.get("meta", {})
            same_layers = (sm.get("unit_layers") == layers) if site != "mlp" else (
                (sm.get("layers") == [s_lo, s_hi]) if (s_lo, s_hi) != (0, L - 1) else ("layers" not in sm))
            if saved.get("stage") == "done" and sm.get("docs") == len(rows) and sm.get("model") == MODEL and sm.get("seq_len") == SEQ and same_layers:
                done_saved[site] = saved
                continue
            if sm.get("attention") in ("eager", registry.EAGER_FP32):
                need_eager = True
            del saved
        pending.append(site)
    if not pending:
        return done_saved
    dev_util.enable_tf32(device)
    any_heads = any(specs[s][2] for s in pending)
    lm, model = registry.load_model(MODEL, device, eager=any_heads or need_eager)  # eager when collecting heads or resuming eager state
    base_meta = {"model": MODEL, "slices": list(SLICES), "docs": len(rows), "seq_len": SEQ,
                 "neuron_from": NEURON_FROM, "head_from": HEAD_FROM, "edges": EDGES.tolist(), "top_docs": TOP,
                 "batch_docs": args.batch_docs, "dtype": str(lm.dtype).removeprefix("torch."),
                 "attention": lm.config._attn_implementation}
    del lm
    gc.collect()
    dev_util.empty_cache(device)
    lengths_list = [len(r) for r in rows]
    plan = plan_batches(slice_of, lengths_list, args.batch_docs)
    geo = geometry.layout(MODEL)
    shared_dn: dict = {}
    publish_dn = _publish_dn_set(pending, specs, geo)
    cols, metas, paths, next_batches = {}, {}, {}, {}
    for site in pending:
        layers, path, heads = specs[site]
        s_lo, s_hi = site_bounds[site]
        meta = dict(base_meta)
        if site != "mlp":
            meta |= {"site": site, "unit_layers": layers}
        elif (s_lo, s_hi) != (0, L - 1):
            meta["layers"] = [s_lo, s_hi]
        col = Collector(model, len(SLICES), device, layers, heads, site,
                        batch_docs=args.batch_docs, pending_budget=0,
                        shared_dn=shared_dn, publish_dn=(publish_dn if heads else None))
        nb = 0
        if path.exists():
            saved = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
            if saved["meta"] != meta:
                raise SystemExit(f"{path} was collected with {saved['meta']}, not {meta}")
            col.load(saved["state"])
            nb = saved["next_batch"]
            if saved["stage"] == "done":
                done_saved[site] = saved
                continue
        cols[site], metas[site], paths[site], next_batches[site] = col, meta, path, nb
    if not cols:
        return done_saved
    # Size top-k pending budgets AFTER every Collector's self.top/self.seg buffers are allocated on device.
    active_publish_dn = _publish_dn_set(cols, specs, geo)
    total_budget = _pending_budget(device, 1)
    sum_bpb = sum(max(1, col.bytes_per_batch) for col in cols.values())
    for col in cols.values():
        if col.heads:
            col.publish_dn = active_publish_dn
        col.set_pending_budget(int(total_budget * max(1, col.bytes_per_batch) / max(1, sum_bpb)))
    active = list(cols)
    max_layer = max(specs[s][0][-1] for s in active)

    def halt(*_):
        raise _Stop
    stop = [] if any_heads or max_layer == L - 1 else [model.layers[max_layer].register_forward_hook(halt)]

    def run(**kw) -> None:
        try:
            model(**kw, use_cache=False)
        except _Stop:
            pass
    lengths = torch.tensor(lengths_list)
    flat = torch.cat([torch.tensor(r, dtype=torch.int32) for r in rows])
    start = torch.cat([torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)])

    def save_one(site: str, stage: str) -> dict:
        col = cols[site]
        col.flush_top()
        out = {"meta": metas[site], "state": col.state(), "next_batch": next_batches[site], "stage": stage, "tokens": flat,
               "doc_start": start, "slice_of": torch.tensor(slice_of, dtype=torch.int8),
               "line_of": torch.tensor([ln for _, ln, _ in docs], dtype=torch.int32)}
        atomic_save(out, paths[site])
        return out

    hook_order = [s for s in active if cols[s].heads] + [s for s in active if not cols[s].heads]
    hooks = [h for s in hook_order for h in cols[s].hooks(model)]
    start_bi = min(next_batches.values())
    saved_at, t0, done = time.monotonic(), time.perf_counter(), 0
    for bi in range(start_bi, len(plan)):
        sl, idxs = plan[bi]
        ids_cpu, mask_cpu = corpus.batch([rows[idx] for idx in idxs])
        all_full = bool(mask_cpu.all())
        if all_full:
            n_idx = h_idx = None
        else:
            ar_cpu = torch.arange(ids_cpu.shape[1])
            real_cpu = mask_cpu.bool()
            n_idx = (real_cpu & (ar_cpu >= NEURON_FROM)).reshape(-1).nonzero(as_tuple=False).squeeze(1).to(device, non_blocking=True)
            h_idx = (real_cpu & (ar_cpu >= HEAD_FROM)).reshape(-1).nonzero(as_tuple=False).squeeze(1).to(device, non_blocking=True)
        ids, mask = ids_cpu.to(device, non_blocking=True), mask_cpu.to(device, non_blocking=True)
        doc_t = torch.tensor(idxs, dtype=torch.int32, device=device)
        for s in active:
            if bi >= next_batches[s]:
                cols[s].mode = "main"
                cols[s].batch(ids, mask, doc_t, all_full=all_full, n_idx=n_idx, h_idx=h_idx)
            else:
                cols[s].mode = "skip"
        shared_dn.clear()
        with torch.inference_mode():
            run(input_ids=ids, attention_mask=mask)
        shared_dn.clear()
        done += sum(lengths_list[idx] for idx in idxs)
        last = bi + 1 == len(plan)
        do_flush = last or bi % FLUSH == FLUSH - 1 or plan[min(bi + 1, len(plan) - 1)][0] != sl
        do_save = (not last) and (time.monotonic() - saved_at > 60 * args.save_minutes)
        for s in active:
            if bi >= next_batches[s]:
                next_batches[s] = bi + 1
                if do_flush or do_save:
                    cols[s].flush(sl)
                if do_save:
                    save_one(s, "main")
        if do_save:
            saved_at = time.monotonic()
        if bi % 20 == 0 or last:
            print(f"{time.strftime('%H:%M:%S')} batch {bi + 1}/{len(plan)} ({SLICES[sl]}), "
                  f"{done / (time.perf_counter() - t0):.0f} tokens/s", flush=True)
    for s in active:
        cols[s].flush_top()
        cols[s].project_outputs(release=True)
        cols[s].top = {k: v.cpu() for k, v in cols[s].top.items()}
        cols[s].seg.clear()
        cols[s].stash.clear()
    dev_util.empty_cache(device)

    # Every kept token alone: the first position (shared across all active sites).
    vocab_ids = kept() if args.docs is None else kept()[:1024]  # a smoke test's: a few
    pre = registry.bos(tok)  # Gemma's documents open with <bos>: the token comes after it
    with_pre = lambda x: torch.cat([torch.tensor(pre, dtype=x.dtype, device=x.device).expand(len(x), -1), x], 1)  # noqa: E731
    max_f = max(cols[s].f for s in active)
    first_batch = min(2048, max(256, 2**24 // max(max_f, 1))) if dev_util.is_accel(device) else 256
    for s in active:
        c = cols[s]
        c.mode = "first"
        c.first_pos = len(pre)
        c._first_val = c.extra["first_val"].transpose(-2, -1).contiguous().to(device)
        c._first_tok = c.extra["first_tok"].transpose(-2, -1).contiguous().to(device)
    with torch.inference_mode():
        for s in active:
            cols[s].ctx.update(chat=True)
        run(input_ids=with_pre(torch.tensor([[registry.chat_open(MODEL, tok)]], device=device)))
        for s in active:
            cols[s].ctx["chat"] = False
        for i in range(0, len(vocab_ids), first_batch):
            ids_v = vocab_ids[i:i + first_batch].to(device)
            for s in active:
                cols[s].ctx["ids"] = ids_v
            run(input_ids=with_pre(ids_v[:, None]))
        for s in active:
            c = cols[s]
            c.extra["first_val"] = c._first_val.transpose(-2, -1).contiguous().cpu()
            c.extra["first_tok"] = c._first_tok.transpose(-2, -1).contiguous().cpu()
            del c._first_val, c._first_tok
        if any_heads:  # Repeated random tokens, for induction and duplicate-token scores, plus residual_stats for edges.py.
            for s in active:
                cols[s].mode = "rep" if specs[s][2] else "skip"
            special = set(tok.all_special_ids)
            pool = torch.tensor([i for i in vocab_ids.tolist() if i not in special])
            half = pool[torch.randint(len(pool), (REP_SEQS, REP_LEN), generator=torch.Generator().manual_seed(0))]
            rep = torch.cat([half, half], 1)
            for i in range(0, REP_SEQS, 16):
                model(input_ids=with_pre(rep[i:i + 16].to(device)), use_cache=False)
            for s in active:
                if specs[s][2]:
                    cols[s].extra["induction"] /= REP_SEQS
                    cols[s].extra["duplicate"] /= REP_SEQS
            # Record residual_stats over 64 spread documents while model is already loaded (saves a full model load in edges.py).
            for s in active:
                cols[s].mode = "skip"
            rs_mid, rs_in, rs_ms, rs_as = ([[] for _ in range(L)] for _ in range(4))
            is_bar = hasattr(model, "readout_router")
            bar_rwa = [[] for _ in range(L)] if is_bar else None
            bar_rwm = [[] for _ in range(L)] if is_bar else None
            rs_val = [None]
            rs_hooks = []
            for i_l, lay in enumerate(model.layers):
                p_l = anatomy.parts(lay)
                n1 = anatomy.module(lay, p_l.n1)
                if n1 is not None:
                    rs_hooks.append(n1.register_forward_pre_hook(
                        lambda mod, a, i_l=i_l: rs_in[i_l].append(
                            geometry.centre(a[0][:, 1:][rs_val[0]].float(), MODEL).pow(2).mean(-1).sqrt().cpu())))
                else:
                    rs_hooks.append(lay.register_forward_pre_hook(
                        lambda mod, a, kw, i_l=i_l: rs_in[i_l].append(
                            geometry.centre((a[0] if a else kw["hidden_states"])[:, 1:][rs_val[0]].float(), MODEL).pow(2).mean(-1).sqrt().cpu()),
                        with_kwargs=True))
                rs_hooks.append(projections.mid_point(lay).register_forward_pre_hook(
                    lambda mod, a, i_l=i_l: rs_mid[i_l].append(
                        geometry.centre(a[0][:, 1:][rs_val[0]].float(), MODEL).pow(2).mean(-1).sqrt().cpu())))
                rs_hooks.append(lay.mlp.register_forward_hook(
                    lambda mod, a, o, i_l=i_l: (lambda sc: rs_ms[i_l].append(sc[:, 1:][rs_val[0]].cpu()) if sc is not None else None)(
                        projections.mlp_scale(model.layers[i_l], o))))
                if p_l.post1 is not None:
                    rs_hooks.append(anatomy.module(lay, p_l.mixer).register_forward_hook(
                        lambda mod, a, o, i_l=i_l: (lambda sc: rs_as[i_l].append(sc[:, 1:][rs_val[0]].cpu()) if sc is not None else None)(
                            projections.attn_scale(model.layers[i_l], o[0] if isinstance(o, tuple) else o))))
                if is_bar:
                    if getattr(lay, "attn_router", None) is not None:
                        rs_hooks.append(lay.attn_router.register_forward_hook(
                            lambda mod, a, o, i_l=i_l: bar_rwa[i_l].append(o[1].permute(1, 2, 0)[:, 1:][rs_val[0]].float().cpu())))
                    if getattr(lay, "mlp_router", None) is not None:
                        rs_hooks.append(lay.mlp_router.register_forward_hook(
                            lambda mod, a, o, i_l=i_l: bar_rwm[i_l].append(o[1].permute(1, 2, 0)[:, 1:][rs_val[0]].float().cpu())))
            picked_rs = rows[::max(1, len(rows) // 64)][:64]
            for s0 in range(0, len(picked_rs), 16):
                ids_r, mask_r = corpus.batch([torch.tensor(r, dtype=torch.long) for r in picked_rs[s0:s0 + 16]])
                ids_r, mask_r = ids_r.to(device), mask_r.to(device)
                rs_val[0] = mask_r[:, 1:].bool()
                model(input_ids=ids_r, attention_mask=mask_r, use_cache=False)
            for rh in rs_hooks:
                rh.remove()
            res_stats = (
                torch.stack([torch.cat(x).median() for x in rs_mid]),
                torch.stack([torch.cat(x).median() for x in rs_in]),
                torch.stack([torch.cat(x).median() if x else torch.tensor(1.0) for x in rs_ms]),
                torch.tensor([projections.layer_scale(lay) for lay in model.layers]),
                torch.stack([torch.cat(x).median() if x else torch.tensor(1.0) for x in rs_as]),
            )
            bar_stats = None
            if is_bar:
                bar_stats = {
                    "rbs": int(model.config.routing_block_size),
                    "attn_gains": [float(lay.attn_gain()) for lay in model.layers],
                    "mlp_gains": [float(lay.mlp_gain()) for lay in model.layers],
                    "rw_a": [None if not bar_rwa[i_l] else torch.cat(bar_rwa[i_l]).mean(0).tolist() for i_l in range(L)],
                    "rw_m": [None if not bar_rwm[i_l] else torch.cat(bar_rwm[i_l]).mean(0).tolist() for i_l in range(L)],
                }
            for s in active:
                if specs[s][2]:
                    cols[s].extra["residual_stats"] = res_stats
                    if bar_stats is not None:
                        cols[s].extra["bar_stats"] = bar_stats
    inv_freq = geometry.inv_freq(model, MODEL)  # RoPE's angle per position (per layer type), for 08_reads
    for h in hooks + stop:
        h.remove()
    for s in active:
        cols[s].extra["inv_freq"] = inv_freq
        print(f"{time.strftime('%H:%M:%S')} done ({s}): {int(cols[s].total['n'].sum())} positions, {len(rows)} documents", flush=True)
        done_saved[s] = save_one(s, "done")
    return done_saved


def interp(E: torch.Tensor, n, t: torch.Tensor) -> torch.Tensor:
    """The share past ``t`` ``[k]`` from counts past the grid ``E`` ``[len(EDGES), k]``, linear between points."""
    edges = EDGES.to(t.dtype)
    i = (torch.searchsorted(edges, t.contiguous(), right=True) - 1).clamp(0, len(edges) - 2)
    w = ((t - edges[i]) / (edges[i + 1] - edges[i])).clamp(0, 1)
    e = E.gather(0, i[None]).squeeze(0).to(t.dtype) * (1 - w) + E.gather(0, (i + 1)[None]).squeeze(0).to(t.dtype) * w
    return e / n


def quantiles(grid: torch.Tensor, S: torch.Tensor, qs=(0.5, 0.9, 0.99, 0.999)) -> list[torch.Tensor]:
    """Quantiles from the survival ``S`` ``[len(grid), k]`` (nonincreasing) on ``grid``, linear between points."""
    out = []
    for q in qs:
        j = ((S >= 1 - q).sum(0) - 1).clamp(0, len(grid) - 2)
        s0, s1 = S.gather(0, j[None]).squeeze(0), S.gather(0, (j + 1)[None]).squeeze(0)
        w = ((s0 - (1 - q)) / (s0 - s1).clamp_min(1e-12)).clamp(0, 1)
        out.append(grid[j] + w * (grid[j + 1] - grid[j]))
    return out


def past(counts: torch.Tensor) -> torch.Tensor:
    """Counts past each grid point from bin counts (bins on dim -2)."""
    return counts.flip(-2).cumsum(-2).flip(-2)[..., 1:, :]


POLE_CHUNK = 16_384  # poles per Python string / quantile chunk in _neuron_layer (bounds peak RAM on wide MoEs)


def _past_inplace_i64(buf: torch.Tensor) -> torch.Tensor:
    """In-place reverse cumulative sum over dim 0 of ``buf`` ``[NB, f]`` (int64), returning ``buf[1:]``
    (exact match to ``past(buf)`` with zero intermediate copies)."""
    for b in range(buf.shape[0] - 2, -1, -1):
        buf[b].add_(buf[b + 1])
    return buf[1:]


def _avail_host_ram_bytes() -> int | None:
    """Available host RAM (bytes) for this process, bounded by ``HOST_RAM_PER_GPU_GB`` when set."""
    limits = []
    env_gb = os.environ.get("HOST_RAM_PER_GPU_GB")
    if env_gb:
        try:
            gb = float(env_gb)
            if gb > 0:
                limits.append(int(gb * 2**30))
        except ValueError:
            pass
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    limits.append(int(line.split()[1]) * 1024)
                    break
    except OSError:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            psize = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and psize > 0:
                limits.append(int(pages * psize))
        except (AttributeError, OSError, ValueError):
            pass
    return min(limits) if limits else None


def _cap_table_workers(workers: int, n_layers: int, f: int, P: int, avail_bytes: int | None = None) -> int:
    """Cap forked ``neuron_tables`` pool workers from available host RAM and ``f * P`` so wide MoE layers
    never OOM 64-128 GB/GPU hosts."""
    cap = min(max(1, int(workers)), max(1, int(n_layers)))
    if cap <= 1:
        return 1
    if avail_bytes is None:
        avail_bytes = _avail_host_ram_bytes()
    if avail_bytes is None or avail_bytes <= 0:
        return cap
    per_worker = 512 * 2**20 + 16_384 * max(1, int(f) * max(1, int(P)))
    budget = int(0.35 * avail_bytes)
    return max(1, min(cap, budget // per_worker))


_SAVED = {}  # the collected state, shared with forked table workers


def neuron_modes(saved: dict, top: dict) -> dict:
    """``[P·f]`` (+ poles, then −): the share of a pole's top firings (positive activation) on its most common
    peak token (``cur_mode``), and followed by its most common next token (``next_mode``); ``top`` a layer's
    (``layer_top``)."""
    P = top["val"].shape[0]
    val = torch.cat([top["val"][p].T for p in range(P)]).float()  # [P·f, K]
    doc, pos = (torch.cat([top[k][p].T for p in range(P)]).long() for k in ("doc", "pos"))
    fired = val > 0
    flat, start = saved["tokens"], saved["doc_start"]
    cur, nxt = firing_tokens(flat, start, doc, pos), firing_tokens(flat, start, doc, pos, 1)
    return {"cur_mode": modal_share(cur, fired), "next_mode": modal_share(nxt, fired & (nxt >= 0))}


def layer_top(saved: dict, li: int, f: int) -> dict:
    """The pass's ``li``-th layer's top firings, ``val``, ``doc``, ``pos``, ``gate`` ``[P, K, f]``: its first ``f``
    units."""
    return {k: saved["state"]["top"][k][li, ..., :f] for k in ("val", "doc", "pos", "gate")}


def head_modes(saved: dict) -> dict:
    """``[L·H]``: the share of a head's top firings on its most common query token (``cur_mode``), and
    attending most to its most common token (``src_mode``)."""
    top = saved["state"]["top"]
    L, H, K = top["h_val"].shape
    doc, pos, src = top["h_doc"].long(), top["h_pos"].long(), top["h_src"].long()
    ok = top["h_val"] > -torch.inf
    cur, att = (firing_tokens(saved["tokens"], saved["doc_start"], doc, p) for p in (pos, src))
    return {"cur_mode": modal_share(cur, ok).flatten(),
            "src_mode": modal_share(att, ok & (att >= 0)).flatten()}


def _layer_own(saved: dict, li: int) -> tuple[int, torch.Tensor]:
    """``(f, own)`` for the pass's ``li``-th layer (units of this layer inside the grid buffer)."""
    layer, site = neuron_layers(saved)[li], saved["meta"].get("site", "mlp")
    fb = saved["state"]["top"]["val"].shape[-1]
    f = {"mlp": lambda: fb, "ov": lambda: ov_neurons.width(MODEL, layer),
         "qk": lambda: 2 * qk_neurons.width(MODEL, layer), "k": lambda: kq_neurons.width(MODEL, "k", layer),
         "q": lambda: kq_neurons.width(MODEL, "q", layer)}[site]()
    own = torch.arange(f) if site != "qk" else torch.cat([torch.arange(f // 2), fb // 2 + torch.arange(f // 2)])
    return f, own


def neuron_tables(saved: dict, workers: int = 1, ng: dict | None = None) -> None:
    """One ``mlp_neurons/acts`` table per layer of the pass (``neuron_layers``; an OV pass's: ``ov_neurons/acts``, a QK
    pass's ``qk_neurons/acts``);
    with ``workers`` > 1, layers in forked processes (the per-pole contexts are Python string work, ~45 s a layer for
    Gemma 4's 30,720 poles)."""
    L = len(neuron_layers(saved))
    if ng is None:
        t0 = time.perf_counter()
        widths = [(f, own.numpy()) for f, own in (_layer_own(saved, i) for i in range(L))]
        ng = ngrams.mine_pass(saved, list(range(L)), widths, registry.text_config(MODEL).vocab_size)
        print(f"{time.strftime('%H:%M:%S')} mined multi-token triggers across {L} layers in {time.perf_counter() - t0:.1f}s", flush=True)
    _SAVED["ng"] = ng
    _SAVED["s"] = saved
    v = vocab()
    _SAVED["vocab"] = v
    _SAVED["vocab_repr"] = [repr(s) for s in v]
    try:
        f_max = max((_layer_own(saved, i)[0] for i in range(L)), default=1)
        P = int(saved["state"]["top"]["val"].shape[1])
        eff_workers = _cap_table_workers(workers, L, f_max, P)
        if eff_workers <= 1:
            for i in range(L):
                _neuron_layer(i)
            return
        import multiprocessing as mp
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        with mp.get_context("fork").Pool(eff_workers) as pool:
            for _ in pool.imap_unordered(_neuron_layer, range(L)):
                pass
    finally:
        _SAVED.clear()


def _neuron_layer(li: int) -> None:
    """The ``mlp_neurons/acts`` table (or the pass's site's) of the pass's ``li``-th layer. A pole's list of top
    documents shorter than ``TOP`` (a routed neuron's, whose expert few documents reach) is padded: ``top_doc``,
    ``top_pos`` −1, ``top_val``, ``top_gate`` NaN; so is ``first_max``, NaN where no token alone routes to it."""
    torch.set_num_threads(1)
    saved = _SAVED["s"]
    layer, site = neuron_layers(saved)[li], saved["meta"].get("site", "mlp")
    tok = tokenizer()
    voc = _SAVED.get("vocab")
    if voc is None:
        voc = vocab()
    v_repr = _SAVED.get("vocab_repr")
    if v_repr is None:
        v_repr = [repr(s) for s in voc]
    n_v = len(voc)
    dec = lambda i, _voc=voc, _n_v=n_v: _voc[i] if 0 <= i < _n_v else tok.decode([i])  # noqa: E731
    dec_r = lambda i, _vr=v_repr, _n_v=n_v: _vr[i] if 0 <= i < _n_v else repr(tok.decode([i]))  # noqa: E731
    dec_seq = functools.cache(lambda seq: tok.decode(list(seq)))
    st, extra = saved["state"]["total"], saved["state"]["extra"]
    flat, start = saved["tokens"], saved["doc_start"]
    flat_np, start_np = flat.numpy(), start.numpy()
    n_s = st["n"].double()
    n = n_s.sum()
    grid = torch.cat([-EDGES[1:].flip(0), EDGES]).double()
    f, own = _layer_own(saved, li)
    top_keys = ("val", "doc", "pos", "gate") if "gate" in saved["state"]["top"] else ("val", "doc", "pos")
    top = {k: saved["state"]["top"][k][li][..., own] for k in top_keys}
    t0 = time.perf_counter()
    P = top["val"].shape[0]  # the poles (arch.n_poles); count's sign axis stays two-wide (a pole's quantiles need both)
    act_tops = [top["val"][p][:TYPICAL].median(0).values.clamp_min(0).double() for p in range(P)]
    # Compute past() in-place per (slice, sign) on int64 to avoid the 4x fp64 [S, 2, NB, f] peak (~2.1 GB on 35B-A3B).
    E = torch.zeros(2, len(EDGES), f, dtype=torch.int64)
    buf = torch.empty(NB, f, dtype=torch.int64)
    rate_slices: dict[str, list[torch.Tensor | None]] = {s: [None] * P for s in SLICES}
    cnt_l = st["count"][:, li]
    is_prefix_own = site != "qk"
    for si, s in enumerate(SLICES):
        n_si = n_s[si].clamp_min(1)
        for sign_i in range(2):
            if is_prefix_own:
                buf.copy_(cnt_l[si, sign_i, :, :f])
            else:
                buf.copy_(cnt_l[si, sign_i].index_select(-1, own))
            e_sp = _past_inplace_i64(buf)
            E[sign_i].add_(e_sp)
            if sign_i < P:
                rate_slices[s][sign_i] = interp(e_sp, n_si, act_tops[sign_i] / 4)
    del buf
    mean = st["sum"][:, li][..., own].sum(0) / n
    std = (st["sumsq"][:, li][..., own].sum(0) / n - mean.pow(2)).clamp_min(0).sqrt()
    cols = neuron_keys(layer, f, site=site) if site != "qk" else {}
    # where a gate's pre-activation below zero turns the activation's sign: SiLU's negative lobe (an MLP's, a DeltaNet's
    # silu(z)); gated attention's σ and Sprout DeltaNet's sigmoid have none
    g_lay = geometry.layout(MODEL)[layer]
    ov_ungated = site == "ov" and (not g_lay.gated or "gate" not in top)
    lobed = site == "mlp" or (site == "ov" and g_lay.deltanet and g_lay.gate_act != "sigmoid")
    acc = {k: [] for k in ("act_top", "act_max", "pos_share", "rate", *[f"rate_{s}" for s in SLICES],
                           "q50", "q90", "q99", "q999", "mean", "std", "neg_lobe", "peak_tokens", "next_tokens", "contexts",
                           "cur_mode", "next_mode")
           if not (k == "neg_lobe" and site in ("qk", "k", "q"))}
    n_flat = len(flat)
    for p in range(P):
        val = top["val"][p]  # [K, f]
        act_top = act_tops[p]
        acc["act_top"].append(act_top)
        acc["act_max"].append(val[0].double().nan_to_num(nan=float("nan"), neginf=float("nan")))
        acc["pos_share"].append(E[p, 0].double() / n)
        acc["rate"].append(interp(E[p], n, act_top / 4))
        for s in SLICES:
            acc[f"rate_{s}"].append(rate_slices[s][p])
        q_chunks = [[], [], [], []]
        for c0 in range(0, f, POLE_CHUNK):
            c1 = min(c0 + POLE_CHUNK, f)
            S_c = torch.cat([1.0 - E[1 - p, 1:, c0:c1].flip(0).double() / n, E[p, :, c0:c1].double() / n])
            for qi, qv in enumerate(quantiles(grid, S_c)):
                q_chunks[qi].append(qv)
        for k, qv_list in zip(("q50", "q90", "q99", "q999"), q_chunks):
            acc[k].append(torch.cat(qv_list) if len(qv_list) > 1 else (qv_list[0] if qv_list else torch.empty(0, dtype=torch.float64)))
        acc["mean"].append(mean)
        acc["std"].append(std)
        size = val.clamp_min(0)  # activation-weighted, so a pole's weak tail of top firings doesn't decide its side
        if "neg_lobe" in acc:
            if ov_ungated:
                acc["neg_lobe"].append(torch.full((f,), float("nan"), dtype=torch.float64))
            else:
                acc["neg_lobe"].append((size * (top["gate"][p] < 0) * lobed).sum(0).double() / size.sum(0).clamp_min(1e-9))
        cur_m, nxt_m = [], []
        for c0 in range(0, f, POLE_CHUNK):
            c1 = min(c0 + POLE_CHUNK, f)
            val_c = val[:, c0:c1]
            docs_c, poss_c = top["doc"][p, :, c0:c1].long(), top["pos"][p, :, c0:c1].long()
            peak_c = flat[start[docs_c] + poss_c]  # [K, chunk]
            after_c = start[docs_c] + poss_c + 1  # the token after each firing; past its document's end, none
            foll_c = torch.where(after_c < start[docs_c + 1], flat[after_c.clamp_max(n_flat - 1)].long(), -1)
            val_l, peak_l, foll_l = val_c.T.tolist(), peak_c.T.tolist(), foll_c.T.tolist()
            docs_l, poss_l = docs_c.T.tolist(), poss_c.T.tolist()
            before_seqs, after_seqs, mid_toks, ctx_n = [], [], [], []
            for nn in range(c1 - c0):
                vr, pr, fr, dn, pn = val_l[nn], peak_l[nn], foll_l[nn], docs_l[nn], poss_l[nn]
                fired = [j for j, v in enumerate(vr) if v > 0]
                c = Counter(pr[j] for j in fired)
                acc["peak_tokens"].append(" | ".join(f"{dec_r(t)}×{k}" for t, k in c.most_common(5)))
                cur_m.append((c.most_common(1)[0][1] / len(fired)) if fired else 0.0)
                f_nxt = [fr[j] for j in fired if fr[j] >= 0]
                c = Counter(f_nxt)
                acc["next_tokens"].append(" | ".join(f"{dec_r(t)}×{k}" for t, k in c.most_common(5)))
                nxt_m.append((c.most_common(1)[0][1] / len(f_nxt)) if f_nxt else 0.0)
                f5 = fired[:N_CONTEXTS]
                ctx_n.append(len(f5))
                for j in f5:
                    d0 = int(start_np[dn[j]])
                    d1 = int(start_np[dn[j] + 1])
                    pos = pn[j]
                    s0 = d0 + (pos - CONTEXT_BEFORE if pos > CONTEXT_BEFORE else 0)
                    e0 = d0 + pos
                    e1 = d0 + pos + 1 + CONTEXT_AFTER
                    if e1 > d1:
                        e1 = d1
                    before_seqs.append(flat_np[s0:e0].tolist())
                    mid_toks.append(int(flat_np[e0]))
                    after_seqs.append(flat_np[e0 + 1:e1].tolist())
            b_dec = tok.batch_decode(before_seqs) if before_seqs else []
            a_dec = tok.batch_decode(after_seqs) if after_seqs else []
            idx = 0
            for cnt in ctx_n:
                acc["contexts"].append([
                    f"{b_dec[idx + j]}⟦{dec(mid_toks[idx + j])}⟧{a_dec[idx + j]}".replace("\n", "⏎").replace("\r", "␍")
                    for j in range(cnt)])
                idx += cnt
        acc["cur_mode"].append(torch.tensor(cur_m, dtype=torch.float32))
        acc["next_mode"].append(torch.tensor(nxt_m, dtype=torch.float32))
    for k, v in acc.items():
        if k == "contexts":
            cols[k] = pa.array(v, pa.list_(pa.string()))
        elif isinstance(v[0], str):
            cols[k] = pa.array(v)
        else:
            cols[k] = pa.array(torch.cat(v).float().numpy())
    ng = _SAVED["ng"]
    ng_str, ng_mode, ng_lift = ngrams.format_layer(ng["per_layer"][li], ng["corp"], ng["total"], ng["v_stride"], dec, dec_seq)
    cols["peak_ngrams"] = pa.array(ng_str)
    cols["ngram_mode"] = pa.array(ng_mode)
    cols["ngram_lift"] = pa.array(ng_lift)
    none = torch.cat([top["val"][p].T for p in range(P)]) == -torch.inf  # a shorter list's padding
    top_emit = ("doc", "pos", "val") + (("gate",) if ("gate" in top or site == "ov") else ())
    for k in top_emit:  # K and Q have no gate; OV always emits top_gate (all-NaN on ungated layers) for uniform schema
        if k == "gate" and ov_ungated:
            cols["top_gate"] = fixed(round_tf32(torch.full((P * f, top["val"].shape[1]), float("nan"), dtype=torch.float32)))
            continue
        x = torch.cat([top[k][p].T for p in range(P)])
        if k == "doc":
            cols["top_doc"] = fixed(x.to(torch.int32).masked_fill(none, -1))
        elif k == "pos":
            cols["top_pos"] = fixed(x.to(torch.int16).masked_fill(none, -1))
        else:
            cols[f"top_{k}"] = fixed(round_tf32(x.float().masked_fill(none, float("nan"))))
    fv, ft = extra["first_val"][li][..., own], extra["first_tok"][li][..., own]  # [P, K, f]
    cols["first_max"] = pa.array(fv[:, 0].flatten().masked_fill(fv[:, 0].flatten() == -torch.inf, float("nan")).numpy())
    fv_l, ft_l = fv.tolist(), ft.tolist()
    cols["first_tokens"] = pa.array([" | ".join(f"{dec_r(ft_l[p][j][nn])} {fv_l[p][j][nn]:.3g}" for j in range(FIRST_K)
                                                if fv_l[p][j][nn] > float("-inf"))
                                     for p in range(P) for nn in range(f)])
    cols["first_chat"] = pa.array(torch.cat([s * extra["first_chat"][li][own] for s in site_signs(MODEL, site)]).numpy())
    if site == "qk":  # 4W rows in [pole, side, n] order → long format [side, pole, n]: k (+, −) then q (+, −)
        W = f // 2
        rows = 2 * W * torch.arange(2).view(1, 2, 1) + W * torch.arange(2).view(2, 1, 1) + torch.arange(W)
        order = pa.array(rows.flatten().numpy())
        cols = qk_sided_keys(layer, W, MODEL) | {
            ("top_side_val" if k == "top_gate" else k): v.take(order) for k, v in cols.items()
        }
    path = neuron_table("acts", layer, site=site)
    write(cols, path)
    print(f"{time.strftime('%H:%M:%S')} {path.parent.parent.name}/acts L{layer} in {time.perf_counter() - t0:.0f}s", flush=True)


def head_tables(saved: dict, device) -> None:
    tok = tokenizer()
    dec = functools.cache(lambda i: tok.decode([i]))
    st, top, extra = saved["state"]["total"], saved["state"]["top"], saved["state"]["extra"]
    flat, start = saved["tokens"], saved["doc_start"]
    L, H, K = top["h_val"].shape
    n_s = st["h_n"].double()
    n = n_s.sum()
    E_s = past(st["h_count"].double().reshape(len(n_s), L, NB, H)).transpose(1, 2)  # [S, len(EDGES), L, H]
    E = E_s.sum(0)
    act_top = top["h_val"][..., :TYPICAL].median(-1).values.clamp_min(0).double()  # [L, H]
    cols = head_keys()  # over the grid of heads; write_heads keeps those that exist
    cols["act_top"] = pa.array(act_top.flatten().float().numpy())
    cols["act_max"] = pa.array(top["h_val"][..., 0].flatten().nan_to_num(nan=float("nan"), neginf=float("nan")).float().numpy())
    flatE = E.reshape(len(EDGES), L * H)
    cols["rate"] = pa.array(interp(flatE, n, act_top.flatten() / 4).float().numpy())
    for si, s in enumerate(SLICES):
        cols[f"rate_{s}"] = pa.array(interp(E_s[si].reshape(len(EDGES), L * H), n_s[si].clamp_min(1), act_top.flatten() / 4).float().numpy())
    for k, q in zip(("q50", "q90", "q99", "q999"), quantiles(EDGES.double(), flatE / n)):
        cols[k] = pa.array(q.float().numpy())
    mean = st["h_sum"].sum(0) / n
    cols["mean"] = pa.array(mean.flatten().float().numpy())
    cols["std"] = pa.array((st["h_sumsq"].sum(0) / n - mean.pow(2)).clamp_min(0).sqrt().flatten().float().numpy())
    for k in ("sink", "prev", "self"):  # means over queries
        cols[k] = pa.array((st[k] / st["n_q"]).flatten().float().numpy())
    cols["induction"] = pa.array(extra["induction"].flatten().numpy())
    cols["duplicate"] = pa.array(extra["duplicate"].flatten().numpy())
    docs, pos, src = top["h_doc"].long(), top["h_pos"].long(), top["h_src"].long()
    h_val = top["h_val"].reshape(L * H, K).float()
    h_none = h_val == -torch.inf
    cur, att = flat[start[docs] + pos], flat[start[docs] + src]
    cols["top_doc"] = fixed(top["h_doc"].reshape(L * H, K).to(torch.int32).masked_fill(h_none, -1))
    cols["top_pos"] = fixed(top["h_pos"].reshape(L * H, K).to(torch.int16).masked_fill(h_none, -1))
    cols["top_val"] = fixed(round_tf32(h_val.masked_fill(h_none, float("nan"))))
    cols["src_pos"] = fixed(top["h_src"].reshape(L * H, K).to(torch.int16).masked_fill(h_none, -1))
    h_ok = (top["h_val"] > -torch.inf)
    for name, t in (("peak_tokens", cur), ("src_tokens", att)):
        cols[name] = pa.array([" | ".join(f"{dec(int(x))!r}×{c}" for x, c in Counter(t[l, h][h_ok[l, h]].tolist()).most_common(5))
                               for l in range(L) for h in range(H)])
    entries, counts = [], []
    for l in range(L):
        for h in range(H):
            n0 = len(entries)
            for j in range(N_CONTEXTS):
                if h_ok[l, h, j]:
                    entries.append((int(docs[l, h, j]), int(pos[l, h, j]), int(src[l, h, j])))
            counts.append(len(entries) - n0)
    flat_docs = (flat.numpy(), start.numpy())
    dec_ctx = [c.replace("\r", "␍") for c in batch_contexts(tok, None, entries, flat_docs=flat_docs)]
    ctxs, off = [], 0
    for c in counts:
        ctxs.append(dec_ctx[off:off + c])
        off += c
    cols["contexts"] = pa.array(ctxs, pa.list_(pa.string()))
    cols |= {k: pa.array(v.float().numpy()) for k, v in head_modes(saved).items()}
    write_heads(cols, head_table("acts"))
    print(f"{time.strftime('%H:%M:%S')} heads/acts written", flush=True)


def expert_tables(saved: dict) -> None:
    """``experts/acts.parquet``, a row per (layer, expert) of a sparse model, from the pass that collects the heads (an
    expert is collected as a head is, at every layer). Its activation is the norm of its output, ``|ρ · W_down,e (act(g) ⊙
    u)|`` where the router chooses it (``ρ`` the routing weight) and 0 elsewhere, from position 1 as the neurons':
    ``act_top`` (the median of its top ``TYPICAL`` documents' extremes), ``act_max``, ``rate`` (the share of positions
    past ``act_top / 4``; ``rate_<slice>``), ``q50``-``q999``, ``mean``, ``std``; its top ``TOP`` documents by that norm
    (``top_doc``, ``top_pos``, ``top_val``, and ``top_weight``, the routing weight there; padded where fewer route to it),
    ``peak_tokens``, ``next_tokens`` and ``contexts`` there, ``cur_mode`` and ``next_mode`` (as a pole's). Its routing:
    ``routed`` (the share of positions routed to it; ``routed_<slice>``), ``weight`` (its mean routing weight there), and
    ``mean_cg``, ``mean_cu`` (``[I]`` each, its neurons' RelP factors times the routing weight, ``experts.factors``,
    averaged over its routed positions: the expert's mean map, ``08_reads.py``)."""
    tok = tokenizer()
    dec = functools.cache(lambda i: tok.decode([i]))
    st, top = saved["state"]["total"], saved["state"]["top"]
    flat, start = saved["tokens"], saved["doc_start"]
    layers = [l for l in range(top["e_val"].shape[0]) if anatomy.layer_parts(MODEL, l).sparse]
    at = torch.tensor(layers)
    _, E, K = top["e_val"].shape
    nl, I = len(layers), saved["state"]["extra"]["expert_width"]
    n_s = st["n"].double()
    n = n_s.sum()
    routed = st["e_n"][:, at].double()  # [S, nl, E]
    count = routed.sum(0)
    cols = expert_keys(layers, E)
    cols["routed"] = pa.array((count / n).flatten().float().numpy())
    for si, s in enumerate(SLICES):
        cols[f"routed_{s}"] = pa.array((routed[si] / n_s[si].clamp_min(1)).flatten().float().numpy())
    cols["weight"] = pa.array((st["e_w"][at] / count.clamp_min(1)).flatten().float().numpy())
    val = top["e_val"][at].reshape(nl * E, K).float()
    none = val == -torch.inf  # a shorter list's padding
    raw_top = val[:, :TYPICAL].masked_fill(none[:, :TYPICAL], float("nan")).nanmedian(-1).values.double()
    silent = raw_top.isnan()  # never routed to
    act_top = raw_top.nan_to_num(0.0).clamp_min(0.0)
    cols["act_top"] = pa.array(act_top.float().numpy())
    cols["act_max"] = pa.array(val[:, 0].masked_fill(none[:, 0], float("nan")).numpy())
    E_s = past(st["e_count"][:, at].double()).transpose(1, 2).reshape(len(n_s), len(EDGES), nl * E)
    flatE = E_s.sum(0)
    cols["rate"] = pa.array(interp(flatE, n, raw_top.nan_to_num(1.0) / 4).masked_fill(silent, 0).float().numpy())
    for si, s in enumerate(SLICES):
        r = interp(E_s[si], n_s[si].clamp_min(1), raw_top.nan_to_num(1.0) / 4).masked_fill(silent, 0)
        cols[f"rate_{s}"] = pa.array(r.float().numpy())
    for k, q in zip(("q50", "q90", "q99", "q999"), quantiles(EDGES.double(), flatE / n)):
        cols[k] = pa.array(q.float().numpy())
    mean = st["e_sum"][:, at].sum(0).flatten() / n
    cols["mean"] = pa.array(mean.float().numpy())
    cols["std"] = pa.array((st["e_sumsq"][:, at].sum(0).flatten() / n - mean.pow(2)).clamp_min(0).sqrt().float().numpy())
    docs, pos = top["e_doc"][at].reshape(nl * E, K).long(), top["e_pos"][at].reshape(nl * E, K).long()
    cols["top_doc"] = fixed(docs.masked_fill(none, -1).to(torch.int32))
    cols["top_pos"] = fixed(pos.masked_fill(none, -1).to(torch.int16))
    cols["top_val"] = fixed(round_tf32(val.masked_fill(none, float("nan"))))
    cols["top_weight"] = fixed(round_tf32(top["e_weight"][at].reshape(nl * E, K).float().masked_fill(none, float("nan"))))
    docs, pos = docs.masked_fill(none, 0), pos.masked_fill(none, 0)
    cur, nxt = firing_tokens(flat, start, docs, pos), firing_tokens(flat, start, docs, pos, 1)
    for name, t, ok in (("peak_tokens", cur, ~none), ("next_tokens", nxt, ~none & (nxt >= 0))):
        cols[name] = pa.array([" | ".join(f"{dec(int(x))!r}×{c}" for x, c in Counter(t[r][ok[r]].tolist()).most_common(5))
                               for r in range(nl * E)])
    entries, counts = [], []
    for r in range(nl * E):
        n0 = len(entries)
        for j in range(N_CONTEXTS):
            if not none[r, j]:
                entries.append((int(docs[r, j]), int(pos[r, j]), None))
        counts.append(len(entries) - n0)
    flat_docs = (flat.numpy(), start.numpy())
    dec_ctx = [c.replace("\r", "␍") for c in batch_contexts(tok, None, entries, flat_docs=flat_docs)]
    ctxs, off = [], 0
    for c in counts:
        ctxs.append(dec_ctx[off:off + c])
        off += c
    cols["contexts"] = pa.array(ctxs, pa.list_(pa.string()))
    cols["cur_mode"] = pa.array(modal_share(cur, ~none).float().numpy())
    cols["next_mode"] = pa.array(modal_share(nxt, ~none & (nxt >= 0)).float().numpy())
    offsets = pa.array(np.arange(0, (nl * E + 1) * I, I, dtype=np.int32), pa.int32())
    for k, name in (("e_cg", "mean_cg"), ("e_cu", "mean_cu")):
        m = st[k][at].view(nl, E, I) / count[..., None].clamp_min(1)
        cols[name] = pa.ListArray.from_arrays(offsets, pa.array(m.reshape(-1).float().numpy(), pa.float32()))
    write(cols, expert_table("acts"))
    print(f"{time.strftime('%H:%M:%S')} experts/acts written", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=None,
                    help="at most this many lines per slice (and the first 1,024 kept tokens alone): a smoke test of "
                         "the pass, which writes no tables")
    ap.add_argument("--batch-docs", type=int, default=32)
    ap.add_argument("--device", default=dev_util.default())
    ap.add_argument("--save-minutes", type=float, default=10)
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--table-workers", type=int, default=min(16, os.cpu_count() or 1),
                    help="processes writing the unit tables, one layer each (forked)")
    ap.add_argument("--layers", default=None,
                    help="a-b: the MLP neurons of these layers alone (default all); the group from layer 0 also collects the heads")
    ap.add_argument("--mlp-layers", default=None,
                    help="a-b: restrict only the mlp site to these layers while non-mlp sites (ov, qk, k, q) cover --layers (default all)")
    ap.add_argument("--site", default="mlp",
                    help="comma-separated sites (mlp, ov, qk, k, q): multiple sites share one forward pass, each writing its own state and tables")
    ap.add_argument("--tables", action="store_true",
                    help="with --docs, write the tables too (into the catalog: a smoke test on a scratch catalog)")
    args = ap.parse_args()
    if args.detach:
        detach(__file__, f"activations_{MODEL.split('/')[-1].lower()}.log")
        return
    global ACTS
    if args.docs is not None:
        ACTS = ACTS.with_name(f"{ACTS.stem}-smoke{args.docs}.pt")
    tok_par = os.environ.get("TOKENIZERS_PARALLELISM")
    if tok_par is None:
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
    try:
        docs = act_docs(tokenizer(), SEQ, NEURON_FROM + 8, args.docs)
    finally:
        if tok_par is None:
            os.environ["TOKENIZERS_PARALLELISM"] = "false"  # avoid tokenizers fork warnings/deadlocks in table workers
    all_saved = collect(args, docs)
    if args.docs is not None and not args.tables:  # the tables are the catalog's; a partial pass must not replace them
        print(f"smoke test done: {ACTS.name} saved, tables not written", flush=True)
        return
    t_ng = time.perf_counter()
    site_specs = {}
    for site, saved in all_saved.items():
        n_lay = len(neuron_layers(saved))
        widths = [(f, own.numpy()) for f, own in (_layer_own(saved, i) for i in range(n_lay))]
        site_specs[site] = (saved, list(range(n_lay)), widths)
    ng_by_site = ngrams.mine_multi(site_specs, registry.text_config(MODEL).vocab_size)
    print(f"{time.strftime('%H:%M:%S')} mined multi-token triggers across {len(all_saved)} site(s) in {time.perf_counter() - t_ng:.1f}s", flush=True)
    res_stats = bar_stats = None
    for site, saved in all_saved.items():
        neuron_tables(saved, args.table_workers, ng=ng_by_site[site])
        if site != "mlp":
            continue
        if "e_val" in saved["state"]["top"]:  # a sparse model's experts, collected with the heads
            expert_tables(saved)
        if neuron_layers(saved)[0] == 0:
            head_tables(saved, args.device)
        write_table(pa.table({"doc": pa.array(range(len(docs)), pa.int32()),
                              "slice": pa.array([SLICES[s] for s, _, _ in docs]),
                              "line": pa.array([ln for _, ln, _ in docs], pa.int32()),
                              "tokens": pa.array([len(r) for _, _, r in docs], pa.int16())}),
                    catalog_dir() / "docs.parquet")
        ex = saved["state"]["extra"]
        res_stats, bar_stats = ex.get("residual_stats"), ex.get("bar_stats")
    metadata.write_layers_table(MODEL, residual_stats=res_stats, bar_stats=bar_stats)
    metadata.write_manifest(MODEL)


if __name__ == "__main__":
    main()
