"""What each unit's top firings hold, and what drives them (pipeline stage 17; findings §12, §6): MLP neurons',
heads', experts', OV neurons', QK neurons', and K/Q neurons', by ``--parts``.

One forward pass over the activation documents (fp32, with TF32 matrix products on CUDA: 3.6 times the speed of
fp32 products, and top-64 lists 99.9% the same), after ``activations.py`` has found the firings, fills each site's
``firings`` table (lens reads at top firings, aggregate source shares, and looked-at/matched metadata) plus unified
context-edge shards under ``graph/context_<site>_L<layer>.parquet`` (``neuron_lens.data.graph``).

``mlp_neurons/firings/L<layer>.parquet`` + ``graph/context_mlp_L<layer>.parquet`` (``--parts mlp``). Each read in
``reads`` comes from weights alone. These come from activations: per pole, the mean over its top firings (``acts``'
``top_doc``, ``top_pos``, where ``top_val > 0``) of the residual at those positions, read through the lenses:

- ``before_R``, ``before_S``: the residual entering the layer's MLP, through ``mid``: what the pole's
  input holds where it fires;
- ``mlp_R``, ``mlp_S``: the layer's whole MLP output there, through ``out``: what the layer writes when the
  pole fires, the pole and the MLP neurons that fire with it;
- ``pred``: the model's own mean logit there, its prediction of what comes next.

The ``_S`` reads set a vector against the S-lens's footprints, through the lens's polar factor, as ``reads.py``'s
``write_S`` does (``neuron_lens.metric.polar``, findings §29).

Each list as in ``reads`` (``_ids``, ``_val``, ``_str``, the top ``TOP``), with a ``_z`` variant: each token's
score z-scored across the layer's poles that fired (for ``pred``, the logit). ``n_firings`` counts a pole's firings;
a pole without any has ``−1``, NaN and empty previews.

``parallel``, ``orthogonal``: the pole's own write against what it reads, mean over its firings. ``parallel`` is how much
its write amplifies (positive) or suppresses (negative) the part of the residual it reads, as a multiple of that part;
``orthogonal`` is how much it adds off that direction, on the same scale (``neuron_lens.data.firings``).
``pred`` is the mean logit, with the size it has (Gemma 4: the softcap on the mean, not on each firing's logits);
the other reads are directions (scale-free, as every lens read).

**On the cards.** The firing lens reads average over every top firing, so they must stay off the label evidence cards,
which hold firings past ``N_CONTEXTS`` out for scoring (AGENTS.md).

At each pole's first ``N_CONTEXTS`` top firings (the firings the cards show), ``neuron_lens.sources.Sources`` folds
aggregate source shares into ``mlp_neurons/firings/L<layer>.parquet`` (``n_contexts``, ``emb_share``, ``head_share``,
``mlp_share``, ``const_share``) and writes the per-source edges into ``graph/context_mlp_L<layer>.parquet``:

- **driven by** (``mechanism="context_driven"``): the exact split of each firing's activation over earlier MLP poles,
  heads (and OV poles where the model has them), ranked by ``|mean share over the firings|``;
- **fires with** (``mechanism="context_with"``): earlier MLP poles active at ``act_top / 4`` or more at the pole's
  firings, ranked by lift (share of firings where active over overall ``rate``, with co-firing share in ``aux``).

Each list is built from ``RANK`` candidates a firing (``RANK_WITH`` for fires-with), a source outside them counting 0 at
that firing; ``context_with`` needs a source active at two of the pole's firings (one, if the pole has only one), and
its ``rate`` is at least one position in the corpus. Per layer in ``data/summary/sources_<model>.json``: each kind's
share and the decomposition's largest error. ``checks/relations.py`` compares the three relations (driven by, wired to,
fires with).

``heads/firings.parquet`` + ``graph/context_heads_L<layer>.parquet`` (``--parts heads``), a row per head: firing lens
reads (``before_*``, ``src_*``, ``attn_*``, ``pred``, ``n_firings``) folded with aggregate source shares per channel
``c`` of ``v`` (value, what it copies), ``q`` and ``k`` (query and key, why it looks there): ``<c>_emb_share``,
``<c>_head_share``, ``<c>_mlp_share``, ``<c>_const_share``, and ``n_contexts`` at each head's first ``N_CONTEXTS`` top
firings, with per-source ``context_driven`` and ``context_with`` edges in ``graph/context_heads_L<layer>.parquet``. Per
layer in ``data/summary/head_sources_<model>.json``.

``ov_neurons/firings/L<layer>.parquet`` + ``graph/context_ov_L<layer>.parquet`` (and ``context_ov_through_L<layer>.parquet``)
(``--parts ov``), a row per OV neuron pole (``neuron_lens.units.ov``): firing lens reads (``before_*``, ``attn_*``,
``pred``, ``n_firings``), aggregate source shares for ``v`` (value) and ``g`` (gate), ``v_pos_share``, and looked-at
metadata at every top firing (``src_pos``, ``src_share``, ``src_tokens``, ``src_contexts`` — the position whose residual
gives the largest share of the channel's mixed value past position 0, marked in ``⟪ ⟫``). Per-source ``context_driven``,
``context_with``, and read-through ``context_through`` edges (through DeltaNet QK neurons or softmax K/Q neurons;
``driven_q_mean_share`` stays on the unit table) live in ``graph/``. Per layer in ``data/summary/ov_sources_<model>.json``.
``--parts ov_through`` computes only the read-through edges (``graph/context_ov_through_L<layer>.parquet``) and
``driven_q_mean_share`` in ``ov_neurons/firings/L<layer>.parquet``.

``experts/firings.parquet`` + ``graph/context_experts_L<layer>.parquet`` (``--parts experts``, a sparse model's), a row
per expert, in one pass over the documents holding an expert's top firing: firing lens reads (``before_*``, ``mlp_*``,
``write_*``, ``pred``, ``n_firings``) folded with aggregate source shares for ``o`` (output) and ``r`` (router margin),
with ``context_driven`` and ``context_with`` edges in ``graph/context_experts_L<layer>.parquet``. Per layer in
``data/summary/expert_sources_<model>.json``.

``qk_neurons/firings/L<layer>.parquet`` + ``graph/context_qk_L<layer>.parquet`` (``--parts qk``), long format (``4W``
rows via ``qk_sided_keys``: ``side="k"`` ``+``/``−``, then ``side="q"`` ``+``/``−``): firing lens reads (``before_*``,
``src_*``, ``attn_*``, ``write_*``, ``pred``, ``card_write_R_*``, ``n_firings``) folded with aggregate source shares
(``n_contexts``, ``emb_share``, ``mlp_share``, ``head_share``, ``const_share``) and query top-writer metadata
(``src_pos``, ``src_share``, ``src_tokens``, ``src_contexts``). Per-source ``context_driven``, ``context_with``, and
``context_feed`` (to OV neurons) edges live in ``graph/context_qk_L<layer>.parquet``. Per layer in
``data/summary/qk_sources_<model>.json``.

``k_neurons/firings/L<layer>.parquet``, ``q_neurons/firings/L<layer>.parquet``, and ``graph/context_kq_L<layer>.parquet``
(``--parts kq``: a softmax attention's K and Q neurons, ``neuron_lens.units.kq``): firing lens reads (``before_*``,
``write_*``, ``pred``, ``n_firings``) folded with aggregate source shares (``n_contexts``, ``emb_share``, ``mlp_share``,
``head_share``, ``const_share``) and per-firing attention match metadata (``match_pos``, ``match_head`` for K,
``match_share``, ``self_share``, ``match_tokens``, ``match_contexts``). Per-source ``context_driven``, ``context_with``,
``context_feed`` (to OV neurons), and ``context_match`` (K↔Q partner matches) edges live in
``graph/context_kq_L<layer>.parquet``. Per layer in ``data/summary/kq_sources_<model>.json``.

The MLP neurons' pass saves every ``--save-minutes`` and resumes there; the checkpoints go with the tables.

A sparse MLP's neurons (``neuron_lens.models.experts``): their activations are gathered at the positions some firing
sits at, their writes read a layer at a time from the experts' own weights (``sources.Stream``), and a firing's map
carries its routing weight (``firings``); a routed pole's shares don't (it multiplies the activation and each source's
part alike). The state grows with the MLP neurons: per layer, ``P·f · d · 4`` bytes a site for the firings' sums (2.2 GB
for each of Qwen3.5-35B-A3B's three sites a layer, 260 GB for its 40 layers) and about ``P·f · N_CONTEXTS · RANK · 8`` for
the sources' candidates (2.7 GB a layer), on the CPU: run such a model a few layers at a time (``--layers``). On CUDA,
when the fp32 weights exceed 55% of VRAM (or with ``--cast`` / ``--offload N``), decoder layers stay in their checkpoint
half dtype (or pinned host memory) and upcast one layer at a time to fp32 (``sources.load_fp32_stack``), fitting 27B–35B
models on an 80 GB GPU with bit-identical weights.

    python scripts/pipeline/firings.py [--detach] [--layers a-b] [--docs N] [--batch-docs 32] [--parts mlp,heads,ov,qk,kq,experts]

``--docs N`` is a smoke test: only the first N documents, printing what it collected, writing no table.
"""
import argparse
import gc
import json
import time
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neuron_lens import device as dev_util
from neuron_lens.data import corpus, graph, metadata
from neuron_lens.estimator import lenses, metric
from neuron_lens.models import experts, geometry, registry
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons
from neuron_lens.data.catalog import (
    MODEL,
    N_CONTEXTS,
    TOP,
    batch_contexts,
    column,
    documents,
    expert_keys,
    expert_table,
    fixed,
    flat_doc_index,
    head_keys,
    head_table,
    neuron_keys,
    neuron_table,
    put,
    qk_sided_keys,
    round_tf32,
    site_signs,
    tokenizer,
    vocab,
    write,
    write_table,
)
from neuron_lens.data.firings import (
    Accumulator,
    ExpertAccumulator,
    HeadAccumulator,
    firing_plan,
    head_firing_plan,
)
from neuron_lens.units.mlp import softcap
from neuron_lens.paths import DATA, SUMMARY, atomic_save, detach
from neuron_lens.units.readout import layer_reads, load as load_readout, s_tops
from neuron_lens.sources import (
    OVSources,
    ExpertSources,
    HeadSources,
    KQSources,
    QKSources,
    Sources,
    Stream,
    load_fp32_stack,
    remove_fp32,
    restore_fp32,
    run_fused,
)

R_FIT, S_FIT = lenses.fits(MODEL)
STEM = registry.stem(MODEL)
CAP = softcap(MODEL)


def layer_plan(layer: int) -> tuple:
    t = pq.read_table(neuron_table("acts", layer), columns=["top_doc", "top_pos", "top_val"])
    return firing_plan(column(t, "top_doc").long(), column(t, "top_pos").long(), column(t, "top_val"))


def state_paths(lo: int, hi: int, n_layers: int) -> dict[str, object]:
    """Per-layer-group checkpoint paths so ``--parts mlp --layers a-b`` never collides across groups."""
    suf = "" if (lo, hi) == (0, n_layers - 1) else f"-L{lo}-{hi}"
    return {name: DATA / "acts" / f"{STEM}{suf}-{name}.pt" for name in ("firings", "sources")}


def save(paths: dict, name: str, meta: dict, state: dict, next_doc: int) -> None:
    atomic_save({"meta": meta, "state": state, "next_doc": next_doc}, paths[name])


def collect(args, layers: list[int], docs: list[torch.Tensor], n_layers: int) -> tuple[Accumulator, Sources, dict]:
    dev_util.enable_tf32(args.device)
    paths = state_paths(layers[0], layers[-1], n_layers)
    stack = load_fp32_stack(MODEL, args.device, offload=args.offload, cast=True if args.cast else None)
    cfg = stack.config
    acc = Accumulator({l: layer_plan(l) for l in layers}, geometry.n_poles(MODEL) * experts.stack_width(stack), cfg.hidden_size,
                      args.device)
    src = Sources(stack, layers, args.device, sum(len(d) for d in docs), batch_docs=args.batch_docs)
    meta = {"model": MODEL, "layers": layers, "top": TOP, "docs": len(docs)}
    next_doc = 0
    if args.docs is None and all(p.exists() for p in paths.values()):  # saved one after the other: a save cut short between them can't resume
        saved = {name: torch.load(p, weights_only=False, map_location="cpu", mmap=True) for name, p in paths.items()}
        if any(s["meta"] != meta for s in saved.values()) or saved["firings"]["next_doc"] != saved["sources"]["next_doc"]:
            raise SystemExit(f"{[str(p) for p in paths.values()]} don't resume this pass: move them to start afresh")
        acc.load(saved["firings"]["state"])
        src.load(saved["sources"]["state"])
        next_doc = saved["firings"]["next_doc"]
        del saved
    hooks = acc.hooks(stack) + src.hooks()
    batches = list(range(next_doc, len(docs), args.batch_docs))
    saved_at, t0, tokens = time.monotonic(), time.perf_counter(), 0
    for i, a in enumerate(batches):
        b = min(a + args.batch_docs, len(docs))
        ids, mask = corpus.batch(docs[a:b])
        T = ids.shape[1]
        acc.begin(a, b)
        src.locate(a, b, T)
        with torch.inference_mode():
            try:
                stack(input_ids=ids.to(args.device), attention_mask=mask.to(args.device), use_cache=False)
            finally:
                restore_fp32(stack)
        acc.flush()
        src.split()
        tokens += int(mask.sum())
        last = i + 1 == len(batches)
        # Mid-run periodic checkpoints only: skip dumping 20-70 GB on the final batch right before tables() + unlink().
        if args.docs is None and args.save_minutes > 0 and (not last) and time.monotonic() - saved_at > 60 * args.save_minutes:
            save(paths, "firings", meta, acc.state(), b)
            save(paths, "sources", meta, src.state(), b)
            saved_at = time.monotonic()
        if i % 20 == 0 or last:
            print(f"{time.strftime('%H:%M:%S')} batch {i + 1}/{len(batches)}, {tokens / (time.perf_counter() - t0):.0f} tokens/s", flush=True)
    for h in hooks:
        h.remove()
    remove_fp32(stack)
    src.stack = src.flow = None
    acc.weights, acc.map, acc.scale = {}, {}, {}
    del stack
    gc.collect()
    dev_util.empty_cache(args.device)
    return acc, src, paths


def widen(x: torch.Tensor, fired: torch.Tensor, pad) -> torch.Tensor:
    """``[n, k]`` rows of the poles that fired as ``[P·f, k]``, the others padded."""
    out = torch.full((len(fired), x.shape[1]), pad, dtype=x.dtype)
    out[fired] = x.cpu()
    return out


def readout(dev) -> tuple:
    """``(keep, unembed, gamma, emb)``: the kept tokens, their unembedding rows, the final norm's scale and their
    centred embeddings, as the reads take them."""
    return load_readout(MODEL, dev)


LENS_CHUNK = 8  # layers per lens-loading chunk during table building (caps host RAM/VRAM on deep wide models)


def _r_out_limit() -> int:
    n = registry.text_config(MODEL).num_hidden_layers
    if registry.is_bar(MODEL):
        return n
    if R_FIT not in ("home", "composite") and f"-L{n}-" in R_FIT:
        return n
    if registry.is_daughter(MODEL) and R_FIT == "home":
        return n
    return n - 1


def _drop_layer_sources(src, l: int) -> None:
    """Release per-layer host accumulators on a source object once layer ``l``'s tables are built."""
    for c in src.channels:
        src.sparse[c].pop(l, None)
        src.ov[c].pop(l, None)
    src.sparse["with"].pop(l, None)
    for attr in ("by_qk", "by_k", "by_q", "feeds", "write", "wcard"):
        d = getattr(src, attr, None)
        if isinstance(d, dict):
            d.pop(l, None)


def _clear_src_caches(src) -> None:
    """Release read/basis caches on a source object once its forward pass has finished."""
    src.stack = src.flow = None
    for attr in ("bases", "read", "const", "const_pre", "_ov_syn_cache"):
        d = getattr(src, attr, None)
        if isinstance(d, dict):
            d.clear()


def _load_mlp_lenses(layers: list[int], dev) -> tuple[dict, dict, dict, dict, dict, dict]:
    """Slice-only MLP/expert lenses and out-side S Hessians keyed by layer index."""
    want = sorted(set(layers))
    if not want:
        return {}, {}, {}, {}, {}, {}
    r_out_lim = _r_out_limit()
    r_out_layers = [l for l in want if l < r_out_lim]
    J_out_t = lenses.conditioned_lens(MODEL, "R_out", R_FIT, device=dev, layers=r_out_layers) if r_out_layers else None
    J_mid_t = lenses.conditioned_lens(MODEL, "R_mid", R_FIT, device=dev, layers=want)
    K_mid_t = lenses.raw_lens(MODEL, "S_mid", S_FIT, layers=want)
    K_out_t = lenses.raw_lens(MODEL, "S_out", S_FIT, layers=want)
    HS_mid_t, _ = lenses.hess_pair(MODEL, "S_mid", S_FIT, hess_side="out", layers=want)
    HS_out_t, _ = lenses.hess_pair(MODEL, "S_out", S_FIT, hess_side="out", layers=want)
    J_out = {l: J_out_t[i] for i, l in enumerate(r_out_layers)}
    J_mid = {l: J_mid_t[i] for i, l in enumerate(want)}
    K_mid = {l: K_mid_t[i] for i, l in enumerate(want)}
    K_out = {l: K_out_t[i] for i, l in enumerate(want)}
    HS_mid_o = {l: HS_mid_t[i] for i, l in enumerate(want)}
    HS_out_o = {l: HS_out_t[i] for i, l in enumerate(want)}
    return J_out, J_mid, K_mid, K_out, HS_mid_o, HS_out_o


def _load_mixer_lenses(layers: list[int], dev) -> tuple[dict, dict, dict, dict, dict, dict]:
    """Slice-only mixer lenses and out-side S Hessians keyed by layer index (``K_out`` / ``HS_out_o`` by ``l - 1``)."""
    want = sorted(set(layers))
    if not want:
        return {}, {}, {}, {}, {}, {}
    is_bar = registry.is_bar(MODEL)
    in_r_layers = [l for l in want if l > 0 or is_bar]
    in_s_layers = [l - 1 for l in want if l > 0]
    J_in_t = lenses.attn_in_lens(MODEL, "R", R_FIT, conditioned=True, device=dev, layers=in_r_layers) if in_r_layers else None
    K_out_t = lenses.raw_lens(MODEL, "S_out", S_FIT, layers=in_s_layers) if in_s_layers else None
    HS_out_t = lenses.hess_pair(MODEL, "S_out", S_FIT, hess_side="out", layers=in_s_layers)[0] if in_s_layers else None
    J_w_t = lenses.head_write_lens(MODEL, "R", R_FIT, conditioned=True, device=dev, layers=want)
    K_w_t = lenses.head_write_lens(MODEL, "S", S_FIT, conditioned=False, layers=want)
    HS_w_t, _ = lenses.head_write_hess(MODEL, "S", S_FIT, hess_side="out", layers=want)
    J_in = {l: J_in_t[i] for i, l in enumerate(in_r_layers)}
    K_out = {idx: K_out_t[i] for i, idx in enumerate(in_s_layers)}
    HS_out_o = {idx: HS_out_t[i] for i, idx in enumerate(in_s_layers)}
    J_w = {l: J_w_t[i] for i, l in enumerate(want)}
    K_w = {l: K_w_t[i] for i, l in enumerate(want)}
    HS_w_o = {l: HS_w_t[i] for i, l in enumerate(want)}
    return J_in, K_out, HS_out_o, J_w, K_w, HS_w_o


def tables(acc: Accumulator, src: Sources, layers: list[int], dev) -> None:
    rd = readout(dev)
    summary = {}
    for ci in range(0, len(layers), LENS_CHUNK):
        chunk = layers[ci:ci + LENS_CHUNK]
        J_out, J_mid, K_mid, K_out, HS_mid_o, HS_out_o = _load_mlp_lenses(chunk, dev)
        for l in chunk:
            t0 = time.perf_counter()
            cnt = acc.count[l].cpu()
            fired = cnt > 0
            m = {k: v[fired].to(dev) for k, v in acc.means(l).items()}
            cols = neuron_keys(l, len(fired) // geometry.n_poles(MODEL))
            cols["n_firings"] = pa.array(cnt.to(torch.int16).numpy())
            gains = acc.gains(l)
            cols["parallel"], cols["orthogonal"] = pa.array(gains[:, 0].numpy()), pa.array(gains[:, 1].numpy())
            read_means(cols, "before", m["before"], fired, J_mid[l], K_mid[l], rd, sigma_out=HS_mid_o[l])
            read_means(cols, "mlp", m["mlp"], fired, J_out.get(l), K_out[l], rd, sigma_out=HS_out_o[l])
            read_means(cols, "pred", m["pred"], fired, None, None, rd)
            d = src.dense[l]
            n = d["n"].sum().clamp_min(1)
            err = d["err"].item() if d["n"].sum() > 0 else float("nan")
            heads_n = n.cpu() if d["heads"].device.type == "cpu" else n
            summary[l] = {"firings": int(d["n"].sum()), "err": err, "emb": float(d["emb"].sum() / n),
                          "mlp": float(d["mlp"].sum() / n), "heads": float(d["heads"].sum() / heads_n), "const": float(d["const"].sum() / n)}
            print(f"L{l}: {summary[l]}", flush=True)
            scols, gtab = src.table(l)
            cols |= scols
            write(cols, neuron_table("firings", l))
            graph.write_graph(gtab, graph.graph_path("context_mlp", l))
            for site in acc.sum:
                acc.sum[site].pop(l, None)
            src.held.pop(l, None)
            src.dense.pop(l, None)
            _PK_CACHE.clear()
            J_out.pop(l, None)
            J_mid.pop(l, None)
            K_mid.pop(l, None)
            K_out.pop(l, None)
            HS_mid_o.pop(l, None)
            HS_out_o.pop(l, None)
            print(f"{time.strftime('%H:%M:%S')} firings L{l} in {time.perf_counter() - t0:.0f}s", flush=True)
        del J_out, J_mid, K_mid, K_out, HS_mid_o, HS_out_o
        gc.collect()
        dev_util.empty_cache(dev)
    p = SUMMARY / f"sources_{STEM}.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev |= {str(k): v for k, v in summary.items()}
    p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))


def source_smoke(src: Sources) -> None:
    for M in src.layers:
        d = src.dense[M]
        n = d["n"].sum().clamp_min(1)
        err = d["err"].item() if d["n"].sum() > 0 else float("nan")
        heads_n = n.cpu() if d["heads"].device.type == "cpu" else n
        print(f"L{M}: {{'firings': {int(d['n'].sum())}, 'err': {err}, 'emb': {float(d['emb'].sum() / n)}, "
              f"'mlp': {float(d['mlp'].sum() / n)}, 'heads': {float(d['heads'].sum() / heads_n)}, 'const': {float(d['const'].sum() / n)}}}",
              flush=True)
    if src.layers:
        src.table(src.layers[-1])  # exercise the merge on partial data


def over_docs(stack, acc: HeadAccumulator, docs: list[torch.Tensor], args, what: str) -> None:
    """One forward pass over ``docs``, ``acc`` hooked in, its rows' documents numbered from 0 in ``docs``."""
    hooks = acc.hooks(stack)
    batches = list(range(0, len(docs), args.batch_docs))
    t0, tokens = time.perf_counter(), 0
    for i, a in enumerate(batches):
        b = min(a + args.batch_docs, len(docs))
        ids, mask = corpus.batch(docs[a:b])
        acc.begin(a, b)
        with torch.inference_mode():
            try:
                stack(input_ids=ids.to(args.device), attention_mask=mask.to(args.device), use_cache=False)
            finally:
                restore_fp32(stack)
        acc.flush()
        tokens += int(mask.sum())
        if i % 40 == 0 or i + 1 == len(batches):
            print(f"{time.strftime('%H:%M:%S')} {what} batch {i + 1}/{len(batches)} ({len(docs)} docs), "
                  f"{tokens / max(1e-6, time.perf_counter() - t0):.0f} tokens/s", flush=True)
    for h in hooks:
        h.remove()


def ov_through(args, layers: list[int], docs: list[torch.Tensor]) -> None:
    """Compute OV read-through edges (``graph/context_ov_through_L<layer>.parquet``) and ``driven_q_mean_share`` in
    ``ov_neurons/firings/L<layer>.parquet`` alone (``OVSources.read_through``: DeltaNet QK neurons or softmax K/Q
    neurons), leaving the rest of each firing table unchanged."""
    if not layers:
        return
    dev_util.enable_tf32(args.device)
    stack = load_fp32_stack(MODEL, args.device, offload=args.offload, cast=True if args.cast else None)
    src = OVSources(stack, args.device, sum(len(d) for d in docs), layers)
    t0 = time.perf_counter()
    src.read_through(docs, args.batch_docs)
    print(f"{time.strftime('%H:%M:%S')} OV neurons: {int(src.count.sum())} firings read through in "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
    remove_fp32(stack)
    del stack
    src.stack = src.flow = None
    for l in layers:
        here = pa.array(ov_neurons.grid_rows(MODEL, l).numpy())
        rt_cols, through_tab = src.read_through_outputs(l)
        new = {k: v.take(here) for k, v in rt_cols.items()}
        if args.docs is not None:
            cnt = src.count[l * src.per_layer:(l + 1) * src.per_layer][ov_neurons.grid_rows(MODEL, l)]
            print(f"L{l}: {int((cnt > 0).sum())} OV neuron poles read through in {args.docs} documents; "
                  f"{through_tab.num_rows} read-through graph edges")
            continue
        graph.write_graph(through_tab, graph.graph_path("context_ov_through", l))
        if new:
            path = neuron_table("firings", l, site="ov")
            old = pq.read_table(path)
            cols = {k: old.column(k) for k in old.column_names if k != "driven_q_mean_share"}
            at = next((i for i, k in enumerate(cols) if k == "v_pos_share" or k.startswith("src_")), len(cols))
            items = list(cols.items())
            write_table(pa.table(dict(items[:at] + list(new.items()) + items[at:])), path)
        print(f"{time.strftime('%H:%M:%S')} graph/context_ov_through L{l} ({through_tab.num_rows} edges)", flush=True)


def ov_firings(args, layers: list[int], docs: list[torch.Tensor]) -> None:
    """``ov_neurons/firings/L<layer>.parquet`` (firing lens reads folded with source scalars and looked-at metadata)
    plus ``graph/context_ov_L<layer>.parquet`` (and ``context_ov_through``): one pass for both."""
    if not layers:
        return
    dev_util.enable_tf32(args.device)
    widths = {l: ov_neurons.width(MODEL, l) for l in layers}
    rows = {l: len(site_signs(MODEL, "ov")) * widths[l] for l in layers}  # each layer's own poles
    stack = load_fp32_stack(MODEL, args.device, offload=args.offload, cast=True if args.cast else None)
    empty = (torch.empty(0, dtype=torch.int32),) * 4
    acc = HeadAccumulator({l: empty for l in layers}, rows, stack.config.hidden_size, args.device,
                          centred=geometry.centred(MODEL), sites=("before", "attn", "pred"))
    src = OVSources(stack, args.device, sum(len(d) for d in docs), layers)
    t0 = time.perf_counter()
    dev_util.reset_peak_memory(args.device)
    src_w = src.W
    src.run(docs, args.source_batch, acc=acc, acc_row=lambda m, j, w=src_w: (j // w) * widths[m] + (j % w))
    peak = dev_util.memory_report(args.device)
    remove_fp32(stack)
    del stack
    _clear_src_caches(src)
    gc.collect()
    dev_util.empty_cache(args.device)
    print(f"{time.strftime('%H:%M:%S')} OV neurons: {int(src.count.sum())} firings' sources in {time.perf_counter() - t0:.0f}s{peak}", flush=True)
    summary = {M: v for M, v in src.summary().items() if M in layers}
    for M in sorted(summary)[::max(1, len(summary) // 8)]:
        print(f"L{M}: {summary[M]}", flush=True)
    print("largest error per channel:", {c: max((v[c]["err"] for v in summary.values()), default=float("nan")) for c in src.channels}, flush=True)
    if args.docs is not None:
        for l in layers:
            print(f"L{l}: {int((acc.count[l] > 0).sum())} OV neuron poles with a firing in {args.docs} documents")
            src.table(l)
        return
    ov_scols = {}
    for l in layers:
        ocols, gtab, through_tab = src.table(l)
        ov_scols[l] = ocols
        graph.write_graph(gtab, graph.graph_path("context_ov", l))
        if src.QW or src.kq:
            graph.write_graph(through_tab, graph.graph_path("context_ov_through", l))
        _drop_layer_sources(src, l)
    p = SUMMARY / f"ov_sources_{STEM}.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev |= {str(k): v for k, v in summary.items()}
    p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))
    del src
    gc.collect()
    rd = readout(args.device)
    is_bar = registry.is_bar(MODEL)
    for ci in range(0, len(layers), LENS_CHUNK):
        chunk = layers[ci:ci + LENS_CHUNK]
        J_in, K_out, HS_out_o, J_w, K_w, HS_w_o = _load_mixer_lenses(chunk, args.device)
        for l in chunk:
            t0 = time.perf_counter()
            cnt = acc.count[l].cpu()
            fired = cnt > 0
            m = {k: v[fired].to(args.device) for k, v in acc.means(l).items()}
            cols = neuron_keys(l, ov_neurons.width(MODEL, l), site="ov")
            cols["n_firings"] = pa.array(cnt.to(torch.int16).numpy())
            has_r_in = l > 0 or is_bar
            read_means(cols, "before", m["before"], fired, J_in[l] if has_r_in else None, K_out[l - 1] if l > 0 else None, rd,
                       sigma_out=HS_out_o[l - 1] if l > 0 else None, skip_r=not has_r_in)
            read_means(cols, "attn", m["attn"], fired, J_w[l], K_w[l], rd, sigma_out=HS_w_o[l])
            read_means(cols, "pred", m["pred"], fired, None, None, rd)
            cols |= ov_scols.pop(l)
            write(cols, neuron_table("firings", l, site="ov"))
            for site in acc.sum:
                acc.sum[site].pop(l, None)
            _PK_CACHE.clear()
            J_in.pop(l, None)
            J_w.pop(l, None)
            K_w.pop(l, None)
            HS_w_o.pop(l, None)
            if l > 0:
                K_out.pop(l - 1, None)
                HS_out_o.pop(l - 1, None)
            print(f"{time.strftime('%H:%M:%S')} ov_neurons/firings L{l} in {time.perf_counter() - t0:.0f}s", flush=True)
        del J_in, K_out, HS_out_o, J_w, K_w, HS_w_o
        gc.collect()
        dev_util.empty_cache(args.device)


class KQMatcher:
    """At each K and Q neuron pole's top firings, the other side of its strongest pairing in the attention (the module
    docstring's ``match_*``), sharing ``KQSources.run``'s ``kq_neurons.attend`` state per softmax layer with outputs
    kept on-device (0 GPU→CPU syncs per batch). Records ``match_partner_neuron``, ``match_partner_pole`` (int8, active
    pole of the partner at the matched position), and ``match_partner_share``."""

    def __init__(self, layers: list[int], tops: dict, docs: list[torch.Tensor], dev):
        """``tops[site, layer]``: the acts table's ``top_doc``, ``top_pos``, ``top_val`` ``[rows, TOP]``."""
        self.layers, self.docs, self.dev = layers, docs, torch.device(dev)
        self.plan, self.out = {}, {}
        for (site, l), (doc, pos, val) in tops.items():
            ok = (val > 0) & (doc < len(docs))
            row, k = ok.nonzero(as_tuple=True)
            d = doc[row, k]
            order = d.argsort(stable=True)
            self.plan[site, l] = (d[order], pos[row, k][order], row[order], k[order])
            self.out[site, l] = {"pos": torch.full(val.shape, -1, dtype=torch.int32, device=self.dev),
                                 "head": torch.full(val.shape, -1, dtype=torch.int16, device=self.dev),
                                 "partner": torch.full(val.shape, -1, dtype=torch.int32, device=self.dev),
                                 "partner_pole": torch.zeros(val.shape, dtype=torch.int8, device=self.dev),
                                 "partner_share": torch.full(val.shape, float("nan"), device=self.dev),
                                 "share": torch.full(val.shape, float("nan"), device=self.dev),
                                 "self": torch.full(val.shape, float("nan"), device=self.dev)}

    def match_state(self, l: int, prep, lens: torch.Tensor, bi: torch.Tensor, t: torch.Tensor,
                    j: torch.Tensor, rk: torch.Tensor, off_q: int, nw_k: int, nw_q: int,
                    *, side_idx: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor] | None:
        """Process all K and Q firings of layer ``l`` in this batch from ``prep`` (``kq_neurons.attend`` or
        ``kq_neurons.attend_bgdn``). For bGDN, returns ``{"q": q_feeds, "k": k_feeds}`` to avoid recomputing them in
        ``KQSources.look``."""
        if isinstance(prep, kq_neurons.DeltaKQState):
            return self._match_bgdn(l, prep, lens, bi, t, j, rk, off_q, nw_k, nw_q, side_idx=side_idx)
        p, K, Q, Kbar = prep.p, prep.K, prep.Q, prep.Kbar
        B, n, G, hd = K.shape
        H, rep = Q.shape[2], prep.rep
        ar = torch.arange(n, device=K.device)
        share_of = lambda x, den: torch.where(den > 0, x / den, float("nan"))  # noqa: E731
        is_q = None if side_idx is not None else (j >= off_q)
        for site in ("q", "k"):
            if side_idx is not None:
                sel = side_idx[site]
                if not len(sel):
                    continue
            else:
                sel = is_q if site == "q" else ~is_q
                if not sel.any():
                    continue
            bi_s, t_s, rk_s = bi[sel], t[sel], rk[sel].long()
            j_s = (j[sel] - off_q) if site == "q" else j[sel]
            nw = nw_q if site == "q" else nw_k
            f = (H if site == "q" else G) * hd
            unit = j_s % nw
            r_s = (j_s // nw) * f + unit
            h, c = unit // hd, unit % hd
            if site == "q":
                g = h // rep
                kap_t = kq_neurons.kap_at(prep, bi_s, t_s, h, c)  # [F, n]
                valid_k = (ar[None] >= 1) & (ar[None] <= t_s[:, None])
                kapbar_t = (kap_t * valid_k).sum(1) / valid_k.sum(1).clamp_min(1).float()
                terms = p[bi_s, h, t_s] * Q[bi_s, t_s, h, c][:, None] * (kap_t - kapbar_t[:, None])
                terms = terms.masked_fill((ar[None] > t_s[:, None]) | (ar[None] == 0), 0.0)
                den = terms.clamp_min(0).sum(1)
                own = terms.gather(1, t_s[:, None])[:, 0]
                best, s = terms.masked_fill((ar[None] >= t_s[:, None]) | (ar[None] == 0), -torch.inf).max(1)
                ok = best > 0
                is_prev = (c < prep.shift) if prep.shift > 0 else torch.zeros_like(c, dtype=torch.bool)
                mpos = torch.where(ok, torch.where(is_prev, (s - 1).clamp_min(-1), s), -1)
                mhead = torch.full_like(s, -1)
                share = torch.where(ok, share_of(best, den), float("nan"))
                s_c = s.clamp_min(0)
                q_val = Q[bi_s, t_s, h, c]
                if prep.cos is None:
                    M_row = kq_neurons.pair_row(prep, h, c, t_s, s_c)  # [F, hd]
                    parts = q_val[:, None] * M_row * (K[bi_s, s_c, g] - Kbar[bi_s, t_s, g])
                else:
                    from relp.layers.norms import _rope
                    F_n = len(s_c)
                    MK_s = kq_neurons.pair_row(prep, h, c, t_s, s_c) * K[bi_s, s_c, g]
                    b_vec = prep.b["q"]["A"][h, :, c]
                    if prep.B is not None:
                        b_vec = torch.einsum("fd,fde->fe", b_vec, prep.B[h])
                    b_rot = _rope(b_vec, prep.cos[t_s], prep.sin[t_s])  # [F, hd]
                    Ak = prep.b["k"]["A"]  # [G, hd, hd]
                    m_rot, d_free, half = kq_neurons._rope_rot_mask(prep.cos, prep.sin, hd)
                    MK_bar = torch.zeros((F_n, hd), device=K.device, dtype=K.dtype)
                    if len(d_free):
                        j_free = (Ak[:, d_free, :].abs().amax((0, 1)) > 0).nonzero(as_tuple=False).squeeze(1)
                        if len(j_free):
                            Ak_free = Ak[:, d_free, :][:, :, j_free]
                            order_g = g.argsort()
                            counts_g = torch.bincount(g, minlength=G).tolist()
                            mk_free = K.new_empty(F_n, len(j_free))
                            off = 0
                            for g_i, cnt in enumerate(counts_g):
                                if cnt:
                                    idx = order_g[off:off + cnt]
                                    M_free = (b_rot[idx][:, d_free] @ Ak_free[g_i]).mul_(prep.scale)
                                    mk_free[idx] = M_free * Kbar[bi_s[idx], t_s[idx], g_i][:, j_free]
                                    off += cnt
                            MK_bar[:, j_free] = mk_free
                    if len(m_rot):
                        d_rot = torch.cat([m_rot, m_rot + half])
                        j_rot = (Ak[:, d_rot, :].abs().amax((0, 1)) > 0).nonzero(as_tuple=False).squeeze(1)
                        if len(j_rot):
                            r, nj = len(m_rot), len(j_rot)
                            cos_r, sin_r = prep.cos[:, m_rot], prep.sin[:, m_rot]  # [n, r]
                            bg = bi_s * G + g
                            order = bg.argsort()
                            counts = torch.bincount(bg, minlength=B * G).tolist()
                            spans = []
                            off = 0
                            for bg_id, cnt in enumerate(counts):
                                if cnt:
                                    spans.append((bg_id, off, off + cnt))
                                    off += cnt
                            b1_all, b2_all = b_rot[:, m_rot], b_rot[:, m_rot + half]
                            mk_rot = K.new_zeros(F_n, nj)
                            bg_chunk = max(1, (4 * 2**20) // max(1, n * r * nj))
                            f_chunk = max(1, (8 * 2**20) // max(1, r * nj))
                            for c0 in range(0, len(spans), bg_chunk):
                                sub_sp = spans[c0:c0 + bg_chunk]
                                u_bi = torch.tensor([x[0] // G for x in sub_sp], dtype=torch.long, device=K.device)
                                u_g = torch.tensor([x[0] % G for x in sub_sp], dtype=torch.long, device=K.device)
                                K_sub = K[u_bi, :, u_g][..., j_rot].clone()  # [C, n, nj]
                                K_sub[:, 0] = 0
                                cs_c = (cos_r[None, :, :, None] * K_sub[:, :, None, :]).cumsum(1)  # [C, n, r, nj]
                                cs_s = (sin_r[None, :, :, None] * K_sub[:, :, None, :]).cumsum(1)  # [C, n, r, nj]
                                del K_sub
                                A1 = Ak[u_g][:, m_rot, :][:, :, j_rot]  # [C, r, nj]
                                A2 = Ak[u_g][:, m_rot + half, :][:, :, j_rot]  # [C, r, nj]
                                P1 = cs_c * A1[:, None] - cs_s * A2[:, None]
                                P2 = cs_s * A1[:, None] + cs_c * A2[:, None]
                                del cs_c, cs_s
                                idx_c = order[sub_sp[0][1]:sub_sp[-1][2]]
                                rep_c = torch.tensor([x[2] - x[1] for x in sub_sp], dtype=torch.long, device=K.device)
                                loc_bg = torch.arange(len(sub_sp), device=K.device).repeat_interleave(rep_c)
                                tl = t_s[idx_c]
                                for f0 in range(0, len(idx_c), f_chunk):
                                    f1 = min(f0 + f_chunk, len(idx_c))
                                    sub = idx_c[f0:f1]
                                    lb = loc_bg[f0:f1]
                                    t_sub = tl[f0:f1]
                                    rot_sum = (torch.einsum("fm,fmj->fj", b1_all[sub], P1[lb, t_sub])
                                               + torch.einsum("fm,fmj->fj", b2_all[sub], P2[lb, t_sub]))
                                    mk_rot[sub] = rot_sum * (prep.scale / t_sub.clamp_min(1).float())[:, None]
                                del P1, P2
                            MK_bar[:, j_rot] += mk_rot
                    parts = q_val[:, None] * (MK_s - MK_bar)
                pv, pj = parts.max(1)
                partner = torch.where(ok, g * hd + pj, -1)
                pk_val = K[bi_s, s_c, g, pj]
                partner_pole = torch.where(ok, torch.where(pk_val >= 0, 1, -1), 0)
                q_logit_diff = q_val * (kap_t.gather(1, s_c[:, None])[:, 0] - kapbar_t)
                partner_share = torch.where(ok, share_of(pv, q_logit_diff), float("nan"))
            else:
                hs = h[:, None] * rep + torch.arange(rep, device=K.device)
                g, b2 = h, bi_s[:, None]
                is_prev = (c < prep.shift) if prep.shift > 0 else torch.zeros_like(c, dtype=torch.bool)
                slot = torch.where(is_prev, t_s + 1, t_s)
                slot_valid = slot < lens[bi_s]
                slot_c = slot.clamp_max(n - 1)
                Pk = p[b2, hs, :, slot_c[:, None]]
                Lc = kq_neurons.lam_at(prep, bi_s, slot_c, g, c)  # [F, rep, n]
                Kdiff = prep.K_raw[bi_s, t_s, g, c][:, None] - Kbar[bi_s, :, g, c]
                later = (ar <= t_s[:, None]) | (ar >= lens[bi_s][:, None]) | (~slot_valid[:, None])
                terms = (Pk * Lc * Kdiff[:, None]).masked_fill(later[:, None], -torch.inf)
                best, at_ = terms.flatten(1).max(1)
                hi_, tq = at_ // n, at_ % n
                hq = hs.gather(1, hi_[:, None])[:, 0]
                tq_c = tq.clamp_min(0)
                lam_full = kq_neurons.lam_for_query(prep, bi_s, tq_c, hq, c)  # [F, n]
                full = p[bi_s, hq, tq_c] * lam_full * (K[bi_s, :, g, c] - Kbar[bi_s, tq_c, g, c][:, None])
                full = full.masked_fill((ar[None] > tq_c[:, None]) | (ar[None] == 0), 0.0)
                ok = best > 0
                share = torch.where(ok, share_of(best, full.clamp_min(0).sum(1)), float("nan"))
                mpos, mhead = torch.where(ok, tq, -1), torch.where(ok, hq, -1)
                M_col = kq_neurons.pair_col(prep, hq, g, c, tq_c, slot_c)  # [F, hd]
                parts = M_col * Q[bi_s, tq_c, hq] * Kdiff.gather(1, tq_c[:, None])
                pv, pi = parts.max(1)
                partner = torch.where(ok, hq * hd + pi, -1)
                pq_val = Q[bi_s, tq_c, hq, pi]
                partner_pole = torch.where(ok, torch.where(pq_val >= 0, 1, -1), 0)
                lam_match = Lc.gather(1, hi_[:, None, None].expand(-1, 1, n))[:, 0].gather(1, tq_c[:, None])[:, 0]
                partner_share = torch.where(ok, share_of(pv, lam_match * Kdiff.gather(1, tq_c[:, None])[:, 0]), float("nan"))
                Lc_self = Lc.gather(2, t_s[:, None, None].expand(-1, rep, 1))[:, :, 0]
                pq_ = p[b2, hs, t_s[:, None], t_s[:, None]] * Lc_self * Kdiff.gather(1, t_s[:, None])
                own, oi = pq_.max(1)
                ho = hs.gather(1, oi[:, None])[:, 0]
                lam_own = kq_neurons.lam_for_query(prep, bi_s, t_s, ho, c)  # [F, n]
                fo = p[bi_s, ho, t_s] * lam_own * (K[bi_s, :, g, c] - Kbar[bi_s, t_s, g, c][:, None])
                den = fo.masked_fill((ar[None] > t_s[:, None]) | (ar[None] == 0), 0.0).clamp_min(0).sum(1)
                own = torch.where(is_prev, torch.zeros_like(own), own)
            o = self.out[site, l]
            o["pos"][r_s, rk_s] = mpos.int()
            o["head"][r_s, rk_s] = mhead.to(torch.int16)
            o["partner"][r_s, rk_s] = partner.int()
            o["partner_pole"][r_s, rk_s] = partner_pole.to(torch.int8)
            o["partner_share"][r_s, rk_s] = partner_share.float()
            o["share"][r_s, rk_s] = share.float()
            o["self"][r_s, rk_s] = share_of(own.clamp_min(0), den).float()
        return None

    def _match_bgdn(self, l: int, prep: kq_neurons.DeltaKQState, lens: torch.Tensor, bi: torch.Tensor, t: torch.Tensor,
                    j: torch.Tensor, rk: torch.Tensor, off_q: int, nw_k: int, nw_q: int,
                    *, side_idx: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        """Exact Q↔K matching for a bilinear GDN layer (``kq_neurons.DeltaKQState``); also returns
        ``{"q": q_feeds, "k": k_feeds}`` (``[F_side, rep * dv]``) so ``KQSources.look`` reuses them directly."""
        un = prep.un
        B, n, Hk, dk = prep.K.shape
        rep, dv = prep.rep, un.u.shape[-1]
        dev = prep.K.device
        ar = torch.arange(n, device=dev)
        share_of = lambda x, den: torch.where(den > 0, x / den, float("nan"))  # noqa: E731
        is_q = None if side_idx is not None else (j >= off_q)
        bgdn_feeds: dict[str, torch.Tensor] = {}
        for site in ("q", "k"):
            if side_idx is not None:
                sel = side_idx[site]
                if not len(sel):
                    continue
            else:
                sel = is_q if site == "q" else ~is_q
                if not sel.any():
                    continue
            bi_s, t_s, rk_s = bi[sel], t[sel], rk[sel].long()
            j_s = (j[sel] - off_q) if site == "q" else j[sel]
            nw = nw_q if site == "q" else nw_k
            f = Hk * dk
            unit = j_s % nw
            r_s = (j_s // nw) * f + unit
            h, c = unit // dk, unit % dk
            vs = h[:, None] * rep + torch.arange(rep, device=dev)  # [F, rep]
            b2 = bi_s[:, None]
            G = un.gc[b2, vs]  # [F, rep, n]
            if site == "q":
                late = ar[None] > t_s[:, None]
                gam = (G.gather(2, t_s[:, None, None].expand(-1, rep, 1)) - G).masked_fill(late[:, None], float("-inf")).exp()
                q_val = prep.Q[bi_s, t_s, h, c]  # [F]
                alpha = q_val[:, None] * torch.einsum("fj,frj->fr", prep.M[h, c], prep.K[bi_s, :, h])  # [F, n]
                w = gam * alpha[:, None, :]  # [F, rep, n]
                g_t = un.gate[b2, t_s[:, None], vs]  # [F, rep, dv]
                # F-chunked batched einsum capped at ~64 MB: zero GPU→CPU syncs and bounded peak VRAM.
                F_s = len(bi_s)
                chunk = max(1, (16 * 2**20) // max(1, rep * n * dv))
                part = torch.empty(F_s, rep, dv, device=dev)
                y_r = torch.empty(F_s, rep, n, device=dev)
                for s0 in range(0, F_s, chunk):
                    s1 = min(s0 + chunk, F_s)
                    u_sel = un.u[b2[s0:s1], vs[s0:s1]]  # [c, rep, n, dv]
                    p_c = torch.einsum("fvr,fvrd->fvd", w[s0:s1], u_sel) * g_t[s0:s1]
                    part[s0:s1] = p_c
                    y_r[s0:s1] = torch.einsum("fvrd,fvd->fvr", u_sel, g_t[s0:s1] * p_c)
                bgdn_feeds["q"] = part.flatten(1)
                pnorm2 = part.pow(2).sum((1, 2)).clamp_min(1e-30)
                terms = (w * y_r).sum(1) / pnorm2[:, None]  # [F, n]
                terms = terms.masked_fill((ar[None] > t_s[:, None]) | (ar[None] == 0), 0.0)
                den = terms.clamp_min(0).sum(1)
                own = terms.gather(1, t_s[:, None])[:, 0]
                best, s = terms.masked_fill((ar[None] >= t_s[:, None]) | (ar[None] == 0), -torch.inf).max(1)
                ok = best > 0
                mpos = torch.where(ok, s, -1)
                mhead = torch.full_like(s, -1)
                share = torch.where(ok, share_of(best, den), float("nan"))
                s_c = s.clamp_min(0)
                # Split winning writer s exactly across K neurons j via M[h, c, j] * K[s, h, j]
                a_s = alpha.gather(1, s_c[:, None])[:, 0]
                sgn_a = torch.where(a_s >= 0, 1.0, -1.0)
                parts = sgn_a[:, None] * q_val[:, None] * prep.M[h, c] * prep.K[bi_s, s_c, h]  # [F, dk]
                pv, pj = parts.max(1)
                partner = torch.where(ok, h * dk + pj, -1)
                pk_val = prep.K[bi_s, s_c, h, pj]
                partner_pole = torch.where(ok, torch.where(pk_val >= 0, 1, -1), 0)
                partner_share = torch.where(ok, share_of(pv, a_s.abs()), float("nan"))
            else:
                ar_drop = (ar[None] < t_s[:, None]) | (ar[None] >= lens[bi_s][:, None])
                ahead = (G - G.gather(2, t_s[:, None, None].expand(-1, rep, 1))).masked_fill(ar_drop[:, None], float("-inf")).exp()
                qr_c = prep.q_rot[bi_s, :, h, c]  # [F, n]
                w = ahead * qr_c[:, None, :]  # [F, rep, n]
                u_t = un.u[b2, vs, t_s[:, None]]  # [F, rep, dv]
                k_val = prep.K[bi_s, t_s, h, c]  # [F]
                # Single F-chunked gather of un.gate computes both ||u_t ⊙ gate_u|| and bgdn_k_feeds' gsum.
                F_s = len(bi_s)
                gate_t = un.gate.transpose(1, 2)  # [B, Hv, n, dv] (view)
                u_t2 = u_t.pow(2)
                chunk = max(1, (16 * 2**20) // max(1, rep * n * dv))
                ug_norm = torch.empty(F_s, rep, n, device=dev)
                gsum = torch.empty(F_s, rep, dv, device=dev)
                for s0 in range(0, F_s, chunk):
                    s1 = min(s0 + chunk, F_s)
                    g_sel = gate_t[b2[s0:s1], vs[s0:s1]]  # [c, rep, n, dv]
                    ug_norm[s0:s1] = torch.einsum("fvd,fvnd->fvn", u_t2[s0:s1], g_sel.square()).clamp_min(0).sqrt()
                    gsum[s0:s1] = torch.einsum("fvu,fvud->fvd", w[s0:s1], g_sel)
                bgdn_feeds["k"] = (k_val[:, None, None] * u_t * gsum).flatten(1)
                terms_v = (w * k_val[:, None, None]).abs() * ug_norm  # [F, rep, n]
                terms_v = terms_v.masked_fill(ar_drop[:, None], 0.0)
                den = terms_v.sum((1, 2))
                own = terms_v.gather(2, t_s[:, None, None].expand(-1, rep, 1)).sum(1)[:, 0]
                later = (ar[None] <= t_s[:, None]) | (ar[None] >= lens[bi_s][:, None])
                best, at_ = terms_v.masked_fill(later[:, None], -torch.inf).flatten(1).max(1)
                hi_, tq = at_ // n, at_ % n
                hq = vs.gather(1, hi_[:, None])[:, 0]
                ok = best > 0
                mpos, mhead = torch.where(ok, tq, -1), torch.where(ok, hq, -1)
                share = torch.where(ok, share_of(best, den), float("nan"))
                tq_c = tq.clamp_min(0)
                qr_tq = qr_c.gather(1, tq_c[:, None])[:, 0]
                sgn_q = torch.where(qr_tq >= 0, 1.0, -1.0)
                # Split q_rot[tq, h, c] = Σ_i Q_i(tq) * M[h, i, c] across Q neurons i
                parts = sgn_q[:, None] * prep.Q[bi_s, tq_c, h] * prep.M[h, :, c]  # [F, dk]
                pv, pi = parts.max(1)
                partner = torch.where(ok, h * dk + pi, -1)
                pq_val = prep.Q[bi_s, tq_c, h, pi]
                partner_pole = torch.where(ok, torch.where(pq_val >= 0, 1, -1), 0)
                partner_share = torch.where(ok, share_of(pv, qr_tq.abs()), float("nan"))
            o = self.out[site, l]
            o["pos"][r_s, rk_s] = mpos.int()
            o["head"][r_s, rk_s] = mhead.to(torch.int16)
            o["partner"][r_s, rk_s] = partner.int()
            o["partner_pole"][r_s, rk_s] = partner_pole.to(torch.int8)
            o["partner_share"][r_s, rk_s] = partner_share.float()
            o["share"][r_s, rk_s] = share.float()
            o["self"][r_s, rk_s] = share_of(own.clamp_min(0), den).float()
        return bgdn_feeds

    def finalize(self) -> None:
        """Move accumulated on-device match tensors to CPU once after the pass."""
        for key, o in self.out.items():
            self.out[key] = {k: v.cpu() for k, v in o.items()}

    def _flat_docs(self) -> tuple[np.ndarray, np.ndarray]:
        docs = self.docs or []
        if getattr(self, "_flat_docs_src", None) is not docs:
            self._flat_docs_cache = flat_doc_index(docs)
            self._flat_docs_src = docs
        return self._flat_docs_cache

    def columns(self, site: str, l: int, top_doc: torch.Tensor, top_pos: torch.Tensor) -> dict:
        """Match metadata folded into ``firings``: ``match_pos`` (int16), ``match_head`` (int16, a K neuron's),
        ``match_share`` (tf32-rounded float32), ``self_share``, ``match_tokens``, ``match_contexts`` (native
        ``list<string>``). Unit-to-unit match links go to ``graph/`` (``graph()``)."""
        o = self.out[site, l]
        cols = {"match_pos": fixed(o["pos"].to(torch.int16))}
        if site == "k":
            cols["match_head"] = fixed(o["head"].to(torch.int16))
        cols["match_share"] = fixed(round_tf32(o["share"]))
        cols["self_share"] = pa.array(o["self"].nanmean(1).numpy(), pa.float32())
        docs = self.docs or []
        n_docs = len(docs)
        flat_np, start_np = self._flat_docs()
        v = vocab()
        doc_np, mp_np = top_doc.cpu().numpy(), o["pos"].cpu().numpy()
        valid = (mp_np >= 0) & (doc_np >= 0) & (doc_np < n_docs)
        tok_ids = np.full(mp_np.shape, -1, dtype=np.int64)
        if valid.any():
            tok_ids[valid] = flat_np[start_np[doc_np[valid]] + mp_np[valid]]
        cols["match_tokens"] = pa.array([
            " | ".join(f"{v[x]!r}×{c}" for x, c in Counter(x for x in row if x >= 0).most_common(5))
            for row in tok_ids.tolist()
        ])
        tok = tokenizer()
        entries, counts = [], []
        for dr, pr, sr in zip(top_doc[:, :N_CONTEXTS].tolist(), top_pos[:, :N_CONTEXTS].tolist(), o["pos"][:, :N_CONTEXTS].tolist()):
            n0 = len(entries)
            for d, p_, s_ in zip(dr, pr, sr):
                if 0 <= d < n_docs:
                    entries.append((d, p_, s_ if s_ >= 0 else None))
            counts.append(len(entries) - n0)
        dec_ctx = batch_contexts(tok, docs, entries, flat_docs=(flat_np, start_np))
        ctxs, off = [], 0
        for c in counts:
            ctxs.append(dec_ctx[off:off + c])
            off += c
        cols["match_contexts"] = pa.array(ctxs, pa.list_(pa.string()))
        return cols

    def graph(self, site: str, l: int) -> pa.Table:
        """Aggregate per-firing K↔Q matches into canonical ``context_match`` edges (always ``src_site="k", dst_site="q"``).
        ``channel`` is ``"k_match"`` (from K's top firings, ``rank_out=0..63``) or ``"q_match"`` (from Q's top firings,
        ``rank_in=0..63``); ``value`` is mean ``partner_share`` over matched firings, ``aux`` is hit rate."""
        from neuron_lens.sources.stream import merged_mean_top_with_counts

        o = self.out[site, l]
        partner = o["partner"].long()
        ppole = o["partner_pole"].long()
        pshare = o["partner_share"].float()
        ok = (partner >= 0) & (ppole != 0) & torch.isfinite(pshare)
        if not ok.any():
            return graph.empty_table()
        n_rows = partner.shape[0]
        f_self = n_rows // 2
        other = "q" if site == "k" else "k"
        f_other = kq_neurons.width(MODEL, other, l)
        n_m = ok.sum(1).float().clamp_min(1.0)
        row_i, rk_i = ok.nonzero(as_tuple=True)
        pid_other = partner[row_i, rk_i] + f_other * (ppole[row_i, rk_i] < 0).long()
        top_ids, top_val, top_hit = merged_mean_top_with_counts(
            row_i, pid_other, pshare[row_i, rk_i], n_m, 2 * f_other, n_rows, TOP
        )
        valid = top_ids >= 0
        if not valid.any():
            return graph.empty_table()
        ri, rnk = valid.nonzero(as_tuple=True)
        ri_np, rnk_np = ri.numpy(), rnk.numpy().astype(np.int16)
        self_u = (ri_np % f_self).astype(np.int32)
        self_p = np.where(ri_np < f_self, 1, -1).astype(np.int8)
        oid = top_ids[ri, rnk].numpy()
        other_u = (oid % f_other).astype(np.int32)
        other_p = np.where(oid < f_other, 1, -1).astype(np.int8)
        lay_arr = np.full(len(ri_np), l, dtype=np.int16)
        val_np = top_val[ri, rnk].numpy()
        aux_np = top_hit[ri, rnk].numpy()
        if site == "k":
            return graph.make_table(
                src_site="k", src_layer=lay_arr, src_unit=self_u, src_pole=self_p,
                dst_site="q", dst_layer=lay_arr, dst_unit=other_u, dst_pole=other_p,
                channel="k_match", mechanism="context_match", value=val_np, aux=aux_np,
                rank_in=None, rank_out=rnk_np,
            )
        return graph.make_table(
            src_site="k", src_layer=lay_arr, src_unit=other_u, src_pole=other_p,
            dst_site="q", dst_layer=lay_arr, dst_unit=self_u, dst_pole=self_p,
            channel="q_match", mechanism="context_match", value=val_np, aux=aux_np,
            rank_in=rnk_np, rank_out=None,
        )

    def summary(self, l: int) -> dict:
        """Per site: how many matches, the share 1-3 away (``near``), the mean share and the mean ``self_share``."""
        out = {}
        for site in "kq":
            o = self.out[site, l]
            doc, pos, row, rank = self.plan[site, l]
            m = o["pos"][row.long(), rank.long()].long()
            ok = m >= 0
            gap = (m - pos.long()).abs()[ok]
            out[site] = {"n": int(ok.sum()),
                         "near": float((gap <= 3).double().mean()) if ok.any() else None,
                         "share": float(o["share"][row.long(), rank.long()][ok].nanmean()) if ok.any() else None,
                         "self": float(o["self"][row.long(), rank.long()].nanmean())}
        return out


def kq_firings(args, layers: list[int], docs: list[torch.Tensor]) -> None:
    """``k_neurons/firings`` and ``q_neurons/firings`` (firing lens reads, aggregate source shares, and attention match
    metadata via ``KQMatcher``) plus ``graph/context_kq_L<layer>.parquet``, in one pass for ``--parts kq``."""
    if not layers:
        return
    dev_util.enable_tf32(args.device)
    tops, rows_per = {}, {}
    for site in "kq":
        rows_per[site] = {}
        for l in layers:
            t = pq.read_table(neuron_table("acts", l, site=site), columns=["top_doc", "top_pos", "top_val"])
            doc, pos, val = column(t, "top_doc").long(), column(t, "top_pos").long(), column(t, "top_val")
            tops[site, l] = (doc, pos, val)
            rows_per[site][l] = len(val)
    stack = load_fp32_stack(MODEL, args.device, offload=args.offload, cast=True if args.cast else None)
    empty = (torch.empty(0, dtype=torch.int32),) * 4
    means = {site: HeadAccumulator({l: empty for l in layers}, rows_per[site], stack.config.hidden_size, args.device,
                                   centred=geometry.centred(MODEL), sites=("before", "pred")) for site in "kq"}
    matcher = KQMatcher(layers, tops, docs, args.device)
    src = KQSources(stack, args.device, sum(len(d) for d in docs), layers)
    t0 = time.perf_counter()
    src.run(docs, args.batch_docs, accs=means, matcher=matcher)
    matcher.finalize()
    print(f"{time.strftime('%H:%M:%S')} K and Q neurons: {int(src.count.sum())} firings' sources, means & matches in "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
    remove_fp32(stack)
    del stack
    _clear_src_caches(src)
    gc.collect()
    dev_util.empty_cache(args.device)
    summary = {l: matcher.summary(l) | {"sources": v} for l, v in src.summary().items() if l in layers}
    for l, v in summary.items():
        print(f"L{l}: {v}", flush=True)
    print("largest error:", max((v["sources"]["x"]["err"] for v in summary.values()), default=float("nan")), flush=True)
    if args.docs is not None:
        for l in layers:
            layer_tabs = src.tables_for_layer(l)
            for site in "kq":
                t, gtab = layer_tabs[site]
                mg = matcher.graph(site, l)
                matcher.columns(site, l, tops[site, l][0], tops[site, l][1])
                n = t["n_contexts"].to_numpy()
                print(f"L{l} {site}: {int((n > 0).sum())} poles split, {int((means[site].count[l] > 0).sum())} fired; "
                      f"{gtab.num_rows} source/feed edges, {mg.num_rows} match edges")
        return
    matcher.plan.clear()
    kq_scols, kq_write, kq_write_widths = {}, {}, {}
    for l in layers:
        g_parts = []
        layer_tabs = src.tables_for_layer(l)
        for site in "kq":
            scols, sgtab = layer_tabs[site]
            doc, pos, _ = tops.pop((site, l))
            kq_scols[site, l] = scols | matcher.columns(site, l, doc, pos)
            g_parts.append(sgtab)
            g_parts.append(matcher.graph(site, l))
            matcher.out.pop((site, l), None)
        nonempty = [x for x in g_parts if x.num_rows > 0]
        graph.write_graph(pa.concat_tables(nonempty) if nonempty else graph.empty_table(),
                          graph.graph_path("context_kq", l))
        kq_write[l] = src.write.pop(l)
        kq_write_widths[l] = src._layer_widths(l)
        _drop_layer_sources(src, l)
    del src, matcher
    gc.collect()
    rd = readout(args.device)
    is_bar = registry.is_bar(MODEL)
    for ci in range(0, len(layers), LENS_CHUNK):
        chunk = layers[ci:ci + LENS_CHUNK]
        J_in, K_out, HS_out_o, J_w, K_w, HS_w_o = _load_mixer_lenses(chunk, args.device)
        for l in chunk:
            has_r_in = l > 0 or is_bar
            w_l = kq_write.pop(l)
            fk_l, fq_l = kq_write_widths.pop(l)
            for site in "kq":
                acc = means[site]
                cnt = acc.count[l].cpu()
                fired = cnt > 0
                m = {k: v[fired].to(args.device) for k, v in acc.means(l).items()}
                w_sl = w_l[:2 * fk_l] if site == "k" else w_l[2 * fk_l:2 * (fk_l + fq_l)]
                w_mean = (w_sl / cnt.clamp_min(1)[:, None])[fired].to(args.device)
                f = kq_neurons.width(MODEL, site, l)
                cols = neuron_keys(l, f, site=site)
                cols["n_firings"] = pa.array(cnt.to(torch.int16).numpy())
                read_means(cols, "before", m["before"], fired, J_in[l] if has_r_in else None,
                           K_out[l - 1] if l > 0 else None, rd, sigma_out=HS_out_o[l - 1] if l > 0 else None,
                           skip_r=not has_r_in)
                read_means(cols, "write", w_mean, fired, J_w[l], K_w[l], rd, sigma_out=HS_w_o[l])
                read_means(cols, "pred", m["pred"], fired, None, None, rd)
                cols |= kq_scols.pop((site, l))
                write(cols, neuron_table("firings", l, site=site))
                for s_k in acc.sum:
                    acc.sum[s_k].pop(l, None)
                print(f"{time.strftime('%H:%M:%S')} {site}_neurons/firings L{l}", flush=True)
            del w_l
            _PK_CACHE.clear()
            J_in.pop(l, None)
            J_w.pop(l, None)
            K_w.pop(l, None)
            HS_w_o.pop(l, None)
            if l > 0:
                K_out.pop(l - 1, None)
                HS_out_o.pop(l - 1, None)
        del J_in, K_out, HS_out_o, J_w, K_w, HS_w_o
        gc.collect()
        dev_util.empty_cache(args.device)
    p = SUMMARY / f"kq_sources_{STEM}.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev |= {str(k): v for k, v in summary.items()}
    p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))


_PK_CACHE: list[tuple[torch.Tensor, torch.Tensor, str, torch.Tensor]] = []


def _polar_k(K: torch.Tensor, sigma_out: torch.Tensor, device: torch.device) -> torch.Tensor:
    dev_s = str(device)
    ptr, off, shp = K.untyped_storage().data_ptr(), K.storage_offset(), K.shape
    hptr, hoff = sigma_out.untyped_storage().data_ptr(), sigma_out.storage_offset()
    for ref, href, ds, pk in _PK_CACHE:
        if (ds == dev_s and ref.untyped_storage().data_ptr() == ptr and ref.storage_offset() == off
                and ref.shape == shp and href.untyped_storage().data_ptr() == hptr
                and href.storage_offset() == hoff):
            return pk
    if len(_PK_CACHE) >= 4:
        _PK_CACHE.pop(0)
    Kd = K.to(device)
    pk = metric.polar(MODEL, Kd, sigma_out) @ Kd
    _PK_CACHE.append((K, sigma_out, dev_s, pk))
    return pk


def read_means(cols: dict, site: str, vec: torch.Tensor, fired: torch.Tensor, J, K, rd: tuple, *,
               sigma_out: torch.Tensor | None = None, only_r: bool = False, skip_r: bool = False) -> None:
    """``<site>_R``, ``_R_z``, ``_S``, ``_S_z`` of mean vectors ``vec`` ``[rows that fired, d]`` (``fired`` ``[rows]``)
    through conditioned R-lens ``J`` and raw S-lens ``K`` (paired with ``sigma_out``): with ``K=None``, the S side reads
    the embedding directly (the residual entering L0); with ``skip_r=True``, the R side is omitted (non-BAR L0, distinct
    from ``J=None, skip_r=False``, the last-layer logit lens); for ``site`` ``pred``, the mean logit (``pred``,
    ``pred_z``); with ``only_r=True``, only ``<site>_R``."""
    keep, unembed, gamma, emb = rd
    add = lambda name, ids, val: put(cols, name, widen(keep[ids], fired, -1), widen(val, fired, float("nan")))
    if not len(vec):
        if only_r:
            names = (f"{site}_R",)
        elif site == "pred":
            names = (f"{site}", f"{site}_z")
        else:
            names = (f"{site}_R", f"{site}_R_z", f"{site}_S", f"{site}_S_z")
        for name in names:
            put(cols, name, torch.full((len(fired), TOP), -1), torch.full((len(fired), TOP), float("nan")))
        return
    if only_r:
        r = layer_reads(vec.T, unembed, gamma, J, signs=(1,), k=TOP, kz=TOP, softcap=CAP, centre=geometry.centred(MODEL))
        add(f"{site}_R", r["ids"][1], r["probs"][1])
        return
    if site == "pred":
        r = layer_reads(vec.T, unembed, gamma, None, signs=(1,), k=TOP, kz=TOP, softcap=CAP, renorm=False)
        add("pred", r["ids"][1], r["probs"][1])
        add("pred_z", r["zids"][1], r["z"][1])
        return
    if skip_r:
        for name in (f"{site}_R", f"{site}_R_z"):
            put(cols, name, torch.full((len(fired), TOP), -1), torch.full((len(fired), TOP), float("nan")))
    else:
        r = layer_reads(vec.T, unembed, gamma, J, signs=(1,), k=TOP, kz=TOP, softcap=CAP, centre=geometry.centred(MODEL))
        add(f"{site}_R", r["ids"][1], r["probs"][1])
        add(f"{site}_R_z", r["zids"][1], r["z"][1])
    if K is None:
        cov = vec
    else:
        assert sigma_out is not None, f"read_means({site!r}) requires sigma_out when K is provided"
        cov = vec @ _polar_k(K, sigma_out, vec.device)  # a vector against the footprints' rotation (§29)
    s = s_tops(cov / cov.norm(dim=1, keepdim=True).clamp_min(1e-9), emb, (1,), TOP)
    for kind, name in (("raw", f"{site}_S"), ("z", f"{site}_S_z")):
        add(name, s[kind, 1][0], s[kind, 1][1])


def qk_firings(args, layers: list[int], docs: list[torch.Tensor]) -> None:
    """Long-format ``qk_neurons/firings/L<layer>.parquet`` (``4W`` rows via ``qk_sided_keys``: firing lens reads,
    ``card_write_R_*``, source scalars, and query top writers) plus ``graph/context_qk_L<layer>.parquet``: one pass."""
    if not layers:
        return
    dev_util.enable_tf32(args.device)
    QW, dev = qk_neurons.width(MODEL), args.device
    stack = load_fp32_stack(MODEL, dev, offload=args.offload, cast=True if args.cast else None)
    empty = (torch.empty(0, dtype=torch.int32),) * 4
    acc = HeadAccumulator({l: empty for l in layers}, {l: 4 * QW for l in layers}, stack.config.hidden_size, dev,
                          centred=geometry.centred(MODEL))
    src = QKSources(stack, dev, sum(len(d) for d in docs), layers)
    t0 = time.perf_counter()
    src.run(docs, args.source_batch, acc=acc)
    print(f"{time.strftime('%H:%M:%S')} QK neurons: {int(src.count.sum())} firings' sources & means in {time.perf_counter() - t0:.0f}s", flush=True)
    remove_fp32(stack)
    del stack
    src.stack = src.flow = None
    gc.collect()
    dev_util.empty_cache(args.device)
    summary = {M: v for M, v in src.summary().items() if M in layers}
    for M in sorted(summary):
        print(f"L{M}: {summary[M]}", flush=True)
    if args.docs is not None:
        for l in layers:
            print(f"L{l}: {int((acc.count[l] > 0).sum())} QK neuron sides with a firing in {args.docs} documents")
            src.table(l)
        return
    p = SUMMARY / f"qk_sources_{STEM}.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev |= {str(k): v for k, v in summary.items()}
    p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))
    qk_scols, qk_write, qk_wcard, qk_n_row = {}, {}, {}, {}
    for l in layers:
        scols, gtab = src.table(l)
        qk_scols[l] = scols
        graph.write_graph(gtab, graph.graph_path("context_qk", l))
        qk_n_row[l] = src.count[l * 4 * QW:(l + 1) * 4 * QW].clone()
        qk_write[l] = src.write.pop(l)
        qk_wcard[l] = src.wcard.pop(l)
        _drop_layer_sources(src, l)
    del src
    gc.collect()
    rd = readout(dev)
    is_bar = registry.is_bar(MODEL)
    for ci in range(0, len(layers), LENS_CHUNK):
        chunk = layers[ci:ci + LENS_CHUNK]
        J_in, K_out, HS_out_o, J_w, K_w, HS_w_o = _load_mixer_lenses(chunk, dev)
        for l in chunk:
            t0 = time.perf_counter()
            cnt, scnt = acc.count[l].cpu(), acc.src_count[l].cpu()
            n_ctx = qk_n_row.pop(l)
            means = acc.means(l) | {"write": qk_write.pop(l) / cnt.clamp_min(1)[:, None]}
            fired, sfired = cnt > 0, scnt > 0
            m = {k: v[sfired if k == "src" else fired].to(dev) for k, v in means.items()}
            rows = {"n_firings": pa.array(cnt.to(torch.int16).numpy())}
            has_r_in = l > 0 or is_bar
            before_J = J_in[l] if has_r_in else None
            before_K, before_H = (K_out[l - 1], HS_out_o[l - 1]) if l > 0 else (None, None)
            read_means(rows, "before", m["before"], fired, before_J, before_K, rd, sigma_out=before_H, skip_r=not has_r_in)
            read_means(rows, "src", m["src"], sfired, before_J, before_K, rd, sigma_out=before_H, skip_r=not has_r_in)
            read_means(rows, "attn", m["attn"], fired, J_w[l], K_w[l], rd, sigma_out=HS_w_o[l])
            read_means(rows, "write", m["write"], fired, J_w[l], K_w[l], rd, sigma_out=HS_w_o[l])
            read_means(rows, "pred", m["pred"], fired, None, None, rd)
            wcard_l = qk_wcard.pop(l) / n_ctx.clamp_min(1)[:, None]
            read_means(rows, "card_write", wcard_l[n_ctx > 0].to(dev), n_ctx > 0, J_w[l], K_w[l], rd,
                       only_r=True)
            R = qk_neurons.rows(MODEL, l) - l * 4 * QW  # [2, 2, w_l]: [pole, side, n]
            take_4w = pa.array(torch.cat([R[:, 0].flatten(), R[:, 1].flatten()]).numpy())
            cols = qk_sided_keys(l, qk_neurons.width(MODEL, l), MODEL)
            cols |= {k: v.take(take_4w) for k, v in rows.items()}
            cols |= qk_scols.pop(l)
            write(cols, neuron_table("firings", l, site="qk"))
            for site in acc.sum:
                acc.sum[site].pop(l, None)
            _PK_CACHE.clear()
            J_in.pop(l, None)
            J_w.pop(l, None)
            K_w.pop(l, None)
            HS_w_o.pop(l, None)
            if l > 0:
                K_out.pop(l - 1, None)
                HS_out_o.pop(l - 1, None)
            print(f"{time.strftime('%H:%M:%S')} qk_neurons/firings L{l} in {time.perf_counter() - t0:.0f}s", flush=True)
        del J_in, K_out, HS_out_o, J_w, K_w, HS_w_o
        gc.collect()
        dev_util.empty_cache(dev)


def head_firings_collect(args, docs: list[torch.Tensor], stack=None) -> HeadAccumulator:
    """Collect ``before``, ``src``, ``attn`` and ``pred`` at every head's top firings over the unique documents that hold one."""
    dev_util.enable_tf32(args.device)
    geo = geometry.layout(MODEL)
    L = len(geo)
    t = pq.read_table(head_table("acts"), columns=["layer", "unit", "top_doc", "top_pos", "src_pos", "top_val"])
    lay_col = t.column("layer").to_numpy()
    hd_col = t.column("unit").to_numpy()
    td, tp, sp, tv = (column(t, k) for k in ("top_doc", "top_pos", "src_pos", "top_val"))
    raw_plan = {}
    used_docs: set[int] = set()
    for l in range(L):
        rows = (lay_col == l).nonzero()[0]
        val = tv[rows].clone()
        doc = td[rows].long()
        val[doc >= len(docs)] = 0
        d, p, s, r = head_firing_plan(doc, tp[rows].long(), sp[rows].long(), val)
        h = torch.from_numpy(hd_col[rows]).int()[r.long()]
        raw_plan[l] = (d, p, s, h)
        used_docs.update(d.tolist())
    u_docs = sorted(used_docs)
    remap = torch.full((len(docs),), -1, dtype=torch.int32)
    if u_docs:
        remap[torch.tensor(u_docs, dtype=torch.long)] = torch.arange(len(u_docs), dtype=torch.int32)
    plan = {l: (remap[d.long()], p, s, h) for l, (d, p, s, h) in raw_plan.items()}
    heads_per_layer = {l: g.q_heads for l, g in enumerate(geo)}
    own_stack = stack is None
    if own_stack:
        stack = load_fp32_stack(MODEL, args.device, offload=args.offload, cast=True if args.cast else None)
    acc = HeadAccumulator(plan, heads_per_layer, stack.config.hidden_size, args.device, centred=geometry.centred(MODEL))
    over_docs(stack, acc, [docs[d] for d in u_docs], args, "head firings")
    if own_stack:
        remove_fp32(stack)
        del stack
        gc.collect()
        dev_util.empty_cache(args.device)
    return acc


def _head_layer_table(l: int, acc: HeadAccumulator, dev, rd: tuple, J_in: dict, K_out: dict, HS_out_o: dict,
                      J_w: dict, K_w: dict, HS_w_o: dict, is_bar: bool) -> pa.Table:
    cnt, scnt = acc.count[l].cpu(), acc.src_count[l].cpu()
    means = acc.means(l)
    fired, sfired = cnt > 0, scnt > 0
    cols = {"n_firings": pa.array(cnt.to(torch.int16).numpy())}
    has_r_in = l > 0 or is_bar
    before_J = J_in[l] if has_r_in else None
    before_K, before_H = (K_out[l - 1], HS_out_o[l - 1]) if l > 0 else (None, None)
    read_means(cols, "before", means["before"][fired].to(dev), fired, before_J, before_K, rd,
               sigma_out=before_H, skip_r=not has_r_in)
    read_means(cols, "src", means["src"][sfired].to(dev), sfired, before_J, before_K, rd,
               sigma_out=before_H, skip_r=not has_r_in)
    read_means(cols, "attn", means["attn"][fired].to(dev), fired, J_w[l], K_w[l], rd, sigma_out=HS_w_o[l])
    read_means(cols, "pred", means["pred"][fired].to(dev), fired, None, None, rd)
    for site in acc.sum:
        acc.sum[site].pop(l, None)
    return pa.table(cols)


def head_firings_table(acc: HeadAccumulator, dev, src_cols: dict, *, shared=None) -> None:
    """Write ``heads/firings.parquet`` from ``HeadAccumulator``'s means through the lenses, folded with
    ``HeadSources`` scalar columns."""
    geo = geometry.layout(MODEL)
    layers = list(range(len(geo)))
    hk_tab = pa.table(head_keys()).filter(pa.array(geometry.head_grid(MODEL).flatten().numpy()))
    is_bar = registry.is_bar(MODEL)
    t0 = time.perf_counter()
    if shared is not None:
        rd, J_in, K_out, HS_out_o, J_w, K_w, HS_w_o = shared
        out = [_head_layer_table(l, acc, dev, rd, J_in, K_out, HS_out_o, J_w, K_w, HS_w_o, is_bar) for l in layers]
    else:
        rd = readout(dev)
        out = []
        for ci in range(0, len(layers), LENS_CHUNK):
            chunk = layers[ci:ci + LENS_CHUNK]
            J_in, K_out, HS_out_o, J_w, K_w, HS_w_o = _load_mixer_lenses(chunk, dev)
            for l in chunk:
                out.append(_head_layer_table(l, acc, dev, rd, J_in, K_out, HS_out_o, J_w, K_w, HS_w_o, is_bar))
                _PK_CACHE.clear()
            del J_in, K_out, HS_out_o, J_w, K_w, HS_w_o
            gc.collect()
            dev_util.empty_cache(dev)
    ftab = pa.concat_tables(out)
    merged = {name: hk_tab.column(name) for name in hk_tab.column_names}
    for name in ftab.column_names:
        merged[name] = ftab.column(name)
    merged |= src_cols
    write_table(pa.table(merged), head_table("firings"))
    print(f"{time.strftime('%H:%M:%S')} heads/firings written in {time.perf_counter() - t0:.0f}s", flush=True)


def head_sources(args, docs: list[torch.Tensor]) -> None:
    """``heads/firings.parquet`` (firing lens reads folded with source scalars) and per-layer
    ``graph/context_heads_L<l>.parquet``."""
    dev_util.enable_tf32(args.device)
    stack = load_fp32_stack(MODEL, args.device, offload=args.offload, cast=True if args.cast else None)
    acc = head_firings_collect(args, docs, stack=stack)
    src = HeadSources(stack, args.device, sum(len(d) for d in docs))
    t0 = time.perf_counter()
    src.run(docs, args.source_batch)
    remove_fp32(stack)
    del stack
    src.stack = src.flow = None
    gc.collect()
    dev_util.empty_cache(args.device)
    print(f"{time.strftime('%H:%M:%S')} heads: {int(src.count.sum())} firings in {time.perf_counter() - t0:.0f}s", flush=True)
    summary = src.summary()
    for M in sorted(summary)[::max(1, len(summary) // 8)]:
        print(f"L{M}: {summary[M]}", flush=True)
    worst = {c: max(s[c]["err"] for s in summary.values()) for c in ("v", "q", "k")}
    print("largest error per channel:", worst, flush=True)
    if args.docs is None:
        hcols, hgtabs = src.table()
        head_firings_table(acc, args.device, src_cols=hcols)
        for l, gtab in hgtabs.items():
            graph.write_graph(gtab, graph.graph_path("context_heads", l))
        (SUMMARY / f"head_sources_{STEM}.json").write_text(json.dumps(summary))
    else:
        src.table()


def expert_firings(args, docs: list[torch.Tensor]) -> None:
    """``experts/firings.parquet`` (firing lens reads folded with source scalars) and per-layer
    ``graph/context_experts_L<l>.parquet``, in one pass over the documents holding an expert's top firing."""
    dev_util.enable_tf32(args.device)
    t = pq.read_table(expert_table("acts"), columns=["layer", "unit", "top_doc", "top_pos", "top_val"])
    lay = t.column("layer").to_numpy()
    E = int(t.column("unit").to_numpy().max()) + 1
    plans, first = {}, {}  # every top firing (the means); the first N_CONTEXTS (the sources, those the cards show)
    for l in sorted(set(lay.tolist())):
        rows = (lay == l).nonzero()[0]
        val = column(t, "top_val")[rows].nan_to_num(0)
        doc = column(t, "top_doc")[rows].long()
        val[(doc >= len(docs)) | (doc < 0)] = 0
        doc, pos = doc.clamp_min(0), column(t, "top_pos")[rows].long().clamp_min(0)
        plans[l] = firing_plan(doc, pos, val)
        first[l] = firing_plan(doc[:, :N_CONTEXTS], pos[:, :N_CONTEXTS], val[:, :N_CONTEXTS])
    u_docs = sorted({d for p in plans.values() for d in p[0].tolist()})
    remap = torch.full((len(docs),), -1, dtype=torch.int32)
    remap[torch.tensor(u_docs, dtype=torch.long)] = torch.arange(len(u_docs), dtype=torch.int32)
    plans, first = ({l: (remap[d.long()], p, r) for l, (d, p, r) in x.items()} for x in (plans, first))
    positions = sum(len(d) for d in docs)
    docs = [docs[d] for d in u_docs]
    stack = load_fp32_stack(MODEL, args.device, offload=args.offload, cast=True if args.cast else None)
    acc = ExpertAccumulator(plans, E, stack.config.hidden_size, args.device, centred=geometry.centred(MODEL))
    src = ExpertSources(stack, args.device, positions, first, E, batch_docs=args.batch_docs)
    hooks = acc.hooks(stack) + src.hooks()
    t0, tokens = time.perf_counter(), 0
    batches = list(range(0, len(docs), args.batch_docs))
    for i, a in enumerate(batches):
        b = min(a + args.batch_docs, len(docs))
        ids, mask = corpus.batch(docs[a:b])
        T = ids.shape[1]
        acc.begin(a, b, T)
        src.locate(a, b, T)
        with torch.inference_mode():
            try:
                stack(input_ids=ids.to(args.device), attention_mask=mask.to(args.device), use_cache=False)
            finally:
                restore_fp32(stack)
        acc.flush()
        src.split()
        tokens += int(mask.sum())
        if i % 20 == 0 or i + 1 == len(batches):
            print(f"{time.strftime('%H:%M:%S')} experts batch {i + 1}/{len(batches)} ({len(docs)} docs), "
                  f"{tokens / max(1e-6, time.perf_counter() - t0):.0f} tokens/s", flush=True)
    for h in hooks:
        h.remove()
    remove_fp32(stack)
    src.stack = src.flow = None
    del stack
    gc.collect()
    dev_util.empty_cache(args.device)
    summary = {}
    for M in src.layers:
        d = src.dense[M]
        summary[M] = {"firings": int(d["n"][:E].sum())}
        for c, name in enumerate(src.channels):
            rows, n = slice(c * E, (c + 1) * E), d["n"][c * E:(c + 1) * E].sum().clamp_min(1)
            summary[M][name] = {k: float(d[k][rows].sum() / n) for k in ("emb", "mlp", "const")} | {
                "heads": float(d["heads"][rows].sum() / n.cpu())}
        summary[M]["err"] = d["err"].item()
    for M in list(summary)[::max(1, len(summary) // 8)]:
        print(f"L{M}: {summary[M]}", flush=True)
    print("largest error:", max(s["err"] for s in summary.values()), flush=True)
    src_cols_by_layer = {}
    for M in src.layers:
        ecols, egtab = src.table(M)
        src_cols_by_layer[M] = ecols
        if args.docs is None:
            graph.write_graph(egtab, graph.graph_path("context_experts", M))
    if args.docs is not None:
        return
    (SUMMARY / f"expert_sources_{STEM}.json").write_text(json.dumps(summary))
    expert_firings_table(acc, E, args.device, src_cols_by_layer=src_cols_by_layer)


def expert_firings_table(acc: ExpertAccumulator, E: int, dev, *, src_cols_by_layer: dict | None = None) -> None:
    """``experts/firings.parquet`` from ``ExpertAccumulator``'s means through the lenses, folded with
    ``ExpertSources`` scalar columns."""
    rd = readout(dev)
    layers = list(acc.layers)
    out = []
    for ci in range(0, len(layers), LENS_CHUNK):
        chunk = layers[ci:ci + LENS_CHUNK]
        J_out, J_mid, K_mid, K_out, HS_mid_o, HS_out_o = _load_mlp_lenses(chunk, dev)
        for l in chunk:
            cnt = acc.count[l].cpu()
            fired = cnt > 0
            m = {k: v[fired].to(dev) for k, v in acc.means(l).items()}
            cols = expert_keys([l], E) | {"n_firings": pa.array(cnt.to(torch.int16).numpy())}
            J_o = J_out.get(l)
            read_means(cols, "before", m["before"], fired, J_mid[l], K_mid[l], rd, sigma_out=HS_mid_o[l])
            read_means(cols, "mlp", m["mlp"], fired, J_o, K_out[l], rd, sigma_out=HS_out_o[l])
            read_means(cols, "write", m["out"], fired, J_o, K_out[l], rd, sigma_out=HS_out_o[l])
            read_means(cols, "pred", m["pred"], fired, None, None, rd)
            if src_cols_by_layer is not None and l in src_cols_by_layer:
                cols |= src_cols_by_layer.pop(l)
            out.append(pa.table(cols))
            for site in acc.sum:
                acc.sum[site].pop(l, None)
            _PK_CACHE.clear()
        del J_out, J_mid, K_mid, K_out, HS_mid_o, HS_out_o
        gc.collect()
        dev_util.empty_cache(dev)
    write_table(pa.concat_tables(out), expert_table("firings"))
    print(f"{time.strftime('%H:%M:%S')} experts/firings written", flush=True)


def fused_firings(args, lo: int, hi: int, docs: list[torch.Tensor], active: set[str]) -> None:
    """Run any combination of ``heads``, ``ov``, ``qk``, and ``kq`` in ONE shared forward pass (``run_fused``),
    sharing one loaded model, one ``Stream``, and one ``kq_neurons.attend`` / ``qk_neurons.unrolled`` per layer."""
    ov_layers = [l for l in ov_neurons.layers(MODEL) if lo <= l <= hi] if "ov" in active else []
    qk_layers = [l for l in qk_neurons.layers(MODEL) if lo <= l <= hi] if "qk" in active else []
    kq_layers = [l for l in kq_neurons.layers(MODEL) if lo <= l <= hi] if ("kq" in active and kq_neurons.built(MODEL)) else []
    do_heads = "heads" in active
    if not (do_heads or ov_layers or qk_layers or kq_layers):
        return
    dev_util.enable_tf32(args.device)
    dev = args.device
    positions = sum(len(d) for d in docs)
    stack = load_fp32_stack(MODEL, dev, offload=args.offload, cast=True if args.cast else None)
    d_model = stack.config.hidden_size
    centred = geometry.centred(MODEL)
    flow = Stream(stack)
    empty = (torch.empty(0, dtype=torch.int32),) * 4

    ov_spec = qk_spec = kq_spec = head_spec = None
    ov_widths = kq_tops = None

    n_accs = int(bool(ov_layers)) + int(bool(qk_layers)) + 2 * int(bool(kq_layers)) + int(do_heads)
    acc_budget = (2 * 2**30) // max(1, n_accs)

    if ov_layers:
        ov_widths = {l: ov_neurons.width(MODEL, l) for l in ov_layers}
        ov_rows = {l: len(site_signs(MODEL, "ov")) * ov_widths[l] for l in ov_layers}
        ov_acc = HeadAccumulator({l: empty for l in ov_layers}, ov_rows, d_model, dev,
                                 centred=centred, sites=("before", "attn", "pred"), vram_budget=acc_budget)
        ov_src = OVSources(stack, dev, positions, ov_layers, flow=flow)
        ov_spec = {"src": ov_src, "acc": ov_acc,
                   "acc_row": lambda m, j, w=ov_widths, W=ov_src.W: (j // W) * w[m] + (j % W)}

    if qk_layers:
        QW = qk_neurons.width(MODEL)
        qk_acc = HeadAccumulator({l: empty for l in qk_layers}, {l: 4 * QW for l in qk_layers}, d_model, dev,
                                 centred=centred, vram_budget=acc_budget)
        qk_src = QKSources(stack, dev, positions, qk_layers, flow=flow)
        qk_spec = {"src": qk_src, "acc": qk_acc}

    if kq_layers:
        kq_tops, rows_per = {}, {}
        for site in "kq":
            rows_per[site] = {}
            for l in kq_layers:
                t = pq.read_table(neuron_table("acts", l, site=site), columns=["top_doc", "top_pos", "top_val"])
                doc, pos, val = column(t, "top_doc").long(), column(t, "top_pos").long(), column(t, "top_val")
                kq_tops[site, l] = (doc, pos, val)
                rows_per[site][l] = len(val)
        kq_accs = {site: HeadAccumulator({l: empty for l in kq_layers}, rows_per[site], d_model, dev,
                                         centred=centred, sites=("before", "pred"), vram_budget=acc_budget) for site in "kq"}
        kq_matcher = KQMatcher(kq_layers, kq_tops, docs, dev)
        kq_src = KQSources(stack, dev, positions, kq_layers, flow=flow)
        kq_spec = {"src": kq_src, "accs": kq_accs, "matcher": kq_matcher}

    if do_heads:
        geo = geometry.layout(MODEL)
        L = len(geo)
        t = pq.read_table(head_table("acts"), columns=["layer", "unit", "top_doc", "top_pos", "src_pos", "top_val"])
        lay_col = t.column("layer").to_numpy()
        hd_col = t.column("unit").to_numpy()
        td, tp, sp, tv = (column(t, k) for k in ("top_doc", "top_pos", "src_pos", "top_val"))
        raw_plan = {}
        for l in range(L):
            rows_l = (lay_col == l).nonzero()[0]
            val = tv[rows_l].clone()
            doc = td[rows_l].long()
            val[doc >= len(docs)] = 0
            d, p_, s_, r = head_firing_plan(doc, tp[rows_l].long(), sp[rows_l].long(), val)
            h = torch.from_numpy(hd_col[rows_l]).int()[r.long()]
            raw_plan[l] = (d, p_, s_, h)
        head_acc = HeadAccumulator({l: empty for l in range(L)}, {l: g.q_heads for l, g in enumerate(geo)},
                                   d_model, dev, centred=centred, vram_budget=acc_budget)
        head_src = HeadSources(stack, dev, positions, flow=flow)
        head_spec = {"src": head_src, "acc": head_acc, "plan": raw_plan}

    t0 = time.perf_counter()
    dev_util.reset_peak_memory(dev)
    run_fused(docs, args.source_batch, stack, dev, ov=ov_spec, qk=qk_spec, kq=kq_spec, heads=head_spec)
    peak = dev_util.memory_report(dev)
    if kq_spec is not None:
        kq_spec["matcher"].finalize()
    remove_fp32(stack)
    del stack, flow
    for sp_ in (ov_spec, qk_spec, kq_spec, head_spec):
        if sp_ is not None:
            _clear_src_caches(sp_["src"])
    gc.collect()
    dev_util.empty_cache(dev)
    print(f"{time.strftime('%H:%M:%S')} fused sources finished in {time.perf_counter() - t0:.0f}s{peak}", flush=True)

    if args.docs is not None:
        if head_spec is not None:
            hsrc = head_spec["src"]
            summary = hsrc.summary()
            worst = {c: max(s[c]["err"] for s in summary.values()) for c in ("v", "q", "k")}
            print("heads largest error per channel:", worst, flush=True)
            hsrc.table()
        if ov_spec is not None:
            osrc = ov_spec["src"]
            summary = {M: v for M, v in osrc.summary().items() if M in ov_layers}
            print("OV largest error per channel:", {c: max((v[c]["err"] for v in summary.values()), default=float("nan")) for c in osrc.channels}, flush=True)
            for l in ov_layers:
                osrc.table(l)
        if qk_spec is not None:
            qsrc = qk_spec["src"]
            for l in qk_layers:
                qsrc.table(l)
        if kq_spec is not None:
            ksrc, matcher = kq_spec["src"], kq_spec["matcher"]
            summary = {l: matcher.summary(l) | {"sources": v} for l, v in ksrc.summary().items() if l in kq_layers}
            print("K/Q largest error:", max((v["sources"]["x"]["err"] for v in summary.values()), default=float("nan")), flush=True)
            for l in kq_layers:
                ksrc.tables_for_layer(l)
                for site in "kq":
                    matcher.graph(site, l)
                    matcher.columns(site, l, kq_tops[site, l][0], kq_tops[site, l][1])
        return

    # Extract & free source objects BEFORE loading mixer lenses so accumulators and lenses never overlap in Host RAM.
    hacc = hcols = head_tables = None
    if head_spec is not None:
        hsrc, hacc = head_spec["src"], head_spec["acc"]
        summary = hsrc.summary()
        worst = {c: max(s[c]["err"] for s in summary.values()) for c in ("v", "q", "k")}
        print("heads largest error per channel:", worst, flush=True)
        hcols, hgtabs = hsrc.table()
        for l, gtab in hgtabs.items():
            graph.write_graph(gtab, graph.graph_path("context_heads", l))
        (SUMMARY / f"head_sources_{STEM}.json").write_text(json.dumps(summary))
        head_tables = []
        head_spec = None
        del hsrc, hgtabs
        gc.collect()

    oacc = ov_scols = None
    ov_set = set(ov_layers)
    if ov_spec is not None:
        osrc, oacc = ov_spec["src"], ov_spec["acc"]
        summary = {M: v for M, v in osrc.summary().items() if M in ov_set}
        print("OV largest error per channel:", {c: max((v[c]["err"] for v in summary.values()), default=float("nan")) for c in osrc.channels}, flush=True)
        ov_scols = {}
        for l in ov_layers:
            ocols, ogtab, through_tab = osrc.table(l)
            ov_scols[l] = ocols
            graph.write_graph(ogtab, graph.graph_path("context_ov", l))
            if osrc.QW or osrc.kq:
                graph.write_graph(through_tab, graph.graph_path("context_ov_through", l))
            _drop_layer_sources(osrc, l)
        p = SUMMARY / f"ov_sources_{STEM}.json"
        prev = json.loads(p.read_text()) if p.exists() else {}
        prev |= {str(k): v for k, v in summary.items()}
        p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))
        ov_spec = None
        del osrc
        gc.collect()

    qacc = qk_scols = qk_write = qk_wcard = qk_n_row = None
    QW = qk_neurons.width(MODEL) if qk_spec is not None else 0
    qk_set = set(qk_layers)
    if qk_spec is not None:
        qsrc, qacc = qk_spec["src"], qk_spec["acc"]
        summary = {M: v for M, v in qsrc.summary().items() if M in qk_set}
        qk_scols, qk_write, qk_wcard, qk_n_row = {}, {}, {}, {}
        for l in qk_layers:
            qcols, qgtab = qsrc.table(l)
            qk_scols[l] = qcols
            graph.write_graph(qgtab, graph.graph_path("context_qk", l))
            qk_n_row[l] = qsrc.count[l * 4 * QW:(l + 1) * 4 * QW].clone()
            qk_write[l] = qsrc.write.pop(l)
            qk_wcard[l] = qsrc.wcard.pop(l)
            _drop_layer_sources(qsrc, l)
        p = SUMMARY / f"qk_sources_{STEM}.json"
        prev = json.loads(p.read_text()) if p.exists() else {}
        prev |= {str(k): v for k, v in summary.items()}
        p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))
        qk_spec = None
        del qsrc
        gc.collect()

    kaccs = kq_summary = kq_scols = kq_write = kq_write_widths = None
    kq_set = set(kq_layers)
    if kq_spec is not None:
        ksrc, kaccs, matcher = kq_spec["src"], kq_spec["accs"], kq_spec["matcher"]
        kq_summary = {l: matcher.summary(l) | {"sources": v} for l, v in ksrc.summary().items() if l in kq_set}
        print("K/Q largest error:", max((v["sources"]["x"]["err"] for v in kq_summary.values()), default=float("nan")), flush=True)
        matcher.plan.clear()
        kq_scols, kq_write, kq_write_widths = {}, {}, {}
        for l in kq_layers:
            g_parts = []
            layer_tabs = ksrc.tables_for_layer(l)
            for site in "kq":
                scols, sgtab = layer_tabs[site]
                doc_t, pos_t, _ = kq_tops.pop((site, l))
                kq_scols[site, l] = scols | matcher.columns(site, l, doc_t, pos_t)
                g_parts.append(sgtab)
                g_parts.append(matcher.graph(site, l))
                matcher.out.pop((site, l), None)
            nonempty = [x for x in g_parts if x.num_rows > 0]
            graph.write_graph(pa.concat_tables(nonempty) if nonempty else graph.empty_table(),
                              graph.graph_path("context_kq", l))
            kq_write[l] = ksrc.write.pop(l)
            kq_write_widths[l] = ksrc._layer_widths(l)
            _drop_layer_sources(ksrc, l)
        kq_spec = None
        del ksrc, matcher
        gc.collect()

    # Write tables layer-outer in LENS_CHUNK-layer chunks so each (site, layer) polar matrix is computed once while
    # capping mixer-lens Host RAM / VRAM footprint.
    head_layers = list(range(len(geometry.layout(MODEL)))) if hacc is not None else []
    all_layers = sorted(set(head_layers) | ov_set | qk_set | kq_set)
    rd = readout(dev)
    is_bar = registry.is_bar(MODEL)

    t_tbl = time.perf_counter()
    for ci in range(0, len(all_layers), LENS_CHUNK):
        chunk = all_layers[ci:ci + LENS_CHUNK]
        J_in, K_out, HS_out_o, J_w, K_w, HS_w_o = _load_mixer_lenses(chunk, dev)
        for l in chunk:
            has_r_in = l > 0 or is_bar
            before_J = J_in[l] if has_r_in else None
            before_K, before_H = (K_out[l - 1], HS_out_o[l - 1]) if l > 0 else (None, None)

            if hacc is not None:
                head_tables.append(_head_layer_table(l, hacc, dev, rd, J_in, K_out, HS_out_o, J_w, K_w, HS_w_o, is_bar))

            if oacc is not None and l in ov_set:
                cnt = oacc.count[l].cpu()
                fired = cnt > 0
                m = {k: v[fired].to(dev) for k, v in oacc.means(l).items()}
                cols = neuron_keys(l, ov_neurons.width(MODEL, l), site="ov")
                cols["n_firings"] = pa.array(cnt.to(torch.int16).numpy())
                read_means(cols, "before", m["before"], fired, before_J, before_K, rd,
                           sigma_out=before_H, skip_r=not has_r_in)
                read_means(cols, "attn", m["attn"], fired, J_w[l], K_w[l], rd, sigma_out=HS_w_o[l])
                read_means(cols, "pred", m["pred"], fired, None, None, rd)
                cols |= ov_scols.pop(l)
                write(cols, neuron_table("firings", l, site="ov"))
                for site in oacc.sum:
                    oacc.sum[site].pop(l, None)

            if qacc is not None and l in qk_set:
                cnt, scnt = qacc.count[l].cpu(), qacc.src_count[l].cpu()
                n_row = qk_n_row.pop(l)
                means = qacc.means(l) | {"write": qk_write.pop(l) / cnt.clamp_min(1)[:, None]}
                fired, sfired = cnt > 0, scnt > 0
                m = {k: v[sfired if k == "src" else fired].to(dev) for k, v in means.items()}
                rows = {"n_firings": pa.array(cnt.to(torch.int16).numpy())}
                read_means(rows, "before", m["before"], fired, before_J, before_K, rd,
                           sigma_out=before_H, skip_r=not has_r_in)
                read_means(rows, "src", m["src"], sfired, before_J, before_K, rd,
                           sigma_out=before_H, skip_r=not has_r_in)
                read_means(rows, "attn", m["attn"], fired, J_w[l], K_w[l], rd, sigma_out=HS_w_o[l])
                read_means(rows, "write", m["write"], fired, J_w[l], K_w[l], rd, sigma_out=HS_w_o[l])
                read_means(rows, "pred", m["pred"], fired, None, None, rd)
                wcard_l = qk_wcard.pop(l) / n_row.clamp_min(1)[:, None]
                read_means(rows, "card_write", wcard_l[n_row > 0].to(dev), n_row > 0,
                           J_w[l], K_w[l], rd, only_r=True)
                R_idx = qk_neurons.rows(MODEL, l) - l * 4 * QW
                take_4w = pa.array(torch.cat([R_idx[:, 0].flatten(), R_idx[:, 1].flatten()]).numpy())
                cols = qk_sided_keys(l, qk_neurons.width(MODEL, l), MODEL)
                cols |= {k: v.take(take_4w) for k, v in rows.items()}
                cols |= qk_scols.pop(l)
                write(cols, neuron_table("firings", l, site="qk"))
                for site in qacc.sum:
                    qacc.sum[site].pop(l, None)

            if kaccs is not None and l in kq_set:
                w_l = kq_write.pop(l)
                fk_l, fq_l = kq_write_widths.pop(l)
                for site in "kq":
                    acc_s = kaccs[site]
                    cnt = acc_s.count[l].cpu()
                    fired = cnt > 0
                    m = {k: v[fired].to(dev) for k, v in acc_s.means(l).items()}
                    w_sl = w_l[:2 * fk_l] if site == "k" else w_l[2 * fk_l:2 * (fk_l + fq_l)]
                    w_mean = (w_sl / cnt.clamp_min(1)[:, None])[fired].to(dev)
                    f = kq_neurons.width(MODEL, site, l)
                    cols = neuron_keys(l, f, site=site)
                    cols["n_firings"] = pa.array(cnt.to(torch.int16).numpy())
                    read_means(cols, "before", m["before"], fired, before_J, before_K, rd,
                               sigma_out=before_H, skip_r=not has_r_in)
                    read_means(cols, "write", w_mean, fired, J_w[l], K_w[l], rd, sigma_out=HS_w_o[l])
                    read_means(cols, "pred", m["pred"], fired, None, None, rd)
                    cols |= kq_scols.pop((site, l))
                    write(cols, neuron_table("firings", l, site=site))
                    for s_k in acc_s.sum:
                        acc_s.sum[s_k].pop(l, None)
                del w_l

            _PK_CACHE.clear()
            J_in.pop(l, None)
            J_w.pop(l, None)
            K_w.pop(l, None)
            HS_w_o.pop(l, None)
            if l > 0:
                K_out.pop(l - 1, None)
                HS_out_o.pop(l - 1, None)
        del J_in, K_out, HS_out_o, J_w, K_w, HS_w_o
        gc.collect()
        dev_util.empty_cache(dev)

    if head_tables is not None:
        hk_tab = pa.table(head_keys()).filter(pa.array(geometry.head_grid(MODEL).flatten().numpy()))
        ftab = pa.concat_tables(head_tables)
        merged = {name: hk_tab.column(name) for name in hk_tab.column_names}
        for name in ftab.column_names:
            merged[name] = ftab.column(name)
        merged |= hcols
        write_table(pa.table(merged), head_table("firings"))
        print(f"{time.strftime('%H:%M:%S')} heads/firings written in {time.perf_counter() - t_tbl:.0f}s", flush=True)

    if kq_summary is not None:
        p = SUMMARY / f"kq_sources_{STEM}.json"
        prev = json.loads(p.read_text()) if p.exists() else {}
        prev |= {str(k): v for k, v in kq_summary.items()}
        p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))


def _effective_source_batch(requested: int, device: str) -> int:
    """Cap ``source_batch`` on tight-VRAM GPUs or deep wide models so ``cap`` stays comfortably inside VRAM."""
    mem = dev_util.total_memory(device)
    if mem is None:
        return requested
    cfg = registry.text_config(MODEL)
    L, d = cfg.num_hidden_layers, cfg.hidden_size
    cap = requested
    if mem <= 28 * 2**30:
        cap = min(cap, 2)
    elif L >= 60 and d >= 5120 and mem < 100 * 2**30:
        cap = min(cap, 4)
    return cap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default=None, help="a-b (default all)")
    ap.add_argument("--docs", type=int, default=None, help="a smoke test over the first N documents, writing no table")
    ap.add_argument("--batch-docs", type=int, default=32)
    ap.add_argument("--source-batch", type=int, default=8, help="documents a batch in the OV neurons' sources pass")
    ap.add_argument("--device", default=dev_util.default())
    ap.add_argument("--save-minutes", type=float, default=30,
                    help="0: never, the state kept in memory only (a crash reruns the pass); a save holds the sources' lists in flight, tens of GB at a large model's size, twice that while it replaces the last")
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--parts", default="mlp,heads", help="mlp (MLP neurons' firings and context graph), heads (heads/firings and context graph), ov (OV neurons' firings and context graph), ov_through (OV read-through context graph edges and driven_q_mean_share), qk (QK neurons' firings and context graph), kq (K and Q neurons' firings, matches and context graph), experts (a sparse model's experts' firings and context graph)")
    ap.add_argument("--offload", type=int, default=None,
                    help="keep the first N decoder layers on the GPU (in half dtype) and stream the rest from pinned host memory")
    ap.add_argument("--cast", action="store_true",
                    help="keep decoder layers in checkpoint half dtype and upcast one layer at a time to fp32 (auto on CUDA when fp32 weights exceed 55%% of VRAM)")
    args = ap.parse_args()
    parts = args.parts.split(",")
    if args.detach:
        detach(__file__, f"firings_{STEM}.log")
        return
    eff_sb = _effective_source_batch(args.source_batch, args.device)
    if eff_sb < args.source_batch:
        print(f"capping --source-batch {args.source_batch} -> {eff_sb} for VRAM budget", flush=True)
        args.source_batch = eff_sb
    n = registry.text_config(MODEL).num_hidden_layers
    lo, hi = (0, n - 1) if args.layers is None else map(int, args.layers.split("-"))
    layers = list(range(lo, hi + 1))
    docs = documents()
    if args.docs is not None:
        docs = docs[:args.docs]
    def _clear_caches() -> None:
        _PK_CACHE.clear()
        lenses.clear_cache()
        metric.clear_cache()

    if "mlp" in parts:
        acc, src, paths = collect(args, layers, docs, n)
        if args.docs is not None:
            for l in layers:
                print(f"L{l}: {int((acc.count[l] > 0).sum())} poles with a firing in {args.docs} documents, {int(acc.count[l].sum())} firings")
            source_smoke(src)
        else:
            tables(acc, src, layers, args.device)
            del acc, src
            gc.collect()
            for p in paths.values():
                p.unlink(missing_ok=True)
        _clear_caches()
    fused_parts = set(parts) & {"heads", "ov", "qk", "kq"}
    if len(fused_parts) >= 2 or fused_parts == {"heads"}:
        fused_firings(args, lo, hi, docs, fused_parts)
        _clear_caches()
    else:
        if "ov" in parts:
            ov_firings(args, [l for l in ov_neurons.layers(MODEL) if lo <= l <= hi], docs)
            _clear_caches()
        if "qk" in parts:
            qk_firings(args, [l for l in qk_neurons.layers(MODEL) if lo <= l <= hi], docs)
            _clear_caches()
        if "kq" in parts:
            kq_firings(args, [l for l in kq_neurons.layers(MODEL) if lo <= l <= hi], docs)
            _clear_caches()
    if "experts" in parts:
        expert_firings(args, docs)
        _clear_caches()
    if "ov_through" in parts:
        ov_through(args, [l for l in ov_neurons.layers(MODEL) if lo <= l <= hi], docs)
        _clear_caches()
    if args.docs is not None:
        print("smoke test done: no table written", flush=True)
    else:
        metadata.write_layers_table(MODEL)
        metadata.write_manifest(MODEL)


if __name__ == "__main__":
    main()
