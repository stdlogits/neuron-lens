"""What each neuron pole's top firings hold, and what drives them (pipeline stage 17; findings §12, §6): MLP neurons',
heads', experts', OV neurons' and QK neurons', by ``--parts``.

One forward pass over the activation documents (fp32, with TF32 matrix products on CUDA: 3.6 times the speed of
fp32 products, and top-64 lists 99.9% the same), after ``06_activations.py`` has found the firings, fills two
tables, a row per pole.

``mlp_neurons/firings/L<layer>.parquet``. Each read in ``reads`` comes from weights alone. These come from
activations: per pole, the mean over its top firings (``acts``' ``top_doc``, ``top_pos``, where ``top_val > 0``) of
the residual at those positions, read through the lenses:

- ``before_R``, ``before_S``: the residual entering the layer's MLP, through ``mid``: what the pole's
  input holds where it fires;
- ``mlp_R``, ``mlp_S``: the layer's whole MLP output there, through ``out``: what the layer writes when the
  pole fires, the pole and the MLP neurons that fire with it;
- ``pred``: the model's own mean logit there, its prediction of what comes next.

The ``_S`` reads set a vector against the S-lens's footprints, through the lens's polar factor, as ``08_reads.py``'s
``write_S`` does (``neuron_lens.metric.polar``, findings §29).

Each list as in ``reads`` (``_ids``, ``_val``, ``_str``, the top ``TOP``), with a ``_z`` variant: each token's
score z-scored across the layer's poles that fired (for ``pred``, the logit). ``n_firings`` counts a pole's firings;
a pole without any has ``−1``, NaN and empty previews.

``parallel``, ``orthogonal``: the pole's own write against what it reads, mean over its firings. ``parallel`` is how much
its write amplifies (positive) or suppresses (negative) the part of the residual it reads, as a multiple of that part;
``orthogonal`` is how much it adds off that direction, on the same scale (``neuron_lens.firings``).
``pred`` is the mean logit, with the size it has (Gemma 4: the softcap on the mean, not on each firing's logits);
the other reads are directions (scale-free, as every lens read).

**On the cards.** These average over every top firing, so they must stay off the label evidence cards,
which hold firings past ``N_CONTEXTS`` out for scoring (AGENTS.md).

``mlp_neurons/sources/L<layer>.parquet``, from L1, at each pole's first ``N_CONTEXTS`` top firings (the firings the
cards show, so these can sit on them):

- **driven by** (``driven_*``): the exact split of each firing's activation over the embedding, the heads
  and earlier MLP neurons (``neuron_lens.sources``), each upstream MLP neuron in the pole its activation's sign gives.
  ``driven_mlp_layer``, ``driven_mlp_neuron``, ``driven_mlp_pole``, ``driven_mlp_share``: the ``TOP`` largest |mean
  share over the firings|; ``driven_head_layer``, ``driven_head``, ``driven_head_share``: the same of the heads;
  ``emb_share``, ``head_share``, ``mlp_share``: each kind of source's mean share (they sum to 1);
- **fires with** (``with_mlp_*``): the earlier MLP poles active at ``act_top / 4`` or more at the pole's firings,
  by ``with_mlp_lift``, the share of the firings where they are active over their overall ``rate``; ``with_mlp_co``, that
  share.

``n_contexts``: the firings used. Each list is built from ``RANK`` candidates a firing (``RANK_WITH`` for
fires-with), a source outside them counting 0 at that firing; ``with_mlp_*`` needs a source active at two of the pole's
firings (one, if the pole has only one), and its ``rate`` is at least one position in the corpus. Per layer in
``data/summary/sources_<model>.json``: each kind's share and the decomposition's largest error.
``checks/relations.py`` compares the three relations (driven by, wired to, fires with).

``heads/sources.parquet``, a row per head, at each head's first ``N_CONTEXTS`` top firings (``--parts heads``, the documents
holding one, each alone): what drives it through each input (``neuron_lens.sources``), per channel ``c`` of ``v`` (value, what it
copies), ``q`` and ``k`` (query and key, why it looks there): ``<c>_emb_share``, ``<c>_head_share``, ``<c>_mlp_share``,
which sum to 1; the lists ``<c>_driven_head_layer``, ``<c>_driven_head``, ``<c>_driven_head_share`` and
``<c>_driven_mlp_layer``, ``<c>_driven_mlp_neuron``, ``<c>_driven_mlp_pole``, ``<c>_driven_mlp_share``; ``with_mlp_*``,
the MLP poles firing at the query's position, as above.
Per layer in ``data/summary/head_sources_<model>.json``.

``ov_neurons/firings/L<layer>.parquet`` (``--parts ov``), a row per OV neuron pole
(``neuron_lens.ov_neurons``), from the same means at its top firings (``ov_neurons/acts``): ``before_*``, the residual
entering the layer's mixer at the firing (what its gate reads; through the previous layer's ``out``, from L1),
``attn_*``, the layer's whole attention output there (through the lens at the point the heads write, as ``heads/firings``'
``attn_*``), ``pred``; ``n_firings``. An OV neuron reads its value at every position its head attends to, so the
means read no source position (a head's ``src_*``); each firing's looked-at position is in the sources table.

``ov_neurons/sources/L<layer>.parquet`` (``--parts ov``), at each OV neuron pole's first ``N_CONTEXTS`` top
firings, what drives it through each input (``neuron_lens.sources.OVSources``), per channel ``c`` of ``v`` (its value,
along its own channel of what the head mixes) and ``g`` (its gate's pre-activation at the firing): the shares and lists
the heads' table has, and ``with_mlp_*``, the MLP poles firing at the firing's position. The gate's shares weigh each
firing by its pre-activation's size (its parts summed over the firings, over the sizes summed): a gated attention's OV
neuron fires with its gate near ``σ(0)`` at some percent of its top firings, where shares of the gate itself are ratios
of near-zero numbers. And at
every top firing, what it looked at: the position whose residual gives the largest share of the channel's mixed value,
past the first (``src_pos``, ``[TOP]`` as the acts table's ``top_doc``, −1 where none), that share (``src_share``), the
most common tokens there (``src_tokens``) and the first ``N_CONTEXTS`` contexts with the looked-at token in ``⟪ ⟫``
(``src_contexts``, the acts table's ``contexts`` marked as a head's are). Per layer in
``data/summary/ov_sources_<model>.json``, the gate's error in its pre-activation's units, and ``looked``: the share of
top firings looking at their own position (``own``) or 1-3 back (``near``), and the looked-at share's mean.

``experts/firings.parquet`` and ``experts/sources.parquet`` (``--parts experts``, a sparse model's), a row per expert,
as the heads' are, in one pass over the documents holding an expert's top firing (``06_activations.py``'s, by the norm of
its output). The firings' means over its top firings (``neuron_lens.firings.ExpertAccumulator``): ``before_*``, the
residual entering the MLP (what its router and its MLP neurons read; through ``mid``), ``mlp_*``, the layer's whole MLP output
there, and ``out_*``, the expert's own output (what it writes when it fires; both through ``out``), ``pred``;
``n_firings``. The sources at its first ``N_CONTEXTS`` firings (``neuron_lens.sources.ExpertSources``), per channel ``c``
of ``o`` (its output, along itself) and ``r`` (its router logit's margin over the layer's experts' mean): the shares and
lists the heads' table has, and ``with_mlp_*``, the MLP poles firing at the firing's position. Per layer in
``data/summary/expert_sources_<model>.json``.

``qk_neurons/sources/L<layer>.parquet`` (``--parts qk``), a row per QK neuron pole (``neuron_lens.qk_neurons``),
each column twice, ``k_*`` and ``q_*``, at each side's first ``N_CONTEXTS`` top firings (``qk_neurons/acts``): what drives
it through its own input (``neuron_lens.sources.QKSources``: its channel of the convolution, through the window's
positions), the shares and lists an OV neuron's channels have, and ``with_mlp_*``. At every top firing of the query
side, what it read: the writer with the largest exact share (``q_src_pos``, ``q_src_share``, ``q_src_tokens``,
``q_src_contexts``, as an OV neuron's looked-at position), and over its first ``N_CONTEXTS`` the OV neurons
the read goes to (``q_feeds_ov_layer``, ``q_feeds_ov_neuron``, ``q_feeds_ov_pole``, ``q_feeds_ov_share``: each one's
share of the part's squared norm, in the pole the part pushes it toward). Each side's write over those firings (``k_write_*``,
``q_write_*``, as the firings table's ``write_*``), which a card may show. Per layer in ``data/summary/qk_sources_<model>.json``,
with ``looked``: the share of reads whose top writer is the read's own position or 1-3 back, and the top writer's mean
share.

``qk_neurons/firings/L<layer>.parquet`` (``--parts qk``), per side, the means at its top firings: ``before_*``,
``attn_*`` and ``pred`` as an OV neuron's, and ``write_*``, what the side writes through the output projection,
exactly (a read's part; a key's term in every later read of its slot in the document), through the lens at the point the
heads write;
``q_src_*``, the residual entering the layer at each read's top writer (through the previous layer's ``out``), what
the slot was written from. ``k_n_firings``, ``q_n_firings``.

``k_neurons/firings/L<layer>.parquet`` and ``q_neurons/firings/L<layer>.parquet`` (``--parts kq``: a softmax
attention's K and Q neurons, ``neuron_lens.kq_neurons``), the means at each pole's top firings: ``before_*``, the
residual entering the layer's mixer there (what the key or query reads; through the previous layer's ``out``, from L1),
and ``pred``; ``n_firings``. ``k_neurons/sources`` and ``q_neurons/sources``: at every top firing, the other side of its
strongest pairing in the attention there, by its work (``kq_neurons``: a Q neuron's ``p_ts Q_i(t) (κ_i(s) − κ̄_i(t))``,
a K neuron's ``p_ts λ_j(t) (K_j(s) − K̄_j(t))``, a term per key): a Q neuron's matched key, the earlier position past
the first with the largest term, and a K neuron's matching query, the query head (``match_head``) and later position
where its key's term is largest (``match_pos``, ``[TOP]`` as the acts table's ``top_doc``, −1 where none); that term's
share of the positive terms in the query's work (``match_share``); the unit on the other side carrying most of the
term through ``M`` (``match_partner``, a K neuron of the key-value head or a Q neuron of the matching query head, and
its share of the term, ``match_partner_share``); the most common tokens there (``match_tokens``) and the first
``N_CONTEXTS`` contexts with the matched token in ``⟪ ⟫`` (``match_contexts``, after the firing for a K neuron). A match is never the firing's
own position: a token's query commonly finds its own key (like matches like), and the match would mostly name the
firing again. The own position's term is ``self_share`` instead, its share of the positive terms in the work of the
query at the firing (the pole's mean over its top firings). Per layer in ``data/summary/kq_sources_<model>.json``: the
share of matches 1-3 away, the mean share and the mean ``self_share``. At each pole's first ``N_CONTEXTS`` top firings
the same tables add what drives it (``neuron_lens.sources.KQSources``: its row of the residual at its own position, the
norms' scales held, its parts signed by its sign there and weighed by its size), as an OV neuron's gate (``emb_share``,
``mlp_share``, ``heads_share``, ``const_share``, ``driven_head_*``, ``driven_mlp_*``, ``driven_ov_*``, ``with_mlp_*``,
``n_contexts``), and the OV neurons it moves (``feeds_ov_*``: its first-order parts of them, ``kq_neurons.q_feeds`` and
``k_feeds``, each OV neuron's share of their squared norm in the pole it is pushed toward).

In a model with OV neurons, every ``driven`` list of heads (the MLP neurons', heads' and OV neurons' sources)
has an OV neuron twin, ``driven_ov_layer``, ``driven_ov_neuron``, ``driven_ov_pole``, ``driven_ov_share``
(per channel in the head tables): the same parts kept by OV neuron, each in the pole its activation's sign gives.
A DeltaNet layer's OV neurons' sources add ``driven_qk_layer``, ``driven_qk_neuron``, ``driven_qk_pole``,
``driven_qk_share``: each firing split exactly over the QK neurons it read through (``OVSources``); a softmax layer's,
in a model with K and Q neurons, ``driven_k_*`` and ``driven_q_*``, each firing's first-order parts by them, and
``driven_q_mean_share``, the mean query's, which no Q neuron carries. ``--parts ov_through`` computes those columns
alone into the sources tables already here, the rest of each table as it is (a released catalog gaining QK neurons,
``catalog_queue.sh``'s ``APPEND=qk``, or K and Q neurons).

The MLP neurons' pass saves every ``--save-minutes`` and resumes there; the checkpoints go with the tables.

A sparse MLP's neurons (``neuron_lens.experts``): their activations are gathered at the positions some firing sits at,
their writes read a layer at a time from the experts' own weights (``sources.Stream``), and a firing's map carries its
routing weight (``firings``); a routed pole's shares don't (it multiplies the activation and each source's part alike).
The state grows with the MLP neurons: per layer, ``P·f · d · 4`` bytes a site for the firings' sums (2.2 GB for each of
Qwen3.5-35B-A3B's three sites a layer, 260 GB for its 40 layers) and about ``P·f · N_CONTEXTS · RANK · 8`` for the sources'
candidates (2.7 GB a layer), on the CPU: run such a model a few layers at a time (``--layers``). On CUDA, when the fp32
weights exceed 55% of VRAM (or with ``--cast`` / ``--offload N``), decoder layers stay in their checkpoint half dtype
(or pinned host memory) and upcast one layer at a time to fp32 (``sources.load_fp32_stack``), fitting 27B–35B models on
an 80 GB GPU with bit-identical weights.

    python scripts/pipeline/firings.py [--detach] [--layers a-b] [--docs N] [--batch-docs 32] [--parts mlp,heads,ov,qk,experts]

``--docs N`` is a smoke test: only the first N documents, printing what it collected, writing no table.
"""
import argparse
import functools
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
from neuron_lens.estimator import metric
from neuron_lens.models import arch, experts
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
    head_keys,
    head_table,
    neuron_keys,
    neuron_table,
    put,
    qk_sided_keys,
    round_tf32,
    site_signs,
    tokenizer,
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

R_FIT, S_FIT = arch.fits(MODEL)
STEM = arch.stem(MODEL)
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
    acc = Accumulator({l: layer_plan(l) for l in layers}, arch.n_poles(MODEL) * experts.stack_width(stack), cfg.hidden_size,
                      args.device)
    src = Sources(stack, layers, args.device, sum(len(d) for d in docs))
    meta = {"model": MODEL, "layers": layers, "top": TOP, "docs": len(docs)}
    next_doc = 0
    if args.docs is None and all(p.exists() for p in paths.values()):  # saved one after the other: a save cut short between them can't resume
        saved = {name: torch.load(p, weights_only=False, map_location="cpu") for name, p in paths.items()}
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


def tables(acc: Accumulator, src: Sources, layers: list[int], dev) -> None:
    rd = readout(dev)
    J_out, J_mid = arch.lens(MODEL, "R_out", R_FIT), arch.lens(MODEL, "R_mid", R_FIT)
    K_mid, K_out = arch.lens(MODEL, "S_mid", S_FIT), arch.lens(MODEL, "S_out", S_FIT)
    summary = {}
    for l in layers:
        t0 = time.perf_counter()
        cnt = acc.count[l].cpu()
        fired = cnt > 0
        m = {k: v[fired].to(dev) for k, v in acc.means(l).items()}
        cols = neuron_keys(l, len(fired) // arch.n_poles(MODEL))
        cols["n_firings"] = pa.array(cnt.to(torch.int16).numpy())
        gains = acc.gains(l)
        cols["parallel"], cols["orthogonal"] = pa.array(gains[:, 0].numpy()), pa.array(gains[:, 1].numpy())
        read_means(cols, "before", m["before"], fired, J_mid[l], K_mid[l], rd)
        read_means(cols, "mlp", m["mlp"], fired, J_out[l] if l < len(J_out) else None, K_out[l], rd)
        read_means(cols, "pred", m["pred"], fired, None, None, rd)
        d = src.dense[l]
        n = d["n"].sum().clamp_min(1)
        err = d["err"].item() if d["n"].sum() > 0 else float("nan")
        summary[l] = {"firings": int(d["n"].sum()), "err": err, "emb": float(d["emb"].sum() / n),
                      "mlp": float(d["mlp"].sum() / n), "heads": float(d["heads"].sum() / n), "const": float(d["const"].sum() / n)}
        print(f"L{l}: {summary[l]}", flush=True)
        scols, gtab = src.table(l)
        cols |= scols
        write(cols, neuron_table("firings", l))
        graph.write_graph(gtab, graph.graph_path("context_mlp", l))
        for site in acc.sum:
            acc.sum[site].pop(l, None)
        src.held.pop(l, None)
        src.dense.pop(l, None)
        gc.collect()
        print(f"{time.strftime('%H:%M:%S')} firings L{l} in {time.perf_counter() - t0:.0f}s", flush=True)
    p = SUMMARY / f"sources_{STEM}.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev |= {str(k): v for k, v in summary.items()}
    p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))


def source_smoke(src: Sources) -> None:
    for M in src.layers:
        d = src.dense[M]
        n = d["n"].sum().clamp_min(1)
        err = d["err"].item() if d["n"].sum() > 0 else float("nan")
        print(f"L{M}: {{'firings': {int(d['n'].sum())}, 'err': {err}, 'emb': {float(d['emb'].sum() / n)}, "
              f"'mlp': {float(d['mlp'].sum() / n)}, 'heads': {float(d['heads'].sum() / n)}, 'const': {float(d['const'].sum() / n)}}}",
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
    """``ov_neurons/sources``' read-through columns alone, into the tables here: the OV neuron firings that ``--parts
    ov`` splits into sources, split over the units they read through (``OVSources.read_through``: a DeltaNet layer's QK
    neurons, ``driven_qk_*``; a softmax layer's K and Q neurons, ``driven_k_*``, ``driven_q_*``,
    ``driven_q_mean_share``), without the sources or the firings; every other column as it is. Other layers get the
    columns empty, as ``--parts ov`` leaves them."""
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
                          centred=arch.centred(MODEL), sites=("before", "attn", "pred"))
    src = OVSources(stack, args.device, sum(len(d) for d in docs), layers)
    t0 = time.perf_counter()
    dev_util.reset_peak_memory(args.device)
    src_w = src.W
    src.run(docs, args.source_batch, acc=acc, acc_row=lambda m, j, w=src_w: (j // w) * widths[m] + (j % w))
    peak = dev_util.memory_report(args.device)
    remove_fp32(stack)
    del stack
    src.stack = src.flow = None
    gc.collect()
    dev_util.empty_cache(args.device)
    print(f"{time.strftime('%H:%M:%S')} OV neurons: {int(src.count.sum())} firings' sources in {time.perf_counter() - t0:.0f}s{peak}", flush=True)
    summary = {M: v for M, v in src.summary().items() if M in layers}
    for M in sorted(summary)[::max(1, len(summary) // 8)]:
        print(f"L{M}: {summary[M]}", flush=True)
    print("largest error per channel:", {c: max(v[c]["err"] for v in summary.values()) for c in src.channels}, flush=True)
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
    p = SUMMARY / f"ov_sources_{STEM}.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev |= {str(k): v for k, v in summary.items()}
    p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))
    del src
    rd = readout(args.device)
    J_in, K_out = arch.attn_in_lens(MODEL, "R", R_FIT), arch.lens(MODEL, "S_out", S_FIT)
    J_w, K_w = arch.head_write_lens(MODEL, "R", R_FIT), arch.head_write_lens(MODEL, "S", S_FIT)
    for l in layers:
        t0 = time.perf_counter()
        cnt = acc.count[l].cpu()
        fired = cnt > 0
        m = {k: v[fired].to(args.device) for k, v in acc.means(l).items()}
        cols = neuron_keys(l, ov_neurons.width(MODEL, l), site="ov")
        cols["n_firings"] = pa.array(cnt.to(torch.int16).numpy())
        read_means(cols, "before", m["before"], fired, J_in[l] if l > 0 else None, K_out[l - 1] if l > 0 else None, rd)
        read_means(cols, "attn", m["attn"], fired, J_w[l], K_w[l], rd)
        read_means(cols, "pred", m["pred"], fired, None, None, rd)
        cols |= ov_scols.pop(l)
        write(cols, neuron_table("firings", l, site="ov"))
        for site in acc.sum:
            acc.sum[site].pop(l, None)
        print(f"{time.strftime('%H:%M:%S')} ov_neurons/firings L{l} in {time.perf_counter() - t0:.0f}s", flush=True)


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
                    j: torch.Tensor, rk: torch.Tensor, off_q: int, nw_k: int, nw_q: int) -> None:
        """Process all K and Q firings of layer ``l`` in this batch from ``prep`` (``kq_neurons.attend`` or
        ``kq_neurons.attend_bgdn``)."""
        if isinstance(prep, kq_neurons.DeltaKQState):
            self._match_bgdn(l, prep, lens, bi, t, j, rk, off_q, nw_k, nw_q)
            return
        p, K, Q, Kbar = prep.p, prep.K, prep.Q, prep.Kbar
        B, n, G, hd = K.shape
        H, rep = Q.shape[2], prep.rep
        ar = torch.arange(n, device=K.device)
        share_of = lambda x, den: torch.where(den > 0, x / den, float("nan"))  # noqa: E731
        is_q = j >= off_q
        for site, sel in (("q", is_q), ("k", ~is_q)):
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
                    from neuron_lens.estimator import layers as _est_layers
                    F_n = len(s_c)
                    parts = torch.empty((F_n, hd), device=K.device, dtype=K.dtype)
                    f_chunk = max(1, (16 * 2**20) // max(1, n * hd))
                    for f0 in range(0, F_n, f_chunk):
                        f1 = min(f0 + f_chunk, F_n)
                        b_rot = _est_layers._rope(prep.b["q"]["A"][h[f0:f1], :, c[f0:f1]], prep.cos[t_s[f0:f1]], prep.sin[t_s[f0:f1]])
                        b_at_u = _est_layers._rope(b_rot[:, None, :].expand(-1, n, -1), prep.cos[None], -prep.sin[None])
                        M_all = prep.scale * torch.einsum("fud,fdj->fuj", b_at_u, prep.b["k"]["A"][g[f0:f1]])
                        MK = M_all * K[bi_s[f0:f1], :, g[f0:f1]]
                        vk = valid_k[f0:f1]
                        MK_bar = (MK * vk[:, :, None]).sum(1) / vk.sum(1).clamp_min(1).float()[:, None]
                        fi = torch.arange(f1 - f0, device=K.device)
                        parts[f0:f1] = q_val[f0:f1, None] * (MK[fi, s_c[f0:f1]] - MK_bar)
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

    def _match_bgdn(self, l: int, prep: kq_neurons.DeltaKQState, lens: torch.Tensor, bi: torch.Tensor, t: torch.Tensor,
                    j: torch.Tensor, rk: torch.Tensor, off_q: int, nw_k: int, nw_q: int) -> None:
        """Exact Q↔K matching for a bilinear GDN layer (``kq_neurons.DeltaKQState``)."""
        un = prep.un
        B, n, Hk, dk = prep.K.shape
        rep, dv = prep.rep, un.u.shape[-1]
        dev = prep.K.device
        ar = torch.arange(n, device=dev)
        share_of = lambda x, den: torch.where(den > 0, x / den, float("nan"))  # noqa: E731
        is_q = j >= off_q
        for site, sel in (("q", is_q), ("k", ~is_q)):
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
                # ||u_t ⊙ gate_u|| = sqrt((u_t^2) · (gate_u^2)) via F-chunked batched einsum (~64 MB cap, 0 syncs).
                F_s = len(bi_s)
                gate2_t = un.gate.pow(2).transpose(1, 2)  # [B, Hv, n, dv]
                u_t2 = u_t.pow(2)
                chunk = max(1, (16 * 2**20) // max(1, rep * n * dv))
                ug_norm = torch.empty(F_s, rep, n, device=dev)
                for s0 in range(0, F_s, chunk):
                    s1 = min(s0 + chunk, F_s)
                    g2_sel = gate2_t[b2[s0:s1], vs[s0:s1]]  # [c, rep, n, dv]
                    ug_norm[s0:s1] = torch.einsum("fvd,fvnd->fvn", u_t2[s0:s1], g2_sel).clamp_min(0).sqrt()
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

    def finalize(self) -> None:
        """Move accumulated on-device match tensors to CPU once after the pass."""
        for key, o in self.out.items():
            self.out[key] = {k: v.cpu() for k, v in o.items()}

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
        tok = tokenizer()
        dec = functools.cache(lambda i: tok.decode([i]))
        doc, pos, mp = top_doc.tolist(), top_pos.tolist(), o["pos"].tolist()
        cols["match_tokens"] = pa.array([" | ".join(f"{dec(x)!r}×{c}" for x, c in Counter(
            int(self.docs[d][s_]) for d, s_ in zip(dr, sr) if s_ >= 0).most_common(5)) for dr, sr in zip(doc, mp)])
        entries, counts = [], []
        n_docs = len(self.docs)
        for dr, pr, sr in zip(doc, pos, mp):
            n0 = len(entries)
            for d, p_, s_ in zip(dr[:N_CONTEXTS], pr[:N_CONTEXTS], sr[:N_CONTEXTS]):
                if 0 <= d < n_docs:
                    entries.append((d, p_, s_ if s_ >= 0 else None))
            counts.append(len(entries) - n0)
        dec_ctx = batch_contexts(tok, self.docs, entries)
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
        from neuron_lens.sources.stream import merged, top_by_row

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
        u_rows, u_ids, sum_sh = merged(row_i, pid_other, pshare[row_i, rk_i], 2 * f_other)
        _, _, sum_cnt = merged(row_i, pid_other, torch.ones(len(row_i)), 2 * f_other)
        mean_sh = sum_sh / n_m[u_rows]
        hit_rate = sum_cnt / n_m[u_rows]
        top_ids, top_val, top_hit = top_by_row(u_rows, u_ids, mean_sh, n_rows, TOP, mean_sh, hit_rate)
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
    """``k_neurons/`` and ``q_neurons/``' ``firings`` (the residual at each pole's top firings, read) and ``sources``
    (what drives them, ``feeds_ov_*``, and each firing's match, ``KQMatcher``), in one pass for ``--parts kq``."""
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
                                   centred=arch.centred(MODEL), sites=("before", "pred")) for site in "kq"}
    matcher = KQMatcher(layers, tops, docs, args.device)
    src = KQSources(stack, args.device, sum(len(d) for d in docs), layers)
    t0 = time.perf_counter()
    src.run(docs, args.batch_docs, accs=means, matcher=matcher)
    matcher.finalize()
    print(f"{time.strftime('%H:%M:%S')} K and Q neurons: {int(src.count.sum())} firings' sources, means & matches in "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
    remove_fp32(stack)
    del stack
    src.stack = src.flow = None
    gc.collect()
    dev_util.empty_cache(args.device)
    summary = {l: matcher.summary(l) | {"sources": v} for l, v in src.summary().items() if l in layers}
    for l, v in summary.items():
        print(f"L{l}: {v}", flush=True)
    print("largest error:", max(v["sources"]["x"]["err"] for v in summary.values()), flush=True)
    if args.docs is not None:
        for l in layers:
            for site in "kq":
                t, gtab = src.table(l, site)
                mg = matcher.graph(site, l)
                matcher.columns(site, l, tops[site, l][0], tops[site, l][1])
                n = t["n_contexts"].to_numpy()
                print(f"L{l} {site}: {int((n > 0).sum())} poles split, {int((means[site].count[l] > 0).sum())} fired; "
                      f"{gtab.num_rows} source/feed edges, {mg.num_rows} match edges")
        return
    rd = readout(args.device)
    J_in, K_out = arch.attn_in_lens(MODEL, "R", R_FIT), arch.lens(MODEL, "S_out", S_FIT)
    J_w, K_w = arch.head_write_lens(MODEL, "R", R_FIT), arch.head_write_lens(MODEL, "S", S_FIT)
    for l in layers:
        g_parts = []
        for site in "kq":
            acc = means[site]
            cnt = acc.count[l].cpu()
            fired = cnt > 0
            m = {k: v[fired].to(args.device) for k, v in acc.means(l).items()}
            w_mean = src.means(l, site, cnt)[fired].to(args.device)
            f = kq_neurons.width(MODEL, site, l)
            cols = neuron_keys(l, f, site=site)
            cols["n_firings"] = pa.array(cnt.to(torch.int16).numpy())
            read_means(cols, "before", m["before"], fired, J_in[l] if l > 0 else None,
                       K_out[l - 1] if l > 0 else None, rd)
            read_means(cols, "write", w_mean, fired, J_w[l], K_w[l], rd)
            read_means(cols, "pred", m["pred"], fired, None, None, rd)
            doc, pos, _ = tops[site, l]
            scols, sgtab = src.table(l, site)
            cols |= scols | matcher.columns(site, l, doc, pos)
            write(cols, neuron_table("firings", l, site=site))
            g_parts.append(sgtab)
            g_parts.append(matcher.graph(site, l))
            print(f"{time.strftime('%H:%M:%S')} {site}_neurons/firings L{l}", flush=True)
        nonempty = [x for x in g_parts if x.num_rows > 0]
        graph.write_graph(pa.concat_tables(nonempty) if nonempty else graph.empty_table(),
                          graph.graph_path("context_kq", l))
    p = SUMMARY / f"kq_sources_{STEM}.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev |= {str(k): v for k, v in summary.items()}
    p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))


_PK_CACHE: list[tuple[torch.Tensor, str, torch.Tensor]] = []


def _polar_k(K: torch.Tensor, device: torch.device) -> torch.Tensor:
    dev_s = str(device)
    ptr, off, shp = K.untyped_storage().data_ptr(), K.storage_offset(), K.shape
    for ref, ds, pk in _PK_CACHE:
        if ds == dev_s and ref.untyped_storage().data_ptr() == ptr and ref.storage_offset() == off and ref.shape == shp:
            return pk
    if len(_PK_CACHE) >= 4:
        _PK_CACHE.pop(0)
    Kd = K.to(device)
    pk = metric.polar(Kd) @ Kd
    _PK_CACHE.append((K, dev_s, pk))
    return pk


def read_means(cols: dict, site: str, vec: torch.Tensor, fired: torch.Tensor, J, K, rd: tuple, *,
               only_r: bool = False) -> None:
    """``<site>_R``, ``_R_z``, ``_S``, ``_S_z`` of mean vectors ``vec`` ``[rows that fired, d]`` (``fired`` ``[rows]``)
    through lenses ``J`` and ``K``: with no lens, the S side alone, of the embedding (the residual entering L0); for
    ``site`` ``pred``, the mean logit (``pred``, ``pred_z``); with ``only_r=True``, only ``<site>_R``."""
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
        r = layer_reads(vec.T, unembed, gamma, J, signs=(1,), k=TOP, kz=TOP, softcap=CAP, centre=arch.centred(MODEL))
        add(f"{site}_R", r["ids"][1], r["probs"][1])
        return
    if site == "pred":
        r = layer_reads(vec.T, unembed, gamma, None, signs=(1,), k=TOP, kz=TOP, softcap=CAP, renorm=False)
        add("pred", r["ids"][1], r["probs"][1])
        add("pred_z", r["zids"][1], r["z"][1])
        return
    if K is None:
        cov = vec
        for name in (f"{site}_R", f"{site}_R_z"):
            put(cols, name, torch.full((len(fired), TOP), -1), torch.full((len(fired), TOP), float("nan")))
    else:
        r = layer_reads(vec.T, unembed, gamma, J, signs=(1,), k=TOP, kz=TOP, softcap=CAP, centre=arch.centred(MODEL))
        add(f"{site}_R", r["ids"][1], r["probs"][1])
        add(f"{site}_R_z", r["zids"][1], r["z"][1])
        cov = vec @ _polar_k(K, vec.device)  # a vector against the footprints' rotation (§29)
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
                          centred=arch.centred(MODEL))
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
    rd = readout(dev)
    J_in, K_out = arch.attn_in_lens(MODEL, "R", R_FIT), arch.lens(MODEL, "S_out", S_FIT)
    J_w, K_w = arch.head_write_lens(MODEL, "R", R_FIT), arch.head_write_lens(MODEL, "S", S_FIT)
    for l in layers:
        t0 = time.perf_counter()
        cnt, scnt = acc.count[l].cpu(), acc.src_count[l].cpu()
        n_ctx = src.count[l * 4 * QW:(l + 1) * 4 * QW]
        means = acc.means(l) | {"write": src.means(l, cnt)}
        fired, sfired = cnt > 0, scnt > 0
        m = {k: v[sfired if k == "src" else fired].to(dev) for k, v in means.items()}
        rows = {"n_firings": pa.array(cnt.to(torch.int16).numpy())}
        before = (J_in[l], K_out[l - 1]) if l > 0 else (None, None)
        read_means(rows, "before", m["before"], fired, *before, rd)
        read_means(rows, "src", m["src"], sfired, *before, rd)
        read_means(rows, "attn", m["attn"], fired, J_w[l], K_w[l], rd)
        read_means(rows, "write", m["write"], fired, J_w[l], K_w[l], rd)
        read_means(rows, "pred", m["pred"], fired, None, None, rd)
        read_means(rows, "card_write", src.means(l, n_ctx, card=True)[n_ctx > 0].to(dev), n_ctx > 0, J_w[l], K_w[l], rd,
                   only_r=True)
        R = qk_neurons.rows(MODEL, l) - l * 4 * QW  # [2, 2, w_l]: [pole, side, n]
        take_4w = pa.array(torch.cat([R[:, 0].flatten(), R[:, 1].flatten()]).numpy())
        cols = qk_sided_keys(l, qk_neurons.width(MODEL, l), MODEL)
        cols |= {k: v.take(take_4w) for k, v in rows.items()}
        scols, gtab = src.table(l)
        cols |= scols
        write(cols, neuron_table("firings", l, site="qk"))
        graph.write_graph(gtab, graph.graph_path("context_qk", l))
        for site in acc.sum:
            acc.sum[site].pop(l, None)
        print(f"{time.strftime('%H:%M:%S')} qk_neurons/firings L{l} in {time.perf_counter() - t0:.0f}s", flush=True)


def head_firings_collect(args, docs: list[torch.Tensor], stack=None) -> HeadAccumulator:
    """Collect ``before``, ``src``, ``attn`` and ``pred`` at every head's top firings over the unique documents that hold one."""
    dev_util.enable_tf32(args.device)
    geo = arch.layout(MODEL)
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
    acc = HeadAccumulator(plan, heads_per_layer, stack.config.hidden_size, args.device, centred=arch.centred(MODEL))
    over_docs(stack, acc, [docs[d] for d in u_docs], args, "head firings")
    if own_stack:
        remove_fp32(stack)
        del stack
        gc.collect()
        dev_util.empty_cache(args.device)
    return acc


def head_firings_table(acc: HeadAccumulator, dev, *, src_cols: dict | None = None, shared=None) -> None:
    """Write ``heads/firings.parquet`` from ``HeadAccumulator``'s means through the lenses, folded with
    ``HeadSources`` scalar columns when provided."""
    geo = arch.layout(MODEL)
    if shared is not None:
        rd, J_in, K_out, J_w, K_w = shared
    else:
        rd = readout(dev)
        J_in, K_out = arch.attn_in_lens(MODEL, "R", R_FIT), arch.lens(MODEL, "S_out", S_FIT)
        J_w, K_w = arch.head_write_lens(MODEL, "R", R_FIT), arch.head_write_lens(MODEL, "S", S_FIT)
    hk_tab = pa.table(head_keys()).filter(pa.array(arch.head_grid(MODEL).flatten().numpy()))
    out = []
    t0 = time.perf_counter()
    for l, g in enumerate(geo):
        cnt, scnt = acc.count[l].cpu(), acc.src_count[l].cpu()
        means = acc.means(l)
        fired, sfired = cnt > 0, scnt > 0
        cols = {"n_firings": pa.array(cnt.to(torch.int16).numpy())}
        before = (J_in[l], K_out[l - 1]) if l > 0 else (None, None)
        read_means(cols, "before", means["before"][fired].to(dev), fired, *before, rd)
        read_means(cols, "src", means["src"][sfired].to(dev), sfired, *before, rd)
        read_means(cols, "attn", means["attn"][fired].to(dev), fired, J_w[l], K_w[l], rd)
        read_means(cols, "pred", means["pred"][fired].to(dev), fired, None, None, rd)
        out.append(pa.table(cols))
    ftab = pa.concat_tables(out)
    merged = {name: hk_tab.column(name) for name in hk_tab.column_names}
    for name in ftab.column_names:
        merged[name] = ftab.column(name)
    src_names = ["n_contexts"] + [
        f"{c}_{k}_share" for c in ("v", "q", "k") for k in ("emb", "mlp", "const", "head")
    ]
    out_path = head_table("firings")
    if src_cols is None:
        n_rows = hk_tab.num_rows
        existing = None
        if out_path.exists():
            prev = pq.read_table(out_path)
            if prev.num_rows == n_rows and all(k in prev.column_names for k in src_names):
                existing = prev
        if existing is not None:
            src_cols = {k: existing.column(k).combine_chunks() for k in src_names}
            if not pa.types.is_int16(src_cols["n_contexts"].type):
                src_cols["n_contexts"] = src_cols["n_contexts"].cast(pa.int16())
            for k in src_names[1:]:
                if not pa.types.is_float32(src_cols[k].type):
                    src_cols[k] = src_cols[k].cast(pa.float32())
        else:
            nan_col = pa.array(np.full(n_rows, np.nan, dtype=np.float32), pa.float32())
            src_cols = {"n_contexts": pa.array(np.zeros(n_rows, dtype=np.int16), pa.int16())} | {
                k: nan_col for k in src_names[1:]
            }
    merged |= src_cols
    write_table(pa.table(merged), out_path)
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
    acc = ExpertAccumulator(plans, E, stack.config.hidden_size, args.device, centred=arch.centred(MODEL))
    src = ExpertSources(stack, args.device, positions, first, E)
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
    J_out, J_mid = arch.lens(MODEL, "R_out", R_FIT), arch.lens(MODEL, "R_mid", R_FIT)
    K_mid, K_out = arch.lens(MODEL, "S_mid", S_FIT), arch.lens(MODEL, "S_out", S_FIT)
    out = []
    for l in acc.layers:
        cnt = acc.count[l].cpu()
        fired = cnt > 0
        m = {k: v[fired].to(dev) for k, v in acc.means(l).items()}
        cols = expert_keys([l], E) | {"n_firings": pa.array(cnt.to(torch.int16).numpy())}
        J_o = J_out[l] if l < len(J_out) else None
        read_means(cols, "before", m["before"], fired, J_mid[l], K_mid[l], rd)
        read_means(cols, "mlp", m["mlp"], fired, J_o, K_out[l], rd)
        read_means(cols, "write", m["out"], fired, J_o, K_out[l], rd)
        read_means(cols, "pred", m["pred"], fired, None, None, rd)
        if src_cols_by_layer is not None and l in src_cols_by_layer:
            cols |= src_cols_by_layer[l]
        out.append(pa.table(cols))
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
    centred = arch.centred(MODEL)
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
        geo = arch.layout(MODEL)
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
            sp_["src"].stack = sp_["src"].flow = None
    gc.collect()
    dev_util.empty_cache(dev)
    print(f"{time.strftime('%H:%M:%S')} fused sources finished in {time.perf_counter() - t0:.0f}s{peak}", flush=True)

    # Write tables for each active part using shared readout/lenses
    rd = None if args.docs is not None else readout(dev)
    J_in = None if args.docs is not None else arch.attn_in_lens(MODEL, "R", R_FIT)
    K_out = None if args.docs is not None else arch.lens(MODEL, "S_out", S_FIT)
    J_w = None if args.docs is not None else arch.head_write_lens(MODEL, "R", R_FIT)
    K_w = None if args.docs is not None else arch.head_write_lens(MODEL, "S", S_FIT)

    if head_spec is not None:
        hsrc, hacc = head_spec["src"], head_spec["acc"]
        summary = hsrc.summary()
        worst = {c: max(s[c]["err"] for s in summary.values()) for c in ("v", "q", "k")}
        print("heads largest error per channel:", worst, flush=True)
        if args.docs is None:
            hcols, hgtabs = hsrc.table()
            head_firings_table(hacc, dev, src_cols=hcols, shared=(rd, J_in, K_out, J_w, K_w))
            for l, gtab in hgtabs.items():
                graph.write_graph(gtab, graph.graph_path("context_heads", l))
            (SUMMARY / f"head_sources_{STEM}.json").write_text(json.dumps(summary))
        else:
            hsrc.table()
        head_spec = None
        del hsrc, hacc
        gc.collect()

    if ov_spec is not None:
        osrc, oacc = ov_spec["src"], ov_spec["acc"]
        summary = {M: v for M, v in osrc.summary().items() if M in ov_layers}
        print("OV largest error per channel:", {c: max(v[c]["err"] for v in summary.values()) for c in osrc.channels}, flush=True)
        if args.docs is not None:
            for l in ov_layers:
                osrc.table(l)
        else:
            ov_scols = {}
            for l in ov_layers:
                ocols, ogtab, through_tab = osrc.table(l)
                ov_scols[l] = ocols
                graph.write_graph(ogtab, graph.graph_path("context_ov", l))
                if osrc.QW or osrc.kq:
                    graph.write_graph(through_tab, graph.graph_path("context_ov_through", l))
            p = SUMMARY / f"ov_sources_{STEM}.json"
            prev = json.loads(p.read_text()) if p.exists() else {}
            prev |= {str(k): v for k, v in summary.items()}
            p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))
            for l in ov_layers:
                cnt = oacc.count[l].cpu()
                fired = cnt > 0
                m = {k: v[fired].to(dev) for k, v in oacc.means(l).items()}
                cols = neuron_keys(l, ov_neurons.width(MODEL, l), site="ov")
                cols["n_firings"] = pa.array(cnt.to(torch.int16).numpy())
                read_means(cols, "before", m["before"], fired, J_in[l] if l > 0 else None, K_out[l - 1] if l > 0 else None, rd)
                read_means(cols, "attn", m["attn"], fired, J_w[l], K_w[l], rd)
                read_means(cols, "pred", m["pred"], fired, None, None, rd)
                cols |= ov_scols.pop(l)
                write(cols, neuron_table("firings", l, site="ov"))
                for site in oacc.sum:
                    oacc.sum[site].pop(l, None)

    if qk_spec is not None:
        qsrc, qacc = qk_spec["src"], qk_spec["acc"]
        QW = qk_neurons.width(MODEL)
        summary = {M: v for M, v in qsrc.summary().items() if M in qk_layers}
        if args.docs is not None:
            for l in qk_layers:
                qsrc.table(l)
        else:
            p = SUMMARY / f"qk_sources_{STEM}.json"
            prev = json.loads(p.read_text()) if p.exists() else {}
            prev |= {str(k): v for k, v in summary.items()}
            p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))
            for l in qk_layers:
                cnt, scnt = qacc.count[l].cpu(), qacc.src_count[l].cpu()
                n_row = qsrc.count[l * 4 * QW:(l + 1) * 4 * QW]
                means = qacc.means(l) | {"write": qsrc.means(l, cnt)}
                fired, sfired = cnt > 0, scnt > 0
                m = {k: v[sfired if k == "src" else fired].to(dev) for k, v in means.items()}
                rows = {"n_firings": pa.array(cnt.to(torch.int16).numpy())}
                before = (J_in[l], K_out[l - 1]) if l > 0 else (None, None)
                read_means(rows, "before", m["before"], fired, *before, rd)
                read_means(rows, "src", m["src"], sfired, *before, rd)
                read_means(rows, "attn", m["attn"], fired, J_w[l], K_w[l], rd)
                read_means(rows, "write", m["write"], fired, J_w[l], K_w[l], rd)
                read_means(rows, "pred", m["pred"], fired, None, None, rd)
                read_means(rows, "card_write", qsrc.means(l, n_row, card=True)[n_row > 0].to(dev), n_row > 0,
                           J_w[l], K_w[l], rd, only_r=True)
                R_idx = qk_neurons.rows(MODEL, l) - l * 4 * QW
                take_4w = pa.array(torch.cat([R_idx[:, 0].flatten(), R_idx[:, 1].flatten()]).numpy())
                cols = qk_sided_keys(l, qk_neurons.width(MODEL, l), MODEL)
                cols |= {k: v.take(take_4w) for k, v in rows.items()}
                qcols, qgtab = qsrc.table(l)
                cols |= qcols
                write(cols, neuron_table("firings", l, site="qk"))
                graph.write_graph(qgtab, graph.graph_path("context_qk", l))
                for site in qacc.sum:
                    qacc.sum[site].pop(l, None)

    if kq_spec is not None:
        ksrc, kaccs, matcher = kq_spec["src"], kq_spec["accs"], kq_spec["matcher"]
        summary = {l: matcher.summary(l) | {"sources": v} for l, v in ksrc.summary().items() if l in kq_layers}
        print("K/Q largest error:", max(v["sources"]["x"]["err"] for v in summary.values()), flush=True)
        if args.docs is None:
            for l in kq_layers:
                g_parts = []
                for site in "kq":
                    acc_s = kaccs[site]
                    cnt = acc_s.count[l].cpu()
                    fired = cnt > 0
                    m = {k: v[fired].to(dev) for k, v in acc_s.means(l).items()}
                    w_mean = ksrc.means(l, site, cnt)[fired].to(dev)
                    f = kq_neurons.width(MODEL, site, l)
                    cols = neuron_keys(l, f, site=site)
                    cols["n_firings"] = pa.array(cnt.to(torch.int16).numpy())
                    read_means(cols, "before", m["before"], fired, J_in[l] if l > 0 else None,
                               K_out[l - 1] if l > 0 else None, rd)
                    read_means(cols, "write", w_mean, fired, J_w[l], K_w[l], rd)
                    read_means(cols, "pred", m["pred"], fired, None, None, rd)
                    doc_t, pos_t, _ = kq_tops[site, l]
                    scols, sgtab = ksrc.table(l, site)
                    cols |= scols | matcher.columns(site, l, doc_t, pos_t)
                    write(cols, neuron_table("firings", l, site=site))
                    g_parts.append(sgtab)
                    g_parts.append(matcher.graph(site, l))
                nonempty = [x for x in g_parts if x.num_rows > 0]
                graph.write_graph(pa.concat_tables(nonempty) if nonempty else graph.empty_table(),
                                  graph.graph_path("context_kq", l))
            p = SUMMARY / f"kq_sources_{STEM}.json"
            prev = json.loads(p.read_text()) if p.exists() else {}
            prev |= {str(k): v for k, v in summary.items()}
            p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))
        else:
            for l in kq_layers:
                for site in "kq":
                    ksrc.table(l, site)
                    matcher.graph(site, l)
                    matcher.columns(site, l, kq_tops[site, l][0], kq_tops[site, l][1])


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
    ap.add_argument("--parts", default="mlp,heads", help="mlp (MLP neurons' firings and sources), heads (heads/firings and heads/sources), head_firings (heads/firings alone), ov (OV neurons' firings and sources), ov_through (their sources' read-through columns alone, into the tables here), qk (QK neurons' firings and sources), kq (K and Q neurons' firings, matches, sources and feeds), experts (a sparse model's experts' firings and sources)")
    ap.add_argument("--offload", type=int, default=None,
                    help="keep the first N decoder layers on the GPU (in half dtype) and stream the rest from pinned host memory")
    ap.add_argument("--cast", action="store_true",
                    help="keep decoder layers in checkpoint half dtype and upcast one layer at a time to fp32 (auto on CUDA when fp32 weights exceed 55%% of VRAM)")
    args = ap.parse_args()
    parts = args.parts.split(",")
    if args.detach:
        detach(__file__, f"firings_{STEM}.log")
        return
    n = arch.text_config(MODEL).num_hidden_layers
    lo, hi = (0, n - 1) if args.layers is None else map(int, args.layers.split("-"))
    layers = list(range(lo, hi + 1))
    docs = documents()
    if args.docs is not None:
        docs = docs[:args.docs]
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
        _PK_CACHE.clear()
    fused_parts = set(parts) & {"heads", "ov", "qk", "kq"}
    if len(fused_parts) >= 2:
        fused_firings(args, lo, hi, docs, fused_parts)
        _PK_CACHE.clear()
    else:
        if "heads" in parts:
            head_sources(args, docs)
            _PK_CACHE.clear()
        if "ov" in parts:
            ov_firings(args, [l for l in ov_neurons.layers(MODEL) if lo <= l <= hi], docs)
            _PK_CACHE.clear()
        if "qk" in parts:
            qk_firings(args, [l for l in qk_neurons.layers(MODEL) if lo <= l <= hi], docs)
            _PK_CACHE.clear()
        if "kq" in parts:
            kq_firings(args, [l for l in kq_neurons.layers(MODEL) if lo <= l <= hi], docs)
            _PK_CACHE.clear()
    if "head_firings" in parts and "heads" not in parts:
        acc = head_firings_collect(args, docs)
        if args.docs is None:
            head_firings_table(acc, args.device)
        else:
            print(f"head_firings smoke: {sum(int(c.sum()) for c in acc.count.values())} firings across {len(acc.layers)} layers", flush=True)
        _PK_CACHE.clear()
    if "experts" in parts:
        expert_firings(args, docs)
        _PK_CACHE.clear()
    if "ov_through" in parts:
        ov_through(args, [l for l in ov_neurons.layers(MODEL) if lo <= l <= hi], docs)
        _PK_CACHE.clear()
    if args.docs is not None:
        print("smoke test done: no table written", flush=True)
    else:
        metadata.write_layers_table(MODEL)
        metadata.write_manifest(MODEL)


if __name__ == "__main__":
    main()
