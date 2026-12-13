"""What each neuron pole's top firings hold, and what drives them (pipeline stage 17; findings §12, §6).

One forward pass over the activation documents (fp32, with TF32 matrix products on CUDA: 3.6 times the speed of
fp32 products, and top-64 lists 99.9% the same), after ``06_activations.py`` has found the firings, fills two
tables, a row per pole.

``neurons/firings/L<layer>.parquet``. Each read in ``reads`` comes from weights alone. These come from
activations: per pole, the mean over its top firings (``acts``' ``top_doc``, ``top_pos``, where ``top_val > 0``) of
the residual at those positions, read through the lenses:

- ``before_R``, ``before_S``: the residual entering the layer's MLP, through ``mid``: what the pole's
  input holds where it fires;
- ``mlp_R``, ``mlp_S``: the layer's whole MLP output there, through ``out``: what the layer writes when the
  pole fires, the pole and the neurons that fire with it;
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

``neurons/sources/L<layer>.parquet``, from L1, at each pole's first ``N_CONTEXTS`` top firings (the firings the
cards show, so these can sit on them):

- **driven by** (``driven_*``): the exact split of each firing's activation over the embedding, the heads
  and earlier neurons (``neuron_lens.sources``), each upstream neuron in the pole its activation's sign gives.
  ``driven_layer``, ``driven_neuron``, ``driven_pole``, ``driven_share``: the ``TOP`` largest |mean share over
  the firings|; ``driven_head_layer``, ``driven_head``, ``driven_head_share``: the same of the heads;
  ``emb_share``, ``heads_share``, ``neurons_share``: each kind of source's mean share (they sum to 1);
- **fires with** (``with_*``): the earlier poles active at ``act_top / 4`` or more at the pole's firings,
  by ``with_lift``, the share of the firings where they are active over their overall ``rate``; ``with_co``, that share.

``n_contexts``: the firings used. Each list is built from ``RANK`` candidates a firing (``RANK_WITH`` for
fires-with), a source outside them counting 0 at that firing; ``with_*`` needs a source active at two of the pole's
firings (one, if the pole has only one), and its ``rate`` is at least one position in the corpus. Per layer in
``data/summary/sources_<model>.json``: each kind's share and the decomposition's largest error.
``checks/relations.py`` compares the three relations (driven by, wired to, fires with).

``heads/sources.parquet``, a row per head, at each head's first ``N_CONTEXTS`` top firings (``--parts heads``, the documents
holding one, each alone): what drives it through each input (``neuron_lens.sources``), per channel ``c`` of ``v`` (value, what it
copies), ``q`` and ``k`` (query and key, why it looks there): ``<c>_emb_share``, ``<c>_heads_share``, ``<c>_neurons_share``,
which sum to 1; the lists ``<c>_driven_head_layer``, ``<c>_driven_head``, ``<c>_driven_head_share`` and ``<c>_driven_layer``,
``<c>_driven_neuron``, ``<c>_driven_pole``, ``<c>_driven_share``; ``with_*``, the poles firing at the query's position, as above.
Per layer in ``data/summary/head_sources_<model>.json``.

``attn_neurons/firings/L<layer>.parquet`` (``--parts attn``), a row per attention neuron pole
(``neuron_lens.attn_neurons``), from the same means at its top firings (``attn_neurons/acts``): ``before_*``, the residual
entering the layer's mixer at the firing (what its gate reads; through the previous layer's ``out``, from L1),
``attn_*``, the layer's whole attention output there (through the lens at the point the heads write, as ``heads/firings``'
``attn_*``), ``pred``; ``n_firings``. An attention neuron reads its value at every position its head attends to, so the
means read no source position (a head's ``src_*``); each firing's looked-at position is in the sources table.

``attn_neurons/sources/L<layer>.parquet`` (``--parts attn``), at each attention neuron pole's first ``N_CONTEXTS`` top
firings, what drives it through each input (``neuron_lens.sources.AttnSources``), per channel ``c`` of ``v`` (its value,
along its own channel of what the head mixes) and ``g`` (its gate's pre-activation at the firing): the shares and lists
the heads' table has, and ``with_*``, the poles firing at the firing's position. The gate's shares weigh each firing by its
pre-activation's size (its parts summed over the firings, over the sizes summed): a gated attention fires with its gate
near ``σ(0)`` at some percent of its top firings, where shares of the gate itself are ratios of near-zero numbers. And at
every top firing, what it looked at: the position whose residual gives the largest share of the channel's mixed value,
past the first (``src_pos``, ``[TOP]`` as the acts table's ``top_doc``, −1 where none), that share (``src_share``), the
most common tokens there (``src_tokens``) and the first ``N_CONTEXTS`` contexts with the looked-at token in ``⟪ ⟫``
(``src_contexts``, the acts table's ``contexts`` marked as a head's are). Per layer in
``data/summary/attn_sources_<model>.json``, the gate's error in its pre-activation's units, and ``looked``: the share of
top firings looking at their own position (``own``) or 1-3 back (``near``), and the looked-at share's mean.

``experts/firings.parquet`` and ``experts/sources.parquet`` (``--parts experts``, a sparse model's), a row per expert,
as the heads' are, in one pass over the documents holding an expert's top firing (``06_activations.py``'s, by the norm of
its output). The firings' means over its top firings (``neuron_lens.firings.ExpertAccumulator``): ``before_*``, the
residual entering the MLP (what its router and its neurons read; through ``mid``), ``mlp_*``, the layer's whole MLP output
there, and ``out_*``, the expert's own output (what it writes when it fires; both through ``out``), ``pred``;
``n_firings``. The sources at its first ``N_CONTEXTS`` firings (``neuron_lens.sources.ExpertSources``), per channel ``c``
of ``o`` (its output, along itself) and ``r`` (its router logit's margin over the layer's experts' mean): the shares and
lists the heads' table has, and ``with_*``, the poles firing at the firing's position. Per layer in
``data/summary/expert_sources_<model>.json``.

``query_neurons/sources/L<layer>.parquet`` (``--parts query``), a row per query neuron pole (``neuron_lens.query_neurons``),
each column twice, ``k_*`` and ``q_*``, at each side's first ``N_CONTEXTS`` top firings (``query_neurons/acts``): what drives
it through its own input (``neuron_lens.sources.QuerySources``: its channel of the convolution, through the window's
positions), the shares and lists an attention neuron's channels have, and ``with_*``. At every top firing of the query
side, what it read: the writer with the largest exact share (``q_src_pos``, ``q_src_share``, ``q_src_tokens``,
``q_src_contexts``, as an attention neuron's looked-at position), and over its first ``N_CONTEXTS`` the attention neurons
the read goes to (``q_feeds_layer``, ``q_feeds_neuron``, ``q_feeds_pole``, ``q_feeds_share``: each one's share of the
part's squared norm, in the pole the part pushes it toward). Each side's write over those firings (``k_write_*``,
``q_write_*``, as the firings table's ``write_*``), which a card may show. Per layer in ``data/summary/query_sources_<model>.json``,
with ``looked``: the share of reads whose top writer is the read's own position or 1-3 back, and the top writer's mean
share.

``query_neurons/firings/L<layer>.parquet`` (``--parts query``), per side, the means at its top firings: ``before_*``,
``attn_*`` and ``pred`` as an attention neuron's, and ``write_*``, what the side writes through the output projection,
exactly (a read's part; a key's term in every later read of its slot in the document), through the lens at the point the
heads write;
``q_src_*``, the residual entering the layer at each read's top writer (through the previous layer's ``out``), what
the slot was written from. ``k_n_firings``, ``q_n_firings``.

In a model with attention neurons, every ``driven`` list of heads (the neurons', heads' and attention neurons' sources)
has an attention neuron twin, ``driven_attn_layer``, ``driven_attn_neuron``, ``driven_attn_pole``, ``driven_attn_share``
(per channel in the head tables): the same parts kept by attention neuron, each in the pole its activation's sign gives.
A DeltaNet layer's attention neurons' sources add ``driven_query_layer``, ``driven_query_neuron``, ``driven_query_pole``,
``driven_query_share``: each firing split exactly over the query neurons it read through (``AttnSources``). ``--parts
attn_query`` computes those columns alone into the sources tables already here, the rest of each table as it is (a
released catalog gaining query neurons, ``catalog_queue.sh``'s ``APPEND=query``).

The neurons' pass saves every ``--save-minutes`` and resumes there; the checkpoints go with the tables.

A sparse MLP's neurons (``neuron_lens.experts``): their activations are gathered at the positions some firing sits at,
their writes read a layer at a time from the experts' own weights (``sources.Stream``), and a firing's map carries its
routing weight (``firings``); a routed pole's shares don't (it multiplies the activation and each source's part alike).
The state grows with the neurons: per layer, ``P·f · d · 4`` bytes a site for the firings' sums (2.2 GB for each of
Qwen3.5-35B-A3B's three sites a layer, 260 GB for its 40 layers) and about ``P·f · N_CONTEXTS · RANK · 8`` for the sources'
candidates (2.7 GB a layer), on the CPU: run such a model a few layers at a time (``--layers``). On CUDA, when the fp32
weights exceed 55% of VRAM (or with ``--cast`` / ``--offload N``), decoder layers stay in their checkpoint half dtype
(or pinned host memory) and upcast one layer at a time to fp32 (``sources.load_fp32_stack``), fitting 27B–35B models on
an 80 GB GPU with bit-identical weights.

    python scripts/17_firings.py [--detach] [--layers a-b] [--docs N] [--batch-docs 32] [--parts neurons,heads,attn,query,experts]

``--docs N`` is a smoke test: only the first N documents, printing what it collected, writing no table.
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neuron_lens import arch, attn_neurons, experts, metric, query_neurons
from neuron_lens.catalog import (
    MODEL,
    N_CONTEXTS,
    TOP,
    column,
    documents,
    expert_keys,
    expert_table,
    head_keys,
    head_table,
    kept,
    neuron_keys,
    neuron_table,
    put,
    site_signs,
    write,
    write_heads,
)
from neuron_lens.firings import (
    Accumulator,
    ExpertAccumulator,
    HeadAccumulator,
    firing_plan,
    head_firing_plan,
)
from neuron_lens.neurons import softcap
from neuron_lens.paths import DATA, LOGS, ROOT, SUMMARY
from neuron_lens.readout import layer_reads, s_tops
from neuron_lens.sources import (
    AttnSources,
    ExpertSources,
    HeadSources,
    QuerySources,
    Sources,
    load_fp32_stack,
    remove_fp32,
    restore_fp32,
)
from neuron_lens.weights import tensors

R_FIT, S_FIT = arch.fits(MODEL)
STEM = arch.stem(MODEL)
STATES = {name: DATA / "acts" / f"{STEM}-{name}.pt" for name in ("firings", "sources")}
CAP = softcap(MODEL)


def layer_plan(layer: int) -> tuple:
    t = pq.read_table(neuron_table("acts", layer), columns=["top_doc", "top_pos", "top_val"])
    return firing_plan(column(t, "top_doc").long(), column(t, "top_pos").long(), column(t, "top_val"))


def save(name: str, meta: dict, state: dict, next_doc: int) -> None:
    STATES[name].parent.mkdir(parents=True, exist_ok=True)
    tmp = STATES[name].with_suffix(".tmp")
    torch.save({"meta": meta, "state": state, "next_doc": next_doc}, tmp)
    os.replace(tmp, STATES[name])


def collect(args, layers: list[int], docs: list[torch.Tensor]) -> tuple[Accumulator, Sources]:
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    stack = load_fp32_stack(MODEL, args.device, offload=args.offload, cast=True if args.cast else None)
    cfg = stack.config
    acc = Accumulator({l: layer_plan(l) for l in layers}, arch.n_poles(MODEL) * experts.stack_width(stack), cfg.hidden_size,
                      args.device)
    src = Sources(stack, [l for l in layers if l > 0], args.device, sum(len(d) for d in docs))
    meta = {"model": MODEL, "layers": layers, "top": TOP, "docs": len(docs)}
    next_doc = 0
    if args.docs is None and all(p.exists() for p in STATES.values()):  # saved one after the other: a save cut short between them can't resume
        saved = {name: torch.load(p, weights_only=False, map_location="cpu") for name, p in STATES.items()}
        if any(s["meta"] != meta for s in saved.values()) or saved["firings"]["next_doc"] != saved["sources"]["next_doc"]:
            raise SystemExit(f"{[str(p) for p in STATES.values()]} don't resume this pass: move them to start afresh")
        acc.load(saved["firings"]["state"])
        src.load(saved["sources"]["state"])
        next_doc = saved["firings"]["next_doc"]
        del saved
    hooks = acc.hooks(stack) + src.hooks()
    batches = list(range(next_doc, len(docs), args.batch_docs))
    saved_at, t0, tokens = time.monotonic(), time.perf_counter(), 0
    for i, a in enumerate(batches):
        b = min(a + args.batch_docs, len(docs))
        T = max(len(d) for d in docs[a:b])
        ids, mask = torch.zeros(b - a, T, dtype=torch.long), torch.zeros(b - a, T, dtype=torch.long)
        for j, d in enumerate(docs[a:b]):
            ids[j, :len(d)], mask[j, :len(d)] = d.long(), 1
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
        if args.docs is None and args.save_minutes > 0 and (last or time.monotonic() - saved_at > 60 * args.save_minutes):
            save("firings", meta, acc.state(), b)
            save("sources", meta, src.state(), b)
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
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return acc, src


def widen(x: torch.Tensor, fired: torch.Tensor, pad) -> torch.Tensor:
    """``[n, k]`` rows of the poles that fired as ``[P·f, k]``, the others padded."""
    out = torch.full((len(fired), x.shape[1]), pad, dtype=x.dtype)
    out[fired] = x.cpu()
    return out


def readout(dev) -> tuple:
    """``(keep, unembed, gamma, emb)``: the kept tokens, their unembedding rows, the final norm's scale and their
    centred embeddings, as the reads take them."""
    keep = kept()
    nm = arch.names(MODEL)
    head = tensors(MODEL, sorted(set(nm.values())))
    unembed = head[nm["unembed"]][keep].to(dev, torch.float16)
    emb = arch.embed_rows(MODEL, head[nm["embed"]][keep])
    return keep, unembed, arch.final_scale(MODEL, dev), (emb - emb.mean(0)).to(dev, torch.float16)


def tables(acc: Accumulator, layers: list[int], dev) -> None:
    keep, unembed, gamma, emb = readout(dev)
    J_out, J_mid = arch.lens(MODEL, "R_out", R_FIT), arch.lens(MODEL, "R_mid", R_FIT)
    K_mid, K_out = arch.lens(MODEL, "S_mid", S_FIT), arch.lens(MODEL, "S_out", S_FIT)
    for l in layers:
        t0 = time.perf_counter()
        cnt = acc.count[l].cpu()
        fired = cnt > 0
        m = {k: v[fired].to(dev) for k, v in acc.means(l).items()}
        cols = neuron_keys(l, len(fired) // arch.n_poles(MODEL))
        cols["n_firings"] = pa.array(cnt.to(torch.int16).numpy())
        gains = acc.gains(l)
        cols["parallel"], cols["orthogonal"] = pa.array(gains[:, 0].numpy()), pa.array(gains[:, 1].numpy())
        add = lambda name, ids, val: put(cols, name, widen(keep[ids], fired, -1), widen(val, fired, float("nan")))
        for site, J, K in (("before", J_mid[l], K_mid[l]), ("mlp", J_out[l] if l < len(J_out) else None, K_out[l])):
            r = layer_reads(m[site].T, unembed, gamma, J, signs=(1,), k=TOP, kz=TOP, softcap=CAP, centre=arch.centred(MODEL))
            add(f"{site}_R", r["ids"][1], r["probs"][1])
            add(f"{site}_R_z", r["zids"][1], r["z"][1])
            K = K.to(dev)
            cov = m[site] @ (metric.polar(K) @ K)  # a vector against the footprints' rotation (§29)
            s = s_tops(cov / cov.norm(dim=1, keepdim=True).clamp_min(1e-9), emb, (1,), TOP)
            for kind, name in (("raw", f"{site}_S"), ("z", f"{site}_S_z")):
                add(name, s[kind, 1][0], s[kind, 1][1])
        r = layer_reads(m["pred"].T, unembed, gamma, None, signs=(1,), k=TOP, kz=TOP, softcap=CAP, renorm=False)
        add("pred", r["ids"][1], r["probs"][1])
        add("pred_z", r["zids"][1], r["z"][1])
        write(cols, neuron_table("firings", l))
        for site in acc.sum:
            acc.sum[site].pop(l, None)
        print(f"{time.strftime('%H:%M:%S')} firings L{l} in {time.perf_counter() - t0:.0f}s", flush=True)


def source_tables(src: Sources, smoke: bool) -> None:
    summary = {}
    for M in src.layers:
        d = src.dense[M]
        n = d["n"].sum().clamp_min(1)
        err = d["err"].item() if d["n"].sum() > 0 else float("nan")
        summary[M] = {"firings": int(d["n"].sum()), "err": err, "emb": float(d["emb"].sum() / n),
                      "neurons": float(d["neurons"].sum() / n), "heads": float(d["heads"].sum() / n), "const": float(d["const"].sum() / n)}
        print(f"L{M}: {summary[M]}", flush=True)
        if not smoke:
            write(src.table(M), neuron_table("sources", M))
            src.held.pop(M, None)
            src.dense.pop(M, None)
            gc.collect()
    if smoke:
        src.table(src.layers[-1])  # the merge, on the partial data
    else:
        p = SUMMARY / f"sources_{STEM}.json"
        prev = json.loads(p.read_text()) if p.exists() else {}
        prev |= {str(k): v for k, v in summary.items()}
        p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))


def over_docs(stack, acc: HeadAccumulator, docs: list[torch.Tensor], args, what: str) -> None:
    """One forward pass over ``docs``, ``acc`` hooked in, its rows' documents numbered from 0 in ``docs``."""
    hooks = acc.hooks(stack)
    batches = list(range(0, len(docs), args.batch_docs))
    t0, tokens = time.perf_counter(), 0
    for i, a in enumerate(batches):
        b = min(a + args.batch_docs, len(docs))
        T = max(len(d) for d in docs[a:b])
        ids, mask = torch.zeros(b - a, T, dtype=torch.long), torch.zeros(b - a, T, dtype=torch.long)
        for j, d in enumerate(docs[a:b]):
            ids[j, :len(d)], mask[j, :len(d)] = d.long(), 1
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


def attn_query(args, layers: list[int], docs: list[torch.Tensor]) -> None:
    """``attn_neurons/sources``' ``driven_query_*`` alone, into the tables here: each DeltaNet layer's attention neuron
    firings that ``--parts attn`` splits into sources, split exactly over the query neurons they read through
    (``AttnSources.read_through``), without the sources or the firings; every other column as it is. A full attention's
    layers get the columns empty, as ``--parts attn`` leaves them."""
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    stack = load_fp32_stack(MODEL, args.device, offload=args.offload, cast=True if args.cast else None)
    src = AttnSources(stack, args.device, sum(len(d) for d in docs), layers)
    t0 = time.perf_counter()
    src.read_through(docs, args.source_batch)
    print(f"{time.strftime('%H:%M:%S')} attention neurons: {int(src.count.sum())} firings read through in "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
    remove_fp32(stack)
    del stack
    src.stack = src.flow = None
    for l in layers:
        here = pa.array(attn_neurons.grid_rows(MODEL, l).numpy())
        new = {k: v.take(here) for k, v in src.read_through_columns(l).items()}
        if args.docs is not None:
            print(f"L{l}: {int((src.count[l * src.per_layer:(l + 1) * src.per_layer] > 0).sum())} attention neuron poles read "
                  f"through in {args.docs} documents")
            continue
        path = neuron_table("sources", l, site="attn")
        old = pq.read_table(path)
        cols = {k: old.column(k) for k in old.column_names if not k.startswith("driven_query_")}
        at = next((i for i, k in enumerate(cols) if k.startswith("src_")), len(cols))  # where --parts attn puts them
        items = list(cols.items())
        write(dict(items[:at] + list(new.items()) + items[at:]), path)
        print(f"{time.strftime('%H:%M:%S')} attn_neurons/sources L{l}: driven_query", flush=True)


def attn_firings(args, layers: list[int], docs: list[torch.Tensor]) -> None:
    """``attn_neurons/firings/L<layer>.parquet``, the residual at each attention neuron pole's top firings, read, and
    ``attn_neurons/sources/L<layer>.parquet``, what drives them: one stack for both."""
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    rows = {l: len(site_signs(MODEL, "attn")) * attn_neurons.width(MODEL, l) for l in layers}  # each layer's own poles
    plan = {}
    for l in layers:
        t = pq.read_table(neuron_table("acts", l, site="attn"), columns=["top_doc", "top_pos", "top_val"])
        d, p, r = firing_plan(column(t, "top_doc").long(), column(t, "top_pos").long(), column(t, "top_val"))
        plan[l] = (d, p, torch.full_like(p, -1), r)
    stack = load_fp32_stack(MODEL, args.device, offload=args.offload, cast=True if args.cast else None)
    acc = HeadAccumulator(plan, rows, stack.config.hidden_size, args.device,
                          centred=arch.centred(MODEL), sites=("before", "attn", "pred"))
    over_docs(stack, acc, docs, args, "attention neuron firings")
    src = AttnSources(stack, args.device, sum(len(d) for d in docs), layers)
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        print(f"attention neuron firings: peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        torch.cuda.reset_peak_memory_stats()
    src.run(docs, args.source_batch)
    peak = f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if torch.cuda.is_available() else ""
    remove_fp32(stack)
    del stack
    src.stack = src.flow = None
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print(f"{time.strftime('%H:%M:%S')} attention neurons: {int(src.count.sum())} firings' sources in {time.perf_counter() - t0:.0f}s{peak}", flush=True)
    summary = {M: v for M, v in src.summary().items() if M in layers}
    for M in sorted(summary)[::max(1, len(summary) // 8)]:
        print(f"L{M}: {summary[M]}", flush=True)
    print("largest error per channel:", {c: max(v[c]["err"] for v in summary.values()) for c in src.channels}, flush=True)
    if args.docs is not None:
        for l in layers:
            print(f"L{l}: {int((acc.count[l] > 0).sum())} attention neuron poles with a firing in {args.docs} documents")
            src.table(l)
        return
    for l in layers:
        write(src.table(l), neuron_table("sources", l, site="attn"))
    p = SUMMARY / f"attn_sources_{STEM}.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev |= {str(k): v for k, v in summary.items()}
    p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))
    del src
    rd = readout(args.device)
    J_out, K_out = arch.lens(MODEL, "R_out", R_FIT), arch.lens(MODEL, "S_out", S_FIT)
    J_w, K_w = arch.head_write_lens(MODEL, "R", R_FIT), arch.head_write_lens(MODEL, "S", S_FIT)
    for l in layers:
        t0 = time.perf_counter()
        cnt = acc.count[l].cpu()
        fired = cnt > 0
        m = {k: v[fired].to(args.device) for k, v in acc.means(l).items()}
        cols = neuron_keys(l, attn_neurons.width(MODEL, l), site="attn")
        cols["n_firings"] = pa.array(cnt.to(torch.int16).numpy())
        read_means(cols, "before", m["before"], fired, J_out[l - 1] if l > 0 else None, K_out[l - 1] if l > 0 else None, rd)
        read_means(cols, "attn", m["attn"], fired, J_w[l], K_w[l], rd)
        read_means(cols, "pred", m["pred"], fired, None, None, rd)
        write(cols, neuron_table("firings", l, site="attn"))
        for site in acc.sum:
            acc.sum[site].pop(l, None)
        print(f"{time.strftime('%H:%M:%S')} attn_neurons/firings L{l} in {time.perf_counter() - t0:.0f}s", flush=True)


def read_means(cols: dict, site: str, vec: torch.Tensor, fired: torch.Tensor, J, K, rd: tuple) -> None:
    """``<site>_R``, ``_R_z``, ``_S``, ``_S_z`` of mean vectors ``vec`` ``[rows that fired, d]`` (``fired`` ``[rows]``)
    through lenses ``J`` and ``K``: with no lens, the S side alone, of the embedding (the residual entering L0); for
    ``site`` ``pred``, the mean logit (``pred``, ``pred_z``). ``rd``: ``readout``'s."""
    keep, unembed, gamma, emb = rd
    add = lambda name, ids, val: put(cols, name, widen(keep[ids], fired, -1), widen(val, fired, float("nan")))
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
        K = K.to(vec.device)
        cov = vec @ (metric.polar(K) @ K)  # a vector against the footprints' rotation (§29)
    s = s_tops(cov / cov.norm(dim=1, keepdim=True).clamp_min(1e-9), emb, (1,), TOP)
    for kind, name in (("raw", f"{site}_S"), ("z", f"{site}_S_z")):
        add(name, s[kind, 1][0], s[kind, 1][1])


def query_firings(args, layers: list[int], docs: list[torch.Tensor]) -> None:
    """``query_neurons/sources/L<layer>.parquet``, what drives each query neuron pole's two sides and what its reads
    retrieve, and ``query_neurons/firings/L<layer>.parquet``, the residual at each side's top firings, read: one stack for
    both, the sources first (a read's top writer is where the firings' ``src`` is read)."""
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    QW, dev = query_neurons.width(MODEL), args.device
    stack = load_fp32_stack(MODEL, dev, offload=args.offload, cast=True if args.cast else None)
    src = QuerySources(stack, dev, sum(len(d) for d in docs), layers)
    t0 = time.perf_counter()
    src.run(docs, args.source_batch)
    print(f"{time.strftime('%H:%M:%S')} query neurons: {int(src.count.sum())} firings' sources in {time.perf_counter() - t0:.0f}s", flush=True)
    keep = src.doc < len(docs)
    doc, pos, row, rank = src.doc[keep], src.pos[keep], src.row[keep].long(), src.rank[keep].long()
    sp = src.src_pos[row, rank]  # a read's top writer, −1 for a key
    plan = {l: (doc[row // (4 * QW) == l].int(), pos[row // (4 * QW) == l].int(), sp[row // (4 * QW) == l].int(),
                (row[row // (4 * QW) == l] - l * 4 * QW).int()) for l in layers}
    acc = HeadAccumulator(plan, {l: 4 * QW for l in layers}, stack.config.hidden_size, dev, centred=arch.centred(MODEL))
    over_docs(stack, acc, docs, args, "query neuron firings")
    remove_fp32(stack)
    del stack
    src.stack = src.flow = None
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    summary = {M: v for M, v in src.summary().items() if M in layers}
    for M in sorted(summary):
        print(f"L{M}: {summary[M]}", flush=True)
    rd = readout(dev)
    J_out, K_out = arch.lens(MODEL, "R_out", R_FIT), arch.lens(MODEL, "S_out", S_FIT)
    J_w, K_w = arch.head_write_lens(MODEL, "R", R_FIT), arch.head_write_lens(MODEL, "S", S_FIT)
    for l in layers:  # the sources, with each side's write over the firings the cards show
        n = src.count[l * 4 * QW:(l + 1) * 4 * QW]
        extra = {}
        read_means(extra, "write", src.means(l, n, card=True)[n > 0].to(dev), n > 0, J_w[l], K_w[l], rd)
        if args.docs is None:
            write(src.table(l, extra), neuron_table("sources", l, site="query"))
        else:
            print(f"L{l}: {int((acc.count[l] > 0).sum())} query neuron sides with a firing in {args.docs} documents")
            src.table(l, extra)
    if args.docs is not None:
        return
    p = SUMMARY / f"query_sources_{STEM}.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev |= {str(k): v for k, v in summary.items()}
    p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))
    for l in layers:
        t0 = time.perf_counter()
        cnt, scnt = acc.count[l].cpu(), acc.src_count[l].cpu()
        means = acc.means(l) | {"write": src.means(l, cnt)}
        fired, sfired = cnt > 0, scnt > 0
        m = {k: v[sfired if k == "src" else fired].to(dev) for k, v in means.items()}
        rows = {"n_firings": pa.array(cnt.to(torch.int16).numpy())}
        before = (J_out[l - 1], K_out[l - 1]) if l > 0 else (None, None)
        read_means(rows, "before", m["before"], fired, *before, rd)
        read_means(rows, "src", m["src"], sfired, *before, rd)
        read_means(rows, "attn", m["attn"], fired, J_w[l], K_w[l], rd)
        read_means(rows, "write", m["write"], fired, J_w[l], K_w[l], rd)
        read_means(rows, "pred", m["pred"], fired, None, None, rd)
        R = query_neurons.rows(MODEL, l) - l * 4 * QW  # [2, 2, n]: the layer's rows, a pole's sides
        cols = neuron_keys(l, query_neurons.width(MODEL, l), site="query")
        for s, side in enumerate("kq"):
            take = pa.array(R[:, s].flatten().numpy())
            cols |= {f"{side}_{k}": v.take(take) for k, v in rows.items() if side == "q" or not k.startswith("src_")}
        write(cols, neuron_table("firings", l, site="query"))
        for site in acc.sum:
            acc.sum[site].pop(l, None)
        print(f"{time.strftime('%H:%M:%S')} query_neurons/firings L{l} in {time.perf_counter() - t0:.0f}s", flush=True)


def head_firings_collect(args, docs: list[torch.Tensor], stack=None) -> HeadAccumulator:
    """Collect ``before``, ``src``, ``attn`` and ``pred`` at every head's top firings over the unique documents that hold one."""
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    geo = arch.layout(MODEL)
    L = len(geo)
    t = pq.read_table(head_table("acts"), columns=["layer", "head", "top_doc", "top_pos", "src_pos", "top_val"])
    lay_col = t.column("layer").to_numpy()
    hd_col = t.column("head").to_numpy()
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
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return acc


def head_firings_table(acc: HeadAccumulator, dev) -> None:
    """Write ``heads/firings.parquet`` from ``HeadAccumulator``'s means through the lenses."""
    geo = arch.layout(MODEL)
    L, H = len(geo), arch.max_heads(MODEL)
    keep, unembed, gamma, emb = readout(dev)
    J_out, K_out = arch.lens(MODEL, "R_out", R_FIT), arch.lens(MODEL, "S_out", S_FIT)
    J_w, K_w = arch.head_write_lens(MODEL, "R", R_FIT), arch.head_write_lens(MODEL, "S", S_FIT)
    NAMES = ("before_R", "before_R_z", "before_S", "before_S_z",
             "src_R", "src_R_z", "src_S", "src_S_z",
             "attn_R", "attn_R_z", "attn_S", "attn_S_z", "pred", "pred_z")
    ids_out = {k: torch.full((L, H, TOP), -1, dtype=torch.int32) for k in NAMES}
    val_out = {k: torch.full((L, H, TOP), float("nan"), dtype=torch.float32) for k in NAMES}
    n_firings = torch.zeros((L, H), dtype=torch.int16)
    t0 = time.perf_counter()
    for l, g in enumerate(geo):
        Hl = g.q_heads
        cnt, scnt = acc.count[l].cpu(), acc.src_count[l].cpu()
        n_firings[l, :Hl] = cnt.to(torch.int16)
        means = acc.means(l)
        fired, sfired = cnt > 0, scnt > 0

        def store(name: str, mask: torch.Tensor, tok_ids: torch.Tensor, vals: torch.Tensor):
            idx = mask.nonzero().squeeze(1)
            ids_out[name][l, idx] = keep[tok_ids].to(torch.int32)
            val_out[name][l, idx] = vals.float()

        for site, mask in (("before", fired), ("src", sfired)):
            if not mask.any():
                continue
            vec = means[site][mask].to(dev)
            if l > 0:
                r = layer_reads(vec.T, unembed, gamma, J_out[l - 1], signs=(1,), k=TOP, kz=TOP,
                                softcap=CAP, centre=arch.centred(MODEL))
                store(f"{site}_R", mask, r["ids"][1], r["probs"][1])
                store(f"{site}_R_z", mask, r["zids"][1], r["z"][1])
                K = K_out[l - 1].to(dev)
                cov = vec @ (metric.polar(K) @ K)
            else:
                cov = vec
            s = s_tops(cov / cov.norm(dim=1, keepdim=True).clamp_min(1e-9), emb, (1,), TOP)
            store(f"{site}_S", mask, s["raw", 1][0], s["raw", 1][1])
            store(f"{site}_S_z", mask, s["z", 1][0], s["z", 1][1])
        if fired.any():
            vec = means["attn"][fired].to(dev)
            r = layer_reads(vec.T, unembed, gamma, J_w[l], signs=(1,), k=TOP, kz=TOP,
                            softcap=CAP, centre=arch.centred(MODEL))
            store("attn_R", fired, r["ids"][1], r["probs"][1])
            store("attn_R_z", fired, r["zids"][1], r["z"][1])
            K = K_w[l].to(dev)
            cov = vec @ (metric.polar(K) @ K)
            s = s_tops(cov / cov.norm(dim=1, keepdim=True).clamp_min(1e-9), emb, (1,), TOP)
            store("attn_S", fired, s["raw", 1][0], s["raw", 1][1])
            store("attn_S_z", fired, s["z", 1][0], s["z", 1][1])
            r = layer_reads(means["pred"][fired].to(dev).T, unembed, gamma, None, signs=(1,), k=TOP, kz=TOP,
                            softcap=CAP, renorm=False)
            store("pred", fired, r["ids"][1], r["probs"][1])
            store("pred_z", fired, r["zids"][1], r["z"][1])
    cols = head_keys()
    cols["n_firings"] = pa.array(n_firings.flatten().numpy())
    for k in NAMES:
        put(cols, k, ids_out[k].flatten(0, 1), val_out[k].flatten(0, 1))
    write_heads(cols, head_table("firings"))
    print(f"{time.strftime('%H:%M:%S')} heads/firings written in {time.perf_counter() - t0:.0f}s", flush=True)


def head_sources(args, docs: list[torch.Tensor]) -> None:
    """``heads/sources.parquet`` and ``heads/firings.parquet``: what drives each head, and what the stream holds at its firings."""
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    stack = load_fp32_stack(MODEL, args.device, offload=args.offload, cast=True if args.cast else None)
    acc = head_firings_collect(args, docs, stack=stack)
    src = HeadSources(stack, args.device, sum(len(d) for d in docs))
    t0 = time.perf_counter()
    src.run(docs)
    remove_fp32(stack)
    del stack
    src.stack = src.flow = None
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print(f"{time.strftime('%H:%M:%S')} heads: {int(src.count.sum())} firings in {time.perf_counter() - t0:.0f}s", flush=True)
    summary = src.summary()
    for M in sorted(summary)[::max(1, len(summary) // 8)]:
        print(f"L{M}: {summary[M]}", flush=True)
    worst = {c: max(s[c]["err"] for s in summary.values()) for c in ("v", "q", "k")}
    print("largest error per channel:", worst, flush=True)
    if args.docs is None:
        head_firings_table(acc, args.device)
        write_heads(src.table(), head_table("sources"))
        (SUMMARY / f"head_sources_{STEM}.json").write_text(json.dumps(summary))
    else:
        src.table()


def expert_firings(args, docs: list[torch.Tensor]) -> None:
    """``experts/firings.parquet`` and ``experts/sources.parquet`` (module docstring), in one pass over the documents
    holding an expert's top firing; a smoke test (``--docs``) prints the sources' summary and writes nothing."""
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    t = pq.read_table(expert_table("acts"), columns=["layer", "expert", "top_doc", "top_pos", "top_val"])
    lay = t.column("layer").to_numpy()
    E = int(t.column("expert").to_numpy().max()) + 1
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
        T = max(len(d) for d in docs[a:b])
        ids, mask = torch.zeros(b - a, T, dtype=torch.long), torch.zeros(b - a, T, dtype=torch.long)
        for j, d in enumerate(docs[a:b]):
            ids[j, :len(d)], mask[j, :len(d)] = d.long(), 1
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
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    summary = {}
    for M in src.layers:
        d = src.dense[M]
        summary[M] = {"firings": int(d["n"][:E].sum())}
        for c, name in enumerate(src.channels):
            rows, n = slice(c * E, (c + 1) * E), d["n"][c * E:(c + 1) * E].sum().clamp_min(1)
            summary[M][name] = {k: float(d[k][rows].sum() / n) for k in ("emb", "neurons", "const")} | {
                "heads": float(d["heads"][rows].sum() / n.cpu())}
        summary[M]["err"] = d["err"].item()
    for M in list(summary)[::max(1, len(summary) // 8)]:
        print(f"L{M}: {summary[M]}", flush=True)
    print("largest error:", max(s["err"] for s in summary.values()), flush=True)
    table = pa.concat_tables([pa.table(src.table(M)) for M in src.layers])
    if args.docs is not None:
        return
    pq.write_table(table, expert_table("sources"))
    (SUMMARY / f"expert_sources_{STEM}.json").write_text(json.dumps(summary))
    expert_firings_table(acc, E, args.device)


def expert_firings_table(acc: ExpertAccumulator, E: int, dev) -> None:
    """``experts/firings.parquet`` from ``ExpertAccumulator``'s means through the lenses, as ``tables`` reads a pole's."""
    keep, unembed, gamma, emb = readout(dev)
    J_out, J_mid = arch.lens(MODEL, "R_out", R_FIT), arch.lens(MODEL, "R_mid", R_FIT)
    K_mid, K_out = arch.lens(MODEL, "S_mid", S_FIT), arch.lens(MODEL, "S_out", S_FIT)
    out = []
    for l in acc.layers:
        cnt = acc.count[l].cpu()
        fired = cnt > 0
        m = {k: v[fired].to(dev) for k, v in acc.means(l).items()}
        cols = expert_keys([l], E) | {"n_firings": pa.array(cnt.to(torch.int16).numpy())}
        add = lambda name, ids, val: put(cols, name, widen(keep[ids], fired, -1), widen(val, fired, float("nan")))
        J_o = J_out[l] if l < len(J_out) else None
        for site, J, K in (("before", J_mid[l], K_mid[l]), ("mlp", J_o, K_out[l]), ("out", J_o, K_out[l])):
            r = layer_reads(m[site].T, unembed, gamma, J, signs=(1,), k=TOP, kz=TOP, softcap=CAP, centre=arch.centred(MODEL))
            add(f"{site}_R", r["ids"][1], r["probs"][1])
            add(f"{site}_R_z", r["zids"][1], r["z"][1])
            K = K.to(dev)
            cov = m[site] @ (metric.polar(K) @ K)  # a vector against the footprints' rotation (§29)
            s = s_tops(cov / cov.norm(dim=1, keepdim=True).clamp_min(1e-9), emb, (1,), TOP)
            for kind, name in (("raw", f"{site}_S"), ("z", f"{site}_S_z")):
                add(name, s[kind, 1][0], s[kind, 1][1])
        r = layer_reads(m["pred"].T, unembed, gamma, None, signs=(1,), k=TOP, kz=TOP, softcap=CAP, renorm=False)
        add("pred", r["ids"][1], r["probs"][1])
        add("pred_z", r["zids"][1], r["z"][1])
        out.append(pa.table(cols))
    pq.write_table(pa.concat_tables(out), expert_table("firings"))
    print(f"{time.strftime('%H:%M:%S')} experts/firings written", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default=None, help="a-b (default all)")
    ap.add_argument("--docs", type=int, default=None, help="a smoke test over the first N documents, writing no table")
    ap.add_argument("--batch-docs", type=int, default=32)
    ap.add_argument("--source-batch", type=int, default=8, help="documents a batch in the attention neurons' sources pass")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    ap.add_argument("--save-minutes", type=float, default=30,
                    help="0: never, the state kept in memory only (a crash reruns the pass); a save holds the sources' lists in flight, tens of GB at a large model's size, twice that while it replaces the last")
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--parts", default="neurons,heads", help="neurons (firings and sources), heads (heads/firings and heads/sources), head_firings (heads/firings alone), attn (attention neurons' firings and sources), attn_query (their sources' driven_query alone, into the tables here), query (query neurons' firings and sources), experts (a sparse model's experts' firings and sources)")
    ap.add_argument("--offload", type=int, default=None,
                    help="keep the first N decoder layers on the GPU (in half dtype) and stream the rest from pinned host memory")
    ap.add_argument("--cast", action="store_true",
                    help="keep decoder layers in checkpoint half dtype and upcast one layer at a time to fp32 (auto on CUDA when fp32 weights exceed 55% of VRAM)")
    args = ap.parse_args()
    parts = args.parts.split(",")
    if args.detach:
        LOGS.mkdir(exist_ok=True)
        log = LOGS / f"firings_{STEM}.log"
        cmd = [sys.executable, __file__, *[a for a in sys.argv[1:] if a != "--detach"]]
        if sys.platform == "darwin":
            cmd = ["caffeinate", "-i", *cmd]
        with open(log, "a") as out:
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                 env={**os.environ, "PYTHONUNBUFFERED": "1"})
        print(f"detached: pid {p.pid}, log {log}")
        return
    n = arch.text_config(MODEL).num_hidden_layers
    lo, hi = (0, n - 1) if args.layers is None else map(int, args.layers.split("-"))
    layers = list(range(lo, hi + 1))
    docs = documents()
    if args.docs is not None:
        docs = docs[:args.docs]
    if "neurons" in parts:
        acc, src = collect(args, layers, docs)
        if args.docs is not None:
            for l in layers:
                print(f"L{l}: {int((acc.count[l] > 0).sum())} poles with a firing in {args.docs} documents, {int(acc.count[l].sum())} firings")
            source_tables(src, smoke=True)
        else:
            tables(acc, layers, args.device)
            del acc
            gc.collect()
            source_tables(src, smoke=False)
            for p in STATES.values():
                p.unlink(missing_ok=True)
    if "heads" in parts:
        head_sources(args, docs)
    elif "head_firings" in parts:
        acc = head_firings_collect(args, docs)
        if args.docs is None:
            head_firings_table(acc, args.device)
        else:
            print(f"head_firings smoke: {sum(int(c.sum()) for c in acc.count.values())} firings across {len(acc.layers)} layers", flush=True)
    if "experts" in parts:
        expert_firings(args, docs)
    if "attn" in parts:
        attn_firings(args, [l for l in attn_neurons.layers(MODEL) if lo <= l <= hi], docs)
    if "attn_query" in parts:
        attn_query(args, [l for l in attn_neurons.layers(MODEL) if lo <= l <= hi], docs)
    if "query" in parts:
        query_firings(args, [l for l in query_neurons.layers(MODEL) if lo <= l <= hi], docs)
    if args.docs is not None:
        print("smoke test done: no table written", flush=True)


if __name__ == "__main__":
    main()
