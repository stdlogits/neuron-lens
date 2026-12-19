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
  ``emb_share``, ``heads_share``, ``mlp_share``: each kind of source's mean share (they sum to 1);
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
copies), ``q`` and ``k`` (query and key, why it looks there): ``<c>_emb_share``, ``<c>_heads_share``, ``<c>_mlp_share``,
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

    python scripts/17_firings.py [--detach] [--layers a-b] [--docs N] [--batch-docs 32] [--parts mlp,heads,ov,qk,experts]

``--docs N`` is a smoke test: only the first N documents, printing what it collected, writing no table.
"""
import argparse
import functools
import gc
import json
import os
import subprocess
import sys
import time
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neuron_lens import arch, corpus, experts, kq_neurons, metric, ov_neurons, qk_neurons
from neuron_lens.catalog import (
    MODEL,
    N_CONTEXTS,
    TOP,
    column,
    context,
    fixed,
    tokenizer,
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
from neuron_lens.mlp_neurons import softcap
from neuron_lens.paths import DATA, LOGS, ROOT, SUMMARY
from neuron_lens.readout import layer_reads, s_tops
from neuron_lens.sources import (
    OVSources,
    ExpertSources,
    HeadSources,
    KQSources,
    QKSources,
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
                      "mlp": float(d["mlp"].sum() / n), "heads": float(d["heads"].sum() / n), "const": float(d["const"].sum() / n)}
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
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    stack = load_fp32_stack(MODEL, args.device, offload=args.offload, cast=True if args.cast else None)
    src = OVSources(stack, args.device, sum(len(d) for d in docs), layers)
    t0 = time.perf_counter()
    src.read_through(docs, args.source_batch)
    print(f"{time.strftime('%H:%M:%S')} OV neurons: {int(src.count.sum())} firings read through in "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
    remove_fp32(stack)
    del stack
    src.stack = src.flow = None
    for l in layers:
        here = pa.array(ov_neurons.grid_rows(MODEL, l).numpy())
        new = {k: v.take(here) for k, v in src.read_through_columns(l).items()}
        if args.docs is not None:
            cnt = src.count[l * src.per_layer:(l + 1) * src.per_layer][ov_neurons.grid_rows(MODEL, l)]
            r = int(cnt.argmax())
            lists = {k.removesuffix("_neuron"): list(zip(v[r].as_py()[:4], new[k.replace("_neuron", "_share")][r].as_py()[:4]))
                     for k, v in new.items() if k.endswith("_neuron")}
            print(f"L{l}: {int((cnt > 0).sum())} OV neuron poles read through in {args.docs} documents; row {r} "
                  f"({int(cnt[r])} firings): {lists}" + (f", mean query {new['driven_q_mean_share'][r].as_py():.3f}"
                                                        if "driven_q_mean_share" in new else ""))
            continue
        path = neuron_table("sources", l, site="ov")
        old = pq.read_table(path)
        cols = {k: old.column(k) for k in old.column_names if not k.startswith(("driven_qk_", "driven_k_", "driven_q_"))}
        at = next((i for i, k in enumerate(cols) if k.startswith("src_")), len(cols))  # where --parts ov puts them
        items = list(cols.items())
        write(dict(items[:at] + list(new.items()) + items[at:]), path)
        print(f"{time.strftime('%H:%M:%S')} ov_neurons/sources L{l}: read through", flush=True)


def ov_firings(args, layers: list[int], docs: list[torch.Tensor]) -> None:
    """``ov_neurons/firings/L<layer>.parquet``, the residual at each OV neuron pole's top firings, read, and
    ``ov_neurons/sources/L<layer>.parquet``, what drives them: one stack for both."""
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    rows = {l: len(site_signs(MODEL, "ov")) * ov_neurons.width(MODEL, l) for l in layers}  # each layer's own poles
    plan = {}
    for l in layers:
        t = pq.read_table(neuron_table("acts", l, site="ov"), columns=["top_doc", "top_pos", "top_val"])
        d, p, r = firing_plan(column(t, "top_doc").long(), column(t, "top_pos").long(), column(t, "top_val"))
        plan[l] = (d, p, torch.full_like(p, -1), r)
    stack = load_fp32_stack(MODEL, args.device, offload=args.offload, cast=True if args.cast else None)
    acc = HeadAccumulator(plan, rows, stack.config.hidden_size, args.device,
                          centred=arch.centred(MODEL), sites=("before", "attn", "pred"))
    over_docs(stack, acc, docs, args, "OV neuron firings")
    src = OVSources(stack, args.device, sum(len(d) for d in docs), layers)
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        print(f"OV neuron firings: peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        torch.cuda.reset_peak_memory_stats()
    src.run(docs, args.source_batch)
    peak = f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if torch.cuda.is_available() else ""
    remove_fp32(stack)
    del stack
    src.stack = src.flow = None
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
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
    for l in layers:
        write(src.table(l), neuron_table("sources", l, site="ov"))
    p = SUMMARY / f"ov_sources_{STEM}.json"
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
        cols = neuron_keys(l, ov_neurons.width(MODEL, l), site="ov")
        cols["n_firings"] = pa.array(cnt.to(torch.int16).numpy())
        read_means(cols, "before", m["before"], fired, J_out[l - 1] if l > 0 else None, K_out[l - 1] if l > 0 else None, rd)
        read_means(cols, "attn", m["attn"], fired, J_w[l], K_w[l], rd)
        read_means(cols, "pred", m["pred"], fired, None, None, rd)
        write(cols, neuron_table("firings", l, site="ov"))
        for site in acc.sum:
            acc.sum[site].pop(l, None)
        print(f"{time.strftime('%H:%M:%S')} ov_neurons/firings L{l} in {time.perf_counter() - t0:.0f}s", flush=True)


class Together:
    """Several accumulators on one forward pass (``over_docs``)."""

    def __init__(self, *accs):
        self.accs = accs

    def hooks(self, stack) -> list:
        return [h for a in self.accs for h in a.hooks(stack)]

    def begin(self, a: int, b: int) -> None:
        for x in self.accs:
            x.begin(a, b)

    def flush(self) -> None:
        for x in self.accs:
            x.flush()


class KQMatcher:
    """At each K and Q neuron pole's top firings, the other side of its strongest pairing in the attention (the module
    docstring's ``match_*``), over a forward pass (``over_docs``): the q/k norms' outputs of each layer, the attention
    rebuilt from them exactly (``kq_neurons``: no RoPE), each firing's terms taken a document at a time, and the unit on
    the other side that carries most of the matched term (``match_partner``, its share ``match_partner_share``)."""

    def __init__(self, layers: list[int], tops: dict, docs: list[torch.Tensor], dev):
        """``tops[site, layer]``: the acts table's ``top_doc``, ``top_pos``, ``top_val`` ``[rows, TOP]``."""
        self.layers, self.docs, self.dev = layers, docs, torch.device(dev)
        self.plan, self.out = {}, {}
        for (site, l), (doc, pos, val) in tops.items():
            row, k = (val > 0).nonzero(as_tuple=True)
            d = doc[row, k]
            order = d.argsort(stable=True)
            self.plan[site, l] = (d[order], pos[row, k][order], row[order], k[order])
            self.out[site, l] = {"pos": torch.full(val.shape, -1, dtype=torch.int32),
                                 "head": torch.full(val.shape, -1, dtype=torch.int16),
                                 "partner": torch.full(val.shape, -1, dtype=torch.int16),
                                 "partner_share": torch.full(val.shape, float("nan")),
                                 "share": torch.full(val.shape, float("nan")),
                                 "self": torch.full(val.shape, float("nan"))}
        self.basis = {l: kq_neurons.basis(MODEL, l, dev) for l in layers}
        self.M = {l: kq_neurons.pairs(MODEL, l, dev)[0].float() for l in layers}  # [H, i, j]
        self.cap, self.a = {}, 0

    def hooks(self, stack) -> list:
        from neuron_lens.rules import attention
        hs = []
        for l in self.layers:
            at = attention(stack.layers[l])
            self.scale = at.scaling
            for side, norm in (("q", at.q_norm), ("k", at.k_norm)):
                hs.append(norm.register_forward_hook(
                    lambda m, x, out, l=l, side=side, hd=at.head_dim: self.cap.__setitem__(
                        (side, l), out.reshape(*out.shape[:2], -1, hd).float())))
        return hs

    def begin(self, a: int, b: int) -> None:
        self.a, self.b, self.cap = a, b, {}

    def flush(self) -> None:
        lens = torch.tensor([len(self.docs[d]) for d in range(self.a, self.b)], device=self.dev)
        for l in self.layers:
            b, B = self.basis[l], self.b - self.a
            k, q = self.cap["k", l][:B], self.cap["q", l][:B]
            K, Q = kq_neurons.activations(b, k, q)
            lam, kap = kq_neurons.cross(b, k, q, self.scale)
            self.match(l, lens, k, q, K.view(k.shape), Q.view(q.shape), lam, kap)

    def match(self, l: int, lens: torch.Tensor, k, q, K, Q, lam, kap) -> None:
        """The batch's firings of layer ``l``, its documents at once (padded at the end to ``T``; ``lens`` ``[B]``): keys
        ``k`` ``[B, T, G, hd]`` and queries ``q`` ``[B, T, H, hd]`` after their norms, ``K`` ``[B, T, G, hd]``, ``Q``
        ``[B, T, H, hd]``, and the cross reads ``λ``, ``κ`` ``[B, T, H, hd]`` (``kq_neurons.cross``)."""
        B, n, G, hd = K.shape
        H = Q.shape[2]
        rep = H // G
        logit = self.scale * torch.einsum("bthd,bshd->bhts", q, k.repeat_interleave(rep, 2))
        causal = torch.ones(n, n, dtype=torch.bool, device=K.device).tril()
        p = logit.masked_fill(~causal, -torch.inf).softmax(-1)  # [B, H, t, s]: the attention, exactly (no RoPE)
        del logit
        steps = torch.arange(1, n + 1, device=K.device)[None, :, None, None]
        Kbar, kapbar = K.cumsum(1) / steps, kap.cumsum(1) / steps  # running means over the keys s ≤ t
        M = self.M[l]
        ar = torch.arange(n, device=K.device)
        share_of = lambda x, den: torch.where(den > 0, x / den, float("nan"))  # noqa: E731
        for site in "kq":
            doc, pos, row, rank = self.plan[site, l]
            lo, hi = int(torch.searchsorted(doc, self.a)), int(torch.searchsorted(doc, self.b))
            if lo == hi:
                continue
            bi = (doc[lo:hi] - self.a).to(K.device).long()
            t, r, rk = pos[lo:hi].to(K.device).long(), row[lo:hi].long(), rank[lo:hi].long()
            f = (G if site == "k" else H) * hd
            unit = (r % f).to(K.device)
            h, c = unit // hd, unit % hd
            if site == "q":  # Q neuron (h, c) at query t: terms over earlier keys s (past the first and short of t)
                g = h // rep
                terms = p[bi, h, t] * Q[bi, t, h, c][:, None] * (kap[bi, :, h, c] - kapbar[bi, t, h, c][:, None])  # [F, s]
                terms = terms.masked_fill((ar[None] > t[:, None]) | (ar[None] == 0), 0.0)
                den = terms.clamp_min(0).sum(1)
                own = terms.gather(1, t[:, None])[:, 0]
                best, s = terms.masked_fill((ar[None] >= t[:, None]) | (ar[None] == 0), -torch.inf).max(1)
                ok = best > -torch.inf
                mpos, mhead = torch.where(ok, s, -1), torch.full_like(s, -1)
                share = torch.where(ok, share_of(best, den), float("nan"))
                # the matched term Q_c(t) Σ_j M_cj (K_j(s) − K̄_j(t)), split over the key-value head's K neurons j
                parts = Q[bi, t, h, c][:, None] * M[h, c] * (K[bi, s, g] - Kbar[bi, t, g])  # [F, hd]
                pv, pj = parts.max(1)
                partner = torch.where(ok, g * hd + pj, -1)
                partner_share = share_of(pv, parts.sum(1).where(ok, torch.zeros_like(pv)))
            else:  # K neuron (h = its key-value head, c) at key s = t: terms over later queries t' and the heads reading it
                hs = h[:, None] * rep + torch.arange(rep, device=K.device)  # [F, rep]
                g, b2 = h, bi[:, None]
                Pk = p[b2, hs, :, t[:, None]]  # [F, rep, t']: each head's attention from every query to this key
                Lc = lam[b2, :, hs, c[:, None]]  # [F, rep, t']
                Kdiff = K[bi, t, g, c][:, None] - Kbar[bi, :, g, c]  # [F, t']
                later = (ar <= t[:, None]) | (ar >= lens[bi][:, None])  # later queries in the document
                terms = (Pk * Lc * Kdiff[:, None]).masked_fill(later[:, None], -torch.inf)
                best, at_ = terms.flatten(1).max(1)
                hi_, tq = at_ // n, at_ % n
                hq = hs.gather(1, hi_[:, None])[:, 0]
                full = p[bi, hq, tq] * lam[bi, tq, hq, c][:, None] * (K[bi, :, g, c] - Kbar[bi, tq, g, c][:, None])  # [F, s']
                full = full.masked_fill((ar[None] > tq[:, None]) | (ar[None] == 0), 0.0)
                ok = best > -torch.inf  # a key at its document's end has no later query
                share = torch.where(ok, share_of(best, full.clamp_min(0).sum(1)), float("nan"))
                mpos, mhead = torch.where(ok, tq, -1), torch.where(ok, hq, -1)
                # λ_c(t') = Σ_i M_ic Q_i(t') + β_c: the matched term split over the query head's Q neurons i (β unsplit)
                parts = M[hq, :, c] * Q[bi, tq, hq] * Kdiff.gather(1, tq[:, None])  # [F, hd]
                pv, pi = parts.max(1)
                partner = torch.where(ok, hq * hd + pi, -1)
                partner_share = torch.where(ok, share_of(pv, (lam[bi, tq, hq, c] * Kdiff.gather(1, tq[:, None])[:, 0])), float("nan"))
                # the own position: key s's term in the work of the query at s, in the head where it is largest
                pq_ = p[b2, hs, t[:, None], t[:, None]] * lam[b2, t[:, None], hs, c[:, None]] * Kdiff.gather(1, t[:, None])  # [F, rep]
                own, oi = pq_.max(1)
                ho = hs.gather(1, oi[:, None])[:, 0]
                fo = p[bi, ho, t] * lam[bi, t, ho, c][:, None] * (K[bi, :, g, c] - Kbar[bi, t, g, c][:, None])
                den = fo.masked_fill((ar[None] > t[:, None]) | (ar[None] == 0), 0.0).clamp_min(0).sum(1)
            o = self.out[site, l]
            o["pos"][r, rk] = mpos.int().cpu()
            o["head"][r, rk] = mhead.to(torch.int16).cpu()
            o["partner"][r, rk] = partner.to(torch.int16).cpu()
            o["partner_share"][r, rk] = partner_share.float().cpu()
            o["share"][r, rk] = share.float().cpu()
            o["self"][r, rk] = share_of(own.clamp_min(0), den).float().cpu()

    def columns(self, site: str, l: int, top_doc: torch.Tensor, top_pos: torch.Tensor) -> dict:
        """``match_pos``, ``match_head`` (a K neuron's), ``match_share``, ``match_partner``, ``match_partner_share``,
        ``self_share``, ``match_tokens``, ``match_contexts``."""
        o = self.out[site, l]
        cols = {"match_pos": fixed(o["pos"])}
        if site == "k":
            cols["match_head"] = fixed(o["head"])
        cols["match_share"] = fixed(o["share"])
        cols["match_partner"] = fixed(o["partner"])
        cols["match_partner_share"] = fixed(o["partner_share"])
        cols["self_share"] = pa.array(o["self"].nanmean(1).numpy())
        tok = tokenizer()
        dec = functools.cache(lambda i: tok.decode([i]))
        doc, pos, mp = top_doc.tolist(), top_pos.tolist(), o["pos"].tolist()
        cols["match_tokens"] = pa.array([" | ".join(f"{dec(x)!r}×{c}" for x, c in Counter(
            int(self.docs[d][s_]) for d, s_ in zip(dr, sr) if s_ >= 0).most_common(5)) for dr, sr in zip(doc, mp)])
        cols["match_contexts"] = pa.array([" ‖ ".join(context(tok, self.docs[d], p_, s_ if s_ >= 0 else None)
                                                      for d, p_, s_ in zip(dr[:N_CONTEXTS], pr[:N_CONTEXTS], sr[:N_CONTEXTS])
                                                      if 0 <= d < len(self.docs))
                                           for dr, pr, sr in zip(doc, pos, mp)])
        return cols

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
    (each firing's match, ``KQMatcher``), for ``--parts kq``."""
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    tops, accs = {}, {}
    for site in "kq":
        plan, rows = {}, {}
        for l in layers:
            t = pq.read_table(neuron_table("acts", l, site=site), columns=["top_doc", "top_pos", "top_val"])
            doc, pos, val = column(t, "top_doc").long(), column(t, "top_pos").long(), column(t, "top_val")
            tops[site, l] = (doc, pos, val)
            d, p, r = firing_plan(doc, pos, val)
            plan[l], rows[l] = (d, p, torch.full_like(p, -1), r), len(val)
        accs[site] = (plan, rows)
    stack = load_fp32_stack(MODEL, args.device, offload=args.offload, cast=True if args.cast else None)
    means = {site: HeadAccumulator(*accs[site], stack.config.hidden_size, args.device, centred=arch.centred(MODEL),
                                   sites=("before", "pred")) for site in "kq"}
    matcher = KQMatcher(layers, tops, docs, args.device)
    over_docs(stack, Together(means["k"], means["q"], matcher), docs, args, "K and Q neuron firings and matches")
    src = KQSources(stack, args.device, sum(len(d) for d in docs), layers)
    t0 = time.perf_counter()
    src.run(docs, args.source_batch)
    print(f"{time.strftime('%H:%M:%S')} K and Q neurons: {int(src.count.sum())} firings' sources in "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
    remove_fp32(stack)
    del stack
    src.stack = src.flow = None
    summary = {l: matcher.summary(l) | {"sources": v} for l, v in src.summary().items() if l in layers}
    for l, v in summary.items():
        print(f"L{l}: {v}", flush=True)
    print("largest error:", max(v["sources"]["x"]["err"] for v in summary.values()), flush=True)
    if args.docs is not None:
        for l in layers:
            for site in "kq":
                t = src.table(l, site)
                n = t["n_contexts"].to_numpy()
                r = int(n.argmax())
                print(f"L{l} {site}: {int((n > 0).sum())} poles split; row {r} ({int(n[r])} firings): feeds "
                      f"{list(zip(t['feeds_ov_neuron'][r].as_py()[:4], t['feeds_ov_pole'][r].as_py()[:4], [round(x, 3) for x in t['feeds_ov_share'][r].as_py()[:4]]))}, "
                      f"driven_mlp {list(zip(t['driven_mlp_layer'][r].as_py()[:3], t['driven_mlp_neuron'][r].as_py()[:3], [round(x, 3) for x in t['driven_mlp_share'][r].as_py()[:3]]))}")
        return
    rd = readout(args.device)
    J_out, K_out = arch.lens(MODEL, "R_out", R_FIT), arch.lens(MODEL, "S_out", S_FIT)
    for site in "kq":
        acc = means[site]
        for l in layers:
            cnt = acc.count[l].cpu()
            fired = cnt > 0
            m = {k: v[fired].to(args.device) for k, v in acc.means(l).items()}
            f = kq_neurons.width(MODEL, site, l)
            cols = neuron_keys(l, f, site=site)
            cols["n_firings"] = pa.array(cnt.to(torch.int16).numpy())
            read_means(cols, "before", m["before"], fired, J_out[l - 1] if l > 0 else None,
                       K_out[l - 1] if l > 0 else None, rd)
            read_means(cols, "pred", m["pred"], fired, None, None, rd)
            write(cols, neuron_table("firings", l, site=site))
            doc, pos, _ = tops[site, l]
            write(neuron_keys(l, f, site=site) | matcher.columns(site, l, doc, pos) | src.table(l, site),
                  neuron_table("sources", l, site=site))
            print(f"{time.strftime('%H:%M:%S')} {site}_neurons/firings and sources L{l}", flush=True)
    p = SUMMARY / f"kq_sources_{STEM}.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev |= {str(k): v for k, v in summary.items()}
    p.write_text(json.dumps(dict(sorted(prev.items(), key=lambda kv: int(kv[0])))))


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


def qk_firings(args, layers: list[int], docs: list[torch.Tensor]) -> None:
    """``qk_neurons/sources/L<layer>.parquet``, what drives each QK neuron pole's two sides and what its reads
    retrieve, and ``qk_neurons/firings/L<layer>.parquet``, the residual at each side's top firings, read: one stack for
    both, the sources first (a read's top writer is where the firings' ``src`` is read)."""
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    QW, dev = qk_neurons.width(MODEL), args.device
    stack = load_fp32_stack(MODEL, dev, offload=args.offload, cast=True if args.cast else None)
    src = QKSources(stack, dev, sum(len(d) for d in docs), layers)
    t0 = time.perf_counter()
    src.run(docs, args.source_batch)
    print(f"{time.strftime('%H:%M:%S')} QK neurons: {int(src.count.sum())} firings' sources in {time.perf_counter() - t0:.0f}s", flush=True)
    keep = src.doc < len(docs)
    doc, pos, row, rank = src.doc[keep], src.pos[keep], src.row[keep].long(), src.rank[keep].long()
    sp = src.src_pos[row, rank]  # a read's top writer, −1 for a key
    plan = {l: (doc[row // (4 * QW) == l].int(), pos[row // (4 * QW) == l].int(), sp[row // (4 * QW) == l].int(),
                (row[row // (4 * QW) == l] - l * 4 * QW).int()) for l in layers}
    acc = HeadAccumulator(plan, {l: 4 * QW for l in layers}, stack.config.hidden_size, dev, centred=arch.centred(MODEL))
    over_docs(stack, acc, docs, args, "QK neuron firings")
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
            write(src.table(l, extra), neuron_table("sources", l, site="qk"))
        else:
            print(f"L{l}: {int((acc.count[l] > 0).sum())} QK neuron sides with a firing in {args.docs} documents")
            src.table(l, extra)
    if args.docs is not None:
        return
    p = SUMMARY / f"qk_sources_{STEM}.json"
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
        R = qk_neurons.rows(MODEL, l) - l * 4 * QW  # [2, 2, n]: the layer's rows, a pole's sides
        cols = neuron_keys(l, qk_neurons.width(MODEL, l), site="qk")
        for s, side in enumerate("kq"):
            take = pa.array(R[:, s].flatten().numpy())
            cols |= {f"{side}_{k}": v.take(take) for k, v in rows.items() if side == "q" or not k.startswith("src_")}
        write(cols, neuron_table("firings", l, site="qk"))
        for site in acc.sum:
            acc.sum[site].pop(l, None)
        print(f"{time.strftime('%H:%M:%S')} qk_neurons/firings L{l} in {time.perf_counter() - t0:.0f}s", flush=True)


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
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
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
    ap.add_argument("--source-batch", type=int, default=8, help="documents a batch in the OV neurons' sources pass")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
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
    if "mlp" in parts:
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
    if "ov" in parts:
        ov_firings(args, [l for l in ov_neurons.layers(MODEL) if lo <= l <= hi], docs)
    if "ov_through" in parts:
        ov_through(args, [l for l in ov_neurons.layers(MODEL) if lo <= l <= hi], docs)
    if "qk" in parts:
        qk_firings(args, [l for l in qk_neurons.layers(MODEL) if lo <= l <= hi], docs)
    if "kq" in parts:
        kq_firings(args, [l for l in kq_neurons.layers(MODEL) if lo <= l <= hi], docs)
    if args.docs is not None:
        print("smoke test done: no table written", flush=True)


if __name__ == "__main__":
    main()
