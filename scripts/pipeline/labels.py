"""Label every unit (MLP neurons' poles, attention heads, OV neurons' poles, QK neurons' poles, K/Q neurons' poles, a
sparse model's experts) with Claude Haiku 5.5 from its lens reads and top contexts: the catalog's ``labels`` tables
(pipeline stage 10).

**MLP neurons** (``--side mlp``): the evidence card per MLP neuron (both poles) shows, for each pole, one input read and
one write read of ``mlp_neurons/reads``, the ones its model's reading plan (``plans.PLANS``) picks for the neuron's
layer: the read raters found most coherent there, blind to the lens (``checks/depth_reads.py``; the write read is the
R-lens's at every depth, which also predicts steering, §3). Each shows its first 24 tokens in rank tiers (1-8 ‖ 9-24),
variants merged (``release×9``, runs of line breaks as ``⏎``), the layer's hub tokens (in 3%+ of its raw top 64s)
dropped from raw reads; then the tokens both sides share and ``mlp_neurons/acts``' first 5 top contexts. A pole that is
a faint shadow of the other (§7) loses its input read. Nothing else: no strengths, rates or notes on the reads, which the
labeller weighs itself; a label's confidence is how clearly the card shows one theme. The prompt is shared by every model
(``scripts/prompts/mlp_neurons.md``), with the model's name and its worked examples
(``scripts/prompts/<model>/mlp_neurons.md``).
Labels: ``fires`` and ``writes``, each with a confidence, one tab-separated line a pole. Thinking is off by default.
The 3.0 run labelled twelve models' MLP neurons, OV neurons and heads for $427 at batch prices, thinking off
(Qwen3-8B: 44,244 requests of 10 MLP neurons, $34), checked blind by ``checks/relabel_check.py`` and ``check`` (findings
§13).

**OV neurons** (``--side ov``, gated mixers or synthetic ICA bases; findings §31): the card per channel
shows the channel's gate read once (it is the same for both poles), then for each pole its value read (both value reads
from the motor band: ``plans.ov_reads``, rated blind as the MLP neurons' plans were, §31), its write read (as an MLP
neuron's), the tokens both sides share and its first 5 top contexts, with the token the channel read most marked. A
pole on a Gated DeltaNet gate's negative lobe that is a faint shadow of its partner loses its value read, as an MLP
neuron's shadow loses its input read. Labels: ``fires``, ``attends`` and ``writes``, into ``ov_neurons/labels``. The
prompt is ``scripts/prompts/ov_neurons.md`` with the model's worked examples.

**QK neurons** (``--side qk``, a model with Gated DeltaNet layers: Qwen3.5, Olmo Hybrid, Olmicro): the card per
QK neuron shows, for each pole, its two columns: the key side (where the slot is written: its row's S and R reads,
``plans.qk_reads``, the lag its convolution mostly looks back, what its writes become when the slot is read, and its
first 5 top contexts) and the query side (where the slot is read: the same reads, what its reads write, and its first 5
top contexts with the token that wrote most of what it read marked). The writes are ``qk_neurons/firings``'
``card_write_R``, over the firings the card shows. Labels: ``key``, ``query`` and ``writes`` (what reading the slot writes),
into ``qk_neurons/labels``. The prompt is ``scripts/prompts/qk_neurons.md`` with the model's worked examples.

**K and Q neurons** (``--side k`` and ``--side q``, natural on Sprout 1.1 or fitted ICA bases on softmax attention
layers; ``docs/design.md``): each card shows, for both poles, the key or query row's S and R reads (including L0 R reads on
BAR models), exact token drivers, and the first 5 top contexts with the matched partner token marked in ``⟪ ⟫``
(``match_contexts``, falling back to ``contexts``; no held-out firing summaries or ``peak_ngrams``). Labels: ``fires``
and ``matched`` into ``k_neurons/labels``, ``fires`` and ``attends`` into ``q_neurons/labels``. Prompts:
``scripts/prompts/k_neurons.md`` and ``scripts/prompts/q_neurons.md``.

**Heads** (``--side heads``): the card per head shows its attention pattern scores, one OV read (what it copies and
suppresses, with its copying score: through the S-lens early, the R-lens after, as its model's plan says; §10), its QK·S
read, its exact drivers as the query and as the key, each list to 24 tokens, and its first 5 top contexts with the query
in ``⟦ ⟧`` and the attended token in ``⟪ ⟫``; in a model with two kinds of attention layer, the heading names the
layer's. Labels: ``fires``, ``attends`` and ``writes``. Like the neurons' cards, nothing on a card summarizes the held-out
top firings (ranks 6-24): no token counts or tests over them, and no in-context output read. ``check`` tests the labels
blind on ``CHECK_PER_BAND`` random heads a band:
- **firing:** a scorer (Claude Sonnet) sees a head's ``fires`` and ``attends`` labels and 8
  contexts, 4 of its held-out firings and 4 of another head of its band, shuffled, and gives each
  the probability that it is the described head's: the AUROC per head, against the same contexts
  scored under a third head's labels;
- **writes:** a judge sees what a head's firings actually write (``heads/firings``' ``attn_R_z``, the
  in-context output read, not on the card) and picks the head's ``writes`` label out of four from
  its band (chance 25%).

**Experts** (``--side experts``, a sparse model's): the card per expert shows its router read (``experts/reads``'
``router_*``, the router's margin over the experts' mean, by the plan's input side as an MLP neuron's input read), its mean
map's OV read (``ov_*``, by the plan's head side, with its copying score and what it suppresses), its drivers of output
and of routing (``experts/drivers``), each list to 24 tokens, and its first 5 top contexts; an expert the router never
chooses says so and shows its weight reads alone. The plan's choices were rated on MLP neurons and heads; an expert's card
borrows them until experts' reads are rated. Labels: ``fires``, ``routed`` and ``writes``, into ``experts/labels``.
``check --side experts`` tests them as the heads' are, among experts with 4 held-out firings: the firing test with
``fires`` and ``routed``, the writes judge with ``experts/firings``' ``write_R_z`` (what the expert's own output promotes
there).

The prompts are ``scripts/prompts/<side>.md``, with the model's name and its worked examples
(``scripts/prompts/<model>/<side>.md``, where it has them) filled in. Stages (under ``data/labels/<model>/<side>/``;
nothing is sent to the API without an explicit stage):

- ``cards``: ``cards/L<layer>.jsonl``, one card per neuron or head; ``--flipped``, only the MLP neurons with a pole on SiLU's
  negative lobe (``acts``' ``neg_lobe`` past a half), whose input reads turned round when those poles began to be read
  the right way (findings §7), for relabelling just those: ``shards`` lands the new labels on the table already there;
- ``pilot``: one batch of ``--n`` random requests; measures tokens (thinking included, with ``--thinking on``) and the parse
  rate and projects the full run's cost into ``state.json``. One pilot a family is enough: the family's other models
  price from it;
- ``submit``: every request, in batches under the API's limits; refuses unless a pilot at the same thinking setting
  (this model's, else the newest of its family's or of any model's, scaled to this model's cards) projects under
  ``--cap`` dollars and parsed 90% of the requests the API answered (a refusal, the API's own, is ``retry``'s to split
  card by card);
- ``status``, ``collect`` (labels to ``labels/L<layer>.jsonl``), ``retry`` (failed or unparsed
  requests: as they were the first time, card by card once a request has failed twice or the API refused it, so a
  card the API refuses costs only its own labels);
- ``shards``: the ``labels`` table, ``<kind>_neurons/labels/L<layer>.parquet``, ``heads/labels.parquet`` or
  ``experts/labels.parquet``; a unit
  left without a label gets empty labels and NaN confidences; ``labelled_on`` names the model whose
  cards were labelled, the model itself;
- ``inherit`` (a base model, or one of OLMo 3's checkpoints; no API): its labelled sibling's labels tables row for row,
  ``labelled_on`` the sibling (post-training keeps the units and how they fire: Qwen3-1.7B-Base's MLP neurons track the
  1.7B's at r 0.81-0.98 by layer, where a pruned model's track its parent's at 0.2-0.4, so the pruned models are
  labelled on their own cards);
- ``check`` (``--side heads`` or ``experts``): the blind check, into
  ``data/summary/labels_<side>_<model>.{json,md}`` (the card's section).

    python scripts/pipeline/labels.py cards --side heads
    python scripts/pipeline/labels.py pilot --side heads [--thinking on|off]
    python scripts/pipeline/labels.py submit --side heads --cap 5
    python scripts/pipeline/labels.py collect --side heads; ... shards --side heads; ... check --side heads

The API key comes from ``ANTHROPIC_API_KEY`` or ``~/.config/anthropic/api_key``.
"""
import argparse
import collections
import itertools
import json
import math
import os
import random
import re
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from neuron_lens.models import geometry, plans, registry
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons
from neuron_lens.data.catalog import (  # noqa: F401  (SILENT: the checks read it through this module)
    HELD_OUT,
    MODEL,
    N_CONTEXTS,
    SILENT,
    acts_path,
    catalog_dir,
    context,
    corpus_doc_tokens,
    doc_tokens,
    expert_keys,
    expert_table,
    head_keys,
    head_table,
    load_experts,
    load_heads,
    load_layer,
    neuron_keys,
    neuron_table,
    silent_floor,
    tokenizer,
    write,
    write_heads,
)
from neuron_lens.paths import DATA, ROOT, SUMMARY

NAME = registry.stem(MODEL)
LAYERS = registry.text_config(MODEL).num_hidden_layers
FOLDER = {"mlp": "mlp_neurons", "heads": "heads", "ov": "ov_neurons", "qk": "qk_neurons",
          "k": "k_neurons", "q": "q_neurons", "experts": "experts"}  # a side's folder in labels/ and prompts/
OUT = {side: DATA / "labels" / NAME / d for side, d in FOLDER.items()}
TEMPLATE = {side: ROOT / "scripts" / "prompts" / f"{d}.md" for side, d in FOLDER.items()}  # shared by every model
PROMPT = {side: ROOT / "scripts" / "prompts" / NAME / f"{d}.md" for side, d in FOLDER.items()}  # the model's own
SITE = {"mlp": "mlp", "ov": "ov", "qk": "qk", "k": "k", "q": "q"}  # the sides whose units have poles, and their catalog site
LABELLER, SCORER = "claude-haiku-5-5", "claude-sonnet-5-5"
PRICE = {"input": 0.05, "output": 0.25, "cache_read": 0.005, "cache_write": 0.0625}  # $/MTok, Haiku's batch prices
PER_REQUEST = {"mlp": 10, "heads": 8, "ov": 10, "qk": 5, "k": 10, "q": 10, "experts": 8}  # cards per request
FIELDS = {"mlp": ("fires", "writes"), "heads": ("fires", "attends", "writes"), "ov": ("fires", "attends", "writes"),
          "qk": ("key", "query", "writes"), "k": ("fires", "matched"), "q": ("fires", "attends"),
          "experts": ("fires", "routed", "writes")}
KEYS = {"heads": ("layer", "unit"), "experts": ("layer", "unit")}  # a unit's key, on the sides without poles
MAX_TOKENS = 12000
MAX_REQUESTS, MAX_BYTES = 3000, 200_000_000  # per batch, under the API's 100,000 and 256 MB
SHADOW = 1 / 4  # a pole on the negative lobe under this share of its partner's act_top is a faint shadow of it (§7)
HUB = 0.03  # a raw read's token in this share of the layer's top 64s is a hub (§7)
SHOW = 24  # tokens a read shows: rank tiers 1-8 ‖ 9-24
THROUGH = 0.1  # a QK neuron an OV neuron's read goes through, on its card, at this mean share or more (a
# negative share pushed against the firing)
READ = {"read_S": "in·S", "read_S_z": "in·S z", "read_R": "in·R", "read_R_z": "in·R z",
        "write_S": "out·S", "write_S_z": "out·S z", "write_R": "out·R", "write_R_z": "out·R z",
        **{f"{side}_{x}": f"{side}·{x.replace('_', ' ')}" for side in ("value", "gate", "router")
           for x in ("S", "S_z", "R", "R_z")},
        **{f"{s}_read_{x}": f"{w}·{x.replace('_', ' ')}" for s, w in (("k", "key"), ("q", "query")) for x in ("S", "S_z", "R", "R_z")},
        **{f"{s}_card_write_{x}": f"{w}·out·{x.replace('_', ' ')}" for s, w in (("k", "key"), ("q", "query")) for x in ("S", "S_z", "R", "R_z")}}
# a confidence and the separators around it, for a line whose fields aren't all tab-separated ("label, 0.4", "label | 0.5")
CONF = re.compile(r"\s*(?:\t|\||,)\s*((?:0|1)?\.\d+|[01])\s*(?:\t|\||$)\s*")
KIND_ = r"(?: \([^)]*\))?"  # the layer's kind, which a card's heading names where a model mixes kinds
ID = {  # a unit's id, as the prompt asks (L12 mlp345 −; a block's in capitals, L20Q17, L21V19, L12MLP37) or in the card
    # header's words (layer 12, MLP neuron 345 (kind) −)
    "mlp": re.compile(rf"^(?:L|layer )(\d+),? ?(?:mlp|MLP neuron )(\d+){KIND_} ([+−-])(?:\s.*)?$"),
    "heads": re.compile(rf"^(?:L|layer )(\d+),? ?(?:Q|V|(?:Q |V |attention )?head )(\d+){KIND_}(?:\s.*)?$"),
    "ov": re.compile(rf"^(?:L|layer )(\d+),? ?(?:ov|OV neuron )(\d+){KIND_} ([+−-])(?:\s.*)?$"),
    "qk": re.compile(rf"^(?:L|layer )(\d+),? ?(?:qk|QK neuron )(\d+){KIND_} ([+−-])(?:\s.*)?$"),
    "k": re.compile(rf"^(?:L|layer )(\d+),? ?(?:k|K neuron )(\d+){KIND_} ([+−-])(?:\s.*)?$"),
    "q": re.compile(rf"^(?:L|layer )(\d+),? ?(?:q|Q neuron )(\d+){KIND_} ([+−-])(?:\s.*)?$"),
    "experts": re.compile(rf"^(?:L|layer )(\d+),? ?(?:MLP|expert )(\d+){KIND_}(?:\s.*)?$")}
# the field's name some replies put before every label ("fires on …", "writes toward …"), which the label drops


def fielded(fields: tuple) -> re.Pattern:
    """The worked examples' layout, which a reply sometimes copies for its output lines: ``key: "…", 0.7; query: "…", 0.6;
    writes: "…", 0.5.`` (or with ``|`` between, or no comma before a confidence), each field named, after the unit's id."""
    part = lambda k: rf"\b{k}[^:]*:\s*\"?(.+?)\"?\s*[,|]?\s+((?:0|1)?\.\d+|[01])"
    return re.compile(r"\s*[;|]\s*".join(part(k) for k in fields) + r"\s*\.?\s*$", re.IGNORECASE)


FIELDED = {side: fielded(f) for side, f in FIELDS.items()}
LEAD = re.compile(r"^(?:(?:fires|writes|attends|matched|routed|key|query):\s*)?(?:(?:fires (?:on|at|in|when)|writes(?: towards?| to| on)?|attends(?: to)?|"
                  r"matched(?: by| with| to)?|(?:is )?routed (?:for|to|on))(?::\s*|\s+))?", re.IGNORECASE)
# The reading plan, per model (``plans.PLANS``): by depth, (last layer, the read a card shows) for an MLP neuron's input
# and write sides and a head's OV read. A card shows one read a side: the one raters found most coherent at that depth,
# blind to the lens (``checks/depth_reads.py``, two raters a model, 8-16 layers, findings §8); the write read is the
# R-lens's everywhere, which also predicts steering (§3, §19). A gated head's (Qwen3.5) weight reads average its gate
# out and name what it does at its firings barely above chance at every depth (§31): its card shows OV·R throughout.


def reading_plan(model_id: str) -> dict | None:
    """The model's reading plan as the cards use it: by depth, (last layer, the read a card shows) for the input side,
    the write side and the heads (their OV read). None for a model without a plan."""
    p = plans.plan(model_id)
    if p is None:
        return None
    last = p.layers - 1
    heads = [(l, plans.head_ov_read(model_id, l, p)) for l in range(p.layers)]
    return {"in": ([(p.s_last, p.s_read)] if p.s_last >= 0 else []) + [(last, "read_R")], "out": [(last, "write_R")],
            "heads": heads, "plan": p}


PLAN = reading_plan(MODEL)  # None for a model without a reading plan: its cards are refused
BANDS = tuple(plans.bands(MODEL)) if PLAN else ()  # the head check's bands (plans.depth_bands)
CHECK_PER_BAND = 20
CHECK_SHOWN = 4  # held-out firings per head in a firing check


def at_depth(side: str, layer: int) -> str:
    """The read (for heads, the OV read) a card shows at this depth."""
    return next(read for last, read in PLAN[side] if layer <= last)


# An expert's card reads its router as an MLP neuron's input is read and its mean map as a head's OV map, by the same depths
# (``plans.PLANS``), until experts' reads get a rating of their own.
ROUTER = {"read_S": "router_S", "read_S_z": "router_S_z", "read_R": "router_R", "read_R_z": "router_R_z"}


def system_prompt(side: str) -> str:
    """The side's prompt (``TEMPLATE``) with the model's name and its worked examples (``PROMPT``, where it has them)."""
    if PLAN is None:
        raise SystemExit(f"no reading plan for {NAME} in plans.PLANS")
    examples = PROMPT[side].read_text().strip() if PROMPT[side].exists() else ""
    text = TEMPLATE[side].read_text().replace("{model}", MODEL.split("/")[-1]).replace("{examples}", examples)
    if side == "mlp" and geometry.n_poles(MODEL) == 1:
        text = text.replace(
            "which has two poles. Describe each pole separately",
            "which has one pole (+). Describe it",
        ).replace("One line per pole (two per card)", "One line per pole (one per card)")
    return re.sub(r"\n{3,}", "\n\n", text)


def stem(t: str) -> str:
    """Variant key: case, leading punctuation and common English suffixes removed (release, Released, -releases); every
    run of line breaks is one key (⏎, ⏎⏎⏎, ␍⏎)."""
    if t.strip() and set(t) <= set("⏎␍ \t"):
        return "⏎"
    k = t.strip().lower().lstrip("_-.").lstrip("/([")
    for suf in ("ing", "ed", "es", "s", "ly"):
        if k.endswith(suf) and len(k) - len(suf) >= 4:
            k = k[: -len(suf)]
            break
    return k[:-1] if k.endswith("e") and len(k) > 4 else k


def grouped(tokens: list[str], skip=()) -> tuple[str, set]:
    """Tokens in rank tiers, variants collapsed into their first occurrence (×count); skip: keys shown already."""
    order, count, rank = [], collections.Counter(), {}
    for r, t in enumerate(tokens):
        k = stem(t) or t
        if k in skip:
            continue
        if k not in count:
            order.append((k, t))
            rank[k] = r
        count[k] += 1
    tiers = [[], [], []]
    for k, t in order:
        tiers[0 if rank[k] < 8 else 1 if rank[k] < 24 else 2].append((k if k == "⏎" else t) + (f"×{count[k]}" if count[k] > 1 else ""))
    return " ‖ ".join(" | ".join(x) for x in tiers if x), set(count)


def hubs(t: pa.Table, reads: list[str]) -> dict:
    """Each raw read's hub tokens, in ``HUB`` of the layer's top lists or more (§7); a z read has none."""
    hub = {}
    for b in reads:
        c = collections.Counter()
        for ids in t.column(b + "_ids").to_pylist():
            c.update(set(ids))
        hub[b] = set() if b.endswith("_z") else {k for k, v in c.items() if v / t.num_rows >= HUB}
    return hub


def context_lines(contexts: list[str] | None, silent: bool = False) -> list[str]:
    if silent:
        return ["- no contexts: it barely fires"]
    return [f"- context: {c}".replace("\r", "␍") for c in (contexts or ())[:N_CONTEXTS] if c]  # as reads show it


def shared(a: set, b: set) -> list[str]:
    sh = a & b
    return ["shared by both sides: " + " | ".join(sorted(sh)[:16])] if sh else []


# A layer's kind of attention, in a card's heading where the model has more than one: Gemma 4's layers alternate
# sliding-window and global attention (design.md); Qwen3.5's are Gated DeltaNet with a gated global layer every fourth.
KIND = {"sliding_attention": "sliding-window attention", "full_attention": "global attention",
        "linear_attention": "Gated DeltaNet"}


def kinds() -> list[str]:
    lay = geometry.layout(MODEL)
    return [f" ({KIND.get(x.kind, x.kind)})" if len({y.kind for y in lay}) > 1 else "" for x in lay]


def cards_layer(layer: int, flipped: bool = False) -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    cache = {}

    def dec(i: int) -> str:
        if i not in cache:
            t = tok.decode([i], skip_special_tokens=True).replace("\n", "⏎").replace("\r", "␍")  # as the labelled cards
            cache[i] = t if t.strip() else repr(t)
        return cache[i]

    reads = [at_depth("in", layer), at_depth("out", layer)]
    t = load_layer(layer)
    P = geometry.n_poles(MODEL)
    f = t.num_rows // P  # rows: the + poles of MLP neurons 0..f-1, then the − poles (if P == 2)
    hub = hubs(t, reads)
    rows = t.select(["act_top", "contexts"] + [b + "_ids" for b in reads]).to_pylist()
    lobe = t.column("neg_lobe").to_pylist()
    quiet = silent_floor(t.column("act_top").to_pylist(), layer)
    with open(OUT["mlp"] / "cards" / f"L{layer:02d}.jsonl", "w", encoding="utf-8") as fh:
        for n in range(f):
            if flipped and (P == 1 or (lobe[n] <= 0.5 and lobe[f + n] <= 0.5)):
                continue
            lines = [f"## layer {layer}, MLP neuron {n}"]
            poles = ((1, rows[n], rows[f + n], lobe[n]), (-1, rows[f + n], rows[n], lobe[f + n])) if P == 2 else (
                (1, rows[n], None, 0.0),)
            for pole, r, partner, on_lobe in poles:
                lines.append(f"\n### {'+' if pole > 0 else '−'}")
                # a faint shadow of the other pole (§7): its input read would name what that pole fires on
                shadow = partner is not None and on_lobe > 0.5 and partner["act_top"] >= quiet and r["act_top"] < SHADOW * partner["act_top"]
                toks = {b: [dec(i) for i in r[b + "_ids"] if i >= 0 and i not in hub[b]] for b in reads}
                stems = {b: {stem(x) for x in toks[b]} - {""} for b in reads}
                for b in reads[shadow:]:
                    lines.append(f"{READ[b]}: " + (grouped(toks[b][:SHOW])[0] or "(only the layer's hub tokens)"))
                lines += [] if shadow else shared(stems[reads[0]], stems[reads[1]])
                lines += context_lines(r["contexts"], r["act_top"] < quiet)
            fh.write(json.dumps({"layer": layer, "unit": n, "card": "\n".join(lines)}, ensure_ascii=False) + "\n")
    return layer


def cards_ov_layer(layer: int) -> int:
    """A layer's OV neuron cards: per channel, its gate read once (it is shared by both poles: what it fires on),
    then per pole its value read (two from the motor band: what it attends to), its write read, the tokens both sides
    share and the top contexts, as an MLP neuron's card; the reads are the plan's at this depth (``plans.ov_reads``). On
    a layer whose QK, K or Q neurons have labels, a pole's card lists the routing units its read goes through
    (``context_ov_through``, over the firings its contexts show, so the card stays leak-free) with their labels. A pole
    on the DeltaNet gate's negative lobe (its ``silu``) that is a faint shadow of its partner loses its value read, as an
    MLP neuron's shadow loses its input read."""
    tok = tokenizer()
    cache = {}

    def dec(i: int) -> str:
        if i not in cache:
            t = tok.decode([i], skip_special_tokens=True).replace("\n", "⏎").replace("\r", "␍")
            cache[i] = t if t.strip() else repr(t)
        return cache[i]

    out = at_depth("out", layer)
    reads = plans.ov_reads(PLAN["plan"], layer)
    values, gate = reads["value"], reads["gate"][0]
    t = load_layer(layer, site="ov")
    has_gate = geometry.layout(MODEL)[layer].gated and (gate + "_ids") in t.column_names
    used = [*values, *([gate] if has_gate else []), out]
    f = t.num_rows // 2
    hub = hubs(t, used)
    ctx = "src_contexts" if "src_contexts" in t.column_names else "contexts"  # the looked-at token marked, where firings ran
    through_cols = {"qk": ("key", "query"), "k": ("fires", "matched"), "q": ("fires", "attends")}
    through_lab: dict[tuple[str, int, int], dict] = {}
    for src_site, cols in through_cols.items():
        lpath = neuron_table("labels", layer, site=src_site)
        if lpath.exists():
            for rec in pq.read_table(lpath, columns=["unit", "pole", *cols]).to_pylist():
                through_lab[(src_site, rec["unit"], rec["pole"])] = rec
    through_map = collections.defaultdict(list)
    if through_lab:
        from neuron_lens.data import graph
        gt = graph.read_part("context_ov_through", layer, filters=[
            ("src_site", "in", ["qk", "k", "q"]), ("dst_site", "=", "ov"), ("dst_layer", "=", layer),
            ("mechanism", "=", "context_through"), ("channel", "=", "through"),
        ])
        for rec in gt.to_pylist():
            rnk = rec["rank_in"] if rec["rank_in"] is not None else 32767
            through_map[(rec["dst_unit"], rec["dst_pole"])].append(
                (rnk, rec["src_site"], rec["src_unit"], rec["src_pole"], rec["value"])
            )
        for k_m in through_map:
            through_map[k_m].sort(key=lambda x: (-x[4], x[0], x[1], x[2], x[3]))
    extra = ["live", "neg_lobe", "v_lag"] + (["v_pos_share"] if "v_pos_share" in t.column_names else [])
    rows = t.select(["act_top", ctx] + [b + "_ids" for b in used] + extra).to_pylist()
    kind = kinds()[layer]
    quiet = silent_floor(t.column("act_top").to_pylist(), layer, site="ov")
    is_dn = geometry.layout(MODEL)[layer].deltanet

    def read_through(unit_i: int, pole_i: int) -> list[str]:  # the QK/K/Q neurons its read goes through, with their labels
        got = []
        for _, ss, qn, qp, s in through_map.get((unit_i, pole_i), ()):
            if s < THROUGH or (ss, qn, qp) not in through_lab:
                continue
            lab = through_lab[ss, qn, qp]
            c1, c2 = through_cols[ss]
            if not (lab.get(c1) or lab.get(c2)):
                continue
            got.append(f"{ss}{qn} {'+' if qp > 0 else '−'} ({s:.0%}): {c1} “{lab[c1]}”, {c2} “{lab[c2]}”")
        lead_txt = "reads its memory through: " if is_dn else "reads through: "
        return [lead_txt + "; ".join(got[:3])] if got else []
    with open(OUT["ov"] / "cards" / f"L{layer:02d}.jsonl", "w", encoding="utf-8") as fh:
        for n in range(f):
            r0, r1 = rows[n], rows[f + n]
            if not r0["live"]:
                continue
            toks = lambda r, b: [dec(i) for i in r[b + "_ids"] if i >= 0 and i not in hub[b]]
            stems = lambda r, b: {stem(x) for x in toks(r, b)} - {""}
            shown = lambda r, b: (grouped(toks(r, b)[:SHOW])[0] or "(only the layer's hub tokens)") if max(r[b + "_ids"]) >= 0 \
                else ("(empty: the channel's value row is zero)" if b.startswith("value_") else "(empty)")
            v_lag = r0["v_lag"]
            lag_note = "" if v_lag is None or v_lag < 0 else " (at its own token)" if v_lag == 0 else f" (mostly from the token {v_lag} back)"
            nl0 = 0.0 if (r0["neg_lobe"] is None or math.isnan(r0["neg_lobe"])) else r0["neg_lobe"]
            nl1 = 0.0 if (r1["neg_lobe"] is None or math.isnan(r1["neg_lobe"])) else r1["neg_lobe"]
            same_gate = has_gate and (nl0 > 0.5) == (nl1 > 0.5)
            lines = [f"## layer {layer}, OV neuron {n}{kind}{lag_note}"]
            if same_gate:
                nl_tag = " (both poles, SiLU negative lobe)" if nl0 > 0.5 else " (both poles)"
                lines.append(f"{READ[gate]}{nl_tag}: " + shown(r0, gate))
            for pole, r, partner in ((1, r0, r1), (-1, r1, r0)):
                lines.append(f"\n### {'+' if pole > 0 else '−'}")
                nl = r["neg_lobe"]
                nl = 0.0 if (nl is None or math.isnan(nl)) else nl
                shadow = has_gate and nl > 0.5 and partner["act_top"] >= quiet and r["act_top"] < SHADOW * partner["act_top"]
                if has_gate and not same_gate and not shadow:
                    nl_tag = " (SiLU negative lobe)" if nl > 0.5 else ""
                    lines.append(f"{READ[gate]}{nl_tag}: " + shown(r, gate))
                vp = r.get("v_pos_share")
                v_neg = vp is not None and not math.isnan(vp) and vp < 0.5
                for b in ([out] if shadow else [*values, out]):
                    tag = " (value on SiLU negative lobe)" if (v_neg and b in values) else ""
                    lines.append(f"{READ[b]}{tag}: " + shown(r, b))
                lines += [] if shadow or not through_lab else read_through(n, pole)
                in_stems = (stems(r0 if same_gate else r, gate) if has_gate else set()).union(*(stems(r, b) for b in values))
                lines += [] if shadow else shared(in_stems, stems(r, out))
                lines += context_lines(r[ctx], r["act_top"] < quiet)
            fh.write(json.dumps({"layer": layer, "unit": n, "card": "\n".join(lines)}, ensure_ascii=False) + "\n")
    return layer


def cards_qk_layer(layer: int) -> int:
    """A layer's QK neuron cards: per pole its key column (the key row's reads, ``plans.qk_reads``, its largest tap's
    lag, what its writes become, its top contexts) and its query column (the same, with what its reads write and its top
    contexts marked with the token that wrote most of what each read took). A side under its layer's silence floor says
    so in place of its contexts."""
    tok = tokenizer()
    cache = {}

    def dec(i: int) -> str:
        if i not in cache:
            t = tok.decode([i], skip_special_tokens=True).replace("\n", "⏎").replace("\r", "␍")
            cache[i] = t if t.strip() else repr(t)
        return cache[i]

    reads = plans.qk_reads(PLAN["plan"], layer, MODEL)
    ts = {s: load_layer(layer, site="qk", side=s) for s in "kq"}
    f = ts["k"].num_rows // 2
    hub = {s: hubs(ts[s], [*reads[s], "card_write_R"]) for s in "kq"}
    ctx = {"k": "contexts", "q": "src_contexts" if "src_contexts" in ts["q"].column_names else "contexts"}
    rows = {s: ts[s].select(["act_top", "lag", ctx[s]] + [b + "_ids" for b in [*reads[s], "card_write_R"]]).to_pylist()
            for s in "kq"}
    quiet = {s: silent_floor(ts[s].column("act_top").to_pylist(), layer, site="qk") for s in "kq"}
    is_dn = geometry.layout(MODEL)[layer].deltanet
    what = ({"k": "key, where the slot is written", "q": "query, where the slot is read"} if is_dn
            else {"k": "key", "q": "query"})
    toks = lambda s, r, b: [dec(i) for i in r[b + "_ids"] if i >= 0 and i not in hub[s][b]]
    shown = lambda s, r, b: (grouped(toks(s, r, b)[:SHOW])[0] or "(only the layer's hub tokens)") if max(r[b + "_ids"]) >= 0 \
        else "(empty)"
    with open(OUT["qk"] / "cards" / f"L{layer:02d}.jsonl", "w", encoding="utf-8") as fh:
        for n in range(f):
            lines = [f"## layer {layer}, QK neuron {n}"]
            for pole, idx in ((1, n), (-1, f + n)):
                lines.append(f"\n### {'+' if pole > 0 else '−'}")
                for s in "kq":
                    r = rows[s][idx]
                    lag = r["lag"]
                    lag_txt = "" if lag < 0 else f" ({'at its own token' if lag == 0 else f'mostly from the token {lag} back'})"
                    lines.append(f"{what[s]}{lag_txt}:")
                    lines += [f"{READ[f'{s}_{b}']}: " + shown(s, r, b) for b in [*reads[s], "card_write_R"]]
                    lines += context_lines(r[ctx[s]], r["act_top"] < quiet[s])
            fh.write(json.dumps({"layer": layer, "unit": n, "card": "\n".join(lines)}, ensure_ascii=False) + "\n")
    return layer


def cards_kq_layer(layer: int, side: str) -> int:
    """A layer's K or Q neuron cards (``side`` ``"k"`` or ``"q"``): for both poles, weight-only S and R reads
    (including L0 R reads on BAR models), exact token drivers (when present), and the first ``N_CONTEXTS`` top
    contexts with the matched partner token marked in ``⟪ ⟫`` (``match_contexts``, falling back to ``contexts``).
    Dead null-space ICA channels (``live == False``) are skipped and filled with blanks at ``shards`` time. Strictly
    leak-free: never includes ``peak_ngrams``, held-out top documents past ``N_CONTEXTS``, or all-firing averages."""
    tok = tokenizer()
    cache = {}

    def dec(i: int) -> str:
        if i not in cache:
            t = tok.decode([i], skip_special_tokens=True).replace("\n", "⏎").replace("\r", "␍")
            cache[i] = t if t.strip() else repr(t)
        return cache[i]

    reads = ["read_S"] + (["read_R"] if layer > 0 or registry.is_bar(MODEL) else [])
    t = load_layer(layer, site=side)
    f = t.num_rows // 2
    hub = hubs(t, reads)
    ctx = "match_contexts" if "match_contexts" in t.column_names else "contexts"
    has_drivers = "drivers_ids" in t.column_names
    has_live = "live" in t.column_names
    want_cols = (["act_top", ctx] + [b + "_ids" for b in reads]
                 + (["drivers_ids"] if has_drivers else [])
                 + (["live"] if has_live else []))
    rows = t.select(want_cols).to_pylist()
    quiet = silent_floor(t.column("act_top").to_pylist(), layer, site=side)
    kind = kinds()[layer]
    toks = lambda r, b: [dec(i) for i in r[b + "_ids"] if i >= 0 and i not in hub[b]]
    shown = lambda r, b: (grouped(toks(r, b)[:SHOW])[0] or "(only the layer's hub tokens)") if max(r[b + "_ids"]) >= 0 else "(empty)"
    with open(OUT[side] / "cards" / f"L{layer:02d}.jsonl", "w", encoding="utf-8") as fh:
        for n in range(f):
            if has_live and not rows[n]["live"]:
                continue
            lines = [f"## layer {layer}, {side.upper()} neuron {n}{kind}"]
            for pole, idx in ((1, n), (-1, f + n)):
                r = rows[idx]
                lines.append(f"\n### {'+' if pole > 0 else '−'}")
                for b in reads:
                    lines.append(f"{READ[f'{side}_{b}']}: " + shown(r, b))
                if has_drivers and max(r["drivers_ids"]) >= 0:
                    d_str = grouped([dec(i) for i in r["drivers_ids"] if i >= 0][:SHOW])[0]
                    if d_str:
                        lines.append(f"drivers: {d_str}")
                lines += context_lines(r[ctx], r["act_top"] < quiet)
            fh.write(json.dumps({"layer": layer, "unit": n, "card": "\n".join(lines)}, ensure_ascii=False) + "\n")
    return layer


def unit_layers(side: str) -> list[int]:
    """The layers a side with poles has units in."""
    return {"mlp": list(range(LAYERS)), "ov": ov_neurons.layers(MODEL), "qk": qk_neurons.layers(MODEL),
            "k": kq_neurons.layers(MODEL), "q": kq_neurons.layers(MODEL)}[side]


def head_cards() -> None:
    tok = tokenizer()
    cache = {}

    def dec(i: int) -> str:
        if i not in cache:
            t = tok.decode([i], skip_special_tokens=True).replace("\n", "⏎").replace("\r", "␍")
            cache[i] = t if t.strip() else repr(t)
        return cache[i]

    t = load_heads()
    rows = t.to_pylist()

    def tokens(r: dict, name: str) -> str:
        return grouped([dec(i) for i in r[f"{name}_ids"] if i >= 0][:SHOW])[0]

    kind = kinds()

    (OUT["heads"] / "cards").mkdir(parents=True, exist_ok=True)
    by_layer = collections.defaultdict(list)
    for r in rows:
        layer, h = r["layer"], r["unit"]
        ov = at_depth("heads", layer)
        lines = [f"## layer {layer}, attention head {h}{kind[layer]}",
                 (f"- attention: sink {r['sink']:.2f}, previous token {r['prev']:.2f}, self {r['self']:.2f}, "
                  f"induction {r['induction']:.2f}, duplicate {r['duplicate']:.2f}"),
                 f"- {'OV·R' if ov == 'ov_R' else 'OV·S'}, copying score {r[f'{ov}_copy']:+.2f}",
                 f"  - copies most: {tokens(r, ov)}",
                 f"  - suppresses most: {tokens(r, f'{ov}_neg')}",
                 f"- QK·S: {tokens(r, 'qk_S')}",
                 f"- drivers as the query: {tokens(r, 'drivers')}",
                 f"- drivers as the key: {tokens(r, 'keys')}",
                 *context_lines(r["contexts"])]
        by_layer[layer].append({"layer": layer, "unit": h, "card": "\n".join(lines)})
    for layer, cs in by_layer.items():
        with open(OUT["heads"] / "cards" / f"L{layer:02d}.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cs)
    print(f"{time.strftime('%H:%M:%S')} {len(rows)} head cards -> {OUT['heads'] / 'cards'}")


def expert_cards() -> None:
    """A sparse model's expert cards: its router read (as an MLP neuron's input read at its depth), its mean map's OV read
    (as a head's), its drivers of output and of routing, and its first top contexts."""
    tok = tokenizer()
    cache = {}

    def dec(i: int) -> str:
        if i not in cache:
            t = tok.decode([i], skip_special_tokens=True).replace("\n", "⏎").replace("\r", "␍")
            cache[i] = t if t.strip() else repr(t)
        return cache[i]

    def tokens(r: dict, name: str) -> str:
        return grouped([dec(i) for i in r[f"{name}_ids"] if i >= 0][:SHOW])[0]

    rows = load_experts().to_pylist()
    (OUT["experts"] / "cards").mkdir(parents=True, exist_ok=True)
    by_layer = collections.defaultdict(list)
    for r in rows:
        layer, e = r["layer"], r["unit"]
        router, ov = ROUTER[at_depth("in", layer)], at_depth("heads", layer)
        lines = [f"## layer {layer}, expert {e}"]
        if r["routed"] == 0:
            lines.append("- never routed to in the corpus: only its weights are read")
        lines += [f"- {READ[router]}: {tokens(r, router)}",
                  f"- {'OV·R' if ov == 'ov_R' else 'OV·S'}, copying score {r[f'{ov}_copy']:+.2f}",
                  f"  - copies most: {tokens(r, ov)}",
                  f"  - suppresses most: {tokens(r, f'{ov}_neg')}"]
        if r["routed"] > 0:
            lines += [f"- drivers of its output: {tokens(r, 'drivers')}",
                      f"- drivers of its routing: {tokens(r, 'routes')}", *context_lines(r["contexts"])]
        by_layer[layer].append({"layer": layer, "unit": e, "card": "\n".join(lines)})
    for layer, cs in by_layer.items():
        with open(OUT["experts"] / "cards" / f"L{layer:02d}.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cs)
    print(f"{time.strftime('%H:%M:%S')} {len(rows)} expert cards -> {OUT['experts'] / 'cards'}")


def cards(args) -> None:
    system_prompt(args.side)  # refuses a model without a plan or a prompt
    if args.side == "heads":
        head_cards()
        return
    if args.side == "experts":
        expert_cards()
        return
    (OUT[args.side] / "cards").mkdir(parents=True, exist_ok=True)
    work = {"mlp": partial(cards_layer, flipped=args.flipped), "ov": cards_ov_layer, "qk": cards_qk_layer,
            "k": partial(cards_kq_layer, side="k"), "q": partial(cards_kq_layer, side="q")}[args.side]
    layers = unit_layers(args.side)
    with Pool(args.workers) as pool:
        for layer in pool.imap_unordered(work, layers):
            print(f"{time.strftime('%H:%M:%S')} L{layer:02d} cards", flush=True)


# The API side.

def client():
    import anthropic

    key = os.environ.get("ANTHROPIC_API_KEY")
    path = Path.home() / ".config" / "anthropic" / "api_key"
    if not key and path.exists():
        key = path.read_text().strip()
    if not key:
        raise SystemExit("no API key: set ANTHROPIC_API_KEY or put it in ~/.config/anthropic/api_key")
    return anthropic.Anthropic(api_key=key)


def load_state(side: str) -> dict:
    p = OUT[side] / "state.json"
    return json.loads(p.read_text()) if p.exists() else {"batches": {}}


def save_state(side: str, s: dict) -> None:
    (OUT[side] / "state.json").write_text(json.dumps(s, indent=1))


def chunks(side: str) -> dict:
    """custom_id -> [(layer, unit, card)], ``PER_REQUEST`` cards in layer order."""
    out, k = {}, PER_REQUEST[side]
    for path in sorted((OUT[side] / "cards").glob("L*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        for i in range(0, len(rows), k):
            part = rows[i:i + k]
            out[f"L{part[0]['layer']:02d}_{i // k:04d}"] = [(r["layer"], r["unit"], r["card"]) for r in part]
    return out


def part_of(allc: dict, cid: str) -> list:
    """A request's cards: a chunk's (``L13_0494``), or one card of it (``L13_0494_3``, a retry card by card)."""
    if cid in allc:
        return allc[cid]
    chunk, k = cid.rsplit("_", 1)
    return [allc[chunk][int(k)]]


def _side_signs(side: str) -> tuple:
    if side == "mlp":
        return geometry.signs(MODEL)
    return (1, -1) if side in SITE else (None,)


def request(side: str, cid: str, part: list, system: str, thinking: str) -> dict:
    extra = {} if thinking == "on" else {"thinking": {"type": "disabled"}}  # allowed at effort high or below
    n = len(part)
    P_mlp = geometry.n_poles(MODEL)
    what = {"mlp": f"{n} MLP neuron{'s' * (n > 1)}, {P_mlp * n} pole{'s' * (P_mlp * n > 1)}", "heads": f"{n} head{'s' * (n > 1)}",
            "ov": f"{n} OV neuron{'s' * (n > 1)}, {2 * n} poles",
            "qk": f"{n} QK neuron{'s' * (n > 1)}, {2 * n} poles",
            "k": f"{n} K neuron{'s' * (n > 1)}, {2 * n} poles",
            "q": f"{n} Q neuron{'s' * (n > 1)}, {2 * n} poles",
            "experts": f"{n} expert{'s' * (n > 1)}"}[side]
    return {"custom_id": cid, "params": {
        "model": LABELLER, "max_tokens": MAX_TOKENS, "output_config": {"effort": "low"}, **extra,
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": f"Evidence cards ({what}):\n\n" + "\n\n".join(c for _, _, c in part)}]}}


def cost(usage: dict, price: dict = PRICE) -> float:
    return (usage.get("input_tokens", 0) * price["input"] + usage.get("output_tokens", 0) * price["output"]
            + usage.get("cache_read_input_tokens", 0) * price["cache_read"]
            + usage.get("cache_creation_input_tokens", 0) * price["cache_write"]) / 1e6


def parse(side: str, text: str, part: list):
    """The request's labels, one per pole or head, or None if any is missing."""
    signs = _side_signs(side)
    want = ({(layer, n, s) for layer, n, _ in part for s in signs} if side in SITE
            else {(layer, h) for layer, h, _ in part})
    fields, got = FIELDS[side], {}
    for line in text.splitlines():  # the id, then each field's label and confidence, tab-separated
        cells = [c.strip() for c in line.strip().strip("`").split("\t")]
        if len(cells) == 1 and " | " in line:  # a table's pipes for tabs (a label's own | has no spaces: Sizz|ille)
            cells = [c.strip() for c in line.strip().strip("`|").split(" | ")]
        if len(cells) == 2 + 2 * len(fields):  # the id split over two fields (L3, h8)
            cells = [" ".join(cells[:2])] + cells[2:]
        elif len(cells) != 1 + 2 * len(fields) and len(cells) > 1:  # other separators beside the labels' confidences
            parts = CONF.split("\t".join(cells[1:]))
            if len(parts) == 1 + 2 * len(fields) and not parts[-1].strip():
                cells = cells[:1] + [x.strip() for x in parts[:-1]]
        if len(cells) != 1 + 2 * len(fields) and (f := FIELDED[side].search(line)):
            cells = [line[:f.start()].strip(" \t|:`").lstrip("-→• ")] + [x.strip() for x in f.groups()]
        m = ID[side].match(cells[0])
        if len(cells) != 1 + 2 * len(fields):
            continue
        if m:
            key = (int(m[1]), int(m[2]), 1 if m[3] == "+" else -1) if side in SITE else (int(m[1]), int(m[2]))
        elif side not in SITE and len(want) == 1 and re.match(r"^(?:L|layer )\d+\b", cells[0]):
            key = next(iter(want))  # a one-unit request whose id lost its unit number (L18): only one unit it can be
        else:
            continue
        rec = dict(zip(("layer", "unit", "pole") if side in SITE else KEYS[side], key))
        for i, k in enumerate(fields):
            rec[k] = LEAD.sub("", cells[1 + 2 * i])
            try:
                rec[f"{k}_conf"] = float(cells[2 + 2 * i])
            except ValueError:
                rec[f"{k}_conf"] = float("nan")
        got[key] = rec
    return [got[k] for k in sorted(want)] if want <= set(got) else None


def usage_of(message) -> dict:
    return {k: v for k, v in message.usage.model_dump().items() if isinstance(v, int)}


def text_of(message) -> str:
    return "".join(x.text for x in message.content if x.type == "text")


def wait(c, batch_id: str) -> None:
    while c.messages.batches.retrieve(batch_id).processing_status != "ended":
        time.sleep(60)


def extent(allc: dict, ids) -> dict:
    """Requests, cards and card characters among ``ids``: what a run's cost scales with."""
    parts = [allc[i] for i in ids]
    return {"requests": len(parts), "cards": sum(len(p) for p in parts), "chars": sum(len(c) for p in parts for _, _, c in p)}


def projected(p: dict, whole: dict) -> float:
    """A full run's cost from a pilot: its input tokens per card character, output tokens per card and cached prompt
    per request, scaled to ``whole`` (``extent``), which may be another model's: one pilot prices every model."""
    u, n = p["usage"], p["size"]
    return cost({"input_tokens": u.get("input_tokens", 0) / n["chars"] * whole["chars"],
                 "output_tokens": u.get("output_tokens", 0) / n["cards"] * whole["cards"],
                 "cache_read_input_tokens": (u.get("cache_read_input_tokens", 0) + u.get("cache_creation_input_tokens", 0))
                                            / n["requests"] * whole["requests"]})


def latest_pilot(side: str, thinking: str) -> tuple[str, dict] | None:
    """This model's pilot at this thinking setting, else the newest of its family's, else the newest of any model's. A
    pilot checks the prompt and the parse and prices the run; one a family does that for the family (Olmicro's five
    sizes priced from two pilots within 1% of what they cost), so a family's other models need none."""
    own = load_state(side).get(f"pilot_{thinking}")
    if own and "size" in own:
        return NAME, own

    def family(name: str) -> str | None:
        try:
            return registry.family(name)
        except ValueError:
            return None

    found = []
    for path in (DATA / "labels").glob(f"*/{FOLDER[side]}/state.json"):
        p = json.loads(path.read_text()).get(f"pilot_{thinking}")
        if p and "size" in p:
            name = path.parent.parent.name
            found.append((family(name) == family(NAME), path.stat().st_mtime, name, p))
    return max(found)[2:] if found else None


def pilot(args) -> None:
    side = args.side
    c, system, allc = client(), system_prompt(side), chunks(side)
    pick = random.Random(1031).sample(sorted(allc), min(args.n, len(allc)))
    b = c.messages.batches.create(requests=[request(side, cid, allc[cid], system, args.thinking) for cid in pick])
    print("pilot batch", b.id, flush=True)
    wait(c, b.id)
    use, ok, refused, n = collections.Counter(), 0, 0, 0
    for r in c.messages.batches.results(b.id):
        n += 1
        if r.result.type == "succeeded":
            use.update(usage_of(r.result.message))
            ok += parse(side, text_of(r.result.message), allc[r.custom_id]) is not None
            refused += r.result.message.stop_reason == "refusal"
    s = load_state(side)  # another pilot may have saved meanwhile
    p = {"batch": b.id, "requests": n, "parsed": ok, "refused": refused, "usage": dict(use), "spent": cost(use),
         "size": extent(allc, pick)}
    s[f"pilot_{args.thinking}"] = p | {"projected_total": projected(p, extent(allc, allc)), "requests_total": len(allc)}
    save_state(side, s)
    print(json.dumps(s[f"pilot_{args.thinking}"], indent=1))


def submit(args) -> None:
    side = args.side
    s = load_state(side)
    c, system, allc = client(), system_prompt(side), chunks(side)
    found = latest_pilot(side, args.thinking)
    if not found:
        raise SystemExit(f"refusing: no pilot at --thinking {args.thinking} for {side}, of this model or another")
    source, p = found
    cost_here = projected(p, extent(allc, allc))
    answered = p["requests"] - p.get("refused", 0)  # a refusal is the API's, not the format's: retry splits it card by card
    print(f"pilot of {source}: parsed {p['parsed']}/{answered} answered ({p.get('refused', 0)} refused); this model's run "
          f"projects ${cost_here:.2f}", flush=True)
    if cost_here > args.cap or p["parsed"] < 0.9 * answered:
        raise SystemExit(f"refusing: the projection is over ${args.cap} or the pilot parsed under 90% of its answers")
    sent = {x for b in s["batches"].values() for x in b["ids"]}
    send(c, side, s, (request(side, cid, allc[cid], system, args.thinking) for cid in allc if cid not in sent),
         thinking=args.thinking)


def send(c, side: str, s: dict, requests, **info) -> None:
    """``requests`` (an iterable) to the Batch API in batches under its limits, each recorded in ``state.json`` with
    ``info`` as it is created."""
    batch, size = [], 0
    for rq in itertools.chain(requests, [None]):
        n = 0 if rq is None else len(json.dumps(rq, ensure_ascii=False).encode())
        if batch and (rq is None or len(batch) >= MAX_REQUESTS or size + n > MAX_BYTES):
            b = c.messages.batches.create(requests=batch)
            s["batches"][b.id] = {"ids": [r["custom_id"] for r in batch], "collected": False} | info
            save_state(side, s)
            print(f"{time.strftime('%H:%M:%S')} submitted {b.id}: {len(batch)} requests", flush=True)
            batch, size = [], 0
        if rq is not None:
            batch.append(rq)
            size += n


def status(args) -> None:
    s, c = load_state(args.side), client()
    for i, info in s["batches"].items():
        b = c.messages.batches.retrieve(i)
        print(i, b.processing_status, vars(b.request_counts), "collected" if info["collected"] else "")
    print(f"spent (collected): ${s.get('spent', 0):.2f}")


def collect(args) -> None:
    side = args.side
    s, c, allc = load_state(side), client(), chunks(side)
    (OUT[side] / "labels").mkdir(exist_ok=True)
    fails, refused = set(s.get("failed", [])), set(s.get("refused", []))
    for i, info in s["batches"].items():
        if info["collected"] or c.messages.batches.retrieve(i).processing_status != "ended":
            continue
        out = collections.defaultdict(list)
        for r in c.messages.batches.results(i):
            if r.result.type != "succeeded":
                fails.add(r.custom_id)
                continue
            s["spent"] = s.get("spent", 0) + cost(usage_of(r.result.message))
            labs = parse(side, text_of(r.result.message), part_of(allc, r.custom_id))
            if labs is None:
                fails.add(r.custom_id)
                if r.result.message.stop_reason == "refusal":
                    refused.add(r.custom_id)
            else:
                fails.discard(r.custom_id)
                refused.discard(r.custom_id)
                out[labs[0]["layer"]] += labs
        for layer, labs in out.items():
            with open(OUT[side] / "labels" / f"L{layer:02d}.jsonl", "a", encoding="utf-8") as fh:
                fh.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in labs)
        info["collected"], s["failed"], s["refused"] = True, sorted(fails), sorted(refused)
        save_state(side, s)
        print(f"{time.strftime('%H:%M:%S')} collected {i}", flush=True)
    print(f"{len(fails)} requests failed or unparsed; spent ${s.get('spent', 0):.2f}")


def retry(args) -> None:
    side = args.side
    s, c, system, allc = load_state(side), client(), system_prompt(side), chunks(side)
    sent = collections.Counter(x for b in s["batches"].values() for x in b["ids"])
    # a refused chunk goes card by card at once (a refusal never passes as it was), and any chunk that failed twice (one
    # card's slip sinks ten)
    refused = set(s.get("refused", []))
    ids = [y for x in s.get("failed", [])
           for y in ([f"{x}_{k}" for k in range(len(allc[x]))] if x in allc and (sent[x] >= 2 or x in refused) else [x])]
    if ids:
        send(c, side, s, (request(side, cid, part_of(allc, cid), system, args.thinking) for cid in ids),
             thinking=args.thinking, retry=True)
        split = set(s["failed"]) - set(ids)
        s["failed"] = sorted(set(s["failed"]) - split)  # a split chunk's cards stand for it now
        s["refused"] = sorted(set(s.get("refused", [])) - split)
        save_state(side, s)
        print(f"retried {len(ids)} requests", f"({len(split)} chunks card by card)" if split else "")


def shards(args) -> None:
    """The labels table in catalog row order. A layer whose every unit has a card takes its labels from this run alone;
    one carded in part (``cards --flipped``) lands its new labels on the table already there. A carded pole or head the
    run left without a label gets empty labels and NaN confidences (``state.json`` lists the requests that failed or
    were refused); one neither carded nor in the table is a KeyError."""
    side, fields = args.side, FIELDS[args.side]
    allc = chunks(side)
    unit = (lambda layer, u, p: (layer, u, p)) if side in SITE else (lambda layer, u, p: (layer, u))
    signs = _side_signs(side)
    carded = {unit(layer, u, p) for part in allc.values() for layer, u, _ in part for p in signs}
    got = {}
    for path in sorted((OUT[side] / "labels").glob("L*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                o = json.loads(line)
                got[(o["layer"], o["unit"], o["pole"]) if side in SITE else (o["layer"], o["unit"])] = o

    def blank(key) -> dict:
        names = ("layer", "unit", "pole") if side in SITE else KEYS[side]
        return dict(zip(names, key)) | {k: "" for k in fields} | {f"{k}_conf": float("nan") for k in fields}
    missing = sorted(carded - set(got))
    got |= {k: blank(k) for k in missing}

    def columns(rows: list[dict]) -> dict:
        cols = {}
        for k in fields:
            cols[k] = pa.array([r[k] for r in rows])
            cols[f"{k}_conf"] = pa.array([r[f"{k}_conf"] for r in rows], pa.float32())
        cols["labelled_on"] = pa.array([NAME] * len(rows))
        return cols
    if side in SITE:
        layers = {k[0] for k in carded}
        if side in ("ov", "k", "q"):
            layers |= {int(p.stem[1:]) for p in (OUT[side] / "cards").glob("L*.jsonl")}
        for layer in sorted(layers):
            path = neuron_table("labels", layer, site=SITE[side])
            here = {k: v for k, v in got.items() if k[0] == layer and k in carded}
            have = {(r["layer"], r["unit"], r["pole"]): r for r in pq.read_table(path).to_pylist()} if path.exists() else {}
            if side == "ov":
                f = ov_neurons.width(MODEL, layer)
            elif side in ("k", "q"):
                f = kq_neurons.width(MODEL, side, layer)
            else:
                f = max(n for _, n, _ in (have.keys() | here.keys())) + 1
            if len(here) < len(signs) * f:  # carded in part: the rest stay as they were
                here = have | here
            if side in ("ov", "k", "q") and len(here) < len(signs) * f:
                # Dead synthetic OV/K/Q channels (live == False) were skipped at card time: fill with blank rows.
                rpath = neuron_table("reads", layer, site=SITE[side])
                if rpath.exists():
                    live = pq.read_table(rpath, columns=["live"]).column(0).to_pylist()
                    for n in range(f):
                        if not live[n]:
                            for s in signs:
                                here.setdefault((layer, n, s), blank((layer, n, s)))
            rows = [here[(layer, n, s)] for s in signs for n in range(f)]
            write(neuron_keys(layer, f, site=SITE[side]) | columns(rows), path)
    elif side == "heads":
        hk = head_keys()
        grid = geometry.head_grid(MODEL).flatten().tolist()
        rows = [got[(l, u)] if ok else blank((l, u))
                for l, u, ok in zip(hk["layer"].to_pylist(), hk["unit"].to_pylist(), grid)]
        write_heads(hk | columns(rows), head_table("labels"))
    else:
        rkeys = pq.read_table(expert_table("reads"), columns=["layer", "unit"])
        elayers = sorted(set(rkeys.column("layer").to_pylist()))
        n_exp = max(rkeys.column("unit").to_pylist()) + 1
        ek = expert_keys(elayers, n_exp)
        rows = [got[(l, u)] for l, u in zip(ek["layer"].to_pylist(), ek["unit"].to_pylist())]
        write(ek | columns(rows), expert_table("labels"))
    print(f"{time.strftime('%H:%M:%S')} {side}/labels written" + (f", {len(missing)} without a label" if missing else ""))


def units(path: Path, keys) -> pa.Table:
    """A table's key columns: from this machine's catalog, else from the model's home on the Hub."""
    if path.exists():
        return pq.read_table(path, columns=list(keys))
    _, dataset, rev = registry.homes(MODEL)
    rel = path.relative_to(catalog_dir(MODEL)).as_posix()
    return pq.read_table(f"datasets/{dataset}{'@' + rev if rev else ''}/{NAME}/{rel}", columns=list(keys),
                         filesystem=HfFileSystem())


def inherit(args) -> None:
    """A model's labels tables, its labelled sibling's row for row: post-training keeps every neuron's and head's index,
    and an MLP neuron's activations track its sibling's (Pearson r by layer, median over neurons: 0.81-0.98 for Qwen3's 1.7B
    and 8B bases, 0.90-0.98 for Qwen3.5's 2B base, 0.56-0.93 for OLMo 3's base against its Instruct, 0.75-0.98 for the
    Think line's checkpoints and 0.96-1.00 for the Instruct line's: findings §32), so the sibling's labels describe it.
    Olmo Hybrid's checkpoints take its Instruct DPO's unmeasured, on OLMo 3's and Qwen3.5's numbers.
    ``labelled_on`` names the sibling.
    Independently fitted synthetic ICA bases (fitted ``ov`` layers and non-natural ``k``/``q`` layers) are checkpoint-specific
    and not index-aligned across siblings: they are skipped on mixed architectures (such as Olmo Hybrid's OV layers) and
    refused when all layers of the requested side are synthetic ICA.
    The sibling's tables must be in its local catalog (its ``shards``); this model's unit lists are read from its local
    catalog, else from its home on the Hub (the key columns alone)."""
    sib = plans.sibling(MODEL)
    if sib is None:
        raise SystemExit(f"{MODEL} has no post-trained sibling to inherit labels from")
    side = args.side
    site = SITE.get(side)
    table = head_table if side == "heads" else expert_table
    if site:
        all_layers = unit_layers(side)
        if not all_layers:
            raise SystemExit(f"{MODEL} has no {side} layers to inherit")
        if site == "ov":
            skipped = [l for l in all_layers if ov_neurons.fitted(MODEL, l)]
            layers = [l for l in all_layers if not ov_neurons.fitted(MODEL, l)]
            if skipped and not layers:
                raise SystemExit(
                    f"cannot inherit ov/labels for {MODEL}: all {len(skipped)} OV layer(s) use independently fitted "
                    f"synthetic ICA bases, which are checkpoint-specific and cannot be inherited from {sib}"
                )
            if skipped:
                print(
                    f"{time.strftime('%H:%M:%S')} ov/labels: skipping {len(skipped)} fitted synthetic ICA layer(s) "
                    f"({', '.join(f'L{l}' for l in skipped)}); inheriting {len(layers)} natural gated layer(s) from {sib}"
                )
        elif site in ("k", "q"):
            skipped = [l for l in all_layers if not kq_neurons.natural(MODEL, l)]
            layers = [l for l in all_layers if kq_neurons.natural(MODEL, l)]
            if skipped and not layers:
                raise SystemExit(
                    f"cannot inherit {side}/labels for {MODEL}: all {len(skipped)} {side.upper()} layer(s) use "
                    f"independently fitted synthetic ICA bases, which are checkpoint-specific and cannot be inherited "
                    f"from {sib}"
                )
            if skipped:
                print(
                    f"{time.strftime('%H:%M:%S')} {side}/labels: skipping {len(skipped)} fitted synthetic ICA layer(s) "
                    f"({', '.join(f'L{l}' for l in skipped)}); inheriting {len(layers)} natural layer(s) from {sib}"
                )
        else:
            layers = all_layers
        pairs = [(neuron_table("labels", layer, sib, site), neuron_table("labels", layer, site=site))
                 for layer in layers]
    else:
        pairs = [(table("labels", sib), table("labels"))]
    keys = ("site", "layer", "unit", "pole")
    for src, dst in pairs:
        t = pq.read_table(src)
        req_cols = (*keys, "side") if site == "qk" else keys
        mine = units(neuron_table("acts", int(t.column("layer")[0].as_py()), site=site) if site else table("reads"), req_cols)
        if site == "qk" and "side" in mine.column_names:
            mine = mine.filter(pc.equal(mine.column("side"), "k"))
        if any(mine.column(k).to_pylist() != t.column(k).to_pylist() for k in keys):
            raise SystemExit(f"{src} and {MODEL}'s catalog list different units")
        if t.column("labelled_on")[0].as_py() != registry.stem(sib):
            raise SystemExit(f"{src} is not {sib}'s own labels")
        write({c: t.column(c) for c in t.column_names}, dst)
    print(f"{time.strftime('%H:%M:%S')} {side}/labels from {sib}: {len(pairs)} tables")


# The blind check of the head and expert labels.

SCORE_SYSTEM = {
    "heads": """You test descriptions of attention heads in a language model against text. Each context shows \
a position where some head's output was large: the query token in ⟦ ⟧, where the context ends, and the token that \
head attended to most in ⟪ ⟫ (when it attended to the query itself, only ⟦ ⟧ is shown). Given one head's description, say for each context \
how likely it is that this head produced it: some of the contexts are this head's, the others another head's. \
Reply with one JSON line and nothing else: {"p": [p1, ..., pn]}, a probability from 0 to 1 per context, in order.""",
    "experts": """You test descriptions of the experts of a mixture-of-experts layer in a language model against \
text. Each context shows a position where some expert's output was large: its token in ⟦ ⟧, where the context ends. \
Given one expert's description, say for each context how likely it is that this expert produced it: some of the \
contexts are this expert's, the others another expert's. Reply with one JSON line and nothing else: \
{"p": [p1, ..., pn]}, a probability from 0 to 1 per context, in order."""}

JUDGE_SYSTEM = {
    "heads": """You match descriptions of attention heads to what the heads write. You see the tokens a head's \
output most promotes when it fires in real text (each token's score compared with the other heads of its layer), \
and four descriptions of what a head writes, A to D. Exactly one describes this head. Reply with one JSON line and \
nothing else: {"pick": "A"} (or B, C, D).""",
    "experts": """You match descriptions of the experts of a mixture-of-experts layer to what the experts write. You \
see the tokens an expert's output most promotes when it fires in real text (each token's score compared with the other \
experts of its layer), and four descriptions of what an expert writes, A to D. Exactly one describes this expert. \
Reply with one JSON line and nothing else: {"pick": "A"} (or B, C, D)."""}

# What the check reads of each side: the unit's name and ID, its tables, the label shown beside `fires` and how, and
# the in-context output read the judge sees (``heads/firings``' ``attn_R_z``; ``experts/firings``' ``write_R_z``, its own
# output's), neither on the card.
CHECKED = {
    "heads": {"unit": "head", "id": lambda r: geometry.head_id(MODEL, r["layer"], r["unit"]), "load": load_heads, "table": head_table, "second": ("attends", "It attends to"),
              "written": "attn_R_z"},
    "experts": {"unit": "expert", "id": lambda r: geometry.expert_id(r["layer"], r["unit"]), "load": load_experts, "table": expert_table,
                "second": ("routed", "The router chooses it for"), "written": "write_R_z"},
}


def check(args) -> None:
    side = args.side
    c_ = CHECKED[side]
    unit, key = c_["unit"], KEYS[side]
    path = lambda ext: SUMMARY / f"labels_{side}_{NAME}.{ext}"
    if args.summary_only:  # the saved per-unit scores, summarized again
        result = json.loads(path("json").read_text())
        lines = summarize(side, result[side], result)
        path("json").write_text(json.dumps(result, indent=1))
        path("md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    if not BANDS:
        raise SystemExit(f"{MODEL} has no reading plan (plans.PLANS), so no depth bands to check by")
    lab = {tuple(r[k] for k in key): r for r in pq.read_table(c_["table"]("labels")).to_pylist()}
    written = c_["written"]
    # a unit the check can test: labelled, with CHECK_SHOWN held-out firings and an in-context output read (an expert
    # the router seldom chooses may have neither)
    rows = [r for r in c_["load"]().to_pylist()
            if lab.get(tuple(r[k] for k in key), {}).get("fires")
            and sum(d >= 0 for d in r["top_doc"][N_CONTEXTS:HELD_OUT]) >= CHECK_SHOWN and r[f"{written}_ids"][0] >= 0]
    tok = tokenizer()
    docs = doc_tokens(torch_load(acts_path())) if acts_path().exists() else corpus_doc_tokens()
    rng = random.Random(1030)
    by_band = {b: [r for r in rows if b[0] <= r["layer"] <= b[1]] for b in BANDS}
    second, second_line = c_["second"]
    reqs, meta = [], {}
    for b, pool in by_band.items():
        if len(pool) < 4:
            continue
        for r in rng.sample(pool, min(CHECK_PER_BAND, len(pool))):
            other, third = rng.sample([x for x in pool if x is not r], 2)
            ctx = []
            for src, truth in ((r, 1), (other, 0)):
                held = [j for j in range(N_CONTEXTS, min(HELD_OUT, len(src["top_doc"]))) if src["top_doc"][j] >= 0]
                for j in rng.sample(held, CHECK_SHOWN):
                    at = src["src_pos"][j] if "src_pos" in src else None
                    ctx.append((context(tok, docs[src["top_doc"][j]], src["top_pos"][j], at, after=0), truth))
            rng.shuffle(ctx)
            uid = c_["id"](r)
            own = lab[tuple(r[k] for k in key)]
            text = "\n".join(f"{i + 1}. {c}" for i, (c, _) in enumerate(ctx))
            for arm, desc in (("own", own), ("control", lab[tuple(third[k] for k in key)])):
                reqs.append({"custom_id": f"fire_{arm}_{uid}", "params": {
                    "model": SCORER, "max_tokens": 2000, "system": SCORE_SYSTEM[side],
                    "messages": [{"role": "user", "content": f"The {unit} fires: {desc['fires']}\n{second_line}: "
                                  f"{desc[second]}\n\nContexts:\n{text}"}]}})
            options = [r] + rng.sample([x for x in pool if x is not r], 3)
            rng.shuffle(options)
            answer = "ABCD"[options.index(r)]
            top = " | ".join(r[f"{written}_str"].split(" | ")[:8])
            more = " | ".join(tok.decode([i]).replace("\n", "⏎") for i in r[f"{written}_ids"][8:24] if i >= 0)
            reqs.append({"custom_id": f"write_{uid}", "params": {
                "model": SCORER, "max_tokens": 2000, "system": JUDGE_SYSTEM[side],
                "messages": [{"role": "user", "content": f"What the {unit}'s output promotes: {top} ‖ {more}\n\n"
                              + "\n".join(f"{k}. {lab[tuple(o[x] for x in key)]['writes']}"
                                          for k, o in zip("ABCD", options))}]}})
            meta[uid] = {"band": f"L{b[0]}-L{b[1]}", "truth": [t for _, t in ctx], "answer": answer,
                         "conf": {k: own[f"{k}_conf"] for k in FIELDS[side]}}
    c = client()
    batch = c.messages.batches.create(requests=reqs)
    print(f"check batch {batch.id}: {len(reqs)} requests", flush=True)
    wait(c, batch.id)
    got = {}
    for res in c.messages.batches.results(batch.id):
        if res.result.type == "succeeded":
            m = re.search(r"\{.*\}", text_of(res.result.message), re.DOTALL)
            try:
                got[res.custom_id] = json.loads(m[0]) if m else None
            except json.JSONDecodeError:
                got[res.custom_id] = None
    per = {}
    for uid, mt in meta.items():
        out = {"band": mt["band"]}
        for arm in ("own", "control"):
            p = (got.get(f"fire_{arm}_{uid}") or {}).get("p")
            if isinstance(p, list) and len(p) == len(mt["truth"]):
                out[arm] = auroc([float(x) for x in p], mt["truth"])
        pick = (got.get(f"write_{uid}") or {}).get("pick")
        if pick in tuple("ABCD"):
            out["writes"] = float(pick == mt["answer"])
        out["conf"] = mt["conf"]
        per[uid] = out
    result = {side: per, "batch": batch.id, "scorer": SCORER, "per_band": CHECK_PER_BAND, "shown": CHECK_SHOWN}
    lines = summarize(side, per, result)
    path("json").write_text(json.dumps(result, indent=1))
    path("md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def boot(xs: list[float], n: int = 2000) -> tuple[float, float]:
    rng = random.Random(0)
    ms = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


from neuron_lens.data.stats import auroc


CARD = {  # what the summary says each side's labels and cards hold
    "heads": ("`fires` (where its output is large), `attends` (what it attends to there) and `writes` (what its output "
              "promotes), each with a confidence 0-1. The cards show the head's pattern scores, one OV read "
              "for its depth, its QK·S read and its drivers as query and key (24 tokens each), and its first 5 top "
              "contexts; nothing about its other top firings."),
    "experts": ("`fires` (where its output is large), `routed` (what the router chooses it for) and `writes` (what its "
                "output promotes), each with a confidence 0-1. The cards show its router read, its mean map's "
                "OV read, its drivers of output and of routing (24 tokens each), and its first 5 top contexts; nothing "
                "about its other top firings."),
}


def summarize(side: str, per: dict, result: dict) -> list[str]:
    """The card's section on a side's labels, from the check, by depth band (``plans.depth_bands``). The judge picks one
    `writes` label of four, so its AUROC for the unit's own label against the three others is 1 when it picks it and
    1/3 when it picks another (the own label loses to that one and ties the other two): chance is 0.5."""
    c_ = CHECKED[side]
    unit, second, written = c_["unit"], c_["second"][0], c_["written"]
    roles = plans.depth_bands(MODEL)
    layer_of = lambda uid: int(re.match(r"L(\d+)", uid)[1])
    band_of = lambda uid: next(f"{r} L{lo}-L{hi}" for r, (lo, hi) in roles.items() if lo <= layer_of(uid) <= hi)
    for uid, v in per.items():
        v["band"] = band_of(uid)
        if "writes" in v:
            v["writes_auroc"] = 1.0 if v["writes"] else 1 / 3

    def stat(key, band=None):
        xs = [v[key] for v in per.values() if key in v and (band is None or v["band"] == band)]
        return (sum(xs) / len(xs), *boot(xs)) if xs else (float("nan"),) * 3
    own, ctl, wr = stat("own"), stat("control"), stat("writes_auroc")
    result["summary"] = {"firing": own, "control": ctl, "writes_auroc": wr, "writes_picked": stat("writes"),
                         "bands": {b: {k: stat(k, b)[0] for k in ("own", "control", "writes_auroc")}
                                   for b in dict.fromkeys(band_of(uid) for uid in sorted(per, key=layer_of))}}
    lines = [f"Every {unit} described by Claude Haiku 5.5 from its card (batch API, effort low, no thinking): {CARD[side]}",
             f"The prompt is `scripts/prompts/{FOLDER[side]}.md`"
             + (f" with `scripts/prompts/{NAME}/{FOLDER[side]}.md`" if PROMPT[side].exists() else "") + " on GitHub.", "",
             f"**Checked blind** on {len(per)} random {side}, {result['per_band']} a band, by Claude Sonnet 5.5:", "",
             (f"- **Firing:** given {'a' if unit == 'head' else 'an'} {unit}'s `fires` and `{second}` labels and "
              f"{2 * result['shown']} contexts, {result['shown']} of its held-out top firings (ranks 6-24) and "
              f"{result['shown']} of another {unit} of its band, the scorer separates them at AUROC {own[0]:.2f} "
              f"[{own[1]:.2f}, {own[2]:.2f}]; a third {unit}'s labels on the same contexts score {ctl[0]:.2f}."),
             (f"- **Writes:** given what the {unit}'s firings actually promote in context (`{written}`, not on the card), "
              f"a judge picks the {unit}'s `writes` label among four from its band: AUROC {wr[0]:.2f} [{wr[1]:.2f}, "
              f"{wr[2]:.2f}] for its own label against the other three (chance 0.5)."), "",
             "| band | firing AUROC | control | writes AUROC |", "|---|---|---|---|"]
    for b, v in result["summary"]["bands"].items():
        lines.append(f"| {b} | {v['own']:.2f} | {v['control']:.2f} | {v['writes_auroc']:.2f} |")
    return lines


def torch_load(path):
    import torch
    return torch.load(path, weights_only=False, map_location="cpu", mmap=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("cards", "pilot", "submit", "status", "collect", "retry", "shards", "inherit", "check"))
    ap.add_argument("--summary-only", action="store_true", help="check: re-summarize the saved check, no batch")
    ap.add_argument("--side", choices=tuple(FOLDER), default="mlp")
    ap.add_argument("--thinking", choices=("on", "off"), default="off")
    ap.add_argument("--n", type=int, default=60, help="pilot requests")
    ap.add_argument("--cap", type=float, default=90.0, help="most the projected full run may cost, dollars")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--flipped", action="store_true", help="cards: only the MLP neurons with a pole on SiLU's negative lobe")
    args = ap.parse_args()
    if args.what == "check" and args.side not in CHECKED:
        raise SystemExit("check tests --side heads or --side experts (the MLP and OV neurons' labels: "
                         "scripts/checks/relabel_check.py)")
    OUT[args.side].mkdir(parents=True, exist_ok=True)
    {"cards": cards, "pilot": pilot, "submit": submit, "status": status, "collect": collect,
     "retry": retry, "shards": shards, "inherit": inherit, "check": check}[args.what](args)


if __name__ == "__main__":
    main()
