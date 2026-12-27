"""Are a model's new labels better than its earlier ones (findings §13)?

Blind, on ``PER_MODEL`` random firing poles with at least ``HELD_OUT`` firings, as ``10_labels.py check`` tests the head
labels: a scorer (Claude Sonnet) sees a pole's ``fires`` label and 8 contexts, 4 of its held-out firings (ranks 6-24, off
every card) and 4 of another such pole of its layer, shuffled, ending at the marked token, and gives each the probability
that it is the described pole's. AUROC per pole for each label on the same contexts: the pole's own (this machine's
catalog) and the label of a third pole of the layer as a control. ``--earlier`` scores an earlier labelling's parsed
labels (``10_labels.py``'s ``data/labels/<model>/<side>/`` JSON lines, kept under another name) as an ``old`` arm on the
same contexts; scores saved with one (the 2.x release's labels, no longer hosted) still summarize. ``--side ov`` tests
a gated mixer's OV neurons (``ov_neurons/``) the same way, from its ``fires`` label with its ``attends``
where it has one (what it reads at other positions is part of where it fires; an earlier labelling folded it into
``fires``).

- ``--poles flipped``: the poles on SiLU's negative lobe (``acts``' ``neg_lobe`` past a half), whose first labels were
  written from their ``â ± b̂`` reads and which ``10_labels.py cards --flipped`` labelled again from the up-row reads
  (findings §7), into ``data/summary/relabel_check_<model>.json``;
- ``--poles all``: any firing pole, for a run of every pole (the lean card of §13), into
  ``data/summary/label_check_<model>.json`` (OV neurons': ``label_check_ov_<model>.json``).

    python scripts/checks/relabel_check.py --poles all     # after 10_labels.py shards
    python scripts/checks/relabel_check.py --side ov       # Qwen3.5's OV neurons
    python scripts/checks/relabel_check.py --side ov --earlier data/labels/qwen3.5-9b/ov_neurons/labels_two_fields
"""
import argparse
import importlib.util
import json
import math
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

from neuron_lens.models import arch
from neuron_lens.data.catalog import HELD_OUT, MODEL, N_CONTEXTS, context, documents, neuron_table, tokenizer
from neuron_lens.paths import SUMMARY

spec = importlib.util.spec_from_file_location("labels", Path(__file__).resolve().parent.parent / "pipeline" / "labels.py")
labels = importlib.util.module_from_spec(spec)
spec.loader.exec_module(labels)

PER_MODEL = 150
SHOWN = 4
UNIT = {"mlp": "neuron", "ov": "OV neuron"}  # what the scorer's prompt calls a unit
SYSTEM = """You test descriptions of {u}s in a language model against text. Each context shows a position where some \
{u}'s activation was large: the token in ⟦ ⟧, where the context ends. Given one {u}'s description, say for each context \
how likely it is that this {u} produced it: some of the contexts are this {u}'s, the others another {u}'s. \
Reply with one JSON line and nothing else: {{"p": [p1, ..., pn]}}, a probability from 0 to 1 per context, in order."""


def firing_poles(flipped: bool, site: str) -> dict[int, list[dict]]:
    """Per layer, the poles (only the flipped ones, with ``flipped``) that fire with enough held-out firings to show."""
    out = {}
    for l in range(labels.LAYERS):
        path = neuron_table("acts", l, site=site)
        if not path.exists():  # a layer without this site's units
            continue
        schema_names = set(pq.read_schema(path).names)
        want = ["layer", "unit", "pole", "act_top", "top_doc", "top_pos", "top_val"]
        if "neg_lobe" in schema_names:
            want.append("neg_lobe")
        t = pq.read_table(path, columns=want)
        lobe = ([0.0 if (x is None or math.isnan(x)) else x for x in t.column("neg_lobe").to_pylist()]
                if "neg_lobe" in schema_names else [0.0] * t.num_rows)
        top = t.column("act_top").to_pylist()
        rows = [t.slice(i, 1).to_pylist()[0] for i, (a, b) in enumerate(zip(lobe, top)) if (a > 0.5 or not flipped) and b >= labels.SILENT]
        rows = [r for r in rows if r["top_val"][HELD_OUT - 1] > 0]
        if len(rows) >= 3:
            out[l] = rows
    return out


def label_table(layer: int, path) -> dict:
    return {(r["unit"], r["pole"]): r for r in pq.read_table(path).to_pylist()}


def earlier_table(layer: int, folder: Path) -> dict:
    """An earlier labelling's parsed labels of a layer, by (unit, pole)."""
    path = folder / f"L{layer:02d}.jsonl"
    return {(r.get("unit", r.get("neuron")), r["pole"]): r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def described(unit: str, desc: dict) -> str:
    return f"The {unit} fires: {desc['fires']}" + (f"\nIt attends to: {desc['attends']}" if desc.get("attends") else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poles", choices=("flipped", "all"), default="all")
    ap.add_argument("--side", choices=("mlp", "ov"), default="mlp", help="MLP neurons or OV neurons")
    ap.add_argument("--summary-only", action="store_true", help="re-summarize the saved per-pole scores, no batch")
    ap.add_argument("--batch", default=None, help="resume this submitted batch (the same poles and contexts) instead of sending one")
    ap.add_argument("--earlier", type=Path, default=None, help="an earlier labelling's parsed labels, scored as the old arm")
    args = ap.parse_args()
    stem, site = labels.NAME, labels.SITE[args.side]
    if args.side == "ov" and args.poles == "flipped":
        raise SystemExit("OV neurons have one run of labels: --side ov takes --poles all")
    out = SUMMARY / (f"relabel_check_{stem}.json" if args.poles == "flipped"
                     else f"label_check_{stem}.json" if args.side == "mlp" else f"label_check_ov_{stem}.json")
    if args.summary_only:
        saved = json.loads(out.read_text())
        saved["summary"] = summarize(saved["poles"])
        out.write_text(json.dumps(saved, indent=1))
        print(stem, len(saved["poles"]), "poles:", json.dumps(saved["summary"]), flush=True)
        return
    by_layer = firing_poles(args.poles == "flipped", site)
    pool = [(l, r) for l, rows in by_layer.items() for r in rows]
    rng = random.Random(1109)
    picks = rng.sample(pool, min(PER_MODEL, len(pool)))
    new = {l: label_table(l, neuron_table("labels", l, site=site)) for l in sorted({l for l, _ in picks})}
    old = {l: earlier_table(l, args.earlier) for l in new} if args.earlier else {}
    tok, docs = tokenizer(), documents()
    reqs, meta = [], {}
    for l, r in picks:
        other, third = rng.sample([x for x in by_layer[l] if x is not r], 2)
        ctx = []
        for src, truth in ((r, 1), (other, 0)):
            for j in rng.sample(range(N_CONTEXTS, HELD_OUT), SHOWN):
                ctx.append((context(tok, docs[src["top_doc"][j]], src["top_pos"][j], after=0), truth))
        rng.shuffle(ctx)
        pid = f"L{l}_n{r['unit']}_{'p' if r['pole'] > 0 else 'm'}"
        text = "\n".join(f"{i + 1}. {c}" for i, (c, _) in enumerate(ctx))
        key = (r["unit"], r["pole"])
        arms = {"new": new[l][key], "control": new[l][third["unit"], third["pole"]]}
        if key in old.get(l, {}):
            arms["old"] = old[l][key]
        for arm, desc in arms.items():
            if not desc["fires"]:  # a pole the labeller refused: no label to score
                continue
            reqs.append({"custom_id": f"{arm}_{pid}", "params": {
                "model": labels.SCORER, "max_tokens": 2000, "system": SYSTEM.format(u=UNIT[args.side]),
                "messages": [{"role": "user", "content": f"{described(UNIT[args.side], desc)}\n\nContexts:\n{text}"}]}})
        meta[pid] = {"layer": l, "truth": [t for _, t in ctx], "conf": {a: arms[a]["fires_conf"] for a in ("new", "old") if a in arms}}
    c = labels.client()
    batch = c.messages.batches.retrieve(args.batch) if args.batch else c.messages.batches.create(requests=reqs)
    print(f"check batch {batch.id}: {len(reqs)} requests", flush=True)
    labels.wait(c, batch.id)
    got = {}
    for res in c.messages.batches.results(batch.id):
        if res.result.type == "succeeded":
            m = re.search(r"\{.*\}", labels.text_of(res.result.message), re.DOTALL)
            try:
                got[res.custom_id] = json.loads(m[0]) if m else None
            except json.JSONDecodeError:
                got[res.custom_id] = None
    per = {}
    for pid, mt in meta.items():
        per[pid] = {"layer": mt["layer"], "conf": mt["conf"]}
        for arm in ("new", "old", "control"):
            p = (got.get(f"{arm}_{pid}") or {}).get("p")
            if isinstance(p, list) and len(p) == len(mt["truth"]):
                per[pid][arm] = labels.auroc([float(x) for x in p], mt["truth"])
    summary = summarize(per)
    out.write_text(json.dumps({"model": MODEL, "side": args.side, "batch": batch.id, "scorer": labels.SCORER, "poles_from": args.poles,
                               "summary": summary, "poles": per}, indent=1))
    print(stem, len(per), "poles:", json.dumps(summary), flush=True)


def summarize(per: dict) -> dict:
    """Each arm's mean AUROC with its bootstrap interval, the new labels' lead over the old where both exist, and the new
    labels by depth band (``arch.depth_bands``)."""
    both = [v for v in per.values() if "new" in v and "old" in v]
    stat = lambda xs: (sum(xs) / len(xs), *labels.boot(xs))
    summary = {arm: stat(xs) for arm in ("new", "old", "control") if (xs := [v[arm] for v in per.values() if arm in v])}
    if both:
        summary["new_minus_old"] = stat([v["new"] - v["old"] for v in both])
        summary["fires_conf"] = {arm: sum(v["conf"][arm] for v in both) / len(both) for arm in ("new", "old")}
    summary["new_by_band"] = {role: stat(xs) for role, (lo, hi) in arch.depth_bands(MODEL).items()
                              if (xs := [v["new"] for v in per.values() if "new" in v and lo <= v["layer"] <= hi])}
    return summary


if __name__ == "__main__":
    main()
