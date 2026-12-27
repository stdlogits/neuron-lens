"""Do a QK neuron's reads retrieve writes of their own sign (findings §34)? The test behind the catalog's pairing of a
QK neuron's key and query sides into two poles (``neuron_lens.qk_neurons``): over each QK neuron's top reads
(its query side's top firings of either sign, the ``--reads`` strongest, one a document), the sign of ``q̂_c`` at the
read against the sign of ``k̂_c`` at each of its three top writers, each weighted by the writer's exact share of the read
(``qk_neurons.read_parts`` and ``writer_shares``, negative shares as 0). A read with ``q̂`` and ``k̂`` of one sign
retrieves that writer's pseudo-value with a plus sign; with opposite signs, its negation. With independent signs a
match comes out at ``P(q̂ > 0) P(k̂ > 0) + P(q̂ < 0) P(k̂ < 0)`` over the documents' positions (the baseline).

Per DeltaNet layer: the share of reads with ``q̂ > 0``, and the share-weighted match over every read, over reads with
``q̂ > 0`` and over reads with ``q̂ < 0``. The reads come from the catalog (``--source catalog``, the default where the
model's ``qk_neurons/acts`` tables are: both poles' ``top_*`` for ``side="q"`` merged, in the activation documents) or from a fresh
pass (``--source fresh``: ``qk_neurons.sides`` over the first ``--docs`` DCLM activation documents of 512 tokens,
past the first 4 positions). Into ``data/summary/qk_signs_<model>.{json,md}``.

    NEURON_LENS_MODEL=allenai/Olmicro-275M-base python scripts/checks/qk_signs.py [--source fresh --docs 192] [--device mps]
"""
import argparse
import json
import time

import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from neuron_lens import device as dev_util
from neuron_lens.models import arch
from neuron_lens.units import qk as qk_neurons
from neuron_lens.data.catalog import MODEL, column, documents, neuron_table
from neuron_lens.data.corpus import lens_docs
from neuron_lens.paths import CORPUS_DIR, SUMMARY
from neuron_lens.estimator.transport import decoder_stack

SEQ, SKIP, BATCH, WRITERS = 512, 4, 8, 3


def top_reads(cand: list[tuple[float, int, int]], k: int) -> list[tuple[int, int]]:
    """The ``k`` strongest of ``(size, document, position)``, one a document: ``(document, position)``."""
    out, seen = [], set()
    for _, d, t in sorted(cand, reverse=True):
        if d not in seen:
            seen.add(d)
            out.append((d, t))
            if len(out) == k:
                break
    return out


def catalog_reads(layers: list[int], k: int) -> dict:
    """``{layer: {unit: [(document, position)]}}`` from the catalog's query sides, both poles merged."""
    out = {}
    for l in layers:
        t = pq.read_table(neuron_table("acts", l, site="qk"), columns=["side", "top_doc", "top_pos", "top_val"])
        t = t.filter(pc.equal(t.column("side"), "q"))
        d, p, v = (column(t, f"top_{x}") for x in ("doc", "pos", "val"))
        n = len(d) // 2
        out[l] = {}
        for u in range(n):
            cand = [(float(v[r, i]), int(d[r, i]), int(p[r, i])) for r in (u, n + u) for i in range(d.shape[1])
                    if d[r, i] >= 0 and v[r, i] == v[r, i]]
            out[l][u] = top_reads(cand, k)
    return out


def run(lm, stack, layers: list[int], docs: list, dev, hook) -> None:
    """``docs`` through the model in batches, right-padded (causal: a document's positions don't see the padding), with
    ``hook(layer, mixer, x, batch documents, lengths)`` on each DeltaNet layer's mixer input."""
    cur, hooks = {}, []
    for l in layers:
        hooks.append(stack.layers[l].linear_attn.register_forward_pre_hook(
            lambda m, a, kw, l=l: hook(l, m, kw.get("hidden_states", a[0] if a else None), cur["docs"], cur["len"]),
            with_kwargs=True))
    try:
        with torch.no_grad():
            for s in range(0, len(docs), BATCH):
                batch = list(range(s, min(len(docs), s + BATCH)))
                lens = [len(docs[i]) for i in batch]
                ids = torch.zeros(len(batch), max(lens), dtype=torch.long)
                for j, i in enumerate(batch):
                    ids[j, :lens[j]] = torch.as_tensor(docs[i], dtype=torch.long)
                cur["docs"], cur["len"] = batch, lens
                lm(input_ids=ids.to(dev), use_cache=False)
                if (s // BATCH) % 10 == 0:
                    print(f"{time.strftime('%H:%M:%S')} documents {s + len(batch)}/{len(docs)}", flush=True)
    finally:
        for h in hooks:
            h.remove()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("catalog", "fresh"), default=None,
                    help="where the reads come from (default: the catalog where its query tables are)")
    ap.add_argument("--reads", type=int, default=16, help="top reads a QK neuron, one a document")
    ap.add_argument("--docs", type=int, default=192, help="fresh: DCLM documents")
    ap.add_argument("--device", default=dev_util.default())
    args = ap.parse_args()
    dev, layers = args.device, qk_neurons.layers(MODEL)
    source = args.source or ("catalog" if neuron_table("acts", layers[0], site="qk").exists() else "fresh")
    lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval().requires_grad_(False)
    stack = decoder_stack(lm)
    t0 = time.perf_counter()
    if source == "catalog":
        docs = documents()
        reads = catalog_reads(layers, args.reads)
    else:
        tok = AutoTokenizer.from_pretrained(MODEL)
        docs = lens_docs(CORPUS_DIR / "act-dclm.jsonl", tok, args.docs, SEQ, SEQ, full=True)
        cand = {l: {} for l in layers}

        def collect(l, m, x, batch, lens):
            r = qk_neurons.sides(m, x)["read"][:, SKIP:]  # [B, T, C], signed
            size, pos = r.abs().max(1)  # each document's strongest read per unit
            for j, d in enumerate(batch):
                for u, (sz, t) in enumerate(zip(size[j].tolist(), (pos[j] + SKIP).tolist(), strict=True)):
                    cand[l].setdefault(u, []).append((sz, d, t))
        run(lm, stack, layers, docs, dev, collect)
        reads = {l: {u: top_reads(c, args.reads) for u, c in cand[l].items()} for l in layers}
    # by document: each layer's reads in it, (unit, position)
    by_doc = {}
    for l, units in reads.items():
        for u, rs in units.items():
            for d, t in rs:
                by_doc.setdefault(d, {}).setdefault(l, []).append((u, t))
    order = sorted(by_doc)
    sub = [docs[d] for d in order]
    acc = {l: {"n": 0, "qpos": 0, "share_err": 0.0, "kpos": 0, "qp_all": 0, "npos": 0,
               **{f"{w}_{s}": 0.0 for w in ("m", "w") for s in ("all", "qp", "qn")}} for l in layers}

    def split(l, m, x, batch, lens):
        un = qk_neurons.unrolled(m, x.float())
        a = acc[l]
        for j, i in enumerate(batch):
            L = lens[j]
            a["kpos"] += int((un.k[j, :L] > 0).sum())
            a["qp_all"] += int((un.q[j, :L] > 0).sum())
            a["npos"] += L * un.k.shape[-1]
            rs = by_doc[order[i]].get(l)
            if not rs:
                continue
            n = torch.tensor([u for u, _ in rs], device=x.device)
            t = torch.tensor([p for _, p in rs], device=x.device)
            coef, part = qk_neurons.read_parts(un, j, t, n)
            share = qk_neurons.writer_shares(un, j, t, coef, part)  # [F, T]
            a["share_err"] = max(a["share_err"], (share.sum(1) - 1).abs().max().item())
            top = share.topk(WRITERS, dim=1)
            sq = un.q[j, t, n].sign()
            sk = un.k[j][top.indices, n[:, None]].sign()  # [F, WRITERS]
            wt = top.values.clamp_min(0).cpu().double()
            match = ((sq[:, None] * sk) > 0).cpu().double() * wt
            sq = sq.cpu()
            for key, sel in (("all", torch.ones_like(sq, dtype=torch.bool)), ("qp", sq > 0), ("qn", sq < 0)):
                a[f"m_{key}"] += match[sel].sum().item()
                a[f"w_{key}"] += wt[sel].sum().item()
            a["n"] += len(rs)
            a["qpos"] += int((sq > 0).sum())
    run(lm, stack, layers, sub, dev, split)
    out = {}
    for l in layers:
        a = acc[l]
        kp, qp = a["kpos"] / a["npos"], a["qp_all"] / a["npos"]
        out[l] = {"reads": a["n"], "q_pos": a["qpos"] / max(a["n"], 1),
                  **{f"matched_{k}": a[f"m_{k}"] / max(a[f"w_{k}"], 1e-30) for k in ("all", "qp", "qn")},
                  "baseline": kp * qp + (1 - kp) * (1 - qp), "share_err": a["share_err"]}
    lines = [f"# Do reads retrieve writes of their own sign? {MODEL}", "",
             (f"`scripts/checks/qk_signs.py` (findings §34): each QK neuron's top {args.reads} reads (one a document, "
              f"either sign; {source}: {len(sub)} documents), the sign of q̂ at the read against k̂ at its top {WRITERS} "
              f"writers, weighted by their exact shares; in {time.perf_counter() - t0:.0f}s."), "",
             "| layer | reads | q̂ > 0 | matched: all reads | q̂ > 0 | q̂ < 0 | independent signs | shares' sum off 1 |",
             "|---|---|---|---|---|---|---|---|"]
    for l, r in out.items():
        lines.append(f"| L{l} | {r['reads']:,} | {r['q_pos']:.2f} | {r['matched_all']:.2f} | {r['matched_qp']:.2f} | "
                     f"{r['matched_qn']:.2f} | {r['baseline']:.2f} | {r['share_err']:.1e} |")
    text = "\n".join(lines) + "\n"
    print(text)
    stem = arch.stem(MODEL)
    (SUMMARY / f"qk_signs_{stem}.json").write_text(json.dumps({"model": MODEL, "source": source, "reads": args.reads,
                                                                   "documents": len(sub), "layers": out}))
    (SUMMARY / f"qk_signs_{stem}.md").write_text(text)


if __name__ == "__main__":
    main()
