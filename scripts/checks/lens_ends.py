"""The lenses' ends moved one block in (findings §1): the R-lens fitted to the penultimate layer's output
(``02_fit.py --lens R --layers <n−1>``), the S-lens seeded at layer 1's input (``02_fit.py --lens S --source 1``).

The pipeline's own tests run under a variant's lenses by pointing a run at a data directory of its own
(``NEURON_LENS_DATA``, links into ``data/``) with ``NEURON_LENS_FITS=<R stem>,<S stem>``: ``08_reads.py --parts
neurons`` and ``checks/reads_at_firings.py --parts neurons`` there, and ``checks/causal_lens.py score --lenses
logit,hub,fit:<R stem>`` for steering. This script adds what those can't:

- ``s``: a fair test of the S-lens from layer 1. Its pullbacks land at layer 1's input, not at the embeddings, so it
  needs a token basis there: each kept token's **extended embedding**, its mean residual after block 0 over the
  activation documents (past position 0, the sink). ``reads_at_firings.py``'s ``read_S`` and ``write_S`` (BH at 5%
  against mismatched pairs), over the tokens the documents hold, under four conditions: the S-lens of record against
  the embeddings; the layer-1 S-lens against the extended embeddings; the layer-1 S-lens against the embeddings (as
  ``08_reads.py`` would read it); no lens, the layer's covector against the extended embeddings. With ``--sample``
  (a JSON of poles with ``layer``, ``neuron``, ``pole``) each sampled pole's ``read_S`` z read under each.
- ``han``: the share of Han characters in the top 16 of each z read in two variants' ``reads`` tables
  (``--roots <record data dir>,<moved data dir>``), by layer; 0.196 of kept Qwen3 tokens hold one. The record
  R-lens's z reads lean on Chinese tokens through the last block.

    NEURON_LENS_MODEL=Qwen/Qwen3-1.7B python scripts/checks/lens_ends.py s --s-fit s-qwen3-1.7b-L28-from1-dclm
    NEURON_LENS_MODEL=Qwen/Qwen3-1.7B python scripts/checks/lens_ends.py han --roots <record dir>,<moved dir>

Writes ``data/summary/lens_ends_<model>.{json,log}`` (each part its own keys).
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM

from neuron_lens import arch, metric
from neuron_lens.catalog import MODEL, column, firing_tokens, flat_tokens, kept, kept_index, lobe_signs, neuron_table, tokenizer
from neuron_lens.neurons import poles
from neuron_lens.paths import SUMMARY
from neuron_lens.stats import bh, null_p
from neuron_lens.weights import tensors

STEM = arch.stem(MODEL)
SILENT, MIN_FIRINGS, FDR, CHUNK, BATCH, K = 0.05, 3, 0.05, 2048, 64, 16
HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def extended_embeddings(keep: torch.Tensor, kidx: torch.Tensor, flat: torch.Tensor, start: torch.Tensor):
    """``[V_kept, d]`` sums and counts of the residual after block 0 at each kept token, over the activation documents."""
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEV).eval()
    model.model.layers = model.model.layers[:1]
    grab = {}
    model.model.layers[0].register_forward_hook(lambda m, i, o: grab.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    sums = torch.zeros(len(keep), model.config.hidden_size, device=DEV)
    counts = torch.zeros(len(keep), device=DEV)
    docs = [flat[a:b] for a, b in zip(start[:-1].tolist(), start[1:].tolist())]
    with torch.no_grad():
        for s in range(0, len(docs), BATCH):
            batch = docs[s:s + BATCH]
            ids = torch.zeros(len(batch), max(map(len, batch)), dtype=torch.long)
            mask = torch.zeros(ids.shape, dtype=torch.bool)
            for i, x in enumerate(batch):
                ids[i, :len(x)], mask[i, :len(x)] = x, True
            model.model(input_ids=ids.to(DEV), attention_mask=mask.long().to(DEV), use_cache=False)
            k = kidx[ids].to(DEV)
            use = mask.to(DEV) & (k >= 0)
            use[:, 0] = False
            sums.index_add_(0, k[use], grab["h"].float()[use])
            counts.index_add_(0, k[use], torch.ones(int(use.sum()), device=DEV))
    return sums, counts


def stats(vecs: torch.Tensor, table: torch.Tensor):
    s1, s2 = torch.zeros(len(table), device=DEV), torch.zeros(len(table), device=DEV)
    for s in range(0, len(vecs), CHUNK):
        sc = (vecs[s:s + CHUNK] @ table.T).float()
        s1 += sc.sum(0)
        s2 += sc.pow(2).sum(0)
    mean = s1 / len(vecs)
    return mean, (s2 / len(vecs) - mean.pow(2)).clamp_min(1e-12).sqrt()


def mean_z(vecs, table, tok, ok, perm, ms):
    """reads_at_firings.py's: each row's mean z over its tokens, and the same for the mismatched pairs."""
    mean, std = ms
    t = tok.clamp_min(0)
    out = []
    for v in (vecs, vecs[perm]):
        z = torch.empty(tok.shape)
        for s in range(0, len(vecs), CHUNK):
            tt = t[s:s + CHUNK].to(DEV)
            g = torch.einsum("ckd,cd->ck", table[tt], v[s:s + CHUNK]).float()
            z[s:s + CHUNK] = ((g - mean[tt]) / std[tt]).cpu()
        st = (z * ok).sum(1) / ok.sum(1).clamp_min(1)
        out.append(torch.where(ok.sum(1) >= MIN_FIRINGS, st, torch.nan))
    return out


def s_part(s_fit: str, sample: list[dict]) -> tuple[list[str], dict]:
    keep, kidx, tok = kept(), kept_index(), tokenizer()
    cfg = arch.text_config(MODEL)
    L, f, d = cfg.num_hidden_layers, cfg.intermediate_size, cfg.hidden_size
    flat, start = flat_tokens()
    t0 = time.perf_counter()
    sums, counts = extended_embeddings(keep, kidx, flat, start)
    seen = counts.cpu() >= 1
    H1 = sums[seen.to(DEV)] / counts[seen.to(DEV), None]
    H1 = (H1 - H1.mean(0)).half()
    del sums
    nm = arch.names(MODEL)
    E = tensors(MODEL, [nm["embed"]])[nm["embed"]][keep][seen].float() * arch.embed_scale(MODEL)
    E = (E - E.mean(0)).to(DEV).half()
    sidx = torch.full((len(keep),), -1, dtype=torch.long)
    sidx[seen] = torch.arange(int(seen.sum()))
    words = [tok.decode([int(i)]) for i in keep[seen].tolist()]
    head = (f"extended embeddings: {int(seen.sum()):,} of {len(keep):,} kept tokens seen in the activation documents "
            f"({time.perf_counter() - t0:.0f}s)")
    print(head, flush=True)
    record = arch.fits(MODEL)[1]
    lens = {"record": (arch.lens(MODEL, "S_mid", record), arch.lens(MODEL, "S_out", record)),
            "from1": (arch.lens(MODEL, "S_mid", s_fit), arch.lens(MODEL, "S_out", s_fit))}
    conds = {"record": ("record", E), "from1·H1": ("from1", H1), "from1·E": ("from1", E), "none·H1": (None, H1)}
    g = torch.Generator().manual_seed(0)
    per, reads = [], {}
    for layer in range(1, L):
        t0 = time.perf_counter()
        tt = pq.read_table(neuron_table("acts", layer), columns=["top_doc", "top_pos", "top_val", "act_top"])
        val, doc, pos = column(tt, "top_val").float(), column(tt, "top_doc").long(), column(tt, "top_pos").long()
        silent = torch.tensor(tt.column("act_top").to_pylist()) < SILENT
        cur = firing_tokens(flat, start, doc.clamp_min(0), pos.clamp_min(0)).long()
        kc = torch.where(cur >= 0, kidx[cur.clamp_min(0)], -1)
        kc = torch.where(kc >= 0, sidx[kc.clamp_min(0)], -1)
        ok = (val > 0) & (kc >= 0)
        perm = torch.cat([i * f + torch.randperm(f, generator=g) for i in range(2)])
        p = poles(MODEL, layer, lobe_signs(layer), DEV)
        row = {"layer": layer}
        for cname, (which, table) in conds.items():
            eye = torch.eye(d, device=DEV)
            Km, Ko = (eye, eye) if which is None else (lens[which][0][layer].to(DEV).float(), lens[which][1][layer].to(DEV).float())
            cs = p["cov"] @ Km
            cs = (cs / cs.norm(dim=1, keepdim=True)).half()
            sw = p["write"].T @ (metric.polar(Ko) @ Ko)
            sw = sw / sw.norm(dim=1, keepdim=True)
            sw = torch.cat([sw, -sw]).half()
            for test, vecs in (("read_S", cs), ("write_S", sw)):
                ms = stats(vecs, table)
                m, n = mean_z(vecs, table, kc, ok, perm, ms)
                use = ~m.isnan() & ~silent
                q = torch.ones(2 * f)
                q[use] = bh(null_p(m[use], n))
                row[f"{test} {cname}"] = round((q <= FDR).float().mean().item(), 3)
                if test == "read_S":
                    for x in (x for x in sample if x["layer"] == layer):
                        r = (0 if x["pole"] == "+" else f) + x["neuron"]
                        z = ((vecs[r:r + 1] @ table.T).float() - ms[0]) / ms[1]
                        reads.setdefault(f"L{layer} n{x['neuron']}{x['pole']}", {})[cname] = [words[j] for j in z[0].topk(K).indices.tolist()]
        per.append(row)
        print(f"L{layer:2d} " + "  ".join(f"{k} {v:.2f}" for k, v in row.items() if k != "layer") +
              f" ({time.perf_counter() - t0:.0f}s)", flush=True)
    lines = [f"S-lens from layer 1 ({s_fit}) against the S-lens of record ({record}), {MODEL}: share of poles passing at a "
             f"{FDR:.0%} false discovery rate; E the embeddings, H1 the extended embeddings (mean residual after block 0)", head, "",
             "layer " + "".join(f"{k:>20s}" for k in per[0] if k != "layer")]
    lines += [f"L{r['layer']:<5d}" + "".join(f"{v:20.2f}" for k, v in r.items() if k != "layer") for r in per]
    return lines, {"layers": per, "reads": reads, "seen": int(seen.sum()), "kept": len(keep)}


def han_part(roots: list[str]) -> tuple[list[str], dict]:
    tok = tokenizer()
    han = np.array([bool(HAN.search(tok.decode([i]))) for i in range(len(tok))])
    L = arch.text_config(MODEL).num_hidden_layers
    out = {"kept": round(float(han[kept().numpy()].mean()), 3)}
    for name, root in zip(("record", "moved"), roots):
        for k in ("write_R_z", "read_R_z", "write_R", "read_S_z", "write_S_z"):
            rows = []
            for layer in range(L):
                ids = np.array(pq.read_table(Path(root) / "catalog" / STEM / "neurons" / "reads" / f"L{layer:02d}.parquet",
                                             columns=[f"{k}_ids"]).column(0).to_pylist())[:, :K]
                rows.append(round(float((han[ids.clip(0)] & (ids >= 0)).sum() / (ids >= 0).sum()), 3))
            out[f"{name} {k}"] = rows
    lines = [f"share of Han characters in the top {K} of each read, by layer, {MODEL} (kept tokens: {out['kept']})"]
    lines += [f"{k:20s} " + " ".join(f"{x:.2f}" for x in v) for k, v in out.items() if k != "kept"]
    return lines, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("s", "han"))
    ap.add_argument("--s-fit", default=f"s-{STEM}-L{arch.text_config(MODEL).num_hidden_layers}-from1-dclm")
    ap.add_argument("--sample", default=None)
    ap.add_argument("--roots", default=None)
    args = ap.parse_args()
    path = SUMMARY / f"lens_ends_{STEM}.json"
    table = json.loads(path.read_text()) if path.exists() else {}
    if args.part == "s":
        sample = json.loads(Path(args.sample).read_text())["poles"] if args.sample else []
        lines, table["s"] = s_part(args.s_fit, sample)
    else:
        lines, table["han"] = han_part(args.roots.split(","))
    table[f"{args.part}_log"] = lines
    path.write_text(json.dumps(table, ensure_ascii=False))
    (SUMMARY / f"lens_ends_{STEM}.log").write_text("\n\n".join("\n".join(table[f"{p}_log"]) for p in ("s", "han")
                                                                 if f"{p}_log" in table) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
