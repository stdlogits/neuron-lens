"""How a lens depends on its documents' length (findings §33): fits of one model on the same documents cut to
different lengths, against the longest.

``corpus`` writes ``data/corpus/dclm-long-<model>.jsonl`` for each of ``--models``: DCLM-shuffled's rows
(``dclm.jsonl``, in order) that fill ``--len`` tokens under the model's tokenizer, so ``02_fit.py --corpus
dclm-long-<model>.jsonl --seq-len T`` fits the same documents at any ``T`` up to it, each a prefix of the longest (it
prints the rows hash at ``--len``, and that of ``dclm.jsonl``'s first rows that fill it, ``lens_docs``'s ``full``, to
check against a fit's provenance). One file a model: tokenizers differ in which documents fill a length.

``compare --r <ref>,<fit>,... --s <ref>,<fit>,...``: each fit (``data/fits/<stem>.pt``, or ``home``, the lens of record
in the model's home, which holds no halves) against the first, per lens, target and layer:

- ``rel``, ``‖J − J_ref‖ / ‖J_ref‖``, and ``sine``, the same with the scale fitted out (``min_c ‖c J − J_ref‖ / ‖J_ref‖``:
  reads are scale-free);
- ``half``, each fit's split-half difference (``Accumulator.split_half``; the home's from its provenance). The two
  halves' means differ by about twice either's distance from the whole's expectation, so a length difference under half
  of it is under what other documents would do;
- the neurons' reads at ``--layers``: ``write_R`` (the ``down_proj`` columns through ``R_out``) and ``read_S`` (``â ± b̂``,
  the gate and up rows at unit length, through ``S_mid``), raw and in the weights' own basis, as ``lens_compare.py``
  reads them, both poles: top-1 agreement and top-10 overlap with the reference's, and between each fit's even and odd
  halves (the floor: two lenses from different documents);
- a few poles' reads side by side at ``--show`` (a layer), to look at.

Writes ``data/summary/doc_length_<model>.{json,log}``.

    python scripts/checks/doc_length.py corpus --models Qwen/Qwen3.5-0.8B,Qwen/Qwen3-0.6B
    python scripts/02_fit.py --lens R --model Qwen/Qwen3.5-0.8B --corpus dclm-long-qwen3.5-0.8b.jsonl --docs 1000 \\
        --seq-len 256 --device cuda   # and 512, 128; S likewise; Qwen3-0.6B at 512 and 128
    NEURON_LENS_MODEL=Qwen/Qwen3.5-0.8B python scripts/checks/doc_length.py compare --show 12 \\
        --r r-qwen3.5-0.8b-L23-dclm-long-qwen3.5-0.8b-T512,r-qwen3.5-0.8b-L23-dclm-long-qwen3.5-0.8b-T256,... \\
        --s s-qwen3.5-0.8b-L24-dclm-long-qwen3.5-0.8b-T512,s-qwen3.5-0.8b-L24-dclm-long-qwen3.5-0.8b-T256,...

The summaries in ``data/summary/`` compared the 0.8B's lenses against 512-token fits on ``dclm.jsonl``'s first rows
that fill 512 tokens (the same rows), the S-lens's from its home, and name the 128-token fits ``-T128``.
"""
import argparse
import json
import random

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from neuron_lens import arch
from neuron_lens.catalog import MODEL, kept, vocab
from neuron_lens.corpus import DOC_CHARS, lens_docs, rows_sha256
from neuron_lens.lenses import load_fits, means
from neuron_lens.mlp_neurons import directions, softcap
from neuron_lens.paths import CORPUS_DIR, FITS, SUMMARY
from neuron_lens.readout import layer_reads, s_tops
from neuron_lens.transport import SKIP_FIRST
from neuron_lens.weights import tensors

STEM = arch.stem(MODEL)
HOME = {"R_out": "r-lens/lens.pt", "R_mid": "r-lens/mid.pt", "S_out": "s-lens/out.pt", "S_mid": "s-lens/mid.pt"}


def corpus(args) -> None:
    chars = max(DOC_CHARS, 8 * args.len)
    for model in args.models.split(","):
        tok, out = AutoTokenizer.from_pretrained(model), []
        with open(CORPUS_DIR / "dclm.jsonl", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                text = json.loads(s)["text"] if s.startswith("{") else s
                if len(tok(text[:chars])["input_ids"]) >= args.len:
                    out.append(s)
                    if len(out) == args.docs:
                        break
        path = CORPUS_DIR / f"dclm-long-{arch.stem(model)}.jsonl"
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
        h = [rows_sha256(lens_docs(p, tok, args.docs, args.len, SKIP_FIRST + 2, True))
             for p in (path, CORPUS_DIR / "dclm.jsonl")]
        print(f"{path.name}: {len(out)} rows, hash {h[0][:12]}; dclm.jsonl's {h[1][:12]}"
              f"{'' if h[0] == h[1] else ': DIFFER'}")


class Fit:
    """One fit's means by ``kind`` (``R_out``, ...) and, for a fit file, its halves and split-half differences."""

    def __init__(self, lens: str, name: str):
        self.lens, self.name, self.mean, self.halves, self.split = lens, name, {}, {}, {}
        for target in ("out", "mid"):
            kind = f"{lens}_{target}"
            if name == "home":
                repo, _, rev = arch.homes(MODEL)
                x = torch.load(hf_hub_download(repo, f"{STEM}/{HOME[kind]}", revision=rev), map_location="cpu",
                               weights_only=True)
                m = x["J" if lens == "R" else "K"]
                self.mean[kind] = torch.stack([m[l].float() for l in sorted(m)])
                self.split[kind] = list(x["provenance"].get("split_half") or [])
                continue
            metas, acc = load_fits([FITS / f"{name}.pt"], lens, MODEL)
            n = len(acc.mean(target))  # the fitted layers (an R-lens's padding is the identity in every fit)
            self.mean[kind] = means(acc, metas[0], target)[:n]
            self.halves[kind] = [means(acc, metas[0], target, h)[:n] for h in (0, 1)]
            self.split[kind] = acc.split_half(target)
            del acc


def distances(fits: list[Fit]) -> dict:
    ref, out = fits[0], {}
    for kind in ref.mean:
        r = ref.mean[kind].double()
        rows = {}
        for f in fits[1:]:
            x = f.mean[kind].double()[:len(r)]
            n = len(x)
            rel = [((x[l] - r[l]).norm() / r[l].norm()).item() for l in range(n)]
            cos = [((x[l] * r[l]).sum() / (x[l].norm() * r[l].norm())).item() for l in range(n)]
            rows[f.name] = {"rel": rel, "sine": [max(0.0, 1 - c * c) ** 0.5 for c in cos], "half": f.split[kind]}
        out[kind] = {"ref_half": ref.split[kind], "fits": rows}
    return out


def agree(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    """Top-1 agreement and top-10 overlap of two ``[n, k]`` id lists."""
    return ((a[:, 0] == b[:, 0]).float().mean().item(),
            (a[:, :10, None] == b[:, None, :10]).any(-1).float().mean().item())


def reads(R: list[Fit], S: list[Fit], layers: list[int], show: int | None, dev) -> tuple[dict, list[str]]:
    keep = kept()
    nm = arch.names(MODEL)
    head = tensors(MODEL, sorted({nm["unembed"], nm["embed"]}))
    unembed = head[nm["unembed"]][keep].to(dev, torch.float16)
    emb = arch.embed_rows(MODEL, head[nm["embed"]][keep])
    emb = (emb - emb.mean(0)).to(dev, torch.float16)
    gamma, cap, centre = arch.final_scale(MODEL, dev), softcap(MODEL), arch.centred(MODEL)
    voc = vocab(MODEL)
    out, lines = {}, []

    def write_R(J, wd):
        r = layer_reads(wd, unembed, gamma, J.to(dev), signs=(1, -1), k=10, kz=1, softcap=cap, centre=centre)
        return torch.cat([r["ids"][1], r["ids"][-1]])

    def read_S(K, cov):
        cs = cov @ K.to(dev)
        return s_tops(cs / cs.norm(dim=1, keepdim=True), emb, (1,), 10)["raw", 1][0]

    for layer in layers:
        w = directions(MODEL, layer, dev)
        wd = w["write"]
        a = w["gate"] / w["gate"].norm(dim=1, keepdim=True)
        cov = a if "up" not in w else torch.cat([a + w["up"] / w["up"].norm(dim=1, keepdim=True),
                                                 a - w["up"] / w["up"].norm(dim=1, keepdim=True)])
        row, ids = {}, {}
        for name, fits, kind, fn, x in (("write_R", R, "R_out", write_R, wd), ("read_S", S, "S_mid", read_S, cov)):
            if not fits or layer >= len(fits[0].mean[kind]):
                continue
            got = {f.name: fn(f.mean[kind][layer], x) for f in fits}
            ids[name] = got
            row[name] = {f.name: dict(zip(("top1", "top10"), agree(got[fits[0].name], got[f.name]))) for f in fits[1:]}
            row[name]["halves"] = {f.name: dict(zip(("top1", "top10"), agree(fn(f.halves[kind][0][layer], x),
                                                                         fn(f.halves[kind][1][layer], x))))
                                   for f in fits if f.halves}
        out[layer] = row
        for name, r in row.items():
            lines.append(f"L{layer} {name}: " + "  ".join(f"{k} top-1 {v['top1']:.2f} top-10 {v['top10']:.2f}"
                                                         for k, v in r.items() if k != "halves")
                         + "  | halves: " + "  ".join(f"{k} {v['top1']:.2f}/{v['top10']:.2f}"
                                                      for k, v in r["halves"].items()))
        if layer == show:
            f = wd.shape[1]
            random.seed(0)
            for n in random.sample(range(f), 4):
                for p, sign in ((n, "+"), (n + f, "−")):
                    lines.append(f"  L{layer} mlp{n}{sign}")
                    for name, got in ids.items():
                        for fit, x in got.items():
                            toks = " ".join(repr(voc[i])[1:-1] for i in keep[x[p, :8].cpu()].tolist())
                            lines.append(f"    {name} {fit:40s} {toks}")
    return out, lines


def compare(args) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    R = [Fit("R", n) for n in args.r.split(",")] if args.r else []
    S = [Fit("S", n) for n in args.s.split(",")] if args.s else []
    result, lines = {"model": MODEL, "R": [f.name for f in R], "S": [f.name for f in S]}, []
    for lens, fits in (("R", R), ("S", S)):
        if len(fits) < 2:
            continue
        d = distances(fits)
        result[f"distance_{lens}"] = d
        for kind, v in d.items():
            lines.append(f"{kind} against {fits[0].name} (its split-half: "
                         + " ".join(f"{x:.3f}" for x in v["ref_half"]) + ")")
            for name, r in v["fits"].items():
                for key in ("rel", "sine", "half"):
                    lines.append(f"  {name:40s} {key:5s} " + " ".join(f"{x:.3f}" for x in r[key]))
    n = arch.text_config(MODEL).num_hidden_layers
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(0, n, 3))
    result["reads"], more = reads(R, S, layers, args.show, dev)
    lines += more
    text = "\n".join(lines)
    print(text)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    (SUMMARY / f"doc_length_{STEM}.log").write_text(text + "\n")
    (SUMMARY / f"doc_length_{STEM}.json").write_text(json.dumps(result, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("corpus")
    c.add_argument("--models", required=True)
    c.add_argument("--len", type=int, default=512)
    c.add_argument("--docs", type=int, default=1000)
    m = sub.add_parser("compare")
    m.add_argument("--r", default="")
    m.add_argument("--s", default="")
    m.add_argument("--layers", default="")
    m.add_argument("--show", type=int, default=None)
    args = ap.parse_args()
    {"corpus": corpus, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
