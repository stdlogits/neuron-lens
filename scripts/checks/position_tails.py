"""How the R-lens's average is made: each source position's own Jacobian against the lens of record, for robust
averaging (exploration; no findings section yet).

The R-lens at layer ``L`` is the mean over documents and source positions ``s`` of ``J_s = Σ_{t≥s} ∂h_target(t) /
∂h_L(s)``. A mean gives every ``J_s`` an unbounded say, so a few positions with large or off-question Jacobians could
dominate it (the J++ lens's "formatting experts", Ayonrinde & Lindsey 2026; LessWrong nc9dHfcB22JdMzGbr). This pass
measures each position's ``J_s`` as the lens's sweep produces it (``layers.vjp``), without changing the estimator:

- the target's metric is the readout's, ``Q = W̄ᵀ W̄`` (``metric.readout_gram``): the sweep seeds the rows of
  ``R = Q^½`` (eigenvectors, loudest first) instead of the basis, so ``‖R J_s‖`` is what ``J_s`` does to reads. The
  source's is the residual's (``metric.s2``), so ``J_s`` is taken on whitened source coordinates.
- per position and layer: ``n2 = ‖R J_s D½‖²``; ``n2_top``, the part of it in the readout's loudest direction (its
  offset, findings §21); ``ip = ⟨R J_s D½, R J̄ D½⟩``, against the lens of record ``J̄``. From these: ``alpha = ip /
  ‖J̄‖²`` (how much of the lens the position carries; it averages near 1) and ``resid² = n2 − ip² / ‖J̄‖²`` (what of it
  disagrees with the lens).
- covariates: the token, how many targets ``t`` the sum over offsets gives the position, the attention it receives
  from later positions in later layers, its residual's norm, and the model's next-token entropy there.

``run`` writes ``data/exploration/robust-mean/positions_<model>.parquet`` (a row per document, layer and position),
saving as it goes and resuming; ``--sketch k`` seeds ``k`` random combinations of the metric's rows instead of all
``d`` (``-k<k>`` in the file's name). ``summary`` prints the tails, ``page`` writes
the largest, median and smallest positions in context beside it.

    NEURON_LENS_MODEL=Qwen/Qwen3-1.7B python scripts/checks/position_tails.py run --docs 120 --sketch 256
    NEURON_LENS_MODEL=Qwen/Qwen3-1.7B python scripts/checks/position_tails.py summary --sketch 256
    NEURON_LENS_MODEL=Qwen/Qwen3-1.7B python scripts/checks/position_tails.py page --sketch 256
"""
import argparse
import time

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM

from relp import layers
from relp.adapters import decoder_stack
from rslens.transport import SKIP_FIRST

from neuron_lens.estimator import lenses, metric
from neuron_lens.models import registry
from neuron_lens.data.catalog import MODEL, tokenizer, write_table
from neuron_lens.data.corpus import lens_docs
from neuron_lens.paths import CORPUS_DIR, ROOT

OUT = ROOT / "data" / "exploration" / "robust-mean"
STEM = registry.stem(MODEL)
N_LAYERS = registry.text_config(MODEL).num_hidden_layers
TARGET = N_LAYERS - 1  # the lens of record's target: the residual entering the last block
SOURCES = TARGET - 1  # the outputs of layers 0 .. TARGET − 2 (the R-lens's ``out``)


def readout_root(dev) -> torch.Tensor:
    """``[d, d]``: ``R`` with ``Rᵀ R = Q``, rows the readout Gram's eigenvectors scaled by √eigenvalue, loudest first."""
    kap, U = torch.linalg.eigh(metric.readout_gram(MODEL))
    kap, U = kap.flip(0).clamp_min(0), U.flip(1)
    return (kap.sqrt()[:, None] * U.T).float().to(dev)


def covariates(lm, ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per position (all ``T``): attention received from later positions, by layer ``[L, T]``; the residual's norm
    after each layer ``[L, T]``; next-token entropy ``[T]``."""
    out = lm(ids[None], output_attentions=True, output_hidden_states=True)
    T = len(ids)
    later = torch.ones(T, T, device=ids.device).tril(-1)  # query q > key p
    per_q = later.sum(0).clamp_min(1)
    recv = torch.stack([(a[0].float().mean(0) * later).sum(0) / per_q for a in out.attentions])
    hn = torch.stack([h[0].float().norm(dim=-1) for h in out.hidden_states[1:]])
    lp = out.logits[0].float().log_softmax(-1)
    ent = -(lp.exp() * lp).sum(-1)
    return {"recv": recv, "hnorm": hn, "entropy": ent}


@torch.no_grad()
def doc_stats(stack, ids, S, BS, s2s, b: int) -> dict[str, torch.Tensor]:
    """``[SOURCES, N]`` stats per source layer and valid position. ``S`` ``[1 + m, d]``: the readout's loudest row,
    then ``m`` rows whose Gram is the readout's (``R`` itself, or a sketch of it); ``BS`` ``[SOURCES, m, d]``: the lens
    under the same ``m`` rows."""
    maps = layers.linearize(stack, ids)
    N, d = layers.rows(maps)[:2]
    n2, top, ip = (torch.zeros(SOURCES, N, device=S.device) for _ in range(3))
    for start in range(0, len(S), b):
        g = S[start:start + b, None, :].expand(-1, N, -1).contiguous()
        for layer in range(TARGET - 1, 0, -1):  # pull back through layer ``layer``: g lands on layer − 1's output
            g, _, _ = layers.vjp(maps[layer], g)
            src = layer - 1
            gw = metric.whiten_cov(g, s2s[src])
            lo = 1 if start == 0 else 0
            if start == 0:
                top[src] += gw[0].pow(2).sum(-1)
            n2[src] += gw[lo:].pow(2).sum((0, 2))
            ip[src] += torch.einsum("bnd,bd->n", gw[lo:], BS[src, start + lo - 1:start + len(gw) - 1])
    return {"n2": n2, "n2_top": top, "ip": ip}


def path(args):
    return OUT / f"positions_{STEM}{f'-k{args.sketch}' if args.sketch else ''}.parquet"


def run(args):
    PATH = path(args)
    dev = torch.device(args.device)
    tok = tokenizer(MODEL)
    lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager")
    lm = lm.eval().requires_grad_(False).to(dev)
    stack = decoder_stack(lm)
    R = readout_root(dev)
    J = lenses.raw_lens(MODEL, "R_out", lenses.fits(MODEL)[0])
    s2s = [metric.s2(MODEL, "out", l, dev) for l in range(SOURCES)]
    B = torch.stack([metric.whiten_cov(R @ J[l].float().to(dev), s2s[l]) for l in range(SOURCES)])  # [L, d, d]
    jbar2 = B.pow(2).sum((1, 2)).cpu()
    if args.sketch:  # Gaussian rows with E[ΩᵀΩ] = I: unbiased estimates of n2 and ip, relative error ~√(2/k)
        g = torch.Generator().manual_seed(0)
        Om = (torch.randn(args.sketch, len(R), generator=g) / args.sketch ** 0.5).to(dev)
        S, BS = torch.cat([R[:1], Om @ R]), torch.einsum("kd,lde->lke", Om, B)
    else:
        S, BS = torch.cat([R[:1], R]), B
    del B
    rows = lens_docs(CORPUS_DIR / "dclm.jsonl", tok, args.docs, 128, SKIP_FIRST + 2)
    done = pq.read_table(PATH).to_pylist() if PATH.exists() else []
    start = (max(r["doc"] for r in done) + 1) if done else 0
    t0, last = time.time(), time.time()
    for i in range(start, len(rows)):
        ids = torch.tensor(rows[i], device=dev)
        st = {k: v.cpu() for k, v in doc_stats(stack, ids, S, BS, s2s, args.dim_batch).items()}
        cov = {k: v.cpu() for k, v in covariates(lm, ids).items()}
        N = st["n2"].shape[1]
        pos = torch.arange(SKIP_FIRST, SKIP_FIRST + N)
        toks = [tok.decode([t]) for t in rows[i]]
        for src in range(SOURCES):
            n2, ip = st["n2"][src], st["ip"][src]
            recv = cov["recv"][src + 1:].mean(0)  # from the layers after the source
            for j in range(N):
                p = int(pos[j])
                done.append({"doc": i, "layer": src, "pos": p, "token": toks[p], "next": toks[p + 1],
                             "n_targets": N - j, "n2": float(n2[j]), "n2_top": float(st["n2_top"][src, j]),
                             "ip": float(ip[j]), "jbar2": float(jbar2[src]), "recv": float(recv[p]),
                             "hnorm": float(cov["hnorm"][src, p]), "entropy": float(cov["entropy"][p])})
        print(f"doc {i}: {time.time() - t0:.0f}s", flush=True)
        if time.time() - last > 120 or i == len(rows) - 1:
            OUT.mkdir(parents=True, exist_ok=True)
            write_table(pa.Table.from_pylist(done), PATH)
            last = time.time()


def derived(args):
    import re
    import numpy as np
    import pandas as pd
    df = pd.read_parquet(path(args))
    df["n"] = np.sqrt(df.n2)
    df["alpha"] = df.ip / df.jbar2
    df["resid"] = np.sqrt((df.n2 - df.ip ** 2 / df.jbar2).clip(lower=0))
    df["cos"] = df.ip / np.sqrt(df.n2 * df.jbar2)
    grp = df.groupby(["layer", "n_targets"])  # the sum over offsets: compare a position with others of its reach
    for c in ("n", "resid"):
        df[c + "_rel"] = df[c] / grp[c].transform("median")
    sem = re.compile(r"[A-Za-z0-9\u00C0-\uFFFF]")
    df["nonsem"] = ~df.token.map(lambda t: bool(sem.search(t)))
    df["next_nonsem"] = ~df.next.map(lambda t: bool(sem.search(t)))
    df["word_start"] = df.token.str.startswith(" ")
    return df


def summary(args):
    import numpy as np
    df = derived(args)
    print(f"{df.doc.nunique()} documents, {len(df)} rows; non-semantic tokens {df[df.layer == 0].nonsem.mean():.2f}")
    print("\ntail shape, by size over the median at the same number of targets (n_rel); share of the lens (alpha) carried")
    for layer, g in df.groupby("layer"):
        if layer % args.every and layer != df.layer.max():
            continue
        a = g.alpha.sort_values(ascending=False)
        share = lambda q: a.iloc[:max(1, int(len(a) * q))].sum() / a.sum()
        print(f"L{layer:2d} n_rel p90 {g.n_rel.quantile(.9):.2f} p99 {g.n_rel.quantile(.99):.2f} max {g.n_rel.max():.1f} | "
              f"alpha top1% {share(.01):.3f} top5% {share(.05):.3f} top20% {share(.2):.2f} neg {(g.alpha < 0).mean():.2f} | "
              f"cos p10/50/90 {g.cos.quantile(.1):.2f}/{g.cos.median():.2f}/{g.cos.quantile(.9):.2f}")
    print("\nthe top 2% by n_rel against all positions")
    for layer in range(args.every, df.layer.max() + 1, 2 * args.every):
        g = df[df.layer == layer]
        t = g[g.n_rel >= g.n_rel.quantile(.98)]
        rc = " ".join(f"{c} {g[['n_rel', c]].corr('spearman').iloc[0, 1]:+.2f}" for c in ("recv", "entropy", "hnorm", "cos"))
        print(f"L{layer:2d} non-semantic {t.nonsem.mean():.2f}/{g.nonsem.mean():.2f} word-start {t.word_start.mean():.2f}/"
              f"{g.word_start.mean():.2f} cos {t.cos.median():.2f}/{g.cos.median():.2f} loudest-readout share "
              f"{(t.n2_top / t.n2).median():.3f}/{(g.n2_top / g.n2).median():.3f} | spearman(n_rel, ·) {rc}")
    print("\nshare of the lens carried by each token class / share of positions")
    for layer in range(0, df.layer.max() + 1, args.every):
        g = df[df.layer == layer]
        classes = (("non-semantic", g.nonsem), ("before non-semantic", g.next_nonsem & ~g.nonsem),
                   ("word start", g.word_start & ~g.nonsem & ~g.next_nonsem),
                   ("mid-word", ~g.word_start & ~g.nonsem & ~g.next_nonsem))
        print(f"L{layer:2d} " + " | ".join(f"{k} {g.alpha[m].sum() / g.alpha.sum():.3f}/{m.mean():.3f}" for k, m in classes))
    tail = df[df.n_rel >= df.groupby("layer").n_rel.transform(lambda x: x.quantile(.98))]
    occ = df.token.value_counts()
    print("\ncommonest tokens in the top 2%, layers pooled (count, share of the token's positions):")
    print(", ".join(f"{t!r} {c} ({c / occ[t]:.2f})" for t, c in tail.token.value_counts().head(25).items()))


def page(args):
    """The largest, median and smallest positions at a few layers, in context: ``tail_contexts_<model>.md``."""
    df = derived(args)
    tok = tokenizer(MODEL)
    rows = lens_docs(CORPUS_DIR / "dclm.jsonl", tok, int(df.doc.max()) + 1, 128, SKIP_FIRST + 2)
    dec = lambda ids: tok.decode(ids).replace("\n", "⏎").replace("|", "¦")
    out = [f"# Source positions of the R-lens's average, {MODEL}\n",
           "`n_rel`: a position's Jacobian, its size in the readout's metric over the median at the same number of "
           "targets; `cos`: its agreement with the lens of record; `recv`: attention it receives from later positions in "
           "later layers. The position's token in bold, the bar before the next one.\n"]
    for layer in range(args.every, df.layer.max() + 1, 2 * args.every):
        g = df[df.layer == layer].sort_values("n_rel", ascending=False)
        for title, sub in (("largest", g.head(20)), ("median", g.iloc[len(g) // 2 - 5:len(g) // 2 + 5]),
                           ("smallest", g.tail(10))):
            out.append(f"\n## L{layer}: {title}\n\n| n_rel | cos | recv | context |\n|---|---|---|---|")
            for _, r in sub.iterrows():
                ids, p = rows[int(r.doc)], int(r.pos)
                ctx = f"{dec(ids[max(0, p - 14):p])}**{dec([ids[p]])}**│{dec(ids[p + 1:p + 6])}"
                out.append(f"| {r.n_rel:.2f} | {r.cos:.2f} | {r.recv:.4f} | {ctx} |")
    dest = OUT / f"tail_contexts_{STEM}.md"
    dest.write_text("\n".join(out) + "\n")
    print(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("run", "summary", "page"))
    ap.add_argument("--docs", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    ap.add_argument("--dim-batch", type=int, default=256)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--sketch", type=int, default=0, help="m random rows for the readout's metric (0: all d)")
    args = ap.parse_args()
    {"run": run, "summary": summary, "page": page}[args.part](args)


if __name__ == "__main__":
    main()
