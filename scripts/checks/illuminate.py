"""Illumination: send one model's dark content to another model through a fitted map and read it there.

Same DCLM text through Qwen3-8B and Gemma 4 12B; residuals at the character offsets where both tokenizers end a token
(both models have read the same prefix), positions 1+, sinks (norm > 5× median) out. A Procrustes map with one scale,
fitted in each model's metric frame on even documents, scored on odd ones. Each part of the donor's residual (the rest
at its mean) is read with the donor's own R-lens and, mapped, with the recipient's: the median rank of each model's true
next token among kept tokens, and the share under 10. Parts: §22's coordinate sectors (c, r∪s, d) and, basis-free, the
donor's eigen split of readout against variance (``dark``: the directions with least readout per unit variance that
hold as much variance as d; ``bright``: the rest), and random coordinates of d's size. Controls: a fit on shuffled
positions; the recipient reading its own parts.

Stages: ``collect`` (both models' residuals at the paired positions, ``data/illuminate/paired.pt``), ``analyze``
(``data/summary/illuminate_reads.json``; ``--grid``, the alignment over every layer pair: ``illuminate_grid.json``).
Findings §27.
"""
import argparse
import json
import time

import numpy as np
import torch

from neuron_lens import arch, metric
from neuron_lens.catalog import kept, kept_index, tokenizer
from neuron_lens.corpus import DOC_CHARS, act_file
from neuron_lens.paths import DATA, SUMMARY
from neuron_lens.transport import decoder_stack
from neuron_lens.weights import tensors

from pathlib import Path

OUT = DATA / "illuminate"
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
MODELS = {"qwen": "Qwen/Qwen3-8B", "gemma": "google/gemma-4-12B"}
LAYERS = {"qwen": [4, 8, 14, 22, 28], "gemma": [6, 12, 20, 28, 36]}  # matched by relative depth, pairwise
N_DOCS, T_QWEN = 300, 160
T0 = time.time()
LOG = []


def log(msg):
    line = f"[{time.time() - T0:6.0f}s] {msg}"
    print(line, flush=True)
    LOG.append(line)


def texts(n):
    out = []
    with open(act_file("dclm"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line)["text"][:DOC_CHARS])
            if len(out) == n:
                break
    return out


def paired(docs):
    """Per document: both models' token ids and the paired positions (qwen index, gemma index) with next tokens."""
    tq, tg = tokenizer(MODELS["qwen"]), tokenizer(MODELS["gemma"])
    rows = []
    for t in docs:
        eq = tq(t, return_offsets_mapping=True)
        iq, oq = eq["input_ids"][:T_QWEN], eq["offset_mapping"][:T_QWEN]
        if len(iq) < T_QWEN:
            continue
        cut = oq[-1][1]
        eg = tg(t, return_offsets_mapping=True)
        keep = [k for k, (s, e) in enumerate(eg["offset_mapping"]) if e <= cut]
        ig, og = [eg["input_ids"][k] for k in keep], [eg["offset_mapping"][k] for k in keep]
        endq = {e: k for k, (s, e) in enumerate(oq) if e > s}
        endg = {e: k for k, (s, e) in enumerate(og) if e > s}
        pos = [(endq[e], endg[e]) for e in sorted(set(endq) & set(endg))
               if endq[e] >= 1 and endg[e] >= 1 and endq[e] + 1 < len(iq) and endg[e] + 1 < len(ig)]
        rows.append(dict(q=iq, g=ig, pos=pos))
    return rows


def stage_collect():
    OUT.mkdir(exist_ok=True)
    rows = paired(texts(N_DOCS))
    log(f"{len(rows)} documents, {sum(len(r['pos']) for r in rows)} paired positions")
    res = {"doc": [], "next": {"qwen": [], "gemma": []}}
    for r_i, r in enumerate(rows):
        res["doc"] += [r_i] * len(r["pos"])
        res["next"]["qwen"] += [r["q"][a + 1] for a, _ in r["pos"]]
        res["next"]["gemma"] += [r["g"][b + 1] for _, b in r["pos"]]
    for m, key, side in (("qwen", "q", 0), ("gemma", "g", 1)):
        lm = arch.load_model(MODELS[m], DEV, eager=False)[0]
        stack = decoder_stack(lm)
        H = {L: [] for L in LAYERS[m]}
        cap = {}
        hooks = [stack.layers[L].register_forward_hook(
            lambda mod, i, o, L=L: cap.__setitem__(L, (o[0] if isinstance(o, tuple) else o).detach())) for L in LAYERS[m]]
        with torch.inference_mode():
            for r in rows:
                stack(input_ids=torch.tensor([r[key]], device=DEV), use_cache=False)
                ix = torch.tensor([p[side] for p in r["pos"]], device=DEV)
                for L in LAYERS[m]:
                    H[L].append(cap[L][0, ix].to(torch.float16).cpu())
        for h in hooks:
            h.remove()
        res[m] = {L: torch.cat(v) for L, v in H.items()}
        log(f"{m}: collected {res[m][LAYERS[m][0]].shape}")
        del lm, stack
        if DEV == "mps":
            torch.mps.empty_cache()
    res["doc"] = torch.tensor(res["doc"])
    res["next"] = {m: torch.tensor(v) for m, v in res["next"].items()}
    torch.save(res, OUT / "paired.pt")


class Reader:
    """A model's R-lens readout at its layers: ``logits(x, L)`` for raw residuals, the readout matrix, sectors, frame."""

    def __init__(self, m):
        mid = MODELS[m]
        nm = arch.names(mid)
        self.kid, self.kix = kept(mid), kept_index(mid)
        head = tensors(mid, [nm["unembed"], nm["norm"]])
        wk = head[nm["unembed"]][self.kid].float()
        self.WU = ((wk - wk.mean(0)) * head[nm["norm"]].float()).to(DEV)
        self.G = (self.WU.T @ self.WU)
        self.lens = arch.lens_means(mid, *arch.fits(mid), parts=("J_out",))["J_out"]
        prof = json.loads((SUMMARY / f"sectors_profile_{arch.stem(mid)}.json").read_text())
        self.sect = [np.array(list(s)) for s in prof["sectors"]]
        self.m = m

    def J(self, L):
        return self.lens[L].to(DEV).float()

    def A(self, L):
        J = self.J(L)
        return J.T @ self.G @ J

    def ranks(self, x, L, nxt):
        J = self.J(L)
        out = []
        for i in range(0, len(x), 1024):
            lg = (x[i:i + 1024].float().to(DEV) @ J.T) @ self.WU.T
            k = self.kix[nxt[i:i + 1024]]
            tv = lg.gather(1, k.clamp_min(0).to(DEV)[:, None])
            rk = (lg > tv).sum(1).float().cpu()
            rk[k < 0] = float("nan")
            out.append(rk)
        return torch.cat(out)


def summ(rk):
    rk = rk[~rk.isnan()]
    return {"median": rk.median().item(), "top10": (rk < 10).float().mean().item(), "top1": (rk < 1).float().mean().item()}


def procrustes(ZA, ZB):
    import scipy.linalg
    M = ZB.T @ ZA
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)
    if not (torch.isfinite(U).all() and torch.isfinite(Vh).all()):
        U, _, Vh = (torch.from_numpy(x) for x in scipy.linalg.svd(M.numpy(), full_matrices=False, lapack_driver="gesvd"))
    return U @ Vh, (ZB.norm() / ZA.norm()).item()


PARTS = {}


def parts(rd, L, Hc_train, g):
    """Projectors for each named part, in raw coordinates around the mean: {name: fn(centred x) -> centred x}."""
    key = (rd.m, L)
    if key in PARTS:
        return PARTS[key]
    s = rd.sect[L]
    d = s.shape[0]
    idx = {k: torch.tensor(np.where(s == k)[0]) for k in "crsdn"}
    idx["rs"] = torch.cat([idx["r"], idx["s"]])
    notn = torch.tensor(np.where(s != "n")[0])
    idx["rand_d"] = notn[torch.randperm(len(notn), generator=g)[:len(idx["d"])]]

    def mask(ix):
        mk = torch.zeros(d, dtype=torch.float64)
        mk[ix] = 1
        return lambda z: z * mk
    P = {k: mask(idx[k]) for k in ("c", "rs", "d", "rand_d")}
    P["full"] = lambda z: z
    # eigen split: whiten (Σ = L Lᵀ, y = L⁻¹ z), diagonalise K = Lᵀ A L: each white direction's readout per unit variance
    Sig = (Hc_train.T @ Hc_train) / len(Hc_train) + 1e-6 * torch.eye(d, dtype=torch.float64)
    A = rd.A(L).cpu().double()
    Lc = torch.linalg.cholesky(Sig)
    Li = torch.linalg.inv(Lc)
    w, U = torch.linalg.eigh(Lc.T @ A @ Lc)  # ascending
    var_d = (Hc_train[:, idx["d"]].pow(2).sum() / Hc_train.pow(2).sum()).item()
    n_dark = int(round(var_d * d))  # each white direction holds unit variance: as much variance as d
    LiU, LU = Li.T @ U, Lc @ U

    def proj(cols):
        return lambda z: (z @ LiU[:, cols]) @ LU[:, cols].T
    P["dark"], P["bright"] = proj(slice(0, n_dark)), proj(slice(n_dark, d))
    PARTS[key] = (P, {"n_dark": n_dark, "var_d": var_d, **{k: len(v) for k, v in idx.items()}})
    return PARTS[key]


def energy(rd, L, x):
    """Mean readout energy x A x of rows of x (raw, centred)."""
    A = rd.A(L)
    tot = 0.0
    for i in range(0, len(x), 4096):
        xi = x[i:i + 4096].float().to(DEV)
        tot += (xi @ A * xi).sum().item()
    return tot / len(x)


def dev_ranks(rd, L, x, nxt):
    """Next-token ranks read from deviations alone (no mean): W̄ J x."""
    J = rd.J(L)
    out = []
    for i in range(0, len(x), 1024):
        lg = (x[i:i + 1024].float().to(DEV) @ J.T) @ rd.WU.T
        k = rd.kix[nxt[i:i + 1024]]
        tv = lg.gather(1, k.clamp_min(0).to(DEV)[:, None])
        rk = (lg > tv).sum(1).float().cpu()
        rk[k < 0] = float("nan")
        out.append(rk)
    return torch.cat(out)


def fit(data, donor, recip, La, Lb, even, odd, g):
    HA, HB = data[donor][La].double(), data[recip][Lb].double()
    ok = (HA.norm(dim=1) < 5 * HA.norm(dim=1).median()) & (HB.norm(dim=1) < 5 * HB.norm(dim=1).median())
    tr, te = even & ok, odd & ok
    muA, muB = HA[tr].mean(0), HB[tr].mean(0)
    fA = metric.s2(MODELS[donor], "out", La).double().rsqrt()
    fB = metric.s2(MODELS[recip], "out", Lb).double().rsqrt()
    ZA, ZB = (HA[tr] - muA) * fA, (HB[tr] - muB) * fB
    R, s = procrustes(ZA, ZB)
    zA, zB = HA[te] - muA, HB[te] - muB
    return dict(HA=HA, HB=HB, tr=tr, te=te, muA=muA, muB=muB, fA=fA, fB=fB, R=R, s=s, zA=zA, zB=zB, ZA=ZA, ZB=ZB)


def alignment(F, secB):
    """Held-out fit of the map in the recipient's metric frame: R² with the map's own scale, and the share explained
    at the best scale (ρ² of mapped against true), overall and by recipient sector."""
    pred = (F["s"] * (F["zA"] * F["fA"]) @ F["R"].T)
    tru = F["zB"] * F["fB"]
    out = {}
    for k in ["all"] + list("crsd"):
        sel = slice(None) if k == "all" else torch.tensor(np.where(secB == k)[0])
        p, t = pred[:, sel], tru[:, sel]
        r2 = 1 - (p - t).pow(2).sum() / t.pow(2).sum()
        rho2 = (p * t).sum() ** 2 / (p.pow(2).sum() * t.pow(2).sum())
        out[k] = {"r2": r2.item(), "rho2": rho2.item()}
    return out


def stage_analyze(pairs_, grid):
    data = torch.load(OUT / "paired.pt", weights_only=False)
    even = data["doc"] % 2 == 0
    odd = ~even
    rd = {m: Reader(m) for m in MODELS}
    g = torch.Generator().manual_seed(0)
    res = {"grid": {}, "reads": {}}
    if grid:
        for Lq in LAYERS["qwen"]:
            for Lg in LAYERS["gemma"]:
                for donor, recip, La, Lb in (("qwen", "gemma", Lq, Lg), ("gemma", "qwen", Lg, Lq)):
                    F = fit(data, donor, recip, La, Lb, even, odd, g)
                    al = alignment(F, rd[recip].sect[Lb])
                    res["grid"][f"{donor}{La}->{recip}{Lb}"] = al
                    log(f"align {donor} L{La} -> {recip} L{Lb}: " + " ".join(
                        f"{k} r2 {v['r2']:+.2f} rho2 {v['rho2']:.2f}" for k, v in al.items()))
                json.dump(res, open(SUMMARY / ("illuminate_grid.json" if grid else "illuminate_reads.json"), "w"))
    for Lq, Lg in pairs_:
        for donor, recip, La, Lb in (("qwen", "gemma", Lq, Lg), ("gemma", "qwen", Lg, Lq)):
            F = fit(data, donor, recip, La, Lb, even, odd, g)
            te, zA, zB, R, s, fA, fB = F["te"], F["zA"], F["zB"], F["R"], F["s"], F["fA"], F["fB"]
            perm = torch.randperm(int(F["tr"].sum()), generator=g)
            Rs, ss = procrustes(F["ZA"][perm], F["ZB"])
            PA, info = parts(rd[donor], La, F["HA"][F["tr"]] - F["muA"], g)
            PB, _ = parts(rd[recip], Lb, F["HB"][F["tr"]] - F["muB"], g)
            nA, nB = data["next"][donor][te], data["next"][recip][te]
            shuffle = torch.randperm(len(nB), generator=g)
            mp = lambda z, R=R, s=s: (s * (z * fA) @ R.T) / fB
            eA_all, eB_all = energy(rd[donor], La, zA), energy(rd[recip], Lb, mp(zA))
            eS_all = energy(rd[recip], Lb, (ss * (zA * fA) @ Rs.T) / fB)
            row = {"parts": info, "n_test": int(te.sum()), "alignment": alignment(F, rd[recip].sect[Lb]),
                   "mean_only": {"own": summ(rd[donor].ranks(F["muA"].expand(len(nA), -1), La, nA)),
                                 "recipient": summ(rd[recip].ranks(F["muB"].expand(len(nB), -1), Lb, nB))}}
            for name, P in PA.items():
                pz = P(zA)
                y = mp(pz)
                ys = (ss * (pz * fA) @ Rs.T) / fB
                row[name] = {
                    "energy_share_own": energy(rd[donor], La, pz) / eA_all,
                    "energy_share_mapped": energy(rd[recip], Lb, y) / eB_all,
                    "energy_share_shuffled_fit": energy(rd[recip], Lb, ys) / eS_all,
                    "energy_share_recipient_own_part": energy(rd[recip], Lb, PB[name](zB)) / energy(rd[recip], Lb, zB),
                    "own": summ(dev_ranks(rd[donor], La, pz, nA)),
                    "mapped": summ(dev_ranks(rd[recip], Lb, y, nB)),
                    "mapped_wrong_token": summ(dev_ranks(rd[recip], Lb, y, nB[shuffle])),
                    "shuffled_fit": summ(dev_ranks(rd[recip], Lb, ys, nB)),
                    "recipient_own_part": summ(dev_ranks(rd[recip], Lb, PB[name](zB), nB))}
                r = row[name]
                log(f"{donor} L{La} -> {recip} L{Lb} {name:7s} energy own {r['energy_share_own']:.3f} mapped "
                    f"{r['energy_share_mapped']:.3f} shuffled-fit {r['energy_share_shuffled_fit']:.3f} (recipient's own part {r['energy_share_recipient_own_part']:.3f}) | "
                    f"rank own {r['own']['median']:6.0f} mapped {r['mapped']['median']:6.0f} wrong-token "
                    f"{r['mapped_wrong_token']['median']:6.0f} shuffled-fit {r['shuffled_fit']['median']:6.0f} "
                    f"recipient's own {r['recipient_own_part']['median']:6.0f} | top10 own {r['own']['top10']:.3f} "
                    f"mapped {r['mapped']['top10']:.3f}")
            log(f"   mean only: own {row['mean_only']['own']['median']:.0f}, recipient {row['mean_only']['recipient']['median']:.0f}; "
                f"alignment {row['alignment']}; {info}")
            res["reads"][f"{donor}{La}->{recip}{Lb}"] = row
            json.dump(res, open(SUMMARY / ("illuminate_grid.json" if grid else "illuminate_reads.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["collect", "analyze"])
    ap.add_argument("--pairs", default="8:12,14:20,22:28")
    ap.add_argument("--grid", action="store_true")
    a = ap.parse_args()
    if a.stage == "collect":
        stage_collect()
    else:
        stage_analyze([tuple(map(int, x.split(":"))) for x in a.pairs.split(",") if x], a.grid)
