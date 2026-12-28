"""Are a Gated DeltaNet's key and query channels units, and how far do the lenses read them (findings §34)? A census of
every DeltaNet layer's QK neurons (``neuron_lens.qk_neurons``: key head ``h``'s channel ``c``, whose key ``k̂_c``
writes row ``c`` of the memory and whose query ``q̂_c`` reads it), the delta rule run exactly by ``qk_neurons.sides``
and checked against the module's output before its gated norm.

A rotation ``R_h`` of a key head's ``d_k`` space applied to its queries and keys leaves the layer unchanged (``q → R q``,
``S → R S``); each channel's own convolution and SiLU before the L2 norm are what could single the channels out. Per
layer:

- **privilege:** the unit key's and query's participation ratio over the ``d_k`` channels (``1/Σx⁴``), native / after a
  seeded random rotation per key head; the channels' median excess kurtosis, native / rotated (over every channel); the
  readout's participation ratio over a key head's QK neurons, native / rotated (``‖q̂_c S[c, :] ⊙ gate‖²`` per value
  head, at every 8th position), and the top QK neuron's share of it;
- **shape:** each side's dominant tap (``qk_neurons.read_rows``' lags): the share of queries at lag 0, of keys at lag
  1, and of QK neurons whose two sides differ; the mean key's share of ``E|k̂|²`` (median over key heads); ``β̄``'s
  mean and share above 1 (Olmicro's and Olmo Hybrid's ``2σ``);
- **pairing:** each side's tuning curve (its mean activation by the token at its dominant lag, even documents) of ``q_c``
  against ``k_c``, against ``q_c`` with ``k_{c+37}`` of its head: the median correlation and the share above 0.3;
- **lens hits:** each row (``read_rows``: the projection row with the convolution's taps summed, as ``08_reads.py``
  reads it, unit length in the metric at the mixer's input) through the S-lens against the token at the firing's
  dominant lag ``p = t − lag``, through the R-lens (``read_metric``, from L1) against the token after ``p``, and the
  tuning curve against the token at ``p``, each its top 64 of a common pool (kept tokens seen 8+ times in the even
  documents), with ``_z`` the S and R reads z-scored across the layer's rows of that side. Firings: each row's top 32
  activations (its unit channel) on the odd documents, two a document at most. A row's lift is its hit rate less the
  same lists' rolled 37 rows along its head (a mismatched pairing); a row is covered at a lift of 0.2 or more, over
  the rows alive by their own activation (``k̂_c²`` or ``q̂_c² ≥ 0.1`` at 0.5% of positions or more);
- **alive:** the share of QK neurons whose key side (``k̂_c² ≥ 0.1``) and read side (0.1 of its key head's readout
  energy or more, ``sides``' read) each happen at 0.5% of positions or more.

By thirds of the DeltaNet layers (``layers[i·n//3:(i+1)·n//3]``, L0 left out: no R-lens before the first layer), the
coverage of the alive key rows and query rows: S, R, S or R, both, and the tuning curve M. Documents: the first
``--docs`` DCLM activation documents of 512 tokens, past the first 4 positions, fp32. Into
``data/summary/qk_census_<model>.{json,md}``.

    NEURON_LENS_MODEL=allenai/Olmicro-275M-base python scripts/checks/qk_census.py [--docs 192] [--device mps]
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from neuron_lens import device as dev_util
from neuron_lens.estimator import lenses, metric
from neuron_lens.models import geometry, registry
from neuron_lens.units import qk as qk_neurons
from neuron_lens.data.catalog import MODEL
from neuron_lens.data.corpus import lens_docs
from neuron_lens.paths import CORPUS_DIR, SUMMARY
from relp.adapters import decoder_stack
from relp.rules import delta_parts

SEQ, SKIP, BATCH = 512, 4, 8
TOPF, TOPR, MINC, LIFT, ROLL = 32, 64, 8, 0.2, 37
ALIVE, SHARE = 0.005, 0.1  # alive: a side carries ≥ SHARE of its head at ≥ ALIVE of positions
EVERY = 8  # the readout's participation ratio at every EVERY-th position

spec = importlib.util.spec_from_file_location("reads08", Path(__file__).resolve().parents[1] / "pipeline" / "reads.py")
reads08 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reads08)


def pr(e: torch.Tensor) -> torch.Tensor:
    """Participation ratio over the last dimension of nonnegative weights."""
    return e.sum(-1) ** 2 / (e ** 2).sum(-1).clamp_min(1e-30)


def rotations(nk: int, dk: int) -> torch.Tensor:
    """``[nk, dk, dk]``: a seeded random rotation per key head."""
    q, r = torch.linalg.qr(torch.randn(nk, dk, dk, generator=torch.Generator().manual_seed(0), dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))[:, None, :]).float()


class Layer:
    """One DeltaNet layer's census sums."""

    def __init__(self, la, C: int, lag: torch.Tensor, P: int, dev):
        self.nk, self.dk, self.nv = la.num_k_heads, la.head_k_dim, la.num_v_heads
        self.rep, self.C, self.P, self.lag = self.nv // self.nk, C, P, lag.to(dev)
        self.err, self.n = 0.0, 0
        self.pr = {k: [] for k in ("k", "kr", "q", "qr", "out", "outr", "top")}
        self.mom = torch.zeros(2, 4, 2 * C, dtype=torch.float64)
        self.ksum = torch.zeros(self.nk, self.dk, dtype=torch.float64)
        self.beta, self.beta1, self.nb = 0.0, 0.0, 0
        self.rate = {k: torch.zeros(C) for k in ("write", "read", "query")}
        self.tun = {L: torch.zeros(P + 1, int((lag == L).sum()), device=dev) for L in range(4)}
        self.tn = {L: torch.zeros(P + 1, device=dev) for L in range(4)}
        self.fv, self.fp, self.fn = [], [], []
        self.o = None


def census(args) -> dict:
    tok = AutoTokenizer.from_pretrained(MODEL)
    docs = lens_docs(CORPUS_DIR / "act-dclm.jsonl", tok, args.docs, SEQ, SEQ, full=True)
    ids = torch.tensor(docs)
    N, T = ids.shape
    dev = args.device
    lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval().requires_grad_(False)
    stack = decoder_stack(lm)
    LAYERS = [l for l in qk_neurons.layers(MODEL) if geometry.layout(MODEL)[l].deltanet]
    keep, unembed, gamma, _null, emb = reads08.readout(dev)
    V = max(len(tok), int(keep.max()) + 1, stack.config.vocab_size)
    kidx = torch.full((V,), -1)
    kidx[keep] = torch.arange(len(keep))
    cnt = torch.bincount(ids[torch.arange(N) % 2 == 0].flatten(), minlength=V)
    pool = ((cnt >= MINC) & (kidx >= 0)).nonzero().squeeze(1)
    P = len(pool)
    pidx = torch.full((V,), P)
    pidx[pool] = torch.arange(P)
    pidx_d, ids_d = pidx.to(dev), ids.to(dev)
    rows = {l: qk_neurons.read_rows(MODEL, l, dev) for l in LAYERS}
    lag = {l: torch.cat([rows[l]["q_lag"], rows[l]["k_lag"]]).cpu() for l in LAYERS}  # q rows, then k rows
    acc, hooks, cur = {}, [], {"docs": []}
    for l in LAYERS:
        la = stack.layers[l].linear_attn
        C = qk_neurons.width(MODEL, l)
        acc[l] = a = Layer(la, C, lag[l], P, dev)
        ROT = rotations(a.nk, a.dk).to(dev)

        def pre(m, args_, kwargs, a=a, ROT=ROT):
            x = kwargs.get("hidden_states", args_[0] if args_ else None)
            s = qk_neurons.sides(m, x, keep=True)
            B, nk, dk, rep, C = x.shape[0], a.nk, a.dk, a.rep, a.C
            a.o = s["o"]
            qu, ku = s["q"] * dk ** 0.5, s["k"]  # [B, T, Hk, dk], unit
            for name, u in (("k", ku), ("q", qu)):
                ur = torch.einsum("bthd,hed->bthe", u[:, SKIP:], ROT)
                a.pr[name].append((1 / u[:, SKIP:].pow(4).sum(-1).clamp_min(1e-30)).flatten().cpu().half())
                a.pr[name + "r"].append((1 / ur.pow(4).sum(-1).clamp_min(1e-30)).flatten().cpu().half())
            qk = torch.cat([qu.reshape(B, T, C), ku.reshape(B, T, C)], -1)  # [B, T, 2C]: the rows' activations
            qkr = torch.cat([torch.einsum("bthd,hed->bthe", qu, ROT).reshape(B, T, C),
                             torch.einsum("bthd,hed->bthe", ku, ROT).reshape(B, T, C)], -1)
            for i, M in enumerate((qk[:, SKIP:], qkr[:, SKIP:])):
                M = M.reshape(-1, 2 * C).cpu().double()
                for p_ in range(4):
                    a.mom[i, p_] += M.pow(p_ + 1).sum(0)
            a.n += B * (T - SKIP)
            a.ksum += ku[:, SKIP:].sum((0, 1)).cpu().double()
            bk = s["beta"][:, SKIP:, ::dk]  # β̄ per key head
            a.beta += bk.sum().item()
            a.beta1 += (bk > 1).sum().item()
            a.nb += bk.numel()
            E = s["read"][:, SKIP:].pow(2).view(B, T - SKIP, nk, dk)
            a.rate["read"] += (E / E.sum(-1, keepdim=True).clamp_min(1e-30) >= SHARE).float().sum((0, 1)).flatten().cpu()
            a.rate["write"] += (ku[:, SKIP:].pow(2) >= SHARE).float().sum((0, 1)).flatten().cpu()
            a.rate["query"] += (qu[:, SKIP:].pow(2) >= SHARE).float().sum((0, 1)).flatten().cpu()
            # the readout's participation ratio over QK neurons, native and rotated, from the memory at every
            # EVERY-th position rebuilt from the pseudo-values: S_t = Σ_{r≤t} Γ_tr k̂_r u_rᵀ
            ts = torch.arange(EVERY, T, EVERY, device=x.device)
            kh, qh = ku.repeat_interleave(rep, 2), s["q"].repeat_interleave(rep, 2)  # [B, T, Hv, dk]
            ROTV = ROT.repeat_interleave(rep, 0)
            for b in range(B):
                gc = s["gc"][b]  # [T, Hv]
                late = torch.arange(T, device=x.device)[None] > ts[:, None]
                G = (gc[ts][:, None] - gc[None]).masked_fill(late[..., None], float("-inf")).exp()  # [Ts, T, Hv]
                S = torch.einsum("irv,rvc,rvj->ivcj", G, kh[b], s["u"][b])  # [Ts, Hv, dk, dv]
                gr = s["gr"][b, ts][:, :, None, :]
                q_t = qh[b, ts]  # [Ts, Hv, dk]
                e = q_t.pow(2) * (S * gr).pow(2).sum(-1)
                Sr = torch.einsum("ved,ivdj->ivej", ROTV, S)
                er = torch.einsum("ved,ivd->ive", ROTV, q_t).pow(2) * (Sr * gr).pow(2).sum(-1)
                a.pr["out"].append(pr(e).flatten().cpu())
                a.pr["outr"].append(pr(er).flatten().cpu())
                a.pr["top"].append((e.max(-1).values / e.sum(-1).clamp_min(1e-30)).flatten().cpu())
            for bi, d in enumerate(cur["docs"]):
                if d % 2 == 0:  # tuning curves, even documents
                    for L in range(4):
                        ch = (a.lag == L).nonzero().squeeze(1)
                        idx = pidx_d[ids_d[d, 3 - L:T - L]]
                        a.tun[L].index_add_(0, idx, qk[bi, 3:, ch])
                        a.tn[L].index_add_(0, idx, torch.ones(len(idx), device=x.device))
                else:  # firings, odd documents
                    vals, pos = qk[bi, 3:].topk(2, dim=0)
                    p = pos + 3 - a.lag[None]
                    a.fv.append(vals.cpu())
                    a.fp.append(ids_d[d][p].cpu())
                    a.fn.append(ids_d[d][(p + 1).clamp(max=T - 1)].cpu())

        def post(m, args_, out, a=a):
            o = args_[0].reshape(a.o.shape)
            a.err = max(a.err, ((a.o - o).norm() / o.norm()).item())
            a.o = None

        hooks.append(la.register_forward_pre_hook(pre, with_kwargs=True))
        hooks.append(delta_parts(la).norm.register_forward_hook(post))
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, N, BATCH):
            cur["docs"] = list(range(s, min(N, s + BATCH)))
            lm(input_ids=ids_d[s:s + BATCH], use_cache=False)
            print(f"{time.strftime('%H:%M:%S')} documents {s + len(cur['docs'])}/{N}", flush=True)
    for h in hooks:
        h.remove()
    del lm, stack
    seconds = time.perf_counter() - t0

    R_FIT, S_FIT = lenses.fits(MODEL)
    J_in = lenses.attn_in_lens(MODEL, "R", R_FIT, conditioned=False)
    _, R_in_si = lenses.attn_in_hess(MODEL, "R", R_FIT)
    K_out = lenses.conditioned_lens(MODEL, "S_out", S_FIT)
    emb_pool = emb[kidx[pool].to(dev)].float()
    emb_pool = emb_pool / emb_pool.norm(dim=1, keepdim=True).clamp_min(1e-30)
    un_pool = unembed[kidx[pool].to(dev)].float()
    out = {}
    for l in LAYERS:
        a = acc[l]
        C, nk, dk = a.C, a.nk, a.dk
        med = lambda x: torch.cat(x).float().median().item()
        m1, m2, m3, m4 = (a.mom[:, i] / a.n for i in range(4))
        var = m2 - m1 ** 2
        kurt = (m4 - 4 * m1 * m3 + 6 * m1 ** 2 * m2 - 3 * m1 ** 4) / var.clamp_min(1e-30) ** 2 - 3  # [2, 2C]
        QS, KS = slice(0, C), slice(C, 2 * C)
        # tuning curves: each row's mean activation by the token at its dominant lag, centred over the pool
        tun = torch.zeros(P, 2 * C)
        for L in range(4):
            ch = (lag[l] == L).nonzero().squeeze(1)
            tun[:, ch] = (a.tun[L][:P] / a.tn[L][:P, None].clamp_min(1)).cpu()
        seen = torch.stack([(a.tn[L][:P] > 0).cpu() for L in range(4)])[lag[l]].T  # [P, 2C]
        tunc = (tun - (tun * seen).sum(0) / seen.sum(0).clamp_min(1)) * seen
        tn_ = tunc / tunc.norm(dim=0, keepdim=True).clamp_min(1e-30)
        match = (tn_[:, QS] * tn_[:, KS]).sum(0)
        rolled = (tn_[:, QS] * tn_[:, KS].reshape(P, nk, dk).roll(ROLL, 2).reshape(P, C)).sum(0)
        M_ids = tunc.T.topk(TOPR, dim=1).indices
        # the rows' reads over the pool
        s2 = metric.s2(MODEL, "in", l, dev)
        c = torch.cat([rows[l]["q"], rows[l]["k"]])
        c = c / metric.cov_norm(c, s2).clamp_min(1e-30)
        cs = c @ K_out[l - 1].to(dev) if l else c  # L0: the embeddings themselves

        sc = (cs / cs.norm(dim=1, keepdim=True).clamp_min(1e-30)) @ emb_pool.T
        S_ids, Sz_ids = (x.topk(TOPR, dim=1).indices.cpu() for x in (sc, zside(sc, C)))
        has_r = l > 0 or registry.is_bar(MODEL)
        if has_r:
            Jl = J_in[l].to(dev)
            vec = metric.to_vector(c, metric.read_metric(MODEL, Jl, s2, R_in_si[l].to(dev)))
            sc = ((vec @ Jl.T) * gamma[None]) @ un_pool.T
            R_ids, Rz_ids = (x.topk(TOPR, dim=1).indices.cpu() for x in (sc, zside(sc, C)))
        del sc
        fv, fp, fn = torch.cat(a.fv), torch.cat(a.fp), torch.cat(a.fn)
        top = fv.topk(min(TOPF, len(fv)), dim=0).indices
        ftok, fnext = pidx[fp.gather(0, top)].T, pidx[fn.gather(0, top)].T  # [2C, TOPF], pool indices (P: none)

        nan = torch.full((2 * C,), float("nan"))
        shape = (nk, dk, P)
        lift = {"S": lifts(S_ids, ftok, shape), "S_z": lifts(Sz_ids, ftok, shape), "M": lifts(M_ids, ftok, shape),
                "R": lifts(R_ids, fnext, shape) if has_r else nan, "R_z": lifts(Rz_ids, fnext, shape) if has_r else nan}
        rate = {k: v / a.n for k, v in a.rate.items()}
        live = {"k": rate["write"] >= ALIVE, "q": rate["query"] >= ALIVE}  # rows alive by their own activation
        side_rows = {"k": torch.arange(C, 2 * C)[live["k"]], "q": torch.arange(C)[live["q"]]}

        lq, lk = lag[l][QS], lag[l][KS]
        out[l] = {
            "err": a.err,
            "pr_k": [med(a.pr["k"]), med(a.pr["kr"])], "pr_q": [med(a.pr["q"]), med(a.pr["qr"])],
            "kurt_k": [kurt[0, KS].median().item(), kurt[1, KS].median().item()],
            "kurt_q": [kurt[0, QS].median().item(), kurt[1, QS].median().item()],
            "readout_pr": [med(a.pr["out"]), med(a.pr["outr"])], "readout_top": med(a.pr["top"]),
            "lag": {"q0": (lq == 0).float().mean().item(), "k1": (lk == 1).float().mean().item(),
                    "differ": (lq != lk).float().mean().item()},
            "mean_key": (a.ksum / a.n).pow(2).sum(-1).median().item(),
            "beta": [a.beta / a.nb, a.beta1 / a.nb],
            "pairing": {"median": match.median().item(), "rolled": rolled.median().item(),
                        "over_0.3": (match > .3).float().mean().item(), "rolled_over_0.3": (rolled > .3).float().mean().item()},
            "alive": {"write": (rate["write"] >= ALIVE).float().mean().item(), "read": (rate["read"] >= ALIVE).float().mean().item(),
                      "both": ((rate["write"] >= ALIVE) & (rate["read"] >= ALIVE)).float().mean().item()},
            "hits": {s: {n: lift[n][side_rows[s]].mean().item() for n in ("S", "R", "M")} for s in "kq"},
            "covered": cover(lift, side_rows),
            "_lift": lift, "_live": side_rows}
        print(f"L{l}: delta-rule error {a.err:.1e}", flush=True)
    return {"docs": N, "seconds": seconds, "layers": out}


def zside(x: torch.Tensor, C: int) -> torch.Tensor:
    """Each token's score ``[2C, P]`` z-scored across the rows of its side (the q rows, the k rows): layer-contrastive."""
    x = x.view(2, C, -1)
    return ((x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-12)).view(2 * C, -1)


def lifts(lists: torch.Tensor, targets: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    """Per row, the share of its firings' tokens (``targets``, pool indices; ``P`` none) in its list (``lists``, pool
    indices), less the same with the lists rolled ``ROLL`` rows along each head (a mismatched pairing)."""
    nk, dk, P = shape
    memb = torch.zeros(len(lists), P + 1, dtype=torch.bool)
    memb.scatter_(1, lists, True)
    memb[:, P] = False
    mr = memb.view(2, nk, dk, P + 1).roll(ROLL, 2).reshape(len(lists), P + 1)
    return memb.gather(1, targets).float().mean(1) - mr.gather(1, targets).float().mean(1)


def cover(lift: dict, rows: dict) -> dict:
    """Per side, the share of its alive rows (``rows``) each read covers (a lift of ``LIFT`` or more), and S or R."""
    out = {}
    for s, r in rows.items():
        hit = {n: lift[n][r] >= LIFT for n in ("S", "R", "M", "S_z", "R_z")}
        out[s] = {n: h.float().mean().item() for n, h in hit.items()} | {"n": len(r), "S or R": (hit["S"] | hit["R"]).float().mean().item()}
    return out


def thirds(res: dict) -> list[dict]:
    """Coverage of the alive rows by thirds of the DeltaNet layers, L0 left out."""
    layers = sorted(res)
    out = []
    for name, i in (("early", 0), ("middle", 1), ("late", 2)):
        ls = [l for l in layers[i * len(layers) // 3:(i + 1) * len(layers) // 3] if l or registry.is_bar(MODEL)]
        row = {"third": name, "layers": ls}
        for s in "kq":
            hit = {n: torch.cat([res[l]["_lift"][n][res[l]["_live"][s]] >= LIFT for l in ls]).float() for n in ("S", "R", "M")}
            row[s] = {"n": len(hit["S"]), "S": hit["S"].mean().item(), "R": hit["R"].mean().item(),
                      "S or R": ((hit["S"] + hit["R"]) > 0).float().mean().item(),
                      "both": (hit["S"] * hit["R"]).mean().item(), "M": hit["M"].mean().item()}
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=192)
    ap.add_argument("--device", default=dev_util.default())
    args = ap.parse_args()
    res = census(args)
    third = thirds(res["layers"])
    f2 = lambda x: f"{x:.2f}"
    lines = [f"# QK neuron census: {MODEL}", "",
             (f"Every DeltaNet layer, {res['docs']} DCLM documents × {SEQ}, {res['seconds']:.0f}s "
              "(`scripts/checks/qk_census.py`, whose docstring defines every column; findings §34)."), "",
             ("| layer | delta-rule err | PR k̂ nat / rot | PR q̂ nat / rot | kurt k nat / rot | kurt q nat / rot | readout PR "
              "nat / rot, top | lag q0, k1, q≠k | mean key | β̄ mean, >1 | pairing med / rolled (>.3) | alive w, r, both | "
              "covered S, R, S or R, M (k; q) |"), "|" + "---|" * 13]
    for l, r in res["layers"].items():
        cv = " ; ".join(", ".join(f2(r["covered"][s][n]) for n in ("S", "R", "S or R", "M")) + f" n{r['covered'][s]['n']}" for s in "kq")
        pa = r["pairing"]
        lines.append(f"| L{l} | {r['err']:.1e} | {r['pr_k'][0]:.1f} / {r['pr_k'][1]:.1f} | {r['pr_q'][0]:.1f} / {r['pr_q'][1]:.1f} | "
                     f"{f2(r['kurt_k'][0])} / {f2(r['kurt_k'][1])} | {f2(r['kurt_q'][0])} / {f2(r['kurt_q'][1])} | "
                     f"{r['readout_pr'][0]:.1f} / {r['readout_pr'][1]:.1f}, {f2(r['readout_top'])} | "
                     f"{f2(r['lag']['q0'])}, {f2(r['lag']['k1'])}, {f2(r['lag']['differ'])} | {f2(r['mean_key'])} | "
                     f"{f2(r['beta'][0])}, {f2(r['beta'][1])} | {f2(pa['median'])} / {f2(pa['rolled'])} "
                     f"({f2(pa['over_0.3'])} / {f2(pa['rolled_over_0.3'])}) | {f2(r['alive']['write'])}, "
                     f"{f2(r['alive']['read'])}, {f2(r['alive']['both'])} | {cv} |")
    lines += ["", "Coverage of the alive rows by thirds of the DeltaNet layers (L0 left out), keys / queries:", "",
              "| third | layers | S | R | S or R | both | M |", "|---|---|---|---|---|---|---|"]
    for t in third:
        lines.append(f"| {t['third']} | {', '.join(map(str, t['layers']))} | "
                     + " | ".join(f"{f2(t['k'][n])} / {f2(t['q'][n])}" for n in ("S", "R", "S or R", "both", "M")) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    stem = registry.stem(MODEL)
    layers = {l: {k: v for k, v in r.items() if not k.startswith("_")} for l, r in res["layers"].items()}
    (SUMMARY / f"qk_census_{stem}.json").write_text(json.dumps({"model": MODEL, "docs": res["docs"], "layers": layers,
                                                                    "thirds": third}))
    (SUMMARY / f"qk_census_{stem}.md").write_text(text)


if __name__ == "__main__":
    main()
