"""Is a Gated DeltaNet's channel basis more legible than any other (findings §34)? Blind ratings of query neurons
(``neuron_lens.query_neurons``) against rotated units, the null: rotating a key head's queries and keys together
(``q → R q``, ``S → R S``) leaves the layer's readout exactly unchanged, so a rotated unit is as real a slot as a native
one, and only the channel basis tells them apart.

A unit is a unit vector ``b`` in key head ``h``'s ``d_k`` space: a query neuron's is ``e_c``, a rotated unit's ``R_h[c]``,
``R_h`` a seeded random rotation. At ``--layers`` spread DeltaNet layers, ``--per`` query neurons drawn uniformly over
(key head, channel) and as many rotated units. Everything on a card is computed the same way for both kinds, from
``query_neurons.unrolled`` over the first ``--docs`` DCLM activation documents of 512 tokens:

- **writes:** the key side ``β̄ (b·k̂)``'s top firings, two a document at most, as strengths relative to the top one;
- **reads:** the readout part ``(b·q̂)(bᵀS) ⊙ gate / rms``'s norm at its top firings, each with the read's top writer,
  the position whose term carries the largest exact share of the read (``query_neurons.writer_shares``' split, with
  ``b`` in place of the channel), that share and its context;
- each side's **tuning curve** (its mean activation by the token at a lag, even documents, kept tokens seen 8+ times), at
  the lag whose curve explains the most variance, not the convolution's dominant tap, which only a native unit has;
- each side's **S and R reads** of ``b``'s combination of its head's rows (``query_neurons.read_rows``, the projection
  rows with the convolution's taps summed), read as ``08_reads.py`` reads a query neuron's rows: S at the mixer's input
  pulled back to the embeddings, R through ``read_metric`` and the R-lens to the next token;
- **retrieves:** the mean write of the readout part at the top 32 reads, through the output projection, read with the
  R-lens where the heads write (what it promotes, and suppresses).

Cards hide the head, channel, taps and rates and carry a random id, in a shuffled order. Stages (``data/blind/query/``):

- ``cards``: ``cards_<model>.md``, ``key_<model>.json`` (id → model, layer, kind, head, channel, each side's lag, its
  write and query rates), ``rater_prompt.md``, ``schema.json`` and ``batches/<model>_<i>.md``, 16 cards a batch, each the
  prompt and its cards;
- raters (outside this script; §34's were Gemini neon and hydrogen through gaslamp, read-only from an empty directory,
  and Claude Opus and Sonnet as subagents with the same batches) write ``ratings/<rater>_<model>_<i>.json``: ``{"ratings":
  [{"id", "writes", "reads", "overall" (each 1-5), "label"}]}`` (``schema.json``), or gaslamp's ``--json`` reply holding it
  under ``data``. Nothing tells them half the units are controls;
- ``score``: every key and rating in the directory joined, per model and pooled over models, per rater and pooled over
  raters (each card's mean): native and rotated units' mean ratings, the share rated 4 or more overall, and the AUC (the
  chance a random native unit outrates a random rotated one, ties half) with a bootstrap interval over cards; pairwise
  rater agreement (Spearman, overall), ratings by layer, native ratings against their rates, and the cards that most
  contradict their kind with every rater's label. Into ``data/summary/query_blind.{json,md}``.

    NEURON_LENS_MODEL=allenai/Olmicro-275M-base python scripts/checks/query_blind.py cards [--docs 192] [--device mps]
    python scripts/checks/query_blind.py score [--dir data/blind/query]
"""
import argparse
import importlib.util
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from neuron_lens import arch, metric, query_neurons
from neuron_lens.catalog import MODEL
from neuron_lens.corpus import lens_docs
from neuron_lens.paths import CORPUS_DIR, DATA, SUMMARY
from neuron_lens.readout import layer_reads, s_tops
from neuron_lens.rules import delta_parts

OUT = DATA / "blind" / "query"
SEQ, SKIP, BATCH, MINC, NCTX, NTOK, NRET, PER_BATCH = 512, 4, 8, 8, 6, 10, 32, 16
ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"
RATER_PROMPT = """You are rating units from a language model for how interpretable they are. This is a research repo's blind rating: read
the cards, judge each unit on its evidence, and reply with the JSON the schema asks for. You need no tools or files.

**The units.** Each unit lives in a linear-attention layer (a gated DeltaNet). Such a layer keeps a small memory matrix per
head; each unit owns one row of it, its **slot**. The unit has two sides:
- **Writes** (its key side): at some positions it stores the current context into its slot, overwriting what was there.
  Its firings are those positions. ⟪ ⟫ marks the token the unit keys on and ⟦ ⟧ the position itself, when they differ
  (the layer looks back up to 3 tokens).
- **Reads** (its query side): at other positions the model reads the slot back. Each read firing shows, after ←, the
  position that wrote the largest share of what was read (how far back, and that share).
- **Retrieves**: what the slot's content, when read, writes into the model, read forward as tokens it promotes (R) and
  suppresses (R−). Often noisy early in the model.

For each side the card gives a **tuning curve** (the tokens with the highest mean activation of that side), an **S read**
(input tokens that drive the side's weights; often noisy past the first layers), an **R read** (tokens the side's weights
point the model toward next; noisy for many units), and the **top firings** across a corpus, with strengths relative to
the top one. A firing's context ends two tokens after the position.

**Rate each unit on three 1-5 scales:**
- `writes`: how consistent and specific the write side is (what does it store?).
- `reads`: how consistent and specific the read side is (where is the slot read?).
- `overall`: how well the unit could be described as one thing: what it stores and when that is read.

Scale: 5 = crisp, one specific class across nearly all the evidence; 4 = a clear class with a few exceptions; 3 = a
recognizable but loose or mixed theme; 2 = faint hints, mostly heterogeneous; 1 = no discernible pattern. Weigh the
firings and tuning curves most; a noisy S, R or retrieves list doesn't sink a unit whose firings are crisp, though
reads that agree with the firings add confidence. Use the full scale: many units may deserve 1 or 2, and some 5.

Also give a `label` of at most 20 words saying what the unit does (or "no clear pattern").

Rate every card below, in any order, by its id.
"""
SCHEMA = {"type": "object", "properties": {"ratings": {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "string"}, "writes": {"type": "integer", "minimum": 1, "maximum": 5},
    "reads": {"type": "integer", "minimum": 1, "maximum": 5}, "overall": {"type": "integer", "minimum": 1, "maximum": 5},
    "label": {"type": "string"}}, "required": ["id", "writes", "reads", "overall", "label"]}}}, "required": ["ratings"]}


# ---------------------------------------------------------------- cards

class Units:
    """One card layer's units and the sums over the documents."""

    def __init__(self, units: list[dict], P: int, dk: int, rep: int, dev):
        self.units, self.dk, self.rep = units, dk, rep
        self.h = torch.tensor([u["h"] for u in units], device=dev)
        self.B = torch.stack([u["b"] for u in units]).to(dev)  # [NU, dk]
        self.vsel = self.h[:, None] * rep + torch.arange(rep, device=dev)[None]  # [NU, rep]: each unit's value heads
        NU = len(units)
        self.tun = {(s, L): torch.zeros(P + 1, NU, device=dev) for s in "kq" for L in range(4)}
        self.sq = {(s, L): torch.zeros(P + 1, NU, device=dev) for s in "kq" for L in range(4)}
        self.tn = {L: torch.zeros(P + 1, device=dev) for L in range(4)}
        self.top = {k: [] for k in ("wv", "wd", "wt", "rv", "rd", "rt", "rw", "rs", "rsh")}
        self.rate = {"write": torch.zeros(NU), "query": torch.zeros(NU)}
        self.n, self.err, self.share_err, self.o = 0, 0.0, 0.0, None


def unit_pass(m, x: torch.Tensor, a: Units, docs: list[int], ids: torch.Tensor, pidx: torch.Tensor) -> None:
    """A batch of documents through one card layer's mixer ``m`` (input ``x``): every unit's sides, firings and tuning."""
    un = query_neurons.unrolled(m, x.float())
    B, T = x.shape[:2]
    nk, dk, rep = un.k.shape[-1] // a.dk, a.dk, a.rep
    w = delta_parts(m)
    beta = (w.beta * F.linear(x.float(), w.b.float()).sigmoid()).view(B, T, nk, rep).mean(-1)  # β̄ per key head
    k, q = un.k.view(B, T, nk, dk)[:, :, a.h], un.q.view(B, T, nk, dk)[:, :, a.h]  # [B, T, NU, dk]
    kb, qb = (k * a.B).sum(-1), (q * a.B).sum(-1)  # b·k̂, b·q̂ (scaled)
    qbu = qb * dk ** 0.5
    wr = beta[:, :, a.h] * kb  # the key side
    v = F.silu(un.c[..., 2 * nk * dk:]).view(B, T, -1, un.u.shape[-1])
    a.o = torch.einsum("bvts,bsvj->btvj", un.A, v)
    gc = un.gc  # [B, Hv, T]
    late = torch.arange(T, device=x.device)[None] > torch.arange(T, device=x.device)[:, None]
    G = (gc[..., :, None] - gc[..., None, :]).masked_fill(late, float("-inf")).exp()  # [B, Hv, T, T]: Γ_tr
    NU = len(a.units)
    parts = torch.empty(B, T, NU, rep, un.u.shape[-1], device=x.device)
    for j in range(NU):
        vs = a.vsel[j]
        Sb = torch.einsum("bvtr,br,bvrj->btvj", G[:, vs], kb[..., j], un.u[:, vs])  # bᵀS on the unit's value heads
        parts[:, :, j] = qb[..., j, None, None] * Sb * un.gate[:, :, vs]
    rd = parts.pow(2).sum((-1, -2)).sqrt()
    a.rate["write"] += (kb[:, SKIP:].pow(2) >= 0.1).float().sum((0, 1)).cpu()
    a.rate["query"] += (qbu[:, SKIP:].pow(2) >= 0.1).float().sum((0, 1)).cpu()
    a.n += B * (T - SKIP)
    ar = torch.arange(NU, device=x.device)
    for bi, d in enumerate(docs):
        if d % 2 == 0:  # tuning curves at every lag, even documents
            for L in range(4):
                idx = pidx[ids[d, 3 - L:T - L]]
                for s, act in (("k", kb), ("q", qbu)):
                    a.tun[s, L].index_add_(0, idx, act[bi, 3:])
                    a.sq[s, L].index_add_(0, idx, act[bi, 3:] ** 2)
                a.tn[L].index_add_(0, idx, torch.ones(len(idx), device=x.device))
        for key, act in (("w", wr), ("r", rd)):
            vals, pos = act[bi, SKIP:].topk(2, dim=0)
            pos = pos + SKIP  # [2, NU]
            a.top[key + "v"].append(vals.cpu())
            a.top[key + "d"].append(torch.full_like(pos, d).cpu())
            a.top[key + "t"].append(pos.cpu())
            if key != "r":
                continue
            a.top["rw"].append(parts[bi][pos, ar[None]].cpu())  # [2, NU, rep, dv]
            src, sh = [], []
            for t in pos:  # the read's exact writers: q̂_t Γ_tr k̂_r ⟨u_r ⊙ gate_t, part⟩ / ‖part‖²
                part = parts[bi, t, ar]  # [NU, rep, dv]
                coef = qb[bi, t, ar][:, None, None] * G[bi][a.vsel, t[:, None]] * kb[bi].T[:, None, :]  # [NU, rep, T]
                y = torch.einsum("uvrj,uvj->uvr", un.u[bi][a.vsel], un.gate[bi, t[:, None], a.vsel] * part)
                share = (coef * y).sum(1) / part.pow(2).sum((1, 2)).clamp_min(1e-30)[:, None]  # [NU, T]
                a.share_err = max(a.share_err, (share.sum(1) - 1).abs().max().item())
                best = share.max(1)
                src.append(best.indices.cpu())
                sh.append(best.values.cpu())
            a.top["rs"].append(torch.stack(src))
            a.top["rsh"].append(torch.stack(sh))


def cards(args) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neuron_lens.transport import decoder_stack
    spec = importlib.util.spec_from_file_location("reads08", Path(__file__).resolve().parents[1] / "08_reads.py")
    reads08 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reads08)
    dev, stem = args.device, arch.stem(MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL)
    docs = lens_docs(CORPUS_DIR / "act-dclm.jsonl", tok, args.docs, SEQ, SEQ, full=True)
    ids = torch.tensor(docs)
    N, T = ids.shape
    lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval().requires_grad_(False)
    stack = decoder_stack(lm)
    deltanet = query_neurons.layers(MODEL)
    card_layers = sorted({deltanet[round(i * (len(deltanet) - 1) / max(1, args.layers - 1))] for i in range(args.layers)})
    la0 = stack.layers[deltanet[0]].linear_attn
    nk, dk, rep = la0.num_k_heads, la0.head_k_dim, la0.num_v_heads // la0.num_k_heads
    C = nk * dk
    q_, r_ = torch.linalg.qr(torch.randn(nk, dk, dk, generator=torch.Generator().manual_seed(1), dtype=torch.float64))
    ROT = (q_ * torch.sign(torch.diagonal(r_, dim1=-2, dim2=-1))[:, None, :]).float()  # rows are the rotated units
    rng = random.Random(0)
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
    acc, hooks, cur = {}, [], {"docs": []}
    for l in card_layers:
        units = []
        for kind in ("native", "rotated"):
            for n in rng.sample(range(C), args.per):
                h, c = divmod(n, dk)
                units.append({"kind": kind, "h": h, "c": c, "b": torch.eye(dk)[c] if kind == "native" else ROT[h, c]})
        acc[l] = a = Units(units, P, dk, rep, dev)
        la = stack.layers[l].linear_attn
        hooks.append(la.register_forward_pre_hook(
            lambda m, a_, k_, a=a: unit_pass(m, k_.get("hidden_states", a_[0] if a_ else None), a, cur["docs"], ids_d, pidx_d),
            with_kwargs=True))

        def post(m, args_, out, a=a):
            o = args_[0].reshape(a.o.shape)
            a.err = max(a.err, ((a.o - o).norm() / o.norm()).item())
            a.o = None
        hooks.append(delta_parts(la).norm.register_forward_hook(post))
    print(f"{MODEL}: blind cards, {N} documents × {T}, layers {card_layers}, {args.per} native + {args.per} rotated a layer",
          flush=True)
    with torch.no_grad():
        for s in range(0, N, BATCH):
            cur["docs"] = list(range(s, min(N, s + BATCH)))
            lm(input_ids=ids_d[s:s + BATCH], use_cache=False)
            print(f"{time.strftime('%H:%M:%S')} documents {s + len(cur['docs'])}/{N}", flush=True)
    for h in hooks:
        h.remove()
    n_layers = len(stack.layers)
    del lm, stack

    R_FIT, S_FIT = arch.fits(MODEL)
    J_out, K_out = arch.lens(MODEL, "R_out", R_FIT), arch.lens(MODEL, "S_out", S_FIT)
    J_w = arch.head_write_lens(MODEL, "R", R_FIT)
    geo = arch.layout(MODEL)
    dec = lambda i: repr(tok.decode([int(i)])) if i >= 0 else "∅"
    tlist = lambda xs: "[" + ", ".join(dec(i) for i in xs) + "]"

    def ctx(d: int, t: int, lg: int, before: int = 10, after: int = 2) -> str:
        x, p = docs[d], t - lg
        out = tok.decode(x[max(0, p - before):p]) + "⟪" + tok.decode([x[p]]) + "⟫"
        if lg:
            out += tok.decode(x[p + 1:t]) + "⟦" + tok.decode([x[t]]) + "⟧"
        return (out + tok.decode(x[t + 1:t + 1 + after])).replace("\n", "⏎")

    out, key = [], {}
    idr = random.Random(f"ids-{stem}")
    for l in card_layers:
        a = acc[l]
        rows = query_neurons.read_rows(MODEL, l, dev)
        s2 = metric.s2(MODEL, "in", l, dev)
        Wo = arch.ov(MODEL, geo[l], dev)[1]  # [d, Hv·dv]
        dv = Wo.shape[1] // (nk * rep)
        G = metric.read_metric(MODEL, J_out[l - 1].to(dev), s2) if l else None
        top = {k: torch.cat(v) for k, v in a.top.items()}  # [2·N, NU, ...]: two firings a document
        for j, u in enumerate(a.units):
            h = u["h"]
            lagd, tune = {}, {}
            for s in "kq":  # each side's lag: the tuning curve explaining the most variance
                best = None
                for L in range(4):
                    n_ = a.tn[L][:P]
                    m_ = a.tun[s, L][:P, j] / n_.clamp_min(1)
                    tot = n_.sum()
                    mu = (m_ * n_).sum() / tot
                    frac = ((n_ * (m_ - mu) ** 2).sum() / tot / (a.sq[s, L][:P, j].sum() / tot - mu ** 2).clamp_min(1e-30)).item()
                    if best is None or frac > best[0]:
                        best = (frac, L, torch.where(n_ > 0, m_ - mu, torch.full_like(m_, -1e9)))
                lagd[s], tune[s] = best[1], pool[best[2].topk(NTOK).indices.cpu()].tolist()
            reads = {}
            for s in "qk":  # b's combination of the side's rows of head h
                row = u["b"].to(dev)[None] @ rows[s][h * dk:(h + 1) * dk]
                cv = row / metric.cov_norm(row, s2).clamp_min(1e-30)
                cs = cv @ K_out[l - 1].to(dev) if l else cv
                st = s_tops(cs / cs.norm(dim=1, keepdim=True), emb, (1,), NTOK)
                reads[s] = f"S read {tlist(keep[st['raw', 1][0][0]].tolist())}"
                if l:
                    rr = layer_reads(metric.to_vector(cv, G).T, unembed, gamma, J_out[l - 1].to(dev), signs=(1,), k=NTOK,
                                     kz=NTOK, softcap=reads08.CAP, centre=reads08.CENTRE)
                    reads[s] += f" · R read {tlist(keep[rr['ids'][1][0]].tolist())}"
            cid = "".join(idr.choice(ALPHABET) for _ in range(5))
            lines = [f"### Unit {cid} (layer {l} of {n_layers})\n"]
            for side, k_, s, desc in (("Writes", "w", "k", "the key side: where the unit stores into its slot"),
                                      ("Reads", "r", "q", "the query side: where the slot is read, with its main writer")):
                vals, dd, tt = top[k_ + "v"][:, j], top[k_ + "d"][:, j], top[k_ + "t"][:, j]
                order = vals.argsort(descending=True).tolist()
                peak = vals[order[0]].item()
                used, ctxs = set(), []
                for o in order:
                    d_, t_ = int(dd[o]), int(tt[o])
                    if d_ in used:
                        continue
                    used.add(d_)
                    line = f"{vals[o].item() / peak:.2f} {ctx(d_, t_, lagd[s])}"
                    if k_ == "r":
                        s0 = int(top["rs"][o, j])
                        line += f" ← writer {t_ - s0} back ({top['rsh'][o, j]:.2f} of the read): {ctx(d_, s0, lagd['k'], 8, 0)}"
                    ctxs.append(line)
                    if len(ctxs) == NCTX:
                        break
                lines += [f"**{side}** ({desc})", f"- tuning curve: {tlist(tune[s])}", f"- {reads[s]}",
                          "- top firings (strength relative to the top one):" + "".join(f"\n  - {x}" for x in ctxs)]
            topi = top["rv"][:, j].topk(min(NRET, len(top["rv"]))).indices
            parts = top["rw"][topi, j].to(dev).mean(0)  # [rep, dv]
            wd = sum(Wo[:, int(v) * dv:(int(v) + 1) * dv] @ parts[i] for i, v in enumerate(a.vsel[j].tolist()))
            if l < len(J_w):
                rr = layer_reads(wd[:, None], unembed, gamma, J_w[l].to(dev), signs=(1, -1), k=NTOK, kz=NTOK,
                                 softcap=reads08.CAP, centre=reads08.CENTRE)
                lines.append(f"**Retrieves** (what reading the slot writes, read forward): R {tlist(keep[rr['ids'][1][0]].tolist())}"
                             f" · R− {tlist(keep[rr['ids'][-1][0]].tolist())}")
            out.append((cid, "\n".join(lines) + "\n"))
            key[cid] = {"model": stem, "layer": l, "kind": u["kind"], "head": h, "channel": u["c"], "lag_k": lagd["k"],
                        "lag_q": lagd["q"], "write_rate": a.rate["write"][j].item() / a.n,
                        "query_rate": a.rate["query"][j].item() / a.n}
        print(f"L{l}: delta-rule error {a.err:.1e}, writer shares' sum off 1 by {a.share_err:.1e}", flush=True)
    random.Random(f"order-{stem}").shuffle(out)
    (OUT / "batches").mkdir(parents=True, exist_ok=True)
    (OUT / f"cards_{stem}.md").write_text("".join(c for _, c in out))
    (OUT / f"key_{stem}.json").write_text(json.dumps({"order": [c for c, _ in out], "units": key}, indent=1))
    (OUT / "rater_prompt.md").write_text(RATER_PROMPT)
    (OUT / "schema.json").write_text(json.dumps(SCHEMA))
    for i in range(0, len(out), PER_BATCH):
        (OUT / "batches" / f"{stem}_{i // PER_BATCH}.md").write_text(
            RATER_PROMPT + "\n" + "\n\n".join(c.strip() for _, c in out[i:i + PER_BATCH]) + "\n")
    print(f"{len(out)} cards in {OUT}", flush=True)


# ---------------------------------------------------------------- score

def auc(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean())


def rank(x) -> np.ndarray:
    x = np.asarray(x, float)
    r = np.empty(len(x))
    r[x.argsort(kind="stable")] = np.arange(len(x))
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


def spearman(a, b) -> float:
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def score(args) -> None:
    d = Path(args.dir)
    key = {}
    for p in sorted(d.glob("key_*.json")):
        key |= json.loads(p.read_text())["units"]
    R = defaultdict(dict)  # rater → id → rating
    for p in sorted((d / "ratings").glob("*.json")):
        rater = p.stem.rsplit("_", 2)[0]
        x = json.loads(p.read_text())
        for r in (x.get("data") or x)["ratings"]:
            if r["id"] in key:
                R[rater][r["id"]] = r
    raters = sorted(R)
    if not raters:
        raise SystemExit(f"no ratings in {d / 'ratings'}")
    models = sorted({u["model"] for u in key.values()})
    rng = np.random.default_rng(0)

    def boot(a, b, n=2000):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return np.percentile([auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(n)], [2.5, 97.5]).tolist()

    rated = [i for i in key if any(i in R[r] for r in raters)]
    pooled = {i: float(np.mean([R[r][i]["overall"] for r in raters if i in R[r]])) for i in rated}
    res = {"raters": raters, "models": {}}
    lines = ["# Query neurons rated blind against rotated units", "",
             (f"`scripts/checks/query_blind.py` (findings §34): {len(rated)} cards ({', '.join(models)}), raters "
              f"{', '.join(raters)}. AUC: the chance a random native unit outrates a random rotated one (ties half), with "
              "a bootstrap 95% interval over cards; pooled: each card's mean over raters.")]
    for model in [*models, "pooled"] if len(models) > 1 else models:
        ids = [i for i in rated if model in ("pooled", key[i]["model"])]
        nat = sum(key[i]["kind"] == "native" for i in ids)
        lines += ["", f"## {model}: {nat} native, {len(ids) - nat} rotated", "",
                  "| rater | native writes / reads / overall | rotated writes / reads / overall | ≥ 4 overall, native / rotated | AUC [95%] |",
                  "|---|---|---|---|---|"]
        res["models"][model] = {}
        for r in [*raters, "pooled"]:
            row = {}
            for kind in ("native", "rotated"):
                ks = [i for i in ids if key[i]["kind"] == kind and (r == "pooled" or i in R[r])]
                get = (lambda i, f: np.mean([R[x][i][f] for x in raters if i in R[x]])) if r == "pooled" else (lambda i, f, r=r: R[r][i][f])
                row[kind] = {f: [float(get(i, f)) for i in ks] for f in ("writes", "reads", "overall")}
            n_, r_ = row["native"], row["rotated"]
            lo, hi = boot(n_["overall"], r_["overall"])
            stat = {"native": {f: float(np.mean(v)) for f, v in n_.items()}, "rotated": {f: float(np.mean(v)) for f, v in r_.items()},
                    "ge4": [float(np.mean(np.array(n_["overall"]) >= 4)), float(np.mean(np.array(r_["overall"]) >= 4))],
                    "auc": auc(n_["overall"], r_["overall"]), "ci": [lo, hi]}
            res["models"][model][r] = stat
            f3 = lambda s: " / ".join(f"{s[f]:.2f}" for f in ("writes", "reads", "overall"))
            lines.append(f"| {r} | {f3(stat['native'])} | {f3(stat['rotated'])} | {stat['ge4'][0]:.0%} / {stat['ge4'][1]:.0%} | "
                         f"{stat['auc']:.2f} [{lo:.2f}, {hi:.2f}] |")
    lines += ["", "Rater agreement, Spearman on overall:", ""]
    res["agreement"] = {}
    for i, a in enumerate(raters):
        for b in raters[i + 1:]:
            common = sorted(set(R[a]) & set(R[b]))
            rho = spearman([R[a][x]["overall"] for x in common], [R[b][x]["overall"] for x in common])
            res["agreement"][f"{a} ~ {b}"] = rho
            lines.append(f"- {a} ~ {b}: {rho:.2f} (n {len(common)})")
    lines += ["", "Pooled overall by layer, native / rotated:", ""]
    res["layers"] = {}
    for model in models:
        for l in sorted({key[i]["layer"] for i in rated if key[i]["model"] == model}):
            m_ = [(pooled[i], key[i]["kind"]) for i in rated if key[i]["model"] == model and key[i]["layer"] == l]
            nat_, rot_ = (float(np.mean([p for p, k in m_ if k == kind])) for kind in ("native", "rotated"))
            res["layers"][f"{model} L{l}"] = [nat_, rot_]
            lines.append(f"- {model} L{l}: {nat_:.2f} / {rot_:.2f}")
    natives = [i for i in rated if key[i]["kind"] == "native"]
    lines += ["", "Native units' pooled overall against their rates (Spearman):", ""]
    for f in ("write_rate", "read_rate", "query_rate", "lift_M_k", "lift_M_q", "lift_S_k", "lift_S_q"):
        have = [i for i in natives if f in key[i]]
        if len(have) > 2:
            lines.append(f"- {f}: {spearman([pooled[i] for i in have], [key[i][f] for i in have]):.2f} (n {len(have)})")

    def show(i: str) -> str:
        u = key[i]
        labs = " | ".join(f"{r} {R[r][i]['overall']}: {R[r][i]['label']}" for r in raters if i in R[r])
        return f"- {i} {u['model']} L{u['layer']} {u['kind']}, pooled {pooled[i]:.2f}: {labs}"

    for title, sel, rev in (("Native units rated lowest", "native", False), ("Rotated units rated highest", "rotated", True)):
        lines += ["", f"{title}:", ""]
        lines += [show(i) for i in sorted((i for i in rated if key[i]["kind"] == sel), key=pooled.get, reverse=rev)[:6]]
    text = "\n".join(lines) + "\n"
    print(text)
    (SUMMARY / "query_blind.json").write_text(json.dumps(res))
    (SUMMARY / "query_blind.md").write_text(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("cards", "score"))
    ap.add_argument("--docs", type=int, default=192)
    ap.add_argument("--per", type=int, default=6, help="query neurons (and as many rotated units) a card layer")
    ap.add_argument("--layers", type=int, default=8, help="spread DeltaNet layers")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dir", default=str(OUT), help="score: the directory with key_*.json and ratings/")
    args = ap.parse_args()
    cards(args) if args.what == "cards" else score(args)


if __name__ == "__main__":
    main()
