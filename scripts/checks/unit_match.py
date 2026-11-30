"""Units across model families: Gemma 4 12B's poles matched to Qwen3-8B's, and what the matches carry (findings §27).

Stages (each writes a compact summary to ``data/summary/unit_match_<stage>.json``; bulk files go to
``data/unit_match/``):

- ``match``: poles matched by shared top firings, with no map. Both catalogs ran the same DCLM, zh and code documents
  (the chat slice is rendered per model and left out), so a firing is a place in a text. A firing is keyed by the hash
  of the 48 characters of text ending at it (a Gemma firing at its token's last character, a Qwen firing at every
  character of its token), so repeated text such as licence boilerplate is one key; each pole's keys are deduplicated.
  A shared key earns a pair 1 / n_q, where n_q is how many Qwen poles peak at it (``credit``), and counts once
  (``shared``). Illumination's documents (the first 300 DCLM lines) are left out. Null: every Gemma firing moved to the
  next document of its slice at the same character. ``pairs.parquet``: each live Gemma pole's top 10 partners by
  credit with shared >= 3.
- ``show``: labels of mutual pairs sampled by credit tercile (needs both models' label tables).
- ``maps``: residual maps scored by the units they match (Gemma -> Qwen, at four layer pairs): the best |cos| partner of
  3,000 Gemma poles' writes among Qwen's writes at one layer, and of the next layer's read rows, scored by the Jaccard
  overlap of the two poles' top-5 peak tokens. Maps in each model's metric frame: ridge on the shared token strings'
  footprints (unembeddings ``U``, R-lens covectors ``R``, ``R`` with the tokens shuffled), Procrustes and one scale on
  §22's train keys (Plato's key, ``key``) or on illumination's paired positions (``text``), and a random rotation.
- ``unitmap``: rotations fitted on the mutual pairs (shared >= 5) within 3 layers of illumination's layer pairs, each
  pair giving its writes and its read rows as unit vectors in the metric frame, weighted by credit; alone (``unit``),
  summed with the text fit's cross-covariance (``both``), or with the anchors shuffled. Scored with ``illuminate``'s
  alignment and reads; and how much state variance lies along the anchors' directions.
- ``acts``: both models' activations of the mutual pairs' neurons at illumination's paired positions, and Gemma's
  MLP-output rms at every layer (its post-feedforward norm divides by it).
- ``corr``: each mutual pair's two pole activations over the paired positions: Pearson ρ and the overlap of their
  top-0.5% positions, against partners permuted within each layer pair.
- ``translate``: unit-wise translation. The source's mutual-pair units in the 5 layers up to its layer: their own
  contribution Σ a_i w_i read by the source's R-lens; their activations sent through their partners' writes
  (Σ a_i κ_i w'_i, κ the ratio of act_top) and read by the recipient's; the same with partners shuffled, through the
  text rotation, and the partners' own contribution. Subsets by how bright the source writes are to the source's lens.
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).parent))
import illuminate as IL  # noqa: E402
from neuron_lens import anatomy, arch, catalog, metric, neurons  # noqa: E402
from neuron_lens.corpus import DOC_CHARS, act_file  # noqa: E402
from neuron_lens.paths import DATA, SUMMARY  # noqa: E402
from neuron_lens.weights import tensors  # noqa: E402

torch.set_grad_enabled(False)
M = IL.MODELS
OUT = DATA / "unit_match"
KT = DATA / "key_transfer"
NL = {"gemma": 48, "qwen": 36}
SL = {"dclm": 0, "zh": 1, "code": 2}
SEQ, MAXSPAN, W_HASH, CAP, TOPN, ILLUM = 256, 16, 48, 2000, 10, 300
MIN_SHARED = 5
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)


def save(stage, res):
    (SUMMARY / f"unit_match_{stage}.json").write_text(json.dumps(res, indent=1))


def firings(m, L, cols=("neuron", "pole", "act_top", "top_doc", "top_pos")):
    t = pq.read_table(catalog.neuron_table("acts", L, M[m]), columns=list(cols))
    return {c: (catalog.column(t, c).numpy() if c in ("top_doc", "top_pos") else t.column(c).to_numpy()) for c in cols}


def mutual_pairs():
    """Each pole the other's top partner by credit (among the top-10 lists), shared >= MIN_SHARED."""
    P = pq.read_table(OUT / "pairs.parquet").to_pandas()
    P["g_key"] = P.g_layer.astype(np.int64) * 100_000 + P.g_neuron * 2 + (P.g_pole < 0)
    top = P[P["rank"] == 0]
    q_best = P.sort_values("credit", ascending=False).drop_duplicates("q_id").set_index("q_id")["g_key"]
    return top[(q_best.reindex(top.q_id).values == top.g_key.values) & (top.shared >= MIN_SHARED)].copy()


def procrustes(Mx):
    U, _, Vh = torch.linalg.svd(Mx, full_matrices=False)
    return U @ Vh


def paired():
    data = torch.load(IL.OUT / "paired.pt", weights_only=False)
    even = data["doc"] % 2 == 0
    return data, even, ~even


# ------------------------------------------------------------------------------------------------ match

def stage_match():
    def texts(name):
        out = []
        with open(act_file(name), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append((json.loads(line)["text"] if line.startswith("{") else line)[:max(DOC_CHARS, 8 * SEQ)])
        return out

    T = {n: texts(n) for n in SL}
    # one flat text over every document, W_HASH zeros before each; window hashes mod 2^64
    offs, chunks, pos = {}, [], 0
    for name, k in SL.items():
        for line, t in enumerate(T[name]):
            cp = np.frombuffer(t.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64) + 1
            chunks += [np.zeros(W_HASH, dtype=np.uint64), cp]
            offs[(k, line)] = pos + W_HASH
            pos += W_HASH + len(cp)
    flat = np.concatenate(chunks)
    del chunks
    B = np.uint64(0x9E3779B97F4A7C15)
    Binv = np.uint64(pow(int(B), -1, 2 ** 64))
    with np.errstate(over="ignore"):
        bp = np.empty(len(flat) + 1, dtype=np.uint64)
        bp[0] = 1
        bp[1:] = np.cumprod(np.full(len(flat), B, dtype=np.uint64))
        ip = np.empty(len(flat), dtype=np.uint64)
        ip[0] = 1
        ip[1:] = np.cumprod(np.full(len(flat) - 1, Binv, dtype=np.uint64))
        G = np.zeros(len(flat) + 1, dtype=np.uint64)
        G[1:] = np.cumsum(flat * ip)
        c = np.arange(W_HASH - 1, len(flat))
        H = np.zeros(len(flat), dtype=np.uint64)
        H[W_HASH - 1:] = (G[c + 1] - G[c - W_HASH + 1]) * bp[c]
    del bp, ip, G, c, flat
    log(f"hashed {len(H):,} characters")

    def token_spans(m):
        tok = catalog.tokenizer(M[m])
        docs = pq.read_table(catalog.catalog_dir(M[m]) / "docs.parquet").to_pandas().sort_values("doc")
        n = len(docs)
        start = np.zeros(n + 1, dtype=np.int64)
        start[1:] = np.cumsum(docs.tokens.values)
        s_flat, e_flat = np.zeros(start[-1], dtype=np.int64), np.zeros(start[-1], dtype=np.int64)
        off = np.full(n, -1, dtype=np.int64)  # the doc's text in H; −1 for chat, illumination's docs, mismatches
        nxt = np.full(n, -1, dtype=np.int64)  # the next document of its slice, for the null
        for name, k in SL.items():
            d = docs[docs.slice == name]
            enc = tok([T[name][l] for l in d.line], return_offsets_mapping=True)
            for doc, line, ntok, ids, o in zip(d.doc.values, d.line.values, d.tokens.values, enc["input_ids"],
                                               enc["offset_mapping"]):
                if len(ids[:SEQ]) != ntok or (name == "dclm" and line < ILLUM):
                    continue
                o = np.asarray(o[:SEQ], dtype=np.int64)
                s_flat[start[doc]:start[doc + 1]], e_flat[start[doc]:start[doc + 1]] = o[:, 0], o[:, 1]
                off[doc] = offs[(k, line)]
                if (k, line + 1) in offs:
                    nxt[doc] = offs[(k, line + 1)]
        log(f"{m}: {n} docs, {(off >= 0).sum()} keyed")
        return dict(start=start, s=s_flat, e=e_flat, off=off, nxt=nxt)

    def locate(sp, doc, pos, null=False):
        ok = doc >= 0
        doc, pos = np.where(ok, doc, 0), np.where(ok, pos, 0)
        idx = sp["start"][doc] + pos
        base = (sp["nxt"] if null else sp["off"])[doc]
        ok &= (pos > 0) & (sp["off"][doc] >= 0) & (base >= 0)
        return ok, sp["s"][idx], sp["e"][idx], base

    sp = {m: token_spans(m) for m in M}
    qmeta, qk, qp = [], [], []
    for L in range(NL["qwen"]):
        f = firings("qwen", L)
        ok, s, e, base = locate(sp["qwen"], f["top_doc"], f["top_pos"])
        ok &= (f["act_top"] >= 0.05)[:, None] & (e > s)
        pid = np.broadcast_to(np.arange(len(f["neuron"]))[:, None] + len(qmeta), ok.shape)[ok]
        s, base = s[ok], base[ok]
        e = np.minimum(e[ok], s + MAXSPAN)
        lens = e - s
        rep = np.repeat(np.arange(len(s)), lens)
        ch = s[rep] + np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
        qk.append(H[base[rep] + ch])
        qp.append(pid[rep].astype(np.int32))
        qmeta += [(L, int(n), int(p)) for n, p in zip(f["neuron"], f["pole"])]
    qk, qp = np.concatenate(qk), np.concatenate(qp)
    o = np.lexsort((qp, qk))
    qk, qp = qk[o], qp[o]
    keep = np.r_[True, (qk[1:] != qk[:-1]) | (qp[1:] != qp[:-1])]
    qk, qp = qk[keep], qp[keep]
    ustart = np.flatnonzero(np.r_[True, qk[1:] != qk[:-1]])
    ukey, ucount = qk[ustart], np.diff(np.r_[ustart, len(qk)])
    NQ = len(qmeta)
    qmeta = np.array(qmeta)
    log(f"qwen index: {len(qk):,} (key, pole) pairs, {len(ukey):,} keys, {NQ:,} poles")

    def match(gk, gid):
        """Per (Gemma pole, Qwen pole): shared keys and credit, over deduplicated (gid, key)."""
        o = np.lexsort((gk, gid))
        gk, gid = gk[o], gid[o]
        keep = np.r_[True, (gk[1:] != gk[:-1]) | (gid[1:] != gid[:-1])]
        gk, gid = gk[keep], gid[keep]
        i = np.clip(np.searchsorted(ukey, gk), 0, len(ukey) - 1)
        hit = (ukey[i] == gk) & (ucount[i] <= CAP)
        i, gid = i[hit], gid[hit]
        c, st = ucount[i], ustart[i]
        codes, ws = [], []
        bounds = np.searchsorted(np.cumsum(c), np.arange(0, c.sum() + 40_000_000, 40_000_000)[1:])
        lo = 0
        for hi in list(bounds) + [len(c)]:
            hi = min(hi + 1, len(c))
            if hi <= lo:
                continue
            cc, ss, gg = c[lo:hi], st[lo:hi], gid[lo:hi]
            rep = np.repeat(np.arange(len(cc)), cc)
            j = ss[rep] + np.arange(cc.sum()) - np.repeat(np.cumsum(cc) - cc, cc)
            u, inv = np.unique(gg[rep].astype(np.int64) * NQ + qp[j], return_inverse=True)
            codes.append(u)
            ws.append((np.bincount(inv), np.bincount(inv, weights=1.0 / cc[rep])))
            lo = hi
        u, inv = np.unique(np.concatenate(codes), return_inverse=True)
        shared = np.bincount(inv, weights=np.concatenate([a for a, _ in ws]))
        credit = np.bincount(inv, weights=np.concatenate([b for _, b in ws]))
        return u // NQ, u % NQ, shared, credit

    summary, tables = {}, []
    for L in range(NL["gemma"]):
        f = firings("gemma", L)
        live = f["act_top"] >= 0.05
        res = {"live": int(live.sum())}
        for kind in ("real", "null"):
            ok, s, e, base = locate(sp["gemma"], f["top_doc"], f["top_pos"], null=kind == "null")
            ok &= live[:, None] & (e > 0)
            gid = np.broadcast_to(np.arange(len(f["neuron"]))[:, None], ok.shape)[ok]
            g, q, shared, credit = match(H[base[ok] + e[ok] - 1], gid)
            o = np.lexsort((-credit, g))
            g, q, shared, credit = g[o], q[o], shared[o], credit[o]
            rank = np.arange(len(g)) - np.searchsorted(g, g)
            bc, bs = np.zeros(len(f["neuron"])), np.zeros(len(f["neuron"]))
            first = rank == 0
            bc[g[first]], bs[g[first]] = credit[first], shared[first]
            bc, bs = bc[live], bs[live]
            res[kind] = {"credit": {f">={k}": round(float((bc >= k).mean()), 4) for k in (0.5, 1, 2, 5, 10)},
                         "shared": {f">={k}": round(float((bs >= k).mean()), 4) for k in (3, 5, 10, 20)}}
            if kind == "real":
                sel = (rank < TOPN) & (shared >= 3)
                g, q, shared, credit, rank = g[sel], q[sel], shared[sel], credit[sel], rank[sel]
                tables.append(pd.DataFrame({
                    "g_layer": L, "g_neuron": f["neuron"][g], "g_pole": f["pole"][g], "q_layer": qmeta[q, 0],
                    "q_neuron": qmeta[q, 1], "q_pole": qmeta[q, 2], "q_id": q, "shared": shared.astype(np.int16),
                    "credit": credit.astype(np.float32), "rank": rank.astype(np.int8)}))
        summary[L] = res
        log(f"G L{L}: " + json.dumps(res))
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = pd.concat(tables, ignore_index=True)
    pq.write_table(pa.Table.from_pandas(pairs), OUT / "pairs.parquet")
    mut = mutual_pairs()
    depth = {int(a): float(b) for a, b in mut.groupby("g_layer").q_layer.median().items()}
    save("match", {"layers": summary, "n_pairs": len(pairs), "n_with_partner": int((pairs["rank"] == 0).sum()),
                   "n_mutual": len(mut), "partner_depth": depth})
    log(f"{len(pairs):,} pairs; {len(mut):,} mutual with shared >= {MIN_SHARED}; partner depth {depth}")


def stage_show(n=6, layers=(12, 20, 28, 36)):
    mut = mutual_pairs()
    sub = mut[mut.g_layer.isin(layers)]
    lab = {}

    def label(m, L, nn, p):
        if (m, L) not in lab:
            t = pq.read_table(catalog.neuron_table("labels", L, M[m]), columns=["neuron", "pole", "fires"]).to_pandas()
            lab[(m, L)] = {(r.neuron, r.pole): r.fires for r in t.itertuples()}
        return lab[(m, L)].get((nn, p), "?")
    q = sub.credit.quantile([1 / 3, 2 / 3]).values
    for name, s in (("low", sub[sub.credit < q[0]]), ("mid", sub[(sub.credit >= q[0]) & (sub.credit < q[1])]),
                    ("high", sub[sub.credit >= q[1]])):
        print(f"=== {name} credit ({n} of {len(s)})")
        for r in s.sample(n, random_state=7).itertuples():
            print(f" G L{r.g_layer} n{r.g_neuron}{'+' if r.g_pole > 0 else '-'} / Q L{r.q_layer} n{r.q_neuron}"
                  f"{'+' if r.q_pole > 0 else '-'}  shared {r.shared} credit {r.credit:.1f}")
            print(f"   G: {label('gemma', r.g_layer, r.g_neuron, r.g_pole)[:110]}")
            print(f"   Q: {label('qwen', r.q_layer, r.q_neuron, r.q_pole)[:110]}")


# ------------------------------------------------------------------------------------------------ maps

def stage_maps(pairs_=((12, 8), (20, 14), (28, 22), (36, 28)), eps=1e-3, ns=3000):
    A, B = M["gemma"], M["qwen"]
    g0 = torch.Generator().manual_seed(0)
    va, vb = catalog.vocab(A), catalog.vocab(B)
    da = {va[i]: i for i in catalog.kept(A).tolist()}
    db = {vb[i]: i for i in catalog.kept(B).tolist()}
    shared = sorted(set(da) & set(db))
    ia, ib = torch.tensor([da[s] for s in shared]), torch.tensor([db[s] for s in shared])
    sh = torch.randperm(len(shared), generator=torch.Generator().manual_seed(2))

    def unemb(m, idx):
        nm = arch.names(m)
        U = (tensors(m, [nm["unembed"]])[nm["unembed"]].float() * arch.final_scale(m))[idx]
        return U - U.mean(0)
    UA, UB = unemb(A, ia), unemb(B, ib)
    CU = {"AB": UA.T @ UB, "BB": UB.T @ UB, "ABnull": UA.T @ UB[sh]}
    del UA, UB
    JA = arch.lens_means(A, *arch.fits(A), parts=("J_out",))["J_out"]
    JB = arch.lens_means(B, *arch.fits(B), parts=("J_out",))["J_out"]

    def cov_fit(PA, PB, ab="AB"):
        G = PB.T @ CU["BB"] @ PB
        return torch.linalg.solve(G + eps * G.diagonal().mean() * torch.eye(len(G)), (PA.T @ CU[ab] @ PB).T)

    facts = pd.read_parquet(KT / "facts.parquet")
    keys = {m: torch.load(KT / f"keys_{m}.pt", weights_only=False) for m in M}
    both = (keys["qwen"]["recall"] & keys["gemma"]["recall"]).numpy()
    sub = np.array([zlib.crc32(s.encode()) % 100 for s in facts.subject])
    train = torch.from_numpy(np.where(both & (sub < 60))[0])
    data, _, _ = paired()

    def state_map(HA, HB, fA, fB):
        ok = (HA.norm(dim=1) < 5 * HA.norm(dim=1).median()) & (HB.norm(dim=1) < 5 * HB.norm(dim=1).median())
        ZA, ZB = HA[ok] * fA, HB[ok] * fB
        return procrustes((ZB - ZB.mean(0)).T @ (ZA - ZA.mean(0))).float()

    def rand_rot(dB, dA):
        Q, _ = torch.linalg.qr(torch.randn(max(dA, dB), min(dA, dB), generator=g0, dtype=torch.float64))
        return (Q if dB >= dA else Q.T).float()

    def tokset(s, k=5):
        import re
        return set(re.findall(r"'((?:[^'\\]|\\.)*)'×", s or "")[:k])

    def acts_of(m, L):
        t = pq.read_table(catalog.neuron_table("acts", L, M[m]),
                          columns=["neuron", "pole", "act_top", "peak_tokens", "neg_lobe"]).to_pylist()
        return {(r["neuron"], r["pole"]): r for r in t}

    def lobes_of(act, f):
        return torch.tensor([-1.0 if act[(n, p)]["neg_lobe"] > 0.5 else 1.0 for p in (1, -1) for n in range(f)])

    def sample(act):
        cand = [k for k, r in act.items() if r["act_top"] >= 0.05 and tokset(r["peak_tokens"])]
        return [cand[i] for i in torch.randperm(len(cand), generator=torch.Generator().manual_seed(0))[:ns].tolist()]

    def score(pick, partners, actA, actB):
        j = []
        for k, q in zip(pick, partners):
            a, b = tokset(actA[k]["peak_tokens"]), tokset(actB[q]["peak_tokens"]) if q in actB else set()
            j.append(len(a & b) / len(a | b) if a and b else float("nan"))
        j = torch.tensor(j)
        return {"peak": round(float(j.nanmean()), 4), "peak>0": round(float((j > 0).float().mean()), 4),
                "distinct": round(len(set(partners)) / len(partners), 3)}

    rows = []
    for la, lb in pairs_:
        sA, sB = metric.s2(A, "out", la).sqrt(), metric.s2(B, "out", lb).sqrt()
        fA, fB = (1 / sA).double(), (1 / sB).double()
        KA = keys["gemma"]["keys"][train, keys["gemma"]["layers"].index(la)].double() * fA
        KB = keys["qwen"]["keys"][train, keys["qwen"]["layers"].index(lb)].double() * fB
        maps = {"U": cov_fit(torch.diag(sA), torch.diag(sB)),
                "R": cov_fit(JA[la] * sA[None, :], JB[lb] * sB[None, :]),
                "null": cov_fit(JA[la] * sA[None, :], JB[lb] * sB[None, :], "ABnull"),
                "key": procrustes((KB - KB.mean(0)).T @ (KA - KA.mean(0))).float(),
                "text": state_map(data["gemma"][la].double(), data["qwen"][lb].double(), fA, fB),
                "rot": rand_rot(len(sB), len(sA))}
        row = {"LA": la, "LB": lb, "train_keys": len(train)}
        actA, actB = acts_of("gemma", la), acts_of("qwen", lb)
        WA = neurons.directions(A, la)["write"].float() / sA[:, None]
        WB = neurons.directions(B, lb)["write"].float() / sB[:, None]
        WB = WB / WB.norm(dim=0, keepdim=True)
        pick = sample(actA)
        nA = torch.tensor([n for n, _ in pick])
        sgn = torch.tensor([1.0 if p == 1 else -1.0 for _, p in pick])
        for name, Mx in maps.items():
            x = (Mx @ WA[:, nA]) * sgn[None, :]
            cos = (x / x.norm(dim=0, keepdim=True)).T @ WB
            best = cos.abs().argmax(1)
            bp = torch.where(cos.gather(1, best[:, None]).squeeze(1) > 0, 1, -1)
            row[f"W:{name}"] = {**score(pick, [(int(b), int(p)) for b, p in zip(best, bp)], actA, actB),
                                "bestcos": round(float(cos.abs().max(1).values.median()), 4)}
        rp = torch.randint(0, WB.shape[1], (len(pick),), generator=g0)
        row["W:random"] = score(pick, [(int(b), 1 if i % 2 else -1) for i, b in enumerate(rp)], actA, actB)
        actA, actB = acts_of("gemma", la + 1), acts_of("qwen", lb + 1)
        fa, fb = neurons.n_neurons(A, la + 1), neurons.n_neurons(B, lb + 1)
        CA = neurons.poles(A, la + 1, lobes_of(actA, fa))["cov"] * sA[None, :]
        CB = neurons.poles(B, lb + 1, lobes_of(actB, fb))["cov"] * sB[None, :]
        CB = CB / CB.norm(dim=1, keepdim=True)
        pick = sample(actA)
        rA = torch.tensor([n if p == 1 else fa + n for n, p in pick])
        for name in ("key", "text", "rot"):
            x = CA[rA] @ maps[name].T
            cos = (x / x.norm(dim=1, keepdim=True)) @ CB.T
            best = cos.argmax(1)
            row[f"S:{name}"] = {**score(pick, [(int(b) % fb, 1 if int(b) < fb else -1) for b in best], actA, actB),
                                "bestcos": round(float(cos.max(1).values.median()), 4)}
        rp = torch.randint(0, 2 * fb, (len(pick),), generator=g0)
        row["S:random"] = score(pick, [(int(b) % fb, 1 if int(b) < fb else -1) for b in rp], actA, actB)
        rows.append(row)
        log(json.dumps(row))
        save("maps", rows)


# ------------------------------------------------------------------------------------------------ unitmap

IL_PAIRS = [(4, 6), (8, 12), (14, 20), (22, 28), (28, 36)]  # (Qwen, Gemma): illumination's layers


def lobes(m, L):
    t = pq.read_table(catalog.neuron_table("acts", L, M[m]), columns=["neuron", "pole", "neg_lobe"]).to_pandas()
    f = neurons.n_neurons(M[m], L)
    lob = torch.ones(2 * f)
    nn = t.neuron.values.astype(np.int64)
    lob[torch.from_numpy(np.where(t.pole.values > 0, nn, f + nn))] = torch.from_numpy(
        np.where(t.neg_lobe.values > 0.5, -1.0, 1.0).astype(np.float32))
    return lob


def unit_vectors(m, rows, L0):
    """[n, d] writes and read rows of the poles in rows (layer, neuron, pole), unit vectors in the metric frame at
    L0's output (writes / s, read covectors ⊙ s)."""
    s = metric.s2(M[m], "out", L0).sqrt()
    W, R = torch.zeros(len(rows), len(s)), torch.zeros(len(rows), len(s))
    rows = rows.reset_index(drop=True)
    for L, grp in rows.groupby("layer"):
        f = neurons.n_neurons(M[m], int(L))
        pl = neurons.poles(M[m], int(L), lobes(m, int(L)))
        n = torch.from_numpy(grp.neuron.values.astype(np.int64))
        p = torch.from_numpy(grp.pole.values.astype(np.float32))
        ix = torch.from_numpy(grp.index.values.astype(np.int64))
        W[ix] = (pl["write"].float()[:, n] * p[None, :]).T / s
        R[ix] = pl["cov"].float()[torch.where(p > 0, n, f + n)] * s
        del pl
    return W / W.norm(dim=1, keepdim=True), R / R.norm(dim=1, keepdim=True)


def stage_unitmap(win=3):
    mut = mutual_pairs()
    data, even, odd = paired()
    rd = {m: IL.Reader(m) for m in M}
    g = torch.Generator().manual_seed(0)
    res = {"min_shared": MIN_SHARED, "win": win, "n_mutual": len(mut), "pairs": {}}
    for Lq, Lg in IL_PAIRS:
        a = mut[(mut.g_layer - Lg).abs().le(win) & (mut.q_layer - Lq).abs().le(win)]
        ga = pd.DataFrame({"layer": a.g_layer.values, "neuron": a.g_neuron.values, "pole": a.g_pole.values})
        qa = pd.DataFrame({"layer": a.q_layer.values, "neuron": a.q_neuron.values, "pole": a.q_pole.values})
        WA, RA = unit_vectors("gemma", ga, Lg)
        WB, RB = unit_vectors("qwen", qa, Lq)
        w = torch.tensor(a.credit.values, dtype=torch.float64)
        XA, XB, ww = torch.cat([WA, RA]).double(), torch.cat([WB, RB]).double(), torch.cat([w, w])
        Mu = (XB * ww[:, None]).T @ XA
        perm = torch.randperm(len(XB), generator=g)
        Ms = (XB[perm] * ww[perm, None]).T @ XA
        F = IL.fit(data, "gemma", "qwen", Lg, Lq, even, odd, g)
        Mt = F["ZB"].T @ F["ZA"]
        maps = {"text": F["R"].double(), "unit": procrustes(Mu), "both": procrustes(Mt / Mt.norm() + Mu / Mu.norm()),
                "shuffled": procrustes(Ms)}
        row = {"anchors": len(a), "anchor_cos": {k: float(((XA @ R.T) * XB).sum(1).mean()) for k, R in maps.items()}}
        # how much state variance lies along the anchors' directions (metric frame, even documents)
        row["variance"] = {}
        for m, L, X in (("gemma", Lg, (WA, RA)), ("qwen", Lq, (WB, RB))):
            H = data[m][L].double()
            ok = (H.norm(dim=1) < 5 * H.norm(dim=1).median()) & even
            Z = (H[ok] - H[ok].mean(0)) * metric.s2(M[m], "out", L).double().rsqrt()
            Sig = Z.T @ Z / len(Z)
            avg = Sig.trace() / len(Sig)
            top = torch.linalg.eigh(Sig)[1][:, -256:]
            rnd = torch.randn(2000, len(Sig), generator=g, dtype=torch.float64)
            rnd /= rnd.norm(dim=1, keepdim=True)
            for name, V in zip(("writes", "reads"), X):
                V = V.double()
                row["variance"][f"{m}_{name}"] = {
                    "ratio": float((((V @ Sig) * V).sum(1) / avg).median()),
                    "ratio_random": float((((rnd @ Sig) * rnd).sum(1) / avg).median()),
                    "top256": float((V @ top).pow(2).sum(1).median()),
                    "top256_random": float((rnd @ top).pow(2).sum(1).median())}
        log(f"G L{Lg} <-> Q L{Lq}: {len(a):,} anchors; anchor cos {row['anchor_cos']}; variance {row['variance']}")
        for donor, recip, La, Lb in (("gemma", "qwen", Lg, Lq), ("qwen", "gemma", Lq, Lg)):
            Fd = IL.fit(data, donor, recip, La, Lb, even, odd, g)
            PA, _ = IL.parts(rd[donor], La, Fd["HA"][Fd["tr"]] - Fd["muA"], g)
            PB, _ = IL.parts(rd[recip], Lb, Fd["HB"][Fd["tr"]] - Fd["muB"], g)
            zA, zB, fA, fB, s = Fd["zA"], Fd["zB"], Fd["fA"], Fd["fB"], Fd["s"]
            nA, nB = data["next"][donor][Fd["te"]], data["next"][recip][Fd["te"]]
            out = {"own": {k: IL.summ(IL.dev_ranks(rd[donor], La, PA[k](zA), nA))["median"]
                           for k in ("full", "c", "d", "dark")},
                   "recipient_own": {k: IL.summ(IL.dev_ranks(rd[recip], Lb, PB[k](zB), nB))["median"]
                                     for k in ("full", "c", "d", "dark")}}
            for name, R in maps.items():
                Rd = R if donor == "gemma" else R.T
                mp = lambda z, Rd=Rd: (s * (z * fA) @ Rd.T) / fB
                e_all = IL.energy(rd[recip], Lb, mp(zA))
                out[name] = {"rho2": {k: round(v["rho2"], 3) for k, v in IL.alignment({**Fd, "R": Rd},
                                                                                       rd[recip].sect[Lb]).items()},
                             "reads": {k: IL.summ(IL.dev_ranks(rd[recip], Lb, mp(PA[k](zA)), nB))["median"]
                                       for k in ("full", "c", "d", "dark")} if name != "shuffled" else None,
                             "dark_energy_share": round(IL.energy(rd[recip], Lb, mp(PA["dark"](zA))) / e_all, 3)}
                log(f"  {donor} L{La} -> {recip} L{Lb} {name:8s} {out[name]}")
            row[f"{donor}->{recip}"] = out
        res["pairs"][f"G{Lg}-Q{Lq}"] = row
        save("unitmap", res)


# ------------------------------------------------------------------------------------------------ acts, corr

def stage_acts():
    mut = mutual_pairs()
    neur = {"gemma": {int(L): np.unique(g.g_neuron.values) for L, g in mut.groupby("g_layer")},
            "qwen": {int(L): np.unique(g.q_neuron.values) for L, g in mut.groupby("q_layer")}}
    rows = IL.paired(IL.texts(IL.N_DOCS))
    n_pos = sum(len(r["pos"]) for r in rows)
    assert n_pos == len(torch.load(IL.OUT / "paired.pt", weights_only=False, mmap=True)["doc"])
    res = {"neurons": neur}
    for m, key, side in (("qwen", "q", 0), ("gemma", "g", 1)):
        lm, stack = arch.load_model(M[m], IL.DEV, eager=False)
        nl = len(stack.layers)
        A, rms, cap, hooks = {L: [] for L in neur[m]}, [], {}, []
        for L in range(nl):
            mod = stack.layers[L].get_submodule(anatomy.layer_parts(M[m], L).down)
            keep = torch.tensor(neur[m].get(L, np.zeros(0)).astype(np.int64), dtype=torch.long, device=IL.DEV)

            def hook(mod, inp, out, L=L, keep=keep):
                cap[L] = (inp[0][0][:, keep] if len(keep) else None, out[0].float().pow(2).mean(-1).sqrt())
            hooks.append(mod.register_forward_hook(hook))
        with torch.inference_mode():
            for r in rows:
                stack(input_ids=torch.tensor([r[key]], device=IL.DEV), use_cache=False)
                ix = torch.tensor([p[side] for p in r["pos"]], device=IL.DEV)
                for L in A:
                    A[L].append(cap[L][0][ix].to(torch.float16).cpu())
                rms.append(torch.stack([cap[L][1][ix] for L in range(nl)], 1).cpu())
        for h in hooks:
            h.remove()
        res[m] = {L: torch.cat(v) for L, v in A.items()}
        res[f"{m}_rms"] = torch.cat(rms)
        log(f"{m}: {len(res[m])} layers of anchor neurons at {n_pos} positions")
        del lm, stack
        if IL.DEV == "mps":
            torch.mps.empty_cache()
    torch.save(res, OUT / "acts.pt")


def stage_corr(k=200):
    ua = torch.load(OUT / "acts.pt", weights_only=False, mmap=True)
    mut = mutual_pairs().reset_index(drop=True)
    rng = np.random.default_rng(0)

    def poles_(m, L, n, p):
        cols = np.searchsorted(ua["neurons"][m][L], n)
        return (ua[m][L][:, torch.from_numpy(cols)].float() * torch.from_numpy(p.astype(np.float32))).clamp_min(0)

    def stats(a, b):
        za, zb = a - a.mean(0), b - b.mean(0)
        rho = (za * zb).sum(0) / (za.norm(dim=0) * zb.norm(dim=0)).clamp_min(1e-12)
        ta, tb = a.topk(k, dim=0).indices, b.topk(k, dim=0).indices
        ov = torch.tensor([len(np.intersect1d(ta[:, i].numpy(), tb[:, i].numpy())) / k for i in range(a.shape[1])])
        return rho, ov, ((a > 0).sum(0) >= 20) & ((b > 0).sum(0) >= 20)

    out = {"rho": [], "ov": [], "rho0": [], "ov0": [], "live": [], "credit": [], "g_layer": []}
    for (Lg, Lq), grp in mut.groupby(["g_layer", "q_layer"]):
        if len(grp) < 20:
            continue
        a = poles_("gemma", int(Lg), grp.g_neuron.values, grp.g_pole.values)
        b = poles_("qwen", int(Lq), grp.q_neuron.values, grp.q_pole.values)
        r, o, live = stats(a, b)
        r0, o0, _ = stats(a, b[:, torch.from_numpy(rng.permutation(len(grp)))])
        for key, v in (("rho", r), ("ov", o), ("rho0", r0), ("ov0", o0), ("live", live)):
            out[key].append(v)
        out["credit"].append(torch.from_numpy(grp.credit.values.astype(np.float32)))
        out["g_layer"].append(torch.full((len(grp),), int(Lg)))
    o = {key: torch.cat(v) for key, v in out.items()}
    torch.save(o, OUT / "corr.pt")
    lv = o["live"]
    q = torch.quantile(o["credit"][lv], torch.tensor([1 / 3, 2 / 3]))

    def summ(sel):
        return {"n": int(sel.sum()), "rho": float(o["rho"][sel].median()), "rho_null": float(o["rho0"][sel].median()),
                ">0.3": float((o["rho"][sel] > 0.3).float().mean()), ">0.3_null": float((o["rho0"][sel] > 0.3).float().mean()),
                ">0.5": float((o["rho"][sel] > 0.5).float().mean()),
                "top_overlap": float(o["ov"][sel].median()), "top_overlap_null": float(o["ov0"][sel].median())}
    res = {"pairs": len(lv), "all": summ(lv), "low_credit": summ(lv & (o["credit"] < q[0])),
           "high_credit": summ(lv & (o["credit"] >= q[1])),
           "by_gemma_layers": {f"{lo}-{hi - 1}": summ(lv & (o["g_layer"] >= lo) & (o["g_layer"] < hi))
                               for lo, hi in ((0, 8), (8, 16), (16, 24), (24, 32), (32, 40), (40, 48))}}
    save("corr", res)
    log(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------ translate

def stage_translate(back=5):
    data, even, odd = paired()
    ua = torch.load(OUT / "acts.pt", weights_only=False)
    mut = mutual_pairs()
    rd = {m: IL.Reader(m) for m in M}
    g = torch.Generator().manual_seed(0)
    side = {"gemma": ("g_layer", "g_neuron", "g_pole"), "qwen": ("q_layer", "q_neuron", "q_pole")}
    tops, Ws = {}, {}
    N = len(data["doc"])

    def act_top(m, L):
        if (m, L) not in tops:
            t = pq.read_table(catalog.neuron_table("acts", L, M[m]), columns=["neuron", "pole", "act_top"]).to_pandas()
            tops[(m, L)] = dict(zip(zip(t.neuron.values, t.pole.values), t.act_top.values))
        return tops[(m, L)]

    def writes(m, L):
        if (m, L) not in Ws:
            Ws[(m, L)] = neurons.directions(M[m], L)["write"].float()
        return Ws[(m, L)]

    def contribution(m, rows, acts_from=None, scale=None):
        """[N, d] raw: Σ over rows (layer, neuron, pole) of pole activation × write (Gemma's / its MLP-output rms);
        acts_from: (model, rows) whose activations drive it; scale multiplies them."""
        am, arows = acts_from or (m, rows)
        out = torch.zeros(N, writes(m, 0).shape[0])
        rows, arows = rows.reset_index(drop=True), arows.reset_index(drop=True)
        for L in sorted(rows.layer.unique()):
            ix = np.where(rows.layer.values == L)[0]
            r, a = rows.iloc[ix], arows.iloc[ix]
            acts = torch.zeros(N, len(ix))
            for La in sorted(a.layer.unique()):
                j = np.where(a.layer.values == La)[0]
                cols = np.searchsorted(ua["neurons"][am][int(La)], a.neuron.values[j])
                x = ua[am][int(La)][:, torch.from_numpy(cols)].float()
                acts[:, torch.from_numpy(j)] = (x * torch.from_numpy(a.pole.values[j].astype(np.float32))).clamp_min(0)
            if scale is not None:
                acts = acts * torch.from_numpy(scale[ix].astype(np.float32))
            w = writes(m, int(L))[:, torch.from_numpy(r.neuron.values.astype(np.int64))]
            w = w * torch.from_numpy(r.pole.values.astype(np.float32))[None, :]
            if m == "gemma":
                acts = acts / ua["gemma_rms"][:, int(L), None].clamp_min(1e-6)
            out += acts @ w.T
        return out

    def centred(x):
        return x - x[even].mean(0)

    def read(m, L, x, who):
        return IL.summ(IL.dev_ranks(rd[m], L, x[odd], data["next"][who][odd]))

    def frame_rows(df, m):
        a, b, c = side[m]
        return pd.DataFrame({"layer": df[a].values, "neuron": df[b].values, "pole": df[c].values})

    res = {}
    for Lq, Lg in IL_PAIRS:
        for src, rec, Ls, Lr in (("gemma", "qwen", Lg, Lq), ("qwen", "gemma", Lq, Lg)):
            sub = mut[(mut[side[src][0]] <= Ls) & (mut[side[src][0]] > Ls - back)].reset_index(drop=True)
            rs, rr = frame_rows(sub, src), frame_rows(sub, rec)
            kappa = np.array([act_top(rec, int(L))[(n, p)] / max(act_top(src, int(L2))[(n2, p2)], 1e-6)
                              for L, n, p, L2, n2, p2 in zip(rr.layer, rr.neuron, rr.pole, rs.layer, rs.neuron, rs.pole)])
            s = metric.s2(M[src], "out", Ls).sqrt()
            A = rd[src].A(Ls).cpu().float()
            bright = np.zeros(len(rs))
            for L in sorted(rs.layer.unique()):
                ix = np.where(rs.layer.values == L)[0]
                w = writes(src, int(L))[:, torch.from_numpy(rs.neuron.values[ix].astype(np.int64))]
                bright[ix] = (((A @ w) * w).sum(0) / (w / s[:, None]).pow(2).sum(0)).numpy()
            q1, q2 = np.quantile(bright, [1 / 3, 2 / 3])
            subsets = {"all": np.arange(len(rs)), "dark": np.where(bright < q1)[0], "bright": np.where(bright >= q2)[0]}
            F = IL.fit(data, src, rec, Ls, Lr, even, odd, g)
            key = f"{src}{Ls}->{rec}{Lr}"
            res[key] = {"anchors": len(rs)}
            for name, ix in subsets.items():
                a_s, a_r, k = rs.iloc[ix], rr.iloc[ix], kappa[ix]
                perm = np.random.default_rng(0).permutation(len(ix))
                own = centred(contribution(src, a_s))
                units = centred(contribution(rec, a_r, acts_from=(src, a_s), scale=k))
                shuf = centred(contribution(rec, a_r.iloc[perm], acts_from=(src, a_s), scale=k[perm]))
                partner = centred(contribution(rec, a_r))
                text = (F["s"] * (own.double() * F["fA"]) @ F["R"].T / F["fB"]).float()
                cos = torch.nn.functional.cosine_similarity
                row = {"n": len(ix), "own": read(src, Ls, own, src), "units": read(rec, Lr, units, rec),
                       "shuffled": read(rec, Lr, shuf, rec), "text": read(rec, Lr, text, rec),
                       "partner": read(rec, Lr, partner, rec),
                       "cos_units_partner": float(cos(units[odd], partner[odd]).median())}
                res[key][name] = row
                log(f"{key} {name:6s} n={len(ix):5d} | " + " ".join(
                    f"{v} {row[v]['median']:.0f}" for v in ("own", "units", "shuffled", "text", "partner"))
                    + f" | cos(units, partner) {row['cos_units_partner']:.2f}")
            save("translate", res)
            Ws.clear()


STAGES = {"match": stage_match, "show": stage_show, "maps": stage_maps, "unitmap": stage_unitmap, "acts": stage_acts,
          "corr": stage_corr, "translate": stage_translate}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES))
    STAGES[ap.parse_args().stage]()
