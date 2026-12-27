"""Synthetic OV units in an ungated attention: one ICA basis for a head's values and outputs, or one each?

An ungated head's value space has no preferred basis (findings §31: its output channels sit at a rotation's level), so
units there would be fitted, as K and Q neurons are (§35). A value unit ``V_j(s) = w_j · v_s`` reaches the output as
``Σ_s p_ts V_j(s)`` and writes ``W_O a_j``, exactly (RoPE never touches values), so one basis can serve both sides,
fused. The outputs ``o_t = Σ_s p_ts v_s`` live in the same space as the values (a query head's, its key-value head's),
but they are what the attention selects and averages, so their independent directions need not be the values'.

Per head, ``logcosh`` FastICA (``kq_neurons.fit``) on the even documents of each side:

- ``V``: a key-value head's values (``v_proj``'s output),
- ``O``: each query head's output (the output projection's input),
- ``joint``: the key-value head's values and its query heads' outputs pooled, one fused basis,

and on the odd documents, held out, per side the median excess kurtosis of the live units of each basis applied there
(``V`` on outputs: ``w_j · o_t``, a value unit as the output carries it), against the native coordinates and a random
rotation of the whitened data; each fit's ``stability`` (its patterns' best ``|cos|`` against a fit on the odd
documents); ``cross``, each ``O`` pattern's best ``|cos|`` with the ``V`` patterns of its key-value head fitted on the
other half (across halves, as the stabilities are, so near them says one basis); and ``N = W_O_basis A_V``, the change of basis from value units (averaged by the attention) to
output units, each column weighted by its averaged value unit's spread on the outputs: per output unit the strongest
value unit's share of its variance, the participation ratio, and the best one-to-one pairing's share (as
``kq_pairs.py``), each against a randomly rotated ``V`` basis.

On the first ``--docs`` DCLM activation documents of 512 tokens, past the first 4 positions, fp32, as
``attn_privilege.py``; every ``--every``-th layer. Into ``data/summary/ov_bases_<model>.json``.

    NEURON_LENS_MODEL=Qwen/Qwen3-1.7B python scripts/checks/ov_bases.py [--docs 128] [--every 3]
"""
import argparse
import json
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from transformers import AutoModelForCausalLM, AutoTokenizer

from relp.adapters import decoder_stack
from rslens import ica as rslens_ica

from neuron_lens.models import registry
from neuron_lens.data.catalog import MODEL
from neuron_lens.data.corpus import lens_docs
from neuron_lens.paths import CORPUS_DIR, SUMMARY

SEQ, SKIP = 512, 4


def kurt(Y):
    return rslens_ica.moments(Y)[0]


def baselines(X, seed=0):
    """Median excess kurtosis of ``X``'s native coordinates and of a random rotation of its whitened live subspace."""
    Xc = X.double() - X.double().mean(0)
    e, U = torch.linalg.eigh(Xc.T @ Xc / (len(X) - 1))
    e, U = e.flip(0), U.flip(1)
    r = int((e > 1e-4 * e[0]).sum())
    Z = Xc @ (U[:, :r] / e[:r].sqrt()[None])
    return float(kurt(Xc).median()), float(kurt(Z @ rslens_ica._random_rotation(r, seed).T).median())


def live(f):
    return f["filters"][:f["rank"]], f["patterns"][:, :f["rank"]]


def on(f, X):
    """Median excess kurtosis of fit ``f``'s live units on ``X``."""
    W, _ = live(f)
    return float(kurt(X.double() @ W.T).median())


def concentration(N):
    m2 = N ** 2
    r, c = linear_sum_assignment(-m2)
    rows = m2.sum(1)
    return {"top1": float(np.median(m2.max(1) / rows)), "pr": float(np.median(rows ** 2 / (m2 ** 2).sum(1))),
            "match": float(m2[r, c].sum() / m2.sum())}


def n_stats(fo, fv, O_held, rng, draws=4):
    """``N`` from value units to output units (module docstring), and the same for randomly rotated value units."""
    Wo, _ = live(fo)
    Wv, Av = live(fv)
    Oc = O_held.double() - O_held.double().mean(0)

    def one(Wv_, Av_):
        spread = (Oc @ Wv_.T).std(0)  # each value unit as the attention averages it, on the held-out outputs
        return concentration(((Wo @ Av_) * spread[None]).numpy())
    out = one(Wv, Av)
    ctrl = []
    for _ in range(draws):
        Q, _r = np.linalg.qr(rng.standard_normal((Wv.shape[0],) * 2))
        Q = torch.from_numpy(Q)
        ctrl.append(one(Q.T @ Wv, Av @ Q))  # a rotation of the whitened value units: W → QᵀW, A → AQ
    return out | {f"{k}_control": float(np.median([c[k] for c in ctrl])) for k in out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=128)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL)
    docs = lens_docs(CORPUS_DIR / "act-dclm.jsonl", tok, args.docs, SEQ, 128)
    lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(args.device).eval().requires_grad_(False)
    stack = decoder_stack(lm)
    cfg = registry.text_config(MODEL)
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    G, H = cfg.num_key_value_heads, cfg.num_attention_heads
    rep = H // G
    layers = list(range(0, len(stack.layers), args.every))
    got = {(side, l): [[], []] for side in "vo" for l in layers}
    part = [0]
    hooks = []
    for l in layers:
        at = stack.layers[l].self_attn
        hooks.append(at.v_proj.register_forward_hook(
            lambda m, a, out, l=l: got["v", l][part[0]].append(out[0, SKIP:].float().cpu().view(-1, G, hd))))
        hooks.append(at.o_proj.register_forward_pre_hook(
            lambda m, a, l=l: got["o", l][part[0]].append(a[0][0, SKIP:].float().cpu().view(-1, H, hd))))
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i, ids in enumerate(docs):
            part[0] = i % 2
            lm(input_ids=torch.as_tensor(ids)[None].to(args.device), use_cache=False)
    for h in hooks:
        h.remove()
    del lm
    print(f"{time.strftime('%H:%M:%S')} {len(docs)} documents in {time.perf_counter() - t0:.0f}s", flush=True)
    rng = np.random.default_rng(0)
    out = {"model": MODEL, "docs": len(docs), "layers": {}}
    for l in layers:
        t1 = time.perf_counter()
        V = [torch.cat(x) for x in got["v", l]]  # [even, odd], each [N, G, hd]
        O = [torch.cat(x) for x in got["o", l]]
        rows = []
        for g in range(G):
            hs = range(g * rep, (g + 1) * rep)
            fv = [rslens_ica.fit_ica_basis(V[p][:, g], seed=p, device=args.device) for p in (0, 1)]
            fo = {h: [rslens_ica.fit_ica_basis(O[p][:, h], seed=p, device=args.device) for p in (0, 1)] for h in hs}
            fj = rslens_ica.fit_ica_basis(torch.cat([V[0][:, g], *[O[0][:, h] for h in hs]]), seed=0, device=args.device)
            v_nat, v_rot = baselines(V[1][:, g])
            row = {"kv_head": g, "v": {"native": v_nat, "rotation": v_rot, "V": on(fv[0], V[1][:, g]),
                                       "O": float(np.mean([on(fo[h][0], V[1][:, g]) for h in hs])),
                                       "joint": on(fj, V[1][:, g])},
                   "stability_V": float(rslens_ica.best_cos(live(fv[0])[1], live(fv[1])[1]).median()), "heads": []}
            for h in hs:
                o_nat, o_rot = baselines(O[1][:, h])
                row["heads"].append({
                    "head": h, "o": {"native": o_nat, "rotation": o_rot, "O": on(fo[h][0], O[1][:, h]),
                                     "V": on(fv[0], O[1][:, h]), "joint": on(fj, O[1][:, h])},
                    "stability_O": float(rslens_ica.best_cos(live(fo[h][0])[1], live(fo[h][1])[1]).median()),
                    "cross": float(torch.cat([rslens_ica.best_cos(live(fo[h][p])[1], live(fv[1 - p])[1]) for p in (0, 1)]).median()),
                    "N": n_stats(fo[h][0], fv[0], O[1][:, h], rng)})
            rows.append(row)
        out["layers"][l] = rows
        med = lambda xs: float(np.median(xs))  # noqa: E731
        heads = [x for r in rows for x in r["heads"]]
        v = {k: med([r["v"][k] for r in rows]) for k in rows[0]["v"]}
        o = {k: med([x["o"][k] for x in heads]) for k in heads[0]["o"]}
        n = {k: med([x["N"][k] for x in heads]) for k in heads[0]["N"]}
        print(f"L{l} values: " + ", ".join(f"{k} {x:.2f}" for k, x in v.items())
              + " | outputs: " + ", ".join(f"{k} {x:.2f}" for k, x in o.items()), flush=True)
        print(f"     stability V {med([r['stability_V'] for r in rows]):.2f}, O {med([x['stability_O'] for x in heads]):.2f}, "
              f"cross O↔V {med([x['cross'] for x in heads]):.2f}; N: top value unit {n['top1']:.0%} (control "
              f"{n['top1_control']:.0%}), partners {n['pr']:.1f} ({n['pr_control']:.1f}), one-to-one {n['match']:.0%} "
              f"({n['match_control']:.0%}); {time.perf_counter() - t1:.0f}s", flush=True)
        del V, O
    p = SUMMARY / f"ov_bases_{registry.stem(MODEL)}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
