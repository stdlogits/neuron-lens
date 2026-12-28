"""How K and Q neurons pair (findings §35): each query head's ``M = scale · Bᵀ A`` (``kq_neurons.pairs``), Q neuron
``i`` by K neuron ``j`` of its key-value head, live units only. Both sides are at unit variance, so ``M_ij²`` is pair
``(i, j)``'s share of the logit's variance were the units independent, and ``M`` is in logit units.

Per query head:

- ``match``: the best one-to-one pairing's share of ``Σ M²`` (``linear_sum_assignment``; a diagonal ``M``, the dual
  basis, gives 1),
- ``top1_q``, ``pr_q``: per Q neuron (a row), its strongest K neuron's share of the row's ``Σ M²`` and the row's
  participation ratio ``(Σ M²)² / Σ M⁴`` (1: one partner; 128 Gaussian entries give about 43), the medians;
- ``top1_k``, ``pr_k``: the same per K neuron (a column);
- ``row_cv``: how unequal the Q neurons' row norms are (the coefficient of variation of ``Σ_j M_ij²``);
- ``beta``: the average query's pull on each K neuron (``|β_j|``, median), against the median row norm ``|M_i·|``;

each with ``_control``, the same for ``Oᵀ M`` with ``O`` a uniformly random rotation of the Q neurons' whitened basis
(a query basis with no preference, so no structure ``M`` owes to the queries' own ICA), the median over ``--draws``
rotations. Written to ``data/summary/kq_pairs_<model>.json`` with the top pairs of each head.

    python scripts/checks/kq_pairs.py [--draws 8]
"""
import argparse
import json

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from neuron_lens.models import geometry, registry
from neuron_lens.units import kq as kq_neurons
from neuron_lens.data.catalog import MODEL
from neuron_lens.units.heads import rope_mean
from neuron_lens.paths import DATA, SUMMARY


def stats(M: np.ndarray) -> dict:
    m2 = M ** 2
    r, c = linear_sum_assignment(-m2)
    rows, cols = m2.sum(1), m2.sum(0)
    return {"match": float(m2[r, c].sum() / m2.sum()),
            "top1_q": float(np.median(m2.max(1) / rows)), "pr_q": float(np.median(rows ** 2 / (m2 ** 2).sum(1))),
            "top1_k": float(np.median(m2.max(0) / cols)), "pr_k": float(np.median(cols ** 2 / (m2 ** 2).sum(0))),
            "row_cv": float(np.sqrt(rows).std() / np.sqrt(rows).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=8)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    acts_p = DATA / "acts" / f"{registry.stem(MODEL)}.pt"
    st_off = extra_inv = None
    if acts_p.exists():
        saved = torch.load(acts_p, weights_only=False, map_location="cpu", mmap=True)
        st_off = saved["state"]["total"].get("offset")
        extra_inv = saved["state"]["extra"].get("inv_freq")
    out = {}
    for layer in kq_neurons.layers(MODEL):
        geo = geometry.layout(MODEL)[layer]
        hd = geo.kd
        qh = geo.kv_heads if geo.deltanet else geo.q_heads
        rep = qh // geo.kv_heads
        inv = geometry.layer_inv_freq(extra_inv, MODEL, layer) if extra_inv is not None else None
        Rbar = None
        if inv is not None and st_off is not None:
            off = st_off[layer, :qh].float()
            Rbar = rope_mean(off, inv, hd, attn_scale=geometry.layer_rope_attn_scale(MODEL, layer))
        M, beta = (x.double().numpy() for x in kq_neurons.pairs(MODEL, layer, Rbar=Rbar))
        b = kq_neurons.basis(MODEL, layer)
        live_k, live_q = b["k"]["live"].view(-1, hd).numpy(), b["q"]["live"].view(-1, hd).numpy()
        rows = []
        for h in range(qh):
            g = h // rep
            m = M[h][live_q[h]][:, live_k[g]]
            s = stats(m)
            ctrl = []
            for _ in range(args.draws):
                O, _r = np.linalg.qr(rng.standard_normal((len(m), len(m))))
                ctrl.append(stats(O.T @ m))
            s |= {f"{k}_control": float(np.median([c[k] for c in ctrl])) for k in ctrl[0]}
            s["beta"] = float(np.median(np.abs(beta[h][live_k[g]])))
            s["row_norm"] = float(np.median(np.sqrt((m ** 2).sum(1))))
            top = np.argsort(-np.abs(M[h]), axis=None)[:16]
            s["top_pairs"] = [[int(h * hd + i), int(g * hd + j), float(M[h].flat[f])] for f in top for i, j in [divmod(int(f), hd)]]
            rows.append({"head": h, **s})
        out[layer] = rows
        med = lambda k: float(np.median([r[k] for r in rows]))  # noqa: E731
        print(f"L{layer}: one-to-one match carries {med('match'):.0%} of Σ M² (control {med('match_control'):.0%}); "
              f"a Q neuron's top partner {med('top1_q'):.0%} (control {med('top1_q_control'):.0%}), partners {med('pr_q'):.1f} "
              f"(control {med('pr_q_control'):.1f}); a K neuron's top partner {med('top1_k'):.0%} "
              f"(control {med('top1_k_control'):.0%}), partners {med('pr_k'):.1f} (control {med('pr_k_control'):.1f}); "
              f"row norm {med('row_norm'):.2f}, |β| {med('beta'):.2f}", flush=True)
    p = SUMMARY / f"kq_pairs_{registry.stem(MODEL)}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
