"""What K and Q neurons' matches pair (``docs/design.md``): at every top firing, the position on the other side of the channel's
strongest pairing (``17_firings.py --parts kq``, ``match_pos``) against a uniformly drawn earlier position as control.

Per layer and side, the share of firings whose match is

- ``same``: the same token as the firing's (a query finding an earlier copy of its token, a key found by a later one),
- ``induction``: the token after an earlier copy of the query's token (the key's previous token is the query's token),
- ``previous``: the query's previous position,
- ``near``: 1-3 positions from the firing,

and the median distance; each with the control's rate, a random position before the query (past the first). Written
to ``data/summary/kq_matches_<model>.json``.

    python scripts/checks/kq_matches.py
"""
import json

import numpy as np
import pyarrow.parquet as pq

from neuron_lens.models import registry
from neuron_lens.units import kq as kq_neurons
from neuron_lens.data.catalog import MODEL, column, documents, neuron_table
from neuron_lens.paths import SUMMARY


def rates(tok, q, k, k_local=None):
    """Per pair (query position q, key position k, both into tok): the four kinds, as booleans.
    ``k_local`` is the key's within-document position (defaults to ``k`` for single-document arrays);
    ``induction`` requires ``k_local >= 1`` so a match at local position 0 in document ``d > 0`` never
    reads the last token of document ``d - 1``."""
    kl = k if k_local is None else k_local
    return {"same": tok[k] == tok[q], "induction": (kl >= 1) & (tok[np.maximum(k - 1, 0)] == tok[q]),
            "previous": k == q - 1, "near": (q - k >= 1) & (q - k <= 3)}


def main() -> None:
    docs = documents()
    flat = np.concatenate([d.numpy() for d in docs])
    start = np.concatenate([[0], np.cumsum([len(d) for d in docs])[:-1]])
    rng = np.random.default_rng(0)
    out = {}
    for layer in kq_neurons.layers(MODEL):
        out[layer] = {}
        for side in "kq":
            t = pq.read_table(neuron_table("acts", layer, site=side), columns=["top_doc", "top_pos", "top_val"])
            s = pq.read_table(neuron_table("firings", layer, site=side), columns=["match_pos"])
            doc, pos, val = (column(t, c).numpy() for c in ("top_doc", "top_pos", "top_val"))
            m = column(s, "match_pos").numpy()
            ok = (val > 0) & (m >= 0)
            d, p, mp = doc[ok], pos[ok].astype(np.int64), m[ok].astype(np.int64)
            q, k = (p, mp) if side == "q" else (mp, p)  # the query's and the key's positions
            base = start[d]
            r = rates(flat, base + q, base + k, k_local=k)
            ctrl_k = 1 + (rng.random(len(q)) * np.maximum(q - 1, 1)).astype(np.int64)  # a random earlier key, past the first
            has = q >= 2
            c = rates(flat, base + q, base + ctrl_k, k_local=ctrl_k)
            out[layer][side] = {"firings": int(ok.sum()), "median_distance": float(np.median(q - k)),
                                **{kind: float(v.mean()) for kind, v in r.items()},
                                **{f"{kind}_control": float(v[has].mean()) for kind, v in c.items()}}
            row = out[layer][side]
            print(f"L{layer} {side}: " + ", ".join(f"{kind} {row[kind]:.1%} (control {row[kind + '_control']:.1%})" for kind in r)
                  + f", median distance {row['median_distance']:.0f}", flush=True)
    p = SUMMARY / f"kq_matches_{registry.stem(MODEL)}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
