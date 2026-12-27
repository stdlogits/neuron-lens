"""How the three relations between units compare (findings §12): wired to (``edges.py``), driven by
and fires with (``firings.py``), read from ``graph/`` and ``firings/``, per pole, by band.

For each MLP neuron pole's top ``K`` of each of its lists of MLP neuron poles: the share of its driven-by sources that
are in its wired-to list, in its fires-with list, in either; and the same against the next pole's lists, the control.
Writes ``data/summary/relations_<model>.{log,json}``.

    python scripts/checks/relations.py [--k 16]
"""
import argparse
import json

import pyarrow.parquet as pq
import torch

from neuron_lens.data import graph
from neuron_lens.models import geometry, plans, registry
from neuron_lens.data.catalog import MODEL, neuron_table
from neuron_lens.paths import SUMMARY

STEM = registry.stem(MODEL)


def share(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per row, the share of ``a``'s valid entries found in ``b``'s row."""
    hit = ((a[:, :, None] == b[:, None, :]) & (a[:, :, None] >= 0)).any(-1).float()
    return hit.sum(1) / (a >= 0).sum(1).clamp_min(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=16)
    args = ap.parse_args()
    L = registry.text_config(MODEL).num_hidden_layers
    P = geometry.n_poles(MODEL)
    rows, table = [f"relations, {MODEL}: of each pole's top {args.k} driven-by sources, the share also in its top {args.k} wired-to / fires-with / either (control: the next pole's lists); medians over poles with a firing", ""], {}
    for lo, hi in plans.bands(MODEL) + [(0, L - 1)]:
        lo = max(lo, 1)
        acc = {k: [] for k in ("w", "f", "either", "w_c", "f_c")}
        for l in range(lo, hi + 1):
            s = pq.read_table(neuron_table("firings", l), columns=["n_contexts"])
            f = s.num_rows // P
            d = graph.top_in_ids("context_mlp", l, f, P, f, P, args.k,
                                 src_site="mlp", dst_site="mlp", mechanism="context_driven", channel="read")
            w = graph.top_in_ids("weights_mlp", l, f, P, f, P, args.k,
                                 src_site="mlp", dst_site="mlp", mechanism="weight", channel="read")
            fw = graph.top_in_ids("context_mlp", l, f, P, f, P, args.k,
                                  src_site="mlp", dst_site="mlp", mechanism="context_with", channel="self")
            used = torch.from_numpy(s.column("n_contexts").to_numpy().copy()) > 0
            acc["w"].append(share(d, w)[used]); acc["f"].append(share(d, fw)[used])
            acc["either"].append(share(d, torch.cat([w, fw], 1))[used])
            acc["w_c"].append(share(d, w.roll(1, 0))[used]); acc["f_c"].append(share(d, fw.roll(1, 0))[used])
        row = {k: torch.cat(v).median().item() for k, v in acc.items()}
        table[f"L{lo}-{hi}"] = row
        rows.append(f"L{lo}-{hi}".ljust(8) + "  ".join(f"{k} {v:.3f}" for k, v in row.items()))
    text = "\n".join(rows)
    print(text)
    (SUMMARY / f"relations_{STEM}.log").write_text(text + "\n")
    (SUMMARY / f"relations_{STEM}.json").write_text(json.dumps(table))


if __name__ == "__main__":
    main()
