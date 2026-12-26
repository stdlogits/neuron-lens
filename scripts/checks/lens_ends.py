"""Where the R-lens ends (findings §30): the R-lens fitted to the penultimate layer's output (``02_fit.py --lens R
--layers <n − 1>``, the lens of record) against the whole-model lens (``--layers <n>``) and against the penultimate lens
read through the whole-model lens's last block, the *composite* ``J_whole[n−2] @ J_pen[L]`` (the unembedding pulled back
through the last block's averaged map).

- ``distance``: per layer and target, the Frobenius distance of the penultimate lens and of the composite from the
  whole-model lens, relative to it; the same with each map's scale fitted out (the sine of the angle between the
  flattened maps, ``min_c ‖c J − J_whole‖ / ‖J_whole‖``), since reads are scale-free and a model can scale its last
  block's output (Gemma 4's ``layer_scalar``); and each map's size against the whole-model lens's. The composite at
  ``mid[n−1]`` is the whole-model lens's own (the last block's MLP input lies past the penultimate target).
- ``run <script> [args]``: a pipeline stage or check with the R-lens of record replaced by the composite
  (``NEURON_LENS_FITS=composite,<S fit>`` for the stages, the spec ``composite`` for ``causal_lens.py``'s lenses), so the
  catalog's tests score it as they score the two lenses (``08_reads.py``, ``reads_at_firings.py``, ``causal_lens.py
  score``), each under a data directory of its own (``NEURON_LENS_DATA``).
- ``han --roots <a>,<b>``: the share of Han characters in the top 16 of each R read in two catalogs' ``mlp_neurons/reads``
  tables (each root a data directory), by layer, against their share of the kept tokens.

``--whole`` names the whole-model R-lens, a fit (``data/fits/<stem>.pt``; ``02_fit.py --layers <n>``), which
``distance`` and ``run`` need (the 2.x release's, which these runs read, is no longer hosted), and ``--pen`` the penultimate one (default the lens of record, ``arch.fits``). ``distance`` and ``han`` write
``data/summary/lens_ends_<model>.{json,log}`` (each part its own keys).

    python scripts/checks/lens_ends.py distance --whole <stem>
    NEURON_LENS_DATA=<dir> NEURON_LENS_FITS=composite,home python scripts/checks/lens_ends.py run scripts/pipeline/reads.py --parts mlp
    python scripts/checks/lens_ends.py han --roots <whole-lens data dir>,<penultimate data dir>
"""
import argparse
import json
import re
import runpy
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from neuron_lens.estimator import lenses
from neuron_lens.models import arch
from neuron_lens.data.catalog import MODEL, SITES, kept, tokenizer
from neuron_lens.paths import SUMMARY

STEM = arch.stem(MODEL)
N = arch.text_config(MODEL).num_hidden_layers
K = 16
HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
READS = ("write_R", "write_R_z", "read_R", "read_R_z")


def fits(args) -> tuple[str, str]:
    if not args.whole and args.part != "han":
        raise SystemExit("--whole: the whole-model R-lens's fit stem (02_fit.py --layers <n>)")
    return args.whole, args.pen or arch.fits(MODEL)[0]


def composite(whole: str, pen: str) -> dict[str, torch.Tensor]:
    """``out`` and ``mid`` by layer: the penultimate lens followed by the whole-model lens's last block."""
    lens = arch.lens
    last = lens(MODEL, "R_out", whole)[N - 2].float()
    po, pm = lens(MODEL, "R_out", pen), lens(MODEL, "R_mid", pen)
    out = torch.stack([last @ po[l].float() for l in range(N - 1)])
    mid = torch.stack([last @ pm[l].float() for l in range(N - 1)] + [lens(MODEL, "R_mid", whole)[N - 1].float()])
    return {"out": out, "mid": mid}


def distance(whole: str, pen: str) -> tuple[list[str], dict]:
    comp = composite(whole, pen)
    out = {}
    for target in ("out", "mid"):
        W, P = arch.lens(MODEL, f"R_{target}", whole), arch.lens(MODEL, f"R_{target}", pen)
        rows = []
        for l in range(len(comp[target])):
            w, row = W[l].float(), {"layer": l}
            for k, j in (("pen", P[l].float()), ("composite", comp[target][l])):
                cos = ((j * w).sum() / (j.norm() * w.norm())).item()
                row |= {k: round(((j - w).norm() / w.norm()).item(), 4),
                        f"{k}_sin": round(max(0.0, 1 - cos * cos) ** 0.5, 4),
                        f"{k}_size": round((j.norm() / w.norm()).item(), 3)}
            rows.append(row)
        out[target] = rows
    lines = [(f"{MODEL}: distance from the whole-model R-lens ({whole}) by layer, of the penultimate lens ({pen}) and "
              f"of the composite (the penultimate lens through the whole lens's last block): ‖J − J_whole‖ / "
              f"‖J_whole‖; sin, the same with the scale fitted out; size, ‖J‖ / ‖J_whole‖")]
    for target, rows in out.items():
        for k, name in (("pen", "penultimate"), ("composite", "composite")):
            lines += [f"{target} {name:11s}      " + " ".join(f"{r[k]:.3f}" for r in rows),
                      f"{target} {name:11s} sin  " + " ".join(f"{r[k + '_sin']:.3f}" for r in rows),
                      f"{target} {name:11s} size " + " ".join(f"{r[k + '_size']:.3f}" for r in rows)]
    return lines, {"whole": whole, "pen": pen, **out}


def han(roots: list[str]) -> tuple[list[str], dict]:
    tok = tokenizer()
    is_han = np.array([bool(HAN.search(tok.decode([i]))) for i in range(len(tok))])
    out = {"kept": round(float(is_han[kept().numpy()].mean()), 3), "roots": roots}
    for root in roots:
        for k in READS:
            rows = []
            for layer in range(N):
                path = Path(root) / "catalog" / STEM / SITES["mlp"] / "reads" / f"L{layer:02d}.parquet"
                ids = np.array(pq.read_table(path, columns=[f"{k}_ids"]).column(0).to_pylist())[:, :K]
                rows.append(round(float((is_han[ids.clip(0)] & (ids >= 0)).sum() / (ids >= 0).sum()), 3))
            out[f"{root} {k}"] = rows
    lines = [f"{MODEL}: share of Han characters in the top {K} of each R read, by layer (kept tokens: {out['kept']})"]
    lines += [f"{k} " + " ".join(f"{x:.2f}" for x in v) for k, v in out.items() if k not in ("kept", "roots")]
    return lines, out


def run(whole: str, pen: str, argv: list[str]) -> None:
    """``argv`` run as ``__main__`` with the fit spec ``composite`` (``arch.lens``) and the lens spec ``composite``
    (``lenses.load_lens``) the composite."""
    cache, lens, load = {}, arch.lens, lenses.load_lens

    def get():
        if not cache:
            cache.update(composite(whole, pen))
        return cache

    arch.lens = lambda m, kind, fit: get()[kind[2:]] if fit == "composite" and kind[0] == "R" else lens(m, kind, fit)
    lenses.load_lens = lambda spec, m: (dict(enumerate(get()["mid" if spec.endswith("@mid") else "out"]))
                                        if spec.partition("@")[0] == "composite" else load(spec, m))
    sys.argv = argv
    runpy.run_path(argv[0], run_name="__main__")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("distance", "run", "han"))
    ap.add_argument("--whole", default=None, help="the whole-model R-lens's fit stem (distance, run)")
    ap.add_argument("--pen", default=None, help="the penultimate R fit (default the lens of record)")
    ap.add_argument("--roots", default=None, help="han: two data directories, comma-separated")
    args, rest = ap.parse_known_args()
    whole, pen = fits(args)
    if args.part == "run":
        return run(whole, pen, rest)
    path = SUMMARY / f"lens_ends_{STEM}.json"
    table = json.loads(path.read_text()) if path.exists() else {}
    lines, table[args.part] = distance(whole, pen) if args.part == "distance" else han(args.roots.split(","))
    table[f"{args.part}_log"] = lines
    path.write_text(json.dumps(table, ensure_ascii=False))
    (SUMMARY / f"lens_ends_{STEM}.log").write_text(
        "\n\n".join("\n".join(table[f"{p}_log"]) for p in ("distance", "han") if f"{p}_log" in table) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
