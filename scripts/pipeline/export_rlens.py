"""Export R-lens fits (``02_fit.py --lens R``) to a Drowse home,
so Drowse and ``lens_compare.py`` (``R:<name>``) can load them.
Several fits (shards, corpora) are summed into one lens, at every target the fits hold (Drowse's
``out`` and ``mid`` sites), with its split-half difference by layer, which Drowse lists with the
lens. ``--half`` exports only the even (0) or odd (1) documents, so ``lens_compare.py`` can
compare the halves neuron by neuron.

    python scripts/pipeline/export_rlens.py data/fits/r-qwen3-8b-L36-dclm.pt --name dclm
    python scripts/pipeline/export_rlens.py data/fits/r-qwen3-8b-L36-dclm.pt --name dclm-even --half 0
"""
import argparse
from pathlib import Path

from neuron_lens.estimator.lenses import hess_fit_stem, load_fits, load_hess_fits, save_drowse_lens
from neuron_lens.paths import LENS_HOMES


def _discover_hess_paths(r_fits: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in r_fits:
        if not p.stem.startswith("r-"):
            raise SystemExit(f"cannot infer sibling hess-r fit from {p}; pass --hess explicitly")
        hp = p.with_name(f"{hess_fit_stem(p.stem)}.pt")
        if not hp.exists():
            raise SystemExit(f"sibling Hessian fit not found: {hp}; pass --hess explicitly")
        out.append(hp)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("fits", nargs="+", type=Path)
    ap.add_argument("--name", required=True, help="Drowse home data/lenses/<name>/")
    ap.add_argument("--half", type=int, choices=(0, 1), default=None, help="even (0) or odd (1) documents only")
    ap.add_argument("--raw", action="store_true",
                    help="export raw unconditioned Jacobians (default: canonical two-sided trace_floor conditioning)")
    ap.add_argument("--sides", choices=("out", "both", "in"), default="both",
                    help="Hessian conditioning sides when conditioning is enabled (default: both)")
    ap.add_argument("--power", type=float, default=0.5, help="conditioning exponent (default: 0.5)")
    ap.add_argument("--hess", nargs="*", type=Path, default=None,
                    help="sibling hess-r-*.pt fit files (auto-discovered from fits if omitted)")
    args = ap.parse_args()
    metas, acc = load_fits(args.fits, "R")
    cond = not args.raw
    hess_acc = None
    if cond:
        h_paths = args.hess if args.hess else _discover_hess_paths(args.fits)
        _, hess_acc = load_hess_fits(h_paths, "R", metas[0]["model"])
    path = save_drowse_lens(
        metas,
        acc,
        LENS_HOMES / args.name,
        half=args.half,
        hess_acc=hess_acc,
        condition=cond,
        condition_sides=args.sides,
        condition_power=args.power,
    )
    n = sum(acc.n_docs) if args.half is None else acc.n_docs[args.half]
    tag = " (raw)" if args.raw else f" (trace_floor/{args.sides})"
    print(f"{n} documents{tag} -> {path}")
    for site in ("out", "mid"):
        if (site, 0) in acc.sums:
            print(f"{site} split-half by layer (‖even − odd‖ / ‖mean‖): "
                  + " ".join(f"{x:.2f}" for x in acc.split_half(site)))


if __name__ == "__main__":
    main()
