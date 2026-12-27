"""Whether a mixture of experts was grown in depth, as Qwen3-32B is from the 14B (findings §20): blocks of layers that
repeat an earlier block index for index. Weights only, a layer at a time; ``NEURON_LENS_MODEL`` is Qwen3-30B-A3B or
Qwen3.5-35B-A3B.

- ``dead``: per layer, the expert neurons whose gate row, up row and down column are all under ``DEAD`` in magnitude,
  and the shared expert's down columns. Weights that small make products that underflow, so the neuron gets no
  gradient in any of its three weights (and AdamW's step on a zero gradient is 0): weight decay only shrinks it, and a
  dead neuron stays dead. Its mask outlives training and marks where a layer came from.
- ``pairs``: every pair of layers compared entry for entry on one fixed sample of positions a matrix (``--sample``):
  the cosine of the experts' down, gate and up weights, the shared expert's down and the mixer's output projection
  (between layers of one mixer type). A copied block shows as pairs ``(i, i + k)`` well above the rest, and its dead
  masks agree.
- ``neurons``: for each pair whose experts' down cosine passes ``--floor``, the same-index neurons' cosines (gate rows,
  up rows, down columns; neurons live in both) against the same pair with the second layer's neurons shuffled: how far
  the copies drifted apart neuron by neuron.

    NEURON_LENS_MODEL=Qwen/Qwen3-30B-A3B python scripts/checks/depth_copies.py

Writes ``data/summary/depth_copies_<model>.{json,log}``. It reads every expert weight once, plus the flagged pairs'
again: about the checkpoint's size from the Hub cache.
"""
import argparse
import json

import numpy as np
import torch

from neuron_lens.models import registry
from neuron_lens.data.catalog import MODEL
from neuron_lens.paths import SUMMARY
from neuron_lens.models.weights import _weight_map, tensors

STEM = registry.stem(MODEL)
CFG = registry.text_config(MODEL)
L, D, E, I = CFG.num_hidden_layers, CFG.hidden_size, CFG.num_experts, CFG.moe_intermediate_size
WMAP = _weight_map(MODEL, None)
PRE = next(p for p in ("model.language_model.layers.", "model.layers.") if f"{p}0.mlp.gate.weight" in WMAP)
DEAD = 1e-30  # Qwen3.5-35B-A3B's dead neurons sit near 1e-37, its weakest live one at 0.002
KINDS = ("down", "gate", "up", "shared_down", "attn_out")


def mixer(layer: int) -> tuple[str, str]:
    """The layer's mixer type and its output projection's name."""
    for kind, name in (("full", "self_attn.o_proj.weight"), ("linear", "linear_attn.out_proj.weight")):
        if f"{PRE}{layer}.{name}" in WMAP:
            return kind, f"{PRE}{layer}.{name}"
    raise KeyError(layer)


def load(layer: int) -> dict[str, torch.Tensor]:
    """The layer's experts as ``gate``, ``up`` (E, I, D) and ``down`` (E, D, I), the shared expert's ``shared_down``
    (D, I_shared) where there is one, and the mixer's output projection, in the checkpoint's dtype."""
    p = f"{PRE}{layer}.mlp."
    out = {}
    if f"{p}experts.gate_up_proj" in WMAP:  # fused: (E, 2I, D) or (E, D, 2I), gate first
        gu, down = (tensors(MODEL, [f"{p}experts.{n}"])[f"{p}experts.{n}"] for n in ("gate_up_proj", "down_proj"))
        gu = gu if gu.shape[1] == 2 * I else gu.transpose(1, 2)
        out["gate"], out["up"] = gu[:, :I], gu[:, I:]
        out["down"] = down if down.shape[1] == D else down.transpose(1, 2)
    else:
        names = [f"{p}experts.{e}.{n}_proj.weight" for e in range(E) for n in ("gate", "up", "down")]
        w = tensors(MODEL, names)
        for n in ("gate", "up", "down"):
            out[n] = torch.stack([w[f"{p}experts.{e}.{n}_proj.weight"] for e in range(E)])
    if f"{p}shared_expert.down_proj.weight" in WMAP:
        out["shared_down"] = tensors(MODEL, [f"{p}shared_expert.down_proj.weight"])[f"{p}shared_expert.down_proj.weight"]
    name = mixer(layer)[1]
    out["attn_out"] = tensors(MODEL, [name])[name]
    return out


def dead_mask(w: dict) -> torch.Tensor:
    """(E, I): neurons whose gate row, up row and down column are all under ``DEAD`` in magnitude."""
    return (w["gate"].abs() < DEAD).all(-1) & (w["up"].abs() < DEAD).all(-1) & (w["down"].abs() < DEAD).all(1)


def cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-30)


def neuron_rows(w: dict) -> dict[str, torch.Tensor]:
    """Each neuron's gate row, up row and down column, (E·I, D) in float32."""
    return {"gate": w["gate"].float().reshape(E * I, D), "up": w["up"].float().reshape(E * I, D),
            "down": w["down"].float().transpose(1, 2).reshape(E * I, D)}


def pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if len(x) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=4_000_000, help="entries sampled a matrix kind")
    ap.add_argument("--floor", type=float, default=0.05, help="experts' down cosine past which a pair is a copy")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    g = torch.Generator().manual_seed(args.seed)
    types = [mixer(i)[0] for i in range(L)]
    dead, shared_dead, samples, idx = [], [], {k: [None] * L for k in KINDS}, {}
    for layer in range(L):
        w = load(layer)
        dead.append(dead_mask(w))
        if "shared_down" in w:
            shared_dead.append(int((w["shared_down"].abs() < DEAD).all(0).sum()))
        for k in KINDS:
            if k in w:  # one sample of positions a kind (the output projection's a mixer type)
                key, flat = (f"{k}_{types[layer]}" if k == "attn_out" else k), w[k].reshape(-1)
                if key not in idx:
                    idx[key] = torch.randint(flat.numel(), (min(args.sample, flat.numel()),), generator=g)
                samples[k][layer] = flat[idx[key]].float()
        print(f"L{layer}: {int(dead[-1].sum())} dead neurons", flush=True)
    dead = torch.stack(dead)  # (L, E, I)

    pairs = {}
    for k in KINDS:
        if all(s is None for s in samples[k]):
            continue
        m = np.full((L, L), np.nan)
        for a in range(L):
            for b in range(a + 1, L):
                sa, sb = samples[k][a], samples[k][b]
                if sa is not None and sb is not None and (k != "attn_out" or types[a] == types[b]):
                    m[a, b] = m[b, a] = float(cos(sa, sb))
        pairs[k] = m
    down = pairs["down"]
    flagged = [(a, b) for a in range(L) for b in range(a + 1, L) if down[a, b] > args.floor]
    rest = np.array([down[a, b] for a in range(L) for b in range(a + 1, L) if (a, b) not in flagged])

    lines = [f"{STEM}: {L} layers, {E} experts of {I} neurons, d_model {D}; weights only", "",
             f"dead expert neurons (gate row, up row and down column all under {DEAD:g} in magnitude), by layer:",
             "  " + ", ".join(f"L{i} {int(dead[i].sum())}" for i in range(L)),
             f"  in all {int(dead.sum()):,} of {L * E * I:,}; experts wholly dead: {int(dead.all(-1).sum())}"
             + (f"; shared experts' dead down columns: {sum(shared_dead)}" if shared_dead else ""), "",
             (f"layer pairs whose experts' down weights have cosine past {args.floor} (on {args.sample:,} sampled entries a "
             f"matrix; every other pair's |cos| at most {np.nanmax(np.abs(rest)):.3f}, median {np.nanmedian(np.abs(rest)):.4f}):"),
             "  pair      down    gate    up      shared  attn_out  dead a / b / both"]
    for a, b in flagged:
        both = int((dead[a] & dead[b]).sum())
        vals = "  ".join(f"{pairs[k][a, b]:6.3f}" if k in pairs and not np.isnan(pairs[k][a, b]) else "     –"
                         for k in ("down", "gate", "up", "shared_down", "attn_out"))
        lines.append(f"  ({a:2d}, {b:2d})  {vals}    {int(dead[a].sum())} / {int(dead[b].sum())} / {both}")
    offsets = sorted({b - a for a, b in flagged})
    for k in offsets:
        lo = [a for a, b in flagged if b - a == k]
        lines.append(f"  offset {k}: L{min(lo)}-L{max(lo)} against L{min(lo) + k}-L{max(lo) + k} ({len(lo)} pairs)")

    neurons = {}
    if flagged:
        lines += ["", ("same-index neurons of the flagged pairs (live in both): cosine of gate rows, up rows, down columns; "
                  "median, 90th percentile, share past 0.5; the null is the same pair with one layer's neurons shuffled "
                  "(its 99th percentile)")]
        cache: dict[int, dict] = {}
        for a, b in flagged:
            for x in (a, b):
                if x not in cache:
                    cache = {y: v for y, v in cache.items() if y in (a, b)}
                    cache[x] = neuron_rows(load(x))
            live = ~(dead[a] | dead[b]).reshape(-1)
            perm = torch.randperm(int(live.sum()), generator=g)
            row = {}
            for n in ("gate", "up", "down"):
                ra, rb = cache[a][n][live], cache[b][n][live]
                c, null = cos(ra, rb).numpy(), cos(ra, rb[perm]).numpy()
                row[n] = {"median": float(np.median(c)), "p90": pct(c, 90), "past_half": float((c > 0.5).mean()),
                          "null_p99": pct(null, 99)}
            neurons[f"{a},{b}"] = row
            lines.append(f"  ({a:2d}, {b:2d})  " + "   ".join(
                f"{n} {r['median']:.2f} / {r['p90']:.2f} / {r['past_half']:.3f} (null {r['null_p99']:.2f})" for n, r in row.items()))

    out = {"model": MODEL, "layers": L, "experts": E, "width": I, "sample": args.sample, "floor": args.floor,
           "dead": [int(z.sum()) for z in dead], "experts_dead": int(dead.all(-1).sum()), "shared_dead": shared_dead,
           "pairs": {k: [[None if np.isnan(x) else round(float(x), 5) for x in r] for r in m] for k, m in pairs.items()},
           "flagged": flagged, "neurons": neurons, "log": lines}
    (SUMMARY / f"depth_copies_{STEM}.json").write_text(json.dumps(out))
    (SUMMARY / f"depth_copies_{STEM}.log").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
