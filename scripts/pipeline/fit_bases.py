"""The fitted bases of K neurons and Q neurons, a softmax attention layer's key and query channels as units
(``neuron_lens.kq_neurons``; findings §35; pipeline stage 19, before ``06_activations.py --site k`` and ``--site q``).

Keys and queries after their norms, from every ``--stride``-th activation document (``catalog.documents``: every slice,
in proportion) at positions 1 on (position 0, the sink, holds an outlier key in every coordinate), one forward pass in
the model's half dtype. Per key-value head (keys) and per query head (queries), apart, ``logcosh`` FastICA in the live
subspace on all those documents, and on its even and odd documents apart for each channel's ``stability``
(``kq_neurons.fit``, ``finish``). Writes ``data/fits/kq_basis_<model>.pt`` (released to ``rs-lenses-<family>`` as
``<model>/kq-basis.pt`` beside ``cov.pt``), and ``data/summary/kq_basis_<model>.json``: per side, layer and head the rank, FastICA's iterations, and the channels'
median kurtosis, skew and stability, with the share past 0.7 stability. ``--sides`` fits one side alone, keeping the
other's basis and summary.

    python scripts/pipeline/fit_bases.py [--stride 32] [--device mps] [--sides k,q]
"""
import argparse
import json
import time

import torch

from neuron_lens import device as dev_util
from neuron_lens.data import corpus
from neuron_lens.models import anatomy, arch
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons
from neuron_lens.data.catalog import MODEL, documents
from neuron_lens.paths import ROOT
from neuron_lens.estimator.rules import attention

SUMMARY = ROOT / "data" / "summary"


def capture(stride: int, device: str, batch_docs: int, sides: list[str]) -> tuple[dict, torch.Tensor]:
    """Every softmax layer's keys/queries (after their norms when present, else projections; pre-RoPE) and/or ungated
    attention outputs ``o`` (pre-``o_proj``), ``{(side, layer): [N, heads, hd]}`` (the model's half dtype, CPU), at
    positions 1 on of every ``stride``-th document, and each position's document parity ``[N]``."""
    layers = kq_neurons.layers(MODEL) if any(s in ("k", "q") for s in sides) else []
    ov_layers = [l for l, g in enumerate(arch.layout(MODEL)) if not g.gated and not g.deltanet] if "ov" in sides else []
    all_layers = sorted(set(layers) | set(ov_layers))
    docs = documents()[::stride]
    dev_util.enable_tf32(device)
    lm, stack = arch.load_model(MODEL, device, eager=False)
    freqs = arch.inv_freq(stack, MODEL)
    geo = arch.layout(MODEL)
    for l in layers:
        inv = arch.layer_inv_freq(freqs, MODEL, l)
        want = kq_neurons.rotary_mask_from_inv_freq(inv, geo[l].head_dim)
        got = kq_neurons.rotary_mask(MODEL, l)
        assert torch.equal(want, got), f"L{l} rotary_mask mismatch: config {int(got.sum())} vs inv_freq {int(want.sum())}"
    out = {(side, l): [] for side in sides for l in (ov_layers if side == "ov" else layers)}
    parity, hooks, cur = [], [], {}

    def grab(z):
        z = z[:, 1:]
        return z.reshape(-1, z.shape[2], z.shape[3]).index_select(0, cur["idx"]).cpu()

    for l in all_layers:
        lay = stack.layers[l]
        at = attention(lay)
        hd = geo[l].head_dim
        for side in ("k", "q"):
            if side in sides and l in layers:
                mod, extract = kq_neurons.side_hook_target(at, side, hd)
                hooks.append(mod.register_forward_hook(
                    lambda m, x, y, key=(side, l), ex=extract: out[key].append(grab(ex(y)))))
        if "ov" in sides and l in ov_layers:
            mod = anatomy.module(lay, anatomy.parts(lay).out)
            hooks.append(mod.register_forward_pre_hook(
                lambda m, x, key=("ov", l), hd=hd: out[key].append(grab(x[0].reshape(*x[0].shape[:2], -1, hd)))))
    stop = stack.layers[all_layers[-1]]

    class Stop(Exception):
        pass

    def halt(*_):
        raise Stop
    hooks.append(stop.register_forward_hook(halt))
    t0 = time.perf_counter()
    for a in range(0, len(docs), batch_docs):
        batch = docs[a:a + batch_docs]
        ids, mask = corpus.batch(batch)
        T = ids.shape[1]
        real = mask[:, 1:].bool()
        cur["idx"] = real.reshape(-1).nonzero(as_tuple=False).squeeze(1).to(device)
        with torch.inference_mode():
            try:
                stack(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
            except Stop:
                pass
        parity.append((torch.arange(a, a + len(batch)) % 2)[:, None].expand(-1, T - 1)[real])
    for h in hooks:
        h.remove()
    del lm, stack
    dev_util.empty_cache(device)
    print(f"{time.strftime('%H:%M:%S')} {' and '.join(sides)} of {len(docs)} documents, {sum(len(p) for p in parity)} "
          f"positions, in {time.perf_counter() - t0:.0f}s", flush=True)
    return {key: torch.cat(v) for key, v in out.items()}, torch.cat(parity)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=32, help="fit on every stride-th activation document")
    default_dev = dev_util.default()
    ap.add_argument("--device", default=default_dev)
    default_batch = 64 if (dev_util.total_memory(default_dev) or 0) >= 48 * 2**30 else 32
    ap.add_argument("--batch-docs", type=int, default=default_batch)
    ap.add_argument("--sides", default="k,q", help="k (keys), q (queries), ov (ungated attention outputs), comma-separated")
    args = ap.parse_args()
    sides = args.sides.split(",")
    X_all, parity = capture(args.stride, args.device, args.batch_docs, sides)
    stem = MODEL.split("/")[-1].lower()
    p_kq = SUMMARY / f"kq_basis_{stem}.json"
    p_ov = SUMMARY / f"ov_basis_{stem}.json"
    old_kq = json.loads(p_kq.read_text()) if p_kq.exists() else {}
    old_ov = json.loads(p_ov.read_text()) if p_ov.exists() else {}
    summary_kq = {side: old_kq.get(side, {}) for side in kq_neurons.SIDES}
    summary_ov = old_ov.get("ov", {})
    for key in list(X_all):
        side, l = key
        X = X_all.pop(key)
        t0 = time.perf_counter()
        if side in ("k", "q"):
            shift = kq_neurons.shift_dims(MODEL, l)
            if shift > 0:
                split_mask, split_name = torch.arange(X.shape[2]) < shift, "shifted"
            else:
                split_mask, split_name = kq_neurons.rotary_mask(MODEL, l), "rotary"
            heads = kq_neurons.fit_heads(X, parity, dev=args.device, split_mask=split_mask, split_name=split_name)
        else:
            heads = kq_neurons.fit_heads(X, parity, dev=args.device)
        rows = []
        for g, b in enumerate(heads):
            live = b["live"]
            st, ku, sk = b["stability"][live], b["kurtosis"][live], b["skew"][live]
            row = {"head": g, "rank": b["rank"], "iters": b["iters"],
                   "kurtosis": ku.median().item(), "skew": sk.median().item(),
                   "stability": st.median().item(), "stable": (st > 0.7).double().mean().item(),
                   "kurtosis_past_1": (ku > 1).double().mean().item()}
            extra_msg = ""
            if "rotary" in b and b["rotary"].any() and (~b["rotary"]).any():
                lr, lf = live & b["rotary"], live & (~b["rotary"])
                row["kurtosis_rot"] = b["kurtosis"][lr].median().item() if lr.any() else float("nan")
                row["kurtosis_free"] = b["kurtosis"][lf].median().item() if lf.any() else float("nan")
                row["stability_rot"] = b["stability"][lr].median().item() if lr.any() else float("nan")
                row["stability_free"] = b["stability"][lf].median().item() if lf.any() else float("nan")
                extra_msg = (f" [rot kurt {row['kurtosis_rot']:.2f} stab {row['stability_rot']:.2f} | "
                             f"free kurt {row['kurtosis_free']:.2f} stab {row['stability_free']:.2f}]")
            rows.append(row)
            tag = "KV" if side == "k" else "Q" if side == "q" else "OV"
            print(f"{time.strftime('%H:%M:%S')} L{l} {tag}{g}: rank {row['rank']}, iterations {row['iters']}, median kurtosis "
                  f"{row['kurtosis']:.2f}, skew {row['skew']:.2f}, stability {row['stability']:.2f} "
                  f"({row['stable']:.0%} past 0.7){extra_msg}", flush=True)
        print(f"{time.strftime('%H:%M:%S')} L{l} {side.upper()} ({len(heads)} heads) fitted in {time.perf_counter() - t0:.1f}s", flush=True)
        if side == "ov":
            ov_neurons.write_basis(MODEL, l, heads, stride=args.stride, positions=len(parity))
            summary_ov[str(l)] = rows
        else:
            kq_neurons.write_basis(MODEL, l, heads, side, stride=args.stride, positions=len(parity))
            summary_kq[side][str(l)] = rows
    SUMMARY.mkdir(parents=True, exist_ok=True)
    if any(s in ("k", "q") for s in sides):
        p_kq.write_text(json.dumps({"stride": args.stride, "positions": len(parity), **summary_kq}, indent=1))
        print(f"wrote {p_kq}", flush=True)
    if "ov" in sides:
        p_ov.write_text(json.dumps({"stride": args.stride, "positions": len(parity), "ov": summary_ov}, indent=1))
        print(f"wrote {p_ov}", flush=True)


if __name__ == "__main__":
    main()
