"""The fitted bases of K neurons and Q neurons, a softmax attention layer's key and query channels as units
(``neuron_lens.kq_neurons``; findings §35; pipeline stage 19, before ``06_activations.py --site k`` and ``--site q``).

Keys and queries after their norms, from every ``--stride``-th activation document (``catalog.documents``: every slice,
in proportion) at positions 1 on (position 0, the sink, holds an outlier key in every coordinate), one forward pass in
the model's half dtype. Per key-value head (keys) and per query head (queries), apart, ``logcosh`` FastICA in the live
subspace on all those documents, and on its even and odd documents apart for each channel's ``stability``
(``kq_neurons.fit``, ``finish``). Writes ``data/fits/kq_basis_<model>.pt`` (released to ``rs-lenses-<family>`` as
``<model>/kq-basis.pt`` beside ``scale.pt``), and ``data/summary/kq_basis_<model>.json``: per side, layer and head the rank, FastICA's iterations, and the channels'
median kurtosis, skew and stability, with the share past 0.7 stability. ``--sides`` fits one side alone, keeping the
other's basis and summary.

    python scripts/19_kq_basis.py [--stride 32] [--device mps] [--sides k,q]
"""
import argparse
import json
import time

import torch

from neuron_lens import arch, corpus, kq_neurons
from neuron_lens.catalog import MODEL, documents
from neuron_lens.paths import ROOT
from neuron_lens.rules import attention

SUMMARY = ROOT / "data" / "summary"


def capture(stride: int, device: str, batch_docs: int, sides: list[str]) -> tuple[dict, torch.Tensor]:
    """Every softmax layer's keys and queries after their norms, ``{(side, layer): [N, heads, hd]}`` (the model's half
    dtype, CPU), at positions 1 on of every ``stride``-th document, and each position's document parity ``[N]``."""
    layers = kq_neurons.layers(MODEL)
    docs = documents()[::stride]
    if str(device).startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    lm, stack = arch.load_model(MODEL, device, eager=False)
    out, parity, hooks = {(side, l): [] for side in sides for l in layers}, [], []
    for l in layers:
        at = attention(stack.layers[l])
        for side in sides:
            hooks.append((at.k_norm if side == "k" else at.q_norm).register_forward_hook(
                lambda m, x, y, key=(side, l), hd=at.head_dim: out[key].append(y.reshape(*y.shape[:2], -1, hd)[:, 1:])))
    stop = stack.layers[layers[-1]]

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
        with torch.inference_mode():
            try:
                stack(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
            except Stop:
                pass
        real = mask[:, 1:].bool()
        real_dev = real.to(device)
        for key in out:
            out[key][-1] = out[key][-1][real_dev].cpu()
        parity.append((torch.arange(a, a + len(batch)) % 2)[:, None].expand(-1, T - 1)[real])
    for h in hooks:
        h.remove()
    del lm, stack
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"{time.strftime('%H:%M:%S')} {' and '.join(sides)} of {len(docs)} documents, {sum(len(p) for p in parity)} "
          f"positions, in {time.perf_counter() - t0:.0f}s", flush=True)
    return {key: torch.cat(v) for key, v in out.items()}, torch.cat(parity)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=32, help="fit on every stride-th activation document")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    default_batch = 64 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 48 * 2**30) else 32
    ap.add_argument("--batch-docs", type=int, default=default_batch)
    ap.add_argument("--sides", default="k,q", help="k (keys), q (queries) or both")
    args = ap.parse_args()
    sides = args.sides.split(",")
    X_all, parity = capture(args.stride, args.device, args.batch_docs, sides)
    p = SUMMARY / f"kq_basis_{MODEL.split('/')[-1].lower()}.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    summary = {side: old.get(side, {}) for side in kq_neurons.SIDES}
    for (side, l), X in X_all.items():
        t0 = time.perf_counter()
        heads = kq_neurons.fit_heads(X, parity, dev=args.device)
        rows = []
        for g, b in enumerate(heads):
            live = b["live"]
            st, ku, sk = b["stability"][live], b["kurtosis"][live], b["skew"][live]
            rows.append({"head": g, "rank": b["rank"], "iters": b["iters"],
                         "kurtosis": ku.median().item(), "skew": sk.median().item(),
                         "stability": st.median().item(), "stable": (st > 0.7).double().mean().item(),
                         "kurtosis_past_1": (ku > 1).double().mean().item()})
            r = rows[-1]
            print(f"{time.strftime('%H:%M:%S')} L{l} {'KV' if side == 'k' else 'Q'}{g}: rank {r['rank']}, iterations {r['iters']}, median kurtosis "
                  f"{r['kurtosis']:.2f}, skew {r['skew']:.2f}, stability {r['stability']:.2f} "
                  f"({r['stable']:.0%} past 0.7)", flush=True)
        print(f"{time.strftime('%H:%M:%S')} L{l} {side.upper()} ({len(heads)} heads) fitted in {time.perf_counter() - t0:.1f}s", flush=True)
        kq_neurons.write_basis(MODEL, l, heads, side, stride=args.stride, positions=len(parity))
        summary[side][str(l)] = rows
    SUMMARY.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"stride": args.stride, "positions": len(parity), **summary}, indent=1))
    print(f"wrote {p}", flush=True)


if __name__ == "__main__":
    main()
