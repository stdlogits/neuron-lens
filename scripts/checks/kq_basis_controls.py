"""How heavy-tailed K and Q neurons are against other bases of the same keys and queries (findings §35).

On held-out documents (every ``--stride``-th activation document from ``--offset``, none of them in the fit's sample
when the offset isn't a multiple of the fit's stride), positions 1 on: per key-value head, the median excess kurtosis of

- ``native``: the keys' own coordinates after their norm (the channels the weights give),
- ``pca``: their principal components, whitened,
- ``rotation``: a random rotation of the whitened keys (a basis with no preference),
- ``ica``: the K neurons (``k_neurons/basis``), live ones,

and the same for each query head's queries against its Q neurons (``q_neurons/basis``, fitted on queries), with
``dual``: the queries in the basis dual to the keys' (``scale · a_j · q̂``, a K neuron's query-side read, which would make
``M`` diagonal: ``kq_neurons``). Written to
``data/summary/kq_basis_controls_<model>.json``.

    python scripts/checks/kq_basis_controls.py [--stride 128] [--offset 16]
"""
import argparse
import json

import torch

from neuron_lens.data import corpus
from neuron_lens.models import anatomy, geometry, registry
from neuron_lens.units import kq as kq_neurons
from neuron_lens.data.catalog import MODEL, documents
from neuron_lens.paths import SUMMARY
from relp.rules import attention


def capture(docs, device, batch_docs=32):
    layers = kq_neurons.layers(MODEL)
    lm, stack = registry.load_model(MODEL, device, eager=False)
    got = {(s, l): [] for s in "kq" for l in layers}
    hooks = []
    geo = geometry.layout(MODEL)
    for l in layers:
        at = attention(stack.layers[l])
        hd = geo[l].head_dim
        for side in ("k", "q"):
            mod, extract = kq_neurons.side_hook_target(at, side, hd)
            hooks.append(mod.register_forward_hook(
                lambda m, x, y, l=l, side=side, ex=extract: got[side, l].append(ex(y)[:, 1:].float())))
    for a in range(0, len(docs), batch_docs):
        batch = docs[a:a + batch_docs]
        ids, mask = corpus.batch(batch)
        with torch.inference_mode():
            stack(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
        real = mask[:, 1:].bool()
        for key in got:
            got[key][-1] = got[key][-1].cpu()[real]
    for h in hooks:
        h.remove()
    return {key: torch.cat(v) for key, v in got.items()}


def med(x):
    return float(x.median())


def controls(X, rank_tol=1e-4, seed=0):
    """Median excess kurtosis of X's native coordinates, whitened PCs and a random rotation of them."""
    Xc = X.double() - X.double().mean(0)
    e, U = torch.linalg.eigh(Xc.T @ Xc / (len(X) - 1))
    e, U = e.flip(0), U.flip(1)
    r = int((e > rank_tol * e[0]).sum())
    Z = Xc @ (U[:, :r] / e[:r].sqrt()[None])
    R = kq_neurons._random_rotation(r, seed)
    return {"native": med(kq_neurons.moments(Xc)[0]), "pca": med(kq_neurons.moments(Z)[0]),
            "rotation": med(kq_neurons.moments(Z @ R.T)[0])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--offset", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    args = ap.parse_args()
    docs = documents()[args.offset::args.stride]
    got = capture(docs, args.device)
    _, skel = anatomy.skeleton(MODEL)
    geo = geometry.layout(MODEL)
    out = {"documents": len(docs), "layers": {}}
    for l in kq_neurons.layers(MODEL):
        scale = float(getattr(attention(skel.layers[l]), "scaling", geo[l].head_dim ** -0.5))
        b = kq_neurons.basis(MODEL, l)
        bk, bq = b["k"], b["q"]
        K, Q = got["k", l], got["q", l]
        G, H = K.shape[1], Q.shape[1]
        rows = []
        live_k, live_q = bk["live"].view(G, -1), bq["live"].view(H, -1)
        for g in range(G):
            live = live_k[g]
            ica = kq_neurons.moments((K[:, g].double() - bk["mu"][g].double()) @ bk["W"][g].double().T)[0][live]
            rows.append({"head": g, "side": "k", **controls(K[:, g]), "ica": med(ica)})
        for h in range(H):
            g = h // (H // G)
            own = kq_neurons.moments((Q[:, h].double() - bq["mu"][h].double()) @ bq["W"][h].double().T)[0][live_q[h]]
            dual = kq_neurons.moments(scale * Q[:, h].double() @ bk["A"][g].double())[0][live_k[g]]
            rows.append({"head": h, "side": "q", **controls(Q[:, h]), "ica": med(own), "dual": med(dual)})
        out["layers"][l] = rows
        for side in "kq":
            r = [x for x in rows if x["side"] == side]
            m = {k: med(torch.tensor([x[k] for x in r])) for k in ("native", "pca", "rotation", "ica", "dual") if k in r[0]}
            print(f"L{l} {side}: " + ", ".join(f"{k} {v:.2f}" for k, v in m.items()), flush=True)
    p = SUMMARY / f"kq_basis_controls_{registry.stem(MODEL)}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
