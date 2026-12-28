"""Embedding and unembedding rows read end to end, through the S-lens's ``out`` target at the penultimate layer, where the
R-lens of record ends (findings §28, §30).

The S-lens's ``out`` there is ``T = (1/N) Σ_t Σ_{s≤t} ∂h_⋆(t)/∂e(s)`` (``h_⋆`` the penultimate layer's output), the same
double sum over valid position pairs as an R-lens seeded at ``h_⋆`` and read at the embeddings, so it is the token map
to the R-lens's target, already fitted: the R-lens at the embedding point and the S-lens at the unembedding point at
once, and the catalog's (``18_tokens.py``).

- **forward** (embedding rows): token ``v``'s centred row ``x_v = e_v − ē`` through ``T``, read as the R-lens reads a
  write, ``W_U (γ ⊙ norm(T x_v))``, z-scored per output token over every kept row: what token ``v`` makes the model
  say, at its own position and later.
- **backward** (unembedding rows): output token ``u``'s covector ``c_u = γ ⊙ W_U[u]`` at ``h_⋆``, pulled back,
  ``c_u T``, at unit length against the centred embeddings (as 08's ``read_S``), z-scored per input token over every
  kept output token: which input tokens, here or earlier, make the model say ``u``.

Maps compared: the logit lens (``T = I``), ``T``, and ``T − I`` (the part through the blocks). The cut consistency is
how far the composite through a cut, ``J_out[L] K_out[L]`` (the R-lens from layer ``L``'s output after the S-lens to
it), sits from ``T`` (relative Frobenius); the two lenses are fitted apart, so nothing forces it to 0.

    NEURON_LENS_MODEL=Qwen/Qwen3-1.7B python scripts/checks/token_rows.py [--whole]

Writes ``data/summary/token_rows_<model>.{json,log}``; ``--whole`` reads through the whole model's map instead (the
S-lens's last ``out``: ``T`` followed by the last block's averaged map, §28's comparison), without the cut consistency,
into ``token_rows_<model>-whole.*``. What post-training changed in these reads is
``checks/post_training.py --parts tokens``.
"""
import argparse
import json

import torch

from neuron_lens.estimator import lenses
from neuron_lens.models import geometry, projections, registry
from neuron_lens.data.catalog import MODEL, kept, tokenizer
from neuron_lens.paths import SUMMARY
from neuron_lens.units.readout import _linear_stats, layer_logit_stats, rms_norm_columns
from neuron_lens.models.weights import tensors

STEM = registry.stem(MODEL)
K = 16
ROWS = ["<|im_start|>", "<|im_end|>", "<think>", "assistant", "user", " assistant", " AI", " Claude", " helpful",
        " honest", " sorry", " refuse", " Paris", " dog", " murder", " cozy", " bitcoin", " quantum", " Trump",
        " happy", " sad", " Tokyo", " Shakespeare", " piano", " guitar", " cancer", " wedding", " Monday", " cats",
        " banana", " Python", " function", " sword", " ocean", " president", " God", " hate", " love", " because",
        " however", " the", " not", "ing", " un", " 1", "1", "(", "{", "\n\n", " Einstein", " vaccine"]
COLS = [" Paris", " France", " dog", " happy", " sad", " murder", " sorry", " Claude", " assistant", " eat",
        " quantum", " love", " war", " king", " doctor", " computer", " music", " money", " rain", " baby",
        " the", ".", " not", " because", " Python", " God", " Japan", " cancer", " police", " food"]


def single(tok, words: list[str], pos: dict) -> list[tuple[str, int]]:
    """The words that are one kept token, with their index among the kept tokens."""
    out = []
    for s in words:
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) == 1 and ids[0] in pos:
            out.append((s, pos[ids[0]]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--whole", action="store_true")
    whole = ap.parse_args().whole
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tok, keep = tokenizer(), kept()
    words = [tok.decode([i]) for i in keep.tolist()]
    pos = {t: j for j, t in enumerate(keep.tolist())}
    n = registry.text_config(MODEL).num_hidden_layers
    nm = projections.names(MODEL)
    w = tensors(MODEL, sorted(set(nm.values())))
    tied = w[nm["embed"]].shape == w[nm["unembed"]].shape and torch.equal(w[nm["embed"]], w[nm["unembed"]])
    E = projections.embed_rows(MODEL, w[nm["embed"]][keep])
    X = (E - E.mean(0)).to(dev)  # [Vk, d]: centred embeddings
    U = w[nm["unembed"]][keep].float().to(dev)
    g = projections.final_scale(MODEL, dev).float()
    readout = geometry.centre(U * g, MODEL)  # W_U diag(γ), as the residual's readers see it
    centre = geometry.centred(MODEL)
    del w, E
    R_fit, S_fit = lenses.fits(MODEL)
    target = n - 1 if (whole or registry.is_bar(MODEL) or registry.is_daughter(MODEL)) else n - 2
    K_out_raw, J_out_raw = lenses.raw_lens(MODEL, "S_out", S_fit), lenses.raw_lens(MODEL, "R_out", R_fit)
    T_raw = K_out_raw[target].float()
    consistency = {} if whole else {
        L: round(((J_out_raw[L].float() @ K_out_raw[L].float() - T_raw).norm() / T_raw.norm()).item(), 3)
        for L in sorted({1, 3, n // 4, n // 2, 3 * n // 4, n - 3})
        if 0 < L < target
    }
    del K_out_raw, J_out_raw, T_raw
    T = lenses.conditioned_lens(MODEL, "S_out", S_fit)[target].float()  # embeddings → the R-lens's target
    maps = {"logit": None, "E2E": T.to(dev), "E2E-I": (T - torch.eye(len(T))).to(dev)}
    rows, cols = single(tok, ROWS, pos), single(tok, COLS, pos)
    res = {"model": MODEL, "tied": tied, "fits": [R_fit, S_fit], "consistency": consistency, "forward": {}, "backward": {}}
    for name, Tm in maps.items():
        mean, std = layer_logit_stats(X.T, U, g, Tm, centre=centre)  # per output token, over every kept row
        sel = X[[j for _, j in rows]].T
        t = rms_norm_columns(sel if Tm is None else Tm @ sel, g, centre=centre)
        z = ((U @ t).T - mean) / std
        res["forward"][name] = {s: [words[j] for j in z[r].topk(K).indices.tolist()] for r, (s, _) in enumerate(rows)}
        P = readout if Tm is None else readout @ Tm  # [Vk, d]: every kept output token's covector, pulled back
        P = P / P.norm(dim=1, keepdim=True)
        mean_b, std_b = _linear_stats(P.T, X)  # per input token, over every kept output token
        zb = (P[[j for _, j in cols]] @ X.T - mean_b) / std_b
        res["backward"][name] = {s: [words[j] for j in zb[r].topk(K).indices.tolist()] for r, (s, _) in enumerate(cols)}
        del P
    lines = [f"{MODEL}: tied embeddings {tied}, lenses {R_fit} and {S_fit}; {len(keep)} kept tokens"
             + ("; through the whole model's map" if whole else "")]
    if consistency:
        lines.append("cut consistency ‖J_out[L] K_out[L] − T‖ / ‖T‖: " + ", ".join(f"L{k} {v}" for k, v in consistency.items()))
    for side, items in (("forward: what an input token makes the model say", rows),
                        ("backward: which input tokens make the model say an output token", cols)):
        key = side.split(":")[0]
        lines += ["", side]
        for s, _ in items:
            lines.append(repr(s))
            lines += [f"  {m:6s} " + " | ".join(repr(x)[1:-1] for x in res[key][m][s][:12]) for m in maps]
    out = f"token_rows_{STEM}{'-whole' if whole else ''}"
    (SUMMARY / f"{out}.json").write_text(json.dumps(res, ensure_ascii=False))
    (SUMMARY / f"{out}.log").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:2]))


if __name__ == "__main__":
    main()
