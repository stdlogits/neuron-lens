"""K neurons and Q neurons: a softmax attention layer's key and query channels as units, each in a basis fitted to its
own side (findings §35).

A softmax head's query-key product has no channel basis of its own: ``qᵀk`` is unchanged by ``k → A k``,
``q → A⁻ᵀ q``, and nothing elementwise acts on a key or query after its norm (a per-head RMSNorm is rotation-invariant
but for its gain, which a basis absorbs). MLP, OV and QK neurons have a basis that an elementwise nonlinearity or gate
fixes; these units have one we fit, the catalog's first: ICA of each key-value head's keys and, apart, of each query
head's queries (``logcosh`` FastICA in the live subspace after whitening, ``fit``), which finds heavy-tailed, one-sided
directions the native coordinates hide. The site draws them on Logprob's second ramp.

Channel ``j`` of key-value head ``g`` is K neuron ``g · d_head + j``, ``K_j(s) = w_j · (k̂_s − μ_g)``; channel ``i`` of
query head ``h`` is Q neuron ``h · d_head + i``, ``Q_i(t) = v_i · (q̂_t − ν_h)``: ``k̂``, ``q̂`` the key and query after
their norms, ``μ``, ``ν`` their means, ``w``, ``v`` the fitted filters, each unit at unit variance over the fit. With
the patterns ``a_j``, ``b_i`` (the filters' inverses' columns: ``k̂ − μ = Σ_j a_j K_j``), the logit splits exactly over
pairs,

``scale · q̂_tᵀ k̂_s = Σ_ij M_ij Q_i(t) K_j(s) + Σ_j β_j K_j(s) + [the same for every key t sees]``,

``M = scale · Bᵀ A`` per query head (``pairs``: a K neuron and a Q neuron raise the logit together where both fire on
poles whose product has ``M``'s sign) and ``β = scale · Aᵀ ν``, the average query's pull on each K neuron; the softmax
ignores the last term. Summed one side at a time the split is a single sum: over K neurons with their query-side reads
``λ_j(t) = scale · a_j · q̂_t`` (``Σ_i M_ij Q_i + β_j``), or over Q neurons with their key-side reads
``κ_i(s) = scale · b_i · (k̂_s − μ)`` (``Σ_j M_ij K_j``) and ``β`` left over (``cross``). How concentrated ``M`` is,
whether a Q neuron finds a few K neurons or many, is measured, not built in (``checks/kq_pairs.py``). This holds where
no RoPE turns the keys (Olmicro's and Olmo Hybrid's attention); a rotation makes ``M`` depend on the distance
(``scale · Bᵀ R_Δ A``), so ``layers`` refuses a model whose attention rotates.

What a unit does at a query ``t``, its work, is its logit terms under the attention against the keys' running mean:
a Q neuron's ``Σ_s p_ts Q_i(t) (κ_i(s) − κ̄_i(t))``, a K neuron's at key ``s`` ``p_ts λ_j(t) (K_j(s) − K̄_j(t))``,
positive where it pulls attention toward where it goes, and split exactly over keys by its terms.

What a unit moves, to first order (``q_feeds``, ``k_feeds``, ``ov_drivers``): an OV neuron of a gated layer is
``a_c(t) = σ_c(t) ō_c(t)``, its gate times its channel of the mixed values ``ō_c(t) = Σ_s p_ts v_s,c``, and a change
``δℓ_ts`` of the logits moves it by ``σ_c(t) Σ_s p_ts δℓ_ts (v_s,c − ō_c(t))``, the softmax's derivative. A unit's
terms are such a change: summed over every key a query sees, as a Q neuron's at its firing and either side's at an OV
neuron's firing, the constant its terms are measured against drops out, and a K neuron's at its firing's key alone are
its term there against the keys' running mean, as its work is, summed over the later queries and the heads reading it.
The softmax is not linear, so these are first-order parts (unlike a QK neuron's, which the delta rule splits exactly),
which rank what a unit moves rather than sum to the activation. At an OV neuron's firing the K neurons' parts sum to the
whole logit's first-order part; the Q neurons' sum to it less the mean query's (``β``'s: ``ν`` against the keys, which no
Q neuron carries, and which is often most of it).

Poles by sign, as an OV neuron's: each filter is oriented so its side's skew is positive, the heavy tail on the ``+``
pole. A head's channels are numbered by ``stability``, how well a fit on either half of the documents finds each again
(the mean over the halves of its pattern's largest ``|cos|`` with theirs), so the identifiable ones come first; ICA's
near-Gaussian channels are unidentifiable on refit and read like rotated units, yet carry much of the attention's work,
so they are units too, numbered after. Channels in the null space (constant keys or queries) come last, ``live`` false,
and never fire.

The fitted bases for all softmax layers live in one file, ``data/fits/kq_basis_<model>.pt``, released to the model's
lens repo (``arch.homes``: ``stdlogits/rs-lenses-<family>/<model>/kq-basis.pt`` beside ``scale.pt``), written by
``scripts/19_kq_basis.py``: per side (``k``, ``q``) and layer, the filters ``W`` and patterns ``A`` (``[heads, hd, hd]``),
head means ``mu`` (``[heads, hd]``), and per-unit ``live``, ``stability``, ``kurtosis`` and ``skew`` over the fit.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import NamedTuple

import torch

from neuron_lens import anatomy, arch
from neuron_lens.paths import FITS

SIDES = ("k", "q")


def layers(model_id: str) -> list[int]:
    """The layers with K and Q neurons: the softmax attention layers of a model whose attention turns no keys with RoPE
    (which couples channels by position: module docstring), none in one that does."""
    if getattr(anatomy.skeleton(model_id)[1], "rotary_emb", None) is not None:
        return []
    return [l for l, g in enumerate(arch.layout(model_id)) if not g.deltanet]


@functools.cache
def width(model_id: str, side: str, layer: int | None = None) -> int:
    """The K neurons (``side`` ``k``: key-value heads · ``d_head``) or Q neurons (``q``: query heads · ``d_head``) layer
    ``layer`` has, 0 for a layer without; with no layer, the grid's width ``W``, the widest layer's. A list of poles
    numbers pole ``n`` of a layer ``layer · 2W + n``, ``+ W`` for its ``−`` pole, as ``ov_neurons.width``'s grid."""
    geo = arch.layout(model_id)
    heads = (lambda g: g.kv_heads) if side == "k" else (lambda g: g.q_heads)
    if layer is not None:
        return 0 if geo[layer].deltanet else heads(geo[layer]) * geo[layer].head_dim
    return max((heads(g) * g.head_dim for g in geo if not g.deltanet), default=0)


def shift_dims(model_id: str, layer: int = 0) -> int:
    """Number of leading key dimensions shifted by 1 position (Daughter's shifted half-keys: 64; 0 elsewhere)."""
    return int(getattr(arch.text_config(model_id), "key_shift_dims", 0))


def head_channel(model_id: str, layer: int, side: str) -> tuple[torch.Tensor, torch.Tensor]:
    """``(head, channel)`` ``[n]`` of each K neuron (its key-value head) or Q neuron (its query head) of ``layer``."""
    hd = arch.layout(model_id)[layer].head_dim
    n = torch.arange(width(model_id, side, layer))
    return n // hd, n % hd


# ---------------------------------------------------------------- the fit


def moments(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per column of ``y`` ``[N, D]``: excess kurtosis and skew, in fp64 (on ``y``'s device if CUDA, else CPU)."""
    y = y.double() if y.device.type in ("cuda", "cpu") else y.cpu().double()
    yc = y - y.mean(0)
    v = yc.pow(2).mean(0).clamp_min(1e-30)
    return (yc.pow(4).mean(0) / v.pow(2) - 3).cpu(), (yc.pow(3).mean(0) / v.pow(1.5)).cpu()


def _decorrelate(W: torch.Tensor) -> torch.Tensor:
    """``(W Wᵀ)^-½ W`` in fp64 (supports ``[r, r]`` and batched ``[B, r, r]``)."""
    e, V = torch.linalg.eigh(W @ W.mT)
    return (V * e.clamp_min(1e-30).rsqrt()[..., None, :]) @ V.mT @ W


def _random_rotation(r: int, seed: int) -> torch.Tensor:
    q, s = torch.linalg.qr(torch.randn(r, r, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
    return q * torch.sign(torch.diagonal(s)).clamp_min(-1)[None]


def fastica(Z: torch.Tensor, seed: int = 0, max_iter: int = 400, tol: float = 1e-4) -> tuple[torch.Tensor, int]:
    """Symmetric ``logcosh`` FastICA on whitened rows ``Z`` ``[N, r]`` (on its device): the rotation ``R`` ``[r, r]``
    (fp64, on the CPU), its rows the components, and the iterations taken. The products run in fp32 (TF32 off), the
    decorrelation in fp64 (on CUDA when ``Z`` is on CUDA, else CPU)."""
    n, r = Z.shape
    Zf = Z.float()
    f64_dev = Z.device if Z.device.type == "cuda" else torch.device("cpu")
    R = _random_rotation(r, seed).to(f64_dev)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for it in range(1, max_iter + 1):
            Rf = R.float() if f64_dev == Z.device else R.float().to(Z.device)
            g = torch.tanh(Zf @ Rf.T)
            gp = (1 - g.square()).mean(0).to(f64_dev).double()
            gtz = (g.T @ Zf).to(f64_dev).double() / n
            new = _decorrelate(gtz - gp[:, None] * R)
            done = (1 - (new * R).sum(1).abs()).max().item() < tol
            R = new
            if done:
                return R.cpu(), it
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return R.cpu(), max_iter


def fastica_batched(Zs: list[torch.Tensor], seeds: list[int], max_iter: int = 400,
                    tol: float = 1e-4) -> list[tuple[torch.Tensor, int]]:
    """``fastica`` batched over heads that share ``(N, r)`` via ``torch.bmm`` and batched fp64 ``_decorrelate``,
    with per-head convergence dropping finished heads immediately. Returns ``[(R_i, iters_i), ...]`` matching
    single-head ``fastica``."""
    out: list[tuple[torch.Tensor, int] | None] = [None] * len(Zs)
    groups: dict[tuple[int, int, torch.device], list[int]] = {}
    for i, Z in enumerate(Zs):
        groups.setdefault((Z.shape[0], Z.shape[1], Z.device), []).append(i)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for (n, r, zdev), idxs in groups.items():
            if len(idxs) == 1:
                i = idxs[0]
                out[i] = fastica(Zs[i], seeds[i], max_iter, tol)
                continue
            f64_dev = zdev if zdev.type == "cuda" else torch.device("cpu")
            # Keep peak [B_h, n, r] working set (Zf + g + temp) under ~2 GiB.
            chunk_h = max(1, (2 * 2**30) // max(1, n * r * 12))
            for s0 in range(0, len(idxs), chunk_h):
                sub = idxs[s0:s0 + chunk_h]
                Bh = len(sub)
                Za = torch.stack([Zs[i].float() for i in sub], 0)  # [Bh, n, r]
                Ra = torch.stack([_random_rotation(r, seeds[i]) for i in sub], 0).to(f64_dev)  # [Bh, r, r]
                R_final = [None] * Bh
                it_final = [max_iter] * Bh
                live = list(range(Bh))
                for it in range(1, max_iter + 1):
                    Rf = Ra.float() if f64_dev == zdev else Ra.float().to(zdev)
                    g = torch.tanh(torch.bmm(Za, Rf.mT))
                    gp = (1 - g.square()).mean(1).to(f64_dev).double()
                    gtz = torch.bmm(g.mT, Za).to(f64_dev).double() / n
                    new = _decorrelate(gtz - gp[..., None] * Ra)
                    conv = (1 - (new * Ra).sum(-1).abs()).amax(-1) < tol
                    Ra = new
                    if conv.any().item():
                        conv_list = conv.tolist()
                        keep_pos = []
                        for pos, done in enumerate(conv_list):
                            if done:
                                R_final[live[pos]] = Ra[pos].cpu()
                                it_final[live[pos]] = it
                            else:
                                keep_pos.append(pos)
                        if not keep_pos:
                            break
                        live = [live[p] for p in keep_pos]
                        kp = torch.tensor(keep_pos, device=zdev)
                        Za = Za[kp]
                        Ra = Ra[kp if f64_dev == zdev else kp.cpu()]
                for pos, bi in enumerate(live):
                    if R_final[bi] is None:
                        R_final[bi] = Ra[pos].cpu()
                for bi, orig in enumerate(sub):
                    out[orig] = (R_final[bi], it_final[bi])
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return out  # type: ignore[return-value]


def _whiten(X: torch.Tensor, rank_tol: float, dev) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Mean, eigenvalues/vectors (descending), live rank, and whitened ``Z`` ``[N, rank]`` (fp32 on ``dev``).
    Runs covariance and ``eigh`` in fp64 on CUDA when ``dev`` is CUDA, else on CPU."""
    dev = torch.device(dev)
    f64_dev = dev if dev.type == "cuda" else torch.device("cpu")
    Xd = X.to(f64_dev).double()
    mu = Xd.mean(0)
    Xc = Xd - mu
    e, U = torch.linalg.eigh(Xc.T @ Xc / max(len(X) - 1, 1))
    e, U = e.flip(0), U.flip(1)
    rank = max(1, int((e > rank_tol * e[0].clamp_min(1e-30)).sum().item()))
    s = e[:rank].clamp_min(1e-30).sqrt()
    Z = (Xc @ (U[:, :rank] / s[None])).float().to(dev)
    return mu.cpu(), s.cpu(), U.cpu(), rank, Z


def fit(X: torch.Tensor, seed: int = 0, rank_tol: float = 1e-4, dev="cpu") -> dict:
    """ICA of keys ``X`` ``[N, d]`` (covariance/``eigh``/decorrelation in fp64 on CUDA when ``dev`` is CUDA, else CPU):
    ``filters`` ``W`` ``[d, d]`` (rows), ``patterns`` ``A`` ``[d, d]`` (columns; ``W A = I``), ``mean`` ``[d]``, ``rank``,
    ``iters``, fp64. Components whiten the live subspace (the covariance's eigenvalues past ``rank_tol`` of the largest),
    each with unit variance over ``X``; the null space completes the basis orthonormally after them, at rows ``rank`` on.
    Unoriented and unordered (``finish``)."""
    mu, s, U, rank, Z = _whiten(X, rank_tol, dev)
    R, iters = fastica(Z, seed)
    W = torch.cat([(R / s[None]) @ U[:, :rank].T, U[:, rank:].T])
    A = torch.cat([(U[:, :rank] * s[None]) @ R.T, U[:, rank:]], 1)
    return {"filters": W, "patterns": A, "mean": mu, "rank": rank, "iters": iters}


def fit_heads(X: torch.Tensor, parity: torch.Tensor, rank_tol: float = 1e-4, dev="cpu",
              split_at: int = 0) -> list[dict]:
    """``fit`` (whole + even/odd halves) and ``finish`` for all heads of a layer ``X`` ``[N, H, hd]`` at once,
    batching FastICA across heads sharing ``(N, rank)`` on ``dev``. With ``split_at > 0`` (Daughter's shifted half-keys:
    64), fits ``X[:, :, :split_at]`` and ``X[:, :, split_at:]`` separately and assembles block-diagonal ``filters`` and
    ``patterns`` so shifted and unshifted key subspaces never mix."""
    if split_at > 0:
        lo = fit_heads(X[:, :, :split_at], parity, rank_tol=rank_tol, dev=dev, split_at=0)
        hi = fit_heads(X[:, :, split_at:], parity, rank_tol=rank_tol, dev=dev, split_at=0)
        hd = X.shape[2]
        out = []
        for a, b in zip(lo, hi):
            W = torch.zeros(hd, hd, dtype=a["filters"].dtype)
            A = torch.zeros(hd, hd, dtype=a["patterns"].dtype)
            W[:split_at, :split_at], W[split_at:, split_at:] = a["filters"], b["filters"]
            A[:split_at, :split_at], A[split_at:, split_at:] = a["patterns"], b["patterns"]
            shifted = torch.cat([torch.ones(split_at, dtype=torch.bool), torch.zeros(hd - split_at, dtype=torch.bool)])
            out.append({
                "filters": W, "patterns": A, "mean": torch.cat([a["mean"], b["mean"]]),
                "live": torch.cat([a["live"], b["live"]]),
                "stability": torch.cat([a["stability"], b["stability"]]),
                "kurtosis": torch.cat([a["kurtosis"], b["kurtosis"]]),
                "skew": torch.cat([a["skew"], b["skew"]]),
                "shifted": shifted,
                "rank": a["rank"] + b["rank"],
                "iters": [max(x, y) for x, y in zip(a["iters"], b["iters"])],
            })
        return out
    dev = torch.device(dev)
    H = X.shape[1]
    splits = []
    for mask, seed in ((None, 0), (parity == 0, 1), (parity == 1, 2)):
        Xs = X if mask is None else X[mask]
        whitened = [_whiten(Xs[:, g], rank_tol, dev) for g in range(H)]
        ics = fastica_batched([w[4] for w in whitened], [seed] * H)
        res = []
        for (mu, s, U, rank, _), (R, iters) in zip(whitened, ics):
            W = torch.cat([(R / s[None]) @ U[:, :rank].T, U[:, rank:].T])
            A = torch.cat([(U[:, :rank] * s[None]) @ R.T, U[:, rank:]], 1)
            res.append({"filters": W, "patterns": A, "mean": mu, "rank": rank, "iters": iters})
        splits.append(res)
    whole, h0, h1 = splits
    return [finish(X[:, g], whole[g], [h0[g], h1[g]], dev=dev) | {"iters": [whole[g]["iters"], h0[g]["iters"], h1[g]["iters"]]}
            for g in range(H)]


def best_cos(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """For each column of ``A``, the largest ``|cos|`` with a column of ``B``."""
    a, b = A / A.norm(dim=0).clamp_min(1e-30), B / B.norm(dim=0).clamp_min(1e-30)
    return (a.T @ b).abs().max(1).values


def finish(X: torch.Tensor, whole: dict, halves: list[dict], dev="cpu") -> dict:
    """``fit``'s basis for keys ``X``, oriented and ordered: each live component's sign set so its keys' skew is
    positive, the live components by ``stability`` (the mean over ``halves``' fits of its pattern's ``best_cos`` with
    theirs), the null space after. Adds ``live``, ``stability``, ``kurtosis`` and ``skew`` ``[d]`` (NaN past ``rank``)."""
    W, A, r = whole["filters"].clone(), whole["patterns"].clone(), whole["rank"]
    f64_dev = torch.device(dev) if torch.device(dev).type == "cuda" else torch.device("cpu")
    proj = (X.to(f64_dev).double() - whole["mean"].to(f64_dev)) @ W[:r].to(f64_dev).T
    kurt, skew = moments(proj)
    sign = torch.where(skew < 0, -1.0, 1.0).double()
    stab = torch.stack([best_cos(A[:, :r], h["patterns"][:, :h["rank"]]) for h in halves]).mean(0)
    order = torch.cat([stab.argsort(descending=True), torch.arange(r, len(W))])
    W[:r] *= sign[:, None]
    A[:, :r] *= sign[None]
    nan = torch.full((len(W) - r,), float("nan"), dtype=torch.float64)
    return {"filters": W[order], "patterns": A[:, order], "mean": whole["mean"],
            "live": (order < r), "stability": torch.cat([stab, nan])[order],
            "kurtosis": torch.cat([kurt, nan])[order], "skew": torch.cat([skew * sign, nan])[order],
            "rank": r, "iters": whole["iters"]}


def basis_path(model_id: str) -> Path:
    """Local fit file ``data/fits/kq_basis_<model>.pt``, released to ``rs-lenses-<family>/<model>/kq-basis.pt``."""
    return FITS / f"kq_basis_{arch.stem(model_id)}.pt"


def write_basis(model_id: str, layer: int, heads: list[dict], side: str = "k",
                stride: int | None = None, positions: int | None = None) -> None:
    """Save layer ``layer``'s ``finish``ed ``side`` basis into ``data/fits/kq_basis_<model>.pt``, preserving other
    layers and the other side."""
    path = basis_path(model_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = torch.load(path, weights_only=True, map_location="cpu") if path.exists() else {"model": model_id, "k": {}, "q": {}}
    cat = lambda k: torch.cat([b[k] for b in heads])  # noqa: E731
    entry = {
        "W": torch.stack([b["filters"] for b in heads]).float().contiguous(),
        "A": torch.stack([b["patterns"] for b in heads]).float().contiguous(),
        "mu": torch.stack([b["mean"] for b in heads]).float().contiguous(),
        "live": cat("live").bool().contiguous(),
        "stability": cat("stability").float().contiguous(),
        "kurtosis": cat("kurtosis").float().contiguous(),
        "skew": cat("skew").float().contiguous(),
    }
    if "shifted" in heads[0]:
        entry["shifted"] = cat("shifted").bool().contiguous()
    data.setdefault(side, {})[int(layer)] = entry
    data["layers"] = sorted({int(l) for s in SIDES for l in data.get(s, {})})
    if stride is not None:
        data["stride"] = int(stride)
    if positions is not None:
        data["positions"] = int(positions)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(data, tmp)
    tmp.replace(path)
    _load_bases.cache_clear()


@functools.cache
def _load_bases(model_id: str) -> dict:
    """Load the model's K/Q basis dict from ``data/fits/kq_basis_<model>.pt`` if present, else from its lens repo
    (``arch.homes``: ``stdlogits/rs-lenses-<family>/<model>/kq-basis.pt``)."""
    path = basis_path(model_id)
    if path.exists():
        return torch.load(path, weights_only=True, map_location="cpu")
    from huggingface_hub import hf_hub_download
    repo, _, rev = arch.homes(model_id)
    return torch.load(hf_hub_download(repo, f"{arch.stem(model_id)}/kq-basis.pt", revision=rev),
                      weights_only=True, map_location="cpu")


def built(model_id: str) -> bool:
    """Whether the model has K and Q bases for every softmax layer (local fit or released in ``rs-lenses``)."""
    L = layers(model_id)
    if not L:
        return False
    try:
        data = _load_bases(model_id)
    except Exception:
        return False
    return all(l in data.get(s, {}) for l in L for s in SIDES)


def basis(model_id: str, layer: int, dev="cpu") -> dict:
    """Layer ``layer``'s fitted bases, fp32, ``{"k": …, "q": …}``: per head the filters ``W`` ``[heads, hd, hd]``
    (rows), the patterns ``A`` ``[heads, hd, hd]`` (columns), the mean ``mu`` ``[heads, hd]``; ``live``,
    ``stability``, ``kurtosis`` and ``skew`` ``[heads · hd]``."""
    data = _load_bases(model_id)
    return {side: {k: v.to(dev) for k, v in data[side][int(layer)].items()} for side in SIDES}


def pairs(model_id: str, layer: int, dev="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """``(M, β)``: ``M`` ``[H, hd_q, hd_k]``, each query head's ``scale · Bᵀ A`` against its key-value head's patterns
    (Q neuron ``i`` by K neuron ``j``: the logit's change per unit of both), and ``β`` ``[H, hd_k]``, ``scale · Aᵀ ν``,
    the head's average query's pull on each K neuron (module docstring)."""
    geo = arch.layout(model_id)[layer]
    b = basis(model_id, layer, dev)
    scale = geo.head_dim ** -0.5
    A = b["k"]["A"].repeat_interleave(geo.q_heads // geo.kv_heads, 0)  # [H, d, j]
    return scale * b["q"]["A"].mT @ A, scale * torch.einsum("hdj,hd->hj", A, b["q"]["mu"])


# ---------------------------------------------------------------- activations and reads


def activations(b: dict, k: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(K, Q)``, ``[B, T, G · hd]`` and ``[B, T, H · hd]`` in fp32, from keys ``k`` ``[B, T, G, hd]`` and queries ``q``
    ``[B, T, H, hd]`` after their norms (``basis`` ``b``)."""
    K = torch.einsum("btgd,gcd->btgc", k.float() - b["k"]["mu"], b["k"]["W"])
    Q = torch.einsum("bthd,hcd->bthc", q.float() - b["q"]["mu"], b["q"]["W"])
    return K.flatten(2), Q.flatten(2)


def cross(b: dict, k: torch.Tensor, q: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(λ, κ)``, each ``[B, T, H, hd]`` in fp32: every K neuron's query-side read in each query head reading it,
    ``λ_j(t) = scale · a_j · q̂_t`` (its logit term at key ``s`` is ``λ_j(t) K_j(s)``), and every Q neuron's key-side read,
    ``κ_i(s) = scale · b_i · (k̂_s − μ)`` (its term ``Q_i(t) κ_i(s)``)."""
    B, T, H, hd = q.shape
    G = k.shape[2]
    rep = H // G
    # Zero-copy GQA: project grouped queries/keys directly against [G, hd, hd] and [G, rep, hd, hd].
    lam = scale * torch.einsum("btgrd,gdj->btgrj", q.float().view(B, T, G, rep, hd), b["k"]["A"]).reshape(B, T, H, hd)
    kc = k.float() - b["k"]["mu"]  # [B, T, G, hd]
    kap = scale * torch.einsum("btgd,grdi->btgri", kc, b["q"]["A"].view(G, rep, hd, hd)).reshape(B, T, H, hd)
    return lam, kap


def read_rows(model_id: str, layer: int, dev="cpu") -> dict:
    """Each K and Q neuron's row of the attention's input, fp32: ``k`` ``[n_k, d]`` and ``q`` ``[n_q, d]``, its filter
    through its norm's gain and ``W_k`` or ``W_q``, each times the input norm's scale (``arch.qk``), covectors at the
    mixer's input. A norm's rms is a position's own size, so the rows are the directions the units read, as a QK
    neuron's are."""
    geo = arch.layout(model_id)[layer]
    G, H, hd = geo.kv_heads, geo.q_heads, geo.head_dim
    r, b = arch.qk(model_id, geo, dev), basis(model_id, layer, dev)
    gain = lambda side, n: torch.ones(n, hd, device=dev) if r[f"{side}_norm"] is None else r[f"{side}_norm"]  # noqa: E731
    Wk = (r["Wk"].view(G, hd, -1) * gain("k", G)[..., None])
    Wq = (r["Wq"].view(H, hd, -1) * gain("q", H)[..., None])
    return {"k": torch.einsum("gcd,gdx->gcx", b["k"]["W"], Wk).flatten(0, 1),
            "q": torch.einsum("hcd,hdx->hcx", b["q"]["W"], Wq).flatten(0, 1)}


# ---------------------------------------------------------------- what the attention moves, to first order


class State(NamedTuple):
    """A softmax layer over a batch of documents (``attend``), fp32: queries and keys after their norms and the norms'
    rsqrts (per head ``[B, T, H, 1]``, or over the whole projection ``[B, T, 1]``), the attention, the values, the gate
    and the mixed values (in the fitted OV basis when ``ov_basis`` is passed), the units' activations (``K`` at each key
    slot, shifted for leading ``shift`` dims; ``K_raw`` at the token that produced it), cross reads and the keys'
    running means."""
    q: torch.Tensor  # [B, T, H, hd]
    k: torch.Tensor  # [B, T, G, hd]
    rq: torch.Tensor | None
    rk: torch.Tensor | None
    p: torch.Tensor  # [B, H, T, T]
    v: torch.Tensor  # [B, T, G, hd] or [B, T, H, hd] when ov_basis is applied
    sg: torch.Tensor | None  # [B, T, H, hd]: σ(gate), None ungated
    o: torch.Tensor  # [B, T, H, hd]
    K: torch.Tensor  # [B, T, G, hd]: effective key activations at key slot s
    Q: torch.Tensor  # [B, T, H, hd]
    lam: torch.Tensor  # [B, T, H, hd]
    kap: torch.Tensor
    Kbar: torch.Tensor  # [B, T, G, hd]
    rep: int
    K_raw: torch.Tensor  # [B, T, G, hd]: unshifted key activations at token t
    shift: int = 0
    v_per_head: bool = False


_CAUSAL_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _causal_mask(T: int, device: torch.device) -> torch.Tensor:
    key = (T, device)
    m = _CAUSAL_CACHE.get(key)
    if m is None:
        m = torch.ones(T, T, dtype=torch.bool, device=device).tril()
        if len(_CAUSAL_CACHE) < 16:
            _CAUSAL_CACHE[key] = m
    return m


def _shift_keys(k: torch.Tensor, shift: int) -> torch.Tensor:
    """Shift leading ``shift`` channels of ``k`` ``[B, T, G, hd]`` right by 1 position (zeros at position 0)."""
    if shift <= 0:
        return k
    k_prev = torch.cat([torch.zeros_like(k[:, :1, :, :shift]), k[:, :-1, :, :shift]], dim=1)
    return torch.cat([k_prev, k[:, :, :, shift:]], dim=-1)


def attend(at, x: torch.Tensor, b: dict, need_ov: bool = True, ov_basis: dict | None = None) -> State:
    """A softmax-attention mixer ``at`` over documents ``x`` ``[B, T, d]`` (its input norm's output, padded at the end,
    which no earlier position sees), as the model runs it without RoPE, and the bases ``b`` (``basis``) on it.
    Supports Daughter's shifted half-keys (``at.key_shift_dims``) and lag-only ``at.pos_bias``. With ``ov_basis``,
    projects ``v`` and ``o`` into the fitted synthetic OV basis so ``q_feeds``, ``k_feeds`` and ``ov_drivers`` target
    the synthetic OV neurons. With ``need_ov=False``, skips ``v``, ``o``, ``sg`` (set to None)."""
    from neuron_lens import layers, ov_neurons
    from neuron_lens.rules import gate_proj
    B, T, _ = x.shape
    hd = at.head_dim
    shift = int(getattr(at, "key_shift_dims", 0))
    xf = x.float()
    lin = lambda mod: torch.nn.functional.linear(xf, mod.weight.float())  # noqa: E731
    q, k = lin(at.q_proj).view(B, T, -1, hd), lin(at.k_proj).view(B, T, -1, hd)
    qn, rq, _ = layers._qk_normed(getattr(at, "q_norm", None), q)
    kn, rk, _ = layers._qk_normed(getattr(at, "k_norm", None), k)
    qn, kn = qn.float(), kn.float()
    k_eff = _shift_keys(kn, shift)
    H, G = qn.shape[2], kn.shape[2]
    rep = H // G
    # Zero-copy GQA batched GEMM: [B, G, rep, T, hd] @ [B, G, 1, hd, T] -> [B, H, T, T].
    qn_g = qn.view(B, T, G, rep, hd).permute(0, 2, 3, 1, 4)
    kn_g = k_eff.permute(0, 2, 3, 1).unsqueeze(2)
    logit = (qn_g @ kn_g).mul_(at.scaling).reshape(B, H, T, T)
    if getattr(at, "pos_bias", None) is not None:
        logit = logit + at.pos_bias[:, :T, :T].float().unsqueeze(0)
    p = logit.masked_fill(~_causal_mask(T, x.device), -torch.inf).softmax(-1)
    del logit
    v_per_head = False
    if need_ov:
        v = lin(getattr(at, "v_proj", None) or at.k_proj).view(B, T, G, hd)
        v_g = v.permute(0, 2, 1, 3).unsqueeze(2)  # [B, G, 1, T, hd]
        o = (p.view(B, G, rep, T, T) @ v_g).permute(0, 3, 1, 2, 4).reshape(B, T, H, hd)
        gp = gate_proj(at)
        sg = None if gp is None else torch.sigmoid(lin(gp)).view(o.shape)
        if ov_basis is not None:
            v_h = v.repeat_interleave(rep, dim=2) if rep > 1 else v
            v = ov_neurons.project(ov_basis, v_h)
            o = ov_neurons.project(ov_basis, o)
            v_per_head = True
    else:
        v = o = sg = None
    K_raw, Q = activations(b, kn, qn)
    K_raw, Q = K_raw.view(kn.shape), Q.view(qn.shape)
    K = activations(b, k_eff, qn)[0].view(kn.shape) if shift > 0 else K_raw
    lam, kap = cross(b, k_eff, qn, at.scaling)
    Kbar = K.cumsum(1) / torch.arange(1, T + 1, device=x.device)[None, :, None, None]
    return State(qn, kn, rq, rk, p, v, sg, o, K, Q, lam, kap, Kbar, rep, K_raw, shift, v_per_head)


def q_feeds(s: State, bi, t, h, c) -> torch.Tensor:
    """``[F, hd]``: Q neurons ``(h, c)`` at queries ``t`` of documents ``bi`` (each ``[F]``), each one's first-order part of
    its head's OV neurons there (module docstring), ``σ_ch(t) Q_c(t) Σ_s p_ts κ_c(s) (v_s,ch − ō_ch(t))``."""
    w = s.p[bi, h, t] * s.kap[bi, :, h, c] * s.Q[bi, t, h, c][:, None]  # [F, T]: the unit's terms, weighted by the attention
    vh = h if s.v_per_head else h // s.rep
    f = torch.einsum("fs,fsd->fd", w, s.v[bi, :, vh]) - w.sum(1, keepdim=True) * s.o[bi, t, h]
    return f if s.sg is None else f * s.sg[bi, t, h]


def k_feeds(s: State, bi, t, g, c) -> torch.Tensor:
    """``[F, rep, hd]``: K neurons ``(g, c)`` at keys ``t`` of documents ``bi``, each one's first-order part of the OV
    neurons of every query head reading ``g``, summed over the later queries ``u`` (module docstring):
    ``Σ_u σ_ch(u) p_ut λ_c(u) (K_c(t) − K̄_c(u)) (v_t,ch − ō_ch(u))``. For shifted leading channels (``c < s.shift``),
    the key produced at token ``t`` occupies key slot ``t + 1`` (empty when ``t + 1 == T``)."""
    T = s.K.shape[1]
    hs = g[:, None] * s.rep + torch.arange(s.rep, device=g.device)  # [F, rep]
    b2 = bi[:, None]
    is_prev = (c < s.shift) if s.shift > 0 else torch.zeros_like(c, dtype=torch.bool)
    slot = torch.where(is_prev, t + 1, t)
    valid = slot < T
    slot_c = slot.clamp_max(T - 1)
    w = s.p[b2, hs, :, slot_c[:, None]] * s.lam[b2, :, hs, c[:, None]] * (
        s.K_raw[bi, t, g, c][:, None] - s.Kbar[bi, :, g, c])[:, None]
    if not valid.all():
        w = w * valid[:, None, None]
    gate = 1.0 if s.sg is None else s.sg[b2, :, hs]  # [F, rep, T, hd]
    v_slot = s.v[b2, slot_c[:, None], hs].unsqueeze(2) if s.v_per_head else s.v[bi, slot_c, g][:, None, None]
    return torch.einsum("fru,frud->frd", w, gate * (v_slot - s.o[b2, :, hs]))


def ov_drivers(s: State, bi, t, h, ch) -> tuple[torch.Tensor, torch.Tensor]:
    """``(Q parts [F, hd], K parts [F, 2, hd])``: OV neurons ``(h, ch)`` firing at ``t`` of documents ``bi``, each one's
    first-order part by its head's Q neurons and its key-value head's K neurons (module docstring), ``σ_ch(t) Σ_s p_ts
    term_s (v_s,ch − ō_ch(t))``, ``term_s`` a Q neuron's ``Q_i(t) κ_i(s)`` or a K neuron's ``λ_j(t) K_j(s)``, the latter
    split over the keys where ``K_j`` is positive and negative (its poles)."""
    g = h // s.rep
    vh = h if s.v_per_head else g
    w = s.p[bi, h, t] * (s.v[bi, :, vh, ch] - s.o[bi, t, h, ch][:, None])  # [F, T]
    if s.sg is not None:
        w = w * s.sg[bi, t, h, ch][:, None]
    qp = s.Q[bi, t, h] * torch.einsum("fs,fsi->fi", w, s.kap[bi, :, h])
    Kg = s.K[bi, :, g]  # [F, T, hd]
    kp = s.lam[bi, t, h][:, None] * torch.stack([torch.einsum("fs,fsj->fj", w, Kg.clamp_min(0)),
                                                 torch.einsum("fs,fsj->fj", w, Kg.clamp_max(0))], 1)
    return qp, kp
