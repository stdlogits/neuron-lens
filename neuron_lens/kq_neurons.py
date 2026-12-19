"""K neurons and Q neurons: a softmax attention layer's key and query channels as units, each in a basis fitted to its
own side (findings §35).

A softmax head's query-key product has no channel basis of its own: ``qᵀk`` is unchanged by ``k → A k``,
``q → A⁻ᵀ q``, and nothing elementwise acts on a key or query after its norm (a per-head RMSNorm is rotation-invariant
but for its gain, which a basis absorbs). MLP, OV and QK neurons have a basis that an elementwise nonlinearity or gate
fixes; these units have one we fit, the catalog's first: ICA of each key-value head's keys and, apart, of each query
head's queries (``logcosh`` FastICA in the live subspace after whitening, ``fit``), which finds heavy-tailed, one-sided
directions the native coordinates hide. The site draws them on Ledger's second ramp.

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

Each side's basis is a table, ``k_neurons/basis/L<layer>.parquet`` and ``q_neurons/basis/L<layer>.parquet``
(``scripts/19_kq_basis.py`` fits and writes them), a row per unit: its ``filter`` and ``pattern`` (``d_head`` each), its
head's ``mean``, ``live``, ``stability``, and its side's ``kurtosis`` and ``skew`` over the fit.
"""
from __future__ import annotations

import functools
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neuron_lens import anatomy, arch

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


def head_channel(model_id: str, layer: int, side: str) -> tuple[torch.Tensor, torch.Tensor]:
    """``(head, channel)`` ``[n]`` of each K neuron (its key-value head) or Q neuron (its query head) of ``layer``."""
    hd = arch.layout(model_id)[layer].head_dim
    n = torch.arange(width(model_id, side, layer))
    return n // hd, n % hd


# ---------------------------------------------------------------- the fit


def moments(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per column of ``y`` ``[N, D]``: excess kurtosis and skew, in fp64."""
    y = y.double()
    yc = y - y.mean(0)
    v = yc.pow(2).mean(0).clamp_min(1e-30)
    return yc.pow(4).mean(0) / v.pow(2) - 3, yc.pow(3).mean(0) / v.pow(1.5)


def _decorrelate(W: torch.Tensor) -> torch.Tensor:
    """``(W Wᵀ)^-½ W`` in fp64."""
    e, V = torch.linalg.eigh(W @ W.mT)
    return (V * e.clamp_min(1e-30).rsqrt()[None]) @ V.mT @ W


def _random_rotation(r: int, seed: int) -> torch.Tensor:
    q, s = torch.linalg.qr(torch.randn(r, r, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
    return q * torch.sign(torch.diagonal(s)).clamp_min(-1)[None]


def fastica(Z: torch.Tensor, seed: int = 0, max_iter: int = 400, tol: float = 1e-4) -> tuple[torch.Tensor, int]:
    """Symmetric ``logcosh`` FastICA on whitened rows ``Z`` ``[N, r]`` (on its device): the rotation ``R`` ``[r, r]``
    (fp64, on the CPU), its rows the components, and the iterations taken. The products run in fp32 (TF32 off), the
    decorrelation in fp64."""
    n, r = Z.shape
    Zf = Z.float()
    R = _random_rotation(r, seed)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for it in range(1, max_iter + 1):
            g = torch.tanh(Zf @ R.float().to(Z.device).T)
            gp = (1 - g.square()).mean(0).cpu().double()
            new = _decorrelate((g.T @ Zf).cpu().double() / n - gp[:, None] * R)
            done = (1 - (new * R).sum(1).abs()).max().item() < tol
            R = new
            if done:
                return R, it
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return R, max_iter


def fit(X: torch.Tensor, seed: int = 0, rank_tol: float = 1e-4, dev="cpu") -> dict:
    """ICA of keys ``X`` ``[N, d]`` (on the CPU; FastICA's products on ``dev``): ``filters`` ``W`` ``[d, d]`` (rows),
    ``patterns`` ``A`` ``[d, d]`` (columns; ``W A = I``), ``mean`` ``[d]``, ``rank``, ``iters``, fp64. Components whiten
    the live subspace (the covariance's eigenvalues past ``rank_tol`` of the largest), each with unit variance over
    ``X``; the null space completes the basis orthonormally after them, at rows ``rank`` on. Unoriented and unordered
    (``finish``)."""
    mu = X.double().mean(0)
    Xc = X.double() - mu
    e, U = torch.linalg.eigh(Xc.T @ Xc / max(len(X) - 1, 1))
    e, U = e.flip(0), U.flip(1)
    rank = max(1, int((e > rank_tol * e[0].clamp_min(1e-30)).sum()))
    s = e[:rank].clamp_min(1e-30).sqrt()
    Z = (Xc @ (U[:, :rank] / s[None])).float().to(dev)
    del Xc
    R, iters = fastica(Z, seed)
    W = torch.cat([(R / s[None]) @ U[:, :rank].T, U[:, rank:].T])
    A = torch.cat([(U[:, :rank] * s[None]) @ R.T, U[:, rank:]], 1)
    return {"filters": W, "patterns": A, "mean": mu, "rank": rank, "iters": iters}


def best_cos(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """For each column of ``A``, the largest ``|cos|`` with a column of ``B``."""
    a, b = A / A.norm(dim=0).clamp_min(1e-30), B / B.norm(dim=0).clamp_min(1e-30)
    return (a.T @ b).abs().max(1).values


def finish(X: torch.Tensor, whole: dict, halves: list[dict]) -> dict:
    """``fit``'s basis for keys ``X``, oriented and ordered: each live component's sign set so its keys' skew is
    positive, the live components by ``stability`` (the mean over ``halves``' fits of its pattern's ``best_cos`` with
    theirs), the null space after. Adds ``live``, ``stability``, ``kurtosis`` and ``skew`` ``[d]`` (NaN past ``rank``)."""
    W, A, r = whole["filters"].clone(), whole["patterns"].clone(), whole["rank"]
    kurt, skew = moments((X.double() - whole["mean"]) @ W[:r].T)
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


def basis_path(model_id: str, layer: int, side: str = "k"):
    from neuron_lens.catalog import catalog_dir
    return catalog_dir(model_id) / f"{side}_neurons" / "basis" / f"L{layer:02d}.parquet"


def write_basis(model_id: str, layer: int, heads: list[dict], side: str = "k") -> None:
    """``<side>_neurons/basis/L<layer>.parquet`` from each head's ``finish``ed basis (key-value heads for ``k``, query
    heads for ``q``), a row per unit."""
    from neuron_lens.catalog import write
    hd = arch.layout(model_id)[layer].head_dim
    h, c = head_channel(model_id, layer, side)
    lists = lambda x: pa.array(list(np.asarray(x, dtype=np.float32)), pa.list_(pa.float32(), hd))  # noqa: E731
    cat = lambda k: torch.cat([b[k] for b in heads])  # noqa: E731
    write({"layer": pa.array([layer] * len(h), pa.int16()), "neuron": pa.array(np.arange(len(h)), pa.int16()),
           "head": pa.array(h.numpy(), pa.int16()), "channel": pa.array(c.numpy(), pa.int16()),
           "filter": lists(torch.cat([b["filters"] for b in heads]).numpy()),
           "pattern": lists(torch.cat([b["patterns"].T for b in heads]).numpy()),
           "mean": lists(torch.cat([b["mean"].expand(hd, hd) for b in heads]).numpy()),
           "live": pa.array(cat("live").numpy()), "stability": pa.array(cat("stability").float().numpy()),
           "kurtosis": pa.array(cat("kurtosis").float().numpy()), "skew": pa.array(cat("skew").float().numpy())},
          basis_path(model_id, layer, side))


@functools.cache
def _basis(model_id: str, layer: int, side: str) -> dict:
    t = pq.read_table(basis_path(model_id, layer, side))
    geo = arch.layout(model_id)[layer]
    n, hd = (geo.kv_heads if side == "k" else geo.q_heads), geo.head_dim
    mat = lambda k: torch.from_numpy(np.stack(t.column(k).to_numpy(zero_copy_only=False))).view(n, hd, hd)  # noqa: E731
    return {"W": mat("filter"), "A": mat("pattern").mT, "mu": mat("mean")[:, 0],
            "live": torch.from_numpy(t.column("live").to_numpy(zero_copy_only=False)),
            "stability": torch.from_numpy(t.column("stability").to_numpy())}


def built(model_id: str) -> bool:
    """Whether the model has K and Q neurons: every softmax layer's bases on disk."""
    L = layers(model_id)
    return bool(L) and all(basis_path(model_id, l, s).exists() for l in L for s in SIDES)


def basis(model_id: str, layer: int, dev="cpu") -> dict:
    """Layer ``layer``'s fitted bases, fp32, ``{"k": …, "q": …}``: per head the filters ``W`` ``[heads, hd, hd]``
    (rows), the patterns ``A`` ``[heads, hd, hd]`` (columns), the mean ``mu`` ``[heads, hd]``; ``live`` and
    ``stability`` ``[heads · hd]``."""
    return {side: {k: v.to(dev) for k, v in _basis(model_id, layer, side).items()} for side in SIDES}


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
    H, G = q.shape[2], k.shape[2]
    A = b["k"]["A"].repeat_interleave(H // G, 0)  # [H, d, j]
    lam = scale * torch.einsum("bthd,hdj->bthj", q.float(), A)
    kc = (k.float() - b["k"]["mu"]).repeat_interleave(H // G, 2)  # [B, T, H, d]
    kap = scale * torch.einsum("bthd,hdi->bthi", kc, b["q"]["A"])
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
    and the mixed values, the units' activations, cross reads and the keys' running means."""
    q: torch.Tensor  # [B, T, H, hd]
    k: torch.Tensor  # [B, T, G, hd]
    rq: torch.Tensor | None
    rk: torch.Tensor | None
    p: torch.Tensor  # [B, H, T, T]
    v: torch.Tensor  # [B, T, G, hd]
    sg: torch.Tensor | None  # [B, T, H, hd]: σ(gate), None ungated
    o: torch.Tensor  # [B, T, H, hd]
    K: torch.Tensor  # [B, T, G, hd]
    Q: torch.Tensor  # [B, T, H, hd]
    lam: torch.Tensor  # [B, T, H, hd]
    kap: torch.Tensor
    Kbar: torch.Tensor  # [B, T, G, hd]
    rep: int


def attend(at, x: torch.Tensor, b: dict) -> State:
    """A softmax-attention mixer ``at`` over documents ``x`` ``[B, T, d]`` (its input norm's output, padded at the end,
    which no earlier position sees), as the model runs it without RoPE, and the bases ``b`` (``basis``) on it."""
    from neuron_lens import layers
    from neuron_lens.rules import gate_proj
    B, T, _ = x.shape
    hd = at.head_dim
    lin = lambda mod: torch.nn.functional.linear(x.float(), mod.weight.float())  # noqa: E731
    q, k = lin(at.q_proj).view(B, T, -1, hd), lin(at.k_proj).view(B, T, -1, hd)
    v = lin(getattr(at, "v_proj", None) or at.k_proj).view(B, T, -1, hd)
    qn, rq, _ = layers._qk_normed(getattr(at, "q_norm", None), q)
    kn, rk, _ = layers._qk_normed(getattr(at, "k_norm", None), k)
    qn, kn = qn.float(), kn.float()
    rep = qn.shape[2] // kn.shape[2]
    logit = at.scaling * torch.einsum("bthd,bshd->bhts", qn, kn.repeat_interleave(rep, 2))
    causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
    p = logit.masked_fill(~causal, -torch.inf).softmax(-1)
    o = torch.einsum("bhts,bshd->bthd", p, v.repeat_interleave(rep, 2))
    gp = gate_proj(at)
    sg = None if gp is None else torch.sigmoid(lin(gp)).view(o.shape)
    K, Q = activations(b, kn, qn)
    K, Q = K.view(kn.shape), Q.view(qn.shape)
    lam, kap = cross(b, kn, qn, at.scaling)
    Kbar = K.cumsum(1) / torch.arange(1, T + 1, device=x.device)[None, :, None, None]
    return State(qn, kn, rq, rk, p, v, sg, o, K, Q, lam, kap, Kbar, rep)


def q_feeds(s: State, bi, t, h, c) -> torch.Tensor:
    """``[F, hd]``: Q neurons ``(h, c)`` at queries ``t`` of documents ``bi`` (each ``[F]``), each one's first-order part of
    its head's OV neurons there (module docstring), ``σ_ch(t) Q_c(t) Σ_s p_ts κ_c(s) (v_s,ch − ō_ch(t))``."""
    w = s.p[bi, h, t] * s.kap[bi, :, h, c] * s.Q[bi, t, h, c][:, None]  # [F, T]: the unit's terms, weighted by the attention
    f = torch.einsum("fs,fsd->fd", w, s.v[bi, :, h // s.rep]) - w.sum(1, keepdim=True) * s.o[bi, t, h]
    return f if s.sg is None else f * s.sg[bi, t, h]


def k_feeds(s: State, bi, t, g, c) -> torch.Tensor:
    """``[F, rep, hd]``: K neurons ``(g, c)`` at keys ``t`` of documents ``bi``, each one's first-order part of the OV
    neurons of every query head reading ``g``, summed over the later queries ``u`` (module docstring):
    ``Σ_u σ_ch(u) p_ut λ_c(u) (K_c(t) − K̄_c(u)) (v_t,ch − ō_ch(u))``."""
    hs = g[:, None] * s.rep + torch.arange(s.rep, device=g.device)  # [F, rep]
    b2 = bi[:, None]
    w = s.p[b2, hs, :, t[:, None]] * s.lam[b2, :, hs, c[:, None]] * (s.K[bi, t, g, c][:, None] - s.Kbar[bi, :, g, c])[:, None]
    gate = 1.0 if s.sg is None else s.sg[b2, :, hs]  # [F, rep, T, hd]
    return torch.einsum("fru,frud->frd", w, gate * (s.v[bi, t, g][:, None, None] - s.o[b2, :, hs]))


def ov_drivers(s: State, bi, t, h, ch) -> tuple[torch.Tensor, torch.Tensor]:
    """``(Q parts [F, hd], K parts [F, 2, hd])``: OV neurons ``(h, ch)`` firing at ``t`` of documents ``bi``, each one's
    first-order part by its head's Q neurons and its key-value head's K neurons (module docstring), ``σ_ch(t) Σ_s p_ts
    term_s (v_s,ch − ō_ch(t))``, ``term_s`` a Q neuron's ``Q_i(t) κ_i(s)`` or a K neuron's ``λ_j(t) K_j(s)``, the latter
    split over the keys where ``K_j`` is positive and negative (its poles)."""
    g = h // s.rep
    w = s.p[bi, h, t] * (s.v[bi, :, g, ch] - s.o[bi, t, h, ch][:, None])  # [F, T]
    if s.sg is not None:
        w = w * s.sg[bi, t, h, ch][:, None]
    qp = s.Q[bi, t, h] * torch.einsum("fs,fsi->fi", w, s.kap[bi, :, h])
    Kg = s.K[bi, :, g]  # [F, T, hd]
    kp = s.lam[bi, t, h][:, None] * torch.stack([torch.einsum("fs,fsj->fj", w, Kg.clamp_min(0)),
                                                 torch.einsum("fs,fsj->fj", w, Kg.clamp_max(0))], 1)
    return qp, kp
