"""Batched symmetric ``logcosh`` FastICA, whitening, and block-split basis fitting for K, Q, and synthetic OV units."""
from __future__ import annotations

import torch

from neuron_lens import device as _dev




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
    f64_dev = _dev.f64_device(Z.device)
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
            f64_dev = _dev.f64_device(zdev)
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


def _whiten_heads(X: torch.Tensor, rank_tol: float, dev) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]]:
    """Batched ``_whiten`` across heads of ``X`` ``[N, H, d]``, chunked to ~2 GiB fp64 peak."""
    dev = torch.device(dev)
    f64_dev = _dev.f64_device(dev)
    N, H, d = X.shape
    chunk_h = max(1, (2 * 2**30) // max(1, N * d * 8))
    out = []
    for h0 in range(0, H, chunk_h):
        h1 = min(h0 + chunk_h, H)
        Xd = X[:, h0:h1].transpose(0, 1).to(f64_dev).to(dtype=torch.float64, copy=True)  # [c, N, d]
        mu = Xd.mean(1)  # [c, d]
        Xd.sub_(mu[:, None])
        cov = torch.bmm(Xd.mT, Xd) / max(N - 1, 1)
        e, U = torch.linalg.eigh(cov)
        e, U = e.flip(-1), U.flip(-1)
        mu_c, U_c = mu.cpu(), U.cpu()
        for g in range(h1 - h0):
            rank = max(1, int((e[g] > rank_tol * e[g, 0].clamp_min(1e-30)).sum().item()))
            s = e[g, :rank].clamp_min(1e-30).sqrt()
            Z = (Xd[g] @ (U[g, :, :rank] / s[None])).float().to(dev)
            out.append((mu_c[g], s.cpu(), U_c[g], rank, Z))
        del Xd, cov, e, U
    return out


def fit(X: torch.Tensor, seed: int = 0, rank_tol: float = 1e-4, dev="cpu") -> dict:
    """ICA of keys ``X`` ``[N, d]`` (covariance/``eigh``/decorrelation in fp64 on CUDA when ``dev`` is CUDA, else CPU):
    ``filters`` ``W`` ``[d, d]`` (rows), ``patterns`` ``A`` ``[d, d]`` (columns; ``W A = I``), ``mean`` ``[d]``, ``rank``,
    ``iters``, fp64. Components whiten the live subspace (the covariance's eigenvalues past ``rank_tol`` of the largest),
    each with unit variance over ``X``; the null space completes the basis orthonormally after them, at rows ``rank`` on.
    Unoriented and unordered (``finish``)."""
    mu, s, U, rank, Z = _whiten_heads(X[:, None, :], rank_tol, dev)[0]
    R, iters = fastica(Z, seed)
    W = torch.cat([(R / s[None]) @ U[:, :rank].T, U[:, rank:].T])
    A = torch.cat([(U[:, :rank] * s[None]) @ R.T, U[:, rank:]], 1)
    return {"filters": W, "patterns": A, "mean": mu, "rank": rank, "iters": iters}


def fit_heads(X: torch.Tensor, parity: torch.Tensor, rank_tol: float = 1e-4, dev="cpu",
              split_mask: torch.Tensor | None = None, split_name: str = "rotary") -> list[dict]:
    """``fit`` (whole + even/odd halves) and ``finish`` for all heads of a layer ``X`` ``[N, H, hd]`` at once,
    batching FastICA across heads sharing ``(N, rank)`` on ``dev``. With a boolean ``split_mask`` ``[hd]`` having both
    True and False coordinates (partial/proportional RoPE or Daughter's shifted half-keys), fits the True and False
    subspaces separately and assembles block filters/patterns (True components first, then False) so the two subspaces
    never mix, attaching the ``split_name`` boolean flag per component."""
    if split_mask is not None:
        mask = split_mask.bool().cpu()
        hd = X.shape[2]
        n_a = int(mask.sum().item())
        if 0 < n_a < hd:
            idx_a = mask.nonzero().squeeze(1)
            idx_b = (~mask).nonzero().squeeze(1)
            lo = fit_heads(X[:, :, idx_a], parity, rank_tol=rank_tol, dev=dev)
            hi = fit_heads(X[:, :, idx_b], parity, rank_tol=rank_tol, dev=dev)
            flag = torch.cat([torch.ones(n_a, dtype=torch.bool), torch.zeros(hd - n_a, dtype=torch.bool)])
            out = []
            for a, b in zip(lo, hi):
                W = torch.zeros(hd, hd, dtype=a["filters"].dtype)
                A = torch.zeros(hd, hd, dtype=a["patterns"].dtype)
                W[:n_a, idx_a] = a["filters"]
                W[n_a:, idx_b] = b["filters"]
                A[idx_a, :n_a] = a["patterns"]
                A[idx_b, n_a:] = b["patterns"]
                mu = torch.empty(hd, dtype=a["mean"].dtype)
                mu[idx_a] = a["mean"]
                mu[idx_b] = b["mean"]
                out.append({
                    "filters": W, "patterns": A, "mean": mu,
                    "live": torch.cat([a["live"], b["live"]]),
                    "stability": torch.cat([a["stability"], b["stability"]]),
                    "kurtosis": torch.cat([a["kurtosis"], b["kurtosis"]]),
                    "skew": torch.cat([a["skew"], b["skew"]]),
                    split_name: flag.clone(),
                    "rank": a["rank"] + b["rank"],
                    "iters": [max(x, y) for x, y in zip(a["iters"], b["iters"])],
                })
            return out
        out = fit_heads(X, parity, rank_tol=rank_tol, dev=dev)
        if split_name == "rotary":
            flag = torch.full((hd,), n_a == hd, dtype=torch.bool)
            for h_dict in out:
                h_dict["rotary"] = flag.clone()
        return out
    dev = torch.device(dev)
    H = X.shape[1]
    splits = []
    for mask, seed in ((None, 0), (parity == 0, 1), (parity == 1, 2)):
        Xs = X if mask is None else X[mask]
        whitened = _whiten_heads(Xs, rank_tol, dev)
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
    f64_dev = _dev.f64_device(dev)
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


