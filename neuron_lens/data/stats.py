"""Small statistics shared by the pipeline and the checks."""
import torch


def bh(p: torch.Tensor) -> torch.Tensor:
    """Benjamini-Hochberg q-values of the p-values ``p``."""
    order = p.argsort()
    ranked = p[order] * len(p) / torch.arange(1, len(p) + 1, device=p.device, dtype=p.dtype)
    q = torch.empty_like(p)
    q[order] = ranked.flip(0).cummin(0).values.flip(0).clamp_max(1)
    return q


def null_p(stat: torch.Tensor, null: torch.Tensor) -> torch.Tensor:
    """Each statistic's p-value: the share of the null (mismatched pairs) scoring as high, with
    the add-one correction; NaN statistics get 1."""
    null = null[~null.isnan()].sort().values
    ge = len(null) - torch.searchsorted(null, torch.nan_to_num(stat, nan=-float("inf")).contiguous())
    return (1 + ge) / (1 + len(null))


def _as_f64(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return (x if x.is_cuda else x.cpu()).double()
    return torch.as_tensor(x, dtype=torch.float64)


def _as_rank_input(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x if x.is_cuda else x.cpu()
        return t if t.dtype in (torch.float32, torch.float64) else t.double()
    return torch.as_tensor(x, dtype=torch.float64)


def average_ranks(x) -> torch.Tensor:
    """1D ``[N]`` or 2D ``[B, N]`` row-wise average midranks (1-based, fp64 on CUDA else CPU): ties share their mean rank.
    Sorts ``float32`` inputs directly in ``float32`` (halving sort memory/time) and ``float64`` inputs in ``float64``."""
    t = _as_rank_input(x)
    if t.ndim == 1:
        n = len(t)
        if n == 0:
            return torch.empty(0, dtype=torch.float64, device=t.device)
        vals, order = torch.sort(t)
        use_i32 = n < (1 << 30)
        lo = torch.searchsorted(vals, vals, right=False, out_int32=use_i32)
        hi = torch.searchsorted(vals, vals, right=True, out_int32=use_i32)
        del vals
        lo.add_(hi)
        del hi
        mid = lo.double().mul_(0.5).add_(0.5)
        del lo
        ranks = torch.empty(n, dtype=torch.float64, device=t.device)
        ranks[order] = mid
        return ranks
    if t.ndim != 2:
        raise ValueError(f"average_ranks expects 1D or 2D input, got {t.ndim}D")
    B, n = t.shape
    if B == 0 or n == 0:
        return torch.empty((B, n), dtype=torch.float64, device=t.device)
    vals, order = torch.sort(t, dim=1)
    use_i32 = n < (1 << 30)
    lo = torch.searchsorted(vals, vals, right=False, out_int32=use_i32)
    hi = torch.searchsorted(vals, vals, right=True, out_int32=use_i32)
    del vals
    lo.add_(hi)
    del hi
    mid = lo.double().mul_(0.5).add_(0.5)
    del lo
    ranks = torch.empty((B, n), dtype=torch.float64, device=t.device)
    ranks.scatter_(1, order, mid)
    return ranks


def spearman(a, b) -> float:
    """Tie-aware Spearman rank correlation of 1D sequences or tensors ``a`` and ``b``."""
    ra, rb = average_ranks(a), average_ranks(b)
    return torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()


def auroc(score, pos) -> float:
    """Tie-aware AUROC of ``score`` against boolean/0-1 labels ``pos`` (exact Mann-Whitney U with 0.5 tie credit)."""
    s = _as_f64(score)
    p = (pos.to(s.device) if isinstance(pos, torch.Tensor) else torch.as_tensor(pos, device=s.device)).bool()
    n1, n0 = int(p.sum()), int((~p).sum())
    if not (n1 and n0):
        return float("nan")
    r = average_ranks(s)
    return ((r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)).item()


def auroc_groups(pos, neg) -> float:
    """Tie-aware AUROC between pre-split positive and negative score arrays."""
    p, n = _as_f64(pos), _as_f64(neg)
    if not (len(p) and len(n)):
        return float("nan")
    scores = torch.cat([p, n])
    labels = torch.cat([torch.ones(len(p), dtype=torch.bool, device=scores.device),
                        torch.zeros(len(n), dtype=torch.bool, device=scores.device)])
    return auroc(scores, labels)


def pearson(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per row, over columns."""
    x = x - x.mean(-1, keepdim=True)
    y = y - y.mean(-1, keepdim=True)
    return (x * y).sum(-1) / (x.norm(dim=-1) * y.norm(dim=-1)).clamp_min(1e-12)


def centered_ranks(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Ranks along ``dim``, centered: their correlations are Spearman's."""
    r = x.argsort(dim).argsort(dim).float()
    return r - r.mean(dim, keepdim=True)


def modal_share(tok: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """Per row, the share of usable items (``ok``) that carry the row's most common token (O(N·K log K))."""
    K = tok.shape[-1]
    if K == 0:
        return torch.zeros(tok.shape[:-1], dtype=torch.float32, device=tok.device)
    flat_t = tok.reshape(-1, K)
    flat_ok = ok.reshape(-1, K)
    # Sort valid tokens before invalid ones (sentinel > max token) so runs of equal valid tokens are contiguous.
    sentinel = (flat_t.amax().clamp_min(0) + 1) if flat_t.numel() else 1
    key = torch.where(flat_ok, flat_t, sentinel)
    vals, _ = key.sort(dim=1)
    n_ok = flat_ok.sum(1)
    valid = vals < sentinel
    starts = torch.ones_like(vals, dtype=torch.bool)
    starts[:, 1:] = vals[:, 1:] != vals[:, :-1]
    pos = torch.arange(K, device=tok.device)[None, :].expand_as(vals)
    run_start = torch.where(starts, pos, 0).cummax(dim=1).values
    run_len = torch.where(valid, pos - run_start + 1, 0)
    return (run_len.amax(dim=1) / n_ok.clamp_min(1)).view(tok.shape[:-1])
