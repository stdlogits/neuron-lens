"""Small statistics shared by the pipeline and the checks."""
import torch


def bh(p: torch.Tensor) -> torch.Tensor:
    """Benjamini-Hochberg q-values of the p-values ``p``."""
    order = p.argsort()
    ranked = p[order] * len(p) / torch.arange(1, len(p) + 1)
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


def average_ranks(x) -> torch.Tensor:
    """1D average midranks (1-based, fp64 on CUDA else CPU): ties share their mean rank."""
    t = _as_f64(x)
    n = len(t)
    if n == 0:
        return torch.empty(0, dtype=torch.float64, device=t.device)
    vals, order = torch.sort(t)
    lo = torch.searchsorted(vals, vals, right=False)
    hi = torch.searchsorted(vals, vals, right=True) - 1
    mid = 0.5 * (lo + hi).double() + 1.0
    ranks = torch.empty(n, dtype=torch.float64, device=t.device)
    ranks[order] = mid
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
    """Per row, the share of usable items (``ok``) that carry the row's most common token."""
    same = (tok[..., :, None] == tok[..., None, :]) & ok[..., :, None] & ok[..., None, :]
    return same.sum(-1).amax(-1) / ok.sum(-1).clamp_min(1)
