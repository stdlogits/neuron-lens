"""Weight-only lens readout of MLP neuron write vectors.

MLP neuron ``n`` at layer ``L`` adds ``a * W_down[:, n]`` to the residual, and ``a`` takes both
signs (SwiGLU's ``up`` factor is linear), so each neuron has two poles, ``+w`` and ``-w`` (one for an
ungated MLP, ``geometry.n_poles``). A lens reads a pole as ``softmax(W_U norm(J_L w))`` (``J_L`` = identity for the
logit lens), with no forward pass. The final norm makes the read independent of ``|w|``, so the probabilities
describe a direction, not an effect size. ``centre``: the final norm is a LayerNorm (``geometry.centred``), which
centres each column first; its bias, the same for every column, is left out.
"""
import torch

WHOLE = 2**32  # entries of the largest unembedding product ``layer_reads`` keeps whole (8 GB in fp16)


def load(model_id: str, dev, *, with_null: bool = False, null_share: float = 0.01) -> tuple:
    """Load the kept tokens' readout matrices on ``dev``: ``(keep, unembed, gamma, emb)`` (or with
    ``with_null=True``, ``(keep, unembed, gamma, null, emb)``).

    - ``keep``: ``catalog.kept(model_id)`` (CPU int64);
    - ``unembed``: kept unembedding rows ``[V, d]`` in fp16 on ``dev``;
    - ``gamma``: final norm scale ``[d]`` in fp32 on ``dev``;
    - ``null`` (when ``with_null``): bottom ``null_share`` right-singular directions of ``W_U diag(γ)``
      (Euclidean, as the final norm's rms takes a write's size);
    - ``emb``: kept centred input embeddings ``[V, d]`` in fp16 on ``dev``."""
    from neuron_lens.models import geometry, projections
    from neuron_lens.data.catalog import kept
    from neuron_lens.models.weights import tensors

    keep = kept(model_id)
    nm = projections.names(model_id)
    head = tensors(model_id, sorted(set(nm.values())))
    unembed = head[nm["unembed"]][keep].to(dev, torch.float16)
    gamma = projections.final_scale(model_id, dev)
    null = None
    if with_null:
        u_full = head[nm["unembed"]]
        gram = torch.zeros(u_full.shape[1], u_full.shape[1], device=dev, dtype=torch.float32)
        for s in range(0, u_full.shape[0], 16384):
            uc = geometry.centre(u_full[s:s + 16384].to(dev, torch.float32) * gamma, model_id)
            gram.addmm_(uc.T, uc)
        eig_dev = "cpu" if torch.device(dev).type == "mps" else dev  # MPS eigh falls back past 32 KB threadgroup limit
        null = torch.linalg.eigh(gram.to(eig_dev))[1][:, :max(1, int(null_share * u_full.shape[1]))].to(dev)
        del gram, u_full
    emb = projections.embed_rows(model_id, head[nm["embed"]][keep])
    emb = (emb - emb.mean(0)).to(dev, torch.float16)
    return (keep, unembed, gamma, null, emb) if with_null else (keep, unembed, gamma, emb)


def rms_norm_columns(t: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6, centre: bool = False) -> torch.Tensor:
    """The model's final norm applied to each column of ``t`` ``[d, n]``: an RMSNorm, or with ``centre`` a LayerNorm."""
    if centre:
        t = t - t.mean(0, keepdim=True)
    return t * torch.rsqrt(t.pow(2).mean(0, keepdim=True) + eps) * gamma[:, None]


def transport(vectors: torch.Tensor, jacobian: torch.Tensor | None) -> torch.Tensor:
    """``J_L @ vectors`` in fp32; ``None`` is the logit lens."""
    vectors = vectors.float()
    return vectors if jacobian is None else jacobian.to(vectors.device, torch.float32) @ vectors


def read(
    vectors: torch.Tensor,
    unembed: torch.Tensor,
    gamma: torch.Tensor,
    jacobian: torch.Tensor | None = None,
    *,
    k: int = 10,
    chunk: int = 1024,
    centre: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-``k`` lens probabilities and token ids per column of ``vectors`` ``[d, n]``.

    The unembedding matmul runs in ``unembed``'s dtype, chunked over columns so the
    ``[chunk, vocab]`` logits stay bounded and row-major for fast contiguous ``topk``.
    Returns CPU ``([n, k] probs, [n, k] ids)``.
    """
    t = rms_norm_columns(transport(vectors, jacobian), gamma.to(vectors.device, torch.float32), centre=centre)
    probs, ids = [], []
    for s in range(0, t.shape[1], chunk):
        logits = (t[:, s:s + chunk].T.to(unembed.dtype) @ unembed.T).float()
        top, idx = logits.topk(k, dim=1)
        probs.append((top - logits.logsumexp(1, keepdim=True)).exp().cpu())
        ids.append(idx.cpu())
    return torch.cat(probs), torch.cat(ids)


def _linear_stats(t: torch.Tensor, mat: torch.Tensor, vchunk: int = 16384, floor: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row mean and std of ``mat @ t`` (``mat`` ``[V, d]``, ``t`` ``[d, n]``) using the ``[d, d]`` centred Gram
    matrix of live (finite, non-zero) columns of ``t``, avoiding an extra ``[V, n]`` matrix product, catastrophic
    cancellation, and dead/NaN column poisoning."""
    tf = t if t.dtype == torch.float32 else t.float()
    live = torch.isfinite(tf).all(0) & (tf.norm(dim=0) > 0)
    V, d = mat.shape
    if not live.any():
        return torch.zeros(V, device=mat.device, dtype=torch.float32), torch.ones(V, device=mat.device, dtype=torch.float32)
    if not live.all():
        tf = tf[:, live]
    n = tf.shape[1]
    t_mean = tf.mean(1)
    G = torch.zeros(d, d, device=tf.device, dtype=torch.float32)
    for s in range(0, n, 16384):
        tc = tf[:, s:s + 16384] - t_mean[:, None]
        G.addmm_(tc, tc.T)
    G.div_(n)
    mean = torch.empty(V, device=mat.device, dtype=torch.float32)
    var = torch.empty(V, device=mat.device, dtype=torch.float32)
    for s in range(0, V, vchunk):
        u = mat[s:s + vchunk].float()
        mean[s:s + vchunk] = u @ t_mean
        var[s:s + vchunk] = ((u @ G) * u).sum(-1)
    return mean, var.clamp_min(floor).sqrt()


def layer_logit_stats(
    vectors: torch.Tensor,
    unembed: torch.Tensor,
    gamma: torch.Tensor,
    jacobian: torch.Tensor | None = None,
    *,
    chunk: int = 1024,
    centre: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token mean and std of the lens logit across a layer's columns, for z-scored
    (layer-contrastive) reads that remove what every neuron of the layer writes."""
    t = rms_norm_columns(transport(vectors, jacobian), gamma.to(vectors.device, torch.float32), centre=centre)
    return _linear_stats(t, unembed)


def vocab_moments(
    vectors: torch.Tensor,
    unembed: torch.Tensor,
    gamma: torch.Tensor,
    *,
    chunk: int = 2048,
    softcap: float | None = None,
    centre: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-column skew and kurtosis of ``W_U · norm(w)`` over the vocabulary (no z-stats or topk)."""
    t = rms_norm_columns(vectors.float(), gamma.to(vectors.device, torch.float32), centre=centre)
    skew, kurt = [], []
    for s in range(0, t.shape[1], chunk):
        lg = (t[:, s:s + chunk].T.to(unembed.dtype) @ unembed.T).float()
        if softcap:
            lg.div_(softcap).tanh_().mul_(softcap)
        c = lg - lg.mean(1, keepdim=True)
        c2 = c * c
        var = c2.mean(1)
        skew.append((c2 * c).mean(1) / var.pow(1.5))
        kurt.append((c2 * c2).mean(1) / (var * var))
    return torch.cat(skew).cpu(), torch.cat(kurt).cpu()


def read_z(
    vectors: torch.Tensor,
    unembed: torch.Tensor,
    gamma: torch.Tensor,
    jacobian: torch.Tensor | None,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    k: int = 8,
    centre: bool = False,
) -> torch.Tensor:
    """Top-``k`` token ids per column by lens logit z-scored against ``layer_logit_stats``."""
    t = rms_norm_columns(transport(vectors, jacobian), gamma.to(vectors.device, torch.float32), centre=centre)
    logits = (t.T.to(unembed.dtype) @ unembed.T).float()
    return ((logits - mean) / std).topk(k, dim=1).indices.cpu()


def layer_reads(
    vectors: torch.Tensor,
    unembed: torch.Tensor,
    gamma: torch.Tensor,
    jacobian: torch.Tensor | None = None,
    *,
    signs: tuple[int, ...] = (1, -1),
    k: int = 10,
    kz: int = 8,
    chunk: int = 2048,
    softcap: float | None = None,
    renorm: bool = True,
    centre: bool = False,
    moments: bool = False,
) -> dict:
    """Every column's read on each sign (pole), from row-major ``[chunk, vocab]`` unembedding blocks so
    ``topk``, ``logsumexp`` and moments reduce along the contiguous dimension.
    With ``softcap`` (Gemma), the logits are the model's: ``softcap · tanh(logits / softcap)``.
    ``renorm=False`` keeps each column's size (columns already on the final norm's scale, before its weight, and
    centred where it centres).

    Per sign ``s``: the top-``k`` probabilities and ids of ``softmax(s · logits)`` and the
    top-``kz`` ids and values by layer-contrastive z (each token's logit z-scored across the
    columns, as in ``read_z``; the ``−`` pole's z is minus the ``+`` pole's). Also each column's
    skew and kurtosis of its logits over the vocabulary, for sign ``+`` (a pole's skew is ``s``
    times it). Returns CPU tensors ``{"ids": {s: [n, k]}, "probs", "zids", "z", "skew": [n], "kurt"}``.
    """
    gamma = gamma.to(vectors.device, torch.float32)
    t = rms_norm_columns(transport(vectors, jacobian), gamma, centre=centre) if renorm else \
        transport(vectors, jacobian) * gamma[:, None]
    n = t.shape[1]
    if n == 0:
        out = {"ids": {s: torch.empty(0, k, dtype=torch.long) for s in signs},
               "probs": {s: torch.empty(0, k) for s in signs},
               "zids": {s: torch.empty(0, kz, dtype=torch.long) for s in signs},
               "z": {s: torch.empty(0, kz) for s in signs}}
        return out | ({"skew": torch.empty(0), "kurt": torch.empty(0)} if moments else {})
    if softcap is None:
        # Linear logits: exact per-token mean/std via the [d, d] centred Gram matrix of t, so each column chunk
        # runs t.T @ unembed.T only once and no whole [n, V] logits matrix is materialized.
        mean, std = _linear_stats(t, unembed)
        def block(s: int) -> torch.Tensor:
            return (t[:, s:s + chunk].T.to(unembed.dtype) @ unembed.T).float()
    else:
        # Softcap is nonlinear: fuse tanh and live-column moment accumulation into a single pass, capping the
        # whole-logits buffer to a fraction of device memory.
        from neuron_lens import device as _dev
        mem = _dev.total_memory(unembed.device)
        cap_entries = min(WHOLE, mem // 16) if mem else WHOLE
        f64 = _dev.f64_device(unembed.device)
        same_f64 = f64 == unembed.device
        mom_chunk = min(chunk, 512) if (mem is not None and mem <= 28 << 30) or not same_f64 else chunk
        live = torch.isfinite(t).all(0) & (t.norm(dim=0) > 0)
        n_live = int(live.sum())
        logits = t.T.to(unembed.dtype) @ unembed.T if unembed.shape[0] * n <= cap_entries else None
        total = torch.zeros(unembed.shape[0], device=f64, dtype=torch.float64)
        sq = torch.zeros_like(total)
        for s in range(0, n, mom_chunk):
            e = min(s + mom_chunk, n)
            lg = (logits[s:e].float() if logits is not None else (t[:, s:e].T.to(unembed.dtype) @ unembed.T).float())
            lg.div_(softcap).tanh_().mul_(softcap)
            if logits is not None and logits.dtype != torch.float32:
                logits[s:e] = lg.to(logits.dtype)
            ls = live[s:e]
            if ls.any():
                # When logits is already fp32, lg aliases logits[s:e]; do not square it in-place when ls.all().
                can_sq_inplace = (not ls.all()) or (logits is None) or (logits.dtype != torch.float32)
                lgl = lg if ls.all() else lg[ls]
                if same_f64:
                    total.add_(lgl.sum(0, dtype=torch.float64))
                    if can_sq_inplace:
                        lgl.square_()
                        sq.add_(lgl.sum(0, dtype=torch.float64))
                    else:
                        sq.add_(lgl.square().sum(0, dtype=torch.float64))
                else:
                    total.add_(lgl.sum(0).to(f64).double())
                    if can_sq_inplace:
                        lgl.square_()
                        sq.add_(lgl.sum(0).to(f64).double())
                    else:
                        sq.add_(lgl.square().sum(0).to(f64).double())
                del lgl
            del lg
        if n_live > 0:
            mean64 = total / n_live
            mean = mean64.float().to(unembed.device)
            std = (sq / n_live - mean64.pow(2)).clamp_min(1e-8).sqrt().float().to(unembed.device)
        else:
            mean = torch.zeros(unembed.shape[0], device=unembed.device)
            std = torch.ones_like(mean)

        def block(s: int) -> torch.Tensor:
            if logits is not None:
                return logits[s:s + chunk].float()
            lg = (t[:, s:s + chunk].T.to(unembed.dtype) @ unembed.T).float()
            lg.div_(softcap).tanh_().mul_(softcap)
            return lg.to(unembed.dtype).float()
    out = {"ids": {s: [] for s in signs}, "probs": {s: [] for s in signs},
           "zids": {s: [] for s in signs}, "z": {s: [] for s in signs}}
    if moments:
        out |= {"skew": [], "kurt": []}
    for s in range(0, n, chunk):
        lg = block(s)  # [chunk, V] contiguous
        z = (lg - mean).div_(std)
        for sign in signs:
            zt = z.topk(kz, dim=1, largest=(sign == 1))
            out["zids"][sign].append(zt.indices)
            out["z"][sign].append(zt.values if sign == 1 else -zt.values)
        del z
        if moments:
            c = lg - lg.mean(1, keepdim=True)
            c2 = c * c
            var = c2.mean(1)
            out["skew"].append((c2 * c).mean(1) / var.pow(1.5))
            out["kurt"].append((c2 * c2).mean(1) / (var * var))
            del c, c2
        for si, sign in enumerate(signs):
            if sign == -1:
                slg = lg.neg_() if si == len(signs) - 1 else -lg
            else:
                slg = lg
            top, idx = slg.topk(k, dim=1)
            out["probs"][sign].append((top - slg.logsumexp(1, keepdim=True)).exp())
            out["ids"][sign].append(idx)
    return {key: {s: torch.cat(v[s]).cpu() for s in signs} if isinstance(v, dict) else torch.cat(v).cpu()
            for key, v in out.items()}


def s_tops(cov: torch.Tensor, emb: torch.Tensor, signs: tuple[int, ...], k: int, chunk: int = 2048) -> dict:
    """S-lens reads of unit covector rows ``cov`` ``[n, d]`` over the kept embeddings: per sign, the
    top raw scores and the top layer-contrastive z (each token's score z-scored across the rows)."""
    n = len(cov)
    if n == 0:
        return {(kind, sign): (torch.empty(0, k, dtype=torch.long), torch.empty(0, k))
                for kind in ("raw", "z") for sign in signs}
    # Exact per-token mean/std from the [d, d] centred Gram of cov, halving the [n, V] GEMMs.
    mean, std = _linear_stats(cov.T, emb, floor=1e-12)
    out = {(kind, sign): [] for kind in ("raw", "z") for sign in signs}
    for s in range(0, n, chunk):
        sc = (cov[s:s + chunk].half() @ emb.T).float()
        for sign in signs:
            r = sc.topk(k, dim=1, largest=(sign == 1))
            out["raw", sign].append((r.indices, r.values if sign == 1 else -r.values))
        sc.sub_(mean).div_(std)
        for sign in signs:
            r = sc.topk(k, dim=1, largest=(sign == 1))
            out["z", sign].append((r.indices, r.values if sign == 1 else -r.values))
    return {key: (torch.cat([x[0] for x in v]).cpu(), torch.cat([x[1] for x in v]).cpu()) for key, v in out.items()}
