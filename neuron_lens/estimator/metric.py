"""The residual's metric: Hub/disk catalog bindings layered over ``rslens.metric``.

Pure-tensor primitives (``TINY``, ``COV_FLOOR``, ``Sums``, ``from_cov``, ``vector``, ``covector``,
``whiten_cov``, ``whiten_vec``, ``cov_norm``, ``vec_norm``, ``to_vector``, ``polar_matrix``,
``read_metric_matrix``) come directly from ``rslens.metric``; this module adds ``neuron-lens``'s
Hub/disk covariance loading (``covs``, ``scales``, ``s2``), checkpoint norm-weight lookup
(``norm_weight``), batched residual-covariance collection (``scale_doc``, ``scale_docs``), and
zero-tuning model-bound ``embed_gram`` / ``readout_gram`` / ``polar`` / ``read_metric``.
"""
import functools

import torch
from relp.adapters import final_norm
from relp.rules import is_centred
from rslens.metric import (
    COV_FLOOR,
    TINY,
    Sums,
    cov_norm,
    covector,
    from_cov,
    polar_matrix,
    read_metric_matrix,
    to_vector,
    vec_norm,
    vector,
    whiten_cov,
    whiten_vec,
)
from rslens.metric import embed_gram as _embed_gram
from rslens.metric import move_metric as to
from rslens.metric import readout_gram as _readout_gram
from rslens.metric import unpack_metric as _unpack

from neuron_lens import device as _dev
from neuron_lens.models import anatomy, geometry, projections, registry
from neuron_lens.paths import FITS

__all__ = [
    "COV_FLOOR",
    "TINY",
    "Sums",
    "_unpack",
    "clear_cache",
    "cov_layer",
    "cov_norm",
    "covector",
    "covs",
    "embed_gram",
    "fit_name",
    "from_cov",
    "norm_weight",
    "polar",
    "polar_matrix",
    "read_metric",
    "read_metric_matrix",
    "readout_gram",
    "s2",
    "scale_doc",
    "scale_docs",
    "scales",
    "to",
    "to_vector",
    "vec_norm",
    "vector",
    "whiten_cov",
    "whiten_vec",
]


def fit_name(model_id: str) -> str:
    return f"cov-{registry.stem(model_id)}-L{registry.text_config(model_id).num_hidden_layers}-{registry.lens_corpus(model_id)}"


@torch.no_grad()
def scale_doc(stack, ids: torch.Tensor, acc: Sums, half: int, first: int) -> None:
    """One text document's residual at every point into ``acc``, at positions ``[first, T − 1)``, where the
    lenses seed (``rslens.transport.SKIP_FIRST``)."""
    scale_docs(stack, [ids], [half], acc, first, batch_docs=1)


@torch.no_grad()
def scale_docs(stack, docs: list, halves: list[int], acc: Sums, first: int, batch_docs: int = 64,
               on_batch=None) -> None:
    """Batched ``scale_doc`` over ``docs`` with per-doc ``halves`` (0 or 1): registers hooks once and runs
    ``batch_docs`` documents at a time (padded to a multiple of 64 via ``corpus.batch``)."""
    from neuron_lens.data import corpus
    if not docs:
        return
    dev = stack.get_input_embeddings().weight.device
    hooks, n = [], len(stack.layers)
    cur = {}

    def at(point, layer):
        def f(module, args, kwargs=None):
            x = args[0] if args else kwargs["hidden_states"]
            centred = is_centred(module)
            xf = x.reshape(-1, x.shape[-1])
            for h_idx in cur["active"]:
                acc.add(point, layer, xf.index_select(0, cur["idx"][h_idx]), h_idx, centred)
        return f

    for layer, lay in enumerate(stack.layers):
        n1 = anatomy.module(lay, anatomy.parts(lay).n1)  # the layer's input: its input norm's, or the layer's own
        hooks.append(n1.register_forward_pre_hook(at("in", layer)) if n1 is not None else
                     lay.register_forward_pre_hook(at("in", layer), with_kwargs=True))
        hooks.append(projections.mid_point(lay).register_forward_pre_hook(at("mid", layer)))
    hooks.append(final_norm(stack).register_forward_pre_hook(at("in", n)))
    try:
        for a in range(0, len(docs), batch_docs):
            b = min(a + batch_docs, len(docs))
            sub_docs, sub_h = docs[a:b], halves[a:b]
            tens = [d if isinstance(d, torch.Tensor) else torch.tensor(d, dtype=torch.long) for d in sub_docs]
            ids, attn_mask = corpus.batch(tens)
            T = ids.shape[1]
            lens = torch.tensor([len(d) for d in tens], dtype=torch.long)
            ar = torch.arange(T)[None]
            valid = (ar >= first) & (ar < (lens - 1)[:, None])
            ht = torch.tensor(sub_h, dtype=torch.long)[:, None].expand(b - a, T)
            fv, fh = valid.reshape(-1), ht.reshape(-1)
            idx0 = (fv & (fh == 0)).nonzero(as_tuple=False).squeeze(1)
            idx1 = (fv & (fh == 1)).nonzero(as_tuple=False).squeeze(1)
            n0, n1_c = len(idx0), len(idx1)
            cur["active"] = tuple(h for h, c in ((0, n0), (1, n1_c)) if c > 0)
            cur["idx"] = (idx0.to(dev), idx1.to(dev))
            stack(input_ids=ids.to(dev), attention_mask=attn_mask.to(dev), use_cache=False)
            acc.sums["n"][0] += n0
            acc.sums["n"][1] += n1_c
            acc.n_docs[0] += sum(1 for h in sub_h if h == 0)
            acc.n_docs[1] += sum(1 for h in sub_h if h == 1)
            if on_batch is not None:
                on_batch(b, sum(len(d) for d in tens))
    finally:
        for h in hooks:
            h.remove()


@functools.lru_cache(maxsize=4)
def _cached_cov_fit(path: str, mtime_ns: int, size: int) -> dict:
    return torch.load(path, weights_only=False, map_location="cpu", mmap=True)["state"]


@functools.lru_cache(maxsize=4)
def _cached_cov_hub(model_id: str) -> dict:
    from huggingface_hub import hf_hub_download
    dl = hf_hub_download(registry.homes(model_id)[0], f"{registry.stem(model_id)}/cov.pt")
    return torch.load(dl, weights_only=True, map_location="cpu", mmap=True)


def _cov_source_key(model_id: str) -> tuple[str, str, int, int]:
    path = FITS / f"{fit_name(model_id)}.pt"
    if path.exists():
        st = path.stat()
        return ("fit", str(path), st.st_mtime_ns, st.st_size)
    return ("hub", model_id, 0, 0)


def _cov_layer_from_state(state: dict, point: str, layer: int, work: torch.device) -> torch.Tensor:
    sums = state["sums"]
    n = float(sums["n"].sum().item())
    src_m = sums[point]
    src_xx = sums[f"{point}_xx"]
    out_dt = torch.float64 if src_m.dtype == torch.float64 else torch.float32
    d = int(src_m.shape[2])
    if n <= 0.0:
        return torch.full((d, d), float("nan"), dtype=out_dt)
    m = (src_m[0, layer].to(work, dtype=torch.float64) + src_m[1, layer].to(work, dtype=torch.float64)) / n
    xx = (src_xx[0, layer].to(work, dtype=torch.float64) + src_xx[1, layer].to(work, dtype=torch.float64)) / n
    c_mat = xx - torch.outer(m, m)
    res = (0.5 * (c_mat + c_mat.T)).to(device="cpu", dtype=out_dt)
    del m, xx, c_mat
    return res


@functools.lru_cache(maxsize=16)
def _cov_layer_cached(src_key: tuple[str, str, int, int], point: str, layer: int) -> torch.Tensor:
    kind, ref, mtime_ns, size = src_key
    if kind == "fit":
        state = _cached_cov_fit(ref, mtime_ns, size)
        return _cov_layer_from_state(state, point, layer, _dev.f64_device(_dev.default()))
    return _cached_cov_hub(ref)[point][layer].float()


def cov_layer(model_id: str, point: str, layer: int) -> torch.Tensor:
    """``[d, d]`` residual covariance at ``(point, layer)`` (CPU, bounded LRU cache over mmap'd source)."""
    if point == "out":
        point, layer = "in", layer + 1
    return _cov_layer_cached(_cov_source_key(model_id), point, layer)


def covs(model_id: str) -> dict:
    """``{"in": [L + 1, d, d], "mid": [L, d, d]}`` full residual covariance (fp32, CPU) from local ``cov-*.pt`` or Hub
    ``<model>/cov.pt`` (mmap-backed; computed per-layer on the active FP64 device without pinning the full stack)."""
    kind, ref, mtime_ns, size = _cov_source_key(model_id)
    if kind == "fit":
        state = _cached_cov_fit(ref, mtime_ns, size)
        sums = state["sums"]
        work = _dev.f64_device(_dev.default())
        out: dict[str, torch.Tensor] = {}
        for p in ("in", "mid"):
            src_m = sums[p]
            L_p, d = int(src_m.shape[1]), int(src_m.shape[2])
            out_dt = torch.float64 if src_m.dtype == torch.float64 else torch.float32
            res = torch.empty(L_p, d, d, dtype=out_dt, device="cpu")
            for l in range(L_p):
                res[l] = _cov_layer_from_state(state, p, l, work)
            out[p] = res
        return out
    x = _cached_cov_hub(ref)
    return {"in": x["in"].float(), "mid": x["mid"].float()}


@functools.cache
def scales(model_id: str) -> dict:
    """``{"in": [L + 1, d], "mid": [L, d]}`` per-coordinate σ (fp32, CPU), computed from diagonals without
    materializing the full covariance stack."""
    kind, ref, mtime_ns, size = _cov_source_key(model_id)
    if kind == "fit":
        state = _cached_cov_fit(ref, mtime_ns, size)
        sums = state["sums"]
        n = float(sums["n"].sum().item())
        work = _dev.f64_device(_dev.default())
        out: dict[str, torch.Tensor] = {}
        for p in ("in", "mid"):
            src_m = sums[p]
            src_xx = sums[f"{p}_xx"]
            L_p, d = int(src_m.shape[1]), int(src_m.shape[2])
            out_dt = torch.float64 if src_m.dtype == torch.float64 else torch.float32
            if n <= 0.0:
                out[p] = torch.full((L_p, d), float("nan"), dtype=out_dt)
                continue
            res = torch.empty(L_p, d, dtype=out_dt, device="cpu")
            for l in range(L_p):
                m = (src_m[0, l].to(work, dtype=torch.float64) + src_m[1, l].to(work, dtype=torch.float64)) / n
                diag_xx = (
                    src_xx[0, l].diagonal().to(work, dtype=torch.float64)
                    + src_xx[1, l].diagonal().to(work, dtype=torch.float64)
                ) / n
                diag_c = (diag_xx - m.pow(2)).to(device="cpu", dtype=out_dt)
                res[l] = diag_c.clamp_min(0).sqrt()
                del m, diag_xx, diag_c
            out[p] = res
        return out
    x = _cached_cov_hub(ref)
    return {p: x[p].diagonal(dim1=-2, dim2=-1).float().clamp_min(0).sqrt() for p in ("in", "mid")}


def norm_weight(model_id: str, point: str, layer: int) -> torch.Tensor:
    """The scale of the norm that reads ``point`` at ``layer`` (``in``: the layer's input norm, or the final norm
    past the last layer; ``mid``: the norm that feeds the MLP), as it multiplies (``projections.norm_scale``), or ones
    where the sublayer reads the residual itself (OLMo 2 and 3)."""
    n = registry.text_config(model_id).num_hidden_layers
    if point == "in" and layer == n:
        return projections.final_scale(model_id)
    p = anatomy.layer_parts(model_id, layer)
    g = projections.norm_scale(model_id, geometry.layout(model_id)[layer], p.n1 if point == "in" else p.n2)
    return torch.ones(registry.text_config(model_id).hidden_size) if g is None else g


@functools.lru_cache(maxsize=16)
def _build_factors(model_id: str, point: str, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return from_cov(cov_layer(model_id, point, layer), norm_weight(model_id, point, layer), device=_dev.default())


def s2(model_id: str, point: str, layer: int, dev="cpu") -> torch.Tensor:
    """``[d, d]`` SPD residual metric ``S = D_|γ|⁻¹ (D_|γ| Σ D_|γ|)^½ D_|γ|⁻¹`` at ``point`` (``in``, ``mid``, or
    ``out``, layer ``layer``'s output, ``in[layer + 1]``)."""
    if point == "out":
        point, layer = "in", layer + 1
    S, L, L_inv = _build_factors(model_id, point, layer)
    out = S.to(dev)
    if out is not S:
        out._metric_pack = (L.to(dev), L_inv.to(dev))
    return out


@functools.cache
def embed_gram(model_id: str) -> torch.Tensor:
    """``[d, d]`` (fp64, CPU): ``Ēᵀ Ē``, the kept tokens' input embedding rows as they enter the residual, centred
    over the kept tokens: the Gram of the S-lens's input space."""
    from neuron_lens.data.catalog import kept
    from neuron_lens.models.weights import tensors
    name = projections.names(model_id)["embed"]
    E = projections.embed_rows(model_id, tensors(model_id, [name])[name][kept(model_id)])
    return _embed_gram(E, device=_dev.default()).cpu()


@functools.cache
def readout_gram(model_id: str) -> torch.Tensor:
    """``[d, d]`` (fp64, CPU): ``W̄ᵀ W̄``, the kept tokens' unembedding rows times the final norm's scale, centred over the
    kept tokens (and over coordinates, where that norm is a LayerNorm): the Gram of the R-lens's readout."""
    from neuron_lens.data.catalog import kept
    from neuron_lens.models.weights import tensors
    name = projections.names(model_id)["unembed"]
    U = tensors(model_id, [name])[name]
    dev = _dev.default()
    g = projections.final_scale(model_id)
    return _readout_gram(U, kept=kept(model_id), final_norm_weight=g, centred=geometry.centred(model_id),
                         device=dev).cpu()


_GRAM_DEV_CACHE: dict[str, tuple[str, str, torch.Tensor]] = {}


def _gram_on_device(kind: str, model_id: str, dev: torch.device | str) -> torch.Tensor:
    work = _dev.f64_device(dev)
    base = embed_gram(model_id) if kind == "embed" else readout_gram(model_id)
    if work.type == "cpu":
        return base
    dev_key = str(work)
    cached = _GRAM_DEV_CACHE.get(kind)
    if cached is not None and cached[0] == model_id and cached[1] == dev_key:
        return cached[2]
    g = base.to(device=work, dtype=torch.float64)
    _GRAM_DEV_CACHE[kind] = (model_id, dev_key, g)
    return g


def clear_cache() -> None:
    """Release cached residual factors, covariances, and CPU/device Gram matrices."""
    _build_factors.cache_clear()
    _cov_layer_cached.cache_clear()
    _cached_cov_fit.cache_clear()
    _cached_cov_hub.cache_clear()
    scales.cache_clear()
    embed_gram.cache_clear()
    readout_gram.cache_clear()
    _GRAM_DEV_CACHE.clear()


def polar(model_id: str, K: torch.Tensor, sigma_out: torch.Tensor) -> torch.Tensor:
    """``[d, d]`` (fp32, on ``K``'s device): zero-tuning embedding-Gram polar whitener
    ``(K Γ_E Kᵀ + ν̄_S I)^{-1/2}`` for vectors read through the raw S-lens ``K`` with Hessian ``sigma_out``."""
    return polar_matrix(K, _gram_on_device("embed", model_id, K.device), sigma_out)


def read_metric(model_id: str, J: torch.Tensor, s2: torch.Tensor, sigma_in: torch.Tensor) -> torch.Tensor:
    """``[d, d]`` (fp32, on ``J``'s device): zero-tuning ``G = L (Lᵀ Q L + ν̄_R I)^{-1/2} Lᵀ`` for covectors read
    through the raw R-lens ``J`` at a point whose metric is ``s2``, floored by Hessian ``sigma_in``."""
    return read_metric_matrix(J, s2, _gram_on_device("readout", model_id, J.device), sigma_in)
