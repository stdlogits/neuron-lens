"""The residual's metric: Hub/disk catalog bindings layered over ``rslens.metric``.

Pure-tensor primitives (``TINY``, ``COV_FLOOR``, ``FLOOR``, ``Sums``, ``from_cov``, ``vector``, ``covector``,
``whiten_cov``, ``whiten_vec``, ``cov_norm``, ``vec_norm``, ``to_vector``, ``polar``) come directly from
``rslens.metric``; this module adds ``neuron-lens``'s Hub/disk covariance loading (``covs``, ``scales``, ``s2``),
checkpoint norm-weight lookup (``norm_weight``), batched residual-covariance collection (``scale_doc``,
``scale_docs``), and model-bound ``readout_gram(model_id)`` / ``read_metric(model_id, J, s2)``.
"""
import functools

import torch
from relp.adapters import final_norm
from relp.rules import is_centred
from rslens.metric import (
    COV_FLOOR,
    FLOOR,
    TINY,
    Sums,
    cov_norm,
    covector,
    from_cov,
    to_vector,
    vec_norm,
    vector,
    whiten_cov,
    whiten_vec,
)
from rslens.metric import move_metric as to
from rslens.metric import polar_matrix as polar
from rslens.metric import read_metric_matrix as _read_metric_matrix
from rslens.metric import readout_gram as _readout_gram
from rslens.metric import unpack_metric as _unpack

from neuron_lens import device as _dev
from neuron_lens.models import anatomy, arch
from neuron_lens.paths import FITS

__all__ = [
    "COV_FLOOR",
    "FLOOR",
    "TINY",
    "Sums",
    "_unpack",
    "cov_norm",
    "covector",
    "covs",
    "fit_name",
    "from_cov",
    "norm_weight",
    "polar",
    "read_metric",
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
    return f"cov-{arch.stem(model_id)}-L{arch.text_config(model_id).num_hidden_layers}-{arch.lens_corpus(model_id)}"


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
        hooks.append(arch.mid_point(lay).register_forward_pre_hook(at("mid", layer)))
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


@functools.cache
def covs(model_id: str) -> dict:
    """``{"in": [L + 1, d, d], "mid": [L, d, d]}`` full residual covariance (fp32, CPU) from local ``cov-*.pt`` or Hub
    ``<model>/cov.pt``."""
    path = FITS / f"{fit_name(model_id)}.pt"
    if path.exists():
        return Sums.from_state(torch.load(path, weights_only=False, map_location="cpu")["state"]).cov()
    from huggingface_hub import hf_hub_download
    x = torch.load(hf_hub_download(arch.homes(model_id)[0], f"{arch.stem(model_id)}/cov.pt"), weights_only=True,
                   map_location="cpu")
    return {"in": x["in"].float(), "mid": x["mid"].float()}


@functools.cache
def scales(model_id: str) -> dict:
    """``{"in": [L + 1, d], "mid": [L, d]}`` per-coordinate σ (fp32, CPU), extracted from ``covs``."""
    c = covs(model_id)
    return {p: c[p].diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt() for p in ("in", "mid")}


def norm_weight(model_id: str, point: str, layer: int) -> torch.Tensor:
    """The scale of the norm that reads ``point`` at ``layer`` (``in``: the layer's input norm, or the final norm
    past the last layer; ``mid``: the norm that feeds the MLP), as it multiplies (``arch.norm_scale``), or ones where
    the sublayer reads the residual itself (OLMo 2 and 3)."""
    n = arch.text_config(model_id).num_hidden_layers
    if point == "in" and layer == n:
        return arch.final_scale(model_id)
    p = anatomy.layer_parts(model_id, layer)
    g = arch.norm_scale(model_id, arch.layout(model_id)[layer], p.n1 if point == "in" else p.n2)
    return torch.ones(arch.text_config(model_id).hidden_size) if g is None else g


@functools.lru_cache(maxsize=128)
def _build_factors(model_id: str, point: str, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return from_cov(covs(model_id)[point][layer], norm_weight(model_id, point, layer), device=_dev.default())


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
def readout_gram(model_id: str) -> torch.Tensor:
    """``[d, d]`` (fp64, CPU): ``W̄ᵀ W̄``, the kept tokens' unembedding rows times the final norm's scale, centred over the
    kept tokens (and over coordinates, where that norm is a LayerNorm): the Gram of the R-lens's readout."""
    from neuron_lens.data.catalog import kept
    from neuron_lens.models.weights import tensors
    name = arch.names(model_id)["unembed"]
    U = tensors(model_id, [name])[name]
    dev = _dev.default()
    g = arch.final_scale(model_id)
    return _readout_gram(U, kept=kept(model_id), final_norm_weight=g, centred=arch.centred(model_id),
                         device=dev).cpu()


def read_metric(model_id: str, J: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """``[d, d]`` (fp32, on ``J``'s device): ``G = S # Q⁻¹`` for covectors read through the R-lens ``J`` ``[d_target, d]``
    at a point whose metric is ``s2`` ``[d, d]``, ``v = c @ G``."""
    return _read_metric_matrix(J, s2, readout_gram(model_id))
