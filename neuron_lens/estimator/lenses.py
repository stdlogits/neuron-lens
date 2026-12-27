"""Canonical lens loading, conditioning, and export.

Implements the single zero-tuning canonical readout law backed by ``rslens.hessian``:
- **Store raw:** local fits (``data/fits/{r,s}-*.pt`` + sibling ``hess-{r,s}-*.pt``) and Hub repos
  (``r-lens/{lens,mid,hess}.pt``, ``s-lens/{mid,out,hess}.pt``) store raw Jacobians and raw streaming
  U-statistic Hessians.
- **Natural-handed reads** (``R-out``, ``R-residual``, ``S-in``): use ``conditioned_lens`` (two-sided
  ``trace_floor`` conditioning, ``sides="both"``, ``power=0.5``).
- **Cross-handed reads** (``R-in``, ``S-out``, ``S-residual``): use ``raw_lens`` paired with ``hess_pair``
  passed into ``metric.read_metric`` (using ``sigma_in``) or ``metric.polar`` (using ``sigma_out``).
"""
import contextlib
import functools
import hashlib
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import torch
from huggingface_hub import hf_hub_download
from rslens.hessian import ConditionSides, HessianAccumulator, condition_trace_floor
from rslens.transport import SKIP_FIRST, Accumulator

from neuron_lens import device as _dev
from neuron_lens.models import geometry, registry
from neuron_lens.paths import FITS, LENS_HOMES

NEURONPEDIA_REPO = "neuronpedia/jacobian-lens"
NEURONPEDIA_FILES = {
    "Qwen/Qwen3-8B": "qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt",
}

HALVES = {"": None, "even": 0, "odd": 1}


@contextlib.contextmanager
def drowse_home(path: Path | None):
    """Point Drowse at ``path`` for the duration; ``None`` keeps the user's default home."""
    old = os.environ.get("DROWSE_HOME")
    if path is not None:
        os.environ["DROWSE_HOME"] = str(path)
    try:
        yield
    finally:
        if path is not None:
            if old is None:
                os.environ.pop("DROWSE_HOME", None)
            else:
                os.environ["DROWSE_HOME"] = old


def load_r_lens(model_id: str, fit: str | None):
    """The R-lens of ``data/lenses/<fit>/`` (``None``: the default Drowse home's)."""
    from drowse.lens.store import load_local_lens

    with drowse_home(None if fit is None else LENS_HOMES / fit):
        loaded = load_local_lens(model_id, "r")
    if loaded is None:
        raise FileNotFoundError(f"no R-lens for {model_id} in fit {fit!r}")
    return loaded


def merge(lenses: list):
    """Prompt-weighted mean of Drowse lenses over the same sites and layers."""
    from drowse.lens.jlens import JacobianLens

    key = lenses[0].key
    if any(lens.key != key for lens in lenses):
        raise ValueError("lenses are of different kinds: " + ", ".join(sorted({lens.key.label for lens in lenses})))
    layers = {site: lenses[0].layers(site) for site in lenses[0].sites}
    if any({site: lens.layers(site) for site in lens.sites} != layers for lens in lenses):
        raise ValueError("lenses cover different sites or layers")
    total = sum(lens.n_prompts for lens in lenses)
    jac = {site: {l: sum(lens.matrix(l, site) * (lens.n_prompts / total) for lens in lenses) for l in ls}
           for site, ls in layers.items()}
    return JacobianLens(jac.get("out"), mid=jac.get("mid"), n_prompts=total, d_model=lenses[0].d_model, key=key)


def fits(model_id: str) -> tuple[str, str]:
    """``(R fit, S fit)`` of record: local DCLM fit stems in ``data/fits/``, else ``"home"`` (Hub).
    ``NEURON_LENS_FITS`` (``<R fit>,<S fit>``) overrides both."""
    if os.environ.get("NEURON_LENS_FITS"):
        return tuple(os.environ["NEURON_LENS_FITS"].split(","))
    n = registry.text_config(model_id).num_hidden_layers
    corp = registry.lens_corpus(model_id)
    s = registry.stem(model_id)
    r_layers = n if (registry.is_bar(model_id) or (registry.is_daughter(model_id) and (FITS / f"r-{s}-L{n}-{corp}.pt").exists())) else n - 1
    names = (f"r-{s}-L{r_layers}-{corp}", f"s-{s}-L{n}-{corp}")
    return tuple(x if (FITS / f"{x}.pt").exists() else "home" for x in names)


def hess_fit_stem(lens_stem: str) -> str:
    """Sibling Hessian fit stem for a local lens fit stem: ``r-... -> hess-r-...``, ``s-... -> hess-s-...``."""
    if lens_stem.startswith(("hess-r-", "hess-s-")):
        return lens_stem
    if lens_stem.startswith("r-"):
        return f"hess-r-{lens_stem[2:]}"
    if lens_stem.startswith("s-"):
        return f"hess-s-{lens_stem[2:]}"
    raise ValueError(f"cannot infer sibling Hessian stem from {lens_stem!r} (expected 'r-...' or 's-...')")


def load_fits(paths: list[Path], lens_side: str, model_id: str | None = None) -> tuple[list[dict], Accumulator]:
    """Load and merge sibling lens fit files (``data/fits/{r,s}-*.pt``)."""
    metas, acc = [], None
    for path in paths:
        saved = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
        meta = saved["meta"]
        if meta["lens"] != lens_side or (lens_side == "S" and meta["layers"] != meta["model_layers"]) \
                or model_id not in (None, meta["model"]):
            raise ValueError(f"{path} is a {meta['lens']} fit of {meta['layers']}/{meta['model_layers']} layers of "
                             f"{meta['model']}, not a {lens_side} fit of {model_id or 'its model'}")
        metas.append(meta)
        part = Accumulator.from_state(saved["state"], clone=(len(paths) > 1 and acc is None))
        if acc is None:
            acc = part
        else:
            acc.merge(part)
    skip = {"corpus", "corpus_spec", "rows_sha256", "docs", "shard", "dim_batch"}
    if len({repr({k: m[k] for k in sorted(set(m) - skip)}) for m in metas}) > 1:
        raise ValueError("fits disagree on more than corpus and shard")
    assert acc is not None
    return metas, acc


def load_hess_fits(
    paths: list[Path],
    side: Literal["R", "S"] | None = None,
    model_id: str | None = None,
) -> tuple[list[dict], HessianAccumulator]:
    """Load and merge sibling canonical streaming Hessian fit files (``data/fits/hess-{r,s}-*.pt``)."""
    want_lens = {f"hess_{side.lower()}"} if side is not None else {"hess_r", "hess_s"}
    metas, acc = [], None
    for path in paths:
        saved = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
        meta = saved["meta"]
        if meta["lens"] not in want_lens or model_id not in (None, meta["model"]):
            raise ValueError(
                f"{path} is a {meta['lens']} fit of {meta['model']}, expected {sorted(want_lens)} of {model_id or 'its model'}"
            )
        metas.append(meta)
        part = HessianAccumulator.from_state(saved["state"], clone=(len(paths) > 1 and acc is None))
        if acc is None:
            acc = part
        else:
            acc.merge(part)
    skip = {"corpus", "corpus_spec", "rows_sha256", "docs", "shard", "dim_batch"}
    if len({repr({k: m[k] for k in sorted(set(m) - skip)}) for m in metas}) > 1:
        raise ValueError("hess fits disagree on more than corpus and shard")
    assert acc is not None
    return metas, acc


def _full_r_out(model_id: str | None = None, meta: dict | None = None) -> bool:
    """Whether ``R_out`` / ``HR_out`` span all ``n`` layers (BAR and Daughter) rather than ``n - 1``."""
    if meta is not None and meta.get("bar", False):
        return True
    mid = model_id if model_id is not None else (meta.get("model") if meta is not None else None)
    if not mid:
        return False
    return registry.is_bar(mid) or registry.is_daughter(mid)


def _check_hess_side(hess_side: str) -> None:
    if hess_side not in ("out", "in", "both"):
        raise ValueError(f"Unknown hess_side={hess_side!r}; expected 'out', 'in', or 'both'")


def _normalize_layers(layers: Sequence[int] | int | None, total: int) -> tuple[list[int], bool]:
    """Return ``(indices, squeeze)`` for ``layers`` against ``total`` available layers."""
    if layers is None:
        return list(range(total)), False
    if isinstance(layers, int) and not isinstance(layers, bool):
        idx = layers + total if layers < 0 else layers
        if not (0 <= idx < total):
            raise IndexError(f"layer index {layers} out of range for {total} layers")
        return [idx], True
    idxs: list[int] = []
    for l in layers:
        idx = int(l)
        if idx < 0:
            idx += total
        if not (0 <= idx < total):
            raise IndexError(f"layer index {l} out of range for {total} layers")
        idxs.append(idx)
    return idxs, False


def means(
    acc: Accumulator,
    meta: dict,
    target: str,
    half: int | None = None,
    *,
    layers: Sequence[int] | int | None = None,
) -> torch.Tensor:
    """A fit's mean at ``target`` by layer, padded with ``I`` outside the lens's span."""
    s0 = acc.sums[(target, 0)]
    n_fit, d_out, d_in = int(s0.shape[0]), int(s0.shape[1]), int(s0.shape[2])
    want = meta["model_layers"] - (target == "out" and not _full_r_out(meta=meta)) if meta["lens"] == "R" else n_fit
    src = int(meta.get("source", 0))
    if layers is None:
        J = acc.mean(target, half)
        eye = torch.eye(d_out, d_in, dtype=J.dtype)
        if len(J) < want:
            J = torch.cat([J, eye.expand(want - len(J), -1, -1)])
        if src > 0:
            J[:src] = eye
        return J
    total = max(n_fit, want)
    idxs, squeeze = _normalize_layers(layers, total)
    halves = (0, 1) if half is None else (half,)
    w = sum(acc.weights[h] for h in halves)
    eye = torch.eye(d_out, d_in, dtype=s0.dtype)
    rows: list[torch.Tensor] = []
    for l in idxs:
        if l < src or l >= n_fit:
            rows.append(eye.clone())
        elif w <= 0.0:
            rows.append(torch.full((d_out, d_in), float("nan"), dtype=s0.dtype))
        else:
            row = acc.sums[(target, halves[0])][l].clone()
            for h in halves[1:]:
                row.add_(acc.sums[(target, h)][l])
            row.div_(w)
            rows.append(row)
    if squeeze:
        return rows[0]
    return torch.stack(rows) if rows else torch.empty((0, d_out, d_in), dtype=s0.dtype)


def hess_means_from_acc(
    acc: HessianAccumulator,
    meta: dict,
    target: str,
    half: int | None = None,
    *,
    layers: Sequence[int] | int | None = None,
    hess_side: Literal["out", "in", "both"] = "both",
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """``(Sigma_out, Sigma_in)`` from a Hessian fit, zero-padded outside the lens's span."""
    _check_hess_side(hess_side)
    is_r = meta["lens"] == "hess_r"
    ref_sd = "in" if hess_side == "in" else "out"
    s_ref = acc.sums[(target, ref_sd, 0)]
    n_fit = int(s_ref.shape[0])
    want = meta["model_layers"] - (target == "out" and not _full_r_out(meta=meta)) if is_r else n_fit
    total = max(n_fit, want)
    src = int(meta.get("source", 0))

    def _load_side(sd: Literal["out", "in"]) -> torch.Tensor:
        if layers is None:
            mat = acc.mean(target, sd, half)
            if len(mat) < want:
                pad = torch.zeros(want - len(mat), mat.shape[1], mat.shape[2], dtype=mat.dtype)
                mat = torch.cat([mat, pad])
            if src > 0:
                mat[:src] = 0
            return mat
        idxs, squeeze = _normalize_layers(layers, total)
        halves = (0, 1) if half is None else (half,)
        w = sum(acc.weights[h] for h in halves)
        base = acc.sums[(target, sd, 0)]
        d0, d1, dt = int(base.shape[1]), int(base.shape[2]), base.dtype
        rows: list[torch.Tensor] = []
        for l in idxs:
            if l < src or l >= n_fit:
                rows.append(torch.zeros((d0, d1), dtype=dt))
            elif w <= 0.0:
                rows.append(torch.full((d0, d1), float("nan"), dtype=dt))
            else:
                row = acc.sums[(target, sd, halves[0])][l].clone()
                for h in halves[1:]:
                    row.add_(acc.sums[(target, sd, h)][l])
                row.div_(w)
                row = (row + row.T).mul_(0.5)
                rows.append(row)
        if squeeze:
            return rows[0]
        return torch.stack(rows) if rows else torch.empty((0, d0, d1), dtype=dt)

    so = _load_side("out") if hess_side in ("out", "both") else None
    si = _load_side("in") if hess_side in ("in", "both") else None
    return so, si


@functools.lru_cache(maxsize=4)
def _cached_fit(lens_type: str, path: str, model_id: str, mtime_ns: int, size: int):
    return load_fits([Path(path)], lens_type, model_id)


def _load_cached_fit(lens_type: str, fit: str, model_id: str):
    path = FITS / f"{fit}.pt"
    st = path.stat()
    return _cached_fit(lens_type, str(path), model_id, st.st_mtime_ns, st.st_size)


@functools.lru_cache(maxsize=4)
def _cached_hess_fit(side: Literal["R", "S"], path: str, model_id: str, mtime_ns: int, size: int):
    return load_hess_fits([Path(path)], side, model_id)


def _load_cached_hess_fit(side: Literal["R", "S"], fit: str, model_id: str):
    path = FITS / f"{hess_fit_stem(fit)}.pt"
    if not path.exists():
        raise FileNotFoundError(f"missing canonical Hessian fit {path} for {fit!r} ({model_id})")
    st = path.stat()
    return _cached_hess_fit(side, str(path), model_id, st.st_mtime_ns, st.st_size)


@functools.lru_cache(maxsize=8)
def _cached_hub_pt(repo_id: str, filename: str) -> dict:
    dl = hf_hub_download(repo_id, filename)
    return torch.load(dl, weights_only=True, map_location="cpu", mmap=True)


def _lens_layer_count(model_id: str, kind: str, fit: str | None = None) -> int:
    if fit and fit != "home":
        metas, acc = _load_cached_fit(kind[0], fit, model_id)
        meta = metas[0]
        target = kind[2:]
        n_fit = int(acc.sums[(target, 0)].shape[0])
        want = meta["model_layers"] - (target == "out" and not _full_r_out(meta=meta)) if meta["lens"] == "R" else n_fit
        return max(n_fit, want)
    n = registry.text_config(model_id).num_hidden_layers
    return n if (kind != "R_out" or _full_r_out(model_id)) else n - 1


def lens_means(
    model_id: str,
    r_fit: str | None = None,
    s_fit: str | None = None,
    sub: str = "",
    parts=("K_out", "K_mid", "J_out", "J_mid"),
    *,
    layers: Sequence[int] | int | None = None,
) -> dict:
    """Raw lens means ``K_out``, ``K_mid``, ``J_out``, ``J_mid`` (plus BAR ``J_in``, ``J_attn``) from local fits
    when given and present, else from the model's Hub home."""
    fit = {"K": s_fit, "J": r_fit}
    out = {}
    for lens_ch in ("K", "J"):
        want = [k for k in parts if k[0] == lens_ch]
        if want and fit[lens_ch] and fit[lens_ch] != "home" and (FITS / f"{fit[lens_ch]}.pt").exists():
            metas, acc = _load_cached_fit("S" if lens_ch == "K" else "R", fit[lens_ch], model_id)
            out |= {k: means(acc, metas[0], k[2:], layers=layers) for k in want}
    files = {"K_out": "s-lens/out.pt", "K_mid": "s-lens/mid.pt", "J_out": "r-lens/lens.pt", "J_mid": "r-lens/mid.pt",
             "J_in": "r-lens/in.pt", "J_attn": "r-lens/attn.pt"}
    n = registry.text_config(model_id).num_hidden_layers
    for k in (k for k in parts if k not in out):
        x = _cached_hub_pt(registry.homes(model_id)[0], f"{registry.stem(model_id)}/{sub}{files[k]}")
        m = x["K" if k.startswith("K") else "J"]
        cnt = n if (k != "J_out" or _full_r_out(model_id)) else n - 1
        idxs, squeeze = _normalize_layers(layers, cnt)
        ref = next(iter(m.values()))
        d0, d1 = int(ref.shape[0]), int(ref.shape[1])
        rows = [m[l].float() if l in m else torch.eye(d0, d1, dtype=torch.float32) for l in idxs]
        out[k] = rows[0] if squeeze else (torch.stack(rows) if rows else torch.empty((0, d0, d1), dtype=torch.float32))
        if "basis" in x:
            out["basis"] = x["basis"].float()
    return out


def raw_lens(
    model_id: str,
    kind: str,
    fit: str | None = None,
    *,
    layers: Sequence[int] | int | None = None,
) -> torch.Tensor:
    """Raw lens mean ``[layers, d, d]`` (or ``[d, d]`` when ``layers`` is an int) for ``kind`` in
    ``R_out, R_mid, R_in, R_attn, S_out, S_mid``."""
    lens_kind = {"R_out": "J_out", "R_mid": "J_mid", "R_in": "J_in", "R_attn": "J_attn",
                 "S_out": "K_out", "S_mid": "K_mid"}[kind]
    if fit and fit != "home":
        metas, acc = _load_cached_fit(kind[0], fit, model_id)
        return means(acc, metas[0], kind[2:], layers=layers)
    return lens_means(
        model_id, *((fit, None) if kind[0] == "R" else (None, fit)), parts=(lens_kind,), layers=layers
    )[lens_kind]


def hess_pair(
    model_id: str,
    kind: str,
    fit: str | None = None,
    *,
    layers: Sequence[int] | int | None = None,
    hess_side: Literal["out", "in", "both"] = "both",
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Canonical ``(Sigma_out, Sigma_in)`` paired with ``kind`` (``R_*`` or ``S_*``)."""
    _check_hess_side(hess_side)
    side: Literal["R", "S"] = "R" if kind.startswith("R_") else "S"
    target = kind[2:]
    if fit and fit != "home":
        metas, h_acc = _load_cached_hess_fit(side, fit, model_id)
        return hess_means_from_acc(h_acc, metas[0], target, layers=layers, hess_side=hess_side)
    subdir = "r-lens" if side == "R" else "s-lens"
    payload = _cached_hub_pt(registry.homes(model_id)[0], f"{registry.stem(model_id)}/{subdir}/hess.pt")
    if target not in payload:
        raise KeyError(f"{subdir}/hess.pt for {model_id} missing target {target!r}")
    entry = payload[target]
    n = registry.text_config(model_id).num_hidden_layers
    want = n if (kind != "R_out" or _full_r_out(model_id)) else n - 1
    idxs, squeeze = _normalize_layers(layers, want)

    def _load_dict(sd_map: dict[int, torch.Tensor]) -> torch.Tensor:
        d = int(next(iter(sd_map.values())).shape[0])
        rows = [sd_map[l].float() if l in sd_map else torch.zeros(d, d) for l in idxs]
        return rows[0] if squeeze else (torch.stack(rows) if rows else torch.empty((0, d, d), dtype=torch.float32))

    so = _load_dict(entry["out"]) if hess_side in ("out", "both") else None
    si = _load_dict(entry["in"]) if hess_side in ("in", "both") else None
    return so, si


def conditioned_lens(
    model_id: str,
    kind: str,
    fit: str | None = None,
    *,
    device: torch.device | str | None = None,
    layers: Sequence[int] | int | None = None,
) -> torch.Tensor:
    """Canonical two-sided ``trace_floor`` conditioned lens for natural-handed reads.

    Chunks multi-layer loads on large hidden sizes so raw lens + ``(Sigma_out, Sigma_in)`` + output stacks are
    never all materialized in RAM simultaneously.
    """
    dev = _dev.default() if device is None else device
    total = _lens_layer_count(model_id, kind, fit)
    idxs, squeeze = _normalize_layers(layers, total)
    if squeeze or len(idxs) <= 1:
        raw = raw_lens(model_id, kind, fit, layers=layers)
        so, si = hess_pair(model_id, kind, fit, layers=layers)
        return condition_trace_floor(raw, so, si, sides="both", power=0.5, device=dev)
    d = registry.text_config(model_id).hidden_size
    chunk_size = 8
    if len(idxs) <= chunk_size or (d < 4096 and len(idxs) * d * d * 4 <= (1 << 30)):
        raw = raw_lens(model_id, kind, fit, layers=idxs)
        so, si = hess_pair(model_id, kind, fit, layers=idxs)
        return condition_trace_floor(raw, so, si, sides="both", power=0.5, device=dev)
    out: torch.Tensor | None = None
    for start in range(0, len(idxs), chunk_size):
        chunk = idxs[start : start + chunk_size]
        raw_c = raw_lens(model_id, kind, fit, layers=chunk)
        so_c, si_c = hess_pair(model_id, kind, fit, layers=chunk)
        cond_c = condition_trace_floor(raw_c, so_c, si_c, sides="both", power=0.5, device=dev)
        del raw_c, so_c, si_c
        if out is None:
            out = torch.empty((len(idxs), *cond_c.shape[1:]), dtype=cond_c.dtype, device=cond_c.device)
        out[start : start + len(chunk)] = cond_c
        del cond_c
    assert out is not None
    return out


def lens(
    model_id: str,
    kind: str,
    fit: str | None = None,
    *,
    conditioned: bool = False,
    device: torch.device | str | None = None,
    layers: Sequence[int] | int | None = None,
) -> torch.Tensor:
    """Lens mean by layer (raw by default; set ``conditioned=True`` for two-sided ``trace_floor``)."""
    if conditioned:
        return conditioned_lens(model_id, kind, fit, device=device, layers=layers)
    return raw_lens(model_id, kind, fit, layers=layers)


def clear_cache() -> None:
    _cached_fit.cache_clear()
    _cached_hess_fit.cache_clear()
    _cached_hub_pt.cache_clear()


lens.cache_clear = clear_cache


def head_write_lens(
    model_id: str,
    side: Literal["R", "S"],
    fit: str | None = None,
    *,
    conditioned: bool = False,
    device: torch.device | str | None = None,
    layers: Sequence[int] | int | None = None,
) -> torch.Tensor:
    """Per-layer lens at the point a layer's heads write (``R_attn`` on BAR, ``out`` on parallel, else ``mid``)."""
    if registry.is_bar(model_id) and side == "R":
        return lens(model_id, "R_attn", fit, conditioned=conditioned, device=device, layers=layers)
    if not geometry.parallel(model_id):
        return lens(model_id, f"{side}_mid", fit, conditioned=conditioned, device=device, layers=layers)
    if side == "S":
        return lens(model_id, "S_out", fit, conditioned=conditioned, device=device, layers=layers)
    n = registry.text_config(model_id).num_hidden_layers
    d = registry.text_config(model_id).hidden_size
    idxs, squeeze = _normalize_layers(layers, n)
    need = [l for l in idxs if l < n - 1]
    if not need:
        if squeeze:
            return torch.eye(d, dtype=torch.float32)
        return torch.stack([torch.eye(d, dtype=torch.float32) for _ in idxs]) if idxs else torch.empty((0, d, d), dtype=torch.float32)
    fetched = lens(model_id, "R_out", fit, conditioned=conditioned, device=device, layers=need)
    eye = torch.eye(fetched.shape[-1], dtype=fetched.dtype)
    it = iter(fetched)
    rows = [eye if l == n - 1 else next(it) for l in idxs]
    return rows[0] if squeeze else torch.stack(rows)


def head_write_hess(
    model_id: str,
    side: Literal["R", "S"],
    fit: str | None = None,
    *,
    layers: Sequence[int] | int | None = None,
    hess_side: Literal["out", "in", "both"] = "both",
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Per-layer ``(Sigma_out, Sigma_in)`` paired with :func:`head_write_lens`."""
    _check_hess_side(hess_side)
    if registry.is_bar(model_id) and side == "R":
        return hess_pair(model_id, "R_attn", fit, layers=layers, hess_side=hess_side)
    if not geometry.parallel(model_id):
        return hess_pair(model_id, f"{side}_mid", fit, layers=layers, hess_side=hess_side)
    if side == "S":
        return hess_pair(model_id, "S_out", fit, layers=layers, hess_side=hess_side)
    n = registry.text_config(model_id).num_hidden_layers
    d = registry.text_config(model_id).hidden_size
    idxs, squeeze = _normalize_layers(layers, n)
    need = [l for l in idxs if l < n - 1]
    if not need:
        def _empty_z() -> torch.Tensor:
            return torch.zeros(d, d, dtype=torch.float32) if squeeze else torch.zeros(len(idxs), d, d, dtype=torch.float32)
        return (
            _empty_z() if hess_side in ("out", "both") else None,
            _empty_z() if hess_side in ("in", "both") else None,
        )
    so_f, si_f = hess_pair(model_id, "R_out", fit, layers=need, hess_side=hess_side)

    def _assemble(mat: torch.Tensor | None) -> torch.Tensor | None:
        if mat is None:
            return None
        z = torch.zeros(mat.shape[-1], mat.shape[-1], dtype=mat.dtype)
        it = iter(mat)
        rows = [z if l == n - 1 else next(it) for l in idxs]
        return rows[0] if squeeze else torch.stack(rows)

    return _assemble(so_f), _assemble(si_f)


def attn_in_lens(
    model_id: str,
    side: Literal["R", "S"],
    fit: str | None = None,
    *,
    conditioned: bool = False,
    device: torch.device | str | None = None,
    layers: Sequence[int] | int | None = None,
) -> torch.Tensor:
    """Per-layer lens at the mixer's input (BAR R: ``R_in``; else ``I`` at L0 and ``{side}_out[l-1]`` for ``l >= 1``)."""
    if registry.is_bar(model_id) and side == "R":
        return lens(model_id, "R_in", fit, conditioned=conditioned, device=device, layers=layers)
    n = registry.text_config(model_id).num_hidden_layers
    d = registry.text_config(model_id).hidden_size
    idxs, squeeze = _normalize_layers(layers, n)
    need = [l - 1 for l in idxs if l >= 1]
    if not need:
        if squeeze:
            return torch.eye(d, dtype=torch.float32)
        return torch.stack([torch.eye(d, dtype=torch.float32) for _ in idxs]) if idxs else torch.empty((0, d, d), dtype=torch.float32)
    fetched = lens(model_id, f"{side}_out", fit, conditioned=conditioned, device=device, layers=need)
    eye = torch.eye(fetched.shape[-1], dtype=fetched.dtype)
    it = iter(fetched)
    rows = [eye if l == 0 else next(it) for l in idxs]
    return rows[0] if squeeze else torch.stack(rows)


def attn_in_hess(
    model_id: str,
    side: Literal["R", "S"],
    fit: str | None = None,
    *,
    layers: Sequence[int] | int | None = None,
    hess_side: Literal["out", "in", "both"] = "both",
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Per-layer ``(Sigma_out, Sigma_in)`` paired with :func:`attn_in_lens`."""
    _check_hess_side(hess_side)
    if registry.is_bar(model_id) and side == "R":
        return hess_pair(model_id, "R_in", fit, layers=layers, hess_side=hess_side)
    n = registry.text_config(model_id).num_hidden_layers
    d = registry.text_config(model_id).hidden_size
    idxs, squeeze = _normalize_layers(layers, n)
    need = [l - 1 for l in idxs if l >= 1]
    if not need:
        def _empty_z() -> torch.Tensor:
            return torch.zeros(d, d, dtype=torch.float32) if squeeze else torch.zeros(len(idxs), d, d, dtype=torch.float32)
        return (
            _empty_z() if hess_side in ("out", "both") else None,
            _empty_z() if hess_side in ("in", "both") else None,
        )
    so_f, si_f = hess_pair(model_id, f"{side}_out", fit, layers=need, hess_side=hess_side)

    def _assemble(mat: torch.Tensor | None) -> torch.Tensor | None:
        if mat is None:
            return None
        z = torch.zeros(mat.shape[-1], mat.shape[-1], dtype=mat.dtype)
        it = iter(mat)
        rows = [z if l == 0 else next(it) for l in idxs]
        return rows[0] if squeeze else torch.stack(rows)

    return _assemble(so_f), _assemble(si_f)


def _condition_jac_dict(
    jac: dict[int, torch.Tensor],
    hess: dict[str, dict[int, torch.Tensor]],
    *,
    sides: ConditionSides = "both",
    power: float = 0.5,
    device: torch.device | str | None = None,
) -> dict[int, torch.Tensor]:
    h_out = hess.get("out", {})
    h_in = hess.get("in", {})
    out: dict[int, torch.Tensor] = {}
    for layer, J in jac.items():
        so = h_out.get(layer)
        si = h_in.get(layer)
        if so is None and si is None:
            out[layer] = J
        else:
            z = torch.zeros_like(J)
            out[layer] = condition_trace_floor(
                J,
                z if so is None else so,
                z if si is None else si,
                sides=sides,
                power=power,
                device=device,
            )
    return out


def load_hess(
    spec: str,
    model_id: str,
    *,
    side: Literal["R", "S"] = "R",
    sides: ConditionSides = "both",
) -> dict[str, dict[int, torch.Tensor]]:
    """Load per-layer ``{"out": {l: Sigma_out}, "in": {l: Sigma_in}}`` for a lens spec
    (``record[@mid][#even|#odd]``, ``home[@mid]``, or ``fit:<stem>[@mid][#even|#odd]``)."""
    base = re.split("[@#]", spec)[0]
    if base == "record":
        fit = fits(model_id)[0 if side == "R" else 1]
        return load_hess((fit if fit == "home" else f"fit:{fit}") + spec.removeprefix("record"), model_id, side=side, sides=sides)
    if base == "home":
        _check_hess_side(sides)
        if "#" in spec:
            raise ValueError("a released Hessian holds no halves: fit it (fit_lenses.py) for a split-half comparison")
        _, _, suf = spec.partition("@")
        target = suf or "out"
        subdir = "r-lens" if side == "R" else "s-lens"
        payload = _cached_hub_pt(registry.homes(model_id)[0], f"{registry.stem(model_id)}/{subdir}/hess.pt")
        if target not in payload:
            raise KeyError(f"{subdir}/hess.pt for {model_id} missing target {target!r}")
        entry = payload[target]
        want = ("out", "in") if sides == "both" else (sides,)
        return {k: entry[k] for k in want if k in entry}
    if spec.startswith("fit:"):
        spec_body, _, half = spec.removeprefix("fit:").partition("#")
        stem_name, _, target = spec_body.partition("@")
        h_stem = hess_fit_stem(stem_name)
        path = FITS / f"{h_stem}.pt"
        if not path.exists():
            raise FileNotFoundError(f"missing canonical Hessian fit {path}")
        metas, h_acc = load_hess_fits([path], side, model_id)
        tgt = target or "out"
        so, si = hess_means_from_acc(h_acc, metas[0], tgt, HALVES[half], hess_side=sides)
        res: dict[str, dict[int, torch.Tensor]] = {}
        if so is not None:
            res["out"] = {l: so[l] for l in range(so.shape[0])}
        if si is not None:
            res["in"] = {l: si[l] for l in range(si.shape[0])}
        return res
    raise ValueError(f"cannot load Hessian for lens spec {spec!r}")


def load_lens(
    spec: str,
    model_id: str,
    *,
    condition: bool = True,
    condition_sides: ConditionSides = "both",
    condition_power: float = 0.5,
    condition_device: torch.device | str | None = None,
) -> dict | None:
    """A lens spec's Jacobians by layer: ``logit`` (``None``), ``J`` (Neuronpedia), ``R`` / ``R:<fit>`` (Drowse),
    ``fit:<stem>[@mid][#even|#odd]``, ``home[@mid]``, or ``record[@mid][#even|#odd]``. Applies canonical two-sided
    ``trace_floor`` Hessian conditioning by default on ``record`` / ``home`` / ``fit:`` specs."""
    if spec == "logit":
        return None
    base = re.split("[@#]", spec)[0]
    if base == "record":
        r = fits(model_id)[0]
        return load_lens(
            (r if r == "home" else f"fit:{r}") + spec.removeprefix("record"),
            model_id,
            condition=condition,
            condition_sides=condition_sides,
            condition_power=condition_power,
            condition_device=condition_device,
        )
    can_condition = False
    if base == "home":
        if "#" in spec:
            raise ValueError("a released R-lens holds no halves: fit it (fit_lenses.py) for a split-half comparison")
        _, _, suf = spec.partition("@")
        f = {"": "r-lens/lens.pt", "out": "r-lens/lens.pt", "mid": "r-lens/mid.pt",
             "in": "r-lens/in.pt", "attn": "r-lens/attn.pt"}[suf]
        jac = torch.load(hf_hub_download(registry.homes(model_id)[0], f"{registry.stem(model_id)}/{f}"), map_location="cpu",
                         weights_only=True, mmap=True)["J"]
        can_condition = True
    elif spec == "J":
        payload = torch.load(hf_hub_download(NEURONPEDIA_REPO, NEURONPEDIA_FILES[model_id]),
                             map_location="cpu", weights_only=True)
        jac = payload["J"]
    elif spec.startswith("fit:"):
        spec_body, _, half = spec.removeprefix("fit:").partition("#")
        stem_name, _, target = spec_body.partition("@")
        metas, acc = load_fits([FITS / f"{stem_name}.pt"], "R", model_id)
        J = means(acc, metas[0], target or "out", HALVES[half])
        jac = {l: J[l] for l in range(J.shape[0])}
        can_condition = True
    elif spec == "R":
        jac = load_r_lens(model_id, None)[0].jacobians
    else:
        jac = merge([load_r_lens(model_id, f)[0] for f in spec.removeprefix("R:").split("+")]).jacobians

    if condition and can_condition:
        dev = _dev.default() if condition_device is None else condition_device
        hess = load_hess(spec, model_id, side="R", sides=condition_sides)
        jac = _condition_jac_dict(
            jac, hess, sides=condition_sides, power=condition_power, device=dev
        )
    return jac


def save_drowse_lens(
    metas: list[dict],
    acc: Accumulator,
    home: Path,
    half: int | None = None,
    *,
    hess_acc: HessianAccumulator | None = None,
    condition: bool = True,
    condition_sides: ConditionSides = "both",
    condition_power: float = 0.5,
    condition_device: torch.device | str | None = None,
) -> Path:
    """Write a whole-model R-lens fit as a Drowse lens (``local/r``) under ``home``, applying canonical two-sided
    ``trace_floor`` Hessian conditioning by default."""
    from drowse.lens.jlens import JacobianLens
    from drowse.lens.key import LensKey
    from drowse.lens.store import LensProvenance, save_lens

    meta = metas[0]
    if meta["lens"] != "R" or meta["layers"] != meta["model_layers"]:
        raise ValueError("Drowse holds R-lenses of the whole model only")
    if condition and hess_acc is None:
        raise ValueError("hess_acc is required when condition=True")
    sites = [site for site in ("out", "mid") if (site, 0) in acc.sums]
    if condition and hess_acc is not None:
        w_h = sum(hess_acc.weights) if half is None else hess_acc.weights[half]
        if w_h <= 0.0:
            raise ValueError(f"hess_acc has zero weight for half={half!r}")
    dev = _dev.default() if condition_device is None else condition_device
    jac = {}
    for site in sites:
        J_site = acc.mean(site, half)
        if condition and hess_acc is not None:
            if (site, "out", 0) not in hess_acc.sums:
                raise ValueError(f"hess_acc is missing site {site!r} required for conditioning")
            so = hess_acc.mean(site, "out", half) if condition_sides in ("out", "both") else None
            si = hess_acc.mean(site, "in", half) if condition_sides in ("in", "both") else None
            ref = so if so is not None else si
            assert ref is not None
            if ref.shape[0] != J_site.shape[0]:
                raise ValueError(
                    f"hess_acc site {site!r} has {ref.shape[0]} layers, expected {J_site.shape[0]}"
                )
            J_site = condition_trace_floor(
                J_site,
                so,
                si,
                sides=condition_sides,
                power=condition_power,
                device=dev,
            )
        jac[site] = dict(enumerate(J_site))
    n = sum(acc.n_docs) if half is None else acc.n_docs[half]
    d = jac[sites[0]][0].shape[-1]
    drowse_lens = JacobianLens(jac.get("out"), mid=jac.get("mid"), n_prompts=n, d_model=d, key=LensKey("R"))
    split_half = ({site: dict(enumerate(acc.split_half(site))) for site in sites}
                  if half is None and all(acc.n_docs) else None)
    corpora = sorted({(m["corpus_spec"], m["rows_sha256"]) for m in metas})
    sha = corpora[0][1] if len(corpora) == 1 else hashlib.sha256(repr(corpora).encode()).hexdigest()
    provenance = LensProvenance(
        corpus_spec="+".join(c for c, _ in corpora), corpus_sha256=sha, corpus_hash_kind="token_ids_v1",
        seq_len=meta["seq_len"], dim_batch=meta["dim_batch"], skip_first=SKIP_FIRST,
        usable_prompt_count=n, model_layer_count=meta["model_layers"])
    with drowse_home(home):
        return save_lens(drowse_lens, meta["model"], provenance, split_half=split_half)
