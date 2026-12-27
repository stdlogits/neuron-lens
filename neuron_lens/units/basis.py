"""Shared persistence for fitted per-head ICA bases (``kq_basis_<model>.pt`` and ``ov_basis_<model>.pt``)."""
from __future__ import annotations

from pathlib import Path

import torch

from neuron_lens.models import registry
from neuron_lens.paths import FITS, atomic_save


def path(model_id: str, kind: str) -> Path:
    """Local fit file ``data/fits/<kind>_basis_<model>.pt``."""
    return FITS / f"{kind}_basis_{registry.stem(model_id)}.pt"


def pack_heads(heads: list[dict]) -> dict[str, torch.Tensor]:
    """Pack a layer's ``kq_neurons.finish``ed per-head dicts into contiguous fp32/bool tensors."""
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
    for flag in ("shifted", "rotary"):
        if heads and flag in heads[0]:
            entry[flag] = cat(flag).bool().contiguous()
    return entry


def open_file(model_id: str, kind: str, sections: tuple[str, ...]) -> dict:
    """Load an existing local basis file into memory (or initialize an empty dict) for batched writes."""
    p = path(model_id, kind)
    if p.exists():
        return torch.load(p, weights_only=True, map_location="cpu")
    return {"model": model_id, **{s: {} for s in sections}}


def flush_file(model_id: str, kind: str, sections: tuple[str, ...], data: dict, *,
               stride: int | None = None, positions: int | None = None) -> Path:
    """Atomically write an in-memory basis dict to ``path(model_id, kind)``."""
    p = path(model_id, kind)
    data["layers"] = sorted({int(l) for s in sections for l in data.get(s, {})})
    if stride is not None:
        data["stride"] = int(stride)
    if positions is not None:
        data["positions"] = int(positions)
    atomic_save(data, p)
    return p


def write_layer(model_id: str, kind: str, sections: tuple[str, ...], section: str, layer: int,
                heads: list[dict], *, stride: int | None = None, positions: int | None = None) -> Path:
    """Save ``layer``'s packed ``heads`` under ``section`` in ``path(model_id, kind)``, preserving
    other layers and sections."""
    data = open_file(model_id, kind, sections)
    data.setdefault(section, {})[int(layer)] = pack_heads(heads)
    return flush_file(model_id, kind, sections, data, stride=stride, positions=positions)


def load_file(model_id: str, kind: str, *, optional: bool = False) -> dict | None:
    """Load ``data/fits/<kind>_basis_<model>.pt`` if present, else ``<model>/<kind>-basis.pt`` from
    the model's lens repo (``registry.homes``). With ``optional=True``, returns ``None`` if absent."""
    p = path(model_id, kind)
    if p.exists():
        return torch.load(p, weights_only=True, map_location="cpu")
    try:
        from huggingface_hub import hf_hub_download
        repo, _, rev = registry.homes(model_id)
        return torch.load(hf_hub_download(repo, f"{registry.stem(model_id)}/{kind}-basis.pt", revision=rev),
                          weights_only=True, map_location="cpu")
    except Exception:
        if optional:
            return None
        raise
