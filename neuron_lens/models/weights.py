"""Read individual weight tensors from a Hub checkpoint's safetensors shards, no model load."""
from collections import defaultdict
import functools
import json

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from safetensors import safe_open


@functools.lru_cache(maxsize=None)
def _shard_path(repo: str, filename: str, revision: str | None) -> str:
    return hf_hub_download(repo, filename, revision=revision)


@functools.lru_cache(maxsize=None)
def _weight_map(repo: str, revision: str | None) -> dict[str, str] | None:
    try:
        with open(_shard_path(repo, "model.safetensors.index.json", revision)) as f:
            return json.load(f)["weight_map"]
    except EntryNotFoundError:
        return None


@functools.lru_cache(maxsize=8)
def _open_shard(path: str):
    return safe_open(path, "pt")


def present(repo: str, names: list[str], revision: str | None = None) -> list[str]:
    """The subset of ``names`` present in ``repo``'s safetensors checkpoint."""
    from sprout import hf as sprout_hf

    from neuron_lens.models.custom import daughter
    if daughter.is_daughter_repo(repo, revision):
        have = set(daughter.state_dict(repo, revision))
        return [n for n in names if n in have]
    if sprout_hf.is_sprout_repo(repo, revision):
        from neuron_lens.models import anatomy
        have = anatomy.checkpoint_keys(repo)
        return [n for n in names if n in have]
    shard_of = _weight_map(repo, revision)
    if shard_of is not None:
        return [n for n in names if n in shard_of]
    have = set(_open_shard(_shard_path(repo, "model.safetensors", revision)).keys())
    return [n for n in names if n in have]


def tensors(repo: str, names: list[str], revision: str | None = None) -> dict[str, torch.Tensor]:
    """``{name: tensor}`` in the checkpoint's dtype, fetching shards into the HF cache (or the
    one ``model.safetensors`` of an unsharded checkpoint, as Gemma 4 12B's)."""
    from sprout import hf as sprout_hf

    from neuron_lens.models.custom import daughter
    if daughter.is_daughter_repo(repo, revision):
        sd = daughter.state_dict(repo, revision)
        return {name: sd[name] for name in names}
    if sprout_hf.is_sprout_repo(repo, revision):
        sd = sprout_hf.state_dict(repo, revision)
        return {name: sd[name] for name in names}
    shard_of = _weight_map(repo, revision)
    by_shard: dict[str, list[str]] = defaultdict(list)
    for name in names:
        by_shard["model.safetensors" if shard_of is None else shard_of[name]].append(name)
    out = {}
    for shard, keys in by_shard.items():
        f = _open_shard(_shard_path(repo, shard, revision))
        for name in keys:
            out[name] = f.get_tensor(name)
    return out


def down_proj(layer: int) -> str:
    """MLP neuron ``n`` of layer ``L`` writes column ``n`` of this matrix (Qwen/Llama naming)."""
    return f"model.layers.{layer}.mlp.down_proj.weight"


def readout_names() -> list[str]:
    """The unembedding and the final norm, which every lens readout ends with."""
    return ["lm_head.weight", "model.norm.weight"]
