"""A decoder layer's anatomy and checkpoint weight-name resolution.

Module-tree anatomy (``Parts``, ``parts``, ``module``, ``embed_norm``, ``residual_input``, ``embed``, ``mlp_reads``,
``mlp_writes``) comes directly from ``relp.adapters``. This module adds ``neuron-lens``'s weight-only checkpoint
helpers (``skeleton``, ``checkpoint_keys``, ``stack_prefix``, ``weight_name``, ``layer_parts``, ``top_names``,
``embed_norm_name``) and ``norm_scale``.
"""
import functools

import torch
from relp.adapters import (
    Parts,
    decoder_stack,
    embed,
    embed_norm,
    final_norm,
    mlp_reads,
    mlp_writes,
    module,
    parts,
    residual_input,
)
from relp.rules import norm_weight

__all__ = [
    "Parts",
    "checkpoint_keys",
    "embed",
    "embed_norm",
    "embed_norm_name",
    "layer_parts",
    "mlp_reads",
    "mlp_writes",
    "module",
    "norm_scale",
    "parts",
    "residual_input",
    "skeleton",
    "stack_prefix",
    "top_names",
    "weight_name",
]


def norm_scale(layer, path: str | None, dim: int) -> torch.Tensor:
    """A norm's scale as the rules read it (``relp.rules.norm_weight``: ``1 + w`` for zero-centred norms), in fp32, or
    ones where the layer has no norm there."""
    norm = module(layer, path)
    w = None if norm is None else norm_weight(norm)
    p = next(layer.parameters())
    return torch.ones(dim, device=p.device) if w is None else w.float()


# ---------------------------------------------------------------------------------- weight-only reads

@functools.cache
def skeleton(model_id: str):
    """``(causal LM, decoder stack)`` of the model on the meta device: its module tree without weights (about a second
    to build, any size)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    with torch.device("meta"):
        lm = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_id))
    return lm, decoder_stack(lm)


@functools.cache
def checkpoint_keys(model_id: str) -> frozenset[str]:
    """The checkpoint's tensor names, from its safetensors headers (no weights fetched)."""
    from sprout import hf as sprout_hf

    from neuron_lens.models.custom import daughter
    if daughter.is_daughter_repo(model_id):
        return frozenset(daughter.state_dict(model_id))
    if sprout_hf.is_sprout_repo(model_id):
        lm, _ = skeleton(model_id)
        return frozenset(lm.state_dict().keys())
    from huggingface_hub import get_safetensors_metadata
    return frozenset(get_safetensors_metadata(model_id).weight_map)


def _path(root, target) -> str:
    return next(n for n, m in root.named_modules() if m is target)


@functools.cache
def stack_prefix(model_id: str) -> str:
    """The checkpoint's prefix for the decoder stack's tensors (``model.``, ``model.language_model.``, ``gpt_neox.``):
    where its token embedding sits, less the embedding's own name in the stack."""
    _, stack = skeleton(model_id)
    rel = _path(stack, stack.get_input_embeddings()) + ".weight"
    found = sorted((k for k in checkpoint_keys(model_id) if k == rel or k.endswith("." + rel)), key=len)
    if not found:
        raise KeyError(f"{model_id}: no {rel} in the checkpoint")
    return found[0][:-len(rel)]


def weight_name(model_id: str, layer: int, path: str, what: str = "weight") -> str:
    """The checkpoint's name for a part's tensor (``what``: ``"weight"``, ``"bias"``, or ``""`` for a parameter itself,
    such as ``layer_scalar``) in decoder layer ``layer``."""
    name = f"{stack_prefix(model_id)}layers.{layer}.{path}" + (f".{what}" if what else "")
    if name not in checkpoint_keys(model_id):
        raise KeyError(f"{model_id}: no {name} in the checkpoint")
    return name


def layer_parts(model_id: str, layer: int) -> Parts:
    """``parts`` of decoder layer ``layer``, from the skeleton."""
    return parts(skeleton(model_id)[1].layers[layer])


@functools.cache
def top_names(model_id: str) -> dict:
    """The token embedding's, unembedding's and final norm's tensor names (``embed``, ``unembed``, ``norm``); a tied
    unembedding is the embedding (Gemma 4, Qwen3 to 4B, Qwen3.5 to 4B)."""
    lm, stack = skeleton(model_id)
    pre = stack_prefix(model_id)
    embed_key = pre + _path(stack, stack.get_input_embeddings()) + ".weight"
    keys = checkpoint_keys(model_id)
    tied = lm.get_output_embeddings().weight is stack.get_input_embeddings().weight
    head = next((k for k in (_path(lm, lm.get_output_embeddings()) + ".weight", "embed_out.weight") if k in keys), None)
    return {"embed": embed_key, "unembed": embed_key if tied or head is None else head,
            "norm": pre + _path(stack, final_norm(stack)) + ".weight"}


def embed_norm_name(model_id: str) -> str | None:
    """The embedding norm's weight name in the checkpoint (Olmicro's), or ``None`` where the model has none."""
    _, stack = skeleton(model_id)
    norm = embed_norm(stack)
    return None if norm is None else stack_prefix(model_id) + _path(stack, norm) + ".weight"
