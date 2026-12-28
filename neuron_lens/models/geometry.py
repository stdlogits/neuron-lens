"""Per-layer head geometry, pole/centring properties, unit/block IDs, head grids, and RoPE frequencies."""
import functools
from dataclasses import dataclass

import torch
from relp.rules import gate_proj, is_centred, is_gated

from neuron_lens.models import anatomy
from neuron_lens.models.registry import text_config


@dataclass
class Layer:
    q_heads: int  # the layer's heads (a Gated DeltaNet's: its value heads)
    kv_heads: int  # key heads, each read by q_heads // kv_heads heads (a DeltaNet's key heads)
    head_dim: int  # a head's value size
    k_eq_v: bool  # the value is the raw key (no v_proj)
    kind: str  # the config's layer type ("sliding_attention", "full_attention", "linear_attention"), or "attention"
    prefix: str  # the layer's weight name prefix in the checkpoint
    index: int = 0
    deltanet: bool = False  # a Gated DeltaNet: each value head has its own value rows, its key head's query and key
    key_dim: int = 0  # the queries' and keys' size, where it differs from head_dim (a DeltaNet's)
    gated: bool = False  # an elementwise gate multiplies each head's output (Qwen3.5's attention; a DeltaNet's silu(z))
    gate_own: bool = False  # a gated attention's gate has its own projection (Olmicro's attn_gate), not q_proj's rows
    qk_silu: bool = False  # SiLU applied to Q and K before RMSNorm (Sprout TGA / bTGA)
    bilinear: bool = False  # per-head bilinear QK routing matrix B_h on normalized Q (Sprout bTGA / bGDN)
    gate_act: str = ""  # output gate activation ("" when ungated, "sigmoid" for gated attention / Sprout, "silu" for standard DeltaNet)

    @property
    def kd(self) -> int:
        return self.key_dim or self.head_dim

    @property
    def v_heads(self) -> int:
        """The value heads: one per head in a DeltaNet, one per key head in attention."""
        return self.q_heads if self.deltanet else self.kv_heads


def n_poles(model_id: str) -> int:
    """An MLP neuron's poles: two for a gated MLP (its ``up`` takes both signs), one for an ungated one."""
    p = anatomy.layer_parts(model_id, 0)
    return 1 if not p.sparse and p.up is None else 2


def signs(model_id: str) -> tuple[int, ...]:
    """The poles' signs, in catalog order: ``(1, −1)``, or ``(1,)`` for an ungated MLP."""
    return (1, -1)[:n_poles(model_id)]


def parallel(model_id: str) -> bool:
    return anatomy.layer_parts(model_id, 0).parallel


@functools.cache
def centred(model_id: str) -> bool:
    """Whether the residual's norms are LayerNorms (GPT-NeoX), which read the centred residual."""
    layer = anatomy.skeleton(model_id)[1].layers[0]
    return any(is_centred(anatomy.module(layer, n)) for n in anatomy.parts(layer).norms)


def centre(x: torch.Tensor, model_id: str, dim: int = -1) -> torch.Tensor:
    """Rows ``[n, d]`` (or columns, ``dim=0``) as the residual's readers see them (mean-centred for LayerNorm models)."""
    return x - x.mean(dim, keepdim=True) if centred(model_id) else x


@functools.cache
def layout(model_id: str) -> list[Layer]:
    """Each layer's head geometry and kind, from the skeleton's modules (``anatomy.skeleton``)."""
    tc = text_config(model_id)
    types = getattr(tc, "layer_types", None)
    pre = anatomy.stack_prefix(model_id)
    out = []
    for i, layer in enumerate(anatomy.skeleton(model_id)[1].layers):
        p = anatomy.parts(layer)
        mix = anatomy.module(layer, p.mixer)
        kind, prefix = types[i] if types else "attention", f"{pre}layers.{i}."
        if p.deltanet:
            out.append(Layer(mix.num_v_heads, mix.num_k_heads, mix.head_v_dim, False, kind, prefix, i, deltanet=True,
                             key_dim=mix.head_k_dim, gated=True,
                             bilinear=getattr(mix, "qk_bilinear", None) is not None,
                             gate_act=getattr(mix, "gate_act", "silu")))
            continue
        hd = getattr(mix, "head_dim", None) or mix.head_size
        fused = getattr(mix, "query_key_value", None)
        if fused is not None:  # GPT-NeoX: per head the query, key and value rows, no grouping
            h = fused.out_features // (3 * hd)
            out.append(Layer(h, h, hd, False, kind, prefix, i))
            continue
        own = gate_proj(mix) is not None
        gated = is_gated(mix)
        hq = mix.q_proj.out_features // (hd * (2 if gated and not own else 1))
        out.append(Layer(hq, mix.k_proj.out_features // hd, hd, getattr(mix, "v_proj", None) is None, kind, prefix, i,
                         gated=gated, gate_own=own, qk_silu=bool(getattr(mix, "qk_silu", False)),
                         bilinear=getattr(mix, "qk_bilinear", None) is not None,
                         gate_act="sigmoid" if gated else ""))
    return out


def kv_of(lay: Layer, h: int) -> int:
    return h // (lay.q_heads // lay.kv_heads)


def head_id(model_id: str, layer: int, h: int) -> str:
    """A head's ID (``L20Q17`` for softmax attention, ``L21V19`` for Gated DeltaNet)."""
    return f"L{layer}{'V' if layout(model_id)[layer].deltanet else 'Q'}{h}"


def key_head_id(layer: int, k: int) -> str:
    """A Gated DeltaNet's key head (``L21QK9``)."""
    return f"L{layer}QK{k}"


def expert_id(layer: int, e: int) -> str:
    """An expert's ID (``L24MLP17``)."""
    return f"L{layer}MLP{e}"


def head_slices(lay: Layer, h: int) -> tuple[slice, slice]:
    """Head ``h``'s rows of ``W_V`` (its KV head's, or in a DeltaNet its own) and columns of ``W_O``."""
    v, hd = h if lay.deltanet else kv_of(lay, h), lay.head_dim
    return slice(v * hd, (v + 1) * hd), slice(h * hd, (h + 1) * hd)


def groups(model_id: str) -> list[int]:
    """Query heads per key-value head, per layer."""
    return [x.q_heads // x.kv_heads for x in layout(model_id)]


def padded(model_id: str) -> tuple[int, int]:
    """``(max kv_heads, max head_dim/kd)`` across layers."""
    lay = layout(model_id)
    return max(x.kv_heads for x in lay), max(max(x.head_dim, x.kd) for x in lay)


def max_heads(model_id: str) -> int:
    """Largest head count across layers."""
    return max(x.q_heads for x in layout(model_id))


def head_grid(model_id: str) -> torch.Tensor:
    """``[layers, max_heads]`` boolean mask of heads that exist."""
    return torch.arange(max_heads(model_id))[None] < torch.tensor([x.q_heads for x in layout(model_id)])[:, None]


def inv_freq(stack, model_id: str):
    """RoPE inverse frequencies: one tensor, one per layer type, or ``None`` where no layer rotates."""
    rot = getattr(stack, "rotary_emb", None)
    if rot is None:
        return None
    kinds = {x.kind for x in layout(model_id)}
    if all(hasattr(rot, f"{t}_inv_freq") for t in kinds):
        return {t: getattr(rot, f"{t}_inv_freq").float().cpu() for t in kinds}
    return rot.inv_freq.float().cpu()


def layer_inv_freq(freqs, model_id: str, layer: int) -> torch.Tensor | None:
    """A layer's RoPE angles, or ``None`` where it rotates nothing."""
    if freqs is None or layout(model_id)[layer].deltanet:
        return None
    return freqs[layout(model_id)[layer].kind] if isinstance(freqs, dict) else freqs


def layer_rope_attn_scale(model_id: str, layer: int) -> float:
    """A layer's RoPE ``attention_scaling`` factor (e.g. OLMo 3 YaRN global layers ≈ 1.208; 1.0 elsewhere)."""
    g = layout(model_id)[layer]
    if g.deltanet:
        return 1.0
    _, stack = anatomy.skeleton(model_id)
    rot = getattr(stack, "rotary_emb", None)
    if rot is None:
        return 1.0
    return float(getattr(rot, f"{g.kind}_attention_scaling", getattr(rot, "attention_scaling", 1.0)))
