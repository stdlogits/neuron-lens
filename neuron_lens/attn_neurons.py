"""Attention neurons: the channels of a gated attention's output as units (Qwen3.5's gated attention and Gated DeltaNet).

An ungated head has no channel basis: ``W_O Σ_s p_ts W_V x_s`` is unchanged by ``W_V → A W_V``, ``W_O → W_O A⁻¹``. An
elementwise gate on the head's output breaks that symmetry (``A`` must commute with every gate the model produces), so
each output channel is a unit, as an MLP neuron is: a GLU across positions,
``z_n(t) = gate_n(t) · Σ_s p_ts (w_v,n · x_s)`` (DeltaNet: ``w_n · rmsnorm(o)_n · silu(z_n)``, ``o = A v``).

As an MLP neuron is coordinate ``n`` of ``down_proj``'s input, an attention neuron is coordinate ``n`` of the output
projection's input (``o_proj``, DeltaNet's ``out_proj``), ``n = h · d_head + c`` for head ``h``'s channel ``c``, as
an expert's neuron is ``e · I + i``: heads are to attention neurons as experts are to neurons. Its activation is that
coordinate (the gate applied, DeltaNet's output norm included); its poles are the activation's signs, which the value
sets (``σ`` is positive; ``silu(z)``'s negative lobe is shallow). Each has three directions:

- ``value``: the value row it reads at the positions its head attends to (gated attention: its key-value head's row
  ``W_V[kv(h) · d_head + c]``; DeltaNet: its own, the convolution's taps summed, ``arch._delta_rows``), a covector at
  the attention's input, times the input norm's scale (a channel whose taps sum to zero reads nothing from a held
  token: its row is zero, and its value reads are empty);
- ``gate``: the row its gate reads at its own position (gated attention: ``q_proj``'s gate half, Olmicro's
  ``attn_gate``; DeltaNet: ``z``'s row), a covector there;
- ``write``: its column of the output projection, a vector at the MLP's input (times a post-attention norm's scale
  where there is one, as ``arch.ov``).

The gates of a head share much of one direction (findings: the gate's shared part says that the head writes, its own
part when the channel does), so ``gate`` reads the gate row with the head's shared direction (the mean of its unit gate
rows, in the metric) projected out, and ``gate_shared`` keeps the cosine of the full row with that direction; the
head's shared direction is a head read.
"""
from __future__ import annotations

import functools

import torch

from neuron_lens import anatomy, arch, metric


def layers(model_id: str) -> list[int]:
    """The layers whose mixer output is gated, the layers with attention neurons."""
    return [l for l, g in enumerate(arch.layout(model_id)) if g.gated]


@functools.cache
def width(model_id: str, layer: int | None = None) -> int:
    """The attention neurons layer ``layer`` has (``q_heads · head_dim``, 0 for an ungated layer), or with no layer the
    grid's width ``W``, the widest gated layer's. Attention neuron poles sit on the grid, as heads sit on
    ``arch.max_heads``: pole ``n`` of a layer is id ``layer · 2W + n``, ``+ W`` for its ``−`` pole, whatever the layer's
    own width (Olmicro's DeltaNet layers have twice its attention layers'), and each layer's tables list the units it
    has, ``+`` poles then ``−`` (``grid_rows``)."""
    geo = arch.layout(model_id)
    if layer is not None:
        return geo[layer].q_heads * geo[layer].head_dim if geo[layer].gated else 0
    return max((g.q_heads * g.head_dim for g in geo if g.gated), default=0)


def grid_rows(model_id: str, layer: int) -> torch.Tensor:
    """``[2w]``: the grid row (``pole · W + n``, the id less ``layer · 2W``) of each row of ``layer``'s tables."""
    n, W = torch.arange(width(model_id, layer)), width(model_id)
    return torch.cat([n, n + W])


def head_channel(model_id: str, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(head, channel)`` ``[n]`` of each attention neuron of ``layer``."""
    hd = arch.layout(model_id)[layer].head_dim
    n = torch.arange(width(model_id, layer))
    return n // hd, n % hd


def gate_module(layer, lay: arch.Layer):
    """The projection whose output holds the gate's pre-activation: gated attention's ``q_proj`` (per head the query,
    then the gate; Olmicro: ``attn_gate``), DeltaNet's ``in_proj_z`` (Olmo Hybrid, Olmicro: ``g_proj``)."""
    mix = anatomy.module(layer, anatomy.parts(layer).mixer)
    if lay.deltanet:
        return getattr(mix, "in_proj_z", None) or mix.g_proj
    return mix.attn_gate if lay.gate_own else mix.q_proj


def gate_of(out: torch.Tensor, lay: arch.Layer) -> torch.Tensor:
    """``[..., n]``: the gate's pre-activation per attention neuron from ``gate_module``'s output."""
    if lay.deltanet or lay.gate_own:
        return out
    return out.view(*out.shape[:-1], lay.q_heads, 2 * lay.head_dim)[..., lay.head_dim:].flatten(-2)


def _gate_rows(model_id: str, lay: arch.Layer, dev) -> torch.Tensor:
    p = anatomy.layer_parts(model_id, lay.index)
    if lay.deltanet:
        la = anatomy.module(anatomy.skeleton(model_id)[1].layers[lay.index], p.mixer)
        path = f"{p.mixer}.{'in_proj_z' if hasattr(la, 'in_proj_z') else 'g_proj'}"
        return arch._weights(model_id, lay, {"z": (path, "weight")}, dev)["z"]
    if lay.gate_own:
        return arch._weights(model_id, lay, {"g": (f"{p.mixer}.attn_gate", "weight")}, dev)["g"]
    w = arch._weights(model_id, lay, {"q": (f"{p.mixer}.q_proj", "weight")}, dev)["q"]
    return w.view(lay.q_heads, 2 * lay.head_dim, -1)[:, lay.head_dim:].reshape(-1, w.shape[-1])


def directions(model_id: str, layer: int, dev="cpu") -> dict:
    """Layer ``layer``'s attention neurons' directions in fp32 (``centre``d where the model's norms centre):
    ``write`` ``[d, n]``, ``value`` ``[n, d]`` and ``gate`` ``[n, d]`` (each times the mixer's input norm's scale)."""
    lay = arch.layout(model_id)[layer]
    Wv, Wo = arch.ov(model_id, lay, dev)
    hd = lay.head_dim
    h = torch.arange(lay.q_heads)
    v = h if lay.deltanet else h // (lay.q_heads // lay.kv_heads)
    value = Wv[(v[:, None] * hd + torch.arange(hd)).flatten().to(Wv.device)]
    g1 = arch.norm_scale(model_id, lay, anatomy.layer_parts(model_id, lay.index).n1, dev)
    gate = arch.centre(arch._scaled_rows(_gate_rows(model_id, lay, dev), g1), model_id)
    return {"write": Wo, "value": value, "gate": gate}


def units(model_id: str, layer: int, dev="cpu") -> dict:
    """``directions`` for the reads: ``value`` and ``gate`` at unit length in the metric ``s2`` (``σ / |γ|`` at the
    attention's input), ``gate`` without its head's shared direction (the mean of the head's unit gate rows, projected
    out in the metric) and ``gate_shared`` ``[n]`` the full row's cosine with that direction; ``write``, ``s2``."""
    lay = arch.layout(model_id)[layer]
    d = directions(model_id, layer, dev)
    s2 = metric.s2(model_id, "in", layer, dev)
    unit = lambda x: x / metric.cov_norm(x, s2).clamp_min(1e-30)  # noqa: E731
    g = unit(d["gate"]).view(lay.q_heads, lay.head_dim, -1)
    shared = g.mean(1, keepdim=True)  # [H, 1, d]
    ip = lambda a, b: (a * metric.vector(b, s2)).sum(-1, keepdim=True)  # noqa: E731
    gate_shared = (ip(g, shared) / ip(shared, shared).sqrt()).flatten()
    own = g - ip(g, shared) / ip(shared, shared) * shared
    return {"write": d["write"], "value": unit(d["value"]), "gate": unit(own.flatten(0, 1)),
            "gate_shared": gate_shared, "shared": unit(shared.squeeze(1)), "s2": s2}
