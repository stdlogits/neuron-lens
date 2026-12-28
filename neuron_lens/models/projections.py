"""Checkpoint projection extractors (OV, QK, DeltaNet gates, embeddings, norm scales) and live-module hooks."""
import math

import torch
from relp.adapters import final_norm
from relp.rules import ZERO_CENTRED, is_centred, norm_eps, norm_weight

from neuron_lens.models import anatomy
from neuron_lens.models.geometry import Layer, centre
from neuron_lens.models.registry import is_bar, is_gemma4, text_config
from neuron_lens.models.weights import tensors


def names(model_id: str) -> dict:
    """The embedding, unembedding and final norm weights' names (``anatomy.top_names``)."""
    return anatomy.top_names(model_id)


def embed_rows(model_id: str, E: torch.Tensor) -> torch.Tensor:
    """Token embedding rows ``[n, d]`` as they enter the residual, in fp32 (× √d for Gemma 4, through ``embed_norm``
    for Olmicro, else unchanged)."""
    E = E.float()
    if is_gemma4(model_id):
        return E * text_config(model_id).hidden_size ** 0.5
    name = anatomy.embed_norm_name(model_id)
    if name is None:
        return E
    norm = anatomy.embed_norm(anatomy.skeleton(model_id)[1])
    x = E * text_config(model_id).embed_scale
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm_eps(norm)) * tensors(model_id, [name])[name].float().to(E.device)


def _weights(model_id: str, lay: Layer, paths: dict, dev) -> dict:
    """``{key: tensor}`` in fp32 for ``paths`` (``{key: (path, what)}``) of layer ``lay``."""
    wnames = {k: anatomy.weight_name(model_id, lay.index, *pw) for k, pw in paths.items()}
    w = tensors(model_id, sorted(set(wnames.values())))
    return {k: w[n].float().to(dev) for k, n in wnames.items()}


def norm_scale(model_id: str, lay: Layer, path: str | None, dev="cpu") -> torch.Tensor | None:
    """A norm's scale as it multiplies (``1 + w`` for zero-centred norms), from the checkpoint, in fp32."""
    if path is None:
        return None
    norm = anatomy.module(anatomy.skeleton(model_id)[1].layers[lay.index], path)
    w = _weights(model_id, lay, {"w": (path, "weight")}, dev)["w"]
    return 1 + w if type(norm).__name__ in ZERO_CENTRED else w


def final_scale(model_id: str, dev="cpu") -> torch.Tensor:
    """The final norm's scale as it multiplies (``1 + w`` where zero-centred), in fp32."""
    norm = final_norm(anatomy.skeleton(model_id)[1])
    name = names(model_id)["norm"]
    w = tensors(model_id, [name])[name].float().to(dev)
    return 1 + w if type(norm).__name__ in ZERO_CENTRED else w


def _scaled_rows(w: torch.Tensor, g: torch.Tensor | None) -> torch.Tensor:
    return w if g is None else w * g


def _qkv(model_id: str, lay: Layer, dev) -> dict:
    """GPT-NeoX's fused projection as ``Wq``, ``Wk``, ``Wv`` ``[H·hd, d]`` and ``bq`` ``[H·hd]``, in fp32."""
    p = anatomy.layer_parts(model_id, lay.index)
    path = f"{p.mixer}.query_key_value"
    w = _weights(model_id, lay, {"w": (path, "weight"), "b": (path, "bias")}, dev)
    W = w["w"].view(lay.q_heads, 3, lay.head_dim, -1)
    return {"Wq": W[:, 0].reshape(-1, W.shape[-1]), "Wk": W[:, 1].reshape(-1, W.shape[-1]),
            "Wv": W[:, 2].reshape(-1, W.shape[-1]), "bq": w["b"].view(lay.q_heads, 3, lay.head_dim)[:, 0].reshape(-1)}


def _delta_rows(model_id: str, lay: Layer, dev) -> dict:
    """A Gated DeltaNet's input rows in fp32 (``q``, ``k``, ``v`` times summed conv taps, plus ``b``, ``a``, ``taps``)."""
    p = anatomy.layer_parts(model_id, lay.index)
    la = anatomy.module(anatomy.skeleton(model_id)[1].layers[lay.index], p.mixer)
    m, fused = p.mixer, hasattr(la, "in_proj_qkv")
    paths = {"b": (f"{m}.{'in_proj_b' if fused else 'b_proj'}", "weight"), "a": (f"{m}.{'in_proj_a' if fused else 'a_proj'}", "weight")}
    paths |= {"qkv": (f"{m}.in_proj_qkv", "weight")} if fused else {s: (f"{m}.{s}_proj", "weight") for s in "qkv"}
    split = f"{lay.prefix}{m}.conv1d.weight" not in anatomy.checkpoint_keys(model_id)
    paths |= {f"conv_{s}": (f"{m}.{s}_conv1d", "weight") for s in "qkv"} if split else {"conv": (f"{m}.conv1d", "weight")}
    w = _weights(model_id, lay, paths, dev)
    qkv = w["qkv"] if fused else torch.cat([w["q"], w["k"], w["v"]])
    conv = torch.cat([w[f"conv_{s}"] for s in "qkv"]) if split else w["conv"]
    q, k, v = (qkv * conv.flatten(1).sum(1)[:, None]).split([la.key_dim, la.key_dim, la.value_dim])
    return {"q": q, "k": k, "v": v, "b": w["b"], "a": w["a"], "taps": conv.flatten(1).flip(-1)}


def delta_gates(model_id: str, lay: Layer, dev="cpu") -> dict:
    """A Gated DeltaNet layer's per-head ``beta`` and ``decay`` rows times ``γ_in``, in fp32."""
    w = _delta_rows(model_id, lay, dev)
    g1 = norm_scale(model_id, lay, anatomy.layer_parts(model_id, lay.index).n1, dev)
    return {"beta": _scaled_rows(w["b"], g1), "decay": _scaled_rows(w["a"], g1)}


def ov(model_id: str, lay: Layer, dev="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """``(W_V diag(γ_in) [v_heads·hd, d], diag(γ_post) W_O [d, H·hd])`` in fp32."""
    p = anatomy.layer_parts(model_id, lay.index)
    g1 = norm_scale(model_id, lay, p.n1, dev)
    if lay.deltanet:
        Wv = _delta_rows(model_id, lay, dev)["v"]
    elif p.mixer == "attention":
        Wv = _qkv(model_id, lay, dev)["Wv"]
    else:
        Wv = _weights(model_id, lay, {"v": (f"{p.mixer}.{'k_proj' if lay.k_eq_v else 'v_proj'}", "weight")}, dev)["v"]
    Wo = _weights(model_id, lay, {"o": (p.out, "weight")}, dev)["o"]
    gp = norm_scale(model_id, lay, p.post1, dev)
    if gp is not None:
        Wo = gp[:, None] * Wo
    bg = branch_gain(model_id, lay.index, "attn")
    if bg != 1.0:
        Wo = bg * Wo
    return centre(_scaled_rows(Wv, g1), model_id), centre(Wo, model_id, 0)


def qk_bilinear(model_id: str, lay: Layer, dev="cpu") -> torch.Tensor | None:
    """Per-head bilinear routing matrix ``B_h`` ``[H, kd, kd]`` in fp32 (Sprout bTGA/bGDN), or ``None``."""
    if not lay.bilinear:
        return None
    p = anatomy.layer_parts(model_id, lay.index)
    return _weights(model_id, lay, {"B": (f"{p.mixer}.qk_bilinear", "")}, dev)["B"]


def branch_gain(model_id: str, layer: int, kind: str) -> float:
    """BAR branch scalar gain (``sqrt(2/L) * {attn,mlp}_scale`` for Sprout; ``1.0`` elsewhere)."""
    if not is_bar(model_id):
        return 1.0
    L = text_config(model_id).num_hidden_layers
    name = anatomy.weight_name(model_id, layer, f"{kind}_scale", "")
    s = float(tensors(model_id, [name])[name].float().item())
    return math.sqrt(2.0 / L) * s


def qk(model_id: str, lay: Layer, dev="cpu") -> dict:
    """``Wq``, ``Wk`` ``[H·hd, d]`` (times ``γ_in``, centred), ``q_norm``/``k_norm``, widths, ``bq``, and ``B``."""
    p = anatomy.layer_parts(model_id, lay.index)
    g1 = norm_scale(model_id, lay, p.n1, dev)
    B = qk_bilinear(model_id, lay, dev)
    if lay.deltanet:
        w, kd = _delta_rows(model_id, lay, dev), lay.kd
        Wq = w["q"].view(lay.kv_heads, kd, -1).repeat_interleave(lay.q_heads // lay.kv_heads, 0).flatten(0, 1)
        return {"Wq": _scaled_rows(Wq, g1), "Wk": _scaled_rows(w["k"], g1), "bq": None, "B": B,
                "q_norm": torch.full((lay.q_heads, kd), kd ** -0.5, device=dev), "k_norm": torch.ones(lay.kv_heads, kd, device=dev),
                "q_width": 1, "k_width": 1}
    if p.mixer == "attention":
        w = _qkv(model_id, lay, dev)
        return {"Wq": centre(_scaled_rows(w["Wq"], g1), model_id), "Wk": centre(_scaled_rows(w["Wk"], g1), model_id),
                "q_norm": None, "k_norm": None, "q_width": None, "k_width": None, "bq": w["bq"], "B": None}
    w = _weights(model_id, lay, {"q": (f"{p.mixer}.q_proj", "weight"), "k": (f"{p.mixer}.k_proj", "weight")}, dev)
    Wq, hd = w["q"], lay.head_dim
    if Wq.shape[0] == 2 * lay.q_heads * hd:
        Wq = Wq.view(lay.q_heads, 2 * hd, -1)[:, :hd].reshape(-1, Wq.shape[-1])
    out = {"Wq": _scaled_rows(Wq, g1), "Wk": _scaled_rows(w["k"], g1), "bq": None, "B": B}
    for side, heads in (("q", lay.q_heads), ("k", lay.kv_heads)):
        mod = anatomy.module(anatomy.skeleton(model_id)[1].layers[lay.index], f"{p.mixer}.{side}_norm")
        if mod is None:
            out[f"{side}_norm"] = out[f"{side}_width"] = None
        elif getattr(mod, "weight", None) is None:
            out[f"{side}_norm"] = torch.ones(heads, hd, device=dev)
            out[f"{side}_width"] = hd
        else:
            g = norm_scale(model_id, lay, f"{p.mixer}.{side}_norm", dev)
            out[f"{side}_norm"] = g.view(heads, hd) if g.numel() == heads * hd else g.expand(heads, hd)
            out[f"{side}_width"] = hd if g.ndim == 2 else g.numel()
    return out


# ---------------------------------------------------------------- live-module hooks & helpers

def attn_norm(layer):
    """Post-attention norm before the residual, or ``None``."""
    return anatomy.module(layer, anatomy.parts(layer).post1)


def mlp_norm(layer):
    """Post-MLP norm before the residual, or ``None``."""
    return anatomy.module(layer, anatomy.parts(layer).post2)


def _scale(norm, x: torch.Tensor) -> torch.Tensor | None:
    return None if norm is None else torch.rsqrt(x.float().pow(2).mean(-1) + norm_eps(norm))


def head_write(layer) -> torch.Tensor:
    """``[d, H·hd]``: a live layer's ``W_O`` as its heads' outputs reach the residual, in fp32."""
    p = anatomy.parts(layer)
    w = anatomy.module(layer, p.out).weight.float()
    if any(is_centred(anatomy.module(layer, n)) for n in p.norms):
        w = w - w.mean(0)
    norm = attn_norm(layer)
    if norm is None:
        return w
    nw = norm_weight(norm)
    return w if nw is None else nw.float()[:, None] * w


def attn_scale(layer, attn_out: torch.Tensor) -> torch.Tensor | None:
    """``[B, T]`` post-attention norm scale per position, or ``None``."""
    return _scale(attn_norm(layer), attn_out)


def mlp_write(layer) -> torch.Tensor:
    """``[d, f]``: a live layer's ``W_down`` as its neurons' outputs reach the residual, in fp32."""
    p = anatomy.parts(layer)
    w = anatomy.module(layer, p.down).weight.float()
    if any(is_centred(anatomy.module(layer, n)) for n in p.norms):
        w = w - w.mean(0)
    norm = mlp_norm(layer)
    if norm is None:
        return w
    nw = norm_weight(norm)
    return w if nw is None else nw.float()[:, None] * w


def mlp_scale(layer, mlp_out: torch.Tensor) -> torch.Tensor | None:
    """``[B, T]`` post-MLP norm scale per position, or ``None``."""
    return _scale(mlp_norm(layer), mlp_out)


def layer_scale(layer) -> float:
    """Scalar multiplying a layer's whole output (Gemma 4's ``layer_scalar``; 1 otherwise)."""
    s = anatomy.module(layer, anatomy.parts(layer).scalar)
    return 1.0 if s is None else float(s)


def mid_norm(layer):
    """Norm feeding a layer's MLP, or ``None``."""
    return anatomy.module(layer, anatomy.parts(layer).n2)


def mid_point(layer):
    """Module whose input is the residual the MLP reads (``anatomy.mlp_reads``)."""
    return anatomy.mlp_reads(layer)


def mlp_output(layer):
    """``(module, scalar)`` for a layer's MLP write (``anatomy.mlp_writes``)."""
    return anatomy.mlp_writes(layer)
