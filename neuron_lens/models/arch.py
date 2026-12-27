"""Model geometry across Qwen3, Gemma 4 and GPT-NeoX (Pythia): attention heads' sizes, weights and lenses, the
corpora and token counts, for the pipeline's Gemma path and the media checks.

Three facts about a model's layers that the stages read instead of branching on the model: ``n_poles``, an
MLP neuron's poles (two for a gated MLP, whose ``up`` takes both signs; one for GPT-NeoX's ungated GELU, whose
negative side is a dip to −0.17, not a second direction); ``parallel``, whether both sublayers read the layer's
input (GPT-NeoX: the MLP reads the layer's input, so ``mid`` is the layer below's ``out``, and the heads write
``out``); and ``centred``, whether the residual's norms are LayerNorms (a read row then acts on the centred
residual, so its mean is subtracted).

Per layer, ``layout(model_id)`` gives the query and key-value head counts and the head size (Gemma 4
varies them by layer: sliding layers 8 KV heads of 256, full layers 1 of 512), whether the value
is the raw key (Gemma 4's full layers, ``attention_k_eq_v``), and the weight names. ``ov(...)``
gives a layer's OV weights as the residual sees them: ``W_V diag(γ_in)`` (rows: KV heads × head
size) and ``diag(γ_post) W_O``: Gemma 4's attention output passes a post-attention RMSNorm before
the residual, whose scale the LN rule holds constant, so its weight multiplies the write (Qwen3
has none). Gemma 4's values also pass a weightless RMSNorm per head, ``v / rms(v)``: a token's
value keeps its direction and loses its size, which scales each column of a token map and leaves
its per-token z unchanged; the eigenvalue scores leave it out, as they leave the input norm's
scale out.

``lens_means(model_id, ...)`` loads the lens means the checks read: from fit files (``02_fit.py``)
when present, else from the Hub: the R-lens of record and the S-lens from the model's home, its family's lens repo
(``homes``, ``12_release.py``).
"""
import dataclasses
import functools
import json
import math
import os
from dataclasses import dataclass

import torch
from transformers import AutoConfig

from neuron_lens.models import anatomy
from neuron_lens.paths import DATA, FITS, SUMMARY
from neuron_lens.estimator.rules import ZERO_CENTRED, gate_proj, is_centred, is_gated, norm_eps
from neuron_lens.models.weights import tensors

QWEN = "Qwen/Qwen3-8B"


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
    gate_act: str = "silu"  # DeltaNet output gate activation ("silu" or Sprout's "sigmoid")

    @property
    def kd(self) -> int:
        return self.key_dim or self.head_dim

    @property
    def v_heads(self) -> int:
        """The value heads: one per head in a DeltaNet, one per key head in attention."""
        return self.q_heads if self.deltanet else self.kv_heads


def stem(model_id: str) -> str:
    return model_id.split("/")[-1].lower()


FAMILIES = ("qwen3.5", "qwen3", "gemma-4", "olmo-3", "olmo-hybrid", "olmicro", "pythia", "sprout-1.1", "daughter")  # the release's repos, one per family
REPO, DATASET = "stdlogits/rs-lenses", "stdlogits/neuron-lens"  # the release's names: a family's repos add "-<family>";
# these two, the 2.x release's names, are cards pointing to them (12_release.py --stubs). The 2.x release is no longer
# hosted: each repo keeps only its current release.


def homes(model_id: str) -> tuple[str, str, str | None]:
    """``(lens repo, dataset, branch)`` the model's files go to and are read from (``12_release.py``): its family's repos,
    at main (``None``)."""
    fam = family(model_id)
    return f"{REPO}-{fam}", f"{DATASET}-{fam}", None


def family(model_id: str) -> str:
    """The model's family, as the release splits its repos (``12_release.py``)."""
    s = stem(model_id)
    for f in FAMILIES:  # qwen3.5 before qwen3
        if s.startswith(f + "-"):
            return f
    raise ValueError(f"{model_id}: in none of the families {FAMILIES}")


@functools.cache
def is_gemma4(model_id: str) -> bool:
    return AutoConfig.from_pretrained(model_id).model_type.startswith("gemma4")


@functools.cache  # AutoConfig asks the Hub each time: these sit in inner loops
def text_config(model_id: str):
    return AutoConfig.from_pretrained(model_id).get_text_config()


@functools.cache
def is_neox(model_id: str) -> bool:
    """GPT-NeoX (Pythia): its own weight names, a fused QKV projection, LayerNorms, an ungated MLP."""
    return text_config(model_id).model_type == "gpt_neox"


@functools.cache
def is_daughter(model_id: str) -> bool:
    """Daughter (EIM1): 2-layer character-level Chinese poetry transformer with shifted half-keys, ReLU MLP and copy head."""
    return text_config(model_id).model_type == "daughter"


@functools.cache
def is_sprout(model_id: str) -> bool:
    """Sprout 1.1: BAR-routed bTGA/bGDN (or TGA/GDN) hybrid interpretability models."""
    return text_config(model_id).model_type == "sprout"


@functools.cache
def is_bar(model_id: str) -> bool:
    """Whether the model uses Block Attention Residuals (BAR) instead of a single flat residual stream."""
    return bool(getattr(text_config(model_id), "routing_block_size", 0))


def lens_corpus(model_id: str) -> str:
    """The default lens-fitting corpus stem for ``model_id`` (``daughter`` for Daughter's Chinese poetry vocab, else ``dclm``)."""
    return "daughter" if is_daughter(model_id) else "dclm"


def n_poles(model_id: str) -> int:
    """An MLP neuron's poles: two for a gated MLP (its ``up`` takes both signs), one for an ungated one (GPT-NeoX's GELU)."""
    p = anatomy.layer_parts(model_id, 0)
    return 1 if not p.sparse and p.up is None else 2


def signs(model_id: str) -> tuple[int, ...]:
    """The poles' signs, in catalog order: ``(1, −1)``, or ``(1,)`` for an ungated MLP."""
    return (1, -1)[:n_poles(model_id)]


def parallel(model_id: str) -> bool:
    return anatomy.layer_parts(model_id, 0).parallel


@functools.cache
def centred(model_id: str) -> bool:
    """The residual's norms are LayerNorms (GPT-NeoX's), which read the centred residual."""
    layer = anatomy.skeleton(model_id)[1].layers[0]
    return any(is_centred(anatomy.module(layer, n)) for n in anatomy.parts(layer).norms)


def centre(x: torch.Tensor, model_id: str, dim: int = -1) -> torch.Tensor:
    """Rows ``[n, d]`` (or columns, ``dim=0``) as the residual's readers see them: a LayerNorm reads the centred
    residual, so a read row and the row minus its mean read it alike, and a write's mean reaches no reader."""
    return x - x.mean(dim, keepdim=True) if centred(model_id) else x


@functools.cache
def layout(model_id: str) -> list[Layer]:
    """Each layer's head geometry and kind, from the skeleton's modules (``anatomy.skeleton``): query and key-value heads
    and the head size (Gemma 4 varies them by layer), whether the value is the raw key; a DeltaNet layer's heads are its
    value heads."""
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
        hq = mix.q_proj.out_features // (hd * (2 if is_gated(mix) and not own else 1))  # Qwen3.5's q_proj: the gate's rows too
        out.append(Layer(hq, mix.k_proj.out_features // hd, hd, getattr(mix, "v_proj", None) is None, kind, prefix, i,
                         gated=is_gated(mix), gate_own=own, qk_silu=bool(getattr(mix, "qk_silu", False)),
                         bilinear=getattr(mix, "qk_bilinear", None) is not None))
    return out


def names(model_id: str) -> dict:
    """The embedding, unembedding and final norm weights' names (``anatomy.top_names``)."""
    return anatomy.top_names(model_id)


def chat_model(model_id: str) -> str:
    """The model whose chat template renders the chat slice (``05_act_corpus.py``): its own, except that a Qwen3 or
    Qwen3.5 base reads its post-trained sibling's transcripts, so the two meet the same text (the bases' own template differs)."""
    return model_id.removesuffix("-Base") if model_id.startswith(("Qwen/Qwen3-", "Qwen/Qwen3.5-")) else model_id


def half_dtype(config) -> torch.dtype:
    """The half dtype a checkpoint is stored in, which GPU passes run it in: bf16 (Qwen3, Gemma 4), fp16 (Pythia,
    trained in fp16, whose bf16-rounded weights move late layers' attention by up to 0.2 in probability), or fp32
    for Daughter (639K params, stored and run in fp32)."""
    if getattr(config, "model_type", None) == "daughter":
        return torch.float32
    dt = getattr(config, "dtype", None)
    dt = getattr(torch, dt) if isinstance(dt, str) else dt
    return dt if dt in (torch.float16, torch.bfloat16) else torch.bfloat16


def embed_rows(model_id: str, E: torch.Tensor) -> torch.Tensor:
    """Token embedding rows ``[n, d]`` (the checkpoint's) as they enter the residual, in fp32: times ``√d`` for Gemma 4 (its
    embedding module scales them), times ``embed_scale`` and through the embedding norm for Olmicro (``anatomy.embed``:
    an RMSNorm of one token's row, so the residual's input is a fixed row per token); else as they are."""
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
    """``{key: tensor}`` in fp32 for the parts ``paths`` (``{key: (path, what)}``) of layer ``lay``."""
    names = {k: anatomy.weight_name(model_id, lay.index, *pw) for k, pw in paths.items()}
    w = tensors(model_id, sorted(set(names.values())))
    return {k: w[n].float().to(dev) for k, n in names.items()}


def norm_scale(model_id: str, lay: Layer, path: str | None, dev="cpu") -> torch.Tensor | None:
    """A norm's scale as it multiplies (``rules.norm_weight``: ``1 + w`` for Qwen3.5's zero-centred norms), from the
    checkpoint, in fp32; ``None`` where the layer has no norm there."""
    if path is None:
        return None
    norm = anatomy.module(anatomy.skeleton(model_id)[1].layers[lay.index], path)
    w = _weights(model_id, lay, {"w": (path, "weight")}, dev)["w"]
    return 1 + w if type(norm).__name__ in ZERO_CENTRED else w


def final_scale(model_id: str, dev="cpu") -> torch.Tensor:
    """The final norm's scale as it multiplies (``1 + w`` where it is zero-centred, Qwen3.5's), in fp32."""
    from neuron_lens.estimator.rules import final_norm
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
    """A Gated DeltaNet's input rows in fp32, from the checkpoint: ``q``, ``k`` ``[Hk·dk, d]`` and ``v`` ``[Hv·dv, d]``,
    each times its channel's convolution summed over the taps (a token held over the convolution's window, the weight
    reads' stand-in for the four positions a channel mixes), and ``b`` (β's rows) and ``a`` (the decay's), ``[Hv, d]``;
    ``taps`` ``[2·Hk·dk + Hv·dv, K]``, each channel's convolution by lag (index 0 the channel's own position)."""
    p = anatomy.layer_parts(model_id, lay.index)
    la = anatomy.module(anatomy.skeleton(model_id)[1].layers[lay.index], p.mixer)
    m, fused = p.mixer, hasattr(la, "in_proj_qkv")  # Qwen3.5's fused projections, or Olmo Hybrid's separate ones
    paths = {"b": (f"{m}.{'in_proj_b' if fused else 'b_proj'}", "weight"), "a": (f"{m}.{'in_proj_a' if fused else 'a_proj'}", "weight")}
    paths |= {"qkv": (f"{m}.in_proj_qkv", "weight")} if fused else {s: (f"{m}.{s}_proj", "weight") for s in "qkv"}
    # one convolution over q, k, v (Qwen3.5), or three in the checkpoint that loading concatenates (Olmo Hybrid, Olmicro)
    split = f"{lay.prefix}{m}.conv1d.weight" not in anatomy.checkpoint_keys(model_id)
    paths |= {f"conv_{s}": (f"{m}.{s}_conv1d", "weight") for s in "qkv"} if split else {"conv": (f"{m}.conv1d", "weight")}
    w = _weights(model_id, lay, paths, dev)
    qkv = w["qkv"] if fused else torch.cat([w["q"], w["k"], w["v"]])
    conv = torch.cat([w[f"conv_{s}"] for s in "qkv"]) if split else w["conv"]
    q, k, v = (qkv * conv.flatten(1).sum(1)[:, None]).split([la.key_dim, la.key_dim, la.value_dim])
    return {"q": q, "k": k, "v": v, "b": w["b"], "a": w["a"], "taps": conv.flatten(1).flip(-1)}


def delta_gates(model_id: str, lay: Layer, dev="cpu") -> dict:
    """A Gated DeltaNet layer's per-head scalar reads of its input, times ``γ_in``, in fp32: ``beta`` ``[Hv, d]``, whose
    rise strengthens the head's write (β = σ(b·x̂)), and ``decay`` ``[Hv, d]``, whose rise makes its memory forget
    faster (the log decay ``−e^{A} softplus(a·x̂ + dt)`` falls)."""
    w = _delta_rows(model_id, lay, dev)
    g1 = norm_scale(model_id, lay, anatomy.layer_parts(model_id, lay.index).n1, dev)
    return {"beta": _scaled_rows(w["b"], g1), "decay": _scaled_rows(w["a"], g1)}


def ov(model_id: str, lay: Layer, dev="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """``(W_V diag(γ_in) [v_heads·hd, d], diag(γ_post) W_O [d, H·hd])`` in fp32 (the first ``centre``d): ``γ_in`` the
    mixer's input norm (none in OLMo 2 and 3), ``γ_post`` the norm on its output (Gemma 4, OLMo), whose scale the LN rule
    holds. A DeltaNet's values are per head, after the convolution's summed taps (``_delta_rows``)."""
    p = anatomy.layer_parts(model_id, lay.index)
    g1 = norm_scale(model_id, lay, p.n1, dev)
    if lay.deltanet:
        Wv = _delta_rows(model_id, lay, dev)["v"]
    elif p.mixer == "attention":  # GPT-NeoX's fused projection
        Wv = _qkv(model_id, lay, dev)["Wv"]
    else:
        Wv = _weights(model_id, lay, {"v": (f"{p.mixer}.{'k_proj' if lay.k_eq_v else 'v_proj'}", "weight")}, dev)["v"]
    Wo = _weights(model_id, lay, {"o": (p.out, "weight")}, dev)["o"]
    gp = norm_scale(model_id, lay, p.post1, dev)
    if gp is not None:
        Wo = gp[:, None] * Wo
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
    """``Wq``, ``Wk`` ``[H·hd, d]`` (times ``γ_in``, ``centre``d; a gated ``q_proj``'s query rows alone), the q/k norm
    scales per head, ``q_norm`` ``[Hq, hd]`` and ``k_norm`` ``[Hkv, hd]`` (``None`` without q/k norms), and the width
    each norm takes its rms over, ``q_width`` and ``k_width`` (the head size, or OLMo's whole projection), in fp32;
    GPT-NeoX's query bias ``bq`` too (the key bias adds the same score to every key of a query, and cancels). A
    DeltaNet's queries and keys are its key heads', after the convolution's summed taps (``_delta_rows``), the queries
    repeated to the value heads that read them, each through an L2 norm (width 1: its derivative is ``r I − r³ x xᵀ``),
    the queries' scale ``dk^-½``."""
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
    if Wq.shape[0] == 2 * lay.q_heads * hd:  # Qwen3.5's gated attention: per head the query rows, then the gate's
        Wq = Wq.view(lay.q_heads, 2 * hd, -1)[:, :hd].reshape(-1, Wq.shape[-1])
    out = {"Wq": _scaled_rows(Wq, g1), "Wk": _scaled_rows(w["k"], g1), "bq": None, "B": B}
    for side, heads in (("q", lay.q_heads), ("k", lay.kv_heads)):
        mod = anatomy.module(anatomy.skeleton(model_id)[1].layers[lay.index], f"{p.mixer}.{side}_norm")
        if mod is None:
            out[f"{side}_norm"] = out[f"{side}_width"] = None
        elif getattr(mod, "weight", None) is None:  # weightless per-head RMSNorm (Sprout k_norm)
            out[f"{side}_norm"] = torch.ones(heads, hd, device=dev)
            out[f"{side}_width"] = hd
        else:
            g = norm_scale(model_id, lay, f"{p.mixer}.{side}_norm", dev)
            out[f"{side}_norm"] = g.view(heads, hd) if g.numel() == heads * hd else g.expand(heads, hd)
            out[f"{side}_width"] = hd if g.ndim == 2 else g.numel()
    return out


def kv_of(lay: Layer, h: int) -> int:
    return h // (lay.q_heads // lay.kv_heads)


def head_id(model_id: str, layer: int, h: int) -> str:
    """A head's ID. Blocks are named by the weights they own and written in capitals, units in lower case (``L8 mlp344
    +``): an attention layer's heads are Q heads (``L20Q17``), sharing KV heads (``KV``, not catalogued); a Gated
    DeltaNet's are V heads (``L21V19``, each with its own value, gate and output), sharing QK heads (``key_head_id``)."""
    return f"L{layer}{'V' if layout(model_id)[layer].deltanet else 'Q'}{h}"


def key_head_id(layer: int, k: int) -> str:
    """A Gated DeltaNet's key head, whose query and key its V heads share: a QK head, holding QK neurons."""
    return f"L{layer}QK{k}"


def expert_id(layer: int, e: int) -> str:
    """An expert is an MLP, holding MLP neurons: ``L24MLP17``."""
    return f"L{layer}MLP{e}"


def head_slices(lay: Layer, h: int) -> tuple[slice, slice]:
    """Head ``h``'s rows of ``W_V`` (its key-value head's, or in a DeltaNet its own) and columns of ``W_O``."""
    v, hd = h if lay.deltanet else kv_of(lay, h), lay.head_dim
    return slice(v * hd, (v + 1) * hd), slice(h * hd, (h + 1) * hd)


def lens_means(model_id: str, r_fit: str | None = None, s_fit: str | None = None, sub: str = "",
               parts=("K_out", "K_mid", "J_out", "J_mid")) -> dict:
    """``K_out``, ``K_mid`` (``[L, d, d_in]``: embeddings, or for the image and audio S-lenses
    ``basis`` directions, to each layer's output and MLP input), ``J_out`` (``[L − 1, d, d]``, each
    layer's output below the last) and ``J_mid`` (``[L, d, d]``). From the fit files when given and present, else from
    the Hub, from the model's home (``homes``: the penultimate R-lens of record; an error until its lenses are there); ``sub``: ""
    (text), "image/" or "audio/" (released media lenses)."""
    fit = {"K": s_fit, "J": r_fit}
    out = {}
    for lens in ("K", "J"):  # each lens from its fit when given and present
        want = [k for k in parts if k[0] == lens]
        if want and fit[lens] and (FITS / f"{fit[lens]}.pt").exists():
            from neuron_lens.estimator.lenses import load_fits, means
            metas, acc = load_fits([FITS / f"{fit[lens]}.pt"], "S" if lens == "K" else "R", model_id)
            out |= {k: means(acc, metas[0], k[2:]) for k in want}
            del acc
    from huggingface_hub import hf_hub_download
    files = {"K_out": "s-lens/out.pt", "K_mid": "s-lens/mid.pt", "J_out": "r-lens/lens.pt", "J_mid": "r-lens/mid.pt",
             "J_in": "r-lens/in.pt", "J_attn": "r-lens/attn.pt"}
    n = text_config(model_id).num_hidden_layers
    for k in (k for k in parts if k not in out):
        x = torch.load(hf_hub_download(homes(model_id)[0], f"{stem(model_id)}/{sub}{files[k]}"),
                       weights_only=True, map_location="cpu", mmap=True)
        m = x["K" if k.startswith("K") else "J"]
        cnt = n if (k != "J_out" or is_bar(model_id) or is_daughter(model_id)) else n - 1
        out[k] = torch.stack([m[l].float() for l in range(min(cnt, len(m)))])
        if "basis" in x:
            out["basis"] = x["basis"].float()
    return out


def counts_path(model_id: str):
    """``03_token_counts.py``'s output for this model's tokenizer."""
    return DATA / f"token_counts-{stem(model_id)}.pt"


EAGER_FP32 = "eager_fp32"


def _eager_fp32(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Eager attention with its scores and softmax in fp32, returning the weights: HF's eager attention forms q·k in
    the model's dtype, which fp16 overflows on Pythia (its loss turns NaN)."""
    g = query.shape[1] // key.shape[1]
    if g > 1:
        key, value = key.repeat_interleave(g, 1), value.repeat_interleave(g, 1)
    w = torch.matmul(query.float(), key.float().transpose(2, 3)) * scaling
    if attention_mask is not None:
        m = attention_mask[:, :, :, :key.shape[-2]]
        w = w.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else w + m.float()
    w = torch.softmax(w, dim=-1)
    return torch.matmul(w, value.float()).to(query.dtype).transpose(1, 2).contiguous(), w.to(query.dtype)


@functools.cache
def _register_eager_fp32() -> None:
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, eager_mask
    AttentionInterface.register(EAGER_FP32, _eager_fp32)
    AttentionMaskInterface.register(EAGER_FP32, eager_mask)


def attn_implementation(dtype: torch.dtype) -> str:
    """Eager attention (for its patterns): HF's, or for fp16 its scores in fp32 (``_eager_fp32``)."""
    if dtype != torch.float16:
        return "eager"
    _register_eager_fp32()
    return EAGER_FP32


def load_model(model_id: str, dev: str, eager: bool = True, revision: str | None = None):
    """``(lm, stack)``: the model in its half dtype (``half_dtype``; eager attention, for its patterns) and its decoder
    stack; ``revision``, a training checkpoint (Pythia's ``step<N>``)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    from neuron_lens.estimator.transport import decoder_stack
    dt = half_dtype(AutoConfig.from_pretrained(model_id))
    kw = {"attn_implementation": attn_implementation(dt)} if eager else {}
    lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt, revision=revision, **kw).to(dev).eval().requires_grad_(False)
    return lm, decoder_stack(lm)


def logits(lm, hidden: torch.Tensor) -> torch.Tensor:
    """Final logits in fp32 from the stack's last (normed) hidden state, with Gemma's softcap."""
    x = lm.get_output_embeddings()(hidden).float()
    cap = getattr(lm.config.get_text_config(), "final_logit_softcapping", None)
    return torch.tanh(x / cap) * cap if cap else x


from neuron_lens.models.plans import (  # noqa: E402,F401
    OLMO_3, OLMO_HYBRID, PLANS, ROLES, Plan,
    bands, depth_bands, ov_reads, plan, qk_reads, sibling, write_depth,
)

# ---------------------------------------------------------------- the pipeline's Gemma path

def groups(model_id: str) -> list[int]:
    """Query heads per key-value head, per layer."""
    return [x.q_heads // x.kv_heads for x in layout(model_id)]


def padded(model_id: str) -> tuple[int, int]:
    """``(key-value heads, head size)``, the largest over layers (a head's value, query or key size): per-layer
    statistics are kept in buffers this size, each layer in its leading block (Gemma 4: 8 heads of 256, or 1 of 512)."""
    lay = layout(model_id)
    return max(x.kv_heads for x in lay), max(max(x.head_dim, x.kd) for x in lay)


def max_heads(model_id: str) -> int:
    """The most heads a layer has (Qwen3.5's DeltaNet layers have twice its attention layers'): the stages keep heads in
    ``[layers, max_heads]`` grids, each layer's in its leading entries, and head ``h`` of layer ``l`` is
    ``l · max_heads + h`` among them; the tables list the heads that exist (``head_grid``)."""
    return max(x.q_heads for x in layout(model_id))


def head_grid(model_id: str) -> torch.Tensor:
    """``[layers, max_heads]``: True where the head exists."""
    return torch.arange(max_heads(model_id))[None] < torch.tensor([x.q_heads for x in layout(model_id)])[:, None]


def attn_norm(layer):
    """The norm between a decoder layer's attention output and the residual (Gemma 4's and OLMo's post-attention
    norm), or ``None`` where the heads write the residual directly (Qwen3)."""
    return anatomy.module(layer, anatomy.parts(layer).post1)


def mlp_norm(layer):
    """The norm between a decoder layer's MLP output and the residual (Gemma 4's and OLMo's post-feedforward
    norm), or ``None`` where the neurons write the residual directly (Qwen3)."""
    return anatomy.module(layer, anatomy.parts(layer).post2)


def _scale(norm, x: torch.Tensor) -> torch.Tensor | None:
    return None if norm is None else torch.rsqrt(x.float().pow(2).mean(-1) + norm_eps(norm))


def head_write_lens(model_id: str, side: str, fit: str | None) -> torch.Tensor:
    """Per layer, the lens (``side`` ``R`` or ``S``) at the point the layer's heads write: for BAR models, ``R_attn``
    (where the attention branch enters the cell partial) on the R-side and ``S_mid`` on the S-side; for a parallel
    block, ``out``; otherwise ``mid``."""
    if is_bar(model_id) and side == "R":
        return lens(model_id, "R_attn", fit)
    if not parallel(model_id):
        return lens(model_id, f"{side}_mid", fit)
    out = lens(model_id, f"{side}_out", fit)
    return torch.cat([out, torch.eye(out.shape[-1])[None]]) if side == "R" else out


def attn_in_lens(model_id: str, side: str, fit: str | None) -> torch.Tensor:
    """Per layer, the lens at the mixer's input: for BAR models' R-lens, ``R_in[l]`` (``attn_router`` output);
    else ``{side}_out[l - 1]`` for ``l > 0`` (index ``l`` returns the lens at layer ``l``'s mixer input when ``l > 0``,
    or identity at ``l = 0``)."""
    if is_bar(model_id) and side == "R":
        return lens(model_id, "R_in", fit)
    out = lens(model_id, f"{side}_out", fit)
    eye = torch.eye(out.shape[-1], dtype=out.dtype)[None]
    return torch.cat([eye, out[:text_config(model_id).num_hidden_layers - 1]])


def head_write(layer) -> torch.Tensor:
    """``[d, H·hd]``: a decoder layer's ``W_O`` as its heads' outputs reach the residual, in fp32:
    times the norm weight where a norm follows the attention (its scale per position: ``attn_scale``)."""
    p = anatomy.parts(layer)
    w = anatomy.module(layer, p.out).weight.float()
    if any(is_centred(anatomy.module(layer, n)) for n in p.norms):  # a write's mean reaches no reader (``centre``)
        w = w - w.mean(0)
    norm = attn_norm(layer)
    return w if norm is None else norm.weight.float()[:, None] * w


def attn_scale(layer, attn_out: torch.Tensor) -> torch.Tensor | None:
    """``[B, T]``: the scale of the norm after the attention at each position (held constant, the LN
    rule), from the attention output; ``None`` where no norm follows it."""
    return _scale(attn_norm(layer), attn_out)


def mlp_write(layer) -> torch.Tensor:
    """``[d, f]``: a decoder layer's ``W_down`` as its neurons' outputs reach the residual, in fp32:
    times the norm weight where a norm follows the MLP (its scale per position: ``mlp_scale``)."""
    p = anatomy.parts(layer)
    w = anatomy.module(layer, p.down).weight.float()
    if any(is_centred(anatomy.module(layer, n)) for n in p.norms):
        w = w - w.mean(0)
    norm = mlp_norm(layer)
    return w if norm is None else norm.weight.float()[:, None] * w


def mlp_scale(layer, mlp_out: torch.Tensor) -> torch.Tensor | None:
    """``[B, T]``: the scale of the norm after the MLP at each position, from the MLP's output; ``None``
    where no norm follows it."""
    return _scale(mlp_norm(layer), mlp_out)


def layer_scale(layer) -> float:
    """What multiplies a decoder layer's whole output (Gemma 4's ``layer_scalar``; 1 otherwise)."""
    s = anatomy.module(layer, anatomy.parts(layer).scalar)
    return 1.0 if s is None else float(s)


def mid_norm(layer):
    """The norm that feeds a decoder layer's MLP, or ``None`` where the MLP reads the residual itself (OLMo 2 and 3).
    To see the residual the ``mid`` lens targets read, hook ``mid_point``."""
    return anatomy.module(layer, anatomy.parts(layer).n2)


def mid_point(layer):
    """The module whose input is the residual a decoder layer's MLP reads (``anatomy.mlp_reads``)."""
    return anatomy.mlp_reads(layer)


def mlp_output(layer):
    """``(module, scalar)``: the module whose output is the layer's MLP write, and what multiplies it on
    the way to the residual (Gemma 4's ``layer_scalar``; ``None``), ``anatomy.mlp_writes``."""
    return anatomy.mlp_writes(layer)


def bos(tok) -> list[int]:
    """``[bos]`` if the tokenizer starts every document with it (Gemma), else ``[]`` (Qwen3)."""
    return [tok.bos_token_id] if tok.bos_token_id is not None and tok("a")["input_ids"][0] == tok.bos_token_id else []


def chat_open(model_id: str, tok) -> int:
    """The token a chat transcript opens with: Qwen3's ``<|im_start|>``; for Daughter, ``~`` (poem start); for a model
    without a chat template, the first token of ``05_act_corpus.py``'s plain ``User:`` turns."""
    if is_daughter(model_id):
        return tok.convert_tokens_to_ids("~")
    if tok.chat_template:
        if "<|im_start|>" in tok.get_vocab():
            return tok.convert_tokens_to_ids("<|im_start|>")
        out = tok.apply_chat_template([{"role": "user", "content": "a"}], tokenize=True)
        ids = out["input_ids"] if hasattr(out, "keys") else out
        return ids[1] if tok.bos_token_id is not None and ids[0] == tok.bos_token_id else ids[0]
    return tok("User:", add_special_tokens=False)["input_ids"][0]


def inv_freq(stack, model_id: str):
    """RoPE's angle per position: one tensor (Qwen3), one per layer type (Gemma 4, OLMo 3), or ``None`` where no layer
    rotates (Olmo Hybrid's attention)."""
    rot = getattr(stack, "rotary_emb", None)
    if rot is None:
        return None
    kinds = {x.kind for x in layout(model_id)}
    if all(hasattr(rot, f"{t}_inv_freq") for t in kinds):
        return {t: getattr(rot, f"{t}_inv_freq").float().cpu() for t in kinds}
    return rot.inv_freq.float().cpu()


def layer_inv_freq(freqs, model_id: str, layer: int) -> torch.Tensor | None:
    """A layer's RoPE angles, or ``None`` where it rotates nothing (a DeltaNet; Olmo Hybrid's attention)."""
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


def cap(model_id: str, logits: torch.Tensor) -> torch.Tensor:
    """The final softcap on logits (Gemma: ``30 · tanh(x / 30)``); unchanged for Qwen3."""
    c = getattr(text_config(model_id), "final_logit_softcapping", None)
    return (torch.tanh(logits.float() / c) * c).to(logits.dtype) if c else logits


def lens(model_id: str, kind: str, fit: str | None):
    """A lens mean by layer, indexable by layer: ``kind`` ``R_out``, ``R_mid``, ``R_in``, ``R_attn``, ``S_out`` or
    ``S_mid``, from the fit ``data/fits/<fit>.pt`` or, for ``home``/``None``, the Hub's lens of record (``lens_means``)."""
    lens_kind = {"R_out": "J_out", "R_mid": "J_mid", "R_in": "J_in", "R_attn": "J_attn",
                 "S_out": "K_out", "S_mid": "K_mid"}[kind]
    if fit and fit != "home":
        from neuron_lens.estimator.lenses import load_fits, means
        metas, acc = load_fits([FITS / f"{fit}.pt"], kind[0], model_id)
        return means(acc, metas[0], kind[2:])
    return lens_means(model_id, *((fit, None) if kind[0] == "R" else (None, fit)), parts=(lens_kind,))[lens_kind]


def fits(model_id: str) -> tuple[str, str]:
    """``(R fit, S fit)`` of record: each lens's DCLM fit file in ``data/fits/`` (``02_fit.py``; the R-lens's ends at
    the penultimate layer, ``L<n−1>``, or ``L<n>`` for BAR models whose readout router reads every cell), else, where
    it is not on this machine, the lens of record on the Hub (``home``: ``lens_means``), each lens on its own (a box
    that refits one lens reads the other from the Hub). ``NEURON_LENS_FITS`` (``<R fit>,<S fit>``, either ``home`` or
    a fit's stem) sets them instead, to run a stage with other lenses."""
    if os.environ.get("NEURON_LENS_FITS"):
        return tuple(os.environ["NEURON_LENS_FITS"].split(","))
    n = text_config(model_id).num_hidden_layers
    corp = lens_corpus(model_id)
    r_layers = n if (is_bar(model_id) or (is_daughter(model_id) and (FITS / f"r-{stem(model_id)}-L{n}-{corp}.pt").exists())) else n - 1
    names = (f"r-{stem(model_id)}-L{r_layers}-{corp}", f"s-{stem(model_id)}-L{n}-{corp}")
    return tuple(x if (FITS / f"{x}.pt").exists() else "home" for x in names)


if __name__ == "__main__":
    write_depth()
