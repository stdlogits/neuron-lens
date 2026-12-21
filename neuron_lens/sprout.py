"""Sprout (``stdlogits/sprout``): a paired-initialization suite of 853M dense hybrid base models built as interpretability
organisms, three variants that differ only in how their softmax attention is gated (GA, DGA, TGA), each trained to 25×
and 50× tokens. The checkpoints are native PyTorch snapshots; this module is the model they describe, in the form the
rest of the package reads (a decoder stack of layers with ``input_layernorm``, a mixer, ``post_attention_layernorm`` and
an MLP), and ``from_native`` loads a snapshot into it.

What Sprout has that no other family here has is **Block AttnRes** (Kimi's Block Attention Residuals, single-head) in
place of the residual stream. The layers form cells of ``routing_block_size`` (four); each cell keeps a running sum of
its own branch outputs, its ``partial``, and when the cell ends that sum joins a bank of sources, which starts with the
token embedding. Every sublayer but the first reads its bank through a router of its own: a softmax over the sources,
scored by a learned query against each source's RMS-normed value plus a per-source bias, mixing the raw values. The
attention read of a cell's first layer sees the bank alone; every other read also sees the cell's partial (the MLP's,
after its own layer's attention has written). The readout router reads the final bank, and the final norm and the
untied head read that. So a sublayer reads a point of its own (its routed read) and writes another (its cell's partial,
which later reads take up through their routers): read points and write points are different places, where a residual
model has one stream for both. ``ROUTES`` names them.

Each branch output is scaled by ``sqrt(2 / L)`` times a learned amplitude; ``from_native`` folds both into the output
projections (``o_proj``, ``down_proj``), so a mixer's or MLP's output is what it writes.

- **Gated DeltaNet** (three layers of each four): separate q, k, v projections, each through its own causal depthwise
  convolution and SiLU (concatenated here into one ``conv1d``, the same map), L2-normed q and k, scalar decay, update
  step ``β = 2σ(b)`` (eigenvalues down to −1), a per-head output RMSNorm and an output gate ``σ(W_up W_down x + c)``
  through a rank-``head_dim`` bottleneck with a bias.
- **Softmax attention** (the fourth layer of each cell): NoPE, grouped queries, a per-head query RMSNorm whose gain is
  per head and channel, a gainless key RMSNorm, and an output gate ``σ(W_g x)`` (``attn_gate``). The variants add SiLU
  before the norms: on the keys (DGA, ``key_silu``) or on queries and keys (TGA, ``qk_silu``), which gives both a
  privileged basis: a channel's logit term is ``q̂_c k̂_c``, the two Q heads of a KV group reading the same key channel.
- **Dense SwiGLU MLPs** and untied GPT-NeoX embeddings.
"""
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, GenerationMixin, PreTrainedModel
from transformers.configuration_utils import PreTrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.olmo_hybrid.modeling_olmo_hybrid import (  # noqa: F401 (rules._hf finds them here)
    apply_rotary_pos_emb,
    eager_attention_forward,
    torch_chunk_gated_delta_rule,
)

try:  # CUDA only
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
except (ImportError, OSError):
    chunk_gated_delta_rule = None

REPO = "stdlogits/sprout"
CHECKPOINTS = {  # name: (variant directory, run tag); the 50× final snapshot of each
    "sprout-ga-50x": ("sprout-ga", "micro-D-s1-50x.pt.28370"),
    "sprout-dga-50x": ("sprout-dga", "micro-Ds-s1-50x.pt.28370"),
    "sprout-tga-50x": ("sprout-tga", "micro-DS-s1-50x.pt.28370"),
}


@strict
class SproutConfig(PreTrainedConfig):
    model_type = "sprout"

    vocab_size: int = 50304
    hidden_size: int = 1536
    intermediate_size: int = 6656
    num_hidden_layers: int = 16
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    head_dim: int = 256
    linear_num_heads: int = 16
    linear_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    routing_block_size: int = 4
    qk_silu: bool = False
    key_silu: bool = False
    rms_norm_eps: float = 1e-6
    layer_types: list[str] | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 4096
    tie_word_embeddings: bool = False
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = 0

    def __post_init__(self, **kwargs):
        if self.layer_types is None:  # GDN in three layers of each cell, softmax attention in the fourth
            b = self.routing_block_size
            self.layer_types = ["full_attention" if i % b == b - 1 else "linear_attention"
                                for i in range(self.num_hidden_layers)]
        super().__post_init__(**kwargs)

    def convert_rope_params_to_dict(self, **kwargs):  # no RoPE
        return kwargs


class RMSNorm(nn.Module):
    """``w · x · rsqrt(mean x² + eps)`` in fp32 over the last dim; ``weight=False`` for a gainless one (the keys'). A
    2-D ``shape`` (heads, head_dim) gives each head and channel its own gain (the queries')."""

    def __init__(self, shape, eps: float, weight: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(shape)) if weight else None
        self.variance_epsilon = eps

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return (y if self.weight is None else y * self.weight.float()).to(x.dtype)


class Router(nn.Module):
    """One routing site: ``Σ_i softmax_i(ℓ) v_i`` with ``ℓ_i = (q · v_i) rsqrt(mean v_i² + eps) + b_i``."""

    def __init__(self, dim: int, n_sources: int, eps: float):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.zeros(n_sources))
        self.eps = eps

    def weights(self, sources: list[torch.Tensor]) -> torch.Tensor:
        """The softmax over the sources, ``[n, *rows]``, fp32."""
        if len(sources) != self.bias.shape[0]:
            raise ValueError(f"router reads {self.bias.shape[0]} sources, got {len(sources)}")
        v = torch.stack(sources).float()
        logits = (v * self.query.float()).sum(-1) * torch.rsqrt(v.square().mean(-1) + self.eps)
        return (logits + self.bias.float().view(-1, *[1] * (v.dim() - 2))).softmax(0)

    def forward(self, sources: list[torch.Tensor]) -> torch.Tensor:
        w = self.weights(sources)
        return sum(wi[..., None].to(s.dtype) * s for wi, s in zip(w, sources))


class SproutMLP(nn.Module):
    def __init__(self, config: SproutConfig):
        super().__init__()
        d, f = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(d, f, bias=False)
        self.up_proj = nn.Linear(d, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class SproutAttention(nn.Module):
    """NoPE grouped-query softmax attention with SiLU before the q/k norms where the variant has it and an output gate."""

    def __init__(self, config: SproutConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = hd = config.head_dim
        self.num_heads, self.num_key_value_heads = config.num_attention_heads, config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = hd ** -0.5
        self.attention_dropout = 0.0
        self.is_causal = True
        d, hq, hk = config.hidden_size, self.num_heads * hd, self.num_key_value_heads * hd
        self.q_proj = nn.Linear(d, hq, bias=False)
        self.k_proj = nn.Linear(d, hk, bias=False)
        self.v_proj = nn.Linear(d, hk, bias=False)
        self.o_proj = nn.Linear(hq, d, bias=False)
        self.attn_gate = nn.Linear(d, hq, bias=False)
        self.q_norm = RMSNorm((self.num_heads, hd), config.rms_norm_eps)
        self.k_norm = RMSNorm(hd, config.rms_norm_eps, weight=False)
        self.q_silu = config.qk_silu
        self.k_silu = config.qk_silu or config.key_silu

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        """Causal (``attention_mask``, an additive ``[1, 1, T, T]`` causal mask, is for ``rules``' eager attention)."""
        B, T, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(B, T, self.num_key_value_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(B, T, self.num_key_value_heads, self.head_dim)
        if self.q_silu:
            q = F.silu(q.float()).to(q.dtype)
        if self.k_silu:
            k = F.silu(k.float()).to(k.dtype)
        q, k = self.q_norm(q).transpose(1, 2), self.k_norm(k).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), is_causal=True, scale=self.scaling,
                                           enable_gqa=self.num_key_value_groups > 1)
        o = o.transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(o * torch.sigmoid(self.attn_gate(hidden_states).float()).to(o.dtype)), None


class SproutGatedDeltaNet(nn.Module):
    """Gated DeltaNet with ``β = 2σ(b)``, a per-head output RMSNorm and a low-rank biased sigmoid output gate."""

    def __init__(self, config: SproutConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        H, hd, d = config.linear_num_heads, config.linear_head_dim, config.hidden_size
        self.num_k_heads = self.num_v_heads = H
        self.head_k_dim = self.head_v_dim = hd
        self.key_dim = self.value_dim = H * hd
        self.conv_dim = 3 * H * hd
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.activation = "silu"
        self.allow_neg_eigval = True
        self.q_proj = nn.Linear(d, H * hd, bias=False)
        self.k_proj = nn.Linear(d, H * hd, bias=False)
        self.v_proj = nn.Linear(d, H * hd, bias=False)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, self.conv_kernel_size, groups=self.conv_dim, bias=False)
        self.a_proj = nn.Linear(d, H, bias=False)
        self.b_proj = nn.Linear(d, H, bias=False)
        self.A_log = nn.Parameter(torch.zeros(H))
        self.dt_bias = nn.Parameter(torch.zeros(H))
        self.gate_down = nn.Linear(d, hd, bias=False)
        self.gate_up = nn.Linear(hd, H * hd, bias=True)
        self.o_norm = RMSNorm(hd, config.rms_norm_eps)
        self.o_proj = nn.Linear(H * hd, d, bias=False)

    def forward(self, hidden_states, **kwargs):
        B, T, _ = hidden_states.shape
        H, hd, K = self.num_v_heads, self.head_v_dim, self.conv_kernel_size
        mixed = torch.cat((self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)), -1)
        mixed = F.silu(F.conv1d(F.pad(mixed.transpose(1, 2), (K - 1, 0)), self.conv1d.weight, groups=self.conv_dim))
        q, k, v = mixed.transpose(1, 2).reshape(B, T, 3, H, hd).unbind(2)
        beta = 2 * torch.sigmoid(self.b_proj(hidden_states).float())
        g = -self.A_log.float().exp() * F.softplus(self.a_proj(hidden_states).float() + self.dt_bias.float())
        if hidden_states.is_cuda and chunk_gated_delta_rule is not None:
            o, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta.to(q.dtype), use_qk_l2norm_in_kernel=True)
        else:
            o, _ = torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
        gate = torch.sigmoid(self.gate_up(self.gate_down(hidden_states)).float()).view(B, T, H, hd)
        y = self.o_norm(o.float()) * gate
        return self.o_proj(y.reshape(B, T, -1).to(hidden_states.dtype))


class SproutDecoderLayer(nn.Module):
    """A layer's parts: ``input_layernorm`` and the mixer, ``post_attention_layernorm`` and the MLP, and the two
    routers that read the bank for them (layer 0's mixer reads the token embedding, with no router).
    ``SproutModel.top`` wires them; a layer has no forward of its own, since it reads a bank, not a stream."""

    def __init__(self, config: SproutConfig, layer_idx: int, n_attn: int | None, n_mlp: int):
        super().__init__()
        self.layer_idx = layer_idx
        if config.layer_types[layer_idx] == "linear_attention":
            self.linear_attn = SproutGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = SproutAttention(config, layer_idx)
        self.mlp = SproutMLP(config)
        d, eps = config.hidden_size, config.rms_norm_eps
        self.input_layernorm = RMSNorm(d, eps)
        self.post_attention_layernorm = RMSNorm(d, eps)
        if n_attn is not None:
            self.attn_router = Router(d, n_attn, eps)
        self.mlp_router = Router(d, n_mlp, eps)

    def mix(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The mixer's write for its routed read ``x``."""
        x = self.input_layernorm(x)
        return self.linear_attn(x) if hasattr(self, "linear_attn") else self.self_attn(x, attention_mask=mask)[0]


def route_sizes(config: SproutConfig) -> list[tuple[int | None, int]]:
    """Each layer's ``(attention router's sources, MLP router's sources)``: the bank (the token embedding and the cells
    finished before) and, past a cell's opening read, its partial; layer 0's mixer reads the token embedding alone."""
    b = config.routing_block_size
    out = []
    for i in range(config.num_hidden_layers):
        cell, opens = divmod(i, b)[0], i % b == 0
        bank = 1 + cell
        out.append((None if i == 0 else bank + (0 if opens else 1), bank + 1))
    return out


def readout_sources(config: SproutConfig) -> int:
    return 1 + -(-config.num_hidden_layers // config.routing_block_size)


class SproutPreTrainedModel(PreTrainedModel):
    config: SproutConfig
    config_class = SproutConfig
    base_model_prefix = "model"
    _no_split_modules = ["SproutDecoderLayer"]

    def _init_weights(self, module):
        std = 0.02
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(0, std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(0, 1.0)


class SproutModel(SproutPreTrainedModel):
    """The decoder stack. ``points``, if set, is called as ``points(name, tensor)`` at each named place of the forward
    (``ROUTES``: ``"token"``, ``"L{i}.attn.read"``, ``"L{i}.attn.write"``, ``"L{i}.mlp.read"``, ``"L{i}.mlp.write"``,
    ``"top"``), and a tensor it returns replaces the value there: hooks for reading the bank and for the tests'
    brute-force Jacobians."""

    def __init__(self, config: SproutConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([SproutDecoderLayer(config, i, *n) for i, n in enumerate(route_sizes(config))])
        self.readout_router = Router(config.hidden_size, readout_sources(config), config.rms_norm_eps)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = None
        self.points = None
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def _at(self, name, x):
        if self.points is None:
            return x
        y = self.points(name, x)
        return x if y is None else y

    def top(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """The readout router's read of the final bank (what the final norm reads). A stack cut short (the R-lens's
        penultimate fit) ends with its last cell's partial as that cell's source, however far it got."""
        b, T = self.config.routing_block_size, inputs_embeds.shape[-2]
        mask = torch.full((T, T), float("-inf"), device=inputs_embeds.device).triu(1)[None, None].to(inputs_embeds.dtype)
        bank = [self._at("token", inputs_embeds)]
        partial = None
        for i, layer in enumerate(self.layers):
            opens = i % b == 0
            if opens and partial is not None:
                bank.append(partial)
                partial = None
            x = bank[0] if i == 0 else layer.attn_router(bank if opens else bank + [partial])
            x = self._at(f"L{i}.attn.read", x)
            a = layer.mix(x, mask)
            partial = self._at(f"L{i}.attn.write", a if partial is None else partial + a)
            x = self._at(f"L{i}.mlp.read", layer.mlp_router(bank + [partial]))
            partial = self._at(f"L{i}.mlp.write", partial + layer.mlp(layer.post_attention_layernorm(x)))
        bank.append(partial)
        return self._at("top", self.readout_router(bank))

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs) -> BaseModelOutputWithPast:
        """Causal and right-padded (``corpus.batch``): the mask is not needed."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(self.top(inputs_embeds)))


class SproutForCausalLM(SproutPreTrainedModel, GenerationMixin):
    def __init__(self, config: SproutConfig):
        super().__init__(config)
        self.model = SproutModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None, **kwargs):
        out = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds)
        logits = self.lm_head(out.last_hidden_state)
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels,
                                                                vocab_size=self.config.vocab_size, **kwargs)
        return CausalLMOutputWithPast(loss=loss, logits=logits)


def routes(config: SproutConfig) -> list[str]:
    """The named places of the forward in order (``SproutModel.points``)."""
    names = ["token"]
    for i in range(config.num_hidden_layers):
        names += [f"L{i}.attn.read", f"L{i}.attn.write", f"L{i}.mlp.read", f"L{i}.mlp.write"]
    return names + ["top"]


# ------------------------------------------------------------------------------- native checkpoints

def native_config(args: dict) -> SproutConfig:
    """The config a snapshot's saved arguments describe (a non-recurrent dense condition: ``D`` with or without ``s`` or
    ``S``)."""
    cond = args["condition"]
    if set(cond) - set("DsS") or "D" not in cond:
        raise ValueError(f"condition {cond!r}: only Sprout's dense, non-recurrent conditions (D, Ds, DS) load")
    return SproutConfig(vocab_size=args["vocab_size"], hidden_size=args["dim"],
                        intermediate_size=args["experts_per_token"] * args["expert_intermediate"],
                        num_hidden_layers=args["layers"], num_attention_heads=args["heads"],
                        num_key_value_heads=args["kv_heads"], head_dim=args["head_dim"],
                        linear_num_heads=args["gdn_heads"], linear_head_dim=args["gdn_head_dim"],
                        linear_conv_kernel_dim=args["gdn_conv_size"], qk_silu="S" in cond, key_silu="s" in cond,
                        max_position_embeddings=args["seq_len"])


def native_state(state: dict, config: SproutConfig) -> dict:
    """A snapshot's tensors under this module's names, the branch scales folded into the output projections."""
    out = {"model.embed_tokens.weight": state["embed_tokens.weight"], "lm_head.weight": state["lm_head.weight"],
           "model.norm.weight": state["final_norm.weight"],
           "model.readout_router.query": state["readout_router.query"],
           "model.readout_router.bias": state["readout_router.bias"]}
    attn_layers = [i for i, t in enumerate(config.layer_types) if t == "full_attention"]
    for j, i in enumerate(attn_layers):
        out[f"model.layers.{i}.self_attn.attn_gate.weight"] = state[f"attention_gates.{j}.weight"]
    branch = math.sqrt(2.0 / config.num_hidden_layers)  # Sprout's branch scale, before its learned amplitudes
    for i, t in enumerate(config.layer_types):
        src, dst = f"blocks.{i}.", f"model.layers.{i}."
        rename = {"attn_norm.weight": "input_layernorm.weight",
                  "mlp_norm.weight": "post_attention_layernorm.weight", "mlp_router.query": "mlp_router.query",
                  "mlp_router.bias": "mlp_router.bias", **{f"mlp.{p}_proj.weight": f"mlp.{p}_proj.weight"
                                                           for p in ("gate", "up", "down")}}
        if i > 0:
            rename |= {"attn_router.query": "attn_router.query", "attn_router.bias": "attn_router.bias"}
        if t == "linear_attention":
            rename |= {f"attn.{p}": f"linear_attn.{p}" for p in (
                "q_proj.weight", "k_proj.weight", "v_proj.weight", "a_proj.weight", "b_proj.weight", "A_log", "dt_bias",
                "o_proj.weight")}
            rename |= {"attn.output_gate_down.weight": "linear_attn.gate_down.weight",
                       "attn.output_gate_up.weight": "linear_attn.gate_up.weight",
                       "attn.output_gate_up.bias": "linear_attn.gate_up.bias",
                       "attn.output_norm": "linear_attn.o_norm.weight"}
            out[dst + "linear_attn.conv1d.weight"] = torch.cat([state[src + f"attn.{s}_conv.weight"] for s in "qkv"])
        else:
            rename |= {f"attn.{p}_proj.weight": f"self_attn.{p}_proj.weight" for p in "qkvo"}
            rename |= {"attn.q_norm.weight": "self_attn.q_norm.weight"}
        for a, b in rename.items():
            out[dst + b] = state[src + a]
        mixer = "linear_attn" if t == "linear_attention" else "self_attn"
        out[dst + f"{mixer}.o_proj.weight"] = out[dst + f"{mixer}.o_proj.weight"] * (branch * state[src + "attn_scale"])
        out[dst + "mlp.down_proj.weight"] = out[dst + "mlp.down_proj.weight"] * (branch * state[src + "mlp_scale"])
    return out


def native_path(name: str) -> str:
    """A released snapshot's local path (fetched from the Hub on first use)."""
    from huggingface_hub import hf_hub_download
    folder, tag = CHECKPOINTS[name]
    return hf_hub_download(REPO, f"{folder}/runs/{tag}")


def from_native(path: str | Path, dtype=torch.float32, device="cpu") -> SproutForCausalLM:
    """A native snapshot (a path, or a ``CHECKPOINTS`` name) as ``SproutForCausalLM``, in eval mode. The snapshot's
    optimizer state stays unread (``mmap``)."""
    if str(path) in CHECKPOINTS:
        path = native_path(str(path))
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = native_config(payload["args"])
    with torch.device("meta"):
        model = SproutForCausalLM(config)
    state = native_state(payload["state"], config)
    missing = set(model.state_dict()) - set(state)
    if missing:
        raise KeyError(f"{path}: no tensors for {sorted(missing)[:5]}")
    model.load_state_dict(state, assign=True, strict=True)
    return model.to(device=device, dtype=dtype).eval().requires_grad_(False)


AutoConfig.register("sprout", SproutConfig, exist_ok=True)
AutoModel.register(SproutConfig, SproutModel, exist_ok=True)
AutoModelForCausalLM.register(SproutConfig, SproutForCausalLM, exist_ok=True)
