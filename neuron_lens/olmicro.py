"""Olmicro (AI2's suite of five hybrid base models, 275M to 2.7B, one data mix and recipe, every training checkpoint a
branch of its Hub repo) in the transformers this repo runs. Its checkpoints ship their own modeling code, pinned to
transformers 5.12-5.15 (it fails to import on later ones); this is the same model, built from transformers' Olmo
Hybrid parts, its Gated DeltaNet and its MLP unchanged, with what Olmicro changes:

- **peri-norm:** each sublayer has a norm on its input and one on its output (``input_layernorm``,
  ``post_attention_layernorm``; ``ffn_layernorm``, ``post_feedforward_layernorm``), Gemma 4's sandwich without the layer
  scalar, in every layer (Olmo Hybrid's DeltaNet layers are pre-norm, its attention layers norm only the outputs);
- **embeddings** enter the residual times ``embed_scale`` and through an RMSNorm, ``embed_norm``: a function of the token
  alone, so each token's residual input is a fixed row (``anatomy.embed``, ``arch.embed_rows``);
- **attention** has per-head q/k norms, no RoPE, and an output gate ``σ(W_g x)`` from its own projection, ``attn_gate``
  (Qwen3.5's comes from ``q_proj``'s rows): every layer, attention or DeltaNet, has attention neurons.

The checkpoint keeps the DeltaNet's convolution as three, ``q_conv1d``, ``k_conv1d`` and ``v_conv1d``; loading concatenates
them into Olmo Hybrid's one depthwise ``conv1d`` (the same map: channels don't mix), as transformers does for Olmo Hybrid,
whose checkpoints keep three too. Importing ``neuron_lens`` registers the config, the models and that conversion with
transformers, so ``from_pretrained("allenai/olmicro-…")`` builds this code rather than the checkpoint's own. Checked
against the checkpoint's code: logits agree on the released weights (design.md, Olmicro).
"""
import math

import torch
from huggingface_hub.dataclasses import strict
from torch import nn
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, GenerationMixin
from transformers.cache_utils import Cache, DynamicCache
from transformers.configuration_utils import PreTrainedConfig
from transformers.conversion_mapping import Concatenate, WeightConverter, register_checkpoint_conversion_mapping
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import RopeParameters
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.models.olmo_hybrid.modeling_olmo_hybrid import (  # noqa: F401 (apply_rotary_pos_emb: rules._hf)
    OlmoHybridGatedDeltaNet,
    OlmoHybridMLP,
    OlmoHybridPreTrainedModel,
    OlmoHybridRMSNorm,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs
from transformers.utils.type_validators import interval


@strict
class OlmicroConfig(PreTrainedConfig):
    """The checkpoints' own config (``configuration_olmicro.py``), unchanged: Olmo Hybrid's fields, then ``embed_scale``,
    ``embedding_norm_eps``, ``use_attention_gate``, ``use_head_qk_norm`` and ``head_dim``."""

    model_type = "olmicro"
    keys_to_ignore_at_inference = ["past_key_values"]

    vocab_size: int = 100352
    hidden_size: int = 640
    intermediate_size: int = 5120
    num_hidden_layers: int = 10
    num_attention_heads: int = 8
    num_key_value_heads: int = 8
    hidden_act: str = "silu"
    max_position_embeddings: int = 8192
    initializer_range: float = interval(min=0.0, max=1.0)(default=0.02)
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    pad_token_id: int | None = 100277
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = 100257
    tie_word_embeddings: bool = False
    rope_parameters: RopeParameters | dict | None = None
    attention_bias: bool = False
    attention_dropout: int | float | None = 0.0
    layer_types: list[str] | None = None
    linear_num_key_heads: int | None = None
    linear_num_value_heads: int | None = None
    linear_key_head_dim: int | None = None
    linear_value_head_dim: int | None = None
    linear_a_log_min: float = 0.0
    linear_a_log_max: float = 16.0
    linear_dt_min: float = 0.001
    linear_dt_max: float = 0.1
    linear_dt_init_floor: float = 1e-4
    linear_conv_kernel_dim: int = 4
    linear_allow_neg_eigval: bool = True
    embed_scale: float | None = None
    embedding_norm_eps: float = 1e-6
    use_attention_gate: bool = True
    use_head_qk_norm: bool = True
    head_dim: int = 128

    def __post_init__(self, **kwargs):
        if self.layer_types is None:  # four DeltaNet layers to one attention layer
            self.layer_types = ["full_attention" if i % 5 == 4 else "linear_attention"
                                for i in range(int(self.num_hidden_layers))]
            if "full_attention" not in self.layer_types:
                self.layer_types[-1] = "full_attention"
        if self.embed_scale is None:
            self.embed_scale = math.sqrt(self.hidden_size)
        if self.linear_num_key_heads is None:
            self.linear_num_key_heads = self.num_attention_heads
        if self.linear_num_value_heads is None:
            self.linear_num_value_heads = self.num_attention_heads
        if self.linear_key_head_dim is None:
            self.linear_key_head_dim = self.head_dim
        if self.linear_value_head_dim is None:
            self.linear_value_head_dim = 2 * self.linear_key_head_dim
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        if "linear_attention" not in self.layer_types or "full_attention" not in self.layer_types:
            raise ValueError("Olmicro has both linear_attention and full_attention layers")

    def convert_rope_params_to_dict(self, **kwargs):  # no RoPE: keep transformers from filling in a rope_theta
        return kwargs


class OlmicroAttention(nn.Module):
    """Softmax attention with per-head q/k norms (or, without ``use_head_qk_norm``, norms over the whole projection), no
    RoPE, and the output gate ``σ(attn_gate(x))`` per channel."""

    def __init__(self, config: OlmicroConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        hq, hk, bias = config.num_attention_heads * self.head_dim, config.num_key_value_heads * self.head_dim, config.attention_bias
        self.q_proj = nn.Linear(config.hidden_size, hq, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, hk, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, hk, bias=bias)
        self.o_proj = nn.Linear(hq, config.hidden_size, bias=bias)
        per_head = config.use_head_qk_norm
        self.q_norm = OlmoHybridRMSNorm(self.head_dim if per_head else hq, config.rms_norm_eps)
        self.k_norm = OlmoHybridRMSNorm(self.head_dim if per_head else hk, config.rms_norm_eps)
        if config.use_attention_gate:
            self.attn_gate = nn.Linear(config.hidden_size, hq, bias=False)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache: Cache | None = None, **kwargs):
        shape = hidden_states.shape[:-1]
        heads = (*shape, -1, self.head_dim)
        q, k, v = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        if self.config.use_head_qk_norm:
            q, k = self.q_norm(q.view(heads)), self.k_norm(k.view(heads))
        else:
            q, k = self.q_norm(q).view(heads), self.k_norm(k).view(heads)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.view(heads).transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx, kwargs=kwargs)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        o, weights = attend(self, q, k, v, attention_mask, dropout=0.0 if not self.training else self.attention_dropout,
                            scaling=self.scaling, **kwargs)
        o = o.reshape(*shape, -1)
        if hasattr(self, "attn_gate"):
            o = o * torch.sigmoid(self.attn_gate(hidden_states).float()).to(o.dtype)
        return self.o_proj(o.contiguous()), weights


class OlmicroDecoderLayer(GradientCheckpointingLayer):
    """A peri-norm layer, ``h + post1(mix(n1(h)))`` then ``h + post2(mlp(n2(h)))``, its mixer Olmo Hybrid's Gated DeltaNet
    (``linear_attn``) or ``OlmicroAttention`` (``self_attn``)."""

    def __init__(self, config: OlmicroConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        if config.layer_types[layer_idx] == "linear_attention":
            self.linear_attn = OlmoHybridGatedDeltaNet(config, layer_idx=layer_idx)
        else:
            self.self_attn = OlmicroAttention(config, layer_idx)
        self.mlp = OlmoHybridMLP(config)
        eps = config.rms_norm_eps
        self.input_layernorm = OlmoHybridRMSNorm(config.hidden_size, eps=eps)
        self.post_attention_layernorm = OlmoHybridRMSNorm(config.hidden_size, eps=eps)
        self.ffn_layernorm = OlmoHybridRMSNorm(config.hidden_size, eps=eps)
        self.post_feedforward_layernorm = OlmoHybridRMSNorm(config.hidden_size, eps=eps)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache: Cache | None = None, use_cache=False,
                position_embeddings=None, **kwargs):
        x = self.input_layernorm(hidden_states)
        if hasattr(self, "linear_attn"):
            x = self.linear_attn(hidden_states=x, cache=cache, attention_mask=attention_mask, **kwargs)
        else:
            x, _ = self.self_attn(hidden_states=x, position_embeddings=None, attention_mask=attention_mask,
                                  position_ids=position_ids, cache=cache, use_cache=use_cache, **kwargs)
        hidden_states = hidden_states + self.post_attention_layernorm(x)
        return hidden_states + self.post_feedforward_layernorm(self.mlp(self.ffn_layernorm(hidden_states)))


class OlmicroPreTrainedModel(OlmoHybridPreTrainedModel):  # its init of the DeltaNet's decay and step
    config: OlmicroConfig
    config_class = OlmicroConfig
    _no_split_modules = ["OlmicroDecoderLayer"]
    _can_record_outputs = {"hidden_states": OlmicroDecoderLayer, "attentions": OlmicroAttention}


class OlmicroModel(OlmicroPreTrainedModel):
    def __init__(self, config: OlmicroConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([OlmicroDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = OlmoHybridRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.embed_norm = OlmoHybridRMSNorm(config.hidden_size, eps=config.embedding_norm_eps)
        self.rotary_emb = None  # no RoPE anywhere
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache: Cache | None = None,
                inputs_embeds=None, use_cache=None, **kwargs) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            seen = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + seen).unsqueeze(0)
        if not isinstance(masks := attention_mask, dict):
            args = {"config": self.config, "inputs_embeds": inputs_embeds, "attention_mask": attention_mask, "cache": cache,
                    "position_ids": position_ids}
            masks = {"full_attention": create_causal_mask(**args), "linear_attention": create_recurrent_attention_mask(**args)}
        hidden_states = self.embed_norm(inputs_embeds * self.config.embed_scale)
        for i, layer in enumerate(self.layers):
            hidden_states = layer(hidden_states, attention_mask=masks[self.config.layer_types[i]], position_ids=position_ids,
                                  cache=cache, use_cache=use_cache, **kwargs)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden_states), cache=cache)


class OlmicroForCausalLM(OlmicroPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: OlmicroConfig):
        super().__init__(config)
        self.model = OlmicroModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache: Cache | None = None,
                inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs) -> CausalLMOutputWithPast:
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, cache=cache,
                         inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        logits = self.lm_head(slice_logits_to_keep(out.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels,
                                                                vocab_size=self.config.vocab_size, **kwargs)
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=out.cache, hidden_states=out.hidden_states,
                                      attentions=out.attentions)


AutoConfig.register("olmicro", OlmicroConfig, exist_ok=True)
AutoModel.register(OlmicroConfig, OlmicroModel, exist_ok=True)
AutoModelForCausalLM.register(OlmicroConfig, OlmicroForCausalLM, exist_ok=True)
register_checkpoint_conversion_mapping("olmicro", [WeightConverter(
    source_patterns=[f"linear_attn.{s}_conv1d.weight" for s in "qkv"], target_patterns="linear_attn.conv1d.weight",
    operations=[Concatenate(dim=0)])], overwrite=True)
