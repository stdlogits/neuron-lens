"""Sprout 1.1 (Standard Logits' 900M paired-initialization hybrid interpretability models: ``stdlogits/sprout-1.1-tga``
and ``stdlogits/sprout-1.1-btga-bgdn``), loaded directly from the Hub's native PyTorch ``.pt`` training snapshots and
wrapped as a Hugging Face causal LM + tokenizer for ``neuron-lens``.

Architecture (``pretrain-experiment``, conditions ``DS`` and ``DBC``):

- **Block Attention Residuals (BAR):** 16 layers grouped into 4 cells of ``routing_block_size = 4`` layers, with no
  single flat residual stream. Each cell accumulates a scaled delta ``δ_c = Σ (s_a · a_l + s_m · m_l)`` (starting from
  0 at ``l % 4 == 0``), and every sublayer after layer 0's mixer reads a softmax-routed combination of the bank
  ``[e_tok, δ_0, …, δ_{c-1}, partial_c]`` via a single-head ``SproutRouter`` (key RMSNorm + learned query + per-source
  bias). ``readout_router`` reads ``[e_tok, δ_0, δ_1, δ_2, δ_3]`` before ``norm`` and ``lm_head``.
- **12 Gated DeltaNet layers** (``l % 4 != 3``): 16 heads × 128 dim, causal depthwise conv (width 4) + SiLU, per-head
  L2-normalized Q/K, negative eigenvalues (``β = 2 σ(b)``), full-rank bias-free **sigmoid** output gate
  (``RMSNorm(o) ⊙ σ(g_proj(x))``), and in **bGDN** (``gdn_qk_bilinear=True``) a per-head ``128×128`` bilinear routing
  matrix ``B_h`` applied to normalized queries before the recurrence (decoupling K and Q into separate natural bases).
- **4 NoPE global attention layers** (``l % 4 == 3``: L3, L7, L11, L15): 8 Q / 8 KV heads × 256 dim, **TGA**
  (``SiLU(Q)`` + per-head ``HeadRMSNorm_q``, ``SiLU(K)`` + weightless ``RMSNorm_k``, sigmoid output gate ``attn_gate``),
  and in **bTGA** (``qk_bilinear=True``) a per-head ``256×256`` bilinear routing matrix ``B_h`` on normalized queries.
- **16 dense SwiGLU MLPs** (width 6,656) and untied GPT-NeoX embeddings/unembedding (50,304 vocab, pinned tokenizer with
  ChatML tokens ``<|im_start|>`` / ``<|im_end|>``).

Importing ``neuron_lens`` registers ``SproutConfig``, ``SproutModel``, and ``SproutForCausalLM`` with transformers' Auto
classes and hooks ``AutoConfig`` / ``AutoModelForCausalLM`` / ``AutoTokenizer`` for ``stdlogits/sprout-1.1-*``.
"""
from __future__ import annotations

import functools
import math
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer, GenerationMixin
from transformers.configuration_utils import PreTrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule as _fla_rec_gdr
except (ImportError, OSError):
    _fla_chunk_gdr = None
    _fla_rec_gdr = None

SPROUT_HUB_REPO = "stdlogits/sprout-1.1"
SPROUT_VARIANTS: dict[str, dict] = {
    "stdlogits/sprout-1.1-btga-bgdn": {
        "repo": SPROUT_HUB_REPO,
        "filename": "sprout-1.1-btga-bgdn/runs/micro-DBC-s1.pt.17799",
        "qk_silu": True,
        "qk_bilinear": True,
        "gdn_qk_bilinear": True,
    },
    "stdlogits/sprout-1.1-tga": {
        "repo": SPROUT_HUB_REPO,
        "filename": "sprout-1.1-tga/runs/micro-DS-s1.pt.17799",
        "qk_silu": True,
        "qk_bilinear": False,
        "gdn_qk_bilinear": False,
    },
}

CANONICAL_TOKENIZER = "EleutherAI/gpt-neox-20b"
CANONICAL_TOKENIZER_REVISION = "c292233c833e336628618a88a648727eb3dff0a7"
CHATML_START = "<|im_start|>"
CHATML_END = "<|im_end|>"
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>' + (next_role | default('self')) + '\n' }}"
    "{% endif %}"
)


class SproutConfig(PreTrainedConfig):
    model_type = "sprout"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 50304,
        hidden_size: int = 1536,
        intermediate_size: int = 6656,
        num_hidden_layers: int = 16,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 8,
        head_dim: int = 256,
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int = 16,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 128,
        linear_conv_kernel_dim: int = 4,
        routing_block_size: int = 4,
        qk_silu: bool = True,
        qk_bilinear: bool = True,
        gdn_qk_bilinear: bool = True,
        max_position_embeddings: int = 4096,
        rms_norm_eps: float = 1e-6,
        hidden_act: str = "silu",
        tie_word_embeddings: bool = False,
        bos_token_id: int | None = None,
        eos_token_id: int = 0,
        pad_token_id: int | None = 0,
        layer_types: list[str] | None = None,
        dtype: str = "bfloat16",
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.routing_block_size = routing_block_size
        self.qk_silu = qk_silu
        self.qk_bilinear = qk_bilinear
        self.gdn_qk_bilinear = gdn_qk_bilinear
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.hidden_act = hidden_act
        if layer_types is None:
            rbs = max(1, int(routing_block_size))
            layer_types = [
                "full_attention" if (i + 1) % rbs == 0 else "linear_attention"
                for i in range(int(num_hidden_layers))
            ]
        self.layer_types = list(layer_types)
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            dtype=dtype,
            **kwargs,
        )


class SproutRMSNorm(nn.Module):
    """FP32 RMSNorm with optional learned gain (``elementwise_affine=False`` for weightless key norm)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.variance_epsilon = eps
        self.weight = nn.Parameter(torch.ones(hidden_size)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(x.dtype)


class SproutHeadRMSNorm(nn.Module):
    """Per-head learned RMSNorm with weight ``[num_heads, head_dim]`` applied on ``[..., num_heads, head_dim]``."""

    def __init__(self, num_heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.variance_epsilon = eps
        self.weight = nn.Parameter(torch.ones(num_heads, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return (y * self.weight.float()).to(x.dtype)


def _route_impl(qf: torch.Tensor, bf: torch.Tensor, eps: float, *sources: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    logits = []
    for i, s in enumerate(sources):
        sf = s.float()
        dots = torch.matmul(sf, qf)  # [B, T]
        inv_rms = torch.rsqrt(sf.square().mean(dim=-1) + eps)
        logits.append(dots * inv_rms + bf[i])
    weights = torch.stack(logits, dim=0).softmax(dim=0)  # [N, B, T]
    dt = sources[0].dtype
    routed = weights[0].to(dt).unsqueeze(-1) * sources[0]
    for i in range(1, len(sources)):
        routed = routed + weights[i].to(dt).unsqueeze(-1) * sources[i]
    return routed, weights


@functools.cache
def _route_cuda_for(n_sources: int):
    # Distinct __code__ object per arity so Dynamo gives each source count its own frame cache.
    code = _route_impl.__code__.replace(co_name=f"_route_{n_sources}")
    fn = types.FunctionType(code, _route_impl.__globals__, f"_route_{n_sources}")
    return torch.compile(fn, dynamic=True)


class SproutRouter(nn.Module):
    """Single-head Block Attention Residual (BAR) router over a bank of ``n_sources`` residual tensors."""

    def __init__(self, dim: int, n_sources: int, eps: float = 1e-6):
        super().__init__()
        self.n_sources = n_sources
        self.eps = eps
        self.query = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.zeros(n_sources))

    def forward(self, sources: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        qf, bf = self.query.float(), self.bias.float()
        if sources[0].is_cuda and not torch.is_grad_enabled():
            return _route_cuda_for(len(sources))(qf, bf, self.eps, *sources)
        return _route_impl(qf, bf, self.eps, *sources)


class SproutCache:
    """Lightweight hybrid decoding cache (KV + GDN conv/recurrent states) for prefix-cached sweeps (``drivers.py``)."""

    def __init__(self, num_layers: int, readonly: bool = False):
        self.key_cache: list[torch.Tensor | None] = [None] * num_layers
        self.value_cache: list[torch.Tensor | None] = [None] * num_layers
        self.conv_states: list[torch.Tensor | None] = [None] * num_layers
        self.recurrent_states: list[torch.Tensor | None] = [None] * num_layers
        self.has_previous_state: bool = False
        self.readonly: bool = readonly
        self._seen: int = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._seen

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int):
        if self.key_cache[layer_idx] is None:
            k_out, v_out = key_states, value_states
        else:
            k_out = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            v_out = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        if not self.readonly:
            self.key_cache[layer_idx] = k_out
            self.value_cache[layer_idx] = v_out
        return k_out, v_out


class SproutAttention(nn.Module):
    """Causal NoPE (Bilinear) Triply Gated Attention (TGA / bTGA)."""

    def __init__(self, config: SproutConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim ** -0.5
        self.is_causal = True
        self.qk_silu = bool(config.qk_silu)
        hq = self.num_heads * self.head_dim
        hk = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, hq, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, hk, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, hk, bias=False)
        self.attn_gate = nn.Linear(config.hidden_size, hq, bias=False)
        self.o_proj = nn.Linear(hq, config.hidden_size, bias=False)
        self.q_norm = SproutHeadRMSNorm(self.num_heads, self.head_dim, config.rms_norm_eps)
        self.k_norm = SproutRMSNorm(self.head_dim, config.rms_norm_eps, elementwise_affine=False)
        self.qk_bilinear: nn.Parameter | None = (
            nn.Parameter(torch.eye(self.head_dim).unsqueeze(0).expand(self.num_heads, -1, -1).clone())
            if config.qk_bilinear
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim)
        gate = self.attn_gate(hidden_states)

        if self.qk_silu:
            q = F.silu(q.float()).to(q.dtype)
            k = F.silu(k.float()).to(k.dtype)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # [B, H, T, hd]
        if self.qk_bilinear is not None:
            q = torch.matmul(q.float(), self.qk_bilinear.float()).to(q.dtype)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        kv_len = k.shape[2]
        if self.num_key_value_groups > 1:
            k = k.repeat_interleave(self.num_key_value_groups, dim=1)
            v = v.repeat_interleave(self.num_key_value_groups, dim=1)

        need_weights = output_attentions or str(getattr(self.config, "_attn_implementation", "") or "").startswith("eager")
        if not need_weights:
            if attention_mask is not None:
                m = attention_mask[:, :, :, :kv_len]
                if m.is_floating_point() and m.dtype != q.dtype:
                    m = m.to(q.dtype)
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=self.scaling)
                o = torch.nan_to_num(o, nan=0.0)
            elif past_key_values is None or T == kv_len:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1), scale=self.scaling)
            elif T == 1:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=self.scaling)
            else:
                q_pos = torch.arange(kv_len - T, kv_len, device=q.device)[:, None]
                k_pos = torch.arange(kv_len, device=q.device)[None]
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=(k_pos <= q_pos), scale=self.scaling)
            attn_weights = None
        else:
            scores = torch.matmul(q.float(), k.float().transpose(2, 3)) * self.scaling
            if attention_mask is not None:
                m = attention_mask[:, :, :, :kv_len]
                scores = scores.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else scores + m.float()
            elif T > 1:
                q_pos = torch.arange(kv_len - T, kv_len, device=scores.device)[:, None]
                k_pos = torch.arange(kv_len, device=scores.device)[None]
                scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
            w = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
            o = torch.matmul(w, v.float()).to(hidden_states.dtype)
            attn_weights = w.to(hidden_states.dtype)

        o = o.transpose(1, 2).reshape(B, T, -1)
        o = o * torch.sigmoid(gate.float()).to(o.dtype)
        return self.o_proj(o), attn_weights


def _l2norm(t: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    f = t.float()
    return (f * torch.rsqrt(f.square().sum(-1, keepdim=True) + eps)).to(t.dtype)


class SproutGatedDeltaNet(nn.Module):
    """(Bilinear) Gated DeltaNet with negative eigenvalues (``β = 2 σ(b)``) and full-rank sigmoid output gate."""

    def __init__(self, config: SproutConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.allow_neg_eigval = True
        self.activation = "silu"
        self.gate_act = "sigmoid"

        self.q_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.a_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.b_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.g_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, self.conv_kernel_size, groups=self.conv_dim, bias=False
        )
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        self.o_norm = SproutRMSNorm(self.head_v_dim, config.rms_norm_eps)
        self.qk_bilinear: nn.Parameter | None = (
            nn.Parameter(torch.eye(self.head_k_dim).unsqueeze(0).expand(self.num_k_heads, -1, -1).clone())
            if config.gdn_qk_bilinear
            else None
        )

    def _causal_conv(
        self, x: torch.Tensor, conv_state: torch.Tensor | None, update_cache: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: [B, T, C], conv_state: [B, C, K] (right-aligned, last K-1 entries are history)
        B, T, C = x.shape
        K = self.conv_kernel_size
        xt = x.transpose(1, 2)  # [B, C, T]
        if K > 1:
            if conv_state is not None:
                hist = conv_state[:, :, -(K - 1):].to(xt.dtype)
                combined = torch.cat((hist, xt), dim=-1)
            else:
                combined = F.pad(xt, (K - 1, 0))
        else:
            combined = xt
        out = F.conv1d(combined, self.conv1d.weight, bias=None, groups=C).transpose(1, 2).contiguous()
        new_state = None
        if update_cache:
            if combined.shape[-1] >= K:
                new_state = combined[:, :, -K:].detach()
            else:
                new_state = F.pad(combined, (K - combined.shape[-1], 0)).detach()
        return F.silu(out), new_state

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        **kwargs,
    ) -> torch.Tensor:
        B, T, _ = hidden_states.shape
        x = hidden_states
        # Apply left-padding / right-padding mask on inputs if present (masked_fill avoids NaN * 0 -> NaN)
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[1] >= T:
            x = x.masked_fill(~attention_mask[:, -T:, None].bool(), 0.0)
        qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
        use_cache = past_key_values is not None
        write_cache = use_cache and not past_key_values.readonly
        prev_conv = past_key_values.conv_states[self.layer_idx] if use_cache else None
        prev_state = past_key_values.recurrent_states[self.layer_idx] if use_cache else None
        qkv, new_conv = self._causal_conv(qkv, prev_conv, write_cache)
        q, k, v = qkv.split((self.key_dim, self.key_dim, self.value_dim), dim=-1)
        q = _l2norm(q.view(B, T, self.num_k_heads, self.head_k_dim))
        k = _l2norm(k.view(B, T, self.num_k_heads, self.head_k_dim))
        v = v.view(B, T, self.num_v_heads, self.head_v_dim)
        if self.qk_bilinear is not None:
            q = torch.matmul(q.transpose(1, 2).float(), self.qk_bilinear.float()).transpose(1, 2).to(q.dtype)
        rep = self.num_v_heads // self.num_k_heads
        if rep > 1:
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)
        raw_a = self.a_proj(x)
        raw_b = self.b_proj(x)
        g_logits = self.g_proj(x).view(B, T, self.num_v_heads, self.head_v_dim)
        g = -self.A_log.float().exp()[None, None, :] * F.softplus(raw_a.float() + self.dt_bias.float()[None, None, :])
        beta = 2.0 * torch.sigmoid(raw_b.float())

        if x.is_cuda and _fla_chunk_gdr is not None and _fla_rec_gdr is not None:
            fn = _fla_rec_gdr if (T <= 16 or (use_cache and T <= 64)) else _fla_chunk_gdr
            out, new_state = fn(
                q=q.contiguous(), k=k.contiguous(), v=v.contiguous(), g=g, beta=beta,
                scale=self.head_k_dim ** -0.5,
                initial_state=prev_state,
                output_final_state=write_cache,
                use_qk_l2norm_in_kernel=False,
            )
        else:
            qf = q.float() * (self.head_k_dim ** -0.5)
            kf, vf = k.float(), v.float()
            state = (
                prev_state.float().clone()
                if prev_state is not None
                else qf.new_zeros(B, self.num_v_heads, self.head_k_dim, self.head_v_dim)
            )
            outs = []
            for t in range(T):
                state = state * g[:, t].exp()[:, :, None, None]
                k_t, v_t, q_t = kf[:, t], vf[:, t], qf[:, t]
                res = v_t - torch.einsum("bhkv,bhk->bhv", state, k_t)
                state = state + torch.einsum("bhk,bhv->bhkv", beta[:, t, :, None] * k_t, res)
                outs.append(torch.einsum("bhk,bhkv->bhv", q_t, state))
            out = torch.stack(outs, dim=1).to(x.dtype)
            new_state = state.detach() if write_cache else None

        if write_cache:
            past_key_values.conv_states[self.layer_idx] = new_conv
            past_key_values.recurrent_states[self.layer_idx] = new_state

        mixed = self.o_norm(out) * torch.sigmoid(g_logits.float()).to(out.dtype)
        return self.o_proj(mixed.reshape(B, T, -1))


class SproutMLP(nn.Module):
    def __init__(self, config: SproutConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class SproutDecoderLayer(nn.Module):
    """One BAR-routed Sprout decoder layer: ``attn_router -> input_layernorm -> mixer -> attn_scale`` into cell partial,
    then ``mlp_router -> post_attention_layernorm -> mlp -> mlp_scale`` into cell partial."""

    def __init__(self, config: SproutConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.routing_block_size = config.routing_block_size
        self.branch_scale = math.sqrt(2.0 / config.num_hidden_layers)
        self.opens = (layer_idx % config.routing_block_size) == 0
        cell = layer_idx // config.routing_block_size
        # Non-recurrent Sprout 1.1: 1 entry source (token), plus completed cell deltas, plus partial if not opening cell.
        attn_sources = None if layer_idx == 0 else (2 if cell == 0 else (1 + cell if self.opens else 2 + cell))
        mlp_sources = 2 if cell == 0 else 2 + cell
        self.attn_router = None if attn_sources is None else SproutRouter(config.hidden_size, attn_sources, config.rms_norm_eps)
        self.mlp_router = SproutRouter(config.hidden_size, mlp_sources, config.rms_norm_eps)
        self.input_layernorm = SproutRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = SproutRMSNorm(config.hidden_size, config.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.linear_attn = SproutGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = SproutAttention(config, layer_idx)
        self.mlp = SproutMLP(config)
        self.attn_scale = nn.Parameter(torch.ones(()))
        self.mlp_scale = nn.Parameter(torch.ones(()))

    def attn_gain(self) -> torch.Tensor:
        return self.branch_scale * self.attn_scale

    def mlp_gain(self) -> torch.Tensor:
        return self.branch_scale * self.mlp_scale

    def forward(
        self,
        sources: list[torch.Tensor],
        *,
        attention_mask: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.attn_router is None:
            x_a = sources[0]
        else:
            x_a, _ = self.attn_router(sources)
        h_a = self.input_layernorm(x_a)
        attn_weights = None
        if self.layer_type == "linear_attention":
            a_raw = self.linear_attn(h_a, attention_mask=attention_mask, past_key_values=past_key_values)
        else:
            a_raw, attn_weights = self.self_attn(
                h_a, attention_mask=attention_mask, past_key_values=past_key_values,
                output_attentions=output_attentions,
            )
        a = self.attn_gain().to(a_raw.dtype) * a_raw
        partial = a if self.opens else (sources[-1] + a)
        mlp_sources = [*sources, partial] if self.opens else [*sources[:-1], partial]
        x_m, _ = self.mlp_router(mlp_sources)
        h_m = self.post_attention_layernorm(x_m)
        m = self.mlp_gain().to(h_m.dtype) * self.mlp(h_m)
        return partial + m, attn_weights


class SproutPreTrainedModel(PreTrainedModel):
    config_class = SproutConfig
    base_model_prefix = "model"
    _no_split_modules = ["SproutDecoderLayer"]


class SproutModel(SproutPreTrainedModel):
    def __init__(self, config: SproutConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([SproutDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        n_cells = (config.num_hidden_layers + config.routing_block_size - 1) // config.routing_block_size
        self.readout_router = SproutRouter(config.hidden_size, 1 + n_cells, config.rms_norm_eps)
        self.norm = SproutRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = None
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        B, T, _ = x.shape
        if use_cache and past_key_values is None:
            past_key_values = SproutCache(len(self.layers))
        seen = 0 if past_key_values is None else past_key_values.get_seq_length()
        kv_len = seen + T
        # Build 4D causal attention mask for global attention layers when padding mask is provided.
        attn_4d = None
        if attention_mask is not None:
            q_pos = torch.arange(seen, kv_len, device=x.device)[:, None]
            k_pos = torch.arange(kv_len, device=x.device)[None]
            causal = (k_pos <= q_pos)[None, None]  # [1, 1, T, kv_len]
            if attention_mask.ndim == 2:
                pad = attention_mask[:, None, None, :kv_len].bool()
                attn_4d = causal & pad
            else:
                attn_4d = attention_mask

        rbs = self.config.routing_block_size
        bank: list[torch.Tensor] = [x]
        partial: torch.Tensor | None = None
        all_hidden = () if output_hidden_states else None
        all_attns = () if output_attentions else None

        for i, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden = (*all_hidden, x if partial is None else partial)
            srcs = bank if layer.opens else [*bank, partial]
            mask_i = attention_mask if layer.layer_type == "linear_attention" else attn_4d
            partial, aw = layer(
                srcs, attention_mask=mask_i, past_key_values=past_key_values,
                output_attentions=bool(output_attentions),
            )
            if output_attentions:
                all_attns = (*all_attns, aw)
            if (i + 1) % rbs == 0 or i + 1 == len(self.layers):
                bank.append(partial)
                partial = None

        top, _ = self.readout_router(bank)
        hidden = self.norm(top)
        if output_hidden_states:
            all_hidden = (*all_hidden, hidden)
        if past_key_values is not None and not past_key_values.readonly:
            past_key_values._seen = kv_len
            past_key_values.has_previous_state = True
        return BaseModelOutputWithPast(
            last_hidden_state=hidden,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden,
            attentions=all_attns,
        )


class SproutForCausalLM(SproutPreTrainedModel, GenerationMixin):
    _tied_weights_keys = []

    def __init__(self, config: SproutConfig):
        super().__init__(config)
        self.model = SproutModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: SproutCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        out = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache,
            output_attentions=output_attentions, output_hidden_states=output_hidden_states,
            return_dict=True, **kwargs,
        )
        logits = self.lm_head(out.last_hidden_state)
        return CausalLMOutputWithPast(
            logits=logits,
            past_key_values=out.past_key_values,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
        )


# ------------------------------------------------------------------ direct .pt checkpoint loading & Auto hooks

def is_sprout_repo(model_id: str, revision: str | None = None) -> bool:
    """True for a Sprout 1.1 model ID (``stdlogits/sprout-1.1-{tga,btga-bgdn}``) or local ``.pt`` snapshot."""
    s = str(model_id)
    return s in SPROUT_VARIANTS


def download_checkpoint(model_id: str, revision: str | None = None) -> Path:
    """Download (or return cached) native PyTorch ``.pt`` snapshot for a Sprout 1.1 variant."""
    spec = SPROUT_VARIANTS[str(model_id)]
    return Path(hf_hub_download(spec["repo"], spec["filename"], revision=revision))


def load_config(model_id: str, revision: str | None = None, **kwargs) -> SproutConfig:
    spec = SPROUT_VARIANTS[str(model_id)]
    clean = {k: v for k, v in kwargs.items() if k not in ("trust_remote_code", "revision")}
    return SproutConfig(
        qk_silu=spec["qk_silu"],
        qk_bilinear=spec["qk_bilinear"],
        gdn_qk_bilinear=spec["gdn_qk_bilinear"],
        **clean,
    )


def convert_state_dict(raw_state: dict[str, torch.Tensor], cfg: SproutConfig) -> dict[str, torch.Tensor]:
    """Convert a ``pretrain-experiment`` ``PretrainModel`` state dict into ``SproutForCausalLM`` tensor names."""
    sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": raw_state["embed_tokens.weight"],
        "lm_head.weight": raw_state["lm_head.weight"],
        "model.norm.weight": raw_state["final_norm.weight"],
        "model.readout_router.query": raw_state["readout_router.query"],
        "model.readout_router.bias": raw_state["readout_router.bias"],
    }
    attn_gate_idx = 0
    for l in range(cfg.num_hidden_layers):
        src = f"blocks.{l}."
        dst = f"model.layers.{l}."
        sd[dst + "input_layernorm.weight"] = raw_state[src + "attn_norm.weight"]
        sd[dst + "post_attention_layernorm.weight"] = raw_state[src + "mlp_norm.weight"]
        sd[dst + "attn_scale"] = raw_state[src + "attn_scale"]
        sd[dst + "mlp_scale"] = raw_state[src + "mlp_scale"]
        if l > 0:
            sd[dst + "attn_router.query"] = raw_state[src + "attn_router.query"]
            sd[dst + "attn_router.bias"] = raw_state[src + "attn_router.bias"]
        sd[dst + "mlp_router.query"] = raw_state[src + "mlp_router.query"]
        sd[dst + "mlp_router.bias"] = raw_state[src + "mlp_router.bias"]
        for p in ("gate_proj", "up_proj", "down_proj"):
            sd[dst + f"mlp.{p}.weight"] = raw_state[src + f"mlp.{p}.weight"]
        if cfg.layer_types[l] == "linear_attention":
            for p in ("q_proj", "k_proj", "v_proj", "a_proj", "b_proj", "g_proj", "o_proj"):
                sd[dst + f"linear_attn.{p}.weight"] = raw_state[src + f"attn.{p}.weight"]
            sd[dst + "linear_attn.A_log"] = raw_state[src + "attn.A_log"]
            sd[dst + "linear_attn.dt_bias"] = raw_state[src + "attn.dt_bias"]
            sd[dst + "linear_attn.o_norm.weight"] = raw_state[src + "attn.output_norm"]
            sd[dst + "linear_attn.conv1d.weight"] = torch.cat(
                (raw_state[src + "attn.q_conv.weight"],
                 raw_state[src + "attn.k_conv.weight"],
                 raw_state[src + "attn.v_conv.weight"]),
                dim=0,
            )
            if cfg.gdn_qk_bilinear:
                sd[dst + "linear_attn.qk_bilinear"] = torch.stack(
                    [raw_state[src + f"attn.qk_bilinear.{h}"] for h in range(cfg.linear_num_key_heads)], dim=0
                )
        else:
            for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                sd[dst + f"self_attn.{p}.weight"] = raw_state[src + f"attn.{p}.weight"]
            sd[dst + "self_attn.attn_gate.weight"] = raw_state[f"attention_gates.{attn_gate_idx}.weight"]
            attn_gate_idx += 1
            sd[dst + "self_attn.q_norm.weight"] = raw_state[src + "attn.q_norm.weight"]
            if cfg.qk_bilinear:
                sd[dst + "self_attn.qk_bilinear"] = torch.stack(
                    [raw_state[src + f"attn.qk_bilinear.{h}"] for h in range(cfg.num_attention_heads)], dim=0
                )
    return sd


@functools.cache
def state_dict(model_id: str, revision: str | None = None) -> dict[str, torch.Tensor]:
    """Converted ``SproutForCausalLM`` state dict from the Hub ``.pt`` snapshot (mmapped so optimizer state is skipped)."""
    cfg = load_config(model_id, revision=revision)
    path = download_checkpoint(model_id, revision=revision)
    payload = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    raw_state = payload["state"] if isinstance(payload, dict) and "state" in payload else payload
    return convert_state_dict(raw_state, cfg)


def load_pretrained(
    model_id: str,
    config: SproutConfig | None = None,
    dtype: torch.dtype | str | None = None,
    revision: str | None = None,
    attn_implementation: str | None = None,
    **kwargs,
) -> SproutForCausalLM:
    cfg = config if config is not None else load_config(model_id, revision=revision)
    if attn_implementation is not None:
        cfg._attn_implementation = attn_implementation
    if dtype == "auto":
        dt = getattr(cfg, "dtype", None)
        dtype = getattr(torch, dt) if isinstance(dt, str) else (dt or torch.bfloat16)
    elif isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    with torch.device("meta"):
        lm = SproutForCausalLM(cfg)
    sd = state_dict(model_id, revision=revision)
    keep = set(lm.state_dict())
    load_sd = {k: (v.to(dtype) if dtype is not None else v).clone() for k, v in sd.items() if k in keep}
    missing, unexpected = lm.load_state_dict(load_sd, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"Sprout state_dict mismatch: missing={missing}, unexpected={unexpected}")
    return lm


@functools.cache
def load_tokenizer(model_id: str | None = None):
    """Pinned GPT-NeoX tokenizer with Sprout's ChatML special tokens and template."""
    tok = _orig_auto_tok(AutoTokenizer, CANONICAL_TOKENIZER, revision=CANONICAL_TOKENIZER_REVISION)
    tok.add_special_tokens({"additional_special_tokens": [CHATML_START, CHATML_END]})
    tok.chat_template = CHAT_TEMPLATE
    return tok


# Register with transformers Auto classes
AutoConfig.register("sprout", SproutConfig, exist_ok=True)
AutoModel.register(SproutConfig, SproutModel, exist_ok=True)
AutoModelForCausalLM.register(SproutConfig, SproutForCausalLM, exist_ok=True)

_orig_auto_config = AutoConfig.from_pretrained.__func__
_orig_auto_lm = AutoModelForCausalLM.from_pretrained.__func__
_orig_auto_tok = AutoTokenizer.from_pretrained.__func__


@classmethod
def _auto_config(cls, pretrained_model_name_or_path, *args, **kwargs):
    rev = kwargs.get("revision")
    if is_sprout_repo(pretrained_model_name_or_path, rev):
        return load_config(pretrained_model_name_or_path, revision=rev)
    return _orig_auto_config(cls, pretrained_model_name_or_path, *args, **kwargs)


@classmethod
def _auto_lm(cls, pretrained_model_name_or_path, *args, **kwargs):
    rev = kwargs.get("revision")
    if is_sprout_repo(pretrained_model_name_or_path, rev):
        dt = kwargs.get("dtype") or kwargs.get("torch_dtype")
        return load_pretrained(
            pretrained_model_name_or_path,
            config=kwargs.get("config"),
            dtype=dt,
            revision=rev,
            attn_implementation=kwargs.get("attn_implementation"),
        )
    return _orig_auto_lm(cls, pretrained_model_name_or_path, *args, **kwargs)


@classmethod
def _auto_tok(cls, pretrained_model_name_or_path, *args, **kwargs):
    rev = kwargs.get("revision")
    if is_sprout_repo(pretrained_model_name_or_path, rev):
        return load_tokenizer(pretrained_model_name_or_path)
    return _orig_auto_tok(cls, pretrained_model_name_or_path, *args, **kwargs)


AutoConfig.from_pretrained = _auto_config
AutoModelForCausalLM.from_pretrained = _auto_lm
AutoTokenizer.from_pretrained = _auto_tok
