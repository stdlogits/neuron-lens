"""Daughter (EIM1): the 639K-parameter character-level Chinese poetry transformer trained by the EIM1 agents
(``Sauers/daughter-eim1``), wrapped as a standard Hugging Face causal LM + tokenizer for ``neuron-lens``.

Architecture (``daughter.py`` on the Hub):

- **Embeddings & unembedding** factor through a frozen ``[128, 384]`` matrix ``descriptors`` of 128 hand-crafted
  semantic, grammatical and Mandarin phonological features:
  ``embed = (input.word + input.meaning @ descriptors).T``,
  ``unembed = (output.word + output.meaning @ descriptors).T``;
- **2 pre-norm decoder layers** with weightless RMSNorms (represented here as RMSNorms with unit ``weight = ones(d)``,
  mathematically identical so ``anatomy`` / ``arch`` / ``metric`` need no branch), **2 full-width softmax attention
  heads** per layer (``head_dim = d_model = 128``, no RoPE, no q/k norms) with **shifted half-keys** (the first 64 dims
  of every key come from position ``t − 1``, zero-padded at ``t = 0``) and fixed causal ``[T, T]`` positional score
  biases (``position.0``, ``position.1``, shared across both layers), and an **ungated ReLU MLP** (``128`` neurons, 1
  pole each);
- **Output head:** ``x = rms_norm(h_final)`` feeds both vocabulary logits ``x @ unembed.T + bias[:T]`` and a
  **pointer/copy attention head** (``pointer.q``, ``pointer.k``, ``position.2``, also with shifted half-keys) inside one
  joint softmax over ``384 + T`` entries, scatter-adding copy probabilities onto the characters in the context.

Importing ``neuron_lens`` registers ``DaughterConfig``, ``DaughterModel`` and ``DaughterForCausalLM`` with transformers'
Auto classes and hooks ``AutoConfig`` / ``AutoModelForCausalLM`` / ``AutoTokenizer`` for raw Daughter Hub repos (whose
``config.json`` has ``{"config": ..., "vocab": ...}`` and no ``model_type`` or ``tokenizer.json``).
"""
import functools
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer, GenerationMixin
from transformers.cache_utils import Cache, DynamicCache
from transformers.configuration_utils import PreTrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel

DAUGHTER_REPO = "Sauers/daughter-eim1"


class DaughterConfig(PreTrainedConfig):
    model_type = "daughter"

    def __init__(
        self,
        vocab_size: int = 384,
        hidden_size: int = 128,
        intermediate_size: int = 128,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 2,
        num_key_value_heads: int = 2,
        head_dim: int = 128,
        max_position_embeddings: int = 128,
        rms_norm_eps: float = 1e-6,
        hidden_act: str = "relu",
        key_shift_dims: int = 64,
        vocab: list[str] | None = None,
        tie_word_embeddings: bool = False,
        pad_token_id: int = 1,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        dtype: str = "float32",
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.hidden_act = hidden_act
        self.key_shift_dims = key_shift_dims
        self.vocab = vocab
        self.dtype = dtype
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )


class DaughterRMSNorm(nn.Module):
    """RMSNorm matching Daughter's ``x / (x.pow(2).mean(-1, keepdim=True) + eps).sqrt()`` with a unit weight parameter
    so ``anatomy`` / ``arch`` / ``rules`` handle it identically to standard RMSNorms."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return (y * self.weight.float()).to(x.dtype)


def shift_keys(k: torch.Tensor, shift: int, prev_tail: torch.Tensor | None = None) -> torch.Tensor:
    """Shift the first ``shift`` dims of ``k`` ``[B, T, H, hd]`` right by 1 position; position 0 gets ``prev_tail``
    (``[B, 1, H, shift]`` from a KV cache's last prefix step) or zeros."""
    if not shift:
        return k
    if prev_tail is None:
        head = F.pad(k[:, :-1, :, :shift], (0, 0, 0, 0, 1, 0))
    else:
        head = torch.cat((prev_tail.to(k.dtype), k[:, :-1, :, :shift]), dim=1)
    return torch.cat((head, k[:, :, :, shift:]), dim=-1)


class DaughterAttention(nn.Module):
    """Multi-head softmax attention with shifted half-keys, fixed causal positional score biases, no RoPE and no q/k
    norms."""

    def __init__(self, config: DaughterConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim ** -0.5
        self.key_shift_dims = config.key_shift_dims
        self.is_causal = True
        hq = self.num_heads * self.head_dim
        hk = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, hq, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, hk, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, hk, bias=False)
        self.o_proj = nn.Linear(hq, config.hidden_size, bias=False)
        self.register_buffer("pos_bias", torch.zeros(self.num_heads, config.max_position_embeddings,
                                                     config.max_position_embeddings))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        position_ids: torch.Tensor | None = None,
        **kwargs,
    ):
        B, T, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim)
        k_raw = self.k_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim)

        seen = 0 if past_key_values is None else past_key_values.get_seq_length(self.layer_idx)
        prev_tail = None
        if past_key_values is not None and seen > 0 and self.key_shift_dims:
            tails = getattr(past_key_values, "_daughter_k_tails", None)
            if tails is not None and self.layer_idx in tails:
                prev_tail = tails[self.layer_idx]
                if prev_tail.shape[0] != B:
                    prev_tail = prev_tail.repeat_interleave(B // prev_tail.shape[0], dim=0)
        k = shift_keys(k_raw, self.key_shift_dims, prev_tail)
        if past_key_values is not None and self.key_shift_dims:
            if not hasattr(past_key_values, "_daughter_k_tails"):
                past_key_values._daughter_k_tails = {}
            if seen == 0:  # keep the prefix's last unshifted key tail for suffix continuations (07_drivers.py)
                past_key_values._daughter_k_tails[self.layer_idx] = k_raw[:, -1:, :, :self.key_shift_dims].detach()

        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # [B, H, T, hd]
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        kv_len = k.shape[2]
        if self.num_key_value_groups > 1:
            k = k.repeat_interleave(self.num_key_value_groups, dim=1)
            v = v.repeat_interleave(self.num_key_value_groups, dim=1)

        scores = torch.matmul(q.float(), k.float().transpose(2, 3)) * self.scaling
        q_start = kv_len - T
        scores = scores + self.pos_bias[:, q_start:kv_len, :kv_len].float()[None]
        if attention_mask is not None:
            m = attention_mask[:, :, :, :kv_len]
            scores = scores.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else scores + m.float()
        else:
            causal = torch.ones(kv_len, kv_len, dtype=torch.bool, device=scores.device).tril()[q_start:kv_len, :kv_len]
            scores = scores.masked_fill(~causal, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v.float()).to(q.dtype).transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(out), weights.to(q.dtype)


class DaughterMLP(nn.Module):
    """Ungated ReLU MLP (``dense_h_to_4h`` / ``dense_4h_to_h`` / ``act``, matching GPT-NeoX's ungated names so
    ``anatomy`` / ``rules`` / ``layers`` need no branch)."""

    def __init__(self, config: DaughterConfig):
        super().__init__()
        self.dense_h_to_4h = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.dense_4h_to_h = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense_4h_to_h(self.act(self.dense_h_to_4h(x)))


class DaughterDecoderLayer(nn.Module):
    def __init__(self, config: DaughterConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = DaughterAttention(config, layer_idx)
        self.mlp = DaughterMLP(config)
        self.input_layernorm = DaughterRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DaughterRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        **kwargs,
    ):
        residual = hidden_states
        attn_out, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
        hidden_states = residual + attn_out
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class DaughterPreTrainedModel(PreTrainedModel):
    config_class = DaughterConfig
    base_model_prefix = "model"
    _no_split_modules = ["DaughterDecoderLayer"]


class DaughterModel(DaughterPreTrainedModel):
    def __init__(self, config: DaughterConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([DaughterDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = DaughterRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = None  # no RoPE

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        B, T, _ = inputs_embeds.shape
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        seen = 0 if past_key_values is None else past_key_values.get_seq_length()
        kv_len = seen + T
        # Build [B, 1, T, kv_len] causal + padding mask (True = keep, or additive 0 / -inf)
        causal = torch.ones(kv_len, kv_len, dtype=torch.bool, device=inputs_embeds.device).tril()[seen:kv_len, :kv_len]
        mask = causal[None, None].expand(B, 1, T, kv_len)
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                pad_ok = attention_mask[:, :kv_len].bool()[:, None, None, :]
                mask = mask & pad_ok
            else:
                mask = attention_mask
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h, attention_mask=mask, position_ids=position_ids, past_key_values=past_key_values)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(h), past_key_values=past_key_values)


class DaughterForCausalLM(DaughterPreTrainedModel, GenerationMixin):
    def __init__(self, config: DaughterConfig):
        super().__init__(config)
        self.model = DaughterModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # Daughter's output head extras: position-dependent vocab bias and pointer/copy head
        self.register_buffer("output_bias", torch.zeros(config.max_position_embeddings, config.vocab_size))
        self.pointer_q = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.pointer_k = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.register_buffer("pointer_pos_bias", torch.zeros(config.max_position_embeddings, config.max_position_embeddings))
        # Frozen semantic/phonological descriptor matrix and trainable factorizations
        self.register_buffer("descriptors", torch.zeros(config.hidden_size, config.vocab_size))
        self.register_buffer("input_word", torch.zeros(config.hidden_size, config.vocab_size))
        self.register_buffer("input_meaning", torch.zeros(config.hidden_size, config.hidden_size))
        self.register_buffer("output_word", torch.zeros(config.hidden_size, config.vocab_size))
        self.register_buffer("output_meaning", torch.zeros(config.hidden_size, config.hidden_size))

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def pointer_scores(self, x: torch.Tensor) -> torch.Tensor:
        """Pointer/copy attention logits ``[B, T, T]`` from the normalized final hidden state ``x``."""
        B, T, d = x.shape
        q = self.pointer_q(x).float()
        k = self.pointer_k(x).float()
        ks = self.config.key_shift_dims
        if ks:
            k = torch.cat((F.pad(k[:, :-1, :ks], (0, 0, 1, 0)), k[:, :, ks:]), dim=-1)
        s = torch.matmul(q, k.transpose(1, 2)) * (d ** -0.5) + self.pointer_pos_bias[:T, :T].float()
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        return s.masked_fill(~causal, float("-inf"))

    def full_log_probs(self, hidden: torch.Tensor, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact Daughter output distribution from normalized final state ``hidden`` ``[B, T, d]`` and ``input_ids``
        ``[B, T]``: returns ``(log_probs [B, T, V], vocab_p [B, T, V], copy_p [B, T, T])``."""
        T = hidden.shape[1]
        v_logits = self.lm_head(hidden).float() + self.output_bias[:T].float()
        p_scores = self.pointer_scores(hidden)
        both = torch.cat((v_logits, p_scores), dim=-1).softmax(-1)
        p, copy = both[..., :self.config.vocab_size], both[..., self.config.vocab_size:]
        copied = torch.zeros_like(p).scatter_add_(2, input_ids[:, None, :].expand(-1, T, -1), copy)
        return (p + copied).log(), p, copy

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
        )
        # Return full log-probs (exact Daughter output) when full sequence input_ids are available, else vocab logits
        if input_ids is not None and (past_key_values is None or past_key_values.get_seq_length() == input_ids.shape[1]):
            logits = self.full_log_probs(out.last_hidden_state, input_ids)[0]
        else:
            logits = self.lm_head(out.last_hidden_state).float()
        return CausalLMOutputWithPast(logits=logits, past_key_values=out.past_key_values)

    @torch.inference_mode()
    def generate_batch(self, prompts: list[list[int]], total_len: int = 128, temperature: float = 0.85,
                       seed: int = 0) -> list[list[int]]:
        """Fast KV-cached batched autoregressive generation (matching ``daughter.py``: never emits unknown id 1)."""
        dev = self.model.embed_tokens.weight.device
        B = len(prompts)
        assert all(len(p) == len(prompts[0]) for p in prompts), "all prompts in a batch must have equal length"
        T0 = len(prompts[0])
        assert total_len <= self.config.max_position_embeddings
        g = torch.Generator(device="cpu").manual_seed(seed)
        ids = torch.tensor(prompts, dtype=torch.long, device=dev)
        cache = DynamicCache(config=self.config)
        # Keep running final normalized hidden states for the pointer head's keys (exact match to full forward)
        h_all = torch.empty(B, total_len, self.config.hidden_size, device=dev, dtype=torch.float32)
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True)
        h_all[:, :T0] = out.last_hidden_state.float()
        # Keep unshifted pointer keys [B, total_len, d] so each new step only projects the newest position
        pk_raw = torch.empty(B, total_len, self.config.hidden_size, device=dev, dtype=torch.float32)
        pk_raw[:, :T0] = self.pointer_k(out.last_hidden_state).float()
        ks = self.config.key_shift_dims
        d = self.config.hidden_size
        all_ids = torch.empty(B, total_len, dtype=torch.long, device=dev)
        all_ids[:, :T0] = ids
        V = self.config.vocab_size
        for t in range(T0, total_len):
            ht = h_all[:, t - 1]  # [B, d]: normalized final hidden state at t - 1
            v_logits = self.lm_head(ht).float() + self.output_bias[t - 1].float()  # [B, V]
            q = self.pointer_q(ht).float()  # [B, d]
            k_cur = pk_raw[:, :t, ks:]  # [B, t, d - ks]
            k_prev = F.pad(pk_raw[:, :t - 1, :ks], (0, 0, 1, 0)) if ks else pk_raw[:, :t, :0]
            k_sh = torch.cat((k_prev, k_cur), dim=-1)  # [B, t, d]
            p_scores = torch.bmm(q[:, None, :], k_sh.transpose(1, 2)).squeeze(1) * (d ** -0.5) + self.pointer_pos_bias[t - 1, :t].float()
            both = torch.cat((v_logits, p_scores), dim=-1).softmax(-1)
            p, copy = both[:, :V], both[:, V:]
            p = p.scatter_add(1, all_ids[:, :t], copy)
            lp = p.clamp_min(1e-30).log()
            lp[:, 1] = -torch.inf  # never emit unknown char
            probs = (lp / temperature).softmax(-1).cpu()
            nxt = torch.multinomial(probs, 1, generator=g).to(dev)
            all_ids[:, t] = nxt[:, 0]
            if t + 1 < total_len:
                step_out = self.model(input_ids=nxt, past_key_values=cache, use_cache=True)
                ht_new = step_out.last_hidden_state[:, 0].float()
                h_all[:, t] = ht_new
                pk_raw[:, t] = self.pointer_k(ht_new).float()
        return all_ids.cpu().tolist()


def build_corpora(model_id: str = DAUGHTER_REPO, lens_docs: int = 1000, slice_docs: int = 2000,
                  device: str | None = None, batch_size: int = 512) -> None:
    """Generate Daughter's reproducible in-distribution poetry corpora under ``data/corpus/``:

    - ``daughter.jsonl`` (lens fit corpus, ``lens_docs`` 128-char poems): alternating free ``~`` generations (T=0.85)
      and single-character-prompted ``~<ch>`` generations (T=0.90) covering all 383 non-unknown characters, interleaved
      so even and odd halves match;
    - ``act-daughter-free.jsonl`` (``slice_docs``): unconstrained ``~`` poems at T=0.85 (held-out seeds);
    - ``act-daughter-prompted.jsonl`` (``slice_docs``): ``~<ch>`` poems cycling all 383 non-unknown characters at T=0.85;
    - ``act-daughter-dialogue.jsonl`` (``slice_docs``): higher-entropy T=1.0 poems and motif-seeded exchanges.
    """
    import time
    from neuron_lens.paths import CORPUS_DIR

    dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tok = load_tokenizer(model_id)
    lm = load_pretrained(model_id).to(dev).eval()
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    non_unk = [i for i in range(len(tok)) if i != 1]  # all 383 known characters

    def gen(prompts: list[list[int]], temperature: float, seed: int) -> list[str]:
        out = []
        for s in range(0, len(prompts), batch_size):
            rows = lm.generate_batch(prompts[s:s + batch_size], total_len=128, temperature=temperature, seed=seed + s)
            out.extend(tok.decode(r) for r in rows)
        return out

    def save(path: Path, texts: list[str], meta: dict) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for i, text in enumerate(texts):
                f.write(json.dumps({"text": text, "id": f"{path.stem}:{i}"}, ensure_ascii=False) + "\n")
        prov = path.with_name(path.name.replace(".jsonl", ".provenance.json"))
        prov.write_text(json.dumps({**meta, "file": path.name, "n": len(texts)}, indent=1) + "\n")

    t0 = time.perf_counter()
    # 1. Lens corpus (interleaved free + prompted so even/odd halves match)
    half = lens_docs // 2
    free_l = gen([[0]] * half, temperature=0.85, seed=1000)
    prompt_l = gen([[0, non_unk[i % len(non_unk)]] for i in range(lens_docs - half)], temperature=0.90, seed=2000)
    lens_texts = [x for pair in zip(free_l, prompt_l) for x in pair]
    if len(prompt_l) > len(free_l):
        lens_texts.append(prompt_l[-1])
    save(CORPUS_DIR / "daughter.jsonl", lens_texts,
         {"model": model_id, "kind": "lens", "seeds": [1000, 2000], "temperatures": [0.85, 0.90], "len": 128})
    print(f"daughter.jsonl: {len(lens_texts)} docs in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Activation slices (disjoint seeds >= 10000)
    t1 = time.perf_counter()
    free_a = gen([[0]] * slice_docs, temperature=0.85, seed=10000)
    save(CORPUS_DIR / "act-daughter-free.jsonl", free_a,
         {"model": model_id, "slice": "free", "seed": 10000, "temperature": 0.85, "len": 128})
    prompt_a = gen([[0, non_unk[i % len(non_unk)]] for i in range(slice_docs)], temperature=0.85, seed=20000)
    save(CORPUS_DIR / "act-daughter-prompted.jsonl", prompt_a,
         {"model": model_id, "slice": "prompted", "seed": 20000, "temperature": 0.85, "len": 128})
    # Dialogue / higher-entropy slice: alternating T=1.0 free and 2-char motif starts
    motifs = ["月影", "今夜", "我愛", "春花", "年年", "唱歌", "風雨", "夢裡", "相思", "餘聲", "你還", "星光"]
    m_ids = [[0] + tok.encode(m) for m in motifs]
    dlg_free = gen([[0]] * (slice_docs // 2), temperature=1.0, seed=30000)
    dlg_motif = gen([m_ids[i % len(m_ids)] for i in range(slice_docs - slice_docs // 2)], temperature=1.0, seed=40000)
    dlg_a = [x for pair in zip(dlg_free, dlg_motif) for x in pair]
    save(CORPUS_DIR / "act-daughter-dialogue.jsonl", dlg_a,
         {"model": model_id, "slice": "dialogue", "seeds": [30000, 40000], "temperature": 1.0, "len": 128})
    print(f"activation slices: {3 * slice_docs} docs in {time.perf_counter() - t1:.1f}s", flush=True)


class DaughterTokenizer:
    """Character-level tokenizer matching ``daughter.py`` (``1 = ＊`` unknown), with the interface ``neuron-lens``
    stages call."""

    def __init__(self, vocab: list[str], name_or_path: str = DAUGHTER_REPO):
        self.vocab = list(vocab)
        self.id = {ch: i for i, ch in enumerate(self.vocab)}
        self.name_or_path = name_or_path
        self.bos_token_id = None
        self.eos_token_id = None
        self.pad_token_id = 1
        self.unk_token_id = 1
        self.all_special_ids = [1]
        self.chat_template = None

    def __len__(self) -> int:
        return len(self.vocab)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self.id)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.id.get(token, 1)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [self.id.get(ch, 1) for ch in text]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if isinstance(ids, int):
            ids = [ids]
        return "".join(self.vocab[int(i)] for i in ids if 0 <= int(i) < len(self.vocab))

    def batch_decode(self, seqs, skip_special_tokens: bool = False) -> list[str]:
        return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in seqs]

    def __call__(self, text, add_special_tokens: bool = True, **kwargs) -> dict:
        if isinstance(text, str):
            return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}
        return {"input_ids": [self.encode(t, add_special_tokens=add_special_tokens) for t in text]}


# ------------------------------------------------------------------ raw checkpoint loading & Auto hooks

def _config_file(model_id: str, revision: str | None = None) -> Path | None:
    p = Path(str(model_id))
    if p.is_dir() and (p / "config.json").exists():
        return p / "config.json"
    try:
        return Path(hf_hub_download(str(model_id), "config.json", revision=revision))
    except Exception:
        return None


@functools.cache
def _raw_config(model_id: str, revision: str | None = None) -> dict | None:
    path = _config_file(model_id, revision)
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "model_type" not in data and "config" in data and "vocab" in data:
        c = data["config"]
        if isinstance(c, dict) and {"vocab", "width", "period", "heads", "layers"} <= set(c):
            return data
    return None


def is_daughter_repo(model_id: str, revision: str | None = None) -> bool:
    """True for a raw Daughter checkpoint repo (``Sauers/daughter-eim1`` or a local snapshot of it)."""
    return _raw_config(str(model_id), revision) is not None


def load_config(model_id: str, revision: str | None = None, **kwargs) -> DaughterConfig:
    raw = _raw_config(str(model_id), revision)
    c = raw["config"]
    return DaughterConfig(
        vocab_size=c["vocab"],
        hidden_size=c["width"],
        intermediate_size=c["width"],
        num_hidden_layers=c["layers"],
        num_attention_heads=c["heads"],
        num_key_value_heads=c["heads"],
        head_dim=c["width"],
        max_position_embeddings=c["period"],
        rms_norm_eps=1e-6,
        hidden_act="relu",
        key_shift_dims=c["width"] // 2,
        vocab=raw["vocab"],
        **{k: v for k, v in kwargs.items() if k not in ("trust_remote_code", "revision")},
    )


@functools.cache
def state_dict(model_id: str, revision: str | None = None) -> dict[str, torch.Tensor]:
    """Assembled ``DaughterForCausalLM`` state dict from a raw Daughter checkpoint's ``model.safetensors``."""
    raw_cfg = _raw_config(str(model_id), revision)
    c = raw_cfg["config"]
    p = Path(str(model_id))
    sf = p / "model.safetensors" if p.is_dir() else Path(hf_hub_download(str(model_id), "model.safetensors", revision=revision))
    W = load_file(str(sf))
    d, L, H = c["width"], c["layers"], c["heads"]
    # Assemble embed and unembed in float64 to match daughter.py's precision, then cast to float32
    W64 = {k: v.double() for k, v in W.items()}
    embed = (W64["input.word"] + W64["input.meaning"] @ W64["descriptors"]).T.float().contiguous()
    unembed = (W64["output.word"] + W64["output.meaning"] @ W64["descriptors"]).T.float().contiguous()
    pos_attn = torch.stack([W[f"position.{h}"].float().tril() for h in range(H)], dim=0)
    sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": embed,
        "lm_head.weight": unembed,
        "model.norm.weight": torch.ones(d, dtype=torch.float32),
        "output_bias": W["bias"].float().contiguous(),
        "pointer_q.weight": W["pointer.q"].float().contiguous(),
        "pointer_k.weight": W["pointer.k"].float().contiguous(),
        "pointer_pos_bias": W[f"position.{H}"].float().tril().contiguous(),
        "descriptors": W["descriptors"].float().contiguous(),
        "input_word": W["input.word"].float().contiguous(),
        "input_meaning": W["input.meaning"].float().contiguous(),
        "output_word": W["output.word"].float().contiguous(),
        "output_meaning": W["output.meaning"].float().contiguous(),
    }
    for l in range(L):
        pre = f"model.layers.{l}."
        sd[pre + "input_layernorm.weight"] = torch.ones(d, dtype=torch.float32)
        sd[pre + "post_attention_layernorm.weight"] = torch.ones(d, dtype=torch.float32)
        sd[pre + "self_attn.q_proj.weight"] = torch.cat([W[f"layers.{l}.heads.{h}.q"].float() for h in range(H)], dim=0)
        sd[pre + "self_attn.k_proj.weight"] = torch.cat([W[f"layers.{l}.heads.{h}.k"].float() for h in range(H)], dim=0)
        sd[pre + "self_attn.v_proj.weight"] = torch.cat([W[f"layers.{l}.heads.{h}.v"].float() for h in range(H)], dim=0)
        sd[pre + "self_attn.o_proj.weight"] = torch.cat([W[f"layers.{l}.heads.{h}.o"].float() for h in range(H)], dim=1)
        sd[pre + "self_attn.pos_bias"] = pos_attn.clone()
        sd[pre + "mlp.dense_h_to_4h.weight"] = W[f"layers.{l}.first"].float().contiguous()
        sd[pre + "mlp.dense_4h_to_h.weight"] = W[f"layers.{l}.second"].float().contiguous()
    return sd


def load_pretrained(model_id: str, config: DaughterConfig | None = None, dtype: torch.dtype | None = None,
                    revision: str | None = None, **kwargs) -> DaughterForCausalLM:
    cfg = config if config is not None else load_config(model_id, revision=revision)
    lm = DaughterForCausalLM(cfg)
    sd = state_dict(model_id, revision=revision)
    # Honor truncated num_hidden_layers (e.g. 02_fit.py --layers 1)
    keep = set(lm.state_dict())
    missing, unexpected = lm.load_state_dict({k: v for k, v in sd.items() if k in keep}, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Daughter state_dict mismatch: missing={missing}, unexpected={unexpected}")
    if dtype is not None and dtype != torch.float32:
        lm = lm.to(dtype)
    return lm


def load_tokenizer(model_id: str, revision: str | None = None) -> DaughterTokenizer:
    raw = _raw_config(str(model_id), revision)
    return DaughterTokenizer(raw["vocab"], name_or_path=str(model_id))


# Register with transformers Auto classes (works for from_config / tiny tests)
AutoConfig.register("daughter", DaughterConfig, exist_ok=True)
AutoModel.register(DaughterConfig, DaughterModel, exist_ok=True)
AutoModelForCausalLM.register(DaughterConfig, DaughterForCausalLM, exist_ok=True)

# Transparent Auto*.from_pretrained hooks for raw Daughter Hub repos (no model_type / tokenizer.json)
_orig_auto_config = AutoConfig.from_pretrained.__func__
_orig_auto_lm = AutoModelForCausalLM.from_pretrained.__func__
_orig_auto_tok = AutoTokenizer.from_pretrained.__func__


@classmethod
def _auto_config(cls, pretrained_model_name_or_path, *args, **kwargs):
    rev = kwargs.get("revision")
    if is_daughter_repo(pretrained_model_name_or_path, rev):
        return load_config(pretrained_model_name_or_path, revision=rev)
    return _orig_auto_config(cls, pretrained_model_name_or_path, *args, **kwargs)


@classmethod
def _auto_lm(cls, pretrained_model_name_or_path, *args, **kwargs):
    rev = kwargs.get("revision")
    if is_daughter_repo(pretrained_model_name_or_path, rev):
        dt = kwargs.get("dtype") or kwargs.get("torch_dtype")
        return load_pretrained(pretrained_model_name_or_path, config=kwargs.get("config"), dtype=dt, revision=rev)
    return _orig_auto_lm(cls, pretrained_model_name_or_path, *args, **kwargs)


@classmethod
def _auto_tok(cls, pretrained_model_name_or_path, *args, **kwargs):
    rev = kwargs.get("revision")
    if is_daughter_repo(pretrained_model_name_or_path, rev):
        return load_tokenizer(pretrained_model_name_or_path, revision=rev)
    return _orig_auto_tok(cls, pretrained_model_name_or_path, *args, **kwargs)


AutoConfig.from_pretrained = _auto_config
AutoModelForCausalLM.from_pretrained = _auto_lm
AutoTokenizer.from_pretrained = _auto_tok
