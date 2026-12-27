"""Model family registry, Hub homes, architecture predicates, loading, and readout helpers."""
import functools

import torch
from transformers import AutoConfig

from neuron_lens.paths import DATA

QWEN = "Qwen/Qwen3-8B"

FAMILIES = ("qwen3.5", "qwen3", "gemma-4", "olmo-3", "olmo-hybrid", "olmicro", "pythia", "sprout-1.1", "daughter")
REPO, DATASET = "stdlogits/rs-lenses", "stdlogits/neuron-lens"


def stem(model_id: str) -> str:
    return model_id.split("/")[-1].lower()


def family(model_id: str) -> str:
    """The model's family, as the release splits its repos (``scripts/release/publish.py``)."""
    s = stem(model_id)
    for f in FAMILIES:  # qwen3.5 before qwen3
        if s.startswith(f + "-"):
            return f
    raise ValueError(f"{model_id}: in none of the families {FAMILIES}")


def homes(model_id: str) -> tuple[str, str, str | None]:
    """``(lens repo, dataset, branch)`` the model's files go to and are read from: its family's repos at main (``None``)."""
    fam = family(model_id)
    return f"{REPO}-{fam}", f"{DATASET}-{fam}", None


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
    """Default lens-fitting corpus stem for ``model_id`` (``daughter`` for Daughter's Chinese poetry vocab, else ``dclm``)."""
    return "daughter" if is_daughter(model_id) else "dclm"


def chat_model(model_id: str) -> str:
    """Model whose chat template renders the chat slice (``act_corpus.py``): its own, except Qwen3/Qwen3.5 bases read
    their post-trained sibling's transcripts so both meet the same text."""
    return model_id.removesuffix("-Base") if model_id.startswith(("Qwen/Qwen3-", "Qwen/Qwen3.5-")) else model_id


def counts_path(model_id: str):
    """``token_counts.py``'s output for this model's tokenizer."""
    return DATA / f"token_counts-{stem(model_id)}.pt"


def bos(tok) -> list[int]:
    """``[bos]`` if the tokenizer starts every document with it (Gemma), else ``[]`` (Qwen3)."""
    return [tok.bos_token_id] if tok.bos_token_id is not None and tok("a")["input_ids"][0] == tok.bos_token_id else []


def chat_open(model_id: str, tok) -> int:
    """First token of a chat transcript: ``<|im_start|>`` for Qwen3, ``~`` for Daughter, else first token of ``User:``."""
    if is_daughter(model_id):
        return tok.convert_tokens_to_ids("~")
    if tok.chat_template:
        if "<|im_start|>" in tok.get_vocab():
            return tok.convert_tokens_to_ids("<|im_start|>")
        out = tok.apply_chat_template([{"role": "user", "content": "a"}], tokenize=True)
        ids = out["input_ids"] if hasattr(out, "keys") else out
        return ids[1] if tok.bos_token_id is not None and ids[0] == tok.bos_token_id else ids[0]
    return tok("User:", add_special_tokens=False)["input_ids"][0]


def half_dtype(config) -> torch.dtype:
    """Half dtype a checkpoint is stored and run in: bf16 (Qwen3, Gemma 4), fp16 (Pythia), or fp32 (Daughter)."""
    if getattr(config, "model_type", None) == "daughter":
        return torch.float32
    dt = getattr(config, "dtype", None)
    dt = getattr(torch, dt) if isinstance(dt, str) else dt
    return dt if dt in (torch.float16, torch.bfloat16) else torch.bfloat16


EAGER_FP32 = "eager_fp32"


def _eager_fp32(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Eager attention with scores and softmax in fp32 (avoids fp16 overflow on Pythia)."""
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
    """Eager attention (for patterns): HF's, or ``eager_fp32`` for fp16."""
    if dtype != torch.float16:
        return "eager"
    _register_eager_fp32()
    return EAGER_FP32


def load_model(model_id: str, dev: str, eager: bool = True, revision: str | None = None):
    """``(lm, stack)`` in its half dtype (eager attention by default, for patterns) and its decoder stack."""
    from relp.adapters import decoder_stack
    from transformers import AutoModelForCausalLM

    dt = half_dtype(AutoConfig.from_pretrained(model_id))
    kw = {"attn_implementation": attn_implementation(dt)} if eager else {}
    lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt, revision=revision, **kw).to(dev).eval().requires_grad_(False)
    return lm, decoder_stack(lm)


def logits(lm, hidden: torch.Tensor) -> torch.Tensor:
    """Final logits in fp32 from the stack's last (normed) hidden state, with Gemma's softcap."""
    x = lm.get_output_embeddings()(hidden).float()
    cap_v = getattr(lm.config.get_text_config(), "final_logit_softcapping", None)
    return torch.tanh(x / cap_v) * cap_v if cap_v else x


def cap(model_id: str, logits: torch.Tensor) -> torch.Tensor:
    """Final softcap on logits (Gemma: ``30 · tanh(x / 30)``); unchanged elsewhere."""
    c = getattr(text_config(model_id), "final_logit_softcapping", None)
    return (torch.tanh(logits.float() / c) * c).to(logits.dtype) if c else logits
