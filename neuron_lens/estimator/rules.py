"""The RelP derivative rules, which both lens estimators take derivatives under, stated for
autograd: ``relp_rules`` applies them to a decoder stack, and the tests use it as the reference for
``neuron_lens.layers``, which writes the same linear maps out by hand, for speed.

RelP (arXiv:2508.21258, as in the R-lens and Drowse's ``lens.relp``) replaces local derivatives by
operation, wherever the operation sits:
- **LN rule:** residual-stream norms hold their ``rsqrt`` constant (Qwen3: the input and
  post-attention norms; Gemma 4 and Olmicro: those and the pre- and post-feedforward norms;
  GPT-NeoX: the input and post-attention norms; OLMo 2/3: the output norms). A LayerNorm
  (GPT-NeoX's) keeps its centring, which is linear: ``γ ⊙ (x − mean x) · r`` with ``r`` held,
  its bias a constant;
- **identity rule:** an activation ``act(g) = g·φ(g)`` is linearised as ``φ(g)·dg``: ``φ = sigmoid``
  for SiLU (in MLPs and experts, after DeltaNet's convolution, in its ``silu(z)``),
  ``φ = (1 + tanh(√(2/π)(g + 0.044715 g³)))/2`` for tanh-GELU (Gemma 4), ``φ = Φ``, the normal
  CDF, for GELU (GPT-NeoX's ungated MLP);
- **half rule:** an elementwise product of two feature-like factors passes half of each factor's
  change (β = 0.5): SwiGLU's ``act(g)·up``; DeltaNet's ``norm(o)·silu(z)`` takes β_o = 0.5 on
  ``norm(o)`` (damping the recurrent-state Jacobian) and β_z = 1.0 on ``silu(z)`` (preserving Euler
  degree-1 conservation, since ``norm(o)`` is degree 0 and ``silu(z)`` under the identity rule is
  degree 1).

Scalar/sigmoid gates and mixing weights keep their true derivative: softmax attention's weights,
gated attention's ``o·σ(gate)`` (Qwen3.5's gate from ``q_proj``'s rows, Olmicro's from its own
projection), DeltaNet's mixing matrix (its q, k, β and decay), a router's weights over its chosen
experts and a shared expert's sigmoid gate; so do per-head/score norms: q/k norms (Drowse's
``include_qk_norms: false``), Gemma 4's weightless value norm, DeltaNet's L2 norms and DeltaNet's
per-head output norm.

Un-normed mixing and routing controls read their input norm's true derivative: where softmax
attention has no q/k norms (GPT-NeoX), the queries and keys read the input norm's own output, true
derivative and all, and the values the LN rule's; likewise gated attention's output gate, a
DeltaNet's un-normed ``a_proj``/``b_proj`` (decay and write strength), and a sparse MLP's router
and shared-expert gate read their input norm's true derivative while the feature paths keep the LN
rule (``_scores_norm``, ``neuron_lens.layers``' docstring has why). With q/k norms the two agree on
queries and keys, so nothing extra is patched for them.

Each rule is written as ``value.detach() + (lin - lin.detach())``: the value is the module's
own output, unchanged, while the derivative is that of ``lin``. Both forward-mode tangents
and reverse-mode gradients follow it, so the S-lens and the R-lens share one rule set, and
the R-lens's backward map is exactly the transpose of the S-lens's forward one.

RelP is the only rule set here: it beat the true Jacobian on the write side (the R-lens
against the J-lens) and on the read side (findings §1, §7).
"""
import contextlib
import math
import sys
import types
from typing import NamedTuple

import torch

HALF_RULE_BETA = 0.5
_GELU_C = math.sqrt(2 / math.pi)


def is_centred(norm) -> bool:
    """A LayerNorm (GPT-NeoX's), which subtracts the mean before it scales; the others are RMSNorms."""
    return isinstance(norm, torch.nn.LayerNorm)


def norm_eps(norm) -> float:
    return norm.variance_epsilon if hasattr(norm, "variance_epsilon") else norm.eps


ZERO_CENTRED = ("Qwen3_5RMSNorm", "Qwen3_5MoeRMSNorm")  # these scale by 1 + weight


def norm_weight(norm) -> torch.Tensor | None:
    """The norm's scale: its weight (``1 + weight`` for Qwen3.5's zero-centred norms), or
    ``None`` for a weightless one (Gemma 4's value norm)."""
    w = getattr(norm, "weight", None)
    return 1.0 + w.float() if w is not None and type(norm).__name__ in ZERO_CENTRED else w


def act_factor(act_fn, g: torch.Tensor) -> torch.Tensor:
    """``φ(g) = act(g) / g`` (identity rule), for the activations ``check_layer`` accepts."""
    name = type(act_fn).__name__.casefold()
    if name in ("siluactivation", "silu"):
        return torch.sigmoid(g)
    if name == "gelutanh":
        return 0.5 * (1 + torch.tanh(_GELU_C * (g + 0.044715 * g.pow(3))))
    if name in ("geluactivation", "gelu"):  # the erf (or tanh) GELU
        if getattr(act_fn, "approximate", "none") == "tanh":
            return 0.5 * (1 + torch.tanh(_GELU_C * (g + 0.044715 * g.pow(3))))
        return 0.5 * (1 + torch.erf(g * 0.5 ** 0.5))
    if name in ("relu", "reluactivation"):
        return (g > 0).to(g.dtype)
    raise ValueError(f"RelP identity rule has no factor for {type(act_fn).__name__}")


def residual_norms(layer) -> list:
    """The norms on the residual and the sublayers' outputs (``anatomy.parts``), which take the LN rule."""
    from neuron_lens.models import anatomy
    return [anatomy.module(layer, n) for n in anatomy.parts(layer).norms]


def attention(layer):
    """A decoder layer's softmax attention: ``self_attn`` (GPT-NeoX's ``attention``)."""
    return layer.self_attn if hasattr(layer, "self_attn") else layer.attention


def mlp_act(mlp):
    """A dense MLP's activation: ``act_fn`` (GPT-NeoX's ``act``)."""
    return mlp.act_fn if hasattr(mlp, "act_fn") else mlp.act


def final_norm(stack):
    """The norm after the last layer: ``norm`` (GPT-NeoX's ``final_layer_norm``)."""
    return stack.norm if hasattr(stack, "norm") else stack.final_layer_norm


def _norm(self, x: torch.Tensor) -> torch.Tensor:
    y = self._rules_orig_forward(x)
    xf = x.float()
    if is_centred(self):
        xf = xf - xf.mean(-1, keepdim=True)
    scale = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm_eps(self)).detach()
    w = norm_weight(self)
    lin = ((1 if w is None else w.float()) * xf * scale).to(y.dtype)
    return y.detach() + (lin - lin.detach())


def _dense(self, x: torch.Tensor) -> torch.Tensor:
    """An ungated MLP (GPT-NeoX's), the identity rule for its activation."""
    g = self.dense_h_to_4h(x)
    lin = g * act_factor(self.act, g).detach()
    return self.dense_4h_to_h(self.act(g).detach() + (lin - lin.detach()))


def _mlp(self, x: torch.Tensor) -> torch.Tensor:
    g, u = self.gate_proj(x), self.up_proj(x)
    act = self.act_fn(g)
    act_lin = g * act_factor(self.act_fn, g).detach()
    da, du = act_lin - act_lin.detach(), u - u.detach()
    prod = (act * u).detach() + HALF_RULE_BETA * (da * u.detach() + act.detach() * du)
    return self.down_proj(prod)


def gate_proj(at):
    """Gated attention's own gate projection (Olmicro's ``attn_gate``), or ``None``."""
    return getattr(at, "attn_gate", None)


def gate_in_q(at) -> bool:
    """``q_proj`` gives, per head, the query's rows and then the output gate's (Qwen3.5)."""
    return hasattr(at, "q_proj") and at.q_proj.weight.shape[0] == 2 * at.config.num_attention_heads * at.head_dim


def is_gated(at) -> bool:
    """Gated attention: an output gate ``σ(gate)`` per channel, from ``q_proj``'s rows (Qwen3.5) or from its own
    projection (Olmicro)."""
    return gate_in_q(at) or gate_proj(at) is not None


def _check_norm(norm, p) -> None:
    if is_centred(norm):
        if len(norm.normalized_shape) != 1 or norm.weight is None:
            raise ValueError("LayerNorms over the last dim, with a scale, are the ones the rules know")
        return
    w = norm_weight(norm)
    shape = (2, 8) if w is None else ((2, *w.shape) if w.ndim >= 2 else (2, w.shape[0]))
    x = torch.randn(*shape, device=p.device, dtype=p.dtype)
    with torch.no_grad():
        y = norm(x).float()
        xf = x.float()
        lin = (1 if w is None else w.float()) * xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm_eps(norm))
    if not torch.allclose(lin, y, rtol=1e-2, atol=1e-2):
        raise ValueError(f"{type(norm).__name__} is not an RMSNorm the rules know")


def check_layer(layer) -> None:
    """Refuse a layer whose norms or activations are not the shapes the rules assume."""
    mlp = layer.mlp
    acts = [mlp.experts.act_fn] + ([mlp.shared_expert.act_fn] if getattr(mlp, "shared_expert", None) else []) \
        if hasattr(mlp, "experts") else [mlp_act(mlp)]
    for act in acts:
        act_factor(act, torch.zeros(1))  # raises for an activation without a rule
    norms = residual_norms(layer)
    if hasattr(layer, "linear_attn"):
        if layer.linear_attn.activation != "silu":
            raise ValueError(f"DeltaNet activation {layer.linear_attn.activation} has no rule")
    else:
        at = attention(layer)
        norms += [getattr(at, n, None) for n in ("q_norm", "k_norm", "v_norm")]
    p = next(layer.parameters())
    for norm in filter(None, norms):
        _check_norm(norm, p)


# ------------------------------------------------------------- gates, DeltaNet, sparse MLPs

def _half(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a · b`` whose derivative passes half of each factor's change (the half rule)."""
    da, db = a - a.detach(), b - b.detach()
    return (a * b).detach() + HALF_RULE_BETA * (da * b.detach() + a.detach() * db)


def _silu_id(x: torch.Tensor) -> torch.Tensor:
    """SiLU under the identity rule: derivative ``σ(x)``."""
    lin = x * torch.sigmoid(x).detach()
    return torch.nn.functional.silu(x).detach() + (lin - lin.detach())


def _hf(module, name: str):
    """A helper function from the module's own modeling file (its RoPE, attention, delta rule), or ``None``."""
    return getattr(sys.modules[type(module).__module__], name, None)


def _eager_attn_inline(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attention_mask, scaling: float):
    """Fallback eager attention (fp32 scores/softmax) for custom modules without HF's ``eager_attention_forward``."""
    g = q.shape[1] // k.shape[1]
    if g > 1:
        k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
    scores = torch.matmul(q.float(), k.float().transpose(2, 3)) * scaling
    T, kv_len = q.shape[2], k.shape[2]
    if attention_mask is not None:
        m = attention_mask[:, :, :, :kv_len]
        scores = scores.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else scores + m.float()
    elif T > 1:
        q_pos = torch.arange(kv_len - T, kv_len, device=scores.device)[:, None]
        k_pos = torch.arange(kv_len, device=scores.device)[None]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
    w = torch.softmax(scores, dim=-1)
    return torch.matmul(w, v.float()).to(q.dtype).transpose(1, 2).contiguous(), w


def _delta_rule_inline(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
                       scale: float) -> torch.Tensor:
    """Autograd-differentiable fp32 gated delta recurrence for custom DeltaNet modules (Sprout bGDN/GDN)."""
    qf = q.float() * scale
    kf, vf, gf, bf = k.float(), v.float(), g.float(), beta.float()
    B, T, Hv, dk = qf.shape
    dv = vf.shape[-1]
    state = qf.new_zeros(B, Hv, dk, dv)
    outs = []
    for t in range(T):
        state = state * gf[:, t].exp()[:, :, None, None]
        k_t, v_t, q_t = kf[:, t], vf[:, t], qf[:, t]
        res = v_t - torch.einsum("bhkv,bhk->bhv", state, k_t)
        state = state + torch.einsum("bhk,bhv->bhkv", bf[:, t, :, None] * k_t, res)
        outs.append(torch.einsum("bhk,bhkv->bhv", q_t, state))
    return torch.stack(outs, dim=1)


def _scores_norm(self, x: torch.Tensor) -> torch.Tensor:
    """An attention's input norm whose scores have no norms of their own: the LN rule's output, for the values; the
    queries and keys read ``_scores_in``, the norm's own output with its true derivative."""
    self._scores_in = self._rules_orig_forward(x)
    return _norm(self, x)


def _qkv_scores(self, x: torch.Tensor) -> torch.Tensor:
    """GPT-NeoX's fused projection (per head the query, key and value rows): the queries and keys from the true
    derivative's input, the values from the LN rule's."""
    q = torch.nn.functional.linear(self._scores_norm._scores_in, self.weight, self.bias)
    v = self._rules_orig_forward(x)
    shape = (*x.shape[:-1], self._heads, 3, -1)
    return torch.cat((q.view(shape)[..., :2, :], v.view(shape)[..., 2:, :]), -2).view(v.shape)


def _proj_scores(self, x: torch.Tensor) -> torch.Tensor:
    """A query or key projection: from the true derivative's input."""
    return self._rules_orig_forward(self._scores_norm._scores_in)


def _gated_attn(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
    """Gated attention with optional SiLU Q/K (TGA), q/k norms (per-head, weightless, or whole-projection), optional
    per-head bilinear routing ``qk_bilinear`` (bTGA), RoPE where the layer has it, true product rule on its gate, and
    the input norm's true derivative feeding the gate (``_scores_norm``)."""
    apply_rotary_pos_emb, eager_attention_forward = _hf(self, "apply_rotary_pos_emb"), _hf(self, "eager_attention_forward")
    shape = hidden_states.shape[:-1]
    scores_in = self._scores_norm._scores_in if hasattr(self, "_scores_norm") else hidden_states
    qn, kn = getattr(self, "q_norm", None), getattr(self, "k_norm", None)
    q_in = scores_in if qn is None else hidden_states
    k_in = scores_in if kn is None else hidden_states
    if gate_in_q(self):
        q = self.q_proj(q_in).view(*shape, -1, self.head_dim * 2)[..., :self.head_dim]
        gate = self.q_proj(scores_in).view(*shape, -1, self.head_dim * 2)[..., self.head_dim:].reshape(*shape, -1)
    else:
        q, gate = self.q_proj(q_in), gate_proj(self)(scores_in)
    k = self.k_proj(k_in)
    if getattr(self, "qk_silu", False):
        q, k = _silu_id(q.float()).to(q.dtype), _silu_id(k.float()).to(k.dtype)
    heads = (*shape, -1, self.head_dim)

    def normed(norm, x):
        if norm is None:
            return x.reshape(heads)
        w = getattr(norm, "weight", None)
        if w is None or w.ndim >= 2 or w.numel() == self.head_dim:
            return norm(x.reshape(heads))
        return norm(x.reshape(*shape, -1)).view(heads)

    q = normed(qn, q)
    k = normed(kn, k)
    B_mat = getattr(self, "qk_bilinear", None)
    if B_mat is not None:
        q = torch.einsum("bthd,hde->bthe", q.float(), B_mat.float()).to(q.dtype)
    q, k = q.transpose(1, 2), k.transpose(1, 2)
    v = self.v_proj(hidden_states).view(heads).transpose(1, 2)
    if position_embeddings is not None and apply_rotary_pos_emb is not None:
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    if eager_attention_forward is not None:
        o, _ = eager_attention_forward(self, q, k, v, attention_mask, scaling=self.scaling)
    else:
        o, _ = _eager_attn_inline(q, k, v, attention_mask, self.scaling)
    o = o.reshape(*shape, -1)
    return self.o_proj(o * torch.sigmoid(gate.float()).to(o.dtype)), None


class DeltaParts(NamedTuple):
    qkv: torch.Tensor  # [C, d]: the q, k, v channels the convolution reads
    z: torch.Tensor  # [Hv·dv, d]: the output gate
    b: torch.Tensor  # [Hv, d]: write strength, β = beta · σ(b x)
    a: torch.Tensor  # [Hv, d]: decay
    out: torch.Tensor  # [d, Hv·dv]
    norm: torch.nn.Module  # the gated output norm
    beta: float  # 2 where β may reach 2 (Olmo Hybrid's ``allow_neg_eigval``: the delta rule's eigenvalues go negative)
    gate_act: str = "silu"  # "silu" (Qwen3.5/Olmo/Olmicro) or "sigmoid" (Sprout)
    B: torch.Tensor | None = None  # [Hk, dk, dk]: optional bilinear QK routing matrix (Sprout bGDN)


def delta_parts(la) -> DeltaParts:
    """A Gated DeltaNet's weights: Qwen3.5's fused ``in_proj_qkv`` and ``in_proj_z``, ``in_proj_b``, ``in_proj_a``, or Olmo
    Hybrid's / Sprout's separate ``q_proj``, ``k_proj``, ``v_proj`` (stacked, cached per weight ptr/dtype) and
    ``g_proj``, ``b_proj``, ``a_proj``."""
    ga, B = getattr(la, "gate_act", "silu"), getattr(la, "qk_bilinear", None)
    if hasattr(la, "in_proj_qkv"):
        return DeltaParts(la.in_proj_qkv.weight, la.in_proj_z.weight, la.in_proj_b.weight, la.in_proj_a.weight,
                          la.out_proj.weight, la.norm, 1.0, ga, B)
    qw, kw, vw = la.q_proj.weight, la.k_proj.weight, la.v_proj.weight
    skip_cache = (getattr(la, "_no_qkv_cache", False) or qw.device.type == "meta"
                  or any(w.is_inference() for w in (qw, kw, vw))
                  or (torch.is_grad_enabled() and any(w.requires_grad for w in (qw, kw, vw))))
    if skip_cache:
        qkv = torch.cat((qw, kw, vw))
    else:
        key = (qw.data_ptr(), kw.data_ptr(), vw.data_ptr(), qw._version, kw._version, vw._version, qw.dtype, qw.device)
        cached = getattr(la, "_qkv_cat_cache", None)
        if cached is None or cached[0] != key:
            with torch.inference_mode(False), torch.no_grad():
                qkv = torch.cat((qw, kw, vw))
            la._qkv_cat_cache = (key, qkv)
        else:
            qkv = cached[1]
    return DeltaParts(qkv, la.g_proj.weight, la.b_proj.weight, la.a_proj.weight, la.o_proj.weight, la.o_norm,
                      2.0 if getattr(la, "allow_neg_eigval", False) else 1.0, ga, B)


def _delta(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    torch_chunk_gated_delta_rule = _hf(self, "torch_chunk_gated_delta_rule")
    F = torch.nn.functional
    B, T, _ = hidden_states.shape
    w = delta_parts(self)
    mixed = F.linear(hidden_states, w.qkv).transpose(1, 2)
    K = self.conv_kernel_size
    mixed = _silu_id(F.conv1d(F.pad(mixed, (K - 1, 0)), self.conv1d.weight, groups=self.conv_dim)).transpose(1, 2)
    q, k, v = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    q, k = q.reshape(B, T, -1, self.head_k_dim), k.reshape(B, T, -1, self.head_k_dim)
    v = v.reshape(B, T, -1, self.head_v_dim)
    scores_in = self._scores_norm._scores_in if hasattr(self, "_scores_norm") else hidden_states
    z = F.linear(scores_in if w.gate_act == "sigmoid" else hidden_states, w.z).reshape(B, T, -1, self.head_v_dim)
    beta = w.beta * F.linear(scores_in, w.b).sigmoid()
    g = -self.A_log.float().exp() * F.softplus(F.linear(scores_in, w.a).float() + self.dt_bias)
    rep = self.num_v_heads // self.num_k_heads
    if w.B is not None or torch_chunk_gated_delta_rule is None:
        q = q.float() * torch.rsqrt(q.float().pow(2).sum(-1, keepdim=True) + 1e-6)
        k = k.float() * torch.rsqrt(k.float().pow(2).sum(-1, keepdim=True) + 1e-6)
        if w.B is not None:
            q = torch.einsum("bthd,hde->bthe", q, w.B.float())
        q, k = q.repeat_interleave(rep, dim=2), k.repeat_interleave(rep, dim=2)
        if torch_chunk_gated_delta_rule is not None:
            o, _ = torch_chunk_gated_delta_rule(q, k, v.float(), g=g, beta=beta, use_qk_l2norm_in_kernel=False)
        else:
            o = _delta_rule_inline(q, k, v, g, beta, self.head_k_dim ** -0.5)
    else:
        q, k = q.repeat_interleave(rep, dim=2), k.repeat_interleave(rep, dim=2)
        o, _ = torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    o = o.float()
    r = torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + w.norm.variance_epsilon)
    on = w.norm.weight.float() * o * r
    if w.gate_act == "sigmoid":
        y = on * torch.sigmoid(z.float())
    else:
        sz = _silu_id(z.float())
        y = (on * sz).detach() + HALF_RULE_BETA * (on - on.detach()) * sz.detach() + on.detach() * (sz - sz.detach())
    return F.linear(y.reshape(B, T, -1).to(hidden_states.dtype), w.out)


def _moe(self, hidden_states):
    F = torch.nn.functional
    B, T, D = hidden_states.shape
    x = hidden_states.view(-1, D)
    scores_in = self._scores_norm._scores_in if hasattr(self, "_scores_norm") else hidden_states
    xs = scores_in.view(-1, D)
    _, w, idx = self.gate(xs)
    out = torch.zeros_like(x)
    ex = self.experts
    for e in idx.unique().tolist():
        tok, slot = torch.where(idx == e)
        gate, up = F.linear(x[tok], ex.gate_up_proj[e]).chunk(2, dim=-1)
        act_lin = gate * act_factor(ex.act_fn, gate).detach()
        act = ex.act_fn(gate).detach() + (act_lin - act_lin.detach())
        eo = F.linear(_half(act, up), ex.down_proj[e])
        out = out.index_add(0, tok, eo * w[tok, slot, None])
    if getattr(self, "shared_expert", None) is not None:
        shared = self.shared_expert(x)
        if getattr(self, "shared_expert_gate", None) is not None:
            shared = torch.sigmoid(self.shared_expert_gate(xs)) * shared  # a one-expert router
        out = out + shared
    return out.view(B, T, D)


@contextlib.contextmanager
def relp_rules(model):
    """Apply the RelP rules to a decoder stack (``model.layers``) for the duration: patch each
    residual norm, dense or sparse MLP (and its shared expert), DeltaNet mixer and gated attention."""
    from neuron_lens.models import anatomy
    patched = []
    for layer in model.layers:
        check_layer(layer)
        patched += [(norm, _norm) for norm in residual_norms(layer)]
        if hasattr(layer, "linear_attn"):
            p = anatomy.parts(layer)
            n1 = None if p.n1 is None else anatomy.module(layer, p.n1)
            if n1 is not None:
                patched = [(m, f) for m, f in patched if m is not n1] + [(n1, _scores_norm)]
                layer.linear_attn._scores_norm = n1
            patched.append((layer.linear_attn, _delta))
        elif is_gated(attention(layer)):
            at = attention(layer)
            p = anatomy.parts(layer)
            n1 = None if p.n1 is None else anatomy.module(layer, p.n1)
            if n1 is not None:
                patched = [(m, f) for m, f in patched if m is not n1] + [(n1, _scores_norm)]
                at._scores_norm = n1
            patched.append((at, _gated_attn))
        elif getattr(attention(layer), "q_norm", None) is None:  # the scores' input norm
            at = attention(layer)
            p = anatomy.parts(layer)
            n1 = None if p.n1 is None else anatomy.module(layer, p.n1)
            if n1 is not None:
                patched = [(m, f) for m, f in patched if m is not n1] + [(n1, _scores_norm)]
                fused = getattr(at, "query_key_value", None)
                projs = [fused] if fused is not None else [at.q_proj, at.k_proj]
                for proj in projs:
                    proj._scores_norm = n1
                    proj._heads = getattr(at.config, "num_attention_heads", None)
                    patched.append((proj, _qkv_scores if proj is fused else _proj_scores))
        if hasattr(layer.mlp, "experts"):
            p = anatomy.parts(layer)
            n2 = None if p.n2 is None else anatomy.module(layer, p.n2)
            if n2 is not None:
                patched = [(m, f) for m, f in patched if m is not n2] + [(n2, _scores_norm)]
                layer.mlp._scores_norm = n2
            patched.append((layer.mlp, _moe))
            if getattr(layer.mlp, "shared_expert", None) is not None:
                patched.append((layer.mlp.shared_expert, _mlp))
        else:
            patched.append((layer.mlp, _mlp if hasattr(layer.mlp, "gate_proj") else _dense))
    for module, _ in patched:
        if "forward" in module.__dict__:
            raise ValueError(f"{type(module).__name__} already has an instance-level forward")
    for module, fn in patched:
        module._rules_orig_forward = module.forward
        module.forward = types.MethodType(fn, module)
    try:
        yield
    finally:
        for module, _ in patched:
            del module.forward  # the instance attribute; the class's forward is back
            del module._rules_orig_forward
            for name in ("_scores_norm", "_scores_in", "_heads"):
                module.__dict__.pop(name, None)
