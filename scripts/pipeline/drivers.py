"""Exact token drivers of every MLP neuron pole, OV neuron pole, QK neuron pole, attention head and expert, in real
contexts (stage 7).

Every kept token (``catalog.kept``) goes into 8 real documents (4 DCLM, 2 code, 2 chat: the first
full-length ones of the activation slices) at position 24, in place of the token there, with the
documents' own 16 tokens after it; results are averaged over the documents (findings §7). Eager
attention, bf16; an fp32 rerun through L9 kept 98-99% of a pole's top 20 (§7,
``checks/drivers_precision.py``, which imports this pass's documents, order and reductions). Attention is
causal, so the first 24 positions don't depend on the token: they run once per document and every pass
continues from their cache.

- **MLP neurons** (``mlp_neurons/drivers/L<layer>.parquet``): per pole, the 64 tokens with the largest
  activation at their own position (``drivers``), and summed over it and the 16 after
  (``drivers_sum``). A − pole's drivers are the most negative activations.
- **OV neurons** (``ov_neurons/drivers/L<layer>.parquet``, a gated mixer's channels,
  ``neuron_lens.ov_neurons``): the same two lists of their activations, the output projection's input, with the
  heads: at the token the channel's gate and query side (and the value it reads from itself), summed over the 16
  after also where later positions read the token's value.
- **QK neurons** (``qk_neurons/drivers/L<layer>.parquet``, a Gated DeltaNet's query and key channels,
  ``neuron_lens.qk_neurons``): the same two lists (``drivers``, ``drivers_sum``) in long format (``side="k"`` `+`/`−`
  then ``side="q"`` `+`/`−`), with the heads. The delta rule runs exactly in fp32 from the memory and the
  convolution's inputs each document's prefix left (``qk_neurons.sides``): a key at the token, and summed over the
  16 after also where the convolution carries it into later keys; a read at the token, of what the prefix and the
  token wrote, and summed over the 16 after also where later positions read what the token wrote.
- **Heads** (``heads/drivers.parquet``): the 64 tokens with the largest output norm
  ``|W_O^h z|`` at their own position, as the query (``drivers``), and the 64 that receive the most
  attention from the 16 positions after them, as the key (``keys``), the mean over those queries. A Gated DeltaNet's
  heads attend through their mixing matrix ``A`` (``o = A v``), read as ``06_activations.py`` reads it: ``|A|``, each
  row at unit sum, from the mixer's input over the whole document (the prefix's, kept from its pass, and the pass's).
- **Experts** (``experts/drivers.parquet``, a sparse model's, with the heads: an expert is a unit as a head is,
  ``06_activations.py``): the 64 tokens with the largest norm of the expert's output ``ρ · W_down,e (act(g) ⊙ u)`` at
  their own position (``drivers``), and the 64 with the largest routing weight ``ρ`` to it there (``routes``: the
  router's side, as a head's ``keys`` are its pattern's), each 0 in a document where the token doesn't route to it.

Gemma 4 12B (``NEURON_LENS_MODEL=google/gemma-4-12B``): per-layer head sizes, and each head's
output as it reaches the residual (the post-attention norm's weight and its scale at the token).

A sparse MLP's MLP neurons (``neuron_lens.experts``): a routed neuron's activation is 0 in a document where the token,
or a position after it, isn't routed to its expert, and the means over the documents count those zeros: a driver is a
token that both routes to the expert and drives the neuron there. ``--layers a-b`` takes the MLP neurons of those layers
alone,
the heads and experts with the group from layer 0 (the top lists take ``f · P · TOP · 8 · 2`` bytes a layer on the device: 270 MB
for Qwen3.5-35B-A3B's 131,584 neurons, 10.8 GB for its 40 layers beside 67 GB of weights).

    python scripts/pipeline/drivers.py [--layers a-b] [--only qk] [--tokens N]

``--only qk`` takes the QK neurons alone, with no MLP neuron, head, OV neuron or expert table (a released
catalog gaining QK neurons, ``catalog_queue.sh``'s ``APPEND=qk``), in the eager attention the heads take, so its
tables are the heads group's (bf16's rounding differs between attention kernels, enough to reorder near ties).
``--tokens N`` is a smoke test: the first N tokens of the sweep, writing their tables.
"""
import argparse
import copy
import gc
import time

import torch
import torch.nn.functional as F

from relp.kernels import cuda as cuda_kernels, mps as mps_kernels
from relp.layers import delta_pattern_prefix, delta_pattern_suffix_key
from relp.layers.deltanet import (
    _conv_eager,
    _decay_mask,
    _l2,
    _unit_tril_inv,
    promote_work_dtype,
)
from relp.rules import attention, delta_parts

from neuron_lens import device as dev_util
from neuron_lens.models import anatomy, experts, geometry, projections, registry
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons
from neuron_lens.data.catalog import (
    MODEL,
    TOP,
    expert_keys,
    expert_table,
    head_keys,
    head_table,
    kept,
    neuron_keys,
    neuron_table,
    put,
    qk_sided_keys,
    tokenizer,
    write,
    write_heads,
)
from neuron_lens.data.corpus import act_file, act_slices, lens_docs

SLICES = {"free": 4, "prompted": 2, "dialogue": 2} if registry.is_daughter(MODEL) else {"dclm": 4, "code": 2, "chat": 2}
SEQ = min(128, getattr(registry.text_config(MODEL), "max_position_embeddings", 128))  # the documents' length: full-length ones are typical text
AT, AFTER = 24, 16
MERGE_EVERY = 4  # batches buffered before merging MLP top-k (cuts large-table topk work 4×)


def _merge_every(device, batch: int, bpb: int) -> int:
    """Size ``pending`` merge cadence from post-allocation free device memory so buffering never OOMs."""
    target_every = min(32, max(MERGE_EVERY, 256 // max(1, batch))) if batch <= 16 else MERGE_EVERY
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(dev)
        budget = max(0, min(2 * 2**30, int(0.15 * free_b)))
    elif dev.type == "mps":
        total_b = dev_util.total_memory(dev) or 2**30
        budget = max(0, min(2**30, int(0.10 * total_b)))
    else:
        budget = 2**30
    return max(1, min(target_every, budget // max(1, bpb)))


def put_drivers(cols: dict, name: str, ids: torch.Tensor, val: torch.Tensor) -> None:
    """A ranked list of drivers (``put``), where a token whose mean is non-positive or non-finite drives nothing:
    matches ``activations.py`` and ``firings.py`` (positive activations only, so dead or one-sided poles stay empty)."""
    none = (~torch.isfinite(val)) | (val <= 0)
    put(cols, name, ids.masked_fill(none, -1), val.masked_fill(none, float("nan")))


def documents(dev) -> torch.Tensor:
    """``[8, AT + 1 + AFTER]``: the documents the tokens go into, up to the last position read."""
    tok = tokenizer()
    rows = []
    for name, k in SLICES.items():
        rows += lens_docs(act_file(name), tok, 4 * k, SEQ, SEQ)[:k]
    return torch.tensor(rows, device=dev)[:, :AT + 1 + AFTER]


def token_order() -> torch.Tensor:
    """Every kept token, in the order of the sweep (which breaks ties among equal activations)."""
    keep = kept()
    return keep[torch.randperm(len(keep), generator=torch.Generator().manual_seed(0))]


def repeat(cache, n: int, *, skip_linear: bool = False) -> None:
    """The prefix's cache for each of ``n`` tokens, document-major: HF's ``batch_repeat_interleave``, which a linear
    attention layer's states (a DeltaNet's: its convolution's and its memory's) and ``SproutCache`` lack.
    With ``skip_linear=True``, linear/DeltaNet states are cleared (populated on demand via ``SharedLinearScratch``)."""
    if not hasattr(cache, "layers") and hasattr(cache, "key_cache"):
        for states in (cache.key_cache, cache.value_cache):
            for i, s in enumerate(states):
                if s is not None:
                    states[i] = s.repeat_interleave(n, 0)
        for states in (cache.conv_states, cache.recurrent_states):
            for i, s in enumerate(states):
                if s is not None:
                    states[i] = None if skip_linear else s.repeat_interleave(n, 0)
        return
    for layer in cache.layers:
        if hasattr(layer, "recurrent_states"):
            for i in range(layer.number_of_states):
                for states in (layer.conv_states, layer.recurrent_states):
                    if states[i] is not None:
                        states[i] = None if skip_linear else states[i].repeat_interleave(n, 0)
        else:
            layer.batch_repeat_interleave(n)


def snapshot_cache(cache, prefix) -> list:
    """Save pre-expanded prefix KV references and unexpanded ``[D, ...]`` DeltaNet prefix states so full
    batches reuse one cache without ``copy.deepcopy``, ``repeat_interleave``, or full-batch clones."""
    if not hasattr(cache, "layers") and hasattr(cache, "key_cache"):
        cache.readonly = True
        return [("sprout", list(cache.key_cache), list(cache.value_cache),
                 list(prefix.conv_states), list(prefix.recurrent_states), int(prefix._seen))]
    snap = []
    for layer, pre in zip(cache.layers, prefix.layers):
        if hasattr(layer, "recurrent_states"):
            n = layer.number_of_states
            cum_lin = getattr(pre, "cumulative_length_linear", None)
            snap.append(("rec",
                         [None if pre.conv_states[i] is None else pre.conv_states[i] for i in range(n)],
                         [None if pre.recurrent_states[i] is None else pre.recurrent_states[i] for i in range(n)],
                         cum_lin.clone() if torch.is_tensor(cum_lin) else cum_lin))
        else:
            snap.append(("kv", layer.keys, layer.values, getattr(layer, "cumulative_length", None)))
    return snap


def restore_cache(cache, snap: list, batch: int, *, skip_linear: bool = False) -> None:
    """Reset ``cache`` back to its pre-expanded prefix state, restoring DeltaNet states in place
    (or leaving them cleared when ``skip_linear=True`` for ``SharedLinearScratch``)."""
    if snap and snap[0][0] == "sprout":
        _, kc, vc, cs, rs, seen = snap[0]
        cache._seen = seen
        if cache.readonly:
            return
        cache.key_cache[:] = kc
        cache.value_cache[:] = vc
        if skip_linear:
            for states in (cache.conv_states, cache.recurrent_states):
                for i in range(len(states)):
                    states[i] = None
            return
        for states, pre_list in ((cache.conv_states, cs), (cache.recurrent_states, rs)):
            for i, src in enumerate(pre_list):
                if src is None:
                    states[i] = None
                elif states[i] is not None and states[i].is_contiguous() and states[i].shape[0] == src.shape[0] * batch:
                    states[i].view(src.shape[0], batch, *src.shape[1:]).copy_(src.unsqueeze(1))
                else:
                    states[i] = src.repeat_interleave(batch, 0)
        return
    for layer, entry in zip(cache.layers, snap):
        if entry[0] == "rec":
            if not skip_linear:
                for i, (c, r) in enumerate(zip(entry[1], entry[2])):
                    for states, src in ((layer.conv_states, c), (layer.recurrent_states, r)):
                        if src is None:
                            states[i] = None
                        elif states[i] is not None and states[i].is_contiguous() and states[i].shape[0] == src.shape[0] * batch:
                            states[i].view(src.shape[0], batch, *src.shape[1:]).copy_(src.unsqueeze(1))
                        else:
                            states[i] = src.repeat_interleave(batch, 0)
            if entry[3] is not None:
                if torch.is_tensor(layer.cumulative_length_linear):
                    layer.cumulative_length_linear.copy_(entry[3])
                else:
                    layer.cumulative_length_linear = entry[3]
        else:
            layer.keys, layer.values = entry[1], entry[2]
            if entry[3] is not None:
                layer.cumulative_length = entry[3]


class SharedLinearScratch:
    """Shares one reusable ``[D·B, ...]`` conv-state and recurrent-state scratch tensor per distinct state shape
    across all DeltaNet layers during ``drivers.py`` sweeps. A per-layer pre-hook populates ``cache`` from
    ``prefix`` right before layer ``l`` runs and a post-hook clears the layer's reference right after so only
    one layer's expanded DeltaNet state is ever resident in VRAM."""

    def __init__(self, cache, prefix, batch: int):
        self.cache = cache
        self.prefix = prefix
        self.batch = batch
        self._is_sprout = (not hasattr(cache, "layers")) and hasattr(cache, "key_cache")
        self._conv: dict[tuple, torch.Tensor] = {}
        self._rec: dict[tuple, torch.Tensor] = {}
        self.hooks: list = []

    def _fill(self, pool: dict[tuple, torch.Tensor], state_idx: int, src: torch.Tensor | None) -> torch.Tensor | None:
        if src is None:
            return None
        key = (state_idx, tuple(src.shape), src.dtype, src.device)
        D = src.shape[0]
        target = (D * self.batch, *src.shape[1:])
        buf = pool.get(key)
        if buf is None or buf.shape != target:
            buf = torch.empty(target, dtype=src.dtype, device=src.device)
            pool[key] = buf
        buf.view(D, self.batch, *src.shape[1:]).copy_(src.unsqueeze(1))
        return buf

    def _enter(self, l: int) -> None:
        if self._is_sprout:
            self.cache.conv_states[l] = self._fill(self._conv, 0, self.prefix.conv_states[l])
            self.cache.recurrent_states[l] = self._fill(self._rec, 0, self.prefix.recurrent_states[l])
            return
        layer, pre = self.cache.layers[l], self.prefix.layers[l]
        for i in range(layer.number_of_states):
            layer.conv_states[i] = self._fill(self._conv, i, pre.conv_states[i])
            layer.recurrent_states[i] = self._fill(self._rec, i, pre.recurrent_states[i])

    def _exit(self, l: int) -> None:
        if self._is_sprout:
            self.cache.conv_states[l] = None
            self.cache.recurrent_states[l] = None
            return
        layer = self.cache.layers[l]
        for i in range(layer.number_of_states):
            layer.conv_states[i] = None
            layer.recurrent_states[i] = None

    def clear_cache_refs(self) -> None:
        """Drop all linear-state references from ``self.cache`` (also safe after early ``_Stop``)."""
        if self._is_sprout:
            for l in range(len(self.cache.conv_states)):
                self.cache.conv_states[l] = None
                self.cache.recurrent_states[l] = None
            return
        for layer in self.cache.layers:
            if hasattr(layer, "recurrent_states"):
                for i in range(layer.number_of_states):
                    layer.conv_states[i] = None
                    layer.recurrent_states[i] = None

    def attach(self, model) -> "SharedLinearScratch":
        self.clear_cache_refs()
        for l, lay in enumerate(model.layers):
            is_lin = (
                (self._is_sprout and (self.prefix.conv_states[l] is not None or self.prefix.recurrent_states[l] is not None))
                or (not self._is_sprout and l < len(self.cache.layers) and hasattr(self.cache.layers[l], "recurrent_states"))
            )
            if not is_lin:
                continue
            mixer = anatomy.module(lay, anatomy.parts(lay).mixer)
            self.hooks.append(mixer.register_forward_pre_hook(
                lambda m, a, kw, l=l: self._enter(l), with_kwargs=True, prepend=True,
            ))
            self.hooks.append(mixer.register_forward_hook(lambda m, a, o, l=l: self._exit(l)))
        return self

    def remove(self) -> None:
        self.clear_cache_refs()
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        self._conv.clear()
        self._rec.clear()


def _delta_suffix_key_with_qk(pre: dict, x_suf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact ``delta_pattern_suffix_key`` that also returns unrouted ``(qn_raw, kn_raw)`` ``[DB, S, kd]``
    so bGDN K/Q drivers share ``q_proj``/``k_proj``/``conv1d``/``silu``/``L2`` with ``delta_hook``."""
    spec = pre["spec"]
    work = promote_work_dtype(x_suf.dtype)
    D, hk, P, dk = (int(s) for s in pre["kh_p"].shape)
    DB, S = int(x_suf.shape[0]), int(x_suf.shape[1])
    B = DB // D
    hv = spec.num_v_heads
    rep = hv // hk
    kd = hk * dk
    wc_qk = pre["wc_qk"]
    mixed_s = F.linear(x_suf, pre["w_qk"].to(x_suf.dtype)).to(work)  # [DB, S, 2*kd]
    tail = pre["conv_tail"]
    c_s = _conv_eager(mixed_s, wc_qk, tail if int(tail.shape[1]) > 0 else None)
    q0_s, k0_s = F.silu(c_s).split([kd, kd], dim=-1)
    qn_raw = _l2(q0_s.view(DB, S, hk, dk), spec.eps)[0]
    kn_raw = _l2(k0_s.view(DB, S, hk, dk), spec.eps)[0]
    qn_s = qn_raw if spec.B is None else torch.einsum("bthk,hke->bthe", qn_raw, spec.B.to(work))
    qh_s = (qn_s * (dk ** -0.5)).transpose(1, 2)  # [DB, Hk, S, dk]
    kh_s = kn_raw.transpose(1, 2)
    beta_s = (spec.beta_scale * torch.sigmoid(F.linear(x_suf, spec.w_b.to(x_suf.dtype)).to(work))).transpose(1, 2)
    g_s = (
        -spec.A_log.to(work).exp()
        * F.softplus(F.linear(x_suf, spec.w_a.to(x_suf.dtype)).to(work) + spec.dt_bias.to(work))
    ).transpose(1, 2)
    g_s_cum = g_s.cumsum(dim=-1)
    gam_ss, strict_ss = _decay_mask(g_s_cum, g_s_cum, 0)
    kk_ss = (kh_s @ kh_s.mT).repeat_interleave(rep, dim=1)
    L_ss = torch.eye(S, device=x_suf.device, dtype=work) + beta_s[..., None] * (kk_ss * gam_ss * strict_ss)
    Linv_ss = _unit_tril_inv(L_ss)
    W_as = (qh_s[:, :, 1:] @ kh_s.mT).repeat_interleave(rep, dim=1) * gam_ss[:, :, 1:]  # [DB, Hv, S-1, S]
    M_as = W_as @ Linv_ss
    A_as = M_as * beta_s[:, :, None, :]
    if P == 0:
        key = (A_as[..., 0].abs() / A_as.abs().sum(dim=-1).clamp_min(1e-30)).mean(dim=-1)
    else:
        g_s_exp = g_s_cum.exp()[..., None]
        qh_rep = qh_s[:, :, 1:].repeat_interleave(rep, dim=1) if rep > 1 else qh_s[:, :, 1:]
        kh_rep = kh_s.repeat_interleave(rep, dim=1) if rep > 1 else kh_s
        q_eff = qh_rep * g_s_exp[:, :, 1:] - M_as @ (kh_rep * (beta_s[..., None] * g_s_exp))
        q_eff_d = q_eff.view(D, B, hv, S - 1, dk).transpose(1, 2).reshape(D, hv, B * (S - 1), dk)
        A_ap = (q_eff_d @ pre["K_pre_M"]).view(D, hv, B, S - 1, P).transpose(1, 2).reshape(DB, hv, S - 1, P)
        key = (A_as[..., 0].abs() / (A_ap.abs().sum(dim=-1) + A_as.abs().sum(dim=-1)).clamp_min(1e-30)).mean(dim=-1)
    return key, qn_raw.reshape(DB, S, kd), kn_raw.reshape(DB, S, kd)


def _delta_suffix_key_from_proj(
    pre: dict,
    qh_s: torch.Tensor,
    kh_s: torch.Tensor,
    beta_s: torch.Tensor,
    g_s: torch.Tensor,
) -> torch.Tensor:
    """Exact ``delta_pattern_suffix_key`` given precomputed ``(qh_s, kh_s, beta_s, g_s)`` from ``qk_hook``."""
    spec = pre["spec"]
    work = pre["kh_p"].dtype
    qh_s, kh_s, beta_s, g_s = qh_s.to(work), kh_s.to(work), beta_s.to(work), g_s.to(work)
    D, hk, P, dk = (int(s) for s in pre["kh_p"].shape)
    DB, _, S, _ = (int(s) for s in qh_s.shape)
    B = DB // D
    hv = spec.num_v_heads
    rep = hv // hk
    g_s_cum = g_s.cumsum(dim=-1)
    gam_ss, strict_ss = _decay_mask(g_s_cum, g_s_cum, 0)
    kk_ss = (kh_s @ kh_s.mT).repeat_interleave(rep, dim=1)
    L_ss = torch.eye(S, device=qh_s.device, dtype=work) + beta_s[..., None] * (kk_ss * gam_ss * strict_ss)
    Linv_ss = _unit_tril_inv(L_ss)
    W_as = (qh_s[:, :, 1:] @ kh_s.mT).repeat_interleave(rep, dim=1) * gam_ss[:, :, 1:]  # [DB, Hv, S-1, S]
    M_as = W_as @ Linv_ss
    A_as = M_as * beta_s[:, :, None, :]
    if P == 0:
        return (A_as[..., 0].abs() / A_as.abs().sum(dim=-1).clamp_min(1e-30)).mean(dim=-1)
    g_s_exp = g_s_cum.exp()[..., None]
    qh_rep = qh_s[:, :, 1:].repeat_interleave(rep, dim=1) if rep > 1 else qh_s[:, :, 1:]
    kh_rep = kh_s.repeat_interleave(rep, dim=1) if rep > 1 else kh_s
    q_eff = qh_rep * g_s_exp[:, :, 1:] - M_as @ (kh_rep * (beta_s[..., None] * g_s_exp))
    q_eff_d = q_eff.view(D, B, hv, S - 1, dk).transpose(1, 2).reshape(D, hv, B * (S - 1), dk)
    A_ap = (q_eff_d @ pre["K_pre_M"]).view(D, hv, B, S - 1, P).transpose(1, 2).reshape(DB, hv, S - 1, P)
    return (A_as[..., 0].abs() / (A_ap.abs().sum(dim=-1) + A_as.abs().sum(dim=-1)).clamp_min(1e-30)).mean(dim=-1)


def _qk_sides_with_proj(la, x: torch.Tensor, state: tuple) -> tuple[dict, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Exact ``qk_neurons.sides(la, x, state=state)`` that also returns ``(qh_s, kh_s, beta_s, g_s)``
    so ``delta_hook`` skips redundant QKV/conv/L2/beta/g projections on standard GDN layers."""
    w = delta_parts(la)
    hk, hv, dk, dv = la.num_k_heads, la.num_v_heads, la.head_k_dim, la.head_v_dim
    C, rep = hk * dk, hv // hk
    B, T = x.shape[:2]
    xf = x.float()
    xq = x if x.dtype == w.qkv.dtype else x.to(w.qkv.dtype)
    mixed = F.linear(xq, w.qkv).float()  # [B, T, 2C + Hv·dv]
    cw = la.conv1d.weight.float()
    if xf.is_cuda and cuda_kernels.available():
        tail = state[1].float().transpose(1, 2)
        c = cuda_kernels.causal_conv1d_ntc(mixed, cw.squeeze(1), tail)
    else:
        mt = mixed.transpose(1, 2)
        t0 = state[1].float()
        if t0.shape[0] != B:
            t0 = t0.repeat_interleave(B // t0.shape[0], 0)
        c = F.conv1d(torch.cat([t0, mt], -1), cw, groups=cw.shape[0]).transpose(1, 2)
    a = F.silu(c)
    qn = _l2(a[..., :C].reshape(B, T, hk, dk))[0]
    q_use = qn if w.B is None else torch.einsum("bthk,hke->bthe", qn, w.B.float())
    q = q_use * (dk ** -0.5)
    k = _l2(a[..., C:2 * C].reshape(B, T, hk, dk))[0]
    v = a[..., 2 * C:].reshape(B, T, hv, dv)
    beta = w.beta * F.linear(xf, w.b.float()).sigmoid()  # [B, T, Hv]
    g = -la.A_log.float().exp() * F.softplus(F.linear(xf, w.a.float()) + la.dt_bias.float())
    xz = x if x.dtype == w.z.dtype else x.to(w.z.dtype)
    z_pre = F.linear(xz, w.z).float().reshape(B, T, hv, dv)
    gate = w.norm.weight.float() * (torch.sigmoid(z_pre) if w.gate_act == "sigmoid" else F.silu(z_pre))
    eps = getattr(w.norm, "variance_epsilon", getattr(w.norm, "eps", 1e-6))
    if xf.is_cuda and cuda_kernels.available():
        rule = cuda_kernels.delta_sides
    elif xf.is_mps and mps_kernels.available() and mps_kernels.supports_delta_sides(dk, dv):
        rule = mps_kernels.delta_sides
    else:
        rule = qk_neurons._rule
    s0 = state[0]
    if s0 is not None and rule is qk_neurons._rule and s0.shape[0] != B:
        s0 = s0.repeat_interleave(B // s0.shape[0], 0)
    _, read, _, _, _ = rule(k, q, v, beta, g.exp(), gate, eps, s0, False, False)
    read = read * q.reshape(B, T, C).sign()
    bk = beta.view(B, T, hk, rep).mean(-1).repeat_interleave(dk, -1)
    sides = {"key": bk * k.reshape(B, T, C), "read": read}
    proj = (q.transpose(1, 2), k.transpose(1, 2), beta.transpose(1, 2), g.transpose(1, 2))
    return sides, proj


def pole_drivers(a: torch.Tensor) -> dict[str, torch.Tensor]:
    """A pass's neuron activations from the token on, ``[D, B, 1 + AFTER, f]``, reduced as the drivers
    rank them and averaged over the documents: at the token, and summed over it and the 16 after."""
    return {"at": a[:, :, 0].float().mean(0), "sum": a.sum(2, dtype=torch.float32).mean(0)}  # [B, f]


def sparse_drivers(r: experts.Routed, D: int, B: int) -> dict[str, torch.Tensor]:
    """``pole_drivers`` from a sparse MLP's pass (``experts.Routed``, rows document-major as the batch is flattened):
    a routed neuron's activation is 0 in the documents whose token doesn't route to its expert, which the means count."""
    f, E, I, Tp = r.width, r.E, r.I, r.n // (D * B)
    db, t = r.rows // Tp, r.rows % Tp
    row_key = (db % B) * E + r.expert  # [M]: row-wise scatter into [B·E, I], avoiding [M, I] cols allocation
    dev = r.act.device
    out = {}
    for name, m_idx in (("at", t == 0), ("sum", None)):
        buf = torch.zeros(B * E, I, device=dev)
        if m_idx is None:
            buf.index_add_(0, row_key, r.act)
        else:
            buf.index_add_(0, row_key[m_idx], r.act[m_idx])
        mat = torch.zeros(B, f, device=dev)
        mat[:, :E * I] = buf.view(B, E * I) / D
        out[name] = mat
    if r.shared is not None:
        sh = r.shared.view(D, B, Tp, -1)
        for name, v in pole_drivers(sh).items():
            out[name][:, E * I:] = v
    return out


def expert_drivers(mlp, r: experts.Routed, D: int, B: int, *, only_at0: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """``[E, B]`` each: every expert's output norm and routing weight at the token's position, averaged over the
    documents (0 where the token doesn't route to it), from a sparse MLP's pass (rows document-major)."""
    Tp = r.n // (D * B)
    if only_at0 or Tp <= 1:
        rows, exp, act, weight = r.rows, r.expert, r.act, r.weight
    else:
        at0 = (r.rows % Tp) == 0
        rows, exp, act, weight = r.rows[at0], r.expert[at0], r.act[at0], r.weight[at0]
    key = ((rows // Tp) % B) * r.E + exp
    norm = experts.outputs(mlp, exp, act, norms=True)
    out = [
        torch.zeros(B * r.E, device=norm.device, dtype=v.dtype).index_add_(0, key, v).view(B, r.E).T / D
        for v in (norm, weight)
    ]
    return out[0], out[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=64, help="tokens per pass, each in every document")
    ap.add_argument("--device", default=dev_util.default())
    ap.add_argument("--layers", default=None,
                    help="a-b: the MLP neurons of these layers alone (default all), the heads with the group from layer 0")
    ap.add_argument("--only", choices=["qk", "kq", "ov", "synthetic"], default=None,
                    help="qk: QK neurons alone; kq: K and Q neurons alone; ov: OV neurons alone; synthetic: K, Q and OV neurons")
    ap.add_argument("--tokens", type=int, default=None, help="a smoke test over the sweep's first N tokens")
    args = ap.parse_args()
    dev = args.device
    dev_util.enable_tf32(dev)
    docs = documents(dev)
    D = len(docs)
    L = registry.text_config(MODEL).num_hidden_layers
    lo, hi = (0, L - 1) if args.layers is None else map(int, args.layers.split("-"))
    only = args.only
    layers, heads = ([], False) if only else (list(range(lo, hi + 1)), lo == 0)
    lm, model = registry.load_model(MODEL, dev, eager=heads or bool(only))  # eager attention when collecting heads (and their QK/KQ neurons)
    del lm
    gc.collect()
    dev_util.empty_cache(dev)
    cfg = model.config
    P, signs = geometry.n_poles(MODEL), geometry.signs(MODEL)
    f, H, d = experts.stack_width(model), geometry.max_heads(MODEL), cfg.hidden_size
    nl = {l: i for i, l in enumerate(layers)}
    geo = geometry.layout(MODEL)  # heads: a grid of H a layer, each layer's first
    if heads:
        gram = []
        for m, g in zip(model.layers, geo):
            w = projections.head_write(m).view(d, g.q_heads, g.head_dim)
            if hasattr(m, "attn_gain"):
                w = w * float(m.attn_gain())
            gram.append(torch.einsum("dhi,dhj->hij", w, w))  # |W_O^h z|² = zᵀ G_h z
            del w
    else:
        gram = []
    al = {l: i for i, l in enumerate(ov_neurons.layers(MODEL))} if heads or only in ("ov", "synthetic") else {}  # OV neurons
    fa = ov_neurons.width(MODEL) if al else 0  # on the grid, each layer's first (ov_neurons.width)
    ql = {l: i for i, l in enumerate(qk_neurons.layers(MODEL))} if heads or only == "qk" else {}  # QK neurons, with the heads
    fq = qk_neurons.width(MODEL) if ql else 0  # each side on the grid, the key sides then the query sides
    kl = {l: i for i, l in enumerate(kq_neurons.layers(MODEL))} if (heads or only in ("kq", "synthetic")) and kq_neurons.built(MODEL) else {}
    fk, fqq = (kq_neurons.width(MODEL, "k"), kq_neurons.width(MODEL, "q")) if kl else (0, 0)
    xl = {l: i for i, l in enumerate(l for l, m in enumerate(model.layers) if anatomy.parts(m).sparse)} if heads else {}
    E = model.layers[next(iter(xl))].mlp.experts.num_experts if xl else 0  # experts, with the heads
    best = {k: torch.full(shape, -torch.inf, device=dev) for k, shape in
            (("at", (len(layers), P, f, TOP)), ("sum", (len(layers), P, f, TOP)), ("h_out", (L, H, TOP)), ("h_key", (L, H, TOP)))
            + ((("ov_at", (len(al), 2, fa, TOP)), ("ov_sum", (len(al), 2, fa, TOP))) if al else ())
            + ((("qk_at", (len(ql), 2, 2 * fq, TOP)), ("qk_sum", (len(ql), 2, 2 * fq, TOP))) if ql else ())
            + ((("k_at", (len(kl), 2, fk, TOP)), ("k_sum", (len(kl), 2, fk, TOP)),
                ("q_at", (len(kl), 2, fqq, TOP)), ("q_sum", (len(kl), 2, fqq, TOP))) if kl else ())
            + ((("x_out", (len(xl), E, TOP)), ("x_route", (len(xl), E, TOP))) if xl else ())}
    best_ids = {k: torch.zeros(v.shape, dtype=torch.int32, device=dev) for k, v in best.items()}
    cur, stash = {}, {}
    bpb = (len(layers) * f + len(al) * fa + len(ql) * (2 * fq) + len(kl) * (fk + fqq)) * 2 * args.batch * 4
    merge_every = _merge_every(dev, args.batch, bpb)
    pending: dict[tuple[str, int, tuple[int, ...]], list[tuple[torch.Tensor, torch.Tensor]]] = {}

    def merge(key: str, l, val: torch.Tensor, ids: torch.Tensor) -> None:  # val [rows, B]; l indexes best[key]
        cur_b = best[key][l]
        v, j = torch.cat([cur_b, val], -1).topk(TOP, dim=-1)
        best_ids[key][l] = torch.cat([best_ids[key][l], ids.expand_as(val)], -1).gather(-1, j)
        best[key][l] = v

    def flush_pending(slot: tuple[str, int, tuple[int, ...]] | None = None) -> None:
        slots = [slot] if slot is not None else list(pending)
        for k in slots:
            buf = pending.get(k)
            if not buf:
                continue
            key, row, sg = k
            vt = (buf[0][0] if len(buf) == 1 else torch.cat([x[0] for x in buf], 0)).T.contiguous()  # [rows, B_buf]
            ids = buf[0][1] if len(buf) == 1 else torch.cat([x[1] for x in buf], 0)  # [B_buf]
            buf.clear()
            for p, sign in enumerate(sg):
                merge(key, (row, p, slice(0, vt.shape[0])), vt if sign == 1 else -vt, ids)

    def drivers(l: int, reduced: dict, site: str = "mlp") -> None:
        ids = cur["ids_i32"]
        if site == "mlp":
            row, pre, sg = nl[l], "", signs
        else:
            row, pre, sg = {
                "ov": (al.get(l), "ov_", (1, -1)),
                "qk": (ql.get(l), "qk_", (1, -1)), "k": (kl.get(l), "k_", (1, -1)), "q": (kl.get(l), "q_", (1, -1)),
            }[site]
        for key, v in reduced.items():
            slot = (pre + key, row, sg)
            buf = pending.setdefault(slot, [])
            buf.append((v, ids))
            if len(buf) >= merge_every:
                flush_pending(slot)

    def out_hook(l: int):
        if l in al and ov_neurons.fitted(MODEL, l):
            ov_b = ov_neurons.basis(MODEL, l, dev)
            nh, hd = ov_b["W"].shape[:2]
            live_m = ov_b["live"].view(nh, hd).to(dev, torch.float32)
            W_live = ov_b["W"] * live_m[:, :, None]
            Wt = W_live.mT.contiguous()
            bias = (-torch.einsum("hcd,hd->hc", W_live, ov_b["mu"])).reshape(1, 1, -1)
        else:
            Wt = bias = None

        def hook(m, x):
            if heads:
                stash[l] = x[0]
            if l in al:
                if Wt is not None:
                    N, T = x[0].shape[:2]
                    yf = x[0].reshape(N * T, nh, hd).float().transpose(0, 1)
                    y = torch.bmm(yf, Wt).transpose(0, 1).reshape(N, T, nh * hd) + bias
                else:
                    y = x[0]
                drivers(l, pole_drivers(y.unflatten(0, (D, -1))), "ov")
        return hook

    def sparse(l: int, mlp, r: experts.Routed) -> None:  # a sparse layer's MLP neurons, and its experts with the heads
        if l in nl:
            drivers(l, sparse_drivers(r, D, len(cur["ids"])))
        if l in xl:
            for key, v in zip(("x_out", "x_route"), expert_drivers(mlp, r, D, len(cur["ids"]), only_at0=(l not in nl))):
                merge(key, xl[l], v, cur["ids_i32"])

    def neuron(l: int):
        def hook(m, x):
            drivers(l, pole_drivers(x[0].unflatten(0, (D, -1))))  # [D, B, 1 + AFTER, f]
        return hook

    def head_stats(l: int, out, key: torch.Tensor) -> None:
        """The token's output norm as the query, and ``key`` ``[D·B, H]``, the attention it receives."""
        Hl = geo[l].q_heads
        z = stash.pop(l)[:, 0].float().view(-1, Hl, geo[l].head_dim)  # [D·B, H, hd]: the token as the query
        scale = projections.attn_scale(model.layers[l], out)  # Gemma 4: the post-attention norm's scale
        if scale is not None:
            z = z * scale[:, 0, None, None]
        zt = z.transpose(0, 1)  # [H, D·B, hd]
        norm = (torch.bmm(zt, gram[l]) * zt).sum(-1).T.clamp_min(0).sqrt()
        merge("h_out", (l, slice(0, Hl)), norm.unflatten(0, (D, -1)).mean(0).T, cur["ids_i32"])
        merge("h_key", (l, slice(0, Hl)), key.unflatten(0, (D, -1)).mean(0).T, cur["ids_i32"])

    def attention_hook(l: int):
        def hook(m, x, out):
            head_stats(l, out[0], out[1][:, :, 1:, AT].float().mean(-1))  # attention from the positions after it
        return hook

    prefix_dn = {}  # a DeltaNet layer's cached prefix state over the D documents
    prefix_q = {}  # ... and where the prefix leaves its memory and convolution, for the QK neurons
    prefix_bgdn_kq = {}  # ... and the prefix conv tail for bilinear GDN K/Q neurons
    shared_gdn_proj: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def qk_hook(l: int, *, share_gdn_qk: bool = False):
        is_dn = geo[l].deltanet

        def hook(m, a, kw):
            x = a[0] if a else kw["hidden_states"]
            if cur.get("prefix"):
                if is_dn:
                    prefix_q[l] = qk_neurons.sides(m, x, final=True)["state"]
                return
            w = qk_neurons.width(MODEL, l)
            if not is_dn:
                s = qk_neurons.tga_sides(m, x)
            elif share_gdn_qk:
                s, proj = _qk_sides_with_proj(m, x, state=prefix_q[l])
                shared_gdn_proj[l] = proj
            else:
                s = qk_neurons.sides(m, x, state=prefix_q[l])  # document-major broadcast in delta_sides/conv1d
            act = torch.cat([F.pad(s[k], (0, fq - w)) for k in ("key", "read")], -1)  # [D·B, 1 + AFTER, 2 fq]
            drivers(l, pole_drivers(act.unflatten(0, (D, -1))), "qk")
        return hook

    def bgdn_kq_hook(l: int):
        def hook(m, a, kw):
            x = a[0] if a else kw["hidden_states"]
            K_c = m.conv_kernel_size
            if cur.get("prefix"):
                prefix_bgdn_kq[l] = (m.k_proj(x)[:, -(K_c - 1):].contiguous(), m.q_proj(x)[:, -(K_c - 1):].contiguous())
                return
            tk, tq = prefix_bgdn_kq[l]
            ak = kq_neurons.bgdn_side_acts(m, x, "k", conv_tail=tk)
            aq = kq_neurons.bgdn_side_acts(m, x, "q", conv_tail=tq)
            drivers(l, pole_drivers(ak.unflatten(0, (D, -1))), "k")
            drivers(l, pole_drivers(aq.unflatten(0, (D, -1))), "q")
        return hook

    def kq_hook(l: int, side: str, hd: int, extract):
        if kq_neurons.natural(MODEL, l):
            def hook(m, x, out):
                z = extract(out)
                a = z.reshape(z.shape[0], z.shape[1], -1).float()
                drivers(l, pole_drivers(a.unflatten(0, (D, -1))), side)
            return hook
        b = kq_neurons.basis(MODEL, l, dev)[side]
        nh = b["W"].shape[0]
        live_m = b["live"].view(nh, hd).to(dev, torch.float32)
        W_live = b["W"] * live_m[:, :, None]
        Wt = W_live.mT.contiguous()  # [H, hd, hd]
        bias = (-torch.einsum("hcd,hd->hc", W_live, b["mu"])).reshape(1, 1, -1)

        def hook(m, x, out):
            z = extract(out)
            N, T = z.shape[:2]
            yf = z.reshape(N * T, nh, hd).float().transpose(0, 1)
            a = torch.bmm(yf, Wt).transpose(0, 1).reshape(N, T, nh * hd) + bias
            drivers(l, pole_drivers(a.unflatten(0, (D, -1))), side)
        return hook

    def delta_hook(l: int, *, share_bgdn_kq: bool = False, share_gdn_qk: bool = False):
        def hook(m, x, kw, out):
            x = x[0] if x else kw["hidden_states"]
            if cur.get("prefix"):
                prefix_dn[l] = delta_pattern_prefix(m, x)
                return
            if share_bgdn_kq:
                key, aq, ak = _delta_suffix_key_with_qk(prefix_dn[l], x)
                drivers(l, pole_drivers(ak.unflatten(0, (D, -1))), "k")
                drivers(l, pole_drivers(aq.unflatten(0, (D, -1))), "q")
            elif share_gdn_qk:
                proj = shared_gdn_proj.pop(l, None)
                key = _delta_suffix_key_from_proj(prefix_dn[l], *proj) if proj is not None else delta_pattern_suffix_key(m, prefix_dn[l], x)
            else:
                key = delta_pattern_suffix_key(m, prefix_dn[l], x)
            head_stats(l, out[0] if isinstance(out, tuple) else out, key)
        return hook
    order = token_order()[:args.tokens]
    t0 = time.time()
    with torch.inference_mode():
        for l, m in enumerate(model.layers):  # a DeltaNet's mixer keeps its input over the prefix
            is_bgdn_kl = (l in kl and geo[l].deltanet)
            share_bgdn = bool(heads and anatomy.parts(m).deltanet and is_bgdn_kl)
            share_gdn_qk = bool(heads and anatomy.parts(m).deltanet and l in ql)
            if heads and anatomy.parts(m).deltanet:
                anatomy.module(m, anatomy.parts(m).mixer).register_forward_hook(
                    delta_hook(l, share_bgdn_kq=share_bgdn, share_gdn_qk=share_gdn_qk), with_kwargs=True
                )
            if l in ql and geo[l].deltanet:
                anatomy.module(m, anatomy.parts(m).mixer).register_forward_pre_hook(
                    qk_hook(l, share_gdn_qk=share_gdn_qk), with_kwargs=True
                )
            if is_bgdn_kl and not share_bgdn:
                anatomy.module(m, anatomy.parts(m).mixer).register_forward_pre_hook(bgdn_kq_hook(l), with_kwargs=True)
        cur["prefix"] = True
        prefix = model(input_ids=docs[:, :AT], use_cache=True).past_key_values
        cur["prefix"] = False
        for l, m in enumerate(model.layers):  # from here on every pass starts at the token
            p = anatomy.parts(m)
            if p.sparse and (l in nl or l in xl):
                if l in xl:
                    experts.check_outputs(m)
                rows_fn = (
                    (lambda shape: (torch.arange(shape[1], device=dev) == 0).expand(shape).reshape(-1))
                    if (l in xl and l not in nl) else None
                )
                experts.Tap(m.mlp, lambda r, l=l, mlp=m.mlp: sparse(l, mlp, r), rows=rows_fn, compact=True)
            elif l in nl:
                anatomy.module(m, p.down).register_forward_pre_hook(neuron(l))
            if heads or l in al:
                anatomy.module(m, p.out).register_forward_pre_hook(out_hook(l))
            if heads and not p.deltanet:
                attention(m).register_forward_hook(attention_hook(l))
            if l in ql and not geo[l].deltanet:
                anatomy.module(m, p.mixer).register_forward_pre_hook(qk_hook(l), with_kwargs=True)
            if l in kl and not geo[l].deltanet:
                at = attention(m)
                hd_l = geo[l].head_dim
                for side in ("k", "q"):
                    mod, extract = kq_neurons.side_hook_target(at, side, hd_l)
                    mod.register_forward_hook(kq_hook(l, side, hd_l, extract))
        max_layer = max([*layers, *al, *ql, *kl, *xl], default=L - 1)

        class _Stop(Exception):
            pass

        def _halt(*_):
            raise _Stop

        if not heads and max_layer < L - 1:
            model.layers[max_layer].register_forward_hook(_halt)

        cur_lin: list[SharedLinearScratch | None] = [None]

        def run_model(**kw):
            shared_gdn_proj.clear()
            try:
                model(**kw)
            except _Stop:
                pass
            finally:
                shared_gdn_proj.clear()
                if cur_lin[0] is not None:
                    cur_lin[0].clear_cache_refs()

        full_cache = copy.deepcopy(prefix)
        repeat(full_cache, args.batch, skip_linear=True)
        snap = snapshot_cache(full_cache, prefix)
        lin_scratch = SharedLinearScratch(full_cache, prefix, args.batch).attach(model)
        cur_lin[0] = lin_scratch
        merge_every = _merge_every(dev, args.batch, bpb)
        batch_full = docs[:, None, AT:].repeat(1, args.batch, 1)  # [D, B, 1 + AFTER]
        for i in range(0, len(order), args.batch):
            ids = order[i:i + args.batch].to(dev)
            cur["ids"] = ids
            cur["ids_i32"] = ids.to(torch.int32)
            if len(ids) == args.batch:
                batch_full[:, :, 0] = ids
                restore_cache(full_cache, snap, args.batch, skip_linear=True)
                run_model(input_ids=batch_full.flatten(0, 1), past_key_values=full_cache, use_cache=True)
            else:
                flush_pending()
                lin_scratch.remove()
                cur_lin[0] = None
                del full_cache, snap, lin_scratch
                dev_util.empty_cache(dev)
                batch = docs[:, None, AT:].repeat(1, len(ids), 1)
                batch[:, :, 0] = ids
                cache = copy.deepcopy(prefix)
                repeat(cache, len(ids), skip_linear=True)  # document-major, as the batch is flattened
                tail_scratch = SharedLinearScratch(cache, prefix, len(ids)).attach(model)
                cur_lin[0] = tail_scratch
                try:
                    run_model(input_ids=batch.flatten(0, 1), past_key_values=cache, use_cache=True)
                finally:
                    tail_scratch.remove()
                    cur_lin[0] = None
                    del cache, tail_scratch
            if (i // args.batch) % 100 == 0:
                print(f"{time.strftime('%H:%M:%S')} {i + len(ids)}/{len(order)} tokens, {time.time() - t0:.0f}s", flush=True)
        if cur_lin[0] is not None:
            cur_lin[0].remove()
            cur_lin[0] = None
        flush_pending()

    for l in layers:
        cols = neuron_keys(l, f)
        for key, name in (("at", "drivers"), ("sum", "drivers_sum")):
            put_drivers(cols, name, torch.cat([best_ids[key][nl[l], p] for p in range(P)]).cpu(),
                torch.cat([best[key][nl[l], p] for p in range(P)]).cpu())  # times the pole's sign, as top_val
        write(cols, neuron_table("drivers", l))
    for l, i in ql.items():
        w = qk_neurons.width(MODEL, l)
        cols = qk_sided_keys(l, w, MODEL)
        for key, name in (("qk_at", "drivers"), ("qk_sum", "drivers_sum")):
            ids = torch.cat([best_ids[key][i, p, s * fq:s * fq + w] for s in range(2) for p in range(2)]).cpu()
            val = torch.cat([best[key][i, p, s * fq:s * fq + w] for s in range(2) for p in range(2)]).cpu()
            put_drivers(cols, name, ids, val)
        write(cols, neuron_table("drivers", l, site="qk"))
    for l, i in kl.items():
        for side in "kq":
            w = kq_neurons.width(MODEL, side, l)
            cols = neuron_keys(l, w, site=side)
            for key, name in ((f"{side}_at", "drivers"), (f"{side}_sum", "drivers_sum")):
                put_drivers(cols, name, torch.cat([best_ids[key][i, p, :w] for p in range(2)]).cpu(),
                            torch.cat([best[key][i, p, :w] for p in range(2)]).cpu())
            write(cols, neuron_table("drivers", l, site=side))
    for l, i in al.items():
        w = ov_neurons.width(MODEL, l)
        cols = neuron_keys(l, w, site="ov")
        for key, name in (("ov_at", "drivers"), ("ov_sum", "drivers_sum")):
            put_drivers(cols, name, torch.cat([best_ids[key][i, p, :w] for p in range(2)]).cpu(),
                torch.cat([best[key][i, p, :w] for p in range(2)]).cpu())
        write(cols, neuron_table("drivers", l, site="ov"))
    if not heads:
        what = {"qk": "QK neurons", "kq": "K and Q neurons", "ov": "OV neurons", "synthetic": "K, Q and OV neurons"}.get(only, f"L{lo}-L{hi}")
        print(f"{time.strftime('%H:%M:%S')} drivers of {what} written, {time.time() - t0:.0f}s", flush=True)
        return
    cols = head_keys()
    for key, name in (("h_out", "drivers"), ("h_key", "keys")):
        put_drivers(cols, name, best_ids[key].flatten(0, 1).cpu(), best[key].flatten(0, 1).cpu())
    write_heads(cols, head_table("drivers"))
    if xl:
        cols = expert_keys(list(xl), E)
        for key, name in (("x_out", "drivers"), ("x_route", "routes")):
            put_drivers(cols, name, best_ids[key].flatten(0, 1).cpu(), best[key].flatten(0, 1).cpu())
        write(cols, expert_table("drivers"))
    print(f"{time.strftime('%H:%M:%S')} drivers written, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
