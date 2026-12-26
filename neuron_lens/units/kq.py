"""K neurons and Q neurons: a softmax attention layer's key and query channels as units, each in a basis fitted to its
own side (findings §35).

A softmax head's query-key product has no channel basis of its own: ``qᵀk`` is unchanged by ``k → A k``,
``q → A⁻ᵀ q``, and nothing elementwise acts on a key or query after its norm (a per-head RMSNorm is rotation-invariant
but for its gain, which a basis absorbs). MLP, OV and QK neurons have a basis that an elementwise nonlinearity or gate
fixes; these units have one we fit, the catalog's first: ICA of each key-value head's keys and, apart, of each query
head's queries (``logcosh`` FastICA in the live subspace after whitening, ``fit``), which finds heavy-tailed, one-sided
directions the native coordinates hide. The site draws them on Logprob's second ramp.

Channel ``j`` of key-value head ``g`` is K neuron ``g · d_head + j``, ``K_j(s) = w_j · (k̂_s − μ_g)``; channel ``i`` of
query head ``h`` is Q neuron ``h · d_head + i``, ``Q_i(t) = v_i · (q̂_t − ν_h)``: ``k̂``, ``q̂`` the key and query after
their norms, ``μ``, ``ν`` their means, ``w``, ``v`` the fitted filters, each unit at unit variance over the fit. With
the patterns ``a_j``, ``b_i`` (the filters' inverses' columns: ``k̂ − μ = Σ_j a_j K_j``), the logit splits exactly over
pairs,

``scale · q̂_tᵀ k̂_s = Σ_ij M_ij Q_i(t) K_j(s) + Σ_j β_j K_j(s) + [the same for every key t sees]``,

``M = scale · Bᵀ A`` per query head (``pairs``: a K neuron and a Q neuron raise the logit together where both fire on
poles whose product has ``M``'s sign) and ``β = scale · Aᵀ ν``, the average query's pull on each K neuron; the softmax
ignores the last term. Summed one side at a time the split is a single sum: over K neurons with their query-side reads
``λ_j(t) = scale · a_j · q̂_t`` (``Σ_i M_ij Q_i + β_j``), or over Q neurons with their key-side reads
``κ_i(s) = scale · b_i · (k̂_s − μ)`` (``Σ_j M_ij K_j``) and ``β`` left over (``cross``). How concentrated ``M`` is,
whether a Q neuron finds a few K neurons or many, is measured, not built in (``checks/kq_pairs.py``). Where RoPE turns
the keys, ``fit_heads`` splits the rotary coordinates from the free (NoPE) coordinates (partial RoPE in Qwen3.5 and
Pythia; non-contiguous proportional RoPE in Gemma 4's global layers) so the two subspaces never mix: the free block
keeps its exact static ``M``, while the rotary block keeps exact position-dependent ``M(t − s) = scale · (R_t B)ᵀ (R_s A)``
by applying RoPE directly to the patterns in ``attend``/``q_feeds``/``k_feeds``/``ov_drivers``/``match`` and using each
head's attention-averaged rotation ``R̄`` for static ``pairs``.

What a unit does at a query ``t``, its work, is its logit terms under the attention against the keys' running mean:
a Q neuron's ``Σ_s p_ts Q_i(t) (κ_i(s) − κ̄_i(t))``, a K neuron's at key ``s`` ``p_ts λ_j(t) (K_j(s) − K̄_j(t))``,
positive where it pulls attention toward where it goes, and split exactly over keys by its terms.

What a unit moves, to first order (``q_feeds``, ``k_feeds``, ``ov_drivers``): an OV neuron of a gated layer is
``a_c(t) = σ_c(t) ō_c(t)``, its gate times its channel of the mixed values ``ō_c(t) = Σ_s p_ts v_s,c``, and a change
``δℓ_ts`` of the logits moves it by ``σ_c(t) Σ_s p_ts δℓ_ts (v_s,c − ō_c(t))``, the softmax's derivative. A unit's
terms are such a change: summed over every key a query sees, as a Q neuron's at its firing and either side's at an OV
neuron's firing, the constant its terms are measured against drops out, and a K neuron's at its firing's key alone are
its term there against the keys' running mean, as its work is, summed over the later queries and the heads reading it.
The softmax is not linear, so these are first-order parts (unlike a QK neuron's, which the delta rule splits exactly),
which rank what a unit moves rather than sum to the activation. At an OV neuron's firing the K neurons' parts sum to the
whole logit's first-order part; the Q neurons' sum to it less the mean query's (``β``'s: ``ν`` against the keys, which no
Q neuron carries, and which is often most of it).

Poles by sign, as an OV neuron's: each filter is oriented so its side's skew is positive, the heavy tail on the ``+``
pole. A head's channels are numbered by ``stability``, how well a fit on either half of the documents finds each again
(the mean over the halves of its pattern's largest ``|cos|`` with theirs), so the identifiable ones come first; ICA's
near-Gaussian channels are unidentifiable on refit and read like rotated units, yet carry much of the attention's work,
so they are units too, numbered after. Channels in the null space (constant keys or queries) come last, ``live`` false,
and never fire.

The fitted bases for all softmax layers live in one file, ``data/fits/kq_basis_<model>.pt``, released to the model's
lens repo (``arch.homes``: ``stdlogits/rs-lenses-<family>/<model>/kq-basis.pt`` beside ``cov.pt``), written by
``scripts/pipeline/fit_bases.py``: per side (``k``, ``q``) and layer, the filters ``W`` and patterns ``A`` (``[heads, hd, hd]``),
head means ``mu`` (``[heads, hd]``), and per-unit ``live``, ``stability``, ``kurtosis`` and ``skew`` over the fit.
"""
from __future__ import annotations

import functools
import inspect
from pathlib import Path
from typing import NamedTuple

import torch

from neuron_lens import device as _dev
from neuron_lens.models import anatomy, arch
from neuron_lens.units import basis as _basis

SIDES = ("k", "q")


def layers(model_id: str) -> list[int]:
    """The layers with K and Q neurons: every softmax attention layer of the model."""
    return [l for l, g in enumerate(arch.layout(model_id)) if not g.deltanet]


def rotary_mask_from_inv_freq(inv_freq: torch.Tensor | None, hd: int) -> torch.Tensor:
    """Boolean mask ``[hd]`` of the head coordinates rotated by RoPE given ``inv_freq`` (handles standard full/partial
    RoPE and Gemma 4's non-contiguous proportional RoPE, where trailing ``inv_freq`` entries are zero)."""
    mask = torch.zeros(hd, dtype=torch.bool)
    if inv_freq is None or inv_freq.numel() == 0:
        return mask
    rd = 2 * int(inv_freq.numel())
    nz = (inv_freq != 0).cpu()
    mask[:rd // 2] = nz
    mask[rd // 2:rd] = nz
    return mask


@functools.cache
def rotary_mask(model_id: str, layer: int) -> torch.Tensor:
    """Boolean mask ``[hd]`` of the head coordinates rotated by RoPE in softmax layer ``layer`` (all False for NoPE,
    all True for full RoPE, partial/non-contiguous True for partial or proportional RoPE)."""
    g = arch.layout(model_id)[layer]
    hd = g.head_dim
    mask = torch.zeros(hd, dtype=torch.bool)
    if g.deltanet:
        return mask
    rot = getattr(anatomy.skeleton(model_id)[1], "rotary_emb", None)
    if rot is None:
        return mask
    tc = arch.text_config(model_id)
    rp = getattr(tc, "rope_parameters", None)
    if isinstance(rp, dict) and g.kind in rp and isinstance(rp[g.kind], dict):
        rp = rp[g.kind]
    if isinstance(rp, dict) and rp.get("rope_type") == "proportional":
        rope_angles = int(rp.get("partial_rotary_factor", 1.0) * hd // 2)
        mask[:rope_angles] = True
        mask[hd // 2:hd // 2 + rope_angles] = True
        return mask
    f = getattr(rot, f"{g.kind}_inv_freq", None)
    if f is None:
        f = rot.inv_freq
    mask[:2 * int(f.numel())] = True
    return mask


def rope_tables(stack, layer: int, x: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """``(cos, sin)`` ``[T, rd]`` in fp32 for softmax layer ``layer`` of ``stack``, or ``(None, None)`` where the
    layer uses no RoPE."""
    rot = getattr(stack, "rotary_emb", None)
    if rot is None:
        return None, None
    T = x.shape[1]
    pos = torch.arange(T, device=x.device)[None]
    dummy = x[:1]
    if "layer_type" in inspect.signature(rot.forward).parameters:
        c, s = rot(dummy, pos, stack.config.layer_types[layer])
    else:
        c, s = rot(dummy, pos)
    if c.shape[-1] == 0:
        return None, None
    return c[0].float(), s[0].float()


def side_hook_target(at, side: str, hd: int):
    """``(module, extract)`` for softmax attention ``at`` and ``side`` (``"k"`` or ``"q"``): the module to hook, and
    ``extract(out) -> [B, T, heads, hd]`` returning pre-RoPE, post-norm keys or queries."""
    from neuron_lens.estimator.rules import gate_in_q
    fused = getattr(at, "query_key_value", None)
    if fused is not None:
        slot = 0 if side == "q" else 1
        return fused, lambda y, s=slot, hd=hd: y.view(*y.shape[:2], -1, 3, hd)[:, :, :, s]
    norm = getattr(at, f"{side}_norm", None)
    if norm is not None:
        return norm, lambda y, hd=hd: y.reshape(*y.shape[:2], -1, hd)
    proj = getattr(at, f"{side}_proj")
    if side == "q" and gate_in_q(at):
        return proj, lambda y, hd=hd: y.view(*y.shape[:2], -1, 2, hd)[:, :, :, 0]
    return proj, lambda y, hd=hd: y.reshape(*y.shape[:2], -1, hd)


@functools.cache
def width(model_id: str, side: str, layer: int | None = None) -> int:
    """The K neurons (``side`` ``k``: key-value heads · ``d_head``) or Q neurons (``q``: query heads · ``d_head``) layer
    ``layer`` has, 0 for a layer without; with no layer, the grid's width ``W``, the widest layer's. A list of poles
    numbers pole ``n`` of a layer ``layer · 2W + n``, ``+ W`` for its ``−`` pole, as ``ov_neurons.width``'s grid."""
    geo = arch.layout(model_id)
    heads = (lambda g: g.kv_heads) if side == "k" else (lambda g: g.q_heads)
    if layer is not None:
        return 0 if geo[layer].deltanet else heads(geo[layer]) * geo[layer].head_dim
    return max((heads(g) * g.head_dim for g in geo if not g.deltanet), default=0)


def shift_dims(model_id: str, layer: int = 0) -> int:
    """Number of leading key dimensions shifted by 1 position (Daughter's shifted half-keys: 64; 0 elsewhere)."""
    return int(getattr(arch.text_config(model_id), "key_shift_dims", 0))


def head_channel(model_id: str, layer: int, side: str) -> tuple[torch.Tensor, torch.Tensor]:
    """``(head, channel)`` ``[n]`` of each K neuron (its key-value head) or Q neuron (its query head) of ``layer``."""
    hd = arch.layout(model_id)[layer].head_dim
    n = torch.arange(width(model_id, side, layer))
    return n // hd, n % hd


from neuron_lens.units.ica import (  # noqa: F401
    _decorrelate, _random_rotation, _whiten_heads, best_cos, fastica, fastica_batched, finish, fit, fit_heads, moments,
)


def basis_path(model_id: str) -> Path:
    """Local fit file ``data/fits/kq_basis_<model>.pt``, released to ``rs-lenses-<family>/<model>/kq-basis.pt``."""
    return _basis.path(model_id, "kq")


def write_basis(model_id: str, layer: int, heads: list[dict], side: str = "k",
                stride: int | None = None, positions: int | None = None) -> None:
    """Save layer ``layer``'s ``finish``ed ``side`` basis into ``data/fits/kq_basis_<model>.pt``, preserving other
    layers and the other side."""
    _basis.write_layer(model_id, "kq", SIDES, side, layer, heads, stride=stride, positions=positions)
    _load_bases.cache_clear()


@functools.cache
def _load_bases(model_id: str) -> dict:
    """Load the model's K/Q basis dict from ``data/fits/kq_basis_<model>.pt`` if present, else from its lens repo
    (``arch.homes``: ``stdlogits/rs-lenses-<family>/<model>/kq-basis.pt``)."""
    return _basis.load_file(model_id, "kq")


def built(model_id: str) -> bool:
    """Whether the model has K and Q bases for every softmax layer (local fit or released in ``rs-lenses``)."""
    L = layers(model_id)
    if not L:
        return False
    try:
        data = _load_bases(model_id)
    except Exception:
        return False
    return all(l in data.get(s, {}) for l in L for s in SIDES)


def basis(model_id: str, layer: int, dev="cpu") -> dict:
    """Layer ``layer``'s fitted bases, fp32, ``{"k": …, "q": …}``: per head the filters ``W`` ``[heads, hd, hd]``
    (rows), the patterns ``A`` ``[heads, hd, hd]`` (columns), the mean ``mu`` ``[heads, hd]``; ``live``,
    ``stability``, ``kurtosis`` and ``skew`` ``[heads · hd]``."""
    data = _load_bases(model_id)
    return {side: {k: v.to(dev) for k, v in data[side][int(layer)].items()} for side in SIDES}


def pairs(model_id: str, layer: int, dev="cpu", Rbar: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(M, β)``: ``M`` ``[H, hd_q, hd_k]``, each query head's ``scale · Bᵀ R̄ A`` against its key-value head's
    patterns (``R̄ = I`` for NoPE or on free NoPE coordinates; attention-averaged RoPE rotation when ``Rbar`` is given),
    and ``β`` ``[H, hd_k]``, ``scale · (R̄ A)ᵀ ν``, the head's average query's pull on each K neuron."""
    from neuron_lens.estimator.rules import attention
    geo = arch.layout(model_id)[layer]
    b = basis(model_id, layer, dev)
    scale = float(getattr(attention(anatomy.skeleton(model_id)[1].layers[layer]), "scaling", geo.head_dim ** -0.5))
    A = b["k"]["A"].repeat_interleave(geo.q_heads // geo.kv_heads, 0)  # [H, d, j]
    RA = A if Rbar is None else Rbar.to(dev).float() @ A
    return scale * b["q"]["A"].mT @ RA, scale * torch.einsum("hdj,hd->hj", RA, b["q"]["mu"])


# ---------------------------------------------------------------- activations and reads


def activations(b: dict, k: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(K, Q)``, ``[B, T, G · hd]`` and ``[B, T, H · hd]`` in fp32, from keys ``k`` ``[B, T, G, hd]`` and queries ``q``
    ``[B, T, H, hd]`` after their norms (``basis`` ``b``)."""
    K = torch.einsum("btgd,gcd->btgc", k.float() - b["k"]["mu"], b["k"]["W"])
    Q = torch.einsum("bthd,hcd->bthc", q.float() - b["q"]["mu"], b["q"]["W"])
    return K.flatten(2), Q.flatten(2)


def cross(b: dict, k: torch.Tensor, q: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(λ, κ)``, each ``[B, T, H, hd]`` in fp32: every K neuron's query-side read in each query head reading it,
    ``λ_j(t) = scale · a_j · q̂_t`` (its logit term at key ``s`` is ``λ_j(t) K_j(s)``), and every Q neuron's key-side read,
    ``κ_i(s) = scale · b_i · (k̂_s − μ)`` (its term ``Q_i(t) κ_i(s)``)."""
    B, T, H, hd = q.shape
    G = k.shape[2]
    rep = H // G
    # Zero-copy GQA: project grouped queries/keys directly against [G, hd, hd] and [G, rep, hd, hd].
    lam = scale * torch.einsum("btgrd,gdj->btgrj", q.float().view(B, T, G, rep, hd), b["k"]["A"]).reshape(B, T, H, hd)
    kc = k.float() - b["k"]["mu"]  # [B, T, G, hd]
    kap = scale * torch.einsum("btgd,grdi->btgri", kc, b["q"]["A"].view(G, rep, hd, hd)).reshape(B, T, H, hd)
    return lam, kap


def read_rows(model_id: str, layer: int, dev="cpu") -> dict:
    """Each K and Q neuron's row of the attention's input, fp32: ``k`` ``[n_k, d]`` and ``q`` ``[n_q, d]``, its filter
    through its norm's gain and ``W_k`` or ``W_q``, each times the input norm's scale (``arch.qk``), covectors at the
    mixer's input. A norm's rms is a position's own size, so the rows are the directions the units read, as a QK
    neuron's are."""
    geo = arch.layout(model_id)[layer]
    G, H, hd = geo.kv_heads, geo.q_heads, geo.head_dim
    r, b = arch.qk(model_id, geo, dev), basis(model_id, layer, dev)
    gain = lambda side, n: torch.ones(n, hd, device=dev) if r[f"{side}_norm"] is None else r[f"{side}_norm"]  # noqa: E731
    Wk = (r["Wk"].view(G, hd, -1) * gain("k", G)[..., None])
    Wq = (r["Wq"].view(H, hd, -1) * gain("q", H)[..., None])
    rk = torch.einsum("gcd,gdx->gcx", b["k"]["W"], Wk).flatten(0, 1)
    rq = torch.einsum("hcd,hdx->hcx", b["q"]["W"], Wq).flatten(0, 1)
    # Zero out null-space (live == False) rows so dead synthetic units never receive fake reads or edges.
    if "live" in b["k"]:
        rk = rk * b["k"]["live"].to(rk.dtype)[:, None]
    if "live" in b["q"]:
        rq = rq * b["q"]["live"].to(rq.dtype)[:, None]
    return {"k": rk, "q": rq}


# ---------------------------------------------------------------- what the attention moves, to first order


class State(NamedTuple):
    """A softmax layer over a batch of documents (``attend``), fp32: queries and keys after their norms and the norms'
    rsqrts (per head ``[B, T, H, 1]``, or over the whole projection ``[B, T, 1]``), the attention, the values, the gate
    and the mixed values (in the fitted OV basis when ``ov_basis`` is passed), the units' activations (``K`` at each key
    slot, shifted for leading ``shift`` dims; ``K_raw`` at the token that produced it), cross reads (precomputed for
    NoPE; exact on-demand via ``kap_at``/``lam_at`` when RoPE ``cos``/``sin`` are active) and the keys' running means."""
    q: torch.Tensor  # [B, T, H, hd]
    k: torch.Tensor  # [B, T, G, hd]
    rq: torch.Tensor | None
    rk: torch.Tensor | None
    p: torch.Tensor  # [B, H, T, T]
    v: torch.Tensor | None  # [B, T, G, hd] or [B, T, H, hd] when ov_basis is applied
    sg: torch.Tensor | None  # [B, T, H, hd]: σ(gate), None ungated
    o: torch.Tensor | None  # [B, T, H, hd]
    K: torch.Tensor  # [B, T, G, hd]: effective key activations at key slot s
    Q: torch.Tensor  # [B, T, H, hd]
    lam: torch.Tensor | None  # [B, T, H, hd] for NoPE; None when RoPE is active
    kap: torch.Tensor | None
    Kbar: torch.Tensor  # [B, T, G, hd]
    rep: int
    K_raw: torch.Tensor  # [B, T, G, hd]: unshifted key activations at token t
    shift: int = 0
    v_per_head: bool = False
    cos: torch.Tensor | None = None  # [T, rd] fp32 when RoPE is active
    sin: torch.Tensor | None = None  # [T, rd] fp32 when RoPE is active
    q_rot: torch.Tensor | None = None  # [B, T, H, hd]: R_t q̂_t when RoPE is active
    k_rot: torch.Tensor | None = None  # [B, T, G, hd]: R_s k̂_s when RoPE is active
    b: dict | None = None  # layer's basis {"k": ..., "q": ...}
    scale: float = 1.0
    rv: torch.Tensor | None = None  # [B, T, G, 1]: v_norm rsqrt when v_norm is present (Gemma 4)


_CAUSAL_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _causal_mask(T: int, device: torch.device) -> torch.Tensor:
    key = (T, device)
    m = _CAUSAL_CACHE.get(key)
    if m is None:
        m = torch.ones(T, T, dtype=torch.bool, device=device).tril()
        if len(_CAUSAL_CACHE) < 16:
            _CAUSAL_CACHE[key] = m
    return m


def _shift_keys(k: torch.Tensor, shift: int) -> torch.Tensor:
    """Shift leading ``shift`` channels of ``k`` ``[B, T, G, hd]`` right by 1 position (zeros at position 0)."""
    if shift <= 0:
        return k
    k_prev = torch.cat([torch.zeros_like(k[:, :1, :, :shift]), k[:, :-1, :, :shift]], dim=1)
    return torch.cat([k_prev, k[:, :, :, shift:]], dim=-1)


def attend(at, x: torch.Tensor, b: dict, need_ov: bool = True, ov_basis: dict | None = None,
           cos: torch.Tensor | None = None, sin: torch.Tensor | None = None) -> State:
    """A softmax-attention mixer ``at`` over documents ``x`` ``[B, T, d]`` (its input norm's output, padded at the end,
    which no earlier position sees), as the model runs it, and the bases ``b`` (``basis``) on it. Handles RoPE
    (``cos``, ``sin`` ``[T, rd]``), fused QKV (GPT-NeoX), gated ``q_proj`` (Qwen3.5), ``v_norm``/``k_eq_v``/sliding
    window (Gemma 4, OLMo 3), Daughter's shifted half-keys (``at.key_shift_dims``) and lag-only ``at.pos_bias``. With
    ``ov_basis``, projects ``v`` and ``o`` into the fitted synthetic OV basis so ``q_feeds``, ``k_feeds`` and
    ``ov_drivers`` target the synthetic OV neurons. With ``need_ov=False``, skips ``v``, ``o``, ``sg`` (set to None)."""
    from neuron_lens.estimator import layers
    from neuron_lens.units import ov as ov_neurons
    from neuron_lens.estimator.rules import gate_in_q, gate_proj
    B, T, _ = x.shape
    shift = int(getattr(at, "key_shift_dims", 0))
    xf = x.float()
    lin = lambda mod: torch.nn.functional.linear(xf, mod.weight.float(), None if mod.bias is None else mod.bias.float())  # noqa: E731
    fused = getattr(at, "query_key_value", None)
    if fused is not None:
        hd = at.head_size
        q, k, v_raw = lin(fused).view(B, T, -1, 3, hd).unbind(3)
        gate = None
    else:
        hd = at.head_dim
        qp = lin(at.q_proj)
        if gate_in_q(at):
            qp = qp.view(B, T, -1, 2 * hd)
            q, gate = qp[..., :hd], qp[..., hd:]
        else:
            q = qp.view(B, T, -1, hd)
            gp = gate_proj(at)
            gate = None if gp is None else lin(gp).view(B, T, -1, hd)
        k = lin(at.k_proj).view(B, T, -1, hd)
        if need_ov:
            v_mod = getattr(at, "v_proj", None)
            v_raw = k if v_mod is None else lin(v_mod).view(B, T, -1, hd)
        else:
            v_raw = None
    qn, rq, _ = layers._qk_normed(getattr(at, "q_norm", None), q)
    kn, rk, _ = layers._qk_normed(getattr(at, "k_norm", None), k)
    qn, kn = qn.float(), kn.float()
    k_eff = _shift_keys(kn, shift)
    H, G = qn.shape[2], kn.shape[2]
    rep = H // G
    use_rope = cos is not None and sin is not None and cos.shape[-1] > 0
    if use_rope:
        cos = cos.to(device=x.device, dtype=torch.float32)
        sin = sin.to(device=x.device, dtype=torch.float32)
        q_rot = layers._rope(qn, cos[None, :, None], sin[None, :, None])
        k_rot = layers._rope(k_eff, cos[None, :, None], sin[None, :, None])
    else:
        cos = sin = None
        q_rot, k_rot = qn, k_eff
    # Zero-copy GQA batched GEMM: [B, G, rep, T, hd] @ [B, G, 1, hd, T] -> [B, H, T, T].
    qn_g = q_rot.view(B, T, G, rep, hd).permute(0, 2, 3, 1, 4)
    kn_g = k_rot.permute(0, 2, 3, 1).unsqueeze(2)
    scale = float(at.scaling)
    logit = (qn_g @ kn_g).mul_(scale).reshape(B, H, T, T)
    if getattr(at, "pos_bias", None) is not None:
        logit = logit + at.pos_bias[:, :T, :T].float().unsqueeze(0)
    mask = _causal_mask(T, x.device)
    window = getattr(at, "sliding_window", None)
    if window is not None:
        ar = torch.arange(T, device=x.device)
        mask = mask & (ar[None] > ar[:, None] - window)
    p = logit.masked_fill(~mask, -torch.inf).softmax(-1)
    del logit
    v_per_head = False
    rv = None
    if need_ov:
        vn_mod = getattr(at, "v_norm", None)
        if vn_mod is None:
            v = v_raw
        else:
            v, rv = layers._normed(vn_mod, v_raw)
            v = v.float()
        v_g = v.permute(0, 2, 1, 3).unsqueeze(2)  # [B, G, 1, T, hd]
        o = (p.view(B, G, rep, T, T) @ v_g).permute(0, 3, 1, 2, 4).reshape(B, T, H, hd)
        sg = None if gate is None else torch.sigmoid(gate)
        if ov_basis is not None:
            v_h = v.repeat_interleave(rep, dim=2) if rep > 1 else v
            v = ov_neurons.project(ov_basis, v_h)
            o = ov_neurons.project(ov_basis, o)
            v_per_head = True
    else:
        v = o = sg = None
    K_raw, Q = activations(b, kn, qn)
    K_raw, Q = K_raw.view(kn.shape), Q.view(qn.shape)
    K = activations(b, k_eff, qn)[0].view(kn.shape) if shift > 0 else K_raw
    lam, kap = (None, None) if use_rope else cross(b, k_eff, qn, scale)
    # Exclude position 0 (<bos> / attention sink) from the running key mean so sink outliers don't bias early matches.
    K0 = K.clone()
    K0[:, 0] = 0
    Kbar = K0.cumsum(1) / torch.arange(T, device=x.device).clamp_min(1)[None, :, None, None]
    return State(qn, kn, rq, rk, p, v, sg, o, K, Q, lam, kap, Kbar, rep, K_raw, shift, v_per_head,
                 cos, sin, q_rot if use_rope else None, k_rot if use_rope else None, b, scale, rv)


def kap_at(s: State, bi, t, h, c) -> torch.Tensor:
    """``[F, T]``: exact key-side cross read ``κ_{h,c}(t, u) = scale · (R_t b_{h,c}) · (R_u k̂_u)`` for queries
    ``(bi, t, h, c)`` over every key position ``u`` (for NoPE, precomputed ``s.kap[bi, :, h, c]``)."""
    if s.cos is None:
        return s.kap[bi, :, h, c]
    from neuron_lens.estimator import layers
    b_rot = layers._rope(s.b["q"]["A"][h, :, c], s.cos[t], s.sin[t])  # [F, hd]
    return s.scale * torch.einsum("fd,fsd->fs", b_rot, s.k_rot[bi, :, h // s.rep])


def lam_at(s: State, bi, slot, g, c) -> torch.Tensor:
    """``[F, rep, T]``: exact query-side cross read ``λ_{g,c}(u, slot) = scale · (R_slot a_{g,c}) · (R_u q̂_u)`` for
    keys ``(bi, slot, g, c)`` over every query position ``u`` and query head in group ``g``."""
    if s.cos is None:
        hs = g[:, None] * s.rep + torch.arange(s.rep, device=g.device)
        return s.lam[bi[:, None], :, hs, c[:, None]]
    from neuron_lens.estimator import layers
    B, T, H, hd = s.q_rot.shape
    a_rot = layers._rope(s.b["k"]["A"][g, :, c], s.cos[slot], s.sin[slot])  # [F, hd]
    q_g = s.q_rot.view(B, T, H // s.rep, s.rep, hd)[bi, :, g]  # [F, T, rep, hd]
    return s.scale * torch.einsum("fd,furd->fru", a_rot, q_g)


def lam_for_query(s: State, bi, tq, hq, c) -> torch.Tensor:
    """``[F, T]``: exact query-side cross read ``λ_{g,c}(tq, u) = scale · (R_u a_{g,c}) · (R_tq q̂_tq)`` for K neuron
    ``(hq // rep, c)`` across every key position ``u`` seen by query ``(bi, tq, hq)``."""
    if s.cos is None:
        return s.lam[bi, tq, hq, c][:, None].expand(-1, s.K.shape[1])
    from neuron_lens.estimator import layers
    a_vec = s.b["k"]["A"][hq // s.rep, :, c]  # [F, hd]
    q_unrot = layers._rope(s.q_rot[bi, tq, hq][:, None, :].expand(-1, s.cos.shape[0], -1), s.cos[None], -s.sin[None])  # [F, T, hd]
    return s.scale * torch.einsum("fd,ftd->ft", a_vec, q_unrot)


def pair_row(s: State, h, c, t, key_pos) -> torch.Tensor:
    """``[F, hd]``: exact row ``M_{h, c, :}(t − key_pos) = scale · (R_t b_{h,c})ᵀ (R_{key_pos} A_g)``."""
    b_vec = s.b["q"]["A"][h, :, c]  # [F, hd]
    if s.cos is not None:
        from neuron_lens.estimator import layers
        b_vec = layers._rope(layers._rope(b_vec, s.cos[t], s.sin[t]), s.cos[key_pos], -s.sin[key_pos])
    return s.scale * torch.einsum("fd,fdj->fj", b_vec, s.b["k"]["A"][h // s.rep])


def pair_col(s: State, hq, g, c, tq, slot) -> torch.Tensor:
    """``[F, hd]``: exact column ``M_{hq, :, c}(tq − slot) = scale · (R_{tq} B_{hq})ᵀ (R_{slot} a_{g,c})``."""
    a_vec = s.b["k"]["A"][g, :, c]  # [F, hd]
    if s.cos is not None:
        from neuron_lens.estimator import layers
        a_vec = layers._rope(layers._rope(a_vec, s.cos[slot], s.sin[slot]), s.cos[tq], -s.sin[tq])
    return s.scale * torch.einsum("fd,fdi->fi", a_vec, s.b["q"]["A"][hq])


def q_feeds(s: State, bi, t, h, c) -> torch.Tensor:
    """``[F, hd]``: Q neurons ``(h, c)`` at queries ``t`` of documents ``bi`` (each ``[F]``), each one's first-order part of
    its head's OV neurons there (module docstring), ``σ_ch(t) Q_c(t) Σ_s p_ts κ_c(t, s) (v_s,ch − ō_ch(t))``."""
    w = s.p[bi, h, t] * kap_at(s, bi, t, h, c) * s.Q[bi, t, h, c][:, None]  # [F, T]
    vh = h if s.v_per_head else h // s.rep
    f = torch.einsum("fs,fsd->fd", w, s.v[bi, :, vh]) - w.sum(1, keepdim=True) * s.o[bi, t, h]
    return f if s.sg is None else f * s.sg[bi, t, h]


def k_feeds(s: State, bi, t, g, c, lens: torch.Tensor | None = None) -> torch.Tensor:
    """``[F, rep, hd]``: K neurons ``(g, c)`` at keys ``t`` of documents ``bi``, each one's first-order part of the OV
    neurons of every query head reading ``g``, summed over the later queries ``u`` (masked past ``lens`` when provided):
    ``Σ_u σ_ch(u) p_u,slot λ_c(u, slot) (K_c(t) − K̄_c(u)) (v_slot,ch − ō_ch(u))``. For shifted leading channels
    (``c < s.shift``), the key produced at token ``t`` occupies key slot ``t + 1`` (empty when ``t + 1 == len``)."""
    T = s.K.shape[1]
    hs = g[:, None] * s.rep + torch.arange(s.rep, device=g.device)  # [F, rep]
    b2 = bi[:, None]
    is_prev = (c < s.shift) if s.shift > 0 else torch.zeros_like(c, dtype=torch.bool)
    slot = torch.where(is_prev, t + 1, t)
    lim = T if lens is None else lens[bi]
    valid = slot < lim
    slot_c = slot.clamp_max(T - 1)
    w = s.p[b2, hs, :, slot_c[:, None]] * lam_at(s, bi, slot_c, g, c) * (
        s.K_raw[bi, t, g, c][:, None] - s.Kbar[bi, :, g, c])[:, None]
    if lens is not None:
        w = w * (torch.arange(T, device=g.device)[None, None, :] < lens[bi][:, None, None])
    if not valid.all():
        w = w * valid[:, None, None]
    gate = 1.0 if s.sg is None else s.sg[b2, :, hs]  # [F, rep, T, hd]
    v_slot = s.v[b2, slot_c[:, None], hs].unsqueeze(2) if s.v_per_head else s.v[bi, slot_c, g][:, None, None]
    return torch.einsum("fru,frud->frd", w, gate * (v_slot - s.o[b2, :, hs]))


def ov_drivers(s: State, bi, t, h, ch, *, return_k_mean: bool = False):
    """``(Q parts [F, hd], K parts [F, 2, hd], q_mean [F])`` (plus ``k_mean [F]`` when ``return_k_mean=True``):
    OV neurons ``(h, ch)`` firing at ``t`` of documents ``bi``, each one's first-order part by its head's Q neurons,
    its key-value head's K neurons (split by key pole), the head's mean query ``ν``, and (under RoPE) the rotated
    mean-key term ``Σ_s w_s · scale · (R_t q̂_t)ᵀ (R_s μ_g)`` (zero under NoPE since ``Σ_s w_s = 0``)."""
    g = h // s.rep
    vh = h if s.v_per_head else g
    w = s.p[bi, h, t] * (s.v[bi, :, vh, ch] - s.o[bi, t, h, ch][:, None])  # [F, T]
    if s.sg is not None:
        w = w * s.sg[bi, t, h, ch][:, None]
    Kg = s.K[bi, :, g]  # [F, T, hd]
    if s.cos is None:
        qp = s.Q[bi, t, h] * torch.einsum("fs,fsi->fi", w, s.kap[bi, :, h])
        kp = s.lam[bi, t, h][:, None] * torch.stack([torch.einsum("fs,fsj->fj", w, Kg.clamp_min(0)),
                                                     torch.einsum("fs,fsj->fj", w, Kg.clamp_max(0))], 1)
        q_mean = kp.sum((1, 2)) - qp.sum(1)
        return (qp, kp, q_mean, torch.zeros_like(q_mean)) if return_k_mean else (qp, kp, q_mean)
    from neuron_lens.estimator import layers
    k_w = layers._rope(torch.einsum("fs,fsd->fd", w, s.k_rot[bi, :, g]), s.cos[t], -s.sin[t])  # [F, hd]
    qp = s.scale * s.Q[bi, t, h] * torch.einsum("fd,fdi->fi", k_w, s.b["q"]["A"][h])
    q_mean = s.scale * (s.b["q"]["mu"][h] * k_w).sum(-1)
    q_at_s = layers._rope(s.q_rot[bi, t, h][:, None, :].expand(-1, s.cos.shape[0], -1), s.cos[None], -s.sin[None])  # [F, T, hd]
    wlam = w[:, :, None] * (s.scale * torch.einsum("ftd,fdj->ftj", q_at_s, s.b["k"]["A"][g]))  # [F, T, hd]
    kp = torch.stack([(wlam * Kg.clamp_min(0)).sum(1), (wlam * Kg.clamp_max(0)).sum(1)], 1)
    if return_k_mean:
        k_mean = s.scale * (w * torch.einsum("ftd,fd->ft", q_at_s, s.b["k"]["mu"][g])).sum(1)
        return qp, kp, q_mean, k_mean
    return qp, kp, q_mean
