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
lens repo (``registry.homes``: ``stdlogits/rs-lenses-<family>/<model>/kq-basis.pt`` beside ``cov.pt``), written by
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
from neuron_lens.models import anatomy, geometry, projections, registry
from neuron_lens.units import basis as _basis

SIDES = ("k", "q")


def layers(model_id: str) -> list[int]:
    """The layers with separate K and Q neurons: bilinear bTGA/bGDN layers (whose ``B_h`` decouples keys and queries
    into natural separate bases) and non-TGA softmax attention layers (fitted with ICA bases). Plain non-bilinear TGA
    layers fuse Q and K channels 1-to-1 and belong to ``qk_neurons``."""
    return [l for l, g in enumerate(geometry.layout(model_id)) if ((not g.deltanet) and not g.qk_silu) or g.bilinear]


def natural(model_id: str, layer: int) -> bool:
    """Whether layer ``layer`` has natural separate K and Q channel bases (no ICA fit needed: bilinear bTGA/bGDN)."""
    g = geometry.layout(model_id)[layer]
    return bool(g.bilinear)


def fitted_layers(model_id: str) -> list[int]:
    """K/Q layers that require fitted ICA bases (excludes natural bilinear bTGA/bGDN layers)."""
    return [l for l in layers(model_id) if not natural(model_id, l)]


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
    g = geometry.layout(model_id)[layer]
    hd = g.head_dim
    mask = torch.zeros(hd, dtype=torch.bool)
    if g.deltanet:
        return mask
    rot = getattr(anatomy.skeleton(model_id)[1], "rotary_emb", None)
    if rot is None:
        return mask
    tc = registry.text_config(model_id)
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


def bgdn_side_acts(la, x: torch.Tensor, side: str, conv_tail: torch.Tensor | None = None) -> torch.Tensor:
    """Natural K or Q activations ``[B, T, Hk * dk]`` (fp32) of a bilinear GDN layer ``la`` from its normalized input
    ``x`` ``[B, T, d]`` (causal conv1d + SiLU + per-head L2 norm; optional prefix ``conv_tail`` ``[D, K-1, key_dim]``)."""
    from relp.layers.deltanet import _conv_eager, _l2
    B, T = x.shape[:2]
    kd = la.key_dim
    proj = la.q_proj if side == "q" else la.k_proj
    cw = la.conv1d.weight.squeeze(1)[(slice(0, kd) if side == "q" else slice(kd, 2 * kd))].float()
    c = _conv_eager(proj(x), cw, conv_tail)
    a = torch.nn.functional.silu(c).view(B, T, la.num_k_heads, la.head_k_dim)
    return _l2(a)[0].reshape(B, T, kd)


def side_hook_target(at, side: str, hd: int):
    """``(module, extract)`` for softmax attention ``at`` and ``side`` (``"k"`` or ``"q"``): the module to hook, and
    ``extract(out) -> [B, T, heads, hd]`` returning pre-RoPE, post-norm keys or queries."""
    from relp.rules import gate_in_q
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
    """The K neurons (``side`` ``k``: key-value heads · ``kd``) or Q neurons (``q``: query heads · ``kd``) layer
    ``layer`` has, 0 for a layer without; with no layer, the grid's width ``W``, the widest layer's. A list of poles
    numbers pole ``n`` of a layer ``layer · 2W + n``, ``+ W`` for its ``−`` pole, as ``ov_neurons.width``'s grid."""
    geo = geometry.layout(model_id)
    heads = (lambda g: g.kv_heads) if side == "k" else (lambda g: g.kv_heads if g.deltanet else g.q_heads)
    if layer is not None:
        g = geo[layer]
        return 0 if (g.deltanet and not g.bilinear) else heads(g) * g.kd
    return max((heads(g) * g.kd for g in geo if (not g.deltanet) or g.bilinear), default=0)


def shift_dims(model_id: str, layer: int = 0) -> int:
    """Number of leading key dimensions shifted by 1 position (Daughter's shifted half-keys: 64; 0 elsewhere)."""
    return int(getattr(registry.text_config(model_id), "key_shift_dims", 0))


def head_channel(model_id: str, layer: int, side: str) -> tuple[torch.Tensor, torch.Tensor]:
    """``(head, channel)`` ``[n]`` of each K neuron (its key-value head) or Q neuron (its query head) of ``layer``."""
    kd = geometry.layout(model_id)[layer].kd
    n = torch.arange(width(model_id, side, layer))
    return n // kd, n % kd


from rslens.ica import (  # noqa: F401
    _decorrelate,
    _random_rotation,
    _whiten_heads,
    best_cos,
    fastica,
    fastica_batched,
    finish_basis,
    fit_heads as _rslens_fit_heads,
    fit_ica_basis,
    moments,
    whiten_pca,
)


def fit_heads(X: torch.Tensor, parity: torch.Tensor, rank_tol: float = 1e-4, dev="cpu",
              split_mask: torch.Tensor | None = None, split_name: str = "rotary", **kwargs) -> list[dict]:
    """``rslens.ica.fit_heads`` preserving the ``rotary`` component flag even on all-True / all-False masks."""
    out = _rslens_fit_heads(X, parity, rank_tol=rank_tol, dev=dev, split_mask=split_mask,
                            split_name=split_name, **kwargs)
    if split_mask is not None and split_name == "rotary":
        mask = split_mask.bool().cpu()
        hd = int(X.shape[2])
        n_a = int(mask.sum().item())
        if n_a in (0, hd):
            flag = torch.full((hd,), n_a == hd, dtype=torch.bool)
            for h_dict in out:
                h_dict["rotary"] = flag.clone()
    return out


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
    (``registry.homes``: ``stdlogits/rs-lenses-<family>/<model>/kq-basis.pt``)."""
    return _basis.load_file(model_id, "kq")


def built(model_id: str) -> bool:
    """Whether every K/Q layer is available (natural channel bases, or local/released ICA bases)."""
    L = layers(model_id)
    if not L:
        return False
    need = fitted_layers(model_id)
    if not need:
        return True
    try:
        data = _load_bases(model_id)
    except Exception:
        return False
    return all(l in data.get(s, {}) for l in need for s in SIDES)


def _identity_basis(n_heads: int, dim: int, dev) -> dict:
    eye = torch.eye(dim, device=dev, dtype=torch.float32)[None].expand(n_heads, -1, -1).contiguous()
    n = n_heads * dim
    return {
        "W": eye, "A": eye, "mu": torch.zeros(n_heads, dim, device=dev, dtype=torch.float32),
        "live": torch.ones(n, dtype=torch.bool, device=dev),
        "stability": torch.ones(n, dtype=torch.float32, device=dev),
        "kurtosis": torch.full((n,), float("nan"), dtype=torch.float32, device=dev),
        "skew": torch.full((n,), float("nan"), dtype=torch.float32, device=dev),
    }


def basis(model_id: str, layer: int, dev="cpu") -> dict:
    """Layer ``layer``'s K/Q bases, fp32, ``{"k": …, "q": …}``: exact identity bases for natural layers (TGA/bTGA/bGDN),
    else the fitted ICA bases ``W``, ``A`` ``[heads, kd, kd]``, ``mu`` ``[heads, kd]``, ``live``, ``stability``,
    ``kurtosis`` and ``skew`` ``[heads · kd]``."""
    if natural(model_id, layer):
        g = geometry.layout(model_id)[layer]
        qh = g.kv_heads if g.deltanet else g.q_heads
        return {"k": _identity_basis(g.kv_heads, g.kd, dev), "q": _identity_basis(qh, g.kd, dev)}
    data = _load_bases(model_id)
    return {side: {k: v.to(dev) for k, v in data[side][int(layer)].items()} for side in SIDES}


def pairs(model_id: str, layer: int, dev="cpu", Rbar: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(M, β)``: ``M`` ``[H, kd_q, kd_k]``, each query head's ``scale · B_qᵀ B_bilin R̄ A_k`` against its key-value
    head's patterns (``scale · B_h`` for natural bilinear layers; ``R̄ = I`` for NoPE or on free NoPE coordinates),
    and ``β`` ``[H, kd_k]``, the head's average query's pull on each K neuron (0 for natural layers)."""
    from relp.rules import attention
    geo = geometry.layout(model_id)[layer]
    b = basis(model_id, layer, dev)
    scale = geo.kd ** -0.5 if geo.deltanet else float(
        getattr(attention(anatomy.skeleton(model_id)[1].layers[layer]), "scaling", geo.head_dim ** -0.5)
    )
    qh = geo.kv_heads if geo.deltanet else geo.q_heads
    A = b["k"]["A"].repeat_interleave(qh // geo.kv_heads, 0)  # [H, d, j]
    RA = A if Rbar is None else Rbar.to(dev).float() @ A
    B_bilin = projections.qk_bilinear(model_id, geo, dev)
    if B_bilin is not None:
        if B_bilin.shape[0] != qh:
            B_bilin = B_bilin.repeat_interleave(qh // B_bilin.shape[0], 0)
        RA = B_bilin @ RA
    return scale * b["q"]["A"].mT @ RA, scale * torch.einsum("hdj,hd->hj", RA, b["q"]["mu"])


# ---------------------------------------------------------------- activations and reads


def activations(b: dict, k: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(K, Q)``, ``[B, T, G · hd]`` and ``[B, T, H · hd]`` in fp32, from keys ``k`` ``[B, T, G, hd]`` and queries ``q``
    ``[B, T, H, hd]`` after their norms (``basis`` ``b``)."""
    K = torch.einsum("btgd,gcd->btgc", k.float() - b["k"]["mu"], b["k"]["W"])
    Q = torch.einsum("bthd,hcd->bthc", q.float() - b["q"]["mu"], b["q"]["W"])
    return K.flatten(2), Q.flatten(2)


def cross(b: dict, k: torch.Tensor, q: torch.Tensor, scale: float,
          B_bilin: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(λ, κ)``, each ``[B, T, H, hd]`` in fp32: every K neuron's query-side read in each query head reading it,
    ``λ_j(t) = scale · (B_hᵀ q̂_t) · a_j`` (its logit term at key ``s`` is ``λ_j(t) K_j(s)``), and every Q neuron's
    key-side read, ``κ_i(s) = scale · (B_h (k̂_s − μ)) · b_i`` (its term ``Q_i(t) κ_i(s)``)."""
    B_sz, T, H, hd = q.shape
    G = k.shape[2]
    rep = H // G
    qf = q.float()
    if B_bilin is not None:
        q_rot = torch.einsum("bthk,hke->bthe", qf, B_bilin)
        lam = scale * torch.einsum("btgrd,gdj->btgrj", q_rot.view(B_sz, T, G, rep, hd), b["k"]["A"]).reshape(B_sz, T, H, hd)
        kc = k.float() - b["k"]["mu"]
        bk = torch.einsum("grke,btge->btgrk", B_bilin.view(G, rep, hd, hd), kc)
        kap = scale * torch.einsum("btgrk,grki->btgri", bk, b["q"]["A"].view(G, rep, hd, hd)).reshape(B_sz, T, H, hd)
        return lam, kap
    # Zero-copy GQA: project grouped queries/keys directly against [G, hd, hd] and [G, rep, hd, hd].
    lam = scale * torch.einsum("btgrd,gdj->btgrj", qf.view(B_sz, T, G, rep, hd), b["k"]["A"]).reshape(B_sz, T, H, hd)
    kc = k.float() - b["k"]["mu"]  # [B, T, G, hd]
    kap = scale * torch.einsum("btgd,grdi->btgri", kc, b["q"]["A"].view(G, rep, hd, hd)).reshape(B_sz, T, H, hd)
    return lam, kap


def read_rows(model_id: str, layer: int, dev="cpu") -> dict:
    """Each K and Q neuron's row of the mixer's input, fp32: ``k`` ``[n_k, d]`` and ``q`` ``[n_q, d]``, its filter
    through its norm's gain and ``W_k`` or ``W_q``, each times the input norm's scale (``projections.qk``), covectors at the
    mixer's input. For bilinear GDN layers, returns the conv-summed ``Wk`` and ``Wq`` rows directly."""
    geo = geometry.layout(model_id)[layer]
    r = projections.qk(model_id, geo, dev)
    if geo.deltanet:
        rep = geo.q_heads // geo.kv_heads
        wq = r["Wq"].view(geo.kv_heads, rep, geo.kd, -1)[:, 0].flatten(0, 1) if rep > 1 else r["Wq"]
        return {"k": r["Wk"], "q": wq}
    G, H, hd = geo.kv_heads, geo.q_heads, geo.head_dim
    b = basis(model_id, layer, dev)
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
    B: torch.Tensor | None = None  # [H, hd, hd]: per-head bilinear routing matrix (bTGA)
    q_silu_d: torch.Tensor | None = None  # [B, T, H, hd]: σ(q_pre) when qk_silu (TGA/bTGA)
    k_silu_d: torch.Tensor | None = None  # [B, T, G, hd]: σ(k_pre) when qk_silu (TGA/bTGA)


class DeltaKQState(NamedTuple):
    """A bilinear GDN layer's K/Q decomposition state over a batch of documents (``attend_bgdn``), fp32."""
    un: object  # qk.Unrolled
    B: torch.Tensor  # [Hk, dk, dk]: per-head bilinear routing matrix
    M: torch.Tensor  # [Hk, dk, dk]: scale * B
    Q: torch.Tensor  # [B, T, Hk, dk]: natural unit query activations q̂
    K: torch.Tensor  # [B, T, Hk, dk]: natural unit key activations k̂
    q_rot: torch.Tensor  # [B, T, Hk, dk]: (q̂ @ B) * dk^-½
    rq: torch.Tensor  # [B, T, Hk, 1]: query L2 rsqrt
    rk: torch.Tensor  # [B, T, Hk, 1]: key L2 rsqrt
    rep: int
    scale: float


def attend_bgdn(la, x: torch.Tensor) -> DeltaKQState:
    """Bilinear GDN K/Q state over documents ``x`` ``[B, T, d]`` (input norm's output), fp32."""
    from neuron_lens.units import qk as qk_neurons
    un = qk_neurons.unrolled(la, x)
    B_sz, T, dk = x.shape[0], x.shape[1], la.head_k_dim
    hk = la.num_k_heads
    scale = dk ** -0.5
    B_f = un.B
    return DeltaKQState(
        un=un, B=B_f, M=scale * B_f,
        Q=un.q_raw, K=un.k.view(B_sz, T, hk, dk),
        q_rot=un.q.view(B_sz, T, hk, dk),
        rq=un.rq, rk=un.rk, rep=un.rep, scale=scale,
    )


def bgdn_ov_drivers(s: DeltaKQState, bi: torch.Tensor, t: torch.Tensor, v: torch.Tensor, ch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact split of bGDN OV neuron ``(v, ch)`` at ``(bi, t)`` over its key head's Q neurons ``[F, dk]``
    and K neurons split by pole ``[F, 2, dk]``; both sum exactly to the OV neuron's activation."""
    un = s.un
    T = un.gc.shape[-1]
    h = v // s.rep
    G = un.gc[bi, v]  # [F, T]
    late = torch.arange(T, device=t.device)[None] > t[:, None]
    gam = (G.gather(1, t[:, None]) - G).masked_fill(late, float("-inf")).exp()  # [F, T]
    wu = gam * un.u[bi, v, :, ch]  # [F, T]
    Kh = s.K[bi, :, h]  # [F, T, dk]
    gate = un.gate[bi, t, v, ch]  # [F]
    # Exact slot vector by pole: S_t[:, v, ch] = S_pos + S_neg (eliminates 1 of 3 Kh einsums).
    S_pos = torch.einsum("fr,frj->fj", wu, Kh.clamp_min(0))
    S_neg = torch.einsum("fr,frj->fj", wu, Kh.clamp_max(0))
    S_vec = S_pos + S_neg
    # Q neuron parts: Q_i(t) * (M_h[i] · S_vec) * gate
    MS = torch.einsum("fij,fj->fi", s.M[h], S_vec)
    qp = s.Q[bi, t, h] * MS * gate[:, None]
    # K neuron parts by pole: q_rot[t, j] * Σ_{r≤t} Γ_tr K_{j,±}(r) u_r * gate
    qr = s.q_rot[bi, t, h] * gate[:, None]  # [F, dk]
    kp = torch.stack([qr * S_pos, qr * S_neg], dim=1)
    return qp, kp


def bgdn_q_feeds(s: DeltaKQState, bi: torch.Tensor, t: torch.Tensor, h: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
    """``[F, rep * dv]``: exact OV neuron contributions of bGDN Q neuron ``(h, i)`` at ``(bi, t)`` (F-chunked batched
    einsum capped at ~64 MB: zero GPU→CPU syncs and O(1) peak memory)."""
    un = s.un
    T, dv = un.gc.shape[-1], un.u.shape[-1]
    F_, dev = len(bi), t.device
    if F_ == 0:
        return torch.empty(0, s.rep * dv, device=dev)
    vs = h[:, None] * s.rep + torch.arange(s.rep, device=dev)  # [F, rep]
    b2 = bi[:, None]
    G = un.gc[b2, vs]  # [F, rep, T]
    late = torch.arange(T, device=dev)[None] > t[:, None]
    gam = (G.gather(2, t[:, None, None].expand(-1, s.rep, 1)) - G).masked_fill(late[:, None], float("-inf")).exp()
    alpha = s.Q[bi, t, h, i][:, None] * torch.einsum("fj,frj->fr", s.M[h, i], s.K[bi, :, h])  # [F, T]
    w = gam * alpha[:, None, :]  # [F, rep, T]
    chunk = max(1, (16 * 2**20) // max(1, s.rep * T * dv))
    out = torch.empty(F_, s.rep, dv, device=dev)
    for s0 in range(0, F_, chunk):
        s1 = min(s0 + chunk, F_)
        u_sel = un.u[b2[s0:s1], vs[s0:s1]]  # [c, rep, T, dv]
        out[s0:s1] = torch.einsum("fvr,fvrd->fvd", w[s0:s1], u_sel)
    out = out * un.gate[b2, t[:, None], vs]
    return out.flatten(1)


def bgdn_k_feeds(s: DeltaKQState, bi: torch.Tensor, t: torch.Tensor, h: torch.Tensor, j: torch.Tensor,
                 lens: torch.Tensor | None = None) -> torch.Tensor:
    """``[F, rep, dv]``: exact OV neuron contributions of bGDN K neuron ``(h, j)`` at ``(bi, t)`` across all later reads
    (F-chunked batched einsum capped at ~64 MB: zero GPU→CPU syncs and O(1) peak memory)."""
    un = s.un
    T, dv = un.gc.shape[-1], un.u.shape[-1]
    F_, dev = len(bi), t.device
    if F_ == 0:
        return torch.empty(0, s.rep, dv, device=dev)
    vs = h[:, None] * s.rep + torch.arange(s.rep, device=dev)  # [F, rep]
    b2 = bi[:, None]
    G = un.gc[b2, vs]  # [F, rep, T]
    ar = torch.arange(T, device=dev)[None]
    drop = ar < t[:, None]
    if lens is not None:
        drop = drop | (ar >= lens[bi][:, None])
    ahead = (G - G.gather(2, t[:, None, None].expand(-1, s.rep, 1))).masked_fill(drop[:, None], float("-inf")).exp()
    w = ahead * s.q_rot[bi, :, h, j][:, None, :]  # [F, rep, T]
    gate_t = un.gate.transpose(1, 2)  # [B, Hv, T, dv] (view)
    chunk = max(1, (16 * 2**20) // max(1, s.rep * T * dv))
    gsum = torch.empty(F_, s.rep, dv, device=dev)
    for s0 in range(0, F_, chunk):
        s1 = min(s0 + chunk, F_)
        g_sel = gate_t[b2[s0:s1], vs[s0:s1]]  # [c, rep, T, dv]
        gsum[s0:s1] = torch.einsum("fvu,fvud->fvd", w[s0:s1], g_sel)
    return s.K[bi, t, h, j][:, None, None] * un.u[b2, vs, t[:, None]] * gsum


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
    from relp.adapters import norm_to_spec
    from relp.layers.norms import _normed_spec, _qk_normed_spec, _rope
    from relp.rules import gate_in_q, gate_proj

    from neuron_lens.units import ov as ov_neurons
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
    q_silu_d = k_silu_d = None
    if getattr(at, "qk_silu", False):
        q_silu_d, k_silu_d = torch.sigmoid(q), torch.sigmoid(k)
        q, k = torch.nn.functional.silu(q), torch.nn.functional.silu(k)
    qn, rq, _ = _qk_normed_spec(norm_to_spec(getattr(at, "q_norm", None)), q, torch.float32)
    kn, rk, _ = _qk_normed_spec(norm_to_spec(getattr(at, "k_norm", None)), k, torch.float32)
    qn, kn = qn.float(), kn.float()
    k_eff = _shift_keys(kn, shift)
    H, G = qn.shape[2], kn.shape[2]
    rep = H // G
    B_p = getattr(at, "qk_bilinear", None)
    B_f = None if B_p is None else B_p.float()
    q_for_scores = qn if B_f is None else torch.einsum("bthk,hke->bthe", qn, B_f)
    use_rope = cos is not None and sin is not None and cos.shape[-1] > 0
    if use_rope:
        cos = cos.to(device=x.device, dtype=torch.float32)
        sin = sin.to(device=x.device, dtype=torch.float32)
        q_rot = _rope(q_for_scores, cos[None, :, None], sin[None, :, None])
        k_rot = _rope(k_eff, cos[None, :, None], sin[None, :, None])
    else:
        cos = sin = None
        q_rot, k_rot = q_for_scores, k_eff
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
            v, rv = _normed_spec(norm_to_spec(vn_mod), v_raw, torch.float32)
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
    lam, kap = (None, None) if use_rope else cross(b, k_eff, qn, scale, B_bilin=B_f)
    # Exclude position 0 (<bos> / attention sink) from the running key mean so sink outliers don't bias early matches.
    K0 = K.clone()
    K0[:, 0] = 0
    Kbar = K0.cumsum(1) / torch.arange(T, device=x.device).clamp_min(1)[None, :, None, None]
    return State(qn, kn, rq, rk, p, v, sg, o, K, Q, lam, kap, Kbar, rep, K_raw, shift, v_per_head,
                 cos, sin, q_rot if use_rope else None, k_rot if use_rope else None, b, scale, rv,
                 B=B_f, q_silu_d=q_silu_d, k_silu_d=k_silu_d)


def kap_at(s: State, bi, t, h, c) -> torch.Tensor:
    """``[F, T]``: exact key-side cross read ``κ_{h,c}(t, u) = scale · (R_t b_{h,c}) · (R_u k̂_u)`` for queries
    ``(bi, t, h, c)`` over every key position ``u`` (for NoPE, precomputed ``s.kap[bi, :, h, c]``)."""
    if s.cos is None:
        return s.kap[bi, :, h, c]
    from relp.layers.norms import _rope
    b_vec = s.b["q"]["A"][h, :, c]  # [F, hd]
    if s.B is not None:
        b_vec = torch.einsum("fd,fde->fe", b_vec, s.B[h])
    b_rot = _rope(b_vec, s.cos[t], s.sin[t])  # [F, hd]
    return s.scale * torch.einsum("fd,fsd->fs", b_rot, s.k_rot[bi, :, h // s.rep])


def lam_at(s: State, bi, slot, g, c) -> torch.Tensor:
    """``[F, rep, T]``: exact query-side cross read ``λ_{g,c}(u, slot) = scale · (R_slot a_{g,c}) · (R_u q̂_u)`` for
    keys ``(bi, slot, g, c)`` over every query position ``u`` and query head in group ``g``."""
    if s.cos is None:
        hs = g[:, None] * s.rep + torch.arange(s.rep, device=g.device)
        return s.lam[bi[:, None], :, hs, c[:, None]]
    from relp.layers.norms import _rope
    B, T, H, hd = s.q_rot.shape
    a_rot = _rope(s.b["k"]["A"][g, :, c], s.cos[slot], s.sin[slot])  # [F, hd]
    q_g = s.q_rot.view(B, T, H // s.rep, s.rep, hd)[bi, :, g]  # [F, T, rep, hd]
    return s.scale * torch.einsum("fd,furd->fru", a_rot, q_g)


def lam_for_query(s: State, bi, tq, hq, c) -> torch.Tensor:
    """``[F, T]``: exact query-side cross read ``λ_{g,c}(tq, u) = scale · (R_u a_{g,c}) · (R_tq q̂_tq)`` for K neuron
    ``(hq // rep, c)`` across every key position ``u`` seen by query ``(bi, tq, hq)``."""
    if s.cos is None:
        return s.lam[bi, tq, hq, c][:, None].expand(-1, s.K.shape[1])
    from relp.layers.norms import _rope
    a_vec = s.b["k"]["A"][hq // s.rep, :, c]  # [F, hd]
    q_unrot = _rope(s.q_rot[bi, tq, hq][:, None, :].expand(-1, s.cos.shape[0], -1), s.cos[None], -s.sin[None])  # [F, T, hd]
    return s.scale * torch.einsum("fd,ftd->ft", a_vec, q_unrot)


def _rope_rot_mask(cos: torch.Tensor, sin: torch.Tensor, hd: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Active rotary half-indices ``m_rot`` (in ``[0, rd // 2)``), free (NoPE) coordinate indices ``d_free``
    (in ``[0, hd)``), and ``half = rd // 2``. Handles full RoPE, contiguous partial RoPE, and Gemma 4's
    non-contiguous proportional RoPE where ``cos.shape[-1] == hd`` with ``sin == 0`` on free coordinates."""
    rd = int(cos.shape[-1])
    half = rd // 2
    rot_half = ((sin[:, :half].abs().amax(0) > 0)
                | (sin[:, half:].abs().amax(0) > 0)
                | ((cos[:, :half] - 1.0).abs().amax(0) > 0)
                | ((cos[:, half:] - 1.0).abs().amax(0) > 0))
    m_rot = rot_half.nonzero(as_tuple=False).squeeze(1)
    rot_mask = torch.zeros(hd, dtype=torch.bool, device=cos.device)
    if len(m_rot):
        rot_mask[m_rot] = True
        rot_mask[m_rot + half] = True
    d_free = (~rot_mask).nonzero(as_tuple=False).squeeze(1)
    return m_rot, d_free, half


def pair_row(s: State, h, c, t, key_pos) -> torch.Tensor:
    """``[F, hd]``: exact row ``M_{h, c, :}(t − key_pos) = scale · (R_t B_h^T b_{h,c})ᵀ (R_{key_pos} A_g)``."""
    b_vec = s.b["q"]["A"][h, :, c]  # [F, hd]
    if s.B is not None:
        b_vec = torch.einsum("fd,fde->fe", b_vec, s.B[h])
    if s.cos is not None:
        from relp.layers.norms import _rope
        b_vec = _rope(_rope(b_vec, s.cos[t], s.sin[t]), s.cos[key_pos], -s.sin[key_pos])
    Ak = s.b["k"]["A"]
    F_n, hd = b_vec.shape
    if F_n == 0:
        return b_vec.new_empty(0, Ak.shape[-1])
    g = h // s.rep
    if F_n * hd * Ak.shape[-1] <= 4 * 2**20:
        return s.scale * torch.einsum("fd,fdj->fj", b_vec, Ak[g])
    order = g.argsort()
    counts = torch.bincount(g, minlength=Ak.shape[0]).tolist()
    out = b_vec.new_empty(F_n, Ak.shape[-1])
    off = 0
    for g_i, cnt in enumerate(counts):
        if cnt:
            idx = order[off:off + cnt]
            out[idx] = b_vec[idx] @ Ak[g_i]
            off += cnt
    return out.mul_(s.scale)


def pair_col(s: State, hq, g, c, tq, slot) -> torch.Tensor:
    """``[F, hd]``: exact column ``M_{hq, :, c}(tq − slot) = scale · (R_{tq} B_{hq})ᵀ B_h (R_{slot} a_{g,c})``."""
    a_vec = s.b["k"]["A"][g, :, c]  # [F, hd]
    if s.cos is not None:
        from relp.layers.norms import _rope
        a_vec = _rope(_rope(a_vec, s.cos[slot], s.sin[slot]), s.cos[tq], -s.sin[tq])
    if s.B is not None:
        a_vec = torch.einsum("fde,fe->fd", s.B[hq], a_vec)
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
    T, hd = s.K.shape[1], s.o.shape[-1]
    F_ = len(bi)
    if F_ == 0:
        return s.o.new_empty(0, s.rep, hd)
    hs = g[:, None] * s.rep + torch.arange(s.rep, device=g.device)  # [F, rep]
    b2 = bi[:, None]
    is_prev = (c < s.shift) if s.shift > 0 else torch.zeros_like(c, dtype=torch.bool)
    slot = torch.where(is_prev, t + 1, t)
    lim = T if lens is None else lens[bi]
    slot_c = slot.clamp_max(T - 1)
    w = s.p[b2, hs, :, slot_c[:, None]] * lam_at(s, bi, slot_c, g, c) * (
        s.K_raw[bi, t, g, c][:, None] - s.Kbar[bi, :, g, c])[:, None]
    if lens is not None:
        w = w * (torch.arange(T, device=g.device)[None, None, :] < lens[bi][:, None, None])
    if s.shift > 0 or lens is not None:
        w = w * (slot < lim)[:, None, None]
    v_slot = s.v[b2, slot_c[:, None], hs].unsqueeze(2) if s.v_per_head else s.v[bi, slot_c, g][:, None, None]
    o_t = s.o.transpose(1, 2)  # [B, H, T, hd] (view)
    sg_t = None if s.sg is None else s.sg.transpose(1, 2)  # [B, H, T, hd] (view)
    chunk = max(1, (16 * 2**20) // max(1, s.rep * T * hd))
    out = s.o.new_empty(F_, s.rep, hd)
    for s0 in range(0, F_, chunk):
        s1 = min(s0 + chunk, F_)
        b_c, hs_c = b2[s0:s1], hs[s0:s1]
        diff = v_slot[s0:s1] - o_t[b_c, hs_c]  # [c, rep, T, hd]
        if sg_t is not None:
            diff = diff * sg_t[b_c, hs_c]
        out[s0:s1] = torch.einsum("fru,frud->frd", w[s0:s1], diff)
    return out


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
    from relp.layers.norms import _rope
    k_w = _rope(torch.einsum("fs,fsd->fd", w, s.k_rot[bi, :, g]), s.cos[t], -s.sin[t])  # [F, hd]
    if s.B is not None:
        k_w = torch.einsum("fde,fe->fd", s.B[h], k_w)
    qp = s.scale * s.Q[bi, t, h] * torch.einsum("fd,fdi->fi", k_w, s.b["q"]["A"][h])
    q_mean = s.scale * (s.b["q"]["mu"][h] * k_w).sum(-1)
    F_n, T, hd = Kg.shape
    kp = Kg.new_zeros(F_n, 2, hd)
    k_mean = Kg.new_zeros(F_n) if return_k_mean else None
    if F_n == 0:
        return (qp, kp, q_mean, k_mean) if return_k_mean else (qp, kp, q_mean)
    qr = s.q_rot[bi, t, h]  # [F, hd]
    Ak = s.b["k"]["A"]  # [G, hd, hd]
    mu_k = s.b["k"]["mu"] if return_k_mean else None
    G = Ak.shape[0]
    m_rot, d_free, half = _rope_rot_mask(s.cos, s.sin, hd)
    order_g = g.argsort()
    counts_g = torch.bincount(g, minlength=G).tolist()
    if len(d_free):
        j_free = (Ak[:, d_free, :].abs().amax((0, 1)) > 0).nonzero(as_tuple=False).squeeze(1)
        if len(j_free):
            Ak_free = Ak[:, d_free, :][:, :, j_free]  # [G, n_free, n_jfree]
            lam_free = Kg.new_empty(F_n, len(j_free))
            off = 0
            for g_i, cnt in enumerate(counts_g):
                if cnt:
                    idx = order_g[off:off + cnt]
                    lam_free[idx] = qr[idx][:, d_free] @ Ak_free[g_i]
                    off += cnt
            lam_free.mul_(s.scale)
            Kg_f = Kg[:, :, j_free]
            kp[:, 0, j_free] += lam_free * torch.einsum("fs,fsj->fj", w, Kg_f.clamp_min(0))
            kp[:, 1, j_free] += lam_free * torch.einsum("fs,fsj->fj", w, Kg_f.clamp_max(0))
        if return_k_mean:
            k_mean += s.scale * w.sum(1) * (qr[:, d_free] * mu_k[g][:, d_free]).sum(-1)
    if len(m_rot):
        d_rot = torch.cat([m_rot, m_rot + half])
        j_rot = (Ak[:, d_rot, :].abs().amax((0, 1)) > 0).nonzero(as_tuple=False).squeeze(1)
        cos_r, sin_r = s.cos[:, m_rot], s.sin[:, m_rot]  # [T, r]
        qr1, qr2 = qr[:, m_rot], qr[:, m_rot + half]  # [F, r]
        n_jr = len(j_rot)
        Ak_rot = Ak[:, d_rot, :][:, :, j_rot] if n_jr else None
        kp_r0 = Kg.new_zeros(F_n, n_jr) if n_jr else None
        kp_r1 = Kg.new_zeros(F_n, n_jr) if n_jr else None
        f_chunk = max(1, (8 * 2**20) // max(1, T * max(2 * len(m_rot), n_jr)))
        off = 0
        for g_i, cnt in enumerate(counts_g):
            if not cnt:
                continue
            idx_g = order_g[off:off + cnt]
            off += cnt
            for s0 in range(0, cnt, f_chunk):
                idx = idx_g[s0:s0 + f_chunk]
                q1, q2 = qr1[idx], qr2[idx]
                q_at_s_rot = torch.cat([
                    q1[:, None, :] * cos_r[None] + q2[:, None, :] * sin_r[None],
                    q2[:, None, :] * cos_r[None] - q1[:, None, :] * sin_r[None],
                ], dim=-1)  # [c, T, 2r]
                w_c = w[idx]
                if n_jr:
                    wlam_r = w_c[:, :, None] * (q_at_s_rot @ Ak_rot[g_i]).mul_(s.scale)
                    Kg_r = Kg[idx][:, :, j_rot]
                    kp_r0[idx] = (wlam_r * Kg_r.clamp_min(0)).sum(1)
                    kp_r1[idx] = (wlam_r * Kg_r.clamp_max(0)).sum(1)
                if return_k_mean:
                    k_mean[idx] += s.scale * (w_c * (q_at_s_rot @ mu_k[g_i, d_rot])).sum(1)
        if n_jr:
            kp[:, 0, j_rot] += kp_r0
            kp[:, 1, j_rot] += kp_r1
    if return_k_mean:
        return qp, kp, q_mean, k_mean
    return qp, kp, q_mean
