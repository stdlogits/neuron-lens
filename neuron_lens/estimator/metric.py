"""The residual's metric: how a covector (what a unit reads) becomes a vector (what a lens transports), and back.

Every layer reads the residual through an RMSNorm, ``y = γ ⊙ x / rms(x)`` (or a LayerNorm, which centres ``x``
first: GPT-NeoX; the covariance below is then of the centred residual). Rescaling residual coordinate ``i`` by ``k``,
with every norm's ``γ_i`` divided by ``k`` and every write into the residual multiplied by it, leaves the model nearly
unchanged (only the rms sees it), so the raw basis carries a unit per coordinate: Gemma 4's coordinate scales span
80-1,600× (99th over 1st percentile), Qwen3-8B's 3-6×. A read that pairs a covector with a vector needs no metric
(``read_S``, ``write_R``, OV, edges); one that turns a covector into a vector (a neuron's read row, or the R-lens row
of a token, fed to a lens or a projection that takes vectors) does.

With the residual's full covariance ``Σ = Cov(x / rms(x))`` at every norm's input (``02_fit.py --lens cov``, released
as ``<model>/cov.pt``), the covariance in the norm's unit-free frame ``y = γ ⊙ x / rms`` is ``Σ_y = D_|γ| Σ D_|γ|``.
Taking its matrix square root there and mapping back to the residual gives the SPD metric

    S = D_|γ|⁻¹ Σ_y^½ D_|γ|⁻¹ = Σ # D_|γ|⁻²,

which stays strictly covariant under per-coordinate rescalings ``x → K x, γ → K⁻¹ γ`` (``S → K S K``), and captures
cross-coordinate correlations in the norm's frame (rotation-covariant in ``y``). Because eigendecomposition runs on
``Σ_y`` in the norm's unit-free frame, it stays well-conditioned even where ``|γ|`` spans orders of magnitude
(Gemma 4). A length the model takes itself stays Euclidean: every RMSNorm divides by the raw basis's rms.

A read that sets a vector against vectors, a write (or the residual, or a head's output) against the S-lens's token
footprints ``K ē``, asks which input token would put it there: an inverse problem, which the transpose (``ē · Kᵀ w``,
Euclidean) answers only where ``K`` doesn't stretch. ``polar(K)`` takes the midpoint between the transpose and the
inverse, ``ē · Kᵀ (K Kᵀ)^-½ w = (U ē) · w`` with ``K = (K Kᵀ)^½ U``: the footprints with the lens's stretch removed,
by its nearest rotation ``U``. Of the powers ``(K Kᵀ)^-p``, ``p = ½`` reads best on both models (findings §29).

A covector fed to the R-lens (a neuron's read row: ``read_R``; a router's, a gate's) becomes a vector through the R-lens's
own polar factor taken in the residual's metric, ``v = G c`` with ``G = S # Q⁻¹ = L (Lᵀ Q L)^-½ Lᵀ`` (``read_metric``,
for any invertible ``L`` with ``L Lᵀ = S``): ``Q = Jᵀ W̄ᵀ W̄ J`` is the lens's readout Gram, ``W̄`` the centred kept
unembedding times the final norm's scale. It whitens the read under the lens it is read through, as ``polar`` does a
write under the S-lens (findings §29).

Points, each the input of a norm that reads the residual: ``in`` ``[L + 1, d, d]``, layer ``L``'s input (its input norm;
``in[L]`` for the last index is the final norm's input, the last layer's output), so layer ``L``'s output is
``in[L + 1]``; ``mid`` ``[L, d, d]``, layer ``L``'s MLP input (the norm that feeds the MLP).
"""
import functools

import torch

from neuron_lens import device as _dev
from neuron_lens.models import anatomy, arch
from neuron_lens.paths import FITS

TINY = 1e-12
COV_FLOOR = 1e-4  # Σ_y eigenvalue floor share (keeps S and S⁻¹ well-conditioned)
FLOOR = 0.1  # polar: K Kᵀ's eigenvalues floored at this share of their mean, which keeps the lens's null space out (§29)


def fit_name(model_id: str) -> str:
    return f"cov-{arch.stem(model_id)}-L{arch.text_config(model_id).num_hidden_layers}-{arch.lens_corpus(model_id)}"


class Sums:
    """Even- and odd-document sums of ``v = x / rms(x)`` and its outer product ``vᵀ v`` at every point, and position
    counts (for full covariance ``cov.pt``)."""

    def __init__(self, n_layers: int, d: int, device="cpu"):
        z = lambda *s: torch.zeros(*s, device=device)
        self.sums = {"in": z(2, n_layers + 1, d), "in_xx": z(2, n_layers + 1, d, d),
                     "mid": z(2, n_layers, d), "mid_xx": z(2, n_layers, d, d), "n": z(2)}
        self.n_docs = [0, 0]

    def state(self) -> dict:
        return {"sums": self.sums, "n_docs": list(self.n_docs)}

    @classmethod
    def from_state(cls, state: dict, device="cpu"):
        self = cls.__new__(cls)
        self.sums = {k: v.to(device) for k, v in state["sums"].items()}
        self.n_docs = list(state["n_docs"])
        return self

    def merge(self, other: "Sums") -> "Sums":
        for k, v in other.sums.items():
            self.sums[k] += v.to(self.sums[k].device)
        for h in (0, 1):
            self.n_docs[h] += other.n_docs[h]
        return self

    def add(self, point: str, layer: int, x: torch.Tensor, half: int, centre: bool = False) -> None:
        v = x.float()
        if centre:  # a LayerNorm reads the centred residual
            v = v - v.mean(-1, keepdim=True)
        v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True).clamp_min(TINY))
        dev = self.sums[point].device
        self.sums[point][half, layer] += v.sum(0).to(dev)
        self.sums[point + "_xx"][half, layer] += (v.T @ v).to(dev)

    def cov(self, halves=(0, 1), points=("in", "mid")) -> dict:
        """``{"in": [L + 1, d, d], "mid": [L, d, d]}`` centred covariance in fp32 (computed layer by layer in fp64
        so peak memory stays O(d²) instead of O(L·d²))."""
        h_list = list(halves)
        n = float(self.sums["n"][h_list].sum().item())
        out = {}
        for p in points:
            src_m, src_xx = self.sums[p], self.sums[p + "_xx"]
            work = _dev.f64_device(src_m.device)
            L, d = src_m.shape[1], src_m.shape[2]
            res = torch.empty(L, d, d, dtype=torch.float32, device=src_m.device)
            if n <= 0:
                res.fill_(float("nan"))
                out[p] = res
                continue
            for l in range(L):
                m = src_m[h_list, l].to(work).double().sum(0) / n
                xx = src_xx[h_list, l].to(work).double().sum(0) / n
                C = xx - torch.outer(m, m)
                res[l] = (0.5 * (C + C.T)).float().to(src_m.device)
            out[p] = res
        return out

    def sigma(self, halves=(0, 1)) -> dict:
        c = self.cov(halves)
        return {p: c[p].diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt() for p in ("in", "mid")}

    def split_half(self, point: str) -> list[float]:
        """Per layer, ``‖C_even − C_odd‖_F / ‖C‖_F`` (computed one layer at a time in fp64 to avoid GPU OOM)."""
        n0 = float(self.sums["n"][0].item())
        n1 = float(self.sums["n"][1].item())
        src_m, src_xx = self.sums[point], self.sums[f"{point}_xx"]
        L = src_m.shape[1]
        if not (n0 > 0 and n1 > 0):
            return [float("nan")] * L
        work = _dev.f64_device(src_m.device)
        n = n0 + n1
        out = []
        for l in range(L):
            m0 = src_m[0, l].to(work).double() / n0
            m1 = src_m[1, l].to(work).double() / n1
            mm = (src_m[0, l].to(work).double() + src_m[1, l].to(work).double()) / n
            c0 = src_xx[0, l].to(work).double() / n0 - torch.outer(m0, m0)
            c1 = src_xx[1, l].to(work).double() / n1 - torch.outer(m1, m1)
            cm = (src_xx[0, l].to(work).double() + src_xx[1, l].to(work).double()) / n - torch.outer(mm, mm)
            c0 = 0.5 * (c0 + c0.T)
            c1 = 0.5 * (c1 + c1.T)
            cm = 0.5 * (cm + cm.T)
            out.append(float(((c0 - c1).norm() / cm.norm().clamp_min(TINY)).item()))
        return out


@torch.no_grad()
def scale_doc(stack, ids: torch.Tensor, acc: Sums, half: int, first: int) -> None:
    """One text document's residual at every point into ``acc``, at positions ``[first, T − 1)``, where the
    lenses seed (``transport.SKIP_FIRST``)."""
    scale_docs(stack, [ids], [half], acc, first, batch_docs=1)


@torch.no_grad()
def scale_docs(stack, docs: list, halves: list[int], acc: Sums, first: int, batch_docs: int = 64,
               on_batch=None) -> None:
    """Batched ``scale_doc`` over ``docs`` with per-doc ``halves`` (0 or 1): registers hooks once and runs
    ``batch_docs`` documents at a time (padded to a multiple of 64 via ``corpus.batch``)."""
    from neuron_lens.data import corpus
    from neuron_lens.estimator.rules import final_norm, is_centred
    if not docs:
        return
    dev = stack.get_input_embeddings().weight.device
    hooks, n = [], len(stack.layers)
    cur = {}

    def at(point, layer):
        def f(module, args, kwargs=None):
            x = args[0] if args else kwargs["hidden_states"]
            centred = is_centred(module)
            xf = x.reshape(-1, x.shape[-1])
            for h_idx in cur["active"]:
                acc.add(point, layer, xf.index_select(0, cur["idx"][h_idx]), h_idx, centred)
        return f

    for layer, lay in enumerate(stack.layers):
        n1 = anatomy.module(lay, anatomy.parts(lay).n1)  # the layer's input: its input norm's, or the layer's own
        hooks.append(n1.register_forward_pre_hook(at("in", layer)) if n1 is not None else
                     lay.register_forward_pre_hook(at("in", layer), with_kwargs=True))
        hooks.append(arch.mid_point(lay).register_forward_pre_hook(at("mid", layer)))
    hooks.append(final_norm(stack).register_forward_pre_hook(at("in", n)))
    try:
        for a in range(0, len(docs), batch_docs):
            b = min(a + batch_docs, len(docs))
            sub_docs, sub_h = docs[a:b], halves[a:b]
            tens = [d if isinstance(d, torch.Tensor) else torch.tensor(d, dtype=torch.long) for d in sub_docs]
            ids, attn_mask = corpus.batch(tens)
            T = ids.shape[1]
            lens = torch.tensor([len(d) for d in tens], dtype=torch.long)
            ar = torch.arange(T)[None]
            valid = (ar >= first) & (ar < (lens - 1)[:, None])
            ht = torch.tensor(sub_h, dtype=torch.long)[:, None].expand(b - a, T)
            fv, fh = valid.reshape(-1), ht.reshape(-1)
            idx0 = (fv & (fh == 0)).nonzero(as_tuple=False).squeeze(1)
            idx1 = (fv & (fh == 1)).nonzero(as_tuple=False).squeeze(1)
            n0, n1_c = len(idx0), len(idx1)
            cur["active"] = tuple(h for h, c in ((0, n0), (1, n1_c)) if c > 0)
            cur["idx"] = (idx0.to(dev), idx1.to(dev))
            stack(input_ids=ids.to(dev), attention_mask=attn_mask.to(dev), use_cache=False)
            acc.sums["n"][0] += n0
            acc.sums["n"][1] += n1_c
            acc.n_docs[0] += sum(1 for h in sub_h if h == 0)
            acc.n_docs[1] += sum(1 for h in sub_h if h == 1)
            if on_batch is not None:
                on_batch(b, sum(len(d) for d in tens))
    finally:
        for h in hooks:
            h.remove()


@functools.cache
def covs(model_id: str) -> dict:
    """``{"in": [L + 1, d, d], "mid": [L, d, d]}`` full residual covariance (fp32, CPU) from local ``cov-*.pt`` or Hub
    ``<model>/cov.pt``."""
    path = FITS / f"{fit_name(model_id)}.pt"
    if path.exists():
        return Sums.from_state(torch.load(path, weights_only=False, map_location="cpu")["state"]).cov()
    from huggingface_hub import hf_hub_download
    x = torch.load(hf_hub_download(arch.homes(model_id)[0], f"{arch.stem(model_id)}/cov.pt"), weights_only=True,
                   map_location="cpu")
    return {"in": x["in"].float(), "mid": x["mid"].float()}


@functools.cache
def scales(model_id: str) -> dict:
    """``{"in": [L + 1, d], "mid": [L, d]}`` per-coordinate σ (fp32, CPU), extracted from ``covs``."""
    c = covs(model_id)
    return {p: c[p].diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt() for p in ("in", "mid")}


def norm_weight(model_id: str, point: str, layer: int) -> torch.Tensor:
    """The scale of the norm that reads ``point`` at ``layer`` (``in``: the layer's input norm, or the final norm
    past the last layer; ``mid``: the norm that feeds the MLP), as it multiplies (``arch.norm_scale``), or ones where
    the sublayer reads the residual itself (OLMo 2 and 3)."""
    n = arch.text_config(model_id).num_hidden_layers
    if point == "in" and layer == n:
        return arch.final_scale(model_id)
    p = anatomy.layer_parts(model_id, layer)
    g = arch.norm_scale(model_id, arch.layout(model_id)[layer], p.n1 if point == "in" else p.n2)
    return torch.ones(arch.text_config(model_id).hidden_size) if g is None else g


def from_cov(cov: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(S, L, L_inv)`` (fp32, CPU) from full residual covariance ``cov`` ``[d, d]`` and norm weight ``g`` ``[d]``:
    ``S = D_|γ|⁻¹ (D_|γ| Σ D_|γ|)^½ D_|γ|⁻¹``, with invertible factor ``L`` (``L Lᵀ = S``) and ``L_inv``
    (``L_invᵀ L_inv = S⁻¹``, ``L_inv L = I``). Eigendecomposition runs in fp64 in the unit-free norm frame."""
    g_abs = g.abs().float()
    floor_g = (1e-6 * g_abs.median()).clamp_min(TINY)
    g_safe = g_abs.clamp_min(floor_g)
    work = _dev.f64_device(_dev.default())
    gd = g_safe.to(work).double()
    Sig_y = gd[:, None] * cov.to(work).double() * gd[None, :]
    Sig_y = 0.5 * (Sig_y + Sig_y.T)
    lam, U = torch.linalg.eigh(Sig_y)
    lam = lam.clamp_min(0.0)
    fl = max(COV_FLOOR * float(lam.mean()), TINY)
    lam_f = lam + fl
    inv_g = 1.0 / gd
    S = inv_g[:, None] * ((U * lam_f.sqrt()) @ U.T) * inv_g[None, :]
    S = 0.5 * (S + S.T)
    L = inv_g[:, None] * (U * lam_f.pow(0.25))
    L_inv = (lam_f.pow(-0.25)[:, None] * U.T) * gd[None, :]
    return S.float().cpu(), L.float().cpu(), L_inv.float().cpu()


@functools.lru_cache(maxsize=128)
def _build_factors(model_id: str, point: str, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    S, L, L_inv = from_cov(covs(model_id)[point][layer], norm_weight(model_id, point, layer))
    S._metric_pack = (L, L_inv)
    return S, L, L_inv


def _unpack(s2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(L, L_inv)`` for a 2D SPD metric tensor ``s2`` ``[d, d]``, using cached factors when present else computing
    diagonal-preconditioned fp64 ``eigh`` on the fly."""
    pack = getattr(s2, "_metric_pack", None)
    if pack is not None and pack[0].device == s2.device:
        return pack
    dev = s2.device
    work = _dev.f64_device(dev)
    Sd = s2.to(work).double()
    Sd = 0.5 * (Sd + Sd.T)
    diag = Sd.diagonal().clamp_min(TINY).sqrt()
    C = Sd / (diag[:, None] * diag[None, :])
    lam, U = torch.linalg.eigh(0.5 * (C + C.T))
    lam_f = lam.clamp_min(TINY)
    L = (diag[:, None] * (U * lam_f.sqrt())).float().to(dev)
    L_inv = ((lam_f.rsqrt()[:, None] * U.T) / diag[None, :]).float().to(dev)
    s2._metric_pack = (L, L_inv)
    return L, L_inv


def to(s2: torch.Tensor, dev) -> torch.Tensor:
    """Move a metric tensor ``s2`` and its cached ``(L, L_inv)`` factors to ``dev``."""
    out = s2.to(dev)
    pack = getattr(s2, "_metric_pack", None)
    if pack is not None:
        out._metric_pack = (pack[0].to(dev), pack[1].to(dev))
    return out


def s2(model_id: str, point: str, layer: int, dev="cpu") -> torch.Tensor:
    """``[d, d]`` SPD residual metric ``S = D_|γ|⁻¹ (D_|γ| Σ D_|γ|)^½ D_|γ|⁻¹`` at ``point`` (``in``, ``mid``, or
    ``out``, layer ``layer``'s output, ``in[layer + 1]``)."""
    if point == "out":
        point, layer = "in", layer + 1
    S, L, L_inv = _build_factors(model_id, point, layer)
    out = S.to(dev)
    if out is not S:
        out._metric_pack = (L.to(dev), L_inv.to(dev))
    return out


def vector(c: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Covectors ``[..., d]`` to vectors."""
    return c @ s2


def covector(v: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Vectors ``[..., d]`` to covectors."""
    _, L_inv = _unpack(s2)
    return (v @ L_inv.T) @ L_inv


def whiten_cov(c: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Whiten covectors ``[..., d]`` by ``L`` (``L Lᵀ = S``) so Euclidean inner products equal ``c₁ S c₂ᵀ``."""
    L, _ = _unpack(s2)
    return c @ L


def whiten_vec(v: torch.Tensor, s2: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Whiten vectors along ``dim`` by ``L_inv`` (``L_invᵀ L_inv = S⁻¹``) so Euclidean inner products equal ``v₁ᵀ S⁻¹ v₂``."""
    d_ax = dim if dim >= 0 else v.dim() + dim
    _, L_inv = _unpack(s2)
    if d_ax == v.dim() - 1:
        return v @ L_inv.T
    return (v.transpose(d_ax, -1) @ L_inv.T).transpose(d_ax, -1)


def cov_norm(c: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """``[..., 1]``: each covector row's length in the metric, ``√(c S cᵀ)``."""
    return whiten_cov(c, s2).norm(dim=-1, keepdim=True)


def vec_norm(v: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """``[..., 1]``: each vector row's length in the metric, ``√(v S⁻¹ vᵀ)``."""
    return whiten_vec(v, s2).norm(dim=-1, keepdim=True)


@functools.cache
def readout_gram(model_id: str) -> torch.Tensor:
    """``[d, d]`` (fp64, CPU): ``W̄ᵀ W̄``, the kept tokens' unembedding rows times the final norm's scale, centred over the
    kept tokens (and over coordinates, where that norm is a LayerNorm): the Gram of the R-lens's readout."""
    from neuron_lens.data.catalog import kept
    from neuron_lens.models.weights import tensors
    name = arch.names(model_id)["unembed"]
    U = tensors(model_id, [name])[name][kept(model_id)]
    dev = _dev.default()
    f64 = _dev.f64_device(dev)
    g = arch.final_scale(model_id, dev)
    gram = torch.zeros(len(g), len(g), dtype=torch.float64, device=f64)
    total = torch.zeros(len(g), dtype=torch.float64, device=f64)
    for s in range(0, len(U), 16384):
        u = arch.centre(U[s:s + 16384].to(dev, torch.float32) * g, model_id)
        gram += (u.T @ u).to(f64).double()
        total += u.sum(0).to(f64).double()
    mean = total / len(U)
    return (gram - len(U) * torch.outer(mean, mean)).cpu()


def read_metric(model_id: str, J: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """``[d, d]`` (fp32, on ``J``'s device): ``G = S # Q⁻¹`` for covectors read through the R-lens ``J`` ``[d_target, d]``
    at a point whose metric is ``s2`` ``[d, d]``, ``v = c @ G``. ``Q = Jᵀ W̄ᵀ W̄ J`` (``readout_gram``); ``Lᵀ Q L``'s
    eigenvalues are floored at ``FLOOR`` of their mean without the loudest one (the readout's offset, findings §21),
    and ``G`` is at unit median diagonal."""
    dev = J.device
    work = _dev.f64_device(dev)  # fp64: not on MPS
    Jd = J.to(work).double()  # moved, then widened: MPS can't hold the fp64 copy
    Q = Jd.T @ readout_gram(model_id).to(work) @ Jd
    L = _unpack(s2)[0].to(work).double()
    Qs = L.T @ Q @ L
    kap, U = torch.linalg.eigh((Qs + Qs.T) / 2)
    kap = kap.clamp_min(0)
    floor = (FLOOR * kap[:-1].mean()).clamp_min(TINY)
    G = L @ ((U * (kap + floor).rsqrt()) @ U.T) @ L.T
    return (G / G.diagonal().median().clamp_min(TINY)).float().to(dev)


def to_vector(c: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """Covectors ``[n, d]`` to unit vectors for the R-lens through ``read_metric``'s ``G``; a zero row stays zero."""
    v = c @ G
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)


def polar(K: torch.Tensor) -> torch.Tensor:
    """``[d, d]`` (on ``K``'s device): ``(K Kᵀ)^-½`` for an S-lens ``K`` ``[d, d_in]``, its eigenvalues floored at
    ``FLOOR`` of their mean, at unit mean diagonal. Vectors ``w`` ``[n, d]`` read against the footprints as
    ``w @ polar(K) @ K`` (covectors on the embeddings) rather than ``w @ K``."""
    work = _dev.f64_device(K.device)  # fp64: CUDA or CPU (not MPS)
    Kd = K.to(work).double()
    kap, U = torch.linalg.eigh(Kd @ Kd.T)
    kap = kap.clamp_min(0)
    floor = (FLOOR * kap.mean()).clamp_min(TINY)
    M = (U * (kap + floor).rsqrt()) @ U.T
    return (M / M.diagonal().mean().clamp_min(TINY)).float().to(K.device)
