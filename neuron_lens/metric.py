"""The residual's metric: how a covector (what a unit reads) becomes a vector (what a lens transports), and back.

Every layer reads the residual through an RMSNorm, ``y = γ ⊙ x / rms(x)`` (or a LayerNorm, which centres ``x``
first: GPT-NeoX; the σ below are then of the centred residual). Rescaling residual coordinate ``i`` by ``k``,
with every norm's ``γ_i`` divided by ``k`` and every write into the residual multiplied by it, leaves the model nearly
unchanged (only the rms sees it), so the raw basis carries a unit per coordinate: Gemma 4's coordinate scales span
80-1,600× (99th over 1st percentile), Qwen3-8B's 3-6×. A read that pairs a covector with a vector needs no metric
(``read_S``, ``write_R``, OV, edges); one that turns a covector into a vector (a neuron's read row, or the R-lens row
of a token, fed to a lens or a projection that takes vectors) does, and only a
per-coordinate ``s²`` that moves with the units keeps the read free of them: ``v = s² ⊙ c``. Here ``s² = σ / |γ|``,
with ``σ`` the residual's standard deviation per coordinate where a norm reads it (``x / rms``, over the lens corpus,
``02_fit.py --lens scale``) and ``γ`` that norm's weight: in the norm's frame, the read row times the residual's
scale (``σ ⊙ w`` for a neuron's row ``w``), between the row itself (``w / γ``, which needs a floor where ``γ ≈ 0``) and
the diagonal Haufe pattern (``σ² γ ⊙ w``). Findings §29 compares them. A length the model takes itself stays
Euclidean: every RMSNorm divides by the raw basis's rms (a QK footprint's size, a write's energy at the final norm).

A read that sets a vector against vectors, a write (or the residual, or a head's output) against the S-lens's token
footprints ``K ē``, asks which input token would put it there: an inverse problem, which the transpose (``ē · Kᵀ w``,
Euclidean) answers only where ``K`` doesn't stretch. ``polar(K)`` takes the midpoint between the transpose and the
inverse, ``ē · Kᵀ (K Kᵀ)^-½ w = (U ē) · w`` with ``K = (K Kᵀ)^½ U``: the footprints with the lens's stretch removed,
by its nearest rotation ``U``. Of the powers ``(K Kᵀ)^-p``, ``p = ½`` reads best on both models (findings §29).

A covector fed to the R-lens (a neuron's read row: ``read_R``; a router's, a gate's) becomes a vector through the R-lens's
own polar factor taken in the residual's metric, ``v = G c`` with ``G = S # Q⁻¹ = S^½ (S^½ Q S^½)^-½ S^½``
(``read_metric``): ``S = diag(s²)``, the frame of the norm the row reads through, and ``Q = Jᵀ W̄ᵀ W̄ J`` the lens's
readout Gram, ``W̄`` the centred kept unembedding times the final norm's scale. It whitens the read under the lens it is
read through, as ``polar`` does a write under the S-lens: each read takes its lens's polar factor in the frame its
direction is born in (a write in the raw residual, a read row in the norm's). Over ``v = s² ⊙ c`` it reads more of what
a pole's drivers name early and mid-depth and gives the same lists late; without ``S`` (``Q^-½`` in the raw basis)
it reads nothing on Gemma 4, whose coordinate scales span orders of magnitude (findings §29).

Points, each the input of a norm that reads the residual: ``in`` ``[L + 1, d]``, layer ``L``'s input (its input norm;
``in[L]`` for the last index is the final norm's input, the last layer's output), so layer ``L``'s output is
``in[L + 1]``; ``mid`` ``[L, d]``, layer ``L``'s MLP input (the norm that feeds the MLP).
"""
import functools

import torch

from neuron_lens import anatomy, arch, device as _dev
from neuron_lens.paths import FITS

TINY = 1e-12
FLOOR = 0.1  # polar: K Kᵀ's eigenvalues floored at this share of their mean, which keeps the lens's null space out (§29)


def fit_name(model_id: str) -> str:
    return f"scale-{arch.stem(model_id)}-L{arch.text_config(model_id).num_hidden_layers}-{arch.lens_corpus(model_id)}"


class Sums:
    """Even- and odd-document sums of ``x / rms(x)`` and its square per coordinate at every point, and position counts."""

    def __init__(self, n_layers: int, d: int, device="cpu"):
        z = lambda *s: torch.zeros(*s, device=device)
        self.sums = {"in": z(2, n_layers + 1, d), "in_sq": z(2, n_layers + 1, d), "mid": z(2, n_layers, d),
                     "mid_sq": z(2, n_layers, d), "n": z(2)}
        self.n_docs = [0, 0]

    def state(self) -> dict:
        return {"sums": self.sums, "n_docs": list(self.n_docs)}

    @classmethod
    def from_state(cls, state: dict, device="cpu"):
        self = cls.__new__(cls)
        self.sums = {k: v.to(device) for k, v in state["sums"].items()}
        self.n_docs = list(state["n_docs"])
        return self

    def add(self, point: str, layer: int, x: torch.Tensor, half: int, centre: bool = False) -> None:
        v = x.float()
        if centre:  # a LayerNorm reads the centred residual
            v = v - v.mean(-1, keepdim=True)
        v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True).clamp_min(TINY))
        dev = self.sums[point].device
        self.sums[point][half, layer] += v.sum(0).to(dev)
        self.sums[point + "_sq"][half, layer] += v.pow(2).sum(0).to(dev)

    def sigma(self, halves=(0, 1)) -> dict:
        n = self.sums["n"][list(halves)].sum()
        out = {}
        for p in ("in", "mid"):
            m = self.sums[p][list(halves)].sum(0) / n
            out[p] = (self.sums[p + "_sq"][list(halves)].sum(0) / n - m.pow(2)).clamp_min(0).sqrt()
        return out

    def split_half(self, point: str) -> list[float]:
        """Per layer, ``‖σ_even − σ_odd‖ / ‖σ‖``."""
        a, b, m = self.sigma((0,))[point], self.sigma((1,))[point], self.sigma()[point]
        return ((a - b).norm(dim=1) / m.norm(dim=1)).tolist()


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
    from neuron_lens import corpus
    from neuron_lens.rules import final_norm, is_centred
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
def scales(model_id: str) -> dict:
    """``{"in": [L + 1, d], "mid": [L, d]}``, the residual's per-coordinate σ (fp32, CPU): from the scale fit in
    ``data/fits/`` when it is there, else the release (the model's lens repo, ``arch.homes``, ``<model>/scale.pt``)."""
    path = FITS / f"{fit_name(model_id)}.pt"
    if path.exists():
        return Sums.from_state(torch.load(path, weights_only=False, map_location="cpu")["state"]).sigma()
    from huggingface_hub import hf_hub_download
    x = torch.load(hf_hub_download(arch.homes(model_id)[0], f"{arch.stem(model_id)}/scale.pt"), weights_only=True,
                   map_location="cpu")
    return {"in": x["in"].float(), "mid": x["mid"].float()}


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


def s2(model_id: str, point: str, layer: int, dev="cpu") -> torch.Tensor:
    """``[d]``: ``σ / |γ|`` at ``point`` (``in``, ``mid``, or ``out``, layer ``layer``'s output, ``in[layer + 1]``)."""
    if point == "out":
        point, layer = "in", layer + 1
    sigma = scales(model_id)[point][layer].clamp_min(TINY)
    g_abs = norm_weight(model_id, point, layer).abs()
    floor = (1e-6 * g_abs.median()).clamp_min(TINY)
    return (sigma / g_abs.clamp_min(floor)).to(dev)


def vector(c: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Covectors ``[n, d]`` to vectors."""
    return c * s2


def covector(v: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Vectors ``[n, d]`` to covectors."""
    return v / s2.clamp_min(TINY)


def cov_norm(c: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """``[n, 1]``: each covector row's length in the metric, ``√(c · s² c)``."""
    return (c.pow(2) * s2).sum(-1, keepdim=True).sqrt()


def vec_norm(v: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """``[n, 1]``: each vector row's length in the metric, ``√(v · v / s²)``."""
    return (v.pow(2) / s2.clamp_min(TINY)).sum(-1, keepdim=True).sqrt()


@functools.cache
def readout_gram(model_id: str) -> torch.Tensor:
    """``[d, d]`` (fp64, CPU): ``W̄ᵀ W̄``, the kept tokens' unembedding rows times the final norm's scale, centred over the
    kept tokens (and over coordinates, where that norm is a LayerNorm): the Gram of the R-lens's readout."""
    from neuron_lens.catalog import kept
    from neuron_lens.weights import tensors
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
    at a point whose metric is ``s2`` (the norm's frame that reads it), ``v = c @ G``. ``Q = Jᵀ W̄ᵀ W̄ J``
    (``readout_gram``); ``S^½ Q S^½``'s eigenvalues are floored at ``FLOOR`` of their mean without the loudest one (the
    readout's offset, findings §21), and ``G`` is at unit mean diagonal."""
    dev = J.device
    work = _dev.f64_device(dev)  # fp64: not on MPS
    Jd = J.to(work).double()  # moved, then widened: MPS can't hold the fp64 copy
    Q = Jd.T @ readout_gram(model_id).to(work) @ Jd
    sh = s2.to(work).double().sqrt()
    Qs = sh[:, None] * Q * sh[None, :]
    kap, U = torch.linalg.eigh((Qs + Qs.T) / 2)
    kap = kap.clamp_min(0)
    floor = FLOOR * kap[:-1].mean()
    G = sh[:, None] * ((U * (kap + floor).rsqrt()) @ U.T) * sh[None, :]
    return (G / G.diagonal().mean()).float().to(dev)


def to_vector(c: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """Covectors ``[n, d]`` to unit vectors for the R-lens through ``read_metric``'s ``G``, each row first at unit length
    in ``G``; a zero row stays zero."""
    c = c / ((c @ G) * c).sum(-1, keepdim=True).clamp_min(1e-30).sqrt()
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
    M = (U * (kap + FLOOR * kap.mean()).rsqrt()) @ U.T
    return (M / M.diagonal().mean()).float().to(K.device)
