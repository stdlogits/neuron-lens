"""The R-lens and the S-lens: one Jacobian estimator, run in two directions.

Both lenses average a Jacobian of the residual stream over a corpus, summed over offsets as
in the J-lens, and read it with a token matrix:
- **R-lens** (reverse mode): ``J_L = mean_t Σ_{t'≥t} ∂h_final(t') / ∂h_L(t)``, from layer
  ``L`` to the final layer's output (before the final norm), read with ``W_U``: what an
  activation makes the model say, here and later. Its ``out`` lens starts from each layer's
  output (Drowse's estimator, the lens Drowse loads; MLP writes land there), its ``mid`` lens
  from the residual each layer's MLP reads (MLP read directions, and attention writes).
- **S-lens** (forward mode): ``K_L = mean_t Σ_{s≤t} ∂h_L(t) / ∂e(s)``, from the token
  embeddings to each layer, read with ``W_E``: which tokens, here or earlier, made an
  activation. Its targets are ``mid`` and ``out`` too.

``mid`` is the residual after the layer's mixer (the input of the MLP's norm), or in a parallel
block (GPT-NeoX's), where the MLP reads what the mixer reads, the layer's input (the layer below's
``out``, or the embeddings); ``out`` is the layer's output.

The derivative is RelP's (``neuron_lens.rules`` states the rules and applies them to the
model for autograd, which the tests use as the reference). Under the rules each decoder layer
is, on a given document, a fixed linear map of the residual; ``neuron_lens.layers`` writes those
maps out by component (norms, softmax attention, Gated DeltaNet, dense and sparse MLPs), runs the
primal once per document and keeps each layer's constants. The S-lens pushes tangents up through
the maps, the R-lens pulls cotangents down through their transposes, ``dim_batch`` basis
directions at a time, so each layer is a few matrix products over ``dim_batch × positions`` rows,
written out by hand (no autograd). On CUDA the layer steps are compiled, which fuses the
elementwise work between the products. With every direction of ``d_model`` going through a dense
MLP, each layer's map is multiplied out first (``layers.contract``), so the sweep runs a layer at a
time, every block of directions through it, instead of a block at a time.

One end is fixed in each lens, so ``d_model`` basis directions of that end cover every layer
at the other. The seed goes at every valid position and the read is averaged over them.
Valid positions are ``[SKIP_FIRST, T − 1)``: attention sinks and the final position are out,
as in Drowse. Only valid positions ever carry a tangent or a cotangent (attention is causal,
so nothing seeded there reaches an earlier position, and nothing at an earlier position is
read), and the final position is dropped before the primal, since no valid position attends
to it.

**Documents** are weighted by their valid position count (per-position means, matching
``metric.Sums``; equal per-document weight when all documents share a length) and alternate
between two halves, even and odd, for split-half checks.
"""
import functools

import torch

from neuron_lens import device as dev_util

SKIP_FIRST = 16  # Drowse's attention-sink cut; Drowse loads only lenses fitted with it
TARGETS = {"R": ("out", "mid"), "S": ("mid", "out")}
BAR_TARGETS = {"R": ("out", "mid", "in", "attn"), "S": ("mid", "out")}
DIM_BATCH = 256


class Accumulator:
    """Position-weighted sums of per-document estimates, ``[layer, d_out, d_in]`` per target, in
    two halves (even and odd documents). The fit format is ``{"meta", "state", "next_doc"}`` with
    ``state = {"sums": {(target, half): tensor}, "n_docs": [even, odd], "weights": [even, odd]}``."""

    def __init__(self, layers: dict[str, int], d: int, device="cpu", d_in: int | None = None):
        """``d_in``: the S-lens's source width when it is seeded in a subspace (``basis``)."""
        self.sums = {(t, h): torch.zeros(n, d, d if d_in is None else d_in, device=device)
                     for t, n in layers.items() for h in (0, 1)}
        self.n_docs = [0, 0]
        self.weights = [0.0, 0.0]

    def mean(self, target: str, half: int | None = None) -> torch.Tensor:
        halves = (0, 1) if half is None else (half,)
        w = sum(self.weights[h] for h in halves)
        return sum(self.sums[(target, h)] for h in halves) / w

    def split_half(self, target: str) -> list[float]:
        """Per layer, ``‖mean_even − mean_odd‖ / ‖mean‖``: how differently the two halves of
        the corpus read (``nan`` while a half is empty)."""
        a, b = (self.sums[(target, h)] for h in (0, 1))
        w0, w1 = self.weights
        if not (w0 and w1):
            return [float("nan")] * a.shape[0]
        return [((a[l] / w0 - b[l] / w1).norm() / ((a[l] + b[l]) / (w0 + w1)).norm()).item()
                for l in range(a.shape[0])]

    def merge(self, other: "Accumulator") -> None:
        for key, tensor in other.sums.items():
            self.sums[key] += tensor.to(self.sums[key].device)
        self.n_docs = [a + b for a, b in zip(self.n_docs, other.n_docs)]
        self.weights = [a + b for a, b in zip(self.weights, other.weights)]

    def state(self) -> dict:
        return {"sums": self.sums, "n_docs": list(self.n_docs), "weights": list(self.weights)}

    @classmethod
    def from_state(cls, state: dict, device=None) -> "Accumulator":
        acc = cls.__new__(cls)
        acc.sums = {k: v if device is None else v.to(device) for k, v in state["sums"].items()}
        acc.n_docs = list(state["n_docs"])
        acc.weights = [float(w) for w in state["weights"]]
        return acc


def valid_positions(T: int, device=None) -> torch.Tensor:
    if T - 1 <= SKIP_FIRST:
        raise ValueError(f"{T} tokens leave no valid positions after the first {SKIP_FIRST}")
    return torch.arange(SKIP_FIRST, T - 1, device=device)


def _maps(model):
    """``(linearize, jvp, vjp)`` for a decoder stack (``neuron_lens.layers``, every family)."""
    from neuron_lens.estimator import layers
    return layers.linearize, layers.jvp, layers.vjp


def _rows(maps):
    from neuron_lens.estimator.layers import rows
    return rows(maps)


def decoder_stack(model):
    """The decoder stack (``.layers``, ``.config``, ``get_input_embeddings()``) of a loaded model: a
    causal LM's base model (Qwen3's ``.model``, GPT-NeoX's ``.gpt_neox``), or a multimodal one's
    ``.model.language_model``."""
    inner = getattr(model, "base_model", model)
    return getattr(inner, "language_model", inner)


@functools.cache
def _compiled(step):
    # Stratified lengths × layer types (sliding/global, DeltaNet/attention) exceed dynamo's default 8-shape limit.
    if torch._dynamo.config.cache_size_limit < 64:
        torch._dynamo.config.cache_size_limit = 64
    return torch.compile(step, dynamic=False)


def _step(step, device: torch.device):
    """``step`` as it runs on ``device``: compiled on CUDA (1.6× on an H100, where unfused it
    spent half its time between the matrix products) and MPS (2.0-3.5× on Apple Silicon), eager
    on CPU. Shapes stay fixed, so full-length documents keep kernels specialized to them: after
    a shorter document, a shape-generic compile made them 10% slower. Past dynamo's recompile
    limit (64 shapes), rarer document lengths run eagerly."""
    return _compiled(step) if device.type in ("cuda", "mps") else step


def _blocks(k: int, dim_batch: int, N: int = 128) -> list[tuple[int, int]]:
    """Partition ``k`` directions into blocks sized for sequence length ``N``: scales ``dim_batch`` down by powers of
    two when ``N > 128`` so mixer peak memory stays bounded across stratified lengths without extra compile shapes."""
    shift = (max(0, N - 1) // 128).bit_length()
    b_eff = max(1, min(dim_batch, max(32, dim_batch >> shift)))
    return [(s, min(b_eff, k - s)) for s in range(0, k, b_eff)]


def _contracts(maps: list, tangents: int, d: int) -> bool:
    """Whether a sweep of ``tangents`` directions should use the layer-major sweep (all ``d`` directions,
    with tiled contracted MLPs for dense layers and batched layer-major sweeps for MoE layers)."""
    from neuron_lens.estimator import layers
    return tangents == d and all(isinstance(m.mlp, (layers.DenseMLP, layers.MoE)) for m in maps)


def _fp8_rmax(w: torch.Tensor) -> torch.Tensor:
    """Cached per-neuron row maxima ``[F]`` fp32 on frozen MLP weights (tight FP8 scale, zero repeat HBM reads)."""
    r = getattr(w, "_fp8_rmax", None)
    if r is None or r.device != w.device:
        r = w.abs().amax(1).float()
        w._fp8_rmax = r
    return r


def _mlp_chunk(d: int, F: int, fp8: bool, dev: torch.device) -> int:
    """Rows per dense MLP contraction chunk: larger chunks on 40–80 GB CUDA cut ``wg``/``wu`` HBM reads 2–4×."""
    from neuron_lens.estimator import layers
    base = 2 * layers.MLP_CHUNK if fp8 else layers.MLP_CHUNK
    if dev.type != "cuda":
        return base
    mem = dev_util.total_memory(dev) or 0
    if d <= 2048 and mem >= (40 << 30):
        return 128 if fp8 else 64
    if d <= 4096 and mem >= (70 << 30):
        return 64 if fp8 else 32
    return base


def _can_cache_m(dev: torch.device, need_bytes: int) -> bool:
    if dev.type != "cuda":
        return False
    free_b, total_b = torch.cuda.mem_get_info(dev)
    avail_b = free_b + (torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))
    return avail_b - need_bytes > max(8 << 30, int(total_b * 0.25))


def _dequant_fp8(m8: torch.Tensor, s: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return (m8.float() * s).to(dt)


def _seed(b: int, N: int, d: int, start: int, device, dtype=torch.float32) -> torch.Tensor:
    """``[b, N, d]``: basis direction ``start + i`` at every valid position, in copy ``i``."""
    x = torch.zeros(b, N, d, device=device, dtype=dtype)
    i = torch.arange(b, device=device)
    x[i, :, start + i] = 1
    return x


def _tangent_dtype(maps: list) -> torch.dtype:
    """Store inter-layer tangents/cotangents in bf16 when the model runs in bf16 (halves tangent VRAM and
    bandwidth while keeping residual updates and accumulator sums in fp32)."""
    from neuron_lens.estimator import layers
    return torch.bfloat16 if layers._dtype(maps[0]) == torch.bfloat16 else torch.float32


def _s_full_step(m, X, w):
    from neuron_lens.estimator.layers import jvp
    X, mid = jvp(m, X)
    return X, *((t.sum(1) if w is None else (t * w).sum(1)) for t in (mid, X))


def _s_mix_step(m, X, rw, fp8_w=None, seed=None):
    from neuron_lens.estimator.layers import mix_jvp
    dt = X.dtype
    xf = X.float()
    mid = xf + mix_jvp(m, xf, fp8_w, seed)
    return mid.to(dt), (mid * rw[None, :, None]).sum(1)


def _s_mix_par_step(m, X, fp8_w=None, seed=None):
    from neuron_lens.estimator.layers import mix_jvp
    return mix_jvp(m, X.float(), fp8_w, seed).to(X.dtype)


def _s_mlp_step(c, Xc, rw):
    from neuron_lens.estimator.layers import mlp_chunk_jvp
    dt = Xc.dtype
    out = Xc.float() + mlp_chunk_jvp(c, Xc)
    if c.s is not None:
        out = out * c.s
    return out.to(dt), (out * rw[None, :, None]).sum(1)


def _s_mlp_par_step(c, Xc, Ac, rw):
    from neuron_lens.estimator.layers import mlp_chunk_jvp
    dt = Xc.dtype
    out = Xc.float() + Ac.float() + mlp_chunk_jvp(c, Xc)
    if c.s is not None:
        out = out * c.s
    return out.to(dt), (out * rw[None, :, None]).sum(1)


def _r_mlp_step(c, Gc, rw):
    from neuron_lens.estimator.layers import mlp_chunk_vjp
    dt = Gc.dtype
    gf = Gc.float() * c.s if c.s is not None else Gc
    G = gf.float() + mlp_chunk_vjp(c, gf)
    return G.to(dt), (G * rw[None, :, None]).sum(1)


def _r_mlp_par_step(c, Gc):
    from neuron_lens.estimator.layers import mlp_chunk_vjp
    return mlp_chunk_vjp(c, Gc).to(Gc.dtype)


def _s_mlp_bmm_step(c, M, Xc, rw):
    from neuron_lens.estimator.layers import mlp_bmm_jvp
    dt = Xc.dtype
    out = Xc.float() + mlp_bmm_jvp(c, M, Xc)
    if c.s is not None:
        out = out * c.s
    return out.to(dt), (out * rw[None, :, None]).sum(1)


def _s_mlp_bmm_par_step(c, M, Xc, Ac, rw):
    from neuron_lens.estimator.layers import mlp_bmm_jvp
    dt = Xc.dtype
    out = Xc.float() + Ac.float() + mlp_bmm_jvp(c, M, Xc)
    if c.s is not None:
        out = out * c.s
    return out.to(dt), (out * rw[None, :, None]).sum(1)


def _r_mlp_bmm_step(c, M, Gc, rw):
    from neuron_lens.estimator.layers import mlp_bmm_vjp
    dt = Gc.dtype
    gf = Gc.float() * c.s if c.s is not None else Gc
    G = gf.float() + mlp_bmm_vjp(c, M, gf)
    return G.to(dt), (G * rw[None, :, None]).sum(1)


def _r_mlp_bmm_par_step(c, M, Gc):
    from neuron_lens.estimator.layers import mlp_bmm_vjp
    return mlp_bmm_vjp(c, M, Gc).to(Gc.dtype)


def _r_mix_step(m, G, rw, fp8_w=None, seed=None):
    from neuron_lens.estimator.layers import mix_vjp
    dt = G.dtype
    gf = G.float()
    G2 = gf + mix_vjp(m, gf, fp8_w, seed)
    return G2.to(dt), (G2 * rw[None, :, None]).sum(1)


def _r_mix_par_step(m, G, Gm, rw, fp8_w=None, seed=None):
    from neuron_lens.estimator.layers import mix_vjp
    dt = G.dtype
    gf = G.float()
    G2 = gf + Gm.float() + mix_vjp(m, gf, fp8_w, seed)
    return G2.to(dt), (G2 * rw[None, :, None]).sum(1)


def _s_dn_step(m, X, rw, fp8_w=None, seed=None):
    return _s_mix_step(m, X, rw, fp8_w, seed)


def _s_dn_par_step(m, X, fp8_w=None, seed=None):
    return _s_mix_par_step(m, X, fp8_w, seed)


def _r_dn_step(m, G, rw, fp8_w=None, seed=None):
    return _r_mix_step(m, G, rw, fp8_w, seed)


def _r_dn_par_step(m, G, Gm, rw, fp8_w=None, seed=None):
    return _r_mix_par_step(m, G, Gm, rw, fp8_w, seed)


def _r_mix_branch(m, G, fp8_w=None, seed=None):
    from neuron_lens.estimator.layers import mix_vjp
    return mix_vjp(m, G.float(), fp8_w, seed).to(G.dtype)


def _r_dn_branch(m, G, fp8_w=None, seed=None):
    return _r_mix_branch(m, G, fp8_w, seed)


def _s_mlp_branch(c, Xc):
    from neuron_lens.estimator.layers import mlp_chunk_jvp
    return mlp_chunk_jvp(c, Xc).to(Xc.dtype)


def _s_mlp_bmm_branch(c, M, Xc):
    from neuron_lens.estimator.layers import mlp_bmm_jvp
    return mlp_bmm_jvp(c, M, Xc).to(Xc.dtype)


def _r_mlp_branch(c, Gc):
    from neuron_lens.estimator.layers import mlp_chunk_vjp
    return mlp_chunk_vjp(c, Gc).to(Gc.dtype)


def _r_mlp_bmm_branch(c, M, Gc):
    from neuron_lens.estimator.layers import mlp_bmm_vjp
    return mlp_bmm_vjp(c, M, Gc).to(Gc.dtype)


def _bar_router_jvp_step(rmap, *srcs):
    from neuron_lens.estimator.layers import _router_jvp
    return _router_jvp(rmap, list(srcs)).to(srcs[0].dtype)


def _bar_router_jvp_sum_step(rmap, rw, *srcs):
    from neuron_lens.estimator.layers import _router_jvp
    out = _router_jvp(rmap, list(srcs))
    return out.to(srcs[0].dtype), (out * rw[None, :, None]).sum(1)


def _bar_reduce_rows(x, rw):
    return (x.float() * rw[None, :, None]).sum(1)


def _bar_router_vjp_step(rmap, g, *dsts):
    """In-place reverse derivative through a BAR router into ``dsts`` = slots ``1..n_total-1`` (slot 0, ``e_tok``,
    is never read after ``_r_lens_bar`` returns, while still participating in ``wgw``)."""
    gf = g.float()
    w, vals, u = rmap.w, rmap.vals, rmap.u
    n_total = len(dsts) + 1
    gws = [(gf * vals[:, s][None]).sum(dim=-1) for s in range(n_total)]
    wgw = w[:, 0][None] * gws[0]
    for s in range(1, n_total):
        wgw = wgw + w[:, s][None] * gws[s]
    for s in range(1, n_total):
        coeff = w[:, s][None] * (gws[s] - wgw)
        delta = w[:, s][None, :, None] * gf + coeff.unsqueeze(-1) * u[:, s][None]
        d_s = dsts[s - 1]
        d_s.copy_((d_s.float() + delta).to(d_s.dtype))
    return None


def _s_bar_mix_open(m, x, gain, fp8_w=None, seed=None):
    from neuron_lens.estimator.layers import mix_jvp
    return (mix_jvp(m, x.float(), fp8_w, seed) * gain).to(x.dtype)


def _s_bar_mix_add(m, x, partial, gain, fp8_w=None, seed=None):
    from neuron_lens.estimator.layers import mix_jvp
    return (partial.float() + mix_jvp(m, x.float(), fp8_w, seed) * gain).to(x.dtype)


def _s_bar_dn_open(m, x, gain, fp8_w=None, seed=None):
    return _s_bar_mix_open(m, x, gain, fp8_w, seed)


def _s_bar_dn_add(m, x, partial, gain, fp8_w=None, seed=None):
    return _s_bar_mix_add(m, x, partial, gain, fp8_w, seed)


def _s_bar_mlp_add(c, Xc, partial_c, gain):
    from neuron_lens.estimator.layers import mlp_chunk_jvp
    return (partial_c.float() + mlp_chunk_jvp(c, Xc) * gain).to(Xc.dtype)


def _s_bar_mlp_bmm_add(c, M, Xc, partial_c, gain):
    from neuron_lens.estimator.layers import mlp_bmm_jvp
    return (partial_c.float() + mlp_bmm_jvp(c, M, Xc) * gain).to(Xc.dtype)


def _r_bar_mlp_step(c, Gc, gain, rw):
    from neuron_lens.estimator.layers import mlp_chunk_vjp
    gm = mlp_chunk_vjp(c, Gc.float() * gain)
    return gm.to(Gc.dtype), (gm * rw[None, :, None]).sum(1)


def _r_bar_mlp_bmm_step(c, M, Gc, gain, rw):
    from neuron_lens.estimator.layers import mlp_bmm_vjp
    gm = mlp_bmm_vjp(c, M, Gc.float() * gain)
    return gm.to(Gc.dtype), (gm * rw[None, :, None]).sum(1)


def _r_bar_mix_step(m, G, gain, rw, fp8_w=None, seed=None):
    from neuron_lens.estimator.layers import mix_vjp
    ga = mix_vjp(m, G.float() * gain, fp8_w, seed)
    return ga.to(G.dtype), (ga * rw[None, :, None]).sum(1)


def _r_bar_dn_step(m, G, gain, rw, fp8_w=None, seed=None):
    return _r_bar_mix_step(m, G, gain, rw, fp8_w, seed)


def _s_lens_bar(model, maps: list, acc: Accumulator, half: int, *, dim_batch: int,
                basis: torch.Tensor | None, source_rows: torch.Tensor | None,
                target_rows: torch.Tensor | None, source: int, consume: bool,
                m_cache: dict | None) -> None:
    """Block Attention Residual (BAR) S-lens sweep: carries the cell bank of tangents through
    ``attn_router``, mixer, ``mlp_router``, MLP, and ``readout_router``. Records ``S_mid[l]`` at
    ``x_m[l]`` and ``S_out[l]`` at ``x_a[l+1]`` (``top`` at ``l = L - 1``)."""
    from neuron_lens.estimator import layers
    if source != 0:
        raise ValueError("BAR S-lens requires source=0")
    N, d, dev = _rows(maps)
    kinds = {t for t, _ in acc.sums}
    k = d if basis is None else basis.shape[0]
    src = None if source_rows is None else source_rows.to(dev).float()[None, :, None]
    w_doc = float(N) if target_rows is None else float(target_rows.sum().item())
    rw = torch.ones(N, device=dev) if target_rows is None else target_rows.to(dev).float()
    tdt = _tangent_dtype(maps)
    blocks = _blocks(k, dim_batch, N)
    X0 = _seed(k, N, d, 0, dev, tdt) if basis is None else basis.to(dev, tdt)[:, None].expand(k, N, d).contiguous()
    if src is not None:
        X0.mul_(src.to(tdt))
    bank: list[torch.Tensor] = [X0]
    partial: torch.Tensor | None = None
    fp8 = bool(getattr(model, "_fp8", False))
    r_jvp = _step(_bar_router_jvp_step, dev)
    r_jvp_sum = _step(_bar_router_jvp_sum_step, dev)
    mix_at_open = _step(_s_bar_mix_open, dev)
    mix_at_add = _step(_s_bar_mix_add, dev)
    mix_dn_open = _step(_s_bar_dn_open, dev)
    mix_dn_add = _step(_s_bar_dn_add, dev)
    mlp_add = _step(_s_bar_mlp_bmm_add if fp8 else _s_bar_mlp_add, dev)
    dequant = _step(_dequant_fp8, dev) if fp8 else None
    seed = _fp8_seed(model, dev) if fp8 else None
    buf = torch.empty(k, N, d, device=dev, dtype=tdt)
    L = len(maps)
    for layer, m in enumerate(maps):
        layers.resident(model, layer)
        if layer + 1 < L:
            layers.prefetch(model, layer + 1)
        if layer == 0:
            x_attn = bank[0]
        else:
            attn_srcs = bank if m.opens else [*bank, partial]
            want_out = "out" in kinds
            est = torch.empty(k, d, device=dev) if want_out else None
            for start, b in blocks:
                sl = slice(start, start + b)
                if want_out:
                    buf[sl], est[start:start + b] = r_jvp_sum(m.r_attn, rw, *(t[sl] for t in attn_srcs))
                else:
                    buf[sl] = r_jvp(m.r_attn, *(t[sl] for t in attn_srcs))
            if want_out:
                s = acc.sums[("out", half)]
                s[layer - 1] += est.mT.to(s.device)
            x_attn = buf
        mix8 = layers.quantize_mix_fp8(m, seed, vjp=False) if fp8 else None
        is_dn = isinstance(m.mix, layers.DeltaNet)
        if m.opens:
            partial = torch.empty(k, N, d, device=dev, dtype=tdt)
            mix_fn = mix_dn_open if is_dn else mix_at_open
            for start, b in blocks:
                sl = slice(start, start + b)
                partial[sl] = mix_fn(m, x_attn[sl], m.attn_gain, mix8, seed) if fp8 else mix_fn(m, x_attn[sl], m.attn_gain)
        else:
            mix_fn = mix_dn_add if is_dn else mix_at_add
            for start, b in blocks:
                sl = slice(start, start + b)
                partial[sl] = (mix_fn(m, x_attn[sl], partial[sl], m.attn_gain, mix8, seed)
                               if fp8 else mix_fn(m, x_attn[sl], partial[sl], m.attn_gain))
        mlp_srcs = [*bank, partial]
        want_mid = "mid" in kinds
        est_mid = torch.empty(k, d, device=dev) if want_mid else None
        for start, b in blocks:
            sl = slice(start, start + b)
            if want_mid:
                buf[sl], est_mid[start:start + b] = r_jvp_sum(m.r_mlp, rw, *(t[sl] for t in mlp_srcs))
            else:
                buf[sl] = r_jvp(m.r_mlp, *(t[sl] for t in mlp_srcs))
        if want_mid:
            s = acc.sums[("mid", half)]
            s[layer] += est_mid.mT.to(s.device)
        cached_m = None if m_cache is None else m_cache.pop(layer, None)
        chunk = _mlp_chunk(d, m.mlp.wg.shape[0], fp8, dev)
        if fp8 and cached_m is None:
            wd8 = layers.kernels.sr_fp8(m.mlp.wd, seed, scale=layers._fp8_scale(m.mlp.wd))
            w_max = (_fp8_rmax(m.mlp.wg), None if m.mlp.wu is None else _fp8_rmax(m.mlp.wu))
        else:
            wd8 = w_max = None
        for ci, r0 in enumerate(range(0, N, chunk)):
            r1 = min(r0 + chunk, N)
            sub = layers.slice_mlp(m, r0, r1)
            if fp8:
                if cached_m is not None:
                    M8, sM = cached_m[ci]
                    M = dequant(M8, sM, m.mlp.wd.dtype)
                else:
                    M = layers.contract_chunk_fp8(sub, seed, wd8, w_max)
                partial[:, r0:r1, :] = mlp_add(sub, M, buf[:, r0:r1, :], partial[:, r0:r1, :], m.mlp_gain)
            else:
                partial[:, r0:r1, :] = mlp_add(sub, buf[:, r0:r1, :], partial[:, r0:r1, :], m.mlp_gain)
        if m.closes:
            bank.append(partial)
            partial = None
        if consume and layer < L - 1:
            maps[layer] = None
    if "out" in kinds:
        final_srcs = bank if partial is None else [*bank, partial]
        r_ro = maps[-1].r_readout
        est = torch.empty(k, d, device=dev)
        for start, b in blocks:
            sl = slice(start, start + b)
            _, est[start:start + b] = r_jvp_sum(r_ro, rw, *(t[sl] for t in final_srcs))
        s = acc.sums[("out", half)]
        s[L - 1] += est.mT.to(s.device)
    if consume:
        maps[-1] = None
    acc.n_docs[half] += 1
    acc.weights[half] += w_doc


def _r_lens_bar(model, maps: list, acc: Accumulator, half: int, *, dim_batch: int,
                seed_rows: torch.Tensor | None, read_rows: torch.Tensor | None,
                consume: bool, m_cache: dict | None) -> None:
    """Block Attention Residual (BAR) R-lens sweep: pulls cotangents from ``readout_router`` output
    ``top`` down through all ``L`` layers, recording ``out`` (cell accumulator after MLP), ``mid`` (MLP input),
    ``attn`` (cell accumulator after mixer), and ``in`` (mixer input)."""
    from neuron_lens.estimator import layers
    N, d, dev = _rows(maps)
    L = len(maps)
    kinds = {t for t, _ in acc.sums}
    seeds = None if seed_rows is None else seed_rows.to(dev).float()[None, :, None]
    w_doc = float(N) if read_rows is None else float(read_rows.sum().item())
    rw = torch.ones(N, device=dev) if read_rows is None else read_rows.to(dev).float()
    tdt = _tangent_dtype(maps)
    blocks = _blocks(d, dim_batch, N)
    G_top = _seed(d, N, d, 0, dev, tdt)
    if seeds is not None:
        G_top.mul_(seeds.to(tdt))
    r_ro = maps[-1].r_readout
    n_final = r_ro.w.shape[1]
    # Slot 0 (e_tok) is never read after _r_lens_bar returns, so allocate only slots 1..n_final-1.
    d_final = [torch.zeros(d, N, d, device=dev, dtype=tdt) for _ in range(n_final - 1)]
    r_vjp = _step(_bar_router_vjp_step, dev)
    r_red = _step(_bar_reduce_rows, dev)
    for start, b in blocks:
        sl = slice(start, start + b)
        r_vjp(r_ro, G_top[sl], *(t[sl] for t in d_final))
    del G_top
    if maps[-1].closes:
        d_bank, d_partial = d_final, None
    else:
        d_bank, d_partial = d_final[:-1], d_final[-1]
    fp8 = bool(getattr(model, "_fp8", False))
    mlp_step = _step(_r_bar_mlp_bmm_step if fp8 else _r_bar_mlp_step, dev)
    mix_at = _step(_r_bar_mix_step, dev)
    mix_dn = _step(_r_bar_dn_step, dev)
    seed = _fp8_seed(model, dev) if fp8 else None
    buf = torch.empty(d, N, d, device=dev, dtype=tdt)
    for layer in range(L - 1, -1, -1):
        layers.resident(model, layer)
        if layer > 0:
            layers.prefetch(model, layer - 1)
        m = maps[layer]
        if m.closes:
            d_partial = d_bank.pop()
        if "out" in kinds:
            s = acc.sums[("out", half)]
            if layer < s.shape[0]:
                est = torch.empty(d, d, device=dev)
                for start, b in blocks:
                    est[start:start + b] = r_red(d_partial[start:start + b], rw)
                s[layer] += est.to(s.device)
        cache_this = (m_cache is not None) and fp8 and _can_cache_m(dev, N * d * d)
        m_chunks = [] if cache_this else None
        chunk = _mlp_chunk(d, m.mlp.wg.shape[0], fp8, dev)
        wd8 = layers.kernels.sr_fp8(m.mlp.wd, seed, scale=layers._fp8_scale(m.mlp.wd)) if fp8 else None
        w_max = ((_fp8_rmax(m.mlp.wg), None if m.mlp.wu is None else _fp8_rmax(m.mlp.wu)) if fp8 else None)
        mid_acc = torch.zeros(d, d, device=dev) if "mid" in kinds else None
        for r0 in range(0, N, chunk):
            r1 = min(r0 + chunk, N)
            sub = layers.slice_mlp(m, r0, r1)
            if fp8:
                M = layers.contract_chunk_fp8(sub, seed, wd8, w_max)
                if m_chunks is not None:
                    m_chunks.append(layers.kernels.sr_fp8(M, seed))
                gm, est = mlp_step(sub, M, d_partial[:, r0:r1, :], m.mlp_gain, rw[r0:r1])
            else:
                gm, est = mlp_step(sub, d_partial[:, r0:r1, :], m.mlp_gain, rw[r0:r1])
            buf[:, r0:r1, :] = gm
            if mid_acc is not None:
                mid_acc += est
        if mid_acc is not None:
            s = acc.sums[("mid", half)]
            s[layer] += mid_acc.to(s.device)
        mlp_dst = [*d_bank, d_partial]
        for start, b in blocks:
            sl = slice(start, start + b)
            r_vjp(m.r_mlp, buf[sl], *(t[sl] for t in mlp_dst))
        if "attn" in kinds:
            s = acc.sums[("attn", half)]
            est = torch.empty(d, d, device=dev)
            for start, b in blocks:
                est[start:start + b] = r_red(d_partial[start:start + b], rw)
            s[layer] += est.to(s.device)
        need_mix = ("in" in kinds) or (layer > 0)
        if need_mix:
            mix8 = layers.quantize_mix_fp8(m, seed, vjp=True) if fp8 else None
            mix_fn = mix_dn if isinstance(m.mix, layers.DeltaNet) else mix_at
            in_acc = torch.empty(d, d, device=dev) if "in" in kinds else None
            attn_dst = d_bank if m.opens else [*d_bank, d_partial]
            for start, b in blocks:
                sl = slice(start, start + b)
                ga, est_in = (mix_fn(m, d_partial[sl], m.attn_gain, rw, mix8, seed)
                              if fp8 else mix_fn(m, d_partial[sl], m.attn_gain, rw))
                if in_acc is not None:
                    in_acc[start:start + b] = est_in
                if layer > 0 and attn_dst:
                    r_vjp(m.r_attn, ga, *(t[sl] for t in attn_dst))
            if in_acc is not None:
                s = acc.sums[("in", half)]
                s[layer] += in_acc.to(s.device)
        if m.opens:
            d_partial = None
        if m_chunks is not None:
            m_cache[layer] = m_chunks
        if consume:
            maps[layer] = None
    acc.n_docs[half] += 1
    acc.weights[half] += w_doc


def _s_moe_step(m, Xb, rw):
    from neuron_lens.estimator.layers import moe_jvp_layer
    dt = Xb.dtype
    xf = Xb.float()
    out = xf + moe_jvp_layer(m, xf)
    if m.s is not None:
        out = out * m.s
    return out.to(dt), (out * rw[None, :, None]).sum(1)


def _s_moe_par_step(m, Xb, Ab, rw):
    from neuron_lens.estimator.layers import moe_jvp_layer
    dt = Xb.dtype
    xf = Xb.float()
    out = xf + Ab.float() + moe_jvp_layer(m, xf)
    if m.s is not None:
        out = out * m.s
    return out.to(dt), (out * rw[None, :, None]).sum(1)


def _r_moe_step(m, Gb, rw):
    from neuron_lens.estimator.layers import moe_vjp_layer
    dt = Gb.dtype
    gf = Gb.float() * m.s if m.s is not None else Gb.float()
    G = gf + moe_vjp_layer(m, gf)
    return G.to(dt), (G * rw[None, :, None]).sum(1)


def _r_moe_par_step(m, Gb):
    from neuron_lens.estimator.layers import moe_vjp_layer
    return moe_vjp_layer(m, Gb.float()).to(Gb.dtype)


def _fp8_seed(model, device) -> torch.Tensor:
    s = getattr(model, "_fp8_seed", None)
    if s is None or s.device != device:
        s = torch.tensor(1, dtype=torch.int32, device=device)
        model._fp8_seed = s
    s.add_(1000003)  # distinct stream per document
    return s


@torch.no_grad()
def s_lens_doc(model, ids: torch.Tensor, acc: Accumulator, half: int, *,
               dim_batch: int = DIM_BATCH, basis: torch.Tensor | None = None,
               source_rows: torch.Tensor | None = None, target_rows: torch.Tensor | None = None,
               source: int = 0, maps: list | None = None, consume: bool = True,
               m_cache: dict | None = None, **linearize_kw) -> None:
    """Add one document's S-lens estimate to ``acc`` (targets ``mid`` and ``out``, as present):
    tangents seeded at the embeddings, pushed up through every layer. ``source`` > 0 seeds them
    at that layer's input instead (the output of layer ``source − 1``) and leaves the layers below
    it at zero: the S-lens without its first blocks, as the R-lens fitted to a lower target is
    without its last ones.

    For documents with image or audio tokens: ``source_rows`` and ``target_rows`` (``[N]`` bool
    over the valid positions) restrict the seeds and the mean over targets to those positions;
    ``basis`` (``[k, d]``, orthonormal rows) seeds only those embedding directions, so the sums
    hold ``K_L Bᵀ`` (``acc`` made with ``d_in=k``): exact for inputs in the span of ``B`` (audio
    frames reach a 640-dimensional subspace); ``linearize_kw`` goes to the model's ``linearize``."""
    from neuron_lens.estimator import layers
    if maps is None:
        maps = layers.linearize(model, ids, **linearize_kw)
    if maps[0].r_mlp is not None:
        if maps[-1].r_readout is None:
            raise ValueError("BAR S-lens requires the full stack (maps[-1].r_readout is missing)")
        _s_lens_bar(model, maps, acc, half, dim_batch=dim_batch, basis=basis, source_rows=source_rows,
                    target_rows=target_rows, source=source, consume=consume, m_cache=m_cache)
        return
    N, d, dev = _rows(maps)
    kinds = {t for t, _ in acc.sums}
    k = d if basis is None else basis.shape[0]
    src = None if source_rows is None else source_rows.to(dev).float()[None, :, None]
    w_doc = float(N) if target_rows is None else float(target_rows.sum().item())
    w = None if target_rows is None else target_rows.to(dev).float()[None, :, None]
    blocks = _blocks(k, dim_batch, N)
    if not _contracts(maps, k, d):
        if getattr(model, "_offload", None) is not None:
            raise ValueError("an offloaded stack needs the layer-major sweep (all d directions)")
        step = _step(_s_full_step, dev)
        for start, b in blocks:
            x = (_seed(b, N, d, start, dev) if basis is None else
                 basis[start:start + b].to(dev, torch.float32)[:, None].expand(b, N, d).contiguous())
            if src is not None:
                x = x * src
            for layer, m in enumerate(maps):
                if layer < source:
                    continue
                x, *ests = step(m, x, w)
                for kind, e in zip(("mid", "out"), ests):
                    if kind in kinds:
                        s = acc.sums[(kind, half)]
                        s[layer, :, start:start + b] += e.mT.to(s.device)
        acc.n_docs[half] += 1
        acc.weights[half] += w_doc
        return

    rw = torch.ones(N, device=dev) if target_rows is None else target_rows.to(dev).float()
    tdt = _tangent_dtype(maps)
    X = _seed(d, N, d, 0, dev, tdt) if basis is None else basis.to(dev, tdt)[:, None].expand(d, N, d).contiguous()
    if src is not None:
        X.mul_(src.to(tdt))
    par = torch.empty_like(X) if any(m.parallel for m in maps) else None
    fp8 = bool(getattr(model, "_fp8", False))
    mix_at = _step(_s_mix_step, dev)
    mix_dn = _step(_s_dn_step, dev)
    mix_at_par = _step(_s_mix_par_step, dev)
    mix_dn_par = _step(_s_dn_par_step, dev)
    mlp_step = _step(_s_mlp_bmm_step if fp8 else _s_mlp_step, dev)
    mlp_par = _step(_s_mlp_bmm_par_step if fp8 else _s_mlp_par_step, dev)
    dequant = _step(_dequant_fp8, dev) if fp8 else None
    moe_step = _step(_s_moe_step, dev)
    moe_par = _step(_s_moe_par_step, dev)
    moe_blocks = blocks
    seed = _fp8_seed(model, dev) if fp8 else None
    for layer, m in enumerate(maps):
        if layer < source:
            continue
        layers.resident(model, layer)
        if layer + 1 < len(maps):
            layers.prefetch(model, layer + 1)
        is_moe = isinstance(m.mlp, layers.MoE)
        cached_m = None if m_cache is None else m_cache.pop(layer, None)
        if not is_moe:
            chunk = _mlp_chunk(d, m.mlp.wg.shape[0], fp8, dev)
            if fp8 and cached_m is None:
                wd8 = layers.kernels.sr_fp8(m.mlp.wd, seed, scale=layers._fp8_scale(m.mlp.wd))
                w_max = (_fp8_rmax(m.mlp.wg), None if m.mlp.wu is None else _fp8_rmax(m.mlp.wu))
            else:
                wd8 = w_max = None
        else:
            chunk = wd8 = w_max = None
        mix8 = layers.quantize_mix_fp8(m, seed, vjp=False) if fp8 else None
        is_dn = isinstance(m.mix, layers.DeltaNet)
        mix_step = mix_dn if is_dn else mix_at
        mix_par = mix_dn_par if is_dn else mix_at_par
        if m.parallel:
            if "mid" in kinds:
                mid_acc = torch.empty(d, d, device=dev)
                for start, b in blocks:
                    mid_acc[start:start + b] = (X[start:start + b].float() * rw[None, :, None]).sum(1)
                s = acc.sums[("mid", half)]
                s[layer] += mid_acc.mT.to(s.device)
            for start, b in blocks:
                par[start:start + b] = mix_par(m, X[start:start + b], mix8, seed) if fp8 else mix_par(m, X[start:start + b])
            out_acc = torch.zeros(d, d, device=dev) if "out" in kinds else None
            if is_moe:
                for start, b in moe_blocks:
                    X[start:start + b], est = moe_par(m, X[start:start + b], par[start:start + b], rw)
                    if out_acc is not None:
                        out_acc[start:start + b] = est
            else:
                for ci, r0 in enumerate(range(0, N, chunk)):
                    r1 = min(r0 + chunk, N)
                    sub = layers.slice_mlp(m, r0, r1)
                    if fp8:
                        if cached_m is not None:
                            M8, sM = cached_m[ci]
                            M = dequant(M8, sM, m.mlp.wd.dtype)
                        else:
                            M = layers.contract_chunk_fp8(sub, seed, wd8, w_max)
                        out_c, est = mlp_par(sub, M, X[:, r0:r1, :], par[:, r0:r1, :], rw[r0:r1])
                    else:
                        out_c, est = mlp_par(sub, X[:, r0:r1, :], par[:, r0:r1, :], rw[r0:r1])
                    X[:, r0:r1, :] = out_c
                    if out_acc is not None:
                        out_acc += est
            if out_acc is not None:
                s = acc.sums[("out", half)]
                s[layer] += out_acc.mT.to(s.device)
        else:
            mid_acc = torch.empty(d, d, device=dev) if "mid" in kinds else None
            for start, b in blocks:
                X[start:start + b], est_mid = (mix_step(m, X[start:start + b], rw, mix8, seed)
                                               if fp8 else mix_step(m, X[start:start + b], rw))
                if mid_acc is not None:
                    mid_acc[start:start + b] = est_mid
            if mid_acc is not None:
                s = acc.sums[("mid", half)]
                s[layer] += mid_acc.mT.to(s.device)
            out_acc = torch.zeros(d, d, device=dev) if "out" in kinds else None
            if is_moe:
                for start, b in moe_blocks:
                    X[start:start + b], est = moe_step(m, X[start:start + b], rw)
                    if out_acc is not None:
                        out_acc[start:start + b] = est
            else:
                for ci, r0 in enumerate(range(0, N, chunk)):
                    r1 = min(r0 + chunk, N)
                    sub = layers.slice_mlp(m, r0, r1)
                    if fp8:
                        if cached_m is not None:
                            M8, sM = cached_m[ci]
                            M = dequant(M8, sM, m.mlp.wd.dtype)
                        else:
                            M = layers.contract_chunk_fp8(sub, seed, wd8, w_max)
                        out_c, est = mlp_step(sub, M, X[:, r0:r1, :], rw[r0:r1])
                    else:
                        out_c, est = mlp_step(sub, X[:, r0:r1, :], rw[r0:r1])
                    X[:, r0:r1, :] = out_c
                    if out_acc is not None:
                        out_acc += est
            if out_acc is not None:
                s = acc.sums[("out", half)]
                s[layer] += out_acc.mT.to(s.device)
        if consume:
            maps[layer] = None
    acc.n_docs[half] += 1
    acc.weights[half] += w_doc


@torch.no_grad()
def r_lens_doc(model, ids: torch.Tensor, acc: Accumulator, half: int, *,
               dim_batch: int = DIM_BATCH, seed_rows: torch.Tensor | None = None,
               read_rows: torch.Tensor | None = None, maps: list | None = None,
               consume: bool = True, m_cache: dict | None = None, **linearize_kw) -> None:
    """Add one document's R-lens estimate to ``acc`` (sources ``out``, the outputs of layers
    ``0 .. n−2``, and ``mid``, the MLP inputs of layers ``0 .. n−1``, as present; the target is
    the output of layer ``n−1``): cotangents seeded at the target, pulled down through the
    layers.

    For documents with image or audio tokens: ``seed_rows`` (``[N]`` bool over the valid
    positions) restricts the target positions ``t'`` seeded, and ``read_rows`` the source
    positions ``t`` averaged; ``linearize_kw`` goes to the model's ``linearize``."""
    from neuron_lens.estimator import layers
    if maps is None:
        maps = layers.linearize(model, ids, **linearize_kw)
    if maps[0].r_mlp is not None:
        if maps[-1].r_readout is None:
            raise ValueError("BAR R-lens requires the full stack (maps[-1].r_readout is missing)")
        _r_lens_bar(model, maps, acc, half, dim_batch=dim_batch, seed_rows=seed_rows,
                    read_rows=read_rows, consume=consume, m_cache=m_cache)
        return
    N, d, dev = _rows(maps)
    kinds = {t for t, _ in acc.sums}
    last = 0 if "mid" in kinds else 1  # layer 0's map matters only for its mid
    seeds = None if seed_rows is None else seed_rows.to(dev).float()[None, :, None]
    w_doc = float(N) if read_rows is None else float(read_rows.sum().item())
    row_w = torch.ones(N, device=dev) if read_rows is None else read_rows.to(dev).float()
    blocks = _blocks(d, dim_batch, N)
    order = list(range(len(maps) - 1, last - 1, -1))
    if not _contracts(maps, d, d):
        if getattr(model, "_offload", None) is not None:
            raise ValueError("an offloaded stack needs the layer-major sweep (all d directions)")
        vjp = _step(layers.vjp, dev)
        for start, b in blocks:
            g = _seed(b, N, d, start, dev)
            if seeds is not None:
                g = g * seeds
            for layer in order:
                g, mid, est = vjp(maps[layer], g, None, row_w)
                if "mid" in kinds:
                    s = acc.sums[("mid", half)]
                    s[layer, start:start + b] += mid.to(s.device)
                if layer > 0 and "out" in kinds:
                    s = acc.sums[("out", half)]
                    s[layer - 1, start:start + b] += est.to(s.device)
        acc.n_docs[half] += 1
        acc.weights[half] += w_doc
        return

    rw = row_w
    tdt = _tangent_dtype(maps)
    G = _seed(d, N, d, 0, dev, tdt)
    if seeds is not None:
        G.mul_(seeds.to(tdt))
    par = torch.empty_like(G) if any(m.parallel for m in maps) else None
    fp8 = bool(getattr(model, "_fp8", False))
    mlp_step = _step(_r_mlp_bmm_step if fp8 else _r_mlp_step, dev)
    mlp_par = _step(_r_mlp_bmm_par_step if fp8 else _r_mlp_par_step, dev)
    moe_step = _step(_r_moe_step, dev)
    moe_par = _step(_r_moe_par_step, dev)
    moe_blocks = blocks
    mix_at = _step(_r_mix_step, dev)
    mix_dn = _step(_r_dn_step, dev)
    mix_at_par = _step(_r_mix_par_step, dev)
    mix_dn_par = _step(_r_dn_par_step, dev)
    seed = _fp8_seed(model, dev) if fp8 else None
    for idx, layer in enumerate(order):
        layers.resident(model, layer)
        if idx + 1 < len(order):
            layers.prefetch(model, order[idx + 1])
        m = maps[layer]
        is_moe = isinstance(m.mlp, layers.MoE)
        cache_this = (m_cache is not None) and fp8 and (not is_moe) and _can_cache_m(dev, N * d * d)
        m_chunks = [] if cache_this else None
        if not is_moe:
            chunk = _mlp_chunk(d, m.mlp.wg.shape[0], fp8, dev)
            wd8 = layers.kernels.sr_fp8(m.mlp.wd, seed, scale=layers._fp8_scale(m.mlp.wd)) if fp8 else None
            w_max = ((_fp8_rmax(m.mlp.wg), None if m.mlp.wu is None else _fp8_rmax(m.mlp.wu)) if fp8 else None)
        else:
            chunk = wd8 = w_max = None
        mix8 = layers.quantize_mix_fp8(m, seed, vjp=True) if (fp8 and (m.parallel or layer > 0)) else None
        is_dn = isinstance(m.mix, layers.DeltaNet)
        mix_step = mix_dn if is_dn else mix_at
        mix_par = mix_dn_par if is_dn else mix_at_par
        if m.parallel:
            if m.s is not None:
                G = (G.float() * m.s).to(tdt)
            if is_moe:
                for start, b in moe_blocks:
                    par[start:start + b] = moe_par(m, G[start:start + b])
            else:
                for r0 in range(0, N, chunk):
                    r1 = min(r0 + chunk, N)
                    sub = layers.slice_mlp(m, r0, r1)
                    if fp8:
                        M = layers.contract_chunk_fp8(sub, seed, wd8, w_max)
                        if m_chunks is not None:
                            m_chunks.append(layers.kernels.sr_fp8(M, seed))
                        par[:, r0:r1, :] = mlp_par(sub, M, G[:, r0:r1, :])
                    else:
                        par[:, r0:r1, :] = mlp_par(sub, G[:, r0:r1, :])
            need_est = ("mid" in kinds) or (layer > 0 and "out" in kinds)
            est_acc = torch.empty(d, d, device=dev) if need_est else None
            for start, b in blocks:
                G[start:start + b], est = (mix_par(m, G[start:start + b], par[start:start + b], rw, mix8, seed)
                                           if fp8 else mix_par(m, G[start:start + b], par[start:start + b], rw))
                if est_acc is not None:
                    est_acc[start:start + b] = est
            if "mid" in kinds:
                s = acc.sums[("mid", half)]
                s[layer] += est_acc.to(s.device)
            if layer > 0 and "out" in kinds:
                s = acc.sums[("out", half)]
                s[layer - 1] += est_acc.to(s.device)
        else:
            mid_acc = torch.zeros(d, d, device=dev) if "mid" in kinds else None
            if is_moe:
                for start, b in moe_blocks:
                    G[start:start + b], est = moe_step(m, G[start:start + b], rw)
                    if mid_acc is not None:
                        mid_acc[start:start + b] = est
            else:
                for r0 in range(0, N, chunk):
                    r1 = min(r0 + chunk, N)
                    sub = layers.slice_mlp(m, r0, r1)
                    if fp8:
                        M = layers.contract_chunk_fp8(sub, seed, wd8, w_max)
                        if m_chunks is not None:
                            m_chunks.append(layers.kernels.sr_fp8(M, seed))
                        g_c, est = mlp_step(sub, M, G[:, r0:r1, :], rw[r0:r1])
                    else:
                        g_c, est = mlp_step(sub, G[:, r0:r1, :], rw[r0:r1])
                    G[:, r0:r1, :] = g_c
                    if mid_acc is not None:
                        mid_acc += est
            if mid_acc is not None:
                s = acc.sums[("mid", half)]
                s[layer] += mid_acc.to(s.device)
            if layer > 0:  # layer 0's output isn't a target and its mid doesn't pass through layer 0's mixer
                out_acc = torch.empty(d, d, device=dev) if "out" in kinds else None
                for start, b in blocks:
                    G[start:start + b], est = (mix_step(m, G[start:start + b], rw, mix8, seed)
                                               if fp8 else mix_step(m, G[start:start + b], rw))
                    if out_acc is not None:
                        out_acc[start:start + b] = est
                if out_acc is not None:
                    s = acc.sums[("out", half)]
                    s[layer - 1] += out_acc.to(s.device)
        if m_chunks is not None:
            m_cache[layer] = m_chunks
        if consume:
            maps[layer] = None
    acc.n_docs[half] += 1
    acc.weights[half] += w_doc


@torch.no_grad()
def rs_lens_doc(model, ids: torch.Tensor, half: int, *, acc_r: Accumulator | None = None,
                acc_s: Accumulator | None = None, acc_cov=None, r_layers: int | None = None,
                dim_batch: int = DIM_BATCH, source: int = 0, **linearize_kw) -> None:
    """One document into any combination of ``acc_cov``, ``acc_r``, and ``acc_s``, sharing a single
    ``layers.linearize`` primal pass (and accumulating full covariance directly inside it). ``acc_r``
    uses the first ``r_layers`` (default ``len(maps)``) of the shared maps, running top-down first so
    ``acc_s`` can consume and free ``maps`` on the way back up. When both ``acc_r`` and ``acc_s`` run
    with FP8 on CUDA, contracted dense MLP maps ``M`` are cached in SR-FP8 where VRAM headroom allows."""
    from neuron_lens.estimator import layers
    maps = layers.linearize(model, ids, cov_acc=acc_cov, half=half, **linearize_kw)
    m_cache = {} if (acc_r is not None and acc_s is not None and getattr(model, "_fp8", False)) else None
    if acc_r is not None:
        r_n = len(maps) if r_layers is None else r_layers
        if acc_s is None:
            del maps[r_n:]
            r_maps = maps
        else:
            r_maps = maps[:r_n]
        r_lens_doc(model, ids, acc_r, half, dim_batch=dim_batch, maps=r_maps,
                   consume=(acc_s is None), m_cache=m_cache)
    if acc_s is not None:
        if m_cache is not None and source > 0:
            for l in range(source):
                m_cache.pop(l, None)
        s_lens_doc(model, ids, acc_s, half, dim_batch=dim_batch, source=source, maps=maps,
                   consume=True, m_cache=m_cache)


@torch.no_grad()
def input_reads_doc(model, ids: torch.Tensor, covectors: torch.Tensor, layers: list[int], *,
                    seed_rows: torch.Tensor | None = None, source_rows: torch.Tensor | None = None,
                    **linearize_kw) -> torch.Tensor:
    """One document's S-lens reads of chosen covectors, without fitting the S-lens: row ``i``
    is ``c_i · K_{L_i}`` (``[b, d]``, as the S-lens's ``mid`` target reads it), for covector
    ``c_i`` (``covectors[i]``, ``[b, d]``) on the MLP input of layer ``L_i`` (``layers[i]``).
    Each covector is seeded at every valid position of its layer's ``mid``, over ``N`` (the
    mean over ``t``), pulled down to the embeddings with the R-lens's maps (the S-lens's
    transpose), and summed over the source positions. Costs one R-lens block per ``b``
    covectors, whatever their layers.

    ``seed_rows`` and ``source_rows`` (``[N]`` bool over the valid positions) restrict the
    positions read and summed (say, an image's tokens); ``linearize_kw`` goes to the model's
    ``linearize`` (Gemma 4: ``embeds``, ``block``)."""
    linearize, _, vjp = _maps(model)
    maps = linearize(model, ids, **linearize_kw)
    if maps[0].r_mlp is not None:
        raise NotImplementedError("input_reads_doc does not support BAR models")
    N, d, dev = _rows(maps)
    vjp = _step(vjp, dev)
    c = covectors.to(dev, torch.float32)
    at = torch.as_tensor(layers, device=dev)
    rows = torch.ones(N, device=dev) if seed_rows is None else seed_rows.to(dev).float()
    G = torch.zeros(len(c), N, d, device=dev)
    from neuron_lens.estimator.layers import resident
    for layer in range(int(at.max()), -1, -1):
        resident(model, layer)
        seed = (c * (at == layer)[:, None])[:, None] * (rows / rows.sum())[None, :, None]
        G, _, _ = vjp(maps[layer], G, seed)
    return G.sum(1) if source_rows is None else G[:, source_rows.to(dev)].sum(1)


def target_layers(lens: str, target: str, n: int, *, bar: bool = False) -> int:
    """Layers a target holds: the R-lens's ``out`` stops below the last layer, its target (except on BAR models,
    where ``readout_router`` reads every cell including the last layer's MLP output)."""
    return n - 1 if ((lens, target) == ("R", "out") and not bar) else n


def lens_doc(lens: str, *args, **kwargs) -> None:
    {"R": r_lens_doc, "S": s_lens_doc}[lens](*args, **kwargs)
