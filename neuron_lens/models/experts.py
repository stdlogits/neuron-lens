"""A sparse MLP's neurons and experts (Qwen3.5-35B-A3B, Qwen3-30B-A3B, OLMoE): their activations, as the catalog
stages (``06``, ``07``, ``17``) collect them, and their rows and writes, without the dense matrices a stage would build
for a dense MLP.

A sparse layer's neurons are its experts' side by side, then its shared expert's (``mlp_neurons.n_neurons``): neuron
``e · I + i`` is neuron ``i`` of expert ``e`` (``I`` an expert's width), ``E · I + j`` the shared expert's ``j``. A neuron's
activation is the coefficient of its write in the MLP's output, so that the output is ``Σ_n a_n w_n``, as for a dense
MLP's neurons:

- a routed neuron's is ``ρ · act(g) · u`` at a position its expert is chosen for, ``ρ`` the routing weight there (the
  top ``k``'s softmax renormalised over them, Qwen3-MoE and Qwen3.5; the softmax's own value, OLMoE's, whose router
  doesn't renormalise), and 0 at every other position;
- a shared neuron's is ``σ(s) · act(g) · u`` at every position, ``σ(s)`` the shared expert's sigmoid gate (1 without one).

A routed pole fires only where its expert is chosen, so its lists of firings (top documents, drivers in ``07`` aside)
hold routed positions alone: a document whose positions never route to the expert has no extreme for the pole, and a
list with fewer than ``TOP`` such documents is padded (``−1``, NaN), as every shorter list is. Its rates and quantiles
count every position, the unrouted ones at 0.

``Tap`` hooks a decoder layer's sparse MLP and hands each forward pass's activations over as a ``Routed`` (the routed
pairs, and the shared expert's dense block), recomputing the experts' gate and up projections at the pairs it is asked
for (the experts' forward keeps them to itself); the routing is the model's own, read from the experts' inputs.
``Rows`` gathers per-neuron rows of a layer's expert weights (gate, up, write) by neuron id, without building them.
"""
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F

from neuron_lens.models import anatomy
from relp.rules import act_factor, norm_weight


class Routed(NamedTuple):
    """One forward pass of a sparse MLP over ``n`` rows (its flattened input's positions): ``M`` routed (row, expert)
    pairs, sorted by expert, and the shared expert's activations at every row. fp32."""
    rows: torch.Tensor  # [M]: each pair's row
    expert: torch.Tensor  # [M]
    weight: torch.Tensor  # [M]: the routing weight ρ
    gate: torch.Tensor | None  # [M, I]: the gate's pre-activation g (None when compact=True)
    act: torch.Tensor  # [M, I]: ρ · act(g) · u
    shared: torch.Tensor | None  # [n, Is]: σ(s) · act(g) · u
    shared_gate: torch.Tensor | None  # [n, Is]: the shared expert's g
    shared_weight: torch.Tensor | None  # [n]: σ(s)
    n: int
    E: int
    I: int

    @property
    def width(self) -> int:
        return self.E * self.I + (0 if self.shared is None else self.shared.shape[1])

    def cols(self) -> torch.Tensor:
        """``[M, I]``: each pair's neuron ids, ``e · I + i``."""
        return self.expert[:, None] * self.I + torch.arange(self.I, device=self.act.device)

    def dense(self, keep: torch.Tensor | None = None, fill: float = 0.0) -> torch.Tensor:
        """``[rows, f]``: every neuron's activation at the rows ``keep`` (a mask over the ``n`` rows; all by default),
        ``fill`` where a routed neuron's expert isn't chosen (0, its activation; NaN to tell the unrouted apart)."""
        keep = torch.ones(self.n, dtype=torch.bool, device=self.act.device) if keep is None else keep
        at = torch.full((self.n,), -1, dtype=torch.long, device=self.act.device)
        at[keep] = torch.arange(int(keep.sum()), device=self.act.device)
        out = torch.full((int(keep.sum()), self.width), fill, device=self.act.device)
        sel = at[self.rows] >= 0
        out.view(-1).index_copy_(0, (at[self.rows[sel]][:, None] * self.width + self.cols()[sel]).flatten(),
                                 self.act[sel].flatten())
        if self.shared is not None:
            out[:, self.E * self.I:] = self.shared[keep]
        return out

    def at(self, rows: torch.Tensor) -> torch.Tensor:
        """``[len(rows), f]``: ``dense`` at the rows ``rows``, in their order (a row may come more than once)."""
        uniq, inv = rows.unique(return_inverse=True)
        keep = torch.zeros(self.n, dtype=torch.bool, device=self.act.device)
        keep[uniq] = True
        return self.dense(keep)[inv]


class _PickedMeta:
    """Lightweight metadata view exposed as ``Picked.r`` without retaining raw ``Routed`` buffers."""
    __slots__ = ("E", "I", "n", "width", "act", "shared", "gate", "shared_gate")

    def __init__(self, E: int, I: int, n: int, width: int, act: torch.Tensor, shared: torch.Tensor | None):
        self.E, self.I, self.n, self.width = E, I, n, width
        self.act, self.shared = act, shared
        self.gate = self.shared_gate = None


class Picked:
    """A sparse layer's activations at the positions a stage keeps (``sources.Stream``): ``picked[u]`` ``[len(u), f]``
    (or ``[f]`` for one index) at the kept positions ``u``, as a dense layer's ``[positions, f]`` tensor is indexed;
    ``rows`` the kept positions' rows of the pass.

    Pre-sorts into compact active-expert layout ``(exp [U, k], act [U, k, I], shared [U, Is] | None)`` on capture
    (dropping raw ``Routed`` buffers and unused ``gate``/``shared_gate``) and upcasts transiently in ``active()``
    without caching a permanent fp32 copy."""

    def __init__(self, r: Routed, rows: torch.Tensor, *, dtype: torch.dtype | None = None):
        self.rows = rows
        self.E, self.I, self.n = r.E, r.I, r.n
        U, dev = len(rows), r.act.device
        store_dt = r.act.dtype if dtype is None else dtype
        exp_dt = torch.int16 if r.E <= 32767 else torch.int32
        sh = None if r.shared is None else r.shared[rows].to(store_dt)
        if U == 0:
            exp_u = torch.empty(0, 0, dtype=exp_dt, device=dev)
            act_u = torch.empty(0, 0, r.I, dtype=store_dt, device=dev)
        else:
            pos = torch.full((r.n,), -1, dtype=torch.long, device=dev)
            pos[rows] = torch.arange(U, device=dev)
            p = pos[r.rows]
            sel = p >= 0
            p, exp_f, act_f = p[sel], r.expert[sel], r.act[sel]
            order = p.argsort(stable=True)
            k = len(order) // U
            exp_u = exp_f[order].view(U, k).to(exp_dt)
            act_u = act_f[order].view(U, k, r.I).to(store_dt)
        self._exp, self._act, self._shared = exp_u, act_u, sh
        self.exp, self.act, self.shared = exp_u, act_u, sh
        self.width = self.E * self.I + (0 if sh is None else sh.shape[1])
        self.device = act_u.device
        self.r = _PickedMeta(self.E, self.I, self.n, self.width, act_u, sh)

    def active(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compact active-expert view at the kept positions: ``(exp [U, k], act [U, k, I], shared [U, Is] | None)``."""
        exp = self._exp.long()
        act = self._act.float() if self._act.dtype != torch.float32 else self._act
        sh = None if self._shared is None else (self._shared.float() if self._shared.dtype != torch.float32 else self._shared)
        return exp, act, sh

    def __getitem__(self, u):
        single = isinstance(u, int)
        idx = torch.tensor([u], dtype=torch.long, device=self._act.device) if single else u
        exp = self._exp[idx].long()
        act = self._act[idx].float()
        N, k = exp.shape
        out = torch.zeros((N, self.width), dtype=torch.float32, device=act.device)
        if N and k:
            cols = (exp[:, :, None] * self.I + torch.arange(self.I, device=act.device)).reshape(N, k * self.I)
            out.scatter_(1, cols, act.reshape(N, k * self.I))
        if self._shared is not None:
            out[:, self.E * self.I:] = self._shared[idx].float()
        return out[0] if single else out


def routed(mlp, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, rows: torch.Tensor | None = None,
           shared: tuple | None = None, *, compact: bool = False) -> Routed:
    """The activations of a sparse MLP's neurons from its experts' inputs: ``x`` ``[n, d]``, the chosen experts ``idx``
    and their weights ``w`` ``[n, k]``, the gate and up projections recomputed expert by expert in ``x``'s dtype (as the
    model computes them); with ``rows`` (a mask over the ``n`` rows), the pairs at those rows alone. ``shared``: the
    shared expert's ``(g, act(g)·u, s)`` at every row (``s`` its gate's logit, ``None`` without one). With
    ``compact=True``, ``gate``, ``shared_gate``, and ``shared_weight`` are omitted (``None``) to save VRAM."""
    ex = mlp.experts
    E, I, n, k = ex.num_experts, ex.intermediate_dim, len(x), idx.shape[1]
    flat = idx.flatten()
    pair = torch.arange(n * k, device=x.device)
    if rows is not None:
        if rows.dtype == torch.bool:
            sel = rows.repeat_interleave(k)
            flat, pair = flat[sel], pair[sel]
        else:
            row_idx = rows.long()
            flat = idx.index_select(0, row_idx).flatten()
            pair = (row_idx[:, None] * k + torch.arange(k, device=x.device)).flatten()
    order = torch.argsort(flat, stable=True)
    flat, pair = flat[order], pair[order]
    r = pair // k
    if len(r) == 0:
        gate = None if compact else torch.zeros(0, I, device=x.device)
        act = torch.zeros(0, I, device=x.device)
    elif x.is_cuda:  # one grouped product, as the model's experts make it (in fp32 too, where Fp32Cast has upcast the
        # layer): a product per expert rounds differently (sources' shares move by under 1e-6) and costs a few thousand
        # small kernels a layer
        offs = torch.bincount(flat, minlength=E).cumsum(0).to(torch.int32)
        gu = F.grouped_mm(x[r].to(ex.gate_up_proj.dtype), ex.gate_up_proj.transpose(1, 2), offs=offs).float()
        act = ex.act_fn(gu[:, :I]) * gu[:, I:]
        gate = None if compact else gu[:, :I]
    else:
        counts = torch.bincount(flat, minlength=E).tolist()
        gate_l, act_l = ([] if not compact else None), []
        start = 0
        for e, c in enumerate(counts):
            if c:
                g, u = F.linear(x[r[start:start + c]], ex.gate_up_proj[e]).chunk(2, dim=-1)
                gf = g.float()
                if not compact:
                    gate_l.append(gf)
                act_l.append(ex.act_fn(gf) * u.float())
            start += c
        gate = None if compact else torch.cat(gate_l)
        act = torch.cat(act_l)
    rho = w.flatten()[pair].float()
    sh = sg = sw = None
    if shared is not None:
        g_s, a_s, s = shared
        if compact:
            sh = a_s.float() if s is None else a_s.float() * torch.sigmoid(s.float()).reshape(n, 1)
        else:
            sw = torch.ones(n, device=x.device) if s is None else torch.sigmoid(s.float()).reshape(n)
            sh, sg = a_s.float() * sw[:, None], g_s.float()
    return Routed(r, flat, rho, gate, act * rho[:, None], sh, sg, sw, n, E, I)


class Tap:
    """Hooks on a decoder layer's sparse MLP that call ``sink(Routed)`` after each of its forward passes. ``rows``
    (optional): a callable taking the MLP input's leading shape (``[B, T]``) and giving the mask of the rows whose pairs
    to compute (17 keeps the positions some firing sits at). ``compact=True`` omits unused ``gate``/``shared_gate``."""

    def __init__(self, mlp, sink, rows=None, *, compact: bool = False):
        self.mlp, self.sink, self.rows, self.compact, self.cap = mlp, sink, rows, compact, {}
        self.hooks = [mlp.experts.register_forward_pre_hook(self._experts, with_kwargs=True),
                      mlp.register_forward_hook(self._done)]
        sh = getattr(mlp, "shared_expert", None)
        if sh is not None:
            if not compact:
                self.hooks.append(sh.gate_proj.register_forward_hook(lambda m, a, o: self.cap.__setitem__("g_s", o)))
            self.hooks.append(sh.down_proj.register_forward_pre_hook(lambda m, a: self.cap.__setitem__("a_s", a[0])))
            gate = getattr(mlp, "shared_expert_gate", None)
            if gate is not None:
                self.hooks.append(gate.register_forward_hook(lambda m, a, o: self.cap.__setitem__("s", o)))

    def _experts(self, m, args, kwargs):
        names = ("hidden_states", "top_k_index", "top_k_weights")
        self.cap["x"], self.cap["idx"], self.cap["w"] = (*args, *(kwargs[n] for n in names[len(args):]))

    def _done(self, m, args, out):
        c, self.cap = self.cap, {}
        g_s = c.get("g_s")
        shared = None if "a_s" not in c else (
            None if g_s is None else g_s.reshape(-1, g_s.shape[-1]),
            c["a_s"].reshape(-1, c["a_s"].shape[-1]),
            c.get("s"),
        )
        x = c["x"].reshape(-1, c["x"].shape[-1])
        self.sink(routed(self.mlp, x, c["idx"].reshape(len(x), -1), c["w"].reshape(len(x), -1),
                         None if self.rows is None else self.rows(args[0].shape[:-1]), shared,
                         compact=self.compact))

    def remove(self) -> None:
        for h in self.hooks:
            h.remove()


def sparse(layer) -> bool:
    return anatomy.parts(layer).sparse


def width(model_id: str) -> int:
    """The MLP neurons a layer has, the same at every layer (``mlp_neurons.n_neurons``); the catalog's pole ids
    (``layer · P·f + row``) need that, and a model whose layers differ (dense layers between sparse ones) is refused."""
    from neuron_lens.models.registry import text_config
    from neuron_lens.units.mlp import n_neurons
    f = {n_neurons(model_id, l) for l in range(text_config(model_id).num_hidden_layers)}
    if len(f) != 1:
        raise NotImplementedError(f"{model_id}: layers of {sorted(f)} neurons; the catalog needs one width")
    return f.pop()


def stack_width(stack) -> int:
    """``width`` from a loaded decoder stack."""
    f = set()
    for lay in stack.layers:
        mlp = lay.mlp
        if sparse(lay):
            sh = getattr(mlp, "shared_expert", None)
            f.add(mlp.experts.num_experts * mlp.experts.intermediate_dim + (0 if sh is None else sh.down_proj.in_features))
        else:
            f.add(anatomy.module(lay, anatomy.parts(lay).down).in_features)
    if len(f) != 1:
        raise NotImplementedError(f"layers of {sorted(f)} neurons; the catalog needs one width")
    return f.pop()


class Rows:
    """A sparse layer's per-neuron rows, ``rows[n]`` ``[len(n), d]`` for neuron ids ``n``, gathered from ``experts``
    ``[E, I, d]`` (a tensor or zero-arg getter returning the live view so ``Fp32Cast`` swaps are seen immediately) and
    ``shared`` ``[Is, d]`` (``None`` without a shared expert), times ``scale`` ``[d]`` (``None``: 1)."""

    def __init__(self, experts: torch.Tensor | Callable[[], torch.Tensor],
                 shared: torch.Tensor | Callable[[], torch.Tensor] | None,
                 scale: torch.Tensor | None = None):
        self._experts, self._shared, self.scale = experts, shared, scale
        ex, sh = self.experts, self.shared
        self.E, self.I, self.d = ex.shape
        self.n = self.E * self.I + (0 if sh is None else len(sh))

    @property
    def experts(self) -> torch.Tensor:
        return self._experts() if callable(self._experts) else self._experts

    @property
    def shared(self) -> torch.Tensor | None:
        return self._shared() if callable(self._shared) else self._shared

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, n: torch.Tensor) -> torch.Tensor:
        ex_w, sh_w = self.experts, self.shared
        dev = n.device
        n_src = n.to(ex_w.device, torch.long)
        out = torch.empty(len(n), self.d, device=dev, dtype=torch.float32)
        ex = n_src < self.E * self.I
        if ex.any():
            rows = ex_w[n_src[ex] // self.I, n_src[ex] % self.I]
            out[ex.to(dev)] = rows if (rows.device == dev and rows.dtype == torch.float32) else rows.to(dev, torch.float32, non_blocking=True)
        if sh_w is not None and (~ex).any():
            sh_idx = (n_src[~ex] - self.E * self.I).to(sh_w.device)
            rows = sh_w[sh_idx]
            out[(~ex).to(dev)] = rows if (rows.device == dev and rows.dtype == torch.float32) else rows.to(dev, torch.float32, non_blocking=True)
        return out if self.scale is None else out * self.scale.to(dev)

    def blocks(self, size: int = 2**14, device=None):
        """``(ids, rows)`` over every neuron, ``size`` at a time."""
        dev = self.experts.device if device is None else torch.device(device)
        for s in range(0, self.n, size):
            ids = torch.arange(s, min(s + size, self.n), device=dev)
            yield ids, self[ids]


def layer_rows(lay, scale: torch.Tensor | None = None) -> dict:
    """A loaded sparse layer's ``gate``, ``up`` (times ``scale``, the MLP input norm's) and ``write`` (each neuron's
    write as the residual sees it: times the norm after the MLP's weight where one follows) as ``Rows``. Each view is
    resolved dynamically from the layer's parameters so ``Fp32Cast`` swaps to GPU fp32 are read directly."""
    from neuron_lens.models.projections import mlp_norm
    mlp = lay.mlp
    ex, I = mlp.experts, mlp.experts.intermediate_dim
    sh = getattr(mlp, "shared_expert", None)
    post = mlp_norm(lay)
    pw = None if post is None else norm_weight(post)
    out = {"gate": Rows(lambda ex=ex, I=I: ex.gate_up_proj[:, :I],
                        None if sh is None else (lambda sh=sh: sh.gate_proj.weight), scale),
           "up": Rows(lambda ex=ex, I=I: ex.gate_up_proj[:, I:],
                      None if sh is None else (lambda sh=sh: sh.up_proj.weight), scale),
           "write": Rows(lambda ex=ex: ex.down_proj.transpose(1, 2),
                         None if sh is None else (lambda sh=sh: sh.down_proj.weight.T),
                         None if pw is None else pw.float())}
    return out


_DOWN_SCRATCH_BYTES = 128 * 2**20  # max fp32 expert-block scratch when casting/streaming down_proj
_TWO_HALF_SCRATCH_BYTES = 64 * 2**20  # max bf16 expanded-input scratch per expert chunk in layer_write_reads
_BF16_FP32_GROUPED_MM_CACHE: dict[tuple[str, int | None], bool] = {}
_BF16_FP32_MM_CACHE: dict[tuple[str, int | None], bool] = {}


def _same_device(t: torch.Tensor, dev) -> bool:
    d = torch.device(dev)
    return t.device == d or (
        t.device.type == d.type and d.index is None
        and (d.type != "cuda" or t.device.index == torch.cuda.current_device())
    )


def _mm_bf16_fp32_out(dev) -> bool:
    """Whether ``torch.mm(bf16, bf16, out_dtype=torch.float32)`` is supported on ``dev`` (cached per device)."""
    d = torch.device(dev)
    if d.type != "cuda" or not torch.cuda.is_available() or torch.cuda.get_device_capability(d)[0] < 8:
        return False
    key = (d.type, d.index if d.index is not None else torch.cuda.current_device())
    cached = _BF16_FP32_MM_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        a = torch.zeros(1, 16, dtype=torch.bfloat16, device=d)
        b = torch.zeros(16, 16, dtype=torch.bfloat16, device=d)
        out = torch.mm(a, b, out_dtype=torch.float32)
        ok = out.dtype == torch.float32
    except (RuntimeError, NotImplementedError, TypeError):
        ok = False
    _BF16_FP32_MM_CACHE[key] = ok
    return ok


def _grouped_mm_bf16_fp32_out(dev) -> bool:
    """Whether ``F.grouped_mm(bf16, bf16, out_dtype=torch.float32)`` is supported on ``dev`` (cached per device)."""
    d = torch.device(dev)
    if d.type != "cuda" or not torch.cuda.is_available() or torch.cuda.get_device_capability(d)[0] < 8:
        return False
    key = (d.type, d.index if d.index is not None else torch.cuda.current_device())
    cached = _BF16_FP32_GROUPED_MM_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        a = torch.zeros(1, 16, dtype=torch.bfloat16, device=d)
        b = torch.zeros(1, 16, 16, dtype=torch.bfloat16, device=d)
        offs = torch.tensor([1], dtype=torch.int32, device=d)
        out = F.grouped_mm(a, b, offs=offs, out_dtype=torch.float32)
        ok = out.dtype == torch.float32
    except RuntimeError:
        ok = False
    _BF16_FP32_GROUPED_MM_CACHE[key] = ok
    return ok


def _two_half_bf16_grouped_mm(
    r_ord: torch.Tensor,
    W_bf16: torch.Tensor,
    offs: torch.Tensor,
    r_lo: torch.Tensor | None = None,
) -> torch.Tensor:
    """Two-half bf16 ``F.grouped_mm`` with fp32 output (14-bit mantissa precision > TF32, zero fp32 weight cast).
    Pass pre-split ``(r_hi, W_bf16, offs, r_lo)`` to avoid expanding fp32 inputs before splitting."""
    if r_lo is None:
        r_hi = r_ord.bfloat16()
        r_lo = (r_ord - r_hi.float()).bfloat16()
    else:
        r_hi = r_ord if r_ord.dtype == torch.bfloat16 else r_ord.bfloat16()
    return (F.grouped_mm(r_hi, W_bf16, offs=offs, out_dtype=torch.float32)
            + F.grouped_mm(r_lo, W_bf16, offs=offs, out_dtype=torch.float32))


def down_fp32(lay, dev) -> torch.Tensor:
    """``[E, d, I]`` fp32 expert down-projection weights on ``dev`` (zero-copy when already resident in fp32)."""
    W = lay.mlp.experts.down_proj
    return W if (_same_device(W, dev) and W.dtype == torch.float32) else W.to(dev, torch.float32, non_blocking=True)


def prepare_down(lay, dev) -> torch.Tensor | None:
    """Return ``down_proj`` directly when zero-copy fp32 on ``dev``, else ``None`` so ``active_write_reads`` /
    ``layer_write_reads`` avoid allocating a full-layer ``1.07 GB`` fp32 copy (using two-half bf16 or bounded
    expert-block streaming, and gathering only active experts when CPU-offloaded)."""
    W = lay.mlp.experts.down_proj
    if _same_device(W, dev) and W.dtype == torch.float32:
        return W
    return None


def layer_write_reads(lay, r: torch.Tensor, w_down: torch.Tensor | None = None) -> torch.Tensor:
    """``[n, f]``: each read row ``r`` ``[n, d]`` against every neuron's write of a loaded sparse layer, ``r · w_m``,
    without the ``[d, f]`` write matrix (one product per expert block of the model's own weights). Pass pre-upcast
    ``w_down`` ``[E, d, I]`` fp32 on ``r.device`` to reuse it directly; with ``w_down=None`` and half/offloaded weights,
    streams in bounded ``<= 128 MiB`` fp32 expert blocks (zero full-layer ``1.07 GB`` copy)."""
    from neuron_lens.models.projections import mlp_norm
    mlp = lay.mlp
    post = mlp_norm(lay)
    pw = None if post is None else norm_weight(post)
    dev = r.device
    r = r.float() if pw is None else r.float() * pw.to(dev, torch.float32)
    W = mlp.experts.down_proj if w_down is None else w_down  # [E, d, I]
    E, d, I = W.shape
    sh = getattr(mlp, "shared_expert", None)
    sh_w = 0 if sh is None else sh.down_proj.weight.shape[1]
    n_r = len(r)
    if n_r == 0:
        return torch.empty(0, E * I + sh_w, device=dev, dtype=torch.float32)
    if _same_device(W, dev) and W.dtype == torch.float32:
        out = torch.einsum("nd,edi->nei", r, W).flatten(1)
        return out if sh is None else torch.cat([out, r @ sh.down_proj.weight.to(dev, torch.float32, non_blocking=True)], 1)
    if w_down is None and _same_device(W, dev) and W.dtype == torch.bfloat16 and _mm_bf16_fp32_out(dev):
        r_hi = r.bfloat16()
        r_lo = (r - r_hi.float()).bfloat16()
        blk_e = max(1, _DOWN_SCRATCH_BYTES // max(1, 2 * d * I))
        out = torch.empty(n_r, E * I + sh_w, device=dev, dtype=torch.float32)
        for e0 in range(0, E, blk_e):
            e1 = min(e0 + blk_e, E)
            W_blk = W[e0:e1].permute(1, 0, 2).contiguous().view(d, (e1 - e0) * I)
            acc = torch.mm(r_hi, W_blk, out_dtype=torch.float32)
            acc.add_(torch.mm(r_lo, W_blk, out_dtype=torch.float32))
            out[:, e0 * I:e1 * I] = acc
            del W_blk, acc
        if sh is not None:
            out[:, E * I:] = r @ sh.down_proj.weight.to(dev, torch.float32, non_blocking=True)
        return out
    blk_e = max(1, _DOWN_SCRATCH_BYTES // max(1, 4 * d * I))
    out = torch.empty(n_r, E * I + sh_w, device=dev, dtype=torch.float32)
    for e0 in range(0, E, blk_e):
        e1 = min(e0 + blk_e, E)
        W_blk = W[e0:e1].to(dev, torch.float32, non_blocking=True).permute(1, 0, 2).reshape(d, (e1 - e0) * I)
        out[:, e0 * I:e1 * I] = r @ W_blk
        del W_blk
    if sh is not None:
        out[:, E * I:] = r @ sh.down_proj.weight.to(dev, torch.float32, non_blocking=True)
    return out


def active_write_reads(lay, r: torch.Tensor, exp: torch.Tensor,
                       w_down: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(routed [N, k, I], shared [N, Is] | None)``: read rows ``r`` ``[N, d]`` against only the ``k`` active
    experts ``exp`` ``[N, k]`` (and the shared expert, if any) of a loaded sparse layer, avoiding dense ``[N, E·I]``
    products and full-layer weight upcasts. When ``W`` is CPU-offloaded (or half on SM80+ CUDA) and fewer than
    ``E // 2`` experts are active, gathers and transfers/upcasts only ``W[active_e]`` in bounded ``<= 128 MiB``
    blocks; when ``F.grouped_mm(bf16, bf16, out_dtype=fp32)`` is available, runs two-half bf16 directly on ``W``."""
    from neuron_lens.models.projections import mlp_norm
    mlp = lay.mlp
    post = mlp_norm(lay)
    pw = None if post is None else norm_weight(post)
    dev = r.device
    r = r.float() if pw is None else r.float() * pw.to(dev, torch.float32)
    W = mlp.experts.down_proj if w_down is None else w_down  # [E, d, I]
    E, d, I = W.shape
    N, k = exp.shape
    if N == 0 or k == 0:
        dots = torch.empty(N, k, I, device=dev, dtype=torch.float32)
    else:
        flat_e = exp.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        r_idx = order // k
        same_dev = _same_device(W, dev)
        sm80 = dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.get_device_capability(dev)[0] >= 8
        if sm80 and same_dev and W.dtype == torch.float32:
            offs = torch.bincount(flat_e, minlength=E).cumsum(0).to(torch.int32)
            packed = F.grouped_mm(r[r_idx], W, offs=offs)
        elif sm80 and same_dev and w_down is None and W.dtype == torch.bfloat16 and _grouped_mm_bf16_fp32_out(dev):
            offs = torch.bincount(flat_e, minlength=E).cumsum(0).to(torch.int32)
            r_hi = r.bfloat16()
            r_lo = (r - r_hi.float()).bfloat16()
            packed = _two_half_bf16_grouped_mm(r_hi[r_idx], W, offs, r_lo=r_lo[r_idx])
        elif sm80:
            counts_t = torch.bincount(flat_e, minlength=E)
            counts_cpu = counts_t.cpu().tolist()
            active_e = [e for e, c in enumerate(counts_cpu) if c > 0]
            blk_e = max(1, _DOWN_SCRATCH_BYTES // max(1, 4 * d * I))
            packed = torch.empty(N * k, I, device=dev, dtype=torch.float32)
            if len(active_e) < E // 2:
                # Sparse active-expert gather: transfer/upcast ONLY active experts (5-10x less PCIe when offloaded).
                active_c = [counts_cpu[e] for e in active_e]
                p0 = 0
                for a0 in range(0, len(active_e), blk_e):
                    a1 = min(a0 + blk_e, len(active_e))
                    sub_c = active_c[a0:a1]
                    n_tok = sum(sub_c)
                    p1 = p0 + n_tok
                    idx_e = torch.tensor(active_e[a0:a1], dtype=torch.long, device=W.device)
                    W_blk = W[idx_e].to(dev, torch.float32, non_blocking=True)
                    sub_offs = torch.tensor(sub_c, dtype=torch.int32, device=dev).cumsum(0)
                    packed[p0:p1] = F.grouped_mm(r[r_idx[p0:p1]], W_blk, offs=sub_offs)
                    p0 = p1
            else:
                offs_all = counts_t.cumsum(0)
                offs_cpu = offs_all.cpu().tolist()
                for e0 in range(0, E, blk_e):
                    e1 = min(e0 + blk_e, E)
                    p0 = 0 if e0 == 0 else offs_cpu[e0 - 1]
                    p1 = offs_cpu[e1 - 1]
                    if p0 == p1:
                        continue
                    W_blk = W[e0:e1].to(dev, torch.float32, non_blocking=True)
                    sub_offs = (offs_all[e0:e1] - p0).to(torch.int32)
                    packed[p0:p1] = F.grouped_mm(r[r_idx[p0:p1]], W_blk, offs=sub_offs)
        else:
            counts = torch.bincount(flat_e, minlength=E).tolist()
            packed = torch.empty(N * k, I, device=dev, dtype=torch.float32)
            s = 0
            for e, c in enumerate(counts):
                if c:
                    we = W[e]
                    if not _same_device(we, dev) or we.dtype != torch.float32:
                        we = we.to(dev, torch.float32, non_blocking=True)
                    packed[s:s + c] = r[r_idx[s:s + c]] @ we
                    s += c
        dots = torch.empty_like(packed)
        dots[order] = packed
        dots = dots.view(N, k, I)
    sh = getattr(mlp, "shared_expert", None)
    sh_dots = None if sh is None else r @ sh.down_proj.weight.to(dev, torch.float32, non_blocking=True)
    return dots, sh_dots


def outputs(mlp, e: torch.Tensor, act: torch.Tensor, norms: bool = False) -> torch.Tensor:
    """``[M, d]``: routed pairs' outputs, each its expert's down projection of its activations ``act`` ``[M, I]``
    (``ρ · act(g) · u``, as ``Routed`` holds them; ``e`` ``[M]`` the pairs' experts), in the weights' dtype as the model
    computes them, fp32 out; with ``norms``, ``[M]``, their norms, an expert at a time. An expert's output as the MLP
    adds it to the residual: a norm after a sparse MLP isn't covered (``check_outputs``)."""
    W = mlp.experts.down_proj  # [E, d, I]
    if len(e) == 0:
        return torch.empty((0,) if norms else (0, W.shape[1]), device=act.device)
    order = torch.argsort(e, stable=True)
    if W.is_cuda and (
        W.dtype in (torch.bfloat16, torch.float16)
        or (W.dtype == torch.float32 and torch.cuda.get_device_capability(W.device)[0] >= 8)
    ):
        offs = torch.bincount(e, minlength=W.shape[0]).cumsum(0).to(torch.int32)
        o = F.grouped_mm(act[order].to(W.dtype), W.transpose(1, 2), offs=offs).float()
        vals = o.norm(dim=1) if norms else o
        out = torch.empty_like(vals)
        out[order] = vals
        return out
    out = torch.empty((len(e),) if norms else (len(e), W.shape[1]), device=act.device)
    s = 0
    for k, c in enumerate(torch.bincount(e, minlength=W.shape[0]).tolist()):
        if c:
            idx = order[s:s + c]
            o = F.linear(act[idx].to(W.dtype), W[k]).float()
            out[idx] = o.norm(dim=1) if norms else o
            s += c
    return out


def check_outputs(layer) -> None:
    """``outputs`` is what a sparse layer adds to the residual only where no norm follows its MLP (Qwen3-MoE, Qwen3.5,
    OLMoE); a layer with one is refused."""
    from neuron_lens.models.projections import mlp_norm
    if mlp_norm(layer) is not None:
        raise NotImplementedError("a norm after a sparse MLP: its experts' outputs aren't what reaches the residual")


def factor_values(gate: torch.Tensor, act: torch.Tensor, weight: torch.Tensor, act_fn) -> tuple[torch.Tensor, torch.Tensor]:
    """RelP's factors ``(cg, cu)`` ``[M, I]`` each from filtered ``gate``, ``act`` ``[M, I]`` and routing ``weight``
    ``[M]``, without materializing a ``[M, I]`` column-id tensor."""
    rho = weight[:, None]
    cg = torch.where(gate != 0, 0.5 * act / gate.where(gate != 0, torch.ones_like(gate)), torch.zeros_like(gate))
    return cg, 0.5 * rho * gate * act_factor(act_fn, gate)


def factors(r: Routed, keep: torch.Tensor | None, act_fn) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """At the pairs whose row is in ``keep`` (or all pairs when ``keep is None``): ``(cols, cg, cu)``, ``[M, I]`` each,
    the neuron ids and RelP's factors of the gate's and up's ways times the routing weight, ``ρ · ½ φ(g) u = ½ a / g``
    and ``ρ · ½ act(g)`` (``φ = act / g``, the identity rule, and the half rule), whose means over the routed positions
    make an expert's mean map (``08_reads.py``). ``act_fn``: the experts' activation."""
    if keep is None:
        cg, cu = factor_values(r.gate, r.act, r.weight, act_fn)
        return r.cols(), cg, cu
    sel = keep[r.rows]
    cg, cu = factor_values(r.gate[sel], r.act[sel], r.weight[sel], act_fn)
    return r.cols()[sel], cg, cu
