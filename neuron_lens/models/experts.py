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
from typing import NamedTuple

import torch
import torch.nn.functional as F

from neuron_lens.models import anatomy
from neuron_lens.estimator.rules import act_factor


class Routed(NamedTuple):
    """One forward pass of a sparse MLP over ``n`` rows (its flattened input's positions): ``M`` routed (row, expert)
    pairs, sorted by expert, and the shared expert's activations at every row. fp32."""
    rows: torch.Tensor  # [M]: each pair's row
    expert: torch.Tensor  # [M]
    weight: torch.Tensor  # [M]: the routing weight ρ
    gate: torch.Tensor  # [M, I]: the gate's pre-activation g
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


class Picked:
    """A sparse layer's activations at the positions a stage keeps (``sources.Stream``): ``picked[u]`` ``[len(u), f]``
    (or ``[f]`` for one index) at the kept positions ``u``, as a dense layer's ``[positions, f]`` tensor is indexed;
    ``rows`` the kept positions' rows of the pass."""

    def __init__(self, r: Routed, rows: torch.Tensor):
        self.r, self.rows = r, rows
        self._active: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None

    def active(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compact active-expert view at the kept positions: ``(exp [U, k], act [U, k, I], shared [U, Is] | None)``."""
        if self._active is None:
            r, rows = self.r, self.rows
            U, dev = len(rows), r.act.device
            sh = None if r.shared is None else r.shared[rows]
            if U == 0:
                self._active = (torch.empty(0, 0, dtype=torch.long, device=dev),
                                torch.empty(0, 0, r.I, dtype=r.act.dtype, device=dev), sh)
            else:
                pos = torch.full((r.n,), -1, dtype=torch.long, device=dev)
                pos[rows] = torch.arange(U, device=dev)
                p = pos[r.rows]
                sel = p >= 0
                p, exp_f, act_f = p[sel], r.expert[sel], r.act[sel]
                order = p.argsort(stable=True)
                k = len(order) // U
                self._active = (exp_f[order].view(U, k), act_f[order].view(U, k, r.I), sh)
        return self._active

    def __getitem__(self, u):
        if isinstance(u, int):
            return self.r.at(self.rows[u:u + 1])[0]
        return self.r.at(self.rows[u])


def routed(mlp, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, rows: torch.Tensor | None = None,
           shared: tuple | None = None) -> Routed:
    """The activations of a sparse MLP's neurons from its experts' inputs: ``x`` ``[n, d]``, the chosen experts ``idx``
    and their weights ``w`` ``[n, k]``, the gate and up projections recomputed expert by expert in ``x``'s dtype (as the
    model computes them); with ``rows`` (a mask over the ``n`` rows), the pairs at those rows alone. ``shared``: the
    shared expert's ``(g, act(g)·u, s)`` at every row (``s`` its gate's logit, ``None`` without one)."""
    ex = mlp.experts
    E, I, n, k = ex.num_experts, ex.intermediate_dim, len(x), idx.shape[1]
    flat = idx.flatten()
    pair = torch.arange(n * k, device=x.device)
    if rows is not None:
        sel = rows.repeat_interleave(k)
        flat, pair = flat[sel], pair[sel]
    order = torch.argsort(flat, stable=True)
    flat, pair = flat[order], pair[order]
    r = pair // k
    if len(r) == 0:
        gate = torch.zeros(0, I, device=x.device)
        act = torch.zeros(0, I, device=x.device)
    elif x.is_cuda:  # one grouped product, as the model's experts make it (in fp32 too, where Fp32Cast has upcast the
        # layer): a product per expert rounds differently (sources' shares move by under 1e-6) and costs a few thousand
        # small kernels a layer
        offs = torch.bincount(flat, minlength=E).cumsum(0).to(torch.int32)
        gu = F.grouped_mm(x[r].to(ex.gate_up_proj.dtype), ex.gate_up_proj.transpose(1, 2), offs=offs).float()
        gate, up = gu[:, :I], gu[:, I:]
        act = ex.act_fn(gate) * up
    else:
        counts = torch.bincount(flat, minlength=E).tolist()
        gate_l, act_l = [], []
        start = 0
        for e, c in enumerate(counts):
            if c:
                g, u = F.linear(x[r[start:start + c]], ex.gate_up_proj[e]).chunk(2, dim=-1)
                gate_l.append(g.float())
                act_l.append(ex.act_fn(g.float()) * u.float())
            start += c
        gate, act = torch.cat(gate_l), torch.cat(act_l)
    rho = w.flatten()[pair].float()
    sh = sg = sw = None
    if shared is not None:
        g_s, a_s, s = shared
        sw = torch.ones(n, device=x.device) if s is None else torch.sigmoid(s.float()).reshape(n)
        sh, sg = a_s.float() * sw[:, None], g_s.float()
    return Routed(r, flat, rho, gate, act * rho[:, None], sh, sg, sw, n, E, I)


class Tap:
    """Hooks on a decoder layer's sparse MLP that call ``sink(Routed)`` after each of its forward passes. ``rows``
    (optional): a callable taking the MLP input's leading shape (``[B, T]``) and giving the mask of the rows whose pairs
    to compute (17 keeps the positions some firing sits at)."""

    def __init__(self, mlp, sink, rows=None):
        self.mlp, self.sink, self.rows, self.cap = mlp, sink, rows, {}
        self.hooks = [mlp.experts.register_forward_pre_hook(self._experts, with_kwargs=True),
                      mlp.register_forward_hook(self._done)]
        sh = getattr(mlp, "shared_expert", None)
        if sh is not None:
            self.hooks += [sh.gate_proj.register_forward_hook(lambda m, a, o: self.cap.__setitem__("g_s", o)),
                           sh.down_proj.register_forward_pre_hook(lambda m, a: self.cap.__setitem__("a_s", a[0]))]
            gate = getattr(mlp, "shared_expert_gate", None)
            if gate is not None:
                self.hooks.append(gate.register_forward_hook(lambda m, a, o: self.cap.__setitem__("s", o)))

    def _experts(self, m, args, kwargs):
        names = ("hidden_states", "top_k_index", "top_k_weights")
        self.cap["x"], self.cap["idx"], self.cap["w"] = (*args, *(kwargs[n] for n in names[len(args):]))

    def _done(self, m, args, out):
        c, self.cap = self.cap, {}
        shared = None if "a_s" not in c else (c["g_s"].reshape(-1, c["g_s"].shape[-1]),
                                              c["a_s"].reshape(-1, c["a_s"].shape[-1]), c.get("s"))
        x = c["x"].reshape(-1, c["x"].shape[-1])
        self.sink(routed(self.mlp, x, c["idx"].reshape(len(x), -1), c["w"].reshape(len(x), -1),
                         None if self.rows is None else self.rows(args[0].shape[:-1]), shared))

    def remove(self) -> None:
        for h in self.hooks:
            h.remove()


def sparse(layer) -> bool:
    return anatomy.parts(layer).sparse


def width(model_id: str) -> int:
    """The MLP neurons a layer has, the same at every layer (``mlp_neurons.n_neurons``); the catalog's pole ids
    (``layer · P·f + row``) need that, and a model whose layers differ (dense layers between sparse ones) is refused."""
    from neuron_lens.models.arch import text_config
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
    ``[E, I, d]`` (views of the model's weights) and ``shared`` ``[Is, d]`` (``None`` without a shared expert), times
    ``scale`` ``[d]`` (``None``: 1)."""

    def __init__(self, experts: torch.Tensor, shared: torch.Tensor | None, scale: torch.Tensor | None = None):
        self.experts, self.shared, self.scale = experts, shared, scale
        self.E, self.I, self.d = experts.shape
        self.n = self.E * self.I + (0 if shared is None else len(shared))

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, n: torch.Tensor) -> torch.Tensor:
        dev = n.device
        n_src = n.to(self.experts.device, torch.long)
        out = torch.empty(len(n), self.d, device=dev, dtype=torch.float32)
        ex = n_src < self.E * self.I
        if ex.any():
            out[ex.to(dev)] = self.experts[n_src[ex] // self.I, n_src[ex] % self.I].to(dev, torch.float32, non_blocking=True)
        if self.shared is not None and (~ex).any():
            out[(~ex).to(dev)] = self.shared[n_src[~ex] - self.E * self.I].to(dev, torch.float32, non_blocking=True)
        return out if self.scale is None else out * self.scale.to(dev)

    def blocks(self, size: int = 2**14):
        """``(ids, rows)`` over every neuron, ``size`` at a time."""
        for s in range(0, self.n, size):
            ids = torch.arange(s, min(s + size, self.n), device=self.experts.device)
            yield ids, self[ids]


def layer_rows(lay, scale: torch.Tensor | None = None) -> dict:
    """A loaded sparse layer's ``gate``, ``up`` (times ``scale``, the MLP input norm's) and ``write`` (each neuron's
    write as the residual sees it: times the norm after the MLP's weight where one follows) as ``Rows``."""
    from neuron_lens.models.arch import mlp_norm
    mlp = lay.mlp
    ex, I = mlp.experts, mlp.experts.intermediate_dim
    sh = getattr(mlp, "shared_expert", None)
    post = mlp_norm(lay)
    gu = ex.gate_up_proj  # [E, 2I, d]
    out = {"gate": Rows(gu[:, :I], None if sh is None else sh.gate_proj.weight, scale),
           "up": Rows(gu[:, I:], None if sh is None else sh.up_proj.weight, scale),
           "write": Rows(ex.down_proj.transpose(1, 2), None if sh is None else sh.down_proj.weight.T,
                         None if post is None else post.weight.float())}
    return out


def layer_write_reads(lay, r: torch.Tensor) -> torch.Tensor:
    """``[n, f]``: each read row ``r`` ``[n, d]`` against every neuron's write of a loaded sparse layer, ``r · w_m``,
    without the ``[d, f]`` write matrix (one product per expert block of the model's own weights)."""
    from neuron_lens.models.arch import mlp_norm
    mlp = lay.mlp
    post = mlp_norm(lay)
    dev = r.device
    r = r.float() if post is None else r.float() * post.weight.to(dev, torch.float32)
    W = mlp.experts.down_proj  # [E, d, I]
    # non_blocking: a host tensor crosses in its half dtype and upcasts on the GPU; a blocking copy converts on the CPU
    # first, 0.32 s against 0.011 s for an offloaded layer of Qwen3.5-35B-A3B's experts (the weights bit for bit the same)
    W = W if (W.device == dev and W.dtype == torch.float32) else W.to(dev, torch.float32, non_blocking=True)
    out = torch.einsum("nd,edi->nei", r, W).flatten(1)
    sh = getattr(mlp, "shared_expert", None)
    return out if sh is None else torch.cat([out, r @ sh.down_proj.weight.to(dev, torch.float32, non_blocking=True)], 1)


def active_write_reads(lay, r: torch.Tensor, exp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(routed [N, k, I], shared [N, Is] | None)``: read rows ``r`` ``[N, d]`` against only the ``k`` active
    experts ``exp`` ``[N, k]`` (and the shared expert, if any) of a loaded sparse layer, avoiding dense ``[N, E·I]``
    products and full-layer weight upcasts."""
    from neuron_lens.models.arch import mlp_norm
    mlp = lay.mlp
    post = mlp_norm(lay)
    dev = r.device
    r = r.float() if post is None else r.float() * post.weight.to(dev, torch.float32)
    W = mlp.experts.down_proj  # [E, d, I]
    E, _, I = W.shape
    N, k = exp.shape
    if N == 0 or k == 0:
        dots = torch.empty(N, k, I, device=dev, dtype=torch.float32)
    else:
        flat_e = exp.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        r_idx = order // k
        if W.is_cuda and W.device == dev and W.dtype == torch.float32 and torch.cuda.get_device_capability(dev)[0] >= 8:
            offs = torch.bincount(flat_e, minlength=E).cumsum(0).to(torch.int32)
            packed = F.grouped_mm(r[r_idx], W, offs=offs)
        else:
            counts = torch.bincount(flat_e, minlength=E).tolist()
            packed = torch.empty(N * k, I, device=dev, dtype=torch.float32)
            s = 0
            for e, c in enumerate(counts):
                if c:
                    we = W[e]
                    if we.device != dev or we.dtype != torch.float32:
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
    if W.is_cuda and W.dtype in (torch.bfloat16, torch.float16):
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
    from neuron_lens.models.arch import mlp_norm
    if mlp_norm(layer) is not None:
        raise NotImplementedError("a norm after a sparse MLP: its experts' outputs aren't what reaches the residual")


def factors(r: Routed, keep: torch.Tensor, act_fn) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """At the pairs whose row is in ``keep``: ``(cols, cg, cu)``, ``[M, I]`` each, the neuron ids and RelP's factors of
    the gate's and up's ways times the routing weight, ``ρ · ½ φ(g) u = ½ a / g`` and ``ρ · ½ act(g)`` (``φ = act / g``,
    the identity rule, and the half rule), whose means over the routed positions make an expert's mean map
    (``08_reads.py``). ``act_fn``: the experts' activation."""
    sel = keep[r.rows]
    g, a, rho = r.gate[sel], r.act[sel], r.weight[sel][:, None]
    cg = torch.where(g != 0, 0.5 * a / g.where(g != 0, torch.ones_like(g)), torch.zeros_like(g))
    return r.cols()[sel], cg, 0.5 * rho * g * act_factor(act_fn, g)
