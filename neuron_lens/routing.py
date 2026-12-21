"""Block AttnRes (Kimi's Block Attention Residuals, single-head; Sprout, ``neuron_lens.sprout``) as linear maps for the
lens estimators, in place of the residual stream ``neuron_lens.layers`` wires its layers into.

A routed stack has no stream. Its layers form cells (``routing_block_size``); each cell sums its sublayers' writes into
a ``partial``, which joins a bank of sources when the cell ends; the bank starts with the token embedding. Every
sublayer reads through a router of its own, a softmax over its sources mixing their raw values,

    x = Σ_i w_i v_i,   w = softmax(ℓ),   ℓ_i = ρ_i (q · v_i) + b_i,   ρ_i = rsqrt(mean v_i² + ε),

the mixer of a cell's first layer over the bank, every other read over the bank and the partial (layer 0's mixer reads
the token embedding itself), and the readout router reads the final bank for the final norm and the head. So a
sublayer reads one point and writes another, and the lenses take each at its own place:

- **R-lens** (reverse mode, ``J = mean_t Σ_t' ∂top(t') / ∂p(t)``): from the partial after each sublayer's write to the
  readout router's read ``top`` (what the final norm reads), read with ``W_U``. ``mid`` is the partial after the
  layer's mixer writes, ``out`` after its MLP writes, for every layer, the last one included (its writes reach ``top``
  through the readout router, not the identity).
- **S-lens** (forward mode, ``K = mean_t Σ_s ∂x(t) / ∂e(s)``): from the token embedding to each sublayer's routed read,
  before its norm, read with ``W_E``. ``mid`` is the layer's MLP read, ``out`` the next layer's mixer read, and, after
  the last layer, the readout router's read.

Under RelP a router is a "how much" weight over its sources, as softmax attention's are over positions: its weights keep
their true derivative, its key norms ``ρ`` too, and the values pass linearly:

    dx = Σ_i (w_i dv_i + dw_i v_i),   dw_i = w_i (dℓ_i − Σ_k w_k dℓ_k),   dℓ_i = u_i · dv_i,
    u_i = ρ_i q − ρ_i³ (q · v_i) v_i / d,

and the transpose sends a read's cotangent ``g`` to each source as ``w_i g + w_i (g · v_i − Σ_k w_k g · v_k) u_i``. The
mixers and MLPs are ``neuron_lens.layers``' maps (``Layer``, its residual-only parts unused). The sweeps run a block of
basis directions at a time through every layer, carrying a tangent (or cotangent) per bank source and one for the
partial; sources are per position, so the valid rows suffice, as they do for the residual stream.
"""
from typing import NamedTuple

import torch

from neuron_lens import layers as L


class Router(NamedTuple):
    """A routing site's map at the valid rows (module docstring), fp32."""
    w: torch.Tensor  # [n, N]: the weights over the sources
    v: torch.Tensor  # [n, N, d]: the sources' values
    u: torch.Tensor  # [n, N, d]: ∂ℓ_i/∂v_i, the logits' key side


class Site(NamedTuple):
    """A layer of a routed stack: its routers' maps and its mixer's and MLP's (``layer``)."""
    attn: Router | None  # the mixer's router; None: the mixer reads the token embedding (layer 0)
    layer: L.Layer
    mlp: Router
    opens: bool  # the first layer of its cell: its mixer reads the bank alone, and its write starts the cell's partial


class Routed(NamedTuple):
    sites: list[Site]
    readout: Router


def routed(model) -> bool:
    """A decoder stack whose layers read a bank through routers (Block AttnRes), not a residual stream."""
    return hasattr(model, "readout_router")


# ------------------------------------------------------------------------------------ primal

def _route(router, sources: list[torch.Tensor], S: int):
    """A router's read over the document (``[T, d]``, fp32) and its map at rows ``S:``."""
    if len(sources) != router.bias.shape[0]:
        raise ValueError(f"router reads {router.bias.shape[0]} sources, got {len(sources)}")
    v = torch.stack(sources).float()  # [n, T, d]
    q = router.query.float()
    rho = torch.rsqrt(v.square().mean(-1) + router.eps)
    qv = v @ q
    w = torch.softmax(qv * rho + router.bias.float()[:, None], 0)
    x = (w[..., None] * v).sum(0)
    v1, rho1 = v[:, S:], rho[:, S:, None]
    u = rho1 * q - (rho1 ** 3 * qv[:, S:, None] / v.shape[-1]) * v1
    return x, Router(w[:, S:].contiguous(), v1.contiguous(), u.contiguous())


def _run(model, ids: torch.Tensor, first: int | None = None):
    """The primal over a document: the stack's maps (``Routed``) and the readout router's read ``[T, d]``."""
    from neuron_lens.transport import SKIP_FIRST, valid_positions
    L.check(model)
    if getattr(model, "_offload", None) is not None:
        raise ValueError("routed stacks are not offloaded")
    valid_positions(len(ids))
    embed = model.get_input_embeddings()
    dev, dt = embed.weight.device, embed.weight.dtype
    ids = ids[:-1].to(dev)
    T, S = len(ids), SKIP_FIRST if first is None else first
    if S < SKIP_FIRST or S >= T:
        raise ValueError(f"first valid position {S} outside [{SKIP_FIRST}, {T})")
    tp = -(-T // 8) * 8
    causal = torch.full((T, tp), float("-inf"), device=dev).triu(1)
    no_rope = torch.ones(T, 1, 0, device=dev)
    tok = embed(ids).float()
    b = model.config.routing_block_size
    bank, partial, sites = [tok], None, []
    for i, layer in enumerate(model.layers):
        opens = i % b == 0
        if opens and partial is not None:
            bank.append(partial)
            partial = None
        x, ra = (tok, None) if i == 0 else _route(layer.attn_router, bank if opens else bank + [partial], S)
        n1, n2 = layer.input_layernorm, layer.post_attention_layernorm
        xn, r1 = L._normed(n1, x)
        if hasattr(layer, "linear_attn"):
            a, mix = L._delta_primal(layer.linear_attn, xn.to(dt), S)
        else:
            a, mix = L._attention(layer.self_attn, xn, no_rope, no_rope, causal, S, False)
        partial = a.float() if partial is None else partial + a.float()
        x2, rm = _route(layer.mlp_router, bank + [partial], S)
        xn2, r2 = L._normed(n2, x2)
        z, mlp = L._dense(layer.mlp, xn2, S, False)
        partial = partial + z.float()
        sites.append(Site(ra, L.Layer(n1=L._norm_map(n1, x, r1, S, False), mix=mix, post1=None,
                                      n2=L._norm_map(n2, x2, r2, S, False), mlp=mlp, post2=None, s=None,
                                      parallel=False, fp8=False), rm, opens))
    bank.append(partial)
    top, ro = _route(model.readout_router, bank, S)
    return Routed(sites, ro), top


@torch.no_grad()
def linearize(model, ids: torch.Tensor, first: int | None = None) -> Routed:
    """Run the primal over a document and keep each site's linear map (``layers.linearize``'s routed twin)."""
    was = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        return _run(model, ids, first)[0]
    finally:
        torch.set_float32_matmul_precision(was)


# ------------------------------------------------------------------------------------ maps

def router_jvp(r: Router, dv: list) -> torch.Tensor:
    """Tangents of a site's sources (``[b, N, d]`` each, in its order; ``None`` for a source that carries none) to its
    read's."""
    out, dl = 0, []
    for i, t in enumerate(dv):
        if t is None:
            dl.append(None)
            continue
        out = out + r.w[i, :, None] * t
        dl.append((t * r.u[i]).sum(-1))  # [b, N]
    mean = sum(r.w[i] * x for i, x in enumerate(dl) if x is not None)
    for i, x in enumerate(dl):
        out = out + (r.w[i] * ((0 if x is None else x) - mean))[..., None] * r.v[i]
    return out


def router_vjp(r: Router, g: torch.Tensor) -> list[torch.Tensor]:
    """A site's read's cotangents (``[b, N, d]``) to its sources', in its order."""
    gw = torch.stack([(g * v).sum(-1) for v in r.v])  # [n, b, N]
    gl = r.w[:, None] * (gw - (r.w[:, None] * gw).sum(0))
    return [r.w[i, :, None] * g + gl[i][..., None] * r.u[i] for i in range(len(r.w))]


def _mlp_jvp(m: L.Layer, x: torch.Tensor) -> torch.Tensor:
    dt = L._dtype(m)
    return L._scaled(lambda t: L._mlp_jvp(m.mlp, t), L._nj(m.n2, x), dt, rescale=dt == torch.float16)


def _mlp_vjp(m: L.Layer, g: torch.Tensor) -> torch.Tensor:
    return L._nt(m.n2, L._scaled(lambda t: L._mlp_vjp(m.mlp, t), g, rescale=L._dtype(m) == torch.float16))


def s_sweep(R: Routed, X: torch.Tensor, emit) -> None:
    """Push tangents ``X`` (``[b, N, d]``, fp32) seeded at the token embedding up the stack, calling
    ``emit(target, layer, tangent)`` at each read: ``mid`` at layer ``l``'s MLP read, ``out`` at layer ``l + 1``'s mixer
    read (the readout's read after the last layer)."""
    bank, P = [X], None
    for i, site in enumerate(R.sites):
        if site.opens and P is not None:
            bank.append(P)
            P = None
        if site.attn is None:
            x = X
        else:
            x = router_jvp(site.attn, bank if site.opens else bank + [P])
            emit("out", i - 1, x)
        a = L.mix_jvp(site.layer, x)
        P = a if P is None else P + a
        xm = router_jvp(site.mlp, bank + [P])
        emit("mid", i, xm)
        P = P + _mlp_jvp(site.layer, xm)
    bank.append(P)
    emit("out", len(R.sites) - 1, router_jvp(R.readout, bank))


def r_sweep(R: Routed, G: torch.Tensor | None, emit=None, read_seeds: dict | None = None) -> torch.Tensor:
    """Pull cotangents ``G`` (``[b, N, d]``, fp32) seeded at the readout's read down the stack, calling
    ``emit(target, layer, cotangent)`` at each write: ``out`` at the partial after layer ``l``'s MLP writes, ``mid``
    after its mixer writes. ``read_seeds`` (``{layer: [b, N, d]}``) join the cotangents at those layers' MLP reads
    (``G`` may then be ``None``). Returns the cotangents at the token embedding."""
    if G is None:
        some = next(iter(read_seeds.values()))
        G = torch.zeros_like(some)
    *bank, P = router_vjp(R.readout, G)
    for i in range(len(R.sites) - 1, -1, -1):
        site = R.sites[i]
        if emit is not None:
            emit("out", i, P)
        gm = _mlp_vjp(site.layer, P)
        if read_seeds is not None and i in read_seeds:
            gm = gm + read_seeds[i]
        *gb, gp = router_vjp(site.mlp, gm)
        bank = [a + b for a, b in zip(bank, gb)]
        P = P + gp
        if emit is not None:
            emit("mid", i, P)
        ga = L.mix_vjp(site.layer, P)
        if site.attn is None:
            bank[0] = bank[0] + ga
        else:
            parts = router_vjp(site.attn, ga)
            if not site.opens:
                P = P + parts.pop()
            bank = [a + b for a, b in zip(bank, parts)]
        if site.opens and i > 0:  # the cell began here: below it, the previous cell's partial is its bank source
            P = bank.pop()
    return bank[0]


# ------------------------------------------------------------------------------------ the lenses

def _seed(b, N, d, start, dev):
    from neuron_lens.transport import _seed
    return _seed(b, N, d, start, dev)


@torch.no_grad()
def s_lens_doc(model, ids: torch.Tensor, acc, half: int, *, dim_batch: int) -> None:
    """``transport.s_lens_doc`` for a routed stack (module docstring), a block of ``dim_batch`` directions at a time."""
    from neuron_lens.transport import _blocks
    R = linearize(model, ids)
    N, d = R.readout.w.shape[1], R.readout.v.shape[-1]
    dev = R.readout.w.device
    for start, b in _blocks(d, dim_batch):
        def emit(kind, layer, t, start=start, b=b):
            if (kind, half) in acc.sums:
                s = acc.sums[(kind, half)]
                if layer < len(s):
                    s[layer, :, start:start + b] += t.mean(1).mT.to(s.device)
        s_sweep(R, _seed(b, N, d, start, dev), emit)
    acc.n_docs[half] += 1


@torch.no_grad()
def r_lens_doc(model, ids: torch.Tensor, acc, half: int, *, dim_batch: int) -> None:
    """``transport.r_lens_doc`` for a routed stack (module docstring), a block of ``dim_batch`` directions at a time."""
    from neuron_lens.transport import _blocks
    R = linearize(model, ids)
    N, d = R.readout.w.shape[1], R.readout.v.shape[-1]
    dev = R.readout.w.device
    for start, b in _blocks(d, dim_batch):
        def emit(kind, layer, g, start=start, b=b):
            if (kind, half) in acc.sums:
                s = acc.sums[(kind, half)]
                if layer < len(s):
                    s[layer, start:start + b] += g.mean(1).to(s.device)
        r_sweep(R, _seed(b, N, d, start, dev), emit)
    acc.n_docs[half] += 1


@torch.no_grad()
def input_reads_doc(model, ids: torch.Tensor, covectors: torch.Tensor, at: list[int]) -> torch.Tensor:
    """``transport.input_reads_doc`` for a routed stack: row ``i`` is ``c_i · K_{L_i}`` for covector ``c_i`` on layer
    ``L_i``'s MLP read (the S-lens's ``mid``)."""
    R = linearize(model, ids)
    N = R.readout.w.shape[1]
    c = covectors.to(R.readout.w.device, torch.float32)
    where = torch.as_tensor(at, device=c.device)
    seeds = {int(l): (c * (where == l)[:, None])[:, None].expand(-1, N, -1) / N for l in where.unique()}
    return r_sweep(R, None, read_seeds=seeds).sum(1)

