"""Whole-layer RelP linearization, host offloading, and composed JVP/VJP sweeps."""
import inspect
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from neuron_lens.models import anatomy
from neuron_lens.estimator.layers.attention import _attention, _attn_jvp, _attn_vjp, _scores_norm
from neuron_lens.estimator.layers.deltanet import _delta_jvp, _delta_primal, _delta_scores_norm, _delta_vjp
from neuron_lens.estimator.layers.mlp import _dense, _mlp_jvp, _mlp_vjp, _moe, _moe_jvp, _moe_scores_norm, _moe_vjp
from neuron_lens.estimator.layers.norms import (
    Attention, DeltaNet, Layer, MoE, _dtype, _nj, _norm_map, _normed, _nt, _route_primal, _scaled,
    attention, check_layer, is_centred, kernels,
)


_checked: set[int] = set()


def check(model) -> None:
    """Refuse a decoder stack with parts ``linearize`` does not write out."""
    if id(model) in _checked:
        return
    c = model.config
    for name, ok in (("num_kv_shared_layers", 0), ("hidden_size_per_layer_input", 0),
                     ("enable_moe_block", False)):
        if getattr(c, name, ok) not in (ok, None):
            raise ValueError(f"{name}={getattr(c, name)} is not supported")
    for layer in model.layers:
        check_layer(layer)
        if hasattr(layer, "linear_attn"):
            la = layer.linear_attn
            if not (hasattr(la, "in_proj_qkv") or hasattr(la, "q_proj")):
                raise ValueError("fused DeltaNet projections (Qwen3-Next's) are not supported")
            if la.conv1d.bias is not None:
                raise ValueError("convolution biases are not supported")
        elif not getattr(attention(layer), "is_causal", True):
            raise ValueError("bidirectional text attention is not supported")
    _checked.add(id(model))


def rows(maps: list) -> tuple[int, int, torch.device]:
    """``(N, d, device)``: the valid rows and the residual's width of a document's maps (``linearize``)."""
    m = maps[0]
    n = next(x for x in (m.n1, m.post1, m.n2, m.post2) if x is not None)
    return *n.a.shape, n.a.device


def _run(model, ids: torch.Tensor, embeds=None, block=None, first=None, rules: str = "relp",
         cov_acc=None, half: int = 0):
    """The primal over a document: each layer's map, and the last layer's output ``[T, d]``."""
    from neuron_lens.estimator.transport import SKIP_FIRST, valid_positions

    if rules not in ("relp", "true"):
        raise ValueError(f"rules must be relp or true, not {rules}")
    exact = rules == "true"
    check(model)
    valid_positions(len(ids))
    embed = model.get_input_embeddings()
    dev, dt = embed.weight.device, embed.weight.dtype
    ids = ids[:-1].to(dev)
    T, S = len(ids), SKIP_FIRST if first is None else first
    if S < SKIP_FIRST or S >= T:
        raise ValueError(f"first valid position {S} outside [{SKIP_FIRST}, {T})")
    tp = -(-T // 8) * 8
    # Gemma scales text embeddings by √d in its embedding module; image and audio embeddings come
    # in unscaled, as the model scatters them. Olmicro's pass an RMSNorm (anatomy.embed).
    h = (anatomy.embed(model, ids) if embeds is None else embeds[:-1].to(dev)).float()  # the residual, in fp32
    pos = torch.arange(T, device=dev)[None]
    types = getattr(model.config, "layer_types", None) or ["full_attention"] * len(model.layers)
    rot = getattr(model, "rotary_emb", None)  # None: no RoPE anywhere (Olmo Hybrid's attention layers)
    by_type = rot is not None and "layer_type" in inspect.signature(rot.forward).parameters  # Gemma 4, OLMo 3: per type
    tables = {}
    t_idx = torch.arange(T, device=dev)[:, None]
    s_idx = torch.arange(tp, device=dev)[None]
    causal = torch.full((T, tp), float("-inf"), device=dev).triu(1)  # masks the padding too
    both = None
    if block is not None:
        b = block[:-1].to(dev)
        if b[:S].any():
            raise ValueError(f"the bidirectional block starts before position {S}")
        both = F.pad(b[:, None] & b[None, :], (0, tp - T))
    maps = []
    is_bar = hasattr(model, "readout_router")
    rbs = getattr(model.config, "routing_block_size", 0) if is_bar else 0
    bank = [h] if is_bar else None
    partial = None
    for i, layer in enumerate(model.layers):
        resident(model, i)
        if i + 1 < len(model.layers):
            prefetch(model, i + 1)
        p = anatomy.parts(layer)
        n1, post1, n2, post2 = (anatomy.module(layer, n) for n in (p.n1, p.post1, p.n2, p.post2))
        parallel = p.parallel
        r_attn = r_mlp = None
        opens = closes = False
        a_gain = m_gain = 1.0
        if is_bar:
            opens = (i % rbs) == 0
            closes = ((i + 1) % rbs) == 0
            attn_srcs = bank if opens else [*bank, partial]
            h_a, r_attn = _route_primal(layer.attn_router, attn_srcs, S)
        else:
            h_a = h
        if cov_acc is not None:
            cov_acc.add("in", i, h_a[S:], half, n1 is not None and is_centred(n1))
        x, r1 = _normed(n1, h_a)
        if p.deltanet:
            if exact:
                raise ValueError("true derivatives are not written out for DeltaNet")
            a, mix = _delta_primal(layer.linear_attn, x.to(dt), S)
            if n1 is not None:
                mix = _delta_scores_norm(mix, n1, h_a, r1, S)
        else:
            at = attention(layer)
            key = types[i] if by_type else None
            if key not in tables:
                if rot is None:  # rotating no dims (``_rope``)
                    c_ = s_ = h_a.new_ones(1, T, 0)
                else:
                    c_, s_ = rot(h_a[None], pos, key) if by_type else rot(h_a[None], pos)
                tables[key] = (c_[0, :, None], s_[0, :, None])  # [T, 1, rd]
            window = getattr(at, "sliding_window", None)
            mask = causal
            if window is not None:
                if both is not None:
                    mask = mask.masked_fill(both, 0.0)
                mask = mask.masked_fill(s_idx <= t_idx - window, float("-inf"))
            a, mix = _attention(at, x, *tables[key], mask, S, exact)
            if (mix.wqn is None or mix.sg is not None) and n1 is not None and not exact:
                mix = _scores_norm(mix, n1, h_a, r1, S)
        a_in = a = a.float()
        if post1 is not None:
            a, rp1 = _normed(post1, a_in)
        if is_bar:
            a_gain = layer.attn_gain().float().detach()
            a_scaled = a * a_gain
            partial = a_scaled if opens else (partial + a_scaled)
            h_mid, r_mlp = _route_primal(layer.mlp_router, [*bank, partial], S)
        else:
            h_mid = h if parallel else h + a  # the residual the MLP reads
        if cov_acc is not None:
            cov_acc.add("mid", i, h_mid[S:], half, n2 is not None and is_centred(n2))
        x2, r2 = _normed(n2, h_mid)
        if p.sparse:
            if exact:
                raise ValueError("true derivatives are not written out for sparse MLPs")
            z, mlp = _moe(layer.mlp, x2.to(dt), S)
            if n2 is not None:
                mlp = _moe_scores_norm(mlp, n2, h_mid, r2, S)
        else:
            z, mlp = _dense(layer.mlp, x2, S, exact)
        z_in = z
        if post2 is not None:
            z, rp2 = _normed(post2, z_in)
        scalar = anatomy.module(layer, p.scalar)
        if is_bar:
            m_gain = layer.mlp_gain().float().detach()
            partial = partial + z.float() * m_gain
            if closes:
                bank.append(partial)
                partial = None
            h_out = h_mid
        else:
            h_out = h_mid + z.float()
            if parallel:
                h_out = h_out + a
            if scalar is not None:
                h_out = h_out * scalar
        maps.append(Layer(
            n1=_norm_map(n1, h_a, r1, S, exact), mix=mix,
            post1=None if post1 is None else _norm_map(post1, a_in, rp1, S, exact),
            n2=_norm_map(n2, h_mid, r2, S, exact), mlp=mlp,
            post2=None if post2 is None else _norm_map(post2, z_in, rp2, S, exact),
            s=None if scalar is None else scalar.float().reshape(()), parallel=parallel,
            fp8=bool(getattr(model, "_fp8", False)),
            r_attn=r_attn, r_mlp=r_mlp, opens=opens, closes=closes,
            attn_gain=a_gain, mlp_gain=m_gain))
        h = h_out
    if is_bar:
        final_srcs = bank if partial is None else [*bank, partial]
        h, r_readout = _route_primal(model.readout_router, final_srcs, S)
        maps[-1] = maps[-1]._replace(r_readout=r_readout)
    if cov_acc is not None:
        from neuron_lens.estimator.rules import final_norm
        fn = final_norm(model)
        cov_acc.add("in", len(model.layers), h[S:], half, fn is not None and is_centred(fn))
        cov_acc.sums["n"][half] += T - S
        cov_acc.n_docs[half] += 1
    return maps, h


@torch.no_grad()
def linearize(model, ids: torch.Tensor, embeds: torch.Tensor | None = None, block: torch.Tensor | None = None,
              first: int | None = None, rules: str = "relp", cov_acc=None, half: int = 0) -> list[Layer]:
    """Run the primal over a document and keep each layer's linear map.

    ``embeds`` (``[len(ids), d]``) replaces the token embeddings, for documents with image or
    audio tokens (``media.multimodal_embeds``); ``block`` (``[len(ids)]`` bool) marks one image's
    tokens, which attend to each other both ways in sliding layers, as Gemma 4's vision mask has
    it. The block must lie in the valid positions, so that no earlier position attends to a later
    one that carries a tangent. ``first`` (default ``SKIP_FIRST``) moves the first valid position
    later: rows before it carry no tangent or cotangent (exact when every seed and read is at or
    after it), which saves their work. ``rules="true"`` keeps every norm's and the dense MLP's
    true derivative (audio documents read better so). With ``cov_acc`` (``metric.Sums``), also
    accumulates the residual's full covariance at every norm's input from the same primal pass."""
    was = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")  # the primal at full fp32 (TF32 moved Pythia-1.4B's R-lens by 20%)
    try:
        return _run(model, ids, embeds, block, first, rules, cov_acc=cov_acc, half=half)[0]
    finally:
        torch.set_float32_matmul_precision(was)


@dataclass
class _Offload:
    device: torch.device
    keep: int
    host: dict  # layer → [(parameter or buffer, its pinned host storage)]
    on: int | None = None  # the streamed layer on the GPU now
    stream: torch.cuda.Stream | None = None  # side stream overlapping H2D copies with compute
    prefetched: int | None = None  # next layer prefetched on GPU
    prefetched_ts: list | None = None
    ready: torch.cuda.Event | None = None


def offload(model, device, keep: int):
    """Place a decoder stack loaded on the CPU: everything on ``device`` except layers ``keep..``,
    which stay in pinned host memory and move to the GPU one at a time (``resident``, overlapped via
    ``prefetch`` on a side CUDA stream). For a model whose weights don't fit on one GPU beside a
    fit's working set (Qwen3-32B: 62 GB of layers, and about 45 GB of sums and tangents). The maps
    hold the layers' parameters, whose storage moves under them, so every pass calls ``resident``
    before it uses a layer: the primal (``_run``), and the fits' sweeps, which take each layer once
    per document (layer-major, ``transport``); a streamed layer crosses to the GPU twice a document.
    Returns the stack."""
    dev = torch.device(device)
    for child in model.children():
        if child is not model.layers:
            child.to(dev)
    host = {}
    for i, layer in enumerate(model.layers):
        if i < keep:
            layer.to(dev)
            continue
        ts = [*layer.parameters(), *layer.buffers()]
        if dev.type == "cuda":
            for t in ts:
                t.data = t.data.pin_memory()
        host[i] = [(t, t.data) for t in ts]
    stream = torch.cuda.Stream(dev) if dev.type == "cuda" else None
    model._offload = _Offload(dev, keep, host, stream=stream)
    return model


def prefetch(model, i: int) -> None:
    """Copy offloaded layer ``i`` onto the GPU asynchronously on the offload copy stream so it
    overlaps with the current layer's compute."""
    o = getattr(model, "_offload", None)
    if o is None or o.stream is None or i < o.keep or i not in o.host or o.on == i or o.prefetched == i:
        return
    if o.prefetched is not None:
        o.prefetched = o.prefetched_ts = o.ready = None
    ev = torch.cuda.Event()
    o.stream.wait_stream(torch.cuda.current_stream(o.device))
    with torch.cuda.stream(o.stream):
        ts = [h.to(o.device, non_blocking=True) for _, h in o.host[i]]
        ev.record(o.stream)
    o.prefetched, o.prefetched_ts, o.ready = i, ts, ev


def resident(model, i: int) -> None:
    """Layer ``i`` on the GPU, if the stack is offloaded (``offload``); the streamed layer before it
    goes back to host memory. Consumes a ``prefetch`` when available."""
    o = getattr(model, "_offload", None)
    if o is None or i < o.keep or o.on == i:
        return
    if o.on is not None:
        la = getattr(model.layers[o.on], "linear_attn", None)
        if la is not None and hasattr(la, "_qkv_cat_cache"):
            delattr(la, "_qkv_cat_cache")
        for t, h in o.host[o.on]:
            t.data = h
    if o.prefetched == i:
        cur = torch.cuda.current_stream(o.device)
        cur.wait_event(o.ready)
        for (t, _), g in zip(o.host[i], o.prefetched_ts):
            g.record_stream(cur)
            t.data = g
        o.prefetched = o.prefetched_ts = o.ready = None
    else:
        o.prefetched = o.prefetched_ts = o.ready = None
        for t, h in o.host[i]:
            t.data = h.to(o.device, non_blocking=True)
    o.on = i


# ------------------------------------------------------------------------------- attention


def _fp8_scale(w: torch.Tensor) -> torch.Tensor:
    """Cached per-tensor FP8 scale ``amax / 448`` on a frozen weight tensor (avoids re-reading HBM every doc)."""
    s = getattr(w, "_fp8_scale", None)
    if s is None or s.device != w.device:
        s = w.abs().amax().float().clamp_min(1e-12) / 448.0
        w._fp8_scale = s
    return s


def quantize_mix_fp8(m: Layer, seed: torch.Tensor, *, vjp: bool = False) -> dict:
    """A layer's mixer projections as stochastic-rounded FP8 (``kernels.sr_fp8``), once per layer and document: the
    weights for ``mix_jvp`` or, transposed, for ``mix_vjp``."""
    mix = m.mix
    if isinstance(mix, DeltaNet):
        names = ("w_qkv", "w_z", "w_out")
    else:
        names = ("wo",) + (("wqkv",) if mix.wqkv is not None else ("wq", "wk") + (("wv",) if mix.wv is not None else ()))
    out = {}
    for n in names:
        w = getattr(mix, n)
        sc = _fp8_scale(w)
        out[n + "_t" if vjp else n] = kernels.sr_fp8(w.T if vjp else w, seed, scale=sc)
    return out


def mix_jvp(m: Layer, X: torch.Tensor, fp8_w: dict | None = None, seed: torch.Tensor | None = None) -> torch.Tensor:
    """Push tangents ``X`` (``[b, N, d]``, fp32) through a layer's mixer (``n1``, mixer, ``post1``)."""
    dt = _dtype(m)
    rescale = dt == torch.float16
    xn = _nj(m.n1, X)
    c = (m.mix.rx * X).mean(-1, keepdim=True) if m.mix.rx is not None else None
    fn = _attn_jvp if isinstance(m.mix, Attention) else _delta_jvp
    if rescale:
        sc = xn.abs().amax(dim=(1, 2), keepdim=True)
        if c is not None:
            sc = torch.maximum(sc, c.abs().amax(dim=(1, 2), keepdim=True))
        sc = sc.clamp_min(1e-30)
        a = fn(m.mix, (xn / sc).to(dt), fp8_w, seed, c=None if c is None else c / sc) * sc
    else:
        a = fn(m.mix, xn.to(dt), fp8_w, seed, c=c)
    return a if m.post1 is None else _nj(m.post1, a)


def mix_vjp(m: Layer, G: torch.Tensor, fp8_w: dict | None = None, seed: torch.Tensor | None = None) -> torch.Tensor:
    """Pull cotangents ``G`` (``[b, N, d]``, fp32) back through a layer's mixer (``post1``, mixer, ``n1``)."""
    rescale = _dtype(m) == torch.float16
    g = G if m.post1 is None else _nt(m.post1, G)
    fn = _attn_vjp if isinstance(m.mix, Attention) else _delta_vjp
    if rescale:
        sc = g.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-30)
        gx, e = fn(m.mix, g / sc, fp8_w, seed, split_rx=True)
        gx = gx * sc
        if e is not None:
            e = e * sc
    else:
        gx, e = fn(m.mix, g, fp8_w, seed, split_rx=True)
    if e is None:
        return _nt(m.n1, gx)
    return _nt(m.n1, gx) + e * m.mix.rx / m.mix.rx.shape[-1]


def moe_jvp_layer(m: Layer, X: torch.Tensor) -> torch.Tensor:
    """Push tangents ``X`` (``[b, N, d]``, fp32) through an MoE layer's MLP (``n2``, MoE, ``post2``)."""
    dt = _dtype(m)
    rescale = dt == torch.float16
    xm = _nj(m.n2, X)
    if m.mlp.rx is not None:
        xm = torch.cat((xm, (m.mlp.rx * X).mean(-1, keepdim=True)), -1)
    z = _scaled(lambda x: _moe_jvp(m.mlp, x), xm, dt, rescale=rescale)
    return z if m.post2 is None else _nj(m.post2, z)


def moe_vjp_layer(m: Layer, G: torch.Tensor) -> torch.Tensor:
    """Pull cotangents ``G`` (``[b, N, d]``, fp32) back through an MoE layer's MLP (``post2``, MoE, ``n2``)."""
    rescale = _dtype(m) == torch.float16
    gz = G if m.post2 is None else _nt(m.post2, G)
    gm = _scaled(lambda x: _moe_vjp(m.mlp, x), gz, rescale=rescale)
    if m.mlp.rx is not None:
        return _nt(m.n2, gm[..., :-1]) + gm[..., -1:] * m.mlp.rx / m.mlp.rx.shape[-1]
    return _nt(m.n2, gm)


def jvp(m: Layer, X: torch.Tensor):
    """Push tangents ``X`` (``[b, N, d]``, fp32) at a layer's input through its map; return
    them at its output and at the MLP's input (``mid``: the layer's input in a parallel block)."""
    dt = _dtype(m)
    rescale = dt == torch.float16
    a = mix_jvp(m, X)
    mid = X if m.parallel else X + a
    xm = _nj(m.n2, mid)
    if isinstance(m.mlp, MoE) and m.mlp.rx is not None:  # x · dx / d for the router and shared gate
        xm = torch.cat((xm, (m.mlp.rx * mid).mean(-1, keepdim=True)), -1)
    z = _scaled(lambda x: _moe_jvp(m.mlp, x) if isinstance(m.mlp, MoE) else _mlp_jvp(m.mlp, x),
                xm, dt, rescale=rescale)
    out = mid + (z if m.post2 is None else _nj(m.post2, z))
    if m.parallel:
        out = out + a
    return (out if m.s is None else out * m.s), mid


def vjp(m: Layer, G: torch.Tensor, mid_seed: torch.Tensor | None = None, row_w: torch.Tensor | None = None):
    """Pull cotangents ``G`` (``[b, N, d]``, fp32) at a layer's output back through its map;
    return them at its input, and their means over positions at the MLP's input (``mid``) and
    at the layer's input (weighted by ``row_w``, ``[N]`` summing to 1, if given). ``mid_seed``
    (``[b, N, d]``) joins the cotangents at the MLP's input (in a parallel block, the layer's input)."""
    rescale = _dtype(m) == torch.float16
    mean = lambda t: t.mean(1) if row_w is None else (t * row_w[:, None]).sum(1)
    if m.s is not None:
        G = G * m.s
    gz = G if m.post2 is None else _nt(m.post2, G)
    gm = _scaled(lambda x: _moe_vjp(m.mlp, x) if isinstance(m.mlp, MoE) else _mlp_vjp(m.mlp, x),
                 gz, rescale=rescale)
    if isinstance(m.mlp, MoE) and m.mlp.rx is not None:
        gm = _nt(m.n2, gm[..., :-1]) + gm[..., -1:] * m.mlp.rx / m.mlp.rx.shape[-1]
    else:
        gm = _nt(m.n2, gm)
    if m.parallel:  # both sublayers read the layer's input, from the output's cotangents
        G = G + gm + mix_vjp(m, G)
        if mid_seed is not None:
            G = G + mid_seed
        est = mean(G)
        return G, est, est
    G = G + gm
    if mid_seed is not None:
        G = G + mid_seed
    mid = mean(G)
    G = G + mix_vjp(m, G)
    return G, mid, mean(G)
