"""Residual-stream decomposition core: ``Stream``, ``split``, ``Held`` and ranking/column helpers."""
import inspect
from collections.abc import Callable, Iterable

import pyarrow.parquet as pq
import torch
from relp import layers as _relp_layers
from relp.adapters import attention_to_spec, norm_to_spec
from relp.layers.attention import _attention_primal
from relp.layers.norms import _normed_spec
from relp.rules import attention as _attention_mod, is_centred, mlp_act, norm_eps, norm_weight

from neuron_lens import device as dev_util
from neuron_lens.models import anatomy, experts, geometry, projections
from neuron_lens.units import ov as ov_neurons
from neuron_lens.data.catalog import MODEL, TOP, neuron_table

RANK = 256  # candidates kept per firing for driven-by
RANK_WITH = 1024  # ... and for fires-with, where a source shared by several firings needs to survive each
FIRE = 1 / 4  # of act_top: the acts tables' rate threshold
PIECE = 2**26  # entries in one [firings, M·f] table at a time: Qwen3-14B's late layers made 2 GB ones a batch
ROWS = 2**27  # entries in one [rows, f] table of OVSources.split_rows at a time: Qwen3.5-35B-A3B's f = 131,584 made 10 GB
# ones at a document dense in firings (a batch of 16 documents is ~800 rows, one piece; each piece reads the writes again)
CHANNELS = ("v", "q", "k")  # a head's inputs: value, query, key
SHARES = ("emb", "mlp", "const")  # the source kinds with a share column of their own (heads have theirs and a list)


def _down(lay):
    return anatomy.module(lay, anatomy.parts(lay).down)


def _input_norm(lay):
    """The heads' input norm, or ``None`` where they read the residual itself (OLMo 2 and 3)."""
    return anatomy.module(lay, anatomy.parts(lay).n1)


def _normed(norm, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply an optional norm module in fp32 using ``relp``'s norm spec."""
    return _normed_spec(norm_to_spec(norm), x, torch.float32)


def attention_map(model, i: int, x: torch.Tensor) -> _relp_layers.Attention:
    """Layer ``i``'s attention over a whole document, ``x`` ``[T, d]`` its normalized input, every position a
    query: for reading what a head did at one position (``HeadSources``)."""
    T, dev, at = x.shape[0], x.device, _attention_mod(model.layers[i])
    spec = attention_to_spec(at, config=getattr(model, "config", None))
    tp = -(-T // 8) * 8
    mask = torch.full((T, tp), float("-inf"), device=dev).triu(1)
    if spec.sliding_window is not None:
        mask = mask.masked_fill(
            torch.arange(tp, device=dev)[None] <= torch.arange(T, device=dev)[:, None] - spec.sliding_window,
            float("-inf"),
        )
    rot = getattr(model, "rotary_emb", None)
    if rot is None:
        c = s = x.new_ones(1, T, 0)
    else:
        typed = "layer_type" in inspect.signature(rot.forward).parameters
        c, s = rot(x[None], torch.arange(T, device=dev)[None], *((model.config.layer_types[i],) if typed else ()))
    return _attention_primal(spec, x.unsqueeze(0), c[0, :, None], s[0, :, None], mask[None, None], 0, False)[1]


def mixer_parts(lay) -> tuple:
    """The modules a head's or an OV neuron's reads at layer ``lay`` use: its mixer and input norm."""
    return anatomy.module(lay, anatomy.parts(lay).mixer), _input_norm(lay)


def _per_head(w: torch.Tensor | None, r: torch.Tensor | None, head: int, pos, hd: int):
    """A q/k norm's scale (``[hd]``) and rsqrt (at ``pos``) for one head: per head (``r`` ``[T, H, 1]``), or OLMo's over the
    whole projection (``w`` ``[H·hd]``, ``r`` ``[T, 1]``, one rsqrt a position for every head)."""
    scale = 1.0 if w is None else (w if w.numel() == hd else w.view(-1, hd)[head])
    rs = 1.0 if r is None else (r[pos, 0] if r.dim() == 2 else r[pos, head, 0])
    return scale, rs


def _bias(mod, d: int, dev) -> torch.Tensor:
    return torch.zeros(d, device=dev) if mod is None or mod.bias is None else mod.bias.to(dev, torch.float32)  # (a sparse MLP: none)


def joined(parts: list[torch.Tensor]) -> torch.Tensor:
    """``parts`` side by side, ``[d, Σ cols]``. A part that is the model's own weight (fp32, no norm folded in: Qwen3's
    ``o_proj`` and ``down_proj``) becomes a view of the result, so the stack isn't held twice: Qwen3-14B's fp32
    weights (59 GB) and a second copy of its writes (18.5 GB) don't fit an 80 GB GPU beside a pass."""
    whole = torch.empty(parts[0].shape[0], sum(p.shape[1] for p in parts), dtype=parts[0].dtype, device=parts[0].device)
    start = 0
    for p in parts:
        end = start + p.shape[1]
        whole[:, start:end] = p
        if isinstance(p, torch.nn.Parameter):
            p.data = whole[:, start:end]
        start = end
    return whole


def _cast_matmul(r: torch.Tensor, raw: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Compute ``r @ raw[:, start:end].float()`` in column chunks bounded to ~128 MiB of fp32 scratch."""
    cols = end - start
    if cols <= 0:
        return r.new_empty(*r.shape[:-1], 0)
    step = max(1, (32 * 2**20) // max(1, raw.shape[0]))
    if cols <= step:
        return times(r, raw[:, start:end].float())
    out = r.new_empty(*r.shape[:-1], cols)
    for s in range(start, end, step):
        e = min(s + step, end)
        out[..., s - start:e - start] = times(r, raw[:, s:e].float())
    return out


class _CastMatrix:
    """Half-stored ``[d, C]`` matrix that upcasts slices to fp32 on demand (keeps ``Stream.all_heads`` half-sized
    on ``cast=True`` stacks while preserving fp32 math for every caller)."""

    def __init__(self, raw: torch.Tensor):
        self._raw = raw

    @property
    def shape(self):
        return self._raw.shape

    @property
    def ndim(self) -> int:
        return self._raw.ndim

    @property
    def device(self) -> torch.device:
        return self._raw.device

    @property
    def dtype(self) -> torch.dtype:
        return torch.float32

    def numel(self) -> int:
        return self._raw.numel()

    def size(self, *args):
        return self._raw.size(*args)

    def __getitem__(self, key) -> torch.Tensor:
        return self._raw[key].float()

    def __rmatmul__(self, other: torch.Tensor) -> torch.Tensor:
        return _cast_matmul(other, self._raw, 0, self._raw.shape[1])

    def float(self) -> torch.Tensor:
        return self._raw.float()

    @property
    def T(self) -> torch.Tensor:
        return self._raw.T.float()


class _CompactCap(dict):
    """``cap`` dict storing large per-layer activations (``x``, ``y``, ``z``, ``a``) in half precision (and optionally
    offloading ``a`` to reusable pinned host buffers on CUDA), materializing one layer at a time to fp32 on ``dev``
    when read with a bounded GPU read-cache for ``a``."""

    def __init__(self, dev, *, dtype: torch.dtype | None = None, offload_a: bool = False,
                 max_a_cache_bytes: int = 512 * 2**20):
        super().__init__()
        dev_t = torch.device(dev)
        if dev_t.type == "cuda" and dev_t.index is None and torch.cuda.is_available():
            dev_t = torch.device("cuda", torch.cuda.current_device())
        self._dev = dev_t
        self._dtype = dtype
        self._offload_a = offload_a
        self._max_a_cache_bytes = max_a_cache_bytes
        self._y_cache: tuple[object, torch.Tensor] | None = None
        self._pinned_a: dict[int, torch.Tensor] = {}
        self._a_cache: dict[object, torch.Tensor] = {}
        self._a_cache_bytes: int = 0

    def _evict_a_key(self, key) -> None:
        old = self._a_cache.pop(key, None)
        if old is not None:
            self._a_cache_bytes -= old.numel() * old.element_size()

    def __setitem__(self, key, val):
        if isinstance(key, tuple) and torch.is_tensor(val):
            kind = key[0]
            if kind == "a" and self._offload_a:
                dt = self._dtype or val.dtype
                src = val.to(dtype=dt)
                if self._dev.type == "cuda" and torch.cuda.is_available():
                    l = key[1]
                    n_el = src.numel()
                    raw = self._pinned_a.get(l)
                    if raw is None or raw.dtype != dt or raw.numel() < n_el:
                        raw = torch.empty(n_el, dtype=dt, pin_memory=True)
                        self._pinned_a[l] = raw
                    buf = raw[:n_el].view(src.shape)
                    buf.copy_(src, non_blocking=(src.device.type == "cuda"))
                    val = buf
                else:
                    val = src.cpu()
            elif kind in ("x", "y", "z", "a") and self._dtype is not None:
                val = val.to(dtype=self._dtype)
        if self._y_cache is not None and self._y_cache[0] == key:
            self._y_cache = None
        self._evict_a_key(key)
        super().__setitem__(key, val)

    def __getitem__(self, key):
        if self._y_cache is not None and self._y_cache[0] == key:
            return self._y_cache[1]
        if key in self._a_cache:
            val = self._a_cache.pop(key)
            self._a_cache[key] = val
            return val
        val = super().__getitem__(key)
        if isinstance(key, tuple) and key[0] in ("x", "y", "z", "a") and torch.is_tensor(val):
            if val.device != self._dev:
                val = val.to(device=self._dev, non_blocking=True)
            if val.dtype != torch.float32:
                val = val.float()
            if key[0] in ("x", "y"):
                self._y_cache = (key, val)
            elif key[0] == "a" and self._max_a_cache_bytes > 0:
                nbytes = val.numel() * val.element_size()
                if nbytes <= self._max_a_cache_bytes:
                    while self._a_cache and self._a_cache_bytes + nbytes > self._max_a_cache_bytes:
                        old_k = next(iter(self._a_cache))
                        old_v = self._a_cache.pop(old_k)
                        self._a_cache_bytes -= old_v.numel() * old_v.element_size()
                    self._a_cache[key] = val
                    self._a_cache_bytes += nbytes
        return val

    def get(self, key, default=None):
        return self[key] if key in self else default

    def pop(self, key, *default):
        if self._y_cache is not None and self._y_cache[0] == key:
            self._y_cache = None
        self._evict_a_key(key)
        return super().pop(key, *default)

    def clear(self):
        self._y_cache = None
        self._a_cache.clear()
        self._a_cache_bytes = 0
        super().clear()


def make_cap(flow: "Stream", dev, batch_docs: int, max_t: int, n_y_layers: int, upto: int) -> dict:
    """Create a ``cap`` dict for ``run_fused`` / ``HeadSources.run`` / ``Sources``: plain ``dict`` when small, or
    ``_CompactCap`` storing ``x``/``y``/``z``/``a`` in half precision (and offloading ``a`` to CPU when VRAM is tight)
    when large."""
    dev_t = torch.device(dev)
    if dev_t.type == "cuda" and dev_t.index is None and torch.cuda.is_available():
        dev_t = torch.device("cuda", torch.cuda.current_device())
    d = flow.all_heads.shape[0]
    z_cols = flow.head_end[upto - 1] if upto > 0 else 0
    a_cols = 0 if (flow.sparse or upto <= 0) else upto * flow.f
    y_cols = n_y_layers * d
    total_elems = (y_cols + z_cols + a_cols) * batch_docs * max_t
    fp32_bytes = 4 * total_elems
    bf16_bytes = 2 * total_elems
    use_compact = flow.cast or (dev_t.type in ("cuda", "mps") and fp32_bytes > 4 * 2**30)
    if not use_compact:
        return {}
    compact_dt = flow._heads_raw.dtype if flow.cast else torch.bfloat16
    offload_a = False
    if (not flow.sparse) and dev_t.type == "cuda":
        if (total_mem := dev_util.total_memory(dev_t)) is not None:
            avail = max(0, total_mem - torch.cuda.memory_allocated(dev_t))
            if bf16_bytes > int(avail * 0.35):
                offload_a = True
        elif bf16_bytes > 6 * 2**30:
            offload_a = True
    return _CompactCap(dev_t, dtype=compact_dt, offload_a=offload_a)


class Stream:
    """A decoder stack's residual as a sum of writes, for any model ``geometry``/``projections`` covers."""

    def __init__(self, stack):
        self.layers, self.embed = stack.layers, stack.get_input_embeddings()
        self.input = anatomy.residual_input(stack)  # its output is the residual's first term (Olmicro: the embedding norm)
        geo = geometry.layout(MODEL)
        self.n_heads = geometry.max_heads(MODEL)  # heads on the grid: head h of layer l is l · n_heads + h
        first = stack.layers[0]
        self.parallel = anatomy.parts(first).parallel
        self.centred = any(is_centred(anatomy.module(first, n)) for n in anatomy.parts(first).norms)
        dev = self.embed.weight.device
        self.cast = getattr(stack, "_fp32_cast", None) is not None
        self.ov_bases = {l: ov_neurons.basis(MODEL, l, dev) for l in range(len(self.layers)) if ov_neurons.fitted(MODEL, l)}
        first_out = anatomy.module(first, anatomy.parts(first).out).weight
        d = first_out.shape[0]
        head_cols = [
            int(self.ov_bases[l]["A"].shape[0] * self.ov_bases[l]["A"].shape[2]) if l in self.ov_bases
            else int(anatomy.module(lay, anatomy.parts(lay).out).weight.shape[1])
            for l, lay in enumerate(self.layers)
        ]
        head_dtype = (first_out.dtype if first_out.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16) if self.cast else torch.float32
        # Pre-allocate once and fill one layer at a time to avoid a 2x peak allocation (10 GiB + 10 GiB on 32B).
        raw_heads = torch.empty(d, sum(head_cols), dtype=head_dtype, device=dev)
        ov_mu_bias, self.ov_mu_post1 = {}, {}
        start = 0
        for l, lay in enumerate(self.layers):
            end = start + head_cols[l]
            w = projections.head_write(lay).to(dev)
            if l in self.ov_bases:
                b = self.ov_bases[l]
                Wo = w.view(d, geo[l].q_heads, geo[l].head_dim)
                mu_v = torch.einsum("dhc,hc->d", Wo, b["mu"])
                if anatomy.parts(lay).post1 is not None:
                    self.ov_mu_post1[l] = mu_v  # scaled per-position by cap["attn", l]
                else:
                    ov_mu_bias[l] = mu_v
                w = torch.einsum("dhc,hck->dhk", Wo, b["A"]).reshape(d, -1)
            if self.cast:
                raw_heads[:, start:end] = w.to(head_dtype)
            else:
                raw_heads[:, start:end] = w
                if isinstance(w, torch.nn.Parameter):
                    w.data = raw_heads[:, start:end]
            del w
            start = end
        self._heads_raw = raw_heads
        self.all_heads = _CastMatrix(raw_heads) if self.cast else raw_heads  # a layer's sources are a prefix of these
        self.f = experts.stack_width(stack)  # a sparse layer's: its experts' neurons side by side, then its shared expert's
        # a sparse stack's writes stay its experts' own weights (Qwen3.5-35B-A3B's side by side would be 43 GB), and a
        # half-stored cast stack avoids a second full fp32 copy: its reads are made a layer at a time (neuron_reads)
        self.sparse = any(experts.sparse(lay) for lay in self.layers)
        self.all_neurons = None if (self.sparse or self.cast) else joined([projections.mlp_write(lay) for lay in self.layers])  # [d, L·f]
        self.neurons = None if self.all_neurons is None else self.all_neurons.split(self.f, 1)  # per layer, views of it
        self.rows = {}  # a sparse layer's gate and up rows (experts.layer_rows), by layer
        self.head_end = torch.tensor(head_cols).cumsum(0).tolist()  # layer l's heads end at this column
        self.head_of = torch.cat([l * self.n_heads + torch.arange(c, device=dev) // geo[l].head_dim
                                  for l, c in enumerate(head_cols)])  # the head each column of all_heads belongs to
        # gated or fitted synthetic-OV layers' columns are OV neurons (neuron_lens.ov_neurons): their + poles' ids on
        # the grid, layer · 2W + n, W the widest OV layer's width
        self.ov_width = W = ov_neurons.width(MODEL)
        ov_layers = ov_neurons.layers(MODEL)
        for l in ov_layers:
            if head_cols[l] != ov_neurons.width(MODEL, l):
                raise ValueError(f"{MODEL}: L{l}'s output projection isn't {ov_neurons.width(MODEL, l)} units wide")
        starts, none = [0, *self.head_end[:-1]], [torch.zeros(0, dtype=torch.long)]
        self.ov_cols = torch.cat([starts[l] + torch.arange(head_cols[l]) for l in ov_layers] or none).to(dev)
        self.ov_ids = torch.cat([l * 2 * W + torch.arange(head_cols[l]) for l in ov_layers] or none).to(dev)
        self.scalars = torch.tensor([projections.layer_scale(lay) for lay in self.layers], device=dev)
        self.bar = hasattr(stack, "readout_router")
        self.rbs = int(getattr(stack.config, "routing_block_size", 0)) if self.bar else 0
        self.attn_gains = torch.tensor([float(lay.attn_gain()) for lay in self.layers], device=dev) if self.bar else None
        self.mlp_gains = torch.tensor([float(lay.mlp_gain()) for lay in self.layers], device=dev) if self.bar else None
        # the residual's constant (its writes' biases + fitted OV basis means) entering each layer, and each MLP's input
        ab = [_bias(anatomy.module(lay, anatomy.parts(lay).out), d, dev) + ov_mu_bias.get(l, 0) for l, lay in enumerate(self.layers)]
        cin = [torch.zeros(d, device=dev)]
        for l, lay in enumerate(self.layers):
            cin.append((cin[-1] + ab[l] + _bias(_down(lay), d, dev)) * self.scalars[l])
        self.bias_in = torch.stack(cin)  # [L + 1, d]
        self.bias_mid = torch.stack([cin[l] + (0 if self.parallel else ab[l]) for l in range(len(self.layers))])

    def bar_slot(self, l: int) -> int:
        """BAR router source slot index for sublayer writes from layer ``l`` (slot 0 is ``emb``)."""
        return 1 + (l // self.rbs)

    def ov_top(self, pos: torch.Tensor, neg: torch.Tensor, C: int, k: int = RANK) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Per row, the ``k`` OV neuron poles with the largest parts: ``(ids, parts)`` ``[N, k]``, from ``pos``, ``neg``
        ``[N, C]`` (each column's part where its activation is positive, negative) over ``all_heads``' first ``C`` columns;
        a pole's id is ``layer · 2W + n``, ``+ W`` for its ``−`` pole (``ov_neurons.width``). ``None`` where no gated
        layer is among them."""
        K = int(torch.searchsorted(self.ov_cols, C))
        if not K:
            return None
        cols, ids = self.ov_cols[:K], self.ov_ids[:K]
        vals = torch.cat([pos[:, cols], neg[:, cols]], 1)
        top = vals.abs().topk(min(k, 2 * K), dim=1).indices
        return torch.cat([ids, ids + self.ov_width])[top], vals.gather(1, top)

    def hooks(self, cap: dict, at: Callable, upto: int | None = None, need_x: bool = True,
              x_layers: Iterable[int] | None = None) -> list:
        """Forward hooks filling ``cap`` during a pass, each value at the positions ``at`` picks from a
        ``[B, T, ...]`` tensor: ``"emb"``; per layer, ``("z", l)`` the heads' pre-``o_proj`` outputs, ``("x", l)`` the
        residual entering the MLP's norm (skipped when ``need_x=False``, or limited to ``x_layers`` when given),
        ``("a", l)`` the activations and, where a norm follows, ``("attn", l)`` and ``("mlp", l)`` its scale.
        ``upto``: stop at that layer's MLP input (or mixer input when ``need_x=False``)."""
        def store(key):
            return lambda mod, a: cap.__setitem__(key, at(a[0]).float())

        def store_ov(l):
            b = self.ov_bases[l]
            return lambda mod, a: cap.__setitem__(("z", l), ov_neurons.project(b, at(a[0])))

        def scale(key, of):
            def hook(mod, a, o):
                v = of(o[0] if isinstance(o, tuple) else o)
                if v is not None:
                    cap[key] = at(v)
            return hook
        out = [self.input.register_forward_hook(lambda mod, a, o: cap.__setitem__("emb", at(o).float()))]
        end = len(self.layers) if upto is None else upto + 1
        x_set = None if x_layers is None else set(x_layers)
        for l, lay in enumerate(self.layers[:end]):
            want_x = need_x and (x_set is None or l in x_set)
            if self.bar:
                if getattr(lay, "attn_router", None) is not None and not need_x:
                    out.append(lay.attn_router.register_forward_hook(
                        lambda mod, a, o, l=l: cap.__setitem__(("rw_a", l), at(o[1].permute(1, 2, 0)).float())))
                if getattr(lay, "mlp_router", None) is not None and want_x:
                    out.append(lay.mlp_router.register_forward_hook(
                        lambda mod, a, o, l=l: cap.__setitem__(("rw_m", l), at(o[1].permute(1, 2, 0)).float())))
            if l < end - 1 or need_x or upto is None:
                out.append(anatomy.module(lay, anatomy.parts(lay).out).register_forward_pre_hook(
                    store_ov(l) if l in self.ov_bases else store(("z", l))))
                out.append(anatomy.module(lay, anatomy.parts(lay).mixer).register_forward_hook(  # (attention or a DeltaNet)
                    scale(("attn", l), lambda o, lay=lay: projections.attn_scale(lay, o))))
            if want_x:
                out.append(projections.mid_point(lay).register_forward_pre_hook(store(("x", l))))
            if l != upto and experts.sparse(lay):  # the activations at the picked positions alone (experts.Picked)
                out += self._sparse_hook(cap, at, l, lay)
                out.append(lay.mlp.register_forward_hook(scale(("mlp", l), lambda o, lay=lay: projections.mlp_scale(lay, o))))
            elif l != upto:
                out.append(_down(lay).register_forward_pre_hook(store(("a", l))))
                out.append(lay.mlp.register_forward_hook(scale(("mlp", l), lambda o, lay=lay: projections.mlp_scale(lay, o))))
        return out

    def _sparse_dtype(self, cap: dict, lay) -> torch.dtype:
        if self.cast:
            return self._heads_raw.dtype
        if isinstance(cap, _CompactCap) and cap._dtype is not None:
            return cap._dtype
        w_dt = lay.mlp.experts.gate_up_proj.dtype
        return w_dt if w_dt in (torch.bfloat16, torch.float16) else torch.float32

    def _sparse_hook(self, cap: dict, at: Callable, l: int, lay) -> list:
        picked = {}
        dt = self._sparse_dtype(cap, lay)

        def rows(shape):  # the rows of the positions ``at`` picks, in its order
            idx = at(torch.arange(shape.numel(), device=self.all_heads.device).view(shape)).flatten()
            picked["rows"] = idx
            mask = torch.zeros(shape.numel(), dtype=torch.bool, device=idx.device)
            mask[idx] = True
            return mask
        return experts.Tap(
            lay.mlp,
            lambda r: cap.__setitem__(("a", l), experts.Picked(r, picked["rows"], dtype=dt)),
            rows,
            compact=True,
        ).hooks

    def layer_write(self, l: int, device) -> torch.Tensor:
        """``[d, f]`` fp32 write matrix of dense layer ``l`` on ``device`` (matches ``projections.mlp_write``, without
        ``layer_scale`` which callers apply via ``scalars[l:M].prod()``; moves raw weights before fp32 upcast)."""
        if self.neurons is not None:
            return self.neurons[l]
        lay = self.layers[l]
        p = anatomy.parts(lay)
        w = anatomy.module(lay, p.down).weight.to(device, torch.float32, non_blocking=True)
        if geometry.centred(MODEL):
            w = w - w.mean(0, keepdim=True)
        if p.post2 is not None:
            w = w * norm_weight(anatomy.module(lay, p.post2)).to(device, torch.float32, non_blocking=True)[:, None]
        return w

    def layer_reads(self, r: torch.Tensor, l: int, write: torch.Tensor | None = None) -> torch.Tensor:
        """``[n, f]``: read rows ``r`` ``[n, d]`` against layer ``l``'s neurons' writes."""
        if self.sparse:
            return experts.layer_write_reads(self.layers[l], r)
        if write is not None:
            return times(r, write)
        if self.neurons is not None:
            return times(r, self.neurons[l])
        return times(r, self.layer_write(l, r.device))

    def head_reads(self, r: torch.Tensor, end: int, start: int = 0) -> torch.Tensor:
        """``[N, end - start]`` fp32 product ``r @ all_heads[:, start:end]``, chunking the fp32 upcast on ``cast`` stacks."""
        if self.cast:
            return _cast_matmul(r, self._heads_raw, start, end)
        return times(r, self.all_heads[:, start:end])

    def neuron_reads(self, r: torch.Tensor, M: int) -> torch.Tensor:
        """``[n, M·f]``: read rows ``r`` against the writes of every neuron of layers ``< M``."""
        if self.all_neurons is not None:
            return times(r, self.all_neurons[:, :M * self.f])
        return torch.cat([self.layer_reads(r, l) for l in range(M)], 1) if M else r[:, :0]

    def read_rows(self, lay, l: int, neuron: torch.Tensor, gamma) -> tuple:
        """The gate and up rows of ``neuron`` times the MLP input norm's scale ``gamma``, and the gate's bias."""
        p = anatomy.parts(lay)
        if p.sparse:
            if l not in self.rows:
                self.rows[l] = experts.layer_rows(lay)
            return self.rows[l]["gate"][neuron] * gamma, self.rows[l]["up"][neuron] * gamma, None
        gp, up = anatomy.module(lay, p.gate), anatomy.module(lay, p.up)
        idx = neuron.to(gp.weight.device)
        g = gp.weight[idx].to(neuron.device, torch.float32) * gamma
        u = None if up is None else up.weight[idx].to(neuron.device, torch.float32) * gamma
        return g, u, gp

    def mlp_input(self, cap: dict, M: int, u: torch.Tensor) -> tuple:
        """At the positions ``u`` (indices into ``cap``'s): the residual entering layer ``M``'s MLP norm ``x`` ``[N, d]``,
        the norm's scale ``inv`` ``[N, 1]`` (centred, where the norm centres) and its weight ``gamma``."""
        norm = projections.mid_norm(self.layers[M])  # no norm: the MLP reads the residual itself (OLMo)
        x = cap["x", M][u]
        xc = x - x.mean(-1, keepdim=True) if self.centred else x
        inv = torch.ones_like(x[:, :1]) if norm is None else torch.rsqrt(xc.pow(2).mean(-1) + norm_eps(norm))[:, None]
        return x, inv, 1.0 if norm is None else norm_weight(norm).to(x.device, torch.float32)

    def read_parts(self, cap: dict, M: int, u: torch.Tensor, r_eff: torch.Tensor, own: torch.Tensor) -> dict:
        """Read rows ``r_eff`` ``[N, d]`` of the residual entering layer ``M``'s MLP at the positions ``u`` (the norm's
        scale in them), split over the sources no MLP neuron is: ``emb``, ``const`` (the residual's constant, plus ``own``
        ``[N]``, the read's own), ``heads`` ``[N, nh·H]`` and ``ov`` (``ov_pick``), with ``r_eff``."""
        nh = M + (not self.parallel)  # the layers whose heads write the MLP's input
        end = self.head_end[nh - 1] if nh else 0
        w_m = cap["rw_m", M][u] if self.bar else None

        def reaching(key: str, scale: str, l: int) -> torch.Tensor:
            v = cap[key, l][u]
            if self.bar:
                g = self.attn_gains[l] if key == "z" else self.mlp_gains[l]
                v = v * (w_m[:, self.bar_slot(l)] * g)[:, None]
            else:
                sc = self.scalars[l:M].prod()
                if sc != 1.0:
                    v = v * sc
            return v * cap[scale, l][u][:, None] if (scale, l) in cap else v

        z = torch.cat([reaching("z", "attn", l) for l in range(nh)], 1) if nh else r_eff[:, :0]
        emb_v = cap["emb"][u] * (w_m[:, 0:1] if self.bar else self.scalars[:M].prod())
        each = self.head_reads(r_eff, end) * z
        heads = torch.zeros(len(r_eff), nh * self.n_heads, device=r_eff.device).index_add_(1, self.head_of[:end], each)
        pick = self.ov_pick(end)
        z_sign = (torch.cat([cap["z", l][u] for l in range(nh)], 1) if (pick and nh and (self.bar or (self.scalars[:nh] < 0).any())) else z)
        const = r_eff @ self.bias_mid[M] + own
        for l, mu_v in self.ov_mu_post1.items():
            if l < nh:
                sc = w_m[:, self.bar_slot(l)] * self.attn_gains[l] if self.bar else self.scalars[l:M].prod()
                const = const + (r_eff @ mu_v) * cap["attn", l][u] * sc
        return {"r_eff": r_eff, "emb": (r_eff * emb_v).sum(-1), "const": const, "heads": heads,
                "ov": pick(each, z_sign) if pick else None}

    def neuron_base(self, cap: dict, M: int, neuron: torch.Tensor, u: torch.Tensor) -> dict:
        """Per firing: ``r_eff`` ``[N, d]`` and the non-neuron shares ``emb``, ``const`` ``[N]``, ``heads``
        ``[N, nh·H]`` and ``ov`` (exact same formulas as ``sources``/``split``, without upstream MLP neuron writes)."""
        lay, norm = self.layers[M], projections.mid_norm(self.layers[M])
        x, inv, gamma = self.mlp_input(cap, M, u)
        rg, ru, gp = self.read_rows(lay, M, neuron, gamma)
        b0 = torch.zeros(len(neuron), device=x.device) if gp is None or gp.bias is None else gp.bias[neuron.to(gp.bias.device)].to(x.device, torch.float32)
        if getattr(norm, "bias", None) is not None:
            b0 = b0 + gp.weight[neuron.to(gp.weight.device)].to(x.device, torch.float32) @ norm.bias.to(x.device, torch.float32)
        if self.centred:
            rg = rg - rg.mean(-1, keepdim=True)
            ru = None if ru is None else ru - ru.mean(-1, keepdim=True)
        if ru is None:
            g = (rg * x).sum(-1) * inv[:, 0] + b0
            return self.read_parts(cap, M, u, (inv / g[:, None]) * rg, b0 / g)
        g, up = (rg * x).sum(-1) * inv[:, 0], (ru * x).sum(-1) * inv[:, 0]
        r_eff = (0.5 * inv / g[:, None]) * rg + (0.5 * inv / up[:, None]) * ru
        return self.read_parts(cap, M, u, r_eff, torch.zeros(len(rg), device=x.device))

    def sources(self, cap: dict, M: int, neuron: torch.Tensor, u: torch.Tensor,
                acts_raw: torch.Tensor | None = None) -> dict:
        """``split`` for the firings ``u`` (indices into ``cap``'s positions) of ``neuron`` ``[N]`` in layer ``M``.
        Pass ``acts_raw`` (``[N, M·f]`` unscaled activations) to avoid concatenating them twice when no post-MLP norm
        or layer scalar rescales them."""
        lay, norm = self.layers[M], projections.mid_norm(self.layers[M])  # no norm: the MLP reads the residual itself (OLMo)
        x = cap["x", M][u]
        xc = x - x.mean(-1, keepdim=True) if self.centred else x
        inv = torch.ones_like(x[:, :1]) if norm is None else torch.rsqrt(xc.pow(2).mean(-1) + norm_eps(norm))[:, None]
        mlp, p = lay.mlp, anatomy.parts(lay)
        gamma = 1.0 if norm is None else norm_weight(norm).to(x.device, torch.float32)
        rg, ru, gp = self.read_rows(lay, M, neuron, gamma)  # (a routed neuron's routing weight cancels in its shares)
        b0 = torch.zeros(len(neuron), device=x.device) if gp is None or gp.bias is None else gp.bias[neuron.to(gp.bias.device)].to(x.device, torch.float32)
        if getattr(norm, "bias", None) is not None:  # W_in β
            b0 = b0 + gp.weight[neuron.to(gp.weight.device)].to(x.device, torch.float32) @ norm.bias.to(x.device, torch.float32)
        if self.centred:
            rg = rg - rg.mean(-1, keepdim=True)
            ru = None if ru is None else ru - ru.mean(-1, keepdim=True)
        nh = M + (not self.parallel)  # the layers whose heads write the MLP's input
        end = self.head_end[nh - 1] if nh else 0
        w_m = cap["rw_m", M][u] if self.bar else None

        def reaching(key: str, scale: str, l: int) -> torch.Tensor:
            v = cap[key, l][u]
            if self.bar:
                g = self.attn_gains[l] if key == "z" else self.mlp_gains[l]
                v = v * (w_m[:, self.bar_slot(l)] * g)[:, None]
            else:
                sc = self.scalars[l:M].prod()
                if sc != 1.0:
                    v = v * sc
            return v * cap[scale, l][u][:, None] if (scale, l) in cap else v
        if not M:
            acts = x[:, :0]
        elif (not self.bar) and acts_raw is not None and all(("mlp", l) not in cap for l in range(M)) and (self.scalars[:M] == 1.0).all():
            acts = acts_raw
        else:
            acts = torch.cat([reaching("a", "mlp", l) for l in range(M)], 1)
        bias_m = self.bias_mid[M]
        if any(l < nh for l in self.ov_mu_post1):
            bias_m = bias_m[None].expand(len(u), -1).clone()
            for l, mu_v in self.ov_mu_post1.items():
                if l < nh:
                    sc = w_m[:, self.bar_slot(l)] * self.attn_gains[l] if self.bar else self.scalars[l:M].prod()
                    bias_m.addcmul_((cap["attn", l][u] * sc)[:, None], mu_v[None])
        return split(rg, ru, x, inv, cap["emb"][u] * (w_m[:, 0:1] if self.bar else self.scalars[:M].prod()),
                     torch.cat([reaching("z", "attn", l) for l in range(nh)], 1) if nh else x[:, :0],
                     acts,
                     lambda r: self.neuron_reads(r, M), lambda r: self.head_reads(r, end),
                     self.head_of[:end], nh * self.n_heads, mlp.experts.act_fn if p.sparse else mlp_act(mlp),
                     bias_m, b0, self.ov_pick(end))

    def ov_pick(self, end: int) -> Callable | None:
        """For ``split``: the OV neurons' parts at one position each, a column's pole its activation's sign."""
        if not (self.ov_width and end):
            return None
        return lambda each, z: self.ov_top(each.where(z > 0, 0), each.where(z < 0, 0), end)


def times(r: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``r @ w``; on MPS, whose tensors stop at 2³¹ elements (Gemma 4's writes from 37 layers up pass it), in column
    blocks under it."""
    if w.device.type != "mps" or w.untyped_storage().nbytes() < 2**31 * w.element_size():  # a view counts its base
        return r @ w
    step = 2**30 // w.shape[0]
    return torch.cat([r @ w[:, i:i + step].contiguous() for i in range(0, w.shape[1], step)], 1)


def split(rg: torch.Tensor, ru: torch.Tensor | None, x: torch.Tensor, inv: torch.Tensor, emb: torch.Tensor,
          z: torch.Tensor, acts: torch.Tensor, downs: Callable, wos: torch.Tensor | Callable, head_of: torch.Tensor, n_heads: int,
          act: Callable, bias: torch.Tensor, b0: torch.Tensor, ov: Callable | None = None) -> dict:
    """Per firing (rows): ``rg``, ``ru`` ``[N, d]``, the neuron's gate and up rows times the norm's weight;
    ``x`` ``[N, d]``, the residual entering the norm; ``inv`` ``[N, 1]``, the norm's scale; ``emb`` the
    embedding, ``z`` ``[N, C]`` the heads' pre-``o_proj`` outputs at layers ≤ ``M``, ``acts`` ``[N, M·f]``
    the activations at layers < ``M``, these three scaled as they reach ``x``; ``downs(r)`` ``[N, M·f]``, read rows
    against the neurons' writes as the residual sees them (``Stream.neuron_reads``), ``wos``
    ``[d, C]`` the heads'; ``head_of`` ``[C]`` the head each of ``C`` columns belongs to, of
    ``n_heads``; ``act`` the MLP's activation; ``bias`` ``[d]`` the residual's constant, ``b0`` ``[N]`` the pre-activation's
    own. Returns ``g``, ``a`` ``[N]`` and the shares ``emb``, ``const`` ``[N]``, ``heads`` ``[N, n_heads]``, ``mlp``
    ``[N, M·f]``, which sum to 1 over the four, and ``ov``, ``ov(parts, z)`` of the heads' parts by column
    (``Stream.ov_top``: the OV neurons among them), or ``None``. Ungated (``ru`` None): ``a = φ(g) g`` splits as
    ``g`` (rows centred where the norm centres)."""
    if ru is None:
        g = (rg * x).sum(-1) * inv[:, 0] + b0
        r_eff = (inv / g[:, None]) * rg
        each = (wos(r_eff) if callable(wos) else (r_eff @ wos)) * z
        heads = torch.zeros(len(rg), n_heads, device=z.device).index_add_(1, head_of, each)
        bc = (r_eff * bias).sum(-1) if bias.dim() == 2 else r_eff @ bias
        return {"g": g, "a": act(g), "emb": (r_eff * emb).sum(-1),
                "const": bc + b0 / g, "heads": heads,
                "mlp": downs(r_eff) * acts, "ov": ov(each, z) if ov else None}
    g, u = (rg * x).sum(-1) * inv[:, 0], (ru * x).sum(-1) * inv[:, 0]
    a = act(g) * u
    # By linearity, ½ (gx / g + ux / u) collapses into one effective read row r_eff = ½ inv (rg / g + ru / u),
    # halving the large [N, d] @ [d, M·f] and [N, d] @ [d, C] GEMMs exactly.
    r_eff = (0.5 * inv / g[:, None]) * rg + (0.5 * inv / u[:, None]) * ru
    each = (wos(r_eff) if callable(wos) else (r_eff @ wos)) * z
    heads = torch.zeros(len(rg), n_heads, device=z.device).index_add_(1, head_of, each)
    bc = (r_eff * bias).sum(-1) if bias.dim() == 2 else r_eff @ bias
    return {"g": g, "a": a, "emb": (r_eff * emb).sum(-1), "const": bc, "heads": heads,
            "mlp": downs(r_eff) * acts, "ov": ov(each, z) if ov else None}


_RANK_GPU_MIN = 65_536  # entries above which unique/argsort rank-aggregation auto-offloads to CUDA


def _rank_device(device: torch.device | str | None, n_elems: int) -> torch.device:
    """Resolve device for post-forward rank aggregation: honor explicit ``device`` (returning CPU for non-CUDA
    devices or unavailable CUDA), or auto-select CUDA when available and ``n_elems >= _RANK_GPU_MIN``."""
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda" and torch.cuda.is_available():
            return dev
        return torch.device("cpu")
    if torch.cuda.is_available() and n_elems >= _RANK_GPU_MIN:
        return torch.device("cuda")
    return torch.device("cpu")


def _run_rank(fn: Callable[[torch.device], tuple[torch.Tensor, ...]], n_elems: int,
              device: torch.device | str | None = None) -> tuple[torch.Tensor, ...]:
    """Run rank aggregation ``fn(dev)`` on ``_rank_device``, falling back cleanly to CPU on CUDA OOM."""
    dev = _rank_device(device, n_elems)
    if dev.type == "cuda":
        oom = False
        try:
            return tuple(t.cpu() for t in fn(dev))
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            oom = True
        if oom:
            torch.cuda.empty_cache()
    return tuple(t.cpu() for t in fn(torch.device("cpu")))


def _merged_on(rows: torch.Tensor, ids: torch.Tensor, vals: torch.Tensor, n_ids: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = rows.long() * n_ids + ids.long()
    uniq, inv = key.unique(return_inverse=True)
    total = torch.zeros(len(uniq), dtype=vals.dtype, device=uniq.device).index_add_(0, inv, vals)
    return uniq // n_ids, uniq % n_ids, total


def _top_by_row_on(rows: torch.Tensor, ids: torch.Tensor, vals: torch.Tensor, n_rows: int, k: int,
                   score: torch.Tensor | None = None, *extras: torch.Tensor) -> tuple[torch.Tensor, ...]:
    dev = rows.device
    if len(rows) == 0:
        out_i = torch.full((n_rows, k), -1, dtype=ids.dtype, device=dev)
        return (out_i, *(torch.full((n_rows, k), float("nan"), dtype=arr.dtype, device=dev) for arr in (vals, *extras)))
    score = vals.abs() if score is None else score
    first = score.argsort(descending=True, stable=True)
    order = first[rows[first].argsort(stable=True)]
    r = rows[order]
    counts = torch.bincount(r, minlength=n_rows)
    rank = torch.arange(len(r), device=dev) - (counts.cumsum(0)[r] - counts[r])
    keep = rank < k
    rk, rnk, ord_k = r[keep], rank[keep], order[keep]
    out_i = torch.full((n_rows, k), -1, dtype=ids.dtype, device=dev)
    out_i[rk, rnk] = ids[ord_k]
    outs = [out_i]
    for arr in (vals, *extras):
        out_v = torch.full((n_rows, k), float("nan"), dtype=arr.dtype, device=dev)
        out_v[rk, rnk] = arr[ord_k]
        outs.append(out_v)
    return tuple(outs)


def merged(rows: torch.Tensor, ids: torch.Tensor, vals: torch.Tensor, n_ids: int, *,
           device: torch.device | str | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Entries ``(row, id, value)``, flat: the unique ``(row, id)`` with their values summed (returned on CPU)."""
    if len(rows) == 0:
        return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=vals.dtype)

    def _work(dev: torch.device):
        return _merged_on(rows.to(dev), ids.to(dev), vals.to(dev), n_ids)

    return _run_rank(_work, len(rows), device)


def merged_mean_top_with_counts(rows: torch.Tensor, ids: torch.Tensor, vals: torch.Tensor, n: torch.Tensor,
                                n_ids: int, n_rows: int, k: int = TOP, *,
                                device: torch.device | str | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-``unique`` grouped mean and hit-rate top-``k`` per row: ``(top_ids, top_mean, top_hit_rate)`` on CPU,
    scatters both ``sum_val`` and ``count`` from one ``unique(return_inverse=True, return_counts=True)``."""
    if len(rows) == 0:
        return (torch.full((n_rows, k), -1, dtype=torch.long),
                torch.full((n_rows, k), float("nan"), dtype=vals.dtype),
                torch.full((n_rows, k), float("nan"), dtype=vals.dtype))

    def _work(dev: torch.device):
        r_d, i_d, v_d, n_d = rows.to(dev), ids.to(dev), vals.to(dev), n.to(dev)
        key = r_d.long() * n_ids + i_d.long()
        uniq, inv, cnt = key.unique(return_inverse=True, return_counts=True)
        sum_v = torch.zeros(len(uniq), dtype=v_d.dtype, device=dev).index_add_(0, inv, v_d)
        u_rows, u_ids = uniq // n_ids, uniq % n_ids
        denom = n_d[u_rows]
        mean_v = sum_v / denom
        hit = cnt.to(v_d.dtype) / denom
        return _top_by_row_on(u_rows, u_ids, mean_v, n_rows, k, mean_v, hit)

    return _run_rank(_work, len(rows), device)


def top_by_row(rows: torch.Tensor, ids: torch.Tensor, vals: torch.Tensor, n_rows: int, k: int,
               score: torch.Tensor | None = None, *extras: torch.Tensor,
               device: torch.device | str | None = None) -> tuple[torch.Tensor, ...]:
    """``([n_rows, k] ids, vals, *extras)``: each row's ``k`` entries by largest ``score`` (default ``|vals|``),
    ``−1`` and NaN where it has fewer (returned on CPU)."""
    if len(rows) == 0:
        return (torch.full((n_rows, k), -1, dtype=ids.dtype),
                *(torch.full((n_rows, k), float("nan"), dtype=arr.dtype) for arr in (vals, *extras)))

    def _work(dev: torch.device):
        s_d = None if score is None else score.to(dev)
        ex_d = tuple(e.to(dev) for e in extras)
        return _top_by_row_on(rows.to(dev), ids.to(dev), vals.to(dev), n_rows, k, s_d, *ex_d)

    return _run_rank(_work, len(rows), device)


def mean_top(entries: list, n: torch.Tensor, n_ids: int, row0: int = 0, *,
             device: torch.device | str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``([rows, TOP] ids, mean parts)``: each row's ``TOP`` largest |mean part| over its firings, from entries ``(rows [N],
    ids [N, k], parts [N, k])`` (rows counted from ``row0``, ids below ``n_ids``, ``−1`` none); ``n`` ``[rows]`` the firings a
    row has."""
    if not entries:
        return torch.full((len(n), TOP), -1), torch.full((len(n), TOP), float("nan"))
    r = torch.cat([(x[0].long() - row0)[:, None].expand_as(x[1]).flatten() for x in entries])
    ids = torch.cat([x[1].flatten() for x in entries])
    vals = torch.cat([x[2].flatten() for x in entries])
    if len(ids) == 0:
        return torch.full((len(n), TOP), -1), torch.full((len(n), TOP), float("nan"))

    def _work(dev: torch.device):
        r_d = r.to(dev)
        i_d = ids.to(dev)
        v_d = vals.to(dev)
        keep = i_d >= 0
        rows, uids, total = _merged_on(r_d[keep], i_d[keep], v_d[keep], n_ids)
        if len(rows) == 0:
            return (torch.full((len(n), TOP), -1, dtype=torch.long, device=dev),
                    torch.full((len(n), TOP), float("nan"), dtype=v_d.dtype, device=dev))
        n_d = n.to(dev)
        return _top_by_row_on(rows, uids, total / n_d[rows], len(n), TOP)

    return _run_rank(_work, len(ids), device)


def fires_with(r: torch.Tensor, ids: torch.Tensor, n: torch.Tensor, rate: torch.Tensor, floor: float, n_ids: int,
               n_rows: int, *, device: torch.device | str | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(ids, lift, co)``, ``[n_rows, TOP]``, from the (row, pole) pairs that fired together; ``n`` ``[n_rows]`` the firings a row
    has. A pole must fire at two of a row's firings, or at its one."""
    if len(ids) == 0:
        return (torch.full((n_rows, TOP), -1, dtype=torch.long),
                torch.full((n_rows, TOP), float("nan")),
                torch.full((n_rows, TOP), float("nan")))

    def _work(dev: torch.device):
        r_d, i_d = r.to(dev), ids.to(dev)
        key = r_d.long() * n_ids + i_d.long()
        uniq, counts = key.unique(return_counts=True)
        rows, uids = uniq // n_ids, uniq % n_ids
        total = counts.float()
        n_d = n.to(dev)
        enough = total >= n_d[rows].clamp_max(2.0)
        rows, uids, total = rows[enough], uids[enough], total[enough]
        if len(rows) == 0:
            return (torch.full((n_rows, TOP), -1, dtype=torch.long, device=dev),
                    torch.full((n_rows, TOP), float("nan"), device=dev),
                    torch.full((n_rows, TOP), float("nan"), device=dev))
        co = total / n_d[rows]
        lift = co / rate.to(dev)[uids].clamp_min(floor)
        return _top_by_row_on(rows, uids, lift, n_rows, TOP, lift, co)

    return _run_rank(_work, len(ids), device)


def by_id(ids: torch.Tensor, vals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row of ``ids`` ``[m, K]`` (−1 none): its distinct ids, ascending, and ``vals`` summed over each in the order they
    come (as ``merged`` sums them), packed to the front (−1 and 0 after them)."""
    order = ids.argsort(dim=1, stable=True)
    ids, vals = ids.gather(1, order), vals.gather(1, order)
    new = torch.ones_like(ids, dtype=torch.bool)
    new[:, 1:] = ids[:, 1:] != ids[:, :-1]
    seg = new.long().cumsum(1) - 1
    return torch.full_like(ids, -1).scatter_(1, seg, ids), torch.zeros_like(vals).scatter_add_(1, seg, vals)


def ranked(ids: torch.Tensor, score: torch.Tensor, *vals: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Each row's ``TOP`` ids by largest ``score`` (−inf none), ties by position (as ``top_by_row``), with ``vals`` in
    their order: −1 and NaN where a row has fewer."""
    order = score.argsort(dim=1, descending=True, stable=True)[:, :TOP]
    none = score.gather(1, order) == -torch.inf
    out = [ids.gather(1, order).masked_fill(none, -1)] + [v.gather(1, order).masked_fill(none, float("nan")) for v in vals]
    pad = TOP - order.shape[1]
    return tuple(torch.nn.functional.pad(x, (0, pad), value=-1 if i == 0 else float("nan")) for i, x in enumerate(out))


HELD_FLUSH_ROWS = 1024  # finished rows buffered before running batched _reduce (amortizes GPU/CPU sort overhead)


class _D2HStage:
    """Batch CUDA→CPU copies into reusable pinned host slabs so a GPU loop issues async ``non_blocking=True``
    copies and drains every pending CPU scatter with a single ``torch.cuda.synchronize``."""

    def __init__(self, dev, max_bytes: int = 256 * 2**20):
        self.dev = torch.device(dev)
        self.cuda = self.dev.type == "cuda"
        self.max_bytes = max_bytes
        self._slabs: dict[torch.dtype, list[torch.Tensor]] = {}
        self._cursor: dict[torch.dtype, tuple[int, int]] = {}
        self._ops: list[tuple] = []
        self._bytes = 0

    def _alloc(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        n = 1
        for s in shape:
            n *= s
        if n == 0:
            return torch.empty(shape, dtype=dtype)
        slabs = self._slabs.setdefault(dtype, [])
        si, off = self._cursor.get(dtype, (0, 0))
        while si < len(slabs) and off + n > slabs[si].numel():
            si += 1
            off = 0
        if si >= len(slabs):
            cap = max(n, (16 * 2**20) // torch.empty((), dtype=dtype).element_size())
            slabs.append(torch.empty(cap, dtype=dtype, pin_memory=self.cuda))
        buf = slabs[si][off:off + n].view(shape)
        self._cursor[dtype] = (si, off + n)
        self._bytes += n * buf.element_size()
        return buf

    def copy(self, t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
        dt = t.dtype if dtype is None else dtype
        if not self.cuda or t.device.type != "cuda":
            return t.to(device="cpu", dtype=dt)
        src = t if t.dtype == dt else t.to(dtype=dt)
        dst = self._alloc(tuple(src.shape), dt)
        dst.copy_(src, non_blocking=True)
        return dst

    def add(self, fn, *args) -> None:
        self._ops.append((fn, args))
        if self.cuda and self._bytes >= self.max_bytes:
            self.drain()

    def drain(self) -> None:
        if not self._ops:
            return
        if self.cuda:
            torch.cuda.synchronize(self.dev)
        ops = self._ops
        self._ops = []
        try:
            for fn, args in ops:
                fn(*args)
        finally:
            self._cursor.clear()
            self._bytes = 0

    def reset(self) -> None:
        self._ops.clear()
        self._cursor.clear()
        self._bytes = 0


class Held:
    """A layer's candidate lists at each planned firing, held until the row's last planned firing is in, then reduced to
    the row's ``TOP`` (``finish``) and their slots reused: a pass holds the rows in flight, not every firing's lists, which
    for ten of Qwen3.5-35B-A3B's layers outgrew 195 GB. Kinds: ``driven`` (pole ids and parts, summed per pole and
    ranked by the mean), ``ov`` (OV neuron poles, the same) and ``with`` (the poles firing there, counted, ranked
    by lift). ``rows``: each planned firing's row, in the plan's order, the order firings arrive in."""

    def __init__(self, rows: torch.Tensor, n_rows: int, ov: bool, *,
                 flush_rows: int = HELD_FLUSH_ROWS, device: torch.device | str | None = None):
        rows = rows.long().cpu()
        self.row, F = rows, len(rows)
        count = torch.bincount(rows, minlength=n_rows)
        order = rows.argsort(stable=True)
        rank = torch.arange(F) - (count.cumsum(0) - count)[rows[order]]
        self.firings = torch.full((n_rows, int(count.max()) if F else 1), -1)  # each row's, in the order they arrive
        self.firings[rows[order], rank] = order
        self.last = torch.full((n_rows,), -1).scatter_reduce_(0, rows, torch.arange(F), "amax")
        self.slot = torch.full((F,), -1)
        self.widths = {"driven": RANK, "with": RANK_WITH} | ({"ov": RANK} if ov else {})
        self.chunk = min(max(F // 16, 256), 2**14)
        self.pool, self.free = [], torch.zeros(0, dtype=torch.long)
        self._out = {k: (torch.full((n_rows, TOP), -1, dtype=torch.int32), torch.full((n_rows, TOP), float("nan")))
                     for k in self.widths if k != "with"}
        self._out["with"] = (torch.full((n_rows, TOP), -1, dtype=torch.int32), torch.full((n_rows, TOP), float("nan")),
                             torch.full((n_rows, TOP), float("nan")))
        self._done = torch.zeros(n_rows, dtype=torch.bool)
        self._flush_rows = max(1, int(flush_rows))
        self._rank_dev = device
        self._pending_rows: list[torch.Tensor] = []
        self._pending_n: list[torch.Tensor] = []
        self._pending_count: int = 0
        self._pending_rate: torch.Tensor | None = None
        self._pending_floor: float = 0.0

    @property
    def out(self) -> dict:
        self._flush_pending()
        return self._out

    @property
    def done(self) -> torch.Tensor:
        self._flush_pending()
        return self._done

    def __getstate__(self) -> dict:
        self._flush_pending()
        return self.__dict__.copy()

    def __setstate__(self, state: dict) -> None:
        if "out" in state and "_out" not in state:
            state["_out"] = state.pop("out")
        if "done" in state and "_done" not in state:
            state["_done"] = state.pop("done")
        state.setdefault("_flush_rows", HELD_FLUSH_ROWS)
        state.setdefault("_rank_dev", None)
        state.setdefault("_pending_rows", [])
        state.setdefault("_pending_n", [])
        state.setdefault("_pending_count", 0)
        state.setdefault("_pending_rate", None)
        state.setdefault("_pending_floor", 0.0)
        self.__dict__.update(state)

    def state(self) -> dict:
        """Flushed checkpoint state for this ``Held`` buffer."""
        self._flush_pending()
        return self.__getstate__()

    def load(self, state: dict) -> None:
        """Restore ``Held`` state after flushing any buffered rows."""
        self._flush_pending()
        self.__setstate__(dict(state))

    @torch.inference_mode()  # the pool is made in a pass's, and reduced in and after it
    def put(self, idx: torch.Tensor, kind: str, ids: torch.Tensor, vals: torch.Tensor | None = None) -> None:
        """Firings ``idx`` (plan indices) hold ``ids`` ``[n, ≤ width]`` (−1 none) and, but for ``with``, their ``vals``."""
        idx = idx if idx.device.type == "cpu" else idx.cpu()
        ids = ids if (ids.device.type == "cpu" and ids.dtype == torch.int32) else ids.to(device="cpu", dtype=torch.int32)
        new = idx[self.slot[idx] < 0]
        while len(self.free) < len(new):
            c, C = len(self.pool), self.chunk
            self.pool.append({k: (torch.full((C, w), -1, dtype=torch.int32), None if k == "with" else torch.zeros(C, w))
                              for k, w in self.widths.items()})
            self.free = torch.cat([self.free, torch.arange(c * C, (c + 1) * C)])
        if len(new):
            self.slot[new], self.free = self.free[len(self.free) - len(new):], self.free[:len(self.free) - len(new)]
        s, w = self.slot[idx], ids.shape[1]
        if vals is not None:
            vals = vals if (vals.device.type == "cpu" and vals.dtype == torch.float32) else vals.to(device="cpu", dtype=torch.float32)
        for c in (s // self.chunk).unique().tolist():
            m = s // self.chunk == c
            o = s[m] % self.chunk
            pi, pv = self.pool[c][kind]
            pi[o, :w] = ids[m]
            if vals is not None:
                pv[o, :w] = vals[m]

    def _gather(self, s: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``[m, k · width]``: the ids (and values) held at slots ``s`` ``[m, k]`` (−1 none), a firing after another."""
        (m, k), w = s.shape, self.widths[kind]
        ids, vals = torch.full((m * k, w), -1, dtype=torch.int32), None if kind == "with" else torch.zeros(m * k, w)
        flat = s.flatten()
        for c in (flat[flat >= 0] // self.chunk).unique().tolist():
            at = ((flat >= 0) & (flat // self.chunk == c)).nonzero().squeeze(1)
            pi, pv = self.pool[c][kind]
            ids[at] = pi[flat[at] % self.chunk]
            if vals is not None:
                vals[at] = pv[flat[at] % self.chunk]
        return ids.view(m, k * w), None if vals is None else vals.view(m, k * w)

    @torch.inference_mode()  # the pool is made in a pass's, and reduced in and after it
    def _reduce(self, rows: torch.Tensor, n: torch.Tensor, rate: torch.Tensor, floor: float) -> None:
        """Rows ``rows``' lists from their firings so far (``n`` ``[rows]`` of them), their slots freed."""
        if not len(rows):
            return
        fi = self.firings[rows]
        s = torch.where(fi >= 0, self.slot[fi.clamp_min(0)], -1)
        n = n[:, None].float()
        for kind in self.widths:
            ids, vals = self._gather(s, kind)

            def _work(dev: torch.device, _ids=ids, _vals=vals, _kind=kind):
                ids_d = _ids.to(dev)
                vals_d = torch.ones(ids_d.shape, dtype=torch.float32, device=dev) if _vals is None else _vals.to(dev)
                n_d = n.to(dev)
                u, tot = by_id(ids_d, vals_d)
                if _kind == "with":  # a pole must fire at two of a row's firings, or at its one (``fires_with``)
                    co = tot / n_d
                    lift = co / rate.to(dev)[u.clamp_min(0).long()].clamp_min(floor)
                    return ranked(u, torch.where((u >= 0) & (tot >= n_d.clamp_max(2)), lift, -torch.inf), lift, co)
                mean = tot / n_d
                return ranked(u, torch.where(u >= 0, mean.abs(), -torch.inf), mean)

            out = _run_rank(_work, ids.numel(), self._rank_dev)
            for t, x in zip(self._out[kind], out):
                t[rows] = x.to(t.dtype)
        held = s[s >= 0]
        for c in (held // self.chunk).unique().tolist():
            o = held[held // self.chunk == c] % self.chunk
            for pi, _ in self.pool[c].values():
                pi[o] = -1
        self.free = torch.cat([self.free, held])
        self.slot[fi[fi >= 0]] = -1
        self._done[rows] = True

    def _flush_pending(self) -> None:
        """Reduce any finished rows buffered by ``finish`` and release their slots."""
        if not self._pending_rows:
            return
        rows = self._pending_rows[0] if len(self._pending_rows) == 1 else torch.cat(self._pending_rows)
        n = self._pending_n[0] if len(self._pending_n) == 1 else torch.cat(self._pending_n)
        rate, floor = self._pending_rate, self._pending_floor
        self._pending_rows.clear()
        self._pending_n.clear()
        self._pending_count = 0
        self._pending_rate = None
        self._pending_floor = 0.0
        self._reduce(rows, n, rate, floor)

    def finish(self, lo: int, hi: int, n: torch.Tensor, rate: torch.Tensor, floor: float) -> None:
        """After firings ``lo..hi`` of the plan are in: buffer the rows whose last they held, reducing in batches of
        ``_flush_rows`` (default 1024) so ``by_id`` + ``ranked`` amortize cleanly onto CUDA."""
        r = self.row[lo:hi]
        rows = r[self.last[r] == torch.arange(lo, hi)]
        if not len(rows):
            return
        if self._pending_rows and (self._pending_rate is not rate or self._pending_floor != floor):
            self._flush_pending()
        self._pending_rows.append(rows)
        self._pending_n.append(n[rows] if n.device.type == "cpu" else n[rows.to(n.device)].cpu())
        self._pending_count += len(rows)
        self._pending_rate = rate
        self._pending_floor = floor
        if self._pending_count >= self._flush_rows:
            self._flush_pending()

    def flush(self, n: torch.Tensor, rate: torch.Tensor, floor: float) -> None:
        """Flush buffered finished rows and any rows still in flight (a pass short of their last firing's document)."""
        self._flush_pending()
        arrived = (torch.where(self.firings >= 0, self.slot[self.firings.clamp_min(0)], -1) >= 0).any(1)
        rows = (arrived & ~self._done).nonzero().squeeze(1)
        n_rows = n[rows] if n.device.type == "cpu" else n[rows.to(n.device)].cpu()
        self._reduce(rows, n_rows, rate, floor)


def acts_column(layer: int, name: str) -> torch.Tensor:
    return torch.from_numpy(pq.read_table(neuron_table("acts", layer), columns=[name]).column(0).to_numpy().copy()).float()
