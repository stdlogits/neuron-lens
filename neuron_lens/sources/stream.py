"""Residual-stream decomposition core: ``Stream``, ``split``, ``Held`` and ranking/column helpers."""
from collections.abc import Callable

import pyarrow.parquet as pq
import torch

from neuron_lens.models import anatomy, arch, experts
from neuron_lens.units import ov as ov_neurons
from neuron_lens.data.catalog import MODEL, TOP, fixed, neuron_dtype, neuron_table
from neuron_lens.estimator.rules import is_centred, mlp_act, norm_eps, norm_weight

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


class Stream:
    """A decoder stack's residual as a sum of writes, for any model ``arch``'s geometry covers."""

    def __init__(self, stack):
        self.layers, self.embed = stack.layers, stack.get_input_embeddings()
        self.input = anatomy.residual_input(stack)  # its output is the residual's first term (Olmicro: the embedding norm)
        geo = arch.layout(MODEL)
        self.n_heads = arch.max_heads(MODEL)  # heads on the grid: head h of layer l is l · n_heads + h
        first = stack.layers[0]
        self.parallel = anatomy.parts(first).parallel
        self.centred = any(is_centred(anatomy.module(first, n)) for n in anatomy.parts(first).norms)
        dev = self.embed.weight.device
        heads = [arch.head_write(lay).to(dev) for lay in self.layers]  # [d, H·hd], hd may differ by layer (Gemma 4's full-attention layers)
        d = heads[0].shape[0]
        self.ov_bases = {l: ov_neurons.basis(MODEL, l, dev) for l in range(len(self.layers)) if ov_neurons.fitted(MODEL, l)}
        ov_mu_bias, self.ov_mu_post1 = {}, {}
        for l, b in self.ov_bases.items():
            Wo = heads[l].view(d, geo[l].q_heads, geo[l].head_dim)
            mu_v = torch.einsum("dhc,hc->d", Wo, b["mu"])
            if anatomy.parts(self.layers[l]).post1 is not None:
                self.ov_mu_post1[l] = mu_v  # scaled per-position by cap["attn", l]
            else:
                ov_mu_bias[l] = mu_v
            heads[l] = torch.einsum("dhc,hck->dhk", Wo, b["A"]).reshape(d, -1).contiguous()
        self.all_heads = joined(heads)  # a layer's sources are a prefix of these
        self.f = experts.stack_width(stack)  # a sparse layer's: its experts' neurons side by side, then its shared expert's
        # a sparse stack's writes stay its experts' own weights (Qwen3.5-35B-A3B's side by side would be 43 GB), and a
        # half-stored cast stack avoids a second full fp32 copy: its reads are made a layer at a time (neuron_reads)
        self.sparse = any(experts.sparse(lay) for lay in self.layers)
        self.cast = getattr(stack, "_fp32_cast", None) is not None
        self.all_neurons = None if (self.sparse or self.cast) else joined([arch.mlp_write(lay) for lay in self.layers])  # [d, L·f]
        self.neurons = None if self.all_neurons is None else self.all_neurons.split(self.f, 1)  # per layer, views of it
        self.rows = {}  # a sparse layer's gate and up rows (experts.layer_rows), by layer
        self.head_end = torch.tensor([w.shape[1] for w in heads]).cumsum(0).tolist()  # layer l's heads end at this column
        self.head_of = torch.cat([l * self.n_heads + torch.arange(w.shape[1], device=dev) // geo[l].head_dim
                                  for l, w in enumerate(heads)])  # the head each column of all_heads belongs to
        # gated or fitted synthetic-OV layers' columns are OV neurons (neuron_lens.ov_neurons): their + poles' ids on
        # the grid, layer · 2W + n, W the widest OV layer's width
        self.ov_width = W = ov_neurons.width(MODEL)
        ov_layers = ov_neurons.layers(MODEL)
        for l in ov_layers:
            if heads[l].shape[1] != ov_neurons.width(MODEL, l):
                raise ValueError(f"{MODEL}: L{l}'s output projection isn't {ov_neurons.width(MODEL, l)} units wide")
        starts, none = [0, *self.head_end[:-1]], [torch.zeros(0, dtype=torch.long)]
        self.ov_cols = torch.cat([starts[l] + torch.arange(heads[l].shape[1]) for l in ov_layers] or none).to(dev)
        self.ov_ids = torch.cat([l * 2 * W + torch.arange(heads[l].shape[1]) for l in ov_layers] or none).to(dev)
        self.scalars = torch.tensor([arch.layer_scale(lay) for lay in self.layers], device=dev)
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

    def hooks(self, cap: dict, at: Callable, upto: int | None = None, need_x: bool = True) -> list:
        """Forward hooks filling ``cap`` during a pass, each value at the positions ``at`` picks from a
        ``[B, T, ...]`` tensor: ``"emb"``; per layer, ``("z", l)`` the heads' pre-``o_proj`` outputs, ``("x", l)`` the
        residual entering the MLP's norm (skipped when ``need_x=False``, e.g. for head/OV/QK/KQ sources), ``("a", l)``
        the activations and, where a norm follows, ``("attn", l)`` and ``("mlp", l)`` its scale. ``upto``: stop at that
        layer's MLP input (or mixer input when ``need_x=False``)."""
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
        for l, lay in enumerate(self.layers[:end]):
            if self.bar:
                if getattr(lay, "attn_router", None) is not None and not need_x:
                    out.append(lay.attn_router.register_forward_hook(
                        lambda mod, a, o, l=l: cap.__setitem__(("rw_a", l), at(o[1].permute(1, 2, 0)).float())))
                if getattr(lay, "mlp_router", None) is not None and need_x:
                    out.append(lay.mlp_router.register_forward_hook(
                        lambda mod, a, o, l=l: cap.__setitem__(("rw_m", l), at(o[1].permute(1, 2, 0)).float())))
            if l < end - 1 or need_x or upto is None:
                out.append(anatomy.module(lay, anatomy.parts(lay).out).register_forward_pre_hook(
                    store_ov(l) if l in self.ov_bases else store(("z", l))))
                out.append(anatomy.module(lay, anatomy.parts(lay).mixer).register_forward_hook(  # (attention or a DeltaNet)
                    scale(("attn", l), lambda o, lay=lay: arch.attn_scale(lay, o))))
            if need_x:
                out.append(arch.mid_point(lay).register_forward_pre_hook(store(("x", l))))
            if l != upto and experts.sparse(lay):  # the activations at the picked positions alone (experts.Picked)
                out += self._sparse_hook(cap, at, l, lay)
                out.append(lay.mlp.register_forward_hook(scale(("mlp", l), lambda o, lay=lay: arch.mlp_scale(lay, o))))
            elif l != upto:
                out.append(_down(lay).register_forward_pre_hook(store(("a", l))))
                out.append(lay.mlp.register_forward_hook(scale(("mlp", l), lambda o, lay=lay: arch.mlp_scale(lay, o))))
        return out

    def _sparse_hook(self, cap: dict, at: Callable, l: int, lay) -> list:
        picked = {}

        def rows(shape):  # the rows of the positions ``at`` picks, in its order
            idx = at(torch.arange(shape.numel(), device=self.all_heads.device).view(shape)).flatten()
            picked["rows"] = idx
            mask = torch.zeros(shape.numel(), dtype=torch.bool, device=idx.device)
            mask[idx] = True
            return mask
        return experts.Tap(lay.mlp, lambda r: cap.__setitem__(("a", l), experts.Picked(r, picked["rows"])), rows).hooks

    def layer_write(self, l: int, device) -> torch.Tensor:
        """``[d, f]`` fp32 write matrix of dense layer ``l`` on ``device`` (matches ``arch.mlp_write``, without
        ``layer_scale`` which callers apply via ``scalars[l:M].prod()``; moves raw weights before fp32 upcast)."""
        if self.neurons is not None:
            return self.neurons[l]
        lay = self.layers[l]
        p = anatomy.parts(lay)
        w = anatomy.module(lay, p.down).weight.to(device, torch.float32, non_blocking=True)
        if arch.centred(MODEL):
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
        norm = arch.mid_norm(self.layers[M])  # no norm: the MLP reads the residual itself (OLMo)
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
        each = (r_eff @ self.all_heads[:, :end]) * z
        heads = torch.zeros(len(r_eff), nh * self.n_heads, device=r_eff.device).index_add_(1, self.head_of[:end], each)
        pick = self.ov_pick(end)
        const = r_eff @ self.bias_mid[M] + own
        for l, mu_v in self.ov_mu_post1.items():
            if l < nh:
                sc = w_m[:, self.bar_slot(l)] * self.attn_gains[l] if self.bar else self.scalars[l:M].prod()
                const = const + (r_eff @ mu_v) * cap["attn", l][u] * sc
        return {"r_eff": r_eff, "emb": (r_eff * emb_v).sum(-1), "const": const, "heads": heads,
                "ov": pick(each, z) if pick else None}

    def neuron_base(self, cap: dict, M: int, neuron: torch.Tensor, u: torch.Tensor) -> dict:
        """Per firing: ``r_eff`` ``[N, d]`` and the non-neuron shares ``emb``, ``const`` ``[N]``, ``heads``
        ``[N, nh·H]`` and ``ov`` (exact same formulas as ``sources``/``split``, without upstream MLP neuron writes)."""
        lay, norm = self.layers[M], arch.mid_norm(self.layers[M])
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
        lay, norm = self.layers[M], arch.mid_norm(self.layers[M])  # no norm: the MLP reads the residual itself (OLMo)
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
                     lambda r: self.neuron_reads(r, M), self.all_heads[:, :end],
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
          z: torch.Tensor, acts: torch.Tensor, downs: Callable, wos: torch.Tensor, head_of: torch.Tensor, n_heads: int,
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
        each = (r_eff @ wos) * z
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
    each = (r_eff @ wos) * z
    heads = torch.zeros(len(rg), n_heads, device=z.device).index_add_(1, head_of, each)
    bc = (r_eff * bias).sum(-1) if bias.dim() == 2 else r_eff @ bias
    return {"g": g, "a": a, "emb": (r_eff * emb).sum(-1), "const": bc, "heads": heads,
            "mlp": downs(r_eff) * acts, "ov": ov(each, z) if ov else None}


def merged(rows: torch.Tensor, ids: torch.Tensor, vals: torch.Tensor, n_ids: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Entries ``(row, id, value)``, flat: the unique ``(row, id)`` with their values summed."""
    key = rows.long() * n_ids + ids.long()
    uniq, inv = key.unique(return_inverse=True)
    total = torch.zeros(len(uniq), dtype=vals.dtype).index_add_(0, inv, vals)
    return uniq // n_ids, uniq % n_ids, total


def top_by_row(rows: torch.Tensor, ids: torch.Tensor, vals: torch.Tensor, n_rows: int, k: int,
               score: torch.Tensor | None = None, *extras: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """``([n_rows, k] ids, vals, *extras)``: each row's ``k`` entries by largest ``score`` (default ``|vals|``),
    ``−1`` and NaN where it has fewer."""
    score = vals.abs() if score is None else score
    first = score.argsort(descending=True, stable=True)
    order = first[rows[first].argsort(stable=True)]
    r = rows[order]
    counts = torch.bincount(r, minlength=n_rows)
    rank = torch.arange(len(r)) - (counts.cumsum(0)[r] - counts[r])
    keep = rank < k
    rk, rnk, ord_k = r[keep], rank[keep], order[keep]
    out_i = torch.full((n_rows, k), -1, dtype=ids.dtype)
    out_i[rk, rnk] = ids[ord_k]
    outs = [out_i]
    for arr in (vals, *extras):
        out_v = torch.full((n_rows, k), float("nan"), dtype=arr.dtype)
        out_v[rk, rnk] = arr[ord_k]
        outs.append(out_v)
    return tuple(outs)


def mean_top(entries: list, n: torch.Tensor, n_ids: int, row0: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """``([rows, TOP] ids, mean parts)``: each row's ``TOP`` largest |mean part| over its firings, from entries ``(rows [N],
    ids [N, k], parts [N, k])`` (rows counted from ``row0``, ids below ``n_ids``, ``−1`` none); ``n`` ``[rows]`` the firings a
    row has."""
    if not entries:
        return torch.full((len(n), TOP), -1), torch.full((len(n), TOP), float("nan"))
    r = torch.cat([x[0].long()[:, None].expand_as(x[1]).flatten() for x in entries]) - row0
    ids, vals = torch.cat([x[1].flatten() for x in entries]), torch.cat([x[2].flatten() for x in entries])
    keep = ids >= 0
    rows, uids, total = merged(r[keep], ids[keep], vals[keep], n_ids)
    return top_by_row(rows, uids, total / n[rows], len(n), TOP)


def fires_with(r: torch.Tensor, ids: torch.Tensor, n: torch.Tensor, rate: torch.Tensor, floor: float, n_ids: int,
               n_rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(ids, lift, co)``, ``[n_rows, TOP]``, from the (row, pole) pairs that fired together; ``n`` ``[n_rows]`` the firings a row
    has. A pole must fire at two of a row's firings, or at its one."""
    rows, uids, total = merged(r, ids, torch.ones(len(ids)), n_ids)
    enough = total >= torch.minimum(n[rows], torch.tensor(2.0))
    rows, uids, total = rows[enough], uids[enough], total[enough]
    co = total / n[rows]
    lift = co / rate[uids].clamp_min(floor)
    return top_by_row(rows, uids, lift, n_rows, TOP, lift, co)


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


class Held:
    """A layer's candidate lists at each planned firing, held until the row's last planned firing is in, then reduced to
    the row's ``TOP`` (``finish``) and their slots reused: a pass holds the rows in flight, not every firing's lists, which
    for ten of Qwen3.5-35B-A3B's layers outgrew 195 GB. Kinds: ``driven`` (pole ids and parts, summed per pole and
    ranked by the mean), ``ov`` (OV neuron poles, the same) and ``with`` (the poles firing there, counted, ranked
    by lift). ``rows``: each planned firing's row, in the plan's order, the order firings arrive in."""

    def __init__(self, rows: torch.Tensor, n_rows: int, ov: bool):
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
        self.out = {k: (torch.full((n_rows, TOP), -1, dtype=torch.int32), torch.full((n_rows, TOP), float("nan")))
                    for k in self.widths if k != "with"}
        self.out["with"] = (torch.full((n_rows, TOP), -1, dtype=torch.int32), torch.full((n_rows, TOP), float("nan")),
                            torch.full((n_rows, TOP), float("nan")))
        self.done = torch.zeros(n_rows, dtype=torch.bool)

    @torch.inference_mode()  # the pool is made in a pass's, and reduced in and after it
    def put(self, idx: torch.Tensor, kind: str, ids: torch.Tensor, vals: torch.Tensor | None = None) -> None:
        """Firings ``idx`` (plan indices) hold ``ids`` ``[n, ≤ width]`` (−1 none) and, but for ``with``, their ``vals``."""
        idx, ids = idx.cpu(), ids.int().cpu()
        new = idx[self.slot[idx] < 0]
        while len(self.free) < len(new):
            c, C = len(self.pool), self.chunk
            self.pool.append({k: (torch.full((C, w), -1, dtype=torch.int32), None if k == "with" else torch.zeros(C, w))
                              for k, w in self.widths.items()})
            self.free = torch.cat([self.free, torch.arange(c * C, (c + 1) * C)])
        if len(new):
            self.slot[new], self.free = self.free[len(self.free) - len(new):], self.free[:len(self.free) - len(new)]
        s, w = self.slot[idx], ids.shape[1]
        vals = None if vals is None else vals.float().cpu()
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
            u, tot = by_id(ids, torch.ones(ids.shape) if vals is None else vals)
            if kind == "with":  # a pole must fire at two of a row's firings, or at its one (``fires_with``)
                co = tot / n
                lift = co / rate[u.clamp_min(0).long()].clamp_min(floor)
                out = ranked(u, torch.where((u >= 0) & (tot >= n.clamp_max(2)), lift, -torch.inf), lift, co)
            else:
                mean = tot / n
                out = ranked(u, torch.where(u >= 0, mean.abs(), -torch.inf), mean)
            for t, x in zip(self.out[kind], out):
                t[rows] = x.to(t.dtype)
        held = s[s >= 0]
        for c in (held // self.chunk).unique().tolist():
            o = held[held // self.chunk == c] % self.chunk
            for pi, _ in self.pool[c].values():
                pi[o] = -1
        self.free = torch.cat([self.free, held])
        self.slot[fi[fi >= 0]] = -1
        self.done[rows] = True

    def finish(self, lo: int, hi: int, n: torch.Tensor, rate: torch.Tensor, floor: float) -> None:
        """After firings ``lo..hi`` of the plan are in: the rows whose last they held. ``n``: every row's firings so far,
        ``rate`` every pole's (flat, by pole id), ``floor`` the least."""
        r = self.row[lo:hi]
        rows = r[self.last[r] == torch.arange(lo, hi)]
        self._reduce(rows, n[rows.to(n.device)].cpu(), rate, floor)

    def flush(self, n: torch.Tensor, rate: torch.Tensor, floor: float) -> None:
        """The rows left in flight (a pass short of their last firing's document): their lists from the firings they had."""
        arrived = (torch.where(self.firings >= 0, self.slot[self.firings.clamp_min(0)], -1) >= 0).any(1)
        rows = (arrived & ~self.done).nonzero().squeeze(1)
        self._reduce(rows, n[rows.to(n.device)].cpu(), rate, floor)


def head_list(cols: dict, name: str, mean: torch.Tensor, H: int, silent: torch.Tensor) -> None:
    """``<name>_head_layer``, ``<name>_head``, ``<name>_head_share``: the ``TOP`` largest |mean share| of ``mean`` ``[rows, heads]``."""
    v, i = mean.abs().topk(min(TOP, mean.shape[1]), dim=1)
    pad = TOP - v.shape[1]
    ids = torch.nn.functional.pad(i, (0, pad), value=-1)
    share = torch.nn.functional.pad(mean.gather(1, i), (0, pad), value=float("nan"))
    none = torch.nn.functional.pad(v == 0, (0, pad), value=True)  # fewer heads before it than TOP: the rest are no source
    ids[silent], share[silent] = -1, float("nan")
    ids[none], share[none] = -1, float("nan")
    cols[f"{name}_head_layer"] = fixed(torch.where(ids >= 0, ids // H, -1).to(torch.int16))
    cols[f"{name}_head"] = fixed(torch.where(ids >= 0, ids % H, -1).to(torch.int16))
    cols[f"{name}_head_share"] = fixed(share)


def pole_list(cols: dict, name: str, ids: torch.Tensor, value: torch.Tensor, value_name: str, f: int, P: int | None = None) -> None:
    """``<name>_layer``, ``<name>_neuron``, ``<name>_pole``, ``<name>_<value_name>`` from pole ids ``layer · P·f + row``, ``−1``
    for none (``P`` the poles a unit has: a neuron's ``arch.n_poles``, an OV neuron's 2)."""
    ok = (ids >= 0) & (f > 0)
    P = arch.n_poles(MODEL) if P is None else P
    fd = max(f, 1)
    layer, row = ids.div(P * fd, rounding_mode="floor"), ids % (P * fd)
    cols[f"{name}_layer"] = fixed(torch.where(ok, layer, -1).to(torch.int16))
    cols[f"{name}_neuron"] = fixed(torch.where(ok, row % fd, -1).to(neuron_dtype(fd)))
    cols[f"{name}_pole"] = fixed(torch.where(ok, 1 - 2 * (row // fd), 0).to(torch.int8))
    cols[f"{name}_{value_name}"] = fixed(value.float())


def acts_column(layer: int, name: str) -> torch.Tensor:
    return torch.from_numpy(pq.read_table(neuron_table("acts", layer), columns=[name]).column(0).to_numpy().copy()).float()
