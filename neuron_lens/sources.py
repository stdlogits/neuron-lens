"""What drives a neuron pole when it fires, of every kind: an exact split of its activation over its sources (findings §12).

At a firing of an MLP neuron of layer ``M`` at position ``t``, its MLP input is the residual ``x`` there,
normalized, and ``x`` is a sum: the embedding, every head's write at layers ≤ ``M`` and every MLP neuron's at
layers < ``M``, all at ``t``. Holding the norm's scale and the activation's ratio ``s = φ(g)/g`` (RelP's rules),
the gate and up pre-activations ``g``, ``u`` split exactly over these sources, and so does the activation
by the half rule: source X contributes ``½ s (g u_X + u g_X)``, and the contributions sum to
``a = φ(g) u``. A share is a contribution over ``a``.

What a model does to a write on its way to ``x`` is ``arch``'s: a norm after the attention or the MLP divides
it by that output's RMS at the position, and a layer scalar multiplies everything the layer passes on. At one
firing these are numbers, so the sum stays exact (``Stream``).

A head has three inputs where an MLP neuron has one read direction, and at one firing each becomes a read of the
residual entering its layer, at a position or several (``HeadSources``). The sources of each are the embedding, and
the heads and MLP neurons of earlier layers, at those positions.

- **Value** (``v``, what it copies): with the attention pattern, the norms' scales, an output gate and the head's own
  output ``o`` held, ``o`` is linear in the residual at every position it attends to. A source's share is its part of
  ``o`` along ``o``, and the shares sum to 1. A Gated DeltaNet's head mixes its values through ``A`` (``o = A v``,
  ``layers.delta_pattern``), each value a SiLU of a causal convolution over the four positions up to it: with ``A``,
  SiLU's ratio ``σ(c)`` and the output's gate (its norm's scale and ``silu(z)``) held, ``o`` is linear in the residual
  at every position up to the query, and splits the same way. Its query, key, write strength and decay set ``A``
  together, a split this table leaves for later: a DeltaNet head's ``q`` and ``k`` columns are empty.
- **Query** and **key** (``q``, ``k``, why it looks there): the score ``q_t · k_s`` is bilinear. The number split is the
  most attended key's margin (past the sink) over the mean of the keys (past the sink), so ``q`` splits it over the
  sources at the query's position with the keys held, and ``k`` over the sources at the keys' positions with the query
  held. Each sums to 1, exactly for the score and to first order for the pattern it sets.

An OV neuron (``OVSources``) has two inputs, read as a head's are: its value, a head's value along its own
channel of what the head mixes, and its gate's pre-activation at its position. Its reads are one row of the residual each,
weighted by position, so a document's firings split together. In a model with OV neurons, a source's part in an
upstream head is also kept by OV neuron (``Stream.ov_top``), each in the pole its activation's sign gives.

A model with biases (GPT-NeoX) adds a constant source, ``const``: the residual's bias writes, read as the rest are, and
the read's own constant (an ungated MLP neuron's ``W_in β + b_in``, a head's ``W β + b`` for its value, query and key, ``β``
the LayerNorm's bias). With it the shares still sum to 1. An ungated activation ``φ(g) g`` splits as ``g`` does (the
identity rule; no half rule), and in a parallel block (GPT-NeoX's) a layer's MLP reads its input, so its heads' sources
are the earlier layers'. Where the norms are LayerNorms, the reads are centred and the scale is ``1 / std``.
"""
import bisect
import functools
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import contextmanager

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neuron_lens import anatomy, arch, corpus, experts, kq_neurons, layers, ov_neurons, qk_neurons, weights
from neuron_lens.catalog import (
    MODEL,
    N_CONTEXTS,
    TOP,
    batch_contexts,
    column,
    context,
    expert_keys,
    fixed,
    head_keys,
    head_rows,
    head_table,
    neuron_dtype,
    neuron_keys,
    neuron_table,
    tokenizer,
)
from neuron_lens.firings import firing_plan
from neuron_lens.rules import attention, gate_proj, is_centred, mlp_act, norm_eps, norm_weight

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


class Fp32Cast:
    """Keep a decoder stack's layers in their checkpoint half dtype (in VRAM, or pinned host memory past ``offload``)
    and upcast one layer at a time to fp32 on ``dev`` for its forward pass (``17_firings.py``, ``edges_in_context.py``).
    Non-layer modules (embeddings, final norm, RoPE) stay in fp32 on ``dev``."""

    def __init__(self, stack, dev: torch.device, offload: int | None = None):
        self.stack, self.dev, self.offload = stack, torch.device(dev), offload
        self.active: int | None = None
        self.only: set[int] | None = None  # the active layer's upcast tensors (ids), where only some are
        for child in stack.children():
            if child is not stack.layers:
                child.to(self.dev)
                for t in (*child.parameters(), *child.buffers()):
                    if t.is_floating_point() and t.dtype != torch.float32:
                        t.data = t.data.to(torch.float32)
        self.saved: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        self.hooks = []
        for i, lay in enumerate(stack.layers):
            if offload is None or i < offload:
                lay.to(self.dev)
            else:
                for t in lay.buffers():
                    if not t.is_floating_point():
                        t.data = t.data.to(self.dev)
                for t in (*lay.parameters(), *lay.buffers()):
                    if t.is_floating_point() and self.dev.type == "cuda":
                        t.data = t.data.pin_memory()
            self.saved.append([(t, t.data) for t in (*lay.parameters(), *lay.buffers()) if t.is_floating_point()])
            self.hooks.append(lay.register_forward_pre_hook(lambda m, a, i=i: self.enter(i)))
            self.hooks.append(lay.register_forward_hook(lambda m, a, o, i=i: self.exit(i)))
        stack._fp32_cast = self

    def enter(self, i: int, only: set[int] | None = None) -> None:
        """Upcast layer ``i``, or only its tensors whose ids are in ``only``."""
        if self.active == i and self.only is None:
            return
        if self.active is not None and self.active != i:
            self.exit(self.active)
        for t, orig in self.saved[i]:
            if (only is None or id(t) in only) and (orig.dtype != torch.float32 or orig.device != self.dev):
                t.data = orig.to(device=self.dev, dtype=torch.float32, non_blocking=True)
        self.active, self.only = i, only

    def exit(self, i: int) -> None:
        if self.active != i:
            return
        for t, orig in self.saved[i]:
            t.data = orig
        self.active = self.only = None

    def restore(self) -> None:
        if self.active is not None:
            self.exit(self.active)

    def remove(self) -> None:
        self.restore()
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


@contextmanager
def fp32_layer(stack, i: int, parts: tuple = ()):
    """Hold layer ``i`` upcast to fp32 on the stack's device for the duration of the block: with ``parts`` (modules of
    the layer; ``None`` skipped), only theirs. The sources' reads at a layer use its mixer and input norm, and a sparse
    layer's experts are most of its weights, which an offloaded layer would otherwise send over from the host."""
    c = getattr(stack, "_fp32_cast", None)
    if c is None or (c.active == i and c.only is None):
        yield
        return
    mods = [m for m in parts if m is not None]
    c.enter(i, {id(t) for m in mods for t in (*m.parameters(), *m.buffers())} if mods else None)
    try:
        yield
    finally:
        c.exit(i)


def restore_fp32(stack) -> None:
    """Restore any layer left upcast after an early-exit pass (``edges_in_context.Stop``)."""
    c = getattr(stack, "_fp32_cast", None)
    if c is not None:
        c.restore()


def remove_fp32(stack) -> None:
    """Restore any upcast layer and remove ``Fp32Cast``'s hooks."""
    c = getattr(stack, "_fp32_cast", None)
    if c is not None:
        c.remove()


def load_fp32_stack(model_id: str, device: str, offload: int | None = None, cast: bool | None = None):
    """Load ``model_id``'s decoder stack for an exact fp32 pass (``17_firings.py``, ``edges_in_context.py``).

    When ``cast`` is True (or auto-selected on CUDA because the fp32 stack exceeds 55% of VRAM, or ``offload`` is set),
    decoder layers stay in their checkpoint half dtype (with any fp32 ``A_log`` scalars preserved from the checkpoint)
    and ``Fp32Cast`` upcasts one layer at a time to fp32 during its forward pass, halving weight VRAM with bit-identical
    weights. Otherwise the whole stack loads directly in fp32."""
    from transformers import AutoConfig, AutoModelForCausalLM

    from neuron_lens.transport import decoder_stack

    dev = torch.device(device)
    if cast is None:
        if offload is not None:
            cast = True
        elif dev.type == "cuda":
            fp32_bytes = sum(p.numel() for p in anatomy.skeleton(model_id)[1].parameters()) * 4
            cast = fp32_bytes > 0.55 * torch.cuda.get_device_properties(dev).total_memory
        else:
            cast = False
    if not cast:
        lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval().requires_grad_(False)
        stack = decoder_stack(lm).to(dev)
        del lm
        return stack
    dt = arch.half_dtype(AutoConfig.from_pretrained(model_id))
    lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt).eval().requires_grad_(False)
    stack = decoder_stack(lm)
    del lm
    pre = anatomy.stack_prefix(model_id)
    # Restore any 1D checkpoint tensors stored in fp32 (e.g. Qwen3.5's A_log and linear_attn.norm.weight) that
    # from_pretrained(dtype=half) downcast, so upcast layers match a plain fp32 load bit for bit.
    small = {f"{pre}{name}": p for name, p in stack.named_parameters() if p.ndim == 1}
    if small:
        keys = weights.present(model_id, list(small))
        if keys:
            for k, v in weights.tensors(model_id, keys).items():
                if v.dtype == torch.float32:
                    small[k].data = v.clone()
    Fp32Cast(stack, dev, offload=offload)
    return stack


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
        ov_mu_bias = {}
        for l, b in self.ov_bases.items():
            Wo = heads[l].view(d, geo[l].q_heads, geo[l].head_dim)
            ov_mu_bias[l] = torch.einsum("dhc,hc->d", Wo, b["mu"])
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
        # the residual's constant (its writes' biases + fitted OV basis means) entering each layer, and each MLP's input
        ab = [_bias(anatomy.module(lay, anatomy.parts(lay).out), d, dev) + ov_mu_bias.get(l, 0) for l, lay in enumerate(self.layers)]
        cin = [torch.zeros(d, device=dev)]
        for l, lay in enumerate(self.layers):
            cin.append((cin[-1] + ab[l] + _bias(_down(lay), d, dev)) * self.scalars[l])
        self.bias_in = torch.stack(cin)  # [L + 1, d]
        self.bias_mid = torch.stack([cin[l] + (0 if self.parallel else ab[l]) for l in range(len(self.layers))])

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

    def hooks(self, cap: dict, at: Callable, upto: int | None = None) -> list:
        """Forward hooks filling ``cap`` during a pass, each value at the positions ``at`` picks from a
        ``[B, T, ...]`` tensor: ``"emb"``; per layer, ``("z", l)`` the heads' pre-``o_proj`` outputs, ``("x", l)`` the
        residual entering the MLP's norm, ``("a", l)`` the activations and, where a norm follows,
        ``("attn", l)`` and ``("mlp", l)`` its scale. ``upto``: stop at that layer's MLP input."""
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
        for l, lay in enumerate(self.layers[:None if upto is None else upto + 1]):
            out.append(anatomy.module(lay, anatomy.parts(lay).out).register_forward_pre_hook(
                store_ov(l) if l in self.ov_bases else store(("z", l))))
            out.append(anatomy.module(lay, anatomy.parts(lay).mixer).register_forward_hook(  # (attention or a DeltaNet)
                scale(("attn", l), lambda o, lay=lay: arch.attn_scale(lay, o))))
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

    def layer_reads(self, r: torch.Tensor, l: int) -> torch.Tensor:
        """``[n, f]``: read rows ``r`` ``[n, d]`` against layer ``l``'s neurons' writes."""
        if self.sparse:
            return experts.layer_write_reads(self.layers[l], r)
        if self.neurons is not None:
            return times(r, self.neurons[l])
        return times(r, arch.mlp_write(self.layers[l]).to(r.device))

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

        def reaching(key: str, scale: str, l: int) -> torch.Tensor:
            v = cap[key, l][u]
            sc = self.scalars[l:M].prod()
            if sc != 1.0:
                v = v * sc
            return v * cap[scale, l][u][:, None] if (scale, l) in cap else v

        z = torch.cat([reaching("z", "attn", l) for l in range(nh)], 1) if nh else r_eff[:, :0]
        emb_v = cap["emb"][u] * self.scalars[:M].prod()
        each = (r_eff @ self.all_heads[:, :end]) * z
        heads = torch.zeros(len(r_eff), nh * self.n_heads, device=r_eff.device).index_add_(1, self.head_of[:end], each)
        pick = self.ov_pick(end)
        return {"r_eff": r_eff, "emb": (r_eff * emb_v).sum(-1), "const": r_eff @ self.bias_mid[M] + own, "heads": heads,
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

        def reaching(key: str, scale: str, l: int) -> torch.Tensor:
            v = cap[key, l][u]
            sc = self.scalars[l:M].prod()
            if sc != 1.0:
                v = v * sc
            return v * cap[scale, l][u][:, None] if (scale, l) in cap else v
        if not M:
            acts = x[:, :0]
        elif acts_raw is not None and all(("mlp", l) not in cap for l in range(M)) and (self.scalars[:M] == 1.0).all():
            acts = acts_raw
        else:
            acts = torch.cat([reaching("a", "mlp", l) for l in range(M)], 1)
        return split(rg, ru, x, inv, cap["emb"][u] * self.scalars[:M].prod(),
                     torch.cat([reaching("z", "attn", l) for l in range(nh)], 1) if nh else x[:, :0],
                     acts,
                     lambda r: self.neuron_reads(r, M), self.all_heads[:, :end],
                     self.head_of[:end], nh * self.n_heads, mlp.experts.act_fn if p.sparse else mlp_act(mlp),
                     self.bias_mid[M], b0, self.ov_pick(end))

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
        return {"g": g, "a": act(g), "emb": (r_eff * emb).sum(-1),
                "const": r_eff @ bias + b0 / g, "heads": heads,
                "mlp": downs(r_eff) * acts, "ov": ov(each, z) if ov else None}
    g, u = (rg * x).sum(-1) * inv[:, 0], (ru * x).sum(-1) * inv[:, 0]
    a = act(g) * u
    # By linearity, ½ (gx / g + ux / u) collapses into one effective read row r_eff = ½ inv (rg / g + ru / u),
    # halving the large [N, d] @ [d, M·f] and [N, d] @ [d, C] GEMMs exactly.
    r_eff = (0.5 * inv / g[:, None]) * rg + (0.5 * inv / u[:, None]) * ru
    each = (r_eff @ wos) * z
    heads = torch.zeros(len(rg), n_heads, device=z.device).index_add_(1, head_of, each)
    return {"g": g, "a": a, "emb": (r_eff * emb).sum(-1), "const": r_eff @ bias, "heads": heads,
            "mlp": downs(r_eff) * acts, "ov": ov(each, z) if ov else None}


def merged(rows: torch.Tensor, ids: torch.Tensor, vals: torch.Tensor, n_ids: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Entries ``(row, id, value)``, flat: the unique ``(row, id)`` with their values summed."""
    key = rows.long() * n_ids + ids.long()
    uniq, inv = key.unique(return_inverse=True)
    total = torch.zeros(len(uniq), dtype=vals.dtype).index_add_(0, inv, vals)
    return uniq // n_ids, uniq % n_ids, total


def top_by_row(rows: torch.Tensor, ids: torch.Tensor, vals: torch.Tensor, n_rows: int, k: int,
               score: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``([n_rows, k] ids, vals)``: each row's ``k`` entries by largest ``score`` (default ``|vals|``),
    ``−1`` and NaN where it has fewer."""
    score = vals.abs() if score is None else score
    first = score.argsort(descending=True, stable=True)
    order = first[rows[first].argsort(stable=True)]
    r = rows[order]
    counts = torch.bincount(r, minlength=n_rows)
    rank = torch.arange(len(r)) - (counts.cumsum(0)[r] - counts[r])
    keep = rank < k
    out_i, out_v = torch.full((n_rows, k), -1, dtype=ids.dtype), torch.full((n_rows, k), float("nan"), dtype=vals.dtype)
    out_i[r[keep], rank[keep]], out_v[r[keep], rank[keep]] = ids[order][keep], vals[order][keep]
    return out_i, out_v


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
    wi, wl = top_by_row(rows, uids, lift, n_rows, TOP)
    return wi, wl, top_by_row(rows, uids, co, n_rows, TOP, score=lift)[1]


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
    ok = ids >= 0
    P = arch.n_poles(MODEL) if P is None else P
    layer, row = ids.div(P * f, rounding_mode="floor"), ids % (P * f)
    cols[f"{name}_layer"] = fixed(torch.where(ok, layer, -1).to(torch.int16))
    cols[f"{name}_neuron"] = fixed(torch.where(ok, row % f, -1).to(neuron_dtype(f)))
    cols[f"{name}_pole"] = fixed(torch.where(ok, 1 - 2 * (row // f), 0).to(torch.int8))
    cols[f"{name}_{value_name}"] = fixed(value.float())


def acts_column(layer: int, name: str) -> torch.Tensor:
    return torch.from_numpy(pq.read_table(neuron_table("acts", layer), columns=[name]).column(0).to_numpy().copy()).float()


class Sources:
    """The ``mlp_neurons/sources`` tables, filled over a forward pass: ``locate`` a batch's firings, run the stack, ``split``
    them."""

    def __init__(self, stack, layers: list[int], dev, positions: int):
        self.stack, self.layers, self.dev, self.flow = stack, layers, dev, Stream(stack)
        self.ov_width = self.flow.ov_width  # (the flow goes with the stack, before the tables)
        self.rate_floor = 1 / positions  # a pole seen firing at all fires at least once
        self.L, self.f, self.H = len(stack.layers), self.flow.f, self.flow.n_heads  # f: a sparse layer's experts' and shared
        # expert's neurons (the config's is a dense MLP's); heads on the grid
        self.P = arch.n_poles(MODEL)
        self.act_top = torch.stack([acts_column(l, "act_top") for l in range(self.L)]).to(dev)  # [L, P·f]
        self.rate = torch.stack([acts_column(l, "rate") for l in range(self.L)]).to(dev)  # [L, P·f]
        # Pre-split per-pole thresholds and inverse rates by sign (avoids materializing [N, M·f] int64 pole ids).
        at_p = self.act_top.view(self.L, self.P, self.f)
        rt_p = self.rate.view(self.L, self.P, self.f).clamp_min(self.rate_floor)
        self.thresh_pos = (FIRE * at_p[:, 0]).reshape(-1)
        self.inv_rate_pos = (1.0 / rt_p[:, 0]).reshape(-1)
        if self.P == 2:
            self.thresh_neg = (FIRE * at_p[:, 1]).reshape(-1)
            self.inv_rate_neg = (1.0 / rt_p[:, 1]).reshape(-1)
        self.act_top = self.act_top.flatten()
        self.rate = self.rate.flatten()
        self.plan, self.doc_cpu = {}, {}
        for l in layers:
            t = pq.read_table(neuron_table("acts", l), columns=["top_doc", "top_pos", "top_val"])
            doc, pos, row = firing_plan(column(t, "top_doc", N_CONTEXTS).long(), column(t, "top_pos", N_CONTEXTS).long(), column(t, "top_val", N_CONTEXTS))
            self.doc_cpu[l] = doc.cpu()
            self.plan[l] = (doc.to(dev), pos.to(dev), row.to(dev))
        self.cap = {}
        self.rate_cpu = self.rate.cpu()
        self.held = {l: Held(self.plan[l][2], self.P * self.f, bool(self.ov_width)) for l in layers}  # the lists, on the CPU
        rows, nh = self.P * self.f, lambda l: l + (not self.flow.parallel)  # a layer's poles; the layers whose heads reach its MLP
        # Keep small dense accumulators on device; keep `heads` on device when total footprint fits comfortably.
        heads_bytes = sum(rows * nh(l) * self.H * 4 for l in layers)
        heads_dev = dev if (not self.flow.sparse and heads_bytes <= 4 * 2**30) else "cpu"
        self.heads_dev = heads_dev
        self.dense = {l: {"heads": torch.zeros(rows, nh(l) * self.H, device=heads_dev),
                          "emb": torch.zeros(rows, device=dev), "mlp": torch.zeros(rows, device=dev),
                          "const": torch.zeros(rows, device=dev), "n": torch.zeros(rows, device=dev),
                          "err": torch.zeros((), device=dev)} for l in layers}
        self.at, self.pending = None, {}

    def hooks(self) -> list:
        return self.flow.hooks(self.cap, lambda h: h[self.at])

    def locate(self, a: int, b: int, T: int) -> None:
        """Documents ``a..b`` (rows ``0..``, ``T`` tokens): the positions some firing sits at, for the hooks to keep."""
        slices = {}
        for l in self.layers:
            doc, pos, row = self.plan[l]
            lo, hi = int(torch.searchsorted(self.doc_cpu[l], a)), int(torch.searchsorted(self.doc_cpu[l], b))
            slices[l] = (doc[lo:hi] - a, pos[lo:hi], row[lo:hi], lo)
        keys = torch.cat([s[0].long() * T + s[1].long() for s in slices.values()]) if slices else torch.zeros(0, dtype=torch.long, device=self.dev)
        uniq, inv = keys.unique(return_inverse=True)
        self.at = (uniq // T, uniq % T)
        self.pending, start = {}, 0
        for l, s in slices.items():
            self.pending[l] = (s[2], inv[start:start + len(s[0])], s[3])  # rows, positions, the first's plan index
            start += len(s[0])

    @torch.inference_mode()
    def split(self) -> None:
        if self.flow.sparse:
            self._split_sparse()
        else:
            for M, (row, u, lo) in self.pending.items():
                step = max(1, PIECE // max(1, M * self.f))  # firings at a time (each one's split is its own)
                for i in range(0, len(row), step):
                    self.layer(M, row[i:i + step], u[i:i + step], torch.arange(lo + i, lo + min(i + step, len(row))))
        self.cap.clear()
        for M, (row, _, lo) in self.pending.items():
            self.held[M].finish(lo, lo + len(row), self.dense[M]["n"], self.rate_cpu, self.rate_floor)

    def base(self, M: int, row: torch.Tensor, u: torch.Tensor) -> dict:
        """``Stream.neuron_base`` for the rows ``row`` of layer ``M``'s table firing at ``u``: a pole's read."""
        return self.flow.neuron_base(self.cap, M, row % self.f, u)

    def _split_sparse(self) -> None:
        """Active-expert sparse split: sweeps upstream layers ``l = 0..max(M)-1`` once across all target layers in the
        batch, multiplying only the ``k`` routed experts (plus shared expert) at each firing and streaming top-``RANK``
        ``driven`` and top-``RANK_WITH`` ``fires-with`` without materializing dense ``[N, M·f]`` tensors."""
        cap, dev, f, P = self.cap, self.dev, self.f, self.P
        entries = []  # (M, r_gpu, u, r_eff, non_neuron_sum)
        for M in sorted(self.pending):
            row, u, lo = self.pending[M]
            if not len(row):
                continue
            r_gpu = row.long()
            base = self.base(M, r_gpu, u)
            d = self.dense[M]
            d["heads"].index_add_(0, r_gpu if self.heads_dev == dev else r_gpu.cpu(),
                                  base["heads"] if self.heads_dev == dev else base["heads"].cpu())
            d["emb"].index_add_(0, r_gpu, base["emb"])
            d["const"].index_add_(0, r_gpu, base["const"])
            d["n"].index_add_(0, r_gpu, torch.ones(len(r_gpu), device=dev))
            if base["ov"] is not None:
                self.held[M].put(torch.arange(lo, lo + len(row)), "ov", *base["ov"])
            non_n = base["emb"] + base["const"] + base["heads"].sum(1)
            if M == 0:
                d["err"] = torch.maximum(d["err"], (non_n - 1).abs().amax())
            else:
                entries.append((M, r_gpu, u, base["r_eff"], non_n))
        if not entries:
            return
        all_r = torch.cat([e[3] for e in entries])
        all_u = torch.cat([e[2] for e in entries])
        N_tot = len(all_r)
        max_M = entries[-1][0]
        slices_M = []
        pos0 = 0
        for M, r_gpu, _, _, non_n in entries:
            slices_M.append((M, pos0, pos0 + len(r_gpu), r_gpu, non_n))
            pos0 += len(r_gpu)
        has_scalars = bool((self.flow.scalars[:max_M] != 1.0).any())
        if has_scalars:
            all_M = torch.cat([torch.full((b - a,), M, dtype=torch.long, device=dev) for M, a, b, _, _ in slices_M])
            sc_cum = torch.cat([torch.ones(1, device=dev), self.flow.scalars.cumprod(0)])
        nsum = torch.zeros(N_tot, device=dev)
        drv_abs = torch.full((N_tot, RANK), -1.0, device=dev)
        drv_val = torch.zeros(N_tot, RANK, device=dev)
        drv_pid = torch.full((N_tot, RANK), -1, dtype=torch.int32, device=dev)
        wit_lift = torch.zeros(N_tot, RANK_WITH, device=dev)
        wit_pid = torch.full((N_tot, RANK_WITH), -1, dtype=torch.int32, device=dev)
        ei = 0
        for l in range(max_M):
            while ei < len(slices_M) and slices_M[ei][0] <= l:
                ei += 1
            if ei >= len(slices_M):
                break
            offset = slices_M[ei][1]
            r = all_r[offset:]
            u = all_u[offset:]
            N = len(r)
            picked = cap["a", l]
            exp_u, act_u, sh_u = picked.active()
            U, k = exp_u.shape
            E, I = picked.r.E, picked.r.I
            exp = exp_u[u]
            dots, sh_dots = experts.active_write_reads(self.stack.layers[l], r, exp)
            if ("mlp", l) in cap:
                ms = cap["mlp", l][u]
                dots = dots * ms[:, None, None]
                if sh_dots is not None:
                    sh_dots = sh_dots * ms[:, None]
            if has_scalars:
                sc = sc_cum[all_M[offset:]] / sc_cum[l]
                dots = dots * sc[:, None, None]
                if sh_dots is not None:
                    sh_dots = sh_dots * sc[:, None]
            act = act_u[u]
            i_range = torch.arange(I, device=dev)
            routed_col = (exp[:, :, None] * I + i_range).view(N, k * I)
            routed_c = (dots * act).view(N, k * I)
            routed_a = act.view(N, k * I)
            if sh_u is not None:
                sh_a = sh_u[u]
                sh_col = torch.arange(E * I, f, device=dev).expand(N, -1)
                contrib = torch.cat([routed_c, sh_dots * sh_a], 1)
                col = torch.cat([routed_col, sh_col], 1)
                act_f = torch.cat([routed_a, sh_a], 1)
            else:
                contrib, col, act_f = routed_c, routed_col, routed_a
            nsum[offset:] += contrib.sum(1)
            kl = min(RANK, contrib.shape[1])
            top_a, top_j = contrib.abs().topk(kl, dim=1)
            top_v = contrib.gather(1, top_j)
            top_c = col.gather(1, top_j)
            top_p = (l * P * f + top_c + (f * (act_f.gather(1, top_j) < 0).long() if P == 2 else 0)).int()
            ma = torch.cat([drv_abs[offset:], top_a], 1)
            mv = torch.cat([drv_val[offset:], top_v], 1)
            mp = torch.cat([drv_pid[offset:], top_p], 1)
            best_a, best_i = ma.topk(RANK, dim=1)
            drv_abs[offset:] = best_a
            drv_val[offset:] = mv.gather(1, best_i)
            drv_pid[offset:] = mp.gather(1, best_i)
            # Fires-with at layer l: computed once over unique positions U, then merged into active firings.
            col_u = (exp_u[:, :, None] * I + i_range).view(U, k * I)
            act_uf = act_u.view(U, k * I)
            if sh_u is not None:
                col_u = torch.cat([col_u, torch.arange(E * I, f, device=dev).expand(U, -1)], 1)
                act_uf = torch.cat([act_uf, sh_u], 1)
            tp = self.thresh_pos[l * f:(l + 1) * f]
            irp = self.inv_rate_pos[l * f:(l + 1) * f]
            if P == 2:
                neg_u = act_uf < 0
                tn = self.thresh_neg[l * f:(l + 1) * f]
                irn = self.inv_rate_neg[l * f:(l + 1) * f]
                th_u = torch.where(neg_u, tn[col_u], tp[col_u])
                fires_u = (act_uf.abs() >= th_u) & (th_u > 0)
                ir_u = torch.where(neg_u, irn[col_u], irp[col_u])
            else:
                neg_u = None
                th_u = tp[col_u]
                fires_u = (act_uf >= th_u) & (th_u > 0)
                ir_u = irp[col_u]
            max_fires = int(fires_u.sum(1).max()) if U else 0
            if max_fires > 0:
                kw = min(RANK_WITH, max_fires)
                wl_u, wj_u = torch.where(fires_u, ir_u, 0.0).topk(kw, dim=1)
                wc_u = col_u.gather(1, wj_u)
                wp_u = (l * P * f + wc_u + (f * neg_u.gather(1, wj_u).long() if neg_u is not None else 0)).int()
                ml = torch.cat([wit_lift[offset:], wl_u[u]], 1)
                mp = torch.cat([wit_pid[offset:], wp_u[u]], 1)
                best_l, best_i = ml.topk(RANK_WITH, dim=1)
                wit_lift[offset:] = best_l
                wit_pid[offset:] = mp.gather(1, best_i)
        for M, a_m, b_m, r_gpu, non_n in slices_M:
            d = self.dense[M]
            nm = nsum[a_m:b_m]
            d["mlp"].index_add_(0, r_gpu, nm)
            d["err"] = torch.maximum(d["err"], (non_n + nm - 1).abs().amax())
            dp, dv = drv_pid[a_m:b_m], drv_val[a_m:b_m]
            K_m = int((dp[0] >= 0).sum())
            idx = torch.arange(self.pending[M][2], self.pending[M][2] + len(r_gpu))
            self.held[M].put(idx, "driven", dp[:, :K_m], dv[:, :K_m])
            self.held[M].put(idx, "with", torch.where(wit_lift[a_m:b_m] > 0, wit_pid[a_m:b_m], -1))

    def _col_to_pid(self, col: torch.Tensor, neg: torch.Tensor | None) -> torch.Tensor:
        f = self.f
        pid = (col // f) * (self.P * f) + (col % f)
        return pid + f * neg.long() if neg is not None else pid

    def layer(self, M: int, row: torch.Tensor, u: torch.Tensor, idx: torch.Tensor) -> None:
        """Layer ``M``'s firings at rows ``row``, positions ``u``: the plan's firings ``idx``."""
        cap, f = self.cap, self.f
        acts = torch.cat([cap["a", l][u] for l in range(M)], 1) if M else None  # [N, M·f], reused by flow.sources
        s = self.flow.sources(cap, M, row.long() % f, u, acts_raw=acts)
        d = self.dense[M]
        r_gpu = row.long()
        d["heads"].index_add_(0, r_gpu if self.heads_dev == self.dev else r_gpu.cpu(),
                              s["heads"] if self.heads_dev == self.dev else s["heads"].cpu())
        nsum = s["mlp"].sum(1)
        d["emb"].index_add_(0, r_gpu, s["emb"])
        d["mlp"].index_add_(0, r_gpu, nsum)
        d["const"].index_add_(0, r_gpu, s["const"])
        d["n"].index_add_(0, r_gpu, torch.ones(len(r_gpu), device=self.dev))
        d["err"] = torch.maximum(d["err"], (s["emb"] + s["const"] + s["heads"].sum(1) + nsum - 1).abs().amax())
        if s["ov"] is not None:
            self.held[M].put(idx, "ov", *s["ov"])
        if M == 0:
            return
        Mf = M * f
        top = s["mlp"].abs().topk(min(RANK, Mf), dim=1).indices
        if self.P == 2:
            neg = acts < 0
            top_pid = self._col_to_pid(top, neg.gather(1, top))
            thresh = torch.where(neg, self.thresh_neg[:Mf], self.thresh_pos[:Mf])
            fires = (acts.abs() >= thresh) & (thresh > 0)
            inv_rate = torch.where(neg, self.inv_rate_neg[:Mf], self.inv_rate_pos[:Mf])
        else:
            neg = None
            top_pid = top
            thresh = self.thresh_pos[:Mf]
            fires = (acts >= thresh) & (thresh > 0)
            inv_rate = self.inv_rate_pos[:Mf]
        self.held[M].put(idx, "driven", top_pid, s["mlp"].gather(1, top))
        # Sparse fires-with: when few columns fire per row (typical), filter via nonzero instead of dense topk over M·f.
        lift = torch.where(fires, inv_rate, 0.0)
        top_w = lift.topk(min(RANK_WITH, Mf), dim=1).indices
        n, k = fires.gather(1, top_w).nonzero(as_tuple=True)
        col_w = top_w[n, k]
        pid_w = torch.full(top_w.shape, -1, dtype=torch.int32, device=top_w.device)
        pid_w[n, k] = self._col_to_pid(col_w, neg[n, col_w] if neg is not None else None).int()
        self.held[M].put(idx, "with", pid_w)

    def state(self) -> dict:
        dense = {l: {k: v.cpu() for k, v in d.items()} for l, d in self.dense.items()}
        return {"dense": dense, "held": self.held}

    def load(self, state: dict) -> None:
        self.dense = {}
        for l, d in state["dense"].items():
            err = d["err"]
            err = torch.tensor(max(err) if err else 0.0, device=self.dev) if isinstance(err, list) else err.to(self.dev)
            self.dense[l] = {
                "heads": d["heads"].to(self.heads_dev),
                "emb": d["emb"].to(self.dev), "mlp": d["mlp"].to(self.dev),
                "const": d["const"].to(self.dev), "n": d["n"].to(self.dev), "err": err,
            }
        self.held = state["held"]

    def table(self, M: int) -> dict:
        f, H = self.f, self.H
        d = {k: v.cpu() for k, v in self.dense[M].items()}
        n = d["n"].clamp_min(1)
        cols = neuron_keys(M, f) | {"n_contexts": pa.array(d["n"].numpy(), pa.int16())}
        for k in SHARES:
            cols[f"{k}_share"] = pa.array((d[k] / n).numpy())
        mean_heads = d["heads"] / n[:, None]
        cols["head_share"] = pa.array(mean_heads.sum(1).numpy())
        head_list(cols, "driven", mean_heads, H, d["n"] == 0)  # no firing: no sources
        held = self.held[M]
        held.flush(d["n"], self.rate_cpu, self.rate_floor)
        pole_list(cols, "driven_mlp", *held.out["driven"], "share", f)
        if self.ov_width:
            pole_list(cols, "driven_ov", *held.out["ov"], "share", self.ov_width, P=2)
        wi, wl, wc = held.out["with"]
        pole_list(cols, "with_mlp", wi, wl, "lift", f)
        cols["with_mlp_co"] = fixed(wc.float())
        return cols


class ExpertSources(Sources):
    """The ``experts/sources`` table (``17_firings.py --parts experts``): what drives each expert of a sparse MLP at its
    first ``N_CONTEXTS`` top firings (``06_activations.py``: by the norm of its output), through its two inputs, each a
    read of the residual entering the MLP at the firing, split as an MLP neuron's is (``Sources``, over the active experts
    upstream).

    - **Output** (``o``): with RelP's factors held (the activation's ratio and the half rule, as for an MLP neuron), the
      expert's output ``o = W_down,e a`` is linear in the residual; a source's share is its part of ``o`` along ``o``,
      ``Σ_i λ_i a_i,X`` with ``λ_i = ⟨w_i, o⟩ / |o|²``, one row ``Σ_i λ_i (cg_i r_gate,i + cu_i r_up,i)`` (``cg = ½ a / g``,
      ``cu = ½ act(g)``: ``experts.factors``' without the routing weight, which cancels). The shares sum to 1.
    - **Router** (``r``): the expert's router logit's margin over the mean of the layer's experts', ``(W_r[e] − W̄_r) ·
      x̂``, the part of its logit that sets the softmax (a vector added to every row changes no routing), split over the
      sources and divided by the margin: the shares sum to 1, exactly for the margin and to first order for the routing.

    A table row's rows here are ``e`` (output) and ``E + e`` (router) of its layer; each firing is planned twice."""
    channels = ("o", "r")

    def __init__(self, stack, dev, positions: int, plan: dict[int, tuple], E: int):
        """``plan``: per layer ``(doc, pos, expert)``, sorted by document (``firings.firing_plan``), the documents
        counted in the pass's list."""
        super().__init__(stack, [], dev, positions)
        self.E, self.layers = E, sorted(plan)
        for l, (doc, pos, row) in plan.items():
            order = torch.cat([doc, doc]).argsort(stable=True)
            d_ord = torch.cat((doc, doc))[order]
            self.doc_cpu[l] = d_ord.cpu()
            self.plan[l] = (d_ord.to(dev), torch.cat((pos, pos))[order].to(dev), torch.cat((row, row + E))[order].to(dev))
        self.held = {l: Held(self.plan[l][2], 2 * E, bool(self.ov_width)) for l in self.layers}
        self.heads_dev = "cpu"
        nh = lambda l: l + (not self.flow.parallel)
        self.dense = {l: {"heads": torch.zeros(2 * E, nh(l) * self.H), "emb": torch.zeros(2 * E, device=dev),
                          "mlp": torch.zeros(2 * E, device=dev), "const": torch.zeros(2 * E, device=dev),
                          "n": torch.zeros(2 * E, device=dev), "err": torch.zeros((), device=dev)} for l in self.layers}

    def base(self, M: int, row: torch.Tensor, u: torch.Tensor) -> dict:
        flow, E = self.flow, self.E
        lay = flow.layers[M]
        x, inv, gamma = flow.mlp_input(self.cap, M, u)
        xn = (x - x.mean(-1, keepdim=True) if flow.centred else x) * inv  # the norm's input, scaled (γ in the rows)
        e, out = row % E, row < E
        r_eff = torch.empty_like(x)
        ex = lay.mlp.experts
        I = ex.intermediate_dim
        for k in e[out].unique().tolist():  # the output: one row a firing, from the expert's neurons
            idx = (out & (e == k)).nonzero().squeeze(1)
            gu = ex.gate_up_proj[k].to(x.device, torch.float32, non_blocking=True) * gamma  # [2I, d] (an offloaded layer's from the host)
            g, up = (xn[idx] @ gu.T).split(I, 1)
            act = ex.act_fn(g)
            a = act * up
            Wd = ex.down_proj[k].to(x.device, torch.float32, non_blocking=True)  # [d, I]
            o = a @ Wd.T
            lam = (o @ Wd) / o.pow(2).sum(1, keepdim=True)  # [n, I]: each neuron's write along the output
            cg = torch.where(g != 0, 0.5 * a / g.where(g != 0, torch.ones_like(g)), torch.zeros_like(g))
            r_eff[idx] = ((lam * cg) @ gu[:I] + (lam * 0.5 * act) @ gu[I:]) * inv[idx]
        if (~out).any():  # the router's margin over its experts' mean
            W = lay.mlp.gate.weight.to(x.device, torch.float32, non_blocking=True) * gamma
            rows = (W - W.mean(0))[e[~out]]
            m = (rows * xn[~out]).sum(-1)
            r_eff[~out] = rows * (inv[~out] / m[:, None])
        if flow.centred:
            r_eff = r_eff - r_eff.mean(-1, keepdim=True)
        return flow.read_parts(self.cap, M, u, r_eff, torch.zeros(len(row), device=x.device))

    def table(self, M: int) -> dict:
        """Layer ``M``'s rows of ``experts/sources``: per channel the shares and lists of a head's (``HeadSources``), and
        ``with_mlp_*``, the MLP neuron poles firing at the firings."""
        E, f, H = self.E, self.f, self.H
        d = {k: v.cpu() for k, v in self.dense[M].items()}
        n = d["n"].clamp_min(1)
        cols = expert_keys([M], E) | {"n_contexts": pa.array(d["n"][:E].numpy(), pa.int16())}
        held = self.held[M]
        held.flush(d["n"], self.rate_cpu, self.rate_floor)
        for c, name in enumerate(self.channels):
            rows = slice(c * E, (c + 1) * E)
            nc = n[rows]
            for k in SHARES:
                cols[f"{name}_{k}_share"] = pa.array((d[k][rows] / nc).numpy())
            mean_heads = d["heads"][rows] / nc[:, None]
            cols[f"{name}_head_share"] = pa.array(mean_heads.sum(1).numpy())
            head_list(cols, f"{name}_driven", mean_heads, H, d["n"][rows] == 0)
            pole_list(cols, f"{name}_driven_mlp", *(x[rows] for x in held.out["driven"]), "share", f)
            if self.ov_width:
                pole_list(cols, f"{name}_driven_ov", *(x[rows] for x in held.out["ov"]), "share", self.ov_width, P=2)
        wi, wl, wc = (x[:E] for x in held.out["with"])  # the output's rows: one per firing
        pole_list(cols, "with_mlp", wi, wl, "lift", f)
        cols["with_mlp_co"] = fixed(wc.float())
        return cols


class _DocPicked:
    """Zero-copy per-document view into a batch's ``experts.Picked`` (for batched ``HeadSources.run``)."""

    def __init__(self, picked: experts.Picked, off: int, length: int):
        self.picked, self.off, self.length, self.r = picked, off, length, picked.r

    def active(self):
        exp, act, sh = self.picked.active()
        sl = slice(self.off, self.off + self.length)
        return exp[sl], act[sl], None if sh is None else sh[sl]

    def __getitem__(self, u):
        return self.picked[u + self.off]


class HeadSources:
    """The ``heads/sources`` table: what drives each head at its first ``N_CONTEXTS`` top firings, per channel (module docstring).
    Every document with such a firing goes through the stack alone; ``run``, then ``table`` and ``summary``."""

    channels = CHANNELS

    def __init__(self, stack, dev, positions: int):
        self.setup(stack, dev, positions)
        t = pq.read_table(head_table("acts"), columns=["top_doc", "top_pos", "top_val"])
        self.doc, self.pos, row = firing_plan(column(t, "top_doc", N_CONTEXTS).long(), column(t, "top_pos", N_CONTEXTS).long(), column(t, "top_val", N_CONTEXTS))
        self.row = head_rows()[row.long()]  # the table's rows on the grid
        self.accumulators(self.H)

    def setup(self, stack, dev, positions: int) -> None:
        self.stack, self.dev, self.flow = stack, dev, Stream(stack)
        self.ov_width = self.flow.ov_width  # (the flow goes with the stack, before the tables)
        self.L, self.f, self.H = len(stack.layers), self.flow.f, self.flow.n_heads  # f: a sparse layer's experts' and shared
        # expert's neurons (the config's is a dense MLP's); heads on the grid
        self.P = arch.n_poles(MODEL)
        self.rate_floor = 1 / positions
        act_top = torch.stack([acts_column(l, "act_top") for l in range(self.L)]).to(dev)  # [L, P·f]
        rate = torch.stack([acts_column(l, "rate") for l in range(self.L)]).to(dev)  # [L, P·f]
        at_p = act_top.view(self.L, self.P, self.f)
        rt_p = rate.view(self.L, self.P, self.f).clamp_min(self.rate_floor)
        self.thresh_pos = (FIRE * at_p[:, 0]).reshape(-1)
        self.inv_rate_pos = (1.0 / rt_p[:, 0]).reshape(-1)
        if self.P == 2:
            self.thresh_neg = (FIRE * at_p[:, 1]).reshape(-1)
            self.inv_rate_neg = (1.0 / rt_p[:, 1]).reshape(-1)
        self.act_top = act_top.flatten()
        self.rate = rate.flatten()

    def accumulators(self, per_layer: int) -> None:
        """Sums over the firings of ``per_layer`` rows a layer (a head's, an OV neuron pole's)."""
        n, self.per_layer = self.L * per_layer, per_layer
        self.count = torch.zeros(n)
        self.dense = {c: {"emb": torch.zeros(n), "mlp": torch.zeros(n), "const": torch.zeros(n),
                          "heads": torch.zeros(n, self.L * self.H)} for c in self.channels}
        # what each channel's parts sum to over a row's firings, the shares' denominator: a firing each, or (an OV
        # neuron's gate) its pre-activation's size, so a firing whose gate sits near σ(0) weighs what its gate does
        self.weight = {c: torch.zeros(n) for c in self.channels}
        # per layer, per batch: (rows, ids, values) of the neurons and OV neurons driving them; fires-with (rows, ids)
        self.sparse = {**{c: defaultdict(list) for c in self.channels}, "with": defaultdict(list)}
        self.ov = {c: defaultdict(list) for c in self.channels}
        self.err = {c: torch.zeros(self.L) for c in self.channels}  # per layer, the largest departure from the weight

    def input_hooks(self, cap: dict, at: Callable = lambda h: h[0], stream: bool = True,
                    only_layers: set[int] | list[int] | None = None) -> list:
        """The stream's hooks over a pass's every position (``at``: the first document, or the batch; not with ``stream``
        False), and ``("y", l)``, the residual the heads read: their input norm's input, or the layer's."""
        hooks = self.flow.hooks(cap, at) if stream else []
        want = None if only_layers is None else set(only_layers)
        for l, lay in enumerate(self.flow.layers):
            if want is not None and l not in want:
                continue
            ln = _input_norm(lay)
            hooks.append(ln.register_forward_pre_hook(lambda mod, a, l=l: cap.__setitem__(("y", l), at(a[0]).float())) if ln is not None
                         else lay.register_forward_pre_hook(lambda mod, a, kw, l=l: cap.__setitem__(
                             ("y", l), at(a[0] if a else kw["hidden_states"]).float()), with_kwargs=True))
        return hooks

    def input_scale(self, y: torch.Tensor, M: int) -> torch.Tensor:
        """``[..., T, 1]``: layer ``M``'s input norm's scale over the residual ``y`` ``[..., T, d]`` entering its mixer."""
        ln = _input_norm(self.flow.layers[M])
        yc = y - y.mean(-1, keepdim=True) if self.flow.centred else y
        return torch.ones_like(y[..., :1]) if ln is None else torch.rsqrt(yc.pow(2).mean(-1, keepdim=True) + norm_eps(ln))

    def reads(self, m: layers.Attention, M: int, h: int, t: int, inv: torch.Tensor) -> dict:
        """Per channel, ``(R [n, d], pos [n], const)``: the reads of the residual entering layer ``M``, each at its position,
        and the read's own constant (its projection's and the norm's biases), whose sum over the sources is 1. ``m``: the
        layer's ``attention_map``, ``inv`` ``[T, 1]`` the input norm's scale."""
        lay = self.flow.layers[M]
        at, ln = attention(lay), _input_norm(lay)
        gamma = 1.0 if ln is None else norm_weight(ln).float()
        hd = at.head_dim if hasattr(at, "head_dim") else at.head_size
        g = getattr(at, "num_key_value_groups", 1)
        kv, dev = h // g, self.dev
        query = h % g * inv.shape[0] + t
        q, p, k, v = m.qr[kv, query].float(), m.p[kv, query, :t + 1].float(), m.kr[kv, :t + 1].float(), m.vn[kv, :t + 1].float()

        def back(w, y):  # a read y of a projection's output, as a read of its input (centred, where the norm centres)
            r = (y @ w.float()) * gamma
            return r - r.mean(-1, keepdim=True) if self.flow.centred else r
        start = self.flow.head_end[M - 1] if M else 0
        w = self.flow.all_heads[:, start + h * hd:start + (h + 1) * hd]
        if m.sg is not None:  # gated attention: the gate at the query, held
            w = w * m.sg[t, h * hd:(h + 1) * hd]
        o = w @ (p @ v)
        c = w.T @ o / o.pow(2).sum()
        if m.wqkv is not None:  # GPT-NeoX's fused projection: per head the query, key, value rows
            W, B = m.wqkv.view(-1, 3, hd, m.wqkv.shape[-1]), at.query_key_value.bias
            Wq, Wk, Wv = W[h, 0], W[kv, 1], W[kv, 2]
            bq, bk, bv = (None, None, None) if B is None else B.float().view(-1, 3, hd)[[h, kv, kv], [0, 1, 2]]
        else:
            rows = lambda W, i: W[i * hd:(i + 1) * hd]
            Wq = m.wq[2 * h * hd:(2 * h + 1) * hd] if m.sg is not None else rows(m.wq, h)  # gated: the query rows, then the gate's
            Wk, Wv = rows(m.wk, kv), rows(m.wk if m.wv is None else m.wv, kv)
            bias = lambda mod, i: None if mod is None or mod.bias is None else rows(mod.bias.float(), i)
            bq, bk, bv = bias(at.q_proj, h), bias(at.k_proj, kv), bias(getattr(at, "v_proj", None) or at.k_proj, kv)
        beta = getattr(ln, "bias", None) if ln is not None else None

        def own(W, b):  # the projection's output for a zero residual: W β + b
            out = torch.zeros(hd, device=dev) if b is None else b
            return out if beta is None else out + W.float() @ beta.float()
        scaled = lambda r, *i: 1.0 if r is None else r[*i, 0]
        V = (p * scaled(m.rv, torch.arange(t + 1, device=dev), kv) * inv[:t + 1, 0])[:, None] * back(Wv, c)[None]
        s = p[1:].argmax() + 1  # the most attended key past the sink
        margin = (k[s] - k[1:].mean(0)) * m.scale
        size = (q * margin).sum()
        mq = layers._rope(margin, m.cos[t, 0], -m.sin[t, 0])  # the margin as a read of the query, before RoPE
        wq, rq = _per_head(m.wqn, m.rq, h, t, hd)
        Q = back(Wq, mq * wq)[None] * rq * inv[t, 0] / size
        keys = torch.arange(1, t + 1, device=dev)
        weight = torch.full((t,), -1.0 / t, device=dev)
        weight[s - 1] += 1
        qk = layers._rope(q.expand(t, -1), m.cos[keys, 0], -m.sin[keys, 0])  # the query as a read of each key, before RoPE
        wk, rk = _per_head(m.wkn, m.rk, kv, keys, hd)
        if m.key_shift:
            ks = m.key_shift
            K = torch.zeros(t + 1, Wk.shape[1], device=dev)
            w_cur = (weight * rk * inv[keys, 0] * m.scale / size)[:, None]
            w_prev = (weight * rk * inv[keys - 1, 0] * m.scale / size)[:, None]
            wk_prev = wk if isinstance(wk, float) else wk[:ks]
            wk_cur = wk if isinstance(wk, float) else wk[ks:]
            K[1:] += back(Wk[ks:], qk[:, ks:] * wk_cur) * w_cur
            K[:-1] += back(Wk[:ks], qk[:, :ks] * wk_prev) * w_prev
            k_pos = torch.arange(t + 1, device=dev)
        else:
            K = back(Wk, qk * wk)
            K = K * (weight * rk * inv[keys, 0] * m.scale / size)[:, None]
            k_pos = keys
        consts = ((c * own(Wv, bv)).sum(), (mq * own(Wq, bq)).sum() / size,  # (no biases, no LayerNorm: zero)
                  (weight * (qk @ own(Wk, bk))).sum() * m.scale / size)
        return {"v": (V, torch.arange(t + 1, device=dev), consts[0]), "q": (Q, torch.tensor([t], device=dev), consts[1]),
                "k": (K, k_pos, consts[2])}

    def delta_reads(self, d: layers.DeltaPattern, M: int, h: int, t: int, inv: torch.Tensor) -> dict:
        """A DeltaNet head's value channel (module docstring), as ``reads``'s: the reads of the residual entering layer
        ``M`` at every position up to ``t``. ``d``: the document's ``delta_pattern``, ``inv`` ``[T, 1]`` the input norm's
        scale."""
        lay = self.flow.layers[M]
        la, ln, g = anatomy.module(lay, anatomy.parts(lay).mixer), _input_norm(lay), arch.layout(MODEL)[M]
        gamma = 1.0 if ln is None else norm_weight(ln).float()
        dv, kd2 = g.head_dim, 2 * la.key_dim
        start = self.flow.head_end[M - 1] if M else 0
        w = self.flow.all_heads[:, start + h * dv:start + (h + 1) * dv] * d.gate[0, t, h]  # the gate at the query, held
        cols = slice(kd2 + h * dv, kd2 + (h + 1) * dv)  # the head's value channels of the convolution
        sv = torch.sigmoid(d.c[0, :t + 1, cols])  # SiLU's ratio, held
        v = sv * d.c[0, :t + 1, cols]
        o = w @ (d.A[0, h, t, :t + 1] @ v)
        c = w.T @ o / o.pow(2).sum()
        coef = layers._conv_t((d.A[0, h, t, :t + 1, None] * sv)[None], la.conv1d.weight.squeeze(1)[cols].float())[0]
        R = (coef * c) @ layers.delta_parts(la).qkv[cols].float() * gamma * inv[:t + 1]
        return {"v": (R, torch.arange(t + 1, device=self.dev), torch.zeros((), device=self.dev))}

    def split(self, cap: dict, M: int, R: torch.Tensor, pos: torch.Tensor) -> tuple:
        """``(embedding, heads [M·H], neurons [M·P·f], ov, const)``: each source's part of a read ``R`` at ``pos``, the
        neurons in the pole their activation's sign gives, the OV neurons' largest (``Stream.ov_top``, or ``None``)
        and the residual's constant (its writes' biases)."""
        s = self.flow.scalars
        e = (R * cap["emb"][pos]).sum() * s[:M].prod()
        b = (R * self.flow.bias_in[M]).sum()
        if not M:
            return e, torch.zeros(0, device=self.dev), torch.zeros(0, device=self.dev), None, b
        reach = lambda key, scale, l: cap[key, l][pos] * s[l:M].prod() * (cap[scale, l][pos][:, None] if (scale, l) in cap else 1)
        z = torch.cat([reach("z", "attn", l) for l in range(M)], 1)
        C = self.flow.head_end[M - 1]
        each = (R @ self.flow.all_heads[:, :C]) * z
        heads = torch.zeros(M * self.H, device=self.dev).index_add_(0, self.flow.head_of[:C], each.sum(0))
        ov = self.flow.ov_top((each * (z > 0)).sum(0)[None], (each * (z < 0)).sum(0)[None], C) if self.flow.ov_width else None
        if self.flow.sparse:
            parts = []
            for l in range(M):
                lay = self.flow.layers[l]
                picked = cap["a", l]
                exp_u, act_u, sh_u = picked.active()
                exp_p, act_p = exp_u[pos], act_u[pos]
                sc = s[l:M].prod()
                R_l = R * sc if sc != 1.0 else R
                if ("mlp", l) in cap:
                    R_l = R_l * cap["mlp", l][pos][:, None]
                dots, sh_dots = experts.active_write_reads(lay, R_l, exp_p)
                E, I = picked.r.E, picked.r.I
                col = (exp_p[:, :, None] * I + torch.arange(I, device=self.dev)).reshape(-1)
                val = (dots * act_p).reshape(-1)
                act_f = act_p.reshape(-1)
                if self.P == 1:
                    buf = torch.zeros(self.f, device=self.dev)
                    buf.index_add_(0, col, val)
                    if sh_u is not None:
                        buf[E * I:] = (sh_dots * sh_u[pos]).sum(0)
                else:
                    buf = torch.zeros(2 * self.f, device=self.dev)
                    pos_m, neg_m = act_f > 0, act_f < 0
                    if pos_m.any():
                        buf.index_add_(0, col[pos_m], val[pos_m])
                    if neg_m.any():
                        buf.index_add_(0, col[neg_m] + self.f, val[neg_m])
                    if sh_u is not None:
                        sh_a = sh_u[pos]
                        sh_c = sh_dots * sh_a
                        buf[E * I:self.f] = (sh_c * (sh_a > 0)).sum(0)
                        buf[self.f + E * I:] = (sh_c * (sh_a < 0)).sum(0)
                parts.append(buf)
            return e, heads, torch.cat(parts), ov, b
        if self.flow.all_neurons is None:  # a layer at a time: half-stored stacks don't materialize [d, L·f]
            parts = []
            for l in range(M):
                a = reach("a", "mlp", l)
                each = self.flow.layer_reads(R, l) * a
                parts.append(each.sum(0) if self.P == 1 else torch.cat([(each * (a > 0)).sum(0), (each * (a < 0)).sum(0)]))
            return e, heads, torch.cat(parts), ov, b
        a = torch.cat([reach("a", "mlp", l) for l in range(M)], 1)
        each = (R @ self.flow.all_neurons[:, :M * self.f]) * a
        if self.P == 1:
            return e, heads, each.sum(0), ov, b
        return e, heads, torch.cat([(each * (a > 0)).sum(0).view(M, self.f), (each * (a < 0)).sum(0).view(M, self.f)], 1).flatten(), ov, b

    def firing(self, cap: dict, m: layers.Attention | layers.DeltaPattern, M: int, r: int, t: int, inv: torch.Tensor) -> None:
        self.count[r] += 1
        reads = self.delta_reads if isinstance(m, layers.DeltaPattern) else self.reads
        for c, (R, pos, own) in reads(m, M, r % self.H, t, inv).items():
            e, heads, neurons, ov, b = self.split(cap, M, R, pos)
            d = self.dense[c]
            self.weight[c][r] += 1
            d["emb"][r] += e.cpu()
            d["mlp"][r] += neurons.sum().cpu()
            d["const"][r] += (b + own).cpu()
            d["heads"][r, :M * self.H] += heads.cpu()
            self.err[c][M] = max(self.err[c][M].item(), (e + b + own + heads.sum() + neurons.sum() - 1).abs().item())
            if M:
                top = neurons.abs().topk(min(RANK, len(neurons))).indices
                self.sparse[c][M].append((torch.tensor([r]), top[None].cpu(), neurons[top][None].cpu()))
            if ov is not None:
                self.ov[c][M].append((torch.tensor([r]), ov[0].int().cpu(), ov[1].cpu()))
        if M:
            a = torch.cat([cap["a", l][t] for l in range(M)])
            pid = (torch.arange(M, device=self.dev)[:, None] * self.P * self.f + torch.arange(self.f, device=self.dev)).flatten()
            pid, size = (pid + self.f * (a < 0), a.abs()) if self.P == 2 else (pid, a)
            fires = (size >= FIRE * self.act_top[pid]) & (self.act_top[pid] > 0)
            top = (fires / self.rate[pid].clamp_min(self.rate_floor)).topk(min(RANK_WITH, len(a))).indices
            ids = pid[top[fires[top]]].cpu()
            self.sparse["with"][M].append((torch.full_like(ids, r), ids))

    @torch.inference_mode()
    def run(self, docs: list[torch.Tensor], batch_docs: int = 8) -> None:
        cap, flow, dev = {}, self.flow, self.dev
        hooks = self.input_hooks(cap, lambda h: h)
        keep = self.doc < len(docs)
        doc, pos, row = self.doc[keep], self.pos[keep].tolist(), self.row[keep].tolist()
        uniq, counts = doc.unique_consecutive(return_counts=True)
        uniq_l, counts_l = uniq.tolist(), counts.tolist()
        starts = [0]
        for k in counts_l:
            starts.append(starts[-1] + k)
        for i in range(0, len(uniq_l), batch_docs):
            ds = uniq_l[i:i + batch_docs]
            lens = [len(docs[d]) for d in ds]
            ids, mask = corpus.batch([docs[d] for d in ds])
            T = ids.shape[1]
            cap.clear()
            try:
                self.stack(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
            finally:
                restore_fp32(self.stack)
            # Group firings by layer across the batch so each layer upcasts once per batch instead of once per doc.
            by_layer: dict[int, list[tuple[int, int, int]]] = {}
            for b, idx in enumerate(range(i, i + len(ds))):
                a0, a1 = starts[idx], starts[idx + 1]
                for t, r in zip(pos[a0:a1], row[a0:a1]):
                    by_layer.setdefault(r // self.H, []).append((b, t, r))
            doc_caps = {}
            for M, items in by_layer.items():
                by_doc: dict[int, list[tuple[int, int]]] = {}
                for b, t, r in items:
                    by_doc.setdefault(b, []).append((t, r))
                with fp32_layer(self.stack, M, mixer_parts(flow.layers[M])):
                    for b, b_items in by_doc.items():
                        if b not in doc_caps:
                            Lb = lens[b]
                            doc_caps[b] = {k: (_DocPicked(v, b * T, Lb) if isinstance(v, experts.Picked) else v[b, :Lb])
                                           for k, v in cap.items()}
                        cap_b = doc_caps[b]
                        y = cap_b["y", M]
                        inv = self.input_scale(y, M)
                        lay, xn = flow.layers[M], layers._normed(_input_norm(flow.layers[M]), y)[0]
                        mix = (layers.delta_pattern(anatomy.module(lay, anatomy.parts(lay).mixer), xn[None])
                               if anatomy.parts(lay).deltanet else layers.attention_map(self.stack, M, xn))
                        for t, r in b_items:
                            self.firing(cap_b, mix, M, r, t, inv)
        for x in hooks:
            x.remove()

    def table(self) -> dict:
        delta = torch.tensor([g.deltanet for g in arch.layout(MODEL)]).repeat_interleave(self.H)  # [L·H]: q, k not split
        return head_keys() | self.columns(list(range(self.L)), lambda c: delta if c != "v" else None)

    def columns(self, layers: list[int], unsplit: Callable = lambda c: None) -> dict:
        """The columns of the rows of ``layers`` (consecutive): per channel the shares and what drives it, and fires-with;
        ``unsplit(c)``: the rows whose channel ``c`` isn't split (``None``: none)."""
        L, f, H, W = self.L, self.f, self.H, self.ov_width
        lo, hi = layers[0] * self.per_layer, (layers[-1] + 1) * self.per_layer
        cnt = self.count[lo:hi]
        n, silent = cnt.clamp_min(1), cnt == 0
        cols = {"n_contexts": pa.array(cnt.numpy(), pa.int16())}
        gather = lambda lists: [x for l in layers for x in lists.get(l, [])]
        for c in self.channels:
            d = {k: v[lo:hi] for k, v in self.dense[c].items()}
            nc = self.weight[c][lo:hi].clamp_min(1e-12)
            none = torch.zeros(hi - lo, dtype=torch.bool) if unsplit(c) is None else unsplit(c)[lo:hi]
            share = lambda x, none=none, nc=nc: pa.array(torch.where(none, float("nan"), x / nc).numpy())
            cols[f"{c}_emb_share"], cols[f"{c}_mlp_share"] = share(d["emb"]), share(d["mlp"])
            cols[f"{c}_const_share"] = share(d["const"])
            cols[f"{c}_head_share"] = share(d["heads"].sum(1))
            head_list(cols, f"{c}_driven", d["heads"] / nc[:, None], H, silent | none)
            ids, values = mean_top(gather(self.sparse[c]), nc, L * self.P * f, lo)
            pole_list(cols, f"{c}_driven_mlp", ids, values, "share", f)
            if W:
                ids, values = mean_top(gather(self.ov[c]), nc, L * 2 * W, lo)
                pole_list(cols, f"{c}_driven_ov", ids, values, "share", W, P=2)
        wit = gather(self.sparse["with"])
        if wit:
            r = torch.cat([x[0].long() for x in wit]) - lo
            ids, lift, co = fires_with(r, torch.cat([x[1] for x in wit]), n, self.rate.cpu(), self.rate_floor, L * self.P * f, hi - lo)
        else:
            ids, lift, co = torch.full((hi - lo, TOP), -1), torch.full((hi - lo, TOP), float("nan")), torch.full((hi - lo, TOP), float("nan"))
        pole_list(cols, "with_mlp", ids, lift, "lift", f)
        cols["with_mlp_co"] = fixed(co.float())
        return cols

    def summary(self) -> dict:
        """Per layer and channel: the firings, the largest error and each kind of source's mean share."""
        out = {}
        for M in range(self.L):
            rows = range(M * self.per_layer, (M + 1) * self.per_layer)
            out[M] = {"firings": int(self.count[rows].sum())}
            for c in self.channels:
                d, n = self.dense[c], self.weight[c][rows].sum().clamp_min(1e-12)
                out[M][c] = {"err": self.err[c][M].item(), "emb": float(d["emb"][rows].sum() / n), "mlp": float(d["mlp"][rows].sum() / n),
                             "heads": float(d["heads"][rows].sum() / n), "const": float(d["const"][rows].sum() / n)}
        return out


def keep_top(ids: torch.Tensor, vals: torch.Tensor, new_ids: torch.Tensor, new_vals: torch.Tensor, k: int) -> tuple:
    """A running top ``k`` by ``|value|``: ``(ids, vals)`` ``[N, k]`` merged with ``new_vals`` ``[N, n]``, whose ids are ``new_ids``
    (``[n]``, or ``[N, n]``)."""
    top = new_vals.abs().topk(min(k, new_vals.shape[1]), dim=1).indices
    ni = new_ids[top] if new_ids.dim() == 1 else new_ids.gather(1, top)
    ai, av = torch.cat([ids, ni], 1), torch.cat([vals, new_vals.gather(1, top)], 1)
    best = av.abs().topk(k, dim=1).indices
    return ai.gather(1, best), av.gather(1, best)


def acts_at(cap: dict, l: int, B: int, T: int) -> torch.Tensor:
    """``[B, T, f]``: layer ``l``'s activations at a batch's every position (a sparse layer's, dense)."""
    a = cap["a", l]
    return a if torch.is_tensor(a) else a[torch.arange(B * T, device=a.r.act.device)].view(B, T, -1)


class OVSources(HeadSources):
    """The ``ov_neurons/sources`` tables (``17_firings.py --parts ov``): what drives each OV neuron pole at its first
    ``N_CONTEXTS`` top firings (``neuron_lens.ov_neurons``), through its two inputs.

    - **Value** (``v``): with the pattern, the norms' scales and its gate held, the activation is its channel of the head's
      mixed values, linear in the residual at every position the head attends to, as a head's value is (``HeadSources``),
      along the OV neuron's own channel; a Gated DeltaNet's through ``A`` and the convolution, SiLU's ratio held.
    - **Gate** (``g``): the gate's pre-activation at the firing's position (gated attention: ``q_proj``'s gate half,
      Olmicro's ``attn_gate``; DeltaNet: ``z``), linear in the residual there; exact for it, to first order for the gate.

    Each read is one row of the residual entering the layer, weighted by position, so a document's firings split
    together, in one pass over the layers upstream (``split_rows``); a source's part in each upstream head is also kept by
    OV neuron (``driven_ov``), as the MLP neurons' and heads' tables keep it.

    **Looked at**, at every top firing (the documents holding the first ``N_CONTEXTS`` are nearly all of them): the
    position whose residual gives the largest part of the channel's mixed value, ``w_v[s] · (r_v · y_s)`` (the value's
    shares, which sum to 1), past the document's first (a sink's, as a head's ``src_pos``); the firing's own position
    when the channel carries its own token (DeltaNet's ``β (k·q) v_t`` term, the convolution's window). A head's
    ``src_pos`` is where its pattern peaks; an OV neuron's weighs the pattern by what each position's value puts
    on its channel.

    **Read through** (``driven_qk_*``, a DeltaNet layer's, in a model with QK neurons): each firing split exactly
    over its key head's QK neurons, ``q̂_{t,c} S_t[c, j] gate_j`` (``neuron_lens.qk_neurons``), each in the pole
    its query's sign gives: which slots the activation came from. A softmax layer's in a model with K and Q neurons
    (``driven_k_*``, ``driven_q_*``): each firing's first-order parts by its head's Q neurons and its key-value head's K
    neurons (``kq_neurons.ov_drivers``), signed toward the firing and over the positive parts' sum, a Q neuron in the pole
    its query's sign gives, a K neuron's split over the keys where each pole is active; the mean query's part, which no
    Q neuron carries, is ``driven_q_mean_share``."""
    channels = ("v", "g")
    what = "OV neuron"

    def __init__(self, stack, dev, positions: int, layers: list[int]):
        self.setup(stack, dev, positions)
        self.layers = layers
        self.channels = ("v",) if all(ov_neurons.fitted(MODEL, l) for l in layers) else ("v", "g")
        self.W = W = self.flow.ov_width
        self.QW = qk_neurons.width(MODEL)  # 0 without QK neurons
        self.by_qk = defaultdict(list)  # per layer: (rows, QK neuron pole ids, shares)
        self.kq = kq_neurons.built(MODEL)
        self.kq_layers = set(kq_neurons.layers(MODEL)) if self.kq else set()
        self.KW, self.NQ = (kq_neurons.width(MODEL, "k"), kq_neurons.width(MODEL, "q")) if self.kq else (0, 0)
        self.by_k, self.by_q = defaultdict(list), defaultdict(list)  # per layer: (rows, K or Q neuron pole ids, shares)
        self.q_mean = torch.zeros(self.L * 2 * W, device=dev)  # per row: the mean query's share, summed over its firings
        self.bases = {}
        plans = []
        for l in layers:  # every top firing, with its rank (the first N_CONTEXTS are split into sources), on the grid
            t = pq.read_table(neuron_table("acts", l, site="ov"), columns=["top_doc", "top_pos", "top_val"])
            r, k = (column(t, "top_val") > 0).nonzero(as_tuple=True)
            row = ov_neurons.grid_rows(MODEL, l)[r] + l * 2 * W
            plans.append((column(t, "top_doc").long()[r, k], column(t, "top_pos").long()[r, k], row, k))
        doc, pos, row, rank = (torch.cat(x) for x in zip(*plans))
        order = doc.argsort(stable=True)
        self.doc, self.pos, self.row, self.rank = doc[order], pos[order], row[order], rank[order]
        self.accumulators(2 * W)
        self.src_pos = torch.full((self.L * 2 * W, TOP), -1, dtype=torch.int32)
        self.src_share = torch.full((self.L * 2 * W, TOP), float("nan"))
        self.looked = torch.zeros(self.L, 4, device=dev)  # per layer: firings, at their own position, 1-3 back, shares' sum
        self.docs, self.buf = None, []
        self.sc = torch.cat([torch.ones(1, device=dev), self.flow.scalars.cumprod(0)])  # [L + 1]: the scalars' products up to a layer

    def prepare(self, m: int, bs: list[int], cap: dict):
        """What layer ``m``'s reads share over a batch's documents ``bs``: a DeltaNet layer's unrolled mixing
        (``qk_neurons.unrolled``, with what splits a firing over QK neurons), a softmax layer's attention and its K and
        Q neurons where the model has them (``attend``), else nothing."""
        lay = self.flow.layers[m]
        if arch.layout(MODEL)[m].deltanet:
            return qk_neurons.unrolled(anatomy.module(lay, anatomy.parts(lay).mixer),
                                       layers._normed(_input_norm(lay), cap["y", m][bs])[0])
        return self.attend(m, bs, cap) if m in self.kq_layers else None

    def attend(self, m: int, bs: list[int], cap: dict) -> kq_neurons.State:
        """``kq_neurons.attend`` over a batch's documents ``bs`` at softmax layer ``m``."""
        if m not in self.bases:
            self.bases[m] = kq_neurons.basis(MODEL, m, self.dev)
        lay = self.flow.layers[m]
        ov_b = self.flow.ov_bases.get(m)
        return kq_neurons.attend(attention(lay), layers._normed(_input_norm(lay), cap["y", m][bs])[0],
                                 self.bases[m], ov_basis=ov_b)

    def groups(self, m: int, bs: list[int], at: torch.Tensor, fb: torch.Tensor, cap: dict, lens: list[int]):
        """Layer ``m``'s firings ``at`` (documents ``fb[at]``, among the batch's ``bs``) as ``run`` reads them: a document at
        a time, ``(bi, firings, y [T, d], inv [T, 1])``, its index in ``bs``, its firings, the residual entering the mixer
        and the norm's scale."""
        for bi, b in enumerate(bs):
            y = cap["y", m][b, :lens[b]]
            yield bi, at[fb[at] == b], y, self.input_scale(y, m)

    def doc_reads(self, m: int, prep, bi: int, j: torch.Tensor, t: torch.Tensor, y: torch.Tensor, inv: torch.Tensor) -> dict:
        """``neuron_reads`` at one document's firings (``bi`` in the batch ``prepare`` saw)."""
        delta = arch.layout(MODEL)[m].deltanet
        at = None if delta else attention(self.flow.layers[m])
        state = None
        if isinstance(prep, kq_neurons.State) and getattr(at, "v_norm", None) is None:
            T = y.shape[0]
            state = (prep.p[bi, :, :T, :T], prep.o[bi, :T])
        return self.neuron_reads(m, j, t, y, inv, pattern=(prep.A[bi], prep.c[bi]) if delta else None, state=state)

    def look(self, m: int, prep, bi: int, rows: torch.Tensor, t: torch.Tensor, rank: torch.Tensor, reads: dict,
             y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """At one document's firings (grid ``rows``, positions ``t``, ``rank`` among the row's top firings): what each
        looked at, ``(position, share)``, and the QK neurons the firings split into sources read through."""
        r_v, w_v = reads["v"][:2]
        part = w_v * (r_v @ y.T)  # [F, T]: each position's share of the channel's mixed value
        part[:, 0] = torch.where(t > 0, -torch.inf, part[:, 0])  # past the first, as a head's
        at = part.argmax(1)
        sh = part.gather(1, at[:, None])[:, 0]
        back = t - at
        self.looked[m] += torch.stack([torch.ones_like(back), back == 0, (back > 0) & (back <= 3), sh], 1).float().sum(0)
        keep = rank < N_CONTEXTS
        if prep is not None and keep.any():
            self.read_into(m, prep, torch.full_like(t[keep], bi), t[keep], rows[keep])
        return at, sh

    def read_into(self, m: int, prep, bi: torch.Tensor, t: torch.Tensor, rows: torch.Tensor) -> None:
        """Layer ``m``'s firings (documents ``bi`` among ``prepare``'s, positions ``t``, grid ``rows``) split over the units
        they read through: a DeltaNet layer's QK neurons exactly, a softmax layer's K and Q neurons to first order."""
        a, dev = rows % self.W, rows.device
        if not isinstance(prep, kq_neurons.State):
            terms = qk_neurons.ov_split(prep, bi, t, a)  # [F, dk]
            share = terms / terms.sum(1, keepdim=True)
            n = (a // prep.u.shape[-1] // prep.rep * prep.dk)[:, None] + torch.arange(prep.dk, device=dev)
            qs = prep.q[bi[:, None], t[:, None], n]
            self.buf.append((self.by_qk[m], rows, m * 2 * self.QW + n + self.QW * (qs < 0), share))
            return
        hd = prep.o.shape[-1]
        h, ch = a // hd, a % hd
        qp, kp = kq_neurons.ov_drivers(prep, bi, t, h, ch)  # [F, hd], [F, 2, hd]
        sgn = torch.where(prep.o[bi, t, h, ch] < 0, -1.0, 1.0)[:, None]  # toward the firing (σ > 0)
        qs, ks = qp * sgn, kp.flatten(1) * sgn
        mean = (kp.sum((1, 2)) - qp.sum(1)) * sgn[:, 0]  # the K parts sum to the whole, the Q parts to it less the mean query's
        dq = (qs.clamp_min(0).sum(1) + mean.clamp_min(0)).clamp_min(1e-30)
        dk = ks.clamp_min(0).sum(1).clamp_min(1e-30)
        units = torch.arange(hd, device=dev)
        iq = m * 2 * self.NQ + (h * hd)[:, None] + units + self.NQ * (prep.Q[bi, t, h] < 0)
        ik = m * 2 * self.KW + (h // prep.rep * hd)[:, None] + units
        self.buf.append((self.by_q[m], rows, iq, qs / dq[:, None]))
        self.buf.append((self.by_k[m], rows, torch.cat([ik, ik + self.KW], 1), ks / dk[:, None]))
        self.q_mean.index_add_(0, rows, mean / dq)

    def flush(self) -> None:
        """Move a batch's lists to the host, one transfer each."""
        for lists, rows, ids, vals in self.buf:
            lists.append((rows.cpu(), ids.int().cpu(), vals.float().cpu()))
        self.buf = []

    def neuron_reads(self, M: int, j: torch.Tensor, t: torch.Tensor, y: torch.Tensor, inv: torch.Tensor,
                     pattern: tuple[torch.Tensor, torch.Tensor] | None = None,
                     state: tuple[torch.Tensor, torch.Tensor] | None = None) -> dict:
        """Layer ``M``'s OV neuron poles ``j`` (rows of the grid) firing at positions ``t``, ``y`` ``[T, d]`` the
        residual entering the mixer and ``inv`` ``[T, 1]`` its norm's scale: per channel ``(r [F, d], w [F, T], own [F],
        wt [F])``, each firing's read row, its weight at each position, the read's own constant and what its parts over
        the sources sum to: 1 for the value (a share of the channel's mixed value, which a firing makes large), the
        pre-activation's size for the gate (its parts signed by it). A gated attention fires with its gate near ``σ(0)``
        often enough (some percent of top firings) that shares of the gate itself would be ratios of near-zero
        numbers."""
        flow, lay, g = self.flow, self.flow.layers[M], arch.layout(MODEL)[M]
        n, F_, T = j % self.W, len(j), y.shape[0]
        ln = _input_norm(lay)
        gamma = 1.0 if ln is None else norm_weight(ln).float()
        beta = None if ln is None or getattr(ln, "bias", None) is None else ln.bias.float()

        def back(rows):  # projection rows as reads of the residual (centred, where the norm centres)
            r = rows.float() * gamma
            return r - r.mean(-1, keepdim=True) if flow.centred else r
        mix = anatomy.module(lay, anatomy.parts(lay).mixer)
        zero = torch.zeros(F_, device=self.dev)
        if g.deltanet:
            dv = g.head_dim
            if pattern is None:
                d = layers.delta_pattern(mix, layers._normed(ln, y)[0][None], need_gate=False)
                A_all, c_all = d.A[0], d.c[0]
            else:
                A_all, c_all = pattern
            h, col = n // dv, 2 * mix.key_dim + n  # the value's channel of the convolution
            c = c_all[:T, col].T  # [F, T]
            sv = torch.sigmoid(c)  # SiLU's ratio, held
            A = A_all[h, t, :T]  # [F, T]
            o = (A * sv * c).sum(1)
            coef = layers._conv_t((A * sv).T[None], mix.conv1d.weight.squeeze(1)[col].float())[0].T
            parts = layers.delta_parts(mix)
            r_v, w_v, own_v = back(parts.qkv[col]), coef * inv[:, 0] / o[:, None], zero
            r_g, own_g = back(parts.z[n]), zero
        else:
            hd = g.head_dim
            at = attention(lay)
            h, ch = n // hd, n % hd
            grp = getattr(at, "num_key_value_groups", 1)
            kv = h // grp
            gp = gate_proj(at)  # the gate's own projection (Olmicro), or q_proj's gate rows (Qwen3.5); None if ungated
            v_mod = getattr(at, "v_proj", None) or at.k_proj
            own = lambda mod, i, W: (zero if mod is None or mod.bias is None else mod.bias.float()[i]) + (
                zero if beta is None else W.float() @ beta)
            if M in self.flow.ov_bases:
                bov = self.flow.ov_bases[M]
                w_row = bov["W"][h, ch]  # [F, hd]
                if state is not None:
                    p_all, o_all = state
                    p = p_all[h, t, :T]
                    o = o_all[t, h, ch]
                    rv = 1.0
                else:
                    xn = layers._normed(ln, y)[0]
                    m = layers.attention_map(self.stack, M, xn)
                    p = m.p[kv, h % grp * T + t, :T]
                    o_raw = torch.einsum("ft,tfd->fd", p, m.vn[kv, :T].permute(1, 0, 2))
                    o = (w_row * (o_raw - bov["mu"][h])).sum(-1)
                    rv = 1.0 if m.rv is None else m.rv[:T, :, 0][:, kv].T
                Wv_h = v_mod.weight.view(g.kv_heads, hd, -1)[kv].float()  # [F, hd, d]
                Wv = torch.einsum("fc,fcd->fd", w_row, Wv_h)
                v_bias = zero if v_mod.bias is None else (w_row * v_mod.bias.view(g.kv_heads, hd)[kv].float()).sum(-1)
                mu_term = -(w_row * bov["mu"][h]).sum(-1)
                own_v = (mu_term + v_bias + (zero if beta is None else Wv @ beta)) / o
                r_v, w_v = back(Wv), p * rv * inv[:, 0] / o[:, None]
                return {"v": (r_v, w_v, own_v, torch.ones(F_, device=self.dev))}
            if state is not None:
                p_all, o_all = state
                p = p_all[h, t, :T]
                o = o_all[t, h, ch]
                rv = 1.0
                Wv = v_mod.weight[kv * hd + ch]
                Wg = at.q_proj.weight[(2 * h + 1) * hd + ch] if gp is None else gp.weight[h * hd + ch]
            else:
                xn = layers._normed(ln, y)[0]
                m = layers.attention_map(self.stack, M, xn)
                p = m.p[kv, h % grp * T + t, :T]  # [F, T]
                o = (p * m.vn[kv[:, None], torch.arange(T, device=self.dev)[None], ch[:, None]]).sum(1)
                rv = 1.0 if m.rv is None else m.rv[:T, :, 0][:, kv].T
                Wv, Wg = (m.wk if m.wv is None else m.wv)[kv * hd + ch], m.wq[(2 * h + 1) * hd + ch]
            r_v, w_v, own_v = back(Wv), p * rv * inv[:, 0] / o[:, None], own(v_mod, kv * hd + ch, Wv) / o
            r_g, own_g = back(Wg), (own(at.q_proj, (2 * h + 1) * hd + ch, Wg) if gp is None else own(gp, h * hd + ch, Wg))
        pre = (r_g * y[t]).sum(-1) * inv[t, 0] + own_g  # the gate's pre-activation
        sg = torch.where(pre < 0, -1.0, 1.0)
        return {"v": (r_v, w_v, own_v, torch.ones(F_, device=self.dev)),
                "g": (r_g, (t[:, None], (inv[t, 0] * sg)[:, None]), own_g * sg, pre.abs())}

    def split_rows(self, cap: dict, Ms: torch.Tensor, r: torch.Tensor, db: torch.Tensor,
                   fw: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                   dense: tuple[torch.Tensor, torch.Tensor] | None = None,
                   sparse: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None) -> dict:
        """A batch's read rows ``r`` ``[F, d]`` of the residual entering their layers ``Ms`` (sorted), weighted over their
        document's (``db``, in the batch) positions either densely (``dense = (idx, w [Fd, T])``, e.g. OV values) or
        sparsely (``sparse = (idx, pos [Fs, K], wt [Fs, K])``, e.g. 1-hot OV gates / K&Q neurons, or 4-tap QK neurons):
        ``emb``, ``const``, ``mlp`` ``[F]`` and ``heads`` ``[F, L·H]``, ``ntop`` and ``atop`` ``(ids, parts)`` ``[F, RANK]``,
        and ``with`` ``(ids, lift)`` ``[F', RANK_WITH]``."""
        flow, dev, f, P, H, W, sc = self.flow, self.dev, self.f, self.P, self.H, self.W, self.sc
        F_, (B, T) = len(Ms), cap["emb"].shape[:2]
        step = max(1, ROWS // f)
        out = {"emb": torch.zeros(F_, device=dev), "const": torch.zeros(F_, device=dev),
               "heads": torch.zeros(F_, self.L * H, device=dev), "mlp": torch.zeros(F_, device=dev)}
        nid, nval = torch.full((F_, RANK), -1, device=dev), torch.zeros(F_, RANK, device=dev)
        aid, aval = torch.full((F_, RANK), -1, device=dev), torch.zeros(F_, RANK, device=dev)
        Mw, dw, tw = fw
        wid, wl = torch.full((len(Mw), RANK_WITH), -1, device=dev), torch.zeros(len(Mw), RANK_WITH, device=dev)

        if dense is not None:
            d_idx, w_d = dense
            Ms_d, r_d, db_d = Ms[d_idx], r[d_idx], db[d_idx]
            Fd = len(d_idx)
            order = db_d.argsort(stable=True)
            ends = torch.bincount(db_d, minlength=B).cumsum(0).tolist()
            listed = order.tolist()
            by_doc = [(listed[a:z], order[a:z]) for a, z in zip([0, *ends[:-1]], ends)]

            def mix_d(X, s, e):  # [e - s, ·]: dense rows s:e's weighted sums of X [B, T, ·]
                y = torch.empty(e - s, X.shape[-1], device=dev)
                for b, (rows_b, i_b) in enumerate(by_doc):
                    lo, hi = bisect.bisect_left(rows_b, s), bisect.bisect_left(rows_b, e)
                    if lo < hi:
                        y[i_b[lo:hi] - s] = w_d[i_b[lo:hi]] @ X[b]
                return y

            out["emb"][d_idx] = (r_d * mix_d(cap["emb"], 0, Fd)).sum(-1) * sc[Ms_d]
            out["const"][d_idx] = (r_d * flow.bias_in[Ms_d]).sum(-1) * w_d.sum(-1)

        if sparse is not None:
            s_idx, pos_s, wt_s = sparse
            Ms_s, r_s, db_s = Ms[s_idx], r[s_idx], db[s_idx]
            Fs, Ks = pos_s.shape
            if Ks == 1:
                p0, w0 = pos_s[:, 0], wt_s[:, 0]
                out["emb"][s_idx] = (r_s * cap["emb"][db_s, p0]).sum(-1) * w0 * sc[Ms_s]
                out["const"][s_idx] = (r_s * flow.bias_in[Ms_s]).sum(-1) * w0
            else:
                emb_s = torch.zeros(Fs, device=dev)
                for tap in range(Ks):
                    emb_s += (r_s * cap["emb"][db_s, pos_s[:, tap]]).sum(-1) * wt_s[:, tap]
                out["emb"][s_idx] = emb_s * sc[Ms_s]
                out["const"][s_idx] = (r_s * flow.bias_in[Ms_s]).sum(-1) * wt_s.sum(-1)

        starts, geo = [0, *flow.head_end[:-1]], arch.layout(MODEL)
        f_arange = torch.arange(f, device=dev)
        max_M = int(Ms.max())
        for l in range(max_M):
            a0, a1 = starts[l], flow.head_end[l]
            z = cap["z", l] * (cap["attn", l][..., None] if ("attn", l) in cap else 1)
            if dense is not None:
                od = int(torch.searchsorted(Ms_d, l, right=True))
                if od < Fd:
                    kd = (sc[Ms_d[od:]] / sc[l])[:, None]
                    rw = (r_d[od:] @ flow.all_heads[:, a0:a1]) * kd
                    pp, pn = rw * mix_d(z.clamp_min(0), od, Fd), rw * mix_d(z.clamp_max(0), od, Fd)
                    di = d_idx[od:]
                    out["heads"][di] = out["heads"][di].index_add(1, flow.head_of[a0:a1], pp + pn)
                    if ov_neurons.has_ov(MODEL, l):
                        ids = l * 2 * W + torch.arange(a1 - a0, device=dev)
                        aid[di], aval[di] = keep_top(aid[di], aval[di], torch.cat([ids, ids + W]), torch.cat([pp, pn], 1), RANK)
            if sparse is not None:
                os_ = int(torch.searchsorted(Ms_s, l, right=True))
                if os_ < Fs:
                    ks = (sc[Ms_s[os_:]] / sc[l])[:, None]
                    rw = (r_s[os_:] @ flow.all_heads[:, a0:a1]) * ks
                    si = s_idx[os_:]
                    if Ks == 1:
                        zt = z[db_s[os_:], p0[os_:]]
                        each = rw * (zt * w0[os_:][:, None])
                        out["heads"][si] = out["heads"][si].index_add(1, flow.head_of[a0:a1], each)
                        if ov_neurons.has_ov(MODEL, l):
                            ids = l * 2 * W + torch.arange(a1 - a0, device=dev)
                            ov_ids = ids[None] + W * (zt < 0)
                            aid[si], aval[si] = keep_top(aid[si], aval[si], ov_ids, each, RANK)
                    else:
                        zp = torch.zeros_like(rw)
                        zn = torch.zeros_like(rw)
                        for tap in range(Ks):
                            zt = z[db_s[os_:], pos_s[os_:, tap]]
                            wt_t = wt_s[os_:, tap:tap + 1]
                            zp += wt_t * zt.clamp_min(0)
                            zn += wt_t * zt.clamp_max(0)
                        pp, pn = rw * zp, rw * zn
                        out["heads"][si] = out["heads"][si].index_add(1, flow.head_of[a0:a1], pp + pn)
                        if ov_neurons.has_ov(MODEL, l):
                            ids = l * 2 * W + torch.arange(a1 - a0, device=dev)
                            aid[si], aval[si] = keep_top(aid[si], aval[si], torch.cat([ids, ids + W]), torch.cat([pp, pn], 1), RANK)
            del z

            # Fires-with at layer l
            w0_idx = int(torch.searchsorted(Mw, l, right=True))
            tp, irp = self.thresh_pos[l * f:(l + 1) * f], self.inv_rate_pos[l * f:(l + 1) * f]
            tn = self.thresh_neg[l * f:(l + 1) * f] if P == 2 else None
            irn = self.inv_rate_neg[l * f:(l + 1) * f] if P == 2 else None
            if flow.sparse:
                picked = cap["a", l]
                exp_u, act_u, sh_u = picked.active()
                E, I, k_ex = picked.r.E, picked.r.I, exp_u.shape[1]
                i_range = torch.arange(I, device=dev)
                if w0_idx < len(Mw):
                    flat_w = dw[w0_idx:] * T + tw[w0_idx:]
                    Nw = len(flat_w)
                    exp_w = exp_u[flat_w]
                    col_w = (exp_w[:, :, None] * I + i_range).view(Nw, k_ex * I)
                    act_w = act_u[flat_w].view(Nw, k_ex * I)
                    if sh_u is not None:
                        col_w = torch.cat([col_w, torch.arange(E * I, f, device=dev).expand(Nw, -1)], 1)
                        act_w = torch.cat([act_w, sh_u[flat_w]], 1)
                    if P == 2:
                        neg_w = act_w < 0
                        th_w = torch.where(neg_w, tn[col_w], tp[col_w])
                        fires_w = (act_w.abs() >= th_w) & (th_w > 0)
                        ir_w = torch.where(neg_w, irn[col_w], irp[col_w])
                        pid_w = l * P * f + col_w + f * neg_w.long()
                    else:
                        th_w = tp[col_w]
                        fires_w = (act_w >= th_w) & (th_w > 0)
                        ir_w = irp[col_w]
                        pid_w = l * P * f + col_w
                    wid[w0_idx:], wl[w0_idx:] = keep_top(wid[w0_idx:], wl[w0_idx:], pid_w, torch.where(fires_w, ir_w, 0.0), RANK_WITH)
                # Sparse-row MLP decomposition using active experts only (never materializes [B, T, E·I])
                if sparse is not None and os_ < Fs:
                    ms_l = cap.get(("mlp", l))
                    s_step = max(1, min(256, ROWS // (P * f))) if Ks > 1 else step
                    for s in range(os_, Fs, s_step):
                        e = min(s + s_step, Fs)
                        N = e - s
                        si = s_idx[s:e]
                        ks = (sc[Ms_s[s:e]] / sc[l])[:, None]
                        if Ks == 1:
                            flat_p = db_s[s:e] * T + p0[s:e]
                            exp = exp_u[flat_p]
                            r_sc = r_s[s:e] * (ks * w0[s:e][:, None] * (ms_l[db_s[s:e], p0[s:e]][:, None] if ms_l is not None else 1.0))
                            dots, sh_dots = experts.active_write_reads(self.stack.layers[l], r_sc, exp)
                            act_p = act_u[flat_p]
                            col = (exp[:, :, None] * I + i_range).view(N, k_ex * I)
                            contrib = (dots * act_p).view(N, k_ex * I)
                            act_f = act_p.view(N, k_ex * I)
                            if sh_u is not None:
                                sh_a = sh_u[flat_p]
                                col = torch.cat([col, torch.arange(E * I, f, device=dev).expand(N, -1)], 1)
                                contrib = torch.cat([contrib, sh_dots * sh_a], 1)
                                act_f = torch.cat([act_f, sh_a], 1)
                            out["mlp"][si] += contrib.sum(1)
                            pid = l * P * f + col + (f * (act_f < 0).long() if P == 2 else 0)
                            nid[si], nval[si] = keep_top(nid[si], nval[si], pid, contrib, RANK)
                        else:
                            parts = torch.zeros(N, P * f, device=dev)
                            for tap in range(Ks):
                                pt = pos_s[s:e, tap]
                                wt_t = wt_s[s:e, tap]
                                flat_p = db_s[s:e] * T + pt
                                exp = exp_u[flat_p]
                                r_sc = r_s[s:e] * (ks * wt_t[:, None] * (ms_l[db_s[s:e], pt][:, None] if ms_l is not None else 1.0))
                                dots, sh_dots = experts.active_write_reads(self.stack.layers[l], r_sc, exp)
                                act_p = act_u[flat_p]
                                col = (exp[:, :, None] * I + i_range).view(N, k_ex * I)
                                c_tap = (dots * act_p).view(N, k_ex * I)
                                a_tap = act_p.view(N, k_ex * I)
                                if sh_u is not None:
                                    sh_a = sh_u[flat_p]
                                    col = torch.cat([col, torch.arange(E * I, f, device=dev).expand(N, -1)], 1)
                                    c_tap = torch.cat([c_tap, sh_dots * sh_a], 1)
                                    a_tap = torch.cat([a_tap, sh_a], 1)
                                idx_p = col + (f * (a_tap < 0).long() if P == 2 else 0)
                                parts.scatter_add_(1, idx_p, c_tap)
                            out["mlp"][si] += parts.sum(1)
                            ids = l * P * f + torch.arange(P * f, device=dev)
                            nid[si], nval[si] = keep_top(nid[si], nval[si], ids, parts, RANK)
                if dense is not None and od < Fd:
                    a = acts_at(cap, l, B, T)
                    A = a * cap["mlp", l][..., None] if ("mlp", l) in cap else a
                    del a
                    Ap, An = A.clamp_min(0), A.clamp_max(0)
                    del A
                    ids = l * P * f + torch.arange(P * f, device=dev)
                    for s in range(od, Fd, step):
                        e = min(s + step, Fd)
                        di = d_idx[s:e]
                        rn = flow.layer_reads(r_d[s:e], l) * (sc[Ms_d[s:e]] / sc[l])[:, None]
                        pp, pn = rn * mix_d(Ap, s, e), rn * mix_d(An, s, e)
                        parts = torch.cat([pp, pn], 1) if P == 2 else pp + pn
                        out["mlp"][di] += parts.sum(1)
                        nid[di], nval[di] = keep_top(nid[di], nval[di], ids, parts, RANK)
                    del Ap, An
                continue

            # Dense model MLP at layer l
            a = cap["a", l]
            for s in range(w0_idx, len(Mw), step):
                e = min(s + step, len(Mw))
                at_t = a[dw[s:e], tw[s:e]]
                if P == 2:
                    neg = at_t < 0
                    th = torch.where(neg, tn, tp)
                    fires = (at_t.abs() >= th) & (th > 0)
                    lift = torch.where(fires, torch.where(neg, irn, irp), 0.0)
                    pid = l * P * f + f_arange + f * neg.long()
                else:
                    fires = (at_t >= tp) & (tp > 0)
                    lift = torch.where(fires, irp, 0.0)
                    pid = l * P * f + f_arange
                wid[s:e], wl[s:e] = keep_top(wid[s:e], wl[s:e], pid, lift, RANK_WITH)

            ms_l = cap.get(("mlp", l))
            if sparse is not None and os_ < Fs:
                ids = l * P * f + torch.arange(P * f, device=dev)
                for s in range(os_, Fs, step):
                    e = min(s + step, Fs)
                    si = s_idx[s:e]
                    rn = flow.layer_reads(r_s[s:e], l) * (sc[Ms_s[s:e]] / sc[l])[:, None]
                    if Ks == 1:
                        at_s = a[db_s[s:e], p0[s:e]]
                        if ms_l is not None:
                            at_s = at_s * ms_l[db_s[s:e], p0[s:e]][:, None]
                        parts = rn * (at_s * w0[s:e][:, None])
                        out["mlp"][si] += parts.sum(1)
                        pid = l * P * f + f_arange + (f * (at_s < 0).long() if P == 2 else 0)
                        nid[si], nval[si] = keep_top(nid[si], nval[si], pid, parts, RANK)
                    else:
                        ap_s = torch.zeros_like(rn)
                        an_s = torch.zeros_like(rn)
                        for tap in range(Ks):
                            pt = pos_s[s:e, tap]
                            at_t = a[db_s[s:e], pt]
                            if ms_l is not None:
                                at_t = at_t * ms_l[db_s[s:e], pt][:, None]
                            wt_t = wt_s[s:e, tap:tap + 1]
                            ap_s += wt_t * at_t.clamp_min(0)
                            an_s += wt_t * at_t.clamp_max(0)
                        pp, pn = rn * ap_s, rn * an_s
                        parts = torch.cat([pp, pn], 1) if P == 2 else pp + pn
                        out["mlp"][si] += parts.sum(1)
                        nid[si], nval[si] = keep_top(nid[si], nval[si], ids, parts, RANK)

            if dense is not None and od < Fd:
                A = a * ms_l[..., None] if ms_l is not None else a
                Ap, An = A.clamp_min(0), A.clamp_max(0)
                del A
                ids = l * P * f + torch.arange(P * f, device=dev)
                for s in range(od, Fd, step):
                    e = min(s + step, Fd)
                    di = d_idx[s:e]
                    rn = flow.layer_reads(r_d[s:e], l) * (sc[Ms_d[s:e]] / sc[l])[:, None]
                    pp, pn = rn * mix_d(Ap, s, e), rn * mix_d(An, s, e)
                    parts = torch.cat([pp, pn], 1) if P == 2 else pp + pn
                    out["mlp"][di] += parts.sum(1)
                    nid[di], nval[di] = keep_top(nid[di], nval[di], ids, parts, RANK)
                del Ap, An
        return out | {"ntop": (nid, nval), "atop": (aid, aval), "with": (wid, wl)}

    @torch.inference_mode()
    def run(self, docs: list[torch.Tensor], batch_docs: int = 8, acc=None,
            acc_row: Callable | None = None) -> None:
        """The documents holding a firing, ``batch_docs`` at a time (padded to a multiple of 64, which no earlier
        position sees). With ``acc`` (a ``HeadAccumulator``), accumulates ``before``/``attn``/``pred`` (and ``src`` from
        ``look``) in the same forward pass, eliminating a second full pass over the corpus."""
        cap, per, dev = {}, self.per_layer, self.dev
        hooks = self.input_hooks(cap, lambda h: h, only_layers=self.layers)
        if acc is not None:
            hooks += acc.hooks(self.stack)
        self.docs = docs
        keep = self.doc < len(docs)
        doc, pos, row, rank = self.doc[keep].long(), self.pos[keep].long(), self.row[keep].long(), self.rank[keep]
        uniq = doc.unique_consecutive()
        t0 = time.perf_counter()
        for i in range(0, len(uniq), batch_docs):
            ds = uniq[i:i + batch_docs]
            lens = [len(docs[d]) for d in ds.tolist()]
            ids, mask = corpus.batch([docs[d] for d in ds.tolist()])
            B, T = ids.shape
            lo, hi = int(torch.searchsorted(doc, ds[0])), int(torch.searchsorted(doc, ds[-1], right=True))
            fb = torch.searchsorted(ds, doc[lo:hi]).to(dev)  # each firing's document in the batch
            ft, fr, fk = pos[lo:hi].to(dev), row[lo:hi].to(dev), rank[lo:hi].to(dev)
            fM = fr // per
            order = fM.argsort(stable=True)
            fb, ft, fr, fM, fk = fb[order], ft[order], fr[order], fM[order], fk[order]
            if acc is not None:
                acc_batch = {}
                for m in fM.unique().tolist():
                    at_m = (fM == m).nonzero().squeeze(1)
                    j_m = fr[at_m] % per
                    r_m = j_m if acc_row is None else acc_row(m, j_m)
                    acc_batch[m] = (fb[at_m], ft[at_m], torch.full_like(ft[at_m], -1), r_m.long())
                acc.set_batch(acc_batch)
            cap.clear()
            try:
                self.stack(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
            finally:
                restore_fp32(self.stack)
            split = fk < N_CONTEXTS  # the firings split into sources; every one gets its looked-at position
            R, own, wts, Ms, ch, fi, db, seen = [], [], [], [], [], [], [], []
            d_pos, d_wt, s_pos_i, s_pos, s_wt = [], [], [], [], []
            n_rows = 0
            for m in fM.unique().tolist():
                at_m = (fM == m).nonzero().squeeze(1)
                with fp32_layer(self.stack, m, mixer_parts(self.flow.layers[m])):  # each layer's mixer upcast once a batch
                    bs = fb[at_m].unique().tolist()
                    prep = self.prepare(m, bs, cap)
                    for bi, idx, y, inv in self.groups(m, bs, at_m, fb, cap, lens):
                        reads = self.doc_reads(m, prep, bi, fr[idx] % per, ft[idx], y, inv)
                        seen.append((idx, *self.look(m, prep, bi, fr[idx], ft[idx], fk[idx], reads, y)))
                        keep_s = split[idx]
                        if not keep_s.any():
                            continue
                        idx = idx[keep_s]
                        k_len = len(idx)
                        for c, (rr, ww, oo, wt) in enumerate(reads.values()):  # per layer, each channel's rows: sorted by layer
                            rr, oo, wt = rr[keep_s], oo[keep_s], wt[keep_s]
                            row_ids = torch.arange(n_rows, n_rows + k_len, device=dev)
                            if isinstance(ww, tuple):
                                s_pos_i.append(row_ids)
                                s_pos.append(ww[0][keep_s])
                                s_wt.append(ww[1][keep_s])
                            else:
                                d_pos.append(row_ids)
                                d_wt.append(torch.nn.functional.pad(ww[keep_s], (0, T - ww.shape[1])))
                            n_rows += k_len
                            R.append(rr), own.append(oo), wts.append(wt)
                            fi.append(idx), Ms.append(torch.full_like(idx, m)), ch.append(torch.full_like(idx, c))
                            db.append(fb[idx])
            self.flush()
            idx, at, sh = (torch.cat(x) for x in zip(*seen))
            ok = at >= 0
            idx, at, sh = idx[ok], at[ok], sh[ok]
            if acc is not None and "src" in acc.sites and len(idx):
                for m in fM[idx].unique().tolist():
                    at_m = fM[idx] == m
                    j_m = fr[idx[at_m]] % per
                    r_m = j_m if acc_row is None else acc_row(m, j_m)
                    acc.add_src(m, cap["y", m], fb[idx[at_m]], at[at_m], r_m.long())
            if acc is not None:
                acc.flush()
            self.src_pos[fr[idx].cpu(), fk[idx].cpu()] = at.int().cpu()
            self.src_share[fr[idx].cpu(), fk[idx].cpu()] = sh.float().cpu()
            if not R:
                continue
            fb, ft, fr, fM = fb[split], ft[split], fr[split], fM[split]  # from here, the split firings alone
            fi = torch.searchsorted(split.nonzero().squeeze(1), torch.cat(fi))  # their indices among them
            R, own, wts, Ms, ch, db = (torch.cat(x) for x in (R, own, wts, Ms, ch, db))
            dense_arg = (torch.cat(d_pos), torch.cat(d_wt)) if d_pos else None
            sparse_arg = (torch.cat(s_pos_i), torch.cat(s_pos), torch.cat(s_wt)) if s_pos_i else None
            s = self.split_rows(cap, Ms, R, db, (fM, fb, ft), dense=dense_arg, sparse=sparse_arg)
            total = s["emb"] + s["const"] + own + s["heads"].sum(1) + s["mlp"]
            rows, Mc, ch_c = fr[fi].cpu(), Ms.cpu(), ch.cpu()
            wts_c, err_c = wts.cpu(), (total - wts).abs().cpu()
            emb_c, mlp_c, const_c = s["emb"].cpu(), s["mlp"].cpu(), (s["const"] + own).cpu()
            heads_c = s["heads"].cpu()
            ni_c, nv_c = s["ntop"][0].cpu().int(), s["ntop"][1].cpu()
            ai_c, av_c = s["atop"][0].cpu().int(), s["atop"][1].cpu()
            for c, name in enumerate(self.channels):
                sel = ch_c == c
                dd, rs = self.dense[name], rows[sel]
                self.weight[name].index_add_(0, rs, wts_c[sel])
                dd["emb"].index_add_(0, rs, emb_c[sel])
                dd["mlp"].index_add_(0, rs, mlp_c[sel])
                dd["const"].index_add_(0, rs, const_c[sel])
                dd["heads"].index_add_(0, rs, heads_c[sel])
                self.err[name].scatter_reduce_(0, Mc[sel], err_c[sel], "amax")
                for m in Mc[sel].unique().tolist():
                    at_m = sel & (Mc == m)
                    self.sparse[name][m].append((rows[at_m], ni_c[at_m], nv_c[at_m]))
                    self.ov[name][m].append((rows[at_m], ai_c[at_m], av_c[at_m]))
            self.count.index_add_(0, fr.cpu(), torch.ones(len(fr)))
            wid, wl = s["with"]
            n, j = (wl > 0).nonzero(as_tuple=True)
            for m in fM[n].unique().tolist():
                at_m = fM[n] == m
                self.sparse["with"][m].append((fr[n][at_m].cpu(), wid[n, j][at_m].int().cpu()))
            if i // batch_docs % 50 == 0 or i + batch_docs >= len(uniq):
                print(f"{time.strftime('%H:%M:%S')} {self.what} sources: {min(i + batch_docs, len(uniq))}/{len(uniq)} documents, "
                      f"{hi} firings, {time.perf_counter() - t0:.0f}s", flush=True)
        for x in hooks:
            x.remove()

    def table(self, layer: int) -> dict:
        """A layer's rows: the sources' columns (``columns``), and what each top firing looked at: ``src_pos`` and
        ``src_share`` (``[TOP]``, as the acts table's ``top_doc``; −1 and NaN where none), ``src_tokens`` (the most common
        tokens there) and ``src_contexts`` (``contexts`` with the looked-at token in ``⟪ ⟫``, as a head's)."""
        here = ov_neurons.grid_rows(MODEL, layer)  # the layer's own rows of the grid's
        rows = layer * self.per_layer + here
        sp = self.src_pos[rows].long()
        cols = self.columns([layer]) | (self.read_through_columns(layer) if self.QW or self.kq else {})
        cols = {k: v.take(pa.array(here.numpy())) for k, v in cols.items()}
        cols = neuron_keys(layer, ov_neurons.width(MODEL, layer), site="ov") | cols
        t = pq.read_table(neuron_table("acts", layer, site="ov"), columns=["top_doc", "top_pos"])
        return cols | self.looked_columns(column(t, "top_doc").long(), column(t, "top_pos").long(), sp, self.src_share[rows])

    def read_through_columns(self, layer: int) -> dict:
        """Over the layer's rows of the grid, each row's units read through by their mean share of its split firings:
        ``driven_qk_*`` in a model with QK neurons; ``driven_k_*``, ``driven_q_*`` and ``driven_q_mean_share`` in one
        with K and Q neurons."""
        lo, cols = layer * self.per_layer, {}
        cnt = self.count[lo:lo + self.per_layer]
        n = cnt.clamp_min(1)
        lists = ((("driven_qk", self.by_qk, self.QW),) if self.QW else ()) + (
            (("driven_k", self.by_k, self.KW), ("driven_q", self.by_q, self.NQ)) if self.kq else ())
        for name, by, w in lists:
            ids, values = mean_top(by[layer], n, self.L * 2 * w, lo)
            pole_list(cols, name, ids, values, "share", w, P=2)
        if self.kq:
            mean = self.q_mean[lo:lo + self.per_layer].cpu() / n
            cols["driven_q_mean_share"] = pa.array(torch.where((cnt > 0) & (layer in self.kq_layers), mean, float("nan")).numpy())
        return cols

    @torch.inference_mode()
    def read_through(self, docs: list[torch.Tensor], batch_docs: int = 32) -> None:
        """``by_qk``, ``by_k``, ``by_q``, ``q_mean`` and ``count`` alone, as ``run`` leaves them (``17_firings.py --parts
        ov_through``): the documents holding a firing that is split into sources, ``batch_docs`` at a time, each such
        firing at a DeltaNet layer split exactly over the QK neurons it read through, at a softmax layer with K and Q
        neurons over them to first order (``read_into``, over a layer's firings at once), without the sources."""
        cap, per, dev = {}, self.per_layer, self.dev
        self.docs = docs
        through = torch.tensor([(g.deltanet and self.QW > 0) or l in self.kq_layers for l, g in enumerate(arch.layout(MODEL))])
        keep = (self.doc < len(docs)) & (self.rank < N_CONTEXTS) & through[self.row // per]
        doc, pos, row = self.doc[keep].long(), self.pos[keep].long(), self.row[keep].long()
        needed = sorted((row // per).unique().tolist())
        if not needed:
            return
        hooks = self.input_hooks(cap, lambda h: h, stream=False, only_layers=needed)

        class _Stop(Exception):
            pass

        def _halt(*_):
            raise _Stop
        max_l = max(needed)
        if max_l < self.L - 1:
            hooks.append(self.flow.layers[max_l].register_forward_hook(_halt))
        uniq = doc.unique_consecutive()
        t0 = time.perf_counter()
        for i in range(0, len(uniq), batch_docs):
            ds = uniq[i:i + batch_docs]
            ids, mask = corpus.batch([docs[d] for d in ds.tolist()])
            cap.clear()
            try:
                self.stack(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
            except _Stop:
                pass
            finally:
                restore_fp32(self.stack)
            lo, hi = int(torch.searchsorted(doc, ds[0])), int(torch.searchsorted(doc, ds[-1], right=True))
            fb = torch.searchsorted(ds, doc[lo:hi]).to(dev)
            ft, fr = pos[lo:hi].to(dev), row[lo:hi].to(dev)
            fM = fr // per
            for m in fM.unique().tolist():
                at_m = (fM == m).nonzero().squeeze(1)
                with fp32_layer(self.stack, m, mixer_parts(self.flow.layers[m])):
                    bs = fb[at_m].unique()
                    prep = self.prepare(m, bs.tolist(), cap)
                self.read_into(m, prep, torch.searchsorted(bs, fb[at_m]), ft[at_m], fr[at_m])
            self.flush()
            self.count.index_add_(0, fr.cpu(), torch.ones(len(fr)))
            if i // batch_docs % 200 == 0 or i + batch_docs >= len(uniq):
                print(f"{time.strftime('%H:%M:%S')} read through: {min(i + batch_docs, len(uniq))}/{len(uniq)} documents, "
                      f"{hi} firings, {time.perf_counter() - t0:.0f}s", flush=True)
        for x in hooks:
            x.remove()

    def looked_columns(self, doc: torch.Tensor, pos: torch.Tensor, sp: torch.Tensor, share: torch.Tensor, prefix: str = "") -> dict:
        """``src_pos``, ``src_share``, ``src_tokens``, ``src_contexts`` from the acts table's ``top_doc`` and ``top_pos`` and each
        top firing's looked-at position ``sp`` and share (``[rows, TOP]``)."""
        cols = {f"{prefix}src_pos": fixed(sp.int()), f"{prefix}src_share": fixed(share)}
        docs = self.docs or []
        tok = tokenizer()
        dec = functools.cache(lambda i: tok.decode([i]))
        doc, pos, sp = doc.tolist(), pos.tolist(), sp.tolist()
        cols[f"{prefix}src_tokens"] = pa.array([" | ".join(f"{dec(x)!r}×{c}" for x, c in Counter(
            int(docs[d][s_]) for d, s_ in zip(dr, sr) if s_ >= 0).most_common(5)) for dr, sr in zip(doc, sp)])
        entries, counts = [], []
        n_docs = len(docs)
        for dr, pr, sr in zip(doc, pos, sp):
            n0 = len(entries)
            for d, p, s_ in zip(dr[:N_CONTEXTS], pr[:N_CONTEXTS], sr[:N_CONTEXTS]):
                if 0 <= d < n_docs:
                    entries.append((d, p, s_ if s_ >= 0 else None))
            counts.append(len(entries) - n0)
        dec_ctx = batch_contexts(tok, docs, entries)
        ctxs, off = [], 0
        for c in counts:
            ctxs.append(" ‖ ".join(dec_ctx[off:off + c]))
            off += c
        cols[f"{prefix}src_contexts"] = pa.array(ctxs)
        return cols

    def summary(self) -> dict:
        """``HeadSources.summary``, and per layer what its top firings looked at (``looked``): how many, the share at
        their own position (``own``) and 1-3 back (``near``, a DeltaNet convolution's window), and the looked-at
        position's mean share of the channel's mixed value (``share``)."""
        out, lk = super().summary(), self.looked.cpu().double()
        for M in out:
            n = float(lk[M, 0])
            out[M]["looked"] = {"n": int(n), **{k: float(lk[M, i]) / max(n, 1) for i, k in ((1, "own"), (2, "near"), (3, "share"))}}
        return out


class QKSources(OVSources):
    """The ``qk_neurons/sources`` tables (``17_firings.py --parts qk``): what drives each QK neuron pole's two
    sides at their first ``N_CONTEXTS`` top firings (``neuron_lens.qk_neurons``), each side through its own input
    (channel ``x``): with SiLU's ratio, the head's L2 norm and the side's other factor held (``β̄``; the slot's size at the
    read), its activation is its channel of the convolution, linear in the residual at the window's positions, as a
    DeltaNet OV neuron's value is through its taps. A row of the grid is a pole's side (``qk_neurons.rows``).

    At every top firing of a query side, what it read: the read split exactly over writers ``r ≤ t``
    (``qk_neurons.writer_shares``), the writer with the largest share past the document's first position (``src_*``,
    as an OV neuron's looked-at position), and over its first ``N_CONTEXTS`` the OV neurons its part goes
    to (``feeds_ov_*``: each OV neuron's share of the part's squared norm, in the pole the part pushes it toward).
    At every top firing of either side, its write (``write``, a sum per row on the scale of the residual entering the
    layer), through the output projection, exactly: a read's part, and a key's term in every later read of its slot in the
    document (``qk_neurons.key_writes``); ``wcard``, the same over the first ``N_CONTEXTS``, which a card may show."""
    channels = ("x",)
    what = "QK neuron"

    def __init__(self, stack, dev, positions: int, layers: list[int]):
        self.setup(stack, dev, positions)
        self.layers = layers
        self.W = self.flow.ov_width  # OV neurons' grid (the feeds_ov lists)
        self.QW = QW = qk_neurons.width(MODEL)
        plans = []
        for l in layers:  # every top firing of each side, with its rank, on the grid
            t = pq.read_table(neuron_table("acts", l, site="qk"), columns=[f"{s}_top_{x}" for s in "kq" for x in ("doc", "pos", "val")])
            doc, pos, val = (qk_neurons.sided(t, f"top_{x}").flatten(0, 2) for x in ("doc", "pos", "val"))
            r, k = (val > 0).nonzero(as_tuple=True)
            plans.append((doc.long()[r, k], pos.long()[r, k], qk_neurons.rows(MODEL, l).flatten()[r], k))
        doc, pos, row, rank = (torch.cat(x) for x in zip(*plans))
        order = doc.argsort(stable=True)
        self.doc, self.pos, self.row, self.rank = doc[order], pos[order], row[order], rank[order]
        self.accumulators(4 * QW)
        self.src_pos = torch.full((self.L * 4 * QW, TOP), -1, dtype=torch.int32)
        self.src_share = torch.full((self.L * 4 * QW, TOP), float("nan"))
        self.looked = torch.zeros(self.L, 4, device=dev)  # per layer: reads, by their own position, 1-3 back, shares' sum
        self.feeds = defaultdict(list)  # per layer: (rows, OV neuron pole ids, shares)
        d = self.flow.all_heads.shape[0]
        self.write = {l: torch.zeros(4 * QW, d) for l in layers}  # per layer and row, the writes' sum
        self.wcard = {l: torch.zeros(4 * QW, d) for l in layers}  # ... over the first N_CONTEXTS firings, the cards'
        self.docs, self.buf, self.wbuf = None, [], []
        self.sc = torch.cat([torch.ones(1, device=dev), self.flow.scalars.cumprod(0)])

    def prepare(self, m: int, bs: list[int], cap: dict):
        lay = self.flow.layers[m]
        return qk_neurons.unrolled(anatomy.module(lay, anatomy.parts(lay).mixer),
                                      layers._normed(_input_norm(lay), cap["y", m][bs])[0])

    def groups(self, m: int, bs: list[int], at: torch.Tensor, fb: torch.Tensor, cap: dict, lens: list[int]):
        """The batch's documents at once (a document at a time, the per-document launches were most of the pass's time):
        ``(bi [F], firings, y [B, T, d], inv [B, T, 1])``, each firing's document's index in ``bs``."""
        b = torch.tensor(bs, device=self.dev)
        y = cap["y", m][b]
        yield torch.searchsorted(b, fb[at]), at, y, self.input_scale(y, m)

    def doc_reads(self, m: int, prep, bi: torch.Tensor, j: torch.Tensor, t: torch.Tensor, y: torch.Tensor, inv: torch.Tensor) -> dict:
        """Per firing (its document ``bi`` among ``y``'s, ``[B, T, d]``), its side's channel of the convolution as a read of
        the residual at the window's positions: ``{"x": (r [F, d], w [F, T], own [F], wt [F])}``, the weights summing the
        reads to the side's SiLU output."""
        lay = self.flow.layers[m]
        mix = anatomy.module(lay, anatomy.parts(lay).mixer)
        ln = _input_norm(lay)
        gamma = 1.0 if ln is None else norm_weight(ln).float()
        side, n = (j // self.QW) % 2, j % self.QW
        col = torch.where(side == 0, mix.key_dim + n, n)  # the convolution's channels: queries, keys, values
        F_ = len(j)
        c = prep.c[bi, t, col]
        sv = torch.sigmoid(c)  # SiLU's ratio, held
        cw = mix.conv1d.weight.squeeze(1)[col].float()  # [F, K]
        K = cw.shape[-1]
        pos_k = t[:, None] - torch.arange(K, device=self.dev)[None, :]
        ok = pos_k >= 0
        pos_c = pos_k.clamp_min(0)
        # Causal conv transpose of a delta at t: tap lag d = 0..K-1 reads t - d with weight cw[:, K - 1 - d].
        wt_k = (sv[:, None] * cw.flip(-1) * ok) * inv[bi[:, None], pos_c, 0] / (sv * c)[:, None]
        r = layers.delta_parts(mix).qkv[col].float() * gamma
        r = r - r.mean(-1, keepdim=True) if self.flow.centred else r
        one = torch.ones(F_, device=self.dev)
        return {"x": (r, (pos_c, wt_k), torch.zeros(F_, device=self.dev), one)}

    def look(self, m: int, prep, bi: torch.Tensor, rows: torch.Tensor, t: torch.Tensor, rank: torch.Tensor, reads: dict,
             y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """At the batch's firings (their documents ``bi`` among ``y``'s): each read's top writer ``(position, share)`` (−1
        for keys), the OV neurons the reads split into sources feed, and every firing's write."""
        j = rows % self.per_layer
        side, n = (j // self.QW) % 2, j % self.QW
        at, sh = torch.full_like(t, -1), torch.full(t.shape, float("nan"), device=self.dev)
        a0 = 0 if m == 0 else self.flow.head_end[m - 1]
        Wo = self.flow.all_heads[:, a0:self.flow.head_end[m]]  # [d, Hv · dv]: the output projection's columns
        yt = y[bi, t]
        yc = yt - yt.mean(-1, keepdim=True) if self.flow.centred else yt
        rms = yc.pow(2).mean(-1).sqrt().clamp_min(1e-12)  # the writes on the scale of the residual entering the layer
        vec = torch.zeros(len(t), Wo.shape[0], device=self.dev)
        q = side == 1
        if q.any():
            coef, part = qk_neurons.read_parts(prep, bi[q], t[q], n[q])
            share = qk_neurons.writer_shares(prep, bi[q], t[q], coef, part)
            share[:, 0] = torch.where(t[q] > 0, -torch.inf, share[:, 0])  # past the first, as an OV neuron's
            a = share.argmax(1)
            at[q], sh[q] = a, share.gather(1, a[:, None])[:, 0]
            back = t[q] - a
            self.looked[m] += torch.stack([torch.ones_like(back), back == 0, (back > 0) & (back <= 3), sh[q]], 1).float().sum(0)
            flat = part.flatten(1)  # [F, Hv · dv]: OV neurons
            vec[q] = flat @ Wo.T
            keep = rank[q] < N_CONTEXTS
            if keep.any():
                p2 = flat[keep].pow(2)
                v, i = (p2 / p2.sum(1, keepdim=True).clamp_min(1e-30)).topk(min(RANK, p2.shape[1]), dim=1)
                ids = m * 2 * self.W + i + self.W * (flat[keep].gather(1, i) < 0)
                self.buf.append((self.feeds[m], rows[q][keep], ids, v))
        k = ~q
        if k.any():
            vec[k] = qk_neurons.key_writes(prep, bi[k], t[k], n[k]).flatten(1) @ Wo.T
        self.wbuf.append((m, j, vec / rms[:, None], rank < N_CONTEXTS))
        return at, sh

    def flush(self) -> None:
        super().flush()
        for m, j, v, card in self.wbuf:
            j, v, card = j.cpu(), v.cpu(), card.cpu()
            self.write[m].index_add_(0, j, v)
            self.wcard[m].index_add_(0, j[card], v[card])
        self.wbuf = []

    def table(self, layer: int, extra: dict | None = None) -> dict:
        """A layer's rows, a pole each: per side the sources' columns (``columns``; ``k_*``, ``q_*``) and ``extra``'s (columns
        over the layer's rows of the grid), and the query side's top writers (``q_src_*``, as an OV neuron's
        looked-at position) and feeds (``q_feeds_ov_*``)."""
        lo = layer * self.per_layer
        cols = self.columns([layer]) | (extra or {})
        ids, values = mean_top(self.feeds[layer], self.count[lo:lo + self.per_layer].clamp_min(1), self.L * 2 * self.W, lo)
        pole_list(cols, "feeds_ov", ids, values, "share", self.W, P=2)
        R = qk_neurons.rows(MODEL, layer) - lo  # [2, 2, n]: the layer's rows
        out = neuron_keys(layer, qk_neurons.width(MODEL, layer), site="qk")
        for s, side in enumerate("kq"):
            take = pa.array(R[:, s].flatten().numpy())
            out |= {f"{side}_{k.removeprefix('x_')}": v.take(take) for k, v in cols.items() if side == "q" or not k.startswith("feeds_")}
        t = pq.read_table(neuron_table("acts", layer, site="qk"), columns=["q_top_doc", "q_top_pos"])
        rq = lo + R[:, 1].flatten()
        return out | self.looked_columns(column(t, "q_top_doc").long(), column(t, "q_top_pos").long(),
                                         self.src_pos[rq].long(), self.src_share[rq], prefix="q_")

    def means(self, layer: int, count: torch.Tensor, card: bool = False) -> torch.Tensor:
        """``[4W, d]``: the layer's mean writes (``card``: over the first ``N_CONTEXTS`` firings), ``count`` ``[4W]`` each
        row's firings."""
        return (self.wcard if card else self.write)[layer] / count.clamp_min(1)[:, None]


class KQSources(OVSources):
    """The sources and feeds of the ``k_neurons/sources`` and ``q_neurons/sources`` tables (``17_firings.py --parts
    kq``), at each K and Q neuron pole's first ``N_CONTEXTS`` top firings (``neuron_lens.kq_neurons``).

    - **What drives it** (the channel ``x``, its prefix dropped): a K or Q neuron is a filter of its head's keys or
      queries after their norms; with the norms' scales held (the input norm's and the q/k norm's, per head or over the
      whole projection) it is linear in the residual at its own position, its row (``kq_neurons.read_rows``) less the
      constant ``w · mean``. Its parts are signed by its sign at the firing and weighed by its size, as an OV neuron's
      gate's are, so a firing near the head's mean weighs what it moves.
    - **What it moves** (``feeds_ov_*``): its first-order parts of the OV neurons it reaches (``kq_neurons.q_feeds``,
      ``k_feeds``), a Q neuron's in its head at its query, a K neuron's in the heads reading its key, summed over the
      later queries; each OV neuron's share of the parts' squared norm, in the pole the part pushes it toward, as a QK
      neuron's query side's.

    A layer's rows are its K neuron poles, then its Q neuron poles, ``+`` poles first, each side on its grid
    (``kq_neurons.width``)."""
    channels = ("x",)
    what = "K and Q neuron"
    summary = HeadSources.summary

    def __init__(self, stack, dev, positions: int, layers: list[int]):
        self.setup(stack, dev, positions)
        self.layers = layers
        self.W = self.flow.ov_width  # OV neurons' grid (the feeds_ov lists)
        self.QW, self.kq, self.kq_layers, self.bases = 0, False, set(layers), {}
        self.nw = {s: kq_neurons.width(MODEL, s) for s in "kq"}
        self.off = {"k": 0, "q": 2 * self.nw["k"]}
        per = 2 * (self.nw["k"] + self.nw["q"])
        self.read, self.const = {}, {}
        plans = []
        for l in layers:  # every top firing of each side, with its rank (the first N_CONTEXTS are split into sources)
            for s in "kq":
                t = pq.read_table(neuron_table("acts", l, site=s), columns=["top_doc", "top_pos", "top_val"])
                r, k = (column(t, "top_val") > 0).nonzero(as_tuple=True)
                plans.append((column(t, "top_doc").long()[r, k], column(t, "top_pos").long()[r, k],
                              self.grid_rows(l, s)[r] + l * per, k))
        doc, pos, row, rank = (torch.cat(x) for x in zip(*plans))
        order = doc.argsort(stable=True)
        self.doc, self.pos, self.row, self.rank = doc[order], pos[order], row[order], rank[order]
        self.accumulators(per)
        self.feeds = defaultdict(list)  # per layer: (rows, OV neuron pole ids, shares)
        self.docs, self.buf = None, []
        self.sc = torch.cat([torch.ones(1, device=dev), self.flow.scalars.cumprod(0)])
        self.at = None

    def grid_rows(self, layer: int, side: str) -> torch.Tensor:
        """``[2 f]``: a side's table rows (``+`` poles first) as rows of the layer's grid."""
        f = kq_neurons.width(MODEL, side, layer)
        r = torch.arange(2 * f)
        return self.off[side] + r % f + self.nw[side] * (r // f)

    def unit(self, j: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows ``j`` of a layer's grid as ``(is a Q neuron, unit)``."""
        q = j >= self.off["q"]
        n = torch.where(q, (j - self.off["q"]) % self.nw["q"], j % self.nw["k"])
        return q, n

    def doc_reads(self, m: int, prep: kq_neurons.State, bi: torch.Tensor, j: torch.Tensor, t: torch.Tensor,
                  y: torch.Tensor, inv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per firing (its document ``bi`` among ``y``'s, ``[B, T, d]``), its unit as a 1-hot read of the residual at
        its own position: ``(r [F, d], wt_pos [F], own [F], wt [F])``, signed by the unit's sign there and weighed by
        its size."""
        if m not in self.read:
            r, b = kq_neurons.read_rows(MODEL, m, self.dev), self.bases[m]
            self.read[m] = r
            self.const[m] = {s: -torch.einsum("gcd,gd->gc", b[s]["W"], b[s]["mu"]).flatten() for s in "kq"}  # −w · mean
        q, n = self.unit(j)
        hd = prep.K.shape[-1]
        hk, hq, c = torch.where(q, 0, n // hd), torch.where(q, n // hd, 0), n % hd
        r = torch.where(q[:, None], self.read[m]["q"][torch.where(q, n, 0)], self.read[m]["k"][torch.where(q, 0, n)])
        own = torch.where(q, self.const[m]["q"][torch.where(q, n, 0)], self.const[m]["k"][torch.where(q, 0, n)])
        pre = torch.where(q, prep.Q[bi, t, hq, c], prep.K_raw[bi, t, hk, c])
        side_rms = lambda x, h: 1.0 if x is None else (x[bi, t, h, 0] if x.dim() == 4 else x[bi, t, 0])  # noqa: E731
        rms = torch.where(q, side_rms(prep.rq, hq), side_rms(prep.rk, hk))
        sg = torch.where(pre < 0, -1.0, 1.0)
        return r, inv[bi, t, 0] * rms * sg, own * sg, pre.abs()

    def look(self, m: int, prep: kq_neurons.State, bi: torch.Tensor, rows: torch.Tensor, t: torch.Tensor) -> None:
        """The OV neurons each split firing moves (``feeds_ov_*``)."""
        q, n = self.unit(rows % self.per_layer)
        hd, dev = prep.o.shape[-1], self.dev
        units = torch.arange(hd, device=dev)
        for side in (True, False):
            at = (q == side).nonzero().squeeze(1)
            if not len(at):
                continue
            u, b_, t_ = n[at], bi[at], t[at]
            if side:
                f = kq_neurons.q_feeds(prep, b_, t_, u // hd, u % hd)  # [F, hd]: the head's OV neurons
                ids = (u // hd * hd)[:, None] + units
            else:
                f = kq_neurons.k_feeds(prep, b_, t_, u // hd, u % hd).flatten(1)  # [F, rep · hd]: the heads reading it
                heads = (u // hd)[:, None] * prep.rep + torch.arange(prep.rep, device=dev)
                ids = ((heads * hd)[..., None] + units).flatten(1)
            p2 = f.pow(2)
            self.buf.append((self.feeds[m], rows[at], m * 2 * self.W + ids + self.W * (f < 0),
                             p2 / p2.sum(1, keepdim=True).clamp_min(1e-30)))

    @torch.inference_mode()
    def run(self, docs: list[torch.Tensor], batch_docs: int = 32, accs: dict | None = None, matcher=None) -> None:
        """Single forward pass over the unique documents holding any K/Q top firing: accumulates ``before``/``pred``
        means (``accs``), exact pairings (``matcher``), and 1-hot source splits + ``feeds_ov`` for the first
        ``N_CONTEXTS`` firings, sharing one ``kq_neurons.attend`` per softmax layer per batch. Captures upstream
        activations only at unique split-firing positions ``self.at`` (tiny memory, allowing large ``batch_docs``)."""
        cap, per, dev = {}, self.per_layer, self.dev
        self.docs = docs
        keep = self.doc < len(docs)
        doc, pos, row, rank = self.doc[keep].long(), self.pos[keep].long(), self.row[keep].long(), self.rank[keep]
        uniq = doc.unique_consecutive()
        if not len(uniq):
            return
        pick = lambda h: h[self.at].unsqueeze(0)  # [1, U, ...]: 1-hot positions only
        hooks = self.flow.hooks(cap, pick)
        for l in self.layers:
            lay = self.flow.layers[l]
            ln = _input_norm(lay)
            hooks.append(ln.register_forward_pre_hook(lambda mod, a, l=l: cap.__setitem__(("y", l), a[0].float())) if ln is not None
                         else lay.register_forward_pre_hook(lambda mod, a, kw, l=l: cap.__setitem__(
                             ("y", l), (a[0] if a else kw["hidden_states"]).float()), with_kwargs=True))
        if accs is not None:
            hooks += accs["k"].hooks(self.stack) + accs["q"].hooks(self.stack)
        widths = {s: {l: kq_neurons.width(MODEL, s, l) for l in self.layers} for s in "kq"}
        empty_idx = (torch.empty(0, dtype=torch.long, device=dev), torch.empty(0, dtype=torch.long, device=dev))
        t0 = time.perf_counter()
        for i in range(0, len(uniq), batch_docs):
            ds = uniq[i:i + batch_docs]
            lens_list = [len(docs[d]) for d in ds.tolist()]
            ids, mask = corpus.batch([docs[d] for d in ds.tolist()])
            B, T = ids.shape
            lens = torch.tensor(lens_list, device=dev)
            lo, hi = int(torch.searchsorted(doc, ds[0])), int(torch.searchsorted(doc, ds[-1], right=True))
            fb = torch.searchsorted(ds, doc[lo:hi]).to(dev)
            ft, fr, fk = pos[lo:hi].to(dev), row[lo:hi].to(dev), rank[lo:hi].to(dev)
            fM = fr // per
            order = fM.argsort(stable=True)
            fb, ft, fr, fM, fk = fb[order], ft[order], fr[order], fM[order], fk[order]
            split = fk < N_CONTEXTS
            if split.any():
                keys = fb[split] * T + ft[split]
                u_keys, u_inv = keys.unique(return_inverse=True)
                self.at = (u_keys // T, u_keys % T)
                u_of = torch.full_like(fb, -1)
                u_of[split] = u_inv
            else:
                self.at = empty_idx
                u_of = None
            if accs is not None:
                bk, bq = {}, {}
                for m in fM.unique().tolist():
                    at_m = (fM == m).nonzero().squeeze(1)
                    j_m = fr[at_m] % per
                    is_q = j_m >= self.off["q"]
                    if (~is_q).any():
                        ik = at_m[~is_q]
                        jk = j_m[~is_q]
                        rk = (jk // self.nw["k"]) * widths["k"][m] + (jk % self.nw["k"])
                        bk[m] = (fb[ik], ft[ik], torch.full_like(ft[ik], -1), rk.long())
                    if is_q.any():
                        iq = at_m[is_q]
                        jq = j_m[is_q] - self.off["q"]
                        rq = (jq // self.nw["q"]) * widths["q"][m] + (jq % self.nw["q"])
                        bq[m] = (fb[iq], ft[iq], torch.full_like(ft[iq], -1), rq.long())
                accs["k"].set_batch(bk)
                accs["q"].set_batch(bq)
            cap.clear()
            try:
                self.stack(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
            finally:
                restore_fp32(self.stack)
            if accs is not None:
                accs["k"].flush()
                accs["q"].flush()
            R, Wpos, own, wts, Ms, Upos, Fr_s = [], [], [], [], [], [], []
            for m in fM.unique().tolist():
                at_m = (fM == m).nonzero().squeeze(1)
                bs = fb[at_m].unique()
                has_split = bool(split[at_m].any())
                if m not in self.bases:
                    self.bases[m] = kq_neurons.basis(MODEL, m, dev)
                lay = self.flow.layers[m]
                with fp32_layer(self.stack, m, mixer_parts(lay)):
                    y_b = cap["y", m][bs]
                    prep = kq_neurons.attend(attention(lay), layers._normed(_input_norm(lay), y_b)[0],
                                             self.bases[m], need_ov=has_split)
                    if matcher is not None:
                        bi_all = torch.searchsorted(bs, fb[at_m])
                        matcher.match_state(m, prep, lens[bs], bi_all, ft[at_m], fr[at_m] % per, fk[at_m],
                                            self.off["q"], self.nw["k"], self.nw["q"])
                    if has_split:
                        idx = at_m[split[at_m]]
                        bi_s = torch.searchsorted(bs, fb[idx])
                        inv_b = self.input_scale(y_b, m)
                        rr, wp, oo, wt = self.doc_reads(m, prep, bi_s, fr[idx] % per, ft[idx], y_b, inv_b)
                        self.look(m, prep, bi_s, fr[idx], ft[idx])
                        R.append(rr), Wpos.append(wp), own.append(oo), wts.append(wt)
                        Ms.append(torch.full_like(idx, m)), Upos.append(u_of[idx]), Fr_s.append(fr[idx])
            self.flush()
            if not R:
                if i // batch_docs % 50 == 0 or i + batch_docs >= len(uniq):
                    print(f"{time.strftime('%H:%M:%S')} {self.what} sources: {min(i + batch_docs, len(uniq))}/{len(uniq)} documents, "
                          f"{hi} firings, {time.perf_counter() - t0:.0f}s", flush=True)
                continue
            R, Wpos, own, wts, Ms, Upos, Fr_s = (torch.cat(x) for x in (R, Wpos, own, wts, Ms, Upos, Fr_s))
            Fs = len(Ms)
            z_db = torch.zeros(Fs, dtype=torch.long, device=dev)
            s = self.split_rows(cap, Ms, R, z_db, (Ms, z_db, Upos),
                                sparse=(torch.arange(Fs, device=dev), Upos[:, None], Wpos[:, None]))
            total = s["emb"] + s["const"] + own + s["heads"].sum(1) + s["mlp"]
            rows_c, Mc = Fr_s.cpu(), Ms.cpu()
            wts_c, err_c = wts.cpu(), (total - wts).abs().cpu()
            dd = self.dense["x"]
            self.weight["x"].index_add_(0, rows_c, wts_c)
            dd["emb"].index_add_(0, rows_c, s["emb"].cpu())
            dd["mlp"].index_add_(0, rows_c, s["mlp"].cpu())
            dd["const"].index_add_(0, rows_c, (s["const"] + own).cpu())
            dd["heads"].index_add_(0, rows_c, s["heads"].cpu())
            self.err["x"].scatter_reduce_(0, Mc, err_c, "amax")
            ni_c, nv_c = s["ntop"][0].cpu().int(), s["ntop"][1].cpu()
            ai_c, av_c = s["atop"][0].cpu().int(), s["atop"][1].cpu()
            for m in Mc.unique().tolist():
                at_m = Mc == m
                self.sparse["x"][m].append((rows_c[at_m], ni_c[at_m], nv_c[at_m]))
                self.ov["x"][m].append((rows_c[at_m], ai_c[at_m], av_c[at_m]))
            self.count.index_add_(0, rows_c, torch.ones(Fs))
            wid, wl = s["with"]
            n_w, j_w = (wl > 0).nonzero(as_tuple=True)
            for m in Ms[n_w].unique().tolist():
                at_m = Ms[n_w] == m
                self.sparse["with"][m].append((Fr_s[n_w][at_m].cpu(), wid[n_w, j_w][at_m].int().cpu()))
            if i // batch_docs % 50 == 0 or i + batch_docs >= len(uniq):
                print(f"{time.strftime('%H:%M:%S')} {self.what} sources: {min(i + batch_docs, len(uniq))}/{len(uniq)} documents, "
                      f"{hi} firings, {time.perf_counter() - t0:.0f}s", flush=True)
        for x in hooks:
            x.remove()

    def table(self, layer: int, side: str) -> dict:
        """A side's rows of a layer (``+`` poles first): the sources' columns (``columns``, the channel's prefix dropped)
        and ``feeds_ov_*``."""
        lo = layer * self.per_layer
        cols = self.columns([layer])
        ids, values = mean_top(self.feeds[layer], self.count[lo:lo + self.per_layer].clamp_min(1), self.L * 2 * self.W, lo)
        pole_list(cols, "feeds_ov", ids, values, "share", self.W, P=2)
        take = pa.array(self.grid_rows(layer, side).numpy())
        return {k.removeprefix("x_"): v.take(take) for k, v in cols.items()}
