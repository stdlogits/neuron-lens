"""Exact fp32 forward passes on half-stored decoder stacks (``Fp32Cast``, ``load_fp32_stack``)."""
from contextlib import contextmanager

import torch

from neuron_lens import device as _dev
from neuron_lens.models import anatomy, registry, weights


class Fp32Cast:
    """Keep a decoder stack's layers in their checkpoint half dtype (in VRAM, or pinned host memory past ``offload``)
    and upcast one layer at a time to fp32 on ``dev`` for its forward pass (``17_firings.py``, ``edges_in_context.py``).
    Non-layer modules (embeddings, final norm, RoPE) stay in fp32 on ``dev``."""

    def __init__(self, stack, dev: torch.device, offload: int | None = None):
        self.stack, self.dev, self.offload = stack, torch.device(dev), offload
        self.active: int | None = None
        self.only: set[int] | None = None  # the active layer's upcast tensors (ids), where only some are
        self.prefetch_stream = (
            torch.cuda.Stream(device=self.dev)
            if (self.dev.type == "cuda" and offload is not None and offload < len(stack.layers))
            else None
        )
        self._prefetched_layer: int | None = None
        self._prefetched: dict[int, torch.Tensor] = {}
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

    def _clear_prefetch(self) -> None:
        if self._prefetched:
            if self.prefetch_stream is not None:
                torch.cuda.current_stream(self.dev).wait_stream(self.prefetch_stream)
            self._prefetched.clear()
        self._prefetched_layer = None

    def _prefetch(self, j: int) -> None:
        """Asynchronously stage offloaded layer ``j``'s half weights onto ``self.dev`` on ``self.prefetch_stream``."""
        if self.prefetch_stream is None or j >= len(self.saved) or j < self.offload:
            return
        if self._prefetched_layer == j:
            return
        self._clear_prefetch()
        staged: dict[int, torch.Tensor] = {}
        try:
            with torch.cuda.stream(self.prefetch_stream):
                for t, orig in self.saved[j]:
                    if orig.device != self.dev:
                        staged[id(t)] = orig.to(device=self.dev, non_blocking=True)
        except Exception:
            staged.clear()
            raise
        self._prefetched = staged
        self._prefetched_layer = j

    def enter(self, i: int, only: set[int] | None = None, *, prefetch: bool = True) -> None:
        """Upcast layer ``i``, or only its tensors whose ids are in ``only``. On CUDA with offloaded layers,
        consumes any 1-layer-ahead staged half weights from ``prefetch_stream`` and launches async H2D prefetch
        for layer ``i + 1`` when running a full-layer sequential pass."""
        if self.active == i and self.only is None:
            return
        if self.active is not None and self.active != i:
            self.exit(self.active)
        staged: dict[int, torch.Tensor] | None = None
        cur_stream = None
        if self._prefetched_layer == i:
            if self.prefetch_stream is not None:
                cur_stream = torch.cuda.current_stream(self.dev)
                cur_stream.wait_stream(self.prefetch_stream)
            staged = self._prefetched
            self._prefetched = {}
            self._prefetched_layer = None
        elif self._prefetched_layer is not None:
            self._clear_prefetch()
        try:
            for t, orig in self.saved[i]:
                if only is not None and id(t) not in only:
                    continue
                if staged is not None and id(t) in staged:
                    s = staged.pop(id(t))
                    if cur_stream is not None:
                        s.record_stream(cur_stream)
                    t.data = s if s.dtype == torch.float32 else s.to(dtype=torch.float32)
                    del s
                elif orig.dtype != torch.float32 or orig.device != self.dev:
                    t.data = orig.to(device=self.dev, dtype=torch.float32, non_blocking=True)
            if staged:
                if cur_stream is not None:
                    for s in staged.values():
                        s.record_stream(cur_stream)
                staged.clear()
            self.active, self.only = i, only
            if prefetch and only is None and self.prefetch_stream is not None:
                self._prefetch(i + 1)
        except Exception:
            for t, orig in self.saved[i]:
                t.data = orig
            self.active = self.only = None
            if staged:
                if cur_stream is not None:
                    for s in staged.values():
                        s.record_stream(cur_stream)
                staged.clear()
            self._clear_prefetch()
            raise

    def exit(self, i: int) -> None:
        if self.active != i:
            return
        la = getattr(self.stack.layers[i], "linear_attn", None)
        if la is not None and hasattr(la, "_qkv_cat_cache"):
            delattr(la, "_qkv_cat_cache")
        for t, orig in self.saved[i]:
            t.data = orig
        self.active = self.only = None

    def restore(self) -> None:
        if self.active is not None:
            self.exit(self.active)
        self._clear_prefetch()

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
    c.enter(i, {id(t) for m in mods for t in (*m.parameters(), *m.buffers())} if mods else None, prefetch=False)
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

    from relp.adapters import decoder_stack

    dev = torch.device(device)
    if cast is None:
        if offload is not None:
            cast = True
        elif (mem := _dev.total_memory(dev)) is not None:
            fp32_bytes = sum(p.numel() for p in anatomy.skeleton(model_id)[1].parameters()) * 4
            cast = fp32_bytes > 0.55 * mem
        else:
            cast = False
    if not cast:
        lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval().requires_grad_(False)
        stack = decoder_stack(lm).to(dev)
        del lm
        return stack
    dt = registry.half_dtype(AutoConfig.from_pretrained(model_id))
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
