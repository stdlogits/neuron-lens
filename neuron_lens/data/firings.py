"""What is in the residual at each neuron pole's top firings, for ``17_firings.py``.

One forward pass over the activation documents. At each firing (``acts``' ``top_doc``, ``top_pos``,
where ``top_val > 0``), per layer and pole, a running sum of

- ``before``: the residual entering the norm that feeds the layer's MLP (the input ``mid`` targets read);
- ``mlp``: the layer's MLP output as it reaches the residual;
- ``pred``: the final residual, normalized as the final norm does: through the unembedding, the mean of it is the
  model's mean logit there (for Gemma 4, the softcap is applied to the mean, not to each firing's logits).

``before`` and ``mlp`` share the firing's scale, ``1 / rms(before)``, and so stay additive: the residual
after the layer is ``before · s + mlp`` (``s`` Gemma 4's ``layer_scalar``, 1 for Qwen3), plus the layer's attention in
a parallel block (GPT-NeoX's). Where the norms are LayerNorms (``geometry.centred``) all three are centred, as every reader
sees them, and the scale is ``1 / std``.

Also per firing, what the pole does to the part of the residual it reads. Under RelP's rules (the norm's scale ``k = 1 / rms``
and ``φ(g) / g`` held) the activation is exactly linear in the residual ``x``, ``a = c · x`` with
``c = ½ (φ(g) / g) k (u r_gate + g r_up)``, and the neuron's whole contribution is the rank-one map ``x → w (c · x)`` (``w`` its
write as the residual sees it). Along ``c`` that map multiplies the residual by ``parallel = c · w``, positive where the
pole amplifies what it reads, negative where it suppresses it; off ``c`` it adds ``orthogonal = √(‖c‖²‖w‖² − (c · w)²)`` of the
same size. Both are numbers per unit of what the pole reads, unchanged by rescaling ``up`` against ``down``. An ungated MLP
(GPT-NeoX's) reads ``g = k r · x + b`` with ``r`` its centred input row and ``b = W_in β + b_in`` its constant (the norm's
and the projection's biases), and ``c = φ(g) k r``. A sparse MLP's neuron (``neuron_lens.experts``) carries its routing
weight ``ρ`` at the firing (its shared expert's gate, for a shared neuron), held as the norm's scale is: ``c`` times ``ρ``.
"""
import queue
import threading

import torch

from neuron_lens import device as _dev
from neuron_lens.models import anatomy, experts, projections
from relp.adapters import final_norm, probe_norm_offset
from relp.rules import act_factor, is_centred, mlp_act, norm_eps

SITES = ("before", "mlp", "pred")
HEAD_SITES = ("before", "src", "attn", "pred")
EXPERT_SITES = ("before", "mlp", "out", "pred")


def firing_plan(doc: torch.Tensor, pos: torch.Tensor, val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A layer's firings from its ``[P·f, K]`` ``top_doc``, ``top_pos``, ``top_val``: ``(doc, pos, pole row)``,
    flat, sorted by document, those with a positive value."""
    row, k = (val > 0).nonzero(as_tuple=True)
    d = doc[row, k]
    order = d.argsort(stable=True)
    return d[order].int(), pos[row, k][order].int(), row[order].int()


def head_firing_plan(doc: torch.Tensor, pos: torch.Tensor, src: torch.Tensor,
                     val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A layer's head firings from its ``[H, K]`` ``top_doc``, ``top_pos``, ``src_pos``, ``top_val``:
    ``(doc, pos, src, head)``, flat, sorted by document, those with a positive value."""
    row, k = (val > 0).nonzero(as_tuple=True)
    d = doc[row, k]
    order = d.argsort(stable=True)
    return d[order].int(), pos[row, k][order].int(), src[row, k][order].int(), row[order].int()


def weights(lay, dev=None) -> dict:
    """What ``parallel`` and ``orthogonal`` need from a decoder layer's weights: the read rows (``gate``, ``up``, kept as
    references to the layer's parameters without fp32 copies; ``norm`` and centring means ``gm``, ``um``), the activation,
    and per neuron the inner products of those rows and its write ``w``, in fp32 on ``dev``. Ungated (GPT-NeoX): ``gate``
    is the input row, ``up`` is None, and ``b`` the pre-activation's constant ``W_in β + b_in``."""
    norm_m = projections.mid_norm(lay)  # None: the MLP reads the residual itself (OLMo 2 and 3)
    p, mlp = anatomy.parts(lay), lay.mlp
    if p.sparse:
        return _sparse_weights(lay, p, dev)
    gated = p.up is not None
    gate_p = anatomy.module(lay, p.gate).weight
    dev = gate_p.device if dev is None else torch.device(dev)
    gate = gate_p.to(dev, torch.float32, non_blocking=True)
    norm, centred = anatomy.norm_scale(lay, p.n2, gate.shape[1]).to(dev), (norm_m is not None and is_centred(norm_m))
    w = projections.mlp_write(lay).to(dev).T
    if hasattr(lay, "mlp_gain"):
        w = w * lay.mlp_gain().detach().to(dev, torch.float32).reshape(())
    dot = lambda a, b: (a * b).sum(1)
    rg = gate * norm
    gm = rg.mean(1) if centred else torch.zeros(len(rg), device=dev)
    rg = rg - gm[:, None]
    out = {"gate": gate_p, "norm": norm, "gm": gm, "act": mlp_act(mlp), "gw": dot(rg, w), "gg": dot(rg, rg), "ww": dot(w, w),
           "centred": centred, "has_norm": norm_m is not None, "eps": float(norm_eps(norm_m)) if norm_m is not None else 0.0}
    if gated:
        up_p = anatomy.module(lay, p.up).weight
        ru = up_p.to(dev, torch.float32, non_blocking=True) * norm
        um = ru.mean(1) if centred else torch.zeros(len(ru), device=dev)
        ru = ru - um[:, None]
        return out | {"up": up_p, "um": um, "uw": dot(ru, w), "uu": dot(ru, ru), "gu": dot(rg, ru)}
    b = anatomy.module(lay, p.gate).bias
    beta = getattr(norm_m, "bias", None)
    const = torch.zeros(len(gate), device=dev) if b is None else b.to(dev, torch.float32).clone()
    if beta is not None:
        const += gate @ beta.to(dev, torch.float32)
    return out | {"up": None, "b": const}


def _sparse_weights(lay, p, dev=None) -> dict:
    """``weights`` for a sparse MLP: the rows as ``experts.Rows`` (gathered by neuron, no ``[f, d]`` copies), the inner
    products a block of neurons at a time, and ``rho``, the weight a neuron's activation carries at a normed residual
    (its expert's routing weight there, the shared expert's gate for a shared neuron), which multiplies its map."""
    norm_m = projections.mid_norm(lay)
    mlp = lay.mlp
    E, I = mlp.experts.num_experts, mlp.experts.intermediate_dim
    rows = experts.layer_rows(lay)
    d = rows["gate"].d
    norm = anatomy.norm_scale(lay, p.n2, d)
    dev = norm.device if dev is None else torch.device(dev)
    norm = norm.to(dev)
    dot = lambda a, b: (a * b).sum(1)
    acc = {k: [] for k in ("gw", "gg", "ww", "uw", "uu", "gu")}
    for (_, g), (_, u), (_, w) in zip(rows["gate"].blocks(device=dev), rows["up"].blocks(device=dev), rows["write"].blocks(device=dev)):
        rg, ru = g * norm, u * norm
        for k, (a, b) in {"gw": (rg, w), "gg": (rg, rg), "ww": (w, w), "uw": (ru, w), "uu": (ru, ru), "gu": (rg, ru)}.items():
            acc[k].append(dot(a, b))
    zeros = torch.zeros(len(rows["gate"]), device=dev)
    shared_gate = getattr(mlp, "shared_expert_gate", None)

    def rho(xn: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        _, top_w, idx = mlp.gate(xn.to(mlp.gate.weight.dtype))
        routed = n < E * I
        out = torch.ones(len(n), device=xn.device)
        out[routed] = (top_w.float() * (idx == (n // I)[:, None])).sum(1)[routed]
        if shared_gate is not None and (~routed).any():
            w_sg = shared_gate.weight
            if w_sg.device != xn.device or w_sg.dtype != torch.float32:
                w_sg = w_sg.to(xn.device, torch.float32, non_blocking=True)
            out[~routed] = torch.sigmoid(xn[~routed] @ w_sg.T)[:, 0]
        return out
    return {"gate": rows["gate"], "up": rows["up"], "norm": norm, "gm": zeros, "um": zeros, "act": mlp.experts.act_fn,
            "centred": False, "has_norm": norm_m is not None, "eps": float(norm_eps(norm_m)) if norm_m is not None else 0.0,
            "rho": rho, **{k: torch.cat(v) for k, v in acc.items()}}


class _PinSlot:
    __slots__ = ("r", "v", "pinned", "done")

    def __init__(self) -> None:
        self.r: torch.Tensor | None = None
        self.v: torch.Tensor | None = None
        self.pinned: bool = False
        self.done = threading.Event()
        self.done.set()


class _AsyncCpuFlusher:
    """2-slot pinned host ring + 1 background worker thread overlapping CPU ``index_add_`` with the next GPU forward."""

    def __init__(self) -> None:
        self._slots = (_PinSlot(), _PinSlot())
        self._next = 0
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._exc: BaseException | None = None

    def _ensure_worker(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="firings-cpu-flush", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            slot_idx, staged, sums = item
            try:
                for site, l, r_cpu, v_cpu in staged:
                    sums[site][l].index_add_(0, r_cpu, v_cpu)
            except BaseException as exc:  # pragma: no cover - propagated on wait/submit/close
                with self._lock:
                    if self._exc is None:
                        self._exc = exc
            finally:
                self._slots[slot_idx].done.set()
                self._q.task_done()

    def _check_exc(self) -> None:
        with self._lock:
            exc = self._exc
            self._exc = None
        if exc is not None:
            raise exc

    def submit(self, buf: list[tuple[str, int, torch.Tensor, torch.Tensor]],
               sums: dict[str, dict[int, torch.Tensor]],
               dev: torch.device) -> None:
        if not buf:
            return
        self._check_exc()
        pin = dev.type == "cuda"
        slot_idx = self._next
        slot = self._slots[slot_idx]
        slot.done.wait()
        self._check_exc()
        total_r = sum(r.numel() for _, _, r, _ in buf)
        total_v = sum(v.numel() for _, _, _, v in buf)
        if slot.pinned != pin:
            slot.r = slot.v = None
            slot.pinned = pin
        if slot.r is None or slot.r.numel() < total_r:
            slot.r = torch.empty(max(total_r, 1), dtype=torch.long, pin_memory=pin)
        if slot.v is None or slot.v.numel() < total_v:
            slot.v = torch.empty(max(total_v, 1), dtype=torch.float32, pin_memory=pin)
        staged = []
        off_r = off_v = 0
        for site, l, r, v in buf:
            nr, nv = r.numel(), v.numel()
            r_cpu = slot.r[off_r:off_r + nr].view(r.shape)
            v_cpu = slot.v[off_v:off_v + nv].view(v.shape)
            r_src = r if r.dtype == torch.long else r.long()
            v_src = v if v.dtype == torch.float32 else v.float()
            if pin:
                r_cpu.copy_(r_src, non_blocking=True)
                v_cpu.copy_(v_src, non_blocking=True)
            else:
                r_cpu.copy_(r_src if r_src.device.type == "cpu" else r_src.cpu())
                v_cpu.copy_(v_src if v_src.device.type == "cpu" else v_src.cpu())
            staged.append((site, l, r_cpu, v_cpu))
            off_r += nr
            off_v += nv
        if pin:
            torch.cuda.synchronize(dev)
        self._ensure_worker()
        slot.done.clear()
        self._q.put((slot_idx, staged, sums))
        self._next ^= 1

    def wait(self) -> None:
        if self._thread is not None:
            for slot in self._slots:
                slot.done.wait()
            self._q.join()
        self._check_exc()

    def close(self) -> None:
        t = self._thread
        if t is not None:
            try:
                for slot in self._slots:
                    slot.done.wait()
                self._q.join()
            finally:
                self._q.put(None)
                t.join()
                self._thread = None
                for slot in self._slots:
                    slot.r = None
                    slot.v = None
        self._check_exc()


def _flush_cpu_buf(buf: list[tuple[str, int, torch.Tensor, torch.Tensor]],
                   sums: dict[str, dict[int, torch.Tensor]],
                   dev: torch.device,
                   pin_cache: dict[str, torch.Tensor],
                   flusher: _AsyncCpuFlusher | None = None) -> None:
    """Copy buffered ``(r, v)`` pairs from ``dev`` to CPU and accumulate into ``sums``.
    With ``flusher``, stages into a 2-slot pinned ring and overlaps CPU ``index_add_`` on a background thread.
    Without ``flusher``, executes synchronously into ``pin_cache`` with a single ``torch.cuda.synchronize(dev)``."""
    if flusher is not None:
        flusher.submit(buf, sums, dev)
        return
    if dev.type == "cuda":
        total_r = sum(r.numel() for _, _, r, _ in buf)
        total_v = sum(v.numel() for _, _, _, v in buf)
        pin_r = pin_cache.get("r")
        if pin_r is None or pin_r.numel() < total_r:
            pin_r = torch.empty(max(total_r, 1), dtype=torch.long, pin_memory=True)
            pin_cache["r"] = pin_r
        pin_v = pin_cache.get("v")
        if pin_v is None or pin_v.numel() < total_v:
            pin_v = torch.empty(max(total_v, 1), dtype=torch.float32, pin_memory=True)
            pin_cache["v"] = pin_v
        staged = []
        off_r = off_v = 0
        for site, l, r, v in buf:
            nr, nv = r.numel(), v.numel()
            r_cpu = pin_r[off_r:off_r + nr].view(r.shape)
            v_cpu = pin_v[off_v:off_v + nv].view(v.shape)
            r_cpu.copy_(r.long() if r.dtype != torch.long else r, non_blocking=True)
            v_cpu.copy_(v.float() if v.dtype != torch.float32 else v, non_blocking=True)
            staged.append((site, l, r_cpu, v_cpu))
            off_r += nr
            off_v += nv
        torch.cuda.synchronize(dev)
        for site, l, r_cpu, v_cpu in staged:
            sums[site][l].index_add_(0, r_cpu, v_cpu)
    else:
        for site, l, r, v in buf:
            sums[site][l].index_add_(0, r.cpu(), v.cpu())


class Accumulator:
    """Running sums ``[rows, d]`` per site and layer (``rows`` a layer's poles, ``P·f``), kept on-device when fitting
    within ``vram_budget`` (mirroring ``HeadAccumulator``) and flushed to CPU on demand or at read-out; ``hooks`` adds
    to them during a forward pass. Between ``begin`` and ``flush``, documents ``a..b`` are rows ``0..`` of the batch."""

    def __init__(self, plan: dict[int, tuple], rows: int, d: int, device, vram_budget: int = 2 * 2**30):
        self.plan = {l: tuple(t.to(device) for t in p) for l, p in plan.items()}
        self.doc_cpu = {l: p[0].cpu() for l, p in plan.items()}
        self.layers = sorted(plan)
        self.dev = torch.device(device)
        total_bytes = len(self.layers) * rows * d * 4 * len(SITES)
        if _dev.is_accel(self.dev):
            limit = vram_budget
            if self.dev.type == "cuda":
                avail = torch.cuda.mem_get_info(self.dev)[0]
                limit = min(limit, int(avail * 0.25))
            self.sum_dev = self.dev if total_bytes <= limit else torch.device("cpu")
        else:
            self.sum_dev = torch.device("cpu")
        self.sum = {site: {l: torch.zeros(rows, d, device=self.sum_dev) for l in self.layers} for site in SITES}
        self.count = {l: torch.zeros(rows, device=self.dev) for l in self.layers}
        self.gain = {l: torch.zeros(rows, 2, device=self.dev) for l in self.layers}  # parallel, orthogonal, summed
        self.scale, self.weights, self.map, self.batch = {}, {}, {}, {}
        self._buf: list[tuple[str, int, torch.Tensor, torch.Tensor]] = []
        self._pin_cache: dict[str, torch.Tensor] = {}
        self._flusher = _AsyncCpuFlusher()
        self.a = self.b = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        fl = getattr(self, "_flusher", None)
        if fl is not None:
            try:
                fl.close()
            except Exception:
                pass

    def wait(self) -> None:
        """Wait for any in-flight asynchronous CPU accumulation to finish."""
        self._flusher.wait()

    def close(self) -> None:
        """Drain and shut down the asynchronous CPU flush worker."""
        self._flusher.close()

    def begin(self, a: int, b: int) -> None:
        self.a, self.b = a, b
        self.batch = {}
        self._buf = []
        for l in self.layers:
            doc, pos, row = self.plan[l]
            lo, hi = int(torch.searchsorted(self.doc_cpu[l], a)), int(torch.searchsorted(self.doc_cpu[l], b))
            self.batch[l] = (doc[lo:hi] - a, pos[lo:hi], row[lo:hi].long())

    def flush(self) -> None:
        """Accumulate a batch's buffered site contributions into ``self.sum`` (on-device when resident, else one
        batched pinned-CPU transfer overlapped with the next GPU forward batch)."""
        if not self._buf:
            return
        if self.sum_dev == self.dev:
            for site, l, r, v in self._buf:
                self.sum[site][l].index_add_(0, r, v)
        else:
            _flush_cpu_buf(self._buf, self.sum, self.dev, self._pin_cache, flusher=self._flusher)
        self._buf.clear()

    def to_cpu(self) -> None:
        """Move any GPU-resident ``sum`` buffers to CPU."""
        self.wait()
        if self.sum_dev.type == "cpu":
            return
        self.sum = {site: {l: v.cpu() for l, v in d.items()} for site, d in self.sum.items()}
        self.sum_dev = torch.device("cpu")

    def before(self, l: int, x: torch.Tensor) -> None:
        bi, p, r = self.batch[l]
        if not len(r):
            self.scale[l] = self.map[l] = None
            return
        v = x[bi, p].float()
        w = self.weights[l]
        if w["centred"]:
            v = v - v.mean(-1, keepdim=True)
        self.scale[l] = torch.rsqrt(v.pow(2).mean(-1, keepdim=True).clamp_min(1e-12))
        k_in = (torch.rsqrt(v.pow(2).mean(-1) + w["eps"]) if w["has_norm"]
                else torch.ones(len(r), device=v.device, dtype=torch.float32))
        self.map[l] = self.self_map(l, v, r, k_in)
        self._buf.append(("before", l, r, v * self.scale[l]))
        self.count[l].index_add_(0, r, torch.ones(len(r), device=r.device))

    def self_map(self, l: int, x: torch.Tensor, row: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """``[n, 2]``: at firings of poles ``row`` with residual ``x`` and norm scale ``k``, ``parallel`` and ``orthogonal``."""
        w = self.weights[l]
        n = row % (len(w["ww"]))
        gather = lambda m: m[n.to(m.device)].to(x.device, torch.float32, non_blocking=True) if isinstance(m, torch.Tensor) else m[n].to(x.device)
        xs = x.sum(-1)  # (the rows' means times it: their centring, where the norm centres)
        g = ((gather(w["gate"]) * w["norm"] * x).sum(-1) - w["gm"][n] * xs) * k
        if w["up"] is None:  # ungated: the identity rule, c = φ(g) k r
            g = g + w["b"][n]
            c = act_factor(w["act"], g) * k
            par = c * w["gw"][n]
            return torch.stack([par, (c.square() * w["gg"][n] * w["ww"][n] - par.square()).clamp_min(0).sqrt()], 1)
        u = ((gather(w["up"]) * w["norm"] * x).sum(-1) - w["um"][n] * xs) * k
        s = act_factor(w["act"], g)
        if "rho" in w:  # a sparse MLP's neuron: times its routing weight (or its shared expert's gate) there
            s = s * w["rho"](x * w["norm"] * k[:, None], n)
        cg, cu = 0.5 * s * u * k, 0.5 * s * g * k  # the read at this firing: c = cg r_gate + cu r_up
        par = cg * w["gw"][n] + cu * w["uw"][n]
        size2 = (cg.square() * w["gg"][n] + cu.square() * w["uu"][n] + 2 * cg * cu * w["gu"][n]) * w["ww"][n]
        return torch.stack([par, (size2 - par.square()).clamp_min(0).sqrt()], 1)

    def mlp(self, l: int, out: torch.Tensor, scalar, post) -> None:
        bi, p, r = self.batch[l]
        if not len(r):
            return
        v = out[bi, p].float()
        if scalar is not None:
            v = v * (scalar.to(device=v.device, dtype=torch.float32).reshape(()) if torch.is_tensor(scalar) else float(scalar))
        if self.weights[l]["centred"]:
            v = v - v.mean(-1, keepdim=True)
        self._buf.append(("mlp", l, r, v * self.scale[l]))
        self.gain[l].index_add_(0, r, self.map[l] if post is None else self.map[l] * post[bi, p].float()[:, None])

    def pred(self, x: torch.Tensor) -> None:
        # Normalize the final residual once per batch rather than once per layer.
        xf = x.float()
        if self.layers and self.weights[self.layers[0]]["centred"]:
            xf = xf - xf.mean(-1, keepdim=True)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True).clamp_min(1e-12))
        for l in self.layers:
            bi, p, r = self.batch[l]
            if not len(r):
                continue
            self._buf.append(("pred", l, r, xf[bi, p]))

    def hooks(self, stack) -> list:
        out = []
        for l in self.layers:
            lay = stack.layers[l]
            module, scalar = projections.mlp_output(lay)
            gain = lay.mlp_gain().detach().to(self.dev, torch.float32) if hasattr(lay, "mlp_gain") else scalar
            self.weights[l] = weights(lay, self.dev)
            out.append(projections.mid_point(lay).register_forward_pre_hook(lambda m, a, l=l: self.before(l, a[0])))
            out.append(module.register_forward_hook(lambda m, a, o, l=l, s=gain, lay=lay: self.mlp(l, o, s, projections.mlp_scale(lay, a[0]))))
        out.append(final_norm(stack).register_forward_pre_hook(lambda m, a: self.pred(a[0])))
        return out

    def means(self, l: int) -> dict[str, torch.Tensor]:
        """The layer's means ``[P·f, d]`` on CPU (zero rows for poles without a firing)."""
        self.wait()
        n = self.count[l].cpu().clamp_min(1)[:, None]
        return {site: self.sum[site][l].cpu() / n for site in SITES}

    def gains(self, l: int) -> torch.Tensor:
        """``[P·f, 2]``: the layer's ``parallel`` and ``orthogonal``, each pole's mean over its firings (NaN without any)."""
        cnt, g = self.count[l].cpu(), self.gain[l].cpu()
        return torch.where(cnt > 0, g.T / cnt.clamp_min(1), torch.tensor(float("nan"))).T

    def state(self) -> dict:
        self.wait()
        return {"sum": {site: {l: v.cpu() for l, v in d.items()} for site, d in self.sum.items()},
                "count": {l: v.cpu() for l, v in self.count.items()},
                "gain": {l: v.cpu() for l, v in self.gain.items()}}

    def load(self, state: dict) -> None:
        self.wait()
        self.sum = {site: {l: v.to(self.sum_dev) for l, v in d.items()} for site, d in state["sum"].items()}
        self.count = {l: v.to(self.dev) for l, v in state["count"].items()}
        self.gain = {l: v.to(self.dev) for l, v in state["gain"].items()}


class HeadAccumulator:
    """Running sums ``[Hl, d]`` per head site (``before``, ``src``, ``attn``, ``pred``) and layer, on CPU;
    ``hooks`` adds to them during a forward pass over the unique documents that hold head firings. The rows may be
    OV neurons' poles instead of heads (``sites`` without ``src``: an OV neuron reads every position its
    head attends to, no one source).

    - ``before``: the residual entering the layer's mixer at the query position ``pos``, scaled by ``1 / rms(before)``;
    - ``src``: the residual entering the layer's mixer at the attended source position ``src_pos``, scaled by ``1 / rms(src)``;
    - ``attn``: the full attention/DeltaNet layer's output as it reaches the residual at ``pos``, on ``before``'s scale;
    - ``pred``: the final residual at ``pos``, normalized as the final norm does.
    """

    def __init__(self, plan: dict[int, tuple], heads_per_layer: dict[int, int], d: int, device, centred: bool = False,
                 sites: tuple[str, ...] = HEAD_SITES, vram_budget: int = 2 * 2**30):
        self.plan = {l: tuple(t.to(device) for t in p) for l, p in plan.items()}
        self.doc_cpu = {l: p[0].cpu() for l, p in plan.items()}
        self.layers = sorted(plan)
        self.dev = torch.device(device)
        self.centred = centred
        self.sites = sites
        total_bytes = sum(heads_per_layer[l] * d * 4 for l in self.layers) * len(sites)
        budget = vram_budget
        if self.dev.type == "cuda" and torch.cuda.is_available():
            try:
                free_b, _ = torch.cuda.mem_get_info(self.dev)
                budget = min(budget, int(free_b * 0.25))
            except Exception:
                pass
        self.sum_dev = self.dev if (_dev.is_accel(self.dev) and total_bytes <= budget) else torch.device("cpu")
        self.sum = {site: {l: torch.zeros(heads_per_layer[l], d, device=self.sum_dev) for l in self.layers} for site in sites}
        self.count = {l: torch.zeros(heads_per_layer[l], device=self.dev) for l in self.layers}
        self.src_count = {l: torch.zeros(heads_per_layer[l], device=self.dev) for l in self.layers}
        self.scale, self.batch = {}, {}
        self._buf: list[tuple[str, int, torch.Tensor, torch.Tensor]] = []
        self._pin_cache: dict[str, torch.Tensor] = {}
        self._flusher = _AsyncCpuFlusher()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        fl = getattr(self, "_flusher", None)
        if fl is not None:
            try:
                fl.close()
            except Exception:
                pass

    def wait(self) -> None:
        self._flusher.wait()

    def close(self) -> None:
        self._flusher.close()

    def begin(self, a: int, b: int) -> None:
        self.batch = {}
        self._buf = []
        for l in self.layers:
            doc, pos, src, row = self.plan[l]
            lo, hi = int(torch.searchsorted(self.doc_cpu[l], a)), int(torch.searchsorted(self.doc_cpu[l], b))
            self.batch[l] = (doc[lo:hi] - a, pos[lo:hi], src[lo:hi], row[lo:hi].long())

    def set_batch(self, batch: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]) -> None:
        """Set per-layer ``(bi, pos, src, row)`` directly for an arbitrary document batch (used when piggybacking on
        ``OVSources.run`` / ``QKSources.run``)."""
        self._buf = []
        empty = (torch.empty(0, dtype=torch.long, device=self.dev),) * 4
        self.batch = {l: batch.get(l, empty) for l in self.layers}

    def add_src(self, l: int, x: torch.Tensor, bi: torch.Tensor, sp: torch.Tensor, r: torch.Tensor) -> None:
        """Accumulate ``src`` vectors at positions ``sp`` of documents ``bi`` from layer ``l``'s mixer input ``x``."""
        if not len(r) or "src" not in self.sites:
            return
        vs, _ = self._norm_vec(x[bi, sp])
        self._buf.append(("src", l, r, vs))
        self.src_count[l].index_add_(0, r, torch.ones(len(r), device=r.device))

    def flush(self) -> None:
        if not self._buf:
            return
        if self.sum_dev == self.dev:
            for site, l, r, v in self._buf:
                self.sum[site][l].index_add_(0, r, v)
        else:
            _flush_cpu_buf(self._buf, self.sum, self.dev, self._pin_cache, flusher=self._flusher)
        self._buf.clear()

    def _norm_vec(self, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v = v.float()
        if self.centred:
            v = v - v.mean(-1, keepdim=True)
        k = torch.rsqrt(v.pow(2).mean(-1, keepdim=True).clamp_min(1e-12))
        return v * k, k

    def before_and_src(self, l: int, x: torch.Tensor) -> None:
        bi, p, sp, r = self.batch[l]
        if not len(r):
            self.scale[l] = None
            return
        vb, k = self._norm_vec(x[bi, p])
        self.scale[l] = k
        self._buf.append(("before", l, r, vb))
        self.count[l].index_add_(0, r, torch.ones(len(r), device=r.device))
        if "src" in self.sites and sp is not None:
            ok = sp >= 0
            vs, _ = self._norm_vec(x[bi, sp.clamp_min(0)])
            self._buf.append(("src", l, r, vs * ok[:, None]))
            self.src_count[l].index_add_(0, r, ok.float())

    def attn(self, l: int, out, scalar=None) -> None:
        bi, p, _, r = self.batch[l]
        if not len(r) or "attn" not in self.sites:
            return
        t = out[0] if isinstance(out, tuple) else out
        v = t[bi, p].float()
        if scalar is not None:
            v = v * (scalar.to(device=v.device, dtype=torch.float32).reshape(()) if torch.is_tensor(scalar) else float(scalar))
        if self.centred:
            v = v - v.mean(-1, keepdim=True)
        self._buf.append(("attn", l, r, v * self.scale[l]))

    def pred(self, x: torch.Tensor) -> None:
        xf = x.float()
        if self.centred:
            xf = xf - xf.mean(-1, keepdim=True)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True).clamp_min(1e-12))
        for l in self.layers:
            bi, p, _, r = self.batch[l]
            if not len(r):
                continue
            self._buf.append(("pred", l, r, xf[bi, p]))

    def hooks(self, stack) -> list:
        from neuron_lens.models import anatomy
        out = []
        for l in self.layers:
            lay = stack.layers[l]
            parts = anatomy.parts(lay)
            n1 = anatomy.module(lay, parts.n1)
            if n1 is not None:
                probe_norm_offset(n1)
                out.append(n1.register_forward_pre_hook(lambda m, a, l=l: self.before_and_src(l, a[0])))
            else:
                out.append(lay.register_forward_pre_hook(
                    lambda m, a, kw, l=l: self.before_and_src(l, a[0] if a else kw["hidden_states"]), with_kwargs=True))
            attn_mod = anatomy.module(lay, parts.post1) if parts.post1 is not None else anatomy.module(lay, parts.mixer)
            gain = lay.attn_gain().detach().to(self.dev, torch.float32) if hasattr(lay, "attn_gain") else None
            out.append(attn_mod.register_forward_hook(lambda m, a, o, l=l, s=gain: self.attn(l, o, s)))
        out.append(final_norm(stack).register_forward_pre_hook(lambda m, a: self.pred(a[0])))
        return out

    def means(self, l: int) -> dict[str, torch.Tensor]:
        self.wait()
        n = self.count[l].cpu().clamp_min(1)[:, None]
        ns = self.src_count[l].cpu().clamp_min(1)[:, None]
        return {site: self.sum[site][l].cpu() / (ns if site == "src" else n) for site in self.sites}


class ExpertAccumulator:
    """Running sums ``[E, d]`` per site and sparse layer, on the CPU, over each expert's top firings (``06_activations.py``'s,
    by the norm of its output), as ``Accumulator``'s over a pole's: ``before``, the residual entering the MLP at the
    firing, scaled by ``1 / rms``; ``mlp``, the layer's whole MLP output there, and ``out``, the expert's own
    (``experts.outputs``, recomputed at the firing), both on ``before``'s scale; ``pred``, the final residual, normalized as
    the final norm does. Between ``begin`` and ``flush``, documents ``a..b`` are rows ``0..`` of the batch."""

    def __init__(self, plan: dict[int, tuple], E: int, d: int, device, centred: bool = False):
        self.plan = {l: tuple(t.to(device) for t in p) for l, p in plan.items()}
        self.doc_cpu = {l: p[0].cpu() for l, p in plan.items()}
        self.layers = sorted(plan)
        self.dev, self.centred, self.E = torch.device(device), centred, E
        self.sum = {site: {l: torch.zeros(E, d) for l in self.layers} for site in EXPERT_SITES}
        self.count = {l: torch.zeros(E, device=self.dev) for l in self.layers}
        self.scale, self.batch, self.T = {}, {}, 0
        self._buf: list[tuple[str, int, torch.Tensor, torch.Tensor]] = []
        self._pin_cache: dict[str, torch.Tensor] = {}
        self._flusher = _AsyncCpuFlusher()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        fl = getattr(self, "_flusher", None)
        if fl is not None:
            try:
                fl.close()
            except Exception:
                pass

    def wait(self) -> None:
        self._flusher.wait()

    def close(self) -> None:
        self._flusher.close()

    def begin(self, a: int, b: int, T: int) -> None:
        self.batch, self._buf, self.T = {}, [], T
        for l in self.layers:
            doc, pos, row = self.plan[l]
            lo, hi = int(torch.searchsorted(self.doc_cpu[l], a)), int(torch.searchsorted(self.doc_cpu[l], b))
            self.batch[l] = (doc[lo:hi].long() - a, pos[lo:hi].long(), row[lo:hi].long())

    def flush(self) -> None:
        if not self._buf:
            return
        _flush_cpu_buf(self._buf, self.sum, self.dev, self._pin_cache, flusher=self._flusher)
        self._buf.clear()

    def _norm(self, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v = v.float()
        if self.centred:
            v = v - v.mean(-1, keepdim=True)
        k = torch.rsqrt(v.pow(2).mean(-1, keepdim=True).clamp_min(1e-12))
        return v * k, k

    def before(self, l: int, x: torch.Tensor) -> None:
        bi, p, r = self.batch[l]
        if not len(r):
            return
        v, self.scale[l] = self._norm(x[bi, p])
        self._buf.append(("before", l, r, v))
        self.count[l].index_add_(0, r, torch.ones(len(r), device=r.device))

    def rows(self, l: int, shape) -> torch.Tensor:
        """For ``experts.Tap``: the mask of the rows (a batch's flattened positions) where layer ``l``'s experts fire."""
        bi, p, _ = self.batch[l]
        m = torch.zeros(shape.numel(), dtype=torch.bool, device=bi.device)
        m[bi * shape[1] + p] = True
        return m

    def out(self, l: int, mlp, rt: experts.Routed) -> None:
        bi, p, r = self.batch[l]
        if not len(r):
            return
        key = rt.rows * self.E + rt.expert
        order = key.argsort()
        want = (bi * self.T + p) * self.E + r
        i = torch.searchsorted(key[order], want).clamp_max(len(key) - 1)
        pair = order[i]
        o = experts.outputs(mlp, r, rt.act[pair]) * (key[pair] == want)[:, None]  # (a firing's expert is routed there)
        self._buf.append(("out", l, r, o * self.scale[l]))

    def mlp(self, l: int, out: torch.Tensor, scalar) -> None:
        bi, p, r = self.batch[l]
        if not len(r):
            return
        v = out[bi, p].float() * (1 if scalar is None else scalar.float().reshape(()))
        if self.centred:
            v = v - v.mean(-1, keepdim=True)
        self._buf.append(("mlp", l, r, v * self.scale[l]))

    def pred(self, x: torch.Tensor) -> None:
        xf, _ = self._norm(x)
        for l in self.layers:
            bi, p, r = self.batch[l]
            if len(r):
                self._buf.append(("pred", l, r, xf[bi, p]))

    def hooks(self, stack) -> list:
        out = []
        for l in self.layers:
            lay = stack.layers[l]
            experts.check_outputs(lay)
            module, scalar = projections.mlp_output(lay)
            out.append(projections.mid_point(lay).register_forward_pre_hook(lambda m, a, l=l: self.before(l, a[0])))
            out += experts.Tap(lay.mlp, lambda rt, l=l, mlp=lay.mlp: self.out(l, mlp, rt),
                               lambda shape, l=l: self.rows(l, shape), compact=True).hooks
            out.append(module.register_forward_hook(lambda m, a, o, l=l, s=scalar: self.mlp(l, o, s)))
        out.append(final_norm(stack).register_forward_pre_hook(lambda m, a: self.pred(a[0])))
        return out

    def means(self, l: int) -> dict[str, torch.Tensor]:
        """The layer's means ``[E, d]`` (zero rows for experts without a firing)."""
        self.wait()
        n = self.count[l].cpu().clamp_min(1)[:, None]
        return {site: self.sum[site][l] / n for site in EXPERT_SITES}
