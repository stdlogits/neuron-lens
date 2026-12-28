"""The fitted bases of K neurons and Q neurons, a softmax attention layer's key and query channels as units
(``neuron_lens.kq_neurons``; ``docs/design.md``; pipeline stage 19, before ``06_activations.py --site k`` and ``--site q``).

Keys and queries after their norms, from every ``--stride``-th activation document (``catalog.documents``: every slice,
in proportion) at positions 1 on (position 0, the sink, holds an outlier key in every coordinate), one forward pass in
the model's half dtype. Per key-value head (keys) and per query head (queries), apart, ``logcosh`` FastICA in the live
subspace on all those documents, and on its even and odd documents apart for each channel's ``stability``
(``kq_neurons.fit``, ``finish``). Writes ``data/fits/kq_basis_<model>.pt`` (released to ``rs-lenses-<family>`` as
``<model>/kq-basis.pt`` beside ``cov.pt``), and ``data/summary/kq_basis_<model>.json``: per side, layer and head the rank, FastICA's iterations, and the channels'
median kurtosis, skew and stability, with the share past 0.7 stability. ``--sides`` fits one side alone, keeping the
other's basis and summary.

    python scripts/pipeline/fit_bases.py [--stride 32] [--device mps] [--sides k,q]
"""
import argparse
import json
import os
import time

import torch

from relp.rules import attention

from neuron_lens import device as dev_util
from neuron_lens.data import corpus, metadata
from neuron_lens.models import anatomy, geometry, registry
from neuron_lens.units import basis as basis_io, kq as kq_neurons, ov as ov_neurons
from neuron_lens.data.catalog import MODEL, acts_path, catalog_dir, documents, tokenizer
from neuron_lens.paths import ROOT

SUMMARY = ROOT / "data" / "summary"


def _strided_docs(stride: int) -> list[torch.Tensor]:
    """Every ``stride``-th activation document: from ``catalog.documents()`` when ``acts.pt`` or ``docs.parquet``
    already exists, else directly from ``corpus.act_docs`` (allowing ``fit_bases.py`` to run before
    ``activations.py`` on fresh runs)."""
    if acts_path(MODEL).exists() or (catalog_dir(MODEL) / "docs.parquet").exists():
        return documents()[::stride]
    max_pos = getattr(registry.text_config(MODEL), "max_position_embeddings", None)
    seq = min(256, max_pos) if max_pos else 256
    tok = tokenizer()
    # Exact same document list and min_len (= NEURON_FROM + 8 = 9) that activations.py writes to docs.parquet.
    docs = [torch.tensor(r, dtype=torch.long) for _, _, r in corpus.act_docs(tok, seq, 9)]
    return docs[::stride]


class _SkipLayer(torch.nn.Module):
    """No-op stand-in for prefix layers already computed by an earlier capture group."""

    def __init__(self, orig):
        super().__init__()
        object.__setattr__(self, "_orig", orig)

    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_orig"), name)


class _InjectLayer(_SkipLayer):
    """Injects the cached boundary residual leaving the previous capture group's last layer."""

    def __init__(self, orig, cur: dict):
        super().__init__(orig)
        object.__setattr__(self, "_cur", cur)

    def forward(self, hidden_states, *args, **kwargs):
        return object.__getattribute__(self, "_cur")["inject"]


def _can_resume_boundary(stack, model_id: str) -> bool:
    """Whether ``stack`` passes a single flat residual tensor sequentially through ``stack.layers`` with no
    cross-layer state (excludes BAR cell-bank models and KV-sharing models such as Gemma 4 E2B/E4B)."""
    if registry.is_bar(model_id) or hasattr(stack, "readout_router"):
        return False
    if getattr(stack.config, "num_kv_shared_layers", 0) > 0:
        return False
    return isinstance(getattr(stack, "layers", None), torch.nn.ModuleList)


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


def _head_chunk_size(N: int, H: int, hd: int, device) -> int:
    """Heads per ``kq_neurons.fit_heads`` call, sized from current free CUDA VRAM (default ``min(16, H)``)."""
    if H <= 1:
        return max(1, H)
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            free_bytes, _ = torch.cuda.mem_get_info(dev)
            return max(1, min(H, 16, int(free_bytes * 0.45) // max(1, N * hd * 12)))
        except RuntimeError:
            pass
    return min(16, H)


def _fit_heads_chunked(X: torch.Tensor, parity: torch.Tensor, device, **fit_kw) -> list[dict]:
    """Run ``kq_neurons.fit_heads`` in VRAM-bounded chunks along the head axis ``H``, concatenating per-chunk lists."""
    N, H, hd = int(X.shape[0]), int(X.shape[1]), int(X.shape[2])
    if H == 0:
        return []
    h_chunk = _head_chunk_size(N, H, hd, device)
    if h_chunk >= H:
        return kq_neurons.fit_heads(X, parity, dev=device, **fit_kw)
    heads: list[dict] = []
    for h0 in range(0, H, h_chunk):
        heads.extend(kq_neurons.fit_heads(X[:, h0:h0 + h_chunk], parity, dev=device, **fit_kw))
    return heads


def _default_ram_gb() -> float:
    """Auto-size host RAM budget (GiB) per capture group from ``HOST_RAM_PER_GPU_GB`` or system RAM,
    reserving headroom for model weights and boundary states."""
    host_gb: float | None = None
    env_val = os.environ.get("HOST_RAM_PER_GPU_GB")
    if env_val:
        try:
            v = float(env_val)
            if v > 0:
                host_gb = v
        except ValueError:
            pass
    if host_gb is None:
        try:
            host_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (2**30)
        except (AttributeError, OSError, ValueError):
            return 48.0
    return round(max(8.0, min(96.0, 0.45 * host_gb - 12.0)), 1)


def _capture_group(stride: int, device: str, batch_docs: int, sides: list[str], *,
                   docs: list[torch.Tensor] | None = None, only_layers: set[int] | None = None,
                   model: tuple | None = None,
                   boundary: tuple[int, list[torch.Tensor | None]] | None = None,
                   save_boundary: bool = False) -> tuple[dict, torch.Tensor, tuple[int, list[torch.Tensor]] | None]:
    """Capture a layer group's keys/queries/OV inputs, optionally reusing an already-loaded ``(lm, stack)`` and
    resuming from the previous group's boundary residual states ``(prev_last, [h_batch, ...])``."""
    layers = kq_neurons.fitted_layers(MODEL) if any(s in ("k", "q") for s in sides) else []
    ov_layers = [l for l, g in enumerate(geometry.layout(MODEL)) if not g.gated and not g.deltanet] if "ov" in sides else []
    if only_layers is not None:
        layers = [l for l in layers if l in only_layers]
        ov_layers = [l for l in ov_layers if l in only_layers]
    all_layers = sorted(set(layers) | set(ov_layers))
    if not all_layers:
        return {}, torch.empty(0, dtype=torch.long), None
    if docs is None:
        docs = _strided_docs(stride)
    dev_util.enable_tf32(device)
    dev_type = torch.device(device).type
    use_pinned = dev_type == "cuda" and torch.cuda.is_available()
    owns_model = model is None
    lm, stack = registry.load_model(MODEL, device, eager=False) if owns_model else model
    freqs = geometry.inv_freq(stack, MODEL)
    geo = geometry.layout(MODEL)
    for l in layers:
        inv = geometry.layer_inv_freq(freqs, MODEL, l)
        want = kq_neurons.rotary_mask_from_inv_freq(inv, geo[l].head_dim)
        got = kq_neurons.rotary_mask(MODEL, l)
        assert torch.equal(want, got), f"L{l} rotary_mask mismatch: config {int(got.sum())} vs inv_freq {int(want.sum())}"
    keys = [(side, l) for side in sides for l in (ov_layers if side == "ov" else layers)]
    total_pos = sum(max(0, len(d) - 1) for d in docs)
    res: dict[tuple[str, int], torch.Tensor] = {}
    stage: dict[tuple[str, int], torch.Tensor] = {}
    batch_staged: dict[tuple[str, int], torch.Tensor | int] = {}
    stage_bnd: list = [None, None]  # [pinned_buf, pending_shape_or_tensor]
    parity, hooks, cur = [], [], {}
    can_resume = _can_resume_boundary(stack, MODEL)
    n_batches = (len(docs) + batch_docs - 1) // batch_docs
    resume = (can_resume and boundary is not None and boundary[0] < all_layers[0] and len(boundary[1]) == n_batches)
    want_boundary = save_boundary and can_resume and all_layers[-1] < len(stack.layers) - 1
    next_states: list[torch.Tensor] = []
    boundary_ok = [want_boundary]

    def grab(key, z):
        z = z[:, 1:]
        sel = z.reshape(-1, z.shape[2], z.shape[3]).index_select(0, cur["idx"])
        n_b = int(sel.shape[0])
        if n_b == 0:
            return
        if use_pinned:
            buf = stage.get(key)
            if buf is None or buf.shape[0] < n_b or buf.shape[1:] != sel.shape[1:] or buf.dtype != sel.dtype:
                cap = max(n_b, buf.shape[0] if buf is not None else 0)
                try:
                    buf = torch.empty((cap, *sel.shape[1:]), dtype=sel.dtype, pin_memory=True)
                except RuntimeError:
                    buf = torch.empty((cap, *sel.shape[1:]), dtype=sel.dtype)
                stage[key] = buf
            buf[:n_b].copy_(sel, non_blocking=True)
            batch_staged[key] = n_b
        elif dev_type == "mps":
            batch_staged[key] = sel.to("cpu", non_blocking=True)
        else:
            batch_staged[key] = sel.cpu()

    for l in all_layers:
        lay = stack.layers[l]
        at = attention(lay)
        hd = geo[l].head_dim
        for side in ("k", "q"):
            if side in sides and l in layers:
                mod, extract = kq_neurons.side_hook_target(at, side, hd)
                hooks.append(mod.register_forward_hook(
                    lambda m, x, y, key=(side, l), ex=extract: grab(key, ex(y))))
        if "ov" in sides and l in ov_layers:
            mod = anatomy.module(lay, anatomy.parts(lay).out)
            hooks.append(mod.register_forward_pre_hook(
                lambda m, x, key=("ov", l), hd=hd: grab(key, x[0].reshape(*x[0].shape[:2], -1, hd))))
    stop = stack.layers[all_layers[-1]]

    class Stop(Exception):
        pass

    def halt(m, x, y):
        if boundary_ok[0]:
            if isinstance(y, torch.Tensor):
                yd = y.detach()
                if use_pinned:
                    b_buf = stage_bnd[0]
                    if (b_buf is None or b_buf.shape[0] < yd.shape[0] or b_buf.shape[1] < yd.shape[1]
                            or b_buf.shape[2:] != yd.shape[2:] or b_buf.dtype != yd.dtype):
                        cap_b = max(yd.shape[0], b_buf.shape[0] if b_buf is not None else 0)
                        cap_t = max(yd.shape[1], b_buf.shape[1] if b_buf is not None else 0)
                        try:
                            b_buf = torch.empty((cap_b, cap_t, *yd.shape[2:]), dtype=yd.dtype, pin_memory=True)
                        except RuntimeError:
                            b_buf = torch.empty((cap_b, cap_t, *yd.shape[2:]), dtype=yd.dtype)
                        stage_bnd[0] = b_buf
                    b_buf[:yd.shape[0], :yd.shape[1]].copy_(yd, non_blocking=True)
                    stage_bnd[1] = (yd.shape[0], yd.shape[1])
                elif dev_type == "mps":
                    stage_bnd[1] = yd.to("cpu", non_blocking=True)
                else:
                    stage_bnd[1] = yd.cpu()
            else:
                boundary_ok[0] = False
                next_states.clear()
                stage_bnd[1] = None
        raise Stop
    hooks.append(stop.register_forward_hook(halt))

    saved_layers = []
    prev_states = boundary[1] if resume else None
    t0 = time.perf_counter()
    pos_off = 0
    try:
        if resume:
            prev_last = boundary[0]
            saved_layers = [(i, stack.layers[i]) for i in range(prev_last + 1)]
            for i in range(prev_last):
                stack.layers[i] = _SkipLayer(saved_layers[i][1])
            stack.layers[prev_last] = _InjectLayer(saved_layers[prev_last][1], cur)
        for bi, a in enumerate(range(0, len(docs), batch_docs)):
            batch = docs[a:a + batch_docs]
            ids, mask = corpus.batch(batch)
            T = ids.shape[1]
            real = mask[:, 1:].bool()
            n_b = int(real.sum())
            cur["idx"] = real.reshape(-1).nonzero(as_tuple=False).squeeze(1).to(device, non_blocking=True)
            if resume:
                cur["inject"] = prev_states[bi].to(device, non_blocking=True)
            batch_staged.clear()
            stage_bnd[1] = None
            with torch.inference_mode():
                try:
                    stack(input_ids=ids.to(device, non_blocking=True),
                          attention_mask=mask.to(device, non_blocking=True), use_cache=False)
                except Stop:
                    pass
            if dev_type in ("cuda", "mps"):
                dev_util.synchronize(device)
            if n_b > 0:
                for key, item in batch_staged.items():
                    src = stage[key][:item] if use_pinned else item
                    dst = res.get(key)
                    if dst is None:
                        dst = torch.empty((total_pos, *src.shape[1:]), dtype=src.dtype)
                        res[key] = dst
                    dst[pos_off:pos_off + n_b].copy_(src)
                pos_off += n_b
            batch_staged.clear()
            if stage_bnd[1] is not None:
                if use_pinned:
                    b0, t0_s = stage_bnd[1]
                    next_states.append(stage_bnd[0][:b0, :t0_s].clone())
                else:
                    next_states.append(stage_bnd[1])
                stage_bnd[1] = None
            if resume:
                cur.pop("inject", None)
                prev_states[bi] = None  # release CPU boundary tensor as soon as this batch finishes
            parity.append((torch.arange(a, a + len(batch)) % 2)[:, None].expand(-1, T - 1)[real])
    finally:
        for i, orig in saved_layers:
            stack.layers[i] = orig
        for h in hooks:
            h.remove()
        cur.clear()
        stage.clear()
        batch_staged.clear()
        stage_bnd[0] = stage_bnd[1] = None
        if owns_model:
            del lm, stack
            dev_util.empty_cache(device)
    resumed_msg = f" (resumed from L{boundary[0]})" if resume else ""
    print(f"{time.strftime('%H:%M:%S')} {' and '.join(sides)} of {len(docs)} documents, {sum(len(p) for p in parity)} "
          f"positions, in {time.perf_counter() - t0:.0f}s{resumed_msg}", flush=True)
    for key in keys:
        res.setdefault(key, torch.empty(0))
    next_boundary = (all_layers[-1], next_states) if (boundary_ok[0] and len(next_states) == n_batches) else None
    return res, (torch.cat(parity) if parity else torch.empty(0, dtype=torch.long)), next_boundary


def capture(stride: int, device: str, batch_docs: int, sides: list[str], *,
            docs: list[torch.Tensor] | None = None, only_layers: set[int] | None = None) -> tuple[dict, torch.Tensor]:
    """Every softmax layer's keys/queries (after their norms when present, else projections; pre-RoPE) and/or ungated
    attention outputs ``o`` (pre-``o_proj``), ``{(side, layer): [N, heads, hd]}`` (the model's half dtype, CPU), at
    positions 1 on of every ``stride``-th document, and each position's document parity ``[N]``."""
    res, parity, _ = _capture_group(stride, device, batch_docs, sides, docs=docs, only_layers=only_layers)
    return res, parity


def _layer_groups(sides: list[str], n_pos: int, ram_gb: float) -> list[set[int]]:
    """Partition target layers into groups whose captured half-dtype CPU buffers stay within ``ram_gb`` GiB."""
    geo = geometry.layout(MODEL)
    kq_l = set(kq_neurons.fitted_layers(MODEL)) if any(s in ("k", "q") for s in sides) else set()
    ov_l = {l for l, g in enumerate(geo) if not g.gated and not g.deltanet} if "ov" in sides else set()
    all_layers = sorted(kq_l | ov_l)
    if not all_layers:
        return []
    budget = max(1, int(ram_gb * (2**30)))
    groups, cur, cur_b = [], [], 0
    for l in all_layers:
        g = geo[l]
        el = (g.kv_heads * g.head_dim if ("k" in sides and l in kq_l) else 0) + \
             (g.q_heads * g.head_dim if ("q" in sides and l in kq_l) else 0) + \
             (g.q_heads * g.head_dim if ("ov" in sides and l in ov_l) else 0)
        need = n_pos * el * 2  # half dtype on CPU
        if cur and cur_b + need > budget:
            groups.append(set(cur))
            cur, cur_b = [l], need
        else:
            cur.append(l)
            cur_b += need
    if cur:
        groups.append(set(cur))
    return groups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=32, help="fit on every stride-th activation document")
    default_dev = dev_util.default()
    ap.add_argument("--device", default=default_dev)
    default_batch = 64 if (dev_util.total_memory(default_dev) or 0) >= 48 * 2**30 else 32
    ap.add_argument("--batch-docs", type=int, default=default_batch)
    ap.add_argument("--sides", default="k,q", help="k (keys), q (queries), ov (ungated attention outputs), comma-separated")
    ap.add_argument("--ram-gb", type=float, default=None,
                    help="host RAM budget (GiB) per capture group (default: auto-sized from HOST_RAM_PER_GPU_GB / host RAM)")
    args = ap.parse_args()
    if args.ram_gb is None:
        args.ram_gb = _default_ram_gb()
    sides = args.sides.split(",")
    docs = _strided_docs(args.stride)
    n_pos = sum(max(0, len(d) - 1) for d in docs)
    groups = _layer_groups(sides, n_pos, args.ram_gb)
    if not groups:
        print(f"fit_bases: no matching layers for {MODEL} --sides {args.sides}", flush=True)
        return
    if len(groups) > 1:
        print(f"fit_bases: splitting {sum(len(g) for g in groups)} layers into {len(groups)} capture groups "
              f"(budget {args.ram_gb:.0f} GiB host RAM)", flush=True)
    stem = MODEL.split("/")[-1].lower()
    p_kq = SUMMARY / f"kq_basis_{stem}.json"
    p_ov = SUMMARY / f"ov_basis_{stem}.json"
    old_kq = json.loads(p_kq.read_text()) if p_kq.exists() else {}
    old_ov = json.loads(p_ov.read_text()) if p_ov.exists() else {}
    summary_kq = {side: old_kq.get(side, {}) for side in kq_neurons.SIDES}
    summary_ov = old_ov.get("ov", {})
    # Keep basis dicts in memory and flush every 8 layers + end (eliminates O(L²) ~50 GB disk rewrites).
    kq_data = basis_io.open_file(MODEL, "kq", kq_neurons.SIDES) if any(s in ("k", "q") for s in sides) else None
    ov_data = basis_io.open_file(MODEL, "ov", ("ov",)) if "ov" in sides else None
    kq_dirty = ov_dirty = 0
    total_pos = 0
    lm = stack = None
    prev_boundary = None
    try:
        for gi, grp in enumerate(groups):
            if lm is None:
                dev_util.enable_tf32(args.device)
                lm, stack = registry.load_model(MODEL, args.device, eager=False)
            save_next = gi + 1 < len(groups)
            X_all, parity, prev_boundary = _capture_group(
                args.stride, args.device, args.batch_docs, sides,
                docs=docs, only_layers=grp, model=(lm, stack),
                boundary=prev_boundary, save_boundary=save_next,
            )
            if not save_next:
                del lm, stack
                lm = stack = None
                dev_util.empty_cache(args.device)
            total_pos = len(parity)
            for key in list(X_all):
                side, l = key
                X = X_all.pop(key)
                t0 = time.perf_counter()
                if side in ("k", "q"):
                    shift = kq_neurons.shift_dims(MODEL, l)
                    if shift > 0:
                        split_mask, split_name = torch.arange(X.shape[2]) < shift, "shifted"
                    else:
                        split_mask, split_name = kq_neurons.rotary_mask(MODEL, l), "rotary"
                    fit_kw = {"split_mask": split_mask, "split_name": split_name}
                else:
                    fit_kw = {}
                try:
                    heads = _fit_heads_chunked(X, parity, args.device, **fit_kw)
                except Exception as exc:
                    if lm is not None and _is_oom(exc):
                        del lm, stack
                        lm = stack = None
                        dev_util.empty_cache(args.device)
                        heads = _fit_heads_chunked(X, parity, args.device, **fit_kw)
                    else:
                        raise
                rows = []
                for g, b in enumerate(heads):
                    live = b["live"]
                    if live.any():
                        st, ku, sk = b["stability"][live], b["kurtosis"][live], b["skew"][live]
                        row = {"head": g, "rank": b["rank"], "iters": b["iters"],
                               "kurtosis": ku.median().item(), "skew": sk.median().item(),
                               "stability": st.median().item(), "stable": (st > 0.7).double().mean().item(),
                               "kurtosis_past_1": (ku > 1).double().mean().item()}
                    else:
                        row = {"head": g, "rank": 0, "iters": b["iters"], "kurtosis": float("nan"), "skew": float("nan"),
                               "stability": float("nan"), "stable": 0.0, "kurtosis_past_1": 0.0}
                    extra_msg = ""
                    if "rotary" in b and b["rotary"].any() and (~b["rotary"]).any():
                        lr, lf = live & b["rotary"], live & (~b["rotary"])
                        row["kurtosis_rot"] = b["kurtosis"][lr].median().item() if lr.any() else float("nan")
                        row["kurtosis_free"] = b["kurtosis"][lf].median().item() if lf.any() else float("nan")
                        row["stability_rot"] = b["stability"][lr].median().item() if lr.any() else float("nan")
                        row["stability_free"] = b["stability"][lf].median().item() if lf.any() else float("nan")
                        extra_msg = (f" [rot kurt {row['kurtosis_rot']:.2f} stab {row['stability_rot']:.2f} | "
                                     f"free kurt {row['kurtosis_free']:.2f} stab {row['stability_free']:.2f}]")
                    rows.append(row)
                    tag = "KV" if side == "k" else "Q" if side == "q" else "OV"
                    print(f"{time.strftime('%H:%M:%S')} L{l} {tag}{g}: rank {row['rank']}, iterations {row['iters']}, median kurtosis "
                          f"{row['kurtosis']:.2f}, skew {row['skew']:.2f}, stability {row['stability']:.2f} "
                          f"({row['stable']:.0%} past 0.7){extra_msg}", flush=True)
                print(f"{time.strftime('%H:%M:%S')} L{l} {side.upper()} ({len(heads)} heads) fitted in {time.perf_counter() - t0:.1f}s", flush=True)
                if side == "ov":
                    ov_data.setdefault("ov", {})[int(l)] = basis_io.pack_heads(heads)
                    ov_dirty += 1
                    if ov_dirty % 8 == 0:
                        basis_io.flush_file(MODEL, "ov", ("ov",), ov_data, stride=args.stride, positions=total_pos)
                    summary_ov[str(l)] = rows
                else:
                    kq_data.setdefault(side, {})[int(l)] = basis_io.pack_heads(heads)
                    kq_dirty += 1
                    if kq_dirty % 8 == 0:
                        basis_io.flush_file(MODEL, "kq", kq_neurons.SIDES, kq_data, stride=args.stride, positions=total_pos)
                    summary_kq[side][str(l)] = rows
                del X, heads
            del X_all, parity
    finally:
        if lm is not None:
            del lm, stack
            dev_util.empty_cache(args.device)
    if kq_data is not None and kq_dirty:
        if kq_dirty % 8:
            basis_io.flush_file(MODEL, "kq", kq_neurons.SIDES, kq_data, stride=args.stride, positions=total_pos)
        kq_neurons._load_bases.cache_clear()
    if ov_data is not None and ov_dirty:
        if ov_dirty % 8:
            basis_io.flush_file(MODEL, "ov", ("ov",), ov_data, stride=args.stride, positions=total_pos)
        ov_neurons._load_bases.cache_clear()
        ov_neurons.width.cache_clear()
    SUMMARY.mkdir(parents=True, exist_ok=True)
    if any(s in ("k", "q") for s in sides):
        p_kq.write_text(json.dumps({"stride": args.stride, "positions": total_pos, **summary_kq}, indent=1))
        print(f"wrote {p_kq}", flush=True)
    if "ov" in sides:
        p_ov.write_text(json.dumps({"stride": args.stride, "positions": total_pos, "ov": summary_ov}, indent=1))
        print(f"wrote {p_ov}", flush=True)
    if catalog_dir(MODEL).exists():
        metadata.write_layers_table(MODEL)
        metadata.write_manifest(MODEL)


if __name__ == "__main__":
    main()
