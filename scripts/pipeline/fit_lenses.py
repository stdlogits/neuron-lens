"""Fit an R-lens or an S-lens (``neuron_lens.transport``) over a lens corpus, or the residual's full covariance
(``--lens cov``, ``neuron_lens.metric``: forward passes only, the ``[d, d]`` covariance of ``x / rms`` at every norm's
input, which gives the residual's metric ``S`` for the R-lens and edges; text only).

Both lenses sum over offsets and take RelP derivatives. Documents are the first ``--docs`` rows
of a corpus JSONL in ``data/corpus/``, read as Drowse reads them. Document ``i`` goes to half
``i % 2``. The fit is saved every ``--save-minutes`` and at the end to
``data/fits/<lens>-<model>[-<revision>]-L<layers>-<corpus>[-T<len>].pt`` (``{"meta", "state", "next_doc"}``;
``-<revision>`` for a checkpoint, ``--revision`` other than ``main``, as Pythia's ``step1000``; ``-T<len>``
for a non-default ``--seq-len``), and a rerun resumes from it, also with a larger ``--docs``. At the end it prints each layer's
split-half difference, how differently the two halves of the corpus read. The sums live on the
model's device unless ``--acc-device`` says otherwise (Qwen3-8B: 9.5 GB for the R-lens and 9.7 GB
for the S-lens, each with two targets; ``--targets`` fits one). Export R-lenses to Drowse with
``04_export_rlens.py``.

The R-lens of record ends one block in from the output, at the penultimate layer's output (the residual the last block
reads; the J-lens's penultimate variant): by default an R fit loads the first ``n − 1`` blocks (``r-<model>-L<n−1>-…``)
and the last block's units read with the logit lens. ``--layers N`` sets another target (``N`` = the model's depth fits
to the final residual). ``--source 1`` seeds the S-lens at layer 1's input (``s-<model>-L<n>-from1-…``; the layers
below it read with the embeddings). ``lenses.means`` fills the layers outside a lens's span in.

Several GPUs: one process per GPU with ``--shard i/n`` (documents ``i, i + n, ...``) and
``CUDA_VISIBLE_DEVICES=i``, each writing its own file; ``Accumulator.merge`` (or the
export) adds them up.

    python scripts/pipeline/fit_lenses.py --lens S --model Qwen/Qwen3-0.6B --layers 16 --docs 12 --detach
    python scripts/pipeline/fit_lenses.py --lens R --model Qwen/Qwen3-8B --docs 512 --device cuda --detach
    python scripts/pipeline/fit_lenses.py --lens R --model Qwen/Qwen3.5-35B-A3B --docs 512 --dim-batch 128 --device cuda --detach

Text lenses of record take 512 documents stratified across 128, 256 and 384 tokens (``LENS_SEQ_LENS``, multiples of
DeltaNet's ``CHUNK = 32``, keeping ``torch.compile`` to three shapes and weighting documents by their valid position
count); shorter-context models (Daughter, 128 tokens) default to their own maximum length. On CUDA in bf16, fp32 matrix
products run in TF32, as DeltaNet's kernels do (``neuron_lens.kernels``).

A model whose layers don't fit on the GPU beside the fit's working set keeps the first ``--offload``
layers there and streams the others from pinned host memory (``layers.offload``): Qwen3-32B on an
80 GB H100 holds 62 GB of layers against about 50 GB of sums, tangents and contracted MLPs.

    python scripts/pipeline/fit_lenses.py --lens R --model Qwen/Qwen3-32B --docs 1000 --offload 20 --device cuda --detach

A training checkpoint is a ``--revision`` of the model's repo (Pythia's ``step0`` to ``step143000``; ``main`` is the last):

    python scripts/pipeline/fit_lenses.py --lens S --model EleutherAI/pythia-1.4b --revision step1000 --docs 1000 --device cuda --detach
"""
import argparse
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import os
from pathlib import Path
import subprocess
import sys
import time
import zlib

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from relp.adapters import decoder_stack, from_module
from relp.layers import offload, prefetch, resident
from rslens.hessian import DEFAULT_MAX_POSITIONS, HessianAccumulator
from rslens.transport import (
    BAR_TARGETS,
    DIM_BATCH,
    SKIP_FIRST,
    TARGETS,
    Accumulator,
    joint_doc,
    r_lens_doc,
    s_lens_doc,
    target_layers,
)

from neuron_lens import device as dev_util
from neuron_lens.estimator import metric
from neuron_lens.models.registry import half_dtype, is_daughter, lens_corpus
from neuron_lens.data.corpus import LENS_SEQ_LENS, lens_docs, rows_sha256
from neuron_lens.paths import CORPUS_DIR, FITS, atomic_save, detach


def default_seq_lens(modality: str, config) -> tuple[int, ...]:
    if modality != "text":
        return (128,)
    max_pos = getattr(config.get_text_config(), "max_position_embeddings", None)
    return LENS_SEQ_LENS if max_pos is None or max_pos >= max(LENS_SEQ_LENS) else (min(128, max_pos),)


def parse_seq_lens(spec: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
    if spec is None:
        return default
    vals = tuple(int(x.strip()) for x in spec.split(",") if x.strip())
    if not vals or any(v <= SKIP_FIRST + 1 for v in vals):
        raise SystemExit(f"invalid --seq-len {spec!r}")
    return vals


def _cpu_state(a, *, clone: bool = False):
    if clone:
        return a.state(device="cpu")
    sample = next(iter(a.sums.values()))
    return a.state() if sample.device.type == "cpu" else a.state(device="cpu")


def _acc_nbytes(a) -> int:
    return sum(int(t.numel()) * int(t.element_size()) for t in a.sums.values())


def _avail_host_ram_bytes() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _scale_docs_offload(model, docs: list, halves: list[int], acc, first: int, batch_docs: int, on_batch=None) -> None:
    """Run batched ``metric.scale_docs`` on either a resident or ``relp.layers.offload``-ed stack,
    streaming offloaded layers one at a time and evicting any streamed layer back to host before returning."""
    o = getattr(model, "_offload", None)
    if o is None:
        metric.scale_docs(model, docs, halves, acc, first, batch_docs=batch_docs, on_batch=on_batch)
        return
    n_layers = len(model.layers)
    hooks = []
    for i in range(o.keep, n_layers):
        def _pre(m, a, i=i):
            resident(model, i)
            if i + 1 < n_layers and i + 1 >= o.keep:
                prefetch(model, i + 1)
        hooks.append(model.layers[i].register_forward_pre_hook(_pre))
    try:
        metric.scale_docs(model, docs, halves, acc, first, batch_docs=batch_docs, on_batch=on_batch)
    finally:
        for h in hooks:
            h.remove()
        dev_util.synchronize(o.device)
        if o.on is not None:
            for sub in model.layers[o.on].modules():
                if hasattr(sub, "_qkv_cat_cache"):
                    delattr(sub, "_qkv_cat_cache")
            for t, h_t in o.host[o.on]:
                t.data = h_t
            for wt, _, h_t in o.conv1d_t.get(o.on, ()):
                wt.data = h_t
            o.on = None
        o.prefetched = o.prefetched_ts = o.ready = None


def _paired_atomic_save(items: list[tuple[object | Callable[[], dict], Path]]) -> None:
    """Write all checkpoints to sibling ``.tmp`` files (flushed and fsynced), then replace them back-to-back
    so paired files (e.g. ``r-*.pt`` and ``hess-*.pt``) shrink their crash/preemption mismatch window to <1 ms.
    Each payload may be a zero-arg callable so snapshots are materialized one at a time and freed immediately."""
    staged: list[tuple[Path, Path]] = []
    for idx in range(len(items)):
        obj_or_fn, path = items[idx]
        items[idx] = (None, path)  # drop list reference so pre-materialized payloads free right after writing
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        obj = obj_or_fn() if callable(obj_or_fn) else obj_or_fn
        try:
            with open(tmp, "wb") as f:
                torch.save(obj, f)
                f.flush()
                os.fsync(f.fileno())
        finally:
            del obj
        staged.append((tmp, path))
    for tmp, path in staged:
        os.replace(tmp, path)


class _AsyncCheckpointSaver:
    """Offloads periodic checkpoint disk writes + fsync to a single background CPU thread when host RAM has
    headroom for an isolated CPU snapshot, falling back to synchronous streaming saves otherwise."""

    def __init__(self) -> None:
        self._pool: ThreadPoolExecutor | None = None
        self._fut: Future[None] | None = None

    def wait(self) -> None:
        if self._fut is not None:
            fut, self._fut = self._fut, None
            fut.result()

    def save(
        self,
        items: list[tuple[Callable[[bool], dict], Path]],
        *,
        snap_bytes: int,
        label: str = "",
        async_ok: bool = True,
    ) -> None:
        self.wait()
        need_bytes = snap_bytes + max(16 << 30, snap_bytes // 2)
        if async_ok and _avail_host_ram_bytes() >= need_bytes:
            materialized: list[tuple[object, Path]] = [(fn(True), path) for fn, path in items]
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ckpt-save")

            def _run() -> None:
                t0 = time.perf_counter()
                _paired_atomic_save(materialized)
                if label:
                    print(f"{time.strftime('%H:%M:%S')} [save] {label} written in {time.perf_counter() - t0:.1f}s", flush=True)

            self._fut = self._pool.submit(_run)
            return
        _paired_atomic_save([(lambda fn=fn: fn(False), path) for fn, path in items])

    def close(self) -> None:
        try:
            self.wait()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None


def out_path(args, lens: str | None = None, n_layers: int | None = None):
    lens = lens or args.lens
    n_layers = args.n_layers if n_layers is None else n_layers
    model = args.model.split("/")[-1].lower() + ("" if args.revision == "main" else f"-{args.revision}")
    stem = "-".join([lens.lower(), model, f"L{n_layers}", *([f"from{args.source}"] if (lens in ("S", "hess-s") and args.source) else []),
                     args.corpus.removesuffix(".jsonl")])
    if args.seq_lens != args.default_seq_lens:
        stem += f"-T{'-'.join(map(str, args.seq_lens))}"
    if args.n_shards > 1:
        stem += f"-s{args.shard}of{args.n_shards}"
    return FITS / f"{stem}.pt"


def load_model(args):
    device = dev_util.default() if args.device == "auto" else args.device
    config = AutoConfig.from_pretrained(args.model, revision=args.revision)
    dtype = {"auto": torch.float32 if device == "cpu" else half_dtype(config),
             "fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16,
             "fp8": torch.bfloat16}[args.dtype]
    use_fp8 = args.dtype == "fp8"
    dev = torch.device(device)
    if use_fp8 and (dev.type != "cuda" or torch.cuda.get_device_capability(dev) < (8, 9)):
        raise SystemExit("--dtype fp8 requires a CUDA GPU with FP8 support (compute capability >= 8.9)")
    if dtype != torch.float32:
        # fp32 products in the sweeps (DeltaNet's chunked ones) in TF32 on CUDA, which keeps more precision than the
        # model's half products every tangent passes through; the primal sets full fp32 for itself
        dev_util.enable_tf32(device)
    if args.layers is not None:  # only the first layers' weights load
        tc = config.get_text_config()
        tc.num_hidden_layers = args.layers
        if getattr(tc, "layer_types", None):
            tc.layer_types = tc.layer_types[:args.layers]
    lm = AutoModelForCausalLM.from_pretrained(args.model, config=config, dtype=dtype,
                                              revision=args.revision).eval().requires_grad_(False)
    if args.modality == "text":  # the decoder stack alone
        if args.offload is not None:
            stack = offload(decoder_stack(lm), device, args.offload)
        else:
            stack = decoder_stack(lm).to(device)
        if use_fp8:
            stack._fp8 = True
        return stack, device, ("fp8" if use_fp8 else dtype), dtype
    args.lm = lm.to(device)  # image and audio documents need the whole model's embedders
    stack = decoder_stack(lm)
    if use_fp8:
        stack._fp8 = True
    return stack, device, ("fp8" if use_fp8 else dtype), dtype


def media_docs(args, proc) -> list[dict]:
    """The modality's documents (processor inputs), and ``args.rows``: per document its token
    ids and a CRC of its pixels or samples, for the resume check."""
    from neuron_lens.data.media import images, processed, sounds
    items = images(args.docs) if args.modality == "image" else \
        sounds(args.docs, "esc" if args.corpus == "esc50" else "mix")
    docs = [processed(proc, args.modality, x) for x in items]
    key = "pixel_values" if args.modality == "image" else "input_features"
    args.rows = [d["input_ids"][0].tolist() + [zlib.crc32(d[key].numpy().tobytes())] for d in docs]
    return docs


def media_doc(args, model, proc, doc: dict, acc: Accumulator, half: int, basis, fp8: bool = False) -> int:
    """One image or audio document into ``acc``; returns its length. The rows before the first
    slot carry nothing (``first``); the S-lens also drops the text after the slots, which never
    reaches them (attention is causal outside an image's block)."""
    from neuron_lens.data.media import multimodal_embeds
    from neuron_lens.data.media import slot_token
    dev = model.embed_tokens.weight.device
    d = {k: v.to(dev, model.embed_tokens.weight.dtype) if v.is_floating_point() else v.to(dev) for k, v in doc.items()}
    ids = d["input_ids"][0]
    slots = ids == slot_token(proc, args.modality)
    where = slots.nonzero().squeeze(1)
    first, last = int(where[0]), int(where[-1])
    emb = multimodal_embeds(args.lm, d)
    block = slots if args.modality == "image" else None
    if args.lens == "S":
        assert last + 1 < len(ids), f"media slot ends at last token ({last}/{len(ids)})"
        T = last + 2  # through one past the last slot, which linearize drops
        rows = slots[first:T - 1]
        s_lens_doc(model, ids[:T], acc, half, dim_batch=args.dim_batch, basis=basis, source_rows=rows,
                   target_rows=rows, embeds=emb[:T], block=None if block is None else block[:T], first=first,
                   rules=args.rules, fp8=fp8)
    else:
        rows = slots[first:len(ids) - 1]
        r_lens_doc(model, ids, acc, half, dim_batch=args.dim_batch, seed_rows=torch.ones_like(rows),
                   read_rows=rows, embeds=emb, block=block, first=first, rules=args.rules, fp8=fp8)
    return len(ids)


def fit(args, model, tok, device: str, dtype, weight_dtype) -> None:
    path = out_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    d, n = model.config.hidden_size, len(model.layers)
    want_hess = args.lens in ("R", "S") and args.modality == "text"
    if args.acc_device == "auto":
        mem = dev_util.total_memory(device) or 0
        used = torch.cuda.memory_allocated(device) if torch.device(device).type == "cuda" else 0
        if args.lens == "cov":
            cov_bytes = 2 * (2 * n + 1) * d * d * 4
            acc_device = "cpu" if (mem and (used + cov_bytes) > int(mem * 0.72)) else device
        else:
            n_max = max(args.seq_lens) - 1 - SKIP_FIRST
            if args.is_bar:
                rbs = int(getattr(model.config, "routing_block_size", 4))
                par_mult = (n + rbs - 1) // rbs + 3
            else:
                par_mult = 2 if any(getattr(l, "use_parallel_residual", False) for l in model.layers) else 1
            t_bytes = (
                2
                if (
                    weight_dtype == torch.bfloat16
                    or (
                        weight_dtype == torch.float16
                        and (torch.device(device).type != "cuda" or torch.cuda.is_bf16_supported())
                    )
                )
                else 4
            )
            sweep_bytes = par_mult * d * n_max * d * t_bytes
            hess_scratch = (2 * min(n_max, DEFAULT_MAX_POSITIONS) * d * d * t_bytes) if want_hess else 0
            work_bytes = sweep_bytes + hess_scratch + (8 << 30)
            acc_bytes = 2 * len(args.targets) * n * d * d * 4
            acc_device = "cpu" if (mem and (used + acc_bytes + work_bytes + sweep_bytes) > int(mem * 0.72)) else device
    else:
        acc_device = args.acc_device
    basis = None
    if args.modality == "text":
        spec = args.seq_lens if len(args.seq_lens) > 1 else args.seq_lens[0]
        rows = lens_docs(CORPUS_DIR / args.corpus, tok, args.docs, spec, SKIP_FIRST + 2)
        docs = None
    else:
        docs = media_docs(args, tok)  # tok is the processor here
        rows = args.rows
        if args.lens == "S":
            from neuron_lens.data.media import basis as media_basis
            basis = media_basis(args.lm, args.modality)
    eff_dtype = weight_dtype if args.lens == "cov" else dtype
    meta = {"lens": args.lens, "model": args.model, "revision": args.revision, "layers": n,
            "model_layers": args.model_layers, "corpus": args.corpus, "modality": args.modality,
            "basis": None if basis is None else f"{args.modality}:{len(basis)}", "rules": args.rules,
            "corpus_spec": f"file:{args.corpus}" if args.modality == "text" else f"hf:{args.corpus}",
            "rows_sha256": rows_sha256(rows),
            "docs": len(rows), "seq_len": max(args.seq_lens),
            "seq_lens": list(args.seq_lens) if (args.modality == "text" and len(args.seq_lens) > 1) else None,
            "dim_batch": args.dim_batch,
            "targets": list(args.targets), "source": args.source, "shard": [args.shard, args.n_shards],
            "dtype": str(eff_dtype).removeprefix("torch."), **({"bar": True} if args.is_bar else {})}
    if path.exists():
        saved = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
        loose = ("docs", "rows_sha256", "dim_batch")  # dim_batch changes speed, not the estimate
        if any(saved["meta"].get(k) != v for k, v in meta.items() if k not in loose):
            raise SystemExit(f"{path} was fitted with {saved['meta']}, not {meta}")
        kind = metric.Sums if args.lens == "cov" else Accumulator
        acc = kind.from_state(saved["state"], acc_device, clone=(torch.device(acc_device).type == "cpu"))
        next_doc = saved["next_doc"]
        if basis is not None and saved["state"].get("basis") is not None:
            basis = saved["state"]["basis"].clone()
        del saved
    elif args.lens == "cov":
        acc, next_doc = metric.Sums(n, d, device=acc_device), 0
    else:
        layers = {t: target_layers(args.lens, t, n, bar=args.is_bar) for t in args.targets}
        acc, next_doc = Accumulator(layers, d, device=acc_device, d_in=None if basis is None else len(basis)), 0

    acc_hess: HessianAccumulator | None = None
    hess_path = None
    hess_meta = None
    hess_lens_name = f"hess_{args.lens.lower()}"
    if want_hess:
        hess_path = out_path(args, lens=f"hess-{args.lens.lower()}", n_layers=n)
        hess_meta = {**meta, "lens": hess_lens_name}
        if args.acc_device == "auto":
            mem = dev_util.total_memory(device) or 0
            # `used` already includes `acc` (allocated above) when acc_device == device.
            used = torch.cuda.memory_allocated(device) if torch.device(device).type == "cuda" else 0
            n_max = max(args.seq_lens) - 1 - SKIP_FIRST
            if args.is_bar:
                rbs = int(getattr(model.config, "routing_block_size", 4))
                par_mult = (n + rbs - 1) // rbs + 3
            else:
                par_mult = 2 if any(getattr(l, "use_parallel_residual", False) for l in model.layers) else 1
            t_bytes = (
                2
                if (
                    weight_dtype == torch.bfloat16
                    or (
                        weight_dtype == torch.float16
                        and (torch.device(device).type != "cuda" or torch.cuda.is_bf16_supported())
                    )
                )
                else 4
            )
            sweep_bytes = par_mult * d * n_max * d * t_bytes
            hess_scratch = 2 * min(n_max, DEFAULT_MAX_POSITIONS) * d * d * t_bytes
            work_bytes = sweep_bytes + hess_scratch + (8 << 30)
            hess_bytes = 4 * len(args.targets) * n * d * d * 4
            hess_dev = "cpu" if (acc_device == "cpu" or (mem and (used + hess_bytes + work_bytes + sweep_bytes) > int(mem * 0.72))) else device
        else:
            hess_dev = args.acc_device
        if hess_path.exists():
            h_saved = torch.load(hess_path, weights_only=False, map_location="cpu", mmap=True)
            loose = ("docs", "rows_sha256", "dim_batch")
            if any(h_saved["meta"].get(k) != v for k, v in hess_meta.items() if k not in loose):
                raise SystemExit(f"{hess_path} was fitted with {h_saved['meta']}, not {hess_meta}")
            h_next = int(h_saved["next_doc"])
            if h_next != next_doc:
                raise SystemExit(
                    f"Resume mismatch: {path.name} is at next_doc={next_doc} while {hess_path.name} is at "
                    f"next_doc={h_next}. Remove the mismatched fit before resuming."
                )
            acc_hess = HessianAccumulator.from_state(
                h_saved["state"], hess_dev, clone=(torch.device(hess_dev).type == "cpu")
            )
            del h_saved
        else:
            if next_doc > 0:
                raise SystemExit(
                    f"Missing canonical Hessian fit {hess_path.name} for partially completed {path.name} "
                    f"(next_doc={next_doc}). Refit from doc 0."
                )
            h_layers = {t: target_layers(args.lens, t, n, bar=args.is_bar) for t in args.targets}
            acc_hess = HessianAccumulator(h_layers, d, device=hess_dev)

    saver = _AsyncCheckpointSaver()

    def save(*, async_ok: bool = False):
        cur_next = next_doc

        def _r_payload(clone: bool) -> dict:
            state = _cpu_state(acc, clone=clone)
            if basis is not None:
                state = {**state, "basis": basis}
            return {"meta": meta, "state": state, "next_doc": cur_next}

        items: list[tuple[Callable[[bool], dict], Path]] = []
        snap_bytes = _acc_nbytes(acc)
        if acc_hess is not None and hess_path is not None and hess_meta is not None:
            snap_bytes += _acc_nbytes(acc_hess)
            items.append((lambda clone: {"meta": hess_meta, "state": _cpu_state(acc_hess, clone=clone), "next_doc": cur_next}, hess_path))
        items.append((_r_payload, path))
        saver.save(items, snap_bytes=snap_bytes, label=f"{path.stem} doc {cur_next}/{len(rows)}", async_ok=async_ok)

    mine = [i for i in range(next_doc, len(rows)) if i % args.n_shards == args.shard]
    saved_at = time.monotonic()
    try:
        if args.lens == "cov":
            t0 = time.perf_counter()
            tok_budget = (4096 if args.offload is not None else 8192) if dev_util.is_accel(device) else 2048
            scale_batch = max(1, tok_budget // max(args.seq_lens))

            def on_batch(done_count: int, n_toks: int) -> None:
                nonlocal next_doc, saved_at
                next_doc = mine[done_count - 1] + 1
                is_last = done_count == len(mine)
                if is_last or time.monotonic() - saved_at > 60 * args.save_minutes:
                    save(async_ok=not is_last)
                    saved_at = time.monotonic()
                print(f"{time.strftime('%H:%M:%S')} {path.stem} doc {next_doc}/{len(rows)} "
                      f"in {time.perf_counter() - t0:.1f}s", flush=True)

            _scale_docs_offload(model, [rows[i] for i in mine], [i % 2 for i in mine], acc, SKIP_FIRST,
                                batch_docs=scale_batch, on_batch=on_batch)
        else:
            use_fp8 = dtype == "fp8"
            sweep_target = from_module(model) if (docs is None and args.offload is None) else model
            for count, i in enumerate(mine, 1):
                t0 = time.perf_counter()
                if docs is None:
                    if args.lens == "R":
                        r_lens_doc(
                            sweep_target, torch.tensor(rows[i]), acc, i % 2, dim_batch=args.dim_batch,
                            fp8=use_fp8, acc_hess=acc_hess,
                        )
                    else:
                        s_lens_doc(
                            sweep_target, torch.tensor(rows[i]), acc, i % 2, dim_batch=args.dim_batch,
                            fp8=use_fp8, acc_hess=acc_hess, **({"source": args.source} if args.source else {}),
                        )
                    length = len(rows[i])
                else:
                    length = media_doc(args, model, tok, docs[i], acc, i % 2, basis, fp8=use_fp8)
                dev_util.synchronize(device)
                next_doc = i + 1
                is_last = count == len(mine)
                if is_last or time.monotonic() - saved_at > 60 * args.save_minutes:
                    save(async_ok=not is_last)
                    saved_at = time.monotonic()
                print(f"{time.strftime('%H:%M:%S')} {path.stem} doc {i + 1}/{len(rows)} "
                      f"({length} tokens) in {time.perf_counter() - t0:.1f}s", flush=True)
    finally:
        saver.close()
    for target in args.targets:
        split = acc.split_half(target)
        print(f"split-half {target} by layer (‖even − odd‖ / ‖mean‖): "
              + " ".join(f"{x:.2f}" for x in split), flush=True)
    if acc_hess is not None:
        if sum(acc_hess.weights) <= 0 or acc_hess.n_docs != acc.n_docs:
            raise RuntimeError(
                f"Hessian accumulator incomplete for {path.stem}: "
                f"hess n_docs={acc_hess.n_docs}, weights={acc_hess.weights} vs {args.lens} n_docs={acc.n_docs}"
            )
        for target in args.targets:
            for side in ("out", "in"):
                split = acc_hess.split_half(target, side)
                print(f"[{hess_lens_name}] split-half {target} ({side}) by layer (‖even − odd‖ / ‖mean‖): "
                      + " ".join(f"{x:.2f}" for x in split), flush=True)


def fit_joint(args, model, tok, device: str, dtype, weight_dtype) -> None:
    """Fit any combination of ``cov``, ``R``, and ``S`` in one pass per document, sharing ``layers.linearize``
    and writing each lens's standard ``.pt`` file independently for full resume/release compatibility.
    When ``cov`` plus R/S accumulators wouldn't fit comfortably on GPU alongside model weights, ``cov`` runs
    first as a fast batched GPU pass (~2–4s) and frees VRAM before R/S allocate, avoiding slow per-doc D2H syncs."""
    d, n = model.config.hidden_size, len(model.layers)
    r_layers = args.r_layers
    spec = args.seq_lens if len(args.seq_lens) > 1 else args.seq_lens[0]
    rows = lens_docs(CORPUS_DIR / args.corpus, tok, args.docs, spec, SKIP_FIRST + 2)
    rsha = rows_sha256(rows)
    mem = dev_util.total_memory(device) or 0
    used = torch.cuda.memory_allocated(device) if torch.device(device).type == "cuda" else 0
    n_max = max(args.seq_lens) - 1 - SKIP_FIRST
    if args.is_bar:
        rbs = int(getattr(model.config, "routing_block_size", 4))
        par_mult = (n + rbs - 1) // rbs + 3
    else:
        par_mult = 2 if any(getattr(l, "use_parallel_residual", False) for l in model.layers) else 1
    t_bytes = (
        2
        if (
            weight_dtype == torch.bfloat16
            or (
                weight_dtype == torch.float16
                and (torch.device(device).type != "cuda" or torch.cuda.is_bf16_supported())
            )
        )
        else 4
    )
    want_r_hess = "R" in args.lenses
    want_s_hess = "S" in args.lenses
    sweep_bytes = par_mult * d * n_max * d * t_bytes
    hess_scratch = (2 * min(n_max, DEFAULT_MAX_POSITIONS) * d * d * t_bytes) if (want_r_hess or want_s_hess) else 0
    work_bytes = sweep_bytes + hess_scratch + (8 << 30)
    target_map = BAR_TARGETS if args.is_bar else TARGETS
    acc_size = lambda ln: (
        2 * (2 * n + 1) if ln == "cov"
        else 4 * len(target_map["R"]) * r_layers if ln == "hess_r"
        else 4 * len(target_map["S"]) * n if ln == "hess_s"
        else 2 * len(target_map[ln]) * (r_layers if ln == "R" else n)
    ) * d * d * 4
    total_acc_bytes = (
        sum(acc_size(ln) for ln in args.lenses)
        + (acc_size("hess_r") if want_r_hess else 0)
        + (acc_size("hess_s") if want_s_hess else 0)
    )
    cov_bytes = acc_size("cov")
    cov_preflight = (
        "cov" in args.lenses
        and (
            args.offload is not None
            or (args.acc_device == "auto" and mem > 0 and (used + total_acc_bytes + work_bytes + sweep_bytes) > int(mem * 0.72))
        )
    )

    def make_meta(lens_name: str, nl: int, targets) -> dict:
        eff_dtype = weight_dtype if lens_name == "cov" else dtype
        return {"lens": lens_name, "model": args.model, "revision": args.revision, "layers": nl,
                "model_layers": args.model_layers, "corpus": args.corpus, "modality": args.modality,
                "basis": None, "rules": args.rules, "corpus_spec": f"file:{args.corpus}",
                "rows_sha256": rsha, "docs": len(rows), "seq_len": max(args.seq_lens),
                "seq_lens": list(args.seq_lens) if len(args.seq_lens) > 1 else None,
                "dim_batch": args.dim_batch, "targets": list(targets),
                "source": args.source if lens_name in ("S", "hess_s") else 0,
                "shard": [args.shard, args.n_shards], "dtype": str(eff_dtype).removeprefix("torch."),
                **({"bar": True} if args.is_bar else {})}

    if cov_preflight:
        cpath = out_path(args, lens="cov", n_layers=n)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cmeta = make_meta("cov", n, ("in", "mid"))
        if args.acc_device != "auto":
            cdev = args.acc_device
        elif mem > 0:
            cdev = device if (used + cov_bytes) < int(mem * 0.72) else "cpu"
        else:
            cdev = "cpu" if args.offload is not None else device
        if cpath.exists():
            saved = torch.load(cpath, weights_only=False, map_location="cpu", mmap=True)
            loose = ("docs", "rows_sha256", "dim_batch")
            if any(saved["meta"].get(k) != v for k, v in cmeta.items() if k not in loose):
                raise SystemExit(f"{cpath} was fitted with {saved['meta']}, not {cmeta}")
            cacc = metric.Sums.from_state(saved["state"], cdev, clone=(torch.device(cdev).type == "cpu"))
            cnext = saved["next_doc"]
            del saved
        else:
            cacc, cnext = metric.Sums(n, d, device=cdev), 0
        cmine = [i for i in range(cnext, len(rows)) if i % args.n_shards == args.shard]
        if cmine:
            t0 = time.perf_counter()
            tok_budget = (4096 if args.offload is not None else 8192) if dev_util.is_accel(device) else 2048
            scale_batch = max(1, tok_budget // max(args.seq_lens))
            _scale_docs_offload(model, [rows[i] for i in cmine], [i % 2 for i in cmine], cacc, SKIP_FIRST,
                                batch_docs=scale_batch)
            cnext = cmine[-1] + 1
            atomic_save({"meta": cmeta, "state": _cpu_state(cacc), "next_doc": cnext}, cpath)
            print(f"{time.strftime('%H:%M:%S')} [cov] {args.model.split('/')[-1].lower()} {len(cmine)} docs "
                  f"in {time.perf_counter() - t0:.1f}s (batched preflight)", flush=True)
        for target in ("in", "mid"):
            split = cacc.split_half(target)
            print(f"[cov] split-half {target} by layer (‖even − odd‖ / ‖mean‖): "
                  + " ".join(f"{x:.2f}" for x in split), flush=True)
        del cacc
        gc.collect()
        dev_util.empty_cache(device)
        used = torch.cuda.memory_allocated(device) if torch.device(device).type == "cuda" else 0

    rem_lenses = [ln for ln in args.lenses if not (cov_preflight and ln == "cov")]
    if not rem_lenses:
        return

    # Keep generous headroom for untiled sweeps + R->S m_cache; CPU accumulators overlap via rslens's async D2H ring.
    gpu_budget = (int(mem * 0.72) - used - work_bytes - sweep_bytes) if mem else 0

    def pick_acc_dev(lens_name: str, nl: int) -> str:
        nonlocal gpu_budget
        if args.acc_device != "auto":
            return args.acc_device
        if not mem:
            return "cpu" if (args.offload is not None and lens_name == "cov") else device
        need = acc_size(lens_name)
        if lens_name == "cov" and args.offload is not None:
            return "cpu"
        if need <= gpu_budget:
            gpu_budget -= need
            return device
        return "cpu"

    jobs = {}
    for lens_name in rem_lenses:
        nl = r_layers if lens_name == "R" else n
        targets = target_map.get(lens_name, ("in", "mid"))
        path = out_path(args, lens=lens_name, n_layers=nl)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = make_meta(lens_name, nl, targets)
        adev = pick_acc_dev(lens_name, nl)
        if path.exists():
            saved = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
            loose = ("docs", "rows_sha256", "dim_batch")
            if any(saved["meta"].get(k) != v for k, v in meta.items() if k not in loose):
                raise SystemExit(f"{path} was fitted with {saved['meta']}, not {meta}")
            kind = metric.Sums if lens_name == "cov" else Accumulator
            acc = kind.from_state(saved["state"], adev, clone=(torch.device(adev).type == "cpu"))
            next_doc = saved["next_doc"]
            del saved
        elif lens_name == "cov":
            acc, next_doc = metric.Sums(nl, d, device=adev), 0
        else:
            layers_map = {t: target_layers(lens_name, t, nl, bar=args.is_bar) for t in targets}
            acc, next_doc = Accumulator(layers_map, d, device=adev), 0
        jobs[lens_name] = {"path": path, "meta": meta, "acc": acc, "next_doc": next_doc, "targets": targets}

    hess_jobs: dict[str, dict] = {}
    for side in ("R", "S"):
        if side not in rem_lenses:
            continue
        h_key = f"hess_{side.lower()}"
        h_nl = r_layers if side == "R" else n
        h_targets = target_map[side]
        h_path = out_path(args, lens=f"hess-{side.lower()}", n_layers=h_nl)
        h_path.parent.mkdir(parents=True, exist_ok=True)
        h_meta = make_meta(h_key, h_nl, h_targets)
        h_dev = pick_acc_dev(h_key, h_nl)
        s_next = int(jobs[side]["next_doc"])
        if h_path.exists():
            h_saved = torch.load(h_path, weights_only=False, map_location="cpu", mmap=True)
            loose = ("docs", "rows_sha256", "dim_batch")
            if any(h_saved["meta"].get(k) != v for k, v in h_meta.items() if k not in loose):
                raise SystemExit(f"{h_path} was fitted with {h_saved['meta']}, not {h_meta}")
            h_next = int(h_saved["next_doc"])
            if h_next != s_next:
                raise SystemExit(
                    f"Resume mismatch: {jobs[side]['path'].name} is at next_doc={s_next} while {h_path.name} is at "
                    f"next_doc={h_next}. Remove the mismatched fit before resuming."
                )
            h_acc = HessianAccumulator.from_state(
                h_saved["state"], h_dev, clone=(torch.device(h_dev).type == "cpu")
            )
            del h_saved
        else:
            if s_next > 0:
                raise SystemExit(
                    f"Missing canonical Hessian fit {h_path.name} for partially completed {jobs[side]['path'].name} "
                    f"(next_doc={s_next}). Refit from doc 0."
                )
            h_layers = {t: target_layers(side, t, h_nl, bar=args.is_bar) for t in h_targets}
            h_acc, h_next = HessianAccumulator(h_layers, d, device=h_dev), 0
        hess_jobs[h_key] = {"side": side, "path": h_path, "meta": h_meta, "acc": h_acc, "next_doc": h_next, "targets": h_targets}

    saver = _AsyncCheckpointSaver()
    model_stem = args.model.split("/")[-1].lower()

    def save_all(touched: set[str], *, async_ok: bool = False):
        items: list[tuple[Callable[[bool], dict], Path]] = []
        snap_bytes = 0
        max_doc = 0
        ordered: list[str] = []
        for side in ("R", "S"):
            h_key = f"hess_{side.lower()}"
            if side in touched and h_key in touched:
                ordered.extend((h_key, side))
        for name in sorted(touched - set(ordered)):
            ordered.append(name)
        for name in ordered:
            j = hess_jobs[name] if name in hess_jobs else jobs[name]
            nd = int(j["next_doc"])
            max_doc = max(max_doc, nd)
            snap_bytes += _acc_nbytes(j["acc"])
            items.append((lambda clone, j=j, nd=nd: {"meta": j["meta"], "state": _cpu_state(j["acc"], clone=clone), "next_doc": nd}, j["path"]))
        saver.save(items, snap_bytes=snap_bytes, label=f"{model_stem} doc {max_doc}/{len(rows)}", async_ok=async_ok)

    use_fp8 = dtype == "fp8"
    sweep_target = model if args.offload is not None else from_module(model)
    start_doc = min(j["next_doc"] for j in jobs.values())
    mine = [i for i in range(start_doc, len(rows)) if i % args.n_shards == args.shard]
    saved_at = time.monotonic()
    dirty: set[str] = set()
    tag = "+".join([*rem_lenses, *hess_jobs.keys()])
    try:
        for count, i in enumerate(mine, 1):
            need = {name for name, j in jobs.items() if i >= j["next_doc"]}
            if not need:
                continue
            need_r_hess = ("R" in need) and ("hess_r" in hess_jobs) and (i >= hess_jobs["hess_r"]["next_doc"])
            need_s_hess = ("S" in need) and ("hess_s" in hess_jobs) and (i >= hess_jobs["hess_s"]["next_doc"])
            t0 = time.perf_counter()
            joint_doc(
                sweep_target, torch.tensor(rows[i]), i % 2,
                acc_r=jobs["R"]["acc"] if "R" in need else None,
                acc_s=jobs["S"]["acc"] if "S" in need else None,
                acc_cov=jobs["cov"]["acc"] if "cov" in need else None,
                acc_r_hess=hess_jobs["hess_r"]["acc"] if need_r_hess else None,
                acc_s_hess=hess_jobs["hess_s"]["acc"] if need_s_hess else None,
                r_layers=r_layers, dim_batch=args.dim_batch, source=args.source, fp8=use_fp8,
            )
            dev_util.synchronize(device)
            for name in need:
                jobs[name]["next_doc"] = i + 1
            dirty |= need
            if need_r_hess:
                hess_jobs["hess_r"]["next_doc"] = i + 1
                dirty.add("hess_r")
            if need_s_hess:
                hess_jobs["hess_s"]["next_doc"] = i + 1
                dirty.add("hess_s")
            is_last = count == len(mine)
            if is_last or time.monotonic() - saved_at > 60 * args.save_minutes:
                save_all(dirty, async_ok=not is_last)
                dirty.clear()
                saved_at = time.monotonic()
            print(f"{time.strftime('%H:%M:%S')} [{tag}] {model_stem} doc {i + 1}/{len(rows)} "
                  f"({len(rows[i])} tokens) in {time.perf_counter() - t0:.1f}s", flush=True)
        if dirty:
            save_all(dirty, async_ok=False)
    finally:
        saver.close()
    for name, j in jobs.items():
        for target in j["targets"]:
            split = j["acc"].split_half(target)
            print(f"[{name}] split-half {target} by layer (‖even − odd‖ / ‖mean‖): "
                  + " ".join(f"{x:.2f}" for x in split), flush=True)
    for h_key, hj in hess_jobs.items():
        h_acc = hj["acc"]
        s_acc = jobs[hj["side"]]["acc"]
        if sum(h_acc.weights) <= 0 or h_acc.n_docs != s_acc.n_docs:
            raise RuntimeError(
                f"Hessian accumulator incomplete for {hj['path'].stem}: "
                f"hess n_docs={h_acc.n_docs}, weights={h_acc.weights} vs {hj['side']} n_docs={s_acc.n_docs}"
            )
        for target in hj["targets"]:
            for side in ("out", "in"):
                split = h_acc.split_half(target, side)
                print(f"[{h_key}] split-half {target} ({side}) by layer (‖even − odd‖ / ‖mean‖): "
                      + " ".join(f"{x:.2f}" for x in split), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", required=True,
                    help="R, S, cov, or comma-separated (e.g. cov,R,S) to share one linearize pass per text doc")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--revision", default="main", help="the model repo's branch or commit: a training checkpoint")
    ap.add_argument("--layers", type=int, default=None,
                    help="first N decoder layers: an R-lens fitted to layer N − 1's output (default: one short of "
                         "the model for the R-lens, its lens of record's penultimate target; all for the others)")
    ap.add_argument("--source", type=int, default=0,
                    help="S-lens: seed at this layer's input (layer N − 1's output) instead of the embeddings, "
                         "the S-lens without its first N blocks (fit name -from<N>)")
    ap.add_argument("--corpus", default=None,
                    help="text: a JSONL in data/corpus/ (default dclm.jsonl); image: coco; audio: esc50 or mix")
    ap.add_argument("--rules", default=None, choices=("relp", "standard"),
                    help="derivative rules (default relp; standard keeps every derivative exact)")
    ap.add_argument("--modality", default="text", choices=("text", "image", "audio"),
                    help="image or audio: documents of one input each (neuron_lens.media), seeds and reads at its "
                         "slots, the S-lens seeded in the subspace the embedder reaches")
    ap.add_argument("--docs", type=int, default=12)
    ap.add_argument("--seq-len", default=None,
                    help="document length or comma-separated stratified buckets (default: 128,256,384; capped to "
                         "max_position_embeddings for shorter models)")
    ap.add_argument("--dim-batch", type=int, default=DIM_BATCH)
    ap.add_argument("--targets", default=None, help="targets (default: out,mid for R, mid,out for S)")
    ap.add_argument("--device", default="auto", help="auto (cuda, else mps, else cpu), cuda, mps, cpu")
    ap.add_argument("--dtype", default="auto", choices=("auto", "fp32", "bf16", "fp16", "fp8"),
                    help="auto: fp32 on the CPU, else the checkpoint's half dtype (bf16; Pythia's fp16); "
                         "fp8: unbiased stochastic-rounded FP8 on Hopper+ GPUs (use_fast_accum=False)")
    ap.add_argument("--acc-device", default="auto", help="where the sums live (auto: the model's)")
    ap.add_argument("--offload", type=int, default=None,
                    help="keep the first N decoder layers on the GPU and stream the rest from host memory "
                         "(0 keeps 0 layers on GPU and streams all layers; omit to keep all layers on GPU)")
    ap.add_argument("--shard", default="0/1", help="i/n: this process fits documents i, i+n, ...")
    ap.add_argument("--save-minutes", type=float, default=10)
    ap.add_argument("--detach", action="store_true")
    args = ap.parse_args()
    lenses = list(dict.fromkeys(x.strip() for x in args.lens.split(",") if x.strip()))
    if not lenses or any(x not in ("R", "S", "cov") for x in lenses):
        raise SystemExit(f"invalid --lens {args.lens!r} (expected comma-separated values from R, S, cov)")
    args.lenses = lenses
    joint = len(lenses) > 1
    if joint and args.modality != "text":
        raise SystemExit("joint --lens (e.g. cov,R,S) is for text fits")
    if joint and args.targets is not None:
        raise SystemExit("--targets cannot be combined with joint --lens")
    if args.offload is not None:
        if args.offload < 0:
            raise SystemExit(f"--offload must be >= 0 (got {args.offload})")
        if args.modality != "text":
            raise SystemExit("--offload is for text fits")
    if args.source and ("S" not in lenses or args.modality != "text"):
        raise SystemExit("--source moves a text S-lens's seed")
    if "cov" in lenses and args.modality != "text":
        raise SystemExit("the covariance is the text lenses': a pole's read direction is one for every modality")
    cfg = AutoConfig.from_pretrained(args.model, revision=args.revision)
    args.is_bar = bool(getattr(cfg.get_text_config(), "routing_block_size", 0))
    target_map = BAR_TARGETS if args.is_bar else TARGETS
    args.targets = tuple(args.targets.split(",")) if args.targets else target_map.get(lenses[0], ("in", "mid"))
    args.corpus = args.corpus or {"text": f"{lens_corpus(args.model)}.jsonl", "image": "coco", "audio": "esc50"}[args.modality]
    # Held-out tests (checks/rule_diag.py, on clips without silent frames) favour RelP for every
    # modality: on audio, true derivatives read worse (0.64 against 0.81 at L0-L11) and their
    # per-document estimates are heavy-tailed (split-half near 2 by L11 at 16 documents).
    args.rules = args.rules or "relp"
    if args.rules != "relp" and args.modality == "text":
        raise SystemExit("text fits use the RelP rules")
    args.shard, args.n_shards = (int(x) for x in args.shard.split("/"))
    args.default_seq_lens = default_seq_lens(args.modality, cfg)
    args.seq_lens = parse_seq_lens(args.seq_len, args.default_seq_lens)
    model_layers = cfg.get_text_config().num_hidden_layers
    if args.is_bar and args.layers is not None and args.layers != model_layers:
        raise SystemExit(f"BAR models require all {model_layers} layers (got --layers {args.layers})")
    full_r = args.is_bar or is_daughter(args.model)
    args.r_layers = args.layers if args.layers is not None else (model_layers if full_r else model_layers - 1)
    if not joint:
        args.lens = lenses[0]
        if args.layers is None and args.lens == "R":  # penultimate unless BAR or Daughter (full-stack R-lens)
            args.layers = model_layers if full_r else model_layers - 1
    elif "R" in lenses:
        args.layers = None  # joint pass with R loads full stack; R uses the first r_layers of maps
    if args.detach:
        tag = "_".join(x.lower() for x in lenses)
        detach(__file__, f"fit_{tag}{'' if args.n_shards == 1 else f'_s{args.shard}'}.log")
        return
    if args.modality == "text":
        tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    else:
        from transformers import AutoProcessor
        tok = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    model, device, dtype, weight_dtype = load_model(args)
    args.n_layers = len(model.layers)
    args.model_layers = model_layers
    if joint:
        fit_joint(args, model, tok, device, dtype, weight_dtype)
    else:
        fit(args, model, tok, device, dtype, weight_dtype)


if __name__ == "__main__":
    main()
