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
import os
import subprocess
import sys
import time
import zlib

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from relp.adapters import decoder_stack, from_module
from relp.layers import offload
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
from neuron_lens.models.arch import half_dtype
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


def out_path(args, lens: str | None = None, n_layers: int | None = None):
    lens = lens or args.lens
    n_layers = args.n_layers if n_layers is None else n_layers
    model = args.model.split("/")[-1].lower() + ("" if args.revision == "main" else f"-{args.revision}")
    stem = "-".join([lens.lower(), model, f"L{n_layers}", *([f"from{args.source}"] if (lens == "S" and args.source) else []),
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


def media_doc(args, model, proc, doc: dict, acc: Accumulator, half: int, basis) -> int:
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
                   rules=args.rules)
    else:
        rows = slots[first:len(ids) - 1]
        r_lens_doc(model, ids, acc, half, dim_batch=args.dim_batch, seed_rows=torch.ones_like(rows),
                   read_rows=rows, embeds=emb, block=block, first=first, rules=args.rules)
    return len(ids)


def fit(args, model, tok, device: str, dtype, weight_dtype) -> None:
    path = out_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    d, n = model.config.hidden_size, len(model.layers)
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
            t_bytes = 2 if weight_dtype == torch.bfloat16 else 4
            work_bytes = par_mult * d * n_max * d * t_bytes + (8 << 30)
            acc_bytes = 2 * len(args.targets) * n * d * d * 4
            acc_device = "cpu" if (mem and (used + acc_bytes + work_bytes) > int(mem * 0.85)) else device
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
        saved = torch.load(path, weights_only=False, map_location="cpu")
        loose = ("docs", "rows_sha256", "dim_batch")  # dim_batch changes speed, not the estimate
        if any(saved["meta"].get(k) != v for k, v in meta.items() if k not in loose):
            raise SystemExit(f"{path} was fitted with {saved['meta']}, not {meta}")
        kind = metric.Sums if args.lens == "cov" else Accumulator
        acc, next_doc = kind.from_state(saved["state"], acc_device), saved["next_doc"]
        if basis is not None and saved["state"].get("basis") is not None:
            basis = saved["state"]["basis"]
    elif args.lens == "cov":
        acc, next_doc = metric.Sums(n, d, device=acc_device), 0
    else:
        layers = {t: target_layers(args.lens, t, n, bar=args.is_bar) for t in args.targets}
        acc, next_doc = Accumulator(layers, d, device=acc_device, d_in=None if basis is None else len(basis)), 0

    def save():
        state = acc.state(device="cpu")
        if basis is not None:
            state = {**state, "basis": basis}
        atomic_save({"meta": meta, "state": state, "next_doc": next_doc}, path)

    mine = [i for i in range(next_doc, len(rows)) if i % args.n_shards == args.shard]
    saved_at = time.monotonic()
    if args.lens == "cov":
        t0 = time.perf_counter()
        if args.offload is not None:
            for count, i in enumerate(mine, 1):
                joint_doc(model, torch.tensor(rows[i]), i % 2, acc_cov=acc)
                dev_util.synchronize(device)
                next_doc = i + 1
                if count == len(mine) or time.monotonic() - saved_at > 60 * args.save_minutes:
                    save()
                    saved_at = time.monotonic()
                print(f"{time.strftime('%H:%M:%S')} {path.stem} doc {next_doc}/{len(rows)} "
                      f"in {time.perf_counter() - t0:.1f}s", flush=True)
        else:
            scale_batch = max(1, (8192 if dev_util.is_accel(device) else 2048) // max(args.seq_lens))

            def on_batch(done_count: int, n_toks: int) -> None:
                nonlocal next_doc, saved_at
                next_doc = mine[done_count - 1] + 1
                if done_count == len(mine) or time.monotonic() - saved_at > 60 * args.save_minutes:
                    save()
                    saved_at = time.monotonic()
                print(f"{time.strftime('%H:%M:%S')} {path.stem} doc {next_doc}/{len(rows)} "
                      f"in {time.perf_counter() - t0:.1f}s", flush=True)

            metric.scale_docs(model, [rows[i] for i in mine], [i % 2 for i in mine], acc, SKIP_FIRST,
                              batch_docs=scale_batch, on_batch=on_batch)
    else:
        use_fp8 = dtype == "fp8"
        sweep_target = from_module(model) if (docs is None and args.offload is None) else model
        for count, i in enumerate(mine, 1):
            t0 = time.perf_counter()
            if docs is None:
                (r_lens_doc if args.lens == "R" else s_lens_doc)(
                    sweep_target, torch.tensor(rows[i]), acc, i % 2, dim_batch=args.dim_batch,
                    fp8=use_fp8, **({"source": args.source} if args.source else {}),
                )
                length = len(rows[i])
            else:
                length = media_doc(args, model, tok, docs[i], acc, i % 2, basis)
            dev_util.synchronize(device)
            next_doc = i + 1
            if count == len(mine) or time.monotonic() - saved_at > 60 * args.save_minutes:
                save()
                saved_at = time.monotonic()
            print(f"{time.strftime('%H:%M:%S')} {path.stem} doc {i + 1}/{len(rows)} "
                  f"({length} tokens) in {time.perf_counter() - t0:.1f}s", flush=True)
    for target in args.targets:
        split = acc.split_half(target)
        print(f"split-half {target} by layer (‖even − odd‖ / ‖mean‖): "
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
    t_bytes = 2 if weight_dtype == torch.bfloat16 else 4
    work_bytes = par_mult * d * n_max * d * t_bytes + (8 << 30)
    target_map = BAR_TARGETS if args.is_bar else TARGETS
    acc_size = lambda ln: (2 * (2 * n + 1) if ln == "cov" else 2 * len(target_map[ln]) * (r_layers if ln == "R" else n)) * d * d * 4
    total_acc_bytes = sum(acc_size(ln) for ln in args.lenses)
    cov_bytes = acc_size("cov")
    cov_preflight = (
        "cov" in args.lenses and args.offload is None and args.acc_device == "auto"
        and mem > 0 and (used + total_acc_bytes + work_bytes) > int(mem * 0.85)
    )

    def make_meta(lens_name: str, nl: int, targets) -> dict:
        eff_dtype = weight_dtype if lens_name == "cov" else dtype
        return {"lens": lens_name, "model": args.model, "revision": args.revision, "layers": nl,
                "model_layers": args.model_layers, "corpus": args.corpus, "modality": args.modality,
                "basis": None, "rules": args.rules, "corpus_spec": f"file:{args.corpus}",
                "rows_sha256": rsha, "docs": len(rows), "seq_len": max(args.seq_lens),
                "seq_lens": list(args.seq_lens) if len(args.seq_lens) > 1 else None,
                "dim_batch": args.dim_batch, "targets": list(targets),
                "source": args.source if lens_name == "S" else 0,
                "shard": [args.shard, args.n_shards], "dtype": str(eff_dtype).removeprefix("torch."),
                **({"bar": True} if args.is_bar else {})}

    if cov_preflight:
        cpath = out_path(args, lens="cov", n_layers=n)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cmeta = make_meta("cov", n, ("in", "mid"))
        cdev = device if (used + cov_bytes) < int(mem * 0.72) else "cpu"
        if cpath.exists():
            saved = torch.load(cpath, weights_only=False, map_location="cpu")
            loose = ("docs", "rows_sha256", "dim_batch")
            if any(saved["meta"].get(k) != v for k, v in cmeta.items() if k not in loose):
                raise SystemExit(f"{cpath} was fitted with {saved['meta']}, not {cmeta}")
            cacc, cnext = metric.Sums.from_state(saved["state"], cdev), saved["next_doc"]
        else:
            cacc, cnext = metric.Sums(n, d, device=cdev), 0
        cmine = [i for i in range(cnext, len(rows)) if i % args.n_shards == args.shard]
        if cmine:
            t0 = time.perf_counter()
            scale_batch = max(1, (8192 if dev_util.is_accel(device) else 2048) // max(args.seq_lens))
            metric.scale_docs(model, [rows[i] for i in cmine], [i % 2 for i in cmine], cacc, SKIP_FIRST,
                              batch_docs=scale_batch)
            cnext = cmine[-1] + 1
            atomic_save({"meta": cmeta, "state": cacc.state(device="cpu"), "next_doc": cnext}, cpath)
            print(f"{time.strftime('%H:%M:%S')} [cov] {args.model.split('/')[-1].lower()} {len(cmine)} docs "
                  f"in {time.perf_counter() - t0:.1f}s (batched preflight)", flush=True)
        for target in ("in", "mid"):
            split = cacc.split_half(target)
            print(f"[cov] split-half {target} by layer (‖even − odd‖ / ‖mean‖): "
                  + " ".join(f"{x:.2f}" for x in split), flush=True)
        del cacc
        dev_util.empty_cache(device)

    rem_lenses = [ln for ln in args.lenses if not (cov_preflight and ln == "cov")]
    if not rem_lenses:
        return

    gpu_budget = (int(mem * 0.85) - used - work_bytes) if mem else 0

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
            saved = torch.load(path, weights_only=False, map_location="cpu")
            loose = ("docs", "rows_sha256", "dim_batch")
            if any(saved["meta"].get(k) != v for k, v in meta.items() if k not in loose):
                raise SystemExit(f"{path} was fitted with {saved['meta']}, not {meta}")
            kind = metric.Sums if lens_name == "cov" else Accumulator
            acc, next_doc = kind.from_state(saved["state"], adev), saved["next_doc"]
        elif lens_name == "cov":
            acc, next_doc = metric.Sums(nl, d, device=adev), 0
        else:
            layers_map = {t: target_layers(lens_name, t, nl, bar=args.is_bar) for t in targets}
            acc, next_doc = Accumulator(layers_map, d, device=adev), 0
        jobs[lens_name] = {"path": path, "meta": meta, "acc": acc, "next_doc": next_doc, "targets": targets}

    def save_all(touched: set[str]):
        for name in touched:
            j = jobs[name]
            atomic_save({"meta": j["meta"], "state": j["acc"].state(device="cpu"), "next_doc": j["next_doc"]}, j["path"])

    use_fp8 = dtype == "fp8"
    sweep_target = model if args.offload is not None else from_module(model)
    start_doc = min(j["next_doc"] for j in jobs.values())
    mine = [i for i in range(start_doc, len(rows)) if i % args.n_shards == args.shard]
    saved_at = time.monotonic()
    dirty: set[str] = set()
    tag = "+".join(rem_lenses)
    for count, i in enumerate(mine, 1):
        need = {name for name, j in jobs.items() if i >= j["next_doc"]}
        if not need:
            continue
        t0 = time.perf_counter()
        joint_doc(
            sweep_target, torch.tensor(rows[i]), i % 2,
            acc_r=jobs["R"]["acc"] if "R" in need else None,
            acc_s=jobs["S"]["acc"] if "S" in need else None,
            acc_cov=jobs["cov"]["acc"] if "cov" in need else None,
            r_layers=r_layers, dim_batch=args.dim_batch, source=args.source, fp8=use_fp8,
        )
        dev_util.synchronize(device)
        for name in need:
            jobs[name]["next_doc"] = i + 1
        dirty |= need
        if count == len(mine) or time.monotonic() - saved_at > 60 * args.save_minutes:
            save_all(dirty)
            dirty.clear()
            saved_at = time.monotonic()
        print(f"{time.strftime('%H:%M:%S')} [{tag}] {args.model.split('/')[-1].lower()} doc {i + 1}/{len(rows)} "
              f"({len(rows[i])} tokens) in {time.perf_counter() - t0:.1f}s", flush=True)
    if dirty:
        save_all(dirty)
    for name, j in jobs.items():
        for target in j["targets"]:
            split = j["acc"].split_half(target)
            print(f"[{name}] split-half {target} by layer (‖even − odd‖ / ‖mean‖): "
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
                    help="keep the first N decoder layers on the GPU and stream the rest from host memory")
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
    if args.offload is not None and args.modality != "text":
        raise SystemExit("--offload is for text fits")
    if args.source and ("S" not in lenses or args.modality != "text"):
        raise SystemExit("--source moves a text S-lens's seed")
    if "cov" in lenses and args.modality != "text":
        raise SystemExit("the covariance is the text lenses': a pole's read direction is one for every modality")
    from neuron_lens.models.arch import lens_corpus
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
    args.r_layers = args.layers if args.layers is not None else (model_layers if args.is_bar else model_layers - 1)
    if not joint:
        args.lens = lenses[0]
        if args.layers is None and args.lens == "R":  # penultimate unless BAR (readout_router reads every cell)
            args.layers = model_layers if args.is_bar else model_layers - 1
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
