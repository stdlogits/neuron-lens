"""Media exemplars for every MLP neuron of Gemma 4 12B: which real and synthetic images and sounds
drive it, with a null and a held-out test.

Documents are one input each in its modality's prompt (``neuron_lens.media``), from the diverse
collections of ``neuron_lens.media_sets`` (labels ``source:label``; multi-label sources count an
item toward each of its labels; synthetic probes ``synth:``). Per document and neuron, three
statistics over the input's 64 tokens: the mean activation (the down projection's input), and
the max and min (read by the + and − poles; a neuron for one small object in a scene is not
averaged away).

Per label (``--min-docs`` documents or more) and neuron, the selectivity
``z = (mean over the label's documents − mean over all) / std over all``. Kept per neuron and
pole (+: highest z, −: lowest), for each statistic:
- the top ``--top-labels`` labels, with z and the label's mean;
- **null**: the same z with the labels shuffled across documents (one permutation): per layer,
  the 99th percentile of a neuron's top null z is the threshold a real top z must pass (``sig``);
- **split-half**: whether its top label is in the top 5 of the even documents' z and of the odd's;
- **held out**: the top label chosen on the even documents, its AUROC on the odd documents
  (the label's documents against the rest; mean statistic, both poles).
And each pole's top ``--top-docs`` documents (mean statistic). Written to
``data/catalog/<model>/media/<modality>_exemplars.pt`` (with every document's labels, source,
caption and ``doc_ref``: its dataset, revision and row identifiers, to link it rather than host
it), and the label means beside it. A source that fails or stalls stops the run before the forward passes, since a
smaller pool changes every statistic here; ``--partial`` goes on without it.

    python scripts/pipeline/media/activations.py --device cuda [--scale 1.0] [--modalities audio,image] [--partial]
"""
import argparse
import gc
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from relp.adapters import decoder_stack

from neuron_lens import device as dev_util
from neuron_lens.data.catalog import TOP
from neuron_lens.data.media import processed, slot_token
from neuron_lens.data.media_sets import SHORT, audio_collection, image_collection
from neuron_lens.data.stats import average_ranks
from neuron_lens.paths import DATA

MODEL = os.environ.get("NEURON_LENS_MODEL", "google/gemma-4-12B")


def _read_exact(fh, mv: memoryview, offset: int) -> None:
    fh.seek(offset)
    pos, total = 0, len(mv)
    while pos < total:
        r = fh.readinto(mv[pos:])
        if not r:
            raise EOFError(f"unexpected EOF at {offset + pos}/{offset + total}")
        pos += r


def _write_exact(fh, mv: memoryview, offset: int) -> None:
    fh.seek(offset)
    pos, total = 0, len(mv)
    while pos < total:
        w = fh.write(mv[pos:])
        if not w:
            raise OSError(f"short write at {offset + pos}/{offset + total}")
        pos += w


class ChunkStore:
    """Chunk-major sequential fp16 slab on disk: chunk ``[c0, c1)`` of width ``k`` occupies one
    contiguous ``[n, k]`` block at byte offset ``n * c0 * 2``, eliminating strided full-file sweeps.
    Writes are buffered in RAM (``flush_docs`` rows) before flushing contiguous multi-MB blocks."""

    def __init__(self, path: Path, n: int, F: int, chunk: int, flush_docs: int = 256, on_flush=None):
        self.path = Path(path)
        self.n = int(n)
        self.F = int(F)
        self.chunk = int(chunk)
        self.chunks = [(c0, min(self.F, c0 + self.chunk)) for c0 in range(0, self.F, self.chunk)]
        self.flush_docs = max(1, min(self.n, int(flush_docs))) if self.n > 0 else 1
        self._on_flush = on_flush
        self._fh = open(self.path, "w+b", buffering=0)
        os.ftruncate(self._fh.fileno(), self.n * self.F * 2)
        self._stage: np.ndarray | None = np.empty((self.flush_docs, self.F), dtype=np.float16)
        self._buf_len = 0
        self._written = 0

    def append(self, rows: torch.Tensor) -> None:
        arr = rows.half().cpu().numpy() if isinstance(rows, torch.Tensor) else np.asarray(rows, dtype=np.float16)
        pos, total = 0, arr.shape[0]
        while pos < total:
            take = min(total - pos, self.flush_docs - self._buf_len)
            self._stage[self._buf_len:self._buf_len + take] = arr[pos:pos + take]
            self._buf_len += take
            pos += take
            if self._buf_len == self.flush_docs:
                self.flush()

    def flush(self) -> None:
        if self._buf_len == 0 or self._stage is None:
            return
        m = self._buf_len
        if self._on_flush is not None:
            self._on_flush(torch.from_numpy(self._stage[:m]), self._written)
        for c0, c1 in self.chunks:
            k = c1 - c0
            block = np.ascontiguousarray(self._stage[:m, c0:c1])
            off = (self.n * c0 + self._written * k) * 2
            _write_exact(self._fh, memoryview(block.view(np.uint8).ravel()), off)
        self._written += m
        self._buf_len = 0

    def finish_writes(self) -> None:
        self.flush()
        self._stage = None

    def read_chunk(self, c0: int, c1: int, out: torch.Tensor | None = None) -> torch.Tensor:
        k = c1 - c0
        buf = torch.empty((self.n, k), dtype=torch.float16) if out is None else out.view(-1)[:self.n * k].view(self.n, k)
        off = self.n * c0 * 2
        mv = memoryview(buf.numpy().view(np.uint8).ravel())
        _read_exact(self._fh, mv, off)
        if hasattr(os, "posix_fadvise") and len(mv):
            try:
                os.posix_fadvise(self._fh.fileno(), off, len(mv), os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        return buf

    def close(self, unlink: bool = True) -> None:
        self._stage = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if unlink:
            self.path.unlink(missing_ok=True)


class TopDocsTracker:
    """Streaming top-``k`` document tracker for both poles of the ``mean`` statistic during the
    forward pass, eliminating a separate post-pass sweep over disk."""

    def __init__(self, F: int, k: int):
        self.F = int(F)
        self.k = int(k)
        self.vals = {1: torch.full((self.F, self.k), float("-inf"), dtype=torch.float16),
                     -1: torch.full((self.F, self.k), float("-inf"), dtype=torch.float16)}
        self.idxs = {1: torch.full((self.F, self.k), -1, dtype=torch.int32),
                     -1: torch.full((self.F, self.k), -1, dtype=torch.int32)}

    def update(self, block_fp16: torch.Tensor, start_doc: int, dev: str | torch.device, chunk: int = 8192) -> None:
        m = block_fp16.shape[0]
        if m == 0:
            return
        doc_ids_base = torch.arange(start_doc, start_doc + m, dtype=torch.int32, device=dev)[:, None]
        for c0 in range(0, self.F, chunk):
            c1 = min(self.F, c0 + chunk)
            w = c1 - c0
            B = block_fp16[:, c0:c1].to(dev, dtype=torch.float32)
            d_ids = doc_ids_base.expand(m, w)
            for p in (1, -1):
                cand_v = torch.cat([self.vals[p][c0:c1].to(dev, dtype=torch.float32).T, p * B], dim=0)
                cand_i = torch.cat([self.idxs[p][c0:c1].to(dev).T, d_ids], dim=0)
                tv, pos = cand_v.topk(self.k, dim=0)
                ti = cand_i.gather(0, pos)
                self.vals[p][c0:c1] = tv.T.half().cpu()
                self.idxs[p][c0:c1] = ti.T.cpu()

    def finalize(self, L: int, f: int) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        return {p: ((p * self.vals[p]).reshape(L, f, self.k), self.idxs[p].reshape(L, f, self.k))
                for p in (1, -1)}


def auroc_rows(acts, pos):
    """Per column: tie-aware AUROC of ``acts`` ([docs, k]) for ``pos`` ([docs, k] bool) against the rest."""
    ranks = average_ranks(acts.T.contiguous()).T  # [docs, k] fp64 midranks (invariant to doc/source ordering on ties)
    n1 = pos.sum(0).double()
    n0 = pos.shape[0] - n1
    denom = n1 * n0
    out = ((ranks * pos).sum(0) - n1 * (n1 + 1) / 2) / denom.clamp_min(1)
    return out.masked_fill(denom == 0, float("nan"))


def compute_stats(
    stores: dict[str, ChunkStore],
    member: torch.Tensor,
    member_null: torch.Tensor,
    L: int,
    f: int,
    min_docs: int,
    top_labels: int,
    chunk: int,
    dev: str | torch.device,
    modality: str = "",
    log: bool = True,
) -> dict[str, dict[int, dict]]:
    """Compute per-stat selectivity, split-half stability, null thresholds and held-out AUROC.
    Hoists label matrices to ``dev`` once, reads each chunk sequentially, and reuses ``M_even.T @ A_even +
    M_odd.T @ A_odd`` for both ``z`` and ``lmean`` without duplicate GEMMs."""
    n = member.shape[0]
    F = L * f
    ok_dev = (member.sum(0) >= min_docs).to(dev)
    not_ok_col = ~ok_dev[:, None]
    # Hoist label incidence matrices and counts to dev ONCE across all stats and neuron chunks.
    M_even_t = member[0::2].T.contiguous().to(dev, dtype=torch.float32)
    M_odd_t = member[1::2].T.contiguous().to(dev, dtype=torch.float32)
    M_null_t = member_null.T.contiguous().to(dev, dtype=torch.float32)
    member_odd_dev = member[1::2].to(dev)
    m_even_cnt = M_even_t.sum(1).clamp_min(1)[:, None]
    m_odd_cnt = M_odd_t.sum(1).clamp_min(1)[:, None]
    m_all_cnt = (M_even_t.sum(1) + M_odd_t.sum(1)).clamp_min(1)[:, None]
    m_null_cnt = M_null_t.sum(1).clamp_min(1)[:, None]
    read_buf = torch.empty((n, min(chunk, F)), dtype=torch.float16)

    stats_out: dict[str, dict[int, dict]] = {}
    for s in ("mean", "max", "min"):
        poles = {"mean": (1, -1), "max": (1,), "min": (-1,)}[s]
        res = {p: {"labels": [], "z": [], "mean": [], "stable": [], "sig": [], "null_top": [], "auroc_heldout": []} for p in poles}
        store = stores[s]
        for c0 in range(0, F, chunk):
            c1 = min(F, c0 + chunk)
            A = store.read_chunk(c0, c1, out=read_buf).to(dev, dtype=torch.float32)  # [n, k]
            mu, sd = A.mean(0), A.std(0).clamp_min(1e-6)
            A_even, A_odd = A[0::2], A[1::2]
            s_even = M_even_t @ A_even
            s_odd = M_odd_t @ A_odd
            s_all = s_even + s_odd  # == M.T @ A without running a separate full GEMM
            s_null = M_null_t @ A
            lmean = s_all / m_all_cnt
            z = ((lmean - mu) / sd).masked_fill(not_ok_col, float("nan"))  # [labels, k]
            zn = ((s_null / m_null_cnt - mu) / sd).masked_fill(not_ok_col, float("nan"))
            ze = ((s_even / m_even_cnt - mu) / sd).masked_fill(not_ok_col, float("nan"))
            zo = ((s_odd / m_odd_cnt - mu) / sd).masked_fill(not_ok_col, float("nan"))
            for p in poles:
                tz, tl = (p * z).nan_to_num(float("-inf")).topk(top_labels, dim=0)
                e5 = (p * ze).nan_to_num(float("-inf")).topk(5, dim=0).indices
                o5 = (p * zo).nan_to_num(float("-inf")).topk(5, dim=0).indices
                r = res[p]
                r["labels"].append(tl.T.short().cpu())
                r["z"].append((p * tz).T.half().cpu())
                r["mean"].append(lmean.gather(0, tl).T.half().cpu())
                r["stable"].append(((e5 == tl[0]).any(0) & (o5 == tl[0]).any(0)).cpu())
                r["null_top"].append((p * zn).nan_to_num(float("-inf")).amax(0).cpu())
                r["sig"].append(tz[0].cpu())  # thresholded below, per layer
                if s == "mean":  # held out: label chosen on even documents, scored on odd ones
                    top_e = (p * ze).nan_to_num(float("-inf")).argmax(0)  # [k]
                    au_parts = []
                    for j0 in range(0, A_odd.shape[1], 2048):
                        j1 = min(j0 + 2048, A_odd.shape[1])
                        pos = member_odd_dev[:, top_e[j0:j1]]  # [n_odd, <=2048]
                        au_parts.append(auroc_rows(p * A_odd[:, j0:j1], pos).float().cpu())
                    r["auroc_heldout"].append(torch.cat(au_parts, 0))
        for p, r in res.items():
            cat = {k: torch.cat(v, 0) for k, v in r.items() if v}
            top_z = cat["sig"].reshape(L, f)
            null_top = cat["null_top"].reshape(L, f)
            thresh = torch.nanquantile(null_top.float(), 0.99, dim=1)  # per layer
            sig = top_z > thresh[:, None]
            entry = {"labels": cat["labels"].reshape(L, f, -1), "z": cat["z"].reshape(L, f, -1),
                     "mean": cat["mean"].reshape(L, f, -1), "stable": cat["stable"].reshape(L, f),
                     "sig": sig, "null_threshold": thresh}
            if "auroc_heldout" in cat:
                au = cat["auroc_heldout"].reshape(L, f)
                entry["auroc_heldout"] = au.half()
            if log:
                line = (f"{modality} {s} {'+' if p > 0 else '-'}: top label above the shuffled-label 99th pct for "
                        f"{sig.float().mean():.0%}, replicates in both halves for {entry['stable'].float().mean():.0%}")
                if "auroc_heldout" in entry:
                    line += f", held-out AUROC median {au.nanmedian():.2f}"
                print(line + "; by band " + " ".join(
                    f"L{a}-{b} {sig[a:b + 1].float().mean():.0%}/{entry['stable'][a:b + 1].float().mean():.0%}"
                    for a, b in ((0, 11), (12, 23), (24, 35), (36, 47)) if a < L), flush=True)
            stats_out.setdefault(s, {})[p] = entry
        store.close(unlink=True)
    del M_even_t, M_odd_t, M_null_t, member_odd_dev, read_buf
    return stats_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=dev_util.default())
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies every source's item count")
    ap.add_argument("--top-labels", type=int, default=TOP)
    ap.add_argument("--top-docs", type=int, default=TOP)
    ap.add_argument("--min-docs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=16, help="threads preparing each batch's documents")
    ap.add_argument("--modalities", default="audio,image")
    ap.add_argument("--out", help="output folder (default data/catalog/<model>/media)")
    ap.add_argument("--wait-free-gb", type=float, default=0, help="before the forward passes, wait until the GPU has this much free")
    ap.add_argument("--chunk", type=int, default=8192, help="MLP neurons per GPU chunk in the statistics")
    ap.add_argument("--partial", action="store_true", help="go on when a source failed or stalled")
    args = ap.parse_args()
    dev = args.device
    dev_util.enable_tf32(dev)
    lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev).eval().requires_grad_(False)
    model = decoder_stack(lm)
    proc = AutoProcessor.from_pretrained(MODEL)
    L, f = len(model.layers), model.layers[0].mlp.down_proj.weight.shape[1]
    F = L * f
    out_dir = Path(args.out) if args.out else DATA / "catalog" / MODEL.split("/")[-1].lower() / "media"
    out_dir.mkdir(parents=True, exist_ok=True)
    buf, mask = {}, {}

    def hook(i):
        def f_(_m, a):
            m = mask["m"]
            x = a[0].float()
            buf[i] = ((x * m[..., None]).sum(1) / m.sum(1, keepdim=True),
                      x.masked_fill(m[..., None] == 0, float("-inf")).amax(1),
                      x.masked_fill(m[..., None] == 0, float("inf")).amin(1))
        return model.layers[i].mlp.down_proj.register_forward_pre_hook(f_)
    hooks = [hook(i) for i in range(L)]
    try:
        modalities = [m for m in args.modalities.split(",") if m]
        with ThreadPoolExecutor(args.workers) as pool:  # the processors are CPU work the GPU would wait for
            for mi, modality in enumerate(modalities):
                t1 = time.perf_counter()
                SHORT.clear()
                docs_all = (image_collection if modality == "image" else audio_collection)(args.scale)
                if SHORT and not args.partial:
                    sys.exit(f"{modality}: sources missing from the pool (--partial to go on without them):\n" + "\n".join(SHORT))
                items = [d[0] for d in docs_all]
                labels = [d[1] for d in docs_all]
                doc_caption = [d[2] for d in docs_all]
                doc_source = [d[3] for d in docs_all]
                doc_ref = [d[4] if len(d) > 4 else None for d in docs_all]
                del docs_all  # keep only lightweight metadata; items is now the sole owner of raw media
                n = len(items)
                names = sorted({x for ls in labels for x in ls})
                idx = {x: j for j, x in enumerate(names)}
                member = torch.zeros(n, len(names), dtype=torch.bool)
                for d, ls in enumerate(labels):
                    member[d, [idx[x] for x in ls]] = True
                perm = torch.from_numpy(np.random.default_rng(1).permutation(n))
                member_null = member[perm]  # document d gets document perm[d]'s labels
                print(f"{modality}: {n} documents, {len(names)} labels [{time.perf_counter() - t1:.0f}s load]", flush=True)
                stats = ("mean", "max", "min")
                chunk = args.chunk  # neurons per GPU chunk
                flush_docs = max(1, min(n, 256, (1 << 30) // max(1, len(stats) * F * 2)))
                top_tracker = TopDocsTracker(F, args.top_docs)
                tmp = tempfile.TemporaryDirectory(prefix=f".{modality}_acts_", dir=out_dir)
                stores: dict[str, ChunkStore] = {}
                try:
                    stores = {
                        s: ChunkStore(
                            Path(tmp.name) / f"{s}.fp16",
                            n,
                            F,
                            chunk,
                            flush_docs=flush_docs,
                            on_flush=(lambda blk, r0: top_tracker.update(blk, r0, dev, chunk)) if s == "mean" else None,
                        )
                        for s in stats
                    }
                    sid = slot_token(proc, modality)
                    while args.wait_free_gb and torch.device(dev).type == "cuda" and torch.cuda.mem_get_info(dev)[0] / 2 ** 30 < args.wait_free_gb:  # a shared GPU
                        time.sleep(15)
                    for start in range(0, n, args.batch):
                        end = min(n, start + args.batch)
                        batch_items = items[start:end]
                        items[start:end] = [None] * len(batch_items)  # release raw media progressively
                        batch = list(pool.map(lambda x: processed(proc, modality, x), batch_items))
                        del batch_items
                        inp = {key: torch.cat([d[key] for d in batch]).to(dev) for key in batch[0]}
                        del batch
                        inp = {key: v.to(torch.bfloat16) if v.is_floating_point() else v for key, v in inp.items()}
                        mask["m"] = (inp["input_ids"] == sid).float()
                        with torch.no_grad():
                            lm.model(**inp, use_cache=False)
                        B = inp["input_ids"].shape[0]
                        for j, s in enumerate(stats):
                            stores[s].append(torch.cat([buf[i][j] for i in range(L)], 1))
                        buf.clear()
                        if start // args.batch % 100 == 0:
                            print(f"  {start + B}/{n} [{time.perf_counter() - t1:.0f}s]", flush=True)
                    # Free raw media pool and staging RAM before running the statistics pass; on the last
                    # modality also free the 24.5 GiB model from VRAM so compute_stats runs with full headroom.
                    del items
                    for store in stores.values():
                        store.finish_writes()
                    if mi == len(modalities) - 1:
                        for h in hooks:
                            h.remove()
                        hooks.clear()
                        del lm, model
                        dev_util.empty_cache(dev)
                    gc.collect()
                    out = {"model": MODEL, "modality": modality, "labels": names, "label_docs": member.sum(0).tolist(),
                           "doc_labels": labels, "doc_source": doc_source, "doc_caption": doc_caption,
                           "doc_ref": doc_ref, "min_docs": args.min_docs, "layers": L, "neurons": f}
                    out.update(compute_stats(stores, member, member_null, L, f, args.min_docs, args.top_labels, chunk, dev, modality))
                    out["top_docs"] = top_tracker.finalize(L, f)
                    torch.save(out, out_dir / f"{modality}_exemplars.pt")
                    print(f"{modality}: wrote {out_dir / f'{modality}_exemplars.pt'} [{time.perf_counter() - t1:.0f}s]", flush=True)
                finally:
                    for store in stores.values():
                        store.close(unlink=True)
                    tmp.cleanup()
    finally:
        for h in hooks:
            h.remove()


if __name__ == "__main__":
    main()
    # Streamed datasets leave pyarrow threads that hang interpreter shutdown (as 05_act_corpus.py).
    sys.stdout.flush()
    os._exit(0)
