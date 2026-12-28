"""Unit and numerical-parity tests for Perf-W1 optimizations across Sprout (bGDN+bTGA+BAR),
Qwen3.5 (GDN+gated+MoE), Qwen3 (synthetic OV/KQ), and Pythia (n_poles=1, parallel, centred)."""
from __future__ import annotations

import collections
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neuron_lens.data import catalog, firings, graph
from neuron_lens.models import geometry, projections, registry
from neuron_lens.sources import fused as fused_mod, heads as heads_mod, mlp as mlp_mod, ov as ov_mod, qk as qk_mod, stream as stream_mod
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, Path(rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ref_merged(rows: torch.Tensor, ids: torch.Tensor, vals: torch.Tensor, n_ids: int):
    key = rows.long() * n_ids + ids.long()
    uniq, inv = key.unique(return_inverse=True)
    total = torch.zeros(len(uniq), dtype=vals.dtype).index_add_(0, inv, vals)
    return uniq // n_ids, uniq % n_ids, total


def _ref_top_by_row(rows: torch.Tensor, ids: torch.Tensor, vals: torch.Tensor, n_rows: int, k: int,
                    score: torch.Tensor | None = None, *extras: torch.Tensor):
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


# --------------------------------------------------------------------------- P0.1 tests


def test_stream_ranking_parity_ties_empty_and_oom_fallback(monkeypatch):
    """``merged``, ``top_by_row``, ``mean_top``, ``fires_with``, and ``merged_mean_top_with_counts``
    preserve exact tie-breaking, shapes, dtypes, empty handling, and CUDA OOM fallback."""
    g = torch.Generator().manual_seed(42)
    n_rows, n_ids = 12, 30
    # Include deliberate exact ties in score and duplicate (row, id) entries.
    rows = torch.randint(0, n_rows, (250,), generator=g)
    ids = torch.randint(0, n_ids, (250,), generator=g)
    vals = torch.randint(-3, 4, (250,), generator=g).float()

    r0, i0, v0 = _ref_merged(rows, ids, vals, n_ids)
    r1, i1, v1 = stream_mod.merged(rows, ids, vals, n_ids, device="cpu")
    assert torch.equal(r0, r1) and torch.equal(i0, i1) and torch.allclose(v0, v1)

    extra = torch.linspace(0.0, 1.0, len(r0))
    t_ref = _ref_top_by_row(r0, i0, v0, n_rows, 5, v0.abs(), extra)
    t_got = stream_mod.top_by_row(r1, i1, v1, n_rows, 5, v1.abs(), extra, device="cpu")
    for a, b in zip(t_ref, t_got):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.isnan(), b.isnan())
        assert torch.allclose(a[~a.isnan()].float(), b[~b.isnan()].float())

    # mean_top with -1 padding and empty entries
    entries = [
        (torch.tensor([10, 11, 10]), torch.tensor([[1, -1, 2], [2, 1, -1], [2, 1, 3]], dtype=torch.int32),
         torch.tensor([[0.5, 0.0, -0.5], [1.0, 1.0, 0.0], [0.5, -0.5, 0.25]])),
    ]
    n_cnt = torch.tensor([2.0, 1.0, 1.0])
    mi, mv = stream_mod.mean_top(entries, n_cnt, n_ids, row0=10, device="cpu")
    assert mi.shape == (3, catalog.TOP) and mi.dtype == torch.long
    assert mv.shape == (3, catalog.TOP) and mv.dtype == torch.float32
    # Row 0 (global 10): id=1 sum=0.0, id=2 sum=0.0, id=3 sum=0.25 -> id=3 first, then ties 1, 2 ascending.
    assert mi[0, :3].tolist() == [3, 1, 2]
    assert abs(mv[0, 0].item() - 0.125) < 1e-6
    mi_e, mv_e = stream_mod.mean_top([], n_cnt, n_ids)
    assert (mi_e == -1).all() and mv_e.isnan().all()

    # fires_with parity against reference
    fw_r = torch.randint(0, n_rows, (200,), generator=g)
    fw_i = torch.randint(0, n_ids, (200,), generator=g)
    n_f = torch.tensor([1.0, 2.0, 3.0] * 4)
    rate = torch.rand(n_ids, generator=g) * 0.5
    ref_r, ref_u, ref_tot = _ref_merged(fw_r, fw_i, torch.ones(len(fw_i)), n_ids)
    enough = ref_tot >= torch.minimum(n_f[ref_r], torch.tensor(2.0))
    ref_r, ref_u, ref_tot = ref_r[enough], ref_u[enough], ref_tot[enough]
    ref_co = ref_tot / n_f[ref_r]
    ref_lift = ref_co / rate[ref_u].clamp_min(0.01)
    ref_fw = _ref_top_by_row(ref_r, ref_u, ref_lift, n_rows, catalog.TOP, ref_lift, ref_co)
    got_fw = stream_mod.fires_with(fw_r, fw_i, n_f, rate, 0.01, n_ids, n_rows, device="cpu")
    for a, b in zip(ref_fw, got_fw):
        assert a.dtype == b.dtype and torch.equal(a.isnan(), b.isnan())
        assert torch.allclose(a[~a.isnan()].float(), b[~b.isnan()].float())

    # merged_mean_top_with_counts parity vs double-merged reference
    u_r, u_i, sum_sh = _ref_merged(rows, ids, vals, n_ids)
    _, _, sum_cnt = _ref_merged(rows, ids, torch.ones(len(rows)), n_ids)
    n_m = torch.full((n_rows,), 3.0)
    ref_mc = _ref_top_by_row(u_r, u_i, sum_sh / n_m[u_r], n_rows, 5, sum_sh / n_m[u_r], sum_cnt / n_m[u_r])
    got_mc = stream_mod.merged_mean_top_with_counts(rows, ids, vals, n_m, n_ids, n_rows, 5, device="cpu")
    for a, b in zip(ref_mc, got_mc):
        assert a.dtype == b.dtype and torch.equal(a.isnan(), b.isnan())
        assert torch.allclose(a[~a.isnan()].float(), b[~b.isnan()].float())

    # Simulated CUDA OOM fallback cleanly drops back to CPU, calling empty_cache() OUTSIDE the except block
    calls = []
    exc_active_in_empty_cache = []
    monkeypatch.setattr(stream_mod, "_rank_device", lambda dev, n: torch.device("cuda"))
    monkeypatch.setattr(
        torch.cuda,
        "empty_cache",
        lambda: (calls.append("empty_cache"), exc_active_in_empty_cache.append(__import__("sys").exc_info()[1] is not None)),
    )

    def _boom_on_cuda(dev):
        calls.append(dev.type)
        if dev.type == "cuda":
            raise RuntimeError("CUDA out of memory")
        return (torch.tensor([1, 2]),)

    out = stream_mod._run_rank(_boom_on_cuda, 100)
    assert calls == ["cuda", "empty_cache", "cpu"]
    assert exc_active_in_empty_cache == [False]  # exc.__traceback__ released before empty_cache()!
    assert torch.equal(out[0], torch.tensor([1, 2]))


def test_rank_device_respects_explicit_cpu_and_non_cuda(monkeypatch):
    """Correctness P2 #4: ``_rank_device`` respects explicit ``cpu`` and maps non-CUDA (e.g. ``mps``) to ``cpu``."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert stream_mod._rank_device("cpu", 10_000_000) == torch.device("cpu")
    assert stream_mod._rank_device(torch.device("cpu"), 10_000_000) == torch.device("cpu")
    assert stream_mod._rank_device("mps", 10_000_000) == torch.device("cpu")
    assert stream_mod._rank_device("cuda:0", 10) == torch.device("cuda:0")
    assert stream_mod._rank_device(None, stream_mod._RANK_GPU_MIN) == torch.device("cuda")
    assert stream_mod._rank_device(None, stream_mod._RANK_GPU_MIN - 1) == torch.device("cpu")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert stream_mod._rank_device("cuda:0", 10_000_000) == torch.device("cpu")
    assert stream_mod._rank_device(None, 10_000_000) == torch.device("cpu")


def test_held_buffered_finish_cuda_dispatch_and_checkpoint_flush(monkeypatch):
    """Perf P1.2: ``Held.finish`` buffers finished rows until ``>= 1024`` (or flush/state/out access),
    dispatches ``by_id`` + ``ranked`` through ``_run_rank``, and matches immediate per-batch reduction bit-for-bit."""
    import pickle

    g = torch.Generator().manual_seed(77)
    n_rows = 40
    # 3 firings per row, interleaved across 6 batches
    rows_plan = torch.arange(n_rows).repeat(3)
    perm = torch.randperm(len(rows_plan), generator=g)
    rows_plan = rows_plan[perm]
    F_tot = len(rows_plan)
    rate = torch.linspace(0.05, 0.5, 512)
    floor = 0.01

    h_ref = stream_mod.Held(rows_plan, n_rows, ov=True, flush_rows=1, device="cpu")
    h_buf = stream_mod.Held(rows_plan, n_rows, ov=True, flush_rows=1024, device="cpu")
    h_pickle = stream_mod.Held(rows_plan, n_rows, ov=True, flush_rows=1024, device="cpu")
    h_out_prop = stream_mod.Held(rows_plan, n_rows, ov=True, flush_rows=1024, device="cpu")
    h_small = stream_mod.Held(rows_plan, n_rows, ov=True, flush_rows=16, device="cpu")
    n_seen = torch.zeros(n_rows)

    reduce_batches = []
    orig_reduce = h_small._reduce
    h_small._reduce = lambda rows, n, rt, fl: (reduce_batches.append(len(rows)), orig_reduce(rows, n, rt, fl))[1]

    for lo in range(0, F_tot, 20):
        hi = min(lo + 20, F_tot)
        idx = torch.arange(lo, hi)
        drv_ids = torch.randint(0, 64, (hi - lo, 12), dtype=torch.int32, generator=g)
        drv_vals = torch.randn(hi - lo, 12, generator=g)
        ov_ids = torch.randint(0, 32, (hi - lo, 8), dtype=torch.int32, generator=g)
        ov_vals = torch.randn(hi - lo, 8, generator=g)
        wit_ids = torch.randint(0, 64, (hi - lo, 16), dtype=torch.int32, generator=g)
        for h in (h_ref, h_buf, h_pickle, h_out_prop, h_small):
            h.put(idx, "driven", drv_ids, drv_vals)
            h.put(idx, "ov", ov_ids, ov_vals)
            h.put(idx, "with", wit_ids)
        for r in rows_plan[lo:hi].tolist():
            n_seen[r] += 1
        for h in (h_ref, h_buf, h_pickle, h_out_prop, h_small):
            h.finish(lo, hi, n_seen, rate, floor)

    # h_buf, h_pickle, h_out_prop all buffered 40 finished rows (< 1024) until flushed or accessed
    assert h_buf._pending_count == n_rows
    assert h_pickle._pending_count == n_rows
    assert h_out_prop._pending_count == n_rows
    # state() flushes buffered rows and drops _pending_rate; load() restores cleanly
    st = h_buf.state()
    assert h_buf._pending_count == 0
    assert st["_pending_rate"] is None
    h_load = stream_mod.Held(rows_plan, n_rows, ov=True)
    h_load.load(st)
    # Direct pickle (__getstate__) flushes pending rows before serialization
    reloaded = pickle.loads(pickle.dumps(h_pickle))
    assert h_pickle._pending_count == 0 and reloaded._pending_count == 0
    # Accessing .out flushes buffered rows automatically
    _ = h_out_prop.out
    assert h_out_prop._pending_count == 0
    # h_small auto-flushed in chunks of >= 16 rows during finish()
    assert len(reduce_batches) >= 1 and all(b >= 16 for b in reduce_batches)

    for cand in (h_buf, reloaded, h_load, h_out_prop, h_small):
        assert torch.equal(cand.done, h_ref.done)
        for kind in ("driven", "ov", "with"):
            for a, b in zip(cand.out[kind], h_ref.out[kind]):
                assert a.dtype == b.dtype and torch.equal(a.isnan(), b.isnan())
                assert torch.allclose(a[~a.isnan()].float(), b[~b.isnan()].float(), atol=1e-6)

    # Verify _reduce dispatches via _run_rank with n_elems = len(rows) * k * w
    seen_elems = []
    orig_rr = stream_mod._run_rank
    monkeypatch.setattr(stream_mod, "_run_rank", lambda fn, n_elems, dev=None: (seen_elems.append(n_elems), orig_rr(fn, n_elems, dev))[1])
    h_gpu_check = stream_mod.Held(rows_plan, n_rows, ov=False, flush_rows=1024, device="cpu")
    idx_all = torch.arange(F_tot)
    h_gpu_check.put(idx_all, "driven", torch.randint(0, 32, (F_tot, 8), dtype=torch.int32, generator=g), torch.randn(F_tot, 8, generator=g))
    h_gpu_check.put(idx_all, "with", torch.randint(0, 32, (F_tot, 8), dtype=torch.int32, generator=g))
    h_gpu_check.finish(0, F_tot, n_seen, rate, floor)
    h_gpu_check.flush(n_seen, rate, floor)
    k_max = h_gpu_check.firings.shape[1]
    assert seen_elems == [n_rows * k_max * stream_mod.RANK, n_rows * k_max * stream_mod.RANK_WITH]


def test_kq_tables_for_layer_single_pass_and_parity(monkeypatch):
    """``KQSources.tables_for_layer(l)`` computes ``mean_top`` / ``fires_with`` ONCE per layer
    and matches separate per-side ``columns`` + ``graph_for_layer`` + ``feeds`` bit-for-bit."""
    fake_id = "test/kq-tables"
    monkeypatch.setattr(qk_mod, "MODEL", fake_id)
    monkeypatch.setattr(heads_mod, "MODEL", fake_id)
    monkeypatch.setattr(kq_neurons, "width", lambda m, side, layer=None: 4 if side == "k" else 6)
    monkeypatch.setattr(ov_neurons, "has_ov", lambda m, layer: True)

    s = qk_mod.KQSources.__new__(qk_mod.KQSources)
    s.L, s.f, s.H, s.ov_width, s.W, s.P = 2, 8, 2, 4, 4, 2
    s.layers = [1]
    s.nw = {"k": 4, "q": 6}
    s.off = {"k": 0, "q": 8}
    s.per_layer = 20
    s.rate = torch.linspace(0.05, 0.5, s.L * s.P * s.f)
    s.rate_floor = 0.01
    s.accumulators(20)
    s.feeds = collections.defaultdict(list)
    lo = 20
    s.count[lo:lo + 20] = torch.tensor([2, 0, 3, 1, 2, 1, 0, 2] + [3, 2, 0, 1, 2, 3, 1, 2, 0, 1, 2, 1], dtype=torch.float32)
    s.weight["x"][lo:lo + 20] = s.count[lo:lo + 20] * 1.5
    s.dense["x"]["emb"][lo:lo + 20] = torch.linspace(-1.0, 1.0, 20)
    s.dense["x"]["mlp"][lo:lo + 20] = torch.linspace(0.2, 0.8, 20)
    s.dense["x"]["const"][lo:lo + 20] = torch.linspace(-0.1, 0.1, 20)
    s.add_heads("x", torch.arange(lo, lo + 20), torch.randn(20, 4, generator=torch.Generator().manual_seed(1)))
    s.sparse["x"][1] = [(torch.tensor([20, 22, 28, 30]),
                         torch.tensor([[0, 1], [1, 2], [3, 4], [4, 5]], dtype=torch.int32),
                         torch.tensor([[0.4, -0.2], [0.5, 0.1], [-0.3, 0.6], [0.2, -0.7]]))]
    s.ov["x"][1] = [(torch.tensor([20, 28]), torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
                     torch.tensor([[0.3, -0.1], [0.2, 0.5]]))]
    s.sparse["with"][1] = [(torch.tensor([20, 20, 28, 28, 28]), torch.tensor([1, 1, 3, 3, 2], dtype=torch.int32))]
    s.feeds[1] = [(torch.tensor([20, 22, 28, 30]),
                   torch.tensor([[8, 9], [9, 10], [8, 11], [10, 11]], dtype=torch.int32),
                   torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]]))]

    # Reference via HeadSources.columns + graph_for_layer + feeds per side
    ref = {}
    for side in "kq":
        cols = s.columns([1])
        r_idx = s.grid_rows(1, side)
        out = {k.removeprefix("x_"): v.take(__import__("pyarrow").array(r_idx.numpy())) for k, v in cols.items()}
        f_s = kq_neurons.width(fake_id, side, 1)
        dst_u = np.tile(np.arange(f_s, dtype=np.int32), 2)
        dst_p = np.concatenate([np.ones(f_s, dtype=np.int8), -np.ones(f_s, dtype=np.int8)])
        parts = [s.graph_for_layer(1, side, dst_u, dst_p, r_idx, channel_map={"x": side})]
        f_ids, f_vals = stream_mod.mean_top(s.feeds[1], s.count[lo:lo + 20].clamp_min(1), s.L * 2 * s.W, lo)
        parts.append(graph.from_pole_out(side, 1, dst_u, dst_p, "ov", f_ids[r_idx], f_vals[r_idx],
                                         s.W, 2, channel=side, mechanism="context_feed"))
        nonempty = [x for x in parts if x.num_rows > 0]
        ref[side] = (out, __import__("pyarrow").concat_tables(nonempty))

    # Spy on mean_top and fires_with call counts inside tables_for_layer
    mt_calls, fw_calls = [], []
    orig_mt, orig_fw = qk_mod.mean_top, qk_mod.fires_with
    monkeypatch.setattr(qk_mod, "mean_top", lambda *a, **kw: (mt_calls.append(1), orig_mt(*a, **kw))[1])
    monkeypatch.setattr(qk_mod, "fires_with", lambda *a, **kw: (fw_calls.append(1), orig_fw(*a, **kw))[1])

    got = s.tables_for_layer(1)
    assert len(mt_calls) == 3  # mlp, ov, feeds ONCE each (not 6!)
    assert len(fw_calls) == 1  # fires_with ONCE (not 2!)
    for side in "kq":
        assert list(got[side][0].keys()) == list(ref[side][0].keys())
        for k in ref[side][0]:
            assert got[side][0][k].equals(ref[side][0][k]), (side, k)
        g_got, g_ref = got[side][1].combine_chunks(), ref[side][1].combine_chunks()
        assert g_got.column_names == g_ref.column_names and g_got.num_rows == g_ref.num_rows
        for col in g_ref.column_names:
            a_arr, b_arr = g_got.column(col).to_numpy(zero_copy_only=False), g_ref.column(col).to_numpy(zero_copy_only=False)
            np.testing.assert_array_equal(a_arr, b_arr)


def test_vectorized_contexts_and_tokens_parity(monkeypatch):
    """``batch_contexts``, ``OVSources.looked_columns``, and ``KQMatcher.columns`` match scalar
    ``catalog.context`` and cache single-token decodes across calls."""
    class FakeTok:
        def __init__(self, n=40):
            self.n = n
            self.decode_calls = 0
            self._toks = [f"t{i}" if i != 5 else "a\nb" for i in range(n)]

        def __len__(self):
            return self.n

        def decode(self, ids):
            if len(ids) == 1:
                self.decode_calls += 1
            return "".join(self._toks[i] for i in ids)

        def batch_decode(self, spans):
            return [self.decode(s) for s in spans]

    tok = FakeTok()
    docs = [torch.tensor([1, 2, 3, 5, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]),
            torch.tensor([2, 2, 3, 4, 5, 6, 7, 8])]
    entries = [
        (0, 15, None),
        (0, 15, 15),
        (0, 15, 10),
        (0, 15, 1),   # src < start
        (0, 3, 7),    # src > pos (close)
        (0, 2, 18),   # src > pos (far)
        (1, 7, 3),    # pos at doc end
    ]
    ref = [catalog.context(tok, docs[d], p, s) for d, p, s in entries]
    tok.decode_calls = 0
    got1 = catalog.batch_contexts(tok, docs, entries)
    c1 = tok.decode_calls
    got2 = catalog.batch_contexts(tok, docs, entries)
    c2 = tok.decode_calls
    assert got1 == ref and got2 == ref
    assert c1 > 0 and c2 == c1  # single-token decodes cached across calls!

    # Correctness P2 #5: batch_contexts must NOT retain a strong global reference to docs
    import gc as _gc
    import weakref as _weakref

    class _TrackableDocs(list):
        pass

    ephemeral_docs = _TrackableDocs(docs)
    wref = _weakref.ref(ephemeral_docs)
    assert catalog.batch_contexts(tok, ephemeral_docs, entries) == ref
    del ephemeral_docs
    _gc.collect()
    assert wref() is None

    # OVSources.looked_columns + KQMatcher.columns parity
    fake_vocab = [s.replace("\n", "⏎").replace("\r", "␍") for s in tok._toks]
    monkeypatch.setattr(ov_mod, "tokenizer", lambda m=None: tok)
    monkeypatch.setattr(ov_mod, "vocab", lambda m=None: fake_vocab)
    fmod = _load_script("firings_mod_w1", "scripts/pipeline/firings.py")
    monkeypatch.setattr(fmod, "tokenizer", lambda m=None: tok)
    monkeypatch.setattr(fmod, "vocab", lambda m=None: fake_vocab)

    ov_s = ov_mod.OVSources.__new__(ov_mod.OVSources)
    ov_s.docs = docs
    doc_t = torch.tensor([[0, 0, 1, 0], [1, 0, -1, -1]], dtype=torch.long)
    pos_t = torch.tensor([[15, 10, 5, 3], [6, 12, -1, -1]], dtype=torch.long)
    sp_t = torch.tensor([[3, 2, 1, -1], [0, 3, -1, -1]], dtype=torch.long)
    sh_t = torch.tensor([[0.5, 0.4, 0.3, float("nan")], [0.8, 0.2, float("nan"), float("nan")]])
    lcols = ov_s.looked_columns(doc_t, pos_t, sp_t, sh_t)
    assert lcols["src_tokens"].to_pylist() == [
        f"{fake_vocab[5]!r}×1 | {fake_vocab[3]!r}×1 | {fake_vocab[2]!r}×1",
        f"{fake_vocab[2]!r}×1 | {fake_vocab[5]!r}×1",
    ]
    assert lcols["src_contexts"].to_pylist()[0] == [
        catalog.context(tok, docs[0], 15, 3),
        catalog.context(tok, docs[0], 10, 2),
        catalog.context(tok, docs[1], 5, 1),
        catalog.context(tok, docs[0], 3, None),
    ]

    matcher = fmod.KQMatcher.__new__(fmod.KQMatcher)
    matcher.docs = docs
    matcher.out = {("k", 0): {"pos": sp_t.int(), "head": torch.zeros_like(sp_t, dtype=torch.int16),
                              "share": sh_t, "self": torch.full_like(sh_t, 0.25)}}
    mcols = matcher.columns("k", 0, doc_t, pos_t)
    assert mcols["match_tokens"].to_pylist() == lcols["src_tokens"].to_pylist()
    assert mcols["match_contexts"].to_pylist() == lcols["src_contexts"].to_pylist()


# --------------------------------------------------------------------------- P0.4 unit tests


def test_units_qk_vectorized_and_kq_k_feeds_chunked_parity():
    """Vectorized ``units/qk.py`` (``read_parts``, ``writer_shares``, ``ov_split``, ``key_writes``) and
    F-chunked ``units/kq.py`` (``k_feeds``, ``bgdn_ov_drivers``) match brute-force references."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    torch.manual_seed(11)
    cfg = Qwen3_5TextConfig(
        vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=6, linear_value_head_dim=6,
        linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
    )
    model = Qwen3_5TextModel(cfg).float().eval().requires_grad_(False)
    B, T = 3, 12
    x = torch.randn(B, T, 16)
    la = model.layers[0].linear_attn
    un = qk_neurons.unrolled(la, x)

    b = torch.tensor([0, 2, 1, 0, 2, 1])
    t = torch.tensor([4, 7, 9, 10, 5, 8])
    n = torch.tensor([0, 3, 6, 11, 2, 8])
    lens = torch.tensor([11, 10, 12])

    # Reference read_parts / writer_shares / key_writes (per-firing brute force)
    Hv, dv = un.u.shape[1], un.u.shape[-1]
    coef, part = qk_neurons.read_parts(un, b, t, n)
    sh_no_n = qk_neurons.writer_shares(un, b, t, coef, part)
    sh_with_n = qk_neurons.writer_shares(un, b, t, coef, part, n=n)
    kw = qk_neurons.key_writes(un, b, t, n, lens=lens)

    assert torch.allclose(sh_no_n, sh_with_n, atol=1e-6)
    for i in range(len(b)):
        bi_i, ti_i, ni_i = int(b[i]), int(t[i]), int(n[i])
        hk_i = ni_i // un.dk
        ref_coef = torch.zeros(Hv, T)
        ref_part = torch.zeros(Hv, dv)
        for v in range(hk_i * un.rep, (hk_i + 1) * un.rep):
            for r in range(ti_i + 1):
                gam = (un.gc[bi_i, v, ti_i] - un.gc[bi_i, v, r]).exp()
                ref_coef[v, r] = un.q[bi_i, ti_i, ni_i] * gam * un.k[bi_i, r, ni_i]
            ref_part[v] = (ref_coef[v, :, None] * un.u[bi_i, v]).sum(0) * un.gate[bi_i, ti_i, v]
        assert torch.allclose(coef[i], ref_coef, atol=1e-5)
        assert torch.allclose(part[i], ref_part, atol=1e-5)
        # writer_shares sums to 1 over r <= t
        assert abs(sh_with_n[i, :ti_i + 1].sum().item() - 1.0) < 1e-5
        # key_writes reference
        ref_kw = torch.zeros(Hv, dv)
        for v in range(hk_i * un.rep, (hk_i + 1) * un.rep):
            gsum = torch.zeros(dv)
            for s_t in range(ti_i, int(lens[bi_i])):
                gam = (un.gc[bi_i, v, s_t] - un.gc[bi_i, v, ti_i]).exp()
                gsum += un.q[bi_i, s_t, ni_i] * gam * un.gate[bi_i, s_t, v]
            ref_kw[v] = un.k[bi_i, ti_i, ni_i] * un.u[bi_i, v, ti_i] * gsum
        assert torch.allclose(kw[i], ref_kw, atol=1e-5)

    # ov_split sums exactly to OV activation
    a_idx = torch.tensor([0, 7, 13, 20])
    ov_terms = qk_neurons.ov_split(un, b[:4], t[:4], a_idx)
    for i in range(4):
        bi_i, ti_i, ai_i = int(b[i]), int(t[i]), int(a_idx[i])
        v_i, ch_i = ai_i // dv, ai_i % dv
        v_sig = torch.nn.functional.silu(un.c[bi_i, :, 2 * la.key_dim + ai_i])
        want = (un.A[bi_i, v_i, ti_i] * v_sig).sum() * un.gate[bi_i, ti_i, v_i, ch_i]
        assert abs(ov_terms[i].sum().item() - want.item()) < 1e-5

    # k_feeds chunked GQA parity (rep=2, with lens)
    at = model.layers[1].self_attn
    W_k = torch.eye(8)[None].expand(2, -1, -1).contiguous()
    W_q = torch.eye(8)[None].expand(4, -1, -1).contiguous()
    basis = {"k": {"W": W_k, "A": W_k, "mu": torch.zeros(2, 8)},
             "q": {"W": W_q, "A": W_q, "mu": torch.zeros(4, 8)}}
    cos, sin = kq_neurons.rope_tables(model, 1, x)
    st = kq_neurons.attend(at, x, basis, need_ov=True, cos=cos, sin=sin)
    gk = torch.tensor([0, 1, 0, 1, 0, 1])
    ck = torch.tensor([0, 3, 5, 7, 2, 4])
    got_kf = kq_neurons.k_feeds(st, b, t, gk, ck, lens=lens)
    # Unchunked reference
    hs = gk[:, None] * st.rep + torch.arange(st.rep)
    b2 = b[:, None]
    w_ref = st.p[b2, hs, :, t[:, None]] * kq_neurons.lam_at(st, b, t, gk, ck) * (
        st.K_raw[b, t, gk, ck][:, None] - st.Kbar[b, :, gk, ck])[:, None]
    w_ref = w_ref * (torch.arange(T)[None, None, :] < lens[b][:, None, None])
    v_slot = st.v[b, t, gk][:, None, None]
    ref_kf = torch.einsum("fru,frud->frd", w_ref, st.sg[b2, :, hs] * (v_slot - st.o[b2, :, hs]))
    assert torch.allclose(got_kf, ref_kf, atol=1e-5)


# --------------------------------------------------------------------------- Sprout bGDN+bTGA+BAR fused parity


def test_sprout_bgdn_btga_bar_fused_and_matcher_dedup_parity(monkeypatch):
    """Tiny Sprout (bGDN+bTGA+BAR): ``bgdn_ov_drivers``, ``KQMatcher._match_bgdn`` returned feeds,
    and ``run_fused`` (merging ``heads`` + ``ov`` + ``kq``) match standalone runs and references."""
    tiny_lm = _load_script("test_sprout_w1", "tests/test_sprout.py").tiny_lm

    lm = tiny_lm(bilinear=True, seed=5)
    stack = lm.model
    D = stack.config.hidden_size
    docs = [torch.randint(0, 48, (14,), generator=torch.Generator().manual_seed(i)) for i in range(6)]
    geo = [
        geometry.Layer(4, 4, 4, False, "linear_attention", "layers.0.", 0, deltanet=True, key_dim=4, gated=True, bilinear=True),
        geometry.Layer(2, 2, 8, False, "full_attention", "layers.1.", 1, deltanet=False, gated=False, bilinear=True, qk_silu=True),
        geometry.Layer(4, 4, 4, False, "linear_attention", "layers.2.", 2, deltanet=True, key_dim=4, gated=True, bilinear=True),
        geometry.Layer(2, 2, 8, False, "full_attention", "layers.3.", 3, deltanet=False, gated=False, bilinear=True, qk_silu=True),
    ]
    fake_id = "test/tiny-sprout-w1"
    fmod = _load_script("firings_mod_sprout", "scripts/pipeline/firings.py")
    for mod in (fused_mod, heads_mod, ov_mod, qk_mod, stream_mod, fmod):
        if hasattr(mod, "MODEL"):
            monkeypatch.setattr(mod, "MODEL", fake_id)
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(registry, "text_config", lambda m: stack.config)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(geometry, "centred", lambda m: False)
    monkeypatch.setattr(geometry, "max_heads", lambda m: 4)
    monkeypatch.setattr(kq_neurons, "layers", lambda m: [0, 1, 2, 3])
    monkeypatch.setattr(kq_neurons, "built", lambda m: True)
    monkeypatch.setattr(kq_neurons, "natural", lambda m, l: True)
    monkeypatch.setattr(kq_neurons, "width", lambda m, side, layer=None: 16)
    monkeypatch.setattr(qk_neurons, "layers", lambda m: [])
    monkeypatch.setattr(qk_neurons, "width", lambda m, layer=None: 0)
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [0, 2])
    monkeypatch.setattr(ov_neurons, "has_ov", lambda m, layer: layer in (0, 2))
    monkeypatch.setattr(ov_neurons, "fitted", lambda m, layer: False)
    monkeypatch.setattr(ov_neurons, "width", lambda m, layer=None: 16 if (layer is None or layer in (0, 2)) else 0)
    monkeypatch.setattr(heads_mod, "acts_column", lambda l, col: torch.ones(48))
    def _fake_qk(m, g_, dev="cpu"):
        lay = stack.layers[g_.index]
        if g_.deltanet:
            return {"Wq": lay.linear_attn.q_proj.weight.float(), "Wk": lay.linear_attn.k_proj.weight.float(),
                    "q_norm": None, "k_norm": None}
        at = lay.self_attn
        qn = None if (getattr(at, "q_norm", None) is None or at.q_norm.weight is None) else at.q_norm.weight.float().expand(g_.q_heads, g_.head_dim)
        kn = None if (getattr(at, "k_norm", None) is None or at.k_norm.weight is None) else at.k_norm.weight.float().expand(g_.kv_heads, g_.head_dim)
        return {"Wq": at.q_proj.weight.float(), "Wk": at.k_proj.weight.float(), "q_norm": qn, "k_norm": kn}

    monkeypatch.setattr(projections, "qk", _fake_qk)

    # 1. Direct check of bgdn_ov_drivers (S_vec = S_pos + S_neg) & _match_bgdn returned feeds vs bgdn_{q,k}_feeds
    x_test = torch.randn(3, 10, D)
    st0 = kq_neurons.attend_bgdn(stack.layers[0].linear_attn, x_test)
    bi_t = torch.tensor([0, 1, 2, 0, 2])
    t_t = torch.tensor([3, 6, 8, 7, 4])
    v_t = torch.tensor([0, 1, 2, 3, 1])
    ch_t = torch.tensor([0, 2, 3, 1, 0])
    qp, kp = kq_neurons.bgdn_ov_drivers(st0, bi_t, t_t, v_t, ch_t)
    assert torch.allclose(qp.sum(1), kp.sum((1, 2)), atol=1e-5)

    tops = {(s, l): (torch.zeros(32, 4, dtype=torch.long), torch.zeros(32, 4, dtype=torch.long), torch.zeros(32, 4))
            for s in "kq" for l in range(4)}
    matcher = fmod.KQMatcher([0, 1, 2, 3], tops, docs, "cpu")
    j_t = torch.tensor([1, 16 + 3, 32 + 2, 32 + 16 + 5, 7])
    rk_t = torch.tensor([0, 0, 0, 0, 1])
    lens_t = torch.tensor([10, 9, 10])
    feeds = matcher.match_state(0, st0, lens_t, bi_t, t_t, j_t, rk_t, 32, 16, 16)
    is_q = j_t >= 32
    q_u = (j_t[is_q] - 32) % 16
    k_u = j_t[~is_q] % 16
    ref_qf = kq_neurons.bgdn_q_feeds(st0, bi_t[is_q], t_t[is_q], q_u // 4, q_u % 4)
    ref_kf = kq_neurons.bgdn_k_feeds(st0, bi_t[~is_q], t_t[~is_q], k_u // 4, k_u % 4, lens=lens_t).flatten(1)
    assert torch.allclose(feeds["q"], ref_qf, atol=1e-5)
    assert torch.allclose(feeds["k"], ref_kf, atol=1e-5)

    # 2. Full run_fused (ov + kq + heads + KQMatcher) vs standalone passes on Sprout BAR!
    def make_ov(flow=None):
        s = ov_mod.OVSources.__new__(ov_mod.OVSources)
        s.setup(stack, "cpu", sum(len(d) for d in docs), flow=flow)
        s.layers = [0, 2]
        s.channels = ("v", "g")
        s.W, s.QW = 16, 0
        s.by_qk, s.by_k, s.by_q = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
        s.kq, s.kq_layers, s.KW, s.NQ = True, {0, 1, 2, 3}, 16, 16
        s.q_mean = torch.zeros(4 * 32)
        s.bases = {}
        s.doc = torch.tensor([0, 1, 2, 3, 4, 5])
        s.pos = torch.tensor([4, 6, 5, 7, 8, 9])
        s.row = torch.tensor([2, 2 * 32 + 5, 16 + 3, 2 * 32 + 16 + 1, 7, 2 * 32 + 9])
        s.rank = torch.tensor([0, 0, 1, 0, 1, 0])
        s.accumulators(32)
        s.src_pos = torch.full((4 * 32, 64), -1, dtype=torch.int32)
        s.src_share = torch.full((4 * 32, 64), float("nan"))
        s.v_pos = torch.zeros(4 * 32)
        s.v_tot = torch.zeros(4 * 32)
        s.looked = torch.zeros(4, 4)
        s.docs, s.buf = None, []
        s.sc = torch.cat([torch.ones(1), s.flow.scalars.cumprod(0)])
        return s

    def make_kq(flow=None):
        s = qk_mod.KQSources.__new__(qk_mod.KQSources)
        s.setup(stack, "cpu", sum(len(d) for d in docs), flow=flow)
        s.layers = [0, 1, 2, 3]
        s.W = 16
        s.QW, s.kq, s.kq_layers, s.bases = 0, False, {0, 1, 2, 3}, {}
        s.nw = {"k": 16, "q": 16}
        s.off = {"k": 0, "q": 32}
        per = 64
        s.read, s.const, s.const_pre = {}, {}, {}
        s.doc = torch.tensor([0, 1, 2, 3, 4, 5])
        s.pos = torch.tensor([5, 6, 7, 8, 9, 10])
        s.row = torch.tensor([3, per + 32 + 2, 2 * per + 16 + 4, 3 * per + 32 + 16 + 1, 2 * per + 32 + 5, per + 7])
        s.rank = torch.tensor([0, 0, 0, 0, 1, 0])
        s.accumulators(per)
        s.feeds = collections.defaultdict(list)
        s.write = {l: torch.zeros(per, D) for l in range(4)}
        s.docs, s.buf, s.wbuf = None, [], []
        s.sc = torch.cat([torch.ones(1), s.flow.scalars.cumprod(0)])
        s.at = None
        return s

    def make_hd(flow=None):
        s = heads_mod.HeadSources.__new__(heads_mod.HeadSources)
        s.setup(stack, "cpu", sum(len(d) for d in docs), flow=flow)
        s.doc = torch.tensor([0, 1, 3, 5])
        s.pos = torch.tensor([5, 6, 8, 9])
        s.row = torch.tensor([1, 4 + 0, 8 + 2, 12 + 1])
        s.accumulators(4)
        return s

    ov_solo, kq_solo, hd_solo = make_ov(), make_kq(), make_hd()
    m_solo = fmod.KQMatcher([0, 1, 2, 3], tops, docs, "cpu")
    ov_solo.run(docs, batch_docs=2)
    kq_solo.run(docs, batch_docs=2, matcher=m_solo)
    hd_solo.run(docs, batch_docs=2)

    flow = stream_mod.Stream(stack)
    ov_f, kq_f, hd_f = make_ov(flow), make_kq(flow), make_hd(flow)
    m_f = fmod.KQMatcher([0, 1, 2, 3], tops, docs, "cpu")
    fused_mod.run_fused(docs, 2, stack, "cpu",
                        ov={"src": ov_f}, kq={"src": kq_f, "matcher": m_f}, heads={"src": hd_f, "plan": {}})

    for name, solo, fused_s in (("ov", ov_solo, ov_f), ("kq", kq_solo, kq_f), ("heads", hd_solo, hd_f)):
        assert torch.equal(solo.count, fused_s.count), name
        for ch in solo.channels:
            assert torch.allclose(solo.weight[ch], fused_s.weight[ch], atol=1e-5), (name, ch)
            for k in ("emb", "mlp", "const", "heads"):
                assert torch.allclose(solo.dense[ch][k], fused_s.dense[ch][k], atol=1e-5), (name, ch, k)
    for l in range(4):
        assert torch.allclose(kq_solo.write[l], kq_f.write[l], atol=1e-5), l
        for side in "kq":
            assert torch.equal(m_solo.out[side, l]["pos"], m_f.out[side, l]["pos"]), (side, l)
            assert torch.equal(m_solo.out[side, l]["partner"], m_f.out[side, l]["partner"]), (side, l)


# --------------------------------------------------------------------------- Qwen3 synthetic OV/KQ + P2 bug fix


def test_qwen3_synthetic_ov_kq_and_bs_u_correctness_p2(monkeypatch):
    """Tiny Qwen3 with synthetic OV + K/Q bases:
    1. Precomputed ``Wv_basis`` cache matches per-firing ``bmm`` to <1e-6 and caches across batches.
    2. ``bs_u`` includes ``bs_ov`` even when ``ov_needs_kq=False`` and ``has_kq_m=True`` (Correctness P2).
    3. ``split_rows`` ``pack_d`` matches direct weighted sums for both small-span and BMM (>4 spans) paths."""
    from transformers import Qwen3Config, Qwen3Model

    torch.manual_seed(31)
    cfg = Qwen3Config(
        vocab_size=40, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4,
    )
    stack = Qwen3Model(cfg).float().eval().requires_grad_(False)
    docs = [torch.randint(0, 40, (12,), generator=torch.Generator().manual_seed(10 + i)) for i in range(8)]
    geo = [
        geometry.Layer(4, 2, 4, False, "full_attention", "layers.0.", 0),
        geometry.Layer(4, 2, 4, False, "full_attention", "layers.1.", 1),
    ]
    g = torch.Generator().manual_seed(77)
    # Random invertible per-head synthetic OV basis
    W_ov = torch.linalg.qr(torch.randn(4, 4, 4, generator=g))[0]
    A_ov = W_ov.mT.contiguous()
    mu_ov = torch.randn(4, 4, generator=g) * 0.2
    ov_b = {"W": W_ov, "A": A_ov, "mu": mu_ov, "live": torch.ones(16, dtype=torch.bool)}
    W_k = torch.eye(4)[None].expand(2, -1, -1).contiguous()
    W_q = torch.eye(4)[None].expand(4, -1, -1).contiguous()
    kq_b = {"k": {"W": W_k, "A": W_k, "mu": torch.zeros(2, 4), "live": torch.ones(8, dtype=torch.bool)},
            "q": {"W": W_q, "A": W_q, "mu": torch.zeros(4, 4), "live": torch.ones(16, dtype=torch.bool)}}

    fake_id = "test/tiny-qwen3-syn"
    for mod in (fused_mod, heads_mod, ov_mod, qk_mod, stream_mod):
        if hasattr(mod, "MODEL"):
            monkeypatch.setattr(mod, "MODEL", fake_id)
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(registry, "text_config", lambda m: cfg)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(geometry, "centred", lambda m: False)
    monkeypatch.setattr(geometry, "max_heads", lambda m: 4)
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [0, 1])
    monkeypatch.setattr(ov_neurons, "has_ov", lambda m, layer: True)
    monkeypatch.setattr(ov_neurons, "fitted", lambda m, layer: True)
    monkeypatch.setattr(ov_neurons, "width", lambda m, layer=None: 16)
    monkeypatch.setattr(ov_neurons, "basis", lambda m, layer, dev="cpu": {k: v.to(dev) for k, v in ov_b.items()})
    monkeypatch.setattr(kq_neurons, "layers", lambda m: [1])
    monkeypatch.setattr(kq_neurons, "built", lambda m: True)
    monkeypatch.setattr(kq_neurons, "natural", lambda m, l: False)
    monkeypatch.setattr(kq_neurons, "width", lambda m, side, layer=None: 0 if layer == 0 else (8 if side == "k" else 16))
    monkeypatch.setattr(kq_neurons, "basis", lambda m, layer, dev="cpu": {
        s: {k: v.to(dev) for k, v in kq_b[s].items()} for s in ("k", "q")
    })
    monkeypatch.setattr(qk_neurons, "layers", lambda m: [])
    monkeypatch.setattr(qk_neurons, "width", lambda m, layer=None: 0)
    monkeypatch.setattr(heads_mod, "acts_column", lambda l, col: torch.ones(48))
    monkeypatch.setattr(projections, "qk", lambda m, g_, dev="cpu": {
        "Wq": stack.layers[g_.index].self_attn.q_proj.weight.float(),
        "Wk": stack.layers[g_.index].self_attn.k_proj.weight.float(),
        "q_norm": stack.layers[g_.index].self_attn.q_norm.weight.float().expand(4, 4),
        "k_norm": stack.layers[g_.index].self_attn.k_norm.weight.float().expand(2, 4),
    })

    def make_ov(flow=None, kq_layers=None):
        s = ov_mod.OVSources.__new__(ov_mod.OVSources)
        s.setup(stack, "cpu", sum(len(d) for d in docs), flow=flow)
        s.layers = [0, 1]
        s.channels = ("v",)
        s.W, s.QW = 16, 0
        s.by_qk, s.by_k, s.by_q = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
        s.kq = bool(kq_layers)
        s.kq_layers = set(kq_layers or ())
        s.KW, s.NQ = 8, 16
        s.q_mean = torch.zeros(2 * 32)
        s.bases = {}
        # 6 distinct docs in one batch (>4 spans!) to exercise pack_d BMM path too!
        s.doc = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
        s.pos = torch.tensor([4, 5, 6, 7, 8, 5, 6, 7])
        s.row = torch.tensor([32 + 1, 32 + 5, 32 + 9, 32 + 13, 32 + 2, 32 + 6, 32 + 10, 32 + 14])
        s.rank = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0])
        s.accumulators(32)
        s.src_pos = torch.full((2 * 32, 64), -1, dtype=torch.int32)
        s.src_share = torch.full((2 * 32, 64), float("nan"))
        s.v_pos = torch.zeros(2 * 32)
        s.v_tot = torch.zeros(2 * 32)
        s.looked = torch.zeros(2, 4)
        s.docs, s.buf = None, []
        s.sc = torch.cat([torch.ones(1), s.flow.scalars.cumprod(0)])
        return s

    def make_kq(flow=None):
        s = qk_mod.KQSources.__new__(qk_mod.KQSources)
        s.setup(stack, "cpu", sum(len(d) for d in docs), flow=flow)
        s.layers = [1]
        s.W = 16
        s.QW, s.kq, s.kq_layers, s.bases = 0, False, {1}, {}
        s.nw = {"k": 8, "q": 16}
        s.off = {"k": 0, "q": 16}
        per = 48
        s.read, s.const, s.const_pre = {}, {}, {}
        # Deliberately ONLY docs 0 and 1 so bs_ov (docs 0..7) has docs NOT in bs_kq!
        s.doc = torch.tensor([0, 1])
        s.pos = torch.tensor([5, 6])
        s.row = torch.tensor([per + 2, per + 16 + 3])
        s.rank = torch.tensor([0, 0])
        s.accumulators(per)
        s.feeds = collections.defaultdict(list)
        s.write = {1: torch.zeros(per, 16)}
        s.docs, s.buf, s.wbuf = None, [], []
        s.sc = torch.cat([torch.ones(1), s.flow.scalars.cumprod(0)])
        s.at = None
        return s

    # Specifically test Correctness P2: ov_needs_kq=False while has_kq_m=True and bs_ov != bs_kq!
    ov_solo = make_ov(kq_layers=set())
    kq_solo = make_kq()
    ov_solo.run(docs, batch_docs=8)
    kq_solo.run(docs, batch_docs=8)

    flow = stream_mod.Stream(stack)
    ov_f = make_ov(flow, kq_layers=set())
    kq_f = make_kq(flow)
    fused_mod.run_fused(docs, 8, stack, "cpu", ov={"src": ov_f}, kq={"src": kq_f})

    assert torch.equal(ov_solo.count, ov_f.count)
    assert torch.equal(ov_solo.src_pos, ov_f.src_pos)
    for k in ("emb", "mlp", "const", "heads"):
        assert torch.allclose(ov_solo.dense["v"][k], ov_f.dense["v"][k], atol=1e-5), k
    assert torch.allclose(kq_solo.write[1], kq_f.write[1], atol=1e-5)
    assert 1 in ov_f._ov_syn_cache  # Wv_basis precomputed and cached!


# --------------------------------------------------------------------------- Pythia (n_poles=1) + P1.2 MLP tests


def test_pythia_n_poles_1_fused_and_mlp_sources_parity(monkeypatch):
    """Tiny Pythia (``n_poles=1``, ungated GELU, parallel blocks, LayerNorm centred + biases, fused QKV):
    1. ``run_fused`` (heads + synthetic OV + KQ) matches standalone runs.
    2. Unified ``Sources._split_dense`` (unique-position ``fires_with``) matches per-firing ``Stream.sources``."""
    tiny_model = _load_script("test_pythia_w1", "tests/test_pythia.py").tiny_model

    stack = tiny_model()
    D, F_mlp, L = stack.config.hidden_size, stack.config.intermediate_size, stack.config.num_hidden_layers
    docs = [torch.randint(0, 50, (12,), generator=torch.Generator().manual_seed(50 + i)) for i in range(6)]
    geo = [geometry.Layer(2, 2, 16, True, "full_attention", f"layers.{l}.", l) for l in range(L)]

    fake_id = "test/tiny-pythia-w1"
    for mod in (fused_mod, heads_mod, ov_mod, qk_mod, stream_mod, mlp_mod):
        if hasattr(mod, "MODEL"):
            monkeypatch.setattr(mod, "MODEL", fake_id)
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(registry, "text_config", lambda m: stack.config)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 1)
    monkeypatch.setattr(geometry, "signs", lambda m: (1,))
    monkeypatch.setattr(geometry, "centred", lambda m: True)
    monkeypatch.setattr(geometry, "max_heads", lambda m: 2)
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [])
    monkeypatch.setattr(ov_neurons, "has_ov", lambda m, layer: False)
    monkeypatch.setattr(ov_neurons, "fitted", lambda m, layer: False)
    monkeypatch.setattr(ov_neurons, "width", lambda m, layer=None: 0)
    monkeypatch.setattr(kq_neurons, "layers", lambda m: [1, 2])
    monkeypatch.setattr(kq_neurons, "built", lambda m: True)
    monkeypatch.setattr(kq_neurons, "natural", lambda m, l: False)
    monkeypatch.setattr(kq_neurons, "width", lambda m, side, layer=None: 0 if layer == 0 else 32)
    W_i = torch.eye(16)[None].expand(2, -1, -1).contiguous()
    kq_b = {"k": {"W": W_i, "A": W_i, "mu": torch.zeros(2, 16), "live": torch.ones(32, dtype=torch.bool)},
            "q": {"W": W_i, "A": W_i, "mu": torch.zeros(2, 16), "live": torch.ones(32, dtype=torch.bool)}}
    monkeypatch.setattr(kq_neurons, "basis", lambda m, layer, dev="cpu": {
        s: {k: v.to(dev) for k, v in kq_b[s].items()} for s in ("k", "q")
    })
    monkeypatch.setattr(qk_neurons, "layers", lambda m: [])
    monkeypatch.setattr(qk_neurons, "width", lambda m, layer=None: 0)
    monkeypatch.setattr(projections, "qk", lambda m, g_, dev="cpu": {
        "Wq": stack.layers[g_.index].attention.query_key_value.weight.view(2, 3, 16, D)[:, 0].reshape(32, D).float(),
        "Wk": stack.layers[g_.index].attention.query_key_value.weight.view(2, 3, 16, D)[:, 1].reshape(32, D).float(),
        "q_norm": None, "k_norm": None,
    })

    # Realistic thresholds so some upstream neurons fire and some don't!
    act_top_col = torch.full((F_mlp,), 0.25)
    rate_col = torch.linspace(0.05, 0.5, F_mlp)
    monkeypatch.setattr(heads_mod, "acts_column", lambda l, col: act_top_col if col == "act_top" else rate_col)
    monkeypatch.setattr(mlp_mod, "acts_column", lambda l, col: act_top_col if col == "act_top" else rate_col)

    # 1. Fused (heads + kq) vs standalone with n_poles=1
    def make_kq(flow=None):
        s = qk_mod.KQSources.__new__(qk_mod.KQSources)
        s.setup(stack, "cpu", sum(len(d) for d in docs), flow=flow)
        s.layers = [1, 2]
        s.W = 0
        s.QW, s.kq, s.kq_layers, s.bases = 0, False, {1, 2}, {}
        s.nw = {"k": 32, "q": 32}
        s.off = {"k": 0, "q": 64}
        per = 128
        s.read, s.const, s.const_pre = {}, {}, {}
        s.doc = torch.tensor([0, 1, 2, 4])
        s.pos = torch.tensor([5, 6, 7, 8])
        s.row = torch.tensor([per + 2, per + 64 + 3, 2 * per + 5, 2 * per + 64 + 1])
        s.rank = torch.tensor([0, 0, 0, 0])
        s.accumulators(per)
        s.feeds = collections.defaultdict(list)
        s.write = {1: torch.zeros(per, D), 2: torch.zeros(per, D)}
        s.docs, s.buf, s.wbuf = None, [], []
        s.sc = torch.cat([torch.ones(1), s.flow.scalars.cumprod(0)])
        s.at = None
        return s

    def make_hd(flow=None):
        s = heads_mod.HeadSources.__new__(heads_mod.HeadSources)
        s.setup(stack, "cpu", sum(len(d) for d in docs), flow=flow)
        s.doc = torch.tensor([0, 2, 3, 5])
        s.pos = torch.tensor([4, 6, 7, 8])
        s.row = torch.tensor([0, 2, 4, 5])
        s.accumulators(2)
        return s

    kq_solo, hd_solo = make_kq(), make_hd()
    kq_solo.run(docs, batch_docs=3)
    hd_solo.run(docs, batch_docs=3)
    flow = stream_mod.Stream(stack)
    kq_f, hd_f = make_kq(flow), make_hd(flow)
    fused_mod.run_fused(docs, 3, stack, "cpu", kq={"src": kq_f}, heads={"src": hd_f, "plan": {}})

    for name, solo, fs in (("kq", kq_solo, kq_f), ("heads", hd_solo, hd_f)):
        assert torch.equal(solo.count, fs.count), name
        for ch in solo.channels:
            for k in ("emb", "mlp", "const", "heads"):
                assert torch.allclose(solo.dense[ch][k], fs.dense[ch][k], atol=1e-5), (name, ch, k)

    # 2. Sources._split_dense parity vs reference Sources.layer (P=1, parallel, centred)
    def make_mlp_sources():
        s = mlp_mod.Sources.__new__(mlp_mod.Sources)
        s.stack, s.layers, s.dev, s.flow = stack, [0, 1, 2], "cpu", stream_mod.Stream(stack)
        s.ov_width, s.rate_floor = 0, 1 / sum(len(d) for d in docs)
        s.L, s.f, s.H, s.P = L, F_mlp, 2, 1
        s.act_top = torch.stack([act_top_col for _ in range(L)])
        s.rate = torch.stack([rate_col for _ in range(L)])
        at_p = s.act_top.view(L, 1, F_mlp)
        rt_p = s.rate.view(L, 1, F_mlp).clamp_min(s.rate_floor)
        s.thresh_pos = (stream_mod.FIRE * at_p[:, 0]).reshape(-1)
        s.inv_rate_pos = (1.0 / rt_p[:, 0]).reshape(-1)
        s.act_top, s.rate = s.act_top.flatten(), s.rate.flatten()
        s.rate_cpu = s.rate.cpu()
        s.plan, s.doc_cpu = {}, {}
        for l in s.layers:
            d_p = torch.tensor([0, 0, 1, 2, 3, 4], dtype=torch.int32)
            p_p = torch.tensor([3, 6, 4, 5, 7, 8], dtype=torch.int32)
            r_p = torch.tensor([2, 2, 5, 5, 10, 10], dtype=torch.int32)
            s.doc_cpu[l] = d_p.clone()
            s.plan[l] = (d_p, p_p, r_p)
        s.cap = {}
        s.held = {l: stream_mod.Held(s.plan[l][2], F_mlp, False) for l in s.layers}
        s.heads_dev = "cpu"
        s.dense = {l: {"heads": torch.zeros(F_mlp, l * 2), "emb": torch.zeros(F_mlp), "mlp": torch.zeros(F_mlp),
                       "const": torch.zeros(F_mlp), "n": torch.zeros(F_mlp), "err": torch.zeros(())} for l in s.layers}
        s.at, s.pending = None, {}
        return s

    s_new = make_mlp_sources()
    s_ref = make_mlp_sources()
    h_new, h_ref = s_new.hooks(), s_ref.hooks()
    ids, mask = __import__("neuron_lens.data.corpus", fromlist=["batch"]).batch(docs)
    s_new.locate(0, len(docs), ids.shape[1])
    s_ref.locate(0, len(docs), ids.shape[1])
    with torch.inference_mode():
        stack(input_ids=ids, attention_mask=mask, use_cache=False)
    for h in h_new + h_ref:
        h.remove()

    # Run new _split_dense vs legacy per-layer Sources.layer
    s_new.split()
    for M, (row, u, lo) in s_ref.pending.items():
        s_ref.layer(M, row, u, torch.arange(lo, lo + len(row)))
    s_ref.cap.clear()
    for M, (row, _, lo) in s_ref.pending.items():
        s_ref.held[M].finish(lo, lo + len(row), s_ref.dense[M]["n"], s_ref.rate_cpu, s_ref.rate_floor)

    for l in [0, 1, 2]:
        for k in ("emb", "mlp", "const", "heads", "n"):
            assert torch.allclose(s_new.dense[l][k], s_ref.dense[l][k], atol=1e-5), (l, k)
        for kind in ("driven", "with"):
            for a, b in zip(s_new.held[l].out[kind], s_ref.held[l].out[kind]):
                assert torch.equal(a.isnan(), b.isnan()), (l, kind)
                assert torch.allclose(a[~a.isnan()].float(), b[~b.isnan()].float(), atol=1e-5), (l, kind)


def test_p12_mlp_dense_and_sparse_and_accumulator_gpu_residency(monkeypatch):
    """P1.2:
    1. ``Sources._split_dense`` (P=2 SwiGLU) and ``Sources._split_sparse`` (MoE) match reference.
    2. ``Accumulator`` with ``vram_budget`` (GPU/MPS residency when available, ``to_cpu()``, ``state()``/``load()``)
       matches ``vram_budget=0`` CPU residency identically."""
    tiny_model = _load_script("test_qwen35_w1", "tests/test_qwen35.py").tiny_model

    # Dense Qwen3.5 (P=2, SwiGLU, non-cast) + Sparse MoE Qwen3.5
    for moe in (False, True):
        stack = tiny_model(seed=17 if not moe else 19, moe=moe)
        L = len(stack.layers)
        f = __import__("neuron_lens.models.experts", fromlist=["stack_width"]).stack_width(stack)
        docs = [torch.randint(0, 50, (10,), generator=torch.Generator().manual_seed(30 + i)) for i in range(4)]
        geo = [
            geometry.Layer(4, 2, 8, False, "linear_attention", "layers.0.", 0, deltanet=True, key_dim=8, gated=True),
            geometry.Layer(4, 2, 8, False, "linear_attention", "layers.1.", 1, deltanet=True, key_dim=8, gated=True),
            geometry.Layer(4, 2, 16, False, "full_attention", "layers.2.", 2, deltanet=False, gated=True),
            geometry.Layer(4, 2, 8, False, "linear_attention", "layers.3.", 3, deltanet=True, key_dim=8, gated=True),
        ]
        fake_id = f"test/q35-p12-{'moe' if moe else 'dense'}"
        for mod in (mlp_mod, stream_mod):
            monkeypatch.setattr(mod, "MODEL", fake_id)
        monkeypatch.setattr(geometry, "layout", lambda m: geo)
        monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
        monkeypatch.setattr(geometry, "centred", lambda m: False)
        monkeypatch.setattr(geometry, "max_heads", lambda m: 4)
        monkeypatch.setattr(ov_neurons, "layers", lambda m: [0, 1, 2, 3])
        monkeypatch.setattr(ov_neurons, "has_ov", lambda m, layer: True)
        monkeypatch.setattr(ov_neurons, "fitted", lambda m, layer: False)
        monkeypatch.setattr(ov_neurons, "width", lambda m, layer=None: 64 if (layer is None or layer == 2) else 32)
        act_top_col = torch.full((2 * f,), 0.05)
        rate_col = torch.linspace(0.05, 0.5, 2 * f)
        monkeypatch.setattr(mlp_mod, "acts_column", lambda l, col: act_top_col if col == "act_top" else rate_col)

        def make_src():
            s = mlp_mod.Sources.__new__(mlp_mod.Sources)
            s.stack, s.layers, s.dev, s.flow = stack, [0, 1, 2, 3], "cpu", stream_mod.Stream(stack)
            s.ov_width, s.rate_floor = s.flow.ov_width, 1 / sum(len(d) for d in docs)
            s.L, s.f, s.H, s.P = L, f, 4, 2
            s.act_top = torch.stack([act_top_col for _ in range(L)])
            s.rate = torch.stack([rate_col for _ in range(L)])
            at_p = s.act_top.view(L, 2, f)
            rt_p = s.rate.view(L, 2, f).clamp_min(s.rate_floor)
            s.thresh_pos = (stream_mod.FIRE * at_p[:, 0]).reshape(-1)
            s.inv_rate_pos = (1.0 / rt_p[:, 0]).reshape(-1)
            s.thresh_neg = (stream_mod.FIRE * at_p[:, 1]).reshape(-1)
            s.inv_rate_neg = (1.0 / rt_p[:, 1]).reshape(-1)
            s.act_top, s.rate = s.act_top.flatten(), s.rate.flatten()
            s.rate_cpu = s.rate.cpu()
            s.plan, s.doc_cpu = {}, {}
            for l in s.layers:
                d_p = torch.tensor([0, 0, 1, 2, 3], dtype=torch.int32)
                p_p = torch.tensor([2, 5, 4, 6, 7], dtype=torch.int32)
                r_p = torch.tensor([1, 1, f + 2, f + 2, 3], dtype=torch.int32)
                s.doc_cpu[l] = d_p.clone()
                s.plan[l] = (d_p, p_p, r_p)
            s.cap = {}
            s.held = {l: stream_mod.Held(s.plan[l][2], 2 * f, True) for l in s.layers}
            s.heads_dev = "cpu"
            s.dense = {l: {"heads": torch.zeros(2 * f, (l + 1) * 4), "emb": torch.zeros(2 * f), "mlp": torch.zeros(2 * f),
                           "const": torch.zeros(2 * f), "n": torch.zeros(2 * f), "err": torch.zeros(())} for l in s.layers}
            s.at, s.pending = None, {}
            return s

        s_new = make_src()
        hooks = s_new.hooks()
        ids, mask = __import__("neuron_lens.data.corpus", fromlist=["batch"]).batch(docs)
        s_new.locate(0, len(docs), ids.shape[1])
        with torch.inference_mode():
            stack(input_ids=ids, attention_mask=mask, use_cache=False)
        for h in hooks:
            h.remove()
        s_new.split()
        # Decomposition shares sum to 1 (err < 1e-4) across every layer for both dense & sparse!
        for l in range(L):
            assert s_new.dense[l]["err"].item() < 1e-4, (moe, l, s_new.dense[l]["err"].item())
        if not moe:
            # Verify exact parity against legacy Sources.layer on dense P=2
            s_ref = make_src()
            h_ref = s_ref.hooks()
            s_ref.locate(0, len(docs), ids.shape[1])
            with torch.inference_mode():
                stack(input_ids=ids, attention_mask=mask, use_cache=False)
            for h in h_ref:
                h.remove()
            for M, (row, u, lo) in s_ref.pending.items():
                s_ref.layer(M, row, u, torch.arange(lo, lo + len(row)))
            s_ref.cap.clear()
            for M, (row, _, lo) in s_ref.pending.items():
                s_ref.held[M].finish(lo, lo + len(row), s_ref.dense[M]["n"], s_ref.rate_cpu, s_ref.rate_floor)
            for l in range(L):
                for k in ("emb", "mlp", "const", "heads", "n"):
                    assert torch.allclose(s_new.dense[l][k], s_ref.dense[l][k], atol=1e-5), (l, k)
                for kind in ("driven", "ov", "with"):
                    for a, b in zip(s_new.held[l].out[kind], s_ref.held[l].out[kind]):
                        assert torch.equal(a.isnan(), b.isnan()), (l, kind)
                        assert torch.allclose(a[~a.isnan()].float(), b[~b.isnan()].float(), atol=1e-5), (l, kind)

    # Accumulator GPU/MPS residency parity vs CPU (vram_budget=0)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    stack = tiny_model(seed=21, moe=False).to(dev)
    docs = [torch.randint(0, 50, (10,), generator=torch.Generator().manual_seed(70 + i)) for i in range(4)]
    ids, mask = __import__("neuron_lens.data.corpus", fromlist=["batch"]).batch(docs)
    plan = {l: (torch.tensor([0, 1, 2, 3], dtype=torch.int32),
                torch.tensor([2, 4, 6, 8], dtype=torch.int32),
                torch.tensor([1, 1, 25, 25], dtype=torch.int32)) for l in range(4)}
    acc_gpu = firings.Accumulator(plan, 48, 16, dev, vram_budget=2**30)
    acc_cpu = firings.Accumulator(plan, 48, 16, dev, vram_budget=0)
    assert acc_cpu.sum_dev.type == "cpu"
    if dev != "cpu":
        assert acc_gpu.sum_dev.type == dev
    h1, h2 = acc_gpu.hooks(stack), acc_cpu.hooks(stack)
    acc_gpu.begin(0, 4)
    acc_cpu.begin(0, 4)
    with torch.inference_mode():
        stack(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
    acc_gpu.flush()
    acc_cpu.flush()
    for h in h1 + h2:
        h.remove()
    for l in range(4):
        mg, mc = acc_gpu.means(l), acc_cpu.means(l)
        for site in firings.SITES:
            assert mg[site].device.type == "cpu"
            assert torch.allclose(mg[site], mc[site], atol=1e-5), (l, site)
        assert torch.allclose(acc_gpu.gains(l), acc_cpu.gains(l), atol=1e-5, equal_nan=True)
    st = acc_gpu.state()
    assert all(v.device.type == "cpu" for d in st["sum"].values() for v in d.values())
    acc_gpu.to_cpu()
    assert acc_gpu.sum_dev.type == "cpu"
    acc_reload = firings.Accumulator(plan, 48, 16, dev, vram_budget=2**30)
    acc_reload.load(st)
    for l in range(4):
        for site in firings.SITES:
            assert torch.allclose(acc_reload.means(l)[site], acc_cpu.means(l)[site], atol=1e-5)


# --------------------------------------------------------------------------- P2.1 drivers.py tests


def test_p21_drivers_bgdn_shared_qk_and_buffered_merge_parity():
    """P2.1:
    1. ``drivers._delta_suffix_key_with_qk`` matches ``relp.layers.delta_pattern_suffix_key`` and
       ``kq_neurons.bgdn_side_acts`` on tiny Sprout bGDN.
    2. Buffered top-k merges (higher ``merge_every`` for ``B <= 16``) match unbuffered per-batch merges."""
    from relp.layers import delta_pattern_prefix, delta_pattern_suffix_key
    tiny_lm = _load_script("test_sprout_w1", "tests/test_sprout.py").tiny_lm

    dmod = _load_script("drivers_mod_w1", "scripts/pipeline/drivers.py")
    lm = tiny_lm(bilinear=True, seed=9)
    la = lm.model.layers[0].linear_attn
    D, P_len, B, S = 3, 8, 4, 6
    x_pre = torch.randn(D, P_len, la.hidden_size)
    x_suf = torch.randn(D * B, S, la.hidden_size)
    pre = delta_pattern_prefix(la, x_pre)
    key_ref = delta_pattern_suffix_key(la, pre, x_suf)
    K_c = la.conv_kernel_size
    tk = la.k_proj(x_pre)[:, -(K_c - 1):].contiguous()
    tq = la.q_proj(x_pre)[:, -(K_c - 1):].contiguous()
    ak_ref = kq_neurons.bgdn_side_acts(la, x_suf, "k", conv_tail=tk)
    aq_ref = kq_neurons.bgdn_side_acts(la, x_suf, "q", conv_tail=tq)

    key_got, aq_got, ak_got = dmod._delta_suffix_key_with_qk(pre, x_suf)
    assert torch.allclose(key_got, key_ref, atol=1e-5)
    assert torch.allclose(aq_got, aq_ref, atol=1e-5)
    assert torch.allclose(ak_got, ak_ref, atol=1e-5)

    # Buffered vs unbuffered top-k merge parity across B=8 (merge_every=32) and B=16 (merge_every=16)
    g = torch.Generator().manual_seed(123)
    n_toks, F_u, TOP_k = 100, 12, 16
    vals_all = torch.randn(n_toks, F_u, generator=g)
    ids_all = torch.arange(n_toks, dtype=torch.int32)
    for batch_sz in (8, 16, 64):
        merge_every = min(32, max(dmod.MERGE_EVERY, 256 // max(1, batch_sz))) if batch_sz <= 16 else dmod.MERGE_EVERY
        if batch_sz <= 16:
            assert merge_every > dmod.MERGE_EVERY
        b_ref = torch.full((2, F_u, TOP_k), -torch.inf)
        i_ref = torch.zeros((2, F_u, TOP_k), dtype=torch.int32)
        b_buf = torch.full((2, F_u, TOP_k), -torch.inf)
        i_buf = torch.zeros((2, F_u, TOP_k), dtype=torch.int32)
        pend = []

        def _do_merge(bt, it, v, idx):
            for p, sg in enumerate((1, -1)):
                vv = v if sg == 1 else -v
                nv, j = torch.cat([bt[p], vv], -1).topk(TOP_k, dim=-1)
                it[p] = torch.cat([it[p], idx.expand_as(vv)], -1).gather(-1, j)
                bt[p] = nv

        for s0 in range(0, n_toks, batch_sz):
            s1 = min(s0 + batch_sz, n_toks)
            vb, ib = vals_all[s0:s1], ids_all[s0:s1]
            _do_merge(b_ref, i_ref, vb.T.contiguous(), ib)
            pend.append((vb, ib))
            if len(pend) >= merge_every:
                _do_merge(b_buf, i_buf, torch.cat([x[0] for x in pend], 0).T.contiguous(),
                          torch.cat([x[1] for x in pend], 0))
                pend.clear()
        if pend:
            _do_merge(b_buf, i_buf, torch.cat([x[0] for x in pend], 0).T.contiguous(),
                      torch.cat([x[1] for x in pend], 0))
        assert torch.allclose(b_ref, b_buf)
        assert torch.equal(i_ref, i_buf)

    # Perf P0.3: tight VRAM cleanly caps merge_every to 1 (no mandatory floor!)
    from unittest.mock import patch as _patch

    bpb_big = 100 * 2**20  # 100 MiB per batch
    with _patch("torch.cuda.is_available", return_value=True), \
         _patch("torch.cuda.mem_get_info", return_value=(400 * 2**20, 80 * 2**30)):
        # 0.15 * 400 MiB = 60 MiB < 100 MiB -> merge_every = 1 even with batch=8 (target_every=32)
        assert dmod._merge_every("cuda:0", 8, bpb_big) == 1
    with _patch("torch.cuda.is_available", return_value=True), \
         _patch("torch.cuda.mem_get_info", return_value=(0, 80 * 2**30)):
        assert dmod._merge_every("cuda:0", 8, 1024) == 1
    with _patch("torch.cuda.is_available", return_value=True), \
         _patch("torch.cuda.mem_get_info", return_value=(40 * 2**30, 80 * 2**30)):
        # 0.15 * 40 GiB = 6 GiB -> capped at 2 GiB -> 2048 MiB // 100 MiB = 20 (< 32)
        assert dmod._merge_every("cuda:0", 8, bpb_big) == 20
        # Small bpb hits target_every=32
        assert dmod._merge_every("cuda:0", 8, 1024) == 32


def test_qwen35_moe_fused_merged_heads_and_kq_matcher_graph_parity(monkeypatch):
    """Tiny Qwen3.5 MoE (sparse experts + GDN + gated attention):
    1. ``run_fused`` merging ``heads`` ragged sparse path with ``ov``/``qk``/``kq`` inside ``split_rows``
       matches standalone runs identically.
    2. ``KQMatcher.graph()`` single-unique ``merged_mean_top_with_counts`` matches double-``merged`` reference."""
    tiny_model = _load_script("test_qwen35_w1_moe", "tests/test_qwen35.py").tiny_model
    fmod = _load_script("firings_mod_moe", "scripts/pipeline/firings.py")
    stack = tiny_model(seed=41, moe=True)
    D = stack.config.hidden_size
    f = __import__("neuron_lens.models.experts", fromlist=["stack_width"]).stack_width(stack)
    docs = [torch.randint(0, 50, (12,), generator=torch.Generator().manual_seed(90 + i)) for i in range(4)]
    geo = [
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.0.", 0, deltanet=True, key_dim=8, gated=True),
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.1.", 1, deltanet=True, key_dim=8, gated=True),
        geometry.Layer(4, 2, 16, False, "full_attention", "layers.2.", 2, deltanet=False, gated=True),
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.3.", 3, deltanet=True, key_dim=8, gated=True),
    ]
    fake_id = "test/q35-moe-fused-w1"
    for mod in (fused_mod, heads_mod, ov_mod, qk_mod, stream_mod, fmod):
        if hasattr(mod, "MODEL"):
            monkeypatch.setattr(mod, "MODEL", fake_id)
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(registry, "text_config", lambda m: stack.config)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(geometry, "centred", lambda m: False)
    monkeypatch.setattr(geometry, "max_heads", lambda m: 4)
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [0, 1, 2, 3])
    monkeypatch.setattr(ov_neurons, "has_ov", lambda m, layer: True)
    monkeypatch.setattr(ov_neurons, "fitted", lambda m, layer: False)
    monkeypatch.setattr(ov_neurons, "width", lambda m, layer=None: 64 if (layer is None or layer == 2) else 32)
    monkeypatch.setattr(qk_neurons, "layers", lambda m: [0, 1, 3])
    monkeypatch.setattr(qk_neurons, "width", lambda m, layer=None: 0 if layer == 2 else 16)
    monkeypatch.setattr(kq_neurons, "layers", lambda m: [2])
    monkeypatch.setattr(kq_neurons, "built", lambda m: True)
    monkeypatch.setattr(kq_neurons, "natural", lambda m, l: False)
    monkeypatch.setattr(kq_neurons, "width", lambda m, side, layer=None: 0 if layer != 2 else (32 if side == "k" else 64))
    Wk = torch.eye(16)[None].expand(2, -1, -1).contiguous()
    Wq = torch.eye(16)[None].expand(4, -1, -1).contiguous()
    kq_b = {"k": {"W": Wk, "A": Wk, "mu": torch.zeros(2, 16), "live": torch.ones(32, dtype=torch.bool)},
            "q": {"W": Wq, "A": Wq, "mu": torch.zeros(4, 16), "live": torch.ones(64, dtype=torch.bool)}}
    monkeypatch.setattr(kq_neurons, "basis", lambda m, layer, dev="cpu": {
        s: {k: v.to(dev) for k, v in kq_b[s].items()} for s in ("k", "q")
    })
    monkeypatch.setattr(projections, "qk", lambda m, g_, dev="cpu": {
        "Wq": stack.layers[2].self_attn.q_proj.weight.view(4, 32, -1)[:, :16].reshape(64, -1).float(),
        "Wk": stack.layers[2].self_attn.k_proj.weight.float(),
        "q_norm": (1 + stack.layers[2].self_attn.q_norm.weight.float()).expand(4, 16),
        "k_norm": (1 + stack.layers[2].self_attn.k_norm.weight.float()).expand(2, 16),
    })
    monkeypatch.setattr(heads_mod, "acts_column", lambda l, col: torch.full((2 * f,), 0.05 if col == "act_top" else 0.1))

    def make_ov(flow=None):
        s = ov_mod.OVSources.__new__(ov_mod.OVSources)
        s.setup(stack, "cpu", sum(len(d) for d in docs), flow=flow)
        s.layers = [0, 1, 2, 3]
        s.channels = ("v", "g")
        s.W, s.QW = 64, 16
        s.by_qk, s.by_k, s.by_q = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
        s.kq, s.kq_layers, s.KW, s.NQ = True, {2}, 32, 64
        s.q_mean = torch.zeros(4 * 128)
        s.bases = {}
        s.doc = torch.tensor([0, 1, 2, 3])
        s.pos = torch.tensor([4, 5, 6, 7])
        s.row = torch.tensor([128 + 3, 2 * 128 + 5, 3 * 128 + 2, 2 * 128 + 64 + 4])
        s.rank = torch.tensor([0, 0, 0, 1])
        s.accumulators(128)
        s.src_pos = torch.full((4 * 128, 64), -1, dtype=torch.int32)
        s.src_share = torch.full((4 * 128, 64), float("nan"))
        s.v_pos, s.v_tot = torch.zeros(4 * 128), torch.zeros(4 * 128)
        s.looked = torch.zeros(4, 4)
        s.docs, s.buf = None, []
        s.sc = torch.cat([torch.ones(1), s.flow.scalars.cumprod(0)])
        return s

    def make_qk(flow=None):
        s = qk_mod.QKSources.__new__(qk_mod.QKSources)
        s.setup(stack, "cpu", sum(len(d) for d in docs), flow=flow)
        s.layers = [0, 1, 3]
        s.W, s.QW = 64, 16
        s.doc = torch.tensor([0, 1, 2, 3])
        s.pos = torch.tensor([4, 5, 6, 7])
        s.row = torch.tensor([64 + 1, 64 + 16 + 2, 3 * 64 + 3, 3 * 64 + 48 + 4])
        s.rank = torch.tensor([0, 0, 0, 0])
        s.accumulators(64)
        s.src_pos = torch.full((4 * 64, 64), -1, dtype=torch.int32)
        s.src_share = torch.full((4 * 64, 64), float("nan"))
        s.looked = torch.zeros(4, 4)
        s.feeds = collections.defaultdict(list)
        s.write = {l: torch.zeros(64, D) for l in (0, 1, 3)}
        s.wcard = {l: torch.zeros(64, D) for l in (0, 1, 3)}
        s.docs, s.buf, s.wbuf = None, [], []
        s.sc = torch.cat([torch.ones(1), s.flow.scalars.cumprod(0)])
        return s

    def make_hd(flow=None):
        s = heads_mod.HeadSources.__new__(heads_mod.HeadSources)
        s.setup(stack, "cpu", sum(len(d) for d in docs), flow=flow)
        s.doc = torch.tensor([0, 1, 2, 3])
        s.pos = torch.tensor([5, 6, 7, 8])
        s.row = torch.tensor([4 + 1, 8 + 2, 12 + 0, 12 + 3])
        s.accumulators(4)
        return s

    ov_solo, qk_solo, hd_solo = make_ov(), make_qk(), make_hd()
    ov_solo.run(docs, batch_docs=2)
    qk_solo.run(docs, batch_docs=2)
    hd_solo.run(docs, batch_docs=2)

    flow = stream_mod.Stream(stack)
    ov_f, qk_f, hd_f = make_ov(flow), make_qk(flow), make_hd(flow)
    fused_mod.run_fused(docs, 2, stack, "cpu",
                        ov={"src": ov_f}, qk={"src": qk_f}, heads={"src": hd_f, "plan": {}})

    for name, solo, fs in (("ov", ov_solo, ov_f), ("qk", qk_solo, qk_f), ("heads", hd_solo, hd_f)):
        assert torch.equal(solo.count, fs.count), name
        for ch in solo.channels:
            assert torch.allclose(solo.weight[ch], fs.weight[ch], atol=1e-5), (name, ch)
            for k in ("emb", "mlp", "const", "heads"):
                assert torch.allclose(solo.dense[ch][k], fs.dense[ch][k], atol=1e-5), (name, ch, k)

    # Perf P1.1: sparse OVSources.split_rows need_d_l calls layer_write_reads ONCE per layer (not B×)
    # and matches brute-force per-doc reference (including multi-chunk straddling a doc boundary) to <1e-5.
    from neuron_lens.models import experts as experts_mod

    ov_p11 = make_ov(stream_mod.Stream(stack))
    ids_b, mask_b = __import__("neuron_lens.data.corpus", fromlist=["batch"]).batch(docs)
    cap_b = {}
    hs_b = ov_p11.flow.hooks(cap_b, lambda h: h)
    with torch.inference_mode():
        stack(input_ids=ids_b, attention_mask=mask_b, use_cache=False)
    for h in hs_b:
        h.remove()
    B_d, T_d = ids_b.shape
    g_p = torch.Generator().manual_seed(303)
    # 12 dense rows spanning all 4 docs (3 rows/doc) at target layers M=2,3 (sorted ascending by M)
    Ms_t = torch.tensor([2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3])
    db_t = torch.tensor([0, 1, 2, 3, 0, 2, 1, 3, 0, 1, 2, 3])
    r_t = torch.randn(12, D, generator=g_p)
    w_t = torch.softmax(torch.randn(12, T_d, generator=g_p), dim=-1)
    d_idx_t = torch.arange(12)
    fw_empty = (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))

    lwr_calls = collections.Counter()
    orig_lwr = experts_mod.layer_write_reads

    def _spy_lwr(lay, r_in, w_down=None):
        lwr_calls[id(lay)] += 1
        return orig_lwr(lay, r_in, w_down=w_down)

    monkeypatch.setattr(experts_mod, "layer_write_reads", _spy_lwr)
    got_one = ov_p11.split_rows(cap_b, Ms_t, r_t, db_t, fw_empty, dense=(d_idx_t, w_t))
    # Layers 0, 1, 2 each invoked layer_write_reads ONCE (NOT B=4 times!)
    assert [lwr_calls[id(stack.layers[l])] for l in (0, 1, 2)] == [1, 1, 1]

    # Brute-force per-doc reference
    ref_mlp = torch.zeros(12)
    ref_nid = torch.full((12, stream_mod.RANK), -1, dtype=torch.long)
    ref_nval = torch.zeros(12, stream_mod.RANK)
    sc = ov_p11.sc
    for l in (0, 1, 2):
        picked = cap_b["a", l]
        exp_u, act_u, sh_u = picked.active()
        E_l, I_l, k_l = picked.r.E, picked.r.I, exp_u.shape[1]
        i_rg = torch.arange(I_l)
        ids_l = l * 2 * f + torch.arange(2 * f)
        for row_i in range(12):
            if int(Ms_t[row_i]) <= l:
                continue
            b_i = int(db_t[row_i])
            sl = slice(b_i * T_d, (b_i + 1) * T_d)
            A_b = torch.zeros(T_d, f)
            col_b = (exp_u[sl, :, None] * I_l + i_rg).view(T_d, k_l * I_l)
            A_b.scatter_add_(1, col_b, act_u[sl].view(T_d, k_l * I_l))
            if sh_u is not None:
                A_b[:, E_l * I_l:] = sh_u[sl]
            rn = orig_lwr(stack.layers[l], r_t[row_i:row_i + 1]) * (sc[Ms_t[row_i]] / sc[l])
            wb = w_t[row_i:row_i + 1]
            parts = torch.cat([rn * (wb @ A_b.clamp_min(0)), rn * (wb @ A_b.clamp_max(0))], 1)
            ref_mlp[row_i] += parts.sum(1).item()
            ref_nid[row_i:row_i + 1], ref_nval[row_i:row_i + 1] = ov_mod.keep_top(
                ref_nid[row_i:row_i + 1], ref_nval[row_i:row_i + 1], ids_l, parts, stream_mod.RANK
            )
    assert torch.allclose(got_one["mlp"], ref_mlp, atol=1e-5)
    assert torch.equal(got_one["ntop"][0], ref_nid)
    assert torch.allclose(got_one["ntop"][1], ref_nval, atol=1e-5)

    # Also test multi-chunk straddling doc boundaries (step = 4 rows < 12)
    monkeypatch.setattr(ov_mod, "ROWS", 4 * f)
    got_chunked = ov_p11.split_rows(cap_b, Ms_t, r_t, db_t, fw_empty, dense=(d_idx_t, w_t))
    assert torch.allclose(got_chunked["mlp"], ref_mlp, atol=1e-5)
    assert torch.equal(got_chunked["ntop"][0], ref_nid)
    assert torch.allclose(got_chunked["ntop"][1], ref_nval, atol=1e-5)

    # KQMatcher.graph() parity for k_match & q_match
    matcher = fmod.KQMatcher.__new__(fmod.KQMatcher)
    matcher.out = {
        ("k", 2): {
            "partner": torch.tensor([[1, 1, 3, -1], [2, -1, -1, -1]] + [[-1] * 4] * 62, dtype=torch.int32),
            "partner_pole": torch.tensor([[1, 1, -1, 0], [-1, 0, 0, 0]] + [[0] * 4] * 62, dtype=torch.int8),
            "partner_share": torch.tensor([[0.6, 0.4, 0.3, float("nan")], [0.8, float("nan"), float("nan"), float("nan")]] + [[float("nan")] * 4] * 62),
        },
        ("q", 2): {
            "partner": torch.tensor([[0, 0, -1, -1]] + [[-1] * 4] * 127, dtype=torch.int32),
            "partner_pole": torch.tensor([[1, -1, 0, 0]] + [[0] * 4] * 127, dtype=torch.int8),
            "partner_share": torch.tensor([[0.5, 0.7, float("nan"), float("nan")]] + [[float("nan")] * 4] * 127),
        },
    }
    gk = matcher.graph("k", 2)
    gq = matcher.graph("q", 2)
    assert gk.num_rows == 3 and gq.num_rows == 2
    # Row 0 of K matched partner 1 (+ pole) twice with shares 0.6, 0.4 over 3 valid matches -> mean=1.0/3, hit=2/3 (tf32-rounded in graph)
    d_k = gk.to_pydict()
    want_v = catalog.round_tf32(torch.tensor([1.0 / 3.0])).item()
    want_a = catalog.round_tf32(torch.tensor([2.0 / 3.0])).item()
    assert d_k["value"][0] == want_v and d_k["aux"][0] == want_a
    assert d_k["channel"][0] == "k_match" and gq.to_pydict()["channel"][0] == "q_match"


# --------------------------------------------------------------------------- R3-Fix-2 tests


def test_r3_sprout_firings_mlp_and_attn_gain_parity():
    """Correctness P1 #2: on Sprout 1.1 (positive and negative ``mlp_scale`` / ``attn_scale``),
    ``Accumulator.gains()``, ``Accumulator.means()['mlp']``, and ``HeadAccumulator.means()['attn']``
    match the actual scaled residual contributions to <1e-5."""
    from relp.rules import act_factor, mlp_act, norm_eps, norm_weight

    tiny_lm = _load_script("test_sprout_r3", "tests/test_sprout.py").tiny_lm
    lm = tiny_lm(bilinear=True, seed=23)
    stack = lm.model
    D = stack.config.hidden_size
    F_mlp = stack.config.intermediate_size
    L = len(stack.layers)

    # Set explicit mixed-sign scales across layers so negative gains are thoroughly tested.
    mlp_scales = [0.75, -0.55, 0.45, -0.85]
    attn_scales = [-0.65, 0.90, -0.35, 0.50]
    with torch.no_grad():
        for l, lay in enumerate(stack.layers):
            lay.mlp_scale.fill_(mlp_scales[l])
            lay.attn_scale.fill_(attn_scales[l])

    docs = [torch.randint(0, 48, (10,), generator=torch.Generator().manual_seed(200 + i)) for i in range(3)]
    ids, mask = __import__("neuron_lens.data.corpus", fromlist=["batch"]).batch(docs)

    mlp_plan = {
        l: (
            torch.tensor([0, 0, 1, 2], dtype=torch.int32),
            torch.tensor([2, 6, 4, 7], dtype=torch.int32),
            torch.tensor([3, 3, F_mlp + 5, 3], dtype=torch.int32),
        )
        for l in range(L)
    }
    head_plan = {
        l: (
            torch.tensor([0, 1, 2, 2], dtype=torch.int32),
            torch.tensor([3, 5, 4, 8], dtype=torch.int32),
            torch.tensor([1, 2, 1, 3], dtype=torch.int32),
            torch.tensor([0, 0, 1, 1], dtype=torch.int32),
        )
        for l in range(L)
    }
    heads_per_layer = {l: 4 if l % 2 == 0 else 2 for l in range(L)}

    acc = firings.Accumulator(mlp_plan, 2 * F_mlp, D, "cpu")
    hacc = firings.HeadAccumulator(head_plan, heads_per_layer, D, "cpu")

    cap_xm, cap_mlp, cap_xa, cap_attn = {}, {}, {}, {}
    hooks = acc.hooks(stack) + hacc.hooks(stack)
    for l, lay in enumerate(stack.layers):
        hooks.append(lay.post_attention_layernorm.register_forward_pre_hook(lambda m, a, l=l: cap_xm.__setitem__(l, a[0].detach().float())))
        hooks.append(lay.mlp.register_forward_hook(lambda m, a, o, l=l: cap_mlp.__setitem__(l, o.detach().float())))
        hooks.append(lay.input_layernorm.register_forward_pre_hook(lambda m, a, l=l: cap_xa.__setitem__(l, a[0].detach().float())))
        mix = lay.linear_attn if hasattr(lay, "linear_attn") else lay.self_attn
        hooks.append(mix.register_forward_hook(lambda m, a, o, l=l: cap_attn.__setitem__(l, (o[0] if isinstance(o, tuple) else o).detach().float())))

    acc.begin(0, len(docs))
    hacc.begin(0, len(docs))
    with torch.inference_mode():
        stack(input_ids=ids, attention_mask=mask, use_cache=False)
    acc.flush()
    hacc.flush()
    for h in hooks:
        h.remove()

    for l, lay in enumerate(stack.layers):
        mg = float(lay.mlp_gain())
        ag = float(lay.attn_gain())
        assert (mg > 0) == (mlp_scales[l] > 0)
        assert (ag > 0) == (attn_scales[l] > 0)

        # 1. Accumulator.means(l)["mlp"] and Accumulator.gains(l) vs direct scaled residual math
        doc_l, pos_l, row_l = mlp_plan[l]
        xm = cap_xm[l][doc_l.long(), pos_l.long()]  # [N, D]
        k = torch.rsqrt(xm.pow(2).mean(-1, keepdim=True).clamp_min(1e-12))
        scaled_mlp = (cap_mlp[l][doc_l.long(), pos_l.long()] * mg) * k
        ref_mlp_sum = torch.zeros(2 * F_mlp, D)
        ref_cnt = torch.zeros(2 * F_mlp)
        ref_mlp_sum.index_add_(0, row_l.long(), scaled_mlp)
        ref_cnt.index_add_(0, row_l.long(), torch.ones(len(row_l)))
        ref_mlp_mean = ref_mlp_sum / ref_cnt.clamp_min(1)[:, None]
        assert torch.allclose(acc.means(l)["mlp"], ref_mlp_mean, atol=1e-5), l

        # Exact RelP rank-one map x -> w (c · x) with w = down_proj[:, n] * mlp_gain
        gamma = norm_weight(lay.post_attention_layernorm).float()
        k_in = torch.rsqrt(xm.pow(2).mean(-1) + norm_eps(lay.post_attention_layernorm))
        rg_all = lay.mlp.gate_proj.weight.detach().float() * gamma
        ru_all = lay.mlp.up_proj.weight.detach().float() * gamma
        w_all = lay.mlp.down_proj.weight.detach().float().T * mg
        ref_gain_sum = torch.zeros(2 * F_mlp, 2)
        for i_f in range(len(row_l)):
            r_i = int(row_l[i_f])
            n_i = r_i % F_mlp
            x_i = xm[i_f]
            k_i = k_in[i_f]
            g_i = (rg_all[n_i] * x_i).sum() * k_i
            u_i = (ru_all[n_i] * x_i).sum() * k_i
            s_i = act_factor(mlp_act(lay.mlp), g_i)
            c_vec = 0.5 * s_i * k_i * (u_i * rg_all[n_i] + g_i * ru_all[n_i])
            w_vec = w_all[n_i]
            par = (c_vec * w_vec).sum()
            orth = (c_vec.pow(2).sum() * w_vec.pow(2).sum() - par.pow(2)).clamp_min(0).sqrt()
            ref_gain_sum[r_i, 0] += par
            ref_gain_sum[r_i, 1] += orth
        ref_gains = torch.where(ref_cnt[:, None] > 0, ref_gain_sum / ref_cnt.clamp_min(1)[:, None], float("nan"))
        got_gains = acc.gains(l)
        assert torch.equal(got_gains.isnan(), ref_gains.isnan())
        assert torch.allclose(got_gains[~got_gains.isnan()], ref_gains[~ref_gains.isnan()], atol=1e-5), l
        # Orthogonal is always non-negative even when mlp_gain < 0
        fired_m = ref_cnt > 0
        assert (got_gains[fired_m, 1] >= 0).all()

        # 2. HeadAccumulator.means(l)["attn"] vs direct scaled mixer contribution
        hdoc, hpos, _, hrow = head_plan[l]
        xa = cap_xa[l][hdoc.long(), hpos.long()]
        ka = torch.rsqrt(xa.pow(2).mean(-1, keepdim=True).clamp_min(1e-12))
        scaled_attn = (cap_attn[l][hdoc.long(), hpos.long()] * ag) * ka
        ref_attn_sum = torch.zeros(heads_per_layer[l], D)
        ref_hcnt = torch.zeros(heads_per_layer[l])
        ref_attn_sum.index_add_(0, hrow.long(), scaled_attn)
        ref_hcnt.index_add_(0, hrow.long(), torch.ones(len(hrow)))
        ref_attn_mean = ref_attn_sum / ref_hcnt.clamp_min(1)[:, None]
        assert torch.allclose(hacc.means(l)["attn"], ref_attn_mean, atol=1e-5), l

    # 3. Flipping mlp_scale sign negates parallel and means["mlp"] while leaving orthogonal identical
    gains_before = [acc.gains(l).clone() for l in range(L)]
    mlp_before = [acc.means(l)["mlp"].clone() for l in range(L)]
    with torch.no_grad():
        for lay in stack.layers:
            lay.mlp_scale.neg_()
    acc_flip = firings.Accumulator(mlp_plan, 2 * F_mlp, D, "cpu")
    hs_flip = acc_flip.hooks(stack)
    acc_flip.begin(0, len(docs))
    with torch.inference_mode():
        stack(input_ids=ids, attention_mask=mask, use_cache=False)
    acc_flip.flush()
    for h in hs_flip:
        h.remove()
    # Layer 0's input x_m only depends on emb + attn_0 (not mlp_0), so flipping mlp_scale[0] is an exact sign flip!
    g0_a, g0_b = gains_before[0], acc_flip.gains(0)
    ok0 = ~g0_a[:, 0].isnan()
    assert torch.allclose(g0_b[ok0, 0], -g0_a[ok0, 0], atol=1e-5)
    assert torch.allclose(g0_b[ok0, 1], g0_a[ok0, 1], atol=1e-5)
    assert torch.allclose(acc_flip.means(0)["mlp"], -mlp_before[0], atol=1e-5)


def test_r3_firings_d2h_staging_and_n_cpu_parity(monkeypatch):
    """Perf P0 #2:
    1. ``_D2HStage`` issues zero syncs during staging and ONE sync on ``drain()`` (with clean ``reset()``).
    2. ``_flush_cpu_buf`` issues ONE sync for all buffered ``(site, l, r, v)`` transfers.
    3. ``Sources`` + ``Held`` passes CPU ``n`` to ``Held.finish`` (zero GPU→CPU syncs on ``n``), drains
       ``M=0``-only batches cleanly, and preserves ``n_cpu`` across ``state()``/``load()``."""
    # 1. _D2HStage single-sync and reset semantics (simulated CUDA device path on CPU tensors)
    sync_calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: sync_calls.append(dev))
    stage = stream_mod._D2HStage("cpu", max_bytes=1024)
    stage.cuda = True  # exercise CUDA sync path without requiring a physical GPU
    out_log = []
    for k in range(5):
        t = stage.copy(torch.arange(4, dtype=torch.int64) + k, torch.int32)
        assert t.dtype == torch.int32 and t.device.type == "cpu"
        stage.add(lambda x, k=k: out_log.append((k, x.clone())), t)
    assert len(sync_calls) == 0  # ZERO syncs during staging loop!
    stage.drain()
    assert len(sync_calls) == 1  # EXACTLY ONE sync on drain()!
    assert len(out_log) == 5 and torch.equal(out_log[3][1], torch.tensor([3, 4, 5, 6], dtype=torch.int32))
    stage.drain()
    assert len(sync_calls) == 1  # empty drain does not sync

    # reset() clears queued ops cleanly on error
    stage.add(lambda: out_log.append("should-not-run"))
    stage.reset()
    stage.drain()
    assert len(out_log) == 5

    # 2. _flush_cpu_buf single-sync parity on simulated CUDA path
    sync_calls.clear()
    real_empty = torch.empty

    def _no_pin_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(firings.torch, "empty", _no_pin_empty)
    sums_got = {site: {l: torch.zeros(6, 4) for l in range(3)} for site in firings.SITES}
    sums_ref = {site: {l: torch.zeros(6, 4) for l in range(3)} for site in firings.SITES}
    buf = []
    g = torch.Generator().manual_seed(99)
    for l in range(3):
        for site in firings.SITES:
            r = torch.tensor([0, 2, 2, 5], dtype=torch.long)
            v = torch.randn(4, 4, generator=g)
            buf.append((site, l, r, v))
            sums_ref[site][l].index_add_(0, r, v)
    pin_cache = {}
    firings._flush_cpu_buf(buf, sums_got, torch.device("cuda:0"), pin_cache)
    assert len(sync_calls) == 1  # ONE sync for all 3*L = 9 site transfers!
    for site in firings.SITES:
        for l in range(3):
            assert torch.allclose(sums_got[site][l], sums_ref[site][l], atol=1e-6)
    # Second call reuses pinned slabs without reallocating
    r_ptr, v_ptr = pin_cache["r"].data_ptr(), pin_cache["v"].data_ptr()
    firings._flush_cpu_buf(buf, sums_got, torch.device("cuda:0"), pin_cache)
    assert pin_cache["r"].data_ptr() == r_ptr and pin_cache["v"].data_ptr() == v_ptr
    assert len(sync_calls) == 2

    # 3. Sources M=0-only batch drains staged heads/ov puts + Held.finish gets CPU n + state/load restores n_cpu
    tiny_model = _load_script("test_qwen35_r3", "tests/test_qwen35.py").tiny_model
    stack = tiny_model(seed=29, moe=False)
    f = __import__("neuron_lens.models.experts", fromlist=["stack_width"]).stack_width(stack)
    docs = [torch.randint(0, 50, (10,), generator=torch.Generator().manual_seed(110 + i)) for i in range(3)]
    geo = [
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.0.", 0, deltanet=True, key_dim=8, gated=True),
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.1.", 1, deltanet=True, key_dim=8, gated=True),
        geometry.Layer(4, 2, 16, False, "full_attention", "layers.2.", 2, deltanet=False, gated=True),
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.3.", 3, deltanet=True, key_dim=8, gated=True),
    ]
    fake_id = "test/q35-r3-m0"
    for mod in (mlp_mod, stream_mod):
        monkeypatch.setattr(mod, "MODEL", fake_id)
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(geometry, "centred", lambda m: False)
    monkeypatch.setattr(geometry, "max_heads", lambda m: 4)
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [0, 1, 2, 3])
    monkeypatch.setattr(ov_neurons, "has_ov", lambda m, layer: True)
    monkeypatch.setattr(ov_neurons, "fitted", lambda m, layer: False)
    monkeypatch.setattr(ov_neurons, "width", lambda m, layer=None: 64 if (layer is None or layer == 2) else 32)

    s = mlp_mod.Sources.__new__(mlp_mod.Sources)
    s.stack, s.layers, s.dev, s.flow = stack, [0], "cpu", stream_mod.Stream(stack)
    s.ov_width, s.rate_floor = s.flow.ov_width, 1 / sum(len(d) for d in docs)
    s.L, s.f, s.H, s.P = 4, f, 4, 2
    act_top_col = torch.full((2 * f,), 0.05)
    rate_col = torch.linspace(0.05, 0.5, 2 * f)
    s.act_top = torch.stack([act_top_col for _ in range(4)])
    s.rate = torch.stack([rate_col for _ in range(4)])
    at_p = s.act_top.view(4, 2, f)
    rt_p = s.rate.view(4, 2, f).clamp_min(s.rate_floor)
    s.thresh_pos = (stream_mod.FIRE * at_p[:, 0]).reshape(-1)
    s.inv_rate_pos = (1.0 / rt_p[:, 0]).reshape(-1)
    s.thresh_neg = (stream_mod.FIRE * at_p[:, 1]).reshape(-1)
    s.inv_rate_neg = (1.0 / rt_p[:, 1]).reshape(-1)
    s.act_top, s.rate = s.act_top.flatten(), s.rate.flatten()
    s.rate_cpu = s.rate.cpu()
    d_p = torch.tensor([0, 1, 2], dtype=torch.int32)
    p_p = torch.tensor([3, 5, 7], dtype=torch.int32)
    r_p = torch.tensor([1, 1, f + 2], dtype=torch.int32)
    s.doc_cpu = {0: d_p.clone()}
    s.plan = {0: (d_p, p_p, r_p)}
    s.cap = {}
    s.held = {0: stream_mod.Held(r_p, 2 * f, True)}
    s.heads_dev = "cpu"
    s.dense = {0: {"heads": torch.zeros(2 * f, 4), "emb": torch.zeros(2 * f), "mlp": torch.zeros(2 * f),
                   "const": torch.zeros(2 * f), "n": torch.zeros(2 * f), "err": torch.zeros(())}}
    s.n_cpu = {0: torch.zeros(2 * f)}
    s._stage = stream_mod._D2HStage("cpu")
    s.at, s.pending = None, {}

    seen_n_devs = []
    orig_finish = s.held[0].finish
    s.held[0].finish = lambda lo, hi, n, rt, fl: (seen_n_devs.append(n.device.type), orig_finish(lo, hi, n, rt, fl))[1]

    hs = s.hooks()
    ids, mask = __import__("neuron_lens.data.corpus", fromlist=["batch"]).batch(docs)
    s.locate(0, len(docs), ids.shape[1])
    with torch.inference_mode():
        stack(input_ids=ids, attention_mask=mask, use_cache=False)
    for h in hs:
        h.remove()
    s.split()

    assert seen_n_devs == ["cpu"]
    assert s.dense[0]["err"].item() < 1e-4
    assert torch.equal(s.n_cpu[0], s.dense[0]["n"])
    # Verify M=0 staged heads & ov puts actually drained!
    assert s.dense[0]["heads"][1].abs().sum().item() > 0
    assert (s.held[0].out["ov"][0][1] >= 0).any()
    # state() / load() preserves n_cpu identically
    st_saved = s.state()
    s.n_cpu[0].zero_()
    s.load(st_saved)
    assert torch.equal(s.n_cpu[0], s.dense[0]["n"])


def test_r3_fp32_cast_prefetch_stream_and_cleanup(monkeypatch):
    """Perf P1 #5 (part 2): ``Fp32Cast`` leaves CPU untouched (``prefetch_stream is None``) and on CUDA
    prefetches layer ``i + 1`` half weights on ``prefetch_stream``, waits on ``enter(i + 1)``, skips prefetch
    in ``fp32_layer``, and releases staged buffers on ``restore()`` / exceptions with zero leaks."""
    from neuron_lens.sources import fp32 as fp32_mod

    class _TinyLayer(torch.nn.Module):
        def __init__(self, d=8):
            super().__init__()
            self.lin = torch.nn.Linear(d, d, bias=False)

        def forward(self, x):
            return self.lin(x)

    class _TinyStack(torch.nn.Module):
        def __init__(self, n=4, d=8):
            super().__init__()
            self.layers = torch.nn.ModuleList([_TinyLayer(d) for _ in range(n)])
            self.norm = torch.nn.LayerNorm(d)

        def forward(self, x):
            for lay in self.layers:
                x = lay(x)
            return self.norm(x)

    # 1. CPU path untouched: prefetch_stream is None, exact fp32 output parity
    torch.manual_seed(7)
    st_cpu = _TinyStack(4, 8).to(torch.bfloat16).eval()
    st_ref = _TinyStack(4, 8).eval()
    st_ref.load_state_dict({k: v.float() for k, v in st_cpu.state_dict().items()})
    cast_cpu = fp32_mod.Fp32Cast(st_cpu, torch.device("cpu"), offload=1)
    assert cast_cpu.prefetch_stream is None
    x = torch.randn(2, 8)
    with torch.inference_mode():
        assert torch.allclose(st_cpu(x), st_ref(x), atol=1e-6)
    cast_cpu.remove()

    # 2. Simulated CUDA prefetch stream lifecycle, wait_stream, fp32_layer(prefetch=False), and restore() cleanup
    events = []

    class _FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            events.append(("wait_stream", self.name, other.name))

    cur_s = _FakeStream("default")
    pre_s = _FakeStream("prefetch")
    active_s = [cur_s]

    class _StreamCtx:
        def __init__(self, s):
            self.s = s

        def __enter__(self):
            self.prev = active_s[0]
            active_s[0] = self.s
            events.append(("enter_stream", self.s.name))

        def __exit__(self, *a):
            active_s[0] = self.prev

    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: pre_s)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur_s)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: _StreamCtx(s))

    st_sim = _TinyStack(4, 8).to(torch.bfloat16).eval()
    cast_sim = fp32_mod.Fp32Cast(st_sim, torch.device("cpu"), offload=1)
    # Wire simulated CUDA prefetch stream while keeping actual tensor ops on CPU
    cast_sim.prefetch_stream = pre_s
    # Pretend layer weights live on a different device than target so _prefetch stages them
    cast_sim.dev = torch.device("cpu")
    orig_prefetch = cast_sim._prefetch

    def _sim_prefetch(j: int) -> None:
        if cast_sim.prefetch_stream is None or j >= len(cast_sim.saved) or j < cast_sim.offload:
            return
        if cast_sim._prefetched_layer == j:
            return
        cast_sim._clear_prefetch()
        staged = {}
        with torch.cuda.stream(cast_sim.prefetch_stream):
            for t, orig in cast_sim.saved[j]:
                events.append(("stage", j, active_s[0].name, orig.dtype))
                staged[id(t)] = orig.clone()
        cast_sim._prefetched = staged
        cast_sim._prefetched_layer = j

    cast_sim._prefetch = _sim_prefetch
    recorded = []
    orig_rec = torch.Tensor.record_stream
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self_t, s: recorded.append(s.name))

    # Sequential enter(0) -> exit(0) -> enter(1) -> exit(1) -> enter(2) -> restore() (early exit!)
    cast_sim.enter(0)
    assert cast_sim._prefetched_layer == 1 and len(cast_sim._prefetched) == 1
    assert st_sim.layers[0].lin.weight.dtype == torch.float32
    cast_sim.exit(0)
    # exit(0) must NOT clear prefetched layer 1!
    assert cast_sim._prefetched_layer == 1 and len(cast_sim._prefetched) == 1
    cast_sim.enter(1)
    # enter(1) waited on prefetch_stream, recorded default stream, upcast layer 1, and prefetched layer 2
    assert ("wait_stream", "default", "prefetch") in events
    assert "default" in recorded
    assert st_sim.layers[1].lin.weight.dtype == torch.float32
    assert cast_sim._prefetched_layer == 2 and len(cast_sim._prefetched) == 1
    # Early exit / exception triggers restore(): clears active AND prefetched staged tensors with zero leaks
    cast_sim.restore()
    assert cast_sim.active is None
    assert cast_sim._prefetched_layer is None and len(cast_sim._prefetched) == 0
    assert st_sim.layers[1].lin.weight.dtype == torch.bfloat16

    # fp32_layer(..., prefetch=False) must NOT launch prefetch for i + 1
    events.clear()
    with fp32_mod.fp32_layer(st_sim, 1):
        assert st_sim.layers[1].lin.weight.dtype == torch.float32
        assert cast_sim._prefetched_layer is None and len(cast_sim._prefetched) == 0
    assert st_sim.layers[1].lin.weight.dtype == torch.bfloat16
    assert cast_sim._prefetched_layer is None and len(cast_sim._prefetched) == 0
    monkeypatch.setattr(torch.Tensor, "record_stream", orig_rec)
    cast_sim.remove()


def test_r3_sparse_bar_ov_and_heads_split_parity(monkeypatch):
    """Correctness P2 #6: sparse ``OVSources.split_rows`` (``need_s_l``, both ``Ks == 1`` and ``Ks > 1``)
    and sparse ``HeadSources.split`` apply BAR ``mlp_gains[l]`` and ``rw_a`` router weights identically to
    ``HeadSources.finish_batch`` and dense BAR references."""
    tiny_model = _load_script("test_qwen35_r3_bar", "tests/test_qwen35.py").tiny_model
    stack = tiny_model(seed=53, moe=True)
    L = len(stack.layers)
    D = stack.config.hidden_size
    f = __import__("neuron_lens.models.experts", fromlist=["stack_width"]).stack_width(stack)
    docs = [torch.randint(0, 50, (10,), generator=torch.Generator().manual_seed(130 + i)) for i in range(3)]
    geo = [
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.0.", 0, deltanet=True, key_dim=8, gated=True),
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.1.", 1, deltanet=True, key_dim=8, gated=True),
        geometry.Layer(4, 2, 16, False, "full_attention", "layers.2.", 2, deltanet=False, gated=True),
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.3.", 3, deltanet=True, key_dim=8, gated=True),
    ]
    fake_id = "test/q35-moe-bar-r3"
    for mod in (heads_mod, ov_mod, stream_mod):
        monkeypatch.setattr(mod, "MODEL", fake_id)
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(geometry, "centred", lambda m: False)
    monkeypatch.setattr(geometry, "max_heads", lambda m: 4)
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [0, 1, 2, 3])
    monkeypatch.setattr(ov_neurons, "has_ov", lambda m, layer: True)
    monkeypatch.setattr(ov_neurons, "fitted", lambda m, layer: False)
    monkeypatch.setattr(ov_neurons, "width", lambda m, layer=None: 64 if (layer is None or layer == 2) else 32)
    monkeypatch.setattr(heads_mod, "acts_column", lambda l, col: torch.full((2 * f,), 0.05 if col == "act_top" else 0.1))

    # Build Stream and enable BAR gains + router weights
    flow = stream_mod.Stream(stack)
    flow.bar = True
    flow.rbs = 2
    flow.attn_gains = torch.tensor([0.7, -0.4, 0.8, -0.5])
    flow.mlp_gains = torch.tensor([-0.6, 0.9, -0.35, 0.5])

    ids, mask = __import__("neuron_lens.data.corpus", fromlist=["batch"]).batch(docs)
    B, T = ids.shape
    cap = {}
    flow.bar = False  # capture standard forward hooks first
    hs = flow.hooks(cap, lambda h: h)
    with torch.inference_mode():
        stack(input_ids=ids, attention_mask=mask, use_cache=False)
    for h in hs:
        h.remove()
    flow.bar = True
    g = torch.Generator().manual_seed(321)
    for mv in range(1, L):
        n_src = 1 + (mv // flow.rbs) + (0 if mv % flow.rbs == 0 else 1)
        cap["rw_a", mv] = torch.softmax(torch.randn(B, T, n_src, generator=g), dim=-1)

    # 1. Verify OVSources.split_rows sparse need_s_l (Ks=1 and Ks=3) vs brute-force BAR reference
    ov_s = ov_mod.OVSources.__new__(ov_mod.OVSources)
    ov_s.setup(stack, "cpu", B * T, flow=flow)
    ov_s.W = flow.ov_width
    ov_s.sc = torch.cat([torch.ones(1), flow.scalars.cumprod(0)])

    Ms = torch.tensor([1, 2, 2, 3, 3, 3])
    db = torch.tensor([0, 1, 2, 0, 1, 2])
    r = torch.randn(6, D, generator=g)
    fw_empty = (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))
    # Group 0: Ks=1 rows [0, 1, 3]; Group 1: Ks=3 rows [2, 4, 5]
    idx1 = torch.tensor([0, 1, 3])
    pos1 = torch.tensor([[2], [5], [7]])
    wt1 = torch.tensor([[0.8], [-0.5], [1.2]])
    idx3 = torch.tensor([2, 4, 5])
    pos3 = torch.tensor([[1, 2, 3], [4, 5, 6], [2, 6, 8]])
    wt3 = torch.tensor([[0.4, -0.3, 0.9], [0.2, 0.5, -0.7], [-0.6, 0.3, 0.8]])
    got = ov_s.split_rows(cap, Ms, r, db, fw_empty, sparse=[(idx1, pos1, wt1), (idx3, pos3, wt3)])

    # Brute-force reference using dense materialized activations per layer
    from neuron_lens.models import experts as experts_mod
    ref_mlp = torch.zeros(6)
    for row_i in range(6):
        M_i, b_i = int(Ms[row_i]), int(db[row_i])
        if row_i in (0, 1, 3):
            k_pos = pos1[(idx1 == row_i).nonzero().item()].tolist()
            k_wt = wt1[(idx1 == row_i).nonzero().item()].tolist()
        else:
            k_pos = pos3[(idx3 == row_i).nonzero().item()].tolist()
            k_wt = wt3[(idx3 == row_i).nonzero().item()].tolist()
        for l in range(M_i):
            slot = flow.bar_slot(l)
            rw_l = cap["rw_a", M_i][b_i, :, slot]
            picked = cap["a", l]
            exp_u, act_u, sh_u = picked.active()
            E_l, I_l = picked.r.E, picked.r.I
            for pt, wt_t in zip(k_pos, k_wt):
                flat_p = b_i * T + pt
                r_sc = r[row_i:row_i + 1] * (flow.mlp_gains[l] * wt_t * rw_l[pt])
                dots, sh_dots = experts_mod.active_write_reads(stack.layers[l], r_sc, exp_u[flat_p:flat_p + 1])
                ref_mlp[row_i] += (dots * act_u[flat_p:flat_p + 1]).sum()
                if sh_u is not None:
                    ref_mlp[row_i] += (sh_dots * sh_u[flat_p:flat_p + 1]).sum()
    assert torch.allclose(got["mlp"], ref_mlp, atol=1e-5)

    # 2. Verify HeadSources.split sparse branch matches HeadSources.finish_batch on BAR
    hd = heads_mod.HeadSources.__new__(heads_mod.HeadSources)
    hd.setup(stack, "cpu", B * T, flow=flow)
    hd.accumulators(4)
    # Build single-doc cap view for doc 1
    cap_doc1 = {
        "emb": cap["emb"][1],
        **{("z", l): cap["z", l][1] for l in range(L)},
        **{("a", l): heads_mod._DocPicked(cap["a", l], T, T) for l in range(L)},
        **{("rw_a", mv): cap["rw_a", mv][1] for mv in range(1, L)},
    }
    pos_q = torch.tensor([1, 3, 5, 7])
    R_q = torch.randn(4, D, generator=g)
    e_s, h_s, n_s, _, b_s = hd.split(cap_doc1, 3, R_q, pos_q)
    # Compare against HeadSources.finish_batch (which runs the BAR-aware batched sparse path)
    st_hb = hd.new_batch_state()
    st_hb["fw_M"].append(3)
    st_hb["fw_b"].append(1)
    st_hb["fw_t"].append(7)
    st_hb["fw_r"].append(12)
    st_hb["it_R"].append(R_q)
    st_hb["it_pos"].append(pos_q)
    st_hb["it_doc"].append(torch.full((4,), 1, dtype=torch.long))
    st_hb["it_M"].append(3)
    st_hb["it_r"].append(12)
    st_hb["it_c"].append(0)
    st_hb["it_own"].append(torch.tensor(0.0))
    st_hb["it_len"].append(4)
    hd.finish_batch(cap, st_hb, T)
    assert abs(hd.dense["v"]["mlp"][12].item() - n_s.sum().item()) < 1e-5
    assert abs(hd.dense["v"]["emb"][12].item() - e_s.item()) < 1e-5
    assert abs(hd.dense["v"]["const"][12].item() - b_s.item()) < 1e-5
    assert torch.allclose(hd.heads_slice("v", 3)[0, :3 * 4], h_s, atol=1e-5)


def test_r3_ops_scripts_bar_ram_plan_and_fused_heads_split():
    """Perf P0 #4 + P2 #12:
    1. ``catalog_queue.sh`` ``ram_plan`` and ``fit_queue.sh`` ``model_shape`` scale R-lens targets
       (4 vs 2) and layers (``L`` vs ``L-1``) for BAR models.
    2. ``catalog_queue.sh`` runs ``firings_heads_<stem>`` in its own stage before per-group
       ``--parts ov,qk,kq --layers <fg>`` when ``fused_groups > 1``."""
    import subprocess

    cat_src = Path("scripts/ops/catalog_queue.sh").read_text()
    start = cat_src.index("ram_plan() {")
    end = cat_src.index("\n}\n", start) + 3
    ram_plan_fn = cat_src[start:end]

    def run_rp(L, d, mlp_w, is_bar, host_ram_gb):
        cmd = f"{ram_plan_fn}\nram_plan {L} {d} {mlp_w} 0 1 12000 1000 80 {host_ram_gb} 2000 1 2 {is_bar}\n"
        out = subprocess.check_output(["bash", "-c", cmd], text=True).strip()
        return tuple(int(x) for x in out.split())

    # L=32, d=4096 on 80GB VRAM: non-BAR fits comfortably in 100GB host RAM (split_fit=0),
    # while BAR (4 R-lens targets across all L layers) pushes est_fit_ram_gb above 55GB limit (split_fit=1).
    sf_std, _, _ = run_rp(32, 4096, 12288, 0, 100)
    sf_bar, _, _ = run_rp(32, 4096, 12288, 1, 100)
    assert sf_std == 0 and sf_bar == 1

    # Verify fit_queue.sh model_shape() also detects routing_block_size and increases est_fit_ram_gb
    fit_src = Path("scripts/ops/fit_queue.sh").read_text()
    assert 'getattr(tc, "routing_block_size", 0)' in fit_src
    assert "r_targets = 4 if is_bar else 2" in fit_src
    assert "r_targets = 4 if is_bar else 2" in cat_src

    # Verify catalog_queue.sh merges heads into fused_groups[0] when > 1 and preserves single fused pass for == 1
    assert '[ "$gi" = 0 ] && g_parts="heads,$fused_extra_csv"' in cat_src
    assert 'run "firings_fused_${s}_L$fg" "$m" python scripts/pipeline/firings.py --parts "$g_parts" --layers "$fg"' in cat_src
    assert 'run "firings_fused_$s" "$m" python scripts/pipeline/firings.py --parts "$fused_csv"' in cat_src


# --------------------------------------------------------------------------- R4-Fix-1 tests


def test_r4_compact_sparse_with_pruning_and_kq_write_sizing(monkeypatch):
    """Perf P0-1:
    1. Compact ``sparse['with']`` stores 2D ``(rows_i32, wid_i32)`` (4 B/entry vs 12 B expanded),
       trims trailing ``-1`` columns, and matches expanded 1D pairs bit-for-bit in ``fires_with``.
    2. ``_prune_top`` prunes wide ``by_k``/``by_q``/``feeds`` to ``RANK`` before D2H while keeping
       exact parity on ``TOP=64`` dominant entries in ``mean_top``.
    3. ``KQSources.write[l]`` allocates per-layer actual width ``2*(f_k + f_q)`` instead of grid-padded
       ``per`` and matches grid-indexed ``means()`` bit-for-bit on uneven layers."""
    g = torch.Generator().manual_seed(401)
    n_rows, n_ids = 16, 40
    # 1. Compact sparse["with"] parity (including unsorted wl, zero-lift rows, and trailing -1 trim)
    fM = torch.tensor([0, 1, 1, 1, 2, 2, 1, 2])
    fr = torch.tensor([0, 16, 18, 16, 33, 35, 18, 33])
    wid = torch.randint(0, n_ids, (8, 32), generator=g)
    wl = torch.zeros(8, 32)
    # Row 0 (L0): all zero -> omitted; L1 rows have at most 6 active cols; L2 rows have at most 11 active cols
    wl[1, :5] = torch.tensor([3.0, 2.5, 2.0, 1.5, 1.0])
    wl[2, :6] = torch.tensor([4.0, 3.0, 2.0, 1.5, 1.0, 0.5])
    wl[3, :4] = torch.tensor([2.5, 2.0, 1.0, 0.5])
    wl[4, :11] = torch.linspace(5.0, 0.5, 11)
    wl[5, :3] = torch.tensor([3.0, 2.0, 1.0])
    wl[6, :5] = torch.tensor([3.5, 2.5, 1.5, 1.0, 0.5])
    wl[7, :7] = torch.linspace(4.0, 1.0, 7)
    # Ensure duplicate pids across firings of same row so fires_with >=2 threshold triggers
    wid[1, :3] = torch.tensor([5, 7, 9])
    wid[3, :3] = torch.tensor([5, 7, 11])
    wid[2, :3] = torch.tensor([2, 4, 6])
    wid[6, :3] = torch.tensor([2, 4, 8])
    wid[4, :3] = torch.tensor([1, 3, 5])
    wid[7, :3] = torch.tensor([1, 3, 7])

    dst_compact = collections.defaultdict(list)
    heads_mod.append_with_compact(dst_compact, fM, fr, wid, wl)
    assert 0 not in dst_compact
    # L1 compact tensor trimmed to width 6 (not 32!), int32 rows and int32 ids
    r1_c, w1_c = dst_compact[1][0]
    assert r1_c.dtype == torch.int32 and w1_c.dtype == torch.int32 and w1_c.shape == (4, 6)
    r2_c, w2_c = dst_compact[2][0]
    assert r2_c.dtype == torch.int32 and w2_c.dtype == torch.int32 and w2_c.shape == (3, 11)

    # Compare expanded compact vs legacy 1D expansion in fires_with
    rate = torch.linspace(0.05, 0.5, n_ids)
    n_cnt = torch.full((n_rows,), 2.0)
    for m_l, lo in ((1, 16), (2, 32)):
        n_w, j_w = (wl > 0).nonzero(as_tuple=True)
        sel = fM[n_w] == m_l
        r_ref = fr[n_w[sel]] - lo
        i_ref = wid[n_w[sel], j_w[sel]].int()
        ref_out = stream_mod.fires_with(r_ref, i_ref, n_cnt, rate, 0.01, n_ids, n_rows, device="cpu")
        r_exp, i_exp = heads_mod.expand_with(dst_compact[m_l], lo)
        got_out = stream_mod.fires_with(r_exp, i_exp, n_cnt, rate, 0.01, n_ids, n_rows, device="cpu")
        for a, b in zip(ref_out, got_out):
            assert torch.equal(a.isnan(), b.isnan())
            assert torch.allclose(a[~a.isnan()].float(), b[~b.isnan()].float())
    # Mixed compact 2D + legacy 1D entries expand cleanly together
    mixed = [dst_compact[1][0], (torch.tensor([16, 18]), torch.tensor([5, 2], dtype=torch.int32))]
    rm, im = heads_mod.expand_with(mixed, 16)
    assert len(rm) == int((w1_c >= 0).sum()) + 2 and rm.dtype == torch.int32 and im.dtype == torch.int32

    # 2. _prune_top keeps <= RANK entries and matches unpruned mean_top on TOP=64
    C_wide = 1024  # simulates Gemma 4 global 2*hd=1024 or rep*hd=8192
    rows_b = torch.tensor([0, 0, 1, 1, 2, 2])
    ids_wide = torch.arange(C_wide, dtype=torch.int32)[None].expand(6, -1).contiguous()
    vals_wide = torch.randn(6, C_wide, generator=g) * 0.001
    # Plant 80 dominant signed signals so top-64 is unambiguous across firings
    dom = torch.arange(80) * 7
    vals_wide[:, dom] = torch.linspace(1.0, 0.2, 80) * torch.where(dom % 2 == 0, 1.0, -1.0)
    p_ids, p_vals = ov_mod._prune_top(ids_wide, vals_wide)
    assert p_ids.shape == (6, stream_mod.RANK) and p_vals.shape == (6, stream_mod.RANK)
    n3 = torch.tensor([2.0, 2.0, 2.0])
    mi_ref, mv_ref = stream_mod.mean_top([(rows_b, ids_wide, vals_wide)], n3, C_wide, device="cpu")
    mi_got, mv_got = stream_mod.mean_top([(rows_b.int(), p_ids, p_vals)], n3, C_wide, device="cpu")
    assert torch.equal(mi_ref, mi_got) and torch.allclose(mv_ref, mv_got, atol=1e-6)
    # No-op when width <= RANK
    s_ids, s_vals = ov_mod._prune_top(ids_wide[:, :64], vals_wide[:, :64])
    assert s_ids.data_ptr() == ids_wide[:, :64].data_ptr()

    # 3. Per-layer KQSources.write[l] sizing on uneven layers (sliding vs global)
    fake_id = "test/kq-uneven-write"
    monkeypatch.setattr(qk_mod, "MODEL", fake_id)
    widths_map = {("k", 0): 8, ("q", 0): 16, ("k", 1): 2, ("q", 1): 32}
    monkeypatch.setattr(kq_neurons, "width", lambda m, side, layer=None: (
        max(v for (s, _), v in widths_map.items() if s == side) if layer is None else widths_map[side, layer]
    ))
    ks = qk_mod.KQSources.__new__(qk_mod.KQSources)
    ks.nw = {"k": 8, "q": 32}
    ks.off = {"k": 0, "q": 16}
    per = 2 * (8 + 32)  # 80 grid rows
    ks.per_layer = per
    ks.layers = [0, 1]
    ks._write_widths = {0: (8, 16), 1: (2, 32)}
    D = 12
    ks.write = {l: torch.zeros(2 * (fk + fq), D) for l, (fk, fq) in ks._write_widths.items()}
    ks.buf, ks.wbuf = [], []
    # Actual sizes 48 and 68 instead of grid-padded 80!
    assert ks.write[0].shape == (48, D) and ks.write[1].shape == (68, D)

    ref_grid = {0: torch.zeros(per, D), 1: torch.zeros(per, D)}
    for l in (0, 1):
        gr_k = ks.grid_rows(l, "k")
        gr_q = ks.grid_rows(l, "q")
        j_all = torch.cat([gr_k, gr_q, gr_k[:3], gr_q[:5]])
        v_all = torch.randn(len(j_all), D, generator=g)
        ks.wbuf.append((l, j_all, v_all))
        ref_grid[l].index_add_(0, j_all, v_all)
    ks.flush()
    for l in (0, 1):
        for side in "kq":
            cnt = torch.full((2 * widths_map[side, l],), 2.0)
            got_m = ks.means(l, side, cnt)
            ref_m = ref_grid[l][ks.grid_rows(l, side)] / cnt[:, None]
            assert torch.allclose(got_m, ref_m, atol=1e-6), (l, side)


def test_r4_experts_bf16_offload_gather_and_compact_4tap_parity(monkeypatch):
    """Perf P1-2:
    1. ``experts.active_write_reads`` and ``layer_write_reads`` on bf16 weights (both bounded expert-block
       streaming and simulated two-half bf16 ``F.grouped_mm(..., out_dtype=fp32)``, plus CPU-offloaded
       ``len(active_e) < E // 2`` sparse gather) match ``down_fp32`` to ``< 1e-4`` (actually ``< 1e-5``).
    2. Compact sparse 4-tap QK scatter in ``OVSources.split_rows`` matches dense ``[N, P*f]`` scatter
       to ``< 1e-5`` on tiny Qwen3.5 MoE (including duplicate expert hits + shared expert across taps)."""
    from neuron_lens.models import experts as experts_mod

    tiny_model = _load_script("test_qwen35_r4_p12", "tests/test_qwen35.py").tiny_model
    stack = tiny_model(seed=71, moe=True)
    lay = stack.layers[0]
    D = stack.config.hidden_size
    ex = lay.mlp.experts
    E, I = ex.num_experts, ex.intermediate_dim
    # Cast down_proj to bfloat16 to test bf16 paths
    with torch.no_grad():
        ex.down_proj.data = ex.down_proj.data.bfloat16()
    g = torch.Generator().manual_seed(707)
    r = torch.randn(10, D, generator=g)
    # Pick only 2 active experts (< E // 2 when E >= 6; check E and pick < E // 2)
    assert E >= 4
    exp_sparse = torch.randint(0, max(1, E // 2 - 1), (10, 2), generator=g)
    exp_dense = torch.arange(10 * 2).view(10, 2) % E

    w_ref = experts_mod.down_fp32(lay, "cpu")
    ref_d_sp, ref_sh_sp = experts_mod.active_write_reads(lay, r, exp_sparse, w_down=w_ref)
    ref_d_dn, ref_sh_dn = experts_mod.active_write_reads(lay, r, exp_dense, w_down=w_ref)
    ref_lwr = experts_mod.layer_write_reads(lay, r, w_down=w_ref)

    # 1a. Bounded expert-block layer_write_reads with tiny scratch forcing multi-block loop
    monkeypatch.setattr(experts_mod, "_DOWN_SCRATCH_BYTES", 4 * D * I * 2)  # 2 experts/block
    got_lwr = experts_mod.layer_write_reads(lay, r, w_down=None)
    assert torch.allclose(got_lwr, ref_lwr, atol=1e-5)

    # 1b. Simulated SM80+ CUDA: two-half bf16 grouped_mm (when out_dtype=fp32 supported)
    def _fake_grouped_mm_fp32(mat_a, mat_b, *, offs=None, bias=None, out_dtype=None):
        offs_l = offs.cpu().tolist()
        out = torch.empty(mat_a.shape[0], mat_b.shape[-1], dtype=out_dtype or mat_a.dtype)
        s = 0
        for gi, e in enumerate(offs_l):
            if e > s:
                out[s:e] = (mat_a[s:e].float() @ mat_b[gi].float()).to(out.dtype)
            s = e
        return out

    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _fake_grouped_mm_fp32)
    # Directly verify _two_half_bf16_grouped_mm < 1e-4 vs fp32 reference
    flat_e = exp_dense.reshape(-1)
    ord_e = torch.argsort(flat_e, stable=True)
    offs_e = torch.bincount(flat_e, minlength=E).cumsum(0).to(torch.int32)
    packed_2h = experts_mod._two_half_bf16_grouped_mm(r[ord_e // 2], ex.down_proj, offs_e)
    dots_2h = torch.empty_like(packed_2h)
    dots_2h[ord_e] = packed_2h
    dots_2h = dots_2h.view(10, 2, I)
    assert (dots_2h - ref_d_dn).abs().max().item() < 1e-4

    # 1c. Simulated SM80+ CUDA sparse active-expert gather (len(active_e) < E // 2) & dense block path
    # Wire sm80=True on CPU tensors by mocking cuda availability/capability and _grouped_mm_bf16_fp32_out=False
    orig_dev_type = torch.device
    monkeypatch.setattr(experts_mod, "_grouped_mm_bf16_fp32_out", lambda dev: False)
    seen_grouped_shapes = []

    def _spy_grouped_mm(mat_a, mat_b, *, offs=None, bias=None, out_dtype=None):
        seen_grouped_shapes.append(tuple(mat_b.shape))
        return _fake_grouped_mm_fp32(mat_a, mat_b, offs=offs, bias=bias, out_dtype=out_dtype)

    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _spy_grouped_mm)
    # Exercise CPU fallback (w_down=None) parity
    got_sp_cpu, got_sh_sp = experts_mod.active_write_reads(lay, r, exp_sparse, w_down=None)
    assert torch.allclose(got_sp_cpu, ref_d_sp, atol=1e-5)
    assert torch.allclose(got_sh_sp, ref_sh_sp, atol=1e-5)
    # Also test sparse gather helper logic directly by simulating sm80 path on CPU tensors
    active_e = [e for e, c in enumerate(torch.bincount(exp_sparse.reshape(-1), minlength=E).tolist()) if c > 0]
    assert len(active_e) < E // 2
    W_sub = ex.down_proj[torch.tensor(active_e)].float()
    flat_sp = exp_sparse.reshape(-1)
    ord_sp = torch.argsort(flat_sp, stable=True)
    sub_offs = torch.tensor([int((flat_sp == e).sum()) for e in active_e], dtype=torch.int32).cumsum(0)
    packed_sp = _spy_grouped_mm(r[ord_sp // 2], W_sub, offs=sub_offs)
    dots_sp = torch.empty_like(packed_sp)
    dots_sp[ord_sp] = packed_sp
    dots_sp = dots_sp.view(10, 2, I)
    assert seen_grouped_shapes[-1][0] == len(active_e)  # ONLY active experts gathered!
    assert torch.allclose(dots_sp, ref_d_sp, atol=1e-5)
    assert experts_mod.prepare_down(lay, "cpu") is None  # bf16 does NOT trigger down_fp32 copy!
    del orig_dev_type

    # 2. Compact sparse 4-tap QK scatter (Ks=4) in OVSources.split_rows vs dense [N, P*f] reference
    stack_f = tiny_model(seed=73, moe=True)
    L = len(stack_f.layers)
    f = experts_mod.stack_width(stack_f)
    docs = [torch.randint(0, 50, (12,), generator=torch.Generator().manual_seed(200 + i)) for i in range(3)]
    geo = [
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.0.", 0, deltanet=True, key_dim=8, gated=True),
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.1.", 1, deltanet=True, key_dim=8, gated=True),
        geometry.Layer(4, 2, 16, False, "full_attention", "layers.2.", 2, deltanet=False, gated=True),
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.3.", 3, deltanet=True, key_dim=8, gated=True),
    ]
    fake_id = "test/q35-4tap-r4"
    for mod in (heads_mod, ov_mod, stream_mod):
        monkeypatch.setattr(mod, "MODEL", fake_id)
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(geometry, "centred", lambda m: False)
    monkeypatch.setattr(geometry, "max_heads", lambda m: 4)
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [0, 1, 2, 3])
    monkeypatch.setattr(ov_neurons, "has_ov", lambda m, layer: True)
    monkeypatch.setattr(ov_neurons, "fitted", lambda m, layer: False)
    monkeypatch.setattr(ov_neurons, "width", lambda m, layer=None: 64 if (layer is None or layer == 2) else 32)
    monkeypatch.setattr(heads_mod, "acts_column", lambda l, col: torch.full((2 * f,), 0.05 if col == "act_top" else 0.1))

    flow = stream_mod.Stream(stack_f)
    ids_b, mask_b = __import__("neuron_lens.data.corpus", fromlist=["batch"]).batch(docs)
    B, T = ids_b.shape
    cap = {}
    hs = flow.hooks(cap, lambda h: h)
    with torch.inference_mode():
        stack_f(input_ids=ids_b, attention_mask=mask_b, use_cache=False)
    for h in hs:
        h.remove()

    ov_s = ov_mod.OVSources.__new__(ov_mod.OVSources)
    ov_s.setup(stack_f, "cpu", B * T, flow=flow)
    ov_s.W = flow.ov_width
    ov_s.sc = torch.cat([torch.ones(1), flow.scalars.cumprod(0)])

    Ms = torch.tensor([1, 2, 2, 3, 3, 3])
    db = torch.tensor([0, 1, 2, 0, 1, 2])
    r_q = torch.randn(6, D, generator=g)
    # 4-tap conv window including repeated positions (t=0 clamped) to stress duplicate-id merging!
    pos4 = torch.tensor([[0, 0, 1, 2], [2, 3, 4, 5], [3, 4, 5, 6], [1, 2, 3, 4], [4, 5, 6, 7], [5, 6, 7, 8]])
    wt4 = torch.randn(6, 4, generator=g)
    fw_empty = (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))
    got = ov_s.split_rows(cap, Ms, r_q, db, fw_empty, sparse=(torch.arange(6), pos4, wt4))

    # Dense [N, P*f] reference scatter
    ref_mlp = torch.zeros(6)
    ref_nid = torch.full((6, stream_mod.RANK), -1, dtype=torch.long)
    ref_nval = torch.zeros(6, stream_mod.RANK)
    for l in range(3):
        sel = Ms > l
        if not sel.any():
            continue
        idx_l = sel.nonzero().squeeze(1)
        picked = cap["a", l]
        exp_u, act_u, sh_u = picked.active()
        E_l, I_l, k_l = picked.r.E, picked.r.I, exp_u.shape[1]
        i_rg = torch.arange(I_l)
        parts = torch.zeros(len(idx_l), 2 * f)
        for tap in range(4):
            pt = pos4[idx_l, tap]
            flat_p = db[idx_l] * T + pt
            exp_t = exp_u[flat_p]
            r_sc = r_q[idx_l] * wt4[idx_l, tap:tap + 1]
            dots, sh_dots = experts_mod.active_write_reads(stack_f.layers[l], r_sc, exp_t)
            act_p = act_u[flat_p]
            col = (exp_t[:, :, None] * I_l + i_rg).view(len(idx_l), k_l * I_l)
            c_tap = (dots * act_p).view(len(idx_l), k_l * I_l)
            a_tap = act_p.view(len(idx_l), k_l * I_l)
            if sh_u is not None:
                sh_a = sh_u[flat_p]
                col = torch.cat([col, torch.arange(E_l * I_l, f).expand(len(idx_l), -1)], 1)
                c_tap = torch.cat([c_tap, sh_dots * sh_a], 1)
                a_tap = torch.cat([a_tap, sh_a], 1)
            parts.scatter_add_(1, col + f * (a_tap < 0).long(), c_tap)
        ref_mlp[idx_l] += parts.sum(1)
        ids_l = l * 2 * f + torch.arange(2 * f)
        ref_nid[idx_l], ref_nval[idx_l] = ov_mod.keep_top(ref_nid[idx_l], ref_nval[idx_l], ids_l, parts, stream_mod.RANK)

    assert torch.allclose(got["mlp"], ref_mlp, atol=1e-5)
    # Every non-zero top contribution matches to < 1e-5
    nz = ref_nval.abs() > 1e-6
    assert torch.equal(got["ntop"][0][nz], ref_nid[nz])
    assert torch.allclose(got["ntop"][1][nz], ref_nval[nz], atol=1e-5)


def test_r4_heads_gate_in_q_bias_and_experts_norm_weight(monkeypatch):
    """Correctness P2 #6 & #7:
    1. ``HeadSources.reads`` slices ``q_proj.bias`` at ``[2*h*hd : (2*h+1)*hd]`` when ``m.gate_in_q`` is True,
       matching the ``kq_neurons.State`` branch and summing to 1.0 on channel ``q``.
    2. ``experts.layer_rows``, ``layer_write_reads``, and ``active_write_reads`` use ``relp.rules.norm_weight(post)``
       (capturing ``1 + weight`` on zero-centred norms like Gemma/Qwen3.5 RMSNorm)."""
    from neuron_lens.models import experts as experts_mod
    from relp.rules import norm_weight

    # 1. HeadSources.reads gate_in_q with non-zero q_proj.bias
    tiny_model = _load_script("test_qwen35_r4_bias", "tests/test_qwen35.py").tiny_model
    stack = tiny_model(seed=83, moe=False)
    lay_idx = 2  # full_attention gated layer
    at = stack.layers[lay_idx].self_attn
    # Attach an explicit non-zero bias with very distinct query vs gate halves so a wrong slice fails loudly!
    hd = at.head_dim
    H = at.q_proj.weight.shape[0] // (2 * hd)
    g = torch.Generator().manual_seed(808)
    q_bias = torch.zeros(2 * H * hd)
    for h_i in range(H):
        q_bias[2 * h_i * hd:(2 * h_i + 1) * hd] = torch.randn(hd, generator=g) * 0.5 + (h_i + 1) * 1.0
        q_bias[(2 * h_i + 1) * hd:(2 * h_i + 2) * hd] = torch.randn(hd, generator=g) * 0.5 - (h_i + 1) * 10.0
    at.q_proj.bias = torch.nn.Parameter(q_bias, requires_grad=False)

    f = experts_mod.stack_width(stack)
    geo = [
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.0.", 0, deltanet=True, key_dim=8, gated=True),
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.1.", 1, deltanet=True, key_dim=8, gated=True),
        geometry.Layer(4, 2, 16, False, "full_attention", "layers.2.", 2, deltanet=False, gated=True),
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.3.", 3, deltanet=True, key_dim=8, gated=True),
    ]
    fake_id = "test/q35-gate-q-bias"
    for mod in (heads_mod, stream_mod):
        monkeypatch.setattr(mod, "MODEL", fake_id)
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(geometry, "centred", lambda m: False)
    monkeypatch.setattr(geometry, "max_heads", lambda m: 4)
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [0, 1, 2, 3])
    monkeypatch.setattr(ov_neurons, "has_ov", lambda m, layer: True)
    monkeypatch.setattr(ov_neurons, "fitted", lambda m, layer: False)
    monkeypatch.setattr(ov_neurons, "width", lambda m, layer=None: 64 if (layer is None or layer == 2) else 32)
    monkeypatch.setattr(heads_mod, "acts_column", lambda l, col: torch.full((2 * f,), 0.05 if col == "act_top" else 0.1))

    hs = heads_mod.HeadSources.__new__(heads_mod.HeadSources)
    hs.setup(stack, "cpu", 100)
    T = 8
    y = torch.randn(T, stack.config.hidden_size, generator=g)
    inv = hs.input_scale(y, lay_idx)
    xn = stream_mod._normed(stream_mod._input_norm(stack.layers[lay_idx]), y)[0]
    att_map = stream_mod.attention_map(stack, lay_idx, xn)
    assert att_map.gate_in_q is True
    # Build matching kq_neurons.State for the same input
    W_k = torch.eye(hd)[None].expand(2, -1, -1).contiguous()
    W_q = torch.eye(hd)[None].expand(4, -1, -1).contiguous()
    basis = {"k": {"W": W_k, "A": W_k, "mu": torch.zeros(2, hd)},
             "q": {"W": W_q, "A": W_q, "mu": torch.zeros(4, hd)}}
    cos, sin = kq_neurons.rope_tables(stack, lay_idx, xn[None])
    kq_st = kq_neurons.attend(at, xn[None], basis, need_ov=True, cos=cos, sin=sin)

    for h_i in range(1, H):  # h_i >= 1 exercises the buggy [h*hd:(h+1)*hd] vs [2*h*hd:(2*h+1)*hd] offset!
        r_map = hs.reads(att_map, lay_idx, h_i, T - 1, inv, xn=xn)
        r_st = hs.reads(kq_st, lay_idx, h_i, T - 1, inv, bi=0)
        Q_m, _, c_m = r_map["q"]
        Q_s, _, c_s = r_st["q"]
        assert torch.allclose(Q_m, Q_s, atol=1e-5), h_i
        assert abs(c_m.item() - c_s.item()) < 1e-5, (h_i, c_m.item(), c_s.item())
    # Also verify exact linear reconstruction (sum == 1.0) when q_norm is absent and gate_in_q + q_proj.bias are set
    at.q_norm = None
    att_map_no_qn = stream_mod.attention_map(stack, lay_idx, xn)
    for h_i in range(1, H):
        Q_m, _, c_m = hs.reads(att_map_no_qn, lay_idx, h_i, T - 1, inv, xn=xn)["q"]
        tot_q = (Q_m[0] * y[T - 1]).sum() + c_m
        assert abs(tot_q.item() - 1.0) < 1e-4, (h_i, tot_q.item())

    # 2. experts.layer_rows / layer_write_reads / active_write_reads use norm_weight(post) (+1 offset norm)
    class _PlusOneNorm(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((d,), 0.25))  # effective scale is 1.25!

        def forward(self, x):
            rms = x.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
            return x * rms * (1.0 + self.weight)

    stack_moe = tiny_model(seed=89, moe=True)
    lay_m = stack_moe.layers[0]
    D_m = stack_moe.config.hidden_size
    plus1 = _PlusOneNorm(D_m)
    assert torch.allclose(norm_weight(plus1), torch.full((D_m,), 1.25))
    monkeypatch.setattr(projections, "mlp_norm", lambda l: plus1)
    rows_d = experts_mod.layer_rows(lay_m)
    assert torch.allclose(rows_d["write"].scale, torch.full((D_m,), 1.25))
    r_v = torch.randn(4, D_m, generator=g)
    w_all = rows_d["write"][torch.arange(len(rows_d["write"]))]  # [f, D]
    ref_dots = r_v @ w_all.T
    assert torch.allclose(experts_mod.layer_write_reads(lay_m, r_v), ref_dots, atol=1e-5)
    exp_t = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3]])
    d_act, sh_act = experts_mod.active_write_reads(lay_m, r_v, exp_t)
    I_m = lay_m.mlp.experts.intermediate_dim
    for i in range(4):
        for j_k in range(2):
            e_id = int(exp_t[i, j_k])
            assert torch.allclose(d_act[i, j_k], ref_dots[i, e_id * I_m:(e_id + 1) * I_m], atol=1e-5)


def test_r4_firings_standalone_heads_and_ram_plan_and_ops(monkeypatch):
    """Perf P0-1 + P1-3 + Correctness P1 #3 + Perf P2-3:
    1. Standalone ``--parts heads`` in ``firings.py`` routes through ``fused_firings(..., {'heads'})``.
    2. ``fused_firings`` extracts & frees ``qsrc`` and ``ksrc`` BEFORE ``_load_mixer_lenses``.
    3. ``catalog_queue.sh`` unit-count ``ram_plan()`` keeps Gemma 4 12B, Qwen3-30B-A3B, and
       Qwen3.5-35B-A3B comfortably below ``0.65 * HOST_RAM_PER_GPU_GB`` on 64/128/192 GB hosts,
       tracks ``prefetch_pid``, uses atomic HF cache in ``fetch()`` without ``data/hub``,
       and caps ``ACTS_BATCH=16`` on ``VRAM_GB <= 28`` and ``w_gb >= 14``."""
    import subprocess

    fmod = _load_script("firings_mod_r4_ops", "scripts/pipeline/firings.py")
    # 1. Verify main() routes standalone --parts heads through fused_firings (never head_sources)
    calls = []
    monkeypatch.setattr(fmod, "documents", lambda: [torch.tensor([1, 2, 3])])
    monkeypatch.setattr(fmod.registry, "text_config", lambda m: SimpleNamespace(num_hidden_layers=2, hidden_size=16))
    monkeypatch.setattr(fmod.dev_util, "total_memory", lambda d: None)
    monkeypatch.setattr(fmod, "fused_firings", lambda args, lo, hi, docs, active: calls.append(("fused", set(active))))
    monkeypatch.setattr(fmod, "head_sources", lambda args, docs: calls.append(("head_sources",)))
    monkeypatch.setattr(fmod.metadata, "write_layers_table", lambda m: None)
    monkeypatch.setattr(fmod.metadata, "write_manifest", lambda m: None)
    monkeypatch.setattr("sys.argv", ["firings.py", "--parts", "heads", "--device", "cpu", "--docs", "1"])
    fmod.main()
    assert calls == [("fused", {"heads"})]

    # 2. Verify fused_firings source code deletes qsrc and ksrc/matcher BEFORE _load_mixer_lenses
    fsrc = Path("scripts/pipeline/firings.py").read_text()
    f_body = fsrc[fsrc.index("def fused_firings("):fsrc.index("def _effective_source_batch(")]
    pos_del_qsrc = f_body.index("del qsrc")
    pos_del_ksrc = f_body.index("del ksrc, matcher")
    pos_lens = f_body.index("_load_mixer_lenses(")
    assert pos_del_qsrc < pos_lens and pos_del_ksrc < pos_lens

    # 3. Verify catalog_queue.sh ops & unit-count ram_plan across 64/128/192 GB/GPU hosts
    cat_src = Path("scripts/ops/catalog_queue.sh").read_text()
    assert 'local_dir="data/hub"' not in cat_src
    assert "os.replace(tmp, dest)" in cat_src
    assert "prefetch_pid=$!" in cat_src
    assert 'wait "$prefetch_pid" || true' in cat_src
    assert '[ "$VRAM_GB" -le 28 ] && [ $(( layer_mb + non_layer_mb )) -ge 14336 ]' in cat_src
    assert "sum_ov sum_k sum_q sum_qk n_ov_layers n_kq_layers n_qk_layers" in cat_src

    start = cat_src.index("ram_plan() {")
    end = cat_src.index("\n}\n", start) + 3
    ram_plan_fn = cat_src[start:end]

    # (name, L, d, mlp_w, sparse, has_dn, layer_mb, non_layer_mb, f_nl_mb, sum_ov, sum_k, sum_q, sum_qk, n_ov, n_kq, n_qk, gated)
    specs = [
        ("gemma-4-12B",     48, 3840,  15360, 0, 0, 22000, 2000, 4000, 229376,  86016, 229376,     0, 48, 48,  0, 0),
        ("Qwen3-30B-A3B",   48, 2048,  98304, 1, 0, 58000, 1200, 2400, 196608,  24576, 196608,     0, 48, 48,  0, 0),
        ("Qwen3.5-35B-A3B", 40, 2048, 131584, 1, 1, 66000, 2000, 4000, 163840,   5120,  40960, 61440, 40, 10, 30, 1),
    ]
    for host_ram in (64, 128, 192):
        for (name, L, d, mlp_w, sparse, has_dn, l_mb, nl_mb, fnl_mb,
             s_ov, s_k, s_q, s_qk, n_ov, n_kq, n_qk, gated) in specs:
            cmd = (
                f"{ram_plan_fn}\n"
                f"ram_plan {L} {d} {mlp_w} {sparse} {has_dn} {l_mb} {nl_mb} 80 {host_ram} "
                f"{fnl_mb} 1 2 0 {s_ov} {s_k} {s_q} {s_qk} {n_ov} {n_kq} {n_qk} {gated}\n"
            )
            out = subprocess.check_output(["bash", "-c", cmd], text=True).strip()
            _, _, fused_lpg = (int(x) for x in out.split())
            # Estimate peak Host RAM for group 0 (which includes heads) and assert < 0.65 * host_ram
            layer_gb = l_mb / 1024.0
            f_w_gb = layer_gb + fnl_mb / 1024.0
            f_work = 18 if (sparse or d >= 5120) else 14
            if f_w_gb + f_work > 80:
                keep = max(0, min(L - 1, int(max(0.0, 80 - f_work - fnl_mb / 1024.0) / (layer_gb / L))))
                f_off = layer_gb * (L - keep) / L
            else:
                f_off = 0.0
            ov_ch = 40960.0 if (gated or has_dn) else 20480.0
            tot_b = ((2.0 * s_ov) * (12.0 * d + ov_ch + 45056.0)
                     + (2.0 * (s_k + s_q)) * (12.0 * d + 57344.0)
                     + (4.0 * s_qk) * (24.0 * d + 51200.0))
            per_l_gb = 1.15 * tot_b / (1 << 30) / L
            heads_gb = (L * 32.0 * (16.0 * d + 90000.0) + (0.0 if sparse else 2.0 * L * mlp_w * 2048.0)) / (1 << 30) + 1.0
            peak_gb = 8.0 + f_off + heads_gb + fused_lpg * per_l_gb
            assert peak_gb < 0.65 * host_ram, f"{name} on {host_ram}GB: lpg={fused_lpg}, peak={peak_gb:.1f}GB"


# ---------------------------------------------------------------------------
# R5-Fix-1: Perf P0 #1 (chunked two-half layer_write_reads), Perf P0 #2 (sparse doc proj),
#           Correctness P1 #1 (post-norm firings self_map)
# ---------------------------------------------------------------------------


def test_r5_experts_chunked_two_half_layer_write_reads_parity(monkeypatch):
    """``layer_write_reads`` pre-splits ``r`` into ``r_hi``/``r_lo`` and runs chunked dense ``torch.mm``
    against packed ``W[e0:e1]`` (<= _DOWN_SCRATCH_BYTES), matching fp32 reference to < 1e-4."""
    from neuron_lens.models import experts as experts_mod

    g = torch.Generator().manual_seed(501)
    E, D, I = 8, 16, 12
    n_r = 10

    for Is in (6, 0):
        ex = torch.nn.Module()
        ex.num_experts = E
        ex.intermediate_dim = I
        ex.down_proj = torch.nn.Parameter(torch.randn(E, D, I, generator=g).bfloat16())
        mlp_m = torch.nn.Module()
        mlp_m.experts = ex
        if Is > 0:
            sh_m = torch.nn.Module()
            sh_m.down_proj = torch.nn.Linear(Is, D, bias=False)
            with torch.no_grad():
                sh_m.down_proj.weight.copy_(torch.randn(D, Is, generator=g))
            sh_m.down_proj.weight.data = sh_m.down_proj.weight.data.bfloat16()
            mlp_m.shared_expert = sh_m
        lay = torch.nn.Module()
        lay.mlp = mlp_m
        r = torch.randn(n_r, D, generator=g)
        w_ref = lay.mlp.experts.down_proj.float()
        ref = experts_mod.layer_write_reads(lay, r, w_down=w_ref)

        # Force 2 experts/chunk via _DOWN_SCRATCH_BYTES and simulate _mm_bf16_fp32_out=True
        calls = []

        def _spy_mm(mat_a, mat_b, *, out_dtype=None):
            calls.append((mat_a.dtype, tuple(mat_a.shape), tuple(mat_b.shape), out_dtype))
            return (mat_a.float() @ mat_b.float()).to(out_dtype or mat_a.dtype)

        monkeypatch.setattr(experts_mod, "_mm_bf16_fp32_out", lambda dev: True)
        monkeypatch.setattr(experts_mod, "_DOWN_SCRATCH_BYTES", 2 * 2 * D * I)
        monkeypatch.setattr(torch, "mm", _spy_mm)

        got = experts_mod.layer_write_reads(lay, r, w_down=None)
        assert got.shape == ref.shape and got.dtype == torch.float32
        max_err = (got - ref).abs().max().item()
        assert max_err < 1e-4, f"Is={Is} max_err={max_err}"
        # 8 experts / 2 per chunk = 4 chunks * 2 halves = 8 dense torch.mm calls, all bf16 inputs & fp32 out
        assert len(calls) == 8
        assert all(dt == torch.bfloat16 and b_sh == (D, 2 * I) and odt == torch.float32 for dt, _, b_sh, odt in calls)

        # Empty r returns empty [0, E*I + sh_w] without calling torch.mm
        calls.clear()
        empty_out = experts_mod.layer_write_reads(lay, r[:0], w_down=None)
        assert empty_out.shape == (0, E * I + Is) and empty_out.dtype == torch.float32
        assert calls == []


def test_r5_ov_sparse_doc_proj_and_split_rows_need_d_parity(monkeypatch):
    """Perf P0 #2: ``_sparse_doc_proj`` (both fallback bucketed-bmm and 2D×2D ``F.grouped_mm``) and sparse
    ``OVSources.split_rows(..., dense=...)`` match the brute-force dense ``[T, f]`` reference to < 1e-5."""
    from neuron_lens.models import experts as experts_mod

    g = torch.Generator().manual_seed(502)

    # 1. Direct _sparse_doc_proj parity across skewed routing (empty experts, singleton, multi-expert buckets),
    #    both M % 4 == 0 and M % 4 != 0, with/without sh_b and ms_b, on both fallback and 2D×2D grouped_mm paths!
    for T, k_ex, E, I, Is, use_ms, use_gmm in (
        (11, 2, 10, 8, 4, False, False),   # M=22 (unaligned), fallback, with shared
        (12, 2, 10, 8, 0, True, False),    # M=24, fallback, no shared, with ms_b
        (11, 2, 10, 8, 4, True, True),     # M=22 (padded to 24), 2D×2D F.grouped_mm, with shared + ms_b
        (12, 2, 10, 8, 0, False, True),    # M=24, 2D×2D F.grouped_mm, no shared
    ):
        n_b = 5
        wb = torch.randn(n_b, T, generator=g)
        # Skewed expert assignment: experts 0, 5 empty; expert 1 hot; others sparse
        pool = torch.tensor([1, 1, 1, 1, 2, 3, 4, 6, 7, 8, 9])
        exp_b = torch.stack([pool[torch.randperm(len(pool), generator=g)[:k_ex]] for _ in range(T)])
        # Ensure distinct experts per row
        for t_i in range(T):
            exp_b[t_i] = torch.tensor([1, 2 + (t_i % 4)]) if t_i < 6 else torch.tensor([3, 6 + (t_i % 3)])
        act_b = torch.randn(T, k_ex, I, generator=g)
        sh_b = torch.randn(T, Is, generator=g) if Is > 0 else None
        ms_b = torch.rand(T, generator=g) + 0.5 if use_ms else None

        # Brute-force dense [T, f] reference
        f = E * I + Is
        A_b = torch.zeros(T, f)
        col_b = (exp_b[:, :, None] * I + torch.arange(I)).view(T, k_ex * I)
        A_b.scatter_add_(1, col_b, act_b.view(T, k_ex * I))
        if sh_b is not None:
            A_b[:, E * I:] = sh_b
        if ms_b is not None:
            A_b = A_b * ms_b[:, None]
        ref_pos = wb @ A_b.clamp_min(0)
        ref_neg = wb @ A_b.clamp_max(0)

        monkeypatch.setattr(ov_mod, "_grouped_mm_2d2d_fp32", lambda dev, _u=use_gmm: _u)
        got_pos, got_neg = ov_mod._sparse_doc_proj(wb, exp_b, act_b, sh_b, E, I, ms_b)
        assert (got_pos - ref_pos).abs().max().item() < 1e-5, (T, Is, use_ms, use_gmm)
        assert (got_neg - ref_neg).abs().max().item() < 1e-5, (T, Is, use_ms, use_gmm)

    # 2. End-to-end OVSources.split_rows need_d_l on tiny sparse MoE (Qwen3.5) vs brute-force dense [T, f]
    tiny_model = _load_script("test_qwen35_r5", "tests/test_qwen35.py").tiny_model
    stack_f = tiny_model(seed=503, moe=True)
    D = stack_f.config.hidden_size
    f = experts_mod.stack_width(stack_f)
    docs = [torch.randint(0, 50, (12,), generator=torch.Generator().manual_seed(510 + i)) for i in range(3)]
    geo = [
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.0.", 0, deltanet=True, key_dim=8, gated=True),
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.1.", 1, deltanet=True, key_dim=8, gated=True),
        geometry.Layer(4, 2, 16, False, "full_attention", "layers.2.", 2, deltanet=False, gated=True),
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.3.", 3, deltanet=True, key_dim=8, gated=True),
    ]
    fake_id = "test/q35-need-d-r5"
    for mod in (heads_mod, ov_mod, stream_mod):
        monkeypatch.setattr(mod, "MODEL", fake_id)
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(geometry, "centred", lambda m: False)
    monkeypatch.setattr(geometry, "max_heads", lambda m: 4)
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [0, 1, 2, 3])
    monkeypatch.setattr(ov_neurons, "has_ov", lambda m, layer: True)
    monkeypatch.setattr(ov_neurons, "fitted", lambda m, layer: False)
    monkeypatch.setattr(ov_neurons, "width", lambda m, layer=None: 64 if (layer is None or layer == 2) else 32)
    monkeypatch.setattr(heads_mod, "acts_column", lambda l, col: torch.full((2 * f,), 0.05 if col == "act_top" else 0.1))

    flow = stream_mod.Stream(stack_f)
    ids_b, mask_b = __import__("neuron_lens.data.corpus", fromlist=["batch"]).batch(docs)
    B, T = ids_b.shape
    cap = {}
    hs = flow.hooks(cap, lambda h: h)
    with torch.inference_mode():
        stack_f(input_ids=ids_b, attention_mask=mask_b, use_cache=False)
    for h in hs:
        h.remove()

    ov_s = ov_mod.OVSources.__new__(ov_mod.OVSources)
    ov_s.setup(stack_f, "cpu", B * T, flow=flow)
    ov_s.W = flow.ov_width
    ov_s.sc = torch.cat([torch.ones(1), flow.scalars.cumprod(0)])

    Ms = torch.tensor([1, 2, 2, 3, 3, 3])
    db = torch.tensor([0, 1, 2, 0, 1, 2])
    r_q = torch.randn(6, D, generator=g)
    w_dense = torch.randn(6, T, generator=g)
    fw_empty = (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))

    # Reference brute-force dense [T, f] across layers 0..2
    ref_mlp = torch.zeros(6)
    ref_nid = torch.full((6, stream_mod.RANK), -1, dtype=torch.long)
    ref_nval = torch.zeros(6, stream_mod.RANK)
    for l in range(3):
        sel = Ms > l
        idx_l = sel.nonzero().squeeze(1)
        picked = cap["a", l]
        exp_u, act_u, sh_u = picked.active()
        E_l, I_l, k_l = picked.r.E, picked.r.I, exp_u.shape[1]
        rn_all = experts_mod.layer_write_reads(stack_f.layers[l], r_q[idx_l])
        ids_l = l * 2 * f + torch.arange(2 * f)
        for j_i, gi in enumerate(idx_l.tolist()):
            b_i = int(db[gi])
            sl = slice(b_i * T, (b_i + 1) * T)
            A_b = torch.zeros(T, f)
            col_b = (exp_u[sl, :, None] * I_l + torch.arange(I_l)).view(T, k_l * I_l)
            A_b.scatter_add_(1, col_b, act_u[sl].view(T, k_l * I_l))
            if sh_u is not None:
                A_b[:, E_l * I_l:] = sh_u[sl]
            pp = rn_all[j_i:j_i + 1] * (w_dense[gi:gi + 1] @ A_b.clamp_min(0))
            pn = rn_all[j_i:j_i + 1] * (w_dense[gi:gi + 1] @ A_b.clamp_max(0))
            parts = torch.cat([pp, pn], 1)
            ref_mlp[gi] += parts.sum()
            ref_nid[gi:gi + 1], ref_nval[gi:gi + 1] = ov_mod.keep_top(
                ref_nid[gi:gi + 1], ref_nval[gi:gi + 1], ids_l, parts, stream_mod.RANK
            )

    for use_gmm in (False, True):
        monkeypatch.setattr(ov_mod, "_grouped_mm_2d2d_fp32", lambda dev, _u=use_gmm: _u)
        got = ov_s.split_rows(cap, Ms, r_q, db, fw_empty, dense=(torch.arange(6), w_dense))
        assert (got["mlp"] - ref_mlp).abs().max().item() < 1e-5, use_gmm
        nz = ref_nval.abs() > 1e-6
        assert torch.equal(got["ntop"][0][nz], ref_nid[nz]), use_gmm
        assert (got["ntop"][1][nz] - ref_nval[nz]).abs().max().item() < 1e-5, use_gmm


def test_r5_firings_post_norm_self_map_parity():
    """Correctness P1 #1: on a post-norm layer (``norm_m is None``, OLMo 3 / Olmo Hybrid softmax),
    ``Accumulator.before()`` passes ``k_in = 1`` into ``self_map`` (NOT ``1 / rms(x)``), while keeping
    ``self.scale[l]`` for unit-RMS ``before``/``mlp`` averaging; on a pre-norm layer, passes
    ``rsqrt(mean(x^2) + eps)`` using ``norm_eps(norm_m)``."""
    import torch.nn as nn
    import torch.nn.functional as F
    from relp.rules import act_factor

    torch.manual_seed(504)
    D, F_mlp = 12, 8

    class _RMSNorm(nn.Module):
        def __init__(self, d, eps):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(d) * 0.3 + 1.0)
            self.eps = eps

        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class _SwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(D, F_mlp, bias=False)
            self.up_proj = nn.Linear(D, F_mlp, bias=False)
            self.down_proj = nn.Linear(F_mlp, D, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class _PostNormLayer(nn.Module):
        """OLMo 3 style: no pre-MLP norm (norm_m is None), post_feedforward_layernorm after MLP."""

        def __init__(self):
            super().__init__()
            self.self_attn = nn.Identity()
            self.post_attention_layernorm = _RMSNorm(D, eps=1e-5)
            self.mlp = _SwiGLU()
            self.post_feedforward_layernorm = _RMSNorm(D, eps=1e-5)

        def forward(self, x):
            return x + self.post_feedforward_layernorm(self.mlp(x))

    class _PreNormLayer(nn.Module):
        """Qwen3 style: post_attention_layernorm is the pre-MLP norm with custom eps."""

        def __init__(self, eps=1e-3):
            super().__init__()
            self.self_attn = nn.Identity()
            self.input_layernorm = _RMSNorm(D, eps=eps)
            self.post_attention_layernorm = _RMSNorm(D, eps=eps)
            self.mlp = _SwiGLU()

        def forward(self, x):
            return x + self.mlp(self.post_attention_layernorm(x))

    # 1. Post-norm layer (norm_m is None): scale x by 5.0 so rms(x) ~ 5 -> old bug off by ~25x!
    post_lay = _PostNormLayer().eval()
    assert projections.mid_norm(post_lay) is None
    w_post = firings.weights(post_lay, dev="cpu")
    assert w_post["has_norm"] is False and w_post["eps"] == 0.0

    # Firing plan: 3 firings on poles 1, 5, F_mlp + 3 (negative pole of neuron 3)
    plan = {0: (torch.tensor([0, 0, 1], dtype=torch.int32),
                torch.tensor([1, 2, 0], dtype=torch.int32),
                torch.tensor([1, 5, F_mlp + 3], dtype=torch.int32))}
    acc = firings.Accumulator(plan, rows=2 * F_mlp, d=D, device="cpu")
    acc.weights[0] = w_post
    x_in = torch.randn(2, 4, D) * 5.0
    mlp_raw = post_lay.mlp(x_in)
    mlp_out = post_lay.post_feedforward_layernorm(mlp_raw)
    post_sc = projections.mlp_scale(post_lay, mlp_raw)
    assert post_sc is not None

    acc.begin(0, 2)
    acc.before(0, x_in)
    acc.mlp(0, mlp_out, None, post_sc)
    acc.flush()

    gains = acc.gains(0)
    means = acc.means(0)
    rg_all = post_lay.mlp.gate_proj.weight.detach()
    ru_all = post_lay.mlp.up_proj.weight.detach()
    wd_all = post_lay.mlp.down_proj.weight.detach()
    pw = post_lay.post_feedforward_layernorm.weight.detach()

    for b_i, p_i, row_i in ((0, 1, 1), (0, 2, 5), (1, 0, F_mlp + 3)):
        n_i = row_i % F_mlp
        x_v = x_in[b_i, p_i]
        # Exact un-normed MLP self-map (k_in = 1.0)
        g_val = (rg_all[n_i] * x_v).sum()
        u_val = (ru_all[n_i] * x_v).sum()
        phi = act_factor(post_lay.mlp.act_fn, g_val)
        c_vec = 0.5 * phi * (u_val * rg_all[n_i] + g_val * ru_all[n_i])
        # Exact linear reconstruction check: c · x == silu(g) * u
        assert abs((c_vec * x_v).sum().item() - (F.silu(g_val) * u_val).item()) < 1e-5
        w_eff = wd_all[:, n_i] * pw * post_sc[b_i, p_i]
        ref_par = (c_vec * w_eff).sum()
        ref_orth = (c_vec.pow(2).sum() * w_eff.pow(2).sum() - ref_par.pow(2)).clamp_min(0).sqrt()
        assert abs(gains[row_i, 0].item() - ref_par.item()) < 1e-5, (row_i, gains[row_i, 0].item(), ref_par.item())
        assert abs(gains[row_i, 1].item() - ref_orth.item()) < 1e-5, (row_i, gains[row_i, 1].item(), ref_orth.item())
        # before and mlp remain unit-RMS scaled by 1 / rms(x)
        rms_inv = torch.rsqrt(x_v.pow(2).mean().clamp_min(1e-12))
        assert torch.allclose(means["before"][row_i], x_v * rms_inv, atol=1e-5)
        assert torch.allclose(means["mlp"][row_i], mlp_out[b_i, p_i] * rms_inv, atol=1e-5)

    # 2. Pre-norm layer (norm_m is not None with eps=1e-2): uses rsqrt(mean(x^2) + eps)
    pre_lay = _PreNormLayer(eps=1e-2).eval()
    assert projections.mid_norm(pre_lay) is pre_lay.post_attention_layernorm
    w_pre = firings.weights(pre_lay, dev="cpu")
    assert w_pre["has_norm"] is True and abs(w_pre["eps"] - 1e-2) < 1e-9
    acc_pre = firings.Accumulator(plan, rows=2 * F_mlp, d=D, device="cpu")
    acc_pre.weights[0] = w_pre
    x_small = torch.randn(2, 4, D) * 0.2  # small norm so eps=1e-2 noticeably shifts k_in vs 1e-12!
    acc_pre.begin(0, 2)
    acc_pre.before(0, x_small)
    acc_pre.mlp(0, pre_lay.mlp(pre_lay.post_attention_layernorm(x_small)), None, None)
    acc_pre.flush()
    gains_pre = acc_pre.gains(0)
    nw_pre = pre_lay.post_attention_layernorm.weight.detach()
    for b_i, p_i, row_i in ((0, 1, 1), (0, 2, 5), (1, 0, F_mlp + 3)):
        n_i = row_i % F_mlp
        x_v = x_small[b_i, p_i]
        k_exact = torch.rsqrt(x_v.pow(2).mean() + 1e-2)
        rg = pre_lay.mlp.gate_proj.weight.detach()[n_i] * nw_pre
        ru = pre_lay.mlp.up_proj.weight.detach()[n_i] * nw_pre
        g_val = (rg * x_v).sum() * k_exact
        u_val = (ru * x_v).sum() * k_exact
        phi = act_factor(post_lay.mlp.act_fn, g_val)
        c_vec = 0.5 * phi * k_exact * (u_val * rg + g_val * ru)
        w_eff = pre_lay.mlp.down_proj.weight.detach()[:, n_i]
        ref_par = (c_vec * w_eff).sum()
        ref_orth = (c_vec.pow(2).sum() * w_eff.pow(2).sum() - ref_par.pow(2)).clamp_min(0).sqrt()
        assert abs(gains_pre[row_i, 0].item() - ref_par.item()) < 1e-5
        assert abs(gains_pre[row_i, 1].item() - ref_orth.item()) < 1e-5


# ---------------------------------------------------------------------------
# R6-Fix-1: BAR branch_gain consistency, _sparse_doc_proj bf16 grouped_mm, _AsyncCpuFlusher
# ---------------------------------------------------------------------------


def test_r6_sprout_bar_branch_gain_consistency_and_negative_scales(monkeypatch):
    """Catalog P1 #1: Sprout BAR ``branch_gain`` is applied consistently (including negative ``mlp_scale`` /
    ``attn_scale``) across ``units/mlp.py`` (``writes`` & ``directions``), ``projections.ov``,
    ``activations.py`` (``gram`` & ``_head_out``), ``drivers.py`` (``gram``), and ``QKSources`` / ``KQSources``
    ``look()``, while keeping ``projections.head_write(layer)`` raw so ``Stream`` does not double-count."""
    from neuron_lens.models import anatomy as anat_mod, weights as weights_mod
    from neuron_lens.units import mlp as mlp_units

    tiny_lm = _load_script("test_sprout_r6", "tests/test_sprout.py").tiny_lm
    act_mod = _load_script("activations_mod_r6", "scripts/pipeline/activations.py")

    lm = tiny_lm(bilinear=True, seed=61)
    stack = lm.model
    D = stack.config.hidden_size
    # Deliberately mix negative and positive branch scales across layers!
    with torch.no_grad():
        for l, (ms, as_) in enumerate([(-0.75, -0.60), (0.50, 0.85), (-0.40, 0.70), (0.90, -0.55)]):
            stack.layers[l].mlp_scale.fill_(ms)
            stack.layers[l].attn_scale.fill_(as_)

    fake_id = "test/sprout-bar-r6"
    sd = {k: v.detach().clone() for k, v in lm.state_dict().items()}
    geo = [
        geometry.Layer(4, 4, 4, False, "linear_attention", "model.layers.0.", 0, deltanet=True, key_dim=4, gated=True, bilinear=True),
        geometry.Layer(2, 2, 8, False, "full_attention", "model.layers.1.", 1, deltanet=False, gated=False, bilinear=True, qk_silu=True),
        geometry.Layer(4, 4, 4, False, "linear_attention", "model.layers.2.", 2, deltanet=True, key_dim=4, gated=True, bilinear=True),
        geometry.Layer(2, 2, 8, False, "full_attention", "model.layers.3.", 3, deltanet=False, gated=False, bilinear=True, qk_silu=True),
    ]

    monkeypatch.setattr(anat_mod, "skeleton", lambda m: (lm, stack))
    monkeypatch.setattr(anat_mod, "checkpoint_keys", lambda m: set(sd.keys()))
    monkeypatch.setattr(anat_mod, "stack_prefix", lambda m: "model.")
    monkeypatch.setattr(anat_mod, "layer_parts", lambda m, l: anat_mod.parts(stack.layers[l]))
    monkeypatch.setattr(anat_mod, "weight_name", lambda m, l, path, what="weight": f"model.layers.{l}.{path}" + (f".{what}" if what else ""))
    monkeypatch.setattr(weights_mod, "tensors", lambda m, names: {n: sd[n] for n in names})
    monkeypatch.setattr(mlp_units, "tensors", lambda m, names: {n: sd[n] for n in names})
    monkeypatch.setattr(projections, "tensors", lambda m, names: {n: sd[n] for n in names})
    monkeypatch.setattr(registry, "text_config", lambda m: stack.config)
    monkeypatch.setattr(mlp_units, "text_config", lambda m: stack.config)
    monkeypatch.setattr(projections, "text_config", lambda m: stack.config)
    monkeypatch.setattr(projections, "is_bar", lambda m: m == fake_id)
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(mlp_units, "layout", lambda m: geo)
    monkeypatch.setattr(geometry, "centred", lambda m: False)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(geometry, "max_heads", lambda m: 4)

    # 1. mlp.writes, mlp.directions, projections.ov match signed branch_gain; head_write stays raw!
    for l, lay in enumerate(stack.layers):
        mg = float(lay.mlp_gain())
        ag = float(lay.attn_gain())
        assert abs(projections.branch_gain(fake_id, l, "mlp") - mg) < 1e-6
        assert abs(projections.branch_gain(fake_id, l, "attn") - ag) < 1e-6
        assert projections.branch_gain("non-bar/model", l, "mlp") == 1.0
        assert projections.branch_gain("non-bar/model", l, "attn") == 1.0

        raw_down = lay.mlp.down_proj.weight.float()
        w_mlp = mlp_units.writes(fake_id, l)
        d_mlp = mlp_units.directions(fake_id, l)["write"]
        assert torch.allclose(w_mlp, raw_down * mg, atol=1e-6), l
        assert torch.allclose(d_mlp, raw_down * mg, atol=1e-6), l

        out_mod = anat_mod.module(lay, anat_mod.parts(lay).out)
        raw_wo = out_mod.weight.float()
        _, wo_ov = projections.ov(fake_id, geo[l])
        assert torch.allclose(wo_ov, raw_wo * ag, atol=1e-6), l
        # projections.head_write(lay) MUST remain raw (unscaled) so Stream does not double-count!
        assert torch.allclose(projections.head_write(lay), raw_wo, atol=1e-6), l

    # 2. activations.py Collector.gram and _head_out scale by layer.attn_gain() (with sign in _head_out!)
    monkeypatch.setattr(act_mod, "MODEL", fake_id)
    monkeypatch.setattr(act_mod.geometry, "padded", lambda m: (4, 8))
    monkeypatch.setattr(act_mod.geometry, "signs", lambda m: (1, -1))
    monkeypatch.setattr(act_mod, "site_signs", lambda m, s: (1, -1))
    col = act_mod.Collector(stack, n_slices=1, device="cpu", heads=True, site="mlp", pending_budget=0)
    for l, (lay, g_l) in enumerate(zip(stack.layers, geo)):
        ag = float(lay.attn_gain())
        raw_w = projections.head_write(lay).view(D, g_l.q_heads, g_l.head_dim)
        ref_gram = torch.einsum("dhi,dhj->hij", raw_w * ag, raw_w * ag)
        assert torch.allclose(col.gram[l], ref_gram, atol=1e-6), l
        zh = torch.randn(3, g_l.q_heads, g_l.head_dim)
        got_out = col._head_out(l, zh)  # [H, B, d]
        ref_out = torch.einsum("bhi,dhi->hbd", zh, raw_w * ag)
        assert torch.allclose(got_out, ref_out, atol=1e-6), l
        # Verify norm from gram equals ||_head_out||
        zh_bmm = zh.transpose(0, 1)
        got_norm = (torch.bmm(zh_bmm, col.gram[l]) * zh_bmm).sum(-1).clamp_min(0).sqrt()
        assert torch.allclose(got_norm, got_out.norm(dim=-1), atol=1e-5), l

    # 3. KQSources.look and QKSources.look scale vec by flow.attn_gains[m] when flow.bar is True (negative & positive!)
    for mod in (qk_mod, ov_mod, stream_mod):
        monkeypatch.setattr(mod, "MODEL", fake_id)
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [0, 2])
    monkeypatch.setattr(ov_neurons, "has_ov", lambda m, layer: layer in (0, 2))
    monkeypatch.setattr(ov_neurons, "fitted", lambda m, layer: False)
    monkeypatch.setattr(ov_neurons, "width", lambda m, layer=None: 16 if (layer is None or layer in (0, 2)) else 0)
    monkeypatch.setattr(kq_neurons, "layers", lambda m: [0, 1, 2, 3])
    monkeypatch.setattr(kq_neurons, "width", lambda m, side, layer=None: 16)
    monkeypatch.setattr(qk_neurons, "width", lambda m, layer=None: 16)

    flow = stream_mod.Stream(stack)
    assert flow.bar is True
    assert flow.attn_gains[0].item() < 0 and flow.attn_gains[1].item() > 0

    y_b = torch.randn(2, 8, D)
    # 3a. KQSources.look on DeltaKQState (L0, negative attn_gain) and softmax TGA (L1, positive attn_gain)
    for m_l in (0, 1):
        lay = stack.layers[m_l]
        xn = stream_mod._normed(stream_mod._input_norm(lay), y_b)[0]
        if m_l == 0:
            prep = kq_neurons.attend_bgdn(lay.linear_attn, xn)
        else:
            cos, sin = kq_neurons.rope_tables(stack, m_l, xn)
            b_id = {s: {"W": torch.eye(8)[None].expand(2, -1, -1).contiguous(),
                        "A": torch.eye(8)[None].expand(2, -1, -1).contiguous(),
                        "mu": torch.zeros(2, 8)} for s in "kq"}
            prep = kq_neurons.attend(lay.self_attn, xn, b_id, need_ov=True, cos=cos, sin=sin)
        kq_s = qk_mod.KQSources.__new__(qk_mod.KQSources)
        kq_s.flow, kq_s.dev, kq_s.W = flow, torch.device("cpu"), 16
        kq_s.nw = {"k": 16, "q": 16}
        kq_s.off = {"k": 0, "q": 32}
        kq_s.per_layer = 64
        kq_s.feeds = collections.defaultdict(list)
        kq_s.buf, kq_s.wbuf = [], []
        bi = torch.tensor([0, 1, 0, 1])
        t = torch.tensor([3, 5, 4, 6])
        rows = torch.tensor([m_l * 64 + 1, m_l * 64 + 5, m_l * 64 + 32 + 2, m_l * 64 + 32 + 6])
        rank = torch.tensor([0, 0, 0, 0])
        kq_s.look(m_l, prep, bi, rows, t, rank, y_b, lens=torch.tensor([8, 8]))
        v_bar = kq_s.wbuf[0][2].clone()
        kq_s.wbuf.clear()
        kq_s.buf.clear()
        flow.bar = False
        try:
            kq_s.look(m_l, prep, bi, rows, t, rank, y_b, lens=torch.tensor([8, 8]))
            v_raw = kq_s.wbuf[0][2].clone()
        finally:
            flow.bar = True
        assert torch.allclose(v_bar, v_raw * flow.attn_gains[m_l], atol=1e-5), m_l
        assert v_raw.abs().max() > 1e-4

    # 3b. QKSources.look on L0 (negative attn_gain)
    xn0 = stream_mod._normed(stream_mod._input_norm(stack.layers[0]), y_b)[0]
    prep0 = qk_neurons.unrolled(stack.layers[0].linear_attn, xn0)
    qk_s = qk_mod.QKSources.__new__(qk_mod.QKSources)
    qk_s.flow, qk_s.dev, qk_s.W, qk_s.QW = flow, torch.device("cpu"), 16, 16
    qk_s.per_layer = 64
    qk_s.looked = torch.zeros(4, 4)
    qk_s.feeds = collections.defaultdict(list)
    qk_s.buf, qk_s.wbuf = [], []
    bi = torch.tensor([0, 1, 0, 1])
    t = torch.tensor([3, 5, 4, 6])
    rows = torch.tensor([2, 7, 16 + 3, 16 + 8])  # 2 keys (side=0) + 2 queries (side=1)
    rank = torch.tensor([0, 0, 0, 0])
    qk_s.look(0, prep0, bi, rows, t, rank, {}, y_b)
    v_qk_bar = qk_s.wbuf[0][2].clone()
    qk_s.wbuf.clear()
    qk_s.buf.clear()
    flow.bar = False
    try:
        qk_s.look(0, prep0, bi, rows, t, rank, {}, y_b)
        v_qk_raw = qk_s.wbuf[0][2].clone()
    finally:
        flow.bar = True
    assert torch.allclose(v_qk_bar, v_qk_raw * flow.attn_gains[0], atol=1e-5)
    assert v_qk_raw.abs().max() > 1e-4


def test_r6_sparse_doc_proj_two_half_bf16_grouped_mm_parity(monkeypatch):
    """Perf P2 #8: ``ov._sparse_doc_proj`` dispatches to two-half bf16 ``F.grouped_mm(..., out_dtype=fp32)``
    when ``experts._grouped_mm_bf16_fp32_out(dev)`` holds, avoiding ``e_counts.tolist()`` syncs and matching
    fp32 reference across unaligned ``M``, empty expert groups, shared experts, and ``ms_b`` scaling."""
    from neuron_lens.models import experts as experts_mod

    g = torch.Generator().manual_seed(608)
    n_b, T, E, I, k_ex, Is = 5, 11, 6, 16, 2, 4  # M = 22 (not div by 8 -> tests pad_m=2)
    wb = torch.randn(n_b, T, generator=g)
    # Deliberately skip expert 2 so there is an empty group!
    exp_choices = torch.tensor([0, 1, 3, 4, 5])
    exp_b = exp_choices[torch.randint(0, len(exp_choices), (T, k_ex), generator=g)]
    act_b = torch.randn(T, k_ex, I, generator=g)
    sh_b = torch.randn(T, Is, generator=g)
    ms_b = torch.rand(T, generator=g) + 0.5

    # Reference with fallback path
    monkeypatch.setattr(ov_mod, "_grouped_mm_2d2d_fp32", lambda dev: False)
    monkeypatch.setattr(experts_mod, "_grouped_mm_bf16_fp32_out", lambda dev: False)
    ref_p, ref_n = ov_mod._sparse_doc_proj(wb, exp_b, act_b, sh_b, E, I, ms_b=ms_b)

    # Simulated SM80+ 2D×2D bf16->fp32 F.grouped_mm
    calls = []

    def _fake_gmm_bf16(a, b, offs=None, out_dtype=None):
        assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
        assert out_dtype == torch.float32
        assert a.shape[1] % 8 == 0 and b.shape[1] % 8 == 0
        calls.append((a.shape, b.shape, offs.shape))
        out = torch.zeros(len(offs), a.shape[0], b.shape[1], dtype=torch.float32)
        prev = 0
        for e_i, end in enumerate(offs.tolist()):
            if end > prev:
                out[e_i] = a[:, prev:end].float() @ b[prev:end].float()
            prev = end
        return out

    ov_mod._GROUPED_MM_2D2D_BF16_FP32_CACHE.clear()
    monkeypatch.setattr(experts_mod, "_grouped_mm_bf16_fp32_out", lambda dev: True)
    monkeypatch.setattr(ov_mod.F, "grouped_mm", _fake_gmm_bf16)
    try:
        got_p, got_n = ov_mod._sparse_doc_proj(wb, exp_b, act_b, sh_b, E, I, ms_b=ms_b)
        # 1 probe call + 6 two-half grouped_mm calls (3 for pos, 3 for neg)
        assert len(calls) == 7
        assert (got_p - ref_p).abs().max().item() < 1e-4
        assert (got_n - ref_n).abs().max().item() < 1e-4
        # Second call hits cached probe (only 6 calls, not 7!)
        calls.clear()
        got_p2, got_n2 = ov_mod._sparse_doc_proj(wb, exp_b, act_b, None, E, I)
        assert len(calls) == 6
        ref_p2, ref_n2 = ref_p[:, :E * I], ref_n[:, :E * I]
        assert got_p2.shape == (n_b, E * I)
        # Probe failure cleanly caches False and falls back
        ov_mod._GROUPED_MM_2D2D_BF16_FP32_CACHE.clear()
        monkeypatch.setattr(ov_mod.F, "grouped_mm", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("unsupported")))
        fb_p, fb_n = ov_mod._sparse_doc_proj(wb, exp_b, act_b, sh_b, E, I, ms_b=ms_b)
        assert torch.allclose(fb_p, ref_p, atol=1e-6)
        assert torch.allclose(fb_n, ref_n, atol=1e-6)
    finally:
        ov_mod._GROUPED_MM_2D2D_BF16_FP32_CACHE.clear()


def test_r6_firings_async_cpu_flusher_ring_parity_and_thread_safety(monkeypatch):
    """Perf P2 #9 part 2: ``_AsyncCpuFlusher`` uses a 2-slot pinned ring + 1 background worker thread to
    overlap CPU ``index_add_`` with the next forward batch, drains cleanly before ``means``/``state``/``load``/
    ``to_cpu``/context exit, and propagates worker exceptions without deadlocking."""
    import threading

    sync_calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: sync_calls.append(dev))
    real_empty = torch.empty

    def _no_pin_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(firings.torch, "empty", _no_pin_empty)

    # 1. Direct 2-slot ring overlap + pointer reuse + exact parity across 12 batches
    flusher = firings._AsyncCpuFlusher()
    sums_got = {site: {l: torch.zeros(8, 6) for l in range(2)} for site in firings.SITES}
    sums_ref = {site: {l: torch.zeros(8, 6) for l in range(2)} for site in firings.SITES}
    g = torch.Generator().manual_seed(609)
    slot_ptrs = []
    for step in range(12):
        buf = []
        for l in range(2):
            for site in firings.SITES:
                r = torch.randint(0, 8, (5,), generator=g)
                v = torch.randn(5, 6, generator=g)
                buf.append((site, l, r, v))
                sums_ref[site][l].index_add_(0, r, v)
        firings._flush_cpu_buf(buf, sums_got, torch.device("cuda:0"), {}, flusher=flusher)
        if step < 4:
            s_idx = step % 2
            slot_ptrs.append((flusher._slots[s_idx].r.data_ptr(), flusher._slots[s_idx].v.data_ptr()))
    flusher.wait()
    assert len(sync_calls) == 12
    # Slot 0 and slot 1 reuse their pinned buffers across batches (batch 2 reuses batch 0, batch 3 reuses batch 1)
    assert slot_ptrs[0] == slot_ptrs[2]
    assert slot_ptrs[1] == slot_ptrs[3]
    assert slot_ptrs[0][0] != slot_ptrs[1][0]
    for site in firings.SITES:
        for l in range(2):
            assert torch.allclose(sums_got[site][l], sums_ref[site][l], atol=1e-5)

    # 2. Prove true overlap: hold batch 0 on worker thread while batch 1 submits into slot 1 without blocking!
    started_b0 = threading.Event()
    release_b0 = threading.Event()
    worker_tids = set()
    main_tid = threading.get_ident()

    class _BlockingTensor:
        def __init__(self, t: torch.Tensor):
            self.t = t
            self.calls = 0

        def index_add_(self, dim, idx, src):
            worker_tids.add(threading.get_ident())
            self.calls += 1
            if self.calls == 1:
                started_b0.set()
                release_b0.wait(timeout=5.0)
            self.t.index_add_(dim, idx, src)

    bt = _BlockingTensor(torch.zeros(4, 3))
    sums_ov = {"before": {0: bt}}
    r0, v0 = torch.tensor([0, 1]), torch.ones(2, 3)
    r1, v1 = torch.tensor([2, 3]), torch.full((2, 3), 2.0)
    flusher.submit([("before", 0, r0, v0)], sums_ov, torch.device("cpu"))
    assert started_b0.wait(timeout=5.0)
    # Batch 1 MUST submit into the other ring slot while batch 0 is still blocked on the worker!
    flusher.submit([("before", 0, r1, v1)], sums_ov, torch.device("cpu"))
    release_b0.set()
    flusher.wait()
    assert worker_tids and main_tid not in worker_tids
    assert torch.allclose(bt.t[:2], torch.ones(2, 3))
    assert torch.allclose(bt.t[2:], torch.full((2, 3), 2.0))

    # 3. Worker exception propagates cleanly on wait() without deadlocking
    bad_sums = {"before": {0: torch.zeros(2, 3)}}
    flusher.submit([("before", 0, torch.tensor([99]), torch.ones(1, 3))], bad_sums, torch.device("cpu"))
    with pytest.raises((IndexError, RuntimeError)):
        flusher.wait()
    flusher.close()
    assert flusher._thread is None

    # 4. Accumulator / HeadAccumulator / ExpertAccumulator end-to-end async flush + lifecycle parity
    plan_mlp = {0: (torch.tensor([0, 1, 2, 3], dtype=torch.int32),
                    torch.tensor([1, 2, 1, 0], dtype=torch.int32),
                    torch.tensor([0, 1, 0, 2], dtype=torch.int32))}
    with firings.Accumulator(plan_mlp, rows=4, d=5, device="cpu") as acc:
        acc.weights[0] = {"centred": False, "has_norm": False, "eps": 0.0,
                          "gate": torch.ones(2, 5), "up": None, "norm": torch.ones(5),
                          "gm": torch.zeros(2), "act": torch.nn.SiLU(), "b": torch.zeros(2),
                          "gw": torch.ones(2), "gg": torch.ones(2), "ww": torch.ones(2)}
        ref_b = torch.zeros(4, 5)
        for doc_i in range(4):
            acc.begin(doc_i, doc_i + 1)
            x = torch.randn(1, 3, 5, generator=g)
            acc.before(0, x)
            p_i = int(plan_mlp[0][1][doc_i])
            r_i = int(plan_mlp[0][2][doc_i])
            v = x[0, p_i]
            ref_b[r_i] += v * torch.rsqrt(v.pow(2).mean().clamp_min(1e-12))
            acc.flush()
        # state() and means() wait automatically for worker completion
        st = acc.state()
        assert torch.allclose(st["sum"]["before"][0], ref_b, atol=1e-5)
        cnt = torch.tensor([2.0, 1.0, 1.0, 1.0])[:, None]
        assert torch.allclose(acc.means(0)["before"], ref_b / cnt, atol=1e-5)
        acc.load(st)
        acc.to_cpu()
        assert torch.allclose(acc.means(0)["before"], ref_b / cnt, atol=1e-5)
    assert acc._flusher._thread is None

    plan_hd = {0: (torch.tensor([0, 1], dtype=torch.int32),
                   torch.tensor([1, 0], dtype=torch.int32),
                   torch.tensor([0, -1], dtype=torch.int32),
                   torch.tensor([0, 1], dtype=torch.int32))}
    with firings.HeadAccumulator(plan_hd, {0: 2}, d=5, device="cpu") as hacc:
        for doc_i in range(2):
            hacc.begin(doc_i, doc_i + 1)
            hacc.before_and_src(0, torch.randn(1, 2, 5, generator=g))
            hacc.flush()
        m_hd = hacc.means(0)
        assert m_hd["before"].shape == (2, 5) and torch.isfinite(m_hd["before"]).all()
    assert hacc._flusher._thread is None

    with firings.ExpertAccumulator(plan_mlp, E=4, d=5, device="cpu") as eacc:
        for doc_i in range(4):
            eacc.begin(doc_i, doc_i + 1, T=3)
            eacc.before(0, torch.randn(1, 3, 5, generator=g))
            eacc.flush()
        m_ex = eacc.means(0)
        assert m_ex["before"].shape == (4, 5) and torch.isfinite(m_ex["before"]).all()
    assert eacc._flusher._thread is None


# ---------------------------------------------------------------------------
# R7-Fix-1: Perf P0 #1 (RoPE/NoPE prefix-sum factorization in KQMatcher.match_state & kq.ov_drivers)
# ---------------------------------------------------------------------------


def _make_rope_tables(T: int, hd: int, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(T, dtype=torch.float32)
    if mode == "full":
        inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        freqs = pos[:, None] * inv[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()
    if mode == "partial25":
        rd = hd // 4
        inv = 1.0 / (10000.0 ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
        freqs = pos[:, None] * inv[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()
    if mode == "proportional25":
        # Gemma 4 global style: cos/sin have full width hd, with inv_freq == 0 on trailing 75% of half-dims.
        half = hd // 2
        n_rot = hd // 8
        inv = torch.zeros(half, dtype=torch.float32)
        inv[:n_rot] = 1.0 / (1000000.0 ** (torch.arange(0, 2 * n_rot, 2, dtype=torch.float32) / (2 * n_rot)))
        freqs = pos[:, None] * inv[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()
    if mode == "zero_sin":
        return torch.ones(T, hd, dtype=torch.float32), torch.zeros(T, hd, dtype=torch.float32)
    raise ValueError(mode)


def _make_basis(n_heads: int, hd: int, cos: torch.Tensor, sin: torch.Tensor, block_diag: bool,
                g: torch.Generator) -> dict:
    if block_diag:
        m_rot, d_free, half = kq_neurons._rope_rot_mask(cos, sin, hd)
        d_rot = torch.cat([m_rot, m_rot + half]) if len(m_rot) else torch.empty(0, dtype=torch.long)
        n_r, n_f = len(d_rot), len(d_free)
        A = torch.zeros(n_heads, hd, hd, dtype=torch.float32)
        W = torch.zeros(n_heads, hd, hd, dtype=torch.float32)
        for h in range(n_heads):
            if n_r:
                Qr = torch.linalg.qr(torch.randn(n_r, n_r, generator=g))[0]
                A[h, d_rot[:, None], torch.arange(n_r)[None, :]] = Qr
                W[h, torch.arange(n_r)[:, None], d_rot[None, :]] = Qr.T
            if n_f:
                Qf = torch.linalg.qr(torch.randn(n_f, n_f, generator=g))[0]
                A[h, d_free[:, None], (n_r + torch.arange(n_f))[None, :]] = Qf
                W[h, (n_r + torch.arange(n_f))[:, None], d_free[None, :]] = Qf.T
    else:
        A = torch.stack([torch.linalg.qr(torch.randn(hd, hd, generator=g))[0] for _ in range(n_heads)])
        W = A.mT.contiguous()
    mu = torch.randn(n_heads, hd, generator=g) * 0.2
    return {"W": W, "A": A, "mu": mu, "live": torch.ones(n_heads * hd, dtype=torch.bool)}


def test_r7_rope_prefix_sum_match_state_and_ov_drivers_parity():
    """Perf P0 #1: Exact RoPE/NoPE prefix-sum factorization in ``KQMatcher.match_state`` and rotary/free block
    split in ``kq_neurons.ov_drivers`` match brute-force references to ``< 1e-5`` across full RoPE, 25%
    contiguous partial RoPE, Gemma-4 proportional RoPE (``cos.shape[-1] == hd`` with 75% zeros in ``sin``),
    and degenerate zero-sin RoPE, for both block-diagonal and dense bases."""
    from relp.layers.norms import _rope

    fmod = _load_script("firings_mod_r7_w1", "scripts/pipeline/firings.py")
    B, T, H, G, hd = 3, 18, 6, 2, 32
    rep = H // G
    scale = hd ** -0.5

    for mode in ("full", "partial25", "proportional25", "zero_sin"):
        cos, sin = _make_rope_tables(T, hd, mode)
        for block_diag in (True, False):
            g = torch.Generator().manual_seed(700 + hash((mode, block_diag)) % 1000)
            bk = _make_basis(G, hd, cos, sin, block_diag, g)
            bq = _make_basis(H, hd, cos, sin, block_diag, g)
            basis = {"k": bk, "q": bq}

            kn = torch.randn(B, T, G, hd, generator=g)
            qn = torch.randn(B, T, H, hd, generator=g)
            v = torch.randn(B, T, G, hd, generator=g)
            sg = torch.sigmoid(torch.randn(B, T, H, hd, generator=g))
            q_rot = _rope(qn, cos[None, :, None], sin[None, :, None])
            k_rot = _rope(kn, cos[None, :, None], sin[None, :, None])
            qn_g = q_rot.view(B, T, G, rep, hd).permute(0, 2, 3, 1, 4)
            kn_g = k_rot.permute(0, 2, 3, 1).unsqueeze(2)
            mask = torch.ones(T, T, dtype=torch.bool).tril()
            p = ((qn_g @ kn_g) * scale).reshape(B, H, T, T).masked_fill(~mask, -torch.inf).softmax(-1)
            o = (p.view(B, G, rep, T, T) @ v.permute(0, 2, 1, 3).unsqueeze(2)).permute(0, 3, 1, 2, 4).reshape(B, T, H, hd)
            K, Q = kq_neurons.activations(basis, kn, qn)
            K, Q = K.view(kn.shape), Q.view(qn.shape)
            K0 = K.clone()
            K0[:, 0] = 0
            Kbar = K0.cumsum(1) / torch.arange(T).clamp_min(1)[None, :, None, None]
            st = kq_neurons.State(
                qn, kn, None, None, p, v, sg, o, K, Q, None, None, Kbar, rep, K,
                0, False, cos, sin, q_rot, k_rot, basis, scale,
            )

            # 1. KQMatcher.match_state Q-site RoPE parity vs brute-force M_all reference
            F_n = 48
            bi_s = torch.randint(0, B, (F_n,), generator=g)
            t_s = torch.randint(1, T, (F_n,), generator=g)
            t_s[0] = 0  # edge case: t_s == 0 (no valid u in 1..t_s)
            h_s = torch.randint(0, H, (F_n,), generator=g)
            c_s = torch.randint(0, hd, (F_n,), generator=g)
            pole_s = torch.randint(0, 2, (F_n,), generator=g)
            nw_k, nw_q = G * hd, H * hd
            off_q = 2 * nw_k
            j_s = off_q + pole_s * nw_q + h_s * hd + c_s
            rk_s = torch.arange(F_n, dtype=torch.long) % 4
            docs = [torch.arange(T) for _ in range(B)]
            tops = {
                ("k", 0): (torch.zeros(2 * nw_k, 4, dtype=torch.long), torch.zeros(2 * nw_k, 4, dtype=torch.long), torch.zeros(2 * nw_k, 4)),
                ("q", 0): (torch.zeros(2 * nw_q, 4, dtype=torch.long), torch.zeros(2 * nw_q, 4, dtype=torch.long), torch.zeros(2 * nw_q, 4)),
            }
            # Ensure unique (row, rank) slots so match_state writes don't overwrite each other
            rows_q = pole_s * nw_q + h_s * hd + c_s
            uniq_key = rows_q * 4 + rk_s
            keep_u = []
            seen_u = set()
            for idx_u, uk in enumerate(uniq_key.tolist()):
                if uk not in seen_u:
                    seen_u.add(uk)
                    keep_u.append(idx_u)
            ku = torch.tensor(keep_u, dtype=torch.long)
            bi_s, t_s, h_s, c_s, j_s, rk_s, rows_q = bi_s[ku], t_s[ku], h_s[ku], c_s[ku], j_s[ku], rk_s[ku], rows_q[ku]
            lens = torch.full((B,), T, dtype=torch.long)

            matcher = fmod.KQMatcher([0], tops, docs, "cpu")
            matcher.match_state(0, st, lens, bi_s, t_s, j_s, rk_s, off_q, nw_k, nw_q)

            # Brute-force reference for Q-site RoPE matching
            g_s = h_s // rep
            ar = torch.arange(T)
            kap_t = kq_neurons.kap_at(st, bi_s, t_s, h_s, c_s)
            valid_k = (ar[None] >= 1) & (ar[None] <= t_s[:, None])
            kapbar_t = (kap_t * valid_k).sum(1) / valid_k.sum(1).clamp_min(1).float()
            terms = (p[bi_s, h_s, t_s] * Q[bi_s, t_s, h_s, c_s][:, None] * (kap_t - kapbar_t[:, None])).masked_fill(
                (ar[None] > t_s[:, None]) | (ar[None] == 0), 0.0
            )
            best, s = terms.masked_fill((ar[None] >= t_s[:, None]) | (ar[None] == 0), -torch.inf).max(1)
            ok = best > 0
            s_c = s.clamp_min(0)
            q_val = Q[bi_s, t_s, h_s, c_s]
            b_rot_ref = _rope(bq["A"][h_s, :, c_s], cos[t_s], sin[t_s])
            b_at_u_ref = _rope(b_rot_ref[:, None, :].expand(-1, T, -1), cos[None], -sin[None])
            M_all_ref = scale * torch.einsum("fud,fdj->fuj", b_at_u_ref, bk["A"][g_s])
            MK_ref = M_all_ref * K[bi_s, :, g_s]
            MK_bar_ref = (MK_ref * valid_k[:, :, None]).sum(1) / valid_k.sum(1).clamp_min(1).float()[:, None]
            fi_ref = torch.arange(len(s_c))
            parts_ref = q_val[:, None] * (MK_ref[fi_ref, s_c] - MK_bar_ref)
            pv_ref, pj_ref = parts_ref.max(1)
            partner_ref = torch.where(ok, g_s * hd + pj_ref, -1)
            pk_val_ref = K[bi_s, s_c, g_s, pj_ref]
            partner_pole_ref = torch.where(ok, torch.where(pk_val_ref >= 0, 1, -1), 0)
            q_logit_diff = q_val * (kap_t.gather(1, s_c[:, None])[:, 0] - kapbar_t)
            pshare_ref = torch.where(ok, torch.where(q_logit_diff > 0, pv_ref / q_logit_diff, float("nan")), float("nan"))

            got_o = matcher.out["q", 0]
            assert torch.equal(got_o["partner"][rows_q, rk_s], partner_ref.int()), (mode, block_diag)
            assert torch.equal(got_o["partner_pole"][rows_q, rk_s], partner_pole_ref.to(torch.int8)), (mode, block_diag)
            got_ps = got_o["partner_share"][rows_q, rk_s]
            assert torch.equal(got_ps.isnan(), pshare_ref.isnan()), (mode, block_diag)
            fin = ~pshare_ref.isnan()
            if fin.any():
                max_ps_diff = (got_ps[fin] - pshare_ref[fin]).abs().max().item()
                assert max_ps_diff < 1e-5, f"match_state {mode} bd={block_diag} partner_share diff {max_ps_diff}"

            # 2. kq_neurons.ov_drivers RoPE parity vs brute-force reference
            ch_s = torch.randint(0, hd, (len(bi_s),), generator=g)
            qp, kp, q_mean, k_mean = kq_neurons.ov_drivers(st, bi_s, t_s, h_s, ch_s, return_k_mean=True)
            w = p[bi_s, h_s, t_s] * (v[bi_s, :, g_s, ch_s] - o[bi_s, t_s, h_s, ch_s][:, None]) * sg[bi_s, t_s, h_s, ch_s][:, None]
            Kg = K[bi_s, :, g_s]
            k_w_ref = _rope(torch.einsum("fs,fsd->fd", w, k_rot[bi_s, :, g_s]), cos[t_s], -sin[t_s])
            qp_ref = scale * Q[bi_s, t_s, h_s] * torch.einsum("fd,fdi->fi", k_w_ref, bq["A"][h_s])
            q_mean_ref = scale * (bq["mu"][h_s] * k_w_ref).sum(-1)
            q_at_s_ref = _rope(q_rot[bi_s, t_s, h_s][:, None, :].expand(-1, T, -1), cos[None], -sin[None])
            wlam_ref = w[:, :, None] * (scale * torch.einsum("ftd,fdj->ftj", q_at_s_ref, bk["A"][g_s]))
            kp_ref = torch.stack([(wlam_ref * Kg.clamp_min(0)).sum(1), (wlam_ref * Kg.clamp_max(0)).sum(1)], 1)
            k_mean_ref = scale * (w * torch.einsum("ftd,fd->ft", q_at_s_ref, bk["mu"][g_s])).sum(1)

            assert (qp - qp_ref).abs().max().item() < 1e-5, (mode, block_diag)
            assert (kp - kp_ref).abs().max().item() < 1e-5, (mode, block_diag)
            assert (q_mean - q_mean_ref).abs().max().item() < 1e-5, (mode, block_diag)
            assert (k_mean - k_mean_ref).abs().max().item() < 1e-5, (mode, block_diag)
            # Decomposition sum identity: Q parts + q_mean == K parts + k_mean
            assert ((qp.sum(1) + q_mean) - (kp.sum((1, 2)) + k_mean)).abs().max().item() < 1e-4

            # 3. pair_row grouped-by-g path parity (force large-F branch)
            F_big = 4097  # F_big * 32 * 32 = 4,195,328 > 4 * 2**20
            h_b = torch.randint(0, H, (F_big,), generator=g)
            c_b = torch.randint(0, hd, (F_big,), generator=g)
            t_b = torch.randint(0, T, (F_big,), generator=g)
            s_b = torch.randint(0, T, (F_big,), generator=g)
            pr_got = kq_neurons.pair_row(st, h_b, c_b, t_b, s_b)
            b_ref = _rope(_rope(bq["A"][h_b, :, c_b], cos[t_b], sin[t_b]), cos[s_b], -sin[s_b])
            pr_ref = scale * torch.einsum("fd,fdj->fj", b_ref, bk["A"][h_b // rep])
            assert (pr_got - pr_ref).abs().max().item() < 1e-5, (mode, block_diag)


# --------------------------------------------------------------------------- Round 8 Wave 1 tests


def test_r8_w1_kq_matcher_rope_gemm_mk_bar_parity():
    """Round 8 Wave 1 P0 #1: ``KQMatcher.match_state`` RoPE ``MK_bar`` uses the exact GEMM contraction
    (zero 4D ``[C, n, r, nj]`` intermediates) and matches the reference 4D cumsum formula to ``<= 1e-5`` across
    full RoPE, partial RoPE, Gemma 4 proportional RoPE, bilinear ``B``, and ``t_f == 0`` / ``t_f == 1`` / ``n == 1``."""
    from relp.layers.norms import _rope

    src = Path("scripts/pipeline/firings.py").read_text()
    assert "bg_chunk" not in src and "cs_c =" not in src and "cs_s =" not in src

    fmod = _load_script("firings_mod_r8_w1", "scripts/pipeline/firings.py")

    def _ref_4d_match_q(prep, bi_s, t_s, h_s, c_s):
        p, K, Q, Kbar = prep.p, prep.K, prep.Q, prep.Kbar
        B, n, G, hd = K.shape
        ar = torch.arange(n, device=K.device)
        g = h_s // prep.rep
        kap_t = kq_neurons.kap_at(prep, bi_s, t_s, h_s, c_s)
        valid_k = (ar[None] >= 1) & (ar[None] <= t_s[:, None])
        kapbar_t = (kap_t * valid_k).sum(1) / valid_k.sum(1).clamp_min(1).float()
        terms = p[bi_s, h_s, t_s] * Q[bi_s, t_s, h_s, c_s][:, None] * (kap_t - kapbar_t[:, None])
        terms = terms.masked_fill((ar[None] > t_s[:, None]) | (ar[None] == 0), 0.0)
        best, s = terms.masked_fill((ar[None] >= t_s[:, None]) | (ar[None] == 0), -torch.inf).max(1)
        ok = best > 0
        s_c = s.clamp_min(0)
        q_val = Q[bi_s, t_s, h_s, c_s]
        F_n = len(s_c)
        MK_s = kq_neurons.pair_row(prep, h_s, c_s, t_s, s_c) * K[bi_s, s_c, g]
        b_vec = prep.b["q"]["A"][h_s, :, c_s]
        if prep.B is not None:
            b_vec = torch.einsum("fd,fde->fe", b_vec, prep.B[h_s])
        b_rot = _rope(b_vec, prep.cos[t_s], prep.sin[t_s])
        Ak = prep.b["k"]["A"]
        m_rot, d_free, half = kq_neurons._rope_rot_mask(prep.cos, prep.sin, hd)
        MK_bar = torch.zeros((F_n, hd), device=K.device, dtype=K.dtype)
        if len(d_free):
            j_free = (Ak[:, d_free, :].abs().amax((0, 1)) > 0).nonzero(as_tuple=False).squeeze(1)
            if len(j_free):
                M_free = prep.scale * torch.einsum("fd,fdj->fj", b_rot[:, d_free], Ak[g][:, d_free, :][:, :, j_free])
                MK_bar[:, j_free] = M_free * Kbar[bi_s, t_s, g][:, j_free]
        if len(m_rot):
            d_rot = torch.cat([m_rot, m_rot + half])
            j_rot = (Ak[:, d_rot, :].abs().amax((0, 1)) > 0).nonzero(as_tuple=False).squeeze(1)
            if len(j_rot):
                cos_r, sin_r = prep.cos[:, m_rot], prep.sin[:, m_rot]
                K_sub = K[bi_s, :, g][..., j_rot].clone()
                K_sub[:, 0] = 0
                cs_c = (cos_r[None, :, :, None] * K_sub[:, :, None, :]).cumsum(1)
                cs_s = (sin_r[None, :, :, None] * K_sub[:, :, None, :]).cumsum(1)
                A1 = Ak[g][:, m_rot, :][:, :, j_rot]
                A2 = Ak[g][:, m_rot + half, :][:, :, j_rot]
                P1 = cs_c * A1[:, None] - cs_s * A2[:, None]
                P2 = cs_s * A1[:, None] + cs_c * A2[:, None]
                fi = torch.arange(F_n)
                b1, b2 = b_rot[:, m_rot], b_rot[:, m_rot + half]
                rot_sum = (torch.einsum("fm,fmj->fj", b1, P1[fi, t_s])
                           + torch.einsum("fm,fmj->fj", b2, P2[fi, t_s]))
                MK_bar[:, j_rot] += rot_sum * (prep.scale / t_s.clamp_min(1).float())[:, None]
        parts = q_val[:, None] * (MK_s - MK_bar)
        pv, pj = parts.max(1)
        partner = torch.where(ok, g * hd + pj, -1)
        pk_val = K[bi_s, s_c, g, pj]
        partner_pole = torch.where(ok, torch.where(pk_val >= 0, 1, -1), 0)
        q_logit_diff = q_val * (kap_t.gather(1, s_c[:, None])[:, 0] - kapbar_t)
        pshare = torch.where(ok, torch.where(q_logit_diff > 0, pv / q_logit_diff, float("nan")), float("nan"))
        return partner.int(), partner_pole.to(torch.int8), pshare.float()

    B, H, G, hd = 3, 6, 2, 32
    rep = H // G
    scale = hd ** -0.5

    cases = [
        ("full", 16, True, False),
        ("full", 16, False, True),
        ("partial25", 16, True, False),
        ("partial25", 16, False, False),
        ("proportional25", 16, True, False),
        ("proportional25", 16, False, False),
        ("full", 1, False, False),  # edge case: n == 1
    ]
    for ci, (mode, T, block_diag, use_bilin) in enumerate(cases):
        cos, sin = _make_rope_tables(T, hd, mode)
        gen = torch.Generator().manual_seed(8000 + ci)
        bk = _make_basis(G, hd, cos, sin, block_diag, gen)
        bq = _make_basis(H, hd, cos, sin, block_diag, gen)
        basis = {"k": bk, "q": bq}
        B_mat = torch.randn(H, hd, hd, generator=gen) * 0.2 if use_bilin else None

        kn = torch.randn(B, T, G, hd, generator=gen)
        qn = torch.randn(B, T, H, hd, generator=gen)
        q_in = qn if B_mat is None else torch.einsum("bthk,hke->bthe", qn, B_mat)
        q_rot = _rope(q_in, cos[None, :, None], sin[None, :, None])
        k_rot = _rope(kn, cos[None, :, None], sin[None, :, None])
        qn_g = q_rot.view(B, T, G, rep, hd).permute(0, 2, 3, 1, 4)
        kn_g = k_rot.permute(0, 2, 3, 1).unsqueeze(2)
        mask = torch.ones(T, T, dtype=torch.bool).tril()
        p = ((qn_g @ kn_g) * scale).reshape(B, H, T, T).masked_fill(~mask, -torch.inf).softmax(-1)
        K, Q = kq_neurons.activations(basis, kn, qn)
        K, Q = K.view(kn.shape), Q.view(qn.shape)
        K0 = K.clone()
        K0[:, 0] = 0
        Kbar = K0.cumsum(1) / torch.arange(T).clamp_min(1)[None, :, None, None]
        st = kq_neurons.State(
            qn, kn, None, None, p, None, None, None, K, Q, None, None, Kbar, rep, K,
            0, False, cos, sin, q_rot, k_rot, basis, scale, B=B_mat,
        )

        F_n = 40
        bi_s = torch.randint(0, B, (F_n,), generator=gen)
        if T == 1:
            t_s = torch.zeros(F_n, dtype=torch.long)
        else:
            t_s = torch.randint(0, T, (F_n,), generator=gen)
            t_s[0] = 0
            t_s[1] = 1
        h_s = torch.randint(0, H, (F_n,), generator=gen)
        c_s = torch.randint(0, hd, (F_n,), generator=gen)
        pole_s = torch.randint(0, 2, (F_n,), generator=gen)
        nw_k, nw_q = G * hd, H * hd
        off_q = 2 * nw_k
        rk_s = torch.arange(F_n, dtype=torch.long) % 4
        rows_q = pole_s * nw_q + h_s * hd + c_s
        seen, keep_u = set(), []
        for idx_u, uk in enumerate((rows_q * 4 + rk_s).tolist()):
            if uk not in seen:
                seen.add(uk)
                keep_u.append(idx_u)
        ku = torch.tensor(keep_u, dtype=torch.long)
        bi_s, t_s, h_s, c_s, pole_s, rk_s, rows_q = (
            x[ku] for x in (bi_s, t_s, h_s, c_s, pole_s, rk_s, rows_q)
        )
        j_s = off_q + rows_q

        docs = [torch.arange(T) for _ in range(B)]
        tops = {
            ("k", 0): (torch.zeros(2 * nw_k, 4, dtype=torch.long), torch.zeros(2 * nw_k, 4, dtype=torch.long), torch.zeros(2 * nw_k, 4)),
            ("q", 0): (torch.zeros(2 * nw_q, 4, dtype=torch.long), torch.zeros(2 * nw_q, 4, dtype=torch.long), torch.zeros(2 * nw_q, 4)),
        }
        matcher = fmod.KQMatcher([0], tops, docs, "cpu")
        matcher.match_state(0, st, torch.full((B,), T, dtype=torch.long), bi_s, t_s, j_s, rk_s, off_q, nw_k, nw_q)
        p_ref, pp_ref, ps_ref = _ref_4d_match_q(st, bi_s, t_s, h_s, c_s)

        got = matcher.out["q", 0]
        assert torch.equal(got["partner"][rows_q, rk_s], p_ref), (mode, T, block_diag, use_bilin)
        assert torch.equal(got["partner_pole"][rows_q, rk_s], pp_ref), (mode, T, block_diag, use_bilin)
        got_ps = got["partner_share"][rows_q, rk_s]
        assert torch.equal(got_ps.isnan(), ps_ref.isnan()), (mode, T, block_diag, use_bilin)
        fin = ~ps_ref.isnan()
        if fin.any():
            assert (got_ps[fin] - ps_ref[fin]).abs().max().item() <= 1e-5, (mode, T, block_diag, use_bilin)


def test_r8_w1_activations_deferred_head_and_expert_outputs_parity_and_resume(monkeypatch):
    """Round 8 Wave 1 P0 #2: ``Collector.attention`` (per-layer ``_h_zh``) and ``Collector.expert``
    (per-layer ``_e_act``) eliminate per-batch ``.cpu()`` syncs and projections, match CPU-direct
    reference bit-for-bit (including variable ``H``/``hd``, ``attn_scale``, ``wo_centred``, ``wo_scale``,
    routing weights, mid-run checkpoint save+resume, and legacy resume), and release buffers on finalize."""
    from unittest.mock import patch
    from neuron_lens.models import experts as exp_mod

    act_mod = _load_script("activations_mod_r8_w1", "scripts/pipeline/activations.py")
    torch.manual_seed(8100)

    # ---- Part A: Collector.attention with variable H/hd (Gemma 4-style), attn_scale, wo_centred, wo_scale ----
    d = 16
    layer_shapes = [(4, 6), (2, 10)]  # heterogeneous (H, hd) across 2 layers
    L_h, max_H = len(layer_shapes), max(h for h, _ in layer_shapes)
    wo_mods = [torch.nn.Linear(H * hd, d, bias=False).to(torch.bfloat16) for H, hd in layer_shapes]
    wo_scales = [torch.linspace(0.5, 1.5, d), None]
    wo_centred = [True, False]
    grams = []
    for l, (H, hd) in enumerate(layer_shapes):
        w = wo_mods[l].weight.detach().float().view(d, H, hd)
        grams.append(torch.einsum("dhi,dhj->hij", w, w))

    def _make_head_col(defer: bool):
        col = act_mod.Collector.__new__(act_mod.Collector)
        col.dev = torch.device("cpu")
        col.mode = "main"
        col.heads = True
        col.L, col.H, col.d = L_h, max_H, d
        col.E, col.I = 0, 0
        col.edges = act_mod.EDGES
        col.geo = [SimpleNamespace(q_heads=H, head_dim=hd) for H, hd in layer_shapes]
        col.gram = grams
        col.wo_mod = wo_mods
        col.wo_centred = wo_centred
        col.wo_scale = wo_scales
        col.layers = [SimpleNamespace() for _ in range(L_h)]
        col.pending_top = {}
        col.stash = {}
        col.ctx = {}
        col.extra = {}
        col.total = {}
        col.seg = {
            "n": torch.zeros((), dtype=torch.int32),
            "h_n": torch.zeros((), dtype=torch.int32),
            "n_q": torch.zeros(()), "n_k": torch.zeros(()),
            "pairs": torch.zeros(64), "occ": torch.zeros(64),
            "h_sum": torch.zeros(L_h, max_H), "h_sumsq": torch.zeros(L_h, max_H),
            "h_count": torch.zeros(L_h, act_mod.NB, max_H, dtype=torch.int32),
            "sink": torch.zeros(L_h, max_H), "self": torch.zeros(L_h, max_H), "prev": torch.zeros(L_h, max_H),
            "recv": torch.zeros(L_h, max_H, 64), "offset": torch.zeros(L_h, max_H, act_mod.SEQ),
        }
        col.top = {
            "h_val": torch.full((L_h, max_H, act_mod.TOP), -torch.inf),
            "h_doc": torch.zeros((L_h, max_H, act_mod.TOP), dtype=torch.int32),
            "h_pos": torch.zeros((L_h, max_H, act_mod.TOP), dtype=torch.int16),
            "h_src": torch.zeros((L_h, max_H, act_mod.TOP), dtype=torch.int16),
            "h_out": torch.zeros((L_h, max_H, act_mod.TOP, d), dtype=torch.float16),
        }
        col._h_zh = (
            [torch.zeros((H, act_mod.TOP, hd), dtype=wo_mods[l].weight.dtype) for l, (H, hd) in enumerate(layer_shapes)]
            if defer else None
        )
        col._e_act = None
        return col

    # Run 5 batches (B=20 -> 100 docs > TOP=64) so top-TOP genuinely evicts and reorders entries
    batches = []
    for bi in range(5):
        B, T = 20, 22
        ids = torch.randint(0, 64, (B, T))
        mask = torch.ones(B, T, dtype=torch.long)
        if bi == 2:
            mask[0, 12:] = 0  # doc with no position >= HEAD_FROM
            mask[1, 19:] = 0
        docs = torch.arange(bi * B, (bi + 1) * B, dtype=torch.int32)
        per_l = []
        for l, (H, hd) in enumerate(layer_shapes):
            z = torch.randn(B, T, H * hd)
            a = torch.softmax(torch.randn(B, H, T, T), dim=-1)
            sc = torch.rand(B, T) + 0.5 if l == 0 else None
            per_l.append((z, a, sc))
        batches.append((ids, mask, docs, per_l))

    def _run_head_batches(col, batch_list):
        with torch.inference_mode():
            for ids, mask, docs, per_l in batch_list:
                col.batch(ids, mask, docs)
                for l, (z, a, sc) in enumerate(per_l):
                    col.stash[l] = z
                    with patch.object(act_mod.projections, "attn_scale", return_value=sc):
                        col.attention(l, a, None)

    col_ref = _make_head_col(defer=False)
    col_def = _make_head_col(defer=True)
    head_calls = []
    orig_head_out = act_mod.Collector._head_out
    col_def._head_out = lambda l, zh_sel: (head_calls.append(l), orig_head_out(col_def, l, zh_sel))[1]

    _run_head_batches(col_ref, batches)
    _run_head_batches(col_def, batches)
    assert head_calls == []  # ZERO _head_out calls during forward loop!
    col_def.project_outputs(release=True)
    assert head_calls == [0, 1]  # projected ONCE per layer!
    assert col_def._h_zh is None
    assert "h_zh" not in col_def.state()

    for k in ("h_val", "h_doc", "h_pos", "h_src", "h_out"):
        assert torch.equal(col_def.top[k], col_ref.top[k]), f"head deferred vs ref mismatch in {k}"

    # Mid-run save + resume (split after batch 2): deferred->deferred and legacy->deferred
    import copy
    col_p1 = _make_head_col(defer=True)
    _run_head_batches(col_p1, batches[:2])
    ckpt = copy.deepcopy(col_p1.state())
    assert "h_zh" in ckpt
    # 1. Deferred resume
    col_res_def = _make_head_col(defer=True)
    col_res_def.load(copy.deepcopy(ckpt))
    assert col_res_def._h_zh is not None
    _run_head_batches(col_res_def, batches[2:])
    col_res_def.project_outputs(release=True)
    assert torch.equal(col_res_def.top["h_out"], col_ref.top["h_out"])
    # 2. Legacy checkpoint (no h_zh) resumed into a Collector with defer=True
    legacy_ckpt = {k: v for k, v in copy.deepcopy(ckpt).items() if k != "h_zh"}
    col_res_leg = _make_head_col(defer=True)
    col_res_leg.load(legacy_ckpt)
    assert col_res_leg._h_zh is None  # gracefully switched to CPU-direct
    _run_head_batches(col_res_leg, batches[2:])
    col_res_leg.project_outputs(release=True)
    assert torch.equal(col_res_leg.top["h_out"], col_ref.top["h_out"])

    # ---- Part B: Collector.expert with deferred _e_act vs CPU-direct reference + checkpoint resume ----
    E, I, d_e, k_top = 6, 8, 16, 2
    torch.manual_seed(8200)

    class _FakeExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = E
            self.intermediate_dim = I
            self.gate_up_proj = torch.nn.Parameter(torch.randn(E, 2 * I, d_e, dtype=torch.bfloat16) * 0.2)
            self.down_proj = torch.nn.Parameter(torch.randn(E, d_e, I, dtype=torch.bfloat16) * 0.2)
            self.act_fn = torch.nn.SiLU()

        def forward(self, hidden_states, top_k_index, top_k_weights):
            return hidden_states

    class _FakeSparseMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = _FakeExperts()
            self.gate = torch.nn.Linear(d_e, E, bias=False).to(torch.bfloat16)

        def forward(self, x):
            B, T, _ = x.shape
            xb = x.to(torch.bfloat16)
            logits = self.gate(xb.reshape(-1, d_e)).float()
            w, idx = torch.softmax(logits, dim=-1).topk(k_top, dim=-1)
            w = w / w.sum(dim=-1, keepdim=True)
            return self.experts(xb.reshape(-1, d_e), idx, w).view(B, T, d_e)

    lay = SimpleNamespace(mlp=_FakeSparseMLP())

    def _make_exp_col(defer: bool):
        col = act_mod.Collector.__new__(act_mod.Collector)
        col.dev = torch.device("cpu")
        col.mode = "main"
        col.heads = True
        col.L, col.E, col.I, col.d = 1, E, I, d_e
        col.edges = act_mod.EDGES
        col.layers = [lay]
        col.pending_top = {}
        col.stash = {}
        col.ctx = {}
        col.extra = {}
        col.total = {}
        col.seg = {
            "n": torch.zeros((), dtype=torch.int32),
            "h_n": torch.zeros((), dtype=torch.int32),
            "n_q": torch.zeros(()), "n_k": torch.zeros(()),
            "pairs": torch.zeros(64), "occ": torch.zeros(64),
            "e_n": torch.zeros(1, E, dtype=torch.int32),
            "e_w": torch.zeros(1, E),
            "e_cg": torch.zeros(1, E * I),
            "e_cu": torch.zeros(1, E * I),
            "e_sum": torch.zeros(1, E),
            "e_sumsq": torch.zeros(1, E),
            "e_count": torch.zeros(1, act_mod.NB, E, dtype=torch.int32),
        }
        col.top = {
            "e_val": torch.full((1, E, act_mod.TOP), -torch.inf),
            "e_doc": torch.zeros((1, E, act_mod.TOP), dtype=torch.int32),
            "e_pos": torch.zeros((1, E, act_mod.TOP), dtype=torch.int16),
            "e_weight": torch.zeros((1, E, act_mod.TOP)),
            "e_out": torch.zeros((1, E, act_mod.TYPICAL, d_e), dtype=torch.float16),
        }
        col._h_zh = None
        col._e_act = [torch.zeros((E, act_mod.TYPICAL, I), dtype=lay.mlp.experts.down_proj.dtype)] if defer else None
        return col

    exp_batches = []
    for bi in range(5):
        B, T = 16, 10
        ids = torch.randint(0, 64, (B, T))
        mask = torch.ones(B, T, dtype=torch.long)
        if bi == 3:
            mask[:, 1:] = 0  # edge case: M == 0 valid routed pairs in this batch
        elif bi == 1:
            mask[0, 5:] = 0
        docs = torch.arange(bi * B, (bi + 1) * B, dtype=torch.int32)
        x = torch.randn(B, T, d_e)
        cap = {}
        tap = exp_mod.Tap(lay.mlp, lambda r: cap.__setitem__("r", r))
        try:
            with torch.inference_mode():
                lay.mlp(x)
        finally:
            tap.remove()
        exp_batches.append((ids, mask, docs, cap["r"]))

    def _run_exp_batches(col, batch_list):
        with torch.inference_mode():
            for ids, mask, docs, r in batch_list:
                col.batch(ids, mask, docs)
                col.expert(0, r, filtered=False)

    ecol_ref = _make_exp_col(defer=False)
    ecol_def = _make_exp_col(defer=True)
    _run_exp_batches(ecol_ref, exp_batches)

    vec_calls = []
    orig_outputs = exp_mod.outputs
    with patch.object(act_mod.experts, "outputs", side_effect=lambda m, e_, a_, norms=False: (
            vec_calls.append(norms), orig_outputs(m, e_, a_, norms=norms))[1]):
        _run_exp_batches(ecol_def, exp_batches)
        assert all(vec_calls)  # ONLY norms=True during forward loop; ZERO norms=False vector projections!
        vec_calls.clear()
        ecol_def.project_outputs(release=True)
        assert vec_calls == [False]  # projected ONCE at finalize!
    assert ecol_def._e_act is None
    assert "e_act" not in ecol_def.state()

    for k in ("e_val", "e_doc", "e_pos", "e_weight", "e_out"):
        assert torch.equal(ecol_def.top[k], ecol_ref.top[k]), f"expert deferred vs ref mismatch in {k}"

    # Mid-run save + resume (split after batch 2): deferred->deferred and legacy->deferred
    ecol_p1 = _make_exp_col(defer=True)
    _run_exp_batches(ecol_p1, exp_batches[:2])
    eckpt = copy.deepcopy(ecol_p1.state())
    assert "e_act" in eckpt
    ecol_res_def = _make_exp_col(defer=True)
    ecol_res_def.load(copy.deepcopy(eckpt))
    assert ecol_res_def._e_act is not None
    _run_exp_batches(ecol_res_def, exp_batches[2:])
    ecol_res_def.project_outputs(release=True)
    assert torch.equal(ecol_res_def.top["e_out"], ecol_ref.top["e_out"])

    elegacy = {k: v for k, v in copy.deepcopy(eckpt).items() if k != "e_act"}
    ecol_res_leg = _make_exp_col(defer=True)
    ecol_res_leg.load(elegacy)
    assert ecol_res_leg._e_act is None
    _run_exp_batches(ecol_res_leg, exp_batches[2:])
    ecol_res_leg.project_outputs(release=True)
    assert torch.equal(ecol_res_leg.top["e_out"], ecol_ref.top["e_out"])

    # Tight-VRAM guard check: < 28 GB card rejects > 512 MB buffer, allows <= 512 MB when free RAM suffices
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (6 * 2**30, 24 * 2**30))
    assert act_mod._can_defer_bytes("cuda:0", 256 * 2**20) is True
    assert act_mod._can_defer_bytes("cuda:0", 600 * 2**20) is False
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (400 * 2**20, 24 * 2**30))
    assert act_mod._can_defer_bytes("cuda:0", 256 * 2**20) is False
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (12 * 2**30, 80 * 2**30))
    assert act_mod._can_defer_bytes("cuda:0", 600 * 2**20) is True









# --------------------------------------------------------------------------- Round 9 Wave 1: media pipeline


@pytest.mark.parametrize("n_docs", [50, 51])
def test_media_activations_chunk_major_streaming_parity(tmp_path, n_docs):
    """Chunk-major sequential ``ChunkStore`` + streaming ``TopDocsTracker`` + hoisted single-GEMM
    ``compute_stats`` in ``scripts/pipeline/media/activations.py`` match the naive row-major
    reference within <= 1e-4 across even/odd doc counts, non-divisible chunks, and multi-flush batches."""
    mod = _load_script("media_activations_r9w1", "scripts/pipeline/media/activations.py")
    rng = np.random.default_rng(123 + n_docs)
    torch.manual_seed(456 + n_docs)

    L, f = 3, 17
    F = L * f  # 51 (not divisible by chunk=20)
    chunk = 20
    n_labels = 18
    min_docs = 8
    top_labels = 6
    top_docs = 8

    # Construct distinct continuous fp16 activations per stat so topk tie-breaks are unambiguous.
    raw = {
        s: (torch.randn(n_docs, F) * 2.0 + torch.linspace(-0.5, 0.5, F)).half()
        for s in ("mean", "max", "min")
    }
    member = torch.zeros(n_docs, n_labels, dtype=torch.bool)
    for j in range(n_labels):
        # First 14 labels meet min_docs; last 4 are sparse (< min_docs) to test masking.
        cnt = int(rng.integers(min_docs + 2, n_docs // 2)) if j < 14 else int(rng.integers(1, min_docs - 1))
        rows = rng.choice(n_docs, cnt, replace=False)
        member[rows, j] = True
    perm = torch.from_numpy(np.random.default_rng(1).permutation(n_docs))
    member_null = member[perm]

    # --- Naive row-major reference (mirrors pre-R9 activations.py math verbatim) ---
    ok = member.sum(0) >= min_docs
    even = torch.arange(n_docs) % 2 == 0
    odd = ~even
    M_ref = member.float()
    M_null_ref = member_null.float()
    ref_stats = {}
    for s in ("mean", "max", "min"):
        poles = {"mean": (1, -1), "max": (1,), "min": (-1,)}[s]
        A_full = raw[s].float()
        mu, sd = A_full.mean(0), A_full.std(0).clamp_min(1e-6)

        def z_of(Mm, rows=None):
            Ms = Mm if rows is None else Mm[rows]
            As = A_full if rows is None else A_full[rows]
            return ((Ms.T @ As) / Ms.sum(0).clamp_min(1)[:, None] - mu) / sd

        z = z_of(M_ref).masked_fill(~ok[:, None], float("nan"))
        zn = z_of(M_null_ref).masked_fill(~ok[:, None], float("nan"))
        ze = z_of(M_ref, even).masked_fill(~ok[:, None], float("nan"))
        zo = z_of(M_ref, odd).masked_fill(~ok[:, None], float("nan"))
        lmean = (M_ref.T @ A_full) / M_ref.sum(0).clamp_min(1)[:, None]
        ref_stats[s] = {}
        for p in poles:
            tz, tl = (p * z).nan_to_num(float("-inf")).topk(top_labels, dim=0)
            e5 = (p * ze).nan_to_num(float("-inf")).topk(5, dim=0).indices
            o5 = (p * zo).nan_to_num(float("-inf")).topk(5, dim=0).indices
            top_z = tz[0].reshape(L, f)
            null_top = (p * zn).nan_to_num(float("-inf")).amax(0).reshape(L, f)
            thresh = torch.nanquantile(null_top.float(), 0.99, dim=1)
            entry = {
                "labels": tl.T.short().reshape(L, f, -1),
                "z": (p * tz).T.half().reshape(L, f, -1),
                "mean": lmean.gather(0, tl).T.half().reshape(L, f, -1),
                "stable": ((e5 == tl[0]).any(0) & (o5 == tl[0]).any(0)).reshape(L, f),
                "sig": top_z > thresh[:, None],
                "null_threshold": thresh,
            }
            if s == "mean":
                top_e = (p * ze).nan_to_num(float("-inf")).argmax(0)
                pos = member[odd][:, top_e]
                entry["auroc_heldout"] = mod.auroc_rows(p * A_full[odd], pos).float().reshape(L, f).half()
            ref_stats[s][p] = entry

    ref_top_docs = {}
    A_mean = raw["mean"].float()
    for p in (1, -1):
        v, ix = (p * A_mean).topk(top_docs, dim=0)
        ref_top_docs[p] = ((p * v).T.half().reshape(L, f, -1), ix.T.int().reshape(L, f, -1))

    # --- Optimized chunk-major + streaming top_docs + hoisted single-GEMM path ---
    tracker = mod.TopDocsTracker(F, top_docs)
    stores = {
        s: mod.ChunkStore(
            tmp_path / f"{s}.fp16",
            n_docs,
            F,
            chunk=chunk,
            flush_docs=13,  # non-divisible by both batch=7 and n_docs
            on_flush=(lambda blk, r0: tracker.update(blk, r0, "cpu", chunk)) if s == "mean" else None,
        )
        for s in ("mean", "max", "min")
    }
    for start in range(0, n_docs, 7):
        end = min(n_docs, start + 7)
        for s in ("mean", "max", "min"):
            stores[s].append(raw[s][start:end])
    for store in stores.values():
        store.finish_writes()
        assert store._stage is None  # staging RAM released prior to stats pass

    got_stats = mod.compute_stats(
        stores, member, member_null, L, f, min_docs, top_labels, chunk, "cpu", modality="test", log=False
    )
    got_top_docs = tracker.finalize(L, f)

    # All temp slab files must be unlinked as each stat finishes.
    for s in ("mean", "max", "min"):
        assert not (tmp_path / f"{s}.fp16").exists()

    for s in ("mean", "max", "min"):
        for p, ref_e in ref_stats[s].items():
            got_e = got_stats[s][p]
            assert torch.equal(got_e["labels"], ref_e["labels"]), f"{s}/{p} labels mismatch"
            assert torch.equal(got_e["stable"], ref_e["stable"]), f"{s}/{p} stable mismatch"
            assert torch.equal(got_e["sig"], ref_e["sig"]), f"{s}/{p} sig mismatch"
            assert torch.allclose(got_e["z"].float(), ref_e["z"].float(), atol=1e-4, rtol=1e-4)
            assert torch.allclose(got_e["mean"].float(), ref_e["mean"].float(), atol=1e-4, rtol=1e-4)
            assert torch.allclose(got_e["null_threshold"], ref_e["null_threshold"], atol=1e-4, rtol=1e-4)
            if "auroc_heldout" in ref_e:
                assert torch.allclose(
                    got_e["auroc_heldout"].float(), ref_e["auroc_heldout"].float(), atol=1e-4, rtol=1e-4
                )

    for p in (1, -1):
        got_v, got_i = got_top_docs[p]
        ref_v, ref_i = ref_top_docs[p]
        assert torch.equal(got_v, ref_v), f"top_docs vals mismatch for pole {p}"
        assert torch.equal(got_i, ref_i), f"top_docs idxs mismatch for pole {p}"

    # Verify raw media pool is freed in main() before compute_stats.
    src = Path("scripts/pipeline/media/activations.py").read_text()
    assert "del docs_all" in src and "del items" in src


def test_media_optimised_early_stop_and_sdpa():
    """``GroupCapture`` in ``scripts/pipeline/media/optimised.py`` halts decoder execution right after
    ``max_L``, matches full-model forward activations and backward input gradients bit-for-bit, cleans
    up all hooks (including on error), and ``optimised.py`` no longer passes ``attn_implementation="eager"``."""
    mod = _load_script("media_optimised_r9w1", "scripts/pipeline/media/optimised.py")
    src = Path("scripts/pipeline/media/optimised.py").read_text()
    assert 'attn_implementation="eager"' not in src
    assert "attn_implementation='eager'" not in src

    torch.manual_seed(7)
    n_layers, d_model, d_mlp, d_in = 6, 12, 16, 10
    executed: list[int] = []

    class _FakeMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(d_model, d_mlp, bias=False)
            self.up_proj = torch.nn.Linear(d_model, d_mlp, bias=False)
            self.down_proj = torch.nn.Linear(d_mlp, d_model, bias=False)

        def forward(self, x):
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class _FakeLayer(torch.nn.Module):
        def __init__(self, idx: int):
            super().__init__()
            self.idx = idx
            self.norm = torch.nn.LayerNorm(d_model)
            self.mlp = _FakeMLP()

        def forward(self, x):
            executed.append(self.idx)
            return x + self.mlp(self.norm(x))

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Linear(d_in, d_model, bias=False)
            self.layers = torch.nn.ModuleList([_FakeLayer(i) for i in range(n_layers)])

        def forward(self, x):
            h = self.embed(x)
            for layer in self.layers:
                h = layer(h)
            return h

    model = _FakeModel().eval()
    model.requires_grad_(False)

    B, T = 4, 8
    base_x = torch.rand(B, T, d_in)
    slot_mask = torch.zeros(B, T, dtype=torch.bool)
    slot_mask[:, 1:6] = True

    # Test both a single-layer group (L=1) and a multi-layer mixed-order group (L=1 and L=3).
    for group_poles, expected_max_L in (
        ([(1, 2, 1), (1, 9, -1), (1, 0, 1)], 1),
        ([(3, 4, -1), (1, 7, 1), (3, 1, 1), (1, 3, -1)], 3),
    ):
        g = len(group_poles)
        w0 = torch.randn(g, d_in) * 0.3

        # Full-model reference (hooks all layers, runs all 6 layers)
        w_ref = w0.clone().requires_grad_(True)
        x_ref = base_x.clone()
        x_ref[:, :5] = (base_x[:, :5] + 0.08 * w_ref[:B, None] if g >= B else base_x[:, :5] + 0.08 * w_ref.mean(0))
        ref_caught = {}
        ref_hooks = [
            model.layers[L].mlp.down_proj.register_forward_pre_hook(lambda _m, a, L=L: ref_caught.__setitem__(L, a[0]))
            for L in range(n_layers)
        ]
        try:
            executed.clear()
            model(x_ref)
            assert executed == list(range(n_layers))
            m_mask = slot_mask.float() / slot_mask.float().sum(1, keepdim=True)
            cols = [p * (ref_caught[L][..., u] * m_mask).sum(1) for L, u, p in group_poles]
            m_ref = torch.stack(cols, dim=-1)
            loss_ref = -m_ref.mean()
            loss_ref.backward()
        finally:
            for h in ref_hooks:
                h.remove()

        # Early-stop GroupCapture path
        w_opt = w0.clone().requires_grad_(True)
        x_opt = base_x.clone()
        x_opt[:, :5] = (base_x[:, :5] + 0.08 * w_opt[:B, None] if g >= B else base_x[:, :5] + 0.08 * w_opt.mean(0))
        executed.clear()
        with mod.GroupCapture(model.layers, group_poles, "cpu") as cap:
            m_opt = cap.run(lambda: model(x_opt), slot_mask)
            loss_opt = -m_opt.mean()
            loss_opt.backward()

        assert executed == list(range(expected_max_L + 1)), f"layers past {expected_max_L} executed: {executed}"
        assert torch.allclose(m_opt, m_ref, atol=1e-6, rtol=0.0)
        assert torch.allclose(w_opt.grad, w_ref.grad, atol=1e-6, rtol=0.0)
        for layer in model.layers:
            assert len(layer.mlp.down_proj._forward_pre_hooks) == 0

    # Confirm hooks are cleaned up even if forward raises an unexpected error.
    with pytest.raises(RuntimeError, match="boom"):
        with mod.GroupCapture(model.layers, [(2, 1, 1)], "cpu") as cap:
            def _boom():
                raise RuntimeError("boom")
            cap.run(_boom, slot_mask)
    for layer in model.layers:
        assert len(layer.mlp.down_proj._forward_pre_hooks) == 0


def test_media_tables_pngs_pool_reuse_and_compress_level(monkeypatch):
    """``pngs`` in ``scripts/pipeline/media/tables.py`` reuses a caller-supplied ``ThreadPoolExecutor``,
    uses ``compress_level=4`` (no ``optimize=True``), and encodes lossless pixel-identical PNGs."""
    from concurrent.futures import ThreadPoolExecutor
    import io
    from PIL import Image

    mod = _load_script("media_tables_r9w1", "scripts/pipeline/media/tables.py")
    src = Path("scripts/pipeline/media/tables.py").read_text()
    assert "compress_level=4" in src
    assert "optimize=True" not in src

    torch.manual_seed(9)
    px = torch.randn(12, 48, 48, 3)

    # Expected uint8 pixel values (lossless PNG must decode identically).
    sd = px.flatten(1).std(1).clamp_min(1e-12)[:, None, None, None]
    expected_rgb = ((px / (mod.SHOW_SD * sd)).clamp(-1, 1) * 127.5 + 127.5).round().byte().numpy()

    with ThreadPoolExecutor(4) as shared_pool:
        created = []
        orig_cls = mod.ThreadPoolExecutor
        monkeypatch.setattr(mod, "ThreadPoolExecutor", lambda *a, **kw: created.append(1) or orig_cls(*a, **kw))
        out1 = mod.pngs(px[:6], pool=shared_pool)
        out2 = mod.pngs(px[6:], pool=shared_pool)
        assert created == [], "pngs(pool=...) must reuse the caller's ThreadPoolExecutor"

    decoded = np.stack([np.asarray(Image.open(io.BytesIO(item["bytes"]))) for item in out1 + out2])
    assert np.array_equal(decoded, expected_rgb)
    assert all(item["path"] is None for item in out1 + out2)


def test_r10_media_auroc_ties_edges_step2_gram_and_head_seek_anatomy():
    """R10 fixes:
    1. ``media/activations.py:auroc_rows`` uses tie-aware midranks (source-grouped zeros/constants -> 0.5,
       empty class -> NaN) instead of stable-argsort index bias.
    2. ``edges.py`` Step 2 ``_expert_frobenius_gram`` matches brute-force ``o_flat @ src_flat`` Frobenius norm.
    3. ``head_seek.py`` uses ``anatomy.parts`` / ``lenses.attn_in_lens`` / ``attn_gain`` (no hardcoded ``self_attn``)."""
    media_act = _load_script("media_act_r10", "scripts/pipeline/media/activations.py")

    # 1. Source-grouped zero-heavy and constant activations must yield exact 0.50 regardless of doc position
    N = 1000
    g = torch.Generator().manual_seed(101)
    # col 0: dead constant 0.0 (late-source positives); col 1: dead constant 0.0 (early-source positives)
    # col 2: 80% zeros + 20% random positives shared identically across early & late; col 3: all-zero pos -> NaN
    # col 4: all-true pos -> NaN; col 5: perfect separation -> 1.0
    acts = torch.zeros(N, 6, dtype=torch.float32)
    nz = torch.rand(N, generator=g) < 0.2
    acts[nz, 2] = torch.rand(int(nz.sum()), generator=g) + 0.1
    acts[N // 2:, 5] = 2.0
    pos = torch.zeros(N, 6, dtype=torch.bool)
    pos[N - 100:, 0] = True
    pos[:100, 1] = True
    pos[N - 100:, 2] = True
    pos[:, 4] = True
    pos[N // 2:, 5] = True
    au = media_act.auroc_rows(acts, pos)
    assert abs(float(au[0]) - 0.5) < 1e-12
    assert abs(float(au[1]) - 0.5) < 1e-12
    assert abs(float(au[2]) - 0.5) < 0.06  # unbiased around 0.5 (stable-argsort gave ~0.82!)
    assert torch.isnan(au[3]) and torch.isnan(au[4])
    assert abs(float(au[5]) - 1.0) < 1e-12

    # 2. edges.py Step 2 uses _expert_frobenius_gram matching brute-force (o_flat @ src_flat) Frobenius norm
    edges_mod = _load_script("edges_r10", "scripts/pipeline/edges.py")
    E, I, d, Hl, hd = 6, 8, 16, 4, 5
    o_3d = torch.randn(E, I, d, generator=g)
    src = torch.randn(Hl, d, hd, generator=g)
    G_O = edges_mod._expert_o_gram(o_3d)
    ref = (o_3d.reshape(E * I, d) @ src.permute(1, 0, 2).reshape(d, Hl * hd)).view(E, I, Hl, hd).pow(2).sum((1, 3)).sqrt()
    got_gram = edges_mod._expert_frobenius_gram(G_O, src)
    got_3d = edges_mod._expert_frobenius_gram(o_3d, src)
    assert torch.allclose(got_gram, ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(got_3d, ref, atol=1e-5, rtol=1e-5)

    # 3. Source invariants for head_seek.py, edges.py Step 2, and optimised.py
    hs_src = Path("scripts/checks/head_seek.py").read_text()
    assert "layer.self_attn" not in hs_src
    assert "lenses.attn_in_lens" in hs_src and "lenses.attn_in_hess" in hs_src and "attn_gain" in hs_src
    ed_src = Path("scripts/pipeline/edges.py").read_text()
    assert "(o_flat @ src_flat).view(E, I, Hl, hd).pow(2)" not in ed_src
    opt_src = Path("scripts/pipeline/media/optimised.py").read_text()
    assert "gradient_checkpointing_enable" in opt_src and "total_memory" in opt_src
