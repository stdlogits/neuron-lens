"""Fused single-forward-pass runner for ``17_firings.py`` across ``ov``, ``qk``, ``kq``, and ``heads``.

Shares one loaded model, one ``Stream``, one forward pass per batch of documents, and (per active layer) one
``kq_neurons.attend`` (for softmax layers) or one ``qk_neurons.unrolled`` (for DeltaNet layers) across all
consumers that touch that layer, eliminating redundant forward passes and mixer recomputation."""
from __future__ import annotations

import time

import torch

from relp import layers
from relp.rules import attention

from neuron_lens.data import corpus
from neuron_lens.models import anatomy, geometry
from neuron_lens.units import kq as kq_neurons, qk as qk_neurons
from neuron_lens.data.catalog import MODEL, N_CONTEXTS
from neuron_lens.sources.fp32 import fp32_layer, restore_fp32
from neuron_lens.sources.stream import _input_norm, _normed, attention_map, make_cap, mixer_parts


def _slice_plan(plan: dict, ds: torch.Tensor, dev) -> tuple | None:
    """Slice a consumer's doc-sorted firing plan ``(doc, pos, row, rank)`` to batch docs ``ds``.

    Sorts by layer and builds per-layer index spans, unique batch-doc lists, and split indices purely on CPU before
    moving tensors to ``dev``, eliminating per-layer GPU→CPU syncs downstream."""
    doc = plan["doc"]
    if not len(doc):
        return None
    lo = int(torch.searchsorted(doc, ds[0]))
    hi = int(torch.searchsorted(doc, ds[-1], right=True))
    if lo >= hi:
        return None
    fb_c = torch.searchsorted(ds, doc[lo:hi])
    ft_c = plan["pos"][lo:hi]
    fr_c = plan["row"][lo:hi]
    fk_c = plan["rank"][lo:hi] if plan["rank"] is not None else None
    per = plan["per"]
    fM_c = fr_c // per
    order = fM_c.argsort(stable=True)
    fb_c, ft_c, fr_c, fM_c = fb_c[order], ft_c[order], fr_c[order], fM_c[order]
    fk_c = None if fk_c is None else fk_c[order]
    uniq_m, cnt_m = fM_c.unique_consecutive(return_counts=True)
    slices: dict[int, tuple[int, int]] = {}
    bs_by_layer: dict[int, list[int]] = {}
    split_loc: dict[int, torch.Tensor] = {}
    off = 0
    for m_val, cnt in zip(uniq_m.tolist(), cnt_m.tolist()):
        s, e = off, off + cnt
        slices[m_val] = (s, e)
        bs_by_layer[m_val] = fb_c[s:e].unique().tolist()
        if fk_c is not None:
            split_loc[m_val] = (fk_c[s:e] < N_CONTEXTS).nonzero().squeeze(1)
        off = e
    meta = {
        "slices": slices,
        "bs": bs_by_layer,
        "split_loc": split_loc,
        "split_all": None if fk_c is None else (fk_c < N_CONTEXTS).nonzero().squeeze(1),
        "fb_cpu": fb_c,
        "ft_cpu": ft_c,
        "fr_cpu": fr_c,
    }
    return fb_c.to(dev), ft_c.to(dev), fr_c.to(dev), fM_c.to(dev), (None if fk_c is None else fk_c.to(dev)), meta


def _ov_like_add_src(m: int, y_m: torch.Tensor, batch: tuple, state: dict, acc, acc_row, per: int, seen_from: int) -> None:
    """Record ``acc.add_src`` for layer ``m`` while ``cap['y', m]`` is still live."""
    if acc is None or "src" not in acc.sites or len(state["seen"]) <= seen_from:
        return
    fb, _, fr, _, _, _ = batch
    idx, at, _ = (torch.cat(x) for x in zip(*state["seen"][seen_from:]))
    ok = at >= 0
    if ok.any():
        idx, at = idx[ok], at[ok]
        j_m = fr[idx] % per
        r_m = j_m if acc_row is None else acc_row(m, j_m)
        acc.add_src(m, y_m, fb[idx], at, r_m.long())


def _ov_like_prepare_split(src, batch: tuple, state: dict, acc) -> dict | None:
    """Flush per-batch buffers and build a ``split_rows`` job dict for ``OVSources`` or ``QKSources``
    (``acc.add_src`` already ran per layer before ``cap['y', m]`` was freed)."""
    fb, ft, fr, fM, fk, meta = batch
    src.flush()
    seen = state["seen"]
    if seen:
        idx, at, sh = (torch.cat(x) for x in zip(*seen))
        ok = at >= 0
        idx, at, sh = idx[ok], at[ok], sh[ok]
        src.src_pos[fr[idx].cpu(), fk[idx].cpu()] = at.int().cpu()
        src.src_share[fr[idx].cpu(), fk[idx].cpu()] = sh.float().cpu()
    if acc is not None:
        acc.flush()
    R = state["R"]
    if not R:
        return None
    split_idx = meta["split_all"].to(fb.device)
    fb_s, ft_s, fr_s, fM_s = fb[split_idx], ft[split_idx], fr[split_idx], fM[split_idx]
    fi = torch.searchsorted(split_idx, torch.cat(state["fi"]))
    return {
        "kind": "ov_like",
        "src": src,
        "Ms": torch.cat(state["Ms"]),
        "R": torch.cat(R),
        "db": torch.cat(state["db"]),
        "own": torch.cat(state["own"]),
        "wts": torch.cat(state["wts"]),
        "ch": torch.cat(state["ch"]),
        "fi": fi,
        "fr_s": fr_s,
        "fM_s": fM_s,
        "fw": (fM_s, fb_s, ft_s),
        "dense": (torch.cat(state["d_pos"]), torch.cat(state["d_wt"])) if state["d_pos"] else None,
        "sparse": (torch.cat(state["s_pos_i"]), torch.cat(state["s_pos"]), torch.cat(state["s_wt"])) if state["s_pos_i"] else None,
    }


def _ov_like_scatter(job: dict, s: dict) -> None:
    """Scatter ``split_rows`` outputs into ``OVSources`` or ``QKSources`` accumulators."""
    src = job["src"]
    own_t, wts_t, Ms_t, ch_t = job["own"], job["wts"], job["Ms"], job["ch"]
    fi, fr_s, fM_s = job["fi"], job["fr_s"], job["fM_s"]
    total = s["emb"] + s["const"] + own_t + s["heads"].sum(1) + s["mlp"]
    rows, Mc, ch_c = fr_s[fi].cpu(), Ms_t.cpu(), ch_t.cpu()
    wts_c, err_c = wts_t.cpu(), (total - wts_t).abs().cpu()
    emb_c, mlp_c, const_c = s["emb"].cpu(), s["mlp"].cpu(), (s["const"] + own_t).cpu()
    heads_c = s["heads"].cpu()
    ni_c, nv_c = s["ntop"][0].cpu().int(), s["ntop"][1].cpu()
    ai_c, av_c = s["atop"][0].cpu().int(), s["atop"][1].cpu()
    for c, name in enumerate(src.channels):
        sel = ch_c == c
        dd, rs = src.dense[name], rows[sel]
        src.weight[name].index_add_(0, rs, wts_c[sel])
        dd["emb"].index_add_(0, rs, emb_c[sel])
        dd["mlp"].index_add_(0, rs, mlp_c[sel])
        dd["const"].index_add_(0, rs, const_c[sel])
        src.add_heads(name, rs, heads_c[sel])
        src.err[name].scatter_reduce_(0, Mc[sel], err_c[sel], "amax")
        for m in Mc[sel].unique().tolist():
            at_m = sel & (Mc == m)
            src.sparse[name][m].append((rows[at_m], ni_c[at_m], nv_c[at_m]))
            src.ov[name][m].append((rows[at_m], ai_c[at_m], av_c[at_m]))
    src.count.index_add_(0, fr_s.cpu(), torch.ones(len(fr_s)))
    wid, wl = s["with"]
    n_w, j_w = (wl > 0).nonzero(as_tuple=True)
    if len(n_w):
        m_w = fM_s[n_w].cpu()
        r_w = fr_s[n_w].cpu()
        i_w = wid[n_w, j_w].int().cpu()
        for m in m_w.unique().tolist():
            at_m = m_w == m
            src.sparse["with"][m].append((r_w[at_m], i_w[at_m]))


def _kq_scatter(job: dict, s: dict) -> None:
    """Scatter ``split_rows`` outputs into ``KQSources`` accumulators."""
    ksrc = job["src"]
    own_t, wts_t, Ms_t, Fr_t = job["own"], job["wts"], job["Ms"], job["fr_s"]
    total = s["emb"] + s["const"] + own_t + s["heads"].sum(1) + s["mlp"]
    rows_c, Mc = Fr_t.cpu(), Ms_t.cpu()
    wts_c, err_c = wts_t.cpu(), (total - wts_t).abs().cpu()
    dd = ksrc.dense["x"]
    ksrc.weight["x"].index_add_(0, rows_c, wts_c)
    dd["emb"].index_add_(0, rows_c, s["emb"].cpu())
    dd["mlp"].index_add_(0, rows_c, s["mlp"].cpu())
    dd["const"].index_add_(0, rows_c, (s["const"] + own_t).cpu())
    ksrc.add_heads("x", rows_c, s["heads"].cpu())
    ksrc.err["x"].scatter_reduce_(0, Mc, err_c, "amax")
    ni_c, nv_c = s["ntop"][0].cpu().int(), s["ntop"][1].cpu()
    ai_c, av_c = s["atop"][0].cpu().int(), s["atop"][1].cpu()
    for m in Mc.unique().tolist():
        at_m = Mc == m
        ksrc.sparse["x"][m].append((rows_c[at_m], ni_c[at_m], nv_c[at_m]))
        ksrc.ov["x"][m].append((rows_c[at_m], ai_c[at_m], av_c[at_m]))
    ksrc.count.index_add_(0, rows_c, torch.ones(len(Ms_t)))
    wid, wl = s["with"]
    n_w, j_w = (wl > 0).nonzero(as_tuple=True)
    if len(n_w):
        m_w = Ms_t[n_w].cpu()
        r_w = Fr_t[n_w].cpu()
        i_w = wid[n_w, j_w].int().cpu()
        for m in m_w.unique().tolist():
            at_m = m_w == m
            ksrc.sparse["with"][m].append((r_w[at_m], i_w[at_m]))


def _run_merged_split_rows(cap: dict, jobs: list[dict], dev) -> None:
    """Run ``OVSources.split_rows`` ONCE across all active ``ov``/``qk``/``kq`` consumers so each upstream layer's
    ``cap['a', l]``, ``cap['z', l]``, and ``layer_write(l)`` are transferred and upcast at most once across them."""
    if not jobs:
        return
    if len(jobs) == 1:
        j = jobs[0]
        s = j["src"].split_rows(cap, j["Ms"], j["R"], j["db"], j["fw"], dense=j["dense"], sparse=j["sparse"])
        (_ov_like_scatter if j["kind"] == "ov_like" else _kq_scatter)(j, s)
        return

    row_slices, fw_slices = [], []
    r_off = fw_off = 0
    dense_parts, sp_one, sp_multi = [], [], []
    for j in jobs:
        n_r = len(j["Ms"])
        n_fw = len(j["fw"][0])
        row_slices.append(slice(r_off, r_off + n_r))
        fw_slices.append(slice(fw_off, fw_off + n_fw))
        if j["dense"] is not None:
            d_idx, w_d = j["dense"]
            dense_parts.append((d_idx + r_off, w_d))
        if j["sparse"] is not None:
            s_idx, pos_s, wt_s = j["sparse"]
            target = sp_one if pos_s.shape[1] == 1 else sp_multi
            target.append((s_idx + r_off, pos_s, wt_s))
        r_off += n_r
        fw_off += n_fw

    Ms_all = torch.cat([j["Ms"] for j in jobs])
    R_all = torch.cat([j["R"] for j in jobs])
    db_all = torch.cat([j["db"] for j in jobs])
    Mw_cat = torch.cat([j["fw"][0] for j in jobs])
    dw_cat = torch.cat([j["fw"][1] for j in jobs])
    tw_cat = torch.cat([j["fw"][2] for j in jobs])
    ord_fw = Mw_cat.argsort(stable=True)
    fw_all = (Mw_cat[ord_fw], dw_cat[ord_fw], tw_cat[ord_fw])

    dense_all = None
    if dense_parts:
        d_idx_all = torch.cat([p[0] for p in dense_parts])
        w_d_all = torch.cat([p[1] for p in dense_parts])
        ord_d = Ms_all[d_idx_all].argsort(stable=True)
        dense_all = (d_idx_all[ord_d], w_d_all[ord_d])

    sparse_groups = []
    if sp_one:
        s_idx = torch.cat([p[0] for p in sp_one])
        pos_s = torch.cat([p[1] for p in sp_one])
        wt_s = torch.cat([p[2] for p in sp_one])
        ord_s = Ms_all[s_idx].argsort(stable=True)
        sparse_groups.append((s_idx[ord_s], pos_s[ord_s], wt_s[ord_s]))
    if sp_multi:
        max_k = max(p[1].shape[1] for p in sp_multi)
        s_idx = torch.cat([p[0] for p in sp_multi])
        pos_s = torch.cat([
            p[1] if p[1].shape[1] == max_k else torch.cat([p[1], p[1][:, :1].expand(-1, max_k - p[1].shape[1])], 1)
            for p in sp_multi
        ])
        wt_s = torch.cat([
            p[2] if p[2].shape[1] == max_k else torch.nn.functional.pad(p[2], (0, max_k - p[2].shape[1]))
            for p in sp_multi
        ])
        ord_s = Ms_all[s_idx].argsort(stable=True)
        sparse_groups.append((s_idx[ord_s], pos_s[ord_s], wt_s[ord_s]))
    sparse_all = None if not sparse_groups else (sparse_groups[0] if len(sparse_groups) == 1 else sparse_groups)

    s_all = jobs[0]["src"].split_rows(cap, Ms_all, R_all, db_all, fw_all, dense=dense_all, sparse=sparse_all)
    wid_s, wl_s = s_all["with"]
    inv_fw = torch.empty_like(ord_fw)
    inv_fw[ord_fw] = torch.arange(len(ord_fw), device=dev)
    wid_u, wl_u = wid_s[inv_fw], wl_s[inv_fw]
    for j, rsl, fsl in zip(jobs, row_slices, fw_slices):
        sj = {
            "emb": s_all["emb"][rsl], "const": s_all["const"][rsl],
            "heads": s_all["heads"][rsl], "mlp": s_all["mlp"][rsl],
            "ntop": (s_all["ntop"][0][rsl], s_all["ntop"][1][rsl]),
            "atop": (s_all["atop"][0][rsl], s_all["atop"][1][rsl]),
            "with": (wid_u[fsl], wl_u[fsl]),
        }
        (_ov_like_scatter if j["kind"] == "ov_like" else _kq_scatter)(j, sj)


def _ov_like_layer(src, m: int, prep, bs_u: list[int], batch: tuple, cap: dict, lens: list[int],
                   T: int, state: dict, dev) -> None:
    """Process layer ``m`` for ``OVSources`` or ``QKSources`` using shared ``prep`` over ``bs_u``."""
    fb, ft, fr, _, fk, meta = batch
    s_m, e_m = meta["slices"][m]
    at_m = torch.arange(s_m, e_m, device=dev)
    per = src.per_layer
    keep_loc = meta["split_loc"][m]
    keep_idx = keep_loc.to(dev) if len(keep_loc) else None
    k_len = len(keep_loc)
    src._bs_lens = torch.tensor([lens[b] for b in bs_u], device=dev)
    for bi, idx, y, inv in src.groups(m, bs_u, at_m, fb, cap, lens):
        reads = src.doc_reads(m, prep, bi, fr[idx] % per, ft[idx], y, inv)
        state["seen"].append((idx, *src.look(m, prep, bi, fr[idx], ft[idx], fk[idx], reads, y)))
        if keep_idx is None:
            continue
        idx_k = idx[keep_idx]
        for c, name in enumerate(src.channels):
            if name not in reads:
                continue
            rr, ww, oo, wt = reads[name]
            rr, oo, wt = rr[keep_idx], oo[keep_idx], wt[keep_idx]
            row_ids = torch.arange(state["n_rows"], state["n_rows"] + k_len, device=dev)
            if isinstance(ww, tuple):
                state["s_pos_i"].append(row_ids)
                state["s_pos"].append(ww[0][keep_idx])
                state["s_wt"].append(ww[1][keep_idx])
            else:
                ww_k = ww[keep_idx]
                state["d_pos"].append(row_ids)
                state["d_wt"].append(ww_k if ww_k.shape[1] == T else torch.nn.functional.pad(ww_k, (0, T - ww_k.shape[1])))
            state["n_rows"] += k_len
            state["R"].append(rr)
            state["own"].append(oo)
            state["wts"].append(wt)
            state["fi"].append(idx_k)
            state["Ms"].append(torch.full_like(idx_k, m))
            state["ch"].append(torch.full_like(idx_k, c))
            state["db"].append(fb[idx_k])


def _new_ov_state() -> dict:
    return {"R": [], "own": [], "wts": [], "Ms": [], "ch": [], "fi": [], "db": [], "seen": [],
            "d_pos": [], "d_wt": [], "s_pos_i": [], "s_pos": [], "s_wt": [], "n_rows": 0}


@torch.inference_mode()
def run_fused(docs: list[torch.Tensor], batch_docs: int, stack, dev, *,
              ov: dict | None = None, qk: dict | None = None, kq: dict | None = None,
              heads: dict | None = None) -> None:
    """Run any combination of ``ov``, ``qk``, ``kq``, and ``heads`` in one shared forward pass over the union of
    documents they touch, sharing ``kq_neurons.attend`` and ``qk_neurons.unrolled`` per layer per batch."""
    active_srcs = [x["src"] for x in (ov, qk, kq, heads) if x is not None]
    if not active_srcs:
        return
    primary = active_srcs[0]
    flow = primary.flow
    geo = geometry.layout(MODEL)
    L = len(geo)
    n_docs = len(docs)

    plans = {}
    all_docs = []
    for name, spec in (("ov", ov), ("qk", qk), ("kq", kq)):
        if spec is None:
            continue
        src = spec["src"]
        src.docs = docs
        keep = src.doc < n_docs
        d = src.doc[keep].long()
        plans[name] = {"doc": d, "pos": src.pos[keep].long(), "row": src.row[keep].long(),
                       "rank": src.rank[keep], "per": src.per_layer}
        if len(d):
            all_docs.append(d)

    head_acc_plan = None
    if heads is not None:
        hsrc = heads["src"]
        keep = hsrc.doc < n_docs
        d = hsrc.doc[keep].long()
        plans["heads"] = {"doc": d, "pos": hsrc.pos[keep].long(), "row": hsrc.row[keep].long(),
                          "rank": None, "per": hsrc.H}
        if len(d):
            all_docs.append(d)
        # Flatten head_acc's per-layer (doc, pos, src, head) into one doc-sorted table for set_batch
        hp_d, hp_p, hp_s, hp_h, hp_l = [], [], [], [], []
        for l, (hd, hp, hs, hh) in heads["plan"].items():
            if len(hd):
                hp_d.append(hd.long())
                hp_p.append(hp.long())
                hp_s.append(hs.long())
                hp_h.append(hh.long())
                hp_l.append(torch.full_like(hd, l, dtype=torch.long))
        if hp_d:
            cat_d = torch.cat(hp_d)
            ord_h = cat_d.argsort(stable=True)
            head_acc_plan = {
                "doc": cat_d[ord_h], "pos": torch.cat(hp_p)[ord_h], "src": torch.cat(hp_s)[ord_h],
                "head": torch.cat(hp_h)[ord_h], "layer": torch.cat(hp_l)[ord_h],
            }
            all_docs.append(head_acc_plan["doc"])

    if not all_docs:
        return
    uniq = torch.unique(torch.cat(all_docs))

    # Hook every layer needed across all active consumers
    y_layers: set[int] = set()
    if heads is not None:
        y_layers.update(range(L))
    for spec in (ov, qk, kq):
        if spec is not None:
            y_layers.update(spec["src"].layers)
    max_t = max((len(docs[d]) for d in uniq.tolist()), default=256)
    upto = max(y_layers) if y_layers else 0
    cap = make_cap(flow, dev, batch_docs, max_t, len(y_layers), upto)
    hooks = primary.input_hooks(cap, lambda h: h, only_layers=sorted(y_layers))
    if ov is not None and ov.get("acc") is not None:
        hooks += ov["acc"].hooks(stack)
    if qk is not None and qk.get("acc") is not None:
        hooks += qk["acc"].hooks(stack)
    if kq is not None and kq.get("accs") is not None:
        hooks += kq["accs"]["k"].hooks(stack) + kq["accs"]["q"].hooks(stack)
    if heads is not None and heads.get("acc") is not None:
        hooks += heads["acc"].hooks(stack)

    kq_widths = {s: {l: kq_neurons.width(MODEL, s, l) for l in kq["src"].layers} for s in "kq"} if kq is not None else None
    kq_bases: dict[int, dict] = {}
    if ov is not None:
        kq_bases = ov["src"].bases
    if kq is not None:
        kq["src"].bases = kq_bases

    what_tag = "+".join(n for n, s in (("heads", heads), ("ov", ov), ("qk", qk), ("kq", kq)) if s is not None)
    t0 = time.perf_counter()
    for i in range(0, len(uniq), batch_docs):
        ds = uniq[i:i + batch_docs]
        lens_list = [len(docs[d]) for d in ds.tolist()]
        ids, mask = corpus.batch([docs[d] for d in ds.tolist()])
        B, T = ids.shape
        lens_t = torch.tensor(lens_list, device=dev)

        b_ov = _slice_plan(plans["ov"], ds, dev) if "ov" in plans else None
        b_qk = _slice_plan(plans["qk"], ds, dev) if "qk" in plans else None
        b_kq = _slice_plan(plans["kq"], ds, dev) if "kq" in plans else None
        b_hd = _slice_plan(plans["heads"], ds, dev) if "heads" in plans else None

        # Configure HeadAccumulators for this batch before the single forward pass
        for spec, batch in ((ov, b_ov), (qk, b_qk)):
            if spec is None or spec.get("acc") is None:
                continue
            acc_batch = {}
            if batch is not None:
                fb, ft, fr, _, _, meta = batch
                per = spec["src"].per_layer
                acc_row = spec.get("acc_row")
                for m, (s_m, e_m) in meta["slices"].items():
                    j_m = fr[s_m:e_m] % per
                    r_m = j_m if acc_row is None else acc_row(m, j_m)
                    acc_batch[m] = (fb[s_m:e_m], ft[s_m:e_m], None, r_m.long())
            spec["acc"].set_batch(acc_batch)

        if kq is not None and kq.get("accs") is not None:
            bk, bq = {}, {}
            if b_kq is not None:
                fb, ft, fr, _, _, meta = b_kq
                ksrc = kq["src"]
                per = ksrc.per_layer
                fr_cpu = meta["fr_cpu"]
                for m, (s_m, e_m) in meta["slices"].items():
                    j_cpu = fr_cpu[s_m:e_m] % per
                    is_q_cpu = j_cpu >= ksrc.off["q"]
                    ik_cpu = (~is_q_cpu).nonzero().squeeze(1)
                    iq_cpu = is_q_cpu.nonzero().squeeze(1)
                    if len(ik_cpu):
                        ik = (ik_cpu + s_m).to(dev)
                        jk = fr[ik] % per
                        rk = (jk // ksrc.nw["k"]) * kq_widths["k"][m] + (jk % ksrc.nw["k"])
                        bk[m] = (fb[ik], ft[ik], torch.full_like(ft[ik], -1), rk.long())
                    if len(iq_cpu):
                        iq = (iq_cpu + s_m).to(dev)
                        jq = fr[iq] % per - ksrc.off["q"]
                        rq = (jq // ksrc.nw["q"]) * kq_widths["q"][m] + (jq % ksrc.nw["q"])
                        bq[m] = (fb[iq], ft[iq], torch.full_like(ft[iq], -1), rq.long())
            kq["accs"]["k"].set_batch(bk)
            kq["accs"]["q"].set_batch(bq)

        if heads is not None and heads.get("acc") is not None:
            bh = {}
            if head_acc_plan is not None:
                hdoc = head_acc_plan["doc"]
                lo = int(torch.searchsorted(hdoc, ds[0]))
                hi = int(torch.searchsorted(hdoc, ds[-1], right=True))
                if lo < hi:
                    hfl_c = head_acc_plan["layer"][lo:hi]
                    ord_hl = hfl_c.argsort(stable=True)
                    hfl_s = hfl_c[ord_hl]
                    hfb = torch.searchsorted(ds, hdoc[lo:hi])[ord_hl].to(dev)
                    hft = head_acc_plan["pos"][lo:hi][ord_hl].to(dev)
                    hfs = head_acc_plan["src"][lo:hi][ord_hl].to(dev)
                    hfh = head_acc_plan["head"][lo:hi][ord_hl].to(dev)
                    uniq_hm, cnt_hm = hfl_s.unique_consecutive(return_counts=True)
                    off = 0
                    for m_val, cnt in zip(uniq_hm.tolist(), cnt_hm.tolist()):
                        bh[m_val] = (hfb[off:off + cnt], hft[off:off + cnt], hfs[off:off + cnt], hfh[off:off + cnt])
                        off += cnt
            heads["acc"].set_batch(bh)

        cap.clear()
        try:
            stack(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
        finally:
            restore_fp32(stack)

        if kq is not None and kq.get("accs") is not None:
            kq["accs"]["k"].flush()
            kq["accs"]["q"].flush()
        if heads is not None and heads.get("acc") is not None:
            heads["acc"].flush()

        # Collect active layers across ov, qk, kq, heads and share prep + fp32_layer per layer
        layers_ov = set(b_ov[5]["slices"]) if b_ov is not None else set()
        layers_qk = set(b_qk[5]["slices"]) if b_qk is not None else set()
        layers_kq = set(b_kq[5]["slices"]) if b_kq is not None else set()
        layers_hd = set(b_hd[5]["slices"]) if b_hd is not None else set()
        ov_state = _new_ov_state() if b_ov is not None else None
        qk_state = _new_ov_state() if b_qk is not None else None
        hd_state = heads["src"].new_batch_state() if b_hd is not None else None
        kq_R, kq_Pos_s, kq_Wt_s, kq_own, kq_wts, kq_Ms, kq_Db, kq_Pos, kq_Fr = [], [], [], [], [], [], [], [], []

        for m in sorted(layers_ov | layers_qk | layers_kq | layers_hd):
            lay = flow.layers[m]
            is_dn = geo[m].deltanet
            is_bgdn = is_dn and geo[m].bilinear
            has_ov_m = m in layers_ov
            has_qk_m = m in layers_qk
            has_kq_m = m in layers_kq
            has_hd_m = m in layers_hd
            bs_ov = b_ov[5]["bs"][m] if has_ov_m else []
            bs_qk = b_qk[5]["bs"][m] if has_qk_m else []
            bs_kq = b_kq[5]["bs"][m] if has_kq_m else []
            bs_hd = b_hd[5]["bs"][m] if has_hd_m else []
            ov_needs_kq = has_ov_m and (m in ov["src"].kq_layers)

            with fp32_layer(stack, m, mixer_parts(lay)):
                prep = None
                xn_prep = None
                bs_u: list[int] = []
                if is_dn:
                    need_unrolled = has_ov_m or has_qk_m or (has_kq_m and is_bgdn)
                    if need_unrolled:
                        bs_u = sorted(set(bs_ov) | set(bs_qk) | (set(bs_kq) if is_bgdn else set()) | set(bs_hd))
                        if bs_u:
                            bs_ut = torch.tensor(bs_u, device=dev)
                            xn_prep = _normed(_input_norm(lay), cap["y", m][bs_ut])[0]
                            la = anatomy.module(lay, anatomy.parts(lay).mixer)
                            prep = kq_neurons.attend_bgdn(la, xn_prep) if is_bgdn else qk_neurons.unrolled(la, xn_prep)
                elif has_kq_m or ov_needs_kq:
                    bs_u = sorted(set(bs_kq) | (set(bs_ov) if ov_needs_kq else set()) | set(bs_hd))
                    if bs_u:
                        if m not in kq_bases:
                            kq_bases[m] = kq_neurons.basis(MODEL, m, dev)
                        bs_ut = torch.tensor(bs_u, device=dev)
                        xn_prep = _normed(_input_norm(lay), cap["y", m][bs_ut])[0]
                        cos, sin = kq_neurons.rope_tables(stack, m, xn_prep)
                        prep = kq_neurons.attend(
                            attention(lay), xn_prep, kq_bases[m], need_ov=(ov_needs_kq or has_kq_m or has_hd_m),
                            ov_basis=flow.ov_bases.get(m), cos=cos, sin=sin,
                        )

                if has_ov_m:
                    s0 = len(ov_state["seen"])
                    _ov_like_layer(ov["src"], m, prep, bs_u if prep is not None else bs_ov, b_ov, cap, lens_list, T, ov_state, dev)
                    _ov_like_add_src(m, cap["y", m], b_ov, ov_state, ov.get("acc"), ov.get("acc_row"), ov["src"].per_layer, s0)
                if has_qk_m:
                    s0 = len(qk_state["seen"])
                    _ov_like_layer(qk["src"], m, prep, bs_u, b_qk, cap, lens_list, T, qk_state, dev)
                    _ov_like_add_src(m, cap["y", m], b_qk, qk_state, qk.get("acc"), None, qk["src"].per_layer, s0)
                if has_kq_m:
                    ksrc = kq["src"]
                    fb_k, ft_k, fr_k, _, fk_k, meta_k = b_kq
                    s_k, e_k = meta_k["slices"][m]
                    bs_ut = torch.tensor(bs_u, device=dev)
                    per_k = ksrc.per_layer
                    bi_all = torch.searchsorted(bs_ut, fb_k[s_k:e_k])
                    y_b = cap["y", m][bs_ut]
                    if kq.get("matcher") is not None:
                        kq["matcher"].match_state(
                            m, prep, lens_t[bs_ut], bi_all, ft_k[s_k:e_k], fr_k[s_k:e_k] % per_k, fk_k[s_k:e_k],
                            ksrc.off["q"], ksrc.nw["k"], ksrc.nw["q"],
                        )
                    ksrc.look(m, prep, bi_all, fr_k[s_k:e_k], ft_k[s_k:e_k], fk_k[s_k:e_k], y_b, lens=lens_t[bs_ut])
                    sp_loc = meta_k["split_loc"][m]
                    if len(sp_loc):
                        idx = (sp_loc + s_k).to(dev)
                        bi_s = torch.searchsorted(bs_ut, fb_k[idx])
                        inv_b = ksrc.input_scale(y_b, m)
                        rr, wp, oo, wt = ksrc.doc_reads(m, prep, bi_s, fr_k[idx] % per_k, ft_k[idx], y_b, inv_b)
                        kq_R.append(rr)
                        if isinstance(wp, tuple):
                            kq_Pos_s.append(wp[0])
                            kq_Wt_s.append(wp[1])
                        else:
                            kq_Pos_s.append(ft_k[idx][:, None])
                            kq_Wt_s.append(wp[:, None])
                        kq_own.append(oo)
                        kq_wts.append(wt)
                        kq_Ms.append(torch.full_like(idx, m))
                        kq_Db.append(fb_k[idx])
                        kq_Pos.append(ft_k[idx])
                        kq_Fr.append(fr_k[idx])
                if has_hd_m:
                    hsrc = heads["src"]
                    meta_h = b_hd[5]
                    s_h, e_h = meta_h["slices"][m]
                    by_doc: dict[int, list[tuple[int, int]]] = {}
                    for b_i, t_i, r_i in zip(meta_h["fb_cpu"][s_h:e_h].tolist(),
                                             meta_h["ft_cpu"][s_h:e_h].tolist(),
                                             meta_h["fr_cpu"][s_h:e_h].tolist()):
                        by_doc.setdefault(b_i, []).append((t_i, r_i))
                    if prep is not None:
                        bs_pos = {b: idx for idx, b in enumerate(bs_u)}
                        mix_shared = prep.un if isinstance(prep, kq_neurons.DeltaKQState) else prep
                        for b_i, b_items in by_doc.items():
                            bi = bs_pos[b_i]
                            Lb = lens_list[b_i]
                            inv = hsrc.input_scale(cap["y", m][b_i, :Lb], m)
                            xn_b = None if is_dn else xn_prep[bi, :Lb]
                            for t_i, r_i in b_items:
                                hsrc.collect_firing(hd_state, mix_shared, m, b_i, r_i, t_i, inv, bi=bi, xn=xn_b)
                    elif is_dn:
                        bs_hd_t = torch.tensor(bs_hd, device=dev)
                        xn_hd = _normed(_input_norm(lay), cap["y", m][bs_hd_t])[0]
                        mix_dn = layers.delta_pattern(anatomy.module(lay, anatomy.parts(lay).mixer), xn_hd)
                        bs_pos = {b: idx for idx, b in enumerate(bs_hd)}
                        for b_i, b_items in by_doc.items():
                            bi = bs_pos[b_i]
                            Lb = lens_list[b_i]
                            inv = hsrc.input_scale(cap["y", m][b_i, :Lb], m)
                            for t_i, r_i in b_items:
                                hsrc.collect_firing(hd_state, mix_dn, m, b_i, r_i, t_i, inv, bi=bi)
                    else:
                        for b_i, b_items in by_doc.items():
                            Lb = lens_list[b_i]
                            y = cap["y", m][b_i, :Lb]
                            inv = hsrc.input_scale(y, m)
                            xn = _normed(_input_norm(lay), y)[0]
                            mix = attention_map(stack, m, xn)
                            for t_i, r_i in b_items:
                                hsrc.collect_firing(hd_state, mix, m, b_i, r_i, t_i, inv)
            cap.pop(("y", m), None)

        # Finish batch source splits on the shared cap (merge ov/qk/kq into one split_rows pass)
        if heads is not None and b_hd is not None:
            heads["src"].finish_batch(cap, hd_state, T)
        split_jobs = []
        if ov is not None:
            if b_ov is not None:
                job = _ov_like_prepare_split(ov["src"], b_ov, ov_state, ov.get("acc"))
                if job is not None:
                    split_jobs.append(job)
            elif ov.get("acc") is not None:
                ov["acc"].flush()
        if qk is not None:
            if b_qk is not None:
                job = _ov_like_prepare_split(qk["src"], b_qk, qk_state, qk.get("acc"))
                if job is not None:
                    split_jobs.append(job)
            elif qk.get("acc") is not None:
                qk["acc"].flush()
        if kq is not None:
            ksrc = kq["src"]
            ksrc.flush()
            if kq_R:
                max_k = max(p.shape[1] for p in kq_Pos_s)
                if any(p.shape[1] < max_k for p in kq_Pos_s):
                    kq_Pos_s = [p if p.shape[1] == max_k else torch.cat([p, p[:, :1].expand(-1, max_k - p.shape[1])], 1) for p in kq_Pos_s]
                    kq_Wt_s = [w if w.shape[1] == max_k else torch.nn.functional.pad(w, (0, max_k - w.shape[1])) for w in kq_Wt_s]
                R_t, Pos_st, Wt_st, own_t, wts_t, Ms_t, Db_t, Pos_t, Fr_t = (
                    torch.cat(x) for x in (kq_R, kq_Pos_s, kq_Wt_s, kq_own, kq_wts, kq_Ms, kq_Db, kq_Pos, kq_Fr)
                )
                Fs = len(Ms_t)
                split_jobs.append({
                    "kind": "kq",
                    "src": ksrc,
                    "Ms": Ms_t,
                    "R": R_t,
                    "db": Db_t,
                    "own": own_t,
                    "wts": wts_t,
                    "fr_s": Fr_t,
                    "fw": (Ms_t, Db_t, Pos_t),
                    "dense": None,
                    "sparse": (torch.arange(Fs, device=dev), Pos_st, Wt_st),
                })
        _run_merged_split_rows(cap, split_jobs, dev)
        cap.clear()

        if i // batch_docs % 50 == 0 or i + batch_docs >= len(uniq):
            print(f"{time.strftime('%H:%M:%S')} fused[{what_tag}]: {min(i + batch_docs, len(uniq))}/{len(uniq)} documents, "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)

    for h in hooks:
        h.remove()
