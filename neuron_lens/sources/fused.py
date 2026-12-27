"""Fused single-forward-pass runner for ``17_firings.py`` across ``ov``, ``qk``, ``kq``, and ``heads``.

Shares one loaded model, one ``Stream``, one forward pass per batch of documents, and (per active layer) one
``kq_neurons.attend`` (for softmax layers) or one ``qk_neurons.unrolled`` (for DeltaNet layers) across all
consumers that touch that layer, eliminating redundant forward passes and mixer recomputation."""
from __future__ import annotations

import time

import torch

from neuron_lens.data import corpus
from neuron_lens.estimator import layers
from neuron_lens.models import anatomy, arch, experts
from neuron_lens.units import kq as kq_neurons, qk as qk_neurons
from neuron_lens.data.catalog import MODEL, N_CONTEXTS
from neuron_lens.estimator.rules import attention
from neuron_lens.sources.fp32 import fp32_layer, restore_fp32
from neuron_lens.sources.heads import _DocPicked
from neuron_lens.sources.stream import _input_norm, mixer_parts


def _slice_plan(plan: dict, ds: torch.Tensor, dev) -> tuple | None:
    """Slice a consumer's doc-sorted firing plan ``(doc, pos, row, rank)`` to batch docs ``ds``."""
    doc = plan["doc"]
    if not len(doc):
        return None
    lo = int(torch.searchsorted(doc, ds[0]))
    hi = int(torch.searchsorted(doc, ds[-1], right=True))
    if lo >= hi:
        return None
    fb = torch.searchsorted(ds, doc[lo:hi]).to(dev)
    ft = plan["pos"][lo:hi].to(dev)
    fr = plan["row"][lo:hi].to(dev)
    fk = plan["rank"][lo:hi].to(dev) if plan["rank"] is not None else None
    per = plan["per"]
    fM = fr // per
    order = fM.argsort(stable=True)
    return fb[order], ft[order], fr[order], fM[order], (None if fk is None else fk[order])


def _ov_like_add_src(m: int, y_m: torch.Tensor, batch: tuple, state: dict, acc, acc_row, per: int, seen_from: int) -> None:
    """Record ``acc.add_src`` for layer ``m`` while ``cap['y', m]`` is still live."""
    if acc is None or "src" not in acc.sites or len(state["seen"]) <= seen_from:
        return
    fb, _, fr, _, _ = batch
    idx, at, _ = (torch.cat(x) for x in zip(*state["seen"][seen_from:]))
    ok = at >= 0
    if ok.any():
        idx, at = idx[ok], at[ok]
        j_m = fr[idx] % per
        r_m = j_m if acc_row is None else acc_row(m, j_m)
        acc.add_src(m, y_m, fb[idx], at, r_m.long())


def _ov_like_finish(src, cap: dict, batch: tuple, state: dict, acc, acc_row, T: int, dev) -> None:
    """Finish one batch for ``OVSources`` or ``QKSources``: ``acc.flush``, ``src_pos``/``src_share``,
    and ``split_rows`` accumulation (``acc.add_src`` already ran per layer before ``cap['y', m]`` was freed)."""
    fb, ft, fr, fM, fk = batch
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
        return
    split = fk < N_CONTEXTS
    fb_s, ft_s, fr_s, fM_s = fb[split], ft[split], fr[split], fM[split]
    fi = torch.searchsorted(split.nonzero().squeeze(1), torch.cat(state["fi"]))
    R_t = torch.cat(R)
    own_t = torch.cat(state["own"])
    wts_t = torch.cat(state["wts"])
    Ms_t = torch.cat(state["Ms"])
    ch_t = torch.cat(state["ch"])
    db_t = torch.cat(state["db"])
    dense_arg = (torch.cat(state["d_pos"]), torch.cat(state["d_wt"])) if state["d_pos"] else None
    sparse_arg = (torch.cat(state["s_pos_i"]), torch.cat(state["s_pos"]), torch.cat(state["s_wt"])) if state["s_pos_i"] else None
    s = src.split_rows(cap, Ms_t, R_t, db_t, (fM_s, fb_s, ft_s), dense=dense_arg, sparse=sparse_arg)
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
        dd["heads"].index_add_(0, rs, heads_c[sel])
        src.err[name].scatter_reduce_(0, Mc[sel], err_c[sel], "amax")
        for m in Mc[sel].unique().tolist():
            at_m = sel & (Mc == m)
            src.sparse[name][m].append((rows[at_m], ni_c[at_m], nv_c[at_m]))
            src.ov[name][m].append((rows[at_m], ai_c[at_m], av_c[at_m]))
    src.count.index_add_(0, fr_s.cpu(), torch.ones(len(fr_s)))
    wid, wl = s["with"]
    n_w, j_w = (wl > 0).nonzero(as_tuple=True)
    for m in fM_s[n_w].unique().tolist():
        at_m = fM_s[n_w] == m
        src.sparse["with"][m].append((fr_s[n_w][at_m].cpu(), wid[n_w, j_w][at_m].int().cpu()))


def _ov_like_layer(src, m: int, prep, bs_u: list[int], batch: tuple, cap: dict, lens: list[int],
                   T: int, state: dict, dev) -> None:
    """Process layer ``m`` for ``OVSources`` or ``QKSources`` using shared ``prep`` over ``bs_u``."""
    fb, ft, fr, fM, fk = batch
    at_m = (fM == m).nonzero().squeeze(1)
    if not len(at_m):
        return
    per = src.per_layer
    split = fk < N_CONTEXTS
    src._bs_lens = torch.tensor([lens[b] for b in bs_u], device=dev)
    for bi, idx, y, inv in src.groups(m, bs_u, at_m, fb, cap, lens):
        reads = src.doc_reads(m, prep, bi, fr[idx] % per, ft[idx], y, inv)
        state["seen"].append((idx, *src.look(m, prep, bi, fr[idx], ft[idx], fk[idx], reads, y)))
        keep_s = split[idx]
        if not keep_s.any():
            continue
        idx_k = idx[keep_s]
        k_len = len(idx_k)
        for c, name in enumerate(src.channels):
            if name not in reads:
                continue
            rr, ww, oo, wt = reads[name]
            rr, oo, wt = rr[keep_s], oo[keep_s], wt[keep_s]
            row_ids = torch.arange(state["n_rows"], state["n_rows"] + k_len, device=dev)
            if isinstance(ww, tuple):
                state["s_pos_i"].append(row_ids)
                state["s_pos"].append(ww[0][keep_s])
                state["s_wt"].append(ww[1][keep_s])
            else:
                state["d_pos"].append(row_ids)
                state["d_wt"].append(torch.nn.functional.pad(ww[keep_s], (0, T - ww.shape[1])))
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
    geo = arch.layout(MODEL)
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
    cap: dict = {}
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
                fb, ft, fr, fM, _ = batch
                per = spec["src"].per_layer
                acc_row = spec.get("acc_row")
                for m in fM.unique().tolist():
                    at_m = (fM == m).nonzero().squeeze(1)
                    j_m = fr[at_m] % per
                    r_m = j_m if acc_row is None else acc_row(m, j_m)
                    acc_batch[m] = (fb[at_m], ft[at_m], None, r_m.long())
            spec["acc"].set_batch(acc_batch)

        if kq is not None and kq.get("accs") is not None:
            bk, bq = {}, {}
            if b_kq is not None:
                fb, ft, fr, fM, _ = b_kq
                ksrc = kq["src"]
                per = ksrc.per_layer
                for m in fM.unique().tolist():
                    at_m = (fM == m).nonzero().squeeze(1)
                    j_m = fr[at_m] % per
                    is_q = j_m >= ksrc.off["q"]
                    if (~is_q).any():
                        ik = at_m[~is_q]
                        jk = j_m[~is_q]
                        rk = (jk // ksrc.nw["k"]) * kq_widths["k"][m] + (jk % ksrc.nw["k"])
                        bk[m] = (fb[ik], ft[ik], torch.full_like(ft[ik], -1), rk.long())
                    if is_q.any():
                        iq = at_m[is_q]
                        jq = j_m[is_q] - ksrc.off["q"]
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
                    hfb = torch.searchsorted(ds, hdoc[lo:hi]).to(dev)
                    hft = head_acc_plan["pos"][lo:hi].to(dev)
                    hfs = head_acc_plan["src"][lo:hi].to(dev)
                    hfh = head_acc_plan["head"][lo:hi].to(dev)
                    hfl = head_acc_plan["layer"][lo:hi].to(dev)
                    for m in hfl.unique().tolist():
                        at_m = (hfl == m).nonzero().squeeze(1)
                        bh[m] = (hfb[at_m], hft[at_m], hfs[at_m], hfh[at_m])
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
        layers_ov = set(b_ov[3].unique_consecutive().tolist()) if b_ov is not None else set()
        layers_qk = set(b_qk[3].unique_consecutive().tolist()) if b_qk is not None else set()
        layers_kq = set(b_kq[3].unique_consecutive().tolist()) if b_kq is not None else set()
        layers_hd = set(b_hd[3].unique_consecutive().tolist()) if b_hd is not None else set()
        ov_state = _new_ov_state() if b_ov is not None else None
        qk_state = _new_ov_state() if b_qk is not None else None
        kq_R, kq_Pos_s, kq_Wt_s, kq_own, kq_wts, kq_Ms, kq_Db, kq_Pos, kq_Fr = [], [], [], [], [], [], [], [], []
        doc_caps: dict[int, dict] = {}

        for m in sorted(layers_ov | layers_qk | layers_kq | layers_hd):
            lay = flow.layers[m]
            is_dn = geo[m].deltanet
            is_bgdn = is_dn and geo[m].bilinear
            has_ov_m = m in layers_ov
            has_qk_m = m in layers_qk
            has_kq_m = m in layers_kq
            has_hd_m = m in layers_hd
            bs_ov = b_ov[0][b_ov[3] == m].unique().tolist() if has_ov_m else []
            bs_qk = b_qk[0][b_qk[3] == m].unique().tolist() if has_qk_m else []
            bs_kq = b_kq[0][b_kq[3] == m].unique().tolist() if has_kq_m else []
            ov_needs_kq = has_ov_m and (m in ov["src"].kq_layers)

            with fp32_layer(stack, m, mixer_parts(lay)):
                prep = None
                bs_u: list[int] = []
                if is_dn:
                    bs_u = sorted(set(bs_ov) | set(bs_qk) | (set(bs_kq) if is_bgdn else set()))
                    if bs_u:
                        bs_ut = torch.tensor(bs_u, device=dev)
                        xn = layers._normed(_input_norm(lay), cap["y", m][bs_ut])[0]
                        la = anatomy.module(lay, anatomy.parts(lay).mixer)
                        prep = kq_neurons.attend_bgdn(la, xn) if is_bgdn else qk_neurons.unrolled(la, xn)
                elif has_kq_m or ov_needs_kq:
                    bs_u = sorted(set(bs_kq) | (set(bs_ov) if ov_needs_kq else set()))
                    if bs_u:
                        if m not in kq_bases:
                            kq_bases[m] = kq_neurons.basis(MODEL, m, dev)
                        bs_ut = torch.tensor(bs_u, device=dev)
                        xn = layers._normed(_input_norm(lay), cap["y", m][bs_ut])[0]
                        cos, sin = kq_neurons.rope_tables(stack, m, xn)
                        kq_split_m = bool((b_kq[4][b_kq[3] == m] < N_CONTEXTS).any()) if has_kq_m else False
                        prep = kq_neurons.attend(
                            attention(lay), xn, kq_bases[m], need_ov=(ov_needs_kq or kq_split_m),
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
                    fb_k, ft_k, fr_k, fM_k, fk_k = b_kq
                    at_m = (fM_k == m).nonzero().squeeze(1)
                    bs_ut = torch.tensor(bs_u, device=dev)
                    per_k = ksrc.per_layer
                    if kq.get("matcher") is not None:
                        bi_all = torch.searchsorted(bs_ut, fb_k[at_m])
                        kq["matcher"].match_state(
                            m, prep, lens_t[bs_ut], bi_all, ft_k[at_m], fr_k[at_m] % per_k, fk_k[at_m],
                            ksrc.off["q"], ksrc.nw["k"], ksrc.nw["q"],
                        )
                    sp_m = fk_k[at_m] < N_CONTEXTS
                    if sp_m.any():
                        idx = at_m[sp_m]
                        bi_s = torch.searchsorted(bs_ut, fb_k[idx])
                        y_b = cap["y", m][bs_ut]
                        inv_b = ksrc.input_scale(y_b, m)
                        rr, wp, oo, wt = ksrc.doc_reads(m, prep, bi_s, fr_k[idx] % per_k, ft_k[idx], y_b, inv_b)
                        ksrc.look(m, prep, bi_s, fr_k[idx], ft_k[idx], lens=lens_t[bs_ut])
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
                    hfb, hft, hfr, hfM, _ = b_hd
                    at_m = (hfM == m).nonzero().squeeze(1)
                    by_doc: dict[int, list[tuple[int, int]]] = {}
                    for b_i, t_i, r_i in zip(hfb[at_m].tolist(), hft[at_m].tolist(), hfr[at_m].tolist()):
                        by_doc.setdefault(b_i, []).append((t_i, r_i))
                    for b_i, b_items in by_doc.items():
                        if b_i not in doc_caps:
                            Lb = lens_list[b_i]
                            doc_caps[b_i] = {k: (_DocPicked(v, b_i * T, Lb) if isinstance(v, experts.Picked) else v[b_i, :Lb])
                                             for k, v in cap.items() if k[0] != "y"}
                        cap_b = doc_caps[b_i]
                        Lb = lens_list[b_i]
                        y = cap["y", m][b_i, :Lb]
                        inv = hsrc.input_scale(y, m)
                        xn = layers._normed(_input_norm(lay), y)[0]
                        mix = (layers.delta_pattern(anatomy.module(lay, anatomy.parts(lay).mixer), xn[None])
                               if is_dn else layers.attention_map(stack, m, xn))
                        for t_i, r_i in b_items:
                            hsrc.firing(cap_b, mix, m, r_i, t_i, inv)
            cap.pop(("y", m), None)
        doc_caps.clear()

        # Finish batch source splits on the shared cap
        if ov is not None:
            if b_ov is not None:
                _ov_like_finish(ov["src"], cap, b_ov, ov_state, ov.get("acc"), ov.get("acc_row"), T, dev)
            elif ov.get("acc") is not None:
                ov["acc"].flush()
        if qk is not None:
            if b_qk is not None:
                _ov_like_finish(qk["src"], cap, b_qk, qk_state, qk.get("acc"), None, T, dev)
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
                s = ksrc.split_rows(cap, Ms_t, R_t, Db_t, (Ms_t, Db_t, Pos_t),
                                    sparse=(torch.arange(Fs, device=dev), Pos_st, Wt_st))
                total = s["emb"] + s["const"] + own_t + s["heads"].sum(1) + s["mlp"]
                rows_c, Mc = Fr_t.cpu(), Ms_t.cpu()
                wts_c, err_c = wts_t.cpu(), (total - wts_t).abs().cpu()
                dd = ksrc.dense["x"]
                ksrc.weight["x"].index_add_(0, rows_c, wts_c)
                dd["emb"].index_add_(0, rows_c, s["emb"].cpu())
                dd["mlp"].index_add_(0, rows_c, s["mlp"].cpu())
                dd["const"].index_add_(0, rows_c, (s["const"] + own_t).cpu())
                dd["heads"].index_add_(0, rows_c, s["heads"].cpu())
                ksrc.err["x"].scatter_reduce_(0, Mc, err_c, "amax")
                ni_c, nv_c = s["ntop"][0].cpu().int(), s["ntop"][1].cpu()
                ai_c, av_c = s["atop"][0].cpu().int(), s["atop"][1].cpu()
                for m in Mc.unique().tolist():
                    at_m = Mc == m
                    ksrc.sparse["x"][m].append((rows_c[at_m], ni_c[at_m], nv_c[at_m]))
                    ksrc.ov["x"][m].append((rows_c[at_m], ai_c[at_m], av_c[at_m]))
                ksrc.count.index_add_(0, rows_c, torch.ones(Fs))
                wid, wl = s["with"]
                n_w, j_w = (wl > 0).nonzero(as_tuple=True)
                for m in Ms_t[n_w].unique().tolist():
                    at_m = Ms_t[n_w] == m
                    ksrc.sparse["with"][m].append((Fr_t[n_w][at_m].cpu(), wid[n_w, j_w][at_m].int().cpu()))

        if i // batch_docs % 50 == 0 or i + batch_docs >= len(uniq):
            print(f"{time.strftime('%H:%M:%S')} fused[{what_tag}]: {min(i + batch_docs, len(uniq))}/{len(uniq)} documents, "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)

    for h in hooks:
        h.remove()
