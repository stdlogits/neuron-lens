"""MLP neuron and sparse-expert source decomposition (``Sources``, ``ExpertSources``)."""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neuron_lens.data import graph
from neuron_lens.models import experts, geometry
from neuron_lens.data.catalog import (
    MODEL,
    N_CONTEXTS,
    column,
    neuron_table,
)
from neuron_lens.data.firings import firing_plan
from neuron_lens.sources.stream import (
    FIRE,
    PIECE,
    RANK,
    RANK_WITH,
    SHARES,
    Held,
    Stream,
    _D2HStage,
    acts_column,
    make_cap,
)


class Sources:
    """The source columns folded into ``mlp_neurons/firings`` and ``graph/context_mlp_L<l>.parquet``, filled over a
    forward pass: ``locate`` a batch's firings, run the stack, ``split`` them."""

    def __init__(self, stack, layers: list[int], dev, positions: int, batch_docs: int = 8):
        self.stack, self.layers, self.dev, self.flow = stack, layers, dev, Stream(stack)
        self.ov_width = self.flow.ov_width  # (the flow goes with the stack, before the tables)
        self.rate_floor = 1 / positions  # a pole seen firing at all fires at least once
        self.L, self.f, self.H = len(stack.layers), self.flow.f, self.flow.n_heads  # f: a sparse layer's experts' and shared
        # expert's neurons (the config's is a dense MLP's); heads on the grid
        self.P = geometry.n_poles(MODEL)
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
        upto = max(layers) if layers else 0
        self.cap = make_cap(self.flow, dev, batch_docs, 256, len(self.layers), upto)
        self.rate_cpu = self.rate.cpu()
        self.held = {l: Held(self.plan[l][2], self.P * self.f, bool(self.ov_width)) for l in layers}  # the lists, on the CPU
        rows, nh = self.P * self.f, lambda l: l + (not self.flow.parallel)  # a layer's poles; the layers whose heads reach its MLP
        # Keep small dense accumulators on device; keep `heads` on device when total footprint fits comfortably.
        heads_bytes = sum(rows * nh(l) * self.H * 4 for l in layers)
        dev_t = torch.device(dev)
        heads_limit = 4 * 2**30
        if dev_t.type == "cuda":
            avail = torch.cuda.mem_get_info(dev_t)[0]
            heads_limit = min(heads_limit, int(avail * 0.25))
        heads_dev = dev if (not self.flow.sparse and heads_bytes <= heads_limit) else "cpu"
        self.heads_dev = heads_dev
        self.dense = {l: {"heads": torch.zeros(rows, nh(l) * self.H, device=heads_dev),
                          "emb": torch.zeros(rows, device=dev), "mlp": torch.zeros(rows, device=dev),
                          "const": torch.zeros(rows, device=dev), "n": torch.zeros(rows, device=dev),
                          "err": torch.zeros((), device=dev)} for l in layers}
        self.n_cpu = {l: torch.zeros(rows) for l in layers}
        self._stage = _D2HStage(dev)
        self.at, self.pending = None, {}

    def _d2h(self) -> _D2HStage:
        st = getattr(self, "_stage", None)
        if st is None:
            st = self._stage = _D2HStage(self.dev)
        return st

    def _n_cpu(self, M: int) -> torch.Tensor:
        nc = getattr(self, "n_cpu", None)
        if nc is None:
            nc = self.n_cpu = {l: d["n"].cpu().clone() for l, d in self.dense.items()}
        elif M not in nc:
            nc[M] = self.dense[M]["n"].cpu().clone()
        return nc[M]

    def hooks(self) -> list:
        return self.flow.hooks(self.cap, lambda h: h[self.at],
                               upto=max(self.layers) if self.layers else None,
                               x_layers=self.layers)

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
        st = self._d2h()
        try:
            if self.flow.sparse:
                self._split_sparse()
            else:
                self._split_dense()
            st.drain()
        except Exception:
            st.reset()
            raise
        finally:
            self.cap.clear()
        for M, (row, _, lo) in self.pending.items():
            self.held[M].finish(lo, lo + len(row), self._n_cpu(M), self.rate_cpu, self.rate_floor)

    def _collect_base(self) -> list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Run ``self.base(M, ...)`` in VRAM-bounded chunks for every pending layer ``M``, accumulating
        heads/emb/const/ov into ``self.dense``/``self.held`` (staging CPU transfers asynchronously via ``_D2HStage``)
        and returning ``(M, r_gpu, u, r_eff, non_n)`` for layers ``M > 0``."""
        dev, st = self.dev, self._d2h()
        entries = []
        for M in sorted(self.pending):
            row, u, lo = self.pending[M]
            if not len(row):
                continue
            r_gpu = row.long()
            d = self.dense[M]
            n_cpu = self._n_cpu(M)
            nh = M + (not self.flow.parallel)
            end = int(self.flow.head_end[nh - 1]) if nh and len(self.flow.head_end) else 1
            bstep = max(1, PIECE // max(1, end))
            r_parts, non_parts = [], []
            for s in range(0, len(r_gpu), bstep):
                e = min(s + bstep, len(r_gpu))
                rs = r_gpu[s:e]
                r_cpu = self.held[M].row[lo + s:lo + e]
                base = self.base(M, rs, u[s:e])
                if self.heads_dev == dev:
                    d["heads"].index_add_(0, rs, base["heads"])
                else:
                    h_cpu = st.copy(base["heads"], torch.float32)
                    st.add(d["heads"].index_add_, 0, r_cpu, h_cpu)
                d["emb"].index_add_(0, rs, base["emb"])
                d["const"].index_add_(0, rs, base["const"])
                d["n"].index_add_(0, rs, torch.ones(len(rs), device=dev))
                n_cpu.index_add_(0, r_cpu, torch.ones(len(r_cpu)))
                if base["ov"] is not None:
                    ov_ids, ov_vals = base["ov"]
                    st.add(self.held[M].put, torch.arange(lo + s, lo + e), "ov",
                           st.copy(ov_ids, torch.int32), st.copy(ov_vals, torch.float32))
                non_s = base["emb"] + base["const"] + base["heads"].sum(1)
                if M == 0:
                    d["err"] = torch.maximum(d["err"], (non_s - 1).abs().amax())
                else:
                    r_parts.append(base["r_eff"])
                    non_parts.append(non_s)
            if M > 0:
                entries.append((M, r_gpu, u, torch.cat(r_parts), torch.cat(non_parts)))
        return entries

    def _split_dense(self) -> None:
        """Layer-outer dense split for both regular and ``cast=True`` stacks: sweeps each upstream layer ``l`` ONCE per
        batch (zero O(L²) ``cap['a', l][u]`` concatenations, single upcast on cast stacks, and unique-position
        ``fires_with`` merged per unique position ``U`` instead of per firing)."""
        cap, dev, f, P, st = self.cap, self.dev, self.f, self.P, self._d2h()
        entries = self._collect_base()
        if not entries:
            return
        all_r = torch.cat([e[3] for e in entries])
        all_u = torch.cat([e[2] for e in entries])
        N_tot = len(all_r)
        max_M = entries[-1][0]
        slices_M = []
        by_M = {}
        pos0 = 0
        for M, r_gpu, u_m, _, non_n in entries:
            slices_M.append((M, pos0, pos0 + len(r_gpu), r_gpu, non_n))
            by_M[M] = (u_m, self.pending[M][2], len(r_gpu))
            pos0 += len(r_gpu)
        has_scalars = bool((self.flow.scalars[:max_M] != 1.0).any())
        is_bar = self.flow.bar
        if has_scalars or is_bar:
            all_M = torch.cat([torch.full((b - a,), M, dtype=torch.long, device=dev) for M, a, b, _, _ in slices_M])
            sc_cum = torch.cat([torch.ones(1, device=dev), self.flow.scalars.cumprod(0)]) if has_scalars else None
        rw_m_all = None
        if is_bar:
            U_rw = cap["emb"].shape[0]
            max_src = max((cap["rw_m", mv].shape[-1] for mv in range(self.L) if ("rw_m", mv) in cap), default=1)
            rw_m_all = torch.ones(self.L, U_rw, max_src, device=dev)
            for mv in range(self.L):
                if ("rw_m", mv) in cap:
                    rw_m = cap["rw_m", mv]
                    rw_m_all[mv, :, :rw_m.shape[-1]] = rw_m
        nsum = torch.zeros(N_tot, device=dev)
        drv_abs = torch.full((N_tot, RANK), -1.0, device=dev)
        drv_val = torch.zeros(N_tot, RANK, device=dev)
        drv_pid = torch.full((N_tot, RANK), -1, dtype=torch.int32, device=dev)
        U_tot = cap["emb"].shape[0]
        wit_lift_u = torch.zeros(U_tot, RANK_WITH, device=dev)
        wit_pid_u = torch.full((U_tot, RANK_WITH), -1, dtype=torch.int32, device=dev)
        wstep = max(1, (16 * 2**20) // RANK_WITH)
        step = max(1, PIECE // max(1, f))
        ei = 0
        for l in range(max_M):
            while ei < len(slices_M) and slices_M[ei][0] <= l:
                ei += 1
            if ei >= len(slices_M):
                break
            offset = slices_M[ei][1]
            w_l = self.flow.layer_write(l, dev)
            a_all = cap["a", l]
            ms_l = cap.get(("mlp", l))
            U = len(a_all)
            # Fires-with at layer l: computed and merged once per unique position U.
            tp, irp = self.thresh_pos[l * f:(l + 1) * f], self.inv_rate_pos[l * f:(l + 1) * f]
            if U:
                if P == 2:
                    neg_u = a_all < 0
                    th_u = torch.where(neg_u, self.thresh_neg[l * f:(l + 1) * f], tp)
                    fires_u = (a_all.abs() >= th_u) & (th_u > 0)
                    ir_u = torch.where(neg_u, self.inv_rate_neg[l * f:(l + 1) * f], irp)
                else:
                    neg_u = None
                    fires_u = (a_all >= tp) & (tp > 0)
                    ir_u = irp.expand_as(a_all)
                kw = min(RANK_WITH, f)
                wl_u, wj_u = torch.where(fires_u, ir_u, 0.0).topk(kw, dim=1)
                wp_u = (l * P * f + wj_u + (f * neg_u.gather(1, wj_u).long() if neg_u is not None else 0)).int()
                ml = torch.cat([wit_lift_u, wl_u], 1)
                mp_w = torch.cat([wit_pid_u, wp_u], 1)
                wit_lift_u, best_iw = ml.topk(RANK_WITH, dim=1)
                wit_pid_u = mp_w.gather(1, best_iw)
                target_M = l + 1
                if target_M in by_M:
                    u_m, lo_m, n_m = by_M[target_M]
                    pid_u_clean = torch.where(wit_lift_u > 0, wit_pid_u, -1)
                    for ws in range(0, n_m, wstep):
                        we = min(ws + wstep, n_m)
                        st.add(self.held[target_M].put, torch.arange(lo_m + ws, lo_m + we), "with",
                               st.copy(pid_u_clean[u_m[ws:we]], torch.int32))
            kl = min(RANK, f)
            for s in range(offset, N_tot, step):
                e = min(s + step, N_tot)
                u_s = all_u[s:e]
                rn = self.flow.layer_reads(all_r[s:e], l, write=w_l)
                a_s = a_all[u_s]
                if ms_l is not None:
                    rn = rn * ms_l[u_s][:, None]
                if is_bar:
                    slot = self.flow.bar_slot(l)
                    bg = rw_m_all[all_M[s:e], u_s, slot] * self.flow.mlp_gains[l]
                    rn = rn * bg[:, None]
                elif has_scalars:
                    rn = rn * (sc_cum[all_M[s:e]] / sc_cum[l])[:, None]
                contrib = rn * a_s
                nsum[s:e] += contrib.sum(1)
                top_a, top_j = contrib.abs().topk(kl, dim=1)
                top_v = contrib.gather(1, top_j)
                top_p = (l * P * f + top_j + (f * (a_s.gather(1, top_j) < 0).long() if P == 2 else 0)).int()
                ma = torch.cat([drv_abs[s:e], top_a], 1)
                mv = torch.cat([drv_val[s:e], top_v], 1)
                mp = torch.cat([drv_pid[s:e], top_p], 1)
                best_a, best_i = ma.topk(RANK, dim=1)
                drv_abs[s:e] = best_a
                drv_val[s:e] = mv.gather(1, best_i)
                drv_pid[s:e] = mp.gather(1, best_i)
            del w_l
        for M, a_m, b_m, r_gpu, non_n in slices_M:
            d = self.dense[M]
            nm = nsum[a_m:b_m]
            d["mlp"].index_add_(0, r_gpu, nm)
            d["err"] = torch.maximum(d["err"], (non_n + nm - 1).abs().amax())
            idx = torch.arange(self.pending[M][2], self.pending[M][2] + len(r_gpu))
            st.add(self.held[M].put, idx, "driven",
                   st.copy(drv_pid[a_m:b_m], torch.int32), st.copy(drv_val[a_m:b_m], torch.float32))

    def base(self, M: int, row: torch.Tensor, u: torch.Tensor) -> dict:
        """``Stream.neuron_base`` for the rows ``row`` of layer ``M``'s table firing at ``u``: a pole's read."""
        return self.flow.neuron_base(self.cap, M, row % self.f, u)

    def _split_sparse(self) -> None:
        """Active-expert sparse split: sweeps upstream layers ``l = 0..max(M)-1`` once across all target layers in the
        batch, multiplying only the ``k`` routed experts (plus shared expert) at each firing and streaming top-``RANK``
        ``driven`` and top-``RANK_WITH`` ``fires-with`` without materializing dense ``[N, M·f]`` tensors."""
        cap, dev, f, P, st = self.cap, self.dev, self.f, self.P, self._d2h()
        entries = self._collect_base()
        if not entries:
            return
        all_r = torch.cat([e[3] for e in entries])
        all_u = torch.cat([e[2] for e in entries])
        N_tot = len(all_r)
        max_M = entries[-1][0]
        slices_M = []
        by_M = {}
        pos0 = 0
        for M, r_gpu, u_m, _, non_n in entries:
            slices_M.append((M, pos0, pos0 + len(r_gpu), r_gpu, non_n))
            by_M[M] = (u_m, self.pending[M][2], len(r_gpu))
            pos0 += len(r_gpu)
        has_scalars = bool((self.flow.scalars[:max_M] != 1.0).any())
        is_bar = self.flow.bar
        if has_scalars or is_bar:
            all_M = torch.cat([torch.full((b - a,), M, dtype=torch.long, device=dev) for M, a, b, _, _ in slices_M])
            sc_cum = torch.cat([torch.ones(1, device=dev), self.flow.scalars.cumprod(0)]) if has_scalars else None
        rw_m_all = None
        if is_bar:
            U_rw = cap["emb"].shape[0]
            max_src = max((cap["rw_m", mv].shape[-1] for mv in range(self.L) if ("rw_m", mv) in cap), default=1)
            rw_m_all = torch.ones(self.L, U_rw, max_src, device=dev)
            for mv in range(self.L):
                if ("rw_m", mv) in cap:
                    rw_m = cap["rw_m", mv]
                    rw_m_all[mv, :, :rw_m.shape[-1]] = rw_m
        nsum = torch.zeros(N_tot, device=dev)
        drv_abs = torch.full((N_tot, RANK), -1.0, device=dev)
        drv_val = torch.zeros(N_tot, RANK, device=dev)
        drv_pid = torch.full((N_tot, RANK), -1, dtype=torch.int32, device=dev)
        U_tot = cap["emb"].shape[0]
        wit_lift_u = torch.zeros(U_tot, RANK_WITH, device=dev)
        wit_pid_u = torch.full((U_tot, RANK_WITH), -1, dtype=torch.int32, device=dev)
        wstep = max(1, (16 * 2**20) // RANK_WITH)
        ei = 0
        for l in range(max_M):
            while ei < len(slices_M) and slices_M[ei][0] <= l:
                ei += 1
            if ei >= len(slices_M):
                break
            offset = slices_M[ei][1]
            picked = cap["a", l]
            exp_u, act_u, sh_u = picked.active()
            U, k = exp_u.shape
            E, I = picked.r.E, picked.r.I
            i_range = torch.arange(I, device=dev)
            w_down = experts.prepare_down(self.stack.layers[l], all_r.device)
            # Chunk firings so transient [chunk, k·I] tensors stay under ~1.5 GB even on dense MoE batches.
            sp_chunk = max(1, (16 * 2**20) // max(1, k * I))
            for s in range(offset, N_tot, sp_chunk):
                e = min(s + sp_chunk, N_tot)
                r = all_r[s:e]
                u = all_u[s:e]
                N = e - s
                exp = exp_u[u]
                dots, sh_dots = experts.active_write_reads(self.stack.layers[l], r, exp, w_down=w_down)
                if ("mlp", l) in cap:
                    ms = cap["mlp", l][u]
                    dots = dots * ms[:, None, None]
                    if sh_dots is not None:
                        sh_dots = sh_dots * ms[:, None]
                if is_bar:
                    bg = rw_m_all[all_M[s:e], u, self.flow.bar_slot(l)] * self.flow.mlp_gains[l]
                    dots = dots * bg[:, None, None]
                    if sh_dots is not None:
                        sh_dots = sh_dots * bg[:, None]
                elif has_scalars:
                    sc = sc_cum[all_M[s:e]] / sc_cum[l]
                    dots = dots * sc[:, None, None]
                    if sh_dots is not None:
                        sh_dots = sh_dots * sc[:, None]
                act = act_u[u]
                routed_col = (exp[:, :, None] * I + i_range).view(N, k * I).int()
                routed_c = (dots * act).view(N, k * I)
                routed_a = act.view(N, k * I)
                if sh_u is not None:
                    sh_a = sh_u[u]
                    sh_col = torch.arange(E * I, f, dtype=torch.int32, device=dev).expand(N, -1)
                    contrib = torch.cat([routed_c, sh_dots * sh_a], 1)
                    col = torch.cat([routed_col, sh_col], 1)
                    act_f = torch.cat([routed_a, sh_a], 1)
                else:
                    contrib, col, act_f = routed_c, routed_col, routed_a
                nsum[s:e] += contrib.sum(1)
                kl = min(RANK, contrib.shape[1])
                top_a, top_j = contrib.abs().topk(kl, dim=1)
                top_v = contrib.gather(1, top_j)
                top_c = col.gather(1, top_j).long()
                top_p = (l * P * f + top_c + (f * (act_f.gather(1, top_j) < 0).long() if P == 2 else 0)).int()
                ma = torch.cat([drv_abs[s:e], top_a], 1)
                mv = torch.cat([drv_val[s:e], top_v], 1)
                mp = torch.cat([drv_pid[s:e], top_p], 1)
                best_a, best_i = ma.topk(RANK, dim=1)
                drv_abs[s:e] = best_a
                drv_val[s:e] = mv.gather(1, best_i)
                drv_pid[s:e] = mp.gather(1, best_i)
            del w_down
            # Fires-with at layer l: computed and merged once over unique positions U.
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
            if U:
                kw = min(RANK_WITH, col_u.shape[1])
                wl_u, wj_u = torch.where(fires_u, ir_u, 0.0).topk(kw, dim=1)
                wc_u = col_u.gather(1, wj_u)
                wp_u = (l * P * f + wc_u + (f * neg_u.gather(1, wj_u).long() if neg_u is not None else 0)).int()
                ml = torch.cat([wit_lift_u, wl_u], 1)
                mp = torch.cat([wit_pid_u, wp_u], 1)
                wit_lift_u, best_i = ml.topk(RANK_WITH, dim=1)
                wit_pid_u = mp.gather(1, best_i)
                target_M = l + 1
                if target_M in by_M:
                    u_m, lo_m, n_m = by_M[target_M]
                    pid_u_clean = torch.where(wit_lift_u > 0, wit_pid_u, -1)
                    for ws in range(0, n_m, wstep):
                        we = min(ws + wstep, n_m)
                        st.add(self.held[target_M].put, torch.arange(lo_m + ws, lo_m + we), "with",
                               st.copy(pid_u_clean[u_m[ws:we]], torch.int32))
        for M, a_m, b_m, r_gpu, non_n in slices_M:
            d = self.dense[M]
            nm = nsum[a_m:b_m]
            d["mlp"].index_add_(0, r_gpu, nm)
            d["err"] = torch.maximum(d["err"], (non_n + nm - 1).abs().amax())
            dp, dv = drv_pid[a_m:b_m], drv_val[a_m:b_m]
            idx = torch.arange(self.pending[M][2], self.pending[M][2] + len(r_gpu))
            st.add(self.held[M].put, idx, "driven", st.copy(dp, torch.int32), st.copy(dv, torch.float32))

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
        self._n_cpu(M).index_add_(0, r_gpu.cpu(), torch.ones(len(r_gpu)))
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
        lift = torch.where(fires, inv_rate, 0.0)
        top_w = lift.topk(min(RANK_WITH, Mf), dim=1).indices
        fired_w = fires.gather(1, top_w)
        pid_w = torch.where(fired_w, self._col_to_pid(top_w, neg.gather(1, top_w) if neg is not None else None).int(), -1)
        self.held[M].put(idx, "with", pid_w)

    def state(self) -> dict:
        dense = {l: {k: v.cpu() for k, v in d.items()} for l, d in self.dense.items()}
        return {"dense": dense, "held": self.held}

    def load(self, state: dict) -> None:
        self.dense = {}
        self.n_cpu = {}
        for l, d in state["dense"].items():
            self.dense[l] = {
                "heads": d["heads"].to(self.heads_dev),
                "emb": d["emb"].to(self.dev), "mlp": d["mlp"].to(self.dev),
                "const": d["const"].to(self.dev), "n": d["n"].to(self.dev), "err": d["err"].to(self.dev),
            }
            self.n_cpu[l] = d["n"].cpu().clone()
        self.held = state["held"]

    def table(self, M: int) -> tuple[dict, pa.Table]:
        """Layer ``M``'s non-key source scalar columns (folded into ``mlp_neurons/firings``) and canonical ``graph``
        edges (``context_driven``, ``context_with``)."""
        f, H, P = self.f, self.H, self.P
        d = {k: v.cpu() for k, v in self.dense[M].items()}
        n = d["n"].clamp_min(1)
        cols = {"n_contexts": pa.array(d["n"].to(torch.int16).numpy(), pa.int16())}
        for k in SHARES:
            cols[f"{k}_share"] = pa.array((d[k] / n).numpy(), pa.float32())
        mean_heads = d["heads"] / n[:, None]
        cols["head_share"] = pa.array(mean_heads.sum(1).numpy(), pa.float32())
        held = self.held[M]
        held.flush(d["n"], self.rate_cpu, self.rate_floor)
        dst_u = np.tile(np.arange(f, dtype=np.int32), P)
        dst_p = np.concatenate([np.full(f, s, dtype=np.int8) for s in geometry.signs(MODEL)])
        parts = [
            graph.head_top_to_table("mlp", M, dst_u, dst_p, mean_heads, H, d["n"] == 0, channel="read"),
            graph.from_pole_in("mlp", "mlp", M, dst_u, dst_p, *held.out["driven"], f, P,
                               channel="read", mechanism="context_driven"),
        ]
        if self.ov_width:
            parts.append(graph.from_pole_in("ov", "mlp", M, dst_u, dst_p, *held.out["ov"], self.ov_width, 2,
                                            channel="read", mechanism="context_driven"))
        wi, wl, wc = held.out["with"]
        parts.append(graph.from_pole_in("mlp", "mlp", M, dst_u, dst_p, wi, wl, f, P,
                                        channel="self", mechanism="context_with", aux=wc))
        nonempty = [t for t in parts if t.num_rows > 0]
        gtab = pa.concat_tables(nonempty) if nonempty else graph.empty_table()
        return cols, gtab


class ExpertSources(Sources):
    """The source columns folded into ``experts/firings`` and ``graph/context_experts_L<l>.parquet``
    (``firings.py --parts experts``): what drives each expert of a sparse MLP at its
    first ``N_CONTEXTS`` top firings (``activations.py``: by the norm of its output), through its two inputs, each a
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

    def __init__(self, stack, dev, positions: int, plan: dict[int, tuple], E: int, batch_docs: int = 8):
        """``plan``: per layer ``(doc, pos, expert)``, sorted by document (``firings.firing_plan``), the documents
        counted in the pass's list."""
        super().__init__(stack, [], dev, positions, batch_docs=batch_docs)
        self.E, self.layers = E, sorted(plan)
        upto = max(self.layers) if self.layers else 0
        self.cap = make_cap(self.flow, dev, batch_docs, 256, len(self.layers), upto)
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
        self.n_cpu = {l: torch.zeros(2 * E) for l in self.layers}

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

    def table(self, M: int) -> tuple[dict, pa.Table]:
        """Layer ``M``'s non-key source scalar columns (folded into ``experts/firings``) and canonical ``graph`` edges."""
        E, f, H, P = self.E, self.f, self.H, self.P
        d = {k: v.cpu() for k, v in self.dense[M].items()}
        n = d["n"].clamp_min(1)
        cols = {"n_contexts": pa.array(d["n"][:E].to(torch.int16).numpy(), pa.int16())}
        held = self.held[M]
        held.flush(d["n"], self.rate_cpu, self.rate_floor)
        dst_u = np.arange(E, dtype=np.int32)
        dst_p = np.zeros(E, dtype=np.int8)
        parts = []
        for c, name in enumerate(self.channels):
            rows = slice(c * E, (c + 1) * E)
            nc = n[rows]
            for k in SHARES:
                cols[f"{name}_{k}_share"] = pa.array((d[k][rows] / nc).numpy(), pa.float32())
            mean_heads = d["heads"][rows] / nc[:, None]
            cols[f"{name}_head_share"] = pa.array(mean_heads.sum(1).numpy(), pa.float32())
            parts.append(graph.head_top_to_table("expert", M, dst_u, dst_p, mean_heads, H, d["n"][rows] == 0, channel=name))
            parts.append(graph.from_pole_in("mlp", "expert", M, dst_u, dst_p, *(x[rows] for x in held.out["driven"]),
                                            f, P, channel=name, mechanism="context_driven"))
            if self.ov_width:
                parts.append(graph.from_pole_in("ov", "expert", M, dst_u, dst_p, *(x[rows] for x in held.out["ov"]),
                                                self.ov_width, 2, channel=name, mechanism="context_driven"))
        wi, wl, wc = (x[:E] for x in held.out["with"])  # the output's rows: one per firing
        parts.append(graph.from_pole_in("mlp", "expert", M, dst_u, dst_p, wi, wl, f, P,
                                        channel="self", mechanism="context_with", aux=wc))
        nonempty = [t for t in parts if t.num_rows > 0]
        gtab = pa.concat_tables(nonempty) if nonempty else graph.empty_table()
        return cols, gtab
