"""Do the direct weight edges name what drives a pole when it fires? (findings §12)

**Poles.** §3's random MLP neurons (``causal_lens.random_neurons``: 32 a layer, seed 0) of layers 1+,
both poles, at their first ``N_CONTEXTS`` top firings (the ``acts`` table's ``top_doc``, ``top_pos``:
the firings the cards show), where they fired (``top_val > 0``).

**The direct decomposition** (``neuron_lens.sources``). At a firing of pole B (layer M, position t), B's MLP
input is the residual ``x`` there, normalized, and ``x`` is a sum: the embedding, every head's write at layers ≤ M
and every MLP neuron's at layers < M, all at t. Holding the norm's scale and the activation's ratio ``s = φ(g)/g``
(RelP's rules), B's gate and up pre-activations ``g``, ``u`` split exactly over these sources, and so
does its activation by the half rule: source X contributes ``½ s (g u_X + u g_X)``, and the
contributions sum to ``a = φ(g) u``. A share is a contribution over ``a`` (positive: it drives the
pole). An upstream MLP neuron is in the pole its activation's sign gives, and *fires* at ``act_top / 4``
or more there (the ``acts`` tables' rate threshold). The model runs in fp32 (bf16 rounds weak writes
away; §4), up to layer M's MLP.

**Per firing** (``K`` = the edges table's list length):

- ``emb``, ``heads``, ``mlp``: each kind of source's share, the last the MLP neurons' (they sum to 1);
- ``top``: the share from the ``K`` MLP neuron poles that contribute most there, a ceiling for any list;
  ``fire_top``: the share of the ``K`` largest |contributions| whose source fires;
- ``listed``: the share from the pole's ``K`` in-edges (``16_edges.py``), each counted where its
  source is in the listed pole; ``random``: from ``K`` random poles of layers < M;
- ``fire``: the share of in-edge sources that fire; ``fire_random``: of the random poles;
- ``recall``: the share of the ``K`` largest |contributions| that are in-edges; ``recall_ctrl``: that
  are in-edges of the next sampled pole of the layer;
- ``rho``: Spearman over every upstream MLP neuron between its edge push (``s · cos · act_top · ‖w‖``,
  in the pole it is in) and its contribution; ``rho_cos``: with the cosine alone;
- ``gate_neg``: whether the gate pre-activation is negative there (SiLU's negative lobe, where the
  read direction ``â ± b̂`` points the wrong way).

A pole's value is its mean over its firings; bands give medians over poles (``gate_neg``: the share of
all their firings). ``err`` is the largest
``|Σ contributions − a| / |a|`` (the decomposition's check) and ``a_cat`` the median ratio of ``a``
to the catalog's ``top_val`` (bf16 activations).

``measure`` saves per-firing values to ``data/causal/<model>-edges.pt`` after every layer and
resumes there (Qwen3-8B on an M5 Max, MPS, fp32: 15 minutes); ``score`` writes
``data/summary/edges_in_context_<model>.{log,json}``; ``explain`` prints one pole's largest sources,
MLP neurons and heads, by their mean share over its firings, beside its in-edges. The documents come from
``catalog.documents``.

    python scripts/checks/edges_in_context.py measure [--layers 1,14,30]
    python scripts/checks/edges_in_context.py score
    python scripts/checks/edges_in_context.py explain 14 1561 +
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.checks.causal_lens import CAUSAL, random_neurons
from neuron_lens import device as dev_util
from neuron_lens.data import graph
from neuron_lens.estimator import metric
from neuron_lens.models import anatomy, experts, geometry, plans, projections, registry
from neuron_lens.data.catalog import (
    MODEL,
    N_CONTEXTS,
    TOP,
    column,
    documents,
    entry,
    head_entry,
    lobe_signs,
    neuron_table,
)
from neuron_lens.paths import SUMMARY
from neuron_lens.sources import Stream, load_fp32_stack, restore_fp32
from neuron_lens.sources.stream import times
from neuron_lens.data.stats import average_ranks
from relp.rules import mlp_act

STEM = registry.stem(MODEL)
SIGNS = geometry.signs(MODEL)
P = len(SIGNS)  # a neuron's poles
PER_LAYER = 32  # §3's random picks
BATCH = 16
FIRE = 1 / 4  # of act_top: the acts tables' rate threshold
PER_FIRING = ("emb", "heads", "mlp", "top", "fire_top", "listed", "random", "fire", "fire_random", "recall",
              "recall_ctrl", "rho", "rho_cos", "gate_neg", "err", "a_cat")
PATH = CAUSAL / f"{STEM}-edges.pt"


class Stop(Exception):
    pass


def firings(layer: int, neurons: list[int]) -> tuple[torch.Tensor, ...]:
    """``(doc, pos, val)``, each ``[n, P, N_CONTEXTS]``: the neurons' first top firings per pole (``+``, ``−``)."""
    t = pq.read_table(neuron_table("acts", layer), columns=["top_doc", "top_pos", "top_val"])
    rows = torch.tensor([p * (t.num_rows // P) + n for p in range(P) for n in neurons])
    return tuple(column(t, k, N_CONTEXTS)[rows].view(P, len(neurons), -1).transpose(0, 1)
                 for k in ("top_doc", "top_pos", "top_val"))


def in_edges(layer: int, neurons: list[int], f: int, k: int = TOP) -> torch.Tensor:
    """``[n, P, K]``: each pole's in-edges as global pole ids ``l · P·f + row`` (−1 where none)."""
    all_ids = graph.top_in_ids("weights_mlp", layer, f, P, f, P, k,
                               src_site="mlp", dst_site="mlp", mechanism="weight", channel="read")
    rows = torch.tensor([q * f + n for q in range(P) for n in neurons])
    return all_ids[rows].view(P, len(neurons), k).transpose(0, 1)


class Model:
    """The model in fp32 with what the decomposition needs: each pole's activation scale (``act_top``, ``[L, 2f]``),
    every layer's writes, and the typical scale of the norm after each layer's MLP (``16_edges.py``'s; 1 where none
    follows). Writes and reads meet in the residual's metric at the firing pole's MLP input, as ``16_edges.py``."""

    def __init__(self, dev, offload: int | None = None, cast: bool | None = None):
        dev_util.enable_tf32(dev)
        self.stack, self.dev = load_fp32_stack(MODEL, dev, offload=offload, cast=cast), dev
        self.flow = Stream(self.stack)
        self.L, self.f = len(self.stack.layers), self.flow.f  # a sparse layer's experts' neurons, then its shared expert's
        self.H = self.flow.n_heads  # heads on the grid (arch.max_heads), each layer's first
        self.act_top = torch.stack([torch.from_numpy(pq.read_table(neuron_table("acts", l), columns=["act_top"])
                                                     .column(0).to_numpy().copy()).float() for l in range(self.L)]).to(dev)
        saved = json.loads((SUMMARY / f"edges_{STEM}.json").read_text())
        self.mlp_scale = torch.tensor(saved.get("mlp_scale", [1.0] * self.L), device=dev)
        self._norms_M: int | None = None
        self._norms: list[torch.Tensor] | None = None
        self._lobe: dict[int, torch.Tensor] = {}

    def _compute_c_b(self, M: int, neuron: torch.Tensor, pole: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        """Unit read covectors ``[N, d]`` in metric ``s2`` at layer ``M``'s MLP input."""
        lay, dev, f = self.stack.layers[M], self.dev, self.f
        parts = anatomy.parts(lay)
        g_rows, u_rows, _ = self.flow.read_rows(lay, M, neuron, 1.0)  # (a sparse layer's: experts.Rows)
        gamma = anatomy.norm_scale(lay, parts.n2, g_rows.shape[1]).to(dev)  # ones where the MLP reads the residual itself (OLMo)

        def unit(r):  # a read row times the norm's scale, centred where it centres, at unit length in the metric
            c = geometry.centre(r * gamma, MODEL)
            return c / metric.cov_norm(c, s2)

        if P == 1:  # ungated: the input row
            return unit(g_rows)
        a_hat, b_hat = unit(g_rows), unit(u_rows)
        lobe_m = self._lobe.get(M)
        if lobe_m is None:
            lobe_m = lobe_signs(M).to(dev)
            self._lobe[M] = lobe_m
        lobe = lobe_m[neuron + f * (pole < 0)][:, None]
        c_b = torch.where(lobe < 0, -pole[:, None] * b_hat, a_hat + pole[:, None] * b_hat)  # as mlp_neurons.read_rows
        return c_b / metric.cov_norm(c_b, s2)

    def _layer_norms_sparse(self, l: int, s2: torch.Tensor, w_down: torch.Tensor | None) -> torch.Tensor:
        """``[f]`` fp32 ``vec_norm`` of sparse layer ``l``'s writes in metric ``s2`` using bounded expert chunks."""
        lay = self.stack.layers[l]
        dev = s2.device
        post = projections.mlp_norm(lay)
        post_w = None if post is None else post.weight.to(dev, torch.float32)
        w_src = lay.mlp.experts.down_proj if w_down is None else w_down
        E_l, d_l, I_l = w_src.shape
        ec = max(1, min((16 * 1024) // max(1, I_l), (64 << 20) // max(1, 4 * d_l * I_l)))
        n_parts = []
        for e0 in range(0, E_l, ec):
            w_blk = w_src[e0:e0 + ec]
            if w_down is None:
                w_blk = w_blk.to(dev, torch.float32, non_blocking=True)
            we = w_blk.transpose(1, 2).reshape(-1, d_l)
            if post_w is not None:
                we = we * post_w
            n_parts.append(metric.vec_norm(we, s2).squeeze(1))
            del w_blk, we
        sh = getattr(lay.mlp, "shared_expert", None)
        if sh is not None:
            w_sh = sh.down_proj.weight.to(dev, torch.float32, non_blocking=True).T
            if post_w is not None:
                w_sh = w_sh * post_w
            n_parts.append(metric.vec_norm(w_sh, s2).squeeze(1))
        return n_parts[0] if len(n_parts) == 1 else torch.cat(n_parts)

    @torch.inference_mode()
    def sources(self, M: int, neuron: torch.Tensor, pole: torch.Tensor, seqs: list[torch.Tensor]) -> dict:
        """Run each document (cut after its firing) to layer M's MLP and split the firing pole's
        activation there over its sources: ``emb`` ``[B]``, ``heads`` ``[B, (M + 1)·H]`` and
        ``mlp`` ``[B, M·f]`` shares; ``acts`` ``[B, M·f]``, the upstream activations; ``pid``,
        the global ids of the poles they are in; ``push``, ``cos``, their edge to the pole; ``g``, ``a``."""
        stack, dev, B, f = self.stack, self.dev, len(seqs), self.f
        t = torch.tensor([len(s) - 1 for s in seqs], device=dev)
        ids = torch.zeros(B, max(map(len, seqs)), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, s in enumerate(seqs):
            ids[r, :len(s)], mask[r, :len(s)] = s, 1
        cap = {}
        lay = stack.layers[M]
        hooks = self.flow.hooks(cap, lambda h: h[torch.arange(B, device=dev), t], upto=M)  # (a parallel block's MLP runs last)

        def stop(mod, a):
            raise Stop
        hooks.append(lay.mlp.register_forward_pre_hook(stop))
        try:
            stack(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
        except Stop:
            pass
        finally:
            restore_fp32(stack)
            for h in hooks:
                h.remove()
        u = torch.arange(B, device=dev)
        acts = torch.cat([cap["a", l][u] for l in range(M)], 1)  # [B, M·f]
        sign = acts.sign() if P == 2 else torch.ones_like(acts)  # the pole each upstream neuron is in
        pid = (torch.arange(M, device=dev)[:, None] * P * f + torch.arange(f, device=dev)).flatten() + f * (sign < 0)
        s2 = metric.s2(MODEL, "mid", M, dev)
        c_b = self._compute_c_b(M, neuron, pole, s2)
        norms = self._norms if self._norms_M == M else None
        if not self.flow.sparse and self.flow.neurons is None and self.flow.all_neurons is None:
            # half-stored or offloaded dense stack: piggyback cos (and norms on the first batch) onto Stream.sources'
            # single layer_write pass so each layer's down_proj is transferred/upcast once per batch.
            coss: list[torch.Tensor | None] = [None] * M
            need_norms = norms is None
            if need_norms:
                norms = [None] * M
            orig_layer_write = self.flow.layer_write

            def _layer_write_with_cos(l: int, device):
                w = orig_layer_write(l, device)
                if need_norms:
                    norms[l] = metric.vec_norm(w.T, s2).squeeze(1)
                coss[l] = (c_b @ w) / norms[l]
                return w

            self.flow.layer_write = _layer_write_with_cos
            try:
                got = self.flow.sources(cap, M, neuron, u, acts_raw=acts)
            finally:
                self.flow.layer_write = orig_layer_write
            if need_norms:
                self._norms_M, self._norms = M, norms
            cos = torch.cat(coss, 1) * sign
        elif self.flow.sparse:
            # sparse MoE stack: piggyback cos (and norms on the first batch) onto Stream.sources' single
            # layer_reads sweep so each layer's expert down_proj (and shared_expert) is transferred/upcast once per batch.
            coss: list[torch.Tensor | None] = [None] * M
            need_norms = norms is None
            if need_norms:
                norms = [None] * M
            orig_layer_reads = self.flow.layer_reads

            def _layer_reads_with_cos(r: torch.Tensor, l: int, write: torch.Tensor | None = None) -> torch.Tensor:
                lay = self.stack.layers[l]
                w_down = experts.prepare_down(lay, r.device)
                if need_norms:
                    norms[l] = self._layer_norms_sparse(l, s2, w_down)
                both = experts.layer_write_reads(lay, torch.cat([r, c_b], 0), w_down=w_down)
                nr = r.shape[0]
                coss[l] = both[nr:] / norms[l]
                return both[:nr]

            self.flow.layer_reads = _layer_reads_with_cos
            try:
                got = self.flow.sources(cap, M, neuron, u, acts_raw=acts)
            finally:
                self.flow.layer_reads = orig_layer_reads
            if need_norms:
                self._norms_M, self._norms = M, norms
            cos = torch.cat(coss, 1) * sign if M else acts[:, :0]
        else:
            got = self.flow.sources(cap, M, neuron, u, acts_raw=acts)
            if norms is None:
                norms = [metric.vec_norm(w.T, s2).squeeze(1) for w in self.flow.neurons[:M]]  # each write's length at M, [f]
                self._norms_M, self._norms = M, norms
            cos = torch.cat([times(c_b, w) / n for w, n in zip(self.flow.neurons[:M], norms)], 1) * sign
        emb, heads, mlp, g, a = got["emb"], got["heads"], got["mlp"], got["g"], got["a"]
        size = self.act_top[:M] * torch.stack(norms).repeat(1, P)  # [M, P·f]
        if self.flow.bar:
            w_m = cap["rw_m", M]  # [B, n_src]
            slots = torch.tensor([self.flow.bar_slot(l) for l in range(M)], device=dev)
            gain = w_m[:, slots] * (self.mlp_scale[:M] * self.flow.mlp_gains[:M])[None, :]  # [B, M]
            l_of = pid.div(P * f, rounding_mode="floor")  # [B, M·f]
            push = cos * size.flatten()[pid] * gain.gather(1, l_of)
        else:
            gain = torch.stack([self.mlp_scale[l] * self.flow.scalars[l:M].prod() for l in range(M)])  # [M], as 16_edges.py
            push = cos * size.flatten()[pid] * gain[pid.div(P * f, rounding_mode="floor")]
        return {"emb": emb, "heads": heads, "mlp": mlp, "const": got["const"], "acts": acts, "pid": pid, "cos": cos,
                "push": push, "g": g, "a": a}

    @torch.inference_mode()
    def measure_layer_sparse(
        self,
        M: int,
        neurons: list[int],
        doc: torch.Tensor,
        pos: torch.Tensor,
        val: torch.Tensor,
        listed: torch.Tensor,
        rows: list[tuple[int, int, int]],
        docs: list[torch.Tensor],
        batch_size: int,
        gen: torch.Generator,
        K: int,
    ) -> tuple[list[int], list[int], list[int], dict[str, torch.Tensor]]:
        """Two-phase sparse MoE measurement for layer ``M``:
        1. Run all forward batches first, collecting ``r_eff`` (``[N, d]``), compact ``Picked`` ``cap['a', l]``
           (``l < M``), ``emb``, ``heads``, ``const``, ``g``, ``a``, and ``val_t``.
        2. Sweep upstream layers ``l = 0..M-1`` ONCE per layer ``M``: call ``experts.prepare_down`` once, compute
           ``norms[l]`` and unique ``c_b @ W_down[l]`` (``[<= 64, f]``) once, and evaluate ``r_eff`` via
           ``experts.active_write_reads`` on the ``k`` active experts only."""
        if not rows:
            return [], [], [], {}
        stack, dev, f = self.stack, self.dev, self.f
        lay = stack.layers[M]
        norm_m = projections.mid_norm(lay)
        act_fn = lay.mlp.experts.act_fn if anatomy.parts(lay).sparse else mlp_act(lay.mlp)

        j_all_l: list[int] = []
        p_all_l: list[int] = []
        k_all_l: list[int] = []
        r_eff_list: list[torch.Tensor] = []
        emb_list: list[torch.Tensor] = []
        heads_sum_list: list[torch.Tensor] = []
        const_list: list[torch.Tensor] = []
        g_list: list[torch.Tensor] = []
        a_list: list[torch.Tensor] = []
        pole_list: list[torch.Tensor] = []
        val_list: list[torch.Tensor] = []
        rand_list: list[torch.Tensor] = []
        picked_exp: list[list[torch.Tensor]] = [[] for _ in range(M)]
        picked_act: list[list[torch.Tensor]] = [[] for _ in range(M)]
        picked_sh: list[list[torch.Tensor | None]] = [[] for _ in range(M)]
        picked_mlp_scale: list[list[torch.Tensor] | None] = [None] * M
        rw_m_list: list[torch.Tensor] = []

        # Phase 1: run forward batches for layer M and collect compact per-firing state.
        for batch, seqs in batches(rows, doc, pos, docs, batch_size):
            B = len(batch)
            j_idx = [j for j, _, _ in batch]
            p_idx = [p for _, p, _ in batch]
            k_idx = [k for _, _, k in batch]
            j_all_l.extend(j_idx)
            p_all_l.extend(p_idx)
            k_all_l.extend(k_idx)
            neuron_b = torch.tensor([neurons[j] for j in j_idx], device=dev)
            pole_b = torch.tensor([float(SIGNS[p]) for p in p_idx], device=dev)
            rand_list.append(torch.randint(0, M * P * f, (B, K), generator=gen))
            val_list.append(val[j_idx, p_idx, k_idx].to(dev, torch.float32))
            pole_list.append(pole_b)

            t = torch.tensor([len(s) - 1 for s in seqs], device=dev)
            ids = torch.zeros(B, max(map(len, seqs)), dtype=torch.long)
            mask = torch.zeros_like(ids)
            for r_i, s in enumerate(seqs):
                ids[r_i, :len(s)], mask[r_i, :len(s)] = s, 1
            cap = {}
            hooks = self.flow.hooks(cap, lambda h, _B=B, _t=t: h[torch.arange(_B, device=dev), _t], upto=M)

            def stop(mod, a):
                raise Stop

            hooks.append(lay.mlp.register_forward_pre_hook(stop))
            try:
                stack(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
            except Stop:
                pass
            finally:
                restore_fp32(stack)
                for h in hooks:
                    h.remove()

            u = torch.arange(B, device=dev)
            x, inv, gamma = self.flow.mlp_input(cap, M, u)
            rg, ru, gp = self.flow.read_rows(lay, M, neuron_b, gamma)
            b0 = torch.zeros(B, device=dev) if gp is None or gp.bias is None else gp.bias[neuron_b.to(gp.bias.device)].to(dev, torch.float32)
            if getattr(norm_m, "bias", None) is not None:
                b0 = b0 + gp.weight[neuron_b.to(gp.weight.device)].to(dev, torch.float32) @ norm_m.bias.to(dev, torch.float32)
            if self.flow.centred:
                rg = rg - rg.mean(-1, keepdim=True)
                ru = None if ru is None else ru - ru.mean(-1, keepdim=True)
            if ru is None:
                g_b = (rg * x).sum(-1) * inv[:, 0] + b0
                a_b = act_fn(g_b)
                r_eff_b = (inv / g_b[:, None]) * rg
                own_b = b0 / g_b
            else:
                g_b = (rg * x).sum(-1) * inv[:, 0]
                up_b = (ru * x).sum(-1) * inv[:, 0]
                a_b = act_fn(g_b) * up_b
                r_eff_b = (0.5 * inv / g_b[:, None]) * rg + (0.5 * inv / up_b[:, None]) * ru
                own_b = torch.zeros(B, device=dev)
            parts_b = self.flow.read_parts(cap, M, u, r_eff_b, own_b)

            r_eff_list.append(r_eff_b)
            emb_list.append(parts_b["emb"])
            heads_sum_list.append(parts_b["heads"].sum(1))
            const_list.append(parts_b["const"])
            g_list.append(g_b)
            a_list.append(a_b)
            for l in range(M):
                pk = cap["a", l]
                picked_exp[l].append(pk._exp.cpu())
                picked_act[l].append(pk._act.cpu())
                picked_sh[l].append(None if pk._shared is None else pk._shared.cpu())
                if ("mlp", l) in cap:
                    if picked_mlp_scale[l] is None:
                        picked_mlp_scale[l] = []
                    picked_mlp_scale[l].append(cap["mlp", l].cpu())
            if self.flow.bar:
                rw_m_list.append(cap["rw_m", M].cpu())
            del cap, parts_b

        N = len(j_all_l)
        r_eff_all = torch.cat(r_eff_list, 0)  # [N, d]
        emb_all = torch.cat(emb_list, 0)
        heads_sum_all = torch.cat(heads_sum_list, 0)
        const_all = torch.cat(const_list, 0)
        g_all = torch.cat(g_list, 0)
        a_all = torch.cat(a_list, 0)
        pole_all = torch.cat(pole_list, 0)
        val_all = torch.cat(val_list, 0)
        rand_all = torch.cat(rand_list, 0).to(dev)
        rw_m_all = torch.cat(rw_m_list, 0).to(dev) if self.flow.bar else None
        j_t = torch.tensor(j_all_l, device=dev)
        p_t = torch.tensor(p_all_l, device=dev)
        lst_all = listed[j_t, p_t]  # [N, K]
        ctrl_all = listed[(j_t + 1) % len(neurons), p_t]  # [N, K]

        # Unique (neuron, pole) read covectors c_b_uniq [U <= 64, d] computed once for layer M.
        s2 = metric.s2(MODEL, "mid", M, dev)
        pair_keys = j_t * P + p_t
        uniq_keys, inv_u = torch.unique(pair_keys, return_inverse=True)
        u_neuron = torch.tensor([neurons[int(kv // P)] for kv in uniq_keys.tolist()], device=dev)
        u_pole = torch.tensor([float(SIGNS[int(kv % P)]) for kv in uniq_keys.tolist()], device=dev)
        c_b_uniq = self._compute_c_b(M, u_neuron, u_pole, s2)  # [U, d]

        total_act = 0
        for l in range(M):
            k_l = picked_exp[l][0].shape[1]
            I_l = picked_act[l][0].shape[2]
            Is_l = 0 if picked_sh[l][0] is None else picked_sh[l][0].shape[1]
            total_act += k_l * I_l + Is_l
        total_inactive = M * f - total_act

        mlp_sum = torch.zeros(N, device=dev, dtype=torch.float32)
        listed_sum = torch.zeros(N, device=dev, dtype=torch.float32)
        listed_fire = torch.zeros(N, device=dev, dtype=torch.float32)
        rand_sum = torch.zeros(N, device=dev, dtype=torch.float32)
        rand_fire = torch.zeros(N, device=dev, dtype=torch.float32)
        top_vals = torch.full((N, K), -torch.inf, device=dev, dtype=torch.float32)
        n_z_pad = min(K, total_inactive)
        if n_z_pad > 0:
            top_vals[:, :n_z_pad] = 0.0
        big_abs = torch.full((N, K), -1.0, device=dev, dtype=torch.float32)
        big_pid = torch.full((N, K), -1, device=dev, dtype=torch.long)
        big_fire = torch.zeros((N, K), device=dev, dtype=torch.bool)
        c_act_list: list[torch.Tensor] = []
        push_act_list: list[torch.Tensor] = []
        cos_act_list: list[torch.Tensor] = []
        norms_list: list[torch.Tensor] = []

        # Phase 2: sweep each upstream layer l = 0..M-1 ONCE per layer M.
        for l in range(M):
            lay_l = stack.layers[l]
            E_l, I_l = lay_l.mlp.experts.num_experts, lay_l.mlp.experts.intermediate_dim
            w_down = experts.prepare_down(lay_l, dev)
            norms_l = self._layer_norms_sparse(l, s2, w_down)
            norms_list.append(norms_l)
            cb_cos_u = experts.layer_write_reads(lay_l, c_b_uniq, w_down=w_down) / norms_l  # [U, f]

            exp_l = torch.cat(picked_exp[l], 0).to(dev, torch.long)
            act_l = torch.cat(picked_act[l], 0).to(dev, torch.float32)
            sh_l = None if picked_sh[l][0] is None else torch.cat(picked_sh[l], 0).to(dev, torch.float32)
            picked_exp[l] = picked_act[l] = picked_sh[l] = []

            dots_routed, dots_shared = experts.active_write_reads(lay_l, r_eff_all, exp_l, w_down=w_down)
            del w_down

            if self.flow.bar:
                reach_l = (rw_m_all[:, self.flow.bar_slot(l)] * self.flow.mlp_gains[l])[:, None]
            else:
                reach_l = self.flow.scalars[l:M].prod()
            if picked_mlp_scale[l] is not None:
                reach_l = reach_l * torch.cat(picked_mlp_scale[l], 0).to(dev)[:, None]
                picked_mlp_scale[l] = None

            k_act = exp_l.shape[1]
            n_routed = (exp_l[:, :, None] * I_l + torch.arange(I_l, device=dev)).reshape(N, k_act * I_l)
            a_routed = act_l.reshape(N, k_act * I_l)
            c_routed = dots_routed.reshape(N, k_act * I_l) * a_routed * reach_l
            if sh_l is not None:
                Is = sh_l.shape[1]
                n_sh = torch.arange(E_l * I_l, E_l * I_l + Is, device=dev).unsqueeze(0).expand(N, -1)
                c_sh = dots_shared * sh_l * reach_l
                n_act_idx = torch.cat([n_routed, n_sh], dim=1)
                a_act = torch.cat([a_routed, sh_l], dim=1)
                c_act = torch.cat([c_routed, c_sh], dim=1)
            else:
                n_act_idx, a_act, c_act = n_routed, a_routed, c_routed
            del dots_routed, dots_shared, act_l, sh_l, n_routed, a_routed, c_routed

            sign_act = a_act.sign() if P == 2 else torch.ones_like(a_act)
            local_p = n_act_idx + f * (sign_act < 0)
            pid_act = l * P * f + local_p
            cos_act = cb_cos_u[inv_u[:, None], n_act_idx] * sign_act
            size_l = self.act_top[l] * norms_l.repeat(P)
            if self.flow.bar:
                gain_l = (rw_m_all[:, self.flow.bar_slot(l)] * (self.mlp_scale[l] * self.flow.mlp_gains[l]))[:, None]
            else:
                gain_l = self.mlp_scale[l] * self.flow.scalars[l:M].prod()
            push_act = cos_act * size_l[local_p] * gain_l
            act_top_l = self.act_top[l]
            fire_act = (a_act.abs() if P == 2 else a_act) >= FIRE * act_top_l[local_p]

            mlp_sum += c_act.sum(1)
            k_take = min(K, c_act.shape[1])
            top_vals = torch.cat([top_vals, c_act.topk(k_take, dim=1).values], dim=1).topk(K, dim=1).values
            top_b_val, top_b_idx = c_act.abs().topk(k_take, dim=1)
            cat_abs = torch.cat([big_abs, top_b_val], dim=1)
            cat_pid = torch.cat([big_pid, pid_act.gather(1, top_b_idx)], dim=1)
            cat_fire = torch.cat([big_fire, fire_act.gather(1, top_b_idx)], dim=1)
            keep_b = cat_abs.topk(K, dim=1).indices
            big_abs = cat_abs.gather(1, keep_b)
            big_pid = cat_pid.gather(1, keep_b)
            big_fire = cat_fire.gather(1, keep_b)

            lo_q, hi_q = l * P * f, (l + 1) * P * f
            n_act_cols = a_act.shape[1]

            def _eval_q(q: torch.Tensor, exp_t: torch.Tensor, a_t: torch.Tensor, c_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                in_l = (q >= lo_q) & (q < hi_q)
                if not in_l.any():
                    z0 = torch.zeros(N, device=dev, dtype=torch.float32)
                    return z0, z0
                ql = (q - lo_q).clamp(0, P * f - 1)
                nq = ql % f
                is_sh = nq >= E_l * I_l
                e_q = (nq // I_l).clamp_max(E_l - 1)
                i_q = nq % I_l
                match = (exp_t[:, None, :] == e_q[:, :, None]) & (~is_sh[:, :, None])
                found_r = match.any(dim=2)
                slot_r = match.float().argmax(dim=2)
                idx_act = torch.where(is_sh, k_act * I_l + (nq - E_l * I_l).clamp_min(0), slot_r * I_l + i_q)
                is_active = found_r | is_sh
                idx_safe = idx_act.clamp(0, max(0, n_act_cols - 1))
                a_q = torch.where(is_active, a_t.gather(1, idx_safe), 0.0)
                c_q = torch.where(is_active, c_t.gather(1, idx_safe), 0.0)
                pid_q = lo_q + nq + (f * (a_q < 0) if P == 2 else 0)
                is_pole = in_l & (pid_q == q)
                size_q = a_q.abs() if P == 2 else a_q
                fires_q = is_pole & (size_q >= FIRE * act_top_l[ql])
                return torch.where(is_pole, c_q, 0.0).sum(1), fires_q.float().sum(1)

            ls_l, lf_l = _eval_q(lst_all, exp_l, a_act, c_act)
            listed_sum += ls_l
            listed_fire += lf_l
            rs_l, rf_l = _eval_q(rand_all, exp_l, a_act, c_act)
            rand_sum += rs_l
            rand_fire += rf_l

            c_act_list.append(c_act.cpu())
            push_act_list.append(push_act.cpu())
            cos_act_list.append(cos_act.cpu())
            del cb_cos_u, exp_l, n_act_idx, a_act, c_act, sign_act, local_p, pid_act, cos_act, push_act, fire_act

        self._norms_M, self._norms = M, norms_list

        # Exact tie-aware Spearman over all M * f upstream neurons using active values + exact zero-rank adjustment.
        rank_dev = r_eff_all.device if r_eff_all.is_cuda else torch.device("cpu")
        rho = torch.empty(N, dtype=torch.float32, device=rank_dev)
        rho_cos = torch.empty(N, dtype=torch.float32, device=rank_dev)
        n_tot = M * f
        n_zero = total_inactive
        for s in range(0, N, 2):
            e = min(s + 2, N)
            c_blk = torch.cat([x[s:e] for x in c_act_list], dim=1).to(rank_dev) if c_act_list else torch.empty(e - s, 0, device=rank_dev)
            rc, rcz = _sparse_average_ranks(c_blk, n_zero)
            del c_blk
            p_blk = torch.cat([x[s:e] for x in push_act_list], dim=1).to(rank_dev) if push_act_list else torch.empty(e - s, 0, device=rank_dev)
            rp, rpz = _sparse_average_ranks(p_blk, n_zero)
            del p_blk
            rho[s:e] = _batched_pearson_sparse(rp, rpz, rc, rcz, n_zero, n_tot)
            del rp, rpz
            cos_blk = torch.cat([x[s:e] for x in cos_act_list], dim=1).to(rank_dev) if cos_act_list else torch.empty(e - s, 0, device=rank_dev)
            rcos, rcosz = _sparse_average_ranks(cos_blk, n_zero)
            del cos_blk
            rho_cos[s:e] = _batched_pearson_sparse(rcos, rcosz, rc, rcz, n_zero, n_tot)
            del rcos, rcosz, rc, rcz
        del c_act_list, push_act_list, cos_act_list

        v = {
            "emb": emb_all,
            "heads": heads_sum_all,
            "mlp": mlp_sum,
            "top": top_vals.sum(1),
            "fire_top": big_fire.float().mean(1),
            "listed": listed_sum,
            "random": rand_sum,
            "fire": listed_fire / (lst_all >= 0).float().sum(1),
            "fire_random": rand_fire / K,
            "recall": (big_pid[:, :, None] == lst_all[:, None, :]).any(2).float().sum(1) / K,
            "recall_ctrl": (big_pid[:, :, None] == ctrl_all[:, None, :]).any(2).float().sum(1) / K,
            "rho": rho,
            "rho_cos": rho_cos,
            "gate_neg": (g_all < 0).float(),
            "err": (emb_all + const_all + heads_sum_all + mlp_sum - 1).abs(),
            "a_cat": pole_all * a_all / val_all,
        }
        if r_eff_all.is_cuda:
            out_cpu = {name: t for name, t in zip(PER_FIRING, torch.stack([v[name] for name in PER_FIRING]).cpu())}
        else:
            gpu_names = [name for name in PER_FIRING if name not in ("rho", "rho_cos")]
            out_cpu = dict(zip(gpu_names, torch.stack([v[name] for name in gpu_names]).cpu())) | {"rho": rho, "rho_cos": rho_cos}
        return j_all_l, p_all_l, k_all_l, out_cpu

    def fires_batch(self, src: dict, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched ``fires`` for ``q`` ``[B, K]`` (``-1`` where absent): ``(is_pole, fires, n)`` each ``[B, K]``."""
        f = self.f
        valid = q >= 0
        qs = q.clamp_min(0)
        n = (qs // (P * f)) * f + qs % f
        is_pole = valid & (src["pid"].gather(1, n) == qs)
        a_n = src["acts"].gather(1, n)
        size = a_n.abs() if P == 2 else a_n
        return is_pole, is_pole & (size >= FIRE * self.act_top.flatten()[qs]), n

    def fires(self, src: dict, r: int, q: torch.Tensor) -> torch.Tensor:
        """Whether each global pole id ``q`` is the pole its neuron is in at row ``r``'s firing, and
        whether it fires there; ``q`` as an index into the row's neurons."""
        f = self.f
        n = (q // (P * f)) * f + q % f
        is_pole = src["pid"][r, n] == q
        size = src["acts"][r, n].abs() if P == 2 else src["acts"][r, n]  # (an ungated neuron's dip doesn't fire)
        return is_pole, is_pole & (size >= FIRE * self.act_top.flatten()[q]), n


def _batched_pearson(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Row-wise Pearson correlation in fp64 matching ``torch.corrcoef`` (NaN on zero-variance rows)."""
    xc = x - x.mean(dim=-1, keepdim=True)
    yc = y - y.mean(dim=-1, keepdim=True)
    denom = xc.norm(dim=-1) * yc.norm(dim=-1)
    return torch.where(denom > 0, (xc * yc).sum(dim=-1) / denom, float("nan")).float()


def _sparse_average_ranks(x_act: torch.Tensor, n_zero: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 1-based midranks for active entries ``x_act`` ``[B, n_act]`` padded with ``n_zero`` implicit exact zeros."""
    r_act = average_ranks(x_act)
    if n_zero == 0:
        return r_act, torch.zeros(x_act.shape[0], dtype=torch.float64, device=x_act.device)
    n_neg = (x_act < 0).sum(dim=-1, dtype=torch.float64)
    n_z_act = (x_act == 0).sum(dim=-1, dtype=torch.float64)
    r_zero = n_neg + 0.5 * (n_z_act + float(n_zero) + 1.0)
    r_full = torch.where(x_act > 0, r_act + float(n_zero), torch.where(x_act == 0, r_zero[:, None], r_act))
    return r_full, r_zero


def _batched_pearson_sparse(
    rx: torch.Tensor,
    rx_zero: torch.Tensor,
    ry: torch.Tensor,
    ry_zero: torch.Tensor,
    n_zero: int,
    n_tot: int,
) -> torch.Tensor:
    """Exact row-wise Pearson correlation over ``n_tot`` midranks (``n_act`` active + ``n_zero`` implicit zeros)."""
    mu = 0.5 * (n_tot + 1.0)
    xc, yc = rx - mu, ry - mu
    xz, yz = rx_zero - mu, ry_zero - mu
    nz = float(n_zero)
    num = (xc * yc).sum(dim=-1) + nz * xz * yz
    dx = xc.pow(2).sum(dim=-1) + nz * xz.pow(2)
    dy = yc.pow(2).sum(dim=-1) + nz * yz.pow(2)
    denom = (dx * dy).sqrt()
    return torch.where(denom > 0, num / denom, float("nan")).float()


def _batch_size(dev, sparse: bool, width: int, vram_gb: float | None = None) -> int:
    """Cap batch size on CUDA so ``[B, M·f]`` intermediates stay within VRAM."""
    if torch.device(dev).type != "cuda":
        return BATCH
    if vram_gb is None:
        total = dev_util.total_memory(dev)
        vram_gb = 0.0 if total is None else total / 1024**3
    if sparse or width >= 20000 or vram_gb <= 28:
        return 16
    if vram_gb >= 70 and width <= 16384:
        return 64
    return 32


def batches(rows: list, doc, pos, docs, batch_size: int = BATCH):
    """The firings in batches of ``batch_size``, shortest documents together, each document cut after its firing."""
    rows = sorted(rows, key=lambda r: int(pos[r]))
    for b in range(0, len(rows), batch_size):
        batch = rows[b:b + batch_size]
        yield batch, [docs[int(doc[r])][:int(pos[r]) + 1].long() for r in batch]


def measure(args) -> None:
    model = Model(args.device, offload=args.offload, cast=True if args.cast else None)
    dev, L, f = model.dev, model.L, model.f
    docs = documents()
    picks = random_neurons(L, f, PER_LAYER)
    K = TOP
    meta = {"model": MODEL, "per_layer": PER_LAYER, "contexts": N_CONTEXTS, "k": K, "dtype": "fp32"}
    if PATH.exists():
        out = torch.load(PATH, weights_only=False)
        if out["meta"] != meta:
            raise SystemExit(f"{PATH} was measured with {out['meta']}, not {meta}: move it to start afresh")
    else:
        out = {"meta": meta, "picks": picks, "done": []} | {k: torch.full((len(picks), P, N_CONTEXTS), float("nan"))
                                                              for k in PER_FIRING}
    gen = torch.Generator().manual_seed(0)
    layers = range(1, L) if args.layers is None else [int(x) for x in args.layers.split(",")]
    t0 = time.perf_counter()
    for M in layers:
        if M in out["done"]:
            continue
        idx = [i for i, (l, _) in enumerate(picks) if l == M]
        neurons = [picks[i][1] for i in idx]
        doc, pos, val = firings(M, neurons)
        listed = in_edges(M, neurons, f, K).to(dev)
        rows = [(j, p, k) for j in range(len(idx)) for p in range(P) for k in range(N_CONTEXTS) if val[j, p, k] > 0]
        batch_size = _batch_size(dev, model.flow.sparse, f)
        if model.flow.sparse and P == 2:
            j_idx, p_idx, k_idx, layer_cpu = model.measure_layer_sparse(
                M, neurons, doc, pos, val, listed, rows, docs, batch_size, gen, K
            )
            if j_idx:
                out_j = [idx[j] for j in j_idx]
                for name in PER_FIRING:
                    out[name][out_j, p_idx, k_idx] = layer_cpu[name]
        else:
            for batch, seqs in batches(rows, doc, pos, docs, batch_size):
                B = len(batch)
                j_idx = [j for j, _, _ in batch]
                p_idx = [p for _, p, _ in batch]
                k_idx = [k for _, _, k in batch]
                pole = torch.tensor([float(SIGNS[p]) for p in p_idx], device=dev)
                src = model.sources(M, torch.tensor([neurons[j] for j in j_idx], device=dev), pole, seqs)
                rand = torch.randint(0, M * P * f, (B, K), generator=gen).to(dev)
                j_t = torch.tensor(j_idx, device=dev)
                p_t = torch.tensor(p_idx, device=dev)
                val_t = val[j_idx, p_idx, k_idx].to(dev, torch.float32)

                c = src["mlp"]  # [B, M·f]
                heads_sum = src["heads"].sum(1)
                mlp_sum = c.sum(1)
                lst = listed[j_t, p_t]  # [B, K]
                ctrl = listed[(j_t + 1) % len(idx), p_t]  # [B, K]
                in_l, fire_l, n_l = model.fires_batch(src, lst)
                in_r, fire_r, n_r = model.fires_batch(src, rand)
                big = c.abs().topk(K, dim=1).indices  # [B, K]
                big_pid = src["pid"].gather(1, big)  # [B, K]
                _, fire_big, _ = model.fires_batch(src, big_pid)

                push_all = src.pop("push")
                cos_all = src.pop("cos")
                rank_dev = c.device if c.is_cuda else torch.device("cpu")
                rho = torch.empty(B, dtype=torch.float32, device=rank_dev)
                rho_cos = torch.empty(B, dtype=torch.float32, device=rank_dev)
                for s in range(0, B, 2):
                    e = min(s + 2, B)
                    c_blk = c[s:e] if c.is_cuda else c[s:e].cpu()
                    rc = average_ranks(c_blk)
                    del c_blk
                    p_blk = push_all[s:e] if c.is_cuda else push_all[s:e].cpu()
                    rp = average_ranks(p_blk)
                    del p_blk
                    rho[s:e] = _batched_pearson(rp, rc)
                    del rp
                    cos_blk = cos_all[s:e] if c.is_cuda else cos_all[s:e].cpu()
                    r_cos = average_ranks(cos_blk)
                    del cos_blk
                    rho_cos[s:e] = _batched_pearson(r_cos, rc)
                    del r_cos, rc
                del push_all, cos_all

                v = {
                    "emb": src["emb"],
                    "heads": heads_sum,
                    "mlp": mlp_sum,
                    "top": c.topk(K, dim=1).values.sum(1),
                    "fire_top": fire_big.float().mean(1),
                    "listed": torch.where(in_l, c.gather(1, n_l), 0.0).sum(1),
                    "random": torch.where(in_r, c.gather(1, n_r), 0.0).sum(1),
                    "fire": fire_l.float().sum(1) / (lst >= 0).float().sum(1),
                    "fire_random": fire_r.float().mean(1),
                    "recall": (big_pid[:, :, None] == lst[:, None, :]).any(2).float().sum(1) / K,
                    "recall_ctrl": (big_pid[:, :, None] == ctrl[:, None, :]).any(2).float().sum(1) / K,
                    "rho": rho,
                    "rho_cos": rho_cos,
                    "gate_neg": (src["g"] < 0).float(),
                    "err": (src["emb"] + src["const"] + heads_sum + mlp_sum - 1).abs(),
                    "a_cat": pole * src["a"] / val_t,
                }
                if c.is_cuda:
                    batch_cpu = {name: t for name, t in zip(PER_FIRING, torch.stack([v[name] for name in PER_FIRING]).cpu())}
                else:
                    gpu_names = [name for name in PER_FIRING if name not in ("rho", "rho_cos")]
                    batch_cpu = dict(zip(gpu_names, torch.stack([v[name] for name in gpu_names]).cpu())) | {"rho": rho, "rho_cos": rho_cos}
                out_j = [idx[j] for j in j_idx]
                for name in PER_FIRING:
                    out[name][out_j, p_idx, k_idx] = batch_cpu[name]
        out["done"].append(M)
        PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, PATH)
        print(f"{time.strftime('%H:%M:%S')} L{M}: {len(rows)} firings, {time.perf_counter() - t0:.0f}s", flush=True)
    print(f"-> {PATH}", flush=True)


def score(args) -> None:
    saved = torch.load(PATH, weights_only=False)
    picks, done = saved["picks"], sorted(saved["done"])
    L = registry.text_config(MODEL).num_hidden_layers
    pole = {k: saved[k].nanmean(-1) for k in PER_FIRING}  # [P, 2]
    pole["err"] = saved["err"].nan_to_num(0).amax(-1)
    pole["a_cat"] = saved["a_cat"].nanmedian(-1).values
    scored = ~saved["mlp"].isnan().all(-1)
    in_layers = lambda lo, hi: torch.tensor([lo <= l <= hi for l, _ in picks])[:, None] & scored
    cols = [k for k in PER_FIRING if k != "err"]

    def row(sel):
        r = {k: pole[k][sel].nanmedian().item() for k in cols} | {"poles": int(sel.sum())}
        r["gate_neg"] = saved["gate_neg"][sel].nanmean().item()
        return r | {"err": pole["err"][sel].max().item() if sel.any() else float("nan")}
    bands = [(max(lo, 1), hi) for lo, hi in plans.bands(MODEL) + [(0, L - 1)] if any(lo <= l <= hi for l in done)]
    table = {f"L{lo}-{hi}": row(in_layers(lo, hi)) for lo, hi in bands}
    layers = {layer: row(in_layers(layer, layer)) for layer in done}
    lines = [f"direct edges in context, {MODEL}: {saved['meta']}, layers {done}",
             "medians over poles of each pole's mean over its firings. emb, heads, mlp: each source's share of the "
             "activation (sum 1); top: the K largest neuron contributions (fire_top: the share of them whose source fires, "
             "at act_top/4 or more); listed: the pole's K in-edges, random: K random upstream poles, each where its source "
             "is in the listed pole; fire: in-edge sources that fire; recall: the share of the K largest |contributions| "
             "that are in-edges (ctrl: another pole's); rho: Spearman of edge push (rho_cos: cosine) against contribution "
             "over all upstream neurons; gate_neg: the share of firings with a negative gate; err: the largest decomposition error; a_cat: "
             "activation over the catalog's top_val",
             ""]
    head = "band     poles  " + "  ".join(f"{k:>11s}" for k in cols)
    lines.append(head + "          err")
    for name, r in table.items():
        lines.append(f"{name:8s} {r['poles']:5d}  " + "  ".join(f"{r[k]:11.3f}" for k in cols) + f"  {r['err']:11.1e}")
    lines += ["", "per layer", head] + [f"L{l:<7d} {r['poles']:5d}  " + "  ".join(f"{r[k]:11.3f}" for k in cols)
                                        for l, r in layers.items()]
    text = "\n".join(lines)
    print(text)
    (SUMMARY / f"edges_in_context_{STEM}.log").write_text(text + "\n")
    (SUMMARY / f"edges_in_context_{STEM}.json").write_text(json.dumps({"meta": saved["meta"], "bands": table,
                                                                       "layers": layers}))


def _fmt_label(e: dict) -> str:
    return str(e.get("fires") or "")


def _fmt_head_label(he: dict) -> str:
    att, wr = he.get("attends", ""), he.get("writes", "")
    return f"attends: {att} | writes: {wr}" if (att or wr) else ""


def explain(args) -> None:
    M, n, p = int(args.pole[0]), int(args.pole[1]), 1 if args.pole[2] == "+" else -1
    model = Model(args.device, offload=args.offload, cast=True if args.cast else None)
    dev, f, H = model.dev, model.f, model.H
    doc, pos, val = (t[0, 0 if p > 0 else 1] for t in firings(M, [n]))
    rows = [k for k in range(N_CONTEXTS) if val[k] > 0]
    docs = documents()
    src = model.sources(M, torch.tensor([n] * len(rows), device=dev), torch.full((len(rows),), float(p), device=dev),
                        [docs[int(doc[k])][:int(pos[k]) + 1].long() for k in rows])
    import pyarrow.compute as pc

    e = entry(M, n, p)
    g_in = graph.for_unit("mlp", M, n, p)["in"]
    w_in = g_in.filter(pc.and_(pc.equal(g_in.column("mechanism"), "weight"), pc.equal(g_in.column("src_site"), "mlp"))) if g_in.num_rows else g_in
    print(f"L{M} mlp{n} {'+' if p > 0 else '−'}: {_fmt_label(e)}\n  in-edges: {graph.format_edges(w_in, 'in', 8)}\n"
          f"  mean shares over {len(rows)} firings: embedding {src['emb'].mean():.3f}, heads "
          f"{src['heads'].sum(1).mean():.3f}, MLP neurons {src['mlp'].sum(1).mean():.3f}")
    neuron_share = torch.zeros(M * P * f, device=dev).index_add_(0, src["pid"].flatten(), src["mlp"].flatten()) / len(rows)
    head_share = src["heads"].mean(0)
    for q in neuron_share.abs().topk(args.k).indices.tolist():
        l, r = divmod(q, P * f)
        pl = 1 if r < f else -1
        print(f"  {neuron_share[q]:+.3f}  L{l} mlp{r % f} {'+' if pl > 0 else '−'}  {_fmt_label(entry(l, r % f, pl))}")
    for q in head_share.abs().topk(args.k // 2).indices.tolist():
        l, h = divmod(q, H)
        he = head_entry(l, h)
        hl = _fmt_head_label(he)
        print(f"  {head_share[q]:+.3f}  {geometry.head_id(MODEL, l, h)}" + (f"  {hl}" if hl else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("measure", "score", "explain"))
    ap.add_argument("pole", nargs="*", help="explain: layer neuron +|-")
    ap.add_argument("--layers", default=None, help="measure only these layers (a,b,c)")
    ap.add_argument("--k", type=int, default=12, help="explain: MLP neuron sources to list (and half as many heads)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    ap.add_argument("--offload", type=int, default=None,
                    help="keep the first N decoder layers on the GPU (in half dtype) and stream the rest from pinned host memory")
    ap.add_argument("--cast", action="store_true",
                    help="keep decoder layers in checkpoint half dtype and upcast one layer at a time to fp32 (auto on CUDA when fp32 weights exceed 55% of VRAM)")
    args = ap.parse_args()
    {"measure": measure, "score": score, "explain": explain}[args.what](args)


if __name__ == "__main__":
    main()
