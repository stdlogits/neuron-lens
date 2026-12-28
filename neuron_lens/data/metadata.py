"""Self-contained per-model metadata tables: ``<model>/layers.parquet`` and ``<model>/manifest.json``.

Written by ``activations.py``, refreshed by ``edges.py``, ``fit_bases.py``, ``index.py``, and ``publish.py`` so every
released ``<model>/`` folder on Hugging Face is self-describing without needing ``neuron_lens`` installed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from neuron_lens.data import graph
from neuron_lens.data.catalog import (
    MIN_COUNT,
    MODEL,
    N_CONTEXTS,
    ROW_GROUP_SIZE,
    SILENT,
    SITES,
    TOP,
    TYPICAL,
    catalog_dir,
    neuron_table,
    silent_floor,
    write_table,
)
from neuron_lens.estimator import lenses
from neuron_lens.models import anatomy, experts, geometry, plans, registry
from neuron_lens.paths import DATA
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons

FORMAT_VERSION = "4.0"

UNITS_SCHEMA = pa.schema([
    ("unit_id", pa.string()),
    ("site", pa.string()),
    ("layer", pa.int16()),
    ("unit", pa.int32()),
    ("pole", pa.int8()),
    ("depth_band", pa.string()),
    ("plan_in_str", pa.string()),
    ("plan_out_str", pa.string()),
    ("label_in", pa.string()),
    ("label_out", pa.string()),
    ("peak_tokens", pa.string()),
    ("drivers_str", pa.string()),
    ("act_top", pa.float32()),
    ("rate", pa.float32()),
    ("silent", pa.bool_()),
    ("act_max", pa.float32()),
    ("cur_mode", pa.float32()),
    ("next_mode", pa.float32()),
    ("src_mode", pa.float32()),
    ("in_S_str", pa.string()),
    ("in_R_str", pa.string()),
    ("out_R_str", pa.string()),
    ("out_S_str", pa.string()),
    ("aux_str", pa.string()),
    ("peak_ngrams", pa.string()),
    ("ngram_lift", pa.float32()),
    ("label_aux", pa.string()),
    ("label_conf", pa.float32()),
    ("labelled_on", pa.string()),
    ("live", pa.bool_()),
    ("w_norm", pa.float32()),
    ("head", pa.int16()),
    ("channel", pa.int16()),
    ("kv_head", pa.int16()),
    ("parent_unit", pa.int32()),
    ("parent_status", pa.string()),
    ("child_unit", pa.int32()),
    ("child_status", pa.string()),
    ("deg_in_weight", pa.int32()),
    ("deg_out_weight", pa.int32()),
    ("hub_weight_out", pa.int32()),
    ("deg_in_ctx", pa.int32()),
    ("hub_ctx_out", pa.int32()),
    ("max_push_in", pa.float32()),
    ("max_push_out", pa.float32()),
    ("max_share_in", pa.float32()),
    ("max_share_out", pa.float32()),
])

TOKENS_UNITS_SCHEMA = pa.schema([
    ("token", pa.int32()),
    ("token_str", pa.string()),
    ("role", pa.string()),
    ("site", pa.string()),
    ("rank", pa.int16()),
    ("layer", pa.int16()),
    ("unit", pa.int32()),
    ("pole", pa.int8()),
    ("value", pa.float32()),
])
TOKENS_UNITS_ROLES = ("write_R", "write_R_z", "read_S", "read_R_z", "drivers")

GRAPH_CODEBOOK = {
    "weight": {
        "description": "Direct weight-space edges in the receiving residual metric above the 5/sqrt(d) or Haar Frobenius floor.",
        "value": "Modelled RMS push (signed for pole->pole; unsigned Frobenius RMS push when head or expert participates).",
        "aux": "Cosine in the receiving residual metric (signed for pole->pole; unsigned Frobenius score for head/expert).",
        "channels": ["read", "v", "g", "k", "q", "o", "r"],
    },
    "bilinear_M": {
        "description": "K->Q pairings through the bilinear attention matrix M = scale * B^T R_bar A (src=k, dst=q).",
        "value": "|M_ij| (unsigned magnitude; logit-raising sign is folded into src_pole and dst_pole).",
        "aux": "NaN.",
        "channels": ["pair"],
    },
    "context_driven": {
        "description": "Exact residual-stream RelP attribution over the destination unit's first 5 top firings (shares sum to 1 with emb + heads + MLPs + const).",
        "value": "Mean RelP share over the destination's first 5 top firings.",
        "aux": "NaN.",
        "channels": ["read", "v", "g", "k", "q", "o", "r"],
    },
    "context_through": {
        "description": "Intra-layer attention/DeltaNet routing into an OV neuron (src=qk|k|q, dst=ov) over the OV neuron's first 5 top firings.",
        "value": "Mean share of the OV firing routed through src.",
        "aux": "NaN.",
        "channels": ["through"],
    },
    "context_feed": {
        "description": "Intra-layer first-order share of OV output squared norm fed by a qk/k/q neuron (src=qk|k|q, dst=ov) over src's first 5 top firings.",
        "value": "Mean share of squared OV output norm.",
        "aux": "NaN.",
        "channels": ["k", "q"],
    },
    "context_match": {
        "description": "In-context K->Q attention matches across top-64 firings (src=k, dst=q).",
        "value": "Mean partner_share over matched firings (channel='k_match' conditioned on K firings; 'q_match' on Q firings).",
        "aux": "Hit rate: fraction of matched firings won by this partner.",
        "channels": ["k_match", "q_match"],
    },
    "context_with": {
        "description": "Earlier MLP poles active at >= act_top/4 during the destination unit's first 5 top firings.",
        "value": "Lift: co-firing rate divided by the upstream pole's overall firing rate.",
        "aux": "Co-firing rate across the destination's top firings.",
        "channels": ["self", "k", "q"],
    },
}


def layers_table_path(model: str = MODEL) -> Path:
    return catalog_dir(model) / "layers.parquet"


def manifest_path(model: str = MODEL) -> Path:
    return catalog_dir(model) / "manifest.json"


def _kq_active_layers(model: str) -> set[int]:
    """Layers that actually have K/Q neurons built (natural layers or ICA layers when ``kq-basis.pt`` exists)."""
    built = kq_neurons.built(model)
    return {l for l in kq_neurons.layers(model) if built or kq_neurons.natural(model, l)}


def write_layers_table(
    model: str = MODEL,
    *,
    residual_stats: tuple | None = None,
    bar_stats: dict | None = None,
) -> Path:
    """Write ``<model>/layers.parquet`` (one row per decoder layer) with geometry, basis kinds, norm flags,
    reading plan, silent floors, residual RMS scales, and BAR routing statistics."""
    cfg = registry.text_config(model)
    geo = geometry.layout(model)
    L = len(geo)
    parts_list = [anatomy.layer_parts(model, l) for l in range(L)]
    mlp_w = experts.width(model)
    n_poles_mlp = geometry.n_poles(model)
    n_exp, exp_w, n_routed, shared_w = 0, 0, 0, 0
    if any(p.sparse for p in parts_list):
        _, sk = anatomy.skeleton(model)
        sp_lay = next(lay for lay in sk.layers if experts.sparse(lay))
        n_exp = int(sp_lay.mlp.experts.num_experts)
        exp_w = int(sp_lay.mlp.experts.intermediate_dim)
        n_routed = int(getattr(cfg, "num_experts_per_tok", 0) or 0)
        sh = getattr(sp_lay.mlp, "shared_expert", None)
        shared_w = int(sh.down_proj.in_features) if sh is not None else 0

    ov_set = set(ov_neurons.layers(model))
    qk_set = set(qk_neurons.layers(model))
    kq_set = _kq_active_layers(model)
    kq_fit_set = set(kq_neurons.fitted_layers(model))

    band_of = [""] * L
    for role, (lo, hi) in plans.depth_bands(model).items():
        for l in range(max(0, lo), min(L, hi + 1)):
            band_of[l] = role

    plan = plans.plan(model)
    plan_mlp_in, plan_mlp_out, plan_head_ov, plan_ov_val, plan_ov_gate = [], [], [], [], []
    for l in range(L):
        if plan is None:
            plan_mlp_in.append("")
            plan_mlp_out.append("")
            plan_head_ov.append("")
            plan_ov_val.append("")
            plan_ov_gate.append("")
        else:
            plan_mlp_in.append(plan.s_read if l <= plan.s_last else "read_R")
            plan_mlp_out.append("write_R")
            plan_head_ov.append(plans.head_ov_read(model, l, plan))
            ov_r = plans.ov_reads(plan, l)
            plan_ov_val.append(",".join(ov_r["value"]))
            plan_ov_gate.append(",".join(ov_r["gate"]))

    # Preserve existing residual/BAR stats if caller didn't pass fresh ones
    existing = None
    path = layers_table_path(model)
    if path.exists() and (residual_stats is None or bar_stats is None):
        try:
            existing = pq.read_table(path).to_pydict()
            if len(existing.get("layer", [])) != L:
                existing = None
        except Exception:
            existing = None

    nan_l = [float("nan")] * L
    if residual_stats is not None:
        rms_mid, rms_in, mlp_scale, scalars, attn_scale = (
            torch.as_tensor(x, dtype=torch.float32).cpu().tolist() for x in residual_stats
        )
    elif existing is not None:
        rms_mid = existing.get("rms_mid", nan_l)
        rms_in = existing.get("rms_in", nan_l)
        mlp_scale = existing.get("mlp_scale", nan_l)
        scalars = existing.get("layer_scalar", [1.0] * L)
        attn_scale = existing.get("attn_scale", nan_l)
    else:
        rms_mid, rms_in, mlp_scale, attn_scale = nan_l, nan_l, nan_l, nan_l
        scalars = [1.0] * L

    if bar_stats is not None:
        bar_ag = [float(x) for x in bar_stats["attn_gains"]]
        bar_mg = [float(x) for x in bar_stats["mlp_gains"]]
        bar_rwa = [None if x is None else [float(v) for v in x] for x in bar_stats["rw_a"]]
        bar_rwm = [None if x is None else [float(v) for v in x] for x in bar_stats["rw_m"]]
    elif existing is not None:
        bar_ag = existing.get("bar_attn_gain", nan_l)
        bar_mg = existing.get("bar_mlp_gain", nan_l)
        bar_rwa = existing.get("bar_rw_attn", [None] * L)
        bar_rwm = existing.get("bar_rw_mlp", [None] * L)
    else:
        bar_ag, bar_mg = nan_l, nan_l
        bar_rwa, bar_rwm = [None] * L, [None] * L

    centred = bool(geometry.centred(model))
    sw = getattr(cfg, "sliding_window", None)
    _, sk_norms = anatomy.skeleton(model)

    ov_w, ov_kind, qk_w, k_w, q_w, kq_kind, rot_dims = [], [], [], [], [], [], []
    has_qkn, has_vn, sf_mlp, sf_ov, sf_qk_k, sf_qk_q, sf_k, sf_q = [], [], [], [], [], [], [], []
    for l, (g, p) in enumerate(zip(geo, parts_list)):
        if l in ov_set:
            ov_w.append(ov_neurons.width(model, l))
            ov_kind.append("ica" if ov_neurons.fitted(model, l) else "natural")
        else:
            ov_w.append(0)
            ov_kind.append("none")
        qk_w.append(qk_neurons.width(model, l) if l in qk_set else 0)
        if l in kq_set:
            k_w.append(kq_neurons.width(model, "k", l))
            q_w.append(kq_neurons.width(model, "q", l))
            kq_kind.append("ica" if l in kq_fit_set else "natural")
        else:
            k_w.append(0)
            q_w.append(0)
            kq_kind.append("none")
        try:
            rot_dims.append(int(kq_neurons.rotary_mask(model, l).sum()) if not g.deltanet else 0)
        except Exception:
            rot_dims.append(0)
        mix_mod = anatomy.module(sk_norms.layers[l], p.mixer)
        has_qkn.append(getattr(mix_mod, "q_norm", None) is not None)
        has_vn.append(getattr(mix_mod, "v_norm", None) is not None)
        # Compute silent_floor from acts table when present, else fixed SILENT for pre-norm layers or NaN.
        a_mlp = neuron_table("acts", l, model, site="mlp")
        if a_mlp.exists():
            sf_mlp.append(silent_floor(pq.read_table(a_mlp, columns=["act_top"]).column(0).to_numpy(), l, model, "mlp"))
        else:
            sf_mlp.append(SILENT if p.post2 is None else float("nan"))
        a_ov = neuron_table("acts", l, model, site="ov")
        if l in ov_set and a_ov.exists():
            sf_ov.append(silent_floor(pq.read_table(a_ov, columns=["act_top"]).column(0).to_numpy(), l, model, "ov"))
        elif l in ov_set and p.post1 is None:
            sf_ov.append(SILENT)
        else:
            sf_ov.append(float("nan"))
        a_qk = neuron_table("acts", l, model, site="qk")
        if l in qk_set and a_qk.exists():
            t_qk = pq.read_table(a_qk, columns=["side", "act_top"])
            tk = t_qk.filter(pc.equal(t_qk.column("side"), "k"))
            tq = t_qk.filter(pc.equal(t_qk.column("side"), "q"))
            sf_qk_k.append(silent_floor(tk.column("act_top").to_numpy(zero_copy_only=False), l, model, "qk")
                           if tk.num_rows else float("nan"))
            sf_qk_q.append(silent_floor(tq.column("act_top").to_numpy(zero_copy_only=False), l, model, "qk")
                           if tq.num_rows else float("nan"))
        else:
            sf_qk_k.append(float("nan"))
            sf_qk_q.append(float("nan"))
        a_k = neuron_table("acts", l, model, site="k")
        if l in kq_set and a_k.exists():
            sf_k.append(silent_floor(pq.read_table(a_k, columns=["act_top"]).column(0).to_numpy(), l, model, "k"))
        else:
            sf_k.append(float("nan"))
        a_q = neuron_table("acts", l, model, site="q")
        if l in kq_set and a_q.exists():
            sf_q.append(silent_floor(pq.read_table(a_q, columns=["act_top"]).column(0).to_numpy(), l, model, "q"))
        else:
            sf_q.append(float("nan"))

    cols = {
        "layer": pa.array(range(L), pa.int16()),
        "layer_type": pa.array([g.kind for g in geo], pa.string()),
        "deltanet": pa.array([bool(g.deltanet) for g in geo], pa.bool_()),
        "gated": pa.array([bool(g.gated) for g in geo], pa.bool_()),
        "bilinear": pa.array([bool(g.bilinear) for g in geo], pa.bool_()),
        "sparse": pa.array([bool(p.sparse) for p in parts_list], pa.bool_()),
        "parallel": pa.array([bool(p.parallel) for p in parts_list], pa.bool_()),
        "pre_norm": pa.array([p.n1 is not None for p in parts_list], pa.bool_()),
        "post_attn_norm": pa.array([p.post1 is not None for p in parts_list], pa.bool_()),
        "post_mlp_norm": pa.array([p.post2 is not None for p in parts_list], pa.bool_()),
        "centred": pa.array([centred] * L, pa.bool_()),
        "has_qk_norm": pa.array(has_qkn, pa.bool_()),
        "has_v_norm": pa.array(has_vn, pa.bool_()),
        "gate_act": pa.array([g.gate_act or "" for g in geo], pa.string()),
        "sliding_window": pa.array([int(sw) if (sw and g.kind == "sliding_attention") else 0 for g in geo], pa.int32()),
        "q_heads": pa.array([g.q_heads for g in geo], pa.int16()),
        "kv_heads": pa.array([g.kv_heads for g in geo], pa.int16()),
        "v_heads": pa.array([g.v_heads for g in geo], pa.int16()),
        "head_dim": pa.array([g.head_dim for g in geo], pa.int16()),
        "key_dim": pa.array([g.kd for g in geo], pa.int16()),
        "mlp_width": pa.array([mlp_w] * L, pa.int32()),
        "n_poles_mlp": pa.array([n_poles_mlp] * L, pa.int8()),
        "n_experts": pa.array([n_exp if p.sparse else 0 for p in parts_list], pa.int16()),
        "expert_width": pa.array([exp_w if p.sparse else 0 for p in parts_list], pa.int32()),
        "n_routed_per_token": pa.array([n_routed if p.sparse else 0 for p in parts_list], pa.int16()),
        "shared_expert_width": pa.array([shared_w if p.sparse else 0 for p in parts_list], pa.int32()),
        "ov_width": pa.array(ov_w, pa.int32()),
        "ov_basis_kind": pa.array(ov_kind, pa.string()),
        "qk_width": pa.array(qk_w, pa.int32()),
        "k_width": pa.array(k_w, pa.int32()),
        "q_width": pa.array(q_w, pa.int32()),
        "kq_basis_kind": pa.array(kq_kind, pa.string()),
        "rotary_dims": pa.array(rot_dims, pa.int16()),
        "depth_band": pa.array(band_of, pa.string()),
        "plan_mlp_in": pa.array(plan_mlp_in, pa.string()),
        "plan_mlp_out": pa.array(plan_mlp_out, pa.string()),
        "plan_head_ov": pa.array(plan_head_ov, pa.string()),
        "plan_ov_value": pa.array(plan_ov_val, pa.string()),
        "plan_ov_gate": pa.array(plan_ov_gate, pa.string()),
        "silent_floor_mlp": pa.array(sf_mlp, pa.float32()),
        "silent_floor_ov": pa.array(sf_ov, pa.float32()),
        "silent_floor_qk_k": pa.array(sf_qk_k, pa.float32()),
        "silent_floor_qk_q": pa.array(sf_qk_q, pa.float32()),
        "silent_floor_k": pa.array(sf_k, pa.float32()),
        "silent_floor_q": pa.array(sf_q, pa.float32()),
        "rms_in": pa.array(rms_in, pa.float32()),
        "rms_mid": pa.array(rms_mid, pa.float32()),
        "attn_scale": pa.array(attn_scale, pa.float32()),
        "mlp_scale": pa.array(mlp_scale, pa.float32()),
        "layer_scalar": pa.array(scalars, pa.float32()),
        "bar_attn_gain": pa.array(bar_ag, pa.float32()),
        "bar_mlp_gain": pa.array(bar_mg, pa.float32()),
        "bar_rw_attn": pa.array(bar_rwa, pa.list_(pa.float32())),
        "bar_rw_mlp": pa.array(bar_rwm, pa.list_(pa.float32())),
    }
    write_table(pa.table(cols), path)
    return path


def _inventory(base: Path, model: str | None = None) -> dict:
    """Scan local catalog directory (plus out-of-tree ``token_counts.pt`` / ``causal/causal.pt`` when ``model`` is
    given) for present tables/files and their row counts and byte sizes."""
    out = {}
    if base.is_dir():
        for rel in (
            "units.parquet", "layers.parquet", "docs.parquet",
            "tokens/reads.parquet", "tokens/units.parquet", "tokens/glosses.parquet",
            "descriptors/features.parquet",
            "media/image_docs.parquet", "media/audio_docs.parquet",
        ):
            p = base / rel
            if p.exists():
                out[rel] = {"rows": int(pq.ParquetFile(p).metadata.num_rows), "bytes": int(p.stat().st_size)}
        if (base / "graph").is_dir():
            gp = sorted(
                p for p in (base / "graph").glob("L*.parquet")
                if p.stem.startswith("L") and p.stem[1:].isdigit()
            )
            if gp:
                out["graph/L*.parquet"] = {
                    "files": len(gp),
                    "rows": sum(int(pq.ParquetFile(p).metadata.num_rows) for p in gp),
                    "bytes": sum(int(p.stat().st_size) for p in gp),
                }
        for folder in (*SITES.values(), "heads", "experts"):
            d = base / folder
            if not d.is_dir():
                continue
            for sub in sorted(d.iterdir()):
                if sub.is_dir():
                    ps = sorted(sub.glob("L*.parquet"))
                    if ps:
                        out[f"{folder}/{sub.name}/*.parquet"] = {
                            "files": len(ps),
                            "rows": sum(int(pq.ParquetFile(p).metadata.num_rows) for p in ps),
                            "bytes": sum(int(p.stat().st_size) for p in ps),
                        }
                elif sub.suffix == ".parquet":
                    out[f"{folder}/{sub.name}"] = {
                        "rows": int(pq.ParquetFile(sub).metadata.num_rows),
                        "bytes": int(sub.stat().st_size),
                    }
    plain_files = [
        ("token_counts.pt", base / "token_counts.pt", registry.counts_path(model) if model is not None else None),
        ("causal/causal.pt", base / "causal" / "causal.pt",
         DATA / "causal" / f"{registry.stem(model)}-causal.pt" if model is not None else None),
    ]
    for rel, in_tree, out_of_tree in plain_files:
        p = in_tree if in_tree.exists() else (out_of_tree if out_of_tree is not None and out_of_tree.exists() else None)
        if p is not None:
            out[rel] = {"bytes": int(p.stat().st_size)}
    return out


def write_manifest(model: str = MODEL) -> Path:
    """Write ``<model>/manifest.json`` summarizing model geometry, lens provenance, depth bands, tables, and graph codebook."""
    from neuron_lens.units.mlp import softcap as _softcap
    from neuron_lens.data.corpus import act_slices

    cfg = registry.text_config(model)
    geo = geometry.layout(model)
    L = len(geo)
    base = catalog_dir(model)
    is_sparse = any(anatomy.layer_parts(model, l).sparse for l in range(L))
    n_exp, exp_w = 0, 0
    has_shared_expert_gate = False
    if is_sparse:
        _, sk = anatomy.skeleton(model)
        sp_lay = next(lay for lay in sk.layers if experts.sparse(lay))
        n_exp = int(sp_lay.mlp.experts.num_experts)
        exp_w = int(sp_lay.mlp.experts.intermediate_dim)
        has_shared_expert_gate = any(
            anatomy.module(sk.layers[l], "mlp.shared_expert_gate") is not None
            for l in range(L) if anatomy.layer_parts(model, l).sparse
        )

    sites = ["mlp", "head"]
    if ov_neurons.layers(model):
        sites.append("ov")
    if qk_neurons.layers(model):
        sites.append("qk")
    if _kq_active_layers(model):
        sites.extend(["k", "q"])
    if is_sparse:
        sites.append("expert")

    aux_tables: dict[str, dict] = {}
    if has_shared_expert_gate or (base / "experts" / "shared.parquet").exists():
        aux_tables["shared_expert"] = {
            "path": "experts/shared.parquet",
            "site": "shared_expert",
            "description": "Gated shared expert router gate-row reads (shared_R/S and negated _neg), one row per sparse layer.",
        }

    # Document / kept token stats if present on disk
    n_docs = n_positions = n_kept = None
    docs_p = base / "docs.parquet"
    if docs_p.exists():
        toks = pq.read_table(docs_p, columns=["tokens"]).column(0).to_numpy()
        n_docs = int(len(toks))
        n_positions = int((toks - 1).sum())
    tok_p = base / "tokens" / "reads.parquet"
    if tok_p.exists():
        n_kept = int(pq.ParquetFile(tok_p).metadata.num_rows)

    # Lineage parent/child if known
    parents = {
        "Qwen/Qwen3-4B": "Qwen/Qwen3-8B", "Qwen/Qwen3-0.6B": "Qwen/Qwen3-1.7B",
        "Qwen/Qwen3.5-4B": "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-0.8B": "Qwen/Qwen3.5-2B",
    }
    parents |= {k + "-Base": v + "-Base" for k, v in parents.items()}
    children = {v: k for k, v in parents.items()}

    lens_repo, dataset_repo, _ = registry.homes(model)
    r_fit, s_fit = lenses.fits(model)
    r_target = L - 1 if (registry.is_bar(model) or registry.is_daughter(model)) else L - 2
    cap = _softcap(model)
    doc = {
        "format_version": FORMAT_VERSION,
        "model": model,
        "family": registry.family(model),
        "stem": registry.stem(model),
        "n_layers": L,
        "d_model": int(cfg.hidden_size),
        "vocab_size": int(cfg.vocab_size),
        "mlp_width": int(experts.width(model)),
        "n_poles_mlp": int(geometry.n_poles(model)),
        "max_heads": int(geometry.max_heads(model)),
        "total_heads": int(sum(g.q_heads for g in geo)),
        "is_bar": bool(registry.is_bar(model)),
        "is_sparse": bool(is_sparse),
        "n_experts": n_exp,
        "expert_width": exp_w,
        "centred_norm": bool(geometry.centred(model)),
        "softcap": None if cap is None else float(cap),
        "bos_sink": bool(registry.is_gemma4(model)),
        "parent_model": parents.get(model),
        "child_model": children.get(model),
        "label_sibling": plans.sibling(model),
        "slices": list(act_slices(model)),
        "seq_len": int(min(256, getattr(cfg, "max_position_embeddings", 256))),
        "neuron_from": 1,
        "head_from": 16,
        "top_k": TOP,
        "typical_k": TYPICAL,
        "n_contexts": N_CONTEXTS,
        "min_token_count": MIN_COUNT,
        "silent_threshold": SILENT,
        "n_docs": n_docs,
        "n_positions": n_positions,
        "n_kept_tokens": n_kept,
        "compression": "zstd",
        "compression_level": 3,
        "byte_stream_split_floats": True,
        "val_mantissa_bits": 10,
        "row_group_size": ROW_GROUP_SIZE,
        "graph_row_group_size": graph.GRAPH_ROW_GROUP_SIZE,
        "primary_key": ["site", "layer", "unit", "pole"],
        "sites": sites,
        "site_dirs": {**SITES, "head": "heads", "expert": "experts", "shared_expert": "experts"},
        "aux_tables": aux_tables,
        "depth_bands": {role: [int(lo), int(hi)] for role, (lo, hi) in plans.depth_bands(model).items()},
        "lenses": {
            "repo": lens_repo,
            "dataset": dataset_repo,
            "r_fit": r_fit,
            "s_fit": s_fit,
            "r_lens_target_layer": r_target,
        },
        "graph_schema": {f.name: str(f.type) for f in graph.GRAPH_SCHEMA},
        "graph_sort_order": list(graph.GRAPH_SORT_ORDER),
        "graph_mechanisms": list(graph.MECHANISMS),
        "graph_codebook": GRAPH_CODEBOOK,
        "units_schema": {f.name: str(f.type) for f in UNITS_SCHEMA},
        "tokens_units_schema": {f.name: str(f.type) for f in TOKENS_UNITS_SCHEMA},
        "tokens_units_roles": list(TOKENS_UNITS_ROLES),
        "tables": _inventory(base, model),
    }
    path = manifest_path(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    os.replace(tmp, path)
    return path
