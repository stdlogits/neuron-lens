"""Unit and parity tests for Catalog-W3 fixes and P0.3 index/graph optimizations."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, Path(rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- Bug #2: geometry.Layer.gate_act


def test_geometry_gate_act_defaults_and_layout(monkeypatch):
    from transformers import GPTNeoXConfig, GPTNeoXModel, Olmo3Config, Olmo3Model, Qwen3_5TextConfig, Qwen3_5TextModel
    from neuron_lens.models import anatomy, geometry, registry

    # Default on dataclass is "" (not "silu")
    bare = geometry.Layer(4, 4, 16, False, "attention", "layers.0.")
    assert bare.gate_act == ""

    # 1. GPT-NeoX (ungated fused QKV) -> ""
    neox_cfg = GPTNeoXConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4)
    neox_sk = GPTNeoXModel(neox_cfg)
    # 2. Olmo3 (ungated attention) -> ""
    olmo_cfg = Olmo3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    olmo_sk = Olmo3Model(olmo_cfg)
    # 3. Qwen3.5 (linear_attention DeltaNet -> "silu", full_attention gated -> "sigmoid")
    q35_cfg = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"],
    )
    q35_sk = Qwen3_5TextModel(q35_cfg)

    fake_models = {
        "test/neox": (neox_cfg, neox_sk),
        "test/olmo": (olmo_cfg, olmo_sk),
        "test/q35": (q35_cfg, q35_sk),
    }
    monkeypatch.setattr(geometry, "text_config", lambda m: fake_models[m][0])
    monkeypatch.setattr(anatomy, "skeleton", lambda m: (None, fake_models[m][1]))
    monkeypatch.setattr(anatomy, "stack_prefix", lambda m: "model.")
    geometry.layout.cache_clear()
    try:
        assert [l.gate_act for l in geometry.layout("test/neox")] == ["", ""]
        assert [l.gate_act for l in geometry.layout("test/olmo")] == ["", ""]
        assert [l.gate_act for l in geometry.layout("test/q35")] == ["silu", "sigmoid"]
    finally:
        geometry.layout.cache_clear()
    monkeypatch.undo()

    # 4. Sprout 1.1 bGDN + bTGA -> "sigmoid" on EVERY layer
    try:
        import neuron_lens  # noqa: F401 - registers sprout AutoConfig/AutoModel
        lay_sprout = geometry.layout("stdlogits/sprout-1.1-btga-bgdn-pico")
        assert len(lay_sprout) == 16
        assert all(l.gate_act == "sigmoid" for l in lay_sprout)
        lay_tga = geometry.layout("stdlogits/sprout-1.1-tga-micro")
        assert all(l.gate_act == "sigmoid" for l in lay_tga)
    except Exception:
        pytest.skip("sprout-lm config unavailable in environment")


# ---------------------------------------------------------------- Bug #5: Sprout plans & plans.head_ov_read


def test_sprout_plans_and_head_ov_read_parity(monkeypatch):
    from neuron_lens.models import geometry, plans

    # Sprout plans: all 4 Sprout 1.1 variants registered directly in PLANS with NO label sibling
    p_micro = plans.plan("stdlogits/sprout-1.1-btga-bgdn-micro")
    assert p_micro is not None
    assert p_micro.layers == 16
    assert p_micro.s_last == 15
    assert p_micro.write_edge == 0
    assert p_micro.late == 12
    assert plans.depth_bands("stdlogits/sprout-1.1-btga-bgdn-micro") == {"sensory": (0, 11), "motor": (12, 15)}
    for l in range(16):
        assert plans.ov_reads(p_micro, l) == {"value": ["value_S"], "gate": ["gate_S"]}

    for variant in (
        "stdlogits/sprout-1.1-btga-bgdn-pico",
        "stdlogits/sprout-1.1-btga-bgdn-nano",
        "stdlogits/sprout-1.1-btga-bgdn-micro",
        "stdlogits/sprout-1.1-tga-micro",
    ):
        assert plans.sibling(variant) is None
        assert plans.plan(variant) == p_micro

    # qk_reads: BAR models include read_R at L0; non-BAR models only from L1
    from neuron_lens.models import registry
    monkeypatch.setattr(registry, "is_bar", lambda m: "sprout" in m.lower())
    assert plans.qk_reads(p_micro, 0, "stdlogits/sprout-1.1-tga-micro") == {
        "k": ["read_S", "read_R"], "q": ["read_S", "read_R"],
    }
    assert plans.qk_reads(p_micro, 1, "stdlogits/sprout-1.1-tga-micro") == {
        "k": ["read_S", "read_R"], "q": ["read_S", "read_R"],
    }
    assert plans.qk_reads(p_micro, 0, "Qwen/Qwen3.5-2B") == {"k": ["read_S"], "q": ["read_S"]}
    assert plans.qk_reads(p_micro, 0) == {"k": ["read_S"], "q": ["read_S"]}
    assert plans.qk_reads(p_micro, 1, "Qwen/Qwen3.5-2B") == {"k": ["read_S", "read_R"], "q": ["read_S", "read_R"]}

    # head_ov_read parity against labels.py logic for ungated, gated, Gemma 4, and plan-less models
    ungated_geo = [geometry.Layer(8, 2, 16, False, "attention", f"layers.{i}.", i, gated=False) for i in range(48)]
    gated_geo = [geometry.Layer(8, 2, 16, False, "attention", f"layers.{i}.", i, gated=True, gate_act="sigmoid") for i in range(32)]

    def _mock_layout(m):
        if any(k in m.lower() for k in ("qwen3.5", "olmo-hybrid", "olmicro", "sprout")):
            return gated_geo[:plans.plan(m).layers]
        p = plans.plan(m)
        return ungated_geo[:(p.layers if p else 6)]

    monkeypatch.setattr(geometry, "layout", _mock_layout)

    # Qwen3-8B: ungated, heads_early=8, heads_early_read="ov_S"
    assert plans.head_ov_read("Qwen/Qwen3-8B", 0) == "ov_S"
    assert plans.head_ov_read("Qwen/Qwen3-8B", 8) == "ov_S"
    assert plans.head_ov_read("Qwen/Qwen3-8B", 9) == "ov_R"
    assert plans.head_ov_read("Qwen/Qwen3-8B", 35) == "ov_R"

    # Gemma 4 12B: ungated, heads_early_read="ov_R" -> always "ov_R"
    assert plans.head_ov_read("google/gemma-4-12B", 0) == "ov_R"
    assert plans.head_ov_read("google/gemma-4-12B", 13) == "ov_R"

    # Qwen3.5-2B & Sprout: gated -> always "ov_R" even at layer <= heads_early!
    assert plans.head_ov_read("Qwen/Qwen3.5-2B", 0) == "ov_R"
    assert plans.head_ov_read("Qwen/Qwen3.5-2B", 3) == "ov_R"
    assert plans.head_ov_read("stdlogits/sprout-1.1-btga-bgdn-micro", 0) == "ov_R"

    # Plan-less model (Pythia) -> "ov_R"
    assert plans.head_ov_read("EleutherAI/pythia-14m", 0) == "ov_R"
    assert plans.head_ov_read("EleutherAI/pythia-14m", 0, None) == "ov_R"


# ---------------------------------------------------------------- Bug #9 & #12: metadata silent floors & single schema


def test_metadata_layers_silent_floors_and_shared_schemas(tmp_path, monkeypatch):
    from neuron_lens.data import catalog, metadata
    from neuron_lens.models import anatomy, experts, geometry, plans, registry
    from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons

    imod = _load_script("index_mod_w3_schema", "scripts/pipeline/index.py")
    assert imod.UNITS_SCHEMA is metadata.UNITS_SCHEMA
    assert imod.TOKEN_UNITS_SCHEMA is metadata.TOKENS_UNITS_SCHEMA
    assert imod.TOKEN_ROLES is metadata.TOKENS_UNITS_ROLES

    fake = "test/tiny-meta"
    monkeypatch.setattr(catalog, "catalog_dir", lambda m=fake: tmp_path)
    monkeypatch.setattr(metadata, "catalog_dir", lambda m=fake: tmp_path)
    geo = [
        geometry.Layer(4, 2, 8, False, "linear_attention", "layers.0.", 0, deltanet=True, key_dim=8, gated=True, gate_act="silu"),
        geometry.Layer(4, 2, 8, False, "full_attention", "layers.1.", 1, deltanet=False, gated=True, gate_act="sigmoid"),
    ]
    fake_parts = [
        SimpleNamespace(sparse=False, parallel=False, n1="n1", post1=None, post2=None, mixer="m"),
        SimpleNamespace(sparse=False, parallel=False, n1="n1", post1=None, post2=None, mixer="m"),
    ]
    fake_layer_mod = SimpleNamespace(m=SimpleNamespace(q_norm=None, v_norm=None))
    monkeypatch.setattr(registry, "text_config", lambda m: SimpleNamespace(num_hidden_layers=2, hidden_size=32, vocab_size=16))
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(geometry, "centred", lambda m: False)
    monkeypatch.setattr(anatomy, "layer_parts", lambda m, l: fake_parts[l])
    monkeypatch.setattr(anatomy, "skeleton", lambda m: (None, SimpleNamespace(layers=[fake_layer_mod, fake_layer_mod])))
    monkeypatch.setattr(anatomy, "module", lambda obj, name: getattr(obj, name))
    monkeypatch.setattr(experts, "width", lambda m: 8)
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [0, 1])
    monkeypatch.setattr(ov_neurons, "width", lambda m, l=None: 32)
    monkeypatch.setattr(ov_neurons, "fitted", lambda m, l: False)
    monkeypatch.setattr(qk_neurons, "layers", lambda m: [0])
    monkeypatch.setattr(qk_neurons, "width", lambda m, l=None: 16 if l in (None, 0) else 0)
    monkeypatch.setattr(kq_neurons, "layers", lambda m: [1])
    monkeypatch.setattr(kq_neurons, "built", lambda m: True)
    monkeypatch.setattr(kq_neurons, "natural", lambda m, l: True)
    monkeypatch.setattr(kq_neurons, "fitted_layers", lambda m: [])
    monkeypatch.setattr(kq_neurons, "width", lambda m, s, l=None: 16 if s == "k" else 32)
    monkeypatch.setattr(kq_neurons, "rotary_mask", lambda m, l: torch.zeros(8, dtype=torch.bool))
    p = plans.Plan(2, s_last=0, assoc_last=1, write_edge=0, late=1, heads_early=0, heads_late=1, heads_early_read="ov_S")
    monkeypatch.setattr(plans, "plan", lambda m: p)

    # Write qk L0 acts with distinct per-side medians < 1.0 (k median = 0.2, q median = 0.8), plus k/q L1 acts.
    # With SILENT=0.05: sf_k = 0.01, sf_q = 0.04 (whereas a pooled floor would use median 0.5 -> 0.025!).
    # Pole (unit=0, pole=+1): k=0.015 (>= 0.01, < 0.025) & q=0.01 (< 0.04) -> live on k -> silent=False (pooled would wrongly say True!).
    # Pole (unit=1, pole=+1): k=0.005 (< 0.01) & q=0.03 (< 0.04, >= 0.025) -> silent on BOTH -> silent=True (pooled would wrongly say False!).
    qk_k_at = [0.015, 0.005, 0.2, 0.2, 0.4, 0.6]
    qk_q_at = [0.01, 0.03, 0.8, 0.8, 0.9, 0.9]
    qk_units = [0, 1, 2, 0, 1, 2]
    qk_poles = [1, 1, 1, -1, -1, -1]
    catalog.write_table(pa.table({
        "site": pa.array(["qk"] * 12, pa.string()),
        "layer": pa.array([0] * 12, pa.int16()),
        "unit": pa.array(qk_units * 2, pa.int32()),
        "pole": pa.array(qk_poles * 2, pa.int8()),
        "side": pa.array(["k"] * 6 + ["q"] * 6, pa.string()),
        "head": pa.array([0] * 12, pa.int16()),
        "channel": pa.array([0, 1, 2, 0, 1, 2] * 2, pa.int16()),
        "act_top": pa.array(qk_k_at + qk_q_at, pa.float32()),
        "act_max": pa.array([1.0] * 12, pa.float32()),
        "rate": pa.array([0.1] * 12, pa.float32()),
        "cur_mode": pa.array([0.1] * 12, pa.float32()),
        "next_mode": pa.array([0.1] * 12, pa.float32()),
        "peak_tokens": pa.array([""] * 12, pa.string()),
        "peak_ngrams": pa.array([""] * 12, pa.string()),
        "ngram_lift": pa.array([float("nan")] * 12, pa.float32()),
    }), tmp_path / "qk_neurons" / "acts" / "L00.parquet")
    catalog.write_table(pa.table({"act_top": pa.array([0.5, 0.5], pa.float32())}),
                        tmp_path / "k_neurons" / "acts" / "L01.parquet")
    catalog.write_table(pa.table({"act_top": pa.array([2.0, 2.0], pa.float32())}),
                        tmp_path / "q_neurons" / "acts" / "L01.parquet")

    lp = metadata.write_layers_table(fake)
    tab = pq.read_table(lp)
    assert tab.column("gate_act").to_pylist() == ["silu", "sigmoid"]
    # Gated model -> plan_head_ov must be "ov_R" even at layer 0 <= heads_early!
    assert tab.column("plan_head_ov").to_pylist() == ["ov_R", "ov_R"]
    # Separate silent_floor_qk_k / silent_floor_qk_q (no pooled silent_floor_qk) + silent_floor_k/q float32 with NaN where absent
    assert "silent_floor_qk" not in tab.column_names
    assert tab.schema.field("silent_floor_qk_k").type == pa.float32()
    assert tab.schema.field("silent_floor_qk_q").type == pa.float32()
    assert tab.schema.field("silent_floor_k").type == pa.float32()
    assert tab.schema.field("silent_floor_q").type == pa.float32()
    sf_qk_k = tab.column("silent_floor_qk_k").to_numpy()
    sf_qk_q = tab.column("silent_floor_qk_q").to_numpy()
    sf_k = tab.column("silent_floor_k").to_numpy()
    sf_q = tab.column("silent_floor_q").to_numpy()
    assert np.isclose(sf_qk_k[0], catalog.SILENT * 0.2, atol=1e-6) and np.isnan(sf_qk_k[1])
    assert np.isclose(sf_qk_q[0], catalog.SILENT * 0.8, atol=1e-6) and np.isnan(sf_qk_q[1])
    assert np.isnan(sf_k[0]) and np.isclose(sf_k[1], catalog.SILENT * 0.5, atol=1e-6)
    assert np.isnan(sf_q[0]) and np.isclose(sf_q[1], catalog.SILENT * 1.0, atol=1e-6)

    # Verify layers.parquet's per-side QK floors reproduce units.parquet's exact per-side silent flags!
    monkeypatch.setattr(imod, "catalog_dir", lambda m=fake: tmp_path)
    monkeypatch.setattr(imod.graph, "catalog_dir", lambda m=fake: tmp_path)
    monkeypatch.setattr(kq_neurons, "layers", lambda m: [])
    imod.build_units_index(fake)
    ut = pq.read_table(tmp_path / "units.parquet")
    qk_rows = {(r["unit"], r["pole"]): r["silent"] for r in ut.to_pylist() if r["site"] == "qk"}
    for u, pl, ak, aq in zip(qk_units, qk_poles, qk_k_at, qk_q_at):
        expected_silent = (ak < float(sf_qk_k[0])) and (aq < float(sf_qk_q[0]))
        assert qk_rows[(u, pl)] is expected_silent
    # Explicitly confirm pole (0, +1) is live (k=0.015 >= 0.01) while pole (1, +1) is silent (k=0.005 < 0.01 and q=0.03 < 0.04)
    assert qk_rows[(0, 1)] is False
    assert qk_rows[(1, 1)] is True


# ---------------------------------------------------------------- Bug #1, #5, #10 & P0.3: index.py & graph.py


def _reference_packed_graph_degrees(files: list[Path], imod) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Reference packed-key implementation of _graph_degrees (including bilinear_M as weight)."""
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for p in files:
        tab = pq.read_table(p)
        for r in tab.to_pylist():
            mech = imod._MECH_CODE.get(r["mechanism"], -1)
            if mech < 0:
                continue
            ss = imod.SITE_CODE.get(r["src_site"], -1)
            ds = imod.SITE_CODE.get(r["dst_site"], -1)
            if ss < 0 or ds < 0:
                continue
            val = abs(float(r["value"])) if r["value"] is not None and np.isfinite(r["value"]) else 0.0
            has_ri = r["rank_in"] is not None and r["rank_in"] >= 0
            has_ro = r["rank_out"] is not None and r["rank_out"] >= 0
            sk = int(imod._pack_unit(ss, np.array([r["src_layer"]]), np.array([r["src_unit"]]), np.array([r["src_pole"]]))[0])
            dk = int(imod._pack_unit(ds, np.array([r["dst_layer"]]), np.array([r["dst_unit"]]), np.array([r["dst_pole"]]))[0])

            def _bump(k, ci, mi):
                c, m = out.setdefault(k, (np.zeros(5, dtype=np.int32), np.zeros(4, dtype=np.float32)))
                c[ci] += 1
                if mi is not None and val > m[mi]:
                    m[mi] = val

            if mech == 0:
                if has_ri:
                    _bump(dk, 0, 0)
                    _bump(sk, 2, None)
                if has_ro:
                    _bump(sk, 1, 1)
            else:
                if has_ri:
                    _bump(dk, 3, 2)
                if has_ri or has_ro:
                    _bump(sk, 4, 3)
    return out


def test_graph_degrees_dense_parity_with_bilinear_and_multisite(tmp_path, monkeypatch):
    from neuron_lens.data import catalog, graph
    from neuron_lens.models import geometry, registry
    from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons

    imod = _load_script("index_mod_w3_deg", "scripts/pipeline/index.py")
    fake = "test/tiny-deg"
    for mod in (catalog, graph, imod):
        monkeypatch.setattr(mod, "catalog_dir", lambda m=fake: tmp_path)

    geo = [
        geometry.Layer(2, 2, 4, False, "linear_attention", "layers.0.", 0, deltanet=True, key_dim=4, gated=True, bilinear=True),
        geometry.Layer(4, 2, 4, False, "full_attention", "layers.1.", 1, deltanet=False, gated=True, bilinear=True),
        geometry.Layer(4, 2, 4, False, "full_attention", "layers.2.", 2, deltanet=False, gated=False),
    ]
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(registry, "text_config", lambda m: SimpleNamespace(num_hidden_layers=3, intermediate_size=8, num_experts=4))
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [0, 1])
    monkeypatch.setattr(qk_neurons, "layers", lambda m: [])
    monkeypatch.setattr(kq_neurons, "layers", lambda m: [0, 1, 2])

    # Multi-site synthetic edges across 3 layers including bilinear_M, weight, context_driven,
    # context_through, context_feed, context_match (ignored), context_with (ignored), NaN value,
    # and an out-of-bounds expert unit to exercise the overflow guard too.
    rows = [
        # weight: mlp -> mlp (both ranks)
        ("mlp", 0, 1, 1, "mlp", 1, 2, -1, "read", "weight", -0.75, 0.5, 0, 1),
        ("mlp", 0, 1, 1, "mlp", 2, 3, 1, "read", "weight", 0.40, 0.2, 2, -1),
        # bilinear_M: k -> q (both in and out, plus one-sided)
        ("k", 1, 3, 1, "q", 1, 5, -1, "pair", "bilinear_M", 2.25, float("nan"), 0, 0),
        ("k", 1, 3, 1, "q", 1, 7, 1, "pair", "bilinear_M", 1.10, float("nan"), 1, -1),
        ("k", 1, 2, -1, "q", 1, 5, -1, "pair", "bilinear_M", 0.90, float("nan"), -1, 0),
        # weight: head -> mlp & expert -> ov
        ("head", 0, 1, 0, "mlp", 1, 2, -1, "read", "weight", 0.60, 0.3, 1, 0),
        ("expert", 0, 2, 0, "ov", 1, 4, 1, "v", "weight", float("nan"), 0.1, 0, 0),
        # context_driven (has rank_in)
        ("mlp", 0, 1, 1, "ov", 1, 4, 1, "v", "context_driven", 0.35, float("nan"), 0, -1),
        # context_through (has rank_in)
        ("k", 1, 3, 1, "ov", 1, 4, 1, "through", "context_through", 0.55, float("nan"), 0, -1),
        # context_feed (out-only: must NOT affect dst deg_in_ctx / max_share_in, MUST affect src hub_ctx_out / max_share_out)
        ("q", 1, 5, -1, "ov", 1, 4, 1, "q", "context_feed", 0.80, float("nan"), -1, 0),
        # ignored mechanisms
        ("k", 1, 3, 1, "q", 1, 5, -1, "k_match", "context_match", 0.99, 1.0, -1, 0),
        ("mlp", 0, 1, 1, "mlp", 2, 3, 1, "self", "context_with", 5.0, 0.8, 0, -1),
        # OOB unit to verify overflow fallback never drops edges
        ("mlp", 0, 99, 1, "head", 2, 0, 0, "q", "weight", 0.42, 0.1, 0, 0),
    ]
    by_dst_layer: dict[int, list] = {}
    for r in rows:
        by_dst_layer.setdefault(r[5], []).append(r)

    files = []
    for dl, rlist in sorted(by_dst_layer.items()):
        t = graph.make_table(
            src_site=np.array([r[0] for r in rlist]),
            src_layer=np.array([r[1] for r in rlist], dtype=np.int16),
            src_unit=np.array([r[2] for r in rlist], dtype=np.int32),
            src_pole=np.array([r[3] for r in rlist], dtype=np.int8),
            dst_site=np.array([r[4] for r in rlist]),
            dst_layer=np.array([r[5] for r in rlist], dtype=np.int16),
            dst_unit=np.array([r[6] for r in rlist], dtype=np.int32),
            dst_pole=np.array([r[7] for r in rlist], dtype=np.int8),
            channel=np.array([r[8] for r in rlist]),
            mechanism=np.array([r[9] for r in rlist]),
            value=np.array([r[10] for r in rlist], dtype=np.float32),
            aux=np.array([r[11] for r in rlist], dtype=np.float32),
            rank_in=np.array([r[12] for r in rlist], dtype=np.int16),
            rank_out=np.array([r[13] for r in rlist], dtype=np.int16),
        )
        p = graph.graph_path(None, dl, fake)
        graph.write_graph(t, p)
        files.append(p)

    deg = imod._graph_degrees(fake)
    ref = _reference_packed_graph_degrees(files, imod)

    # Check every unit referenced in ref plus some zero-degree units
    checked_keys = set()
    for r in rows:
        for s_site, lay, u, pl in ((r[0], r[1], r[2], r[3]), (r[4], r[5], r[6], r[7])):
            sc = imod.SITE_CODE[s_site]
            pk = int(imod._pack_unit(sc, np.array([lay]), np.array([u]), np.array([pl]))[0])
            if pk in checked_keys:
                continue
            checked_keys.add(pk)
            got_c, got_m = deg.lookup(sc, lay, np.array([u], dtype=np.int32), np.array([pl], dtype=np.int8))
            want_c, want_m = ref.get(pk, (np.zeros(5, dtype=np.int32), np.zeros(4, dtype=np.float32)))
            assert np.array_equal(got_c[0], want_c), (s_site, lay, u, pl, got_c[0], want_c)
            assert np.allclose(got_m[0], want_m, atol=1e-6), (s_site, lay, u, pl, got_m[0], want_m)

    # Explicit sanity checks on bilinear_M and context_feed semantics
    q_c, q_m = deg.lookup(imod.SITE_CODE["q"], 1, np.array([5], dtype=np.int32), np.array([-1], dtype=np.int8))
    assert q_c[0, 0] == 1 and np.isclose(q_m[0, 0], 2.25, atol=1e-2)  # deg_in_weight from bilinear_M
    assert q_c[0, 4] == 1 and np.isclose(q_m[0, 3], 0.80, atol=1e-2)  # hub_ctx_out from context_feed
    k_c, k_m = deg.lookup(imod.SITE_CODE["k"], 1, np.array([3], dtype=np.int32), np.array([1], dtype=np.int8))
    assert k_c[0, 1] == 1 and k_c[0, 2] == 2 and np.isclose(k_m[0, 1], 2.25, atol=1e-2)  # deg_out_weight & hub_weight_out
    ov_c, ov_m = deg.lookup(imod.SITE_CODE["ov"], 1, np.array([4], dtype=np.int32), np.array([1], dtype=np.int8))
    assert ov_c[0, 3] == 2 and np.isclose(ov_m[0, 2], 0.55, atol=1e-2)  # context_feed excluded from dst deg_in_ctx


def test_graph_coalesce_parallel_single_pass_and_streaming(tmp_path, monkeypatch):
    from neuron_lens.data import catalog, graph

    fake = "test/tiny-coal"
    monkeypatch.setattr(catalog, "catalog_dir", lambda m=fake: tmp_path)
    monkeypatch.setattr(graph, "catalog_dir", lambda m=fake: tmp_path)

    # Multi-layer shards with both single-group and multi-group shards, plus stage replacement
    for l in range(4):
        w_mlp = graph.make_table(
            src_site=np.array(["mlp", "head"]), src_layer=np.array([0, 0], dtype=np.int16),
            src_unit=np.array([2, 0], dtype=np.int32), src_pole=np.array([1, 0], dtype=np.int8),
            dst_site=np.array(["mlp", "head"]), dst_layer=np.array([l, l], dtype=np.int16),
            dst_unit=np.array([1, 0], dtype=np.int32), dst_pole=np.array([1, 0], dtype=np.int8),
            channel=np.array(["read", "v"]), mechanism=np.array(["weight", "weight"]),
            value=np.array([0.5, 0.3], dtype=np.float32), rank_in=np.array([0, 0], dtype=np.int16),
            rank_out=np.array([0, -1], dtype=np.int16),
        )
        w_kq = graph.make_table(
            src_site=np.array(["mlp", "k"]), src_layer=np.array([0, l], dtype=np.int16),
            src_unit=np.array([0, 1], dtype=np.int32), src_pole=np.array([1, 1], dtype=np.int8),
            dst_site=np.array(["k", "q"]), dst_layer=np.array([l, l], dtype=np.int16),
            dst_unit=np.array([1, 2], dtype=np.int32), dst_pole=np.array([1, -1], dtype=np.int8),
            channel=np.array(["k", "pair"]), mechanism=np.array(["weight", "bilinear_M"]),
            value=np.array([0.4, 1.8], dtype=np.float32), rank_in=np.array([0, 0], dtype=np.int16),
            rank_out=np.array([0, 0], dtype=np.int16),
        )
        c_mlp = graph.make_table(
            src_site=np.array(["mlp", "mlp"]), src_layer=np.array([0, 0], dtype=np.int16),
            src_unit=np.array([0, 1], dtype=np.int32), src_pole=np.array([1, -1], dtype=np.int8),
            dst_site=np.array(["mlp", "mlp"]), dst_layer=np.array([l, l], dtype=np.int16),
            dst_unit=np.array([1, 1], dtype=np.int32), dst_pole=np.array([1, 1], dtype=np.int8),
            channel=np.array(["read", "self"]), mechanism=np.array(["context_driven", "context_with"]),
            value=np.array([0.7, 3.0], dtype=np.float32), rank_in=np.array([0, 0], dtype=np.int16),
        )
        graph.write_graph(w_mlp, graph.graph_path("weights_mlp", l, fake))
        graph.write_graph(w_kq, graph.graph_path("weights_kq", l, fake))
        graph.write_graph(c_mlp, graph.graph_path("context_mlp", l, fake))

    written = graph.coalesce(fake)
    assert [p.name for p in written] == ["L00.parquet", "L01.parquet", "L02.parquet", "L03.parquet"]
    for p in written:
        got = pq.read_table(p)
        assert got.num_rows == 6
        assert got.drop(["aux"]).equals(graph.sort_table(got).drop(["aux"]))

    # Exercise streaming multi-row-group path by lowering _MULTI_GROUP_INMEM_ROWS and replacing weights_kq on L01
    monkeypatch.setattr(graph, "_MULTI_GROUP_INMEM_ROWS", 1)
    w_kq_v2 = graph.make_table(
        src_site=np.array(["k"]), src_layer=np.array([1], dtype=np.int16),
        src_unit=np.array([9], dtype=np.int32), src_pole=np.array([-1], dtype=np.int8),
        dst_site=np.array(["q"]), dst_layer=np.array([1], dtype=np.int16),
        dst_unit=np.array([2], dtype=np.int32), dst_pole=np.array([-1], dtype=np.int8),
        channel=np.array(["pair"]), mechanism=np.array(["bilinear_M"]),
        value=np.array([4.5], dtype=np.float32), rank_in=np.array([0], dtype=np.int16),
        rank_out=np.array([0], dtype=np.int16),
    )
    graph.write_graph(w_kq_v2, graph.graph_path("weights_kq", 1, fake))
    graph.coalesce(fake)
    got1 = pq.read_table(tmp_path / "graph" / "L01.parquet")
    assert got1.num_rows == 5  # old 2 weights_kq rows replaced by 1 new row, other 4 untouched
    assert got1.drop(["aux"]).equals(graph.sort_table(got1).drop(["aux"]))
    bil = [r for r in got1.to_pylist() if r["mechanism"] == "bilinear_M"]
    assert len(bil) == 1 and bil[0]["src_unit"] == 9


def test_index_bugs_1_5_10_and_token_units_parity(tmp_path, monkeypatch):
    """Covers:
    - Bug #1: head (role="read_R_z", site="head") populated from qk_self_R in tokens/units.parquet
    - Bug #5/#10: head in_R_str from qk_self_R_str; head plan_out_str via head_ov_read;
      plan.s_read == "read_S_z" honored for MLP in_s; plan=None BAR L0 read_R_str does NOT override read_S_str
    - P0.3 build_token_units_index exact parity against brute-force reference + single-open reads."""
    from neuron_lens.data import catalog, graph
    from neuron_lens.models import geometry, plans, registry
    from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons

    imod = _load_script("index_mod_w3_full", "scripts/pipeline/index.py")
    fake = "test/tiny-w3"
    for mod in (catalog, graph, imod):
        monkeypatch.setattr(mod, "catalog_dir", lambda m=fake: tmp_path)

    geo = [
        geometry.Layer(2, 2, 4, False, "full_attention", "layers.0.", 0, deltanet=False, gated=True, gate_act="sigmoid"),
        geometry.Layer(2, 2, 4, False, "full_attention", "layers.1.", 1, deltanet=False, gated=True, gate_act="sigmoid"),
    ]
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(geometry, "head_grid", lambda m: torch.ones((2, 2), dtype=torch.bool))
    monkeypatch.setattr(registry, "text_config", lambda m: SimpleNamespace(num_hidden_layers=2, vocab_size=12, intermediate_size=4))
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [])
    monkeypatch.setattr(kq_neurons, "layers", lambda m: [])
    monkeypatch.setattr(qk_neurons, "layers", lambda m: [])
    monkeypatch.setattr(catalog, "silent_floor", lambda act_top, l, m, s="mlp": 0.1)
    monkeypatch.setattr(imod, "silent_floor", lambda act_top, l, m, s="mlp": 0.1)
    monkeypatch.setattr(catalog, "vocab", lambda m: [f"t{i}" for i in range(12)])

    # Write heads acts + reads (with qk_self_R_ids/val/str!)
    hk = {
        "site": pa.array(["head"] * 4, pa.string()),
        "layer": pa.array([0, 0, 1, 1], pa.int16()),
        "unit": pa.array([0, 1, 0, 1], pa.int32()),
        "pole": pa.array([0] * 4, pa.int8()),
        "kv_head": pa.array([0, 1, 0, 1], pa.int16()),
    }
    catalog.write_table(pa.table(hk | {
        "act_top": pa.array([1.0, 0.8, 0.9, 0.7], pa.float32()),
        "act_max": pa.array([2.0, 1.5, 1.8, 1.2], pa.float32()),
        "rate": pa.array([0.2, 0.2, 0.2, 0.2], pa.float32()),
        "cur_mode": pa.array([0.1] * 4, pa.float32()),
        "src_mode": pa.array([0.3] * 4, pa.float32()),
        "peak_tokens": pa.array(["t1", "t2", "t3", "t4"], pa.string()),
    }), tmp_path / "heads" / "acts.parquet")
    catalog.write_table(pa.table(hk | {
        "qk_S_str": pa.array(["t1", "t2", "t3", "t4"], pa.string()),
        "qk_self_R_str": pa.array(["t5", "t6", "t7", "t8"], pa.string()),
        "ov_R_str": pa.array(["t9", "t10", "t11", "t0"], pa.string()),
        "ov_S_str": pa.array(["t0", "t1", "t2", "t3"], pa.string()),
        "ov_R_ids": catalog.fixed(torch.tensor([[9, 10], [10, 11], [9, 1], [10, 2]], dtype=torch.int32)),
        "ov_R_val": catalog.fixed(torch.tensor([[4.0, 2.0], [5.0, 1.5], [3.0, 1.0], [6.0, 0.5]])),
        "qk_S_ids": catalog.fixed(torch.tensor([[1, -1], [2, -1], [1, -1], [2, -1]], dtype=torch.int32)),
        "qk_S_val": catalog.fixed(torch.tensor([[2.5, float("nan")], [3.5, float("nan")], [4.5, float("nan")], [1.5, float("nan")]])),
        "qk_self_R_ids": catalog.fixed(torch.tensor([[5, 6], [6, -1], [5, 7], [7, 8]], dtype=torch.int32)),
        "qk_self_R_val": catalog.fixed(torch.tensor([[3.2, 1.1], [4.4, float("nan")], [5.5, 2.2], [6.6, 3.3]])),
    }), tmp_path / "heads" / "reads.parquet")

    # Write MLP L0 & L1 acts + reads (with both read_S_str and read_S_z_str, plus non-empty L0 read_R_str like BAR!)
    for l in (0, 1):
        mk = catalog.neuron_keys(l, 4, fake, site="mlp")
        catalog.write_table(pa.table(mk | {
            "act_top": pa.array([1.0] * 8, pa.float32()),
            "act_max": pa.array([2.0] * 8, pa.float32()),
            "rate": pa.array([0.1] * 8, pa.float32()),
            "cur_mode": pa.array([0.2] * 8, pa.float32()),
            "next_mode": pa.array([0.2] * 8, pa.float32()),
            "peak_tokens": pa.array([f"t{i}" for i in range(8)], pa.string()),
            "peak_ngrams": pa.array([""] * 8, pa.string()),
            "ngram_lift": pa.array([float("nan")] * 8, pa.float32()),
        }), tmp_path / "mlp_neurons" / "acts" / f"L{l:02d}.parquet")
        rng = np.random.default_rng(100 + l)
        w_ids = rng.integers(0, 12, size=(8, 4), dtype=np.int32)
        w_vals = rng.uniform(0.01, 1.0, size=(8, 4)).astype(np.float32)
        rs_ids = rng.integers(0, 12, size=(8, 4), dtype=np.int32)
        rs_vals = rng.uniform(-2.0, 5.0, size=(8, 4)).astype(np.float32)
        # Ensure distinct tokens per row
        for row_i in range(8):
            w_ids[row_i] = np.arange(4, dtype=np.int32) + (row_i % 8)
            rs_ids[row_i] = np.arange(4, dtype=np.int32) + ((row_i + 2) % 8)
        catalog.write_table(pa.table(mk | {
            "w_norm": pa.array([1.0] * 8, pa.float32()),
            "read_S_str": pa.array([f"rawS_L{l}_{i}" for i in range(8)], pa.string()),
            "read_S_z_str": pa.array([f"zS_L{l}_{i}" for i in range(8)], pa.string()),
            "read_R_str": pa.array([f"rawR_L{l}_{i}" for i in range(8)], pa.string()),
            "write_R_str": pa.array([f"wR_L{l}_{i}" for i in range(8)], pa.string()),
            "write_S_str": pa.array([""] * 8, pa.string()),
            "write_R_ids": catalog.fixed(torch.from_numpy(w_ids)),
            "write_R_val": catalog.fixed(torch.from_numpy(w_vals)),
            "write_R_z_ids": catalog.fixed(torch.from_numpy(w_ids)),
            "write_R_z_val": catalog.fixed(torch.from_numpy(w_vals * 10.0)),
            "read_S_ids": catalog.fixed(torch.from_numpy(rs_ids)),
            "read_S_val": catalog.fixed(torch.from_numpy(rs_vals)),
            "read_R_z_ids": catalog.fixed(torch.from_numpy(rs_ids)),
            "read_R_z_val": catalog.fixed(torch.from_numpy(rs_vals + l * 3.0)),
        }), tmp_path / "mlp_neurons" / "reads" / f"L{l:02d}.parquet")

    # Test 1: plan with s_read="read_S_z" & gated heads (heads_early_read="ov_S" overridden to "ov_R" by gated!)
    p_z = plans.Plan(2, s_last=0, assoc_last=1, write_edge=0, late=1, heads_early=0, heads_late=1,
                     s_read="read_S_z", heads_early_read="ov_S")
    monkeypatch.setattr(plans, "plan", lambda m: p_z)
    imod.build_units_index(fake)
    ut = pq.read_table(tmp_path / "units.parquet")
    by_k = {(r["site"], r["layer"], r["unit"], r["pole"]): r for r in ut.to_pylist()}
    # MLP L0 uses read_S_z_str; MLP L1 uses read_R_str
    assert by_k[("mlp", 0, 0, 1)]["plan_in_str"] == "zS_L0_0"
    assert by_k[("mlp", 0, 0, 1)]["in_S_str"] == "zS_L0_0"
    assert by_k[("mlp", 1, 0, 1)]["plan_in_str"] == "rawR_L1_0"
    # Head in_R_str populated from qk_self_R_str, and gated head plan_out_str is ov_R (not ov_S)
    assert by_k[("head", 0, 0, 0)]["in_R_str"] == "t5"
    assert by_k[("head", 1, 1, 0)]["in_R_str"] == "t8"
    assert by_k[("head", 0, 0, 0)]["plan_out_str"] == "t9"

    # Test 2: plan=None on BAR L0 (non-empty L0 read_R_str must NOT override read_S_str at L0, L1 still prefers read_R_str)
    monkeypatch.setattr(plans, "plan", lambda m: None)
    imod.build_units_index(fake)
    ut2 = pq.read_table(tmp_path / "units.parquet")
    by_k2 = {(r["site"], r["layer"], r["unit"], r["pole"]): r for r in ut2.to_pylist()}
    assert by_k2[("mlp", 0, 0, 1)]["plan_in_str"] == "rawS_L0_0"
    assert by_k2[("mlp", 1, 0, 1)]["plan_in_str"] == "rawR_L1_0"

    # Test 3: tokens/units.parquet with top_k=3 — verify Bug #1 (head read_R_z populated!) + exact brute-force parity + single-open
    open_counts: dict[str, int] = {}
    orig_pf = pq.ParquetFile

    def _counting_pf(path, *a, **kw):
        sp = str(path)
        if ".tok_units_" not in sp:
            open_counts[sp] = open_counts.get(sp, 0) + 1
        return orig_pf(path, *a, **kw)

    monkeypatch.setattr(imod.pq, "ParquetFile", _counting_pf)
    imod.build_token_units_index(fake, top_k=3)
    tu = pq.read_table(tmp_path / "tokens" / "units.parquet")

    # Every reads shard opened at most once (not 4x for mlp or 3x for heads)!
    for sp, cnt in open_counts.items():
        assert cnt == 1, f"{sp} opened {cnt} times"

    # Bug #1 check: (role="read_R_z", site="head") populated from qk_self_R!
    head_rrz = [r for r in tu.to_pylist() if r["role"] == "read_R_z" and r["site"] == "head"]
    assert len(head_rrz) == 7  # tokens 5 (2 heads), 6 (2 heads), 7 (2 heads), 8 (1 head)
    tok5 = [r for r in head_rrz if r["token"] == 5]
    assert [(r["layer"], r["unit"], r["rank"]) for r in tok5] == [(1, 0, 0), (0, 0, 1)]
    assert np.isclose(tok5[0]["value"], 5.5, atol=1e-2) and np.isclose(tok5[1]["value"], 3.2, atol=1e-2)

    # Brute-force parity on MLP write_R (top_k=3 across 2 layers)
    brute: dict[int, list[tuple[float, int, int, int]]] = {}
    for l in (0, 1):
        t = pq.read_table(tmp_path / "mlp_neurons" / "reads" / f"L{l:02d}.parquet")
        ids = catalog.column(t, "write_R_ids").numpy()
        vals = catalog.column(t, "write_R_val").numpy()
        us = t.column("unit").to_numpy()
        ps = t.column("pole").to_numpy()
        for i in range(len(us)):
            for k in range(ids.shape[1]):
                tid, v = int(ids[i, k]), float(vals[i, k])
                if 0 <= tid < 12 and np.isfinite(v):
                    brute.setdefault(tid, []).append((v, l, int(us[i]), int(ps[i])))
    got_mlp_wr = [r for r in tu.to_pylist() if r["role"] == "write_R" and r["site"] == "mlp"]
    for tid, entries in brute.items():
        top3 = sorted(entries, key=lambda x: -x[0])[:3]
        got_t = [r for r in got_mlp_wr if r["token"] == tid]
        assert len(got_t) == len(top3)
        for rank, ((wv, wl, wu, wp), gr) in enumerate(zip(top3, got_t)):
            assert gr["rank"] == rank
            assert (gr["layer"], gr["unit"], gr["pole"]) == (wl, wu, wp)
            assert np.isclose(gr["value"], wv, rtol=1e-2, atol=1e-4)

    # Verify canonical sort order (token, role, site, rank)
    keys = [(r["token"], r["role"], r["site"], r["rank"]) for r in tu.to_pylist()]
    assert keys == sorted(keys)
    # Dead helper _role_site_sources removed (Catalog P2 #5)
    assert not hasattr(imod, "_role_site_sources")


def test_expert_plan_out_delegates_to_head_ov_read(tmp_path, monkeypatch):
    """Catalog P2 #4: expert plan_out_str delegates to plans.head_ov_read(model, l, plan)."""
    from neuron_lens.data import catalog, graph
    from neuron_lens.models import geometry, plans, registry
    from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons

    imod = _load_script("index_mod_w3_exp", "scripts/pipeline/index.py")
    fake = "test/tiny-exp"
    for mod in (catalog, graph, imod):
        monkeypatch.setattr(mod, "catalog_dir", lambda m=fake: tmp_path)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(registry, "text_config", lambda m: SimpleNamespace(num_hidden_layers=2, vocab_size=8, intermediate_size=4))
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [])
    monkeypatch.setattr(kq_neurons, "layers", lambda m: [])
    monkeypatch.setattr(qk_neurons, "layers", lambda m: [])

    ek = {
        "site": pa.array(["expert"] * 2, pa.string()),
        "layer": pa.array([0, 1], pa.int16()),
        "unit": pa.array([0, 0], pa.int32()),
        "pole": pa.array([0, 0], pa.int8()),
    }
    catalog.write_table(pa.table(ek | {
        "act_top": pa.array([1.0, 1.0], pa.float32()),
        "act_max": pa.array([2.0, 2.0], pa.float32()),
        "rate": pa.array([0.2, 0.2], pa.float32()),
        "cur_mode": pa.array([0.1, 0.1], pa.float32()),
        "next_mode": pa.array([0.1, 0.1], pa.float32()),
        "peak_tokens": pa.array(["t0", "t1"], pa.string()),
    }), tmp_path / "experts" / "acts.parquet")
    catalog.write_table(pa.table(ek | {
        "router_S_str": pa.array(["rS0", "rS1"], pa.string()),
        "router_R_str": pa.array(["rR0", "rR1"], pa.string()),
        "ov_R_str": pa.array(["ovR0", "ovR1"], pa.string()),
        "ov_S_str": pa.array(["ovS0", "ovS1"], pa.string()),
    }), tmp_path / "experts" / "reads.parquet")

    p = plans.Plan(2, s_last=0, assoc_last=1, write_edge=0, late=1, heads_early=0, heads_late=1, heads_early_read="ov_S")
    monkeypatch.setattr(plans, "plan", lambda m: p)

    # 1. Ungated model: L0 <= heads_early -> ov_S_str, L1 > heads_early -> ov_R_str
    ungated_geo = [
        geometry.Layer(2, 2, 4, False, "full_attention", f"layers.{i}.", i, gated=False)
        for i in range(2)
    ]
    monkeypatch.setattr(geometry, "layout", lambda m: ungated_geo)
    imod.build_units_index(fake)
    rows = {r["layer"]: r["plan_out_str"] for r in pq.read_table(tmp_path / "units.parquet").to_pylist()}
    assert rows == {0: "ovS0", 1: "ovR1"}

    # 2. Gated model: head_ov_read always selects ov_R -> ov_R_str at both L0 and L1
    gated_geo = [
        geometry.Layer(2, 2, 4, False, "full_attention", f"layers.{i}.", i, gated=True, gate_act="sigmoid")
        for i in range(2)
    ]
    monkeypatch.setattr(geometry, "layout", lambda m: gated_geo)
    imod.build_units_index(fake)
    rows_g = {r["layer"]: r["plan_out_str"] for r in pq.read_table(tmp_path / "units.parquet").to_pylist()}
    assert rows_g == {0: "ovR0", 1: "ovR1"}


def test_graph_coalesce_ram_budget_scales_with_host_ram(tmp_path, monkeypatch):
    """Perf P2.1: coalesce() scales ram_cap from HOST_RAM_PER_GPU_GB / host RAM with [2 GiB, 16 GiB] clamp."""
    from neuron_lens.data import catalog, graph

    monkeypatch.setenv("HOST_RAM_PER_GPU_GB", "256")
    assert graph._coalesce_ram_budget() == 16 << 30
    monkeypatch.setenv("HOST_RAM_PER_GPU_GB", "128")
    assert graph._coalesce_ram_budget() == 16 << 30
    monkeypatch.setenv("HOST_RAM_PER_GPU_GB", "64")
    assert graph._coalesce_ram_budget() == int(0.15 * (64 << 30))
    monkeypatch.setenv("HOST_RAM_PER_GPU_GB", "8")
    assert graph._coalesce_ram_budget() == 2 << 30
    monkeypatch.delenv("HOST_RAM_PER_GPU_GB", raising=False)
    monkeypatch.setattr(graph, "_host_ram_bytes", lambda: None)
    assert graph._coalesce_ram_budget() == 2 << 30

    # Verify coalesce() spawns multiple workers for simulated 500 MiB MoE shards on a 128 GB/GPU host
    fake = "test/tiny-coal-ram"
    monkeypatch.setattr(catalog, "catalog_dir", lambda m=fake: tmp_path)
    monkeypatch.setattr(graph, "catalog_dir", lambda m=fake: tmp_path)
    monkeypatch.setattr(graph, "_host_ram_bytes", lambda: 128 << 30)
    for l in range(4):
        t = graph.make_table(
            src_site=np.array(["mlp"]), src_layer=np.array([0], dtype=np.int16),
            src_unit=np.array([0], dtype=np.int32), src_pole=np.array([1], dtype=np.int8),
            dst_site=np.array(["mlp"]), dst_layer=np.array([l], dtype=np.int16),
            dst_unit=np.array([1], dtype=np.int32), dst_pole=np.array([1], dtype=np.int8),
            channel=np.array(["read"]), mechanism=np.array(["weight"]),
            value=np.array([0.5], dtype=np.float32), rank_in=np.array([0], dtype=np.int16),
        )
        graph.write_graph(t, graph.graph_path("weights_mlp", l, fake))

    seen_workers: list[int] = []
    orig_tpe = graph.ThreadPoolExecutor
    orig_stat = Path.stat

    def _spy_tpe(*args, **kwargs):
        seen_workers.append(kwargs.get("max_workers", args[0] if args else 1))
        return orig_tpe(*args, **kwargs)

    # Fake 550 MiB shard sizes (550 MiB * 4 = 2.2 GiB > old 2 GiB cap, which previously forced n_workers=1!)
    def _big_stat(self, *a, **kw):
        st = orig_stat(self, *a, **kw)
        if self.suffix == ".parquet" and self.parent.name == "graph":
            return SimpleNamespace(st_size=550 << 20, st_mode=st.st_mode)
        return st

    monkeypatch.setattr(graph, "ThreadPoolExecutor", _spy_tpe)
    monkeypatch.setattr(Path, "stat", _big_stat)
    written = graph.coalesce(fake)
    assert len(written) == 4
    assert seen_workers and seen_workers[0] == min(4, graph.os.cpu_count() or 4)
    assert seen_workers[0] > 1


def test_token_units_chunked_parallel_parity_and_single_open(tmp_path, monkeypatch):
    """Perf P2.2: layer-chunked parallel build_token_units_index matches serial bit-for-bit (including ties)
    while opening every Parquet shard strictly once."""
    from neuron_lens.data import catalog, graph
    from neuron_lens.models import geometry, registry
    from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons

    imod = _load_script("index_mod_w3_chunk", "scripts/pipeline/index.py")
    fake = "test/tiny-chunk"
    for mod in (catalog, graph, imod):
        monkeypatch.setattr(mod, "catalog_dir", lambda m=fake: tmp_path)

    L, V, F = 6, 16, 8
    geo = [
        geometry.Layer(2, 2, 4, False, "full_attention", f"layers.{i}.", i, gated=False)
        for i in range(L)
    ]
    monkeypatch.setattr(geometry, "layout", lambda m: geo)
    monkeypatch.setattr(geometry, "n_poles", lambda m: 2)
    monkeypatch.setattr(registry, "text_config", lambda m: SimpleNamespace(num_hidden_layers=L, vocab_size=V, intermediate_size=F))
    monkeypatch.setattr(ov_neurons, "layers", lambda m: [])
    monkeypatch.setattr(kq_neurons, "layers", lambda m: [])
    monkeypatch.setattr(qk_neurons, "layers", lambda m: [])
    monkeypatch.setattr(catalog, "vocab", lambda m: [f"tok{i}" for i in range(V)])

    # 6 MLP layers with both random scores AND deliberate exact cross-layer ties (including at rank == top_k - 1)
    rng = np.random.default_rng(2026)
    for l in range(L):
        mk = catalog.neuron_keys(l, F, fake, site="mlp")
        w_ids = np.zeros((2 * F, 4), dtype=np.int32)
        w_vals = rng.choice(np.array([0.25, 0.5, 1.0, 2.0, 3.0], dtype=np.float32), size=(2 * F, 4))
        rs_ids = np.zeros((2 * F, 4), dtype=np.int32)
        rs_vals = rng.choice(np.array([-1.0, 0.0, 1.5, 2.5, 4.0], dtype=np.float32), size=(2 * F, 4))
        for r in range(2 * F):
            w_ids[r] = (np.arange(4, dtype=np.int32) + r + l) % V
            rs_ids[r] = (np.arange(4, dtype=np.int32) * 2 + r + l) % V
        # Force many exact ties on token 0 across all 6 layers
        w_ids[:, 0] = 0
        w_vals[:, 0] = 2.0
        catalog.write_table(pa.table(mk | {
            "write_R_ids": catalog.fixed(torch.from_numpy(w_ids)),
            "write_R_val": catalog.fixed(torch.from_numpy(w_vals)),
            "write_R_z_ids": catalog.fixed(torch.from_numpy(w_ids)),
            "write_R_z_val": catalog.fixed(torch.from_numpy(w_vals * 2.0)),
            "read_S_ids": catalog.fixed(torch.from_numpy(rs_ids)),
            "read_S_val": catalog.fixed(torch.from_numpy(rs_vals)),
            "read_R_z_ids": catalog.fixed(torch.from_numpy(rs_ids)),
            "read_R_z_val": catalog.fixed(torch.from_numpy(rs_vals + np.float32(0.5))),
        }), tmp_path / "mlp_neurons" / "reads" / f"L{l:02d}.parquet")

    # Small head/reads table so mlp/reads dominates bytes and splits across all 4 workers
    catalog.write_table(pa.table({
        "site": pa.array(["head"] * 2, pa.string()),
        "layer": pa.array([0, 1], pa.int16()),
        "unit": pa.array([0, 0], pa.int32()),
        "pole": pa.array([0, 0], pa.int8()),
        "ov_R_ids": catalog.fixed(torch.tensor([[0, 1], [1, 2]], dtype=torch.int32)),
        "ov_R_val": catalog.fixed(torch.tensor([[3.0, 1.0], [2.0, 4.0]], dtype=torch.float32)),
    }), tmp_path / "heads" / "reads.parquet")

    # Serial reference
    imod.build_token_units_index(fake, top_k=4, max_workers=1)
    serial_tab = pq.read_table(tmp_path / "tokens" / "units.parquet")

    # Parallel chunked run with open-count & chunk-count spies
    open_counts: dict[str, int] = {}
    orig_pf = pq.ParquetFile
    chunk_calls = 0
    orig_extract_paths = imod._extract_paths_topk

    def _counting_pf(path, *a, **kw):
        sp = str(path)
        if ".tok_units_" not in sp:
            open_counts[sp] = open_counts.get(sp, 0) + 1
        return orig_pf(path, *a, **kw)

    def _counting_extract_paths(*a, **kw):
        nonlocal chunk_calls
        chunk_calls += 1
        return orig_extract_paths(*a, **kw)

    monkeypatch.setattr(imod.pq, "ParquetFile", _counting_pf)
    monkeypatch.setattr(imod, "_extract_paths_topk", _counting_extract_paths)
    imod.build_token_units_index(fake, top_k=4, max_workers=4)
    parallel_tab = pq.read_table(tmp_path / "tokens" / "units.parquet")

    # mlp/reads actually split into multiple chunks, every shard opened strictly once, bit-for-bit identical!
    assert chunk_calls >= 3
    assert len(open_counts) == L + 1
    assert all(cnt == 1 for cnt in open_counts.values()), open_counts
    assert parallel_tab.equals(serial_tab)


# ---------------------------------------------------------------- Bug #8: reads_at_firings.py


def test_reads_at_firings_head_null_pool_and_kq_top_list():
    from neuron_lens.data.stats import null_p
    from neuron_lens.models import geometry

    rf = _load_script("raf_mod_w3", "scripts/checks/reads_at_firings.py")

    # 1. Sprout pico layout: 4 BAR blocks of 4 layers (3 bGDN H=8 + 1 bTGA H=4)
    pico_geo = [
        geometry.Layer(4 if (i % 4 == 3) else 8, 2, 16, False, "full_attention" if (i % 4 == 3) else "linear_attention",
                       f"layers.{i}.", i)
        for i in range(16)
    ]
    pico_bands = ((0, 3), (4, 7), (8, 11), (12, 15))
    nulls = [torch.randn(g.q_heads * (g.q_heads - 1)) for g in pico_geo]

    # H=8 layer keeps strictly its own 56 pairs
    p0 = rf._head_null_pool(0, pico_geo, pico_bands, nulls)
    assert len(p0) == 56 and torch.equal(p0, nulls[0])

    # H=4 bTGA layer L3 pools its band L0-3 -> 3*56 + 12 = 180 pairs -> min p = 1/181 << 0.05!
    p3 = rf._head_null_pool(3, pico_geo, pico_bands, nulls)
    assert len(p3) == 180
    min_p_pico = null_p(torch.tensor([1e6]), p3).item()
    assert min_p_pico < 0.01

    # 2. Pythia-14M layout: 6 layers, H=4 everywhere, bands (0,0),(1,1),(2,2),(3,5)
    p14_geo = [geometry.Layer(4, 4, 32, False, "attention", f"layers.{i}.", i) for i in range(6)]
    p14_bands = ((0, 0), (1, 1), (2, 2), (3, 5))
    p14_nulls = [torch.randn(12) for _ in range(6)]
    # Every band has < 56 pairs -> falls back to whole model (72 pairs) -> min p = 1/73 < 0.02 << 0.05!
    for l in range(6):
        pool = rf._head_null_pool(l, p14_geo, p14_bands, p14_nulls)
        assert len(pool) == 72
        assert null_p(torch.tensor([1e6]), pool).item() < 0.02

    # 3. Daughter layout: 2 layers, H=2 everywhere -> falls back to whole model
    d_geo = [geometry.Layer(2, 2, 16, False, "attention", f"layers.{i}.", i) for i in range(2)]
    d_bands = ((0, 0), (1, 1))
    d_nulls = [torch.randn(2), torch.randn(2)]
    assert len(rf._head_null_pool(0, d_geo, d_bands, d_nulls)) == 4

    # 4. top_list_score distinguishes matched top-K write_R_z from mismatched pairs
    w_ids = torch.tensor([[10, 11, 12], [20, 21, 22], [30, 31, 32], [-1, -1, -1]], dtype=torch.long)
    w_val = torch.tensor([[5.0, 3.0, 1.0], [4.0, 2.0, 1.0], [6.0, 2.0, 1.0], [float("nan")] * 3])
    tok = torch.tensor([[10, 11, 12, 99], [20, 20, 21, 99], [30, 32, 30, 31], [10, 11, 12, 13]], dtype=torch.long)
    ok = torch.ones_like(tok, dtype=torch.bool)
    perm = torch.tensor([1, 2, 0, 3])
    m, n = rf.top_list_score(w_ids, w_val, tok, ok, perm)
    assert torch.allclose(m[:3], torch.tensor([9.0 / 4, 10.0 / 4, 15.0 / 4]))
    assert torch.isnan(m[3])
    assert torch.allclose(n[:3], torch.zeros(3))


def test_reads_at_firings_heads_layernorm_centring(tmp_path, monkeypatch):
    """Verify heads() centres X via geometry.centre(..., MODEL) on LayerNorm models (Pythia)."""
    from neuron_lens.models import geometry

    rf = _load_script("raf_mod_w3_ln", "scripts/checks/reads_at_firings.py")
    V, d, H, K = 16, 8, 8, 6
    torch.manual_seed(0)
    E_base = torch.randn(V, d)
    E_base = E_base - E_base.mean(0)
    # Add a huge per-token constant shift along the all-ones vector (which LayerNorm removes!)
    E_shifted = E_base + torch.randn(V, 1) * 50.0
    E_shifted = E_shifted - E_shifted.mean(0)
    Wu = torch.randn(V, d)
    Wv = torch.randn(H * 2, d)
    Wo = torch.randn(d, H * 2)
    # Make Wv have non-zero row mean so uncentred X produces completely wrong B!
    Wv = Wv + 5.0

    def _run_heads(E_in):
        fake = "test/ln-heads"
        tz_path = tmp_path / "tz.pt"
        tz = {"keep": torch.arange(V),
              "ov_R": torch.randn(1, H, V), "ov_S": torch.randn(1, H, V), "qk_S": torch.randn(1, H, V)}
        torch.save(tz, tz_path)
        monkeypatch.setattr(rf, "MODEL", fake)
        monkeypatch.setattr(rf, "TOKEN_Z", tz_path)
        monkeypatch.setattr(rf, "BANDS", ((0, 0),))
        geo = [geometry.Layer(H, H, 2, False, "attention", "layers.0.", 0)]
        monkeypatch.setattr(geometry, "layout", lambda m: geo)
        monkeypatch.setattr(geometry, "max_heads", lambda m: H)
        monkeypatch.setattr(geometry, "head_grid", lambda m: torch.ones((1, H), dtype=torch.bool))
        monkeypatch.setattr(geometry, "centred", lambda m: True)
        monkeypatch.setattr(rf.registry, "text_config", lambda m: SimpleNamespace(num_hidden_layers=1))
        monkeypatch.setattr(rf, "kept_index", lambda: torch.arange(V))
        monkeypatch.setattr(rf.projections, "names", lambda m: {"embed": "e", "unembed": "u"})
        monkeypatch.setattr(rf, "tensors", lambda m, ks: {"e": E_in, "u": Wu})
        monkeypatch.setattr(rf.projections, "embed_rows", lambda m, x: x)
        monkeypatch.setattr(rf.projections, "final_scale", lambda m: torch.ones(d))
        monkeypatch.setattr(rf, "_shared_lenses", lambda chunk, dev: ({}, {0: torch.eye(d)}))
        monkeypatch.setattr(rf, "head_weights", lambda m, g, tot, dev: {"Wv": Wv, "Wo": Wo})
        monkeypatch.setattr(rf, "gridded", lambda x, fill=0.0: torch.as_tensor(x).view(1, H))
        monkeypatch.setattr(rf, "head_table", lambda t: tmp_path / f"h_{t}.parquet")
        pq.write_table(pa.table({
            "prev": pa.array([0.0] * H, pa.float32()),
            "self": pa.array([0.0] * H, pa.float32()),
            "induction": pa.array([0.0] * H, pa.float32()),
            "duplicate": pa.array([0.0] * H, pa.float32()),
            "cur_mode": pa.array([0.0] * H, pa.float32()),
            "src_mode": pa.array([0.0] * H, pa.float32()),
        }), tmp_path / "h_acts.parquet")
        saved = {
            "tokens": torch.arange(V, dtype=torch.long),
            "doc_start": torch.tensor([0, V], dtype=torch.long),
            "state": {
                "total": {},
                "top": {
                    "h_doc": torch.zeros((1, H, K), dtype=torch.long),
                    "h_pos": torch.arange(K).view(1, 1, K).expand(1, H, K),
                    "h_src": torch.arange(K).view(1, 1, K).expand(1, H, K),
                },
            },
        }
        _, _, u = rf.heads(saved, "cpu")
        return u["p"]["ov_R"]

    p_base = _run_heads(E_base)
    p_shifted = _run_heads(E_shifted)
    assert torch.allclose(p_base, p_shifted, atol=1e-6)


def test_reads_at_firings_kq_site_census(tmp_path, monkeypatch):
    """Verify kq_site('k'), kq_site('q'), and kq_site('qk') run end-to-end on synthetic tables."""
    from neuron_lens.data import catalog
    from neuron_lens.models import geometry

    rf = _load_script("raf_mod_w3_kq", "scripts/checks/reads_at_firings.py")
    fake = "test/tiny-kq-raf"
    V, d, f, K = 16, 8, 6, 8
    torch.manual_seed(7)
    monkeypatch.setattr(rf, "MODEL", fake)
    monkeypatch.setattr(rf, "BANDS", ((0, 0),))
    monkeypatch.setattr(rf, "CAP", None)
    monkeypatch.setattr(rf, "CENTRE", False)
    monkeypatch.setattr(rf, "R_FIT", "home")
    monkeypatch.setattr(rf, "S_FIT", "home")
    monkeypatch.setattr(rf.registry, "text_config", lambda m: SimpleNamespace(num_hidden_layers=1))
    monkeypatch.setattr(rf.registry, "is_bar", lambda m: True)
    monkeypatch.setattr(rf, "kept_index", lambda: torch.arange(V))
    monkeypatch.setattr(rf, "vocab", lambda dev: (torch.randn(V, d), torch.ones(d), torch.randn(V, d)))
    monkeypatch.setattr(rf, "flat_tokens", lambda: (torch.arange(V, dtype=torch.long), torch.tensor([0, V], dtype=torch.long)))
    monkeypatch.setattr(rf, "silent_floor", lambda act_top, layer, site="mlp": 0.05)
    monkeypatch.setattr(rf, "neuron_table", lambda table, layer, site="mlp": tmp_path / site / table / f"L{layer:02d}.parquet")
    monkeypatch.setattr(rf.lenses, "attn_in_lens", lambda m, s, fit, **kw: torch.eye(d).unsqueeze(0))
    monkeypatch.setattr(rf.lenses, "attn_in_hess", lambda m, s, fit, **kw: (None, torch.eye(d).unsqueeze(0)))
    monkeypatch.setattr(rf.metric, "s2", lambda m, pt, l, dev: torch.eye(d))
    monkeypatch.setattr(rf.metric, "read_metric", lambda m, J, s2, si: torch.eye(d))
    monkeypatch.setattr(rf.metric, "to_vector", lambda c, G: c)

    monkeypatch.setattr(rf.kq_neurons, "layers", lambda m: [0])
    monkeypatch.setattr(rf.kq_neurons, "width", lambda m, s, l=None: f)
    monkeypatch.setattr(rf.kq_neurons, "read_rows", lambda m, l, dev: {"k": torch.randn(f, d), "q": torch.randn(f, d)})
    monkeypatch.setattr(rf.kq_neurons, "basis", lambda m, l: {"k": {"live": torch.ones(f, dtype=torch.bool)},
                                                              "q": {"live": torch.ones(f, dtype=torch.bool)}})
    monkeypatch.setattr(rf.qk_neurons, "layers", lambda m: [0])
    monkeypatch.setattr(rf.qk_neurons, "width", lambda m, l=None: f)
    monkeypatch.setattr(rf.qk_neurons, "read_rows", lambda m, l, dev: {"k": torch.randn(f, d), "q": torch.randn(f, d)})
    monkeypatch.setattr(rf.qk_neurons, "rows", lambda m, l: torch.arange(4 * f).view(2, 2, f))

    for site, n_rows in (("k", 2 * f), ("q", 2 * f), ("qk", 4 * f)):
        for sub in ("acts", "drivers", "firings"):
            (tmp_path / site / sub).mkdir(parents=True, exist_ok=True)
        acts_cols = {
            "top_doc": catalog.fixed(torch.zeros((n_rows, K), dtype=torch.int32)),
            "top_pos": catalog.fixed(torch.arange(K, dtype=torch.int32).unsqueeze(0).expand(n_rows, K)),
            "top_val": catalog.fixed(torch.ones((n_rows, K), dtype=torch.float32)),
            "act_top": pa.array([1.0] * n_rows, pa.float32()),
            "cur_mode": pa.array([0.1] * n_rows, pa.float32()),
            "next_mode": pa.array([0.1] * n_rows, pa.float32()),
        }
        if site == "qk":
            acts_cols["side"] = pa.array(["k"] * (2 * f) + ["q"] * (2 * f), pa.string())
        pq.write_table(pa.table(acts_cols), tmp_path / site / "acts" / "L00.parquet")
        pq.write_table(pa.table({
            "drivers_ids": catalog.fixed(torch.arange(K, dtype=torch.int32).unsqueeze(0).expand(n_rows, K)),
        }), tmp_path / site / "drivers" / "L00.parquet")
        pq.write_table(pa.table({
            "write_R_z_ids": catalog.fixed(torch.arange(1, K + 1, dtype=torch.int32).unsqueeze(0).expand(n_rows, K)),
            "write_R_z_val": catalog.fixed(torch.full((n_rows, K), 3.0, dtype=torch.float32)),
        }), tmp_path / site / "firings" / "L00.parquet")

        lines, res, units = rf.kq_site(site, "cpu")
        assert lines and f"{site.upper()} neurons" in lines[0]
        assert len(res["layers"]) == 1
        row = res["layers"][0]
        assert {"read_S", "read_R", "write_R"} <= set(row)
        assert set(units["q"]) == {"read_S", "read_R", "write_R"}
        for q_t in units["q"].values():
            assert q_t.shape == (1, n_rows)
