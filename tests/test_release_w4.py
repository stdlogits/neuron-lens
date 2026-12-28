"""Unit tests for Release-W4: publish.py correctness, HF lens/catalog cards, labels.py K/Q support, and docs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.release import catalog_card, facts, lens_card, publish  # noqa: E402


# ---------------------------------------------------------------- fixtures / builders

def _sprout_records() -> dict[str, dict]:
    """Synthetic v4.0 release records for all four Sprout 1.1 models."""
    specs = [
        ("stdlogits/sprout-1.1-btga-bgdn-pico", "sprout-1.1-btga-bgdn-pico", 768, 2048, 12, False),
        ("stdlogits/sprout-1.1-btga-bgdn-nano", "sprout-1.1-btga-bgdn-nano", 1152, 3072, 18, False),
        ("stdlogits/sprout-1.1-btga-bgdn-micro", "sprout-1.1-btga-bgdn-micro", 1536, 4096, 24, False),
        ("stdlogits/sprout-1.1-tga-micro", "sprout-1.1-tga-micro", 1536, 4096, 24, True),
    ]
    out: dict[str, dict] = {}
    for model, stem, d, mlp_w, heads, has_qk in specs:
        cfgs = [
            ["units", f"{stem}/units.parquet", "units index", 100000],
            ["graph", f"{stem}/graph/L*.parquet", "circuit graph", 500000],
            ["layers", f"{stem}/layers.parquet", "layer table", 16],
            ["docs", f"{stem}/docs.parquet", "docs", 64000],
            ["mlp-neurons-acts", f"{stem}/mlp_neurons/acts/*.parquet", "mlp acts", 2 * 16 * mlp_w],
            ["mlp-neurons-reads", f"{stem}/mlp_neurons/reads/*.parquet", "mlp reads", 2 * 16 * mlp_w],
            ["ov-neurons-acts", f"{stem}/ov_neurons/acts/*.parquet", "ov acts", 2 * 16 * d],
            ["ov-neurons-reads", f"{stem}/ov_neurons/reads/*.parquet", "ov reads", 2 * 16 * d],
            ["k-neurons-acts", f"{stem}/k_neurons/acts/*.parquet", "k acts", 2 * (4 if has_qk else 16) * (d // 2)],
            ["k-neurons-reads", f"{stem}/k_neurons/reads/*.parquet", "k reads", 2 * (4 if has_qk else 16) * (d // 2)],
            ["q-neurons-acts", f"{stem}/q_neurons/acts/*.parquet", "q acts", 2 * (4 if has_qk else 16) * d],
            ["q-neurons-reads", f"{stem}/q_neurons/reads/*.parquet", "q reads", 2 * (4 if has_qk else 16) * d],
            ["heads-acts", f"{stem}/heads/acts.parquet", "head acts", 16 * heads],
            ["heads-reads", f"{stem}/heads/reads.parquet", "head reads", 16 * heads],
            ["tokens-reads", f"{stem}/tokens/reads.parquet", "token reads", 32000],
            ["tokens-units", f"{stem}/tokens/units.parquet", "token units", 320000],
        ]
        if has_qk:
            cfgs.append(["qk-neurons-acts", f"{stem}/qk_neurons/acts/*.parquet", "qk acts", 4 * 12 * (d // 2)])
            cfgs.append(["qk-neurons-reads", f"{stem}/qk_neurons/reads/*.parquet", "qk reads", 4 * 12 * (d // 2)])
        out[model] = {
            "model": model,
            "dir": stem,
            "layers": 16,
            "d_model": d,
            "mlp_neurons": mlp_w,
            "heads": heads,
            "lenses": {
                "text": {
                    "corpus": "HuggingFaceFW/dclm_100BT-shuffled",
                    "revision": "deadbeef1234",
                    "rows_sha": "0123456789abcdef",
                    "t_max": 384,
                    "seq_lens": [128, 256, 384],
                    "R_docs": 512,
                    "R": "0.01-0.05",
                    "R_mid": "0.01-0.06",
                    "R_in": "0.02-0.07",
                    "R_attn": "0.01-0.04",
                    "HR_out": "0.03-0.08",
                    "HR_mid": "0.04-0.09",
                    "HR_in": "0.05-0.10",
                    "HR_attn": "0.03-0.07",
                    "R_target": 15,
                    "S_docs": 512,
                    "S_mid": "0.01-0.05",
                    "S_out": "0.01-0.06",
                    "HS_mid": "0.04-0.11",
                    "HS_out": "0.05-0.12",
                }
            },
            "scale": {"docs": 512, "split": "0.01-0.02"},
            "configs": cfgs,
            "docs": 64000,
            "positions": 15000000,
            "kept": 32000,
            "held": {"lenses": True, "catalog": True},
        }
    return out


# ---------------------------------------------------------------- 1. Sprout 1.1 & family card rendering

def test_sprout_catalog_card_bar_prose_and_kq():
    f = _sprout_records()
    card = catalog_card.catalog_card("sprout-1.1", f, "abc1234567", "2026-12-28")

    # K/Q, OV, QK sections all documented
    assert "## OV neurons" in card
    assert "## QK neurons" in card
    assert "## K and Q neurons" in card
    assert "k_neurons" in card and "q_neurons" in card
    assert "all 16 layers" in card

    # BAR particulars covering pico/nano/micro ladder and btga-bgdn-micro vs tga-micro
    assert "## The Sprout 1.1 ladder and variants" in card
    assert "d = 768" in card and "d = 1152" in card and "d = 1536" in card
    assert "btga-bgdn-micro" in card and "tga-micro" in card

    # Zero stale non-BAR claims
    assert "empty at L0" not in card
    assert "silu(z)" not in card
    assert "sigmoid(z)" in card
    assert "R_in[0]" in card

    # Heads BAR I/O prose
    assert "R_in[L]" in card and "R_attn[L]" in card
    assert "attn_router" in card

    # Tokens target is final readout (n - 1), not penultimate
    tok_sec = card.split("## Tokens", 1)[1].split("## Plain files", 1)[0]
    assert "readout_router" in tok_sec
    assert "n − 1" in tok_sec
    assert "penultimate" not in tok_sec

    # MLP write_R does not claim penultimate logit lens on BAR
    mlp_sec = card.split("## MLP neurons", 1)[1].split("## Catalog index", 1)[0]
    assert "penultimate" not in mlp_sec


def test_sprout_lens_card_bar_table_and_loading():
    f = _sprout_records()
    card = lens_card.lens_card("sprout-1.1", f, "2026-12-28")

    # Models table surfaces R_in/R_attn and HR_*/HS_*
    assert "R-lens (out, mid, in, attn)" in card
    assert "R-Hessian (out, mid, in, attn)" in card
    assert "S-Hessian (mid, out)" in card
    assert "0.02-0.07" in card  # R_in
    assert "0.01-0.04" in card  # R_attn
    assert "0.05-0.10" in card  # HR_in
    assert "0.05-0.12" in card  # HS_out

    # s-lens/out.pt description updated for BAR
    assert "post-`attn_router`" in card
    assert "`readout_router`'s output at `L = n − 1`" in card

    # Loading snippet includes canonical Hessians and BAR in.pt / attn.pt
    loading = card.split("## Loading", 1)[1].split("## Notes", 1)[0]
    assert "r-lens/hess.pt" in loading
    assert "s-lens/hess.pt" in loading
    assert "r-lens/in.pt" in loading
    assert "r-lens/attn.pt" in loading

    # No silu(z) on Sprout 1.1 lens card
    assert "silu(z)" not in card


def test_deltanet_and_non_deltanet_kq_and_synthetic_ov_cards():
    # Olmo Hybrid with synthetic ICA OV (more OV rows than gated DeltaNet layers alone) and K/Q neurons
    m_oh = "allenai/Olmo-Hybrid-7B"
    f_oh = {
        m_oh: {
            "model": m_oh,
            "dir": "olmo-hybrid-7b",
            "layers": 32,
            "d_model": 3840,
            "mlp_neurons": 11008,
            "heads": 30,
            "lenses": {"text": {"R_docs": 512, "R": "0.01-0.05", "R_mid": "0.01-0.05", "R_target": 30,
                                "S_docs": 512, "S_mid": "0.01-0.05", "S_out": "0.01-0.05",
                                "HR_out": "0.02-0.06", "HR_mid": "0.02-0.07", "HS_mid": "0.03-0.08", "HS_out": "0.03-0.09"}},
            "scale": {"docs": 512, "split": "0.01-0.01"},
            "configs": [
                ["units", "olmo-hybrid-7b/units.parquet", "units", 1000],
                ["mlp-neurons-acts", "olmo-hybrid-7b/mlp_neurons/acts/*.parquet", "mlp", 704512],
                ["ov-neurons-acts", "olmo-hybrid-7b/ov_neurons/acts/*.parquet", "ov", 400000],  # > 276480 gated-only
                ["qk-neurons-acts", "olmo-hybrid-7b/qk_neurons/acts/*.parquet", "qk", 276480],
                ["k-neurons-acts", "olmo-hybrid-7b/k_neurons/acts/*.parquet", "k", 61440],
                ["q-neurons-acts", "olmo-hybrid-7b/q_neurons/acts/*.parquet", "q", 61440],
                ["heads-acts", "olmo-hybrid-7b/heads/acts.parquet", "heads", 960],
                ["tokens-reads", "olmo-hybrid-7b/tokens/reads.parquet", "tokens", 84443],
            ],
            "docs": 64000,
            "positions": 15000000,
            "kept": 84443,
            "held": {"lenses": True, "catalog": True},
        }
    }
    oh_card = catalog_card.catalog_card("olmo-hybrid", f_oh, "abc1234567", "2026-12-28")
    assert "## OV neurons" in oh_card
    assert "## QK neurons" in oh_card
    assert "## K and Q neurons" in oh_card
    assert "ov-basis.pt" in oh_card
    assert "kq-basis.pt" in oh_card
    assert "synthetic ICA" in oh_card.split("## The lenses", 1)[0]

    # Non-DELTANET (Qwen3) with synthetic OV and K/Q neurons
    m_q3 = "Qwen/Qwen3-0.6B"
    f_q3 = {
        m_q3: {
            "model": m_q3,
            "dir": "qwen3-0.6b",
            "layers": 28,
            "d_model": 1024,
            "mlp_neurons": 3072,
            "heads": 16,
            "lenses": {"text": {"R_docs": 512, "R": "0.01-0.05", "R_mid": "0.01-0.05", "R_target": 26,
                                "S_docs": 512, "S_mid": "0.01-0.05", "S_out": "0.01-0.05",
                                "HR_out": "0.02-0.06", "HR_mid": "0.02-0.07", "HS_mid": "0.03-0.08", "HS_out": "0.03-0.09"}},
            "scale": {"docs": 512, "split": "0.01-0.01"},
            "configs": [
                ["units", "qwen3-0.6b/units.parquet", "units", 1000],
                ["mlp-neurons-acts", "qwen3-0.6b/mlp_neurons/acts/*.parquet", "mlp", 172032],
                ["ov-neurons-acts", "qwen3-0.6b/ov_neurons/acts/*.parquet", "ov", 114688],
                ["k-neurons-acts", "qwen3-0.6b/k_neurons/acts/*.parquet", "k", 57344],
                ["q-neurons-acts", "qwen3-0.6b/q_neurons/acts/*.parquet", "q", 114688],
                ["heads-acts", "qwen3-0.6b/heads/acts.parquet", "heads", 448],
                ["tokens-reads", "qwen3-0.6b/tokens/reads.parquet", "tokens", 50000],
            ],
            "docs": 64000,
            "positions": 15000000,
            "kept": 50000,
            "held": {"lenses": True, "catalog": True},
        }
    }
    q3_card = catalog_card.catalog_card("qwen3", f_q3, "abc1234567", "2026-12-28")
    assert "## Synthetic OV neurons" in q3_card
    assert "## K and Q neurons" in q3_card
    assert "synthetic OV neurons" in q3_card.split("## The lenses", 1)[0]
    assert "synthetic K and Q neurons" in q3_card.split("## The lenses", 1)[0]
    # Non-BAR lens card surfaces Hessians without R_in/R_attn
    q3_lens = lens_card.lens_card("qwen3", f_q3, "2026-12-28")
    assert "R-Hessian (out, mid)" in q3_lens
    assert "S-Hessian (mid, out)" in q3_lens
    assert "r-lens/hess.pt" in q3_lens and "s-lens/hess.pt" in q3_lens
    assert "r-lens/in.pt" not in q3_lens

    # Daughter tokens-reads ends at final layer (n - 1), not penultimate
    f_d = facts.family_facts("daughter")
    if f_d:
        d_card = catalog_card.catalog_card("daughter", f_d, "abc1234567", "2026-12-28")
        tok_d = d_card.split("## Tokens", 1)[1].split("## Plain files", 1)[0]
        assert "n − 1" in tok_d
        assert "penultimate" not in tok_d


# ---------------------------------------------------------------- 2. publish.py P1 & P2 fixes

def test_publish_dry_run_does_not_mutate_summary_and_reports_lens_diff(tmp_path, monkeypatch):
    model = "stdlogits/sprout-1.1-btga-bgdn-pico"
    stem = "sprout-1.1-btga-bgdn-pico"
    summary_dir = tmp_path / "summary"
    summary_dir.mkdir()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rec_path = summary_dir / f"release_{stem}.json"
    original = _sprout_records()[model]
    original_text = json.dumps(original, indent=1) + "\n"
    rec_path.write_text(original_text)

    # Patch publish & facts directories so nothing touches the real repo
    monkeypatch.setattr(publish, "SUMMARY", summary_dir)
    monkeypatch.setattr(facts, "SUMMARY", summary_dir)
    monkeypatch.setattr(publish, "DATA", data_dir)
    monkeypatch.setattr(publish, "MODEL", model)

    # Mock write_lenses and write_cov to create staged files
    def fake_write_lenses(m, out: Path, sides=("r", "s"), *, carry_media=True):
        (out / "r-lens").mkdir(parents=True, exist_ok=True)
        (out / "r-lens" / "lens.pt").write_bytes(b"r-lens-data")
        (out / "s-lens").mkdir(parents=True, exist_ok=True)
        (out / "s-lens" / "mid.pt").write_bytes(b"s-lens-data")
        return {"text": {"R_docs": 999, "R": "0.09-0.09", "R_mid": "0.09-0.09", "S_docs": 999, "S_mid": "0.09-0.09", "S_out": "0.09-0.09"}}

    def fake_write_cov(m, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        (out / "cov.pt").write_bytes(b"cov-data")
        return {"docs": 999, "split": "0.09-0.09"}

    monkeypatch.setattr(publish, "write_lenses", fake_write_lenses)
    monkeypatch.setattr(publish, "write_cov", fake_write_cov)
    monkeypatch.setattr(publish, "write_kq_basis", lambda m, out: False)
    monkeypatch.setattr(publish, "write_ov_basis", lambda m, out: False)

    # Capture remote_changes calls
    remote_calls = []

    def fake_remote_changes(repo, repo_type, built, stale, root, st, branch):
        remote_calls.append((repo, repo_type, list(built), list(stale)))

    monkeypatch.setattr(publish, "remote_changes", fake_remote_changes)
    monkeypatch.setattr(sys, "argv", ["publish.py", "--parts", "lenses", "--dry-run"])

    publish.main()

    # 1. release_<model>.json on disk MUST NOT be mutated by --dry-run!
    assert rec_path.read_text() == original_text

    # 2. Rendered lens card reflects the in-memory updated stats (0.09-0.09), not stale disk stats
    card_path = data_dir / "release" / "sprout-1.1" / "lenses" / "README.md"
    assert card_path.exists()
    assert "0.09-0.09" in card_path.read_text()

    # 3. remote_changes WAS called for the lens repo with staged files
    assert len(remote_calls) == 1
    repo, repo_type, built, stale = remote_calls[0]
    assert repo == "stdlogits/rs-lenses-sprout-1.1"
    assert repo_type == "model"
    assert f"{stem}/r-lens/lens.pt" in built
    assert f"{stem}/s-lens/mid.pt" in built
    assert f"{stem}/cov.pt" in built
    assert f"{stem}/**" in stale


def test_publish_parts_r_includes_copy_lens_and_kq_decoupled_from_ov(tmp_path, monkeypatch):
    model = "Sauers/daughter-eim1"
    stem = "daughter-eim1"
    summary_dir = tmp_path / "summary"
    summary_dir.mkdir()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    # Seed daughter release record
    rec_src = ROOT / "data" / "summary" / "release_daughter-eim1.json"
    (summary_dir / f"release_{stem}.json").write_text(rec_src.read_text())

    monkeypatch.setattr(publish, "SUMMARY", summary_dir)
    monkeypatch.setattr(facts, "SUMMARY", summary_dir)
    monkeypatch.setattr(publish, "DATA", data_dir)
    monkeypatch.setattr(publish, "MODEL", model)

    def fake_write_lenses(m, out: Path, sides=("r", "s"), *, carry_media=True):
        (out / "r-lens").mkdir(parents=True, exist_ok=True)
        (out / "r-lens" / "lens.pt").write_bytes(b"r")
        (out / "copy-lens").mkdir(parents=True, exist_ok=True)
        (out / "copy-lens" / "lens.pt").write_bytes(b"copy")
        return {"text": {"R_docs": 1000, "R": "0.01-0.01", "R_mid": "0.01-0.01", "R_target": 1}}

    monkeypatch.setattr(publish, "write_lenses", fake_write_lenses)
    ov_called = []
    kq_called = []

    def fake_kq(m, out: Path):
        kq_called.append(True)
        out.mkdir(parents=True, exist_ok=True)
        (out / "kq-basis.pt").write_bytes(b"kq")
        return True

    def fake_ov(m, out: Path):
        ov_called.append(True)
        out.mkdir(parents=True, exist_ok=True)
        (out / "ov-basis.pt").write_bytes(b"ov")
        return True

    monkeypatch.setattr(publish, "write_kq_basis", fake_kq)
    monkeypatch.setattr(publish, "write_ov_basis", fake_ov)

    remote_calls = []
    monkeypatch.setattr(publish, "remote_changes", lambda repo, rt, built, stale, root, st, br: remote_calls.append(list(built)))

    # --parts r,kq --dry-run -> copy-lens/** included, kq-basis.pt included, ov-basis.pt NOT staged!
    monkeypatch.setattr(sys, "argv", ["publish.py", "--parts", "r,kq", "--dry-run"])
    publish.main()

    assert kq_called == [True]
    assert ov_called == [], "write_ov_basis must NOT be called when only --parts r,kq is requested"
    assert len(remote_calls) == 1
    assert f"{stem}/copy-lens/lens.pt" in remote_calls[0]
    assert f"{stem}/r-lens/lens.pt" in remote_calls[0]
    assert f"{stem}/kq-basis.pt" in remote_calls[0]
    assert f"{stem}/ov-basis.pt" not in remote_calls[0]

    # Also verify upload_lenses(model, ("kq",)) does NOT call write_ov_basis
    ov_called.clear()
    kq_called.clear()

    class DummyApi:
        def create_repo(self, *a, **k): pass
        def create_branch(self, *a, **k): pass
        def upload_folder(self, **kw):
            self.last_pats = kw["allow_patterns"]

    dummy_api = DummyApi()
    monkeypatch.setattr(publish, "HfApi", lambda: dummy_api)
    publish.upload_lenses(model, ("kq",))
    assert kq_called == [True]
    assert ov_called == [], "upload_lenses --lenses kq must NOT stage ov-basis.pt"
    assert dummy_api.last_pats == ["kq-basis.pt"]


def test_write_lenses_bar_want_matches_full_r_out(tmp_path, monkeypatch):
    """When r_meta lacks 'bar', write_lenses still spans all n layers for BAR and Daughter models."""
    model = "Sauers/daughter-eim1"
    stem = "daughter-eim1"
    fits_dir = tmp_path / "fits"
    fits_dir.mkdir()
    out_dir = tmp_path / "out"
    d, L = 128, 2

    # Create tiny synthetic r-fit and hess-r-fit (r_meta intentionally omits 'bar')
    r_sums = {
        ("out", 0): torch.eye(d).unsqueeze(0).repeat(L, 1, 1),
        ("out", 1): torch.eye(d).unsqueeze(0).repeat(L, 1, 1),
        ("mid", 0): torch.eye(d).unsqueeze(0).repeat(L, 1, 1),
        ("mid", 1): torch.eye(d).unsqueeze(0).repeat(L, 1, 1),
    }
    r_fit = {
        "meta": {
            "lens": "R",
            "model": model,
            "layers": L,
            "model_layers": L,
            "corpus": "daughter.jsonl",
            "rows_sha256": "0" * 64,
            "seq_len": 128,
            "dtype": "float32",
        },
        "state": {"sums": r_sums, "n_docs": [4, 4], "weights": [4.0, 4.0]},
    }
    h_sums = {}
    for ht in ("out", "mid"):
        for sd in ("out", "in"):
            for half in (0, 1):
                h_sums[(ht, sd, half)] = torch.eye(d).unsqueeze(0).repeat(L, 1, 1)
    h_fit = {
        "meta": {"lens": "hess_r", "model": model, "layers": L, "model_layers": L},
        "state": {"sums": h_sums, "n_docs": [4, 4], "weights": [4.0, 4.0]},
    }
    torch.save(r_fit, fits_dir / f"r-{stem}-L{L}-daughter.pt")
    torch.save(h_fit, fits_dir / f"hess-r-{stem}-L{L}-daughter.pt")

    monkeypatch.setattr(publish, "FITS", fits_dir)
    monkeypatch.setattr(publish, "CORPUS_DIR", tmp_path)
    carried = []
    monkeypatch.setattr(publish, "carry", lambda m, files, out: carried.append((m, list(files))) or False)
    (tmp_path / "daughter.provenance.json").write_text(json.dumps({"model": model, "n": 8}))

    publish.write_lenses(model, out_dir, sides=("r",), carry_media=False)
    saved_r = torch.load(out_dir / "r-lens" / "lens.pt", weights_only=False)
    assert saved_r["source_layers"] == [0, 1]
    assert (model, ["copy-lens/lens.pt"]) in carried


# ---------------------------------------------------------------- 3. labels.py K/Q & OV read-through

def test_labels_kq_support_parsing_and_no_stale_arch(tmp_path, monkeypatch):
    from scripts.pipeline import labels

    # No stale arch.* references in labels.py
    src = (ROOT / "scripts" / "pipeline" / "labels.py").read_text()
    assert "arch.PLANS" not in src
    assert "arch.ov_reads" not in src
    assert "arch.qk_reads" not in src
    assert "arch.depth_bands" not in src

    # k and q registered in all tables & prompts exist
    for side in ("k", "q"):
        assert side in labels.FOLDER
        assert side in labels.SITE
        assert side in labels.FIELDS
        assert side in labels.ID
        assert side in labels.PER_REQUEST
        assert labels.TEMPLATE[side].exists()
        txt = labels.TEMPLATE[side].read_text()
        assert "{model}" in txt and "{examples}" in txt

    # Parsing K and Q replies (tab-separated and fielded)
    part_k = [(3, 12, "card")]
    parsed_k = labels.parse(
        "k",
        "L3 k12 +\topening quotes\t0.8\tclosing quotes\t0.7\n"
        "L3 k12 −\tnumbers in tables\t0.6\tcolumn headers\t0.5\n",
        part_k,
    )
    assert parsed_k is not None and len(parsed_k) == 2
    assert parsed_k[1]["fires"] == "opening quotes" and parsed_k[1]["matched"] == "closing quotes"

    part_q = [(3, 7, "card")]
    parsed_q = labels.parse(
        "q",
        'L3 q7 + | fires: "verbs after pronouns", 0.7; attends: "subject pronouns", 0.8\n'
        "L3 q7 −\tpunctuation after clauses\t0.5\tclause introducers\t0.6\n",
        part_q,
    )
    assert parsed_q is not None and len(parsed_q) == 2
    assert parsed_q[1]["fires"] == "verbs after pronouns" and parsed_q[1]["attends"] == "subject pronouns"

    # reading_plan delegates to plans.head_ov_read when present
    called = []

    def fake_head_ov_read(model_id, layer, plan):
        called.append((model_id, layer))
        return "ov_S" if layer == 0 else "ov_R"

    monkeypatch.setattr(labels.plans, "head_ov_read", fake_head_ov_read, raising=False)
    rp = labels.reading_plan("Qwen/Qwen3-8B")
    assert rp is not None
    assert len(called) == 36
    assert rp["heads"][0] == (0, "ov_S")
    assert rp["heads"][1] == (1, "ov_R")


def test_labels_cards_kq_leak_free_and_ov_through_kq(tmp_path, monkeypatch):
    from scripts.pipeline import labels

    class DummyTok:
        def decode(self, ids, skip_special_tokens=True):
            return f"tok{ids[0]}"

    # Patch labels module globals for an isolated layer-2 test
    monkeypatch.setattr(labels, "tokenizer", lambda: DummyTok())
    out_k = tmp_path / "labels" / "k_neurons"
    out_ov = tmp_path / "labels" / "ov_neurons"
    (out_k / "cards").mkdir(parents=True)
    (out_ov / "cards").mkdir(parents=True)
    monkeypatch.setitem(labels.OUT, "k", out_k)
    monkeypatch.setitem(labels.OUT, "ov", out_ov)
    monkeypatch.setattr(labels, "kinds", lambda: [""] * 40)
    monkeypatch.setattr(labels, "silent_floor", lambda act_top, layer, site="mlp": 0.05)

    # Synthetic K layer table (f=2 units, unit 0 live, unit 1 dead; includes leak columns that must NOT appear on card)
    k_tab = pa.table({
        "site": pa.array(["k"] * 4),
        "layer": pa.array([2] * 4, pa.int16()),
        "unit": pa.array([0, 1, 0, 1], pa.int32()),
        "pole": pa.array([1, 1, -1, -1], pa.int8()),
        "act_top": pa.array([2.0, 0.0, 1.5, 0.0], pa.float32()),
        "live": pa.array([True, False, True, False]),
        "read_S_ids": pa.array([[10, 11], [-1, -1], [12, 13], [-1, -1]]),
        "read_R_ids": pa.array([[20, 21], [-1, -1], [22, 23], [-1, -1]]),
        "drivers_ids": pa.array([[30, 31], [-1, -1], [32, 33], [-1, -1]]),
        "match_contexts": pa.array([
            ["ctx0 ⟦a⟧ ⟪b⟫", "ctx1", "ctx2", "ctx3", "ctx4", "LEAK_HELD_OUT_RANK_6"],
            [],
            ["ctxm0 ⟦c⟧ ⟪d⟫"],
            [],
        ]),
        "peak_ngrams": pa.array(["LEAK_NGRAM_DO_NOT_SHOW"] * 4),
        "write_R_ids": pa.array([[99, 98]] * 4),
    })
    monkeypatch.setattr(labels, "load_layer", lambda layer, site="mlp", side=None: k_tab if site == "k" else ov_tab)

    labels.cards_kq_layer(2, "k")
    lines = [json.loads(line) for line in (out_k / "cards" / "L02.jsonl").read_text().splitlines()]
    assert len(lines) == 1, "dead channel (live=False) must be skipped"
    card_text = lines[0]["card"]
    assert "key·S:" in card_text and "key·R:" in card_text
    assert "drivers:" in card_text
    assert "ctx0 ⟦a⟧ ⟪b⟫" in card_text
    assert "LEAK_HELD_OUT_RANK_6" not in card_text
    assert "LEAK_NGRAM_DO_NOT_SHOW" not in card_text
    assert "tok99" not in card_text  # write_R from all-64 firings must NOT leak

    # Now test cards_ov_layer reading context_ov_through across src_site in ("qk", "k", "q")
    k_lab_path = tmp_path / "k_labels.parquet"
    q_lab_path = tmp_path / "q_labels.parquet"
    pq.write_table(pa.table({
        "unit": pa.array([5], pa.int32()),
        "pole": pa.array([1], pa.int8()),
        "fires": pa.array(["opening quotes"]),
        "matched": pa.array(["closing quotes"]),
    }), k_lab_path)
    pq.write_table(pa.table({
        "unit": pa.array([9], pa.int32()),
        "pole": pa.array([-1], pa.int8()),
        "fires": pa.array(["clause end"]),
        "attends": pa.array(["opening subject"]),
    }), q_lab_path)

    def fake_neuron_table(table, layer, model=labels.MODEL, site="mlp"):
        if table == "labels" and site == "k":
            return k_lab_path
        if table == "labels" and site == "q":
            return q_lab_path
        return tmp_path / f"missing_{site}_{table}.parquet"

    monkeypatch.setattr(labels, "neuron_table", fake_neuron_table)

    ov_tab = pa.table({
        "act_top": pa.array([2.0, 1.5], pa.float32()),
        "live": pa.array([True, True]),
        "neg_lobe": pa.array([0.0, 0.0], pa.float32()),
        "v_lag": pa.array([-1, -1], pa.int16()),
        "value_S_ids": pa.array([[10, 11], [12, 13]]),
        "value_R_ids": pa.array([[20, 21], [22, 23]]),
        "gate_S_ids": pa.array([[30, 31], [32, 33]]),
        "gate_R_ids": pa.array([[40, 41], [42, 43]]),
        "write_R_ids": pa.array([[50, 51], [52, 53]]),
        "src_contexts": pa.array([["ov ctx ⟦x⟧ ⟪y⟫"], ["ov ctx 2"]]),
    })

    captured_filters = []

    def fake_read_part(name, layer, filters=None):
        captured_filters.append((name, layer, filters))
        return pa.table({
            "src_site": pa.array(["k", "q"]),
            "src_unit": pa.array([5, 9], pa.int32()),
            "src_pole": pa.array([1, -1], pa.int8()),
            "dst_unit": pa.array([0, 0], pa.int32()),
            "dst_pole": pa.array([1, 1], pa.int8()),
            "value": pa.array([0.45, 0.30], pa.float32()),
            "rank_in": pa.array([0, 1], pa.int16()),
        })

    from neuron_lens.data import graph
    monkeypatch.setattr(graph, "read_part", fake_read_part)

    labels.cards_ov_layer(2)
    assert captured_filters and ("src_site", "in", ["qk", "k", "q"]) in captured_filters[0][2]
    ov_card = json.loads((out_ov / "cards" / "L02.jsonl").read_text().splitlines()[0])["card"]
    assert "k5 + (45%): fires “opening quotes”, matched “closing quotes”" in ov_card
    assert "q9 − (30%): fires “clause end”, attends “opening subject”" in ov_card


# ---------------------------------------------------------------- 4. docs/for-ai-assistants.md

def test_for_ai_assistants_v4_accuracy():
    doc = (ROOT / "docs" / "for-ai-assistants.md").read_text()

    # License: lenses are MIT, catalog is CC BY 4.0
    assert "lenses and the catalog are CC BY 4.0" not in doc
    assert "code, docs and lenses are MIT" in doc
    assert "catalog is CC BY 4.0" in doc

    # Fixed parquet query columns (unit == ..., not neuron == ...)
    assert "neuron == 344" not in doc
    assert "neuron == 165" not in doc
    assert "unit == 344" in doc
    assert "unit == 165" in doc

    # Canonical zero-tuning Hessian readout law + cov.pt
    assert "cov.pt" in doc
    assert "hess.pt" in doc
    assert "conditioned_lens" in doc
    assert "read_metric" in doc
    assert "polar" in doc

    # New families and v4.0 harmonized tables
    assert "Sprout 1.1" in doc
    assert "Daughter" in doc
    assert "`tga-micro` (898M)" in doc
    assert "findings/kq-neurons.md" not in doc
    for artifact in ("manifest.json", "layers.parquet", "units.parquet", "tokens/units.parquet", "graph/L", "k_neurons", "q_neurons"):
        assert artifact in doc


# ---------------------------------------------------------------- 5. R2-Fix-3 regression tests

def test_publish_parts_kq_and_ov_without_existing_release_record(tmp_path, monkeypatch):
    """Correctness P1 #2: --parts kq / --parts ov before release_<model>.json exists must not KeyError."""
    model = "Sauers/daughter-eim1"
    stem = "daughter-eim1"
    summary_dir = tmp_path / "summary"
    summary_dir.mkdir()  # intentionally empty: no release_daughter-eim1.json yet
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    monkeypatch.setattr(publish, "SUMMARY", summary_dir)
    monkeypatch.setattr(facts, "SUMMARY", summary_dir)
    monkeypatch.setattr(publish, "DATA", data_dir)
    monkeypatch.setattr(publish, "MODEL", model)

    def fake_kq(m, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        (out / "kq-basis.pt").write_bytes(b"kq")
        return True

    def fake_ov(m, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        (out / "ov-basis.pt").write_bytes(b"ov")
        return True

    monkeypatch.setattr(publish, "write_kq_basis", fake_kq)
    monkeypatch.setattr(publish, "write_ov_basis", fake_ov)

    remote_calls = []
    monkeypatch.setattr(publish, "remote_changes", lambda repo, rt, built, stale, root, st, br: remote_calls.append(list(built)))

    for part, fname in (("kq", "kq-basis.pt"), ("ov", "ov-basis.pt")):
        remote_calls.clear()
        monkeypatch.setattr(sys, "argv", ["publish.py", "--parts", part, "--dry-run"])
        publish.main()
        assert not (summary_dir / f"release_{stem}.json").exists(), "--dry-run must not write summary record"
        assert len(remote_calls) == 1
        assert f"{stem}/{fname}" in remote_calls[0]
        assert (data_dir / "release" / "daughter" / "lenses" / "README.md").exists()


def test_labels_ov_read_through_sorts_by_descending_share(tmp_path, monkeypatch):
    """Correctness P2 #3: read-through k and q edges must compete on descending share magnitude, not rank_in/site."""
    from scripts.pipeline import labels

    class DummyTok:
        def decode(self, ids, skip_special_tokens=True):
            return f"tok{ids[0]}"

    monkeypatch.setattr(labels, "tokenizer", lambda: DummyTok())
    out_ov = tmp_path / "labels" / "ov_neurons"
    (out_ov / "cards").mkdir(parents=True)
    monkeypatch.setitem(labels.OUT, "ov", out_ov)
    monkeypatch.setattr(labels, "kinds", lambda: [""] * 40)
    monkeypatch.setattr(labels, "silent_floor", lambda act_top, layer, site="mlp": 0.05)

    k_lab_path = tmp_path / "k_labels.parquet"
    q_lab_path = tmp_path / "q_labels.parquet"
    pq.write_table(pa.table({
        "unit": pa.array([1, 2], pa.int32()),
        "pole": pa.array([1, 1], pa.int8()),
        "fires": pa.array(["k1-fires", "k2-fires"]),
        "matched": pa.array(["k1-matched", "k2-matched"]),
    }), k_lab_path)
    pq.write_table(pa.table({
        "unit": pa.array([3, 4], pa.int32()),
        "pole": pa.array([-1, 1], pa.int8()),
        "fires": pa.array(["q3-fires", "q4-fires"]),
        "attends": pa.array(["q3-attends", "q4-attends"]),
    }), q_lab_path)

    def fake_neuron_table(table, layer, model=labels.MODEL, site="mlp"):
        if table == "labels" and site == "k":
            return k_lab_path
        if table == "labels" and site == "q":
            return q_lab_path
        return tmp_path / f"missing_{site}_{table}.parquet"

    monkeypatch.setattr(labels, "neuron_table", fake_neuron_table)

    ov_tab = pa.table({
        "act_top": pa.array([2.0, 1.5], pa.float32()),
        "live": pa.array([True, True]),
        "neg_lobe": pa.array([0.0, 0.0], pa.float32()),
        "v_lag": pa.array([-1, -1], pa.int16()),
        "value_S_ids": pa.array([[10, 11], [12, 13]]),
        "value_R_ids": pa.array([[20, 21], [22, 23]]),
        "gate_S_ids": pa.array([[30, 31], [32, 33]]),
        "gate_R_ids": pa.array([[40, 41], [42, 43]]),
        "write_R_ids": pa.array([[50, 51], [52, 53]]),
        "src_contexts": pa.array([["ov ctx ⟦x⟧ ⟪y⟫"], ["ov ctx 2"]]),
    })
    monkeypatch.setattr(labels, "load_layer", lambda layer, site="mlp", side=None: ov_tab)

    # k1 has rank_in=0 with lower share (0.20) than q3 (rank_in=0, 0.55) and q4 (rank_in=1, 0.35); k2 (rank_in=1, 0.15) should drop out of top 3
    def fake_read_part(name, layer, filters=None):
        return pa.table({
            "src_site": pa.array(["k", "k", "q", "q"]),
            "src_unit": pa.array([1, 2, 3, 4], pa.int32()),
            "src_pole": pa.array([1, 1, -1, 1], pa.int8()),
            "dst_unit": pa.array([0, 0, 0, 0], pa.int32()),
            "dst_pole": pa.array([1, 1, 1, 1], pa.int8()),
            "value": pa.array([0.20, 0.15, 0.55, 0.35], pa.float32()),
            "rank_in": pa.array([0, 1, 0, 1], pa.int16()),
        })

    from neuron_lens.data import graph
    monkeypatch.setattr(graph, "read_part", fake_read_part)

    labels.cards_ov_layer(2)
    ov_card = json.loads((out_ov / "cards" / "L02.jsonl").read_text().splitlines()[0])["card"]
    idx_q3 = ov_card.index("q3 − (55%)")
    idx_q4 = ov_card.index("q4 + (35%)")
    idx_k1 = ov_card.index("k1 + (20%)")
    assert idx_q3 < idx_q4 < idx_k1
    assert "k2 +" not in ov_card


def test_plan_text_sprout_every_depth_and_standard_plans():
    """Catalog P1.4: Sprout 1.1's plan_text must not emit nonsense 'through L15, then read_R'."""
    for m in ("stdlogits/sprout-1.1-btga-bgdn-micro", "stdlogits/sprout-1.1-tga-micro"):
        txt = facts.plan_text(m)
        assert txt.startswith("the input read is `read_S` at every depth;")
        assert "then `read_R`" not in txt
        assert "associated concept through L15" not in txt

    # Standard models retain their split/R-only phrasing
    q8 = facts.plan_text("Qwen/Qwen3-8B")
    assert "the input read is `read_S` through L3, then `read_R`, which often names an associated concept through L8" in q8
    g4 = facts.plan_text("google/gemma-4-12B")
    assert "the input read is `read_R` at every depth, which often names an associated concept through L19" in g4


def test_daughter_cards_no_leaks_no_broken_urls_and_copy_lens():
    """Catalog P1.5 + P2 #2: Daughter lens and catalog cards must have zero broken URLs, zero corpus/penultimate leaks,
    and document copy-lens/lens.pt + RoPE/NoPE kq-basis."""
    import re

    f_d = facts.family_facts("daughter")
    assert f_d, "release_daughter-eim1.json must exist in data/summary/"

    l_card = lens_card.lens_card("daughter", f_d, "2026-12-28")
    c_card = catalog_card.catalog_card("daughter", f_d, "abc1234567", "2026-12-28")

    # Zero broken markdown URLs (no spaces inside (...))
    md_url = re.compile(r"\]\((https?://[^)]+)\)")
    for label, card in (("lens_card", l_card), ("catalog_card", c_card)):
        urls = md_url.findall(card)
        assert urls, f"{label} should contain links"
        for u in urls:
            assert " " not in u, f"broken URL with space in {label}: {u!r}"
        assert "datasets/Sauers/daughter-eim1" not in card

    # Zero penultimate / DCLM / UltraChat / FineWeb / codeparrot / bf16 leaks
    for forbidden in ("penultimate", "DCLM", "UltraChat", "FineWeb", "codeparrot", "bf16"):
        assert forbidden not in l_card, f"found {forbidden!r} leak in Daughter lens_card"
        assert forbidden not in c_card, f"found {forbidden!r} leak in Daughter catalog_card"

    # Daughter lens card specifics
    assert "<folder>/copy-lens/lens.pt" in l_card
    assert "final layer's output (`n − 1`)" in l_card
    assert "https://huggingface.co/Sauers/daughter-eim1" in l_card
    assert "block-split across rotary RoPE and non-rotary NoPE subspaces" in l_card
    assert "synthetic OV neuron" in l_card and "synthetic K and Q neuron" in l_card

    # Daughter catalog card specifics
    assert "fp32" in c_card
    assert "128-character" in c_card
    assert "`free`, `prompted`, and `dialogue`" in c_card


def test_catalog_card_units_table_layers_fields_and_sprout_param_count():
    """Catalog P1.3 + P2 #1, #4, #6: units mapping, layers.parquet fields, and 898M for tga-micro."""
    f = _sprout_records()
    c_card = catalog_card.catalog_card("sprout-1.1", f, "abc1234567", "2026-12-28")
    l_card = lens_card.lens_card("sprout-1.1", f, "2026-12-28")

    # units.parquet mapping table
    assert "| `head` | `qk_S` / `qk_self_R` |" in c_card
    assert "| `mlp` | `read_S` (or `read_S_z` when planned) / `read_R` |" in c_card
    assert "| `expert` | `router_S` (or `router_S_z` when planned) / `router_R` |" in c_card

    # layers.parquet columns
    for col in ("gate_act", "silent_floor_mlp", "silent_floor_ov", "silent_floor_qk_k",
                "silent_floor_qk_q", "silent_floor_k", "silent_floor_q"):
        assert f"`{col}`" in c_card

    # sprout-1.1-tga-micro is 898M, not 903M
    assert "`sprout-1.1-tga-micro` shares the `micro` width (`d = 1536`, 898M)" in c_card
    assert "`sprout-1.1-tga-micro` (898M)" in l_card

    # lens_card intro mentions QK and K and Q neurons for Sprout 1.1
    intro = l_card.split("## Models", 1)[0]
    assert "OV neuron" in intro and "QK neuron" in intro and "K and Q neuron" in intro


def test_llms_readme_and_agents_v4_accuracy():
    """Catalog P1.6-P1.8: llms.txt, README.md, and AGENTS.md match v4.0 schema and licenses."""
    llms = (ROOT / "llms.txt").read_text()
    assert "L8/n344" not in llms
    assert "L8/mlp344" in llms
    assert "stdlogits/neuron-lens)" not in llms
    assert "stdlogits/rs-lenses)" not in llms
    assert "stdlogits/neuron-lens-<family>" in llms
    assert "stdlogits/rs-lenses-<family>" in llms
    assert "rs-lenses-<family>`" in llms and "MIT" in llms
    for fam in ("Qwen3", "Qwen3.5", "Gemma 4", "OLMo 3", "Olmo Hybrid", "Olmicro", "Pythia", "Sprout 1.1", "Daughter"):
        assert fam in llms
    assert "898M" in llms

    readme = (ROOT / "README.md").read_text()
    assert 'query("neuron ==' not in readme
    assert 'and head == 17' not in readme
    assert 'query("unit == 344 and pole == 1")' in readme
    assert 'query("layer == 20 and unit == 17")' in readme
    assert 'on=["site", "layer", "unit", "pole", "kv_head"]' in readme
    for tok in ("cov.pt", "hess.pt", "pipeline/index.py", "units.parquet", "graph/L",
                "tokens/units.parquet", "layers.parquet", "manifest.json", "Sprout 1.1", "898M", "Daughter"):
        assert tok in readme

    agents = (ROOT / "AGENTS.md").read_text()
    for tok in ("graph.py", "metadata.py", "index.py", "(site, layer, unit, pole)", "Sprout 1.1", "898M", "Daughter",
                "k_neurons/", "q_neurons/", "units.parquet", "layers.parquet", "manifest.json"):
        assert tok in agents
    assert "driven_ov_*" not in agents
    assert "driven_qk_*" not in agents


# ---------------------------------------------------------------- 6. R3-Fix-4 regression tests

def test_labels_inherit_refuses_synthetic_ica_ov_and_kq(tmp_path, monkeypatch):
    """Catalog P0 #1: inherit() must refuse copying sibling labels onto synthetic ICA OV or K/Q layers."""
    from types import SimpleNamespace
    from scripts.pipeline import labels

    monkeypatch.setattr(labels, "MODEL", "Qwen/Qwen3-8B-Base")
    monkeypatch.setattr(labels.plans, "sibling", lambda m: "Qwen/Qwen3-8B")

    # (a) All OV layers are fitted synthetic ICA -> must refuse
    monkeypatch.setattr(labels, "unit_layers", lambda side: [0, 1, 2])
    monkeypatch.setattr(labels.ov_neurons, "fitted", lambda m, l: True)
    with pytest.raises(SystemExit, match=r"synthetic ICA.*cannot be inherited"):
        labels.inherit(SimpleNamespace(side="ov"))

    # (b) All K and Q layers are non-natural (fitted synthetic ICA) -> must refuse
    monkeypatch.setattr(labels.kq_neurons, "natural", lambda m, l: False)
    for side in ("k", "q"):
        with pytest.raises(SystemExit, match=r"synthetic ICA.*cannot be inherited"):
            labels.inherit(SimpleNamespace(side=side))


def test_labels_inherit_olmo_hybrid_ov_filters_to_gated_layers_only(tmp_path, monkeypatch, capsys):
    """Catalog P0 #1: on mixed models like Olmo Hybrid, inherit(side='ov') copies ONLY natural gated layers and skips
    fitted synthetic ICA layers with a clear note; MLP/QK/heads still inherit cleanly."""
    from types import SimpleNamespace
    from scripts.pipeline import labels

    model = "allenai/Olmo-Hybrid-7B"
    sib = "allenai/Olmo-Hybrid-Instruct-DPO-7B"
    sib_stem = "olmo-hybrid-instruct-dpo-7b"
    monkeypatch.setattr(labels, "MODEL", model)
    monkeypatch.setattr(labels.plans, "sibling", lambda m: sib)

    # Layers 0, 1, 2 are natural gated DeltaNet; layer 3 is ungated softmax with fitted synthetic ICA OV basis.
    monkeypatch.setattr(labels, "unit_layers", lambda side: [0, 1, 2, 3])
    monkeypatch.setattr(labels.ov_neurons, "fitted", lambda m, l: l == 3)

    sib_dir = tmp_path / "sib"
    dst_dir = tmp_path / "dst"
    sib_dir.mkdir()
    dst_dir.mkdir()

    def _make_ov_labels(layer: int) -> pa.Table:
        return pa.table({
            "site": pa.array(["ov", "ov"]),
            "layer": pa.array([layer, layer], pa.int16()),
            "unit": pa.array([0, 0], pa.int32()),
            "pole": pa.array([1, -1], pa.int8()),
            "fires": pa.array(["a", "b"]),
            "attends": pa.array(["c", "d"]),
            "writes": pa.array(["e", "f"]),
            "labelled_on": pa.array([sib_stem, sib_stem]),
        })

    for l in (0, 1, 2, 3):
        pq.write_table(_make_ov_labels(l), sib_dir / f"labels_L{l:02d}.parquet")
        pq.write_table(_make_ov_labels(l).select(["site", "layer", "unit", "pole"]), dst_dir / f"acts_L{l:02d}.parquet")

    def fake_neuron_table(table, layer, m=None, site="mlp"):
        m = m or labels.MODEL
        if m == sib and table == "labels":
            return sib_dir / f"labels_L{layer:02d}.parquet"
        return dst_dir / f"{table}_L{layer:02d}.parquet"

    written: list[Path] = []

    def fake_write(cols, path: Path):
        written.append(path)
        pq.write_table(pa.table(cols), path)

    monkeypatch.setattr(labels, "neuron_table", fake_neuron_table)
    monkeypatch.setattr(labels, "write", fake_write)

    labels.inherit(SimpleNamespace(side="ov"))

    # Only gated layers L0, L1, L2 inherited; fitted ICA layer L3 skipped!
    assert [p.name for p in written] == ["labels_L00.parquet", "labels_L01.parquet", "labels_L02.parquet"]
    assert not (dst_dir / "labels_L03.parquet").exists()
    out = capsys.readouterr().out
    assert "skipping 1 fitted synthetic ICA layer(s) (L3)" in out
    assert "inheriting 3 natural gated layer(s)" in out


def test_write_lenses_preserves_daughter_copy_lens_from_hub(tmp_path, monkeypatch):
    """Correctness P1 #4: write_lenses() must carry Daughter's copy-lens/lens.pt from Hub when absent locally."""
    model = "Sauers/daughter-eim1"
    stem = "daughter-eim1"
    fits_dir = tmp_path / "fits"
    fits_dir.mkdir()
    out_dir = tmp_path / "out"
    d, L = 128, 2

    # Local R + Hess-R fits exist, but local copy-fit does NOT exist.
    r_sums = {
        (t, h): torch.eye(d).unsqueeze(0).repeat(L, 1, 1)
        for t in ("out", "mid") for h in (0, 1)
    }
    torch.save({
        "meta": {"lens": "R", "model": model, "layers": L, "model_layers": L,
                 "corpus": "daughter.jsonl", "rows_sha256": "0" * 64, "seq_len": 128, "dtype": "float32"},
        "state": {"sums": r_sums, "n_docs": [4, 4], "weights": [4.0, 4.0]},
    }, fits_dir / f"r-{stem}-L{L}-daughter.pt")
    h_sums = {
        (ht, sd, h): torch.eye(d).unsqueeze(0).repeat(L, 1, 1)
        for ht in ("out", "mid") for sd in ("out", "in") for h in (0, 1)
    }
    torch.save({
        "meta": {"lens": "hess_r", "model": model, "layers": L, "model_layers": L},
        "state": {"sums": h_sums, "n_docs": [4, 4], "weights": [4.0, 4.0]},
    }, fits_dir / f"hess-r-{stem}-L{L}-daughter.pt")

    monkeypatch.setattr(publish, "FITS", fits_dir)
    monkeypatch.setattr(publish, "CORPUS_DIR", tmp_path)
    (tmp_path / "daughter.provenance.json").write_text(json.dumps({"model": model, "n": 8}))

    carried_calls: list[tuple[str, list[str]]] = []

    def fake_carry(m: str, files: list[str], out: Path) -> bool:
        carried_calls.append((m, list(files)))
        if files == ["copy-lens/lens.pt"]:
            for f in files:
                p = out / f
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"hub-copy-lens")
            return True
        return False

    monkeypatch.setattr(publish, "carry", fake_carry)

    publish.write_lenses(model, out_dir, sides=("r",), carry_media=False)
    assert (model, ["copy-lens/lens.pt"]) in carried_calls
    assert (out_dir / "copy-lens" / "lens.pt").read_bytes() == b"hub-copy-lens"

    # When only side 's' is requested, copy-lens/lens.pt must NOT be carried.
    carried_calls.clear()
    out_s = tmp_path / "out_s"
    publish.write_lenses(model, out_s, sides=("s",), carry_media=False)
    assert all("copy-lens/lens.pt" not in fs for _, fs in carried_calls)


def test_model_licenses_in_facts_cards_readme_and_assistants():
    """Catalog P1 #2: MODEL_LICENSE accurately reflects MIT (Sprout 1.1), none (Daughter), and Apache 2.0 (others)."""
    assert set(facts.MODEL_LICENSE) == set(facts.FAMILIES)
    assert facts.MODEL_LICENSE["sprout-1.1"] == "MIT"
    assert facts.MODEL_LICENSE["daughter"] is None
    for fam in facts.FAMILIES:
        if fam not in ("sprout-1.1", "daughter"):
            assert facts.MODEL_LICENSE[fam] == "Apache 2.0"

    # Sprout 1.1 cards -> (MIT), not (Apache 2.0)
    f_sp = _sprout_records()
    sp_l = lens_card.lens_card("sprout-1.1", f_sp, "2026-12-28")
    sp_c = catalog_card.catalog_card("sprout-1.1", f_sp, "abc1234567", "2026-12-28")
    assert "models above (MIT)" in sp_l and "(Apache 2.0)" not in sp_l
    assert "models above (MIT)" in sp_c and "(Apache 2.0)" not in sp_c

    # Daughter cards -> upstream model page states no license, not (Apache 2.0)
    f_d = facts.family_facts("daughter")
    assert f_d
    d_l = lens_card.lens_card("daughter", f_d, "2026-12-28")
    d_c = catalog_card.catalog_card("daughter", f_d, "abc1234567", "2026-12-28")
    assert "states no license" in d_l and "(Apache 2.0)" not in d_l
    assert "states no license" in d_c and "(Apache 2.0)" not in d_c

    # README and for-ai-assistants qualify licenses
    for path in (ROOT / "README.md", ROOT / "docs" / "for-ai-assistants.md"):
        txt = path.read_text()
        assert "the models are Apache 2.0" not in txt
        assert "Sprout 1.1 (MIT)" in txt
        assert "Daughter" in txt and "states no license" in txt


def test_catalog_card_shared_experts_mlp_neurons_cell():
    """Catalog P1 #3: MLP neurons cell includes '+ {shared:,}' when a sparse model has a shared expert."""
    f_q35 = {
        "Qwen/Qwen3.5-35B-A3B": {
            "model": "Qwen/Qwen3.5-35B-A3B",
            "dir": "qwen3.5-35b-a3b",
            "layers": 40,
            "d_model": 2048,
            "mlp_neurons": 131584,
            "heads": 32,
            "total_heads": 1120,
            "experts": 256,
            "expert_width": 512,
            "configs": [["mlp-neurons-acts", "qwen3.5-35b-a3b/mlp_neurons/acts/*.parquet", "mlp", 10526720]],
            "kept": 80000,
        }
    }
    tbl = catalog_card.catalog_models_table("qwen3.5", f_q35)
    assert "| 40 × (256 × 512 + 512) | 10,526,720 |" in tbl

    # Without shared expert (shared == 0), no '+ 0'
    f_q3 = {
        "Qwen/Qwen3-30B-A3B": {
            "model": "Qwen/Qwen3-30B-A3B",
            "dir": "qwen3-30b-a3b",
            "layers": 48,
            "d_model": 2048,
            "mlp_neurons": 98304,
            "heads": 32,
            "experts": 128,
            "expert_width": 768,
            "configs": [["mlp-neurons-acts", "qwen3-30b-a3b/mlp_neurons/acts/*.parquet", "mlp", 9437184]],
            "kept": 80000,
        }
    }
    tbl3 = catalog_card.catalog_models_table("qwen3", f_q3)
    assert "| 48 × 128 × 768 | 9,437,184 |" in tbl3


def test_pythia_daughter_silent_floor_qk_tokens_and_ov_lens_table():
    """Catalog P1 #4, P1 #6, P2 #8, P2 #9: Pythia fp16/parallel/ungated, Daughter ungated/'月', silent_floor scaling,
    tokens/units qk side mapping, and OV lens-table rows gated on has_ov."""
    m_py = "EleutherAI/pythia-160m"
    f_py = {
        m_py: {
            "model": m_py,
            "dir": "pythia-160m",
            "layers": 12,
            "d_model": 768,
            "mlp_neurons": 3072,
            "heads": 12,
            "lenses": {"text": {
                "corpus": "HuggingFaceFW/dclm_100BT-shuffled", "revision": "deadbeef",
                "t_max": 384, "seq_lens": [128, 256, 384],
                "R_docs": 512, "R": "0.01-0.05", "R_mid": "0.01-0.05", "R_target": 10,
                "S_docs": 512, "S_mid": "0.01-0.05", "S_out": "0.01-0.05",
                "HR_out": "0.02-0.06", "HR_mid": "0.02-0.06", "HS_mid": "0.03-0.07", "HS_out": "0.03-0.07",
            }},
            "scale": {"docs": 512, "split": "0.01-0.01"},
            "configs": [
                ["units", "pythia-160m/units.parquet", "units", 1000],
                ["mlp-neurons-acts", "pythia-160m/mlp_neurons/acts/*.parquet", "mlp", 36864],
                ["ov-neurons-acts", "pythia-160m/ov_neurons/acts/*.parquet", "ov", 18432],
                ["heads-acts", "pythia-160m/heads/acts.parquet", "heads", 144],
                ["tokens-reads", "pythia-160m/tokens/reads.parquet", "tokens", 30000],
            ],
            "docs": 64000,
            "positions": 15000000,
            "kept": 30000,
            "held": {"lenses": True, "catalog": True},
        }
    }
    py_l = lens_card.lens_card("pythia", f_py, "2026-12-28")
    assert "fp16 on one H100 with fp32 sums" in py_l
    assert "bf16 (Pythia: fp16)" not in py_l
    assert "bf16" not in py_l

    py_c = catalog_card.catalog_card("pythia", f_py, "abc1234567", "2026-12-28")
    assert "bf16" not in py_c
    assert "in fp16:" in py_c
    assert "from fp16 passes" in py_c
    assert "parallel attention and MLP blocks" in py_c
    assert "layer `L`'s output (beside the MLP's write)" in py_c
    # Ungated single input projection (+1 pole only, no â ± b̂ gate/up pair)
    lenses_sec = py_c.split("## The lenses", 1)[1].split("## Which read", 1)[0]
    assert "single input projection row; `+1` pole only" in lenses_sec
    assert "â ± b̂" not in lenses_sec
    # P2 #9: synthetic OV rows shown without gate_R/gate_S
    assert "a synthetic OV neuron's value row" in lenses_sec
    assert "`value_R`" in lenses_sec and "`value_S`" in lenses_sec
    assert "`gate_R`" not in lenses_sec and "`gate_S`" not in lenses_sec
    mlp_sec = py_c.split("### `mlp-neurons-reads`", 1)[1].split("### `mlp-neurons-acts`", 1)[0]
    assert "no `â ± b̂` gate/up pair" in mlp_sec
    assert "`+1` pole only" in mlp_sec
    # P1 #6: silent_floor scaling + qk tokens/units mapping
    assert "0.05 × min(1, median(act_top))" in py_c
    assert "`silent_floor_*`" in py_c and "`units.parquet`'s `silent`" in py_c
    assert 'For `qk` neurons, input roles (`read_S`, `read_R_z`, `drivers`) index the\nkey side (`side="k"`' in py_c
    assert 'write roles (`write_R`, `write_R_z`) index the query side\'s firing\nwrites (`side="q"`' in py_c

    # Daughter catalog card: ungated MLP, DuckDB uses '月', synthetic OV rows in ## The lenses without gate_R/gate_S
    f_d = facts.family_facts("daughter")
    d_c = catalog_card.catalog_card("daughter", f_d, "abc1234567", "2026-12-28")
    assert "WHERE tu.token_str = '月' AND tu.role = 'write_R_z'" in d_c
    assert "WHERE tu.token_str = ' Paris'" not in d_c
    d_lenses = d_c.split("## The lenses", 1)[1].split("## Which read", 1)[0]
    assert "single input projection row; `+1` pole only" in d_lenses
    assert "a synthetic OV neuron's value row" in d_lenses
    assert "`gate_R`" not in d_lenses and "`gate_S`" not in d_lenses


def test_readme_agents_and_design_r3_doc_updates():
    """Catalog P1 #7 + P2 #10: README, AGENTS, and docs/design.md reflect v4.0 accurately."""
    readme = (ROOT / "README.md").read_text()
    assert "--lenses logit,hub" not in readme
    assert "--lenses logit,record" in readme
    assert "and `bilinear_M` graph parts)" not in readme
    assert "`--site kq` also writes `bilinear_M`" in readme
    assert "`--site mlp`, `ov`, `qk`, `kq`, `heads`, `experts`" not in readme
    assert "14M, 70M, 160M, 410M, 1B, 1.4B, 2.8B, 6.9B, 12B" in readme
    assert "512 documents" in readme and "128, 256 and 384 tokens" in readme

    agents = (ROOT / "AGENTS.md").read_text()
    assert "the same 128-token" not in agents
    assert "512 DCLM documents stratified" in agents and "128, 256 and 384 tokens" in agents

    design = (ROOT / "docs" / "design.md").read_text()
    for stale in (
        "--lens scale",
        "arch.PLANS",
        "arch.depth_bands",
        "arch.half_dtype",
        "arch.max_heads",
        "arch.Layer.gate_own",
        "estimator/transport.py",
        "estimator/rules.py",
        "estimator/layers/",
        "estimator/kernels/",
        "out_top",
        "Softmax heads have no such unit",
        "(in progress)",
    ):
        assert stale not in design, f"stale pre-v4.0 reference {stale!r} still in docs/design.md"
    for required in (
        "cov.pt",
        "hess.pt",
        "conditioned_lens",
        "read_metric",
        "metric.polar",
        "ov-basis.pt",
        "kq-basis.pt",
        "## Sprout 1.1",
        "## Daughter (EIM1)",
        "manifest.json",
        "layers.parquet",
        "units.parquet",
        "tokens/units.parquet",
        "graph/L<m>.parquet",
    ):
        assert required in design, f"missing v4.0 documentation {required!r} in docs/design.md"
