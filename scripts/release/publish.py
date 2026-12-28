"""Release the lenses and the catalog on the Hugging Face Hub (pipeline stage 12), one pair of repos per model family
(``registry.FAMILIES``): the lenses to ``stdlogits/rs-lenses-<family>``, the catalog
to the dataset ``stdlogits/neuron-lens-<family>``, each with one card covering the family's models, rebuilt on every run.
``registry.homes`` says where a model's files go: its family's repos (a new family's created private). The 2.x release's
names, ``stdlogits/rs-lenses`` and ``stdlogits/neuron-lens``, carry stub cards pointing to each family's repos
(``--stubs``); Qwen3's repos were renamed from them. Each repo keeps one commit, its current release.

**Lenses.** Per model, ``<model>/r-lens/lens.pt`` is the stacked-Jacobian dictionary of
``camilablank/workspace-lenses`` (``J``, ``n_prompts``, ``source_layers``, ``d_model``, ``provenance``): the R-lens of
record, which ends at the penultimate layer's output (findings §30), its rows from that layer on the identity.
``<model>/r-lens/mid.pt`` is the R-lens from each layer's MLP input in that layout, and ``<model>/s-lens/{mid,out}.pt``
hold the S-lens to each layer's MLP input and output (``K``, ``layers``). Beside them on text fits,
``<model>/r-lens/hess.pt`` and ``<model>/s-lens/hess.pt`` hold the streaming within-document U-statistic Hessians
``(Σ_out, Σ_in)`` powering the zero-tuning canonical readout law. ``<model>/cov.pt`` is the residual's
full covariance (``neuron_lens.estimator.metric``, ``fit_lenses.py --lens cov``), which with the R-lens turns a covector into a
vector. Gemma 4 adds the same under ``image/`` and ``audio/``, fitted on image and audio documents; their S-lenses are
seeded in the subspace the embedder reaches, so ``K[L]`` is ``[d, k]`` with ``basis`` ``[k, d]`` (``K_full = K @
basis``). All are fp32 means over both halves of the documents; ``provenance`` (where the corpus has a record) holds the
split-half difference by layer. A lens not fitted on this machine goes out as its home holds it (``carry``), with its
facts read from its provenance.

**Catalog (format v4.0).** Per model, the catalog as ``neuron_lens.data.catalog`` lays it out, grouped on the Hub as
one viewer config per table with one split per model (``config = table``, ``split = model``): top-level
``units.parquet`` (all-sites index), ``graph/L<m>.parquet`` (unified inter-unit circuit graph), ``layers.parquet``,
``docs.parquet``, and ``manifest.json``; per-site tables ``mlp_neurons/<table>/L<layer>.parquet``,
``ov_neurons/<table>/L<layer>.parquet``, ``qk_neurons/<table>/L<layer>.parquet`` (long-format ``side = "k" | "q"`` for
``acts``, ``drivers``, ``reads``, ``firings``; slot-level for ``labels`` and ``lineage``),
``k_neurons/<table>/L<layer>.parquet``, ``q_neurons/<table>/L<layer>.parquet``, ``heads/<table>.parquet``,
``experts/<table>.parquet`` (all with folded ``firings`` and no separate ``sources/``); ``tokens/reads.parquet`` and
``tokens/units.parquet`` (inverted token → units index). Beside them, as plain files, ``token_counts.pt`` and the
causal sample, ``causal/causal.pt``. Gemma 4 adds the image and audio tables (``media/tables.py``,
``media/optimised.py``, ``checks/head_media.py``) and ``media/<modality>_docs.parquet``, each image's or sound's
source row (the media are not re-hosted).

What a card says about a model (its geometry, the lenses' fits, the catalog's configs and row counts) is its release
record, ``data/summary/release_<model>.json``, updated by every run that builds or sends its files (``record``), so a run
for one model rebuilds its family's cards from all of them. A card lists the models whose files its repo holds (``held``,
as ``hub_facts`` last found them) and names the rest under its title, so a family's repos can go public as they fill;
a family with no catalog at its home yet gets no catalog card. The GPU boxes send each model's files to its home as its
stages finish (``--lenses``, ``--tables``; ``scripts/ops/catalog_queue.sh``), and ``--hub-facts`` reads their facts back
from there: the lenses' and the scale's from the pickles in their files (``header``, without the matrices), the
catalog's from the parquet files' footers. The cards embed figures from ``docs/figures/`` (``scripts/pipeline/figures.py``), uploaded to ``figures/`` in each
repo, and numbers from ``data/summary/``.

- ``--tables`` sends those tables of the model's catalog, as it holds them, to its home (``--branch`` overrides the
  home's branch), leaving the cards alone; ``--lenses`` the same for its lens files.
- A full run builds the model's ``--parts`` (``lenses``, or ``r``, ``s``, ``cov`` alone; ``catalog``, the model's
  whole catalog folder) from this machine, then its family's cards and figures, and uploads them to its family's repos.
  A full ``catalog`` deletes what this machine's catalog lacks from the model's folder; ``--dry-run`` lists that
  against the revision it would upload to, with what it would add and change in size, and writes the cards without
  uploading. ``--parts ""`` builds and uploads the cards alone.
- ``--from-branch`` releases the model's folders as a branch of its family's repos holds them (the lens folder for
  ``lenses``, the catalog's for ``catalog``), copied on the Hub, the card's numbers read from the parquet files' footers;
  what the target has in those folders and the branch lacks is deleted.
- ``--hub-facts`` refreshes every family model's lens, covariance and catalog facts from its home before the cards are
  built (minutes for a family the size of Qwen3's).

    NEURON_LENS_MODEL=... python scripts/release/publish.py --tables firings
    NEURON_LENS_MODEL=... python scripts/release/publish.py --tables index
    NEURON_LENS_MODEL=... python scripts/release/publish.py --lenses r,s,cov
    NEURON_LENS_MODEL=... python scripts/release/publish.py [--parts lenses,catalog] [--branch b] [--dry-run]
    NEURON_LENS_MODEL=Qwen/Qwen3.5-2B python scripts/release/publish.py --parts "" --hub-facts --dry-run
    NEURON_LENS_MODEL=Qwen/Qwen3-8B python scripts/release/publish.py --parts lenses,catalog --from-branch next
    python scripts/release/publish.py --stubs [--dry-run]
"""
import argparse
import fnmatch
import json
import math
import os
import pickle
import shutil
import zipfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import torch
from fsspec.implementations.local import LocalFileSystem
from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, HfApi, HfFileSystem
from huggingface_hub.errors import EntryNotFoundError, RemoteEntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError
from huggingface_hub.utils import filter_repo_objects

from relp.rules import HALF_RULE_BETA
from rslens.transport import SKIP_FIRST

from neuron_lens.models import anatomy, experts, geometry as model_geo, registry
from neuron_lens.units import qk as qk_neurons
from neuron_lens.data import graph, metadata
from neuron_lens.data.catalog import MODEL, TOP, TYPICAL, catalog_dir, kept
from neuron_lens.paths import CORPUS_DIR, DATA, FITS, ROOT, SUMMARY


import sys
if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.release.cards import (  # noqa: E402
    COMING,
    DATA_FIGURES,
    FAMILY_MODELS,
    FIGURES,
    LENS_FIGURES,
    MEDIA,
    OPTIMISED,
    PARTS,
    SHARDED,
    TABLES,
    TOP_TABLES,
    b5_configs_yaml,
    catalog_card,
    family_facts,
    homes,
    labeller,
    lens_card,
    link,
    media_tables,
    model_link,
    on_card,
    provenance,
    REPO,
    DATASET,
    spread,
    stub_card,
    to_come,
)

# ---------------------------------------------------------------- building a model's files

LENS_FILES = {"r": ("r-lens/lens.pt", "r-lens/mid.pt"), "s": ("s-lens/mid.pt", "s-lens/out.pt")}
BAR_R_FILES = ("r-lens/in.pt", "r-lens/attn.pt")


class _Bare(pickle.Unpickler):
    """A torch file's pickle with its tensors as ``None``: plain containers only."""
    def find_class(self, module, name):
        if module.startswith("torch"):
            return lambda *a, **k: None
        if (module, name) == ("collections", "OrderedDict"):
            return dict
        raise pickle.UnpicklingError(f"{module}.{name} in a lens file")

    def persistent_load(self, pid):
        return None


def header(fs, path: str) -> dict | None:
    """A torch file's dict with its tensors left out, read from the pickle in its zip alone (so a lens file on the Hub
    gives its provenance without its matrices); ``None`` where there is no such file."""
    try:
        with fs.open(path, "rb", block_size=1 << 16) as fh, zipfile.ZipFile(fh) as z:
            return _Bare(z.open(next(n for n in z.namelist() if n.endswith("data.pkl")))).load()
    except (FileNotFoundError, EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError):
        return None


def _hess_split_facts(split_half: dict[str, list[float]], side: str = "r") -> dict[str, str]:
    prefix = "HR" if side == "r" else "HS"
    targets = ("out", "mid", "in", "attn") if side == "r" else ("mid", "out")
    out: dict[str, str] = {}
    for ht in targets:
        vals = [x for sd in ("out", "in") for x in split_half.get(f"{ht}_{sd}", ()) if math.isfinite(x)]
        if vals:
            out[f"{prefix}_{ht}"] = spread(vals)
    return out


def _stream_mean_and_split(
    a: torch.Tensor, b: torch.Tensor, weights: list[float], *, symmetrize: bool = False
) -> tuple[dict[int, torch.Tensor], list[float]]:
    """Stream per-layer weighted means and split-half ratios directly from mmap'd half sums ``a``, ``b``
    without allocating a full-stack ``[L, d, d]`` copy."""
    w0, w1 = float(weights[0]), float(weights[1])
    w = w0 + w1
    n_l = int(a.shape[0])
    have_both = w0 > 0.0 and w1 > 0.0
    out: dict[int, torch.Tensor] = {}
    splits: list[float] = []
    for layer in range(n_l):
        al = a[layer]
        bl = b[layer]
        if w <= 0.0:
            mean = torch.full_like(al, float("nan"))
            denom = 0.0
        else:
            mean = (al + bl).div_(w)
            denom = float(mean.norm().item())
            if symmetrize:
                sym = (mean + mean.T).mul_(0.5)
                del mean
                mean = sym
        out[layer] = mean
        if have_both:
            diff = al.div(w0)
            diff.add_(bl, alpha=-1.0 / w1)
            splits.append(float(diff.norm().item()) / max(denom, 1e-12))
            del diff
        else:
            splits.append(float("nan"))
        del al, bl, mean
    return out, splits


def _prov_fit_dtype(prov: dict) -> str | None:
    """Extract ``fit_dtype`` from a lens provenance dict's ``config_json``, if recorded."""
    raw = prov.get("config_json")
    if not raw:
        return None
    try:
        dt = json.loads(raw).get("fit_dtype")
    except (TypeError, ValueError):
        return None
    return str(dt) if dt else None


def side_facts(fs, root: str, side: str) -> dict:
    """What ``write_lenses`` records of one side's lens files, from the provenance in a folder of them (local or on the
    Hub); empty where the files or their provenance are missing (the media lenses have none)."""
    a, b = (header(fs, f"{root}/{f}") for f in LENS_FILES[side])
    if not (a and b and a.get("provenance") and b.get("provenance")):
        return {}
    p, q = a["provenance"], b["provenance"]
    dt = _prov_fit_dtype(p) or _prov_fit_dtype(q)
    dt_field = {"fit_dtype": dt} if dt else {}
    if side == "s":
        extra = {}
        hh = header(fs, f"{root}/s-lens/hess.pt")
        if hh and hh.get("split_half"):
            extra |= _hess_split_facts(hh["split_half"], "s")
        return {"S_docs": p["n_prompts"], "S_mid": spread(p["split_half"]), "S_out": spread(q["split_half"])} | extra | dt_field
    repo, rev = p["dataset_id"].split("@")
    extra = {}
    for k, f in (("R_in", "r-lens/in.pt"), ("R_attn", "r-lens/attn.pt")):
        h = header(fs, f"{root}/{f}")
        if h and h.get("provenance"):
            extra[k] = spread(h["provenance"]["split_half"])
    hh = header(fs, f"{root}/r-lens/hess.pt")
    if hh and hh.get("split_half"):
        extra |= _hess_split_facts(hh["split_half"], "r")
    return ({"R_docs": p["n_prompts"], "R": spread(p["split_half"]), "R_mid": spread(q["split_half"]), "corpus": repo,
             "revision": rev, "rows_sha": p["rows_sha256"][:16], "t_max": p["t_max"]}
            | extra
            | ({"seq_lens": p["seq_lens"]} if p.get("seq_lens") else {})
            | ({"R_target": p["target_layer"]} if "target_layer" in p else {})
            | dt_field)


def cov_facts(fs, path: str) -> dict:
    """What ``write_cov`` records of a ``cov.pt`` (local or on the Hub); empty where absent."""
    h = header(fs, path)
    return {"docs": h["n_prompts"], "split": spread(h["split_half"]["in"] + h["split_half"]["mid"])} if h else {}


def _write_hess_file(
    side: str,
    hess_fit: Path,
    lens_fit: Path,
    expected_n_docs: list[int],
    h_targets: tuple[str, ...],
    out_path: Path,
    d: int,
    extra_meta: dict | None = None,
) -> dict[str, str]:
    """Stream symmetrized ``(Sigma_out, Sigma_in)`` and split-half stats from a canonical ``hess-{r,s}-*.pt`` fit."""
    if not hess_fit.exists():
        raise FileNotFoundError(f"missing canonical Hessian fit {hess_fit} for {lens_fit}")
    expected_lens = f"hess_{side}"
    h_saved = torch.load(hess_fit, weights_only=False, map_location="cpu", mmap=True)
    h_meta = h_saved["meta"]
    if h_meta.get("lens") != expected_lens:
        raise ValueError(
            f"invalid Hessian fit {hess_fit}: meta['lens']={h_meta.get('lens')!r} (expected {expected_lens!r})"
        )
    h_state = h_saved["state"]
    h_n_docs = [int(x) for x in h_state["n_docs"]]
    h_weights = [float(w) for w in h_state["weights"]]
    if sum(h_weights) <= 0.0 or h_n_docs != expected_n_docs:
        raise ValueError(
            f"invalid Hessian fit {hess_fit}: n_docs={h_n_docs}, weights={h_weights} "
            f"(expected n_docs={expected_n_docs}, weights > 0)"
        )
    h_sums = h_state["sums"]
    h_source = int(h_meta.get("source", 0))
    hess_payload: dict = {
        "lens": expected_lens,
        "n_prompts": sum(h_n_docs),
        "d_model": d,
        **(extra_meta or {}),
        "source_layers": {},
        "split_half": {},
    }
    for ht in h_targets:
        if (ht, "out", 0) not in h_sums or (ht, "in", 0) not in h_sums:
            raise KeyError(f"Hessian fit {hess_fit} missing target {ht!r} (expected {h_targets})")
        a_o = h_sums.pop((ht, "out", 0))
        b_o = h_sums.pop((ht, "out", 1))
        ho, split_o = _stream_mean_and_split(a_o, b_o, h_weights, symmetrize=True)
        del a_o, b_o
        a_i = h_sums.pop((ht, "in", 0))
        b_i = h_sums.pop((ht, "in", 1))
        hi, split_i = _stream_mean_and_split(a_i, b_i, h_weights, symmetrize=True)
        del a_i, b_i
        for layer in range(min(h_source, len(ho))):
            ho[layer].zero_()
            hi[layer].zero_()
        hess_payload["split_half"][f"{ht}_out"] = split_o
        hess_payload["split_half"][f"{ht}_in"] = split_i
        hess_payload[ht] = {"out": ho, "in": hi}
        hess_payload["source_layers"][ht] = list(range(len(ho)))
        del ho, hi
    split_facts = _hess_split_facts(hess_payload["split_half"], side)
    del h_saved, h_meta, h_state, h_sums
    torch.save(hess_payload, out_path)
    del hess_payload
    return split_facts


def write_lenses(model: str, out: Path, sides: tuple[str, ...] = ("r", "s"), *, carry_media: bool = True) -> dict:
    """Write the model's lens files under ``out`` (text, and for Gemma 4 image and audio) from its fits
    in ``data/fits/``; ``sides`` selects ``r``, ``s`` or both. With ``carry_media=False``, media modalities without
    local fits are skipped rather than downloaded from the Hub. Return what the card says about them."""
    stem, n_layers = registry.stem(model), registry.text_config(model).num_hidden_layers
    is_bar = registry.is_bar(model)
    last = n_layers - 1
    facts = {}
    for sub, corpus in [("", registry.lens_corpus(model))] + ([(f"{m}/", c) for m, c in MEDIA.items()] if registry.is_gemma4(model) else []):
        r_layers = n_layers if (registry.is_daughter(model) or is_bar) and (FITS / f"r-{stem}-L{n_layers}-{corpus}.pt").exists() else n_layers - 1
        fit = {"r": FITS / f"r-{stem}-L{r_layers}-{corpus}.pt", "s": FITS / f"s-{stem}-L{n_layers}-{corpus}.pt"}
        if sub and not carry_media and not any(fit[side].exists() for side in sides):
            continue
        key = sub.strip("/") or "text"
        info = {}
        d = None
        for side in sides:  # a lens not fitted here goes out as its home holds it (``carry``)
            want_files = LENS_FILES[side] + (BAR_R_FILES if side == "r" and is_bar else ())
            if not fit[side].exists() and carry(model, [sub + f for f in want_files], out):
                if sub == "" and not carry(model, [f"{side}-lens/hess.pt"], out):
                    raise FileNotFoundError(
                        f"missing canonical Hessian {side}-lens/hess.pt on Hub while carrying {model} {side}-lens"
                    )
                sf = side_facts(LocalFileSystem(), str(out / sub), side) or {f"{side.upper()}_carried": True}
                if side == "s" and "fit_dtype" in info:
                    sf = {k: v for k, v in sf.items() if k != "fit_dtype"}
                info |= sf
        if "r" in sides and fit["r"].exists():
            r = torch.load(fit["r"], weights_only=False, map_location="cpu", mmap=True)
            r_meta, r_state = r["meta"], r["state"]
            r_sums, r_n_docs, r_weights = r_state["sums"], [int(x) for x in r_state["n_docs"]], r_state["weights"]
            r_prompts = sum(r_n_docs)
            target = r_meta["layers"] - 1  # the penultimate layer's output (or final readout on Daughter/BAR)
            r_source = int(r_meta.get("source", 0))
            (out / sub / "r-lens").mkdir(parents=True, exist_ok=True)

            def _write_r_target(t_name: str, filename: str, *, include_last: bool = False) -> list[float]:
                nonlocal d
                jac, split = _stream_mean_and_split(r_sums[(t_name, 0)], r_sums[(t_name, 1)], r_weights)
                d = int(next(iter(jac.values())).shape[-1])
                want = r_meta["model_layers"] - (t_name == "out" and not (is_bar or r_meta.get("bar", False) or registry.is_daughter(model)))
                for layer in range(len(jac), want):
                    jac[layer] = torch.eye(d)
                for layer in range(min(r_source, len(jac))):
                    jac[layer] = torch.eye(d)
                if include_last and last not in jac:
                    jac[last] = torch.eye(d)
                prov = provenance(r_meta, r_state, t_name, split_half=split, target_layer=target)
                torch.save(
                    {"J": jac, "n_prompts": r_prompts, "source_layers": sorted(jac), "d_model": d}
                    | ({"provenance": prov} if prov else {}),
                    out / sub / "r-lens" / filename,
                )
                del jac
                return split

            split_out = _write_r_target("out", "lens.pt", include_last=True)
            split_mid = _write_r_target("mid", "mid.pt")
            info |= {"R_docs": r_prompts, "R": spread(split_out), "R_mid": spread(split_mid), "R_target": target}
            if r_dt := r_meta.get("dtype"):
                info["fit_dtype"] = str(r_dt)
            for extra_t in ("in", "attn"):
                if (extra_t, 0) in r_sums:
                    info[f"R_{extra_t}"] = spread(_write_r_target(extra_t, f"{extra_t}.pt"))
            if sub == "":
                corpus_rec = json.loads((CORPUS_DIR / r_meta["corpus"].replace(".jsonl", ".provenance.json")).read_text())
                info |= {"corpus": corpus_rec.get("repo", f"{model} (generated poems)"),
                         "revision": corpus_rec.get("revision", "generated"),
                         "rows_sha": r_meta["rows_sha256"][:16], "t_max": r_meta["seq_len"],
                         **({"seq_lens": r_meta["seq_lens"]} if r_meta.get("seq_lens") else {})}
            del r, r_meta, r_state, r_sums
            if sub == "":
                h_targets = ("out", "mid", "in", "attn") if is_bar else ("out", "mid")
                info |= _write_hess_file(
                    "r",
                    FITS / f"hess-r-{stem}-L{r_layers}-{corpus}.pt",
                    fit["r"],
                    r_n_docs,
                    h_targets,
                    out / sub / "r-lens" / "hess.pt",
                    d,
                    extra_meta={"target_layer": target},
                )
        copy_fit = FITS / f"copy-{stem}-L{n_layers}-{corpus}.pt"
        if "r" in sides and sub == "" and copy_fit.exists():
            from neuron_lens.models.custom.daughter.reads import CopyAccumulator
            cf = torch.load(copy_fit, weights_only=False, map_location="cpu")
            cacc = CopyAccumulator.from_state(cf["state"])
            (out / "copy-lens").mkdir(parents=True, exist_ok=True)
            torch.save({
                "meta": cf["meta"],
                "n_prompts": sum(cacc.n_docs),
                **{f"{k}_{t}": cacc.mean(k, t) for k in ("copy_gate", "copy_lag", "vocab_pre", "logp") for t in ("mid", "out")},
                "split_half": {f"{k}_{t}": [round(x, 4) for x in cacc.split_half(k, t)]
                               for k in ("copy_gate", "copy_lag", "vocab_pre", "logp") for t in ("mid", "out")},
            }, out / "copy-lens" / "lens.pt")
        elif "r" in sides and sub == "" and registry.is_daughter(model):
            carry(model, ["copy-lens/lens.pt"], out)
        if "s" in sides and fit["s"].exists():
            s = torch.load(fit["s"], weights_only=False, map_location="cpu", mmap=True)
            s_meta, s_state = s["meta"], s["state"]
            s_sums, s_n_docs, s_weights = s_state["sums"], [int(x) for x in s_state["n_docs"]], s_state["weights"]
            s_prompts = sum(s_n_docs)
            s_source = int(s_meta.get("source", 0))
            (out / sub / "s-lens").mkdir(parents=True, exist_ok=True)
            basis = s_state.get("basis")
            splits_s = {}
            for target_s in ("mid", "out"):
                k_dict, split_s = _stream_mean_and_split(s_sums[(target_s, 0)], s_sums[(target_s, 1)], s_weights)
                d = d or int(next(iter(k_dict.values())).shape[0])
                for layer in range(min(s_source, len(k_dict))):
                    k_dict[layer] = torch.eye(d, int(k_dict[layer].shape[-1]))
                prov = provenance(s_meta, s_state, target_s, split_half=split_s)
                torch.save(
                    {"K": k_dict, "n_prompts": s_prompts, "layers": sorted(k_dict), "d_model": d}
                    | ({"basis": basis.clone()} if basis is not None else {})
                    | ({"provenance": prov} if prov else {}),
                    out / sub / "s-lens" / f"{target_s}.pt",
                )
                splits_s[target_s] = split_s
                del k_dict
            info |= {"S_docs": s_prompts, "S_mid": spread(splits_s["mid"]), "S_out": spread(splits_s["out"])}
            if (s_dt := s_meta.get("dtype")) and "fit_dtype" not in info:
                info["fit_dtype"] = str(s_dt)
            if basis is not None:
                info["basis"] = int(basis.shape[0])
            del s, s_meta, s_state, s_sums
            if sub == "":
                info |= _write_hess_file(
                    "s",
                    FITS / f"hess-s-{stem}-L{n_layers}-{corpus}.pt",
                    fit["s"],
                    s_n_docs,
                    ("mid", "out"),
                    out / sub / "s-lens" / "hess.pt",
                    d,
                )
        if info:
            facts[key] = info
            print(f"{time.strftime('%H:%M:%S')} {stem} {key} {'+'.join(sides)} lenses written", flush=True)
    return facts


def carry(model: str, files: list[str], out: Path) -> bool:
    """Stage ``files`` (paths in the model's lens folder) under ``out``, for a lens not fitted here, as the model's home
    holds them (a lens fitted and sent from another machine); False where it lacks any."""
    from huggingface_hub import hf_hub_download
    stem = registry.stem(model)
    lens_repo, _, branch = homes(model)
    try:
        srcs = [Path(hf_hub_download(lens_repo, f"{stem}/{f}", revision=branch)) for f in files]
    except (EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError):
        return False
    for f, src in zip(files, srcs):
        dst = out / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.unlink(missing_ok=True)
        try:
            os.link(src.resolve(), dst)
        except OSError:
            shutil.copy(src, dst)
    return True


def write_cov(model: str, out: Path) -> dict:
    """Write ``out / "cov.pt"`` from the model's full-covariance fit (as released, where it was not fitted here);
    return what the card says about it, or empty if neither exists."""
    from neuron_lens.estimator import metric
    cov_fit = FITS / f"{metric.fit_name(model)}.pt"
    if not cov_fit.exists():
        if not carry(model, ["cov.pt"], out):
            return {}
        return cov_facts(LocalFileSystem(), str(out / "cov.pt")) or {"carried": True}
    saved = torch.load(cov_fit, weights_only=False, map_location="cpu", mmap=True)
    state = saved["state"]
    sums = state["sums"]
    docs = sum(int(x) for x in state["n_docs"])
    n0 = float(sums["n"][0].item())
    n1 = float(sums["n"][1].item())
    n_tot = n0 + n1
    positions = int(sums["n"].sum())
    work = torch.device("cpu")
    have_both = n0 > 0.0 and n1 > 0.0
    cov: dict[str, torch.Tensor] = {}
    sh: dict[str, list[float]] = {}
    for p in ("in", "mid"):
        src_m = sums.pop(p)
        src_xx = sums.pop(f"{p}_xx")
        L_p, d = int(src_m.shape[1]), int(src_m.shape[2])
        out_dt = torch.float64 if src_m.dtype == torch.float64 else torch.float32
        res = torch.empty(L_p, d, d, dtype=out_dt, device="cpu")
        sh_p: list[float] = []
        if n_tot <= 0.0:
            res.fill_(float("nan"))
            sh_p = [float("nan")] * L_p
        else:
            for l in range(L_p):
                s_m0 = src_m[0, l].to(work, dtype=torch.float64)
                s_m1 = src_m[1, l].to(work, dtype=torch.float64)
                s_xx0 = src_xx[0, l].to(work, dtype=torch.float64)
                s_xx1 = src_xx[1, l].to(work, dtype=torch.float64)
                mm = (s_m0 + s_m1) / n_tot
                cm = (s_xx0 + s_xx1) / n_tot - torch.outer(mm, mm)
                cm = 0.5 * (cm + cm.T)
                res[l] = cm.to(device="cpu", dtype=out_dt)
                if have_both:
                    m0 = s_m0 / n0
                    m1 = s_m1 / n1
                    c0 = s_xx0 / n0 - torch.outer(m0, m0)
                    c1 = s_xx1 / n1 - torch.outer(m1, m1)
                    c0 = 0.5 * (c0 + c0.T)
                    c1 = 0.5 * (c1 + c1.T)
                    sh_p.append(float(((c0 - c1).norm() / cm.norm().clamp_min(metric.TINY)).item()))
                    del m0, m1, c0, c1
                else:
                    sh_p.append(float("nan"))
                del s_m0, s_m1, s_xx0, s_xx1, mm, cm
        del src_m, src_xx
        cov[p] = res
        sh[p] = sh_p
    del sums, state, saved
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"in": cov["in"], "mid": cov["mid"], "n_prompts": docs,
                "positions": positions,
                "split_half": sh}, out / "cov.pt")
    del cov
    print(f"{time.strftime('%H:%M:%S')} {registry.stem(model)} cov written", flush=True)
    return {"docs": docs, "split": spread(sh["in"] + sh["mid"])}


def write_kq_basis(model: str, out: Path) -> bool:
    """Stage ``out / "kq-basis.pt"`` from ``data/fits/kq_basis_<model>.pt`` (or carry from the lens repo); False if absent."""
    from neuron_lens.units import kq as kq_neurons
    src = kq_neurons.basis_path(model)
    if not src.exists():
        return carry(model, ["kq-basis.pt"], out)
    out.mkdir(parents=True, exist_ok=True)
    link(src, out / "kq-basis.pt")
    print(f"{time.strftime('%H:%M:%S')} {registry.stem(model)} kq-basis staged", flush=True)
    return True


def write_ov_basis(model: str, out: Path) -> bool:
    """Stage ``out / "ov-basis.pt"`` from ``data/fits/ov_basis_<model>.pt`` (or carry from the lens repo); False if absent."""
    from neuron_lens.units import ov as ov_neurons
    src = ov_neurons.basis_path(model)
    if not src.exists():
        return carry(model, ["ov-basis.pt"], out)
    out.mkdir(parents=True, exist_ok=True)
    link(src, out / "ov-basis.pt")
    print(f"{time.strftime('%H:%M:%S')} {registry.stem(model)} ov-basis staged", flush=True)
    return True


def catalog_files(model: str) -> list[tuple[Path, str]]:
    """The model's catalog as this machine holds it: ``(local source, path in the model's folder)`` for every table
    (``TABLES``, coalesced ``graph/L*.parquet``, Gemma 4's optimised media reads and media documents) and top-level /
    plain files (``units.parquet``, ``layers.parquet``, ``docs.parquet``, ``manifest.json``, ``token_counts.pt``,
    ``causal/causal.pt``)."""
    base, stem = catalog_dir(model), registry.stem(model)
    files = []
    for side, tables in TABLES.items():
        for t in tables:
            if side in SHARDED:
                files += [(p, f"{side}/{t}/{p.name}") for p in sorted((base / side / t).glob("L*.parquet"))]
            elif (base / side / f"{t}.parquet").exists():
                files.append((base / side / f"{t}.parquet", f"{side}/{t}.parquet"))
    files += [(p, f"mlp_neurons/{p.name}") for p in sorted((base / "mlp_neurons").glob("*_optimised.parquet"))]
    if (base / "graph").is_dir():
        files += [(p, f"graph/{p.name}") for p in sorted((base / "graph").glob("L[0-9]*.parquet"))
                  if p.stem[1:].isdigit()]
    plain = [(base / "units.parquet", "units.parquet"), (base / "docs.parquet", "docs.parquet"),
             (base / "layers.parquet", "layers.parquet"), (base / "manifest.json", "manifest.json"),
             (registry.counts_path(model), "token_counts.pt"), (DATA / "causal" / f"{stem}-causal.pt", "causal/causal.pt")]
    return files + [(p, rel) for p, rel in plain if p.exists()] + [(p, f"media/{p.name}") for p in sorted((base / "media").glob("*_docs.parquet"))]


def geometry(model: str) -> dict:
    """What a card says about the model's shape: layers, width, MLP neurons a layer (every expert's, a sparse model's), the
    head grid's width (``total_heads`` where layers differ), the experts."""
    cfg, geo = registry.text_config(model), model_geo.layout(model)
    max_h, total_h = model_geo.max_heads(model), sum(l.q_heads for l in geo)
    _, stack = anatomy.skeleton(model)
    g = {"model": model, "dir": registry.stem(model), "layers": cfg.num_hidden_layers, "d_model": cfg.hidden_size,
         "mlp_neurons": experts.stack_width(stack), "heads": max_h}
    if total_h != cfg.num_hidden_layers * max_h:
        g["total_heads"] = total_h
    sparse_layer = next((l for l in stack.layers if experts.sparse(l)), None)
    if sparse_layer is not None:
        g["experts"] = int(sparse_layer.mlp.experts.num_experts)
        g["expert_width"] = int(sparse_layer.mlp.experts.intermediate_dim)
    return g


def record(model: str, lenses: dict | None = None, scale: dict | None = None, catalog: dict | None = None,
           held: dict | None = None, *, write: bool = True, base: dict | None = None) -> dict:
    """Merge into the model's release record (``data/summary/release_<model>.json``) over its geometry, write it
    (when ``write=True``) and return it: ``lenses``, ``write_lenses``' facts by modality (a side fitted here replaces
    the record's; a carried side keeps the facts the record had); ``scale``, ``write_cov``'s (the same); ``catalog``,
    ``catalog_facts``'; ``held``, whether its home holds its lenses and its catalog (``hub_facts``), which the cards
    list."""
    path = SUMMARY / f"release_{registry.stem(model)}.json"
    seed = dict(base) if base is not None else (json.loads(path.read_text()) if path.exists() else {})
    facts = seed | geometry(model)
    if lenses:
        prev = {k: dict(v) for k, v in facts.get("lenses", {}).items()}
        for k, v in lenses.items():
            old = prev.get(k, {})
            merged = {
                x: y for x, y in old.items()
                if not (
                    (x.split("_")[0] in ("R", "S") and f"{x[0]}_docs" in v)
                    or (x.split("_")[0] in ("H", "HR") and "R_docs" in v)
                    or (x.split("_")[0] == "HS" and "S_docs" in v)
                )
            } | v
            if "R_docs" not in v and "S_docs" in v and "R_docs" in old and "fit_dtype" in old:
                merged["fit_dtype"] = old["fit_dtype"]
            prev[k] = merged
        facts["lenses"] = prev
    if scale:
        facts["scale"] = facts.get("scale", {}) | scale if scale.get("carried") else scale
    if catalog:
        facts |= catalog
    if held:
        facts["held"] = facts.get("held", {}) | held
    if write:
        path.write_text(json.dumps(facts, indent=1) + "\n")
    return facts


def catalog_facts(model: str, root: str, fs, causal: Path | None = None) -> dict:
    """What the card says about the model's catalog at ``root`` on ``fs`` (this machine's staging, or the model's folder
    on the Hub through ``HfFileSystem``, read through the parquet files' footers): its viewer configs with row counts,
    its documents and positions, its kept tokens (the token table's rows, else this machine's counts) and, with
    ``causal``, the size of its causal sample."""
    stem = registry.stem(model)
    have = {p[len(root) + 1:]: p for p in fs.find(root)}

    def rows(path: str) -> int:
        with fs.open(path) as f:
            return pq.ParquetFile(f).metadata.num_rows

    found = []  # [table_config, glob, what, paths]
    if "units.parquet" in have:
        found.append(["units", f"{stem}/units.parquet", TOP_TABLES["units"], [have["units.parquet"]]])
    if graph_paths := [have[p] for p in sorted(fnmatch.filter(have, "graph/L[0-9]*.parquet"))
                       if Path(p).stem[1:].isdigit()]:
        found.append(["graph", f"{stem}/graph/L*.parquet", TOP_TABLES["graph"], graph_paths])
    if "layers.parquet" in have:
        found.append(["layers", f"{stem}/layers.parquet", TOP_TABLES["layers"], [have["layers.parquet"]]])
    if "docs.parquet" in have:
        found.append(["docs", f"{stem}/docs.parquet", TOP_TABLES["docs"], [have["docs.parquet"]]])
    who = labeller(registry.family(model))
    for side, tables in TABLES.items():
        for t, what in tables.items():
            pat = f"{side}/{t}/L*.parquet" if side in SHARDED else f"{side}/{t}.parquet"
            paths = [have[p] for p in sorted(fnmatch.filter(have, pat))]
            if paths:
                glob = f"{stem}/{side}/{t}/*.parquet" if side in SHARDED else f"{stem}/{side}/{t}.parquet"
                desc = what.replace("Claude Haiku 5.5", who) if t == "labels" else what
                found.append([f"{side.replace('_', '-')}-{t.replace('_', '-')}", glob, desc, paths])
        if side == "mlp_neurons":
            for m, what in OPTIMISED.items():
                if (p := f"mlp_neurons/{m}_optimised.parquet") in have:
                    found.append([f"mlp-neurons-{m.replace('_', '-')}-optimised", f"{stem}/{p}", what, [have[p]]])
    for p in sorted(fnmatch.filter(have, "media/*_docs.parquet")):
        mod = Path(p).stem.removesuffix("_docs").replace("_", "-")
        found.append([f"media-{mod}-docs", f"{stem}/{p}", f"source document metadata and links for {mod} exemplars", [have[p]]])
    with ThreadPoolExecutor(8) as pool:
        configs = [[c, glob, what, sum(pool.map(rows, paths))] for c, glob, what, paths in found]
    facts: dict = {"configs": configs}
    if "docs.parquet" in have:
        with fs.open(have["docs.parquet"]) as f:
            tokens = pq.read_table(f, columns=["tokens"]).column(0).to_numpy()
        facts |= {"docs": len(tokens), "positions": int((tokens - 1).sum())}
    if "manifest.json" in have:
        try:
            with fs.open(have["manifest.json"], "rb") as f:
                manifest = json.loads(f.read())
            if fv := manifest.get("format_version"):
                facts["format_version"] = fv
        except Exception:
            pass
    if "tokens/reads.parquet" in have:
        facts["kept"] = rows(have["tokens/reads.parquet"])
    elif registry.counts_path(model).exists():
        facts["kept"] = len(kept(model))
    if causal is not None and causal.exists():
        facts["causal_picks"] = len(torch.load(causal, weights_only=False, map_location="cpu", mmap=True)["picks"])
    return facts


def hub_facts(model: str, *, write: bool = True) -> dict:
    """The model's record with its text lenses', scale's and catalog's facts read from its home on the Hub, where the
    boxes send them: the lenses' from their provenance, without their matrices."""
    lens_repo, dataset, branch = homes(model)
    at, stem = f"@{branch}" if branch else "", registry.stem(model)
    lroot, root = f"{lens_repo}{at}/{stem}", f"datasets/{dataset}{at}/{stem}"
    fs = HfFileSystem()
    with ThreadPoolExecutor(3) as pool:
        r, s, scale = pool.map(lambda job: job(), (
            lambda: side_facts(fs, lroot, "r"), lambda: side_facts(fs, lroot, "s"),
            lambda: cov_facts(fs, f"{lroot}/cov.pt")))
    try:
        held = fs.exists(f"{root}/docs.parquet")
    except Exception:  # a family repo not made yet
        held = False
    return record(model, lenses={"text": s | r} if r or s else None, scale=scale or None,
                  catalog=catalog_facts(model, root, fs) if held else None, held={"lenses": bool(r or s), "catalog": held},
                  write=write)


def remote_changes(repo: str, repo_type: str, built: list[str], stale: list[str], root: Path, stem: str, branch: str | None) -> None:
    """Print what uploading ``built`` (paths in the staged ``root``) would do to ``repo``'s ``stem`` folder at ``branch``: the
    files it would add and change in size, and those it would delete, every file matching ``stale`` that the staging lacks."""
    api = HfApi()
    try:
        refs = {b.name for b in api.list_repo_refs(repo, repo_type=repo_type).branches}
        rev = branch if branch in refs else "main"
        remote = {f.path: f.size for f in api.list_repo_tree(repo, repo_type=repo_type, revision=rev, recursive=True)
                  if hasattr(f, "size") and f.path.startswith(f"{stem}/")}
    except RepositoryNotFoundError:
        rev, remote = "(new)", {}
    gone = sorted(set(filter_repo_objects(list(remote), allow_patterns=stale)) - set(built))
    new = [p for p in built if p not in remote]
    changed = [p for p in built if p in remote and remote[p] != (root / p).stat().st_size]
    print(f"{repo}@{rev}, {stem}: {len(built)} files, {len(new)} new, {len(changed)} of another size, {len(gone)} to delete")
    for p in gone:
        print(f"  delete {p}")


def copy_branch(repo: str, repo_type: str, stem: str, src: str, dst: str | None, dry_run: bool) -> None:
    """The model's folder in ``repo`` as its branch ``src`` holds it, onto ``dst`` (default main), copied on the Hub; what
    ``dst`` has in that folder and ``src`` lacks is deleted. With ``dry_run``, what that would add, change in size and delete."""
    api = HfApi()

    def files(rev: str | None) -> dict:
        try:
            return {f.path: f.size for f in api.list_repo_tree(repo, repo_type=repo_type, revision=rev, path_in_repo=stem,
                                                               recursive=True) if hasattr(f, "size")}
        except (RemoteEntryNotFoundError, EntryNotFoundError, RevisionNotFoundError):
            return {}

    have, want = files(dst), files(src)
    if repo_type == "dataset":
        want = {
            p: sz for p, sz in want.items()
            if not (fnmatch.fnmatch(p, f"{stem}/graph/context_*.parquet")
                    or fnmatch.fnmatch(p, f"{stem}/graph/weights_*.parquet"))
        }
    if not want:
        raise SystemExit(f"{repo}@{src} holds no {stem}/")
    new = [p for p in want if p not in have]
    changed = [p for p in want if p in have and have[p] != want[p]]
    gone = [p for p in have if p not in want]
    print(f"{repo}, {stem}: {len(want):,} files ({sum(want.values()) / 1e9:.1f} GB) from {src} onto {dst or 'main'}: "
          f"{len(new):,} new, {len(changed):,} changed in size, {len(gone):,} deleted", flush=True)
    for name, paths in (("new", new), ("changed", changed), ("deleted", gone)):
        for p in paths[:5]:
            print(f"  {name}: {p}")
    if dry_run:
        return
    api.create_commit(repo, repo_type=repo_type, revision=dst, commit_message=f"{stem}: from {src}",
                      operations=[CommitOperationCopy(p, p, src_revision=src) for p in want] + [CommitOperationDelete(p) for p in gone])




# ---------------------------------------------------------------- the release

def upload_tables(model: str, tables: list[str], branch: str | None = None) -> None:
    """``tables`` of the model's catalog, as they are, to its dataset (``homes``; ``branch`` overrides the home's). A
    table is its ``mlp_neurons/<t>/``, ``ov_neurons/<t>/``, ``qk_neurons/<t>/``, ``k_neurons/<t>/``, ``q_neurons/<t>/``
    shards, ``heads/<t>.parquet``, ``experts/<t>.parquet``, and ``mlp_neurons/<t>_optimised.parquet``, whichever exist
    (``reads`` includes ``experts/shared.parquet``); ``index`` is ``units.parquet``, ``tokens/units.parquet``,
    ``layers.parquet``, ``manifest.json``, and coalesced ``graph/L*.parquet`` (deleting any stale uncoalesced
    ``graph/context_*.parquet`` / ``graph/weights_*.parquet`` shards on the Hub); ``edges`` is ``layers.parquet`` and
    ``manifest.json`` (graph shards are uploaded only after coalescing via ``index`` or ``all``); ``docs`` is
    ``docs.parquet``, ``layers.parquet``, and ``manifest.json``; ``media`` the media documents; ``tokens`` the token
    tables; ``files`` the plain files (documents, metadata, ``token_counts.pt``, the causal sample, media documents);
    ``all`` every table and file the model has here without committing in-tree files twice (deleting stale uncoalesced
    graph shards on the Hub)."""
    stem, api = registry.stem(model), HfApi()
    _, dataset, home = homes(model)
    branch = branch or home
    api.create_repo(dataset, repo_type="dataset", private=True, exist_ok=True)
    if branch:
        api.create_branch(dataset, repo_type="dataset", branch=branch, exist_ok=True)
    named = {"docs": ["docs.parquet", "layers.parquet", "manifest.json"],
             "layers": ["layers.parquet", "manifest.json"],
             "units": ["units.parquet", "layers.parquet", "manifest.json"],
             "index": ["units.parquet", "tokens/units.parquet", "layers.parquet", "manifest.json", "graph/L[0-9]*.parquet"],
             "graph": ["graph/L[0-9]*.parquet"],
             "edges": ["layers.parquet", "manifest.json"],
             "media": ["media/*_docs.parquet"],
             "tokens": ["tokens/*.parquet"],
             "all": ["*.parquet", "manifest.json"]}
    base_dir = catalog_dir(model)
    if "files" in tables or "all" in tables:
        if base_dir.is_dir():
            metadata.write_manifest(model)
        base_resolved = base_dir.resolve()
        if "all" in tables:
            # In-tree catalog files (docs.parquet, layers.parquet, manifest.json, media/*_docs.parquet) are uploaded
            # once in the upload_folder commit below; only out-of-tree plain files (token_counts.pt, causal.pt) go here.
            plain = [(src, dest) for src, dest in catalog_files(model) if not src.resolve().is_relative_to(base_resolved)]
        else:
            plain = [(src, dest) for src, dest in catalog_files(model) if not dest.endswith(".parquet") or dest.startswith("media/")
                     or dest in ("docs.parquet", "layers.parquet")]
        if plain:
            api.create_commit(dataset, repo_type="dataset", revision=branch, commit_message=f"{stem}: files",
                              operations=[CommitOperationAdd(f"{stem}/{dest}", src) for src, dest in plain])
    if rest := [t for t in tables if t != "files"]:
        pats = list(dict.fromkeys(
            p for t in rest for p in named.get(t, [f"mlp_neurons/{t}/L*.parquet", f"ov_neurons/{t}/L*.parquet",
                                                   f"qk_neurons/{t}/L*.parquet", f"k_neurons/{t}/L*.parquet",
                                                   f"q_neurons/{t}/L*.parquet", f"heads/{t}.parquet",
                                                   f"experts/{t}.parquet", f"mlp_neurons/{t}_optimised.parquet",
                                                   *(["experts/shared.parquet"] if t == "reads" else [])])
        ))
        # HfApi.upload_folder matches allow/ignore/delete_patterns relative to path_in_repo (stem/).
        ignore_pats = ["graph/context_*.parquet", "graph/weights_*.parquet"]
        delete_pats: list[str] = []
        has_coalesced_graph = (base_dir / "graph").is_dir() and any(
            p.stem[1:].isdigit() for p in (base_dir / "graph").glob("L[0-9]*.parquet")
        )
        if "index" in rest or ("all" in rest and has_coalesced_graph):
            delete_pats += ["graph/context_*.parquet", "graph/weights_*.parquet"]
        if ("index" in rest or "all" in rest) and has_coalesced_graph:
            delete_pats += [
                "*/edges/*.parquet",
                "*/sources/*.parquet",
                "heads/edges.parquet",
                "heads/sources.parquet",
                "experts/edges.parquet",
                "experts/sources.parquet",
            ]
        api.upload_folder(repo_id=dataset, repo_type="dataset", revision=branch, folder_path=base_dir, path_in_repo=stem,
                          allow_patterns=pats, ignore_patterns=ignore_pats, delete_patterns=delete_pats or None,
                          commit_message=f"{stem}: {', '.join(rest)}")
    print(f"{time.strftime('%H:%M:%S')} {stem}: {', '.join(tables)} on {dataset}@{branch or 'main'}", flush=True)


def upload_lenses(model: str, sides: tuple[str, ...], branch: str | None = None) -> None:
    """The model's 4.0 lens files to its lens repo (``homes``): the R-lens of record from its penultimate fit here,
    the S-lens and the covariance from their fits here or as released (``write_lenses``, ``write_cov``); what the card says
    about them goes into the model's release record."""
    valid = {"r", "s", "cov", "kq", "ov"}
    unknown = set(sides) - valid
    if unknown:
        raise ValueError(f"unknown --lenses entries: {sorted(unknown)} (expected subset of {sorted(valid)})")
    stem, api = registry.stem(model), HfApi()
    repo, _, home = homes(model)
    branch = branch or home
    out = DATA / "release" / "upload" / stem
    shutil.rmtree(out, ignore_errors=True)
    lens_sides = tuple(s for s in sides if s in ("r", "s"))
    facts = write_lenses(model, out, sides=lens_sides, carry_media=False) if lens_sides else {}
    scale = write_cov(model, out) if "cov" in sides else {}
    has_kq = write_kq_basis(model, out) if "kq" in sides else False
    has_ov = write_ov_basis(model, out) if "ov" in sides else False
    pats = (["r-lens/**", "*/r-lens/**"] if "r" in sides and any(out.glob("**/r-lens/*")) else []) + \
           (["copy-lens/**"] if "r" in sides and (out / "copy-lens").exists() else []) + \
           (["s-lens/**", "*/s-lens/**"] if "s" in sides and any(out.glob("**/s-lens/*")) else []) + \
           (["cov.pt"] if "cov" in sides and (out / "cov.pt").exists() else []) + \
           (["kq-basis.pt"] if has_kq else []) + \
           (["ov-basis.pt"] if has_ov else [])
    if not pats:
        shutil.rmtree(out, ignore_errors=True)
        print(f"{time.strftime('%H:%M:%S')} {stem}: nothing to upload for {', '.join(sides)}", flush=True)
        return
    api.create_repo(repo, private=True, exist_ok=True)
    if branch:
        api.create_branch(repo, branch=branch, exist_ok=True)
    delete_pats = ["scale.pt"] if "cov" in sides and (out / "cov.pt").exists() else None
    api.upload_folder(repo_id=repo, folder_path=out, path_in_repo=stem, revision=branch, allow_patterns=pats,
                      delete_patterns=delete_pats, commit_message=f"{stem}: {', '.join(sides)} (4.0)")
    shutil.rmtree(out, ignore_errors=True)
    record(model, lenses=facts or None, scale=scale or None)
    print(f"{time.strftime('%H:%M:%S')} {stem}: {', '.join(sides)} on {repo}@{branch or 'main'}: {json.dumps(facts)}", flush=True)


def release_stubs(dry_run: bool) -> None:
    """The 2.x repos' names as stubs pointing to each family's repos, once the Qwen3 repos have been renamed away from
    them: refused while either still holds a model's files."""
    api, date, root = HfApi(), time.strftime("%Y-%m-%d"), DATA / "release-stubs"
    for repo, kind, dataset in ((REPO, "model", False), (DATASET, "dataset", True)):
        (root / kind).mkdir(parents=True, exist_ok=True)
        (root / kind / "README.md").write_text(stub_card(dataset, date))
        if dry_run:
            print(f"dry run: {repo}'s stub card in {root / kind}")
            continue
        try:  # a renamed repo's old name redirects to it: the stub is a new repo under that name
            real = api.repo_info(repo, repo_type=kind).id == repo
        except RepositoryNotFoundError:
            real = False
        held = [p for p in api.list_repo_files(repo, repo_type=kind) if p not in ("README.md", ".gitattributes")] if real else []
        if held:
            raise SystemExit(f"{repo} still holds {len(held):,} files ({held[0]}, ...): rename it to its family's name first")
        if not real:
            api.create_repo(repo, repo_type=kind, private=False)  # public: it says where the 2.x files went
        if api.repo_info(repo, repo_type=kind).id != repo:
            raise SystemExit(f"{repo} still resolves to another repo: no stub")
        api.upload_file(path_or_fileobj=root / kind / "README.md", path_in_repo="README.md", repo_id=repo, repo_type=kind,
                        commit_message="Moved: a card pointing to each family's repo")
        print(f"{time.strftime('%H:%M:%S')} {repo}: stub card", flush=True)


def squash(model: str, dry_run: bool) -> None:
    """The model's family repos each to one commit, main as it stands, and the files only their history held deleted for
    good: the Hub keeps every LFS file a repo's history holds, so a replaced table or lens costs its size again. Other
    branches, tags and the dataset viewer's converted refs keep their files; a file pushed in the last day is kept too,
    since an upload pushes its files before its commit. The catalog card names the lens repo's revision, which moves:
    rebuild the cards after (``--parts ""``)."""
    api, cutoff = HfApi(), time.time() - 86400
    for repo, kind in zip(registry.homes(model)[:2], ("model", "dataset")):
        commits = len(api.list_repo_commits(repo, repo_type=kind))
        if commits > 1 and not dry_run:
            api.super_squash_history(repo, repo_type=kind, commit_message="Current release (history squashed)")
        refs = api.list_repo_refs(repo, repo_type=kind)
        revs = [r.name for r in (*refs.branches, *refs.tags)] + [r.ref for r in refs.converts or []]
        held = {f.lfs.sha256 for rev in revs for f in api.list_repo_tree(repo, repo_type=kind, revision=rev, recursive=True)
                if getattr(f, "lfs", None)}
        gone = [f for f in api.list_lfs_files(repo, repo_type=kind) if f.file_oid not in held and f.pushed_at.timestamp() < cutoff]
        print(f"{time.strftime('%H:%M:%S')} {repo}: {commits} commits{'' if dry_run else ', squashed'}; {len(gone)} files only "
              f"history held, {sum(f.size for f in gone) / 1e9:.1f} GB{'' if dry_run else ', deleted'}", flush=True)
        for i in range(0, 0 if dry_run else len(gone), 500):
            api.permanently_delete_lfs_files(repo, gone[i:i + 500], repo_type=kind)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="lenses,catalog", help=f"what to build and upload: {', '.join(PARTS)}; empty for the cards alone")
    ap.add_argument("--branch", default=None, help="the branch of the family's repos to upload to (default: the home's)")
    ap.add_argument("--tables", default=None, help="only these catalog tables (or all), to the model's home "
                                                   "(homes; --branch overrides), without the cards")
    ap.add_argument("--lenses", default=None, help="only these lens files (r, s, cov, kq, ov), to the model's home "
                                                   "(homes; --branch overrides), without the cards")
    ap.add_argument("--dry-run", action="store_true", help="build the files and cards, list what the upload would delete or change, upload nothing")
    ap.add_argument("--from-branch", default=None, help="release the model's folders as this branch of the family's repos holds "
                                                        "them, not this machine's: copied on the Hub")
    ap.add_argument("--hub-facts", action="store_true", help="refresh every family model's catalog facts from its home first")
    ap.add_argument("--stubs", action="store_true", help="the 2.x repos' names as stubs pointing to each family's repos")
    ap.add_argument("--squash", action="store_true", help="the family's repos to one commit each, the files only history held deleted")
    args = ap.parse_args()
    if args.squash:
        squash(MODEL, args.dry_run)
        return
    if args.tables is not None:
        upload_tables(MODEL, args.tables.split(","), args.branch)
        return
    if args.lenses is not None:
        upload_lenses(MODEL, tuple(s.strip() for s in args.lenses.split(",") if s.strip()), args.branch)
        return
    if args.stubs:
        release_stubs(args.dry_run)
        return
    parts = set(filter(None, args.parts.split(",")))
    if parts - set(PARTS):
        raise ValueError(f"unknown parts: {parts - set(PARTS)}")
    if args.from_branch and parts & {"r", "s", "cov", "kq", "ov"}:
        raise ValueError("--from-branch copies whole folders: --parts lenses, catalog or both")
    fam, stem = registry.family(MODEL), registry.stem(MODEL)
    if MODEL not in FAMILY_MODELS[fam]:
        raise ValueError(f"{MODEL} is not among {fam}'s models (FAMILY_MODELS)")
    lens_repo, dataset, home = homes(MODEL)
    branch = args.branch or home
    api = HfApi()

    write_rec = not args.dry_run
    overrides: dict[str, dict] = {}
    for m in FAMILY_MODELS[fam] if args.hub_facts else ():  # one model at a time: the Hub rate-limits file reads
        if m == MODEL or (SUMMARY / f"release_{registry.stem(m)}.json").exists():
            overrides[m] = hub_facts(m, write=write_rec)

    # The model's lens files, then the catalog's, staged as the repos lay them out.
    lens_root, data_root = DATA / "release" / fam / "lenses", DATA / "release" / fam / "catalog"
    sides = ("r", "s") if "lenses" in parts else tuple(s for s in ("r", "s") if s in parts)
    lens_files = []
    if not args.from_branch:
        if sides:
            shutil.rmtree(lens_root / stem, ignore_errors=True)
            overrides[MODEL] = record(MODEL, lenses=write_lenses(MODEL, lens_root / stem, sides=sides),
                                      write=write_rec, base=overrides.get(MODEL))
        if parts & {"lenses", "cov"}:
            if sc := write_cov(MODEL, lens_root / stem):
                overrides[MODEL] = record(MODEL, scale=sc, write=write_rec, base=overrides.get(MODEL))
        has_kq = write_kq_basis(MODEL, lens_root / stem) if parts & {"lenses", "kq"} else False
        has_ov = write_ov_basis(MODEL, lens_root / stem) if parts & {"lenses", "ov"} else False
        lens_files = ([f"{stem}/**"] if "lenses" in parts else
                      ([f"{stem}/r-lens/**", f"{stem}/*/r-lens/**"] if "r" in parts else []) +
                      ([f"{stem}/copy-lens/**"] if "r" in parts and (lens_root / stem / "copy-lens").exists() else []) +
                      ([f"{stem}/s-lens/**", f"{stem}/*/s-lens/**"] if "s" in parts else []) +
                      ([f"{stem}/cov.pt"] if "cov" in parts and (lens_root / stem / "cov.pt").exists() else []) +
                      ([f"{stem}/kq-basis.pt"] if has_kq else []) +
                      ([f"{stem}/ov-basis.pt"] if has_ov else []))
    elif parts & {"lenses", "r", "s", "cov", "kq", "ov"}:
        fs = HfFileSystem()
        lroot = f"{lens_repo}@{args.from_branch}/{stem}"
        r = side_facts(fs, lroot, "r")
        s = side_facts(fs, lroot, "s")
        sc = cov_facts(fs, f"{lroot}/cov.pt")
        overrides[MODEL] = record(MODEL, lenses={"text": s | r} if r or s else None, scale=sc or None,
                                  write=write_rec, base=overrides.get(MODEL))
    built = []
    if "catalog" in parts:
        if args.from_branch:
            overrides[MODEL] = record(MODEL, catalog=catalog_facts(MODEL, f"datasets/{dataset}@{args.from_branch}/{stem}", HfFileSystem()),
                                      write=write_rec, base=overrides.get(MODEL))
        else:
            base = catalog_dir(MODEL)
            if (base / "graph").is_dir() and any((base / "graph").glob("*_L*.parquet")):
                coalesced = graph.coalesce(MODEL)
                print(f"{time.strftime('%H:%M:%S')} {stem}: coalesced graph into {len(coalesced)} layer shards", flush=True)
            if (base / "mlp_neurons").is_dir():
                if not (base / "units.parquet").exists():
                    print(f"{time.strftime('%H:%M:%S')} {stem}: note: units.parquet is missing "
                          "(run scripts/pipeline/index.py to build units.parquet and tokens/units.parquet)", flush=True)
                metadata.write_layers_table(MODEL)
                metadata.write_manifest(MODEL)
            files = catalog_files(MODEL)
            if not any(rel.startswith("mlp_neurons/") for _, rel in files):
                raise SystemExit(f"{catalog_dir(MODEL)} has no MLP neuron tables, and the release would delete the Hub's: "
                                 "download the model's catalog folder here first, or release a branch with --from-branch")
            shutil.rmtree(data_root / stem, ignore_errors=True)
            for src, rel in files:
                link(src, data_root / stem / rel)
            overrides[MODEL] = record(MODEL, catalog=catalog_facts(MODEL, str(data_root / stem), LocalFileSystem(),
                                                                   causal=data_root / stem / "causal" / "causal.pt"),
                                      write=write_rec, base=overrides.get(MODEL))
            built = [f"{stem}/{rel}" for _, rel in files]
    if not parts and not args.hub_facts:
        overrides[MODEL] = record(MODEL, write=write_rec, base=overrides.get(MODEL))  # its geometry, for a model new to the cards
    disk_f = family_facts(fam)
    sent = ({"lenses"} if parts & {"lenses", "r", "s", "cov", "kq", "ov"} else set()) | ({"catalog"} if "catalog" in parts else set())
    if sent and MODEL not in overrides and MODEL not in disk_f:
        overrides[MODEL] = record(MODEL, write=write_rec, base=overrides.get(MODEL))
    f = {m: overrides[m] if m in overrides else disk_f[m] for m in FAMILY_MODELS[fam] if m in overrides or m in disk_f}
    if sent:  # what this run sends, its home holds once it is done
        f[MODEL] = dict(f[MODEL])
        f[MODEL]["held"] = f[MODEL].get("held", {}) | dict.fromkeys(sent, True)
    f_lens, f_cat = on_card(f, "lenses"), on_card(f, "catalog")
    if not f_lens:
        f_lens = f
    with_catalog = any("configs" in x for x in f_cat.values())

    # The family's cards, and the figures they show, for both repos.
    date = time.strftime("%Y-%m-%d")
    for root, names in ((lens_root, LENS_FIGURES.get(fam, ("02_lenses.png",))), (data_root, DATA_FIGURES.get(fam, ("01_anatomy.png",)))):
        shutil.rmtree(root / "figures", ignore_errors=True)
        for n in names:
            link(FIGURES / n, root / "figures" / n)
    coming = tuple(model_link(m) for m in COMING.get(fam, ()) if m not in f)
    (lens_root / "README.md").write_text(to_come(lens_card(fam, f_lens, date), f,
                                                 {m for m, x in f_lens.items() if x.get("lenses") or x.get("scale")}, coming))
    cat_shown = {m for m, x in f_cat.items() if "configs" in x}
    media = () if fam != "gemma-4" or media_tables({m: f[m] for m in cat_shown}) else ("the image and sound tables",)
    stale = ["figures/*"] + ([f"{stem}/*", f"{stem}/**"] if built else [])
    if args.dry_run:
        if with_catalog:
            (data_root / "README.md").write_text(to_come(catalog_card(fam, f_cat, "(dry run)", date), f, cat_shown, media + coming))
        print(f"dry run: {fam}'s cards in {lens_root}" + (f" and {data_root}" if with_catalog else " (no catalog on the Hub yet)"))
        if args.from_branch:
            for repo, kind, part in ((lens_repo, "model", "lenses"), (dataset, "dataset", "catalog")):
                if part in parts:
                    copy_branch(repo, kind, stem, args.from_branch, branch, dry_run=True)
        else:
            if lens_files:
                staged_lens = [p.relative_to(lens_root).as_posix()
                               for p in sorted((lens_root / stem).rglob("*")) if p.is_file()] if (lens_root / stem).is_dir() else []
                built_lens = sorted(filter_repo_objects(staged_lens, allow_patterns=lens_files))
                lens_stale = ["figures/*"] + ([f"{stem}/**"] if "lenses" in parts else [])
                remote_changes(lens_repo, "model", built_lens, lens_stale, lens_root, stem, branch)
            if built:
                remote_changes(dataset, "dataset", built, stale, data_root, stem, branch)
        return
    if with_catalog:
        b5_configs_yaml(fam, {m: x for m, x in f_cat.items() if "configs" in x})
    for repo, kind in ((lens_repo, "model"), (dataset, "dataset"))[:2 if with_catalog else 1]:
        api.create_repo(repo, repo_type=kind, private=True, exist_ok=True)
        if branch:
            api.create_branch(repo, repo_type=kind, branch=branch, exist_ok=True)
    if args.from_branch and "lenses" in parts:
        copy_branch(lens_repo, "model", stem, args.from_branch, branch, dry_run=False)
    api.upload_folder(repo_id=lens_repo, folder_path=lens_root, revision=branch, allow_patterns=["README.md", "figures/*"] + lens_files,
                      delete_patterns=["figures/*"] + ([f"{stem}/**"] if "lenses" in parts and not args.from_branch else []),
                      commit_message=f"{stem}: {', '.join(sorted(parts & {'lenses', 'r', 's', 'cov', 'kq', 'ov'}))}, cards and figures"
                      if lens_files else "Cards and figures")
    lens_rev = api.repo_info(lens_repo, revision=branch).sha[:10]
    if "lenses" in sent:
        record(MODEL, held={"lenses": True})
    print(f"{time.strftime('%H:%M:%S')} {lens_repo}@{branch or 'main'} at {lens_rev}", flush=True)
    if not with_catalog:
        print(f"{fam}: no catalog on the Hub yet, so no catalog card", flush=True)
        return
    (data_root / "README.md").write_text(to_come(catalog_card(fam, f_cat, lens_rev, date), f, cat_shown, media + coming))
    if args.from_branch and "catalog" in parts:
        copy_branch(dataset, "dataset", stem, args.from_branch, branch, dry_run=False)
    api.upload_folder(repo_id=dataset, repo_type="dataset", folder_path=data_root, revision=branch,
                      allow_patterns=["README.md", "figures/*", *built], delete_patterns=stale,
                      commit_message=(f"{stem}: catalog, cards" if "catalog" in parts else "Cards")
                                     + f" and figures (reads through {lens_repo}@{lens_rev})")
    if "catalog" in sent:
        record(MODEL, held={"catalog": True})
    print(f"{time.strftime('%H:%M:%S')} https://huggingface.co/datasets/{dataset}@{branch or 'main'}", flush=True)


if __name__ == "__main__":
    main()
