"""Release the lenses and the catalog on the Hugging Face Hub (pipeline stage 12), for the model
``NEURON_LENS_MODEL`` selects: the lenses to a model repo, the catalog to a dataset repo, both from
this checkout's fits and tables. Each repo has one card, covering every released model (``MODELS``),
rebuilt on every run.

**Model, ``stdlogits/rs-lenses``.** Per model, ``<model>/r-lens/lens.pt`` is the stacked-Jacobian
dictionary of ``camilablank/workspace-lenses`` (``J``, ``n_prompts``, ``source_layers``,
``d_model``, ``provenance``, with the target layer's row the identity). ``<model>/r-lens/mid.pt``
is the R-lens from each layer's MLP input in that layout, and ``<model>/s-lens/{mid,out}.pt`` hold
the S-lens to each layer's MLP input and output (``K``, ``layers``). ``<model>/scale.pt`` is the residual's per-coordinate
scale (``neuron_lens.metric``, ``02_fit.py --lens scale``), which turns a covector into a vector for the R-lens; the
``lenses`` part writes it with the lenses, and the ``scale`` part alone (for a model whose lens fits are not here). Drowse fetches the text lenses
as ``drowse lens fetch <model> rs-r`` (both R files) and ``rs-s`` (both S files). Gemma 4 12B adds the same under
``image/`` and ``audio/``, fitted on image and audio documents; their S-lenses are seeded in the
subspace the embedder reaches, so ``K[L]`` is ``[d, k]`` with ``basis`` ``[k, d]`` (``K_full = K @
basis``). All are fp32 means over both halves of the documents; ``provenance`` (where the corpus
has a record) holds the split-half difference by layer.

**Dataset, ``stdlogits/neuron-lens``.** Per model, the catalog as it is laid out locally
(``neuron_lens.catalog``), one viewer config per table: ``neurons/<table>/L<layer>.parquet`` and
``heads/<table>.parquet``, and ``docs.parquet``, each activation document's source. Beside them, as
plain files, ``token_counts.pt`` and the causal sample, ``causal/causal.pt``. Gemma 4 12B adds the
image and audio tables (``14_media_tables.py``, ``15_media_optimised.py``, ``checks/head_media.py``)
and ``media/<modality>_docs.parquet``, each image's or sound's source row (the media are not
re-hosted). A full upload deletes the model's files that are no longer built.

The cards embed figures from ``docs/figures/`` (``11_figures.py``), uploaded to ``figures/`` in each
repo, and numbers from ``data/summary/``. What a card needs to know about a model's release (row
counts, documents, the lenses' fits) is kept in ``data/summary/release_<model>.json``, updated by
each run that builds that model's files, so a run for one model rebuilds the cards for all.
New repos are created private. Run where the fits and the catalog are, logged in to the Hub.
``--parts`` picks what to build and upload; ``--parts ""`` updates just the cards and figures. ``--branch`` uploads to
that branch of both repos, made from ``main`` if it is new. ``--tables`` sends only those tables, as the catalog holds them,
to the dataset's ``--branch``, leaving the cards alone, so a run can publish each table as soon as its stage is done
(``scripts/catalog_queue.sh``). A release deletes what this machine's catalog lacks from the folders it covers (the
whole model's folder with all of ``neurons``, ``heads`` and ``files``); ``--dry-run`` lists that against the revision it would upload to, with what it would add and change in size.
``--from-branch`` releases the catalog a branch of the dataset holds instead of this machine's (a GPU box's, sent with
``--tables``): the model's whole folder is copied on the Hub, the card's numbers read from its parquet files' footers, and
what the target has in that folder and the branch lacks is deleted. The Qwen3 family's other sizes (``LADDER``) get a
section of each card, and so do the other families' catalogued models (``OTHERS``: the Pythia suite and OLMo 3 7B).
Qwen3.5 and Qwen3-30B-A3B (``LENS_ONLY``) have none yet: their ``lenses`` and ``scale`` go up alone, the cards as they
are, and their tables with ``--tables``.

    NEURON_LENS_MODEL=... python scripts/12_release.py [--parts lenses,neurons,heads,files] [--branch b] [--dry-run]
    NEURON_LENS_MODEL=... python scripts/12_release.py --tables firings,sources --branch b
    NEURON_LENS_MODEL=... python scripts/12_release.py --parts neurons,heads,files --from-branch b [--dry-run]
"""
import argparse
import re
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import torch
from fsspec.implementations.local import LocalFileSystem
from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, HfApi, HfFileSystem
from huggingface_hub.errors import RemoteEntryNotFoundError
from huggingface_hub.utils import filter_repo_objects

from neuron_lens import anatomy, arch, experts
from neuron_lens.catalog import MODEL, TOP, TYPICAL, catalog_dir, kept
from neuron_lens.paths import CORPUS_DIR, DATA, FITS, ROOT, SUMMARY
from neuron_lens.rules import HALF_RULE_BETA
from neuron_lens.lenses import means
from neuron_lens.transport import SKIP_FIRST, Accumulator

REPO = "stdlogits/rs-lenses"
DATASET = "stdlogits/neuron-lens"
V3 = "v3"  # the branch of REPO and DATASET that holds the Qwen3 family's 3.0 files until those repos become its own


def homes(model: str) -> tuple[str, str, str | None]:
    """``(lens repo, dataset, branch)`` the model's 3.0 files go to: its family's repos (``arch.family``), new and private
    until the release; the Qwen3 family's are REPO and DATASET themselves at ``V3`` (they become its repos at the
    release, so its unchanged files never move)."""
    fam = arch.family(model)
    return (REPO, DATASET, V3) if fam == "qwen3" else (f"{REPO}-{fam}", f"{DATASET}-{fam}", None)
MODELS = ("Qwen/Qwen3-8B", "google/gemma-4-12B")  # the released models, in the cards' order
# The Qwen3 family in the cards' order. Those not in MODELS (the ladder) have lenses and catalogs without labels; each card
# has a section on them, listing those with a release record in data/summary/ (with ``configs``, a released catalog).
QWEN3 = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-4B",
         "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-14B", "Qwen/Qwen3-14B-Base", "Qwen/Qwen3-32B")
LADDER = tuple(m for m in QWEN3 if m not in MODELS)
PYTHIA = tuple(f"EleutherAI/pythia-{s}" for s in ("14m", "70m", "160m", "410m", "1b", "1.4b", "2.8b", "6.9b", "12b"))
OLMO = "allenai/Olmo-3-1025-7B"
# Other families' models, in the cards' order, with lenses and catalogs without labels (labels need a reading plan,
# arch.PLANS); each card has a section on those with a release record in data/summary/ (with ``configs``, a released catalog).
OTHERS = PYTHIA + (OLMO,)
# Models whose lenses go up alone, the cards as they are, until the cards cover them: Qwen3.5, Qwen3-30B-A3B,
# Gemma 4 12B IT, and the OLMo 3 7B post-training ladder.
LENS_ONLY = (
    tuple(f"Qwen/Qwen3.5-{s}" for s in ("0.8B", "0.8B-Base", "2B", "2B-Base", "4B", "4B-Base", "9B", "9B-Base", "27B", "35B-A3B"))
    + ("Qwen/Qwen3-30B-A3B", "google/gemma-4-12B-it")
    + tuple(f"allenai/Olmo-3-7B-{s}" for s in ("Instruct-SFT", "Instruct-DPO", "Instruct", "Think-SFT", "Think-DPO", "Think"))
)
PARTS = ("lenses", "r", "s", "scale", "neurons", "heads", "files")  # files: docs.parquet, token_counts.pt, the causal sample, media docs
MEDIA = {"image": "coco", "audio": "esc50"}  # Gemma 4's media lenses and the corpus each is fitted on
MEDIA_WHAT = {"image": ("COCO 2014 validation images", "image"), "audio": ("ESC-50 clips", "sound")}
FIGURES = ROOT / "docs" / "figures"
MODEL_FIGURES = ("02_lenses.png", "04_lens_reliability.png", "05_chat_lens.png", "07_steering.png", "11_drivers.png",
                 "13_head_lens_sides.png", "18_gemma_steering.png", "20_media_reads.png")
DATASET_FIGURES = ("01_anatomy.png", "03_depth_map.png", "17_two_models.png", "12_rank_depth.png", "06_activations.png",
                   "11_drivers.png", "19_gemma_census.png", "15_lens_blind.png", "21_media_gallery.png",
                   "22_crossmodal.png", "14_head_census.png", "23_heads_media.png")
TABLES = {"neurons": {"acts": "every pole's activation statistics and top firings",
                      "drivers": "every pole's 64 token drivers in real contexts",
                      "reads": "every pole's weight-only reads through both lenses",
                      "labels": "every pole's labels, by Claude Haiku 5.5",
                      "edges": "every pole's strongest direct weight edges from earlier poles and to later ones",
                      "firings": "what the residual holds, what the MLP layer writes and what the model predicts at every pole's top firings",
                      "sources": "what drives every pole when it fires, and the poles that fire with it",
                      "lineage": "every pole's parent in the model it was pruned from, or its child in the model pruned from it",
                      "image": "every pole's image read and write, the images that drive it, and its cross-modal ranks",
                      "audio": "every pole's audio read and write, the sounds that drive it, and its cross-modal ranks"},
          "heads": {"acts": "every head's output statistics, top firings and attention patterns",
                    "drivers": "every head's 64 token drivers, as query and as key",
                    "reads": "every head's OV and QK circuits read per token",
                    "labels": "every head's labels, by Claude Haiku 5.5",
                    "edges": "every head's strongest direct weight edges with earlier and later poles and heads",
                    "firings": "what the residual holds at the query and attended positions, what the whole attention layer writes and what the model predicts at every head's top firings",
                    "sources": "what drives every head when it fires, through its value, query and key, and the poles that fire with it",
                    "image": "every head in image contexts",
                    "audio": "every head in audio contexts"}}
OPTIMISED = {"image": "the patch that most raises each of the best-labelled poles",
             "audio": "the 40 ms of sound that most raises each of the best-labelled poles"}
RULES = {"ln_rule": "decoder-layer norms' rsqrt held constant (a LayerNorm keeps its centring)", "identity_rule": "act(g) as (act(g)/g)·dg",
         "half_rule": HALF_RULE_BETA, "qk_norms": "true derivative", "attention": "true derivative",
         "scores_norm": "without q/k norms, queries and keys read the input norm's true derivative, values the LN rule"}


def provenance(meta: dict, acc: Accumulator, target: str, **extra) -> dict | None:
    """A lens file's record of its fit, or ``None`` for a corpus with no provenance record (the media
    lenses: their documents are COCO's and ESC-50's first rows, ``neuron_lens.media``)."""
    path = CORPUS_DIR / meta["corpus"].replace(".jsonl", ".provenance.json")
    if not path.exists():
        return None
    corpus = json.loads(path.read_text())
    config = {"estimator": "relp", "rules": RULES, "lens": meta["lens"], "target": target,
              "positions": f"summed over offsets, seeded at positions [{SKIP_FIRST}, T-1)",
              "documents": "equal weight (per-document means)", "fit_dtype": meta["dtype"],
              "code": "neuron-lens (neuron_lens/transport.py)"}
    return {"model_id": meta["model"], "dataset_id": f"{corpus['repo']}@{corpus['revision']}",
            "rows": corpus["rows"], "rows_sha256": meta["rows_sha256"], "n_prompts": sum(acc.n_docs),
            "t_max": meta["seq_len"], "skip_first": SKIP_FIRST, "config_json": json.dumps(config),
            "split_half": [round(x, 4) for x in acc.split_half(target)], "date": time.strftime("%Y-%m-%d"),
            **extra}


def spread(xs: list[float]) -> str:
    return f"{min(xs):.2f}-{max(xs):.2f}"


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def link(src: Path, dst: Path) -> None:
    """Hard links: the release as built, without a second copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    os.link(src, dst)


def summary(name: str):
    return json.loads((SUMMARY / name).read_text())


# ---------------------------------------------------------------- building a model's files

def write_lenses(model: str, out: Path, sides: tuple[str, ...] = ("r", "s")) -> dict:
    """Write the model's lens files under ``out`` (text, and for Gemma 4 image and audio) from its fits
    in ``data/fits/``; ``sides`` selects ``r``, ``s`` or both. Return what the card says about them."""
    stem, n_layers = arch.stem(model), arch.text_config(model).num_hidden_layers
    last = n_layers - 1
    facts = {}
    for sub, corpus in [("", "dclm")] + ([(f"{m}/", c) for m, c in MEDIA.items()] if arch.is_gemma4(model) else []):
        tag = arch.seq_tag(model) if corpus == "dclm" else ""  # Qwen3.5's text lenses: 512-token documents
        fit = {"r": FITS / f"r-{stem}-L{n_layers - 1}-{corpus}{tag}.pt", "s": FITS / f"s-{stem}-L{n_layers}-{corpus}{tag}.pt"}
        key = sub.strip("/") or "text"
        info = {}
        d = None
        for side in sides:  # a lens not fitted here goes out as released (``carry``)
            if not fit[side].exists():
                files = ("r-lens/lens.pt", "r-lens/mid.pt") if side == "r" else ("s-lens/mid.pt", "s-lens/out.pt")
                if carry(model, [sub + f for f in files], out):
                    info[f"{side.upper()}_carried"] = True
        if "r" in sides and fit["r"].exists():
            r = torch.load(fit["r"], weights_only=False, map_location="cpu", mmap=True)
            r_acc = Accumulator.from_state(r["state"])
            target = r["meta"]["layers"] - 1  # the penultimate layer's output
            (out / sub / "r-lens").mkdir(parents=True, exist_ok=True)
            J = means(r_acc, r["meta"], "out")  # [layers - 1, d, d]: sources 0 .. n-2, the identity from the target on
            d = J.shape[-1]
            jac = {layer: J[layer].clone() for layer in range(J.shape[0])} | {last: torch.eye(d)}
            prov = provenance(r["meta"], r_acc, "out", target_layer=target)
            torch.save({"J": jac, "n_prompts": sum(r_acc.n_docs), "source_layers": sorted(jac), "d_model": d}
                       | ({"provenance": prov} if prov else {}), out / sub / "r-lens" / "lens.pt")
            del J, jac
            J = means(r_acc, r["meta"], "mid")  # [layers, d, d]: each layer's MLP input (the last one's the identity)
            prov = provenance(r["meta"], r_acc, "mid", target_layer=target)
            torch.save({"J": {layer: J[layer].clone() for layer in range(J.shape[0])}, "n_prompts": sum(r_acc.n_docs),
                        "source_layers": list(range(J.shape[0])), "d_model": d} | ({"provenance": prov} if prov else {}),
                       out / sub / "r-lens" / "mid.pt")
            del J
            info |= {"R_docs": sum(r_acc.n_docs), "R": spread(r_acc.split_half("out")), "R_mid": spread(r_acc.split_half("mid"))}
            if sub == "":
                corpus_rec = json.loads((CORPUS_DIR / r["meta"]["corpus"].replace(".jsonl", ".provenance.json")).read_text())
                info |= {"corpus": corpus_rec["repo"], "revision": corpus_rec["revision"],
                         "rows_sha": r["meta"]["rows_sha256"][:16], "t_max": r["meta"]["seq_len"]}
        if "s" in sides and fit["s"].exists():
            s = torch.load(fit["s"], weights_only=False, map_location="cpu", mmap=True)
            s_acc = Accumulator.from_state(s["state"])
            (out / sub / "s-lens").mkdir(parents=True, exist_ok=True)
            basis = s["state"].get("basis")
            for target in ("mid", "out"):
                K = s_acc.mean(target)
                d = d or K.shape[1]
                prov = provenance(s["meta"], s_acc, target)
                torch.save({"K": {layer: K[layer].clone() for layer in range(K.shape[0])}, "n_prompts": sum(s_acc.n_docs),
                            "layers": list(range(K.shape[0])), "d_model": d}
                           | ({"basis": basis.clone()} if basis is not None else {}) | ({"provenance": prov} if prov else {}),
                           out / sub / "s-lens" / f"{target}.pt")
                del K
            info |= {"S_docs": sum(s_acc.n_docs), "S_mid": spread(s_acc.split_half("mid")), "S_out": spread(s_acc.split_half("out"))}
            if basis is not None:
                info["basis"] = int(basis.shape[0])
        facts[key] = info
        print(f"{time.strftime('%H:%M:%S')} {stem} {key} {'+'.join(sides)} lenses written", flush=True)
    return facts


def carry(model: str, files: list[str], out: Path) -> bool:
    """Stage the 2.x release's ``files`` (paths in the model's folder of REPO) under ``out``, for a lens not refitted
    for 3.0; False where the release lacks one."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    for f in files:
        try:
            src = Path(hf_hub_download(REPO, f"{arch.stem(model)}/{f}"))
        except EntryNotFoundError:
            return False
        dst = out / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.unlink(missing_ok=True)
        try:
            os.link(src.resolve(), dst)
        except OSError:
            shutil.copy(src, dst)
    return True


def write_scale(model: str, out: Path) -> dict:
    """Write ``out / "scale.pt"`` from the model's scale fit (the release's, where it was not fitted here); return
    what the card says about it."""
    from neuron_lens import metric
    if not (FITS / f"{metric.fit_name(model)}.pt").exists():
        carry(model, ["scale.pt"], out)
        return {"carried": True}
    saved = torch.load(FITS / f"{metric.fit_name(model)}.pt", weights_only=False, map_location="cpu")
    acc = metric.Sums.from_state(saved["state"])
    sigma = acc.sigma()
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"in": sigma["in"], "mid": sigma["mid"], "n_prompts": sum(acc.n_docs), "positions": int(acc.sums["n"].sum()),
                "split_half": {p: acc.split_half(p) for p in ("in", "mid")}}, out / "scale.pt")
    print(f"{time.strftime('%H:%M:%S')} {arch.stem(model)} scale written", flush=True)
    return {"docs": sum(acc.n_docs), "split": spread(acc.split_half("in") + acc.split_half("mid"))}


def catalog_files(model: str) -> dict:
    """The model's release files by part: ``(local source, path in the model's folder)``."""
    base, stem = catalog_dir(model), arch.stem(model)
    files = {"neurons": [(p, f"neurons/{t}/{p.name}") for t in TABLES["neurons"]
                         for p in sorted((base / "neurons" / t).glob("L*.parquet"))]
                        + [(p, f"neurons/{p.name}") for p in sorted((base / "neurons").glob("*_optimised.parquet"))],
             "heads": [(base / "heads" / f"{t}.parquet", f"heads/{t}.parquet") for t in TABLES["heads"]
                       if (base / "heads" / f"{t}.parquet").exists()],
             "files": [(base / "docs.parquet", "docs.parquet"), (arch.counts_path(model), "token_counts.pt"),
                       (DATA / "causal" / f"{stem}-causal.pt", "causal/causal.pt")]
                      + [(p, f"media/{p.name}") for p in sorted((base / "media").glob("*_docs.parquet"))]}
    return files


def remote_changes(built: list[str], stale: list[str], root: Path, stem: str, branch: str | None) -> None:
    """Print what uploading ``built`` (paths in the staged ``root``) would do to the dataset's ``stem`` folder at ``branch``: the files
    it would add and change in size, and those it would delete, every file matching ``stale`` that the staging lacks."""
    api = HfApi()
    rev = branch if branch in {b.name for b in api.list_repo_refs(DATASET, repo_type="dataset").branches} else "main"
    remote = {f.path: f.size for f in api.list_repo_tree(DATASET, repo_type="dataset", revision=rev, recursive=True)
              if hasattr(f, "size") and f.path.startswith(f"{stem}/")}
    gone = sorted(set(filter_repo_objects(list(remote), allow_patterns=stale)) - set(built))
    new = [p for p in built if p not in remote]
    changed = [p for p in built if p in remote and remote[p] != (root / p).stat().st_size]
    print(f"{DATASET}@{rev}, {stem}: {len(built)} files, {len(new)} new, {len(changed)} of another size, {len(gone)} to delete")
    for p in gone:
        print(f"  delete {p}")


def catalog_facts(model: str, root: str, fs) -> dict:
    """What the card says about the model's catalog at ``root`` on ``fs``, this machine's staging or a branch of the dataset
    (``HfFileSystem``, through the parquet files' footers): its viewer configs with row counts, its documents and positions,
    its kept tokens and, staged here, the size of its causal sample (read whole)."""
    stem = arch.stem(model)

    def rows(path: str) -> int:
        with fs.open(path) as f:
            return pq.ParquetFile(f).metadata.num_rows

    found = []  # [config, glob, what, paths]
    for side, tables in TABLES.items():
        for t, what in tables.items():
            paths = sorted(fs.glob(f"{root}/{side}/{t}/L*.parquet")) if side == "neurons" else [f"{root}/{side}/{t}.parquet"]
            paths = [p for p in paths if fs.exists(p)]
            if paths:
                glob = f"{stem}/{side}/{t}/*.parquet" if side == "neurons" else f"{stem}/{side}/{t}.parquet"
                found.append([f"{stem}-{side}-{t}", glob, what, paths])
        if side == "neurons":
            for m, what in OPTIMISED.items():
                if fs.exists(p := f"{root}/neurons/{m}_optimised.parquet"):
                    found.append([f"{stem}-neurons-{m}-optimised", f"{stem}/neurons/{m}_optimised.parquet", what, [p]])
    with ThreadPoolExecutor(16) as pool:
        configs = [[c, glob, what, sum(pool.map(rows, paths))] for c, glob, what, paths in found]
    with fs.open(f"{root}/docs.parquet") as f:
        tokens = pq.read_table(f, columns=["tokens"]).column(0).to_numpy()
    facts = {"configs": configs, "docs": len(tokens), "positions": int((tokens - 1).sum()), "kept": len(kept(model))}
    if isinstance(fs, LocalFileSystem):
        causal = torch.load(Path(root) / "causal" / "causal.pt", weights_only=False, map_location="cpu", mmap=True)
        facts["causal_picks"] = len(causal["picks"])
    return facts


def copy_branch(stem: str, src: str, dst: str | None, dry_run: bool) -> None:
    """The model's folder as the dataset's branch ``src`` holds it, onto ``dst`` (default main), copied on the Hub; what
    ``dst`` has in that folder and ``src`` lacks is deleted. With ``dry_run``, what that would add, change in size and delete."""
    api = HfApi()

    def files(rev: str | None) -> dict:
        try:
            return {f.path: f.size for f in api.list_repo_tree(DATASET, repo_type="dataset", revision=rev, path_in_repo=stem,
                                                               recursive=True) if hasattr(f, "size")}
        except RemoteEntryNotFoundError:
            return {}

    have, want = files(dst), files(src)
    if not want:
        raise SystemExit(f"{DATASET}@{src} holds no {stem}/")
    new = [p for p in want if p not in have]
    changed = [p for p in want if p in have and have[p] != want[p]]
    gone = [p for p in have if p not in want]
    print(f"{stem}: {len(want):,} files ({sum(want.values()) / 1e9:.1f} GB) from {src} onto {dst or 'main'}: {len(new):,} new, "
          f"{len(changed):,} changed in size, {len(gone):,} deleted", flush=True)
    for name, paths in (("new", new), ("changed", changed), ("deleted", gone)):
        for p in paths[:5]:
            print(f"  {name}: {p}")
    if dry_run:
        return
    api.create_commit(DATASET, repo_type="dataset", revision=dst, commit_message=f"{stem}: the catalog from {src}",
                      operations=[CommitOperationCopy(p, p, src_revision=src) for p in want] + [CommitOperationDelete(p) for p in gone])


# ---------------------------------------------------------------- the cards

def lens_files_table(f: dict) -> str:
    rows = []
    for x in f.values():
        d, last = x["d_model"], x["layers"] - 1
        rows += [f"| `{x['dir']}/r-lens/lens.pt` | R, `J[L]` | layer `L`'s output → the penultimate layer's output (the "
                 f"residual entering the last block), `[{d}, {d}]`, `J[{last - 1}]` and `J[{last}]` the identity |",
                 f"| `{x['dir']}/r-lens/mid.pt` | R, `J[L]` | layer `L`'s MLP input → the penultimate layer's output, "
                 f"`J[{last}]` the identity (the last block's MLP input, read by the logit lens) |",
                 f"| `{x['dir']}/s-lens/mid.pt` | S, `K[L]` | token embeddings → layer `L`'s MLP input |",
                 f"| `{x['dir']}/s-lens/out.pt` | S, `K[L]` | token embeddings → layer `L`'s output |",
                 f"| `{x['dir']}/scale.pt` | the residual's scale, `in`, `mid` | σ per coordinate at every norm's input: `in[L]` layer `L`'s input (`in[{last + 1}]` the final norm's), `mid[L]` its MLP input, `[{d}]` each |"]
        for media, (what, unit) in MEDIA_WHAT.items():
            if media in x["lenses"]:
                rows.append(f"| `{x['dir']}/{media}/r-lens/`, `{x['dir']}/{media}/s-lens/` | the same, fitted on {what} | "
                            f"read and seeded at the {unit}s' 64 slots; `K[L]` is `[{d}, {x['lenses'][media]['basis']}]` "
                            f"with `basis` |")
    return "\n".join(rows)


def split_text(t: dict) -> str:
    """A model's split-half differences by target, as its fits recorded them."""
    if "R_mid" in t:
        return (f"R-lens {t['R']} (from each layer's output), {t['R_mid']} (from each MLP input); S-lens {t['S_mid']} "
                f"(to each MLP input), {t['S_out']} (to each output)")
    return f"R-lens {t['R']}, S-lens {t['S']}, by layer over both targets"


def label_check_text(models: list[str]) -> str:
    """The card's table of the neuron labels' blind check (``checks/relabel_check.py --poles all``), for the models it ran on."""
    rows, n = [], set()
    for m in dict.fromkeys(models):
        path = SUMMARY / f"label_check_{arch.stem(m)}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        x, n = r["summary"], n | {len(r["poles"])}
        old = f"{x['old'][0]:.2f}" if "old" in x else "–"
        bands = " / ".join(f"{x['new_by_band'][r][0]:.2f}" if r in x["new_by_band"] else "–" for r in arch.ROLES)
        rows.append(f"| {m.split('/')[-1]} | {x['new'][0]:.2f} [{x['new'][1]:.2f}, {x['new'][2]:.2f}] | {x['control'][0]:.2f} | {old} | {bands} |")
    if not rows:
        return ""
    return (f"\nChecked blind by Claude Sonnet 5.5 on {' or '.join(map(str, sorted(n)))} random firing poles a model: given a pole's `fires` "
            "label and 8 contexts, 4 of its held-out top firings (ranks 6-24, off every card) and 4 of another firing pole of its "
            "layer, the scorer's AUROC per pole, for the label, for another pole's label on the same contexts, and for the label a "
            "longer card (every tier of reads, with their strengths) wrote, where one was written:\n\n"
            "| model | label | another pole's label | longer card's label | label by band: sensory / association / workspace / motor |\n|---|---|---|---|---|\n"
            + "\n".join(rows) + "\n")


def ladder_labels(ladder: dict) -> str:
    """How the ladder's released catalogs stand on labels: which have them (a ``labels`` config of both sides)."""
    def has(m):
        names = {c for c, *_ in ladder[m].get("configs", [])}
        return {f"{ladder[m]['dir']}-neurons-labels", f"{ladder[m]['dir']}-heads-labels"} <= names
    labelled = [m.split("/")[-1] for m in QWEN3 if m in ladder and has(m)]
    if not labelled:
        return "without labels"
    if len(labelled) == len(ladder):
        return "with labels"
    names = labelled[0] if len(labelled) == 1 else f"{', '.join(labelled[:-1])} and {labelled[-1]}"
    return f"with labels for {names}, not the others"


def ladder_text(f: dict, ladder: dict) -> str:
    """The model card's section on the rest of the Qwen3 family (``LADDER``), with Qwen3-8B in its place."""
    if not ladder:
        return ""
    rows = []
    for m in (m for m in QWEN3 if m in f or m in ladder):
        x = f[m] if m in f else ladder[m]
        t = x["lenses"]["text"]
        rows.append(f"| [`{m.split('/')[-1]}`](https://huggingface.co/{m}) | `{x['dir']}/` | {x['layers']}, {x['d_model']:,} | "
                    f"{t['R']}, {t['R_mid']} | {t['S_mid']}, {t['S_out']} | {x['scale']['split']} |")
    tied = [m.split("/")[-1] for m in ladder if arch.text_config(m).tie_word_embeddings]
    tied = (f" {', '.join(tied)} {'ties its' if len(tied) == 1 else 'tie their'} embeddings: `W_U` and `W_E` are one "
            f"matrix." if tied else "")
    docs = sorted({x["lenses"]["text"]["R_docs"] for x in ladder.values()} | {x["lenses"]["text"]["S_docs"] for x in ladder.values()})
    catalogued = [m.split("/")[-1] for m in QWEN3 if m in ladder and "configs" in ladder[m]]
    labels = ladder_labels({m: x for m, x in ladder.items() if "configs" in x})
    catalogued = (f" Their neurons and heads are in the catalog, [`{DATASET}`](https://huggingface.co/datasets/{DATASET}), "
                  f"{labels}." if len(catalogued) == len(ladder) else
                  f" {', '.join(catalogued)} {'has its' if len(catalogued) == 1 else 'have their'} neurons and heads in the catalog, "
                  f"[`{DATASET}`](https://huggingface.co/datasets/{DATASET}), {labels}." if catalogued else
                  " Their neurons and heads are not in the catalog yet.")
    return f"""
## More sizes of Qwen3

The same lenses for more of the Qwen3 family, post-trained and base (Qwen released dense bases up to
14B), fitted the same way on the same {' or '.join(f'{n:,}' for n in docs)} documents. Each folder holds
the five text files above.{catalogued}{tied} Split-half
differences by layer:

| model | folder | layers, d | R-lens (from outputs, from MLP inputs) | S-lens (to MLP inputs, to outputs) | scale |
|---|---|---|---|---|---|
""" + "\n".join(rows) + "\n"


def others_title(others: dict) -> str:
    """The cards' heading for the other families' models (``OTHERS``) in ``others``: the Pythia suite, OLMo 3 7B, or both."""
    names = (["Pythia"] if any(m in PYTHIA for m in others) else []) + (["OLMo 3 7B"] if OLMO in others else [])
    return " and ".join(names)


def others_anchor(others: dict) -> str:
    return "#" + others_title(others).lower().replace(" ", "-")


def others_text(others: dict) -> str:
    """The model card's section on the other families' models (``OTHERS``) with lenses here."""
    if not others:
        return ""
    rows = []
    for m, x in others.items():
        t = x["lenses"]["text"]
        rows.append(f"| [`{m.split('/')[-1]}`](https://huggingface.co/{m}) | `{x['dir']}/` | {x['layers']}, {x['d_model']:,} | "
                    f"{t['R']}, {t['R_mid']} | {t['S_mid']}, {t['S_out']} | {x['scale']['split']} |")
    docs = sorted({x["lenses"]["text"]["R_docs"] for x in others.values()} | {x["lenses"]["text"]["S_docs"] for x in others.values()})
    catalogued = [m for m in others if "configs" in others[m]]
    catalogued = (f" Their neurons and heads are in the catalog, [`{DATASET}`](https://huggingface.co/datasets/{DATASET}), "
                  "without labels." if len(catalogued) == len(others) else
                  f" {', '.join(m.split('/')[-1] for m in catalogued)} {'has its' if len(catalogued) == 1 else 'have their'} "
                  f"neurons and heads in the catalog, [`{DATASET}`](https://huggingface.co/datasets/{DATASET}), without labels."
                  if catalogued else "")
    pythia = [m.split("/")[-1].removeprefix("pythia-").upper() for m in others if m in PYTHIA]
    intro = " and ".join(([f"the Pythia suite from {pythia[0]} to {pythia[-1]} (EleutherAI's GPT-NeoX models, every size "
                           "trained on one data order)"] if pythia else [])
                         + (["OLMo 3 7B (AI2's base model)"] if OLMO in others else []))
    notes = []
    if pythia:
        notes.append("- **Pythia** runs attention and the MLP side by side on the layer's input, `h + attn(ln₁(h)) + "
                     "mlp(ln₂(h))`, so its MLP input is the layer's input: `mid[L]` reads the point `out[L − 1]` reads (the "
                     "R-lens's `mid[0]` reads the embeddings), and a head's write, which lands on the layer's output beside the "
                     "MLP's, is read with `r-lens/lens.pt` and `s-lens/out.pt`. Its norms are LayerNorms, whose rsqrt the rules "
                     "hold as for an RMSNorm, keeping the centring: centre a read row or a write (subtract its mean) before "
                     "reading it, and centre `J_L h` before the final norm. Fitted in fp16, the dtype it was trained in.")
    if OLMO in others:
        notes.append("- **OLMo 3** norms only its sublayers' outputs, `h + norm(attn(h))`, so its MLP and heads read the "
                     "residual itself: a read row becomes a vector as `v = σ ⊙ c` (`γ` is 1).")
    return f"""
## {others_title(others)}

The same lenses for {intro}, fitted the same way on the same {' or '.join(f'{n:,}' for n in docs)} documents. Each folder
holds the five text files above.{catalogued} Where they differ from the models above:

""" + "\n".join(notes) + """

Split-half differences by layer:

| model | folder | layers, d | R-lens (from outputs, from MLP inputs) | S-lens (to MLP inputs, to outputs) | scale |
|---|---|---|---|---|---|
""" + "\n".join(rows) + "\n"


def model_card(f: dict, ladder: dict, others: dict, date: str) -> str:
    q, g = f["Qwen/Qwen3-8B"], f["google/gemma-4-12B"]
    qt, gt = q["lenses"]["text"], g["lenses"]["text"]
    gi, ga = g["lenses"]["image"], g["lenses"]["audio"]
    base_models = "\n".join(f"- {m}" for m in [*MODELS, *ladder, *others])
    more = (" The same lenses for more of the Qwen3 family, post-trained and base, are under "
            "[More sizes of Qwen3](#more-sizes-of-qwen3).") if ladder else ""
    more += (f" Lenses for {others_title(others)} are under [{others_title(others)}]({others_anchor(others)}).") if others else ""
    return f"""---
license: cc-by-4.0
base_model:
{base_models}
tags:
- interpretability
- jacobian-lens
- logit-lens
- relp
- r-lens
- s-lens
---

# R-lens and S-lens for {"Qwen3" if ladder else "Qwen3-8B"} and Gemma 4 12B

Linear lenses that turn a vector inside a model into a ranking over tokens, for
[`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) and
[`google/gemma-4-12B`](https://huggingface.co/google/gemma-4-12B), fitted with one estimator on the
same {qt['R_docs']:,} web documents:

- the **R-lens** reads what a residual-stream vector at layer `L` makes the model say, after the later
  layers have acted on it (read with the unembedding `W_U`);
- the **S-lens** reads which inputs put a vector at layer `L` (read with the embeddings `W_E`).

Gemma 4 takes images and sound through linear embedders, so its lenses are also fitted on images and on
sounds, where the S-lens reads back to pixels or audio samples. Every MLP neuron and attention head of
both models read through these lenses is the dataset
[`{DATASET}`](https://huggingface.co/datasets/{DATASET}). Code, methods and findings (cited here as
§N) are on [GitHub](https://github.com/stdlogits/neuron-lens).{more}

![The logit lens, the J-lens and R-lens, and the K-lens and S-lens](figures/02_lenses.png)

## Files

| file | lens | maps |
|---|---|---|
{lens_files_table(f)}

Each file is a dict of fp32 matrices by layer: `[4096, 4096]` for Qwen3-8B's 36 layers (2.4 GB a file),
`[3840, 3840]` for Gemma 4's 48. The "MLP input" is the residual after the layer's attention, where the
MLP reads. `lens.pt` follows [`camilablank/workspace-lenses`](https://huggingface.co/camilablank/workspace-lenses)'
layout (`J`, `n_prompts`, `source_layers`, `d_model`, and in Qwen3-8B's files `provenance`); the S-lens
files hold `K` and `layers` in its place. `provenance` records the corpus, the rules and the split-half
difference by layer. Gemma's image and audio S-lenses are seeded in the subspace the embedder reaches,
so they hold `basis` (`[k, 3840]`, orthonormal rows) beside `K`: `K_full[L] = K[L] @ basis`.

**Which file reads what** (the lens rule): `out` reads MLP outputs and attention inputs, `mid` reads MLP
inputs and attention outputs.

| to read | at | R-lens | S-lens |
|---|---|---|---|
| an MLP neuron's write | layer `L`'s output | `r-lens/lens.pt` | `s-lens/out.pt` |
| an MLP neuron's read direction (gate and up rows) | layer `L`'s MLP input | `r-lens/mid.pt` | `s-lens/mid.pt` |
| what an attention head reads: keys and values | layer `L − 1`'s output | | `s-lens/out.pt` |
| what an attention head reads: a late query (what the position is about to say) | layer `L − 1`'s output | `r-lens/lens.pt` | |
| what an attention head writes | layer `L`'s MLP input | `r-lens/mid.pt` | `s-lens/mid.pt` |

**Vectors and covectors.** The R-lens transports a vector (a write), the S-lens pulls back a covector (a read row,
what a unit applies to the residual). A covector read through the R-lens (a neuron's gate and up rows, or an R-lens
token row used as a query) goes through `scale.pt` first, `v = (σ / |γ|) ⊙ c` with `γ` the weight of the norm that
reads that point: for a neuron, its raw rows times the residual's scale. The raw basis carries a unit per coordinate
(Gemma 4's coordinate scales span 80-1,600×, Qwen3-8B's 3-6×), and fed in as it is, a read row lands on the few
coordinates where the residual barely moves (§29). A vector set against the S-lens's token footprints (a write in
`write_S`, a head's output in `ov_S`, the residual at a pole's firings in `before_S`, `mlp_S`) meets them through the
lens's nearest rotation: with `K = (K Kᵀ)^½ U`, the read is `w · U ē`, the footprints with the lens's stretch removed,
which asks which input token would put the vector there (§29).
{ladder_text(f, ladder)}{others_text(others)}
## Definition

Both average a Jacobian of the residual stream over the corpus, summed over positions as in the
[J-lens](https://transformer-circuits.pub/2026/workspace/), but under
[RelP](https://arxiv.org/abs/2508.21258)'s propagation rules instead of the true gradient:

```
J_L = mean_t Σ_{{t' ≥ t}} ∂h_final(t') / ∂h_L(t)     R-lens, reverse mode
K_L = mean_t Σ_{{s ≤ t}}  ∂h_L(t) / ∂e(s)            S-lens, forward mode
```

- **R-lens read** of a vector `h` at layer `L`: `softmax(W_U · norm(J_L h))`, with `norm` the final
  RMSNorm and its weight (for Gemma 4, the logits then pass its softcap, `30 · tanh(x / 30)`). This is
  the [R-lens](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers),
  with the last layer's output as its target.
- **S-lens read** of a direction `c` at layer `L`: token `v` scores `c · K_L (W_E[v] − mean(W_E))` (for
  Gemma 4, `W_E` times √3840, as embeddings enter its residual). Taking the Jacobian back to the input
  embeddings is Theia Vogel's K-lens ([@voooooogel](https://x.com/voooooogel/status/2084858861551526002),
  unpublished); the S-lens is it under RelP's rules. For images and sound, `c · K_L` is a covector on
  the embedder's output, which the embedder maps back to pixels (48 × 48 × 3 per patch) or samples (640
  per 40 ms frame).
- **Layer-contrastive reads** z-score each token's score across many vectors of one layer (all its
  neurons, say), which removes the hub tokens that top most raw reads.
- **The rules:** decoder-layer RMSNorms hold their `rsqrt` constant; the MLP's activation `act(g)` is
  linearized as `(act(g)/g)·dg` (SiLU for Qwen3, GELU-tanh for Gemma 4); and `act(g)·up` passes half of
  each factor's change (β = {HALF_RULE_BETA}). Attention, the q/k (and Gemma's v) norms and RoPE keep
  their true derivative. Under the rules each layer is a fixed linear map per document, and the
  R-lens's backward map is exactly the transpose of the S-lens's forward one.

## Fitting

- **Text:** for both models, the first {qt['R_docs']:,} rows of
  [`{qt['corpus']}`](https://huggingface.co/datasets/{qt['corpus']}) (revision `{qt['revision']}`), the
  first {qt['t_max']} tokens of each (row-set SHA-256 `{qt['rows_sha']}`… for Qwen3).
- **Gemma 4's images:** COCO 2014 validation images (the first {gi['S_docs']:,} for the S-lens,
  {gi['R_docs']:,} for the R-lens), 384 × 384, 64 slots of 48 × 48 patches, in a short text prompt.
  **Sounds:** ESC-50 clips, the middle 2.56 s at 16 kHz, 64 slots of 40 ms ({ga['S_docs']:,} clips
  for the S-lens, {ga['R_docs']:,} for the R-lens; clips with a digitally silent frame are skipped).
- Seeds at every position from {SKIP_FIRST} to `T − 2` (for media, at the slots): the attention-sink
  positions and the last are left out. Documents weigh equally.
- bf16 on one H100 with fp32 sums, about 11 s (Qwen3-8B) and 16 s (Gemma 4) per text document per
  lens, by hand-written layer maps tested against autograd Jacobians under the same rules.

## Reliability

The documents alternate between two halves. `‖mean_even − mean_odd‖ / ‖mean‖` by layer:

- Qwen3-8B: {split_text(qt)}.
- Gemma 4 12B: {split_text(gt)}.

![Split-half difference by layer](figures/04_lens_reliability.png)

This is stability within the corpus, not independence from it. An R-lens for Qwen3-8B fitted on 500
chat conversations shares the top token of a neuron's write read with this one for only 31-51% of
neurons at L2-L16, but reads the same concepts and predicts steering within 0.04 of it at every layer
(§1).

![A chat-fitted lens against the halves of this one](figures/05_chat_lens.png)

## Which lens to use where

Measured on the models' neurons and heads (§3, §7, §10, §15, §16, §29):

- **The R-lens predicts what steering a neuron does.** Correlated with the measured change in
  log-probabilities when a neuron's write is added at about its typical activation, the R-lens read of
  the write reaches, for Qwen3-8B, a median r of 0.45-0.50 at L4-L8 and 0.9 or more from L22 (another
  neuron's read: ±0.04), ahead of Neuronpedia's J-lens by 0.03-0.13 from L4 to L23. Before about L21 it
  reads a neuron's average push, which is what steering shows, not what one firing does in context (§4).

![Lens reads against steering](figures/07_steering.png)

- For Gemma 4 12B, from L11: 0.40-0.53 from L11 into its association band, 0.67 in its workspace band and 0.96 in
  motor, ahead of the logit lens. Before L11, natural-size pushes are too small for either lens to predict (§15).

![Gemma 4: lens reads against steering](figures/18_gemma_steering.png)

- **The S-lens reads early layers' input side.** Through L8 of Qwen3-8B (L13 of Gemma 4) it names the
  tokens that make a neuron fire (Qwen3-8B, L0: the firing token is in its top 10 for 36% of top
  firings; another neuron's read: under 0.1%), and what early neurons write back. Past them its raw reads are
  swamped by hub tokens; z-scored across the layer they name concepts.
- **From L9 of Qwen3-8B (L11 of Gemma 4), read input directions with `r-lens/mid.pt`,** made vectors through
  `scale.pt`. It names the exact tokens that drive a neuron more often than the S-lens (Qwen3-8B: 4-8% of its top 10
  at L9-L12 and L22-L30). L13-L20 of Qwen3-8B is hard for every weight-only input read.

![Which reads name the exact drivers](figures/11_drivers.png)

- **Attention heads:** read a head's keys and values with the S-lens (at real firings it beats the R-lens input
  in every band, for both circuits),
  and its output with the S-lens through L8 and the R-lens from L9. Late, a head's query reads what its
  position is about to say: with `r-lens/lens.pt` at `L − 1` as the query against S-lens keys, QK's diagonal
  finds the heads that look up earlier copies of the coming token, copy suppressors among them (§10).

![Which lens on each side of a head](figures/13_head_lens_sides.png)

- **Images and sound** (Gemma 4): a neuron's read direction through the image S-lens is what the
  direction looks like in pixels, a projection: on held-out images it moves the neuron's read
  projection most through L23, but raises its activation only at L0-L5. The audio S-lens read is at
  chance. Optimised from the read by gradient ascent through the model, a patch or a frame raises its
  neuron through L23 (§16).

![What the image and sound reads are good for](figures/20_media_reads.png)

## Loading

```python
import torch
from huggingface_hub import hf_hub_download

r = torch.load(hf_hub_download("{REPO}", "qwen3-8b/r-lens/lens.pt"), weights_only=True)
J = r["J"][20]           # [4096, 4096]: layer 20's output -> the final residual
s = torch.load(hf_hub_download("{REPO}", "qwen3-8b/s-lens/mid.pt"), weights_only=True)
K = s["K"][20]           # token embeddings -> layer 20's MLP input
sigma = torch.load(hf_hub_download("{REPO}", "qwen3-8b/scale.pt"), weights_only=True)["mid"][20]
# a read row c (W_gate[n] times the MLP input norm's weight g) as a vector for J_mid[20]: v = sigma / |g| * c
img = torch.load(hf_hub_download("{REPO}", "gemma-4-12b/image/s-lens/mid.pt"), weights_only=True)
K_img = img["K"][8] @ img["basis"]   # [3840, 3840]: image embeddings -> Gemma 4's layer 8 MLP input
```

With [Drowse](https://github.com/stdlogits/drowse) (6.0 or later), the text lenses are lens sources:
`drowse lens fetch Qwen/Qwen3-8B rs-r` (the R-lens, both files) and `rs-s` (the S-lens).

## Notes

- A read describes a direction, not an effect. The R-lens read is scale-free (the final RMSNorm);
  S-lens scores scale with the direction, so normalize it first.
- Positions before {SKIP_FIRST} are never seeded, so reads of the first positions, where the attention
  sink forms, extrapolate.
- Undertrained tokens can dominate early reads. The catalog leaves out tokens seen fewer than 5 times
  in its corpora, and byte-fallback pieces.
- A media read is one slot pattern summed over the 64 slots, not a map of where in an image it sits.

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The lenses are derived from
[`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) and
[`google/gemma-4-12B`](https://huggingface.co/google/gemma-4-12B){" and the other models above" if ladder or others else ""} (Apache 2.0) and fitted on
[`{qt['corpus']}`](https://huggingface.co/datasets/{qt['corpus']}) (CC BY 4.0), and Gemma 4's media
lenses on [COCO 2014](https://cocodataset.org) images (CC BY 4.0, Flickr terms for the images) and
[ESC-50](https://github.com/karolpiczak/ESC-50) (CC BY-NC 3.0). By [@_a9lim](https://x.com/_a9lim) and
[@treetowntree](https://x.com/treetowntree) with Claude (Anthropic), {date}.
"""


def band_table(bands: dict, cols: dict, all_name: str, model: str) -> str:
    """A markdown table of band shares from a summary: ``cols`` maps keys to headers; a band the model's reading plan
    names (``arch.depth_bands``) gets its role."""
    role = {f"L{lo}-{hi}": f"{r} L{lo}-L{hi}" for r, (lo, hi) in arch.depth_bands(model).items()}
    rows = ["| band | " + " | ".join(cols.values()) + " |", "|---|" + "---|" * len(cols)]
    for band, r in bands.items():
        rows.append(f"| {'all' if band == all_name else role.get(band, band)} | " + " | ".join(pct(r[k]) for k in cols) + " |")
    return "\n".join(rows)


def head_reads_text(j: dict) -> str:
    """Qwen3-8B's head reads' checks, from ``08_reads.py``'s summary, at its first and last bands."""
    b = {k: v for k, v in j["bands"].items() if k != "L0-35"}
    first, last = list(b)[0], list(b)[-1]
    lf, ll = re.sub(r"L(\d+)-(\d+)", r"L\1-L\2", first), re.sub(r"L(\d+)-(\d+)", r"L\1-L\2", last)
    return (f"For Qwen3-8B, `qk_self_S` finds duplicate-token heads at AUROC {j['qk_self_S_auroc']:.2f}. `qk_S` agrees with "
            f"the attention tokens receive in context (`qk_ctx_rho` past +0.2) for {pct(b[first]['ctx'][2])} of "
            f"{lf}'s heads (another head's read: {pct(b[first]['ctx'][3])}) and {pct(b[last]['ctx'][2])} "
            f"of {ll}'s ({pct(b[last]['ctx'][3])}); {pct(b[last]['align'][2])} of {ll}'s heads "
            f"attend to what they copy (`qk_ov_rho` past +0.2; another head's OV read: {pct(b[last]['align'][3])}).")


def seek_text(q: dict, g: dict) -> str:
    """``qk_self_R`` against attention in context, from ``checks/head_seek.py``'s summaries: each model's motor band, and
    Gemma 4's workspace band beside it."""
    qb = {k: v for k, v in q["bands"].items() if k != "L1-35"}
    gb = {k: v for k, v in g["bands"].items() if k != "L1-47"}
    qm, (gw, gm) = list(qb)[-1], list(gb)[-2:]
    lab = lambda k: re.sub(r"L(\d+)-(\d+)", r"L\1-L\2", k)
    qs, gs = q["late"]["seek and suppress"], g["late"]["seek and suppress"]
    return (f"A head's median `qk_self_R` tracks how much it attends, in context, to earlier copies of the token its position "
            f"is about to say (the R-lens top-1 at its input; `checks/head_seek.py`, §10): Spearman "
            f"{qb[qm]['rho_seek']['RS']:+.2f} across Qwen3-8B's motor heads, {lab(qm)} (another head's read "
            f"{qb[qm]['rho_seek_control']:+.2f}, `qk_self_S` {qb[qm]['rho_seek']['SS']:+.2f}), and it finds the "
            f"{qs['heads']} heads there that seek and lower that token's logit, copy suppression, at AUROC {qs['RS']:.2f}. "
            f"On Gemma 4 the same holds: {gb[gw]['rho_seek']['RS']:+.2f} in its workspace band ({lab(gw)}) and "
            f"{gb[gm]['rho_seek']['RS']:+.2f} in motor ({lab(gm)}; `qk_self_S` {gb[gw]['rho_seek']['SS']:+.2f} and "
            f"{gb[gm]['rho_seek']['SS']:+.2f}), AUROC {gs['RS']:.2f} for its {gs['heads']} seek-and-suppress heads in motor (§15).")


def media_table(j: dict) -> str:
    rows = ["| modality | band | reliable top label | held-out AUROC (median) | its label holds on all three text tests |",
            "|---|---|---|---|---|"]
    for m in ("image", "audio"):
        for band, r in j[m]["bands"].items():
            rows.append(f"| {m} | {band} | {pct(r['reliable'])} | {r['auroc_heldout']:.2f} | "
                        f"{pct(r['text_all_three'])} of {r['scored']:,} scored |")
    return "\n".join(rows)


def optimised_table(j: dict) -> str:
    rows = ["| modality | band | poles | held-out gain, median (its S-lens read) | raises the pole | beats its S-lens read |",
            "|---|---|---|---|---|---|"]
    for m in ("image", "audio"):
        for band, r in j[m].items():
            rows.append(f"| {m} | {band} | {r['poles']:,} | {r['gain']:.3g} ({r['gain_lens']:.2g}) | {pct(r['raises'])} | "
                        f"{pct(r['beats_lens'])} |")
    return "\n".join(rows)


def head_media_text(j: dict) -> str:
    out = []
    for m in ("image", "audio"):
        r = j[m]
        read = ", ".join(x[0] for x in r["top_read_ratio"][:4])
        top = ", ".join(f"{x[0]} ({x[1]:.2f})" for x in r["top_content"][:4])
        writers = ", ".join(x[0] for x in r["top_write_mid"][:4])
        out.append(f"- **{m}** ({r['n']} documents, {r['classes']} classes): the right label's loss is below a wrong one's "
                   f"for {pct(r['accuracy'])} ({r['nll_right']:.2f} against {r['nll_wrong']:.2f} nats). Most read from the "
                   f"text: {read}; largest extra loss when zeroed (nats): {top}; top label writers: {writers}.")
    b = j["image"]["bands"]
    return "\n".join(out) + ("\n\nShare of each band's heads that cost the right label more than a wrong one at z > 3, and "
                             "that write the right class at q ≤ 0.05, images: " + "; ".join(
                                 f"{k} {pct(r['content_heads'])}, {pct(r['write_mid_heads'])}" for k, r in b.items())
                             + ". For sound, no head passes either.")


def ladder_catalog_text(ladder: dict) -> str:
    """The dataset card's section on the Qwen3 family's other sizes (findings §19), labelled where their release has labels."""
    if not ladder:
        return ""
    rows = []
    for m, x in ladder.items():
        steer = summary(f"causal_lens_{x['dir']}.json")["targets"]["steer 1x"]
        r = next(v for k, v in steer.items() if k not in ("logit", "J"))["r_med"]  # the model's own R-lens
        edge = next(L for L in range(len(r)) if min(r[L:]) >= 0.35)
        rows.append(f"| [`{m.split('/')[-1]}`](https://huggingface.co/{m}) | `{x['dir']}/` | {x['layers']} × {x['neurons']:,} | "
                    f"{2 * x['layers'] * x['neurons']:,} | {x['layers']} × {x['heads']} | {x['kept']:,} | L{edge} |")
    sides = {side: list(dict.fromkeys(c.removeprefix(f"{x['dir']}-{side}-") for x in ladder.values() for c, *_ in x["configs"]
                                      if c.startswith(f"{x['dir']}-{side}-") and not c.endswith(("-labels", "-lineage"))))
             for side in ("neurons", "heads")}
    docs = " or ".join(sorted({f"{x['docs']:,} documents ({x['positions']:,} positions)" for x in ladder.values()}))
    return f"""
## More sizes of Qwen3

The rest of the Qwen3 family to 14B, post-trained and base (Qwen released dense bases up to 14B), catalogued as
Qwen3-8B is to see what changes with size (§19), {ladder_labels(ladder)}. Each has its own lenses (in
[`{REPO}`](https://huggingface.co/{REPO})), the same {docs} of activation text (a base renders the chat slice
with its post-trained sibling's template) and the same tables: for neurons {", ".join(f"`{s}`" for s in sides["neurons"])},
for heads {", ".join(f"`{s}`" for s in sides["heads"])}, and `labels` where it has labels; and the same plain files, its causal
sample 32 random neurons a layer.
Configs are named as above, `<folder>-neurons-<table>` and `<folder>-heads-<table>`, a row per pole or head.

| model | folder | neurons | poles | heads | kept tokens | R-lens reads writes from |
|---|---|---|---|---|---|---|
""" + "\n".join(rows) + """

The last column is the first layer from which the R-lens read of a write predicts steering at a median r of 0.35 or more
(§3's protocol; 0.98-0.99 in every model's last quarter). Before it the S-lens reads both sides, as through Qwen3-8B's L3,
and inputs turn to the R-lens at about a quarter of the depth (§19), later in the bases. The S-lens names firing tokens far
more often at 28 layers than from 36 on, past the first quarter (16-26% of firing poles against 2-10%).

Qwen3-4B and Qwen3-0.6B are pruned from Qwen3-8B and Qwen3-1.7B (§20): their heads are the parents' one for one, and each of
their neurons comes from one of the parent's, the most active kept, in order of activation. The `lineage` table names each
neuron's parent (`parent_layer`, `parent_neuron`, `parent_pole`), and in the 8B and the 1.7B each neuron's child, or none
where it was cut (`child_*`); a base has its post-trained model's table, since post-training keeps the indices. A neuron
with no such neuron has −1 and pole 0. `parent_status` says how sure the match is: `identified` when the weights' match is
also the best of an independent signal (the correlation of the two neurons' activations over the same text, by Pearson or
Spearman, or the tokens their writes' R-lens reads share; `parent_by` names those that agree), which happens by chance for
under 0.2% of a layer; `supported` when it is in such a signal's top four; `provisional` on the weights alone; and
`near-silent` for the 4B's near-silent neurons at L1-L3, which match the 8B's near-silent neurons as a class but not one by
one. Of the 4B's neurons 93.3% are identified (96.5% of those that fire), 1.2% supported, 2.2% provisional and 3.3%
near-silent; of the 0.6B's, 85.3%, 5.0%, 9.7% and none. `child_status` adds `cut`.
"""


def others_catalog_text(others: dict) -> str:
    """The dataset card's section on the other families' catalogued models (``OTHERS``)."""
    if not others:
        return ""
    rows = []
    for m, x in others.items():
        path = SUMMARY / f"causal_lens_{x['dir']}.json"
        edge = "–"
        if path.exists():
            steer = json.loads(path.read_text())["targets"]["steer 1x"]
            r = next(v for k, v in steer.items() if k not in ("logit", "J"))["r_med"]  # the model's own R-lens
            edge = next((f"L{L}" for L in range(len(r)) if min(r[L:]) >= 0.35), "–")
        poles = arch.n_poles(m) * x["layers"] * x["neurons"]
        rows.append(f"| [`{m.split('/')[-1]}`](https://huggingface.co/{m}) | `{x['dir']}/` | {x['layers']} × {x['neurons']:,} | "
                    f"{poles:,} | {x['layers']} × {x['heads']} | {x['kept']:,} | {edge} |")
    docs = " or ".join(sorted({f"{x['docs']:,} documents ({x['positions']:,} positions)" for x in others.values()}))
    pythia = [m for m in others if m in PYTHIA]
    sizes = [m.split("/")[-1].removeprefix("pythia-").upper() for m in pythia]
    intro = " and ".join(([f"The Pythia suite from {sizes[0]} to {sizes[-1]} (EleutherAI's GPT-NeoX models, every size trained "
                           "on one data order)"] if pythia else []) + (["OLMo 3 7B (AI2's base model)"] if OLMO in others else []))
    notes = []
    if pythia:
        tables = {side: list(dict.fromkeys(c.removeprefix(f"{others[m]['dir']}-{side}-") for m in pythia
                                           for c, *_ in others[m]["configs"] if c.startswith(f"{others[m]['dir']}-{side}-")))
                  for side in ("neurons", "heads")}
        notes.append(f"- **Pythia** has for neurons {', '.join(f'`{t}`' for t in tables['neurons'])}, for heads "
                     f"{', '.join(f'`{t}`' for t in tables['heads'])}, and every plain file, its causal sample 32 random neurons "
                     "a layer. Its MLP is ungated, `W_out GELU(W_in x + b_in) + b_out`, so each neuron has one pole (`pole` is +1, a "
                     "row per neuron), read through its input row in place of a gate row; `cos_gate_up` and `cos_write_up` are NaN. "
                     "Its LayerNorms read the centred residual, so read rows and writes are centred. Attention and the MLP read "
                     "the layer's input side by side, so a head's write is read at the layer's output, and a neuron's head "
                     "sources are the earlier layers'. Its biases are a constant source: `const_share` in `neurons-sources` (`q_`, "
                     "`k_`, `v_const_share` in `heads-sources`) is their share, so the shares still sum to 1. Its training "
                     "checkpoints, which §25 reads, are not released.")
    if OLMO in others:
        x = others[OLMO]
        tables = {side: [c.removeprefix(f"{x['dir']}-{side}-") for c, *_ in x["configs"] if c.startswith(f"{x['dir']}-{side}-")]
                  for side in ("neurons", "heads")}
        notes.append(f"- **OLMo 3 7B** has for neurons {', '.join(f'`{t}`' for t in tables['neurons'])}, for heads "
                     f"{', '.join(f'`{t}`' for t in tables['heads'])}, and every plain file, its causal sample 32 random "
                     "neurons a layer. Its MLP is SwiGLU, two poles a neuron as in Qwen3, but it norms only its "
                     "sublayers' outputs: a neuron reads the residual itself, through its raw gate and up rows, and its write "
                     "passes the post-feedforward norm's weight, as Gemma 4's does. `heads-reads` has two more column groups, "
                     "`beta_S` and `decay_S`, for Gated DeltaNet heads, empty here.")
    return f"""
## {others_title(others)}

{intro}, catalogued as the Qwen3 sizes are, without labels (labels need a reading plan, which Qwen3 and Gemma 4 have).
Each has its own lenses (in [`{REPO}`](https://huggingface.co/{REPO})) and the same {docs} of activation text, the chat
slice as plain `User:` / `Assistant:` turns, since none has a chat template.
Configs are named as above, `<folder>-neurons-<table>` and `<folder>-heads-<table>`.

| model | folder | neurons | poles | heads | kept tokens | R-lens reads writes from |
|---|---|---|---|---|---|---|
""" + "\n".join(rows) + """

The last column is as in [More sizes of Qwen3](#more-sizes-of-qwen3): the first layer from which the R-lens read of a write
predicts steering at a median r of 0.35 or more (§3's protocol), where the causal sample is built.

""" + "\n".join(notes) + "\n"


def dataset_card(f: dict, ladder: dict, others: dict, lens_rev: str, date: str) -> str:
    q, g = f["Qwen/Qwen3-8B"], f["google/gemma-4-12B"]
    ladder = {m: ladder[m] for m in QWEN3 if m in ladder and "configs" in ladder[m]}  # those with a released catalog
    others = {m: others[m] for m in OTHERS if m in others and "configs" in others[m]}
    configs = [c for x in f.values() for c in x["configs"]]
    yaml = "\n".join(f"- config_name: {c}\n  data_files: \"{glob}\"" + ("\n  default: true" if i == 0 else "")
                     for i, (c, glob, _, _) in enumerate(configs + [c for x in (*ladder.values(), *others.values()) for c in x["configs"]]))
    more_sizes = (f"\n\nThe rest of the Qwen3 family, 0.6B to 14B, post-trained and base, is catalogued the same way, {ladder_labels(ladder)}: "
                  "[More sizes of Qwen3](#more-sizes-of-qwen3).") if ladder else ""
    more_sizes += (f" So are {others_title(others)}, without labels: [{others_title(others)}]({others_anchor(others)}).") if others else ""
    ladder_folders = ", and those under [More sizes of Qwen3](#more-sizes-of-qwen3)" if ladder else ""
    ladder_folders += f" and [{others_title(others)}]({others_anchor(others)})" if others else ""
    ladder_limit = f" (Qwen3's other sizes catalogued too, {ladder_labels(ladder)}" if ladder else ""
    ladder_limit += (f"{', and ' if ladder else ' ('}{others_title(others)} without labels" if others else "") + (")" if ladder or others else "")
    label_checks = label_check_text([m for m in QWEN3 + MODELS if m in f or m in ladder])
    ladder_license = (", and for [More sizes of Qwen3](#more-sizes-of-qwen3) the models listed there (Apache 2.0)") if ladder else ""
    ladder_license += (f", and for [{others_title(others)}]({others_anchor(others)}) the models listed there (Apache 2.0)") if others else ""
    config_rows = "\n".join(f"| `{c}` | {rows:,} | {what} |" for c, _, what, rows in configs)
    ql, gl = summary("reads_at_firings_qwen3-8b.json"), summary("reads_at_firings_gemma-4-12b.json")
    neuron_cols = {"read_R": "`read_R`", "read_S": "`read_S`", "write_R": "`write_R`", "write_S": "`write_S`",
                   "token_detector": "token mode", "silent": "near-silent"}
    head_labels = {m: (SUMMARY / f"labels_heads_{m}.md").read_text().strip() for m in ("qwen3-8b", "gemma-4-12b")}
    media = summary("media_tables_gemma-4-12b.json")
    xm = summary("gemma4_media/crossmodal.json")["text_image_audio"]["all_three"]
    triples = "; ".join(f"`L{a} n{b} {'+' if c > 0 else '−'}` {d} / {e}" for a, b, c, d, e in xm["poles"])
    return f"""---
license: cc-by-4.0
pretty_name: neuron-lens
tags:
- interpretability
- neurons
- attention-heads
- r-lens
- s-lens
- multimodal
configs:
{yaml}
---

# neuron-lens: every neuron and attention head of Qwen3-8B and Gemma 4 12B

A catalog of two models' MLP neurons (two poles each) and attention heads:
[`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) ({q['layers']} × {q['neurons']:,} neurons,
{q['layers']} × {q['heads']} heads) and [`google/gemma-4-12B`](https://huggingface.co/google/gemma-4-12B)
({g['layers']} × {g['neurons']:,} neurons, {g['layers']} × {g['heads']} heads). Each unit is read from three
sides:

- **from the weights alone,** through two lenses: what a unit writes and what it reads; for a head, what
  it copies and what it attends to, token by token;
- **from its activations** over about 15.4M positions of web, Chinese, Python and chat text;
- **from the tokens that drive it** when swept through real contexts.

Gemma 4 takes images and sound too, so each of its neurons is also read through lenses fitted on images
and sounds, and against {media['image']['documents']:,} labelled images and {media['audio']['documents']:,}
labelled sounds.{more_sizes}

![What neurons and heads do](figures/01_anatomy.png)

Neurons and heads get the same tables, one row per pole or per head:

| table | neurons | heads |
|---|---|---|
| `reads` | lens reads of the write and the read direction | lens reads of the OV and QK circuits, per token |
| `acts` | activation statistics and top firings | output-norm statistics, top firings, attention patterns |
| `drivers` | the tokens that drive each pole hardest | the tokens that drive each head, as query and as key |
| `labels` | Claude Haiku's labels: where it fires, what it writes | where it fires, what it attends to, what it writes |
| `firings` | what the residual holds, what the MLP layer writes and what the model predicts at the pole's top firings | |
| `edges` | the earlier poles and heads whose writes push it most, and the later poles and heads it pushes most | the earlier poles and heads pushing its value, query and key channels, and the later poles and heads it pushes most |
| `sources` | what drives the pole when it fires, and the poles that fire with it | what drives the head when it fires, through its value, query and key, and the poles that fire with it |
| `lineage` (Qwen3-4B, 0.6B, their parents and bases) | the pole's parent in the model it was pruned from, or its child in the model pruned from it | |
| `image`, `audio` (Gemma 4) | the patch or sound it reads, its write in media contexts, the images or sounds that drive it, and whether its media label is its text concept too | how each head attends in those contexts, and which carry what an image or sound shows |

| config | rows | what |
|---|---|---|
{config_rows}

The lenses are [`{REPO}`](https://huggingface.co/{REPO}) at revision `{lens_rev}`. Code, methods and
findings (cited here as §N) are on [GitHub](https://github.com/stdlogits/neuron-lens).

## The lenses

- The **R-lens** reads what a vector makes the model say: `softmax(W_U · norm(J_L x))`, with `J_L` the
  averaged Jacobian from layer `L` to the last layer (for Gemma 4, after its final softcap,
  `30 · tanh(x / 30)`).
- The **S-lens** reads which input tokens put a vector there: token `v` scores
  `c · K_L (W_E[v] − mean(W_E))`, with `K_L` the averaged Jacobian from the embeddings to layer `L`.

Each is fitted at two points of every layer: `out`, the layer's output, and `mid`, its MLP input (after
attention). `out` reads MLP outputs and attention inputs; `mid` reads MLP inputs and attention outputs.
Gemma 4's image and audio lenses are fitted the same way on images and sounds.

| what | where it is | R-lens read | S-lens read | Gemma 4: image and audio lenses |
|---|---|---|---|---|
| a neuron's write | layer `L`'s output | `write_R` | `write_S` | `image.write_R`, `audio.write_R` |
| a neuron's read direction `â ± b̂` | layer `L`'s MLP input | `read_R` | `read_S` | `image.read_png`, `audio.read_wave` |
| what a head reads | layer `L − 1`'s output | a late query (`qk_self_R`) | the token's footprint (keys and values of `ov_*`, `qk_*`) | |
| what a head writes | layer `L`'s MLP input | `ov_R` | `ov_S` | |

## Which read to use where

No read works at every depth. Each model's reading plan (`arch.PLANS` on GitHub, §8) names the most coherent read at
each depth, and its edges cut the depth bands the labels and neuron-lens.com use. For Qwen3-8B (priors: weigh a unit's
sides by its reads, contexts and drivers together):

| band | layers | what drives a neuron | what a neuron writes | what a head writes |
|---|---|---|---|---|
| sensory | L0-L3 | `read_S` (literal tokens) | `write_S` (what it detects, written back) | `ov_S` |
| association | L4-L8 | `read_R`, often an associated concept; `read_S` still names many firing tokens | `write_R`, and `write_S` through L8 | `ov_S` |
| workspace | L9-L20 | `read_R`, `read_S_z`, with `drivers` and `acts` beside them | `write_R`, for steering | `ov_R` (weak at L13-L20) |
| motor | L21-L35 | `read_R` | `write_R`: the next token from about L23, suppression from L32 | `ov_R` |

Where a head looks: `qk_S` at every depth (weak at L13-L20); of its diagonal, `qk_self_S` through L20 (duplicate-token
heads) and `qk_self_R` late (L28-L35; mixed at L21-L27), the heads that look up what is about to be said (§10).

![Which reads work at which depth](figures/03_depth_map.png)

Gemma 4's map has the same shape at its own depths: `read_S` through L13 (falling to under 1% at L9 and rising again at L10-L13),
`read_R` from L11, `write_R` from about L33 (for steering from L11), and `qk_self_R` from L24 (§15).

![Both models by relative depth](figures/17_two_models.png)

Beside the plans' coherence ratings stands a census of how often each read names what can be counted around a pole
(`checks/reads_at_firings.py`, §8): the
read direction's S-lens read the peak tokens of its top firings (`read_S`), its R-lens read the exact drivers (`read_R`),
the write's R-lens read the tokens after the firings (`write_R`), its S-lens read the peak tokens (`write_S`); each scored
against another pole of the layer on the same tokens, and passing at a 5% false discovery rate. A firing is one context
summarized by a token, so these are population results about the reads, and the catalog keeps no per-pole test: a read
that misses so narrow a target isn't wrong. Share of each band's poles (token mode: a third of the top firings on one
token), Qwen3-8B:

{band_table(ql["neurons"]["bands"], neuron_cols, "L0-35", "Qwen/Qwen3-8B")}

Gemma 4 12B:

{band_table(gl["neurons"]["bands"], neuron_cols, "L0-47", "google/gemma-4-12B")}

![Gemma 4: what each read names](figures/19_gemma_census.png)

## Conventions

- **Keys.** Neuron tables: `layer`, `neuron` (coordinate `n` of `down_proj`'s input, 0-indexed), `pole`
  (+1 or −1). Both models' gated activations take both signs, so each neuron has two poles with separate
  meanings, {2 * q['neurons']:,} (Qwen3-8B) or {2 * g['neurons']:,} (Gemma 4) rows a layer, the + poles
  first. Head tables: `layer`, `head` (query head) and `kv_head` (the key-value head it reads). `L8 n344 +`
  is `layer` 8, `neuron` 344, `pole` 1; `L20h17` is `layer` 20, `head` 17.
- **Token lists.** `<read>_ids` are 64 token ids of the model's tokenizer, `<read>_val` their scores,
  `<read>_str` the top 8 decoded and joined by ` | ` (newlines as `⏎`). Signal holds to rank 64 (§8).
- **Kept tokens.** Reads cover the tokens seen 5 or more times in the activation corpora, without
  byte-fallback pieces (`token_counts.pt`): {q['kept']:,} for Qwen3-8B, {g['kept']:,} for Gemma 4.
  Undertrained tokens otherwise dominate early reads.
- **`_z`** reads are layer-contrastive: each token's score z-scored across the layer's poles or heads,
  which removes the hub tokens that top most raw reads. **`_neg`**: a head read's bottom.
- **Firings.** A unit's firing in a document is its strongest position there; its top firings are the
  {TOP} documents where that is largest. `contexts` show the first 5, the firing token in `⟦ ⟧` and, for
  heads, the token it attends to most (past position 0) in `⟪ ⟫`.
- **Scale.** A lens read describes a direction, not an effect size; `act_top × w_norm` is a pole's
  typical write within this corpus. A write read is the pole's average push, which steering shows;
  before about L21 of Qwen3-8B, what one firing does depends on its context (§4).
- **Gemma 4.** A neuron's write is what reaches the residual, `s · γ_post ⊙ W_down[:, n]` (its MLP output
  passes a post-feedforward RMSNorm, whose scale the lenses hold constant, and the layer's output is
  scaled by `layer_scalar` `s`); `w_norm` is its norm. The read direction is the gate and up rows times
  the pre-feedforward norm's weight. Sliding-window layers have 8 key-value heads of size 256; every sixth
  layer is global, with one of size 512 whose keys are also its values. A head's write is `W_O` times the
  post-attention norm's weight. Every document starts with `<bos>`, the attention sink, so activation
  statistics start at the first real token and `first_*` is at position 1. The base model has no chat
  template: its chat slice is plain `User:` / `Assistant:` turns.

## Neurons

### `<model>-neurons-reads`: weight-only reads

| columns | read | of |
|---|---|---|
| `write_R`, `write_R_z` | the R-lens, `softmax(W_U · norm(J^out_L w))`; `_val` are probabilities (the logit lens at the last layer) | the write `w` (Qwen3-8B: `±W_down[:, n]`) |
| `write_S`, `write_S_z` | against the S-lens's footprints at the layer's output, through the lens's rotation (`w · U ē`, `K = (K Kᵀ)^½ U`): input tokens whose footprint the write imitates | the write |
| `write_orth_R`, `write_orth_S`, each with `_z` | the same two lenses | the write with its components along the gate and up rows removed: what it adds beyond anything it reads (§6; the idea is [Matthew Khoriaty](https://www.lesswrong.com/users/matthew-khoriaty)'s) |
| `read_R`, `read_R_z` | the R-lens from the MLP input: what the residual says when it drives the pole | the read direction `â ± b̂` as a vector, `s² ⊙ (â ± b̂)` |
| `read_S`, `read_S_z` | the S-lens to the MLP input: input tokens that drive the pole | the read direction |

`â` and `b̂` are the neuron's gate and up rows times the MLP input norm's weight (covectors, what the activation applies
to the residual), at unit length in the residual's metric: `â ± b̂` is a heuristic direction for each pole; a pole whose top firings ride SiLU's negative lobe (`acts`' `neg_lobe`
past a half; §7) reads the up row alone, `∓b̂`, because SiLU is nearly flat there. Also per row: `w_norm`, `cos_gate_up`, `cos_write_gate`, `cos_write_up` (the
cosine in the metric of the pole's write with the gate and up rows, each on the side its firings sit, positive where it writes toward
them; §6), `null_share` (the share of the
write in the bottom 1% of singular directions of `W_U diag(γ)`, where entropy neurons write; Stolfo et
al. 2024) and `vocab_skew`, `vocab_kurt` of `W_U · norm(w)` (Gurnee et al. 2024's prediction and
suppression neurons).

![Read signal by rank](figures/12_rank_depth.png)

### `<model>-neurons-acts`: activation statistics

Over every document of four slices, up to 256 tokens each, in bf16: DCLM held out from the lens
corpus, FineWeb-2 Chinese, codeparrot Python, and UltraChat dialogues ({q['docs']:,} documents and
{q['positions']:,} positions for Qwen3-8B, {g['docs']:,} and {g['positions']:,} for Gemma 4; `docs.parquet`).

- `act_top`: the median of the {TYPICAL} top firings, the pole's typical high activation; `act_max`.
- `rate`: the share of positions past `act_top / 4`, from exact counts on a quarter-octave grid (linear
  between its points); `rate_<slice>` per slice; `pos_share`: where the pole's sign holds; `q50`-`q999`:
  quantiles of the activation times the pole's sign, from the same counts; `mean`, `std`.
- `top_doc`, `top_pos`, `top_val`, `top_gate` (the gate pre-activation there): the {TOP} top firings; `neg_lobe`, the
  share of them on SiLU's negative lobe; `peak_tokens`, `next_tokens` (the tokens after the firings) and the
  first 5 `contexts`; `cur_mode`, `next_mode`, the share of the firings on the most common peak token, or before
  the most common next token. A pole with `act_top` under 0.05 is near-silent.
- `first_max`, `first_tokens`, `first_chat`: the first position (left out above, where the attention
  sink forms), where activations depend on the token alone: the largest over every kept token, the 3
  tokens that reach it, and the value on the chat transcript's opening token. Many of Qwen3-8B's L2-L3
  poles do their work there (§2).

![Activation scale and quiet poles by layer](figures/06_activations.png)

### `<model>-neurons-drivers`: exact token drivers

Every kept token at position 24 of 8 real documents (4 web, 2 code, 2 chat), averaged over them, bf16:
`drivers` are the 64 tokens with the largest activation at the token itself, `drivers_sum` summed over
it and the 16 positions after. Values are times the pole's sign. For Qwen3-8B, an fp32 check through L9
shared 98-99% of a pole's top 20 on average (94-99% for `drivers_sum`; §7).

![Which reads name the exact drivers](figures/11_drivers.png)

### `<model>-neurons-labels`: a label for every pole

Every pole described by Claude Haiku 5.5 from a card of its evidence (batch API, effort low, no thinking; §13):
`fires` (where it fires, 12 words or fewer), `writes` (what its write pushes the model toward when amplified),
each with a confidence 0-1, and `note`. A card shows how often the pole fires and which text slices it favours,
one input read and one write read, 24 tokens each (the reads its model's reading plan names for that depth, §8),
and its first 5 top contexts; a pole that is a faint shadow of the neuron's other pole keeps only its write read
and is marked (§7). Each model has its own prompt with worked examples (`scripts/prompts/<model>/neurons.md` on
GitHub). Gemma 4's cards are text alone (no images or sounds). A handful of poles have empty labels.
{label_checks}

![Random poles read blind](figures/15_lens_blind.png)

### `<model>-neurons-firings`: reads at the firings

The residual at a pole's {TOP} top firings, averaged (each firing scaled by its residual's RMS) and read through the lenses, §6:
`before_R`, `before_S`, the residual entering the MLP, through `mid`: what the pole's input holds where it fires; `mlp_R`, `mlp_S`, the
layer's whole MLP output there, through `out`: what the layer writes when the pole fires, the pole and the neurons firing with it;
and `pred`, the model's mean next-token logit there. The `_S` reads meet the footprints through the lens's rotation, as `write_S`. Each has a `_z`
variant across the layer's poles that fired. `n_firings`: how many firings went in; a pole with none has `−1`, NaN and empty previews.
`parallel`, `orthogonal`, means over the firings: how much the pole's write amplifies (positive) or suppresses (negative) the part of the
residual it reads, as a multiple of that part, and how much it adds off that direction, on the same scale.

### `<model>-neurons-sources`: what drives a pole, and what fires with it

At a pole's first 5 top firings, the exact RelP split of its activation over the embedding, the heads and earlier neurons (§12). `driven_*`:
the {TOP} upstream poles with the largest mean share, `driven_head_*` the same of the heads, and `emb_share`, `heads_share`,
`neurons_share` each kind's mean share. `with_*`: the {TOP} earlier poles active at `act_top / 4` or more at the pole's firings, by lift
(`with_lift`, the share of those firings where they are active over their overall `rate`), with that share (`with_co`). `n_contexts`: the firings used. The three relations
differ: of a pole's top 16 driven-by sources, a median of 31-44% are in its top 16 wired-to or fires-with lists on Qwen3-8B, and 0-19% on Gemma 4 (every pole).

### `<model>-neurons-edges`: direct weight edges

What a neuron writes reaches every later layer's MLP input, so each pole has a direct edge to
every pole of a later layer (§12). Per pole, its {TOP} strongest in-edges (`in_*`, from earlier poles) and
out-edges (`out_*`, to later ones), strongest first: `_layer`, `_neuron`, `_pole` name the other pole;
`_cos` is the cosine of the earlier pole's write with the later pole's read direction, in the residual's metric at
the later pole's MLP input, and `_push` is `cos · act_top · ‖w‖ · gain / rms` (`‖w‖` in that metric), how far one of the
earlier pole's top firings moves the later pole's normalized input along its read direction (`rms` the residual's median RMS at the later layer's MLP
input; `gain` is 1 for Qwen3-8B and, for Gemma 4, the layer scalars between the two poles times the typical scale of the norm after the earlier MLP). Positive: the earlier pole's firing drives the later pole; negative: it pushes against it.
Edges rank by |push| among those with |cos| ≥ 5/√d = 0.078; `−1` and NaN fill shorter lists.

Edges are wiring, not traffic: on Qwen3-8B, a pole's push ranks every upstream neuron's effect when it fires at
Spearman 0.88, but its in-edges are a tenth of the 16 units that contribute most there, which are mostly
units firing with it (§12). At L1-L3, where most top firings ride SiLU's negative lobe, a pole is read
by its up row (§7). Each pole also lists its {TOP} strongest head in-edges (`in_head_*`, from earlier or
same-layer heads in sequential blocks) and head out-edges per receiving channel (`{{v,q,k}}_out_head_*`),
scored as in `heads-edges` below.

### `gemma-4-12b-neurons-image`, `gemma-4-12b-neurons-audio`: images and sound

Gemma 4 has no vision or audio encoder network: an image is 64 slots of 48 × 48-pixel patches (384
pixels a side) and a sound 64 slots of 40 ms at 16 kHz, each entering the residual through a few norms
and one linear map. One row per pole, beside the text tables:

| columns | what |
|---|---|
| `read_S_basis` | the read direction through the modality's S-lens to the MLP input, `c · K^mid_L`: coordinates (fp16) on the S-lens basis |
| `read_png` (image) | the 48 × 48 patch the direction reads: `read_S_basis` through the patch embedder back to pixels, at ±3 standard deviations around grey |
| `read_wave` (audio) | the 40 ms waveform it reads, 640 samples at 16 kHz (fp16) |
| `write_R`, `write_R_z` | the write through the modality's R-lens: what it makes the model say in image or audio contexts |
| `label`, `label_z`, `label_mean`, `labels_str` | its top labels by the z of its mean activation over each label's documents (labels on 8 or more documents: {media['image']['labels_scored']:,} for images, {media['audio']['labels_scored']:,} for sound) |
| `sig`, `stable`, `auroc_heldout` | the top label past the shuffled-label null's 99th percentile for its layer; in the top 5 of both halves of the documents; chosen on even documents, its AUROC on odd ones |
| `top_doc`, `top_val` | the {TOP} documents with its largest mean activation (rows of `media/<modality>_docs.parquet`) |
| `text_fire_rank`, `text_read_rank`, `text_write_rank` | for a reliable label, its rank among the modality's labels on the text side (1 first, 0.5 chance): firing on the label's words, the text S-lens read, the text R-lens write |

A media read sums over a document's 64 slots, so it is one pattern wherever it sits, not a map of
where. Read `read_png` as what the pole's input direction looks like in pixels, a projection: added to
held-out images it raises the pole only at L0-L5 (§16). The exemplars say what fires a pole, and the
optimised reads below are patterns that drive it.

{media_table(media)}

![The patch each neuron reads, and the patch that drives it](figures/21_media_gallery.png)

**One concept in three modalities** (§17). {xm['passing_both']} poles pass all three text tests for both their
image and their audio label, of {xm['scored_in_both']:,} scored in both (independent lists would share
{xm['expected_if_independent']:.1f}): {triples}.

![One concept in text, images and sound](figures/22_crossmodal.png)

### `gemma-4-12b-neurons-image-optimised`, `gemma-4-12b-neurons-audio-optimised`

For the 48 poles a layer (L0-L35) with the strongest reliable label: one slot pattern, the same in all
64 slots, started from the S-lens read and optimised by gradient ascent through the model (24 Adam steps
over 128 images or clips; at most 0.08 of the pixel range, or 0.3 of each frame's RMS). `opt_png` or
`opt_wave` (in units of a frame's RMS), `gain` (the pole's mean activation over the slots of 8 held-out
documents with the pattern added, minus without), `gain_lens` (the same for its S-lens read),
`act_base`. Gains are in the pole's activation units:

{optimised_table(summary("media_optimised_gemma-4-12b.json"))}

The audio test clips are among the audio S-lens's fitting clips (all of ESC-50), though not the
optimisation's.

## Heads

A head reads token `v` as its S-lens footprint at layer `L − 1`'s output (the embedding at L0) and writes
into layer `L`'s MLP input. Its OV circuit maps what it reads to what it writes, and its QK circuit
decides where it reads, both over the whole vocabulary (§10).

### `<model>-heads-reads`: weight-only reads, per token

| columns | read |
|---|---|
| `ov_R`, `ov_R_neg` | each token's z in its own column of the OV map read through the R-lens: where `v` ranks in what the head makes the model say when it reads `v`. The tokens it copies most, and suppresses most |
| `ov_S`, `ov_S_neg` | the same against the S-lens's footprints, through the lens's rotation as `write_S`: whether the write makes the residual look as if `v` were there (the record through L8) |
| `qk_S`, `qk_S_neg` | each key token's z over the vocabulary under the head's mean query: what it attends to and avoids, whatever the query |
| `qk_self_S` | each token's z in its own row of the QK map, its footprint as the query too: where a position holding the token ranks earlier copies of it among the keys |
| `qk_self_R` | the same with the query the R-lens direction at `L − 1`'s output that promotes the token: where a position about to say it ranks earlier copies of it (from L1; empty at L0) |
| `ov_R_copy`, `ov_S_copy` | Elhage et al.'s copying score Σλ/Σ\\|λ\\| of each OV map: +1 copies what it reads, −1 suppresses it |
| `qk_self_S`, `qk_self_R` (numbers) | each diagonal's median z over tokens: duplicate-token heads score high on `qk_self_S`; late heads that look up what is about to be said on `qk_self_R`, copy suppressors among them where `ov_R_copy` is negative |
| `qk_ctx_rho` | Spearman over tokens between `qk_S` and the attention each token receives in context |
| `qk_ov_rho` | Spearman over tokens between `qk_S` and `ov_R`: does the head attend to what it copies? |

The QK map is `q̃ᵀ R̄ k̃`, with the q/k norms' true derivative averaged over real positions and RoPE
averaged over the head's own attention offsets, footprints at unit length: it reads which tokens a head
favours, not position-only behaviour such as previous-token or induction attention.

{head_reads_text(summary("reads_qwen3-8b.json"))} For Gemma 4, `qk_self_S` at AUROC {summary("reads_gemma-4-12b.json")["qk_self_S_auroc"]:.2f}.

{seek_text(summary("head_seek_qwen3-8b.json"), summary("head_seek_gemma-4-12b.json"))}

### `<model>-heads-acts`: firings and attention patterns

Over the same documents, from position 16 (a head with few keys attends sharply):

- `out_top`, `out_max`, `rate`, `rate_<slice>`, `q50`-`q999`, `mean`, `std`: as for neurons, of the norm
  of the head's output as it reaches the residual (`‖W_O^h z‖`; for Gemma 4, after its post-attention norm);
- `top_doc`, `top_pos`, `top_val`, `src_pos` (the position each firing attends to most, past the first),
  `peak_tokens` (query tokens), `src_tokens` (attended tokens), `contexts`;
- `sink`, `prev`, `self`: the mean attention from queries at 16+ to the first position, to the token
  before and to itself; `induction`, `duplicate`: over 64 sequences of 64 random tokens said twice,
  attention from the second copy to the token after the first occurrence, and to the occurrence;
- `cur_mode`, `src_mode`: the share of the firings on the most common query token, or attending most to the
  most common token.

### `<model>-heads-drivers`: exact token drivers

In the same pass as the neurons': `drivers`, the 64 tokens with the largest output norm at their own
position (the token as the query), and `keys`, the 64 that receive the most attention from the 16
positions after them (the token as the key).

### How often head reads name their firings

`checks/reads_at_firings.py` (§11), at each head's top firings, with the attended token: `ov_R` (its OV column promotes the
token after the query), `ov_copy` (its own `ov_R` z: the head promotes what it reads), `ov_S` (its own `ov_S` z), `qk_S` (its
`qk_S` z: the QK read predicts what the head attends to), against the layer's other heads on the same firings, at a 5% false
discovery rate over all heads; and the share with an attention pattern score past a threshold (`prev` or `self` past 0.5,
`induction` or `duplicate` past 0.3). As for neurons, these are population results, and the catalog keeps no per-head
test. Share of each band's heads, Qwen3-8B:

{band_table(ql["heads"]["bands"], {"ov_R": "`ov_R`", "ov_copy": "`ov_copy`", "ov_S": "`ov_S`", "qk_S": "`qk_S`",
                                     "pattern": "pattern"}, "L0-35", "Qwen/Qwen3-8B")}

The S-side tests pass for almost no head. S→S copying and the mean query's favourite keys are shared by a
layer's heads, so at a head's own firings they don't tell it from its neighbours; they remain reads of
what each head does (§11).

![What each head's reads name](figures/14_head_census.png)

Gemma 4 has 16 heads a layer, so a head's mismatched control has 240 pairs, no p-value falls below
1/241, and BH over its 768 heads passes none. Share of each band's heads at an uncorrected p ≤ 0.05 (5% by
chance):

{band_table(gl["heads"]["bands"], {"ov_R_p05": "`ov_R`", "ov_copy_p05": "`ov_copy`", "ov_S_p05": "`ov_S`",
                                     "qk_S_p05": "`qk_S`", "pattern": "pattern"}, "L0-47", "google/gemma-4-12B")}

### `<model>-heads-edges`: direct weight edges

Every head's {TOP} strongest direct weight edges with earlier and later poles and heads (`16_edges.py`, §12):
`{{v,q,k}}_in_*` (earlier poles into the head's value, query or key channel), `out_*` (same- or later-layer
poles pushed by the head), and `{{v,q,k}}_in_head_*`, `{{v,q,k}}_out_head_*` (earlier and later heads per
channel). Each head is represented by gauge-invariant, GQA-distinct factored operators (`neuron_lens.heads.operators`,
incorporating q/k/v norm derivatives, average RoPE rotations and gates where `acts.pt` is present); edges score
by unsigned Frobenius composition `cos = ‖B A‖_F / (‖B‖_F ‖A‖_F)` in the receiving residual metric above a
Haar-rotation tail-matched significance floor matching `5σ` at rank 1, ranked by modeled RMS `push`.

### `<model>-heads-labels`: a label for every head

Qwen3-8B:

{head_labels["qwen3-8b"]}

Gemma 4 12B: its write labels are near chance, so read them as guesses.

{head_labels["gemma-4-12b"]}

### `gemma-4-12b-heads-image`, `gemma-4-12b-heads-audio`: heads in image and audio contexts

64 labelled images (mini-ImageNet) and 64 sounds (ESC-50, the classes in turn), each in the media prompt
and followed by ` a <label>`, its own and another class's (§18). Per head and modality: `read`,
`read_ratio` (attention from the text after the media to its slots, and that over an even spread),
`sink`, `self`, `within`, `nbr` (attention from a slot to itself, the other slots, and its grid
neighbours or the frame before); `abl_right`, `abl_wrong`, `content`, `content_z` (each head zeroed: the
change in the label's loss, right and wrong, and their difference); `write_mid`, `write_logit` and their
`_q` (the head's output at the article read through the R-lens and the logit lens: the right class's
mean percentile among the classes, against 200 label shuffles); `top1_mid`, `top1_logit`.

{head_media_text(summary("head_media_gemma-4-12b.json"))}

![Heads in image and audio contexts](figures/23_heads_media.png)

## Plain files

Per model folder (`qwen3-8b/`, `gemma-4-12b/`{ladder_folders}):

- `docs.parquet`: each activation document's `slice`, its `line` in the slice's file and its length.
  The slices' sources, revisions and row ids are in `data/corpus/act-<slice>.provenance.json` on GitHub:
  the corpus is not re-hosted here.
- `token_counts.pt`: `counts[v]`, how often token `v` occurs in the activation corpora (`by_slice` per
  slice).
- `causal/causal.pt`: the causal sample (§3, §15). `picks`: {q['causal_picks']:,} Qwen3-8B neurons
  `(layer, neuron)`, 32 random per layer plus named ones, or {g['causal_picks']:,} of Gemma 4's, 24 random
  per layer. Per neuron and pole: `steer` `[neuron, pole, dose, vocab]`, the mean change in log-probs
  over positions 16-63 of 16 64-token DCLM contexts (`contexts`) when the write is added there at 1× and
  4× `alpha` (the pole's `act_top`); `ablate_pos` and `ablate_win`, clean − ablated log-probs with the
  neuron zeroed at its peak in its first 8 top documents, at that position and summed over the next 8;
  `top_doc` (rows of `docs.parquet`) and `top_pos`, where each of those ablations was made, as in the
  `acts` table (−1 where the pole never fired); `dlogp_next`, the next token's change per document;
  `fired`, the activation there. Every input is in the file, so it can be re-measured from it alone.
  bf16 (Qwen3-8B's on MPS); weak effects differ by device (§3).
- `gemma-4-12b/media/{{image,audio}}_docs.parquet`: each image or sound document's `source`, `labels`,
  `caption`, `ref` (JSON: the dataset, config, split and revision, the row's own identifiers, the media
  file's path and its bytes' SHA-1) and `link`. The images and sounds are not re-hosted;
  `data/corpus/media-<modality>.provenance.json` on GitHub lists every source with its license.
{ladder_catalog_text(ladder)}{others_catalog_text(others)}
## Loading

```python
import pandas as pd

base = "hf://datasets/{DATASET}/qwen3-8b"
reads = pd.read_parquet(f"{{base}}/neurons/reads/L08.parquet")
reads.query("neuron == 344 and pole == 1")[["write_R_str", "read_R_str", "read_S_str"]]
heads = pd.read_parquet(f"{{base}}/heads/reads.parquet").merge(pd.read_parquet(f"{{base}}/heads/acts.parquet"))
heads.query("layer == 20 and head == 17")[["ov_R_str", "qk_S_str", "duplicate", "contexts"]]

base = "hf://datasets/{DATASET}/gemma-4-12b"
image = pd.read_parquet(f"{{base}}/neurons/image/L33.parquet").query("neuron == 6099 and pole == 1").iloc[0]
docs = pd.read_parquet(f"{{base}}/media/image_docs.parquet")
image[["label", "labels_str", "text_fire_rank"]], docs.loc[image["top_doc"][:4], ["labels", "link"]]
```

## Limits

- Two models read in depth{ladder_limit}; the text lenses are fitted on English-heavy web text, Gemma 4's media lenses on COCO
  photos and ESC-50 sounds.
- Activation statistics come from bf16 passes over documents of up to 256 tokens; top firings are one
  per document.
- The tests are token-level, over at most 64 firings per unit and 64 exact drivers per pole. A read can be right about a
  concept that shows in no single token (§8).
- Heads are read through their circuits one token at a time: a head whose role depends on the query's
  context, or on position alone, is read only through `acts`.
- Media labels name what a whole image or sound is about, not each patch or frame; media reads lose
  fidelity with depth (§16).

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The catalog is derived from
[`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) and
[`google/gemma-4-12B`](https://huggingface.co/google/gemma-4-12B) (both Apache 2.0){ladder_license}. Its `contexts` quote
short excerpts of the activation corpora, which keep their own terms:
[DCLM](https://huggingface.co/datasets/HuggingFaceFW/dclm_100BT-shuffled) (CC BY 4.0),
[FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (ODC-By 1.0),
[codeparrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) (code from public GitHub
repositories, under their licenses) and
[UltraChat-200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (MIT). The media
documents' labels and captions come from their source datasets, under those datasets' terms (some
non-commercial); the images and sounds themselves are only linked. By [@_a9lim](https://x.com/_a9lim)
and [@treetowntree](https://x.com/treetowntree) with Claude (Anthropic), {date}. [Matthew Khoriaty](https://www.lesswrong.com/users/matthew-khoriaty) suggested the orthogonal write read.
"""


# ---------------------------------------------------------------- the release

def upload_tables(model: str, tables: list[str], branch: str | None = None) -> None:
    """``tables`` of the model's catalog, as they are, to its dataset (``homes``; ``branch`` overrides the home's). A
    table is its ``neurons/<t>/``, ``attn_neurons/<t>/`` shards, ``heads/<t>.parquet``, ``experts/<t>.parquet``,
    ``tokens/<t>.parquet`` and ``neurons/<t>_optimised.parquet``, whichever exist; ``docs`` is ``docs.parquet``, ``media``
    the media documents, ``tokens`` the token tables; ``files`` the release's plain files (``catalog_files``: the
    documents, ``token_counts.pt``, the causal sample, the media documents); ``all`` every table and file the model has
    here (files already up are not sent again)."""
    stem, api = arch.stem(model), HfApi()
    _, dataset, home = homes(model)
    branch = branch or home
    api.create_repo(dataset, repo_type="dataset", private=True, exist_ok=True)
    if branch:
        api.create_branch(dataset, repo_type="dataset", branch=branch, exist_ok=True)
    named = {"docs": ["docs.parquet"], "media": ["media/*_docs.parquet"], "tokens": ["tokens/*.parquet"], "all": ["**/*.parquet"]}
    if "files" in tables or "all" in tables:
        api.create_commit(dataset, repo_type="dataset", revision=branch, commit_message=f"{stem}: files",
                          operations=[CommitOperationAdd(f"{stem}/{dest}", src) for src, dest in catalog_files(model)["files"] if src.exists()])
    if rest := [t for t in tables if t != "files"]:
        pats = [p for t in rest for p in named.get(t, [f"neurons/{t}/L*.parquet", f"attn_neurons/{t}/L*.parquet", f"heads/{t}.parquet",
                                                       f"experts/{t}.parquet", f"neurons/{t}_optimised.parquet",
                                                       *(["experts/shared.parquet"] if t == "reads" else [])])]
        api.upload_folder(repo_id=dataset, repo_type="dataset", revision=branch, folder_path=catalog_dir(model), path_in_repo=stem,
                          allow_patterns=pats, commit_message=f"{stem}: {', '.join(rest)}")
    print(f"{time.strftime('%H:%M:%S')} {stem}: {', '.join(tables)} on {dataset}@{branch or 'main'}", flush=True)


def upload_lenses(model: str, sides: tuple[str, ...]) -> None:
    """The model's 3.0 lens files to its lens repo (``homes``): the R-lens of record from its penultimate fit here,
    the S-lens and the scale from their fits here or as released (``write_lenses``, ``write_scale``)."""
    stem, api = arch.stem(model), HfApi()
    repo, _, branch = homes(model)
    out = DATA / "release" / stem
    shutil.rmtree(out, ignore_errors=True)
    facts = write_lenses(model, out, sides=tuple(s for s in sides if s in ("r", "s")))
    if "scale" in sides:
        facts["scale"] = write_scale(model, out)
    api.create_repo(repo, private=True, exist_ok=True)
    if branch:
        api.create_branch(repo, branch=branch, exist_ok=True)
    pats = ([f"{stem}/r-lens/**", f"{stem}/*/r-lens/**"] if "r" in sides else []) + \
           ([f"{stem}/s-lens/**", f"{stem}/*/s-lens/**"] if "s" in sides else []) + ([f"{stem}/scale.pt"] if "scale" in sides else [])
    api.upload_folder(repo_id=repo, folder_path=out.parent, revision=branch, allow_patterns=pats,
                      commit_message=f"{stem}: {', '.join(sides)} (3.0)")
    shutil.rmtree(out, ignore_errors=True)
    print(f"{time.strftime('%H:%M:%S')} {stem}: {', '.join(sides)} on {repo}@{branch or 'main'}: {json.dumps(facts)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=",".join(PARTS), help=f"what to build and upload: {', '.join(PARTS)}; empty for the cards alone")
    ap.add_argument("--branch", default=None, help="the branch of both repos to upload to (default main)")
    ap.add_argument("--tables", default=None, help="only these catalog tables (or all), to the model's 3.0 home "
                                                   "(homes; --branch overrides), without the cards")
    ap.add_argument("--lenses", default=None, help="only these lens files (r, s, scale), to the model's 3.0 home, without the cards")
    ap.add_argument("--dry-run", action="store_true", help="build the files and cards, list what the upload would delete or change, upload nothing")
    ap.add_argument("--from-branch", default=None, help="release the catalog this branch of the dataset holds (sent there with --tables), "
                                                        "not this machine's: the model's folder copied on the Hub")
    args = ap.parse_args()
    if args.tables is not None:
        upload_tables(MODEL, args.tables.split(","), args.branch)
        return
    if args.lenses is not None:
        upload_lenses(MODEL, tuple(args.lenses.split(",")))
        return
    if not (args.branch or args.dry_run):  # 3.0: the 2.x repos' main is what Drowse, the site and others read until the release
        raise SystemExit("until the 3.0 release, a full release goes to a --branch (or --dry-run); --tables and --lenses "
                         "send a model's files to its 3.0 home")
    parts = set(filter(None, args.parts.split(",")))
    if parts - set(PARTS):
        raise ValueError(f"unknown parts: {parts - set(PARTS)}")
    if MODEL not in MODELS + LADDER + OTHERS + LENS_ONLY:
        raise ValueError(f"{MODEL} is in none of MODELS, LADDER, OTHERS and LENS_ONLY")
    if MODEL in LENS_ONLY and parts - {"lenses", "r", "s", "scale"}:
        raise ValueError(f"{MODEL}'s catalog goes to a branch with --tables until the cards cover it")
    if args.from_branch and parts != {"neurons", "heads", "files"}:
        raise ValueError("--from-branch releases the model's whole catalog folder: --parts neurons,heads,files")
    stem = arch.stem(MODEL)
    facts_path = SUMMARY / f"release_{stem}.json"
    facts = json.loads(facts_path.read_text()) if facts_path.exists() else {}
    cfg = arch.text_config(MODEL)
    geo = arch.layout(MODEL)
    max_h, total_h = arch.max_heads(MODEL), sum(l.q_heads for l in geo)
    _, stack = anatomy.skeleton(MODEL)
    facts |= {"model": MODEL, "dir": stem, "layers": cfg.num_hidden_layers, "d_model": cfg.hidden_size,
              "neurons": experts.stack_width(stack), "heads": max_h}
    if total_h != cfg.num_hidden_layers * max_h:
        facts["total_heads"] = total_h
    if experts.sparse(stack.layers[0]):
        facts["experts"] = int(stack.layers[0].mlp.experts.num_experts)
        facts["expert_width"] = int(stack.layers[0].mlp.experts.intermediate_dim)
    api = HfApi()

    # The model's lens files, then the catalog's, staged as the repos lay them out.
    lens_root, data_root = DATA / "release", DATA / "release-data"
    sides = ("r", "s") if "lenses" in parts else tuple(s for s in ("r", "s") if s in parts)
    if sides:
        written = write_lenses(MODEL, lens_root / stem, sides=sides)
        prev = facts.get("lenses", {})
        for k, v in written.items():
            prev[k] = prev.get(k, {}) | v
        facts["lenses"] = prev
    if parts & {"lenses", "scale"}:
        facts["scale"] = write_scale(MODEL, lens_root / stem)
    if MODEL in LENS_ONLY or (parts and parts <= {"r", "s", "scale"}):  # lens files alone, the cards as they are
        if MODEL in LENS_ONLY or ("lenses" in facts and {"R", "S_mid"} <= set(facts["lenses"].get("text", {})) and "scale" in facts):
            facts_path.write_text(json.dumps(facts, indent=1) + "\n")
        lens_files = ([f"{stem}/**"] if "lenses" in parts else
                      ([f"{stem}/r-lens/**", f"{stem}/*/r-lens/**"] if "r" in parts else []) +
                      ([f"{stem}/s-lens/**", f"{stem}/*/s-lens/**"] if "s" in parts else []) +
                      ([f"{stem}/scale.pt"] if "scale" in parts else []))
        if not args.dry_run:
            if args.branch:
                api.create_branch(REPO, branch=args.branch, exist_ok=True)
            api.upload_folder(repo_id=REPO, folder_path=lens_root, revision=args.branch, allow_patterns=lens_files,
                              delete_patterns=lens_files, commit_message=f"{stem}: {' and '.join(sorted(parts))}")
            print(f"{time.strftime('%H:%M:%S')} {stem} on https://huggingface.co/{REPO}", flush=True)
        return
    files = catalog_files(MODEL)
    if not args.from_branch and (empty := [p for p in parts & {"neurons", "heads"} if not files[p]]):
        raise SystemExit(f"{catalog_dir(MODEL)} has no {' or '.join(sorted(empty))} tables, and the release would delete "
                         f"the Hub's: download the model's catalog folder there first, or release a branch with --from-branch")
    if args.from_branch:
        facts |= catalog_facts(MODEL, f"datasets/{DATASET}@{args.from_branch}/{stem}", HfFileSystem())
    else:
        for part in parts & set(files):
            shutil.rmtree(data_root / stem / part, ignore_errors=True) if part != "files" else None
            for src, rel in files[part]:
                link(src, data_root / stem / rel)
        if parts & set(files):
            facts |= catalog_facts(MODEL, str(data_root / stem), LocalFileSystem())
    facts_path.write_text(json.dumps(facts, indent=1) + "\n")
    every = {m: json.loads((SUMMARY / f"release_{arch.stem(m)}.json").read_text()) for m in MODELS}
    ladder = {m: json.loads(p.read_text()) for m in LADDER if (p := SUMMARY / f"release_{arch.stem(m)}.json").exists()}
    others = {m: json.loads(p.read_text()) for m in OTHERS if (p := SUMMARY / f"release_{arch.stem(m)}.json").exists()}

    # The cards, and the figures they show, for both repos.
    date = time.strftime("%Y-%m-%d")
    for root, names in ((lens_root, MODEL_FIGURES), (data_root, DATASET_FIGURES)):
        shutil.rmtree(root / "figures", ignore_errors=True)
        for name in names:
            link(FIGURES / name, root / "figures" / name)
    (lens_root / "README.md").write_text(model_card(every, ladder, others, date))
    built = [] if args.from_branch else [f"{stem}/{rel}" for part in parts & set(files) for _, rel in files[part]]
    stale = ["figures/*", "*/README.md", "*/figures/*"] + ([] if args.from_branch else
        [f"{stem}/*", f"{stem}/**"] if parts >= {"neurons", "heads", "files"} else [f"{stem}/{p}/**" for p in parts & {"neurons", "heads"}])
    if args.dry_run:
        (data_root / "README.md").write_text(dataset_card(every, ladder, others, "(dry run)", date))
        print(f"dry run: cards in {lens_root} and {data_root}")
        if args.from_branch:
            copy_branch(stem, args.from_branch, args.branch, dry_run=True)
        elif built:
            remote_changes(built, stale, data_root, stem, args.branch)
        return
    api.create_repo(REPO, private=True, exist_ok=True)
    if args.branch:
        api.create_branch(REPO, branch=args.branch, exist_ok=True)
    lens_files = [f"{stem}/**"] if "lenses" in parts else [f"{stem}/scale.pt"] if "scale" in parts else []
    api.upload_folder(repo_id=REPO, folder_path=lens_root, revision=args.branch,
                      allow_patterns=["README.md", "figures/*"] + lens_files,
                      delete_patterns=["figures/*", "*/README.md", "*/figures/*"] + ([f"{stem}/**"] if "lenses" in parts else []),
                      commit_message=(f"{stem}: {' and '.join(sorted(parts & {'lenses', 'scale'}))}, cards and figures"
                                      if lens_files else "Cards and figures"))
    lens_rev = api.repo_info(REPO, revision=args.branch).sha[:10]
    print(f"{time.strftime('%H:%M:%S')} model repo at {lens_rev}: https://huggingface.co/{REPO}", flush=True)
    if MODEL in LADDER + OTHERS and not parts & set(files):  # its lenses alone: the dataset and its card stay as they are
        return
    (data_root / "README.md").write_text(dataset_card(every, ladder, others, lens_rev, date))
    api.create_repo(DATASET, repo_type="dataset", private=True, exist_ok=True)
    if args.branch:
        api.create_branch(DATASET, repo_type="dataset", branch=args.branch, exist_ok=True)
    if args.from_branch:
        copy_branch(stem, args.from_branch, args.branch, dry_run=False)
    api.upload_folder(repo_id=DATASET, repo_type="dataset", folder_path=data_root, revision=args.branch,
                      allow_patterns=["README.md", "figures/*", *built], delete_patterns=stale,
                      commit_message=(f"{stem}: {', '.join(sorted(parts - {'lenses'}))}, cards" if parts - {"lenses"} else "Cards")
                                     + f" and figures (reads through {REPO}@{lens_rev})")
    print(f"{time.strftime('%H:%M:%S')} uploaded to https://huggingface.co/datasets/{DATASET}", flush=True)


if __name__ == "__main__":
    main()
