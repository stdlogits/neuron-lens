"""Release the lenses and the catalog on the Hugging Face Hub (pipeline stage 12), one pair of repos per model family
(``arch.FAMILIES``): the lenses to ``stdlogits/rs-lenses-<family>``, the catalog
to the dataset ``stdlogits/neuron-lens-<family>``, each with one card covering the family's models, rebuilt on every run.
``arch.homes`` says where a model's files go: its family's repos (a new family's created private). The 2.x release's
names, ``stdlogits/rs-lenses`` and ``stdlogits/neuron-lens``, carry stub cards pointing to each family's repos
(``--stubs``); Qwen3's repos were renamed from them. Each repo keeps one commit, its current release.

**Lenses.** Per model, ``<model>/r-lens/lens.pt`` is the stacked-Jacobian dictionary of
``camilablank/workspace-lenses`` (``J``, ``n_prompts``, ``source_layers``, ``d_model``, ``provenance``): the R-lens of
record, which ends at the penultimate layer's output (findings §30), its rows from that layer on the identity.
``<model>/r-lens/mid.pt`` is the R-lens from each layer's MLP input in that layout, and ``<model>/s-lens/{mid,out}.pt``
hold the S-lens to each layer's MLP input and output (``K``, ``layers``). ``<model>/scale.pt`` is the residual's
per-coordinate scale (``neuron_lens.metric``, ``02_fit.py --lens scale``), which with the R-lens turns a covector into a
vector. Gemma 4 adds the same under ``image/`` and ``audio/``, fitted on image and audio documents; their S-lenses are
seeded in the subspace the embedder reaches, so ``K[L]`` is ``[d, k]`` with ``basis`` ``[k, d]`` (``K_full = K @
basis``). All are fp32 means over both halves of the documents; ``provenance`` (where the corpus has a record) holds the
split-half difference by layer. A lens not fitted on this machine goes out as its home holds it (``carry``), with its
facts read from its provenance.

**Catalog.** Per model, the catalog as ``neuron_lens.catalog`` lays it out, one viewer config per table:
``mlp_neurons/<table>/L<layer>.parquet``, ``ov_neurons/<table>/L<layer>.parquet`` (a gated mixer's output channels,
Qwen3.5's), ``qk_neurons/<table>/L<layer>.parquet`` (a Gated DeltaNet's key and query channels), ``heads/<table>.parquet``, ``experts/<table>.parquet`` (a sparse model's), ``tokens/reads.parquet`` and
``docs.parquet``, each activation document's source. Beside them, as plain files, ``token_counts.pt`` and the causal
sample, ``causal/causal.pt``. Gemma 4 adds the image and audio tables (``14_media_tables.py``,
``15_media_optimised.py``, ``checks/head_media.py``) and ``media/<modality>_docs.parquet``, each image's or sound's
source row (the media are not re-hosted).

What a card says about a model (its geometry, the lenses' fits, the catalog's configs and row counts) is its release
record, ``data/summary/release_<model>.json``, updated by every run that builds or sends its files (``record``), so a run
for one model rebuilds its family's cards from all of them. A card lists the models whose files its repo holds (``held``,
as ``hub_facts`` last found them) and names the rest under its title, so a family's repos can go public as they fill;
a family with no catalog at its home yet gets no catalog card. The GPU boxes send each model's files to its home as its
stages finish (``--lenses``, ``--tables``; ``scripts/catalog_queue.sh``), and ``--hub-facts`` reads their facts back
from there: the lenses' and the scale's from the pickles in their files (``header``, without the matrices), the
catalog's from the parquet files' footers. The cards embed figures from ``docs/figures/`` (``11_figures.py``), uploaded to ``figures/`` in each
repo, and numbers from ``data/summary/``.

- ``--tables`` sends those tables of the model's catalog, as it holds them, to its home (``--branch`` overrides the
  home's branch), leaving the cards alone; ``--lenses`` the same for its lens files.
- A full run builds the model's ``--parts`` (``lenses``, or ``r``, ``s``, ``scale`` alone; ``catalog``, the model's
  whole catalog folder) from this machine, then its family's cards and figures, and uploads them to its family's repos.
  A full ``catalog`` deletes what this machine's catalog lacks from the model's folder; ``--dry-run`` lists that
  against the revision it would upload to, with what it would add and change in size, and writes the cards without
  uploading. ``--parts ""`` builds and uploads the cards alone.
- ``--from-branch`` releases the model's folders as a branch of its family's repos holds them (the lens folder for
  ``lenses``, the catalog's for ``catalog``), copied on the Hub, the card's numbers read from the parquet files' footers;
  what the target has in those folders and the branch lacks is deleted.
- ``--hub-facts`` refreshes every family model's lens, scale and catalog facts from its home before the cards are
  built (minutes for a family the size of Qwen3's).

    NEURON_LENS_MODEL=... python scripts/12_release.py --tables firings,sources
    NEURON_LENS_MODEL=... python scripts/12_release.py --lenses r,s,scale
    NEURON_LENS_MODEL=... python scripts/12_release.py [--parts lenses,catalog] [--branch b] [--dry-run]
    NEURON_LENS_MODEL=Qwen/Qwen3.5-2B python scripts/12_release.py --parts "" --hub-facts --dry-run
    NEURON_LENS_MODEL=Qwen/Qwen3-8B python scripts/12_release.py --parts lenses,catalog --from-branch next
    python scripts/12_release.py --stubs [--dry-run]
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

from neuron_lens import anatomy, arch, experts, qk_neurons
from neuron_lens.catalog import MODEL, TOP, TYPICAL, catalog_dir, kept
from neuron_lens.paths import CORPUS_DIR, DATA, FITS, ROOT, SUMMARY
from neuron_lens.rules import HALF_RULE_BETA
from neuron_lens.lenses import means
from neuron_lens.transport import SKIP_FIRST, Accumulator

REPO, DATASET, homes = arch.REPO, arch.DATASET, arch.homes  # the 2.x release's names (stubs); each model's home
FAMILIES = ("qwen3", "qwen3.5", "gemma-4", "olmo-3", "olmo-hybrid", "olmicro", "pythia", "daughter")  # arch.FAMILIES in the stub cards' order
QWEN3 = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-4B",
         "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-14B", "Qwen/Qwen3-14B-Base", "Qwen/Qwen3-32B",
         "Qwen/Qwen3-30B-A3B")
PYTHIA = tuple(f"EleutherAI/pythia-{s}" for s in ("14m", "70m", "160m", "410m", "1b", "1.4b", "2.8b", "6.9b", "12b"))
OLMICRO = tuple(f"allenai/olmicro-{s}-base" for s in ("275m", "450m", "810m", "1.4b", "2.7b"))
DAUGHTER = ("Sauers/daughter-eim1",)
# Each family's models in its cards' order; a card covers those with a release record.
FAMILY_MODELS = {
    "qwen3": QWEN3,
    "qwen3.5": tuple(f"Qwen/Qwen3.5-{s}" for s in ("0.8B", "0.8B-Base", "2B", "2B-Base", "4B", "4B-Base", "9B", "9B-Base", "27B",
                                                   "35B-A3B")),
    "gemma-4": ("google/gemma-4-12B-it", "google/gemma-4-12B"),
    "olmo-3": ("allenai/Olmo-3-1025-7B",) + tuple(f"allenai/Olmo-3-7B-{s}" for s in ("Instruct-SFT", "Instruct-DPO", "Instruct",
                                                                                       "Think-SFT", "Think-DPO", "Think")),
    "olmo-hybrid": ("allenai/Olmo-Hybrid-7B",) + tuple(f"allenai/Olmo-Hybrid-{s}-7B" for s in ("Instruct-SFT", "Instruct-DPO",
                                                                                              "Think-SFT")),
    "olmicro": OLMICRO,
    "pythia": PYTHIA,
    "daughter": DAUGHTER,
}
# Models still being run whose family is already public: its cards name them as landing until they have a record.
COMING: dict[str, tuple[str, ...]] = {}
# The model whose summaries a card quotes, in order of preference (``pick``): the family's model read in most depth.
LEAD = {"qwen3": ("Qwen/Qwen3-8B",), "qwen3.5": ("Qwen/Qwen3.5-2B",), "gemma-4": ("google/gemma-4-12B-it", "google/gemma-4-12B"),
        "olmo-3": ("allenai/Olmo-3-1025-7B",), "olmo-hybrid": ("allenai/Olmo-Hybrid-7B",),
        "olmicro": ("allenai/olmicro-2.7b-base", "allenai/olmicro-1.4b-base"),
        "pythia": ("EleutherAI/pythia-6.9b", "EleutherAI/pythia-2.8b"),
        "daughter": DAUGHTER}
TITLE = {"qwen3": "Qwen3", "qwen3.5": "Qwen3.5", "gemma-4": "Gemma 4 12B", "olmo-3": "OLMo 3 7B", "olmo-hybrid": "Olmo Hybrid 7B",
         "olmicro": "Olmicro", "pythia": "Pythia", "daughter": "Daughter (EIM1)"}
ABOUT = {"qwen3": "Qwen's Qwen3 family, post-trained and base (Qwen released dense bases up to 14B), and its mixture of experts",
         "qwen3.5": "Qwen's Qwen3.5 family, hybrids of Gated DeltaNet and gated softmax attention, post-trained and base",
         "gemma-4": "Google's Gemma 4 12B, instruction-tuned and base, which also takes images and sound",
         "olmo-3": "AI2's OLMo 3 7B, its base model and the checkpoints of its two post-training lines, Instruct and Think",
         "olmo-hybrid": "AI2's Olmo Hybrid 7B, a hybrid of Gated DeltaNet and softmax attention: its base model and three "
                        "post-trained checkpoints",
         "olmicro": "AI2's Olmicro suite, small hybrids of Gated DeltaNet and gated softmax attention from 275M to 2.7B "
                    "parameters, base models",
         "pythia": "EleutherAI's Pythia suite (GPT-NeoX models, every size trained on one data order)",
         "daughter": "Daughter (EIM1), the 639K-parameter character-level Chinese poetry transformer trained by the EIM1 agents "
                     "(2 layers, 2 shifted-key attention heads and 128 ReLU neurons a layer, frozen 128-feature descriptors, and an output copy head)"}
ACTIVATION = {"qwen3": "SiLU", "qwen3.5": "SiLU", "gemma-4": "GELU-tanh", "olmo-3": "SiLU", "olmo-hybrid": "SiLU",
              "olmicro": "SiLU", "pythia": "GELU", "daughter": "ReLU"}
LABELLER = {"daughter": "Gemini 4 Neon"}


def labeller(fam: str) -> str:
    return LABELLER.get(fam, "Claude Haiku 5.5")
DELTANET = ("qwen3.5", "olmo-hybrid", "olmicro")  # Gated DeltaNet hybrids: their gated mixers' channels are OV neurons
PARTS = ("lenses", "r", "s", "scale", "kq", "catalog")
MEDIA = {"image": "coco", "audio": "esc50"}  # Gemma 4's media lenses and the corpus each is fitted on
MEDIA_WHAT = {"image": ("COCO 2014 validation images", "image"), "audio": ("ESC-50 clips", "sound")}
FIGURES = ROOT / "docs" / "figures"
LENS_FIGURES = {"qwen3": ("02_lenses.png", "04_lens_reliability.png", "05_chat_lens.png", "07_steering.png", "11_drivers.png",
                          "13_head_lens_sides.png"),
                "gemma-4": ("02_lenses.png", "18_gemma_steering.png", "20_media_reads.png")}
DATA_FIGURES = {"qwen3": ("01_anatomy.png", "03_depth_map.png", "12_rank_depth.png", "06_activations.png", "11_drivers.png",
                          "15_lens_blind.png", "14_head_census.png"),
                "gemma-4": ("01_anatomy.png", "17_two_models.png", "19_gemma_census.png", "21_media_gallery.png",
                            "22_crossmodal.png", "23_heads_media.png")}
SHARDED = ("mlp_neurons", "ov_neurons", "qk_neurons", "k_neurons", "q_neurons")  # a table per layer, L<layer>.parquet; the other sides' tables are one file each
TABLES = {"mlp_neurons": {"acts": "every pole's activation statistics and top firings",
                      "drivers": "every pole's 64 token drivers in real contexts",
                      "reads": "every pole's weight-only reads through both lenses",
                      "labels": "every pole's labels, by Claude Haiku 5.5",
                      "edges": "every pole's strongest direct weight edges from earlier units and to later ones",
                      "firings": "what the residual holds, what the MLP layer writes and what the model predicts at every pole's top firings",
                      "sources": "what drives every pole when it fires, and the poles that fire with it",
                      "copy_reads": "Daughter's copy-head R-lens readouts (copy_gate, copy_lag, pointer copy_target/copy_after, full log P) and 128-feature descriptor readouts",
                      "lineage": "every pole's parent in the model it was pruned from, or its child in the model pruned from it",
                      "image": "every pole's image read and write, the images that drive it, and its cross-modal ranks",
                      "audio": "every pole's audio read and write, the sounds that drive it, and its cross-modal ranks"},
          "ov_neurons": {"acts": "every OV neuron pole's activation statistics, gate and top firings",
                           "drivers": "every OV neuron pole's 64 token drivers in real contexts",
                           "reads": "every OV neuron pole's value, gate and write read through both lenses",
                           "firings": "what the residual holds, what the attention layer writes and what the model predicts at every OV neuron pole's top firings",
                           "sources": "what drives every OV neuron pole's value and gate when it fires, and the poles that fire with it",
                           "edges": "every OV neuron pole's strongest direct weight edges into its value and gate and out of its write",
                           "labels": "every OV neuron pole's labels, by Claude Haiku 5.5",
                           "copy_reads": "Daughter's copy-head R-lens readouts (copy_gate, copy_lag, pointer copy_target/copy_after, full log P) and 128-feature descriptor readouts per synthetic OV neuron",
                           "lineage": "every OV neuron pole's counterpart, the same-index pole, in the model it was pruned from or pruned to"},
          "qk_neurons": {"acts": "every QK neuron pole's key and query activation statistics and top firings",
                            "drivers": "every QK neuron pole's 64 token drivers of its key and of its query, in real contexts",
                            "reads": "every QK neuron pole's key and query rows read through both lenses",
                            "firings": "what the residual holds, what the slot's reads write and what the model predicts at every QK neuron pole's top key and query firings",
                            "sources": "what drives every QK neuron pole's key and query when they fire, what each read retrieves and from where, and the OV neurons it feeds",
                            "edges": "every QK neuron pole's strongest direct weight edges into its key and its query",
                            "labels": "every QK neuron pole's labels, by Claude Haiku 5.5",
                            "lineage": "every QK neuron pole's counterpart, the same-index pole, in the model it was pruned from or pruned to"},
          "k_neurons": {"acts": "every K neuron pole's activation statistics and top firings",
                        "drivers": "every K neuron pole's 64 token drivers in real contexts",
                        "reads": "every K neuron pole's key row read through both lenses, basis stats, M pairs and β",
                        "firings": "what the residual holds and what the model predicts at every K neuron pole's top firings",
                        "sources": "what drives every K neuron pole when it fires, its matches in attention and the OV neurons it feeds",
                        "edges": "every K neuron pole's strongest direct weight edges from earlier MLP and OV neurons",
                        "labels": "every K neuron pole's labels, by Claude Haiku 5.5"},
          "q_neurons": {"acts": "every Q neuron pole's activation statistics and top firings",
                        "drivers": "every Q neuron pole's 64 token drivers in real contexts",
                        "reads": "every Q neuron pole's query row read through both lenses, basis stats and M pairs",
                        "firings": "what the residual holds and what the model predicts at every Q neuron pole's top firings",
                        "sources": "what drives every Q neuron pole when it fires, its matches in attention and the OV neurons it feeds",
                        "edges": "every Q neuron pole's strongest direct weight edges from earlier MLP and OV neurons",
                        "labels": "every Q neuron pole's labels, by Claude Haiku 5.5"},
          "heads": {"acts": "every head's output statistics, top firings and attention patterns",
                    "drivers": "every head's 64 token drivers, as query and as key",
                    "reads": "every head's OV and QK circuits read per token",
                    "labels": "every head's labels, by Claude Haiku 5.5",
                    "edges": "every head's strongest direct weight edges with earlier and later units",
                    "firings": "what the residual holds at the query and attended positions, what the whole attention layer writes and what the model predicts at every head's top firings",
                    "sources": "what drives every head when it fires, through its value, query and key, and the poles that fire with it",
                    "copy_reads": "Daughter's copy-head R-lens (copy_gate, copy_lag) and 128-feature descriptor write readouts per head",
                    "image": "every head in image contexts",
                    "audio": "every head in audio contexts"},
          "experts": {"acts": "every expert's routing and output statistics and top firings",
                      "drivers": "every expert's 64 token drivers, of its output and of its routing",
                      "reads": "every expert's router row and mean map read through both lenses",
                      "labels": "every expert's labels, by Claude Haiku 5.5",
                      "edges": "every expert's strongest direct weight edges into its output and router and out of its write",
                      "firings": "what the residual holds, what the MLP layer and the expert write and what the model predicts at every expert's top firings",
                      "sources": "what drives every expert when it fires, through its output and its router, and the poles that fire with it",
                      "shared": "the shared expert's gate row, a row per layer"},
          "descriptors": {"features": "Daughter's 128 frozen semantic, grammatical and Mandarin phonological descriptor features with top reading and writing MLP neurons"},
          "tokens": {"reads": "every kept token's embedding and unembedding rows read end to end",
                     "glosses": "English poetic glosses and Mandarin pinyin for all 384 characters of Daughter's vocabulary"}}
OPTIMISED = {"image": "the patch that most raises each of the best-labelled poles",
             "audio": "the 40 ms of sound that most raises each of the best-labelled poles"}
RULES = {"ln_rule": "decoder-layer norms' rsqrt held constant (a LayerNorm keeps its centring)", "identity_rule": "act(g) as (act(g)/g)·dg",
         "half_rule": HALF_RULE_BETA, "qk_norms": "true derivative", "attention": "true derivative",
         "scores_norm": "without q/k norms, queries and keys read the input norm's true derivative, values the LN rule"}
SECTIONS = {"gemma-4": "§3, §7, §8, §10, §15, §16, §29", "qwen3.5": "§3, §7, §8, §10, §29, §31"}  # the which-lens list's sources
CREDIT = "By [@_a9lim](https://x.com/_a9lim) and [@treetowntree](https://x.com/treetowntree)"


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
    dataset_id = f"{corpus['repo']}@{corpus['revision']}" if "repo" in corpus else f"{corpus.get('model', meta['model'])}@generated"
    rows = corpus.get("rows", [0, corpus.get("n", sum(acc.n_docs))])
    return {"model_id": meta["model"], "dataset_id": dataset_id,
            "rows": rows, "rows_sha256": meta["rows_sha256"], "n_prompts": sum(acc.n_docs),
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

LENS_FILES = {"r": ("r-lens/lens.pt", "r-lens/mid.pt"), "s": ("s-lens/mid.pt", "s-lens/out.pt")}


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


def side_facts(fs, root: str, side: str) -> dict:
    """What ``write_lenses`` records of one side's lens files, from the provenance in a folder of them (local or on the
    Hub); empty where the files or their provenance are missing (the media lenses have none)."""
    a, b = (header(fs, f"{root}/{f}") for f in LENS_FILES[side])
    if not (a and b and a.get("provenance") and b.get("provenance")):
        return {}
    p, q = a["provenance"], b["provenance"]
    if side == "s":
        return {"S_docs": p["n_prompts"], "S_mid": spread(p["split_half"]), "S_out": spread(q["split_half"])}
    repo, rev = p["dataset_id"].split("@")
    return ({"R_docs": p["n_prompts"], "R": spread(p["split_half"]), "R_mid": spread(q["split_half"]), "corpus": repo,
             "revision": rev, "rows_sha": p["rows_sha256"][:16], "t_max": p["t_max"]}
            | ({"R_target": p["target_layer"]} if "target_layer" in p else {}))


def scale_facts(fs, path: str) -> dict:
    """What ``write_scale`` records of a ``scale.pt`` (local or on the Hub); empty where there is none."""
    h = header(fs, path)
    return {"docs": h["n_prompts"], "split": spread(h["split_half"]["in"] + h["split_half"]["mid"])} if h else {}


def write_lenses(model: str, out: Path, sides: tuple[str, ...] = ("r", "s")) -> dict:
    """Write the model's lens files under ``out`` (text, and for Gemma 4 image and audio) from its fits
    in ``data/fits/``; ``sides`` selects ``r``, ``s`` or both. Return what the card says about them."""
    stem, n_layers = arch.stem(model), arch.text_config(model).num_hidden_layers
    last = n_layers - 1
    facts = {}
    for sub, corpus in [("", arch.lens_corpus(model))] + ([(f"{m}/", c) for m, c in MEDIA.items()] if arch.is_gemma4(model) else []):
        r_layers = n_layers if arch.is_daughter(model) and (FITS / f"r-{stem}-L{n_layers}-{corpus}.pt").exists() else n_layers - 1
        fit = {"r": FITS / f"r-{stem}-L{r_layers}-{corpus}.pt", "s": FITS / f"s-{stem}-L{n_layers}-{corpus}.pt"}
        key = sub.strip("/") or "text"
        info = {}
        d = None
        for side in sides:  # a lens not fitted here goes out as its home holds it (``carry``)
            if not fit[side].exists() and carry(model, [sub + f for f in LENS_FILES[side]], out):
                info |= side_facts(LocalFileSystem(), str(out / sub), side) or {f"{side.upper()}_carried": True}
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
            info |= {"R_docs": sum(r_acc.n_docs), "R": spread(r_acc.split_half("out")), "R_mid": spread(r_acc.split_half("mid")),
                     "R_target": target}
            if sub == "":
                corpus_rec = json.loads((CORPUS_DIR / r["meta"]["corpus"].replace(".jsonl", ".provenance.json")).read_text())
                info |= {"corpus": corpus_rec.get("repo", f"{model} (generated poems)"),
                         "revision": corpus_rec.get("revision", "generated"),
                         "rows_sha": r["meta"]["rows_sha256"][:16], "t_max": r["meta"]["seq_len"]}
        copy_fit = FITS / f"copy-{stem}-L{n_layers}-{corpus}.pt"
        if sub == "" and copy_fit.exists():
            from neuron_lens.daughter_reads import CopyAccumulator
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
    """Stage ``files`` (paths in the model's lens folder) under ``out``, for a lens not fitted here, as the model's home
    holds them (a lens fitted and sent from another machine); False where it lacks any."""
    from huggingface_hub import hf_hub_download
    stem = arch.stem(model)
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


def write_scale(model: str, out: Path) -> dict:
    """Write ``out / "scale.pt"`` from the model's scale fit (as released, where it was not fitted here); return
    what the card says about it."""
    from neuron_lens import metric
    if not (FITS / f"{metric.fit_name(model)}.pt").exists():
        carry(model, ["scale.pt"], out)
        return scale_facts(LocalFileSystem(), str(out / "scale.pt")) or {"carried": True}
    saved = torch.load(FITS / f"{metric.fit_name(model)}.pt", weights_only=False, map_location="cpu")
    acc = metric.Sums.from_state(saved["state"])
    sigma = acc.sigma()
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"in": sigma["in"], "mid": sigma["mid"], "n_prompts": sum(acc.n_docs), "positions": int(acc.sums["n"].sum()),
                "split_half": {p: acc.split_half(p) for p in ("in", "mid")}}, out / "scale.pt")
    print(f"{time.strftime('%H:%M:%S')} {arch.stem(model)} scale written", flush=True)
    return {"docs": sum(acc.n_docs), "split": spread(acc.split_half("in") + acc.split_half("mid"))}


def write_kq_basis(model: str, out: Path) -> bool:
    """Stage ``out / "kq-basis.pt"`` from ``data/fits/kq_basis_<model>.pt`` (or carry from the lens repo); False if absent."""
    from neuron_lens import kq_neurons
    src = kq_neurons.basis_path(model)
    if not src.exists():
        return carry(model, ["kq-basis.pt"], out)
    out.mkdir(parents=True, exist_ok=True)
    link(src, out / "kq-basis.pt")
    print(f"{time.strftime('%H:%M:%S')} {arch.stem(model)} kq-basis staged", flush=True)
    return True


def write_ov_basis(model: str, out: Path) -> bool:
    """Stage ``out / "ov-basis.pt"`` from ``data/fits/ov_basis_<model>.pt`` (or carry from the lens repo); False if absent."""
    from neuron_lens import ov_neurons
    src = ov_neurons.basis_path(model)
    if not src.exists():
        return carry(model, ["ov-basis.pt"], out)
    out.mkdir(parents=True, exist_ok=True)
    link(src, out / "ov-basis.pt")
    print(f"{time.strftime('%H:%M:%S')} {arch.stem(model)} ov-basis staged", flush=True)
    return True


def catalog_files(model: str) -> list[tuple[Path, str]]:
    """The model's catalog as this machine holds it: ``(local source, path in the model's folder)`` for every table
    (``TABLES``, and Gemma 4's optimised media reads) and plain file (the documents, ``token_counts.pt``, the causal
    sample, the media documents)."""
    base, stem = catalog_dir(model), arch.stem(model)
    files = []
    for side, tables in TABLES.items():
        for t in tables:
            if side in SHARDED:
                files += [(p, f"{side}/{t}/{p.name}") for p in sorted((base / side / t).glob("L*.parquet"))]
            elif (base / side / f"{t}.parquet").exists():
                files.append((base / side / f"{t}.parquet", f"{side}/{t}.parquet"))
    files += [(p, f"mlp_neurons/{p.name}") for p in sorted((base / "mlp_neurons").glob("*_optimised.parquet"))]
    plain = [(base / "docs.parquet", "docs.parquet"), (arch.counts_path(model), "token_counts.pt"),
             (DATA / "causal" / f"{stem}-causal.pt", "causal/causal.pt")]
    return files + [(p, rel) for p, rel in plain if p.exists()] + [(p, f"media/{p.name}") for p in sorted((base / "media").glob("*_docs.parquet"))]


def geometry(model: str) -> dict:
    """What a card says about the model's shape: layers, width, MLP neurons a layer (every expert's, a sparse model's), the
    head grid's width (``total_heads`` where layers differ), the experts."""
    cfg, geo = arch.text_config(model), arch.layout(model)
    max_h, total_h = arch.max_heads(model), sum(l.q_heads for l in geo)
    _, stack = anatomy.skeleton(model)
    g = {"model": model, "dir": arch.stem(model), "layers": cfg.num_hidden_layers, "d_model": cfg.hidden_size,
         "mlp_neurons": experts.stack_width(stack), "heads": max_h}
    if total_h != cfg.num_hidden_layers * max_h:
        g["total_heads"] = total_h
    if experts.sparse(stack.layers[0]):
        g["experts"] = int(stack.layers[0].mlp.experts.num_experts)
        g["expert_width"] = int(stack.layers[0].mlp.experts.intermediate_dim)
    return g


def record(model: str, lenses: dict | None = None, scale: dict | None = None, catalog: dict | None = None,
           held: dict | None = None) -> dict:
    """Merge into the model's release record (``data/summary/release_<model>.json``) over its geometry, write it and
    return it: ``lenses``, ``write_lenses``' facts by modality (a side fitted here replaces the record's; a carried
    side keeps the facts the record had); ``scale``, ``write_scale``'s (the same); ``catalog``, ``catalog_facts``';
    ``held``, whether its home holds its lenses and its catalog (``hub_facts``), which the cards list."""
    path = SUMMARY / f"release_{arch.stem(model)}.json"
    facts = (json.loads(path.read_text()) if path.exists() else {}) | geometry(model)
    if lenses:
        prev = facts.get("lenses", {})
        for k, v in lenses.items():
            prev[k] = {x: y for x, y in prev.get(k, {}).items() if not (x.split("_")[0] in ("R", "S") and f"{x[0]}_docs" in v)} | v
        facts["lenses"] = prev
    if scale:
        facts["scale"] = facts.get("scale", {}) | scale if scale.get("carried") else scale
    if catalog:
        facts |= catalog
    if held:
        facts["held"] = facts.get("held", {}) | held
    path.write_text(json.dumps(facts, indent=1) + "\n")
    return facts


def catalog_facts(model: str, root: str, fs, causal: Path | None = None) -> dict:
    """What the card says about the model's catalog at ``root`` on ``fs`` (this machine's staging, or the model's folder
    on the Hub through ``HfFileSystem``, read through the parquet files' footers): its viewer configs with row counts,
    its documents and positions, its kept tokens (the token table's rows, else this machine's counts) and, with
    ``causal``, the size of its causal sample."""
    stem = arch.stem(model)
    have = {p[len(root) + 1:]: p for p in fs.find(root)}

    def rows(path: str) -> int:
        with fs.open(path) as f:
            return pq.ParquetFile(f).metadata.num_rows

    found = []  # [config, glob, what, paths]
    who = labeller(arch.family(model))
    for side, tables in TABLES.items():
        for t, what in tables.items():
            pat = f"{side}/{t}/L*.parquet" if side in SHARDED else f"{side}/{t}.parquet"
            paths = [have[p] for p in sorted(fnmatch.filter(have, pat))]
            if paths:
                glob = f"{stem}/{side}/{t}/*.parquet" if side in SHARDED else f"{stem}/{side}/{t}.parquet"
                desc = what.replace("Claude Haiku 5.5", who) if t == "labels" else what
                found.append([f"{stem}-{side.replace('_', '-')}-{t}", glob, desc, paths])
        if side == "mlp_neurons":
            for m, what in OPTIMISED.items():
                if (p := f"mlp_neurons/{m}_optimised.parquet") in have:
                    found.append([f"{stem}-mlp-neurons-{m}-optimised", f"{stem}/{p}", what, [have[p]]])
    with ThreadPoolExecutor(8) as pool:
        configs = [[c, glob, what, sum(pool.map(rows, paths))] for c, glob, what, paths in found]
    with fs.open(have["docs.parquet"]) as f:
        tokens = pq.read_table(f, columns=["tokens"]).column(0).to_numpy()
    facts = {"configs": configs, "docs": len(tokens), "positions": int((tokens - 1).sum())}
    if "tokens/reads.parquet" in have:
        facts["kept"] = rows(have["tokens/reads.parquet"])
    elif arch.counts_path(model).exists():
        facts["kept"] = len(kept(model))
    if causal is not None and causal.exists():
        facts["causal_picks"] = len(torch.load(causal, weights_only=False, map_location="cpu", mmap=True)["picks"])
    return facts


def hub_facts(model: str) -> dict:
    """The model's record with its text lenses', scale's and catalog's facts read from its home on the Hub, where the
    boxes send them: the lenses' from their provenance, without their matrices."""
    lens_repo, dataset, branch = homes(model)
    at, stem = f"@{branch}" if branch else "", arch.stem(model)
    lroot, root = f"{lens_repo}{at}/{stem}", f"datasets/{dataset}{at}/{stem}"
    fs = HfFileSystem()
    with ThreadPoolExecutor(3) as pool:
        r, s, scale = pool.map(lambda job: job(), (lambda: side_facts(fs, lroot, "r"), lambda: side_facts(fs, lroot, "s"),
                                                  lambda: scale_facts(fs, f"{lroot}/scale.pt")))
    try:
        held = fs.exists(f"{root}/docs.parquet")
    except Exception:  # a family repo not made yet
        held = False
    return record(model, lenses={"text": r | s} if r or s else None, scale=scale or None,
                  catalog=catalog_facts(model, root, fs) if held else None, held={"lenses": bool(r or s), "catalog": held})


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


# ---------------------------------------------------------------- the cards: helpers

def name(m: str) -> str:
    return m.split("/")[-1]


def model_link(m: str) -> str:
    return f"[`{name(m)}`](https://huggingface.co/{m})"


def listing(xs) -> str:
    xs = list(xs)
    return "" if not xs else xs[0] if len(xs) == 1 else f"{', '.join(xs[:-1])} and {xs[-1]}"


def public(fam: str) -> tuple[str, str]:
    """The family's two repos as the release names them (``homes``')."""
    return f"{REPO}-{fam}", f"{DATASET}-{fam}"


def repo_link(repo: str, dataset: bool = False) -> str:
    return f"[`{repo}`](https://huggingface.co/{'datasets/' if dataset else ''}{repo})"


def family_facts(fam: str) -> dict:
    """``{model: release record}`` for the family's models with a record, in the cards' order."""
    return {m: json.loads(p.read_text()) for m in FAMILY_MODELS[fam] if (p := SUMMARY / f"release_{arch.stem(m)}.json").exists()}


def on_card(f: dict, part: str) -> dict:
    """The family's records a card lists: those whose home holds the ``part`` (``lenses``, ``catalog``), as ``hub_facts``
    last found it; a record it never checked counts as held. A model with a record from an earlier release and nothing at
    its home yet stays off the cards until its files land."""
    return {m: x for m, x in f.items() if x.get("held", {}).get(part, True)}


def to_come(card: str, f: dict, shown: set[str], extra: tuple[str, ...] = ()) -> str:
    """``card`` with a note under its title naming what of the family's release its repo doesn't hold yet: the models
    with a record that ``shown`` (the card's models) leaves out, then ``extra``. A release of the whole family has none."""
    rest = [model_link(m) for m in f if m not in shown] + list(extra)
    if not rest:
        return card
    head, _, body = card.partition("\n# ")
    title, _, after = body.partition("\n")
    items = rest[0] if len(rest) == 1 else ", ".join(rest[:-1]) + " and " + rest[-1]
    return (f"{head}\n# {title}\n\n> This repo is filling in ahead of the release, and the text describes the whole family: "
            f"{items} will land here as {'its' if len(rest) == 1 else 'their'} files are ready.\n{after}")


def pick(fam: str, kind: str, f: dict) -> tuple[str | None, dict | None]:
    """The model whose ``<kind>_<model>.json`` summary a card quotes, and the summary: the family's lead (``LEAD``)
    where it has one, else the first of its models that does; for steering, the first that measured this release's
    R-lens, where one did."""
    found = [(m, json.loads(p.read_text())) for m in dict.fromkeys(LEAD[fam] + tuple(f))
             if m in f and (p := SUMMARY / f"{kind}_{arch.stem(m)}.json").exists()]
    if kind == "causal_lens":
        found.sort(key=lambda mj: steer_whole(*mj))  # stable: the lead first among equals
    return found[0] if found else (None, None)


def labelled(x: dict) -> list[str]:
    """The folders (MLP neurons, OV neurons, QK neurons, heads, experts) the model's catalog has labels for, from its
    record's configs."""
    names = {c for c, *_ in x.get("configs", [])}
    return [s for s in ("mlp_neurons", "ov_neurons", "qk_neurons", "k_neurons", "q_neurons", "heads", "experts")
            if f"{x['dir']}-{s.replace('_', '-')}-labels" in names]


def media_tables(f: dict) -> bool:
    """Whether a catalog among ``f``'s holds Gemma 4's image and sound tables (``14_media_tables.py``)."""
    return any(c.endswith("-mlp-neurons-image") for x in f.values() for c, *_ in x.get("configs", []))


def media_split(f: dict, part: str) -> tuple[list[str], list[str]]:
    """Gemma 4's models whose home holds media ``part`` (``lenses``: image lens facts in the record; ``catalog``: image
    tables among its configs), and those whose home doesn't."""
    has = ((lambda x: "image" in x.get("lenses", {})) if part == "lenses" else
           (lambda x: any(c.endswith("-mlp-neurons-image") for c, *_ in x.get("configs", []))))
    return [m for m, x in f.items() if has(x)], [m for m, x in f.items() if not has(x)]


def media_whose(f: dict, part: str) -> str:
    """A sentence naming whose media ``part`` the release holds, where some models' are missing; empty where all are there.
    The IT's media wait on a run in its chat template: in the raw-text media prompt it doesn't take up the image (§16)."""
    yes, no = media_split(f, part)
    if not yes or not no:
        return ""
    return (f" These are {listing(f'`{name(m)}`' for m in yes)}'s; {listing(f'`{name(m)}`' for m in no)}'s wait on a run "
            f"in its chat template (§16).")


def media_folder(f: dict) -> str:
    """The lens folder that holds media lenses: ``<folder>`` where every model's does, else the first that does."""
    yes, no = media_split(f, "lenses")
    return "<folder>" if not no or not yes else f[yes[0]]["dir"]


def media_r(f: dict) -> bool:
    """Whether a record among ``f``'s holds image or sound R-lens facts (the release holds media S-lenses either way)."""
    return any("R_docs" in x.get("lenses", {}).get(m, {}) for x in f.values() for m in MEDIA)


def config_rows(x: dict, config: str) -> int | None:
    return next((rows for c, _, _, rows in x.get("configs", []) if c == f"{x['dir']}-{config}"), None)


def whole_r(t: dict, layers: int) -> bool:
    """A record of the R-lens through the whole model (fitted before the penultimate R-lens, §30): its target the last
    layer's output, or not recorded."""
    return "R" in t and t.get("R_target") != layers - 2 and not t.get("R_carried")


def band_label(model: str) -> dict:
    """A summary's band keys (``L0-3``) as a card names them: the role the model's reading plan gives it, and its layers."""
    return {f"L{lo}-{hi}": (f"{r} L{lo}-L{hi}" if r in arch.ROLES else f"L{lo}-L{hi}")
            for r, (lo, hi) in arch.depth_bands(model).items()}


def band_table(bands: dict, cols: dict, model: str) -> str:
    """A markdown table of band shares from a summary: ``cols`` maps keys to headers."""
    n = arch.text_config(model).num_hidden_layers
    label = band_label(model) | {f"L0-{n - 1}": "all"}
    rows = ["| band | " + " | ".join(cols.values()) + " |", "|---|" + "---|" * len(cols)]
    for band, r in bands.items():
        rows.append(f"| {label.get(band, band)} | " + " | ".join(pct(r[k]) if k in r else "–" for k in cols) + " |")
    return "\n".join(rows)


def steer_record(j: dict) -> dict:
    """The steering check's (``checks/causal_lens.py``) record of the model's own R-lens at 1×."""
    steer = j["targets"]["steer 1x"]
    return steer.get("record") or next(v for k, v in steer.items() if k not in ("logit", "J"))


def steer_whole(model: str, j: dict) -> bool:
    """Whether the steering check measured an R-lens through the whole model rather than the penultimate one (§30): by
    where its lens ends (``ends``, which ``checks/causal_lens.py`` records), else by its key (2.x's ``hub``) and the
    model's lens record."""
    steer, layers = j["targets"]["steer 1x"], arch.text_config(model).num_hidden_layers
    key = "record" if "record" in steer else next(k for k in steer if k not in ("logit", "J"))
    if key in j.get("ends", {}):
        return j["ends"][key] != layers - 2
    path = SUMMARY / f"release_{arch.stem(model)}.json"
    lens = json.loads(path.read_text()).get("lenses", {}).get("text", {}) if path.exists() else {}
    return key != "record" or whole_r(lens, layers)


def steer_edge(model: str) -> str:
    """The first layer from which the R-lens read of a write predicts steering at a median r of 0.35 or more (§3's
    protocol), or a dash without a steering check."""
    path = SUMMARY / f"causal_lens_{arch.stem(model)}.json"
    if not path.exists():
        return "–"
    j = json.loads(path.read_text())
    r = steer_record(j)["r_med"]
    edge = next((f"L{L}" for L in range(len(r)) if all(x >= 0.35 for x in r[L:] if x == x)), "–")
    return edge + (" †" if steer_whole(model, j) else "")


def steer_text(m: str, j: dict) -> str:
    """How well the R-lens read of a write predicts steering, band by band, against another MLP neuron's read and the
    borrowed lenses the check also ran (§3)."""
    steer = j["targets"]["steer 1x"]
    rec = steer_record(j)
    r = rec["r_med"]
    by = []
    for role, (lo, hi) in arch.depth_bands(m).items():
        xs = [x for x in r[lo:hi + 1] if x == x]
        if xs:
            by.append(f"{spread(xs)} at L{lo}-L{hi}" + (f" ({role})" if role in arch.ROLES else ""))
    ctrl = [abs(x) for x in rec.get("control_med", []) if x == x]
    out = (f"For {name(m)}, correlated with the measured change in log-probabilities when an MLP neuron's write is added at "
           f"about its typical activation, the R-lens read of the write"
           + (" (through the whole model, before this release's penultimate R-lens, §30)" if steer_whole(m, j) else "")
           + f" reaches a median r of {listing(by)}"
           + (f" (another neuron's read: within ±{max(ctrl):.2f})" if ctrl else "") + ".")
    for k, what in (("J", "Neuronpedia's J-lens"), ("logit", "the logit lens")):
        if k in steer:
            d = [a - b for a, b in zip(r[:-1], steer[k]["r_med"][:-1]) if math.isfinite(a) and math.isfinite(b)]
            if d:
                out += f" Against {what}, by layer: {min(d):+.2f} to {max(d):+.2f}."
    return out


def plan_text(m: str) -> str:
    """The model's reading plan (``arch.PLANS``, §8) in words, or nothing for a model without one."""
    p = arch.plan(m)
    if p is None:
        return ""
    inp = (f"the input read is `{p.s_read}` through L{p.s_last}, then `read_R`" if p.s_last >= 0 else
           "the input read is `read_R` at every depth")
    inp += f", which often names an associated concept through L{p.assoc_last}"
    write = ("the write read is `write_R` at every depth" + (f", which steering follows less closely before L{p.write_edge}"
                                                             if p.write_edge else "") + f"; from L{p.late} writes often name the next word")
    gated = any(lay.gated for lay in arch.layout(m))
    if gated:
        a = p.s_last if p.ov_s_last is None else p.ov_s_last
        write += ("; an OV neuron's value and gate are read through the S-lens at every depth" if a >= p.layers - 1 else
                  f"; an OV neuron's value and gate are read through the S-lens through L{a} and the R-lens after, "
                  f"the value's S read beside its R read from L{max(p.late, a + 1)}")
    heads = ("a head's weight reads average its gate out and name what it does at its firings barely above chance "
             "(findings §31), so its labels rest on its contexts, drivers and attention scores"
             if gated else
             f"a head's output reads with `{p.heads_early_read}` through L{p.heads_early} and `ov_R` after, and from "
             f"L{p.heads_late} its query reads what its position is about to say (`qk_self_R`)")
    return f"{inp}; {write}; {heads}"


def plans_text(f: dict) -> str:
    """Every reading plan the family's models have, a base under its post-trained model's."""
    out, seen = [], {}
    for m in f:
        p = arch.plan(m)
        if p is not None:
            seen.setdefault(p, []).append(name(m))
    for p, ms in seen.items():
        m = next(x for x in f if name(x) == ms[0])
        out.append(f"- **{listing(ms)}:** {plan_text(m)}.")
    return "\n".join(out)


def head_reads_text(m: str, j: dict) -> str:
    """A model's head reads' checks, from ``08_reads.py``'s summary, at its first and last bands."""
    n = arch.text_config(m).num_hidden_layers
    b = {k: v for k, v in j["bands"].items() if k != f"L0-{n - 1}"}
    first, last = list(b)[0], list(b)[-1]
    lab = band_label(m)
    lf, ll = lab.get(first, first), lab.get(last, last)
    return (f"For {name(m)}, `qk_self_S` finds duplicate-token heads at AUROC {j['qk_self_S_auroc']:.2f}. `qk_S` agrees with "
            f"the attention tokens receive in context (`qk_ctx_rho` past +0.2) for {pct(b[first]['ctx'][2])} of "
            f"{lf}'s heads (another head's read: {pct(b[first]['ctx'][3])}) and {pct(b[last]['ctx'][2])} "
            f"of {ll}'s ({pct(b[last]['ctx'][3])}); {pct(b[last]['align'][2])} of {ll}'s heads "
            f"attend to what they copy (`qk_ov_rho` past +0.2; another head's OV read: {pct(b[last]['align'][3])}).")


def seek_text(m: str, q: dict) -> str:
    """``qk_self_R`` against attention in context, from ``checks/head_seek.py``'s summary, at the model's last band."""
    n = arch.text_config(m).num_hidden_layers
    qb = {k: v for k, v in q["bands"].items() if k != f"L1-{n - 1}"}
    qm = list(qb)[-1]
    qs = q["late"]["seek and suppress"]
    return (f"A head's median `qk_self_R` tracks how much it attends, in context, to earlier copies of the token its position "
            f"is about to say (the R-lens top-1 at its input; `checks/head_seek.py`, §10): Spearman "
            f"{qb[qm]['rho_seek']['RS']:+.2f} across {name(m)}'s heads at {band_label(m).get(qm, qm)} (another head's read "
            f"{qb[qm]['rho_seek_control']:+.2f}, `qk_self_S` {qb[qm]['rho_seek']['SS']:+.2f}), and it finds the "
            f"{qs['heads']} heads there that seek and lower that token's logit, copy suppression, at AUROC {qs['RS']:.2f}.")


def label_check_text(models: list[str], side: str = "mlp") -> str:
    """The card's table of the pole labels' blind check (``checks/relabel_check.py --poles all``, and ``--side ov`` for
    OV neurons), for the models it ran on."""
    rows, n = [], set()
    for m in dict.fromkeys(models):
        path = SUMMARY / f"label_check_{'ov_' * (side == 'ov')}{arch.stem(m)}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        x, n = r["summary"], n | {len(r["poles"])}
        rows.append((m, x))
    if not rows:
        return ""
    old = any("old" in x for _, x in rows)
    lines = []
    for m, x in rows:
        bands = " / ".join(f"{x['new_by_band'][r][0]:.2f}" if r in x["new_by_band"] else "–" for r in arch.ROLES)
        cells = [name(m), f"{x['new'][0]:.2f} [{x['new'][1]:.2f}, {x['new'][2]:.2f}]", f"{x['control'][0]:.2f}"]
        cells += [f"{x['old'][0]:.2f}" if "old" in x else "–"] * old + [bands]
        lines.append("| " + " | ".join(cells) + " |")
    unit, shown = ("pole", "`fires` label") if side == "mlp" else ("OV neuron pole", "`fires` and `attends` labels")
    earlier = ("2.x label", "the 2.x release's label, written from a card and prompt that said more (the firing rate, notes on the "
                            "reads, a depth guide), where one exists") if side == "mlp" else \
              ("earlier label", "the label of an earlier prompt that asked for `fires` and `writes` alone, whose `fires` took in "
                                "what the neuron reads at other positions")
    head = ["model", "label", "another pole's label"] + [earlier[0]] * old + ["label by band: sensory / association / workspace / motor"]
    return (f"\nChecked blind by Claude Sonnet 5.5 on {' or '.join(map(str, sorted(n)))} random firing {unit}s a model: given a "
            f"pole's {shown} and 8 contexts, 4 of its held-out top firings (ranks 6-24, off every card) and 4 of another "
            f"firing pole of its layer, the scorer's AUROC per pole, for the label and for another pole's label on the same "
            f"contexts" + (f", and for {earlier[1]} (findings §13)" if old else "")
            + ":\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join(lines) + "\n")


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


def other_families(fam: str, dataset: bool) -> str:
    """The released families but this one, linked (a family is released once one of its models has a record)."""
    return listing(f"{TITLE[g]} ({repo_link(public(g)[dataset], dataset)})" for g in FAMILIES if g != fam and family_facts(g))


# ---------------------------------------------------------------- the lens card

def lens_models_table(f: dict) -> str:
    rows = []
    for m, x in f.items():
        t = x.get("lenses", {}).get("text", {})
        r = ", ".join(t[k] for k in ("R", "R_mid") if k in t) or "–"
        s = ", ".join(t[k] for k in ("S_mid", "S_out") if k in t) or t.get("S", "–")
        rows.append(f"| {model_link(m)} | `{x['dir']}/` | {x['layers']}, {x['d_model']:,} | {r}{' †' if whole_r(t, x['layers']) else ''} | {s} | "
                    f"{x.get('scale', {}).get('split', '–')} |")
    dagger = any(whole_r(x.get("lenses", {}).get("text", {}), x["layers"]) for x in f.values())
    return ("| model | folder | layers, d | R-lens (from outputs, from MLP inputs) | S-lens (to MLP inputs, to outputs) | scale |\n"
            "|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n"
            + ("\n† A split-half recorded for the R-lens through the whole model; this release's R-lens ends at the "
               "penultimate layer (§30), and its record replaces this one.\n" if dagger else ""))


def lens_files_table(fam: str, f: dict) -> str:
    rows = ["| file | lens | maps |", "|---|---|---|",
            "| `<folder>/r-lens/lens.pt` | R, `J[L]` | layer `L`'s output → the penultimate layer's output (the residual "
            "entering the last block), `[d, d]`; `J[n − 2]` and `J[n − 1]` are the identity |",
            "| `<folder>/r-lens/mid.pt` | R, `J[L]` | layer `L`'s MLP input → the penultimate layer's output; `J[n − 1]` is the "
            "identity (the last block's MLP input, which the logit lens reads) |",
            "| `<folder>/s-lens/mid.pt` | S, `K[L]` | token embeddings → layer `L`'s MLP input |",
            "| `<folder>/s-lens/out.pt` | S, `K[L]` | token embeddings → layer `L`'s output |",
            "| `<folder>/scale.pt` | the residual's scale, `in`, `mid` | σ per coordinate at every norm's input: `in[L]` layer "
            "`L`'s input (`in[n]` the final norm's), `mid[L]` its MLP input, `[d]` each |"]
    if any((FITS / f"kq_basis_{arch.stem(m)}.pt").exists() or config_rows(x, "k-neurons-reads") for m, x in f.items()):
        rows.append("| `<folder>/kq-basis.pt` | synthetic K and Q ICA bases | per-head whitening and `logcosh` FastICA "
                    "bases (`k`, `q`) fitted on key and query activations (block-diagonal across shifted/unshifted "
                    "halves where keys are shifted), with split-half stability, kurtosis and skew |")
    if any((FITS / f"ov_basis_{arch.stem(m)}.pt").exists() or (fam not in DELTANET and config_rows(x, "ov-neurons-reads"))
           for m, x in f.items()):
        rows.append("| `<folder>/ov-basis.pt` | synthetic OV ICA basis | per-head `logcosh` FastICA basis fitted on "
                    "pre-`o_proj` attention outputs `o` for ungated heads, with split-half stability, kurtosis and skew |")
    if fam == "gemma-4":
        for media, (what, unit) in MEDIA_WHAT.items():
            basis = sorted({x["lenses"][media]["basis"] for x in f.values() if media in x.get("lenses", {})})
            if basis:
                d = media_folder(f)
                folders = (f"`{d}/{media}/r-lens/`, " if media_r(f) else "") + f"`{d}/{media}/s-lens/`"
                rows.append(f"| {folders} | the same, fitted on {what} | read "
                            f"and seeded at the {unit}s' 64 slots; `K[L]` is `[d, k]` with `basis` (`k` = "
                            f"{' or '.join(map(str, basis))}) |")
    return "\n".join(rows)


def reads_table(fam: str) -> str:
    rows = ["| to read | at | R-lens | S-lens |", "|---|---|---|---|",
            "| an MLP neuron's write | layer `L`'s output | `r-lens/lens.pt` | `s-lens/out.pt` |",
            "| an MLP neuron's read direction (gate and up rows) | layer `L`'s MLP input | `r-lens/mid.pt` | `s-lens/mid.pt` |",
            "| what an attention head reads: keys and values | layer `L − 1`'s output | | `s-lens/out.pt` |",
            "| what an attention head reads: a late query (what the position is about to say) | layer `L − 1`'s output | "
            "`r-lens/lens.pt` | |",
            "| what an attention head writes | layer `L`'s MLP input | `r-lens/mid.pt` | `s-lens/mid.pt` |"]
    if fam in DELTANET:
        rows += ["| an OV neuron's value and gate rows (what its channel carries, when it opens) | layer `L − 1`'s "
                 "output | `r-lens/lens.pt` | `s-lens/out.pt` |",
                 "| an OV neuron's write | layer `L`'s MLP input | `r-lens/mid.pt` | `s-lens/mid.pt` |"]
    if fam == "pythia":
        rows[-1] = "| what an attention head writes | layer `L`'s output (beside the MLP's write) | `r-lens/lens.pt` | `s-lens/out.pt` |"
        rows[3] = ("| an MLP neuron's read direction (its input row) | layer `L`'s input, which is layer `L − 1`'s output | "
                   "`r-lens/mid.pt` | `s-lens/mid.pt` |")
    return "\n".join(rows)


def rules_text(fam: str) -> str:
    act = ACTIVATION[fam]
    if fam in ("pythia", "daughter"):
        mlp = (f"the MLP's activation `act(g)` is linearized as `(act(g)/g)·dg` ({act}; its MLP is ungated, so the half "
               "rule has no product to act on)")
    else:
        mlp = (f"the MLP's activation `act(g)` is linearized as `(act(g)/g)·dg` ({act}); and `act(g)·up` passes half of "
               f"each factor's change (β = {HALF_RULE_BETA})")
    norms = "LayerNorms hold their `rsqrt` constant and keep their centring" if fam == "pythia" else "decoder-layer RMSNorms hold their `rsqrt` constant"
    extra = {"gemma-4": " Attention, the q/k/v norms and RoPE keep their true derivative.",
             "qwen3.5": (" Softmax attention, its q/k norms and RoPE keep their true derivative, and so do Gated DeltaNet's "
                         "mixing matrix `A` (through q, k, β and the decay), its L2 norms, a router's weights over its "
                         "chosen experts and the shared expert's gate. DeltaNet's per-head output norm takes the norm rule, the "
                         "SiLU after its convolution the activation rule, and the elementwise output gates, DeltaNet's "
                         "`norm(o) · silu(z)` and gated attention's `o · σ(gate)`, the half rule."),
             "olmo-hybrid": (" Softmax attention (which has no RoPE) and its q/k norms keep their true derivative, and so do "
                             "Gated DeltaNet's mixing matrix `A` (through q, k, β and the decay) and its L2 norms. DeltaNet's "
                             "per-head output norm takes the norm rule, the SiLU after its convolution the activation rule, and "
                             "its elementwise output gate, `norm(o) · silu(z)`, the half rule."),
             "olmicro": (" Softmax attention (which has no RoPE) and its per-head q/k norms keep their true derivative, and so "
                         "do Gated DeltaNet's mixing matrix `A` (through q, k, β and the decay) and its L2 norms. DeltaNet's "
                         "per-head output norm takes the norm rule, the SiLU after its convolution the activation rule, and the "
                         "elementwise output gates, DeltaNet's `norm(o) · silu(z)` and gated attention's `o · σ(gate)`, the "
                         "half rule."),
             "pythia": " Attention and RoPE keep their true derivative.",
             "daughter": " Attention (with shifted half-keys, fixed causal positional biases, no RoPE and no q/k norms) keeps its true derivative, with queries and keys reading the input norm's true derivative."}.get(fam, " Attention, the q/k norms and RoPE keep their true derivative.")
    return (f"- **The rules:** {norms}; {mlp}.{extra} Under the rules each layer is a fixed linear map per document, and the "
            "R-lens's backward map is exactly the transpose of the S-lens's forward one.")


def read_r_text(fam: str) -> str:
    final = {"pythia": "the final LayerNorm and its weight", "olmo-3": "the final RMSNorm and its weight"}.get(fam, "the final RMSNorm and its weight")
    cap = " (for Gemma 4, the logits then pass its softcap, `30 · tanh(x / 30)`)" if fam == "gemma-4" else ""
    return (f"- **R-lens read** of a vector `h` at layer `L`: `softmax(W_U · norm(J_L h))`, with `norm` {final}{cap}: the "
            "model's own readout, applied at the penultimate layer's output, where the R-lens ends; from there on the read "
            "is the logit lens. Through the whole model the lens would be this one followed by the last block's averaged map, "
            "which leans reads toward Chinese tokens and noise (§30). This is the "
            "[R-lens](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers) "
            "with the penultimate layer's output as its target.")


def read_s_text(fam: str) -> str:
    emb = " (for Gemma 4, `W_E` times √d, as embeddings enter its residual)" if fam == "gemma-4" else ""
    media = (" For images and sound, `c · K_L` is a covector on the embedder's output, which the embedder maps back to "
             "pixels (48 × 48 × 3 per patch) or samples (640 per 40 ms frame).") if fam == "gemma-4" else ""
    return (f"- **S-lens read** of a direction `c` at layer `L`: token `v` scores `c · K_L (W_E[v] − mean(W_E))`{emb}. "
            "Taking the Jacobian back to the input embeddings is Theia Vogel's K-lens "
            "([@voooooogel](https://x.com/voooooogel/status/2084858861551526002), unpublished); the S-lens is it under RelP's "
            f"rules.{media}")


def particulars_lens(fam: str, f: dict) -> str:
    """The lens card's section on what is particular to the family."""
    if fam == "qwen3":
        tied = [name(m) for m in f if arch.text_config(m).tie_word_embeddings]
        sparse = [m for m in f if "experts" in f[m]]
        out = ["## Sizes and lineages", "",
               "Qwen3-4B and Qwen3-0.6B are width-pruned from Qwen3-8B and Qwen3-1.7B (§20): three lineages rather than "
               "five sizes, the pruned model's heads its parent's one for one."]
        if tied:
            out.append(f"{listing(tied)} {'ties its' if len(tied) == 1 else 'tie their'} embeddings: `W_U` and `W_E` are one matrix.")
        for m in sparse:
            x = f[m]
            out.append(f"{name(m)} routes each token through experts: {x['experts']} a layer of {x['expert_width']:,} neurons "
                       "each, under the router's weights, which the rules leave their true derivative.")
        return "\n".join(out) + "\n"
    if fam == "qwen3.5":
        return """## Gated DeltaNet and gated attention

Qwen3.5 interleaves three Gated DeltaNet layers with one gated softmax-attention layer. A DeltaNet layer is read as
attention: per value head its output is `o = A v`, with `A` the delta rule's mixing matrix (through the queries, keys,
the write strength β and the decay), a matrix that does not depend on `v`, so the lens maps push tangents through it as
through softmax attention's pattern. Its value heads are the catalog's heads. Its text lenses are fitted on the same
128-token documents as every family's: a DeltaNet model's lenses move less with the documents' length than a softmax
model's do (§33).

Both mixers gate their output elementwise (gated attention by `σ(gate)`, DeltaNet by its output norm and `silu(z)`), and
a gate makes each output channel a unit with an MLP neuron's symmetry (§31): the catalog's OV neurons. Their value
and gate rows read at the attention's input, their writes at the MLP input (Files, below). Qwen3.5-0.8B is pruned
from Qwen3.5-2B, and Qwen3.5-4B from Qwen3.5-9B (§20).
"""
    if fam == "gemma-4":
        return """## Gemma 4's particulars

- **The softcap.** Its logits pass `30 · tanh(x / 30)`, which the R-lens's probabilities include.
- **The embeddings** enter the residual times √d; the S-lens reads `W_E` at that scale.
- **The first token.** Every document starts with `<bos>`, an attention sink; the lenses are seeded from position
  """ + str(SKIP_FIRST) + """ on, so they never see it.
- **Its layers:** sliding-window layers with 8 key-value heads of 256 and, every sixth layer, a global one with a key-value
  head of 512 whose keys are also its values. An MLP neuron's write passes a post-feedforward norm and the layer's scalar.
- **Images and sound.** Gemma 4 has no vision or audio encoder network: an image is 64 slots of 48 × 48-pixel patches,
  a sound 64 slots of 40 ms at 16 kHz, each entering the residual through a few norms and one linear map. So its """ + (
            "lenses\n  are" if media_r(f) else "S-lens\n  is") + """ also fitted on images and sounds (the `image/` and `audio/` files), seeded at those slots.""" + (
            media_whose(f, "lenses") + "\n")
    if fam == "pythia":
        return """## Pythia's block

- **Attention and the MLP side by side** on the layer's input, `h + attn(ln₁(h)) + mlp(ln₂(h))`: its MLP input is the
  layer's input, so `mid[L]` reads the point `out[L − 1]` reads (the R-lens's `mid[0]` reads the embeddings), and a
  head's write, which lands on the layer's output beside the MLP's, is read with `r-lens/lens.pt` and `s-lens/out.pt`.
- **LayerNorm.** The rules hold its rsqrt as for an RMSNorm, keeping the centring: centre a read row or a write
  (subtract its mean) before reading it, and centre `J_L h` before the final norm.
- **An ungated MLP,** `W_out GELU(W_in x + b_in) + b_out`: one pole a neuron, read through its input row.
- Fitted in fp16, the dtype it was trained in.
"""
    if fam == "olmo-3":
        return """## OLMo 3's norms and post-training ladder

- **Post-norm.** OLMo 3 norms only its sublayers' outputs, `h + norm(attn(h))`, so its MLP and heads read the residual
  itself: with no input norm's weight, a read row becomes a vector in the residual's metric with `γ` = 1.
- **The ladder.** The base model and the checkpoints of its two post-training lines, Instruct (SFT, DPO, the released
  model) and Think (SFT, DPO, the released model), each with lenses of its own, so a read can be followed through
  post-training.
"""
    if fam == "olmo-hybrid":
        return """## Gated DeltaNet and softmax attention

Olmo Hybrid 7B interleaves three Gated DeltaNet layers with one softmax-attention layer (24 and 8 of its 32 layers). A
DeltaNet layer is read as attention: per value head its output is `o = A v`, with `A` the delta rule's mixing matrix
(through the queries, keys, the write strength β, up to 2 here, and the decay), a matrix that does not depend on `v`, so
the lens maps push tangents through it as through softmax attention's pattern. Its keys are 96 wide and its values 192;
its value heads are the catalog's heads.

- **Two layouts.** Its DeltaNet layers norm their sublayers' inputs, as Qwen3.5's do; its attention layers norm their
  outputs, as OLMo 3's do, so there the MLP and the heads read the residual itself.
- **No positional encoding** in its attention layers: order reaches them through the DeltaNet layers.
- **OV neurons.** DeltaNet gates its output elementwise (`norm(o) · silu(z)`), which makes each output channel a
  unit with an MLP neuron's symmetry (§31): the catalog's OV neurons, read at the attention's input and written at the
  MLP input (Files, below). Its attention layers are ungated.
- **The checkpoints.** The base model and three post-trained checkpoints (Instruct SFT and DPO, Think SFT), each with
  lenses of its own.
"""
    if fam == "olmicro":
        return """## Olmicro's block

Olmicro (275M to 2.7B parameters) interleaves four Gated DeltaNet layers, Olmo Hybrid's, with one softmax-attention
layer. A DeltaNet layer is read as attention: per value head its output is `o = A v`, with `A` the delta rule's mixing
matrix (through the queries, keys, the write strength β and the decay), a matrix that does not depend on `v`, so the
lens maps push tangents through it as through softmax attention's pattern. Its value heads are the catalog's heads.

- **Peri-norm:** each sublayer is normed on its input and on its output.
- **An embedding norm:** the residual starts at `embed_norm(E · embed_scale)`, so both lenses start at the norm's output
  and the S-lens reads the embeddings through it.
- **Gated attention with no positional encoding:** the attention's output gate `σ(W_g x)` has its own projection, and
  its q/k norms run per head.
- **OV neurons** in both mixers (DeltaNet's `norm(o) · silu(z)`, attention's `o · σ(gate)`; §31), the DeltaNet
  layers' twice as many as the attention layers'.
- **Base models only,** with no BOS token; AI2's training checkpoints are not fitted here.
"""
    return ""


def which_lens_text(fam: str, f: dict) -> str:
    out = []
    m, j = pick(fam, "causal_lens", f)
    if j is not None:
        early = "Before the motor band" if arch.plan(m) is not None else "Early in the model"
        out.append(f"- **The R-lens predicts what steering an MLP neuron does** (§3). {steer_text(m, j)} {early} it reads a "
                   "neuron's average push, which is what steering shows, not what one firing does in context (§4).")
    if fam == "qwen3":
        out.append("\n![Lens reads against steering](figures/07_steering.png)\n")
    if fam == "gemma-4":
        out.append("\n![Gemma 4: lens reads against steering](figures/18_gemma_steering.png)\n")
    out.append("- **The S-lens reads the early layers' input side;** past them its raw reads are swamped by hub tokens, and "
               "z-scored across the layer they name concepts. **From the middle, read input directions with "
               "`r-lens/mid.pt`,** as vectors in the residual's metric (above). Which read names a unit's drivers at which "
               "depth is measured on the catalog (its card, \"Which read to use where\"; §7, §8).")
    planned = [m for m in dict.fromkeys(LEAD[fam] + tuple(f)) if m in f and arch.plan(m) is not None]
    if planned:
        out.append(f"  {name(planned[0])}'s reading plan: {plan_text(planned[0])}.")
    if fam == "qwen3":
        out.append("\n![Which reads name the exact drivers](figures/11_drivers.png)\n")
    where = "" if fam in ("qwen3", "gemma-4") else " (measured on Qwen3-8B and Gemma 4 12B)"
    out.append(f"- **Attention heads{where}:** read a head's keys and values with the S-lens (at real firings it beats the "
               "R-lens input in every band, for both circuits), and its output with the S-lens early and the R-lens later. "
               "Late, a head's query reads what its position is about to say: with `r-lens/lens.pt` at `L − 1` as the query "
               "against S-lens keys, QK's diagonal finds the heads that look up earlier copies of the coming token, copy "
               "suppressors among them (§10, §15).")
    if fam == "qwen3":
        out.append("\n![Which lens on each side of a head](figures/13_head_lens_sides.png)\n")
    if fam in DELTANET:
        where = "" if fam == "qwen3.5" else " (measured on Qwen3.5-2B)"
        out.append(f"- **OV neurons{where}:** a channel's value row names what drives it from the positions its head attends "
                   "to, through the S-lens most often; the gate's own part names the token early only; the write promotes "
                   "what follows from about two thirds of the depth (§31).")
    if fam == "gemma-4":
        out.append("- **Images and sound:** an MLP neuron's read direction through the image S-lens is what the direction looks "
                   "like in pixels, a projection: on held-out images it moves the neuron's read projection most through L23, "
                   "but raises its activation only at L0-L5. The audio S-lens read is at chance. Optimised from the read by "
                   "gradient ascent through the model, a patch or a frame raises its neuron through L23 (§16).\n\n"
                   "![What the image and sound reads are good for](figures/20_media_reads.png)\n")
    return "\n".join(out)


def lens_card(fam: str, f: dict, date: str) -> str:
    lrepo, dset = public(fam)
    f = {m: x for m, x in f.items() if x.get("lenses") or x.get("scale")} or f  # the models with lenses so far
    text = [x["lenses"]["text"] for x in f.values() if "corpus" in x.get("lenses", {}).get("text", {})]
    t0 = text[0] if text else {}
    docs = sorted({t[k] for t in text for k in ("R_docs", "S_docs") if k in t})
    t_max = sorted({t["t_max"] for t in text if "t_max" in t})
    lead = next((m for m in LEAD[fam] if m in f), next(iter(f)))
    x = f[lead]
    mid = x["layers"] // 2
    size = x["d_model"] ** 2 * 4 * x["layers"] / 1e9
    gemma = fam == "gemma-4"
    media_intro = ("\n\nGemma 4 takes images and sound through linear embedders, so its lenses are also fitted on images "
                   "and on sounds, where the S-lens reads back to pixels or audio samples." if media_r(f) else
                   "\n\nGemma 4 takes images and sound through linear embedders, so its S-lens is also fitted on images and "
                   "on sounds, reading back to pixels or audio samples.") + media_whose(f, "lenses") if gemma else ""
    units = "MLP neuron, OV neuron and attention head" if fam in DELTANET else "MLP neuron and attention head"
    media_fit = ""
    if gemma:
        gi = next((x["lenses"]["image"] for x in f.values() if "image" in x.get("lenses", {})), None)
        ga = next((x["lenses"]["audio"] for x in f.values() if "audio" in x.get("lenses", {})), None)
        if gi and ga:
            ri = f", {gi['R_docs']:,} for the R-lens" if "R_docs" in gi else ""
            ra = f", {ga['R_docs']:,} for the R-lens" if "R_docs" in ga else ""
            media_fit = (f"\n- **Images:** COCO 2014 validation images (the first {gi['S_docs']:,} for the S-lens{ri}), "
                         f"384 × 384, 64 slots of 48 × 48 patches, in a short text prompt. **Sounds:** ESC-50 clips, the "
                         f"middle 2.56 s at 16 kHz, 64 slots of 40 ms ({ga['S_docs']:,} clips for the S-lens{ra}; clips "
                         f"with a digitally silent frame are skipped).")
    chat = ("\n\nAn R-lens for Qwen3-8B fitted on 500 chat conversations shares the top token of a neuron's write read with "
            "this one's for a minority of neurons in the early-middle layers, but reads the same concepts and predicts "
            "steering about as well (§1).\n\n![A chat-fitted lens against the halves of this one](figures/05_chat_lens.png)"
            if fam == "qwen3" else "")
    media_load = (f'\nimg = torch.load(hf_hub_download("{lrepo}", "{media_folder(f).replace("<folder>", x["dir"])}/image/s-lens/mid.pt"), weights_only=True)\n'
                  f'K_img = img["K"][8] @ img["basis"]   # image embeddings -> layer 8\'s MLP input') if gemma else ""
    media_lic = (", and the media lenses on [COCO 2014](https://cocodataset.org) images (CC BY 4.0, Flickr terms for the "
                 "images) and [ESC-50](https://github.com/karolpiczak/ESC-50) (CC BY-NC 3.0)") if gemma else ""
    corpus = t0.get("corpus", "mlfoundations/dclm-baseline-1.0")
    base_models = "\n".join(f"- {m}" for m in f)
    return f"""---
license: mit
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

# R-lens and S-lens for {TITLE[fam]}

Linear lenses that turn a vector inside a model into a ranking over tokens, for {ABOUT[fam]}: {listing(map(model_link, f))},
fitted with one estimator on the same {' or '.join(f'{n:,}' for n in docs) or 'web'} {'generated Chinese poems' if fam == 'daughter' else 'web documents'}:

- the **R-lens** reads what a residual-stream vector at layer `L` makes the model say, after the later layers have
  acted on it (read with the model's final norm and unembedding `W_U`);
- the **S-lens** reads which inputs put a vector at layer `L` (read with the embeddings `W_E`).{media_intro}

Every {units} of these models read through these lenses is the dataset
{repo_link(dset, True)}. Code, methods and findings (cited here as §N) are on
[GitHub](https://github.com/stdlogits/neuron-lens). The other families' lenses: {other_families(fam, False)}.

![The logit lens, the J-lens and R-lens, and the K-lens and S-lens](figures/02_lenses.png)

## Models

Each model's folder holds the files below. Split-half differences by layer (the reliability, below):

{lens_models_table(f)}
{particulars_lens(fam, f)}
## Files

{lens_files_table(fam, f)}

Each file is a dict of fp32 matrices by layer, `[d, d]` for a model of width `d` and `n` layers ({x['d_model'] ** 2 * 4 / 1e6:,.0f} MB
a layer for {name(lead)}, {size:.1f} GB a file). The "MLP input" is the residual after the layer's attention, where the MLP
reads. `lens.pt` follows [`camilablank/workspace-lenses`](https://huggingface.co/camilablank/workspace-lenses)' layout
(`J`, `n_prompts`, `source_layers`, `d_model`, `provenance`); the S-lens files hold `K` and `layers` in its place.
`provenance` records the corpus, the rules and the split-half difference by layer.

**Which file reads what** (the lens rule): `out` reads MLP outputs and attention inputs, `mid` reads MLP
inputs and attention outputs.

{reads_table(fam)}

**Vectors and covectors.** The R-lens transports a vector (a write), the S-lens pulls back a covector (a read row,
what a unit applies to the residual). The raw basis carries a unit per coordinate (Gemma 4's coordinate scales span
80-1,600×, Qwen3-8B's 3-6×), so a covector fed to the R-lens as it is lands on the few coordinates where the residual
barely moves (§29). The catalog reads a read row `c` through the R-lens as `v = (S # Q⁻¹) c`: the lens's polar factor in
the residual's metric, with `S = diag(σ / |γ|)` from `scale.pt` (σ the residual's scale where the norm with weight `γ`
reads it), `Q = Jᵀ W̄ᵀ W̄ J` the lens's readout Gram (`W̄` the kept tokens' centred unembedding rows times the final
norm's weight) and `#` the matrix geometric mean. Cosines between a write and a read row, and the catalog's edges, use
`S` alone (`v = S c`). A vector set against the S-lens's token footprints meets them through the lens's polar factor:
with `K = (K Kᵀ)^½ U`, the read is `w · U ē`, which asks which input token would put the vector there (§29).

## Definition

Both average a Jacobian of the residual stream over the corpus, summed over positions as in the
[J-lens](https://transformer-circuits.pub/2026/workspace/), but under
[RelP](https://arxiv.org/abs/2508.21258)'s propagation rules instead of the true gradient:

```
J_L = mean_t Σ_{{t' ≥ t}} ∂h_{{n−2}}(t') / ∂h_L(t)     R-lens, reverse mode, to the penultimate layer's output
K_L = mean_t Σ_{{s ≤ t}}  ∂h_L(t) / ∂e(s)              S-lens, forward mode
```

{read_r_text(fam)}
{read_s_text(fam)}
- **Layer-contrastive reads** z-score each token's score across many vectors of one layer (all its neurons, say), which
  removes the hub tokens that top most raw reads.
{rules_text(fam)}

## Fitting

- **Text:** {'1,000 128-character Chinese poems generated by [`Sauers/daughter-eim1`](https://huggingface.co/Sauers/daughter-eim1) (`data/corpus/daughter.jsonl`, reproducible seeds)' if fam == 'daughter' else f"the first {' or '.join(f'{n:,}' for n in docs)} rows of [`{corpus}`](https://huggingface.co/datasets/{corpus}) (revision `{t0.get('revision', '–')}`), the first {' or '.join(map(str, t_max))} tokens of each."}{media_fit}
- Seeds at every position from {SKIP_FIRST} to `T − 2`{' (for media, at the slots)' if gemma else ''}: the attention-sink positions and the
  last are left out. Documents weigh equally.
- {'fp32 (639K params) with fp32 sums' if fam == 'daughter' else f"bf16{' (Pythia: fp16)' if fam == 'pythia' else ''} on one H100 with fp32 sums"}, by hand-written layer maps tested
  against autograd Jacobians under the same rules.

## Reliability

The documents alternate between two halves; the models table gives `‖mean_even − mean_odd‖ / ‖mean‖` by layer. This
is stability within the corpus, not independence from it.{chat}

## Which lens to use where

Measured on the models' neurons and heads ({SECTIONS.get(fam, '§3, §7, §8, §10, §29')}):

{which_lens_text(fam, f)}

## Loading

```python
import torch
from huggingface_hub import hf_hub_download

r = torch.load(hf_hub_download("{lrepo}", "{x['dir']}/r-lens/lens.pt"), weights_only=True)
J = r["J"][{mid}]           # [{x['d_model']}, {x['d_model']}]: layer {mid}'s output -> the penultimate layer's output
s = torch.load(hf_hub_download("{lrepo}", "{x['dir']}/s-lens/mid.pt"), weights_only=True)
K = s["K"][{mid}]           # token embeddings -> layer {mid}'s MLP input
scale = torch.load(hf_hub_download("{lrepo}", "{x['dir']}/scale.pt"), weights_only=True)
sigma = scale["mid"][{mid}]  # the residual's scale at layer {mid}'s MLP input{media_load}
```

## Notes

- A read describes a direction, not an effect. The R-lens read is scale-free (the final norm); S-lens scores scale
  with the direction, so normalize it first. Lens probabilities aren't comparable across layers.
- Positions before {SKIP_FIRST} are never seeded, so reads of the first positions, where the attention sink forms,
  extrapolate.
- Undertrained tokens can dominate early reads. The catalog leaves out tokens seen fewer than 5 times in its corpora,
  and byte-fallback pieces.{chr(10) + '- A media read is one slot pattern summed over the 64 slots, not a map of where in an image it sits.' if gemma else ''}

## License

[MIT](https://opensource.org/licenses/MIT). The lenses are derived from the models above (Apache 2.0)
and fitted on [`{corpus}`](https://huggingface.co/datasets/{corpus}) (CC BY 4.0){media_lic}. {CREDIT}, {date}.
"""


# ---------------------------------------------------------------- the catalog card

def catalog_models_table(fam: str, f: dict) -> str:
    gated = fam in DELTANET
    head = ("| model | folder | MLP neurons | MLP neuron poles | heads |" + (" OV neuron poles | QK neuron poles |" if gated else "")
            + " kept tokens | labels | R-lens reads writes from |")
    rows = [head, "|" + "---|" * (head.count("|") - 1)]
    for m, x in f.items():
        if "configs" not in x:
            continue
        L = x["layers"]
        neurons = f"{L} × {x['experts']} × {x['expert_width']:,}" if "experts" in x else f"{L} × {x['mlp_neurons']:,}"
        poles = arch.n_poles(m) * L * x["mlp_neurons"]
        heads = f"{x['total_heads']:,}" if "total_heads" in x else f"{L} × {x['heads']}"
        on, qn = config_rows(x, "ov-neurons-acts"), config_rows(x, "qk-neurons-acts")
        lab = ", ".join(labelled(x)) or "–"
        rows.append(f"| {model_link(m)} | `{x['dir']}/` | {neurons} | {poles:,} | {heads} |"
                    + "".join(f" {c:,} |" if c else " – |" for c in ((on, qn) if gated else ()))
                    + (f" {x['kept']:,} |" if x.get("kept") else " – |") + f" {lab} | {steer_edge(m)} |")
    lone = [name(m) for m, x in f.items() if "configs" not in x]
    out = "\n".join(rows)
    if any(steer_edge(m).endswith("†") for m in f if "configs" in f[m]):
        out += "\n\n† Measured with the R-lens through the whole model, before this release's penultimate one (§30)."
    if lone:
        out += (f"\n\n{listing(lone)} {'has' if len(lone) == 1 else 'have'} lenses "
                f"({repo_link(public(fam)[0])}) and no catalog yet.")
    return out


def sparse(f: dict) -> bool:
    """Whether a catalogued model of the family has experts."""
    return any("experts" in x and "configs" in x for x in f.values())


def tables_table(fam: str, f: dict) -> str:
    rows = ["| table | MLP neurons | heads |", "|---|---|---|",
            "| `reads` | lens reads of the write and the read direction | lens reads of the OV and QK circuits, per token |",
            "| `acts` | activation statistics and top firings | output-norm statistics, top firings, attention patterns |",
            "| `drivers` | the tokens that drive each pole hardest | the tokens that drive each head, as query and as key |",
            "| `firings` | what the residual holds, what the MLP layer writes and what the model predicts at the pole's top firings | the same at the head's query and attended positions |",
            "| `edges` | the earlier units whose writes push it most, and the later units it pushes most | the earlier units pushing its value, query and key channels, and the later units it pushes most |",
            "| `sources` | what drives the pole when it fires, and the poles that fire with it | what drives the head when it fires, through its value, query and key |"]
    if any(labelled(x) for x in f.values()):
        rows.append(f"| `labels` | {labeller(fam)}'s labels: where it fires, what it writes | where it fires, what it attends to, what it writes |")
    if any(config_rows(x, "mlp-neurons-lineage") for x in f.values()):
        rows.append("| `lineage` | the pole's parent in the model it was pruned from, or its child in the model pruned from it | |")
    if media_tables(f):
        rows.append("| `image`, `audio` | the patch or sound it reads, its write in media contexts, the images or sounds that "
                    "drive it, and whether its media label is its text concept too | how each head attends in those "
                    "contexts, and which carry what an image or sound shows |")
    out = "\n".join(rows)
    extra = []
    if fam in DELTANET:
        but = {s: "" if any(config_rows(x, f"{s}-neurons-lineage") for x in f.values()) else " but `lineage`"
               for s in ("ov", "qk")}
        extra.append("`ov-neurons-<table>`: a gated mixer's output channels, OV neurons, with every MLP neuron table"
                     f"{but['ov']} (below)")
        if any(config_rows(x, "qk-neurons-acts") for x in f.values()):
            extra.append("`qk-neurons-<table>`: a Gated DeltaNet's key and query channels, QK neurons, with every "
                         f"MLP neuron table{but['qk']}, each{' but `lineage`' if not but['qk'] else ''} with a key and a query "
                     "column (below)")
    elif any(config_rows(x, "ov-neurons-acts") for x in f.values()):
        extra.append("`ov-neurons-<table>`: synthetic OV neurons in ICA bases fitted on each head's outputs (`ov-basis.pt`)")
    if any(config_rows(x, "k-neurons-acts") for x in f.values()):
        extra.append("`k-neurons-<table>`, `q-neurons-<table>`: synthetic K and Q neurons in ICA bases fitted per side (`kq-basis.pt`)")
    if sparse(f):
        extra.append("`experts-<table>`: a sparse model's experts, with every head table but `reads`' parts that are a "
                     "head's own, and `experts-shared` (below)")
    extra.append("`tokens-reads`: every kept token's embedding and unembedding rows read end to end")
    if any(config_rows(x, "tokens-glosses") for x in f.values()):
        extra.append("`tokens-glosses`: English poetic glosses and Mandarin pinyin for all 384 characters")
    if any(config_rows(x, "descriptors-features") for x in f.values()):
        extra.append("`descriptors-features`: the 128 frozen semantic/phonological descriptor features and their top neurons")
    if any(config_rows(x, "mlp-neurons-copy_reads") for x in f.values()):
        ov_cr = ", `ov-neurons-copy_reads`" if any(config_rows(x, "ov-neurons-copy_reads") for x in f.values()) else ""
        extra.append(f"`mlp-neurons-copy_reads`, `heads-copy_reads`{ov_cr}: copy-head R-lens (`copy_gate`, `copy_lag`, pointer QK) and descriptor readouts")
    return out + "\n\nBeside them: " + "; ".join(extra) + "."


def census_text(fam: str, f: dict) -> str:
    m, j = pick(fam, "reads_at_firings", f)
    if j is None:
        return ""
    cols = {"read_R": "`read_R`", "read_S": "`read_S`", "write_R": "`write_R`", "write_S": "`write_S`",
            "token_detector": "token mode", "silent": "near-silent"}
    out = ("Beside the plans stands a census of how often each read names what can be counted around a pole "
           "(`checks/reads_at_firings.py`, §8): the read direction's S-lens read the peak tokens of its top firings "
           "(`read_S`), its R-lens read the exact drivers (`read_R`), the write's R-lens read the tokens after the firings "
           "(`write_R`), its S-lens read the peak tokens (`write_S`); each scored against another pole of the layer on the "
           "same tokens, and passing at a 5% false discovery rate. A firing is one context summarized by a token, so these "
           "are population results about the reads, and the catalog keeps no per-pole test: a read that misses so narrow a "
           f"target isn't wrong. Share of each band's poles (token mode: a third of the top firings on one token), {name(m)}:\n\n"
           + band_table(j["mlp"]["bands"], cols, m))
    if fam == "qwen3":
        out += "\n\n![Which reads work at which depth](figures/03_depth_map.png)"
    if fam == "gemma-4":
        out += "\n\n![Both models by relative depth](figures/17_two_models.png)\n\n![Gemma 4: what each read names](figures/19_gemma_census.png)"
    return out


def conventions_text(fam: str, f: dict) -> str:
    poles = ("Each MLP is ungated, so each MLP neuron has one pole (`pole` is +1), a row per neuron" if fam in ("pythia", "daughter") else
             "The gated activations take both signs, so each MLP neuron has two poles with separate meanings, the + poles first")
    out = [f"- **Keys.** MLP neuron tables: `layer`, `neuron` (coordinate `n` of the MLP's down projection's input, 0-indexed), "
           f"`pole` (+1 or −1). {poles}. Head tables: `layer`, `head` (query head) and `kv_head` (the key-value head it reads). "
           "`L8 mlp344 +` is `layer` 8, `neuron` 344, `pole` 1; `L20Q17` is `layer` 20, `head` 17. Units are written in lower "
           "case and blocks in capitals, each block named by the weights it owns: an attention layer's heads are Q heads "
           "(`L20Q17`), a Gated DeltaNet's are V heads (`L20V17`) reading a QK head (its `kv_head`, `L20QK8`), and an expert "
           "is an MLP (`L24MLP17`). A list of poles names the kind it lists: `<list>_mlp_*` MLP neurons, `<list>_ov_*` OV "
           "neurons, `<list>_qk_*` QK neurons.",
           "- **Token lists.** `<read>_ids` are 64 token ids of the model's tokenizer, `<read>_val` their scores, `<read>_str` "
           "the top 8 decoded and joined by ` | ` (newlines as `⏎`). Signal holds to rank 64 (§8). Short lists pad with −1, "
           "NaN and an empty preview.",
           f"- **Kept tokens.** Reads cover the tokens seen 5 or more times in the activation corpora, without byte-fallback "
           f"pieces (`token_counts.pt`; their number is in the models table). Undertrained tokens otherwise dominate early reads.",
           "- **`_z`** reads are layer-contrastive: each token's score z-scored across the layer's poles or heads, which "
           "removes the hub tokens that top most raw reads. **`_neg`**: a head read's bottom.",
           f"- **Firings.** A unit's firing in a document is its strongest position there; its top firings are the {TOP} "
           "documents where that is largest. `contexts` show the first 5, the firing token in `⟦ ⟧` and, for heads, the "
           "token it attends to most (past position 0) in `⟪ ⟫`.",
           "- **Scale.** A lens read describes a direction, not an effect size; `act_top × w_norm` is a pole's typical write "
           "within this corpus. A write read is the pole's average push, which steering shows; before the motor band, what "
           "one firing does depends on its context (§4)."]
    if sparse(f):
        grown = {"qwen3": "Qwen3-30B-A3B's L6-L17 recur at L18-L29 and L30-L41",
                 "qwen3.5": "Qwen3.5-35B-A3B's L8-L19 recur at L20-L31"}[fam]
        out.append("- **Experts.** In a sparse layer, MLP neuron `e·I + i` is neuron `i` of expert `e` (`I` its width; a shared "
                   f"expert last), and its activation includes the routing weight. {grown}, expert for expert and neuron "
                   "for neuron, far drifted: the model was grown in depth (§20)."
                   + (" 59,093 of its expert neurons (54,257 at L0) are dead, their gate row, up row and down column all "
                      "under 1e-30: they never fire, and their token lists are empty." if fam == "qwen3.5" else ""))
    if fam in DELTANET:
        out.append(f"- **{TITLE[fam]}.** A Gated DeltaNet layer's heads are its value heads; a layer's heads are numbered "
                   "within it, and the head tables list the heads that exist. An OV neuron `n = h · d_head + c` is "
                   "coordinate `n` of the output projection's input, the gate applied, channel `c` of head `h` (`ov` in a "
                   "unit's name: `L3 ov165 +`)." + {
                       "olmo-hybrid": " Its attention layers have no output gate, so its OV neurons are its DeltaNet "
                                      "layers' channels. Its DeltaNet layers norm their sublayers' inputs, as Qwen3.5's do; its "
                                      "attention layers norm their outputs, as OLMo 3's do, so there an MLP neuron reads the residual "
                                      "itself, through its raw gate and up rows, and its write passes the post-feedforward "
                                      "norm's weight. The base model has no chat template: its chat slice is plain `User:` / "
                                      "`Assistant:` turns.",
                       "olmicro": " Its DeltaNet layers have twice the OV neurons its attention layers have, so lists "
                                  "of units (sources, edges) number OV neuron poles on a grid of the widest layer's "
                                  "width `W`, pole `n` of layer `L` as `L · 2W + n` (`+ W` for its `−` pole), while each "
                                  "layer's tables list the units it has. Its residual starts at the embedding norm's output, "
                                  "and each sublayer is normed on its input and its output. With no chat template, its chat "
                                  "slice is plain `User:` / `Assistant:` turns."}.get(fam, ""))
    if fam == "gemma-4":
        out.append("- **Gemma 4.** An MLP neuron's write is what reaches the residual, `s · γ_post ⊙ W_down[:, n]` (its MLP output "
                   "passes a post-feedforward RMSNorm, whose scale the lenses hold constant, and the layer's output is scaled "
                   "by `layer_scalar` `s`); `w_norm` is its norm. The read direction is the gate and up rows times the "
                   "pre-feedforward norm's weight. A head's write is `W_O` times the post-attention norm's weight. Every "
                   "document starts with `<bos>`, the attention sink, so activation statistics start at the first real token "
                   "and `first_*` is at position 1. The base model has no chat template: its chat slice is plain `User:` / "
                   "`Assistant:` turns.")
    if fam == "pythia":
        out.append("- **Pythia.** An MLP neuron is read through its input row in place of a gate row; `cos_gate_up` and "
                   "`cos_write_up` are NaN. Its LayerNorms read the centred residual, so read rows and writes are centred. "
                   "Attention and the MLP read the layer's input side by side, so a head's write is read at the layer's "
                   "output, and an MLP neuron's head sources are the earlier layers'. Its biases are a constant source: "
                   "`const_share` in `mlp-neurons-sources` (`q_`, `k_`, `v_const_share` in `heads-sources`) is their share, so "
                   "the shares still sum to 1. With no chat template, its chat slice is plain `User:` / `Assistant:` turns.")
    if fam == "olmo-3":
        out.append("- **OLMo 3.** It norms only its sublayers' outputs: an MLP neuron reads the residual itself, through its raw "
                   "gate and up rows, and its write passes the post-feedforward norm's weight. The base model has no chat "
                   "template: its chat slice is plain `User:` / `Assistant:` turns.")
    if fam == "daughter":
        out.append("- **Daughter (EIM1).** 2 layers, 128-dim residual, 2 full-width attention heads per layer (shifted "
                   "half-keys: dims 0–63 come from position `t − 1`, fixed causal positional biases `position.0`/`1`, "
                   "no RoPE, no q/k norms), 128 ungated ReLU neurons per layer (one pole each), embeddings and unembedding "
                   "factored through a frozen `[128, 384]` `descriptors` matrix (96 semantic/grammatical + 32 Mandarin "
                   "phonology features), and an output pointer/copy head sharing a joint softmax with `unembed`. Its "
                   "R-lens is fitted to the whole model (`L2`, which beats penultimate `L1` on steering: r 1.00 vs 0.92), "
                   "paired with a dedicated copy-head R-lens (`copy_gate`, `copy_lag`, `logp`) and descriptor readouts in "
                   "`copy_reads` and `descriptors/features.parquet`. Fitted and evaluated on in-distribution 128-character "
                   "poems (`free`, `prompted`, `dialogue` slices; 383/384 vocabulary characters seen 5+ times).")
    return "\n".join(out)


def labels_text(fam: str, f: dict) -> str:
    """The labels tables the family's records show, and the blind checks of those the checks ran on."""
    poles = [m for m, x in f.items() if "mlp_neurons" in labelled(x)]
    who = labeller(fam)
    out = []
    taken = {"gemma-4": "the model itself (each Gemma is labelled on its own: the IT's neurons don't track the base's, "
                        "findings §32)",
             "olmo-3": "the Instruct, for itself and for every other checkpoint, which takes its labels row for row "
                       "(training keeps every unit, and a checkpoint's neuron activations track the Instruct's at a median Pearson r of "
                       "0.56-0.93 by layer in the base, 0.75-0.98 in the Think line and 0.96-1.00 in the Instruct line, "
                       "findings §32)",
             "olmicro": "the model itself (the five are base models, each labelled from its own cards)",
             "daughter": "the model itself (all 256 MLP neurons, 4 heads, and all live synthetic OV, K and Q neuron poles "
                         "labelled from leak-free cards; Daughter's MLP and OV cards include copy-head and descriptor reads)",
             "olmo-hybrid": "Instruct DPO, for itself and for the other three, which take its labels row for row "
                            "(training keeps every unit; unlike OLMo 3's, these checkpoints' activations weren't compared "
                            "with the labelled one's, findings §32)"}.get(fam, "the model itself, or for a base its post-trained sibling, whose labels it "
                                                 "takes row for row (post-training keeps every unit, and a base neuron's "
                                                 "activations track its sibling's at Pearson r 0.8-0.98 by layer in "
                                                 "Qwen3-1.7B, findings §32)")
    if poles:
        blind = "\n\n![Random poles read blind](figures/15_lens_blind.png)" if fam == "qwen3" else ""
        out.append(f"""
### `<model>-mlp-neurons-labels`: a label for every MLP neuron pole

The labels tables of {listing(map(name, poles))}, by {who} (§13): `fires` (where the pole fires, 12 words or
fewer) and `writes` (what its write pushes the model toward when amplified), each with a confidence 0-1, and
`labelled_on`, the model whose cards were labelled: {taken}.{" A handful of poles have empty labels." if fam != "daughter" else ""}
{label_check_text(poles)}{blind}
""")
    ov_fields = ("`fires` (what opens its gate at its own token), `attends` (what it picks up from the positions its head "
                 "reads) and `writes` (what its write pushes the model toward)" if fam in DELTANET else
                 "`fires` (where the pole fires in context), `attends` (what it picks up from the positions its head reads) "
                 "and `writes` (what its write pushes the model toward); null-space poles (`live = false`) are left empty")
    for folder, side, unit, fields in (
            ("ov_neurons", "ov", "OV neuron pole", ov_fields),
            ("qk_neurons", "qk", "QK neuron pole", ("`key` (where the pole's key writes its slot), `query` (where its "
                                                    "query reads the slot) and `writes` (what reading the slot writes)")),
            ("k_neurons", "k", "K neuron pole", ("`fires` (what token/context triggers the key) and `matched` (what later "
                                                 "query matches it); null-space poles (`live = false`) are left empty")),
            ("q_neurons", "q", "Q neuron pole", ("`fires` (what query token/context triggers it) and `attends` (what earlier "
                                                 "key/token it looks up); null-space poles (`live = false`) are left empty")),
            ("heads", "heads", "head", ("`fires` (where the head's output is large), `attends` (what it attends to there) and "
                               "`writes` (what its output promotes)")),
            ("experts", "experts", "expert", ("`fires` (where the expert's output is large), `routed` (what the router chooses it "
                                   "for) and `writes` (what its output promotes)"))):
        ms = [m for m, x in f.items() if folder in labelled(x)]
        if not ms:
            continue
        checks = [label_check_text(ms, "ov").strip()] if side == "ov" and label_check_text(ms, "ov") else []
        for m in ms:
            path = SUMMARY / f"labels_{side}_{arch.stem(m)}.md"
            text = path.read_text() if path.exists() else ""
            if "**Checked blind**" in text:
                checks.append(f"**{name(m)}'s {unit} labels, checked blind**" + text.split("**Checked blind**", 1)[1].rstrip())
        out.append(f"""
### `<model>-{folder.replace('_', '-')}-labels`: a label for every {unit}

The labels tables of {listing(map(name, ms))}, by {who}: {fields}, each with a confidence 0-1, and
`labelled_on`, as for the poles.
""" + "".join(f"\n{c}\n" for c in checks))
    return "".join(out)


def ov_neurons_text(fam: str, f: dict) -> str:
    if fam not in DELTANET and not any(config_rows(x, "ov-neurons-acts") for x in f.values()):
        return ""
    if fam not in DELTANET:
        return """
## Synthetic OV, K and Q neurons

Daughter's attention is ungated and has no RoPE (only fixed lag-only positional biases `position.0`/`1` and shifted
half-keys: dims `0..63` of `K` come from position `t − 1`, dims `64..127` from position `t`). Because no rotation
couples channels across positions, we fit separate `logcosh` FastICA bases per head (`19_kq_basis.py --sides k,q,ov`,
saved in `rs-lenses-daughter` as `kq-basis.pt` and `ov-basis.pt`):

- **Synthetic OV neurons (`ov-neurons-<table>`):** one fused ICA basis per head fitted on its pre-`o_proj` outputs `o`,
  so each channel's value activation passes unchanged through the attention weights to its output activation and writes
  `W_O a_c` into the residual (with `+` and `−` poles, oriented by positive skew and ordered by split-half stability).
  Includes `reads`, `acts`, `drivers`, `firings`, `sources` (with `driven_k_*`, `driven_q_*`, `driven_q_mean_share`),
  `edges`, and Daughter's `copy_reads` (`copy_gate`, `copy_lag`, pointer QK, and 128-feature descriptors).
- **Synthetic K and Q neurons (`k-neurons-<table>`, `q-neurons-<table>`):** block-diagonal ICA per head fitting the
  shifted `prev` half (`0..63`, `shifted = true`) and unshifted `cur` half (`64..127`, `shifted = false`) apart so
  every K neuron lives at a single token position and the bilinear attention logit splits exactly as
  `scale · q_tᵀ k_eff(s) = Σ M_ij Q_i(t) K_j(s_slot) + Σ β_j K_j(s_slot) + pos_bias(t, s) + c(t)`.
  Includes `reads` (with `M` partners `pairs_*`, `beta`, `shifted`, and basis stats `live`/`stability`/`kurtosis`/`skew`),
  `acts`, `drivers`, `firings`, `sources` (exact RelP drivers, attention matches `match_*`, and first-order
  `feeds_ov_*` into the synthetic OV neurons), and `edges`.
"""
    m, j = pick(fam, "reads_at_firings", f)
    census = ""
    if j is not None and "ov" in j:
        cols = {k: f"`{k}`" for k in ("value_R", "value_S", "gate_R", "gate_S", "write_R", "write_S")}
        census = (f"\n\nThe census asks of each read what it asks of an MLP neuron's: the value's reads against the tokens that drive "
                  "the pole from the positions after them (`drivers_sum`: a firing doesn't record which positions the head "
                  "attended to), the gate's R read against the exact drivers at the pole's own position and its S read "
                  "against the peak tokens, the write's R read against the tokens after the firings, at a 5% false discovery "
                  f"rate. Share of each band's poles, {name(m)} (§31):\n\n" + band_table(j["ov"]["bands"], cols, m))
    lineage = any(config_rows(x, "ov-neurons-lineage") for x in f.values())
    twins = "Every MLP neuron table has" if lineage else "Every MLP neuron table but `lineage` has"
    lineage_doc = ("\n- **`lineage`:** a pruned model's OV neurons and their parents' (Sizes and lineage, below),\n"
                   "  with the MLP neurons' columns: each pole's counterpart is the same-index pole, and `parent_by` names its\n"
                   "  rows that match their counterparts best (`value`, `gate`, `write`).") if lineage else ""
    return f"""
## OV neurons

Where a head's output is gated elementwise (Qwen3.5's gated attention and Gated DeltaNet), each output channel is a unit
with an MLP neuron's symmetry: its activation is the output projection's input, the gate applied, with a + and a − pole
(§31). Heads are to OV neurons as experts are to MLP neurons: the head holds what its channels share (its pattern, its QK
reads, the gate's shared direction). {twins} an OV neuron twin,
`<model>-ov-neurons-<table>`, keyed `layer`, `neuron`, `pole`, with `head` and `channel` beside them.

- **`reads`:** `write_R`, `write_S`, the channel's column of the output projection on the pole's sign, read as an
  MLP neuron's write at the MLP input; `value_R`, `value_S`, its value row (what the channel carries from the positions its
  head attends to) at the attention's input, through the R-lens as a vector in the metric (from L1; empty at L0) and
  through the S-lens; `gate_R`, `gate_S`, the gate row's own part (its head's shared direction projected out), the same
  way: when the channel opens. Also `w_norm`, `null_share`, `vocab_skew`, `vocab_kurt` as an MLP neuron's; `gate_shared`, the
  gate row's cosine with its head's shared direction; `cos_write_value` (positive where the channel writes toward what it
  carries, a copy) and `cos_write_gate`. A DeltaNet channel's value row is its row of the fused projection with the
  convolution's four taps summed, a token held over the window; where the taps cancel to zero the row is zero and its
  value reads are empty.
- **`acts`:** as an MLP neuron's, with `top_gate`, the gate's pre-activation at each top firing.
- **`drivers`:** as an MLP neuron's, the channel's activation.
- **`firings`:** at the top firings, `before_R`, `before_S` (the residual entering the mixer), `attn_R`, `attn_S` (the
  layer's whole attention write there) and `pred` (the model's next-token logit), each with `_z`.
- **`sources`:** the exact split of the value's (`v_`) and the gate's (`g_`) pre-activations at the first 5 top firings over
  the embedding, heads, MLP neurons, OV neurons and constant terms, with the units driving each most
  (`*_driven_mlp_*`, `*_driven_ov_*`, `*_driven_head_*`), and the MLP neuron poles firing with it (`with_mlp_*`). The gate's shares weigh
  each firing by its pre-activation's size: a gated attention fires with its gate near σ(0) at a few percent of its top
  firings, where a share of the gate itself means little. And what each top firing looked at, as a head's `src_pos`:
  the position whose residual gives the largest share of the channel's mixed value, past the first (`src_pos`, as
  `top_doc`; the firing's own position where the channel carries its own token), that share (`src_share`), the tokens
  there (`src_tokens`) and the first 5 contexts with the looked-at token in ⟪ ⟫ (`src_contexts`).
- **`edges`:** direct weight edges into the value (`v_in_mlp_*`) and the gate (`g_in_mlp_*`) from earlier MLP neuron poles
  and OV neurons (`*_in_ov_*`), and out of the write to later MLP neuron poles (`out_mlp_*`) and OV neurons' value and
  gate (`v_out_ov_*`, `g_out_ov_*`), scored as MLP neurons' edges are.{lineage_doc}{census}
"""


def qk_neurons_text(fam: str, f: dict) -> str:
    if fam not in DELTANET or not any(config_rows(x, "qk-neurons-acts") for x in f.values()):
        return ""
    lineage = ("- **`lineage`:** a pruned model's QK neurons and their parents' (Sizes and lineage, below), with the\n"
               "  MLP neurons' columns, not sided (a slot is kept or cut whole): each pole's counterpart is the same-index pole,\n"
               "  and `parent_by` names its rows that match their counterparts best (`key`, `query`).\n"
               if any(config_rows(x, "qk-neurons-lineage") for x in f.values()) else "")
    return """
## QK neurons

A Gated DeltaNet layer keeps a memory per key head, a row (a *slot*) per key channel: at each token the key's channel
`c` writes the slot, with the write strength `β`, and the query's channel `c` reads it back, the gated delta rule erasing
what the slot held as it writes. Each channel passes its own convolution and SiLU before its head's L2 norm, and the
channels are privileged as a gated head's output channels are: a rotation of the key space leaves the layer unchanged,
yet blind raters find the channels more legible than rotated units (§34). So each (key head, channel) pair is a unit, a
*QK neuron*, `n = h · d_k + c`, numbered as OV neurons are and named `qk` (L7 qk440 +). Its two sides are its
**key** (`β̄ · k̂_c`, `β̄` the write strength over its value heads) and its **query** (`q̂_c` times the size of what it reads
from the slot, through the output gate and norm). Each side takes both signs, and a read of either sign mostly retrieves
what the `+` key side wrote (§34), so a QK neuron has a `+` and a `−` pole, each with a key column and a query column,
as an MLP neuron's pole has a read and a write. Every table is a row per pole, every column twice, `k_*` and `q_*`, keyed
`layer`, `neuron`, `pole`, with `head` (the key head) and `channel` beside them. A QK neuron has no fixed write: its
slot is filled by its context, so what it writes comes from its firings. Full-attention layers have none.

- **`reads`:** `k_read_R`, `k_read_S`, `q_read_R`, `q_read_S`: each side's row of the mixer's input projection, with the
  convolution's taps summed (a token held over the window), on the pole's sign, read at the layer's input through the
  R-lens as a vector in the metric (from L1; empty at L0) and through the S-lens, each with `_z`. `k_lag`, `q_lag`: the
  lag of each side's largest tap (0 the token itself), and `k_tap`, `q_tap`, that tap's share of the taps' absolute sum;
  `cos_key_query`, the two rows' cosine.
- **`acts`:** each side's activation statistics and top firings as an MLP neuron's (without `neg_lobe`), with `k_top_beta`
  holding the key side's `β̄` (how much of the write is its strength) and `q_top_query` holding the query side's `q̂_c`
  (how much of the read is the asking rather than the slot) at each top firing.
- **`drivers`:** each side's 64 token drivers (`k_drivers`, `q_drivers`) and their summed form over the positions after
  (`*_drivers_sum`), as an MLP neuron's, the delta rule run exactly from the memory each document's prefix left.
- **`firings`:** at each side's top firings, `before_R`, `before_S` (the residual entering the mixer), `attn_R`, `attn_S`
  (the layer's whole mixer write), `write_R`, `write_S` (what the side writes: a read's part of the mixer's output,
  through the output projection; a key's term in every later read of its slot in the document) and `pred` (the model's
  next-token logit), each with `_z`; the query side adds `q_src_R`, `q_src_S`, the residual at each read's top writer.
- **`sources`:** each side's input split exactly at its first 5 top firings over the embedding, heads, MLP neurons, OV
  neurons and constant terms, with the units driving it most (`*_driven_mlp_*`, `*_driven_ov_*`, `*_driven_head_*`) and
  the MLP neuron poles firing with it (`*_with_mlp_*`), as an OV neuron's value; each side's write over those firings (`*_card_write_*`, as
  `firings`' `*_write_*` over all top firings). The query side adds where each read came from, the read split exactly over the positions that
  wrote the slot: the top writer's position (`q_src_pos`), its share (`q_src_share`), the tokens there (`q_src_tokens`)
  and the first 5 contexts with it in ⟪ ⟫ (`q_src_contexts`); and the OV neurons the read feeds (`q_feeds_ov_*`, its
  part over its value heads' channels, each one's share of the part's squared norm, in the pole the part pushes it
  toward). OV neurons' `sources` gain the reverse, `driven_qk_*`: the QK neurons whose reads make up their
  firings.
- **`edges`:** direct weight edges into each side's row from earlier MLP neuron poles (`k_in_mlp_*`, `q_in_mlp_*`) and OV
  neurons (`*_in_ov_*`), scored as MLP neurons' edges are; `mlp-neurons-edges` and `ov-neurons-edges` gain the reverse,
  `k_out_qk_*` and `q_out_qk_*`. A QK neuron has no weight edges out: what it feeds is `sources`' `q_feeds_ov_*`.
""" + lineage


def experts_text(f: dict) -> str:
    if not sparse(f):
        return ""
    return """
## Experts

Experts are to MLP neurons as heads are to OV neurons: the expert holds what its MLP neurons share (its routing,
its mean map). Each sparse layer's experts are units with every table a head has, `<model>-experts-<table>`, a row per layer
and expert, keyed `layer`, `expert`. An expert's activation is the norm of its output, `|ρ · W_down,e (act(g) ⊙ u)|`
where the router chooses it (`ρ` the routing weight) and 0 elsewhere, from position 1 as a neuron's.

- **`acts`:** `routed` (the share of positions routed to it; `routed_<slice>`) and `weight` (its mean routing weight
  there); `out_top`, `out_max`, `rate` (the share of positions past `out_top / 4`; `rate_<slice>`), `q50`-`q999`,
  `mean`, `std` of its output's norm; its top firings by that norm (`top_doc`, `top_pos`, `top_val`, `top_weight`,
  `peak_tokens`, `next_tokens`, `contexts`, `cur_mode`, `next_mode`); and its neurons' mean RelP factors over the routed
  positions (`mean_cg`, `mean_cu`), the routing weight included.
- **`drivers`:** `drivers` (the tokens at which its output is largest) and `routes` (at which the router weighs it
  most).
- **`reads`:** the router's row for the expert times the MLP input norm's scale, less the experts' mean row (the margin
  that alone sets the routing: the mean is 0.6-0.8 of a row's length), read as a pole's read direction (`router_R`
  through the metric and the R-lens from the MLP input, `router_S` through the S-lens there: what the router chooses it
  for); and its mean map, its neurons' maps added at their mean factors, read as a head's OV map (`ov_R`, `ov_S`, each
  token's z in its own column, `_neg` the bottom, and the copying scores `ov_R_copy`, `ov_S_copy`): what the expert does
  on average where it is chosen.
- **`labels`:** `fires`, `routed` and `writes`, each with a confidence.
- **`firings`:** at the top firings, `before_R`, `before_S` (the residual entering the MLP), `mlp_R`, `mlp_S` (the whole
  MLP's write there), `out_R`, `out_S` (the expert's own) and `pred` (the model's next-token logit), each with `_z`.
- **`sources`:** the exact split of the output's (`o_`) and the router margin's (`r_`) drive at the first 5 top
  firings over the embedding, heads, MLP neurons, OV neurons and constant terms, with the units driving each most
  (`*_driven_mlp_*`, `*_driven_ov_*`, `*_driven_head_*`), and the MLP neuron poles firing with it (`with_mlp_*`).
- **`edges`:** direct weight edges into the output (`o_in_*`, from the mean map's input side, as into a head's value)
  and the router (`r_in_*`, rank one, signed from a pole) from earlier MLP neuron poles (`*_in_mlp_*`), heads
  (`*_in_head_*`) and experts (`*_in_expert_*`), and out of its write to later MLP neuron poles (`out_mlp_*`), heads
  (`{v,q,k}_out_head_*`) and experts (`{o,r}_out_expert_*`), scored as heads' edges are; the MLP neuron and head tables
  carry the reverse lists (`in_expert_*`,
  `{v,q,k}_in_expert_*`, `{o,r}_out_expert_*`).

Where the layer has a gated shared expert, `experts-shared` (a row per layer) reads its gate row the same way on both
signs (`shared_R`, `shared_S`, `_neg`).
"""


def heads_text(fam: str, f: dict) -> str:
    m_r, jr = pick(fam, "reads", f)
    m_s, js = pick(fam, "head_seek", f)
    m_c, jc = pick(fam, "reads_at_firings", f)
    checks = ""
    if jr is not None and "ctx" in next(iter(jr["bands"].values())):
        checks += "\n\n" + head_reads_text(m_r, jr)
    if js is not None:
        checks += "\n\n" + seek_text(m_s, js)
    census = ""
    if jc is not None and "heads" in jc:
        bands = jc["heads"]["bands"]
        bh = any(r.get("ov_R", 0) > 0 for r in bands.values())
        cols = ({"ov_R": "`ov_R`", "ov_copy": "`ov_copy`", "ov_S": "`ov_S`", "qk_S": "`qk_S`", "pattern": "pattern"} if bh else
                {"ov_R_p05": "`ov_R`", "ov_copy_p05": "`ov_copy`", "ov_S_p05": "`ov_S`", "qk_S_p05": "`qk_S`", "pattern": "pattern"})
        census = ("\n\n### How often head reads name their firings\n\n`checks/reads_at_firings.py` (§11), at each head's top "
                  "firings, with the attended token: `ov_R` (its OV column promotes the token after the query), `ov_copy` (its "
                  "own `ov_R` z: the head promotes what it reads), `ov_S` (its own `ov_S` z), `qk_S` (its `qk_S` z: the QK "
                  "read predicts what the head attends to), against the layer's other heads on the same firings, "
                  + ("at a 5% false discovery rate over all heads" if bh else
                     "at an uncorrected p ≤ 0.05 (5% by chance; with few heads a layer, a head's mismatched control is too "
                     "small for a false discovery rate to pass any)")
                  + "; and the share with an attention pattern score past a threshold (`prev` or `self` past 0.5, `induction` "
                  "or `duplicate` past 0.3). As for neurons, these are population results, and the catalog keeps no per-head "
                  f"test. Share of each band's heads, {name(m_c)}:\n\n" + band_table(bands, cols, m_c)
                  + "\n\nS-side copying and the mean query's favourite keys are shared by a layer's heads, so at a head's own "
                  "firings they rarely tell it from its neighbours; they remain reads of what each head does (§11).")
        if fam == "qwen3":
            census += "\n\n![What each head's reads name](figures/14_head_census.png)"
    deltanet = ("\n| `gate_S`, `gate_R` | a gated head's shared gate direction, the mean of its channels' unit gate rows: what "
                "opens the head's output (`_neg`: closes it) |\n| `beta_S`, `beta_R`, `decay_S`, `decay_R` | a Gated DeltaNet "
                "head's write-strength row (what makes it write its value into its memory harder) and decay row (what makes "
                "its memory forget faster; `_neg`: slower), through the S-lens and from L1 the R-lens at `L − 1`'s output |"
                if fam in DELTANET else "")
    deltanet_qk = (" A Gated DeltaNet head's OV map runs through its value rows with the convolution's taps summed and its "
                   "output gate averaged over positions, and its QK map is `q̂ · k̂` through its key head, without RoPE; "
                   "its mixing matrix also carries the decay and the delta rule's corrections, which a token map leaves out."
                   if fam in DELTANET else "")
    return f"""
## Heads

A head reads token `v` as its S-lens footprint at layer `L − 1`'s output (the embedding at L0) and writes into layer
`L`'s MLP input{' (in Pythia, its output)' if fam == 'pythia' else ''}. Its OV circuit maps what it reads to what it
writes, and its QK circuit decides where it reads, both over the whole vocabulary (§10).

### `<model>-heads-reads`: weight-only reads, per token

| columns | read |
|---|---|
| `ov_R`, `ov_R_neg` | each token's z in its own column of the OV map read through the R-lens: where `v` ranks in what the head makes the model say when it reads `v`. The tokens it copies most, and suppresses most |
| `ov_S`, `ov_S_neg` | the same against the S-lens's footprints, through the lens's polar factor: whether the write makes the residual look as if `v` were there |
| `qk_S`, `qk_S_neg` | each key token's z over the vocabulary under the head's mean query: what it attends to and avoids, whatever the query |
| `qk_self_S` | each token's z in its own row of the QK map, its footprint as the query too: where a position holding the token ranks earlier copies of it among the keys |
| `qk_self_R` | the same with the query the R-lens direction at `L − 1`'s output that promotes the token, as a vector through `S # Q⁻¹`: where a position about to say it ranks earlier copies of it (from L1; empty at L0) |
| `ov_R_copy`, `ov_S_copy` | Elhage et al.'s copying score Σλ/Σ\\|λ\\| of each OV map: +1 copies what it reads, −1 suppresses it |
| `qk_self_S`, `qk_self_R` (numbers) | each diagonal's median z over tokens: duplicate-token heads score high on `qk_self_S`; late heads that look up what is about to be said on `qk_self_R`, copy suppressors among them where `ov_R_copy` is negative |
| `qk_ctx_rho` | Spearman over tokens between `qk_S` and the attention each token receives in context |
| `qk_ov_rho` | Spearman over tokens between `qk_S` and `ov_R`: does the head attend to what it copies? |{deltanet}

The QK map is `q̃ᵀ R̄ k̃`, with the q/k norms' true derivative averaged over real positions and RoPE averaged over the
head's own attention offsets, footprints at unit length: it reads which tokens a head favours, not position-only
behaviour such as previous-token or induction attention.{deltanet_qk}{checks}

### `<model>-heads-acts`: firings and attention patterns

Over the same documents, from position 16 (a head with few keys attends sharply):

- `out_top`, `out_max`, `rate`, `rate_<slice>`, `q50`-`q999`, `mean`, `std`: as for neurons, of the norm of the head's
  output as it reaches the residual (`‖W_O^h z‖`);
- `top_doc`, `top_pos`, `top_val`, `src_pos` (the position each firing attends to most, past the first), `peak_tokens`
  (query tokens), `src_tokens` (attended tokens), `contexts`;
- `sink`, `prev`, `self`: the mean attention from queries at 16+ to the first position, to the token before and to
  itself; `induction`, `duplicate`: over 64 sequences of 64 random tokens said twice, attention from the second copy to
  the token after the first occurrence, and to the occurrence;
- `cur_mode`, `src_mode`: the share of the firings on the most common query token, or attending most to the most common
  token.

### `<model>-heads-drivers`: exact token drivers

In the same pass as the neurons': `drivers`, the 64 tokens with the largest output norm at their own position (the token
as the query), and `keys`, the 64 that receive the most attention from the 16 positions after them (the token as the
key).

### `<model>-heads-firings`, `<model>-heads-sources`

At a head's top firings, as for a pole: what the residual holds at the query and the attended position, what the whole
attention layer writes there and what the model predicts; and the exact split of its value, query and key
pre-activations over the embedding, heads and earlier neurons (§12).{census}

### `<model>-heads-edges`: direct weight edges

Every head's {TOP} strongest direct weight edges with earlier and later units (`16_edges.py`, §12): `{{v,q,k}}_in_mlp_*`
(earlier MLP neuron poles into the head's value, query or key channel), `out_mlp_*` (same- or later-layer MLP neuron
poles pushed by the head), and
`{{v,q,k}}_in_head_*`, `{{v,q,k}}_out_head_*` (earlier and later heads per channel). Each head is represented by
gauge-invariant, GQA-distinct factored operators (`neuron_lens.heads.operators`: q/k/v norm derivatives, average RoPE
rotations and gates); edges score by unsigned Frobenius composition `cos = ‖B A‖_F / (‖B‖_F ‖A‖_F)` in the receiving
residual metric above a tail-matched significance floor, ranked by modelled RMS `push`. Two heads meet through a matrix,
so there is no signed edge into a head.
"""


def tokens_text(f: dict) -> str:
    if not any(config_rows(x, "tokens-reads") for x in f.values()):
        return ""
    return """
## Tokens

### `<model>-tokens-reads`: every kept token, end to end

The S-lens's map from the embeddings to the penultimate layer's output, where the R-lens ends, is the end-to-end token
map `T` (§28). Per kept token (`token`, `token_str`, `count` in the activation corpora): `write_R`, what the token makes
the model say, here and later (its centred embedding row through `T`, read by the final norm and the unembedding), and
`read_S`, which input tokens make the model say it (its unembedding covector at the penultimate layer pulled back through
`T`, against the centred embeddings), each with `_z` over every kept token.
"""


def media_text(fam: str, f: dict) -> str:
    if fam != "gemma-4" or not media_tables(f):
        return ""
    m, media = pick(fam, "media_tables", f)
    _, opt = pick(fam, "media_optimised", f)
    _, hm = pick(fam, "head_media", f)
    xm = summary("gemma4_media/crossmodal.json")["text_image_audio"]["all_three"] if (SUMMARY / "gemma4_media/crossmodal.json").exists() else None
    if media is None:
        return ""
    triples = "; ".join(f"`L{a} mlp{b} {'+' if c > 0 else '−'}` {d} / {e}" for a, b, c, d, e in xm["poles"]) if xm else ""
    cross = (f"\n\n**One concept in three modalities** (§17). {xm['passing_both']} poles pass all three text tests for both "
             f"their image and their audio label, of {xm['scored_in_both']:,} scored in both (independent lists would share "
             f"{xm['expected_if_independent']:.1f}): {triples}.\n\n![One concept in text, images and sound](figures/22_crossmodal.png)"
             if xm else "")
    optimised = (f"""
### `<model>-mlp-neurons-image-optimised`, `<model>-mlp-neurons-audio-optimised`

For the 48 poles a layer (L0-L35) with the strongest reliable label: one slot pattern, the same in all 64 slots, started
from the S-lens read and optimised by gradient ascent through the model (24 Adam steps over 128 images or clips; at most
0.08 of the pixel range, or 0.3 of each frame's RMS). `opt_png` or `opt_wave` (in units of a frame's RMS), `gain` (the
pole's mean activation over the slots of 8 held-out documents with the pattern added, minus without), `gain_lens` (the
same for its S-lens read), `act_base`. Gains are in the pole's activation units ({name(m)}):

{optimised_table(opt)}

The audio test clips are among the audio S-lens's fitting clips (all of ESC-50), though not the optimisation's.
""" if opt else "")
    heads = (f"""
### `<model>-heads-image`, `<model>-heads-audio`: heads in image and audio contexts

64 labelled images (mini-ImageNet) and 64 sounds (ESC-50, the classes in turn), each in the media prompt and followed by
` a <label>`, its own and another class's (§18). Per head and modality: `read`, `read_ratio` (attention from the text
after the media to its slots, and that over an even spread), `sink`, `self`, `within`, `nbr` (attention from a slot to
itself, the other slots, and its grid neighbours or the frame before); `abl_right`, `abl_wrong`, `content`, `content_z`
(each head zeroed: the change in the label's loss, right and wrong, and their difference); `write_mid`, `write_logit` and
their `_q` (the head's output at the article read through the R-lens and the logit lens: the right class's mean
percentile among the classes, against 200 label shuffles); `top1_mid`, `top1_logit`.

{head_media_text(hm)}

![Heads in image and audio contexts](figures/23_heads_media.png)
""" if hm else "")
    return f"""
## Images and sound
{media_whose(f, "catalog").strip() + chr(10) if media_whose(f, "catalog") else ""}
### `<model>-mlp-neurons-image`, `<model>-mlp-neurons-audio`

An image is 64 slots of 48 × 48-pixel patches (384 pixels a side) and a sound 64 slots of 40 ms at 16 kHz, each entering
the residual through a few norms and one linear map. One row per pole, beside the text tables:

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

A media read sums over a document's 64 slots, so it is one pattern wherever it sits, not a map of where. Read `read_png`
as what the pole's input direction looks like in pixels, a projection: added to held-out images it raises the pole only
at L0-L5 (§16). The exemplars say what fires a pole, and the optimised reads below are patterns that drive it. Against
{media['image']['documents']:,} labelled images and {media['audio']['documents']:,} labelled sounds ({name(m)}):

{media_table(media)}

![The patch each neuron reads, and the patch that drives it](figures/21_media_gallery.png){cross}
{optimised}{heads}"""


def qwen35_lineage_text() -> str:
    """The Qwen3.5 catalog card's section on its pruned pairs (§20), its shares from ``checks/lineage.py``'s summaries."""
    t = {m: json.loads((SUMMARY / f"lineage_qwen3.5-{m}.json").read_text())["table"] for m in ("4b", "0.8b")}

    def shares(c: dict) -> list[str]:
        n = sum(c[k] for k in ("identified", "supported", "provisional"))
        return [f"{c[k] / n:.1%}" for k in ("identified", "supported", "provisional")]
    a, b = (shares(t[m]["child"]) for m in ("4b", "0.8b"))
    units = {m: {k: f"{x['units'][k]['status']['identified'] / x['units'][k]['units']:.1%}" for k in ("ov", "qk")}
             for m, x in t.items()}
    return f"""
## Sizes and lineage

Qwen3.5-0.8B and Qwen3.5-4B are pruned from Qwen3.5-2B and Qwen3.5-9B (§20): their heads are the parents' one for one,
each head's channels in their order, and each of their MLP neurons comes from one of the parent's, the most active kept,
in order of activation. The `lineage` table names each MLP neuron's parent (`parent_layer`, `parent_neuron`, `parent_pole`),
and in the 2B and the 9B each neuron's child, or none where it was cut (`child_*`); a base has its post-trained model's
table, since post-training keeps the indices. A neuron with no such neuron has −1 and pole 0. `parent_status` says how sure
the match is: `identified` when the weights' match is also the best of an independent signal (the correlation of the two
neurons' activations over the same text, by Pearson or Spearman, or the tokens their writes' R-lens reads share;
`parent_by` names those that agree), which happens by chance for under 0.2% of a layer; `supported` when it is in such a
signal's top four; and `provisional` on the weights alone. Of the 4B's neurons {a[0]} are identified, {a[1]} supported
and {a[2]} provisional; of the 0.8B's, {b[0]}, {b[1]} and {b[2]}. None of the four models has near-silent neurons.
`child_status` adds `cut`.

No OV neuron or QK neuron was cut, so theirs have `lineage` tables too, each pole's counterpart the same-index
pole. There `parent_by` names the unit's rows whose best match among all its layer's parent rows of the kind, through a
map between the two residuals fitted on other layers, is the same index: an OV neuron's `value`, `gate` and
`write`; a QK neuron's `key` and `query`, its lineage not sided, since a slot is kept or cut whole. The status is
`identified` where one of them is, `supported` where one has it in its top four, and `provisional` on the index alone.
{units['4b']['ov']} of the 4B's OV neurons and {units['4b']['qk']} of its QK neurons are identified; of
the 0.8B's, {units['0.8b']['ov']} and {units['0.8b']['qk']}.
"""


def particulars_catalog(fam: str, f: dict) -> str:
    """The catalog card's section on what is particular to the family."""
    if fam == "qwen3":
        return """
## Sizes and lineage

The Qwen3 family to 14B, post-trained and base, is catalogued alike to see what changes with size (§19); a base renders
the chat slice with its post-trained sibling's template. Before the R-lens reads writes (the models table's last column),
the S-lens reads both sides; inputs turn to the R-lens at about a quarter of the depth, later in the bases.

Qwen3-4B and Qwen3-0.6B are pruned from Qwen3-8B and Qwen3-1.7B (§20): their heads are the parents' one for one, and each
of their neurons comes from one of the parent's, the most active kept, in order of activation. The `lineage` table names
each neuron's parent (`parent_layer`, `parent_neuron`, `parent_pole`), and in the 8B and the 1.7B each neuron's child, or
none where it was cut (`child_*`); a base has its post-trained model's table, since post-training keeps the indices. A
neuron with no such neuron has −1 and pole 0. `parent_status` says how sure the match is: `identified` when the weights'
match is also the best of an independent signal (the correlation of the two neurons' activations over the same text, by
Pearson or Spearman, or the tokens their writes' R-lens reads share; `parent_by` names those that agree), which happens by
chance for under 0.2% of a layer; `supported` when it is in such a signal's top four; `provisional` on the weights alone;
and `near-silent` for the 4B's near-silent neurons at L1-L3, which match the 8B's near-silent neurons as a class but not
one by one. Of the 4B's neurons 93.3% are identified (96.5% of those that fire), 1.2% supported, 2.2% provisional and
3.3% near-silent; of the 0.6B's, 85.3%, 5.0%, 9.7% and none. `child_status` adds `cut`.
"""
    if fam == "qwen3.5" and any(config_rows(x, "mlp-neurons-lineage") for x in f.values()):
        return qwen35_lineage_text()
    if fam == "olmo-3":
        return """
## The post-training ladder

The base model and the checkpoints of OLMo 3 7B's two post-training lines, Instruct (SFT, DPO, the released model) and
Think (SFT, DPO, the released model), are catalogued alike, each through its own lenses. Post-training keeps a neuron's
index, so a unit can be followed down the ladder by its key. §25 reads secondary modes over the base model's training.
"""
    if fam == "pythia":
        sizes = [name(m).removeprefix("pythia-").upper() for m in f]
        return f"""
## The suite

Pythia from {sizes[0]} to {sizes[-1]}, every size trained on one data order, catalogued alike. Its training checkpoints,
which §25 reads, are not released here.
"""
    if fam == "olmo-hybrid":
        return """
## The checkpoints

The base model and three post-trained checkpoints (Instruct SFT and DPO, Think SFT) are catalogued alike, each through
its own lenses. Post-training keeps a neuron's index, so a unit can be followed from the base by its key. Instruct DPO
is labelled from its own cards, and the other three take its labels row for row.
"""
    if fam == "olmicro":
        sizes = [name(m).removeprefix("olmicro-").removesuffix("-base").upper() for m in f]
        return f"""
## The suite

Olmicro's base models from {sizes[0]} to {sizes[-1]}, catalogued and labelled alike, each size from its own cards.
"""
    return ""


def catalog_card(fam: str, f: dict, lens_rev: str, date: str) -> str:
    lrepo, dset = public(fam)
    cat = {m: x for m, x in f.items() if "configs" in x}
    configs = [c for x in cat.values() for c in x["configs"]]
    yaml = "\n".join(f"- config_name: {c}\n  data_files: \"{glob}\"" + ("\n  default: true" if i == 0 else "")
                     for i, (c, glob, _, _) in enumerate(configs))
    lead = next((m for m in LEAD[fam] if m in cat), next(iter(cat), next(iter(f))))
    x = f[lead]
    mid = x["layers"] // 2
    gemma = fam == "gemma-4"
    media = gemma and media_tables(cat)  # the image and sound tables, when its catalog holds them
    docs = " or ".join(sorted({f"{x['docs']:,} documents, {x['positions']:,} positions" for x in cat.values()})) or "–"
    poles = "one pole each" if fam in ("pythia", "daughter") else "two poles each"
    units = (f"MLP neurons ({poles}), attention heads and OV neurons (the output channels of the gated mixers, "
             "two poles each)" if fam in DELTANET else f"MLP neurons ({poles}) and attention heads")
    media_intro = ("\n\nGemma 4 takes images and sound too, so each of its neurons is also read through lenses fitted on images "
                   "and sounds, and against labelled images and sounds." + media_whose(f, "catalog")) if media else ""
    causal = (f"{x['causal_picks']:,} of {name(lead)}'s MLP neurons" if "causal_picks" in x else "32 random MLP neurons a layer")
    media_files = ("\n- `<model>/media/{image,audio}_docs.parquet`: each image or sound document's `source`, `labels`, "
                   "`caption`, `ref` (JSON: the dataset, config, split and revision, the row's own identifiers, the media "
                   "file's path and its bytes' SHA-1) and `link`. The images and sounds are not re-hosted; "
                   "`data/corpus/media-<modality>.provenance.json` on GitHub lists every source with its license.") if media else ""
    media_load = (f'\n\nimage = pd.read_parquet(f"{{base}}/mlp_neurons/image/L33.parquet").query("neuron == 6099 and pole == 1").iloc[0]\n'
                  f'docs = pd.read_parquet(f"{{base}}/media/image_docs.parquet")\n'
                  'image[["label", "labels_str", "text_fire_rank"]], docs.loc[image["top_doc"][:4], ["labels", "link"]]') if media else ""
    ov_load = (f'\nov = pd.read_parquet(f"{{base}}/ov_neurons/reads/L{x["layers"] - 5:02d}.parquet")\n'
               'ov.query("head == 0 and pole == 1")[["channel", "value_S_str", "gate_S_str", "write_R_str"]]') if fam in DELTANET else ""
    if fam in DELTANET and config_rows(x, "qk-neurons-acts"):
        ql = max(qk_neurons.layers(lead))
        ov_load += (f'\nqk = pd.read_parquet(f"{{base}}/qk_neurons/sources/L{ql:02d}.parquet")\n'
                    'qk.query("head == 0 and pole == 1")[["channel", "k_card_write_R_str", "q_card_write_R_str", "q_src_contexts"]]')
    limits_media = ("\n- Media labels name what a whole image or sound is about, not each patch or frame; media reads lose "
                    "fidelity with depth (§16).") if media else ""
    limits_ov = ("\n- A DeltaNet channel's value row stands in for a token held over its convolution's window, and what its "
                   "value reads miss may be what the delta rule does between writing and reading (§31). A QK neuron's "
                   "write is its slot's content, read from its firings, not its weights; its two columns are labelled "
                   "together, and only about one in seven was rated clean blind (§34).") if fam in DELTANET else ""
    media_lic = (" The media documents' labels and captions come from their source datasets, under those datasets' terms "
                 "(some non-commercial); the images and sounds themselves are only linked.") if media else ""
    return f"""---
license: cc-by-4.0
pretty_name: neuron-lens ({TITLE[fam]})
tags:
- interpretability
- neurons
- attention-heads
- r-lens
- s-lens{chr(10) + '- multimodal' if media else ''}
configs:
{yaml}
---

# neuron-lens: every neuron and attention head of {TITLE[fam]}

A catalog of the {units} of {ABOUT[fam]}. Each unit is read from three
sides:

- **from the weights alone,** through two lenses: what a unit writes and what it reads; for a head, what it copies and
  what it attends to, token by token;
- **from its activations** over {'generated Chinese poetry (`free`, `prompted` and `dialogue` slices; ' + docs + ')' if fam == 'daughter' else f'web, Chinese, Python and chat text ({docs})'};
- **from the tokens that drive it** when swept through real contexts.{media_intro}

{catalog_models_table(fam, f)}

The last column is the first layer from which the R-lens read of a write predicts steering at a median r of 0.35 or
more (§3's protocol), where the causal sample is built.

![What neurons and heads do](figures/01_anatomy.png)

Every model has the same tables, a row per pole or per head, as viewer configs named `<folder>-mlp-neurons-<table>` and
`<folder>-heads-<table>`:

{tables_table(fam, f)}

The lenses are {repo_link(lrepo)} at revision `{lens_rev}`. Code, methods and findings (cited here as §N) are on
[GitHub](https://github.com/stdlogits/neuron-lens). The other families' catalogs: {other_families(fam, True)}.

## The lenses

- The **R-lens** reads what a vector makes the model say: `softmax(W_U · norm(J_L x))`, with `J_L` the averaged
  Jacobian from layer `L` to the penultimate layer's output, read with the model's final norm and unembedding (§30){' and its softcap, `30 · tanh(x / 30)`' if gemma else ''}.
- The **S-lens** reads which input tokens put a vector there: token `v` scores `c · K_L (W_E[v] − mean(W_E))`, with
  `K_L` the averaged Jacobian from the embeddings to layer `L`.

Each is fitted at two points of every layer: `out`, the layer's output, and `mid`, its MLP input (after attention).
`out` reads MLP outputs and attention inputs; `mid` reads MLP inputs and attention outputs.{' Gemma 4\'s image and audio lenses are fitted the same way on images and sounds.' if media else ''}

| what | where it is | R-lens read | S-lens read |
|---|---|---|---|
| an MLP neuron's write | layer `L`'s output | `write_R` | `write_S` |
| an MLP neuron's read direction `â ± b̂` | layer `L`'s MLP input | `read_R` | `read_S` |
| what a head reads | layer `L − 1`'s output | a late query (`qk_self_R`) | the token's footprint (keys and values of `ov_*`, `qk_*`) |
| what a head writes | layer `L`'s MLP input | `ov_R` | `ov_S` |{chr(10) + '| an OV neuron\'s value and gate rows | layer `L − 1`\'s output | `value_R`, `gate_R` | `value_S`, `gate_S` |' + chr(10) + '| an OV neuron\'s write | layer `L`\'s MLP input | `write_R` | `write_S` |' if fam in DELTANET else ''}

## Which read to use where

No read works at every depth. A reading plan (`arch.PLANS` on GitHub, §8) names the most coherent read at each depth of
a model, and its edges cut the depth bands the labels and neuron-lens.com use; a model without one is cut into quarters.
Plans are priors: a description weighs a unit's reads, contexts and drivers together.

{plans_text(f) or 'No model here has a reading plan yet.'}

{census_text(fam, f)}

## Conventions

{conventions_text(fam, f)}

## MLP neurons

### `<model>-mlp-neurons-reads`: weight-only reads

| columns | read | of |
|---|---|---|
| `write_R`, `write_R_z` | the R-lens, `softmax(W_U · norm(J^out_L w))`; `_val` are probabilities (the logit lens from the penultimate layer on) | the write `w` (`±W_down[:, n]`) |
| `write_S`, `write_S_z` | against the S-lens's footprints at the layer's output, through the lens's polar factor (`w · U ē`, `K = (K Kᵀ)^½ U`): input tokens whose footprint the write imitates | the write |
| `write_orth_R`, `write_orth_S`, each with `_z` | the same two lenses | the write with its components along the read rows removed (oblique, in the metric): what it adds beyond anything it reads (§6; the idea is [Matthew Khoriaty](https://www.lesswrong.com/users/matthew-khoriaty)'s) |
| `read_R`, `read_R_z` | the R-lens from the MLP input: what the residual says when it drives the pole | the read direction as a vector through the lens's polar factor in the residual's metric, `(S # Q⁻¹)(â ± b̂)` (§29) |
| `read_S`, `read_S_z` | the S-lens to the MLP input: input tokens that drive the pole | the read direction |

`â` and `b̂` are the neuron's gate and up rows times the MLP input norm's weight (covectors, what the activation applies to
the residual), at unit length in the residual's metric: `â ± b̂` is a heuristic direction for each pole; a pole whose top
firings ride the activation's negative lobe (`acts`' `neg_lobe` past a half; §7) reads the up row alone, `∓b̂`, because the
activation is nearly flat there. Also per row: `w_norm`, `cos_gate_up`, `cos_write_gate`, `cos_write_up` (the cosine in
the metric of the pole's write with the gate and up rows, each on the side its firings sit, positive where it writes
toward them; §6), `null_share` (the share of the write in the bottom 1% of singular directions of `W_U diag(γ)`, where
entropy neurons write; Stolfo et al. 2024) and `vocab_skew`, `vocab_kurt` of `W_U · norm(w)` (Gurnee et al. 2024's
prediction and suppression neurons).{chr(10) + chr(10) + '![Read signal by rank](figures/12_rank_depth.png)' if fam == 'qwen3' else ''}

### `<model>-mlp-neurons-acts`: activation statistics

Over every document of four slices, up to 256 tokens each, in bf16: DCLM held out from the lens corpus, FineWeb-2
Chinese, codeparrot Python, and UltraChat dialogues (`docs.parquet`).

- `act_top`: the median of the {TYPICAL} top firings, the pole's typical high activation; `act_max`.
- `rate`: the share of positions past `act_top / 4`, from exact counts on a quarter-octave grid (linear between its
  points); `rate_<slice>` per slice; `pos_share`: where the pole's sign holds; `q50`-`q999`: quantiles of the activation
  times the pole's sign, from the same counts; `mean`, `std`.
- `top_doc`, `top_pos`, `top_val`, `top_gate` (the gate pre-activation there): the {TOP} top firings; `neg_lobe`, the
  share of them on the activation's negative lobe; `peak_tokens`, `next_tokens` (the tokens after the firings) and the
  first 5 `contexts`; `cur_mode`, `next_mode`, the share of the firings on the most common peak token, or before the most
  common next token. A pole with `act_top` under 0.05 is near-silent.
- `first_max`, `first_tokens`, `first_chat`: the first position (left out above, where the attention sink forms), where
  activations depend on the token alone: the largest over every kept token, the 3 tokens that reach it, and the value on
  the chat transcript's opening token (§2).{chr(10) + chr(10) + '![Activation scale and quiet poles by layer](figures/06_activations.png)' if fam == 'qwen3' else ''}

### `<model>-mlp-neurons-drivers`: exact token drivers

Every kept token at position 24 of 8 real documents (4 web, 2 code, 2 chat), averaged over them, bf16: `drivers` are the
64 tokens with the largest activation at the token itself, `drivers_sum` summed over it and the 16 positions after.
Values are times the pole's sign (§7).{chr(10) + chr(10) + '![Which reads name the exact drivers](figures/11_drivers.png)' if fam == 'qwen3' else ''}
{labels_text(fam, f)}
### `<model>-mlp-neurons-firings`: reads at the firings

The residual at a pole's {TOP} top firings, averaged (each firing scaled by its residual's RMS) and read through the lenses,
§6: `before_R`, `before_S`, the residual entering the MLP, through `mid`: what the pole's input holds where it fires;
`mlp_R`, `mlp_S`, the layer's whole MLP output there, through `out`: what the layer writes when the pole fires, the pole
and the neurons firing with it; and `pred`, the model's mean next-token logit there. The `_S` reads meet the footprints
through the lens's polar factor, as `write_S`. Each has a `_z` variant across the layer's poles that fired. `n_firings`:
how many firings went in; a pole with none has `−1`, NaN and empty previews. `parallel`, `orthogonal`, means over the
firings: how much the pole's write amplifies (positive) or suppresses (negative) the part of the residual it reads, as a
multiple of that part, and how much it adds off that direction, on the same scale.

### `<model>-mlp-neurons-sources`: what drives a pole, and what fires with it

At a pole's first 5 top firings, the exact RelP split of its activation over the embedding, the heads and earlier neurons
(§12). `driven_mlp_*`: the {TOP} upstream MLP neuron poles with the largest mean share, `driven_ov_*` the same of the OV
neurons where the model has them, `driven_head_*` of the heads, and `emb_share`, `head_share`, `mlp_share` each kind's
mean share. `with_mlp_*`: the {TOP} earlier MLP neuron poles active at `act_top / 4` or more at the pole's firings, by
lift (`with_mlp_lift`, the share of those firings where they are active over their overall `rate`), with that share
(`with_mlp_co`). `n_contexts`: the firings used. The three relations (wired to, driven
by, fires with) differ: what drives a firing pole is mostly units firing with it, which the wiring rarely lists.

### `<model>-mlp-neurons-edges`: direct weight edges

What an MLP neuron writes reaches every later layer's MLP input, so each pole has a direct edge to every pole of a later
layer (§12). Per pole, its {TOP} strongest in-edges (`in_mlp_*`, from earlier poles; `in_ov_*` from OV neurons, where the
model has them) and out-edges (`out_mlp_*`, to later ones), strongest first: `_layer`, `_neuron`, `_pole` name the other pole; `_cos` is the cosine of the earlier pole's write with
the later pole's read direction, in the residual's metric at the later pole's MLP input, and `_push` is
`cos · act_top · ‖w‖ · gain / rms` (`‖w‖` in that metric), how far one of the earlier pole's top firings moves the later
pole's normalized input along its read direction (`rms` the residual's median RMS at the later layer's MLP input; `gain`
the layer scalars and norm scales between the two poles, where the model has them). Positive: the earlier pole's firing
drives the later pole; negative: it pushes against it. Edges rank by |push| among those with |cos| ≥ 5/√d; `−1` and NaN
fill shorter lists. Edges are wiring, not traffic (§12). Each pole also lists its {TOP} strongest head in-edges
(`in_head_*`) and head out-edges per receiving channel (`{{v,q,k}}_out_head_*`), scored as in `heads-edges` below.
{ov_neurons_text(fam, f)}{qk_neurons_text(fam, f)}{experts_text(f)}{heads_text(fam, f)}{tokens_text(f)}{media_text(fam, f)}
## Plain files

Per model folder:

- `docs.parquet`: each activation document's `slice`, its `line` in the slice's file and its length. The slices'
  sources, revisions and row ids are in `data/corpus/act-<slice>.provenance.json` on GitHub: the corpus is not re-hosted
  here.
- `token_counts.pt`: `counts[v]`, how often token `v` occurs in the activation corpora (`by_slice` per slice).
- `causal/causal.pt`: the causal sample (§3), {causal}, 32 random per layer and named ones. Per neuron and
  pole: `steer` `[neuron, pole, dose, vocab]`, the mean change in log-probs over positions 16-63 of 16 64-token DCLM
  contexts (`contexts`) when the write is added there at 1× and 4× `alpha` (the pole's `act_top`); `ablate_pos` and
  `ablate_win`, clean − ablated log-probs with the neuron zeroed at its peak in its first 8 top documents, at that
  position and summed over the next 8; `top_doc` (rows of `docs.parquet`) and `top_pos`, where each of those ablations
  was made (−1 where the pole never fired); `dlogp_next`, the next token's change per document; `fired`, the activation
  there. Every input is in the file, so it can be re-measured from it alone. bf16; weak effects differ by device (§3).{media_files}
{particulars_catalog(fam, f)}
## Loading

```python
import pandas as pd

base = "hf://datasets/{dset}/{x['dir']}"
reads = pd.read_parquet(f"{{base}}/mlp_neurons/reads/L{mid:02d}.parquet")
reads.query("neuron == 0 and pole == 1")[["write_R_str", "read_R_str", "read_S_str"]]
heads = pd.read_parquet(f"{{base}}/heads/reads.parquet").merge(pd.read_parquet(f"{{base}}/heads/acts.parquet"))
heads.query("layer == {mid} and head == 0")[["ov_R_str", "qk_S_str", "duplicate", "contexts"]]{ov_load}{media_load}
```

## Limits

- One family; the text lenses are fitted on English-heavy web text{', the media lenses on COCO photos and ESC-50 sounds' if media else ''}.
- Activation statistics come from bf16 passes over documents of up to 256 tokens; top firings are one per document.
- The tests are token-level, over at most 64 firings per unit and 64 exact drivers per pole. A read can be right about a
  concept that shows in no single token (§8).
- Heads are read through their circuits one token at a time: a head whose role depends on the query's context, or on
  position alone, is read only through `acts`.{limits_media}{limits_ov}

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The catalog is derived from the models above (Apache 2.0). Its
`contexts` quote short excerpts of the activation corpora, which keep their own terms:
[DCLM](https://huggingface.co/datasets/HuggingFaceFW/dclm_100BT-shuffled) (CC BY 4.0),
[FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (ODC-By 1.0),
[codeparrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) (code from public GitHub repositories,
under their licenses) and [UltraChat-200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (MIT).{media_lic}
{CREDIT}, {date}. [Matthew Khoriaty](https://www.lesswrong.com/users/matthew-khoriaty) suggested the orthogonal write
read.
"""


def stub_card(dataset: bool, date: str) -> str:
    """The card for a 2.x repo's name once the release has moved each family to its own repos: where each family is."""
    rows = []
    for fam in FAMILIES:
        ms = [name(m) for m in family_facts(fam)]
        if not ms:  # not released yet
            continue
        rows.append(f"| {TITLE[fam]} | {listing(ms)} | {repo_link(public(fam)[dataset], dataset)} |")
    what = ("the catalog of every MLP neuron and attention head" if dataset else "the R-lens and S-lens")
    example = ("`hf://datasets/stdlogits/neuron-lens/qwen3-8b/neurons/reads/L18.parquet` is now "
               "`hf://datasets/stdlogits/neuron-lens-qwen3/qwen3-8b/mlp_neurons/reads/L18.parquet`." if dataset else
               "`qwen3-8b/r-lens/lens.pt` of `stdlogits/rs-lenses` is now `qwen3-8b/r-lens/lens.pt` of "
               "`stdlogits/rs-lenses-qwen3`.")
    return f"""---
license: {'cc-by-4.0' if dataset else 'mit'}
---

# {'neuron-lens' if dataset else 'rs-lenses'} has moved

This repo held {what} of several model families. Each family now has its own {'dataset' if dataset else 'repo'}, with
a card covering its models:

| family | models | {'catalog' if dataset else 'lenses'} |
|---|---|---|
""" + "\n".join(rows) + f"""

A model's folder keeps its name{' (its MLP neurons\' tables moved to `mlp_neurons/`)' if dataset else ' and layout'}: {example} The R-lens of
these releases ends at the penultimate layer, where the one this repo held ran through the whole model (findings §30).
The 2.x release is no longer hosted.

Code, methods and findings are on [GitHub](https://github.com/stdlogits/neuron-lens). {CREDIT}, {date}.
"""


# ---------------------------------------------------------------- the release

def upload_tables(model: str, tables: list[str], branch: str | None = None) -> None:
    """``tables`` of the model's catalog, as they are, to its dataset (``homes``; ``branch`` overrides the home's). A
    table is its ``mlp_neurons/<t>/``, ``ov_neurons/<t>/``, ``qk_neurons/<t>/`` shards, ``heads/<t>.parquet``,
    ``experts/<t>.parquet``, ``tokens/<t>.parquet`` and ``mlp_neurons/<t>_optimised.parquet``, whichever exist; ``docs`` is ``docs.parquet``, ``media``
    the media documents, ``tokens`` the token tables; ``files`` the plain files (the documents, ``token_counts.pt``, the
    causal sample, the media documents); ``all`` every table and file the model has here (files already up are not
    sent again)."""
    stem, api = arch.stem(model), HfApi()
    _, dataset, home = homes(model)
    branch = branch or home
    api.create_repo(dataset, repo_type="dataset", private=True, exist_ok=True)
    if branch:
        api.create_branch(dataset, repo_type="dataset", branch=branch, exist_ok=True)
    named = {"docs": ["docs.parquet"], "media": ["media/*_docs.parquet"], "tokens": ["tokens/*.parquet"], "all": ["**/*.parquet"]}
    if "files" in tables or "all" in tables:
        plain = [(src, dest) for src, dest in catalog_files(model) if not dest.endswith(".parquet") or dest.startswith("media/")
                 or dest == "docs.parquet"]
        api.create_commit(dataset, repo_type="dataset", revision=branch, commit_message=f"{stem}: files",
                          operations=[CommitOperationAdd(f"{stem}/{dest}", src) for src, dest in plain])
    if rest := [t for t in tables if t != "files"]:
        pats = [p for t in rest for p in named.get(t, [f"mlp_neurons/{t}/L*.parquet", f"ov_neurons/{t}/L*.parquet",
                                                       f"qk_neurons/{t}/L*.parquet", f"k_neurons/{t}/L*.parquet",
                                                       f"q_neurons/{t}/L*.parquet", f"heads/{t}.parquet",
                                                       f"experts/{t}.parquet", f"mlp_neurons/{t}_optimised.parquet",
                                                       *(["experts/shared.parquet"] if t == "reads" else [])])]
        api.upload_folder(repo_id=dataset, repo_type="dataset", revision=branch, folder_path=catalog_dir(model), path_in_repo=stem,
                          allow_patterns=pats, commit_message=f"{stem}: {', '.join(rest)}")
    print(f"{time.strftime('%H:%M:%S')} {stem}: {', '.join(tables)} on {dataset}@{branch or 'main'}", flush=True)


def upload_lenses(model: str, sides: tuple[str, ...]) -> None:
    """The model's 3.0 lens files to its lens repo (``homes``): the R-lens of record from its penultimate fit here,
    the S-lens and the scale from their fits here or as released (``write_lenses``, ``write_scale``); what the card says
    about them goes into the model's release record."""
    stem, api = arch.stem(model), HfApi()
    repo, _, branch = homes(model)
    out = DATA / "release" / "upload" / stem
    shutil.rmtree(out, ignore_errors=True)
    facts = write_lenses(model, out, sides=tuple(s for s in sides if s in ("r", "s")))
    scale = write_scale(model, out) if "scale" in sides else None
    has_kq = write_kq_basis(model, out) if "kq" in sides else False
    has_ov = write_ov_basis(model, out) if "kq" in sides or "ov" in sides else False
    api.create_repo(repo, private=True, exist_ok=True)
    if branch:
        api.create_branch(repo, branch=branch, exist_ok=True)
    pats = ([f"{stem}/r-lens/**", f"{stem}/*/r-lens/**"] if "r" in sides else []) + \
           ([f"{stem}/s-lens/**", f"{stem}/*/s-lens/**"] if "s" in sides else []) + \
           ([f"{stem}/scale.pt"] if "scale" in sides else []) + \
           ([f"{stem}/kq-basis.pt"] if has_kq else []) + \
           ([f"{stem}/ov-basis.pt"] if has_ov else [])
    api.upload_folder(repo_id=repo, folder_path=out.parent, revision=branch, allow_patterns=pats,
                      commit_message=f"{stem}: {', '.join(sides)} (3.0)")
    shutil.rmtree(out, ignore_errors=True)
    record(model, lenses=facts, scale=scale)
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
    for repo, kind in zip(arch.homes(model)[:2], ("model", "dataset")):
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
    ap.add_argument("--lenses", default=None, help="only these lens files (r, s, scale), to the model's home, without the cards")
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
        upload_lenses(MODEL, tuple(args.lenses.split(",")))
        return
    if args.stubs:
        release_stubs(args.dry_run)
        return
    parts = set(filter(None, args.parts.split(",")))
    if parts - set(PARTS):
        raise ValueError(f"unknown parts: {parts - set(PARTS)}")
    if args.from_branch and parts & {"r", "s", "scale", "kq"}:
        raise ValueError("--from-branch copies whole folders: --parts lenses, catalog or both")
    fam, stem = arch.family(MODEL), arch.stem(MODEL)
    if MODEL not in FAMILY_MODELS[fam]:
        raise ValueError(f"{MODEL} is not among {fam}'s models (FAMILY_MODELS)")
    lens_repo, dataset, home = homes(MODEL)
    branch = args.branch or home
    api = HfApi()

    # The model's lens files, then the catalog's, staged as the repos lay them out.
    lens_root, data_root = DATA / "release" / fam / "lenses", DATA / "release" / fam / "catalog"
    sides = ("r", "s") if "lenses" in parts else tuple(s for s in ("r", "s") if s in parts)
    lens_files = []
    if not args.from_branch:
        if sides:
            shutil.rmtree(lens_root / stem, ignore_errors=True)
            record(MODEL, lenses=write_lenses(MODEL, lens_root / stem, sides=sides))
        if parts & {"lenses", "scale"}:
            record(MODEL, scale=write_scale(MODEL, lens_root / stem))
        has_kq = write_kq_basis(MODEL, lens_root / stem) if parts & {"lenses", "kq"} else False
        has_ov = write_ov_basis(MODEL, lens_root / stem) if parts & {"lenses", "kq", "ov"} else False
        lens_files = ([f"{stem}/**"] if "lenses" in parts else
                      ([f"{stem}/r-lens/**", f"{stem}/*/r-lens/**"] if "r" in parts else []) +
                      ([f"{stem}/s-lens/**", f"{stem}/*/s-lens/**"] if "s" in parts else []) +
                      ([f"{stem}/scale.pt"] if "scale" in parts else []) +
                      ([f"{stem}/kq-basis.pt"] if has_kq else []) +
                      ([f"{stem}/ov-basis.pt"] if has_ov else []))
    built = []
    if "catalog" in parts:
        if args.from_branch:
            record(MODEL, catalog=catalog_facts(MODEL, f"datasets/{dataset}@{args.from_branch}/{stem}", HfFileSystem()))
        else:
            files = catalog_files(MODEL)
            if not any(rel.startswith("mlp_neurons/") for _, rel in files):
                raise SystemExit(f"{catalog_dir(MODEL)} has no MLP neuron tables, and the release would delete the Hub's: "
                                 "download the model's catalog folder here first, or release a branch with --from-branch")
            shutil.rmtree(data_root / stem, ignore_errors=True)
            for src, rel in files:
                link(src, data_root / stem / rel)
            record(MODEL, catalog=catalog_facts(MODEL, str(data_root / stem), LocalFileSystem(),
                                                causal=data_root / stem / "causal" / "causal.pt"))
            built = [f"{stem}/{rel}" for _, rel in files]
    for m in FAMILY_MODELS[fam] if args.hub_facts else ():  # one model at a time: the Hub rate-limits file reads
        if m == MODEL or (SUMMARY / f"release_{arch.stem(m)}.json").exists():
            hub_facts(m)
    if not parts and not args.hub_facts:
        record(MODEL)  # its geometry, for a model new to the cards
    f = family_facts(fam)
    sent = ({"lenses"} if parts & {"lenses", "r", "s", "scale", "kq"} else set()) | ({"catalog"} if "catalog" in parts else set())
    if sent:  # what this run sends, its home holds once it is done
        f[MODEL]["held"] = f[MODEL].get("held", {}) | dict.fromkeys(sent, True)
    f_lens, f_cat = on_card(f, "lenses"), on_card(f, "catalog")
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
    media = () if fam != "gemma-4" or any("-mlp-neurons-image" in c for m in cat_shown for c, *_ in f[m]["configs"]) \
        else ("the image and sound tables",)
    stale = ["figures/*"] + ([f"{stem}/*", f"{stem}/**"] if built else [])
    if args.dry_run:
        if with_catalog:
            (data_root / "README.md").write_text(to_come(catalog_card(fam, f_cat, "(dry run)", date), f, cat_shown, media + coming))
        print(f"dry run: {fam}'s cards in {lens_root}" + (f" and {data_root}" if with_catalog else " (no catalog on the Hub yet)"))
        if args.from_branch:
            for repo, kind, part in ((lens_repo, "model", "lenses"), (dataset, "dataset", "catalog")):
                if part in parts:
                    copy_branch(repo, kind, stem, args.from_branch, branch, dry_run=True)
        elif built:
            remote_changes(dataset, "dataset", built, stale, data_root, stem, branch)
        return
    for repo, kind in ((lens_repo, "model"), (dataset, "dataset"))[:2 if with_catalog else 1]:
        api.create_repo(repo, repo_type=kind, private=True, exist_ok=True)
        if branch:
            api.create_branch(repo, repo_type=kind, branch=branch, exist_ok=True)
    if args.from_branch and "lenses" in parts:
        copy_branch(lens_repo, "model", stem, args.from_branch, branch, dry_run=False)
    api.upload_folder(repo_id=lens_repo, folder_path=lens_root, revision=branch, allow_patterns=["README.md", "figures/*"] + lens_files,
                      delete_patterns=["figures/*"] + ([f"{stem}/**"] if "lenses" in parts and not args.from_branch else []),
                      commit_message=f"{stem}: {', '.join(sorted(parts & {'lenses', 'r', 's', 'scale'}))}, cards and figures"
                      if lens_files else "Cards and figures")
    lens_rev = api.repo_info(lens_repo, revision=branch).sha[:10]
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
    print(f"{time.strftime('%H:%M:%S')} https://huggingface.co/datasets/{dataset}@{branch or 'main'}", flush=True)


if __name__ == "__main__":
    main()
