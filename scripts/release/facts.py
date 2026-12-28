"""Hugging Face Hub card rendering and family metadata for ``scripts/release/publish.py``."""
import json
import math
import os
import re
import time
from pathlib import Path

from relp.rules import HALF_RULE_BETA
from rslens.transport import SKIP_FIRST, Accumulator

from neuron_lens.models import geometry, plans, registry
from neuron_lens.units import qk as qk_neurons
from neuron_lens.data.catalog import TOP, TYPICAL
from neuron_lens.paths import CORPUS_DIR, FITS, ROOT, SUMMARY

REPO, DATASET, homes = registry.REPO, registry.DATASET, registry.homes  # the 2.x release's names (stubs); each model's home
FAMILIES = ("qwen3", "qwen3.5", "gemma-4", "olmo-3", "olmo-hybrid", "olmicro", "pythia", "daughter", "sprout-1.1")  # registry.FAMILIES in the stub cards' order
QWEN3 = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-4B",
         "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-14B", "Qwen/Qwen3-14B-Base", "Qwen/Qwen3-32B",
         "Qwen/Qwen3-30B-A3B")
PYTHIA = tuple(f"EleutherAI/pythia-{s}" for s in ("14m", "70m", "160m", "410m", "1b", "1.4b", "2.8b", "6.9b", "12b"))
OLMICRO = tuple(f"allenai/olmicro-{s}-base" for s in ("275m", "450m", "810m", "1.4b", "2.7b"))
DAUGHTER = ("Sauers/daughter-eim1",)
SPROUT = (
    "stdlogits/sprout-1.1-btga-bgdn-pico",
    "stdlogits/sprout-1.1-btga-bgdn-nano",
    "stdlogits/sprout-1.1-btga-bgdn-micro",
    "stdlogits/sprout-1.1-tga-micro",
)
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
    "sprout-1.1": SPROUT,
}
# Models still being run whose family is already public: its cards name them as landing until they have a record.
COMING: dict[str, tuple[str, ...]] = {}
# The model whose summaries a card quotes, in order of preference (``pick``): the family's model read in most depth.
LEAD = {"qwen3": ("Qwen/Qwen3-8B",), "qwen3.5": ("Qwen/Qwen3.5-2B",), "gemma-4": ("google/gemma-4-12B-it", "google/gemma-4-12B"),
        "olmo-3": ("allenai/Olmo-3-1025-7B",), "olmo-hybrid": ("allenai/Olmo-Hybrid-7B",),
        "olmicro": ("allenai/olmicro-2.7b-base", "allenai/olmicro-1.4b-base"),
        "pythia": ("EleutherAI/pythia-6.9b", "EleutherAI/pythia-2.8b"),
        "daughter": DAUGHTER,
        "sprout-1.1": (
            "stdlogits/sprout-1.1-btga-bgdn-micro",
            "stdlogits/sprout-1.1-btga-bgdn-nano",
            "stdlogits/sprout-1.1-btga-bgdn-pico",
            "stdlogits/sprout-1.1-tga-micro",
        )}
TITLE = {"qwen3": "Qwen3", "qwen3.5": "Qwen3.5", "gemma-4": "Gemma 4 12B", "olmo-3": "OLMo 3 7B", "olmo-hybrid": "Olmo Hybrid 7B",
         "olmicro": "Olmicro", "pythia": "Pythia", "daughter": "Daughter (EIM1)", "sprout-1.1": "Sprout 1.1"}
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
                     "(2 layers, 2 shifted-key attention heads and 128 ReLU neurons a layer, frozen 128-feature descriptors, and an output copy head)",
         "sprout-1.1": "Standard Logits' Sprout 1.1 suite — 16-layer Block Attention Residual (BAR) hybrids built for "
                       "interpretability so that every mixer channel is a natural privileged neuron (no ICA bases "
                       "needed): `btga-bgdn-{pico,nano,micro}` (266M–903M) split Q and K with bilinear `B_h` into "
                       "natural OV, K, and Q neurons on all 16 layers, while `tga-micro` (898M) has natural OV and "
                       "fused QK neurons on all 16 layers (12 GDN + 4 plain TGA)"}
ACTIVATION = {"qwen3": "SiLU", "qwen3.5": "SiLU", "gemma-4": "GELU-tanh", "olmo-3": "SiLU", "olmo-hybrid": "SiLU",
              "olmicro": "SiLU", "pythia": "GELU", "daughter": "ReLU", "sprout-1.1": "SiLU"}
MODEL_LICENSE: dict[str, str | None] = {
    "qwen3": "Apache 2.0",
    "qwen3.5": "Apache 2.0",
    "gemma-4": "Apache 2.0",
    "olmo-3": "Apache 2.0",
    "olmo-hybrid": "Apache 2.0",
    "olmicro": "Apache 2.0",
    "pythia": "Apache 2.0",
    "sprout-1.1": "MIT",
    "daughter": None,
}
LABELLER = {"daughter": "Gemini 4 Neon"}


def model_license_note(fam: str) -> str:
    """Parenthetical upstream model license clause for family cards."""
    lic = MODEL_LICENSE.get(fam, "Apache 2.0")
    return f"({lic})" if lic else "(the upstream model page states no license)"


def labeller(fam: str) -> str:
    return LABELLER.get(fam, "Claude Haiku 5.5")
DELTANET = ("qwen3.5", "olmo-hybrid", "olmicro", "sprout-1.1")  # Gated DeltaNet hybrids: their gated mixers' channels are OV neurons
PARTS = ("lenses", "r", "s", "cov", "kq", "ov", "catalog")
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
TOP_TABLES = {
    "units": "unified lightweight catalog index across all sites in viewer-first column order (primary key, depth band, labels, depth-plan and top-8 previews, activity scalars with split next_mode/src_mode, silent flags, folded lineage parent_unit/parent_status/child_unit/child_status, and graph degrees/hubness with hub_ctx_out covering context_driven + context_through + context_feed)",
    "graph": "unified inter-unit circuit graph coalesced into graph/L*.parquet (sorted by dst_site, mechanism, dst_layer, dst_unit, dst_pole, channel, rank_in, rank_out; tf32-in-fp32 value/aux; weight edges, bilinear M pairings, in-context RelP drivers, K/Q/QK → OV read-through and feeds, K↔Q matches, and co-firing lift)",
    "layers": "per-layer geometry, basis kinds, reading plans, silent floors, residual RMS scales and BAR routing statistics",
    "docs": "activation corpus document index (slice, line, token length)",
}
TABLES = {"mlp_neurons": {"acts": "every pole's activation statistics and top firings",
                          "drivers": "every pole's 64 token drivers in real contexts",
                          "reads": "every pole's weight-only reads through both lenses",
                          "labels": "every pole's labels, by Claude Haiku 5.5",
                          "firings": "what the residual holds, what the MLP layer writes, what the model predicts, and aggregate RelP source shares (embedding, heads, MLPs, constant) at every pole's top firings",
                          "copy_reads": "Daughter's copy-head R-lens readouts (copy_gate, copy_lag, pointer copy_target/copy_after, full log P) and 128-feature descriptor readouts",
                          "lineage": "every pole's parent in the model it was pruned from, or its child in the model pruned from it",
                          "image": "every pole's image read and write, the images that drive it, and its cross-modal ranks",
                          "audio": "every pole's audio read and write, the sounds that drive it, and its cross-modal ranks"},
          "ov_neurons": {"acts": "every OV neuron pole's activation statistics, gate and top firings",
                         "drivers": "every OV neuron pole's 64 token drivers in real contexts",
                         "reads": "every OV neuron pole's value, gate and write read through both lenses",
                         "firings": "what the residual holds, what the attention layer writes, what the model predicts, aggregate RelP source shares, and looked-at positions and contexts at every OV neuron pole's top firings",
                         "labels": "every OV neuron pole's labels, by Claude Haiku 5.5",
                         "copy_reads": "Daughter's copy-head R-lens readouts (copy_gate, copy_lag, pointer copy_target/copy_after, full log P) and 128-feature descriptor readouts per synthetic OV neuron",
                         "lineage": "every OV neuron pole's counterpart, the same-index pole, in the model it was pruned from or pruned to"},
          "qk_neurons": {"acts": "every QK neuron pole's key and query activation statistics and top firings (long format: side='k' and 'q' rows)",
                         "drivers": "every QK neuron pole's 64 token drivers of its key and of its query in real contexts (long format: side='k' and 'q' rows)",
                         "reads": "every QK neuron pole's key and query rows read through both lenses (long format: side='k' and 'q' rows)",
                         "firings": "long-format (side='k'|'q') firing reads (residual, slot write, model prediction), aggregate RelP source shares, card writes (card_write_R_*), and query top-writer positions and contexts at every QK neuron pole's top firings",
                         "labels": "every QK neuron pole's labels (one row per slot pole), by Claude Haiku 5.5",
                         "lineage": "every QK neuron pole's counterpart, the same-index pole (one row per slot pole), in the model it was pruned from or pruned to"},
          "k_neurons": {"acts": "every K neuron pole's activation statistics and top firings",
                        "drivers": "every K neuron pole's 64 token drivers in real contexts",
                        "reads": "every K neuron pole's key row read through both lenses, basis stats and β",
                        "firings": "what the residual holds, what the key writes through W_O, what the model predicts, aggregate RelP source shares, and matched query positions and contexts at every K neuron pole's top firings",
                        "labels": "every K neuron pole's labels, by Claude Haiku 5.5"},
          "q_neurons": {"acts": "every Q neuron pole's activation statistics and top firings",
                        "drivers": "every Q neuron pole's 64 token drivers in real contexts",
                        "reads": "every Q neuron pole's query row read through both lenses and basis stats",
                        "firings": "what the residual holds, what the query writes through W_O, what the model predicts, aggregate RelP source shares, and matched key positions and contexts at every Q neuron pole's top firings",
                        "labels": "every Q neuron pole's labels, by Claude Haiku 5.5"},
          "heads": {"acts": "every head's output statistics, top firings and attention patterns",
                    "drivers": "every head's 64 token drivers, as query and as key",
                    "reads": "every head's OV and QK circuits read per token",
                    "labels": "every head's labels, by Claude Haiku 5.5",
                    "firings": "what the residual holds at the query and attended positions, what the whole attention layer writes, what the model predicts, and aggregate RelP source shares (value, query, key) at every head's top firings",
                    "copy_reads": "Daughter's copy-head R-lens (copy_gate, copy_lag) and 128-feature descriptor write readouts per head",
                    "image": "every head in image contexts",
                    "audio": "every head in audio contexts"},
          "experts": {"acts": "every expert's routing and output statistics and top firings",
                      "drivers": "every expert's 64 token drivers, of its output and of its routing",
                      "reads": "every expert's router row and mean map read through both lenses",
                      "labels": "every expert's labels, by Claude Haiku 5.5",
                      "firings": "what the residual holds, what the MLP layer and the expert write (write_R/write_S), what the model predicts, and aggregate RelP source shares (output, router) at every expert's top firings",
                      "shared": "the shared expert's gate row, a row per layer"},
          "descriptors": {"features": "Daughter's 128 frozen semantic, grammatical and Mandarin phonological descriptor features with top reading and writing MLP neurons"},
          "tokens": {"reads": "every kept token's embedding and unembedding rows read end to end",
                     "units": "inverted token → units index partitioned per (token, role, site, rank) with token_str across 5 roles (write_R, write_R_z, read_S, read_R_z, drivers; default top_k = 32 per site; head/expert ov_R mapped to write_R_z)",
                     "glosses": "English poetic glosses and Mandarin pinyin for all 384 characters of Daughter's vocabulary"}}
OPTIMISED = {"image": "the patch that most raises each of the best-labelled poles",
             "audio": "the 40 ms of sound that most raises each of the best-labelled poles"}
RULES = {"ln_rule": "decoder-layer norms' rsqrt held constant (a LayerNorm keeps its centring)", "identity_rule": "act(g) as (act(g)/g)·dg",
         "half_rule": HALF_RULE_BETA, "qk_norms": "true derivative", "attention": "true derivative",
         "gated_attention_gate": "true product rule; gate reads the input norm's true derivative",
         "deltanet_o_norm": "true derivative; norm(o)·silu(z) uses β_o=0.5, β_z=1.0",
         "scores_norm": "un-normed mixing/routing controls (q/k without q/k norms, gated-attention gate, DeltaNet a/b, MoE router and shared gate) read their input norm's true derivative, feature paths the LN rule"}
SECTIONS = {"gemma-4": "§3, §7, §8, §10, §15, §16, §29", "qwen3.5": "§3, §7, §8, §10, §29, §31"}  # the which-lens list's sources
CREDIT = "By [@_a9lim](https://x.com/_a9lim) and [@treetowntree](https://x.com/treetowntree)"


def provenance(
    meta: dict, acc: Accumulator | dict, target: str, *, split_half: list[float] | None = None, **extra
) -> dict | None:
    """A lens file's record of its fit, or ``None`` for a corpus with no provenance record (the media
    lenses: their documents are COCO's and ESC-50's first rows, ``neuron_lens.data.media``)."""
    path = CORPUS_DIR / meta["corpus"].replace(".jsonl", ".provenance.json")
    if not path.exists():
        return None
    corpus = json.loads(path.read_text())
    n_docs = [int(x) for x in (acc["n_docs"] if isinstance(acc, dict) else acc.n_docs)]
    weights = [float(w) for w in (acc["weights"] if isinstance(acc, dict) else acc.weights)]
    sh = split_half if split_half is not None else acc.split_half(target)
    weighted = weights != [float(n) for n in n_docs]
    fam = registry.family(meta["model"])
    rules = dict(RULES)
    if fam == "sprout-1.1":
        rules |= {
            "deltanet_o_norm": "true derivative; norm(o)·sigmoid(g) uses true product rule; g_proj reads input norm's true derivative",
            "bar_routers": "true derivative (key RMSNorm and softmax over BAR cells)",
            "qk_silu": "act(x) as (act(x)/x)·dx on Q and K before norms",
            "bilinear_qk": "true derivative through per-head bilinear B_h (bTGA/bGDN)",
            "scores_norm": "un-normed mixing/routing controls (attn_gate, DeltaNet a/b, g_proj) read their input norm's true derivative, feature paths the LN rule",
        }
    config = {"estimator": "relp", "rules": rules, "lens": meta["lens"], "target": target,
              "positions": f"summed over offsets, seeded at positions [{SKIP_FIRST}, T-1)",
              "documents": "weighted by valid positions (per-position means)" if weighted else "equal weight (per-document means)",
              **({"seq_lens": meta["seq_lens"]} if meta.get("seq_lens") else {}),
              "fit_dtype": meta["dtype"],
              "code": "rslens (rslens/transport.py)"}
    dataset_id = f"{corpus['repo']}@{corpus['revision']}" if "repo" in corpus else f"{corpus.get('model', meta['model'])}@generated"
    rows = corpus.get("rows", [0, corpus.get("n", sum(n_docs))])
    return {"model_id": meta["model"], "dataset_id": dataset_id,
            "rows": rows, "rows_sha256": meta["rows_sha256"], "n_prompts": sum(n_docs),
            "t_max": meta["seq_len"], **({"seq_lens": meta["seq_lens"]} if meta.get("seq_lens") else {}),
            "skip_first": SKIP_FIRST, "config_json": json.dumps(config),
            "split_half": [round(x, 4) for x in sh], "date": time.strftime("%Y-%m-%d"),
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


# ---------------------------------------------------------------- the cards: helpers

def name(m: str) -> str:
    return m.split("/")[-1]


def model_link(m: str) -> str:
    if registry.is_sprout(m):
        from sprout.hf import SPROUT_VARIANTS

        spec = SPROUT_VARIANTS.get(m, {})
        sub = str(spec.get("filename", "")).split("/")[0] or registry.stem(m)
        return f"[`{name(m)}`](https://huggingface.co/stdlogits/sprout-1.1/tree/main/{sub})"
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
    return {m: json.loads(p.read_text()) for m in FAMILY_MODELS[fam] if (p := SUMMARY / f"release_{registry.stem(m)}.json").exists()}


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
             if m in f and (p := SUMMARY / f"{kind}_{registry.stem(m)}.json").exists()]
    if kind == "causal_lens":
        found.sort(key=lambda mj: steer_whole(*mj))  # stable: the lead first among equals
    return found[0] if found else (None, None)


def split_name(stem: str) -> str:
    """HF dataset split name for a model stem (matches ``[a-zA-Z0-9_]+``)."""
    return re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_")


def table_config_name(config: str, stem: str | None = None) -> str:
    """Canonical kebab-case table config name (stripping any legacy ``<stem>-`` prefix when ``stem`` is given)."""
    c = config.replace("_", "-")
    if stem:
        prefix = f"{stem.replace('_', '-')}-"
        if c.startswith(prefix):
            return c[len(prefix):]
    return c


def labelled(x: dict) -> list[str]:
    """The folders (MLP neurons, OV neurons, QK neurons, heads, experts) the model's catalog has labels for, from its
    record's configs."""
    names = {table_config_name(c, x.get("dir")) for c, *_ in x.get("configs", [])}
    return [s for s in ("mlp_neurons", "ov_neurons", "qk_neurons", "k_neurons", "q_neurons", "heads", "experts")
            if f"{s.replace('_', '-')}-labels" in names]


def media_tables(f: dict) -> bool:
    """Whether a catalog among ``f``'s holds Gemma 4's image and sound tables (``scripts/pipeline/media/tables.py``)."""
    return any(table_config_name(c, x.get("dir")) == "mlp-neurons-image"
               for x in f.values() for c, *_ in x.get("configs", []))


def media_split(f: dict, part: str) -> tuple[list[str], list[str]]:
    """Gemma 4's models whose home holds media ``part`` (``lenses``: image lens facts in the record; ``catalog``: image
    tables among its configs), and those whose home doesn't."""
    has = ((lambda x: bool(x.get("lenses", {}).get("image"))) if part == "lenses" else
           (lambda x: any(table_config_name(c, x.get("dir")) == "mlp-neurons-image" for c, *_ in x.get("configs", []))))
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
    want = table_config_name(config)
    stem = x.get("dir")
    return next((rows for c, _, _, rows in x.get("configs", []) if table_config_name(c, stem) == want), None)


def whole_r(t: dict, layers: int, model: str | None = None) -> bool:
    """A record of the R-lens through the whole model (fitted before the penultimate R-lens, §30): its target the last
    layer's output, or not recorded. Returns False for BAR and Daughter models, whose R-lens of record ends at the
    final readout by design."""
    if model is not None and (registry.is_bar(model) or registry.is_daughter(model)):
        return False
    return "R" in t and t.get("R_target") != layers - 2 and not t.get("R_carried")


def band_label(model: str) -> dict:
    """A summary's band keys (``L0-3``) as a card names them: the role the model's reading plan gives it, and its layers."""
    return {f"L{lo}-{hi}": (f"{r} L{lo}-L{hi}" if r in plans.ROLES else f"L{lo}-L{hi}")
            for r, (lo, hi) in plans.depth_bands(model).items()}


def band_table(bands: dict, cols: dict, model: str) -> str:
    """A markdown table of band shares from a summary: ``cols`` maps keys to headers."""
    n = registry.text_config(model).num_hidden_layers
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
    if registry.is_bar(model) or registry.is_daughter(model):
        return False
    steer, layers = j["targets"]["steer 1x"], registry.text_config(model).num_hidden_layers
    key = "record" if "record" in steer else next(k for k in steer if k not in ("logit", "J"))
    if key in j.get("ends", {}):
        return j["ends"][key] != layers - 2
    path = SUMMARY / f"release_{registry.stem(model)}.json"
    lens = json.loads(path.read_text()).get("lenses", {}).get("text", {}) if path.exists() else {}
    return key != "record" or whole_r(lens, layers, model)


def steer_edge(model: str) -> str:
    """The first layer from which the R-lens read of a write predicts steering at a median r of 0.35 or more (§3's
    protocol), or a dash without a steering check."""
    path = SUMMARY / f"causal_lens_{registry.stem(model)}.json"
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
    for role, (lo, hi) in plans.depth_bands(m).items():
        xs = [x for x in r[lo:hi + 1] if x == x]
        if xs:
            by.append(f"{spread(xs)} at L{lo}-L{hi}" + (f" ({role})" if role in plans.ROLES else ""))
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
    """The model's reading plan (``plans.PLANS``, §8) in words, or nothing for a model without one."""
    p = plans.plan(m)
    if p is None:
        return ""
    if p.s_last >= p.layers - 1:
        inp = f"the input read is `{p.s_read}` at every depth"
    elif p.s_last >= 0:
        inp = (f"the input read is `{p.s_read}` through L{p.s_last}, then `read_R`"
               f", which often names an associated concept through L{p.assoc_last}")
    else:
        inp = f"the input read is `read_R` at every depth, which often names an associated concept through L{p.assoc_last}"
    write = ("the write read is `write_R` at every depth" + (f", which steering follows less closely before L{p.write_edge}"
                                                             if p.write_edge else "") + f"; from L{p.late} writes often name the next word")
    gated = any(lay.gated for lay in geometry.layout(m))
    if gated:
        a = p.s_last if p.ov_s_last is None else p.ov_s_last
        write += ("; an OV neuron's value and gate are read through the S-lens at every depth" if a >= p.layers - 1 else
                  f"; an OV neuron's value and gate are read through the S-lens through L{a} and the R-lens after, "
                  f"the value's S read beside its R read from L{max(p.late, a + 1)}")
    if gated:
        heads = ("a head's weight reads average its gate out and name what it does at its firings barely above chance "
                 "(findings §31), so its labels rest on its contexts, drivers and attention scores")
    else:
        head_ov = ("a head's output reads with `ov_R` at every depth"
                   if p.heads_early_read == "ov_R" else
                   f"a head's output reads with `{p.heads_early_read}` through L{p.heads_early} and `ov_R` after")
        heads = f"{head_ov}, and from L{p.heads_late} its query reads what its position is about to say (`qk_self_R`)"
    return f"{inp}; {write}; {heads}"


def plans_text(f: dict) -> str:
    """Every reading plan the family's models have, a base under its post-trained model's."""
    out, seen = [], {}
    for m in f:
        p = plans.plan(m)
        if p is not None:
            seen.setdefault(p, []).append(name(m))
    for p, ms in seen.items():
        m = next(x for x in f if name(x) == ms[0])
        out.append(f"- **{listing(ms)}:** {plan_text(m)}.")
    return "\n".join(out)


def head_reads_text(m: str, j: dict) -> str:
    """A model's head reads' checks, from ``scripts/pipeline/reads.py``'s summary, at its first and last bands."""
    n = registry.text_config(m).num_hidden_layers
    b = {k: v for k, v in j["bands"].items() if k != f"L0-{n - 1}"}
    first, last = list(b)[0], list(b)[-1]
    lab = band_label(m)
    lf, ll = lab.get(first, first), lab.get(last, last)
    auroc = j.get("qk_self_S_auroc", float("nan"))
    dup = (f"For {name(m)}, `qk_self_S_med` finds duplicate-token heads at AUROC {auroc:.2f}. "
           if math.isfinite(auroc) else f"For {name(m)}, ")
    return (f"{dup}`qk_S` agrees with "
            f"the attention tokens receive in context (`qk_ctx_rho` past +0.2) for {pct(b[first]['ctx'][2])} of "
            f"{lf}'s heads (another head's read: {pct(b[first]['ctx'][3])}) and {pct(b[last]['ctx'][2])} "
            f"of {ll}'s ({pct(b[last]['ctx'][3])}); {pct(b[last]['align'][2])} of {ll}'s heads "
            f"attend to what they copy (`qk_ov_rho` past +0.2; another head's OV read: {pct(b[last]['align'][3])}).")


def seek_text(m: str, q: dict) -> str:
    """``qk_self_R`` against attention in context, from ``checks/head_seek.py``'s summary, at the model's last band."""
    n = registry.text_config(m).num_hidden_layers
    qb = {k: v for k, v in q["bands"].items() if k != f"L1-{n - 1}"}
    qm = list(qb)[-1]
    qs = q["late"]["seek and suppress"]
    return (f"A head's median `qk_self_R` (`qk_self_R_med`) tracks how much it attends, in context, to earlier copies of the token its position "
            f"is about to say (the R-lens top-1 at its input; `checks/head_seek.py`, §10): Spearman "
            f"{qb[qm]['rho_seek']['RS']:+.2f} across {name(m)}'s heads at {band_label(m).get(qm, qm)} (another head's read "
            f"{qb[qm]['rho_seek_control']:+.2f}, `qk_self_S_med` {qb[qm]['rho_seek']['SS']:+.2f}), and it finds the "
            f"{qs['heads']} heads there that seek and lower that token's logit, copy suppression, at AUROC {qs['RS']:.2f}.")


def label_check_text(models: list[str], side: str = "mlp") -> str:
    """The card's table of the pole labels' blind check (``checks/relabel_check.py --poles all``, and ``--side ov`` for
    OV neurons), for the models it ran on."""
    rows, n = [], set()
    for m in dict.fromkeys(models):
        path = SUMMARY / f"label_check_{'ov_' * (side == 'ov')}{registry.stem(m)}.json"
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
        bands = " / ".join(f"{x['new_by_band'][r][0]:.2f}" if r in x["new_by_band"] else "–" for r in plans.ROLES)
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


