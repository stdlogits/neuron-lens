"""Hub dataset-card (neuron-lens-<family>) and stub-card rendering."""
from neuron_lens.models import geometry, plans, registry
from scripts.release.facts import *  # noqa: F401,F403
from scripts.release.lens_card import other_families  # noqa: F401


def _qk_poles(m: str, x: dict) -> int | None:
    """Slot pole count for QK neurons (v4.0 long-format 4f acts rows; pre-4.0 wide-format 2f)."""
    rows = config_rows(x, "qk-neurons-acts")
    if not rows:
        return None
    return rows // 2 if x.get("format_version") == "4.0" else rows


def _config_order() -> list[str]:
    """Canonical ordering of HF viewer table configs (B5: config = table, split = model)."""
    order = ["units", "graph", "layers", "docs", "tokens-reads", "tokens-units", "tokens-glosses"]
    for side, tables in TABLES.items():
        if side == "tokens":
            continue
        s_kebab = side.replace("_", "-")
        for t in tables:
            order.append(f"{s_kebab}-{t.replace('_', '-')}")
        if side == "mlp_neurons":
            for m in OPTIMISED:
                order.append(f"mlp-neurons-{m.replace('_', '-')}-optimised")
    for m in MEDIA:
        order.append(f"media-{m.replace('_', '-')}-docs")
    return order


def _model_table_paths(x: dict) -> list[tuple[str, str]]:
    """Return deduplicated ``(canonical_config, glob)`` entries for one model release record."""
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    stem = x.get("dir")
    for c, glob, *_ in x.get("configs", []):
        cfg = table_config_name(c, stem)
        if cfg not in seen:
            seen.add(cfg)
            out.append((cfg, glob))
    return out


def b5_configs_yaml(fam: str, cat: dict) -> str:
    """Render B5 HF YAML frontmatter ``configs:`` with ``config = table`` and ``split = model``,
    LEAD model first, ``default: true`` on ``units``."""
    ordered_models = [m for m in dict.fromkeys((*LEAD[fam], *cat)) if m in cat]
    with_tables = [m for m in ordered_models if _model_table_paths(cat[m])]
    v4_models = [m for m in with_tables if cat[m].get("format_version") == "4.0"]
    pre4_models = [m for m in with_tables if cat[m].get("format_version") != "4.0"]
    if v4_models and pre4_models:
        raise ValueError(
            f"{fam} mixes format v4.0 catalog records ({', '.join(name(m) for m in v4_models)}) with "
            f"pre-4.0 records ({', '.join(name(m) for m in pre4_models)}); B5 YAML configs require uniform "
            "schemas per table across splits. Refresh or release all family models to v4.0."
        )
    grouped: dict[str, list[tuple[str, str]]] = {}
    for m in ordered_models:
        x = cat[m]
        sp = split_name(x["dir"])
        for cfg, glob in _model_table_paths(x):
            grouped.setdefault(cfg, []).append((sp, glob))

    canonical = _config_order()
    ordered_cfgs = [c for c in canonical if c in grouped] + [c for c in grouped if c not in canonical]
    if not ordered_cfgs:
        return ""

    default_cfg = "units" if "units" in grouped else ordered_cfgs[0]
    lines = []
    for cfg in ordered_cfgs:
        lines.append(f"- config_name: {cfg}")
        if cfg == default_cfg:
            lines.append("  default: true")
        lines.append("  data_files:")
        for sp, path in grouped[cfg]:
            lines.append(f"  - split: {sp}")
            lines.append(f'    path: "{path}"')
    return "\n".join(lines)


def catalog_models_table(fam: str, f: dict) -> str:
    unit_cols = [
        ("OV neuron poles", lambda m, x: config_rows(x, "ov-neurons-acts")),
        ("QK neuron poles", _qk_poles),
        ("K/Q neuron poles", lambda m, x: (config_rows(x, "k-neurons-acts") or 0) + (config_rows(x, "q-neurons-acts") or 0) or None),
    ]
    unit_cols = [(label, fn) for label, fn in unit_cols
                 if (fam in DELTANET and label != "K/Q neuron poles") or any(fn(m, x) for m, x in f.items() if "configs" in x)]
    head = ("| model | folder / split | MLP neurons | MLP neuron poles | heads |"
            + "".join(f" {label} |" for label, _ in unit_cols)
            + " kept tokens | labels | R-lens reads writes from |")
    rows = [head, "|" + "---|" * (head.count("|") - 1)]
    for m, x in f.items():
        if "configs" not in x:
            continue
        L = x["layers"]
        if "experts" in x:
            shared = x["mlp_neurons"] - x["experts"] * x["expert_width"]
            neurons = (f"{L} × ({x['experts']} × {x['expert_width']:,} + {shared:,})"
                       if shared > 0 else f"{L} × {x['experts']} × {x['expert_width']:,}")
        else:
            neurons = f"{L} × {x['mlp_neurons']:,}"
        poles = geometry.n_poles(m) * L * x["mlp_neurons"]
        heads = f"{x['total_heads']:,}" if "total_heads" in x else f"{L} × {x['heads']}"
        lab = ", ".join(labelled(x)) or "–"
        rows.append(f"| {model_link(m)} | `{x['dir']}/` (`{split_name(x['dir'])}`) | {neurons} | {poles:,} | {heads} |"
                    + "".join(f" {c:,} |" if (c := fn(m, x)) else " – |" for _, fn in unit_cols)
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
            "| `firings` | firing-averaged lens reads (residual, MLP write, prediction) and aggregate RelP source shares (embedding, heads, MLPs, constant) | the same at the head's query and attended positions, plus aggregate value/query/key source shares |"]
    if any(labelled(x) for x in f.values()):
        rows.append(f"| `labels` | {labeller(fam)}'s labels: where it fires, what it writes | where it fires, what it attends to, what it writes |")
    if any(config_rows(x, "mlp-neurons-lineage") for x in f.values()):
        rows.append("| `lineage` | the pole's parent in the model it was pruned from, or its child in the model pruned from it | |")
    if media_tables(f):
        rows.append("| `image`, `audio` | the patch or sound it reads, its write in media contexts, the images or sounds that "
                    "drive it, and whether its media label is its text concept too | how each head attends in those "
                    "contexts, and which carry what an image or sound shows |")
    out = "\n".join(rows)
    extra = [
        "`units` (default viewer config): unified lightweight catalog index across all sites in viewer-first column order (`units.parquet`: primary key, labels, depth-plan and top-8 previews, activity scalars with split `next_mode`/`src_mode`, pre-evaluated `silent` flags, folded lineage columns, and graph degrees/reverse hubness)",
        "`graph`: unified inter-unit circuit graph coalesced into `graph/L*.parquet` (sorted by `(dst_site, mechanism, dst_layer, dst_unit, dst_pole, channel, rank_in, rank_out)`; `tf32`-in-`fp32` `value`/`aux`; direct `weight` edges, `bilinear_M` K↔Q pairings, in-context RelP `context_driven` drivers, intra-layer `context_through` and `context_feed` into OV neurons, `context_match` K↔Q matches, and `context_with` co-firing lift)",
        "`layers`: per-layer geometry, basis kinds, reading plans, silent floors, residual RMS scales and BAR routing statistics (`layers.parquet`, beside `manifest.json`)",
        "`docs`: activation corpus document index (`docs.parquet`)" + (" (plus `media-image-docs`, `media-audio-docs`)" if media_tables(f) else ""),
        "`tokens-reads` and `tokens-units`: every kept token's end-to-end embedding/unembedding reads (`tokens/reads.parquet`) and inverted token → units index partitioned per `(token, role, site, rank)` with `token_str` across 5 roles (`write_R`, `write_R_z`, `read_S`, `read_R_z`, `drivers`; top-32 per site, `tokens/units.parquet`)",
    ]
    if fam in DELTANET:
        but = {s: "" if any(config_rows(x, f"{s}-neurons-lineage") for x in f.values()) else " but `lineage`"
               for s in ("ov", "qk")}
        has_syn_ov = any(
            (config_rows(x, "ov-neurons-acts") or 0) > sum(
                2 * g.q_heads * g.head_dim for g in geometry.layout(m) if g.gated or g.deltanet
            )
            for m, x in f.items()
        )
        ov_desc = ("a gated mixer's output channels (plus synthetic ICA channels on ungated softmax layers, `ov-basis.pt`), "
                   if has_syn_ov else "a gated mixer's output channels, ")
        extra.append(f"`ov-neurons-<table>`: {ov_desc}OV neurons, with every MLP neuron table{but['ov']} (below)")
        if any(config_rows(x, "qk-neurons-acts") for x in f.values()):
            extra.append("`qk-neurons-<table>`: a Gated DeltaNet's key and query channels, QK neurons, with every "
                         f"MLP neuron table{but['qk']} — long-format `side: \"k\" | \"q\"` rows in `acts`, `drivers`, "
                         "`reads`, `firings`, and one row per slot pole in `labels` and `lineage` (below)")
    elif any(config_rows(x, "ov-neurons-acts") for x in f.values()):
        extra.append("`ov-neurons-<table>`: synthetic OV neurons in ICA bases fitted on each head's outputs (`ov-basis.pt`, below)")
    if any(config_rows(x, "k-neurons-acts") or config_rows(x, "q-neurons-acts") for x in f.values()):
        from neuron_lens.units import kq as kq_neurons
        if any(kq_neurons.fitted_layers(m) for m in f):
            extra.append("`k-neurons-<table>`, `q-neurons-<table>`: synthetic K and Q neurons in ICA bases fitted per side (`kq-basis.pt`, below)")
        else:
            extra.append("`k-neurons-<table>`, `q-neurons-<table>`: natural per-channel K and Q neurons (no ICA basis needed, below)")
    if sparse(f):
        extra.append("`experts-<table>`: a sparse model's experts, with every head table but `reads`' parts that are a "
                     "head's own, and `experts-shared` (below)")
    if any(config_rows(x, "tokens-glosses") for x in f.values()):
        extra.append("`tokens-glosses`: English poetic glosses and Mandarin pinyin for all 384 characters")
    if any(config_rows(x, "descriptors-features") for x in f.values()):
        extra.append("`descriptors-features`: the 128 frozen semantic/phonological descriptor features and their top neurons")
    if any(config_rows(x, "mlp-neurons-copy-reads") for x in f.values()):
        ov_cr = ", `ov-neurons-copy-reads`" if any(config_rows(x, "ov-neurons-copy-reads") for x in f.values()) else ""
        extra.append(f"`mlp-neurons-copy-reads`, `heads-copy-reads`{ov_cr}: copy-head R-lens (`copy_gate`, `copy_lag`, pointer QK) and descriptor readouts")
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
    out = [f"- **Primary key.** Every unit table starts with the same four columns: `site` (string: `\"mlp\"`, `\"ov\"`, `\"qk\"`, "
           f"`\"k\"`, `\"q\"`, `\"head\"`, `\"expert\"`; plus `\"shared_expert\"` in `experts/shared.parquet`), `layer` (`int16`), `unit` (`int32`, 0-indexed coordinate/head/expert), "
           f"and `pole` (`int8`: `+1` or `−1` for signed sites, strictly `0` for unsigned `head`, `expert`, and `shared_expert`). {poles}. "
           "Mixer neuron tables add `head` and `channel`; `heads` adds `kv_head`; `qk_neurons/{acts,drivers,reads,firings}` "
           "add `side` (`\"k\"` or `\"q\"`). `L8 mlp344 +` is `('mlp', 8, 344, 1)`; `L20Q17` is `('head', 20, 17, 0)`. "
           "Display `unit_id` strings use Unicode minus `−` (`U+2212`) rather than ASCII `-`, so SQL filters should always "
           "match on `(site, layer, unit, pole)`. "
           "Units are written in lower case and blocks in capitals, each block named by the weights it owns: an attention "
           "layer's heads are Q heads (`L20Q17`), a Gated DeltaNet's are V heads (`L20V17`) reading a QK head (`kv_head`, "
           "`L20QK8`), and an expert is an MLP (`L24MLP17`).",
           "- **Token lists & storage.** `<read>_ids` are 64 `int32` token ids of the model's tokenizer, `<read>_val` their "
           "scores (`float32` rounded to 10-bit `tf32` mantissa precision), `<read>_str` the top 8 decoded and joined by "
           "` | ` (newlines as `⏎`). Signal holds to rank 64 (§8). Short lists pad with −1, NaN and an empty preview. "
           "All Parquet files use `zstd` level 3 with `BYTE_STREAM_SPLIT` on float columns.",
           f"- **Kept tokens.** Reads cover the tokens seen 5 or more times in the activation corpora, without byte-fallback "
           f"pieces (`token_counts.pt`; their number is in the models table). Undertrained tokens otherwise dominate early reads.",
           "- **`_z`** reads are layer-contrastive: each token's score z-scored across the layer's poles or heads, which "
           "removes the hub tokens that top most raw reads. **`_neg`**: a head read's bottom.",
           f"- **Firings & contexts.** A unit's firing in a document is its strongest position there; its top firings are the {TOP} "
           "documents where that is largest. `contexts`, `src_contexts`, and `match_contexts` are native Parquet `list<string>` "
           "columns holding the first 5 top firing excerpts, with the firing token in `⟦ ⟧` and any attended/matched token in `⟪ ⟫`.",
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
                       "olmo-hybrid": " Its DeltaNet layers have natural gated OV channels, while its ungated softmax "
                                      "attention layers use per-head synthetic ICA OV bases (`ov-basis.pt`) and K/Q ICA "
                                      "bases (`kq-basis.pt`). Its DeltaNet layers norm their sublayers' inputs, as Qwen3.5's do; its "
                                      "attention layers norm their outputs, as OLMo 3's do, so there an MLP neuron reads the residual "
                                      "itself, through its raw gate and up rows, and its write passes the post-feedforward "
                                      "norm's weight. The base model has no chat template: its chat slice is plain `User:` / "
                                      "`Assistant:` turns.",
                       "olmicro": " Its DeltaNet layers have twice the OV neurons its attention layers have, and each "
                                  "layer's tables list the units it has. Its residual starts at the embedding norm's output, "
                                  "and each sublayer is normed on its input and its output. With no chat template, its chat "
                                  "slice is plain `User:` / `Assistant:` turns.",
                       "sprout-1.1": " All variants use Block Attention Residuals (BAR, cell size 4) with learned per-layer "
                                     "branch gains and a final readout router; `sprout-1.1-btga-bgdn-{pico,nano,micro}` add "
                                     "per-head bilinear QK matrices `B_h` on every layer to split Q and K into natural "
                                     "`k_neurons` and `q_neurons` on all 16 layers, while `sprout-1.1-tga-micro` keeps fused "
                                     "natural `qk_neurons` on all 16 layers (12 Gated DeltaNet + 4 plain TGA). Neither "
                                     "variant needs ICA bases."}.get(fam, ""))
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
                   "`const_share` in `mlp-neurons-firings` (`q_`, `k_`, `v_const_share` in `heads-firings`) is their share, so "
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
                   "R-lens is fitted to the final layer (`L2`, which beats `L1` alone on steering: r 1.00 vs 0.92), "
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
             "sprout-1.1": "the model itself (the four variants are base models, each labelled from its own cards)",
             "pythia": "the model itself (each size is a base model, labelled from its own cards)",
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
### `mlp-neurons-labels`: a label for every MLP neuron pole

The labels tables of {listing(map(name, poles))}, by {who} (§13): `fires` (where the pole fires, 12 words or
fewer) and `writes` (what its write pushes the model toward when amplified), each with a confidence 0-1, and
`labelled_on`, the model whose cards were labelled: {taken}.{" A handful of poles have empty labels." if fam != "daughter" else ""}
{label_check_text(poles)}{blind}
""")
    from neuron_lens.units import kq as kq_neurons, ov as ov_neurons
    has_fitted_kq = any(kq_neurons.fitted_layers(m) for m in f)
    has_fitted_ov = any(
        (config_rows(x, "ov-neurons-acts") or 0) > sum(
            2 * g.q_heads * g.head_dim for g in geometry.layout(m) if g.gated or g.deltanet
        )
        for m, x in f.items()
    ) or any(ov_neurons.fitted(m, l) for m in f for l in ov_neurons.layers(m))
    ov_null = "; null-space poles (`live = false`) are left empty" if has_fitted_ov else ""
    kq_null = "; null-space poles (`live = false`) are left empty" if has_fitted_kq else ""
    ov_fields = (
        "`fires` (what opens its gate at its own token), `attends` (what it picks up from the positions its head "
        f"reads) and `writes` (what its write pushes the model toward){ov_null}"
        if fam in DELTANET else
        "`fires` (where the pole fires in context), `attends` (what it picks up from the positions its head reads) "
        f"and `writes` (what its write pushes the model toward){ov_null}"
    )
    for folder, side, unit, fields in (
            ("ov_neurons", "ov", "OV neuron pole", ov_fields),
            ("qk_neurons", "qk", "QK neuron pole", ("`key` (where the pole's key writes its slot), `query` (where its "
                                                    "query reads the slot) and `writes` (what reading the slot writes)")),
            ("k_neurons", "k", "K neuron pole", f"`fires` (what token/context triggers the key) and `matched` (what later query matches it){kq_null}"),
            ("q_neurons", "q", "Q neuron pole", f"`fires` (what query token/context triggers it) and `attends` (what earlier key/token it looks up){kq_null}"),
            ("heads", "heads", "head", ("`fires` (where the head's output is large), `attends` (what it attends to there) and "
                               "`writes` (what its output promotes)")),
            ("experts", "experts", "expert", ("`fires` (where the expert's output is large), `routed` (what the router chooses it "
                                   "for) and `writes` (what its output promotes)"))):
        ms = [m for m, x in f.items() if folder in labelled(x)]
        if not ms:
            continue
        checks = [label_check_text(ms, "ov").strip()] if side == "ov" and label_check_text(ms, "ov") else []
        for m in ms:
            path = SUMMARY / f"labels_{side}_{registry.stem(m)}.md"
            text = path.read_text() if path.exists() else ""
            if "**Checked blind**" in text:
                checks.append(f"**{name(m)}'s {unit} labels, checked blind**" + text.split("**Checked blind**", 1)[1].rstrip())
        out.append(f"""
### `{folder.replace('_', '-')}-labels`: a label for every {unit}

The labels tables of {listing(map(name, ms))}, by {who}: {fields}, each with a confidence 0-1, and
`labelled_on`, as for the poles.
""" + "".join(f"\n{c}\n" for c in checks))
    return "".join(out)


def ov_neurons_text(fam: str, f: dict) -> str:
    if fam not in DELTANET and not any(config_rows(x, "ov-neurons-acts") for x in f.values()):
        return ""
    if fam == "daughter":
        return """
## Synthetic OV, K and Q neurons

Daughter's attention is ungated and has no RoPE (only fixed lag-only positional biases `position.0`/`1` and shifted
half-keys: dims `0..63` of `K` come from position `t − 1`, dims `64..127` from position `t`). Because no rotation
couples channels across positions, we fit separate `logcosh` FastICA bases per head (`scripts/pipeline/fit_bases.py --sides k,q,ov`,
saved in `rs-lenses-daughter` as `kq-basis.pt` and `ov-basis.pt`):

- **Synthetic OV neurons (`ov-neurons-<table>`):** one fused ICA basis per head fitted on its pre-`o_proj` outputs `o`,
  so each channel's value activation passes unchanged through the attention weights to its output activation and writes
  `W_O a_c` into the residual (with `+` and `−` poles, oriented by positive skew and ordered by split-half stability).
  Includes `reads`, `acts`, `drivers`, `firings` (with folded aggregate source shares, `driven_q_mean_share`, and
  `src_contexts`), and Daughter's `copy-reads` (`copy_gate`, `copy_lag`, pointer QK, and 128-feature descriptors); all
  inter-unit links live in `graph`.
- **Synthetic K and Q neurons (`k-neurons-<table>`, `q-neurons-<table>`):** block-diagonal ICA per head fitting the
  shifted `prev` half (`0..63`, `shifted = true`) and unshifted `cur` half (`64..127`, `shifted = false`) apart so
  every K neuron lives at a single token position and the bilinear attention logit splits exactly as
  `scale · q_tᵀ k_eff(s) = Σ M_ij Q_i(t) K_j(s_slot) + Σ β_j K_j(s_slot) + pos_bias(t, s) + c(t)`.
  Includes `reads` (`beta`, `shifted`, and basis stats `live`/`stability`/`kurtosis`/`skew`), `acts`, `drivers`, and
  `firings` (with `write_R`/`write_S` from first-order `context_feed` weights in `graph` through `W_O`, folded aggregate source shares, and `match_*` positions and
  contexts); bilinear `M` pairings, exact RelP drivers, attention matches, and `context_feed` into OV neurons live in `graph`.
"""
    if fam not in DELTANET:
        return f"""
## Synthetic OV neurons

Ungated softmax attention heads lack a canonical channel basis, so we fit a per-head `logcosh` FastICA basis on their
pre-`o_proj` outputs `o` (`scripts/pipeline/fit_bases.py --sides ov`, saved in `{public(fam)[0]}` as `ov-basis.pt`):

- **Synthetic OV neurons (`ov-neurons-<table>`):** one fused ICA basis per head fitted on `o`, so each channel's value
  activation passes unchanged through the attention weights to its output activation and writes `W_O a_c` into the
  residual (with `+` and `−` poles, oriented by positive skew and ordered by split-half stability). Every MLP neuron
  table has an `ov_neurons` twin (`reads`, `acts`, `drivers`, `firings`, and `labels` where labelled); `neg_lobe` and
  `top_gate` are always present in `acts` (`NaN` on ungated synthetic-OV layers), and `value_R` is read through the
  R-lens from L1 (empty at L0).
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
    is_bar = fam == "sprout-1.1"
    has_syn_ov = any(
        (config_rows(x, "ov-neurons-acts") or 0) > sum(
            2 * g.q_heads * g.head_dim for g in geometry.layout(m_) if g.gated or g.deltanet
        )
        for m_, x in f.items()
    )
    mixer_examples = {
        "sprout-1.1": "Sprout 1.1's Token-Gated Attention and Gated DeltaNet, both with `sigmoid(z)` output gates",
        "olmo-hybrid": "Olmo Hybrid's Gated DeltaNet layers, paired with per-head synthetic ICA OV bases (`ov-basis.pt`) on its ungated softmax attention layers" if has_syn_ov else "Olmo Hybrid's Gated DeltaNet layers",
        "olmicro": "Olmicro's gated attention and Gated DeltaNet layers",
    }.get(fam, "Qwen3.5's gated attention and Gated DeltaNet")
    write_loc = "at layer `L`'s cell accumulator after the mixer (`r-lens/attn.pt`, `s-lens/mid.pt`)" if is_bar else "at the MLP input"
    input_loc = (
        "at layer `L`'s mixer input (`attn_router` output), through `r-lens/in.pt` as a vector in the metric (populated "
        "at all layers including L0 via `R_in[0]`) and through the S-lens (`s-lens/out.pt` at `L − 1`, or the embeddings at L0)"
        if is_bar else
        "at the attention's input, through the R-lens as a vector in the metric (from L1; empty at L0) and through the S-lens"
    )
    dn_gate_note = (
        "On Sprout 1.1's DeltaNet layers, `value` takes each pole's empirical sign of `v = SiLU(conv(W_v x))` at its "
        "top firings (`firings`' `v_pos_share >= 0.5`, handling signed `A` and negative-`A` heads); the output gate is "
        "`sigmoid(z)` (strictly positive, with no negative lobe)."
        if is_bar else
        "On DeltaNet layers, `value` takes each pole's empirical sign of `v = SiLU(conv(W_v x))` at its top firings "
        "(`firings`' `v_pos_share >= 0.5`, handling signed `A` and negative-`A` heads) and `gate` flips for poles "
        "riding `silu(z)`'s negative lobe (`acts`' `neg_lobe > 0.5`)."
    )
    syn_ov_note = (
        " On ungated softmax attention layers with fitted synthetic ICA bases (`ov-basis.pt`), `gate_R`/`gate_S` are "
        "empty and `neg_lobe`/`top_gate` are `NaN`."
        if has_syn_ov else ""
    )
    return f"""
## OV neurons

Where a head's output is gated elementwise ({mixer_examples}), each output channel is a unit
with an MLP neuron's symmetry: its activation is the output projection's input, the gate applied, with a + and a − pole
(§31). Heads are to OV neurons as experts are to MLP neurons: the head holds what its channels share (its pattern, its QK
reads, the gate's shared direction). {twins} an OV neuron twin,
`ov-neurons-<table>`, keyed `(site, layer, unit, pole)` with `head` and `channel` beside them.

- **`reads`:** `write_R`, `write_S`, the channel's column of the output projection on the pole's sign, read as an
  MLP neuron's write {write_loc}; `value_R`, `value_S`, its value row (what the channel carries from the positions its
  head attends to) {input_loc}; `gate_R`, `gate_S`, the gate row's own part (its head's shared direction projected out), the same
  way: when the channel opens. {dn_gate_note}{syn_ov_note} Also `w_norm`, `null_share`, `vocab_skew`, `vocab_kurt` as
  an MLP neuron's; `gate_shared`, the gate row's cosine with its head's shared direction; `cos_write_value` (positive where
  the channel writes toward what it carries, a copy), `cos_write_gate`, and `v_lag` / `v_tap` (the lag and L1 share of a
  DeltaNet channel's largest convolution tap; −1 and NaN on softmax attention layers). A DeltaNet channel's value row is its
  row of the fused projection with the convolution's four taps summed, a token held over the window; where the taps cancel
  to zero the row is zero and its value reads are empty.
- **`acts`:** as an MLP neuron's, with `neg_lobe` and `top_gate` (the gate's pre-activation at each top firing) always
  present in the schema (`NaN` on ungated synthetic-OV layers).
- **`drivers`:** as an MLP neuron's, the channel's activation.
- **`firings`:** at the top firings, `before_R`, `before_S` (the residual entering the mixer), `attn_R`, `attn_S` (the
  layer's whole attention write there) and `pred` (the model's next-token logit), each with `_z`; plus folded aggregate
  RelP source shares of the value (`v_*_share`) and the gate (`g_*_share`, NaN on ungated synthetic-OV layers) at the
  first 5 top firings over the embedding, heads, MLP neurons, and constant terms (with `driven_q_mean_share` where K/Q
  neurons exist, and `v_pos_share` on DeltaNet layers), where the gate's shares weigh each firing by its pre-activation's
  size; and what each top firing looked at (`src_pos`, `src_share`, `src_tokens`, native list `src_contexts`). Per-unit
  weight edges, RelP drivers, read-through `qk`/`k`/`q` → `ov` links, and co-firing partners live in `graph`.{lineage_doc}{census}
"""


def qk_neurons_text(fam: str, f: dict) -> str:
    if fam not in DELTANET or not any(config_rows(x, "qk-neurons-acts") for x in f.values()):
        return ""
    lineage = ("- **`lineage`:** a pruned model's QK neurons and their parents' (Sizes and lineage, below), with the\n"
               "  MLP neurons' columns, not sided (a slot is kept or cut whole): each pole's counterpart is the same-index pole,\n"
               "  and `parent_by` names its rows that match their counterparts best (`key`, `query`).\n"
               if any(config_rows(x, "qk-neurons-lineage") for x in f.values()) else "")
    read_loc = (
        "at layer `L`'s mixer input (`attn_router` output) through `r-lens/in.pt` as a vector in the metric "
        "(populated at all layers including L0 via `R_in[0]`) and through the S-lens (`s-lens/out.pt` at `L − 1`, "
        "or the embeddings at L0)"
        if fam == "sprout-1.1" else
        "at the layer's input through the R-lens as a vector in the metric (from L1; empty at L0) and through the S-lens"
    )
    return f"""
## QK neurons

A Gated DeltaNet layer keeps a memory per key head, a row (a *slot*) per key channel: at each token the key's channel
`c` writes the slot, with the write strength `β`, and the query's channel `c` reads it back, the gated delta rule erasing
what the slot held as it writes. Each channel passes its own convolution and SiLU before its head's L2 norm, and the
channels are privileged as a gated head's output channels are: a rotation of the key space leaves the layer unchanged,
yet blind raters find the channels more legible than rotated units (§34). So each (key head, channel) pair is a unit, a
*QK neuron*, `n = h · d_k + c`, numbered as OV neurons are and named `qk` (`L7 qk440 +`). Its two sides are its
**key** (`β̄ · k̂_c`, `β̄` the write strength over its value heads) and its **query** (`q̂_c` times the size of what it reads
from the slot, through the output gate and norm). Each side takes both signs, and a read of either sign mostly retrieves
what the `+` key side wrote (§34), so a QK neuron has a `+` and a `−` pole. In v4.0, `acts`, `drivers`, `reads`, and
`firings` use long format (`4f` rows/layer, keyed `(site, layer, unit, pole)` + `side: "k" | "q"`, `head`, `channel`)
with unified unprefixed column names (`side="k"` rows first, then `side="q"`); `labels` and `lineage` stay one row per
slot pole (`2f` rows/layer, without `side`). A QK neuron has no fixed write: its slot is filled by its context, so what
it writes comes from its firings.{" On `sprout-1.1-tga-micro`, the 4 plain Token-Gated Attention layers also carry fused natural QK neurons (`QK-SiLU` pairs Q and K channels 1-to-1, without a convolution so `lag = −1, tap = NaN`, and with first-order softmax writes and OV feeds); on other families, full-attention layers have none." if fam == "sprout-1.1" else " Full-attention layers have none."}

- **`reads`:** `read_R`, `read_S` (each with `_z`) for each `side` (`"k"` or `"q"`): the side's row of the mixer's input
  projection, with the convolution's taps summed (a token held over the window), on the pole's sign, read {read_loc}.
  `lag` (lag of the side's largest tap, 0 the token itself), `tap` (that tap's share of the taps' absolute sum), and
  `cos_key_query` (the key and query rows' cosine).
- **`acts`:** per `side`, activation statistics and top firings as an MLP neuron's (without `neg_lobe`), with `top_side_val`
  holding `β̄` on `side="k"` rows (write strength) and `q̂_c` on `side="q"` rows (query strength) at each top firing.
- **`drivers`:** per `side`, 64 token drivers (`drivers`) and their summed form over the positions after (`drivers_sum`),
  the delta rule run exactly from the memory each document's prefix left.
- **`firings`:** per `side`, firing-averaged reads (`before_R`, `before_S`, `attn_R`, `attn_S`, `write_R`, `write_S`,
  `pred`, each with `_z`, plus `src_R`/`src_S` for the top writer's residual on `side="q"` rows); folded aggregate RelP
  source shares (`emb_share`, `head_share`, `mlp_share`, `const_share`, `n_contexts`) and first-5-firing card write
  (`card_write_R_*`); and on `side="q"` rows, where each read came from (`src_pos`, `src_share`, `src_tokens`, native
  list `src_contexts`). All unit-to-unit links — direct weight edges into `k`/`q`, in-context RelP drivers, co-firing
  poles, and `context_through`/`context_feed` links into OV neurons — live in `graph`.
""" + lineage


def kq_neurons_text(fam: str, f: dict) -> str:
    """Document ``k_neurons`` and ``q_neurons`` for every family that has them (excluding Daughter, which covers them
    together with synthetic OV neurons in ``ov_neurons_text``)."""
    if fam == "daughter" or not any(
        config_rows(x, "k-neurons-acts") or config_rows(x, "q-neurons-acts") for x in f.values()
    ):
        return ""
    from neuron_lens.units import kq as kq_neurons
    fitted = any(kq_neurons.fitted_layers(m) for m in f)
    is_bar = fam == "sprout-1.1"
    if is_bar:
        intro = (
            "Sprout 1.1's bilinear variants (`sprout-1.1-btga-bgdn-{pico,nano,micro}`) add per-head bilinear QK "
            "matrices `B_h` on **all 16 layers** (12 bGDN — summing the 4-tap causal `conv1d` like QK neurons — + "
            "4 bTGA) specifically to split plain TGA/GDN's fused QK channels into independent natural per-channel "
            "**K** and **Q** neurons (`k-neurons-<table>`, `q-neurons-<table>`, keyed `(site, layer, unit, pole)` "
            "with `head` and `channel`; no ICA basis needed). By contrast, `sprout-1.1-tga-micro` has fused natural "
            "`qk_neurons` across all 16 layers (12 GDN + 4 plain TGA)."
        )
        read_loc = (
            "at layer `L`'s mixer input (`attn_router` output) through `r-lens/in.pt` as a vector in the metric "
            "(populated at all layers including L0 via `R_in[0]`) and through the S-lens (`s-lens/out.pt` at `L − 1`, "
            "or the embeddings at L0)"
        )
        write_loc = "through `W_O` (`r-lens/attn.pt` / `s-lens/mid.pt`)"
    elif fitted:
        scope = (
            "On this hybrid family's softmax attention layers (complementing `qk_neurons` on Gated DeltaNet layers), "
            if fam in DELTANET else
            "On softmax attention layers, "
        )
        intro = (
            f"{scope}keys and queries lack a canonical channel basis, so per-head `logcosh` FastICA bases are fitted "
            f"separately on each side (`scripts/pipeline/fit_bases.py --sides k,q`, saved in `{public(fam)[0]}` as "
            "`kq-basis.pt`; block-split between rotary RoPE and free NoPE coordinates where RoPE is present). "
            "Each key channel is a **K neuron** (`k-neurons-<table>`, `site=\"k\"`) and each query channel is a "
            "**Q neuron** (`q-neurons-<table>`, `site=\"q\"`), keyed `(site, layer, unit, pole)` with `head` and "
            "`channel`, oriented by positive skew and ordered by split-half stability."
        )
        read_loc = "at the attention's input through the R-lens as a vector in the metric (from L1; empty at L0) and through the S-lens"
        write_loc = (
            "through `W_O` (`r-lens/lens.pt` / `s-lens/out.pt`)"
            if fam == "pythia" else
            "through `W_O` (`r-lens/mid.pt` / `s-lens/mid.pt`)"
        )
    else:
        intro = (
            "Natural per-channel **K** and **Q** neurons (`k-neurons-<table>`, `q-neurons-<table>`, keyed "
            "`(site, layer, unit, pole)` with `head` and `channel`; no ICA basis needed)."
        )
        read_loc = "at the attention's input through the R-lens as a vector in the metric (from L1; empty at L0) and through the S-lens"
        write_loc = "through `W_O`"
    return f"""
## K and Q neurons

{intro}

- **`reads`:** `read_R`, `read_S` (each with `_z`), the key or query row on the pole's sign read {read_loc}; basis
  statistics (`live`, `stability`, `kurtosis`, `skew`, `rotary`), plus `beta` on K neurons (the average query's pull
  on the key channel, signed by the pole).
- **`acts`:** activation statistics and top firings as an MLP neuron's (without `neg_lobe`).
- **`drivers`:** 64 exact token drivers (`drivers`) and their summed form over the 16 positions after (`drivers_sum`).
- **`firings`:** firing-averaged reads (`before_R`, `before_S`, `write_R`/`write_S` from first-order `context_feed` weights in `graph` {write_loc},
  and `pred`, each with `_z`), folded aggregate RelP source shares (`emb_share`, `head_share`, `mlp_share`,
  `const_share`, `n_contexts`), and in-context attention match metadata (`match_pos`, `match_head` on K, `match_share`,
  `self_share`, `match_tokens`, native list `match_contexts`). All unit-to-unit links — direct `weight` edges,
  `bilinear_M` K↔Q pairings, `context_driven` drivers, `context_match` K↔Q matches, and `context_through`/`context_feed`
  into OV neurons — live in `graph`.
"""


def experts_text(f: dict) -> str:
    if not sparse(f):
        return ""
    return """
## Experts

Experts are to MLP neurons as heads are to OV neurons: the expert holds what its MLP neurons share (its routing,
its mean map). Each sparse layer's experts are units with every table a head has, `experts-<table>`, a row per layer
and expert, keyed `(site="expert", layer, unit, pole=0)`. An expert's activation is the norm of its output,
`|ρ · W_down,e (act(g) ⊙ u)|` where the router chooses it (`ρ` the routing weight) and 0 elsewhere, from position 1 as
a neuron's.

- **`acts`:** `routed` (the share of positions routed to it; `routed_<slice>`) and `weight` (its mean routing weight
  there); `act_top`, `act_max`, `rate` (the share of positions past `act_top / 4`; `rate_<slice>`), `q50`-`q999`,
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
  MLP's write there), `write_R`, `write_S` (the expert's own output) and `pred` (the model's next-token logit), each with
  `_z`; plus folded aggregate RelP source shares of the output (`o_*_share`) and router margin (`r_*_share`) at the first
  5 top firings over the embedding, heads, MLP neurons, and constant terms. All unit-to-unit links (direct weight edges
  into `o`/`r` and out to later poles, heads and experts, plus in-context RelP drivers and co-firing poles) live in
  `graph`.

Where the layer has a gated shared expert, `experts-shared` (`experts/shared.parquet`, one row per layer keyed
`(site="shared_expert", layer, unit=0, pole=0)`) records `shared_start` (the shared expert's starting MLP neuron index,
`n_experts · I`) and reads its gate row the same way on both signs (`shared_R`, `shared_S`, `_neg`).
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
    is_bar = fam == "sprout-1.1"
    dn_r_loc = "the R-lens at `attn_router` (`r-lens/in.pt`, populated from L0)" if is_bar else "from L1 the R-lens at `L − 1`'s output"
    deltanet = ("\n| `gate_S`, `gate_R` | a gated head's shared gate direction, the mean of its channels' unit gate rows: what "
                "opens the head's output (`_neg`: closes it) |\n| `beta_S`, `beta_R`, `decay_S`, `decay_R` | a Gated DeltaNet "
                "head's write-strength row (what makes it write its value into its memory harder) and decay row (what makes "
                f"its memory forget faster; `_neg`: slower), through the S-lens and {dn_r_loc} |"
                if fam in DELTANET else "")
    deltanet_qk = (
        " A Gated DeltaNet head's OV map runs through its value rows with the convolution's taps summed and its "
        "output gate averaged over positions, and its QK map is `q̂ᵀ B_h k̂` (on `btga-bgdn-*`) or `q̂ · k̂` "
        "(on `tga-micro`) through its key head, without RoPE; its mixing matrix also carries the decay and the "
        "delta rule's corrections, which a token map leaves out."
        if is_bar else
        " A Gated DeltaNet head's OV map runs through its value rows with the convolution's taps summed and its "
        "output gate averaged over positions, and its QK map is `q̂ · k̂` through its key head, without RoPE; "
        "its mixing matrix also carries the decay and the delta rule's corrections, which a token map leaves out."
        if fam in DELTANET else ""
    )
    qk_map_prose = (
        "The QK map is `q̃ᵀ B_h k̃` on bilinear layers (`btga-bgdn-*`) and `q̃ᵀ k̃` on `tga-micro`'s unsplit layers, "
        "with no RoPE and the q/k norms' true derivative averaged over real positions, footprints at unit length: "
        "it reads which tokens a head favours, not position-only behaviour such as previous-token or induction attention."
        if is_bar else
        "The QK map is `q̃ᵀ k̃` (no RoPE and no q/k norms; shifted half-keys and fixed causal positional biases "
        "`position.0`/`1` are position-only), footprints at unit length: it reads which tokens a head favours, "
        "not position-only behaviour such as previous-token or induction attention."
        if fam == "daughter" else
        "The QK map is `q̃ᵀ k̃` (no RoPE), with the q/k norms' true derivative averaged over real positions, "
        "footprints at unit length: it reads which tokens a head favours, not position-only behaviour such as "
        "previous-token or induction attention."
        if fam in ("olmo-hybrid", "olmicro") else
        "The QK map is `q̃ᵀ R̄ k̃`, with the q/k norms' true derivative averaged over real positions and RoPE averaged over the\n"
        "head's own attention offsets, footprints at unit length: it reads which tokens a head favours, not position-only\n"
        "behaviour such as previous-token or induction attention."
    )
    head_io = (
        "A head reads token `v` at layer `L`'s `attn_router` input (`R_in[L]` via `r-lens/in.pt`, and `S_out[L − 1]` via "
        "`s-lens/out.pt`, or the embedding at L0) and writes into layer `L`'s cell accumulator after the mixer "
        "(`R_attn[L]` via `r-lens/attn.pt`, `s-lens/mid.pt`)."
        if is_bar else
        f"A head reads token `v` as its S-lens footprint at layer `L − 1`'s output (the embedding at L0) and writes into "
        f"layer `L`'s MLP input{' (in Pythia, its output)' if fam == 'pythia' else ''}."
    )
    qk_self_r_desc = (
        "the same with the query the R-lens direction at layer `L`'s `attn_router` (`r-lens/in.pt`) that promotes the "
        "token, as a vector through the Hessian-floored R-lens read metric: where a position about to say it ranks "
        "earlier copies of it (populated at all layers including L0 via `R_in[0]`)"
        if is_bar else
        "the same with the query the R-lens direction at `L − 1`'s output that promotes the token, as a vector through "
        "the Hessian-floored R-lens read metric: where a position about to say it ranks earlier copies of it (from L1; empty at L0)"
    )
    return f"""
## Heads

{head_io} Its OV circuit maps what it reads to what it
writes, and its QK circuit decides where it reads, both over the whole vocabulary (§10).

### `heads-reads`: weight-only reads, per token

| columns | read |
|---|---|
| `ov_R`, `ov_R_neg` | each token's z in its own column of the OV map read through the R-lens: where `v` ranks in what the head makes the model say when it reads `v`. The tokens it copies most, and suppresses most |
| `ov_S`, `ov_S_neg` | the same against the S-lens's footprints, through the lens's polar factor: whether the write makes the residual look as if `v` were there |
| `qk_S`, `qk_S_neg` | each key token's z over the vocabulary under the head's mean query: what it attends to and avoids, whatever the query |
| `qk_self_S` | each token's z in its own row of the QK map, its footprint as the query too: where a position holding the token ranks earlier copies of it among the keys |
| `qk_self_R` | {qk_self_r_desc} |
| `ov_R_copy`, `ov_S_copy` | Elhage et al.'s copying score Σλ/Σ\\|λ\\| of each OV map: +1 copies what it reads, −1 suppresses it |
| `qk_self_S_med`, `qk_self_R_med` | each diagonal's median z over tokens: duplicate-token heads score high on `qk_self_S_med`; late heads that look up what is about to be said on `qk_self_R_med`, copy suppressors among them where `ov_R_copy` is negative |
| `qk_ctx_rho` | Spearman over tokens between `qk_S` and the attention each token receives in context |
| `qk_ov_rho` | Spearman over tokens between `qk_S` and `ov_R`: does the head attend to what it copies? |{deltanet}

{qk_map_prose}{deltanet_qk}{checks}

### `heads-acts`: firings and attention patterns

Over the same documents, from position 16 (a head with few keys attends sharply):

- `act_top`, `act_max`, `rate`, `rate_<slice>`, `q50`-`q999`, `mean`, `std`: as for neurons, of the norm of the head's
  output as it reaches the residual (`‖W_O^h z‖`);
- `top_doc`, `top_pos`, `top_val`, `src_pos` (the position each firing attends to most, past the first), `peak_tokens`
  (query tokens), `src_tokens` (attended tokens), `contexts`;
- `sink`, `prev`, `self`: the mean attention from queries at 16+ to the first position, to the token before and to
  itself; `induction`, `duplicate`: over 64 sequences of 64 random tokens said twice, attention from the second copy to
  the token after the first occurrence, and to the occurrence;
- `cur_mode`, `src_mode`: the share of the firings on the most common query token, or attending most to the most common
  token.

### `heads-drivers`: exact token drivers

In the same pass as the neurons': `drivers`, the 64 tokens with the largest output norm at their own position (the token
as the query), and `keys`, the 64 that receive the most attention from the 16 positions after them (the token as the
key).

### `heads-firings`: firing reads and aggregate source shares

At a head's top firings, as for a pole: what the residual holds at the query and the attended position, what the whole
attention layer writes there and what the model predicts; plus folded aggregate RelP source shares of its value, query
and key pre-activations over the embedding, heads, earlier MLP neurons and constant terms (§12). Per-unit weight edges
and in-context drivers live in `graph`.{census}
"""


def tokens_text(fam: str, f: dict) -> str:
    if not any(config_rows(x, "tokens-reads") for x in f.values()):
        return ""
    target_desc = (
        "the final readout (`readout_router`, `n − 1`)"
        if fam == "sprout-1.1" else
        "the final layer's output (`n − 1`)"
        if fam == "daughter" else
        "the penultimate layer's output (`n − 2`)"
    )
    covector_loc = (
        "the final readout" if fam in ("sprout-1.1", "daughter") else "the penultimate layer"
    )
    return f"""
## Tokens

### `tokens-reads`: every kept token, end to end

The S-lens's map from the embeddings to {target_desc}, where the R-lens ends, is the end-to-end token
map `T` (§28). Per kept token (`token`, `token_str`, `count` in the activation corpora): `write_R`, what the token makes
the model say, here and later (its centred embedding row through `T`, read by the final norm and the unembedding), and
`read_S`, which input tokens make the model say it (its unembedding covector at {covector_loc} pulled back through
`T`, against the centred embeddings), each with `_z` over every kept token.

### `tokens-units`: inverted token → units index

`tokens/units.parquet` inverts every unit site's token lists into one compact table with columns
`(token, token_str, role, site, rank, layer, unit, pole, value)`, partitioned per `(token, role, site, rank)` across 5
roles: `write_R`, `write_R_z`, `read_S`, `read_R_z`, and `drivers` (default `top_k = 32` units per token per role per
site across `mlp`, `ov`, `qk`, `k`, `q`, `head`, `expert`, so rare sites aren't crowded out by MLP neurons; `ov`
`value_S`/`value_R_z` map to `read_S`/`read_R_z`, `head` `qk_S`/`qk_self_R`/`ov_R` map to `read_S`/`read_R_z`/`write_R_z`,
and `expert` `router_S`/`router_R_z`/`ov_R` map to `read_S`/`read_R_z`/`write_R_z`). For `qk` neurons, input roles (`read_S`, `read_R_z`, `drivers`) index the
key side (`side="k"` from `reads`/`drivers`), while write roles (`write_R`, `write_R_z`) index the query side's firing
writes (`side="q"` from `firings`). Enables instant `token → units → graph → token` queries by `token_str` or `token`
without scanning per-layer shards.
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
### `mlp-neurons-image-optimised`, `mlp-neurons-audio-optimised`

For the 48 poles a layer (L0-L35) with the strongest reliable label: one slot pattern, the same in all 64 slots, started
from the S-lens read and optimised by gradient ascent through the model (24 Adam steps over 128 images or clips; at most
0.08 of the pixel range, or 0.3 of each frame's RMS). `opt_png` or `opt_wave` (in units of a frame's RMS), `gain` (the
pole's mean activation over the slots of 8 held-out documents with the pattern added, minus without), `gain_lens` (the
same for its S-lens read), `act_base`. Gains are in the pole's activation units ({name(m)}):

{optimised_table(opt)}

The audio test clips are among the audio S-lens's fitting clips (all of ESC-50), though not the optimisation's.
""" if opt else "")
    heads = (f"""
### `heads-image`, `heads-audio`: heads in image and audio contexts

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
### `mlp-neurons-image`, `mlp-neurons-audio`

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
in order of activation. The `lineage` table names each MLP neuron's parent (`parent_layer`, `parent_unit`, `parent_pole`),
and in the 2B and the 9B each neuron's child, or none where it was cut (`child_*`); a base has its post-trained model's
table, since post-training keeps the indices. A neuron with no such counterpart has `parent_layer` / `parent_unit` (or
`child_layer` / `child_unit`) set to −1 and `parent_pole` / `child_pole` (nullable `int8`) set to `null` (`pole == 0` is
strictly reserved for unsigned `head` and `expert` units). `parent_status` says how sure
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
each neuron's parent (`parent_layer`, `parent_unit`, `parent_pole`), and in the 8B and the 1.7B each neuron's child, or none where it was cut (`child_*`); a base has its post-trained model's
table, since post-training keeps the indices. A neuron with no such counterpart has `parent_layer` / `parent_unit` (or
`child_layer` / `child_unit`) set to −1 and `parent_pole` / `child_pole` (nullable `int8`) set to `null` (`pole == 0` is
strictly reserved for unsigned `head` and `expert` units). `parent_status` says how sure the match is: `identified` when the weights'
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
    if fam == "sprout-1.1":
        return """
## The Sprout 1.1 ladder and variants

Sprout 1.1 is **designed for interpretability**: a width ladder of 16-layer Block Attention Residual (BAR, cell size 4)
hybrids — 12 Gated DeltaNet layers interleaved 3:1 with 4 NoPE Token-Gated Attention layers, all with `QK-SiLU` and
`sigmoid` output gates — where every mixer channel has a natural privileged neuron basis (no ICA bases needed), paired
with a controlled bilinear-vs-standard QK comparison at the `micro` width:

- **Width ladder (`btga-bgdn-{pico,nano,micro}`):** `pico` (`d = 768`, 266M), `nano` (`d = 1152`, 538M), and `micro`
  (`d = 1536`, 903M). Per-head bilinear QK matrices (`qᵀ B_h k`) on every layer decouple keys and queries into natural
  per-channel **K** and **Q** neurons (`k_neurons`, `q_neurons`) across all 16 layers alongside natural **OV** neurons
  (`ov_neurons`) and SwiGLU MLP neurons — every sublayer decomposes natively into neurons, with no ICA bases needed.
- **`btga-bgdn-micro` vs `tga-micro`:** `sprout-1.1-tga-micro` shares the `micro` width (`d = 1536`, 898M) and BAR
  routing without bilinear `B_h`: plain TGA's `QK-SiLU` fuses Q and K channels 1-to-1 just like standard Gated
  DeltaNet, giving natural **OV** neurons and natural fused **QK** neurons (`qk_neurons`) across all 16 layers (12 GDN
  + 4 plain TGA) and no separate `k_neurons`/`q_neurons`. Adding `B_h` in `btga-bgdn` splits those fused QK channels
  into independent **K** and **Q** neurons.
"""
    return ""


def catalog_card(fam: str, f: dict, lens_rev: str, date: str) -> str:
    lrepo, dset = public(fam)
    cat = {m: x for m, x in f.items() if "configs" in x}
    yaml = b5_configs_yaml(fam, cat)
    lead_pool = list(cat)
    lead = next((m for m in LEAD[fam] if m in lead_pool), lead_pool[0] if lead_pool else next(iter(f)))
    x = f[lead]
    lead_split = split_name(x["dir"])
    mid = x["layers"] // 2
    gemma = fam == "gemma-4"
    media = gemma and media_tables(cat)  # the image and sound tables, when its catalog holds them
    docs = " or ".join(sorted({f"{x['docs']:,} documents, {x['positions']:,} positions" for x in cat.values() if "docs" in x})) or "–"
    poles = "one pole each" if fam in ("pythia", "daughter") else "two poles each"
    has_ov = fam in DELTANET or any(config_rows(x, "ov-neurons-acts") for x in cat.values())
    has_syn_ov = has_ov and any(
        (config_rows(x, "ov-neurons-acts") or 0) > sum(
            2 * g.q_heads * g.head_dim for g in geometry.layout(m) if g.gated or g.deltanet
        )
        for m, x in cat.items()
    )
    has_qk = any(config_rows(x, "qk-neurons-acts") for x in cat.values())
    has_kq = any(config_rows(x, "k-neurons-acts") or config_rows(x, "q-neurons-acts") for x in cat.values())
    unit_parts = [f"MLP neurons ({poles})", "attention heads"]
    if fam in DELTANET:
        if has_syn_ov:
            unit_parts.append("OV neurons (gated mixer channels and synthetic ICA channels on ungated softmax layers, two poles each)")
        else:
            unit_parts.append("OV neurons (the output channels of the gated mixers, two poles each)")
    elif has_ov:
        unit_parts.append("synthetic OV neurons (per-head ICA output channels, two poles each)")
    if has_qk:
        unit_parts.append("QK neurons (Gated DeltaNet memory slots)")
    if has_kq:
        unit_parts.append("K and Q neurons" if fam == "sprout-1.1" else "synthetic K and Q neurons")
    units = listing(unit_parts)
    media_intro = ("\n\nGemma 4 takes images and sound too, so each of its neurons is also read through lenses fitted on images "
                   "and sounds, and against labelled images and sounds." + media_whose(f, "catalog")) if media else ""
    causal = (f"{x['causal_picks']:,} of {name(lead)}'s MLP neurons" if "causal_picks" in x else "32 random MLP neurons a layer")
    media_files = ("\n- `<model>/media/{image,audio}_docs.parquet` (`media-image-docs`, `media-audio-docs`): each image or "
                   "sound document's `source`, `labels`, `caption`, `ref` (JSON: the dataset, config, split and revision, "
                   "the row's own identifiers, the media file's path and its bytes' SHA-1) and `link`. The images and "
                   "sounds are not re-hosted; `data/corpus/media-<modality>.provenance.json` on GitHub lists every source "
                   "with its license.") if media else ""
    media_load = (f'\n\nimage = pd.read_parquet(f"{{base}}/mlp_neurons/image/L33.parquet").query("unit == 6099 and pole == 1").iloc[0]\n'
                  f'docs = pd.read_parquet(f"{{base}}/media/image_docs.parquet")\n'
                  'image[["label", "labels_str", "text_fire_rank"]], docs.loc[image["top_doc"][:4], ["labels", "link"]]') if media else ""
    gated_ov = [l for l, g in enumerate(geometry.layout(lead)) if g.gated or g.deltanet]
    ov_l = gated_ov[-1] if gated_ov else x["layers"] - 5
    ov_load = (f'\nov = pd.read_parquet(f"{{base}}/ov_neurons/reads/L{ov_l:02d}.parquet")\n'
               'ov.query("head == 0 and pole == 1")[["channel", "value_S_str", "gate_S_str", "write_R_str"]]') if fam in DELTANET else ""
    if fam in DELTANET and config_rows(x, "qk-neurons-acts") and qk_neurons.layers(lead):
        ql = max(qk_neurons.layers(lead))
        ov_load += (f'\nqk = pd.read_parquet(f"{{base}}/qk_neurons/firings/L{ql:02d}.parquet")\n'
                    'qk.query("head == 0 and pole == 1 and side == \'q\'")[["channel", "card_write_R_str", "src_contexts"]]')
    if config_rows(x, "k-neurons-acts"):
        from neuron_lens.units import kq as kq_neurons
        kl_list = kq_neurons.layers(lead)
        kl = kl_list[-1] if kl_list else mid
        ov_load += (f'\nk = pd.read_parquet(f"{{base}}/k_neurons/reads/L{kl:02d}.parquet")\n'
                    'k.query("head == 0 and pole == 1")[["channel", "read_S_str", "read_R_str", "beta"]]')
    limits_media = ("\n- Media labels name what a whole image or sound is about, not each patch or frame; media reads lose "
                    "fidelity with depth (§16).") if media else ""
    limits_ov = ""
    if fam in DELTANET:
        limits_ov = (
            "\n- A DeltaNet channel's value row stands in for a token held over its convolution's window, and what its "
            "value reads miss may be what the delta rule does between writing and reading (§31)."
        )
        if has_qk:
            limits_ov += (
                " A QK neuron's write is its slot's content, read from its firings, not its weights; its two columns are "
                "labelled together, and only about one in seven was rated clean blind (§34)."
            )
    media_lic = (" The media documents' labels and captions come from their source datasets, under those datasets' terms "
                 "(some non-commercial); the images and sounds themselves are only linked.") if media else ""
    dtype = {"daughter": "fp32", "pythia": "fp16"}.get(fam, "bf16")
    acts_corpus = (
        "Over every document of three slices of 128-character generated Chinese poems, in fp32: `free`, `prompted`, "
        "and `dialogue` (`docs.parquet`)."
        if fam == "daughter" else
        f"Over every document of four slices, up to 256 tokens each, in {dtype}: DCLM held out from the lens corpus, "
        "FineWeb-2 Chinese, codeparrot Python, and UltraChat dialogues (`docs.parquet`)."
    )
    drivers_corpus = (
        "Every kept character at position 24 of 8 generated Chinese poems (`free`, `prompted`, and `dialogue`), "
        "averaged over them, in fp32: `drivers` are the 64 characters with the largest activation at the character "
        "itself, `drivers_sum` summed over it and the 16 positions after. Values are times the pole's sign (§7)."
        if fam == "daughter" else
        f"Every kept token at position 24 of 8 real documents (4 web, 2 code, 2 chat), averaged over them, {dtype}: "
        "`drivers` are the 64 tokens with the largest activation at the token itself, `drivers_sum` summed over it "
        "and the 16 positions after. Values are times the pole's sign (§7)."
    )
    causal_ctx = "16 64-character generated Chinese poetry contexts" if fam == "daughter" else "16 64-token DCLM contexts"
    causal_dtype = dtype
    limits_corpus = (
        "- One model; the text and copy-head lenses are fitted on 128-character Chinese poems generated by "
        "`Sauers/daughter-eim1`.\n"
        "- Activation statistics come from fp32 passes over 128-character generated Chinese poems (`free`, `prompted`, "
        "and `dialogue`); top firings are one per document."
        if fam == "daughter" else
        f"- One family; the text lenses are fitted on English-heavy web text"
        f"{', the media lenses on COCO photos and ESC-50 sounds' if media else ''}.\n"
        f"- Activation statistics come from {dtype} passes over documents of up to 256 tokens; top firings are one per document."
    )
    ungated = fam in ("pythia", "daughter")
    lens_sites_desc = (
        "Because Sprout 1.1 uses Block Attention Residuals (BAR), the R-lens records four sites per layer "
        "(`out`, `mid`, `in`, `attn`) and the S-lens two (`mid`, `out`)."
        if fam == "sprout-1.1" else
        "Because Pythia uses parallel attention and MLP blocks, both sublayers read the same block input "
        "(`mid[L]`, equal to `out[L − 1]`) and both write to layer `L`'s output (`out[L]`). `out` reads MLP outputs, "
        "attention outputs and the next layer's inputs; `mid` reads MLP inputs (the shared block input)."
        if fam == "pythia" else
        "Each is fitted at two points of every layer: `out`, the layer's output, and `mid`, its MLP input (after "
        "attention). `out` reads MLP outputs and attention inputs; `mid` reads MLP inputs and attention outputs."
    )
    mlp_read_what = (
        "an MLP neuron's read direction (single input projection row; `+1` pole only)"
        if ungated else
        "an MLP neuron's read direction `â ± b̂`"
    )
    mlp_read_where = (
        "layer `L`'s `mlp_router` output" if fam == "sprout-1.1" else
        "layer `L`'s shared block input (`mid`)" if fam == "pythia" else
        "layer `L`'s MLP input"
    )
    head_write_where = (
        "layer `L`'s cell accumulator after the mixer" if fam == "sprout-1.1" else
        "layer `L`'s output (beside the MLP's write)" if fam == "pythia" else
        "layer `L`'s MLP input"
    )
    ov_lens_rows = ""
    if has_ov:
        ov_in_where = "layer `L`'s `attn_router` output" if fam == "sprout-1.1" else "layer `L − 1`'s output"
        if fam in DELTANET:
            ov_lens_rows = (
                f"\n| an OV neuron's value and gate rows | {ov_in_where} | `value_R`, `gate_R` | `value_S`, `gate_S` |"
                f"\n| an OV neuron's write | {head_write_where} | `write_R` | `write_S` |"
            )
        else:
            ov_lens_rows = (
                f"\n| a synthetic OV neuron's value row | {ov_in_where} | `value_R` | `value_S` |"
                f"\n| a synthetic OV neuron's write | {head_write_where} | `write_R` | `write_S` |"
            )
    mlp_write_of = "the write `w` (`+W_down[:, n]`, `+1` pole only)" if ungated else "the write `w` (`±W_down[:, n]`)"
    mlp_read_r_of = (
        "the single input projection row `â` (`+1` pole only, ungated) as a vector through the Hessian-floored "
        "R-lens read metric, `L (Lᵀ Q L + ν̄_R I)^−½ Lᵀ â` (§29)"
        if ungated else
        "the read direction as a vector through the Hessian-floored R-lens read metric, "
        "`L (Lᵀ Q L + ν̄_R I)^−½ Lᵀ (â ± b̂)` (§29)"
    )
    mlp_reads_note = (
        "Each MLP is ungated (`+1` pole only, no `â ± b̂` gate/up pair): `â` is the neuron's single input projection "
        "row times the MLP input norm's weight (a covector at unit length in the residual's metric), read on its "
        "positive side alone; `cos_gate_up` and `cos_write_up` are NaN, and `cos_write_gate` is the cosine in the "
        "metric of the write with `â` (§6). Also per row: `w_norm`, `null_share` (the share of the write in the "
        "bottom 1% of singular directions of `W_U diag(γ)`, where entropy neurons write; Stolfo et al. 2024) and "
        "`vocab_skew`, `vocab_kurt` of `W_U · norm(w)` (Gurnee et al. 2024's prediction and suppression neurons)."
        if ungated else
        "`â` and `b̂` are the neuron's gate and up rows times the MLP input norm's weight (covectors, what the "
        "activation applies to the residual), at unit length in the residual's metric: `â ± b̂` is a heuristic "
        "direction for each pole; a pole whose top firings ride the activation's negative lobe (`acts`' `neg_lobe` "
        "past a half; §7) reads the up row alone, `∓b̂`, because the activation is nearly flat there. Also per row: "
        "`w_norm`, `cos_gate_up`, `cos_write_gate`, `cos_write_up` (the cosine in the metric of the pole's write with "
        "the gate and up rows, each on the side its firings sit, positive where it writes toward them; §6), "
        "`null_share` (the share of the write in the bottom 1% of singular directions of `W_U diag(γ)`, where entropy "
        "neurons write; Stolfo et al. 2024) and `vocab_skew`, `vocab_kurt` of `W_U · norm(w)` (Gurnee et al. 2024's "
        "prediction and suppression neurons)."
    )
    lic_corpora = (
        "Its `contexts` quote short excerpts of 128-character Chinese poems generated by "
        "[`Sauers/daughter-eim1`](https://huggingface.co/Sauers/daughter-eim1) (`free`, `prompted`, and `dialogue` slices)."
        if fam == "daughter" else
        "Its `contexts` quote short excerpts of the activation corpora, which keep their own terms:\n"
        "[DCLM](https://huggingface.co/datasets/HuggingFaceFW/dclm_100BT-shuffled) (CC BY 4.0),\n"
        "[FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (ODC-By 1.0),\n"
        "[codeparrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) (code from public GitHub repositories,\n"
        f"under their licenses) and [UltraChat-200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (MIT).{media_lic}"
    )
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

Every table is one viewer config (e.g. `units`, `graph`, `mlp-neurons-reads`, `heads-acts`, `tokens-units`), with one
split per model (`split="{lead_split}"`, etc.):

{tables_table(fam, f)}

The lenses are {repo_link(lrepo)} at revision `{lens_rev}`. Code, methods and findings (cited here as §N) are on
[GitHub](https://github.com/stdlogits/neuron-lens). The other families' catalogs: {other_families(fam, True)}.

## The lenses

- The **R-lens** reads what a vector makes the model say: `softmax(W_U · norm(J_L x))`, with `J_L` the averaged
  Jacobian from layer `L` to {"the readout router's output" if fam == 'sprout-1.1' else "the final layer's output" if fam == 'daughter' else "the penultimate layer's output"}, read with the model's final norm and unembedding{' (§30)' if fam not in ('sprout-1.1', 'daughter') else ''}{' and its softcap, `30 · tanh(x / 30)`' if gemma else ''}.
- The **S-lens** reads which input tokens put a vector there: token `v` scores `c · K_L (W_E[v] − mean(W_E))`, with
  `K_L` the averaged Jacobian from the embeddings to layer `L`.

{lens_sites_desc}{" Gemma 4's image and audio lenses are fitted the same way on images and sounds." if media else ""}

| what | where it is | R-lens read | S-lens read |
|---|---|---|---|
| an MLP neuron's write | {"layer `L`'s cell accumulator after the MLP" if fam == 'sprout-1.1' else "layer `L`'s output"} | `write_R` | `write_S` |
| {mlp_read_what} | {mlp_read_where} | `read_R` | `read_S` |
| what a head reads | {"layer `L`'s `attn_router` output" if fam == 'sprout-1.1' else "layer `L − 1`'s output"} | a late query (`qk_self_R`) | the token's footprint (keys and values of `ov_*`, `qk_*`) |
| what a head writes | {head_write_where} | `ov_R` | `ov_S` |{ov_lens_rows}

## Which read to use where

No read works at every depth. A reading plan (`plans.PLANS` on GitHub, §8) names the most coherent read at each depth of
a model, and its edges cut the depth bands the labels and neuron-lens.com use; a model without one is cut into quarters.
Plans are priors: a description weighs a unit's reads, contexts and drivers together.

{plans_text(f) or 'No model here has a reading plan yet.'}

{census_text(fam, f)}

## Conventions

{conventions_text(fam, f)}

## MLP neurons

### `mlp-neurons-reads`: weight-only reads

| columns | read | of |
|---|---|---|
| `write_R`, `write_R_z` | the R-lens, `softmax(W_U · norm(J^out_L w))`; `_val` are probabilities {'(to the readout router\'s output across all layers)' if fam == 'sprout-1.1' else '(to the final layer\'s output)' if fam == 'daughter' else '(the logit lens from the penultimate layer on)'} | {mlp_write_of} |
| `write_S`, `write_S_z` | against the S-lens's footprints at the layer's output, through the embedding-Gram polar whitener `(K Γ_E Kᵀ + ν̄_S I)^−½` (with Hessian noise floor `ν̄_S` from `s-lens/hess.pt`): input tokens whose footprint the write imitates | the write |
| `write_orth_R`, `write_orth_S`, each with `_z` | the same two lenses | the write with its components along the read rows removed (oblique, in the metric): what it adds beyond anything it reads (§6; the idea is [Matthew Khoriaty](https://www.lesswrong.com/users/matthew-khoriaty)'s) |
| `read_R`, `read_R_z` | the R-lens from the MLP input: what the residual says when it drives the pole | {mlp_read_r_of} |
| `read_S`, `read_S_z` | the S-lens to the MLP input: input tokens that drive the pole | the read direction |

{mlp_reads_note}{chr(10) + chr(10) + '![Read signal by rank](figures/12_rank_depth.png)' if fam == 'qwen3' else ''}

### `mlp-neurons-acts`: activation statistics

{acts_corpus}

- `act_top`: the median of the {TYPICAL} top firings, the pole's typical high activation; `act_max`.
- `rate`: the share of positions past `act_top / 4`, from exact counts on a quarter-octave grid (linear between its
  points); `rate_<slice>` per slice; `pos_share`: where the pole's sign holds; `q50`-`q999`: quantiles of the activation
  times the pole's sign, from the same counts; `mean`, `std`.
- `top_doc`, `top_pos`, `top_val`, `top_gate` (the gate pre-activation there): the {TOP} top firings; `neg_lobe`, the
  share of them on the activation's negative lobe; `peak_tokens`, `next_tokens` (the tokens after the firings),
  `peak_ngrams` (top multi-token triggers ending at or preceding the firings — bigrams, 1- and 2-skip bigrams,
  preceding bigrams and trigrams — ranked by count and corpus enrichment lift) and the
  first 5 `contexts`; `cur_mode`, `next_mode`, `ngram_mode` (and `ngram_lift`), the share of the firings on the most
  common peak token, next token, or multi-token trigger. A pole with `act_top` below its layer's `silent_floor`
  (`0.05` on pre-norm MLP/OV layers, or `0.05 × min(1, median(act_top))` on post-norm/peri-norm layers and non-MLP/OV
  sites; recorded per layer in `layers.parquet`'s `silent_floor_*` and pre-evaluated in `units.parquet`'s `silent`) is
  near-silent.
- `first_max`, `first_tokens`, `first_chat`: the first position (left out above, where the attention sink forms), where
  activations depend on the token alone: the largest over every kept token, the 3 tokens that reach it, and the value on
  the chat transcript's opening token (§2).{chr(10) + chr(10) + '![Activation scale and quiet poles by layer](figures/06_activations.png)' if fam == 'qwen3' else ''}

### `mlp-neurons-drivers`: exact token drivers

{drivers_corpus}{chr(10) + chr(10) + '![Which reads name the exact drivers](figures/11_drivers.png)' if fam == 'qwen3' else ''}
{labels_text(fam, f)}
### `mlp-neurons-firings`: reads at the firings and aggregate source shares

The residual at a pole's {TOP} top firings, averaged (each firing scaled by its residual's RMS) and read through the lenses,
§6: `before_R`, `before_S`, the residual entering the MLP, through `mid`: what the pole's input holds where it fires;
`mlp_R`, `mlp_S`, the layer's whole MLP output there, through `out`: what the layer writes when the pole fires, the pole
and the neurons firing with it; and `pred`, the model's mean next-token logit there. The `_S` reads meet the footprints
through the lens's polar factor, as `write_S`. Each has a `_z` variant across the layer's poles that fired. `n_firings`:
how many firings went in; a pole with none has `−1`, NaN and empty previews. `parallel`, `orthogonal`, means over the
firings: how much the pole's write amplifies (positive) or suppresses (negative) the part of the residual it reads, as a
multiple of that part, and how much it adds off that direction, on the same scale.

Folded into the same table at each pole's first 5 top firings: the exact RelP split of its activation over the embedding,
heads, earlier MLP neurons and constant terms (`emb_share`, `head_share`, `mlp_share`, `const_share`, `n_contexts`; §12).
All unit-to-unit links (wired-to weight edges, driven-by upstream units, and fires-with co-firing poles) live in the
unified `graph` table below.

## Catalog index (`units`) and circuit graph (`graph`)

### `units`: all-sites catalog index

`<model>/units.parquet` (default viewer config `units`) collects one lightweight row per unit across every site (`mlp`,
`ov`, `qk`, `k`, `q`, `head`, `expert`) in viewer-first column order:

1. **Identity & status:** display `unit_id` (uses Unicode minus `−`, `U+2212`, so SQL queries should filter by
   `(site, layer, unit, pole)`), canonical primary key `(site, layer, unit, pole)`, `depth_band`, `live`, and
   pre-evaluated `silent`.
2. **Labels & compact previews:** normalized labels when present (`label_in`, `label_aux`, `label_out`, `label_conf`,
   `labelled_on`), depth-plan reads (`plan_in_str`, `plan_out_str`), `peak_tokens`, `peak_ngrams`, `ngram_lift`,
   `drivers_str`, and top-8 lens previews (`in_S_str`, `in_R_str`, `out_R_str`, `out_S_str`, `aux_str`).
3. **Activity & structure:** `act_top`, `act_max`, `rate`, `cur_mode`, split `next_mode` (token-after mode) and
   `src_mode` (attended-token mode for heads), `w_norm`, and structural indices (`head`, `channel`, `kv_head`).
4. **Lineage (when present):** folded pruning counterparts (`parent_unit`, `parent_status`, `child_unit`, `child_status`).
5. **Graph degrees & hubness:** `deg_in_weight`, `deg_out_weight`, `hub_weight_out` (counting both `weight` and
   `bilinear_M` K↔Q pairings), `deg_in_ctx`, `hub_ctx_out` (unbounded count of downstream units driven via
   `context_driven`, `context_through`, or `context_feed`, excluding `context_match`/`context_with`),
   `max_push_in`, `max_push_out`, `max_share_in`, `max_share_out`.

How each site maps into `units.parquet`'s shared columns:

| `site` | `in_S_str` / `in_R_str` | `aux_str` | `out_R_str` / `out_S_str` | `drivers_str` | `peak_tokens` | `next_mode` / `src_mode` | `label_in` / `label_aux` / `label_out` |
|---|---|---|---|---|---|---|---|
| `mlp` | `read_S` (or `read_S_z` when planned) / `read_R` | *(empty)* | `write_R` / `write_S` | `drivers` | peak tokens | `next_mode` / `NaN` | `fires` / *(empty)* / `writes` |
| `ov` | `value_S` / `value_R` | `gate_R` (or `gate_S`) | `write_R` / `write_S` | `drivers` | peak tokens | `next_mode` / `NaN` | `fires` / `attends` / `writes` |
| `qk` | key `read_S` / `read_R` | query `read_R` (or `read_S`) | query firing `write_R` / `write_S` | key `drivers` | key peak tokens | key `next_mode` / `NaN` | `key` / `query` / `writes` |
| `k` | `read_S` / `read_R` | *(empty)* | firing `write_R` / `write_S` | `drivers` | peak tokens | `next_mode` / `NaN` | `fires` / *(empty)* / `matched` |
| `q` | `read_S` / `read_R` | *(empty)* | firing `write_R` / `write_S` | `drivers` | peak tokens | `next_mode` / `NaN` | `fires` / `attends` / *(empty)* |
| `head` | `qk_S` / `qk_self_R` | *(empty)* | `ov_R` / `ov_S` | `drivers` (query) | query peak tokens | `NaN` / `src_mode` (attended) | `fires` / `attends` / `writes` |
| `expert` | `router_S` (or `router_S_z` when planned) / `router_R` | *(empty)* | `ov_R` / `ov_S` | `drivers` (output) | peak tokens | `next_mode` / `NaN` | `fires` / `routed` / `writes` |

### `graph`: unified inter-unit circuit graph

Every inter-unit link across the model — weight wiring, bilinear `M` K↔Q pairings, in-context RelP drivers, intra-layer
K/Q/QK → OV read-through and feeds, K↔Q attention matches, and co-firing lift — lives in one canonical 14-column table
(`<model>/graph/L<m>.parquet`, coalesced by destination layer, sorted by
`(dst_site, mechanism, dst_layer, dst_unit, dst_pole, channel, rank_in, rank_out)` with `null` ranks last; `value` and
`aux` are `float32` rounded to 10-bit `tf32` mantissa precision via `round_tf32`, stored with `zstd` level 3 and
`BYTE_STREAM_SPLIT`):

`src_site`, `src_layer`, `src_unit`, `src_pole`, `dst_site`, `dst_layer`, `dst_unit`, `dst_pole`, `channel`,
`mechanism`, `value`, `aux`, `rank_in`, `rank_out`.

- **Sites (`src_site`, `dst_site`):** `mlp`, `ov`, `qk`, `k`, `q`, `head`, `expert` (`pole` is `+1`/`−1` for signed
  sites, and strictly `0` for unsigned `head` and `expert`; shared-sign weight edges into an OV gate emit both `+1` and
  `−1` so edges join 1-to-1 with `units` and `context_driven`).
- **Ranks (`rank_in`, `rank_out`):** nullable `int16` (`0..63` in the destination's incoming list or source's outgoing
  list, `null` when one-sided).
- **Mechanisms (`mechanism`):**
  - `weight`: direct weight edges (`scripts/pipeline/edges.py`, §12) in the receiving residual metric above the
    `5/√d` (or Haar tail-matched Frobenius) floor; `value` is modelled RMS `push`, `aux` is `cos`, and mutual in/out
    edges are deduplicated into one row with both `rank_in` and `rank_out`. Note that `value` and `aux` are **signed**
    for pole-to-pole edges (negative when suppressing) and **unsigned** (Frobenius RMS push) when an unsigned `head` or
    `expert` participates — rank weight edges with `ORDER BY rank_in` or `ABS(value) DESC` rather than raw `value DESC`.
  - `bilinear_M`: K↔Q pairings (`src_site="k"`, `dst_site="q"`, `channel="pair"`) through the bilinear attention matrix
    `M = scale · B_h` on natural bilinear layers (Sprout 1.1) or `M = scale · Bᵀ R̄ A` on fitted ICA layers; `value` is
    `|M|`, deduplicated across both sides' top {TOP} lists.
  - `context_driven`: exact residual-stream RelP attribution (`value = mean share`) from upstream units (`mlp`, `head`,
    `ov`) over the destination unit's first 5 top firings.
  - `context_through`: intra-layer attention/DeltaNet routing (`src_site` in `qk`, `k`, `q`; `dst_site="ov"`;
    `channel="through"`) over the OV neuron's first 5 top firings (`value = mean share`).
  - `context_feed`: intra-layer first-order share of OV output squared norm (`value = share`, `rank_out = 0..63`) fed by
    a `qk`, `k`, or `q` neuron into same-layer OV neurons (`channel` in `"k"`, `"q"`).
  - `context_match`: in-context K↔Q matches (`src_site="k"`, `dst_site="q"`, `channel="k_match"` or `"q_match"`);
    `value` is mean `partner_share` over matched top firings, `aux` is hit rate. Because both directions are stored
    separately, filter `AND channel = 'q_match'` when tracing backward from a Q neuron's top firings to the K neurons it
    matched, and `AND channel = 'k_match'` when tracing forward from a K neuron's top firings to the Q neurons that
    matched it.
  - `context_with`: earlier MLP neuron poles active at `act_top / 4` or more at the destination unit's first 5 firings;
    `value` is `lift` over overall `rate`, `aux` is co-firing rate `co`.
{ov_neurons_text(fam, f)}{qk_neurons_text(fam, f)}{kq_neurons_text(fam, f)}{experts_text(f)}{heads_text(fam, f)}{tokens_text(fam, f)}{media_text(fam, f)}
## Plain files & metadata

Per model folder:

- `units.parquet` (`units`): unified lightweight index across all sites (activity scalars, `silent` flags, top-8 previews,
  labels, and graph degrees/reverse hubness).
- `layers.parquet` (`layers`): one row per decoder layer with geometry (`layer_type`, `deltanet`, `gated`, `bilinear`,
  `sparse`, `parallel`, `gate_act`, head counts and dims, `mlp_width`, `n_experts`), unit widths and basis kinds
  (`ov_basis_kind`, `kq_basis_kind`, `rotary_dims`), `depth_band`, reading plan (`plan_*`), per-site silent floors
  (`silent_floor_mlp`, `silent_floor_ov`, `silent_floor_qk_k`, `silent_floor_qk_q`, `silent_floor_k`, `silent_floor_q`),
  measured residual RMS scales (`rms_in`, `rms_mid`, `attn_scale`, `mlp_scale`, `layer_scalar`), and BAR routing stats
  (`bar_attn_gain`, `bar_mlp_gain`, `bar_rw_attn`, `bar_rw_mlp`). See `manifest.json` and the Parquet schema metadata
  for the full column inventory (norm flags, sliding window, expert widths, and per-site unit counts).
- `manifest.json`: self-contained model and format v4.0 metadata (geometry, depth bands, lens provenance, sites,
  encoding, graph codebook, and table inventory).
- `docs.parquet` (`docs`): each activation document's `slice`, its `line` in the slice's file and its length. The slices'
  sources, revisions and row ids are in `data/corpus/act-<slice>.provenance.json` on GitHub: the corpus is not re-hosted
  here.
- `token_counts.pt`: `counts[v]`, how often token `v` occurs in the activation corpora (`by_slice` per slice).
- `causal/causal.pt`: the causal sample (§3), {causal}, 32 random per layer and named ones. Per neuron and
  pole: `steer` `[neuron, pole, dose, vocab]`, the mean change in log-probs over positions 16-63 of {causal_ctx}
  (`contexts`) when the write is added there at 1× and 4× `alpha` (the pole's `act_top`); `ablate_pos` and
  `ablate_win`, clean − ablated log-probs with the neuron zeroed at its peak in its first 8 top documents, at that
  position and summed over the next 8; `top_doc` (rows of `docs.parquet`) and `top_pos`, where each of those ablations
  was made (−1 where the pole never fired); `dlogp_next`, the next token's change per document; `fired`, the activation
  there. Every input is in the file, so it can be re-measured from it alone. {causal_dtype}; weak effects differ by device (§3).{media_files}
{particulars_catalog(fam, f)}
## Loading

With `datasets` (one config per table, one split per model):

```python
from datasets import load_dataset

units = load_dataset("{dset}", "units", split="{lead_split}")
graph = load_dataset("{dset}", "graph", split="{lead_split}")
```

With DuckDB (query `graph/L*.parquet`, `units.parquet`, and `tokens/units.parquet` directly over `hf://`; use explicit
column equality predicates so DuckDB enables dynamic row-group pushdown, and filter by `(site, layer, unit, pole)`
rather than `unit_id`, which uses Unicode minus `−`, `U+2212`):

```sql
-- Top incoming circuit edges into L{mid} mlp0 + with upstream previews:
SELECT g.src_site, g.src_layer, g.src_unit, g.src_pole, g.mechanism, g.value, u.plan_out_str
FROM read_parquet('hf://datasets/{dset}/{x['dir']}/graph/L{mid:02d}.parquet') g
JOIN read_parquet('hf://datasets/{dset}/{x['dir']}/units.parquet') u
  ON u.site = g.src_site AND u.layer = g.src_layer AND u.unit = g.src_unit AND u.pole = g.src_pole
WHERE g.dst_site = 'mlp' AND g.dst_unit = 0 AND g.dst_pole = 1
ORDER BY g.mechanism, g.rank_in NULLS LAST
LIMIT 20;

-- Top units writing a token (via the inverted token -> units index):
SELECT tu.site, tu.rank, u.unit_id, u.depth_band, tu.value, u.plan_in_str, u.plan_out_str
FROM read_parquet('hf://datasets/{dset}/{x['dir']}/tokens/units.parquet') tu
JOIN read_parquet('hf://datasets/{dset}/{x['dir']}/units.parquet') u
  ON u.site = tu.site AND u.layer = tu.layer AND u.unit = tu.unit AND u.pole = tu.pole
WHERE tu.token_str = '{'月' if fam == 'daughter' else ' Paris'}' AND tu.role = 'write_R_z'
ORDER BY tu.site, tu.rank
LIMIT 20;
```

With pandas (per-layer shards):

```python
import pandas as pd

base = "hf://datasets/{dset}/{x['dir']}"
reads = pd.read_parquet(f"{{base}}/mlp_neurons/reads/L{mid:02d}.parquet")
reads.query("unit == 0 and pole == 1")[["write_R_str", "read_R_str", "read_S_str"]]
heads = pd.read_parquet(f"{{base}}/heads/reads.parquet").merge(
    pd.read_parquet(f"{{base}}/heads/acts.parquet"), on=["site", "layer", "unit", "pole", "kv_head"])
heads.query("layer == {mid} and unit == 0")[["ov_R_str", "qk_S_str", "duplicate", "contexts"]]{ov_load}{media_load}
```

## Limits

{limits_corpus}
- The tests are token-level, over at most 64 firings per unit and 64 exact drivers per pole. A read can be right about a
  concept that shows in no single token (§8).
- Heads are read through their circuits one token at a time: a head whose role depends on the query's context, or on
  position alone, is read only through `acts`.{limits_media}{limits_ov}

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The catalog is derived from the models above {model_license_note(fam)}. {lic_corpora}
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

