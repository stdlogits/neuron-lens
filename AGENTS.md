# AGENTS.md

Notes for coding agents and contributors: how the repo is put together and the points that are easy to miss from the
code alone. [README.md](README.md) is the overview (its Reproducing section has the pipeline's commands and costs),
[docs/design.md](docs/design.md) the methods and each model family's differences, [docs/findings/](docs/findings/README.md)
the results and their limits (an index and a document per topic), and
[docs/for-ai-assistants.md](docs/for-ai-assistants.md) the outward-facing summary.
The findings are the place to look before saying what a neuron or a lens does.

## What this is

A catalog of what every MLP neuron, attention head, and mixer channel (OV, QK, K and Q neurons) of nine open model
families means. Each unit is read three ways: from its weights through two lenses (the R-lens, forward to the output;
the S-lens, back to the input embeddings), from its activations over a large corpus (rate, strength, top firings,
`peak_ngrams`), and from its exact token drivers. Mixer output channels (gated or per-head synthetic ICA) are OV
neurons, Gated DeltaNet's key/query memory slots are QK neurons, and softmax/bilinear key and query channels (natural on
Sprout 1.1 or block-split RoPE/NoPE ICA bases) are K and Q neurons; each kept token's embedding and unembedding rows are
read end to end. Units with a reading plan (`plans.PLANS`) also get labels in words. Qwen3-8B and Gemma 4 12B (text,
images and sound) are read in the most depth; the Qwen3 ladder, Qwen3.5, Qwen3-30B-A3B, OLMo 3, Olmo Hybrid, Olmicro,
Pythia, Sprout 1.1 (`btga-bgdn-{pico,nano,micro}` 266M–903M and `tga-micro` 898M) and Daughter (EIM1) run through the
same stages. `NEURON_LENS_MODEL` selects the model for every stage (Qwen3-8B by default). `scripts/release/publish.py`
publishes the lenses and the v4.0 catalog on the Hugging Face Hub, two repos per family (`stdlogits/rs-lenses-<family>`,
`stdlogits/neuron-lens-<family>`), one card per repo covering the family's models.

## Layout

- `neuron_lens/`, the package (plus top-level `device.py` for shared CUDA/MPS/CPU device selection, cache clearing,
  sync, fp64 fallback and memory sizing, and `paths.py` for paths, `atomic_save` and `detach`). RelP derivative rules,
  linearized layer maps, and CUDA/MPS kernels come from `relp`; R/S Jacobian transport, pure-tensor residual metrics,
  and batched FastICA come from `rslens`; Sprout 1.1's HF modeling comes from `sprout-lm[hf]` (registered with
  `transformers` Auto classes on `import neuron_lens`):
  - `estimator/`: `metric.py` (Hub/disk covariance loading, residual-covariance collection, and zero-tuning model-bound
    `embed_gram` / `readout_gram` / `polar` / `read_metric` wrappers layered over `rslens.metric`) and `lenses.py`
    (fits of record, raw/conditioned lens & R/S Hessian loaders, lens specs for the checks, and Drowse export layered
    over `rslens.transport` and `rslens.hessian`);
  - `models/`: `registry.py` (family routing, Hub homes, config predicates, model loading and logits), `anatomy.py`
    (re-exports module-tree anatomy from `relp.adapters` and adds checkpoint-only weight-name resolution via meta
    skeletons), `geometry.py` (`Layer`, `layout`, pole/centring properties, head/expert IDs and grids, RoPE
    frequencies), `projections.py` (checkpoint OV/QK/DeltaNet/embedding/norm extractors and live-module hooks),
    `weights.py` (named tensors without loading the model), `experts.py` (sparse MLPs), `plans.py` (reading plans and
    depth bands), and `custom/` (local HF custom models: `custom/olmicro.py` and `custom/daughter/{modeling,reads}.py`,
    registered on import);
  - `units/`: `mlp.py` (MLP poles' read and write directions), `ov.py` (a gated or ICA-basis mixer's output channels as
    units), `qk.py` (a Gated DeltaNet's key and query channels as units, the delta rule run exactly and its reads split
    over writers), `kq.py` (softmax K and Q channels as units with block-split RoPE/NoPE ICA bases backed by
    `rslens.ica`), `heads.py`, `basis.py` (shared fitted-basis persistence for `kq` and `ov`), `readout.py`;
  - `sources/`: `fp32.py`, `stream.py` (residual decomposition core plus `relp`-backed single-layer `attention_map`),
    `mlp.py`, `heads.py`, `ov.py`, `qk.py`, `fused.py` (shared single-pass extraction across `heads,ov,qk,kq`),
    re-exported at `neuron_lens.sources`;
  - `data/`: `corpus.py`, `catalog.py` (layout, kept tokens, table helpers; `python -m neuron_lens.data.catalog`
    browses it), `graph.py` (unified 14-column inter-unit circuit graph `graph/L*.parquet`, `tf32`-in-`fp32`, part
    staging and coalescing), `metadata.py` (`layers.parquet`, `manifest.json`, `units.parquet` and `tokens/units.parquet`
    schemas, `GRAPH_CODEBOOK`), `firings.py`, `stats.py`, `ngrams.py`, `known.py`, `media.py`, `media_sets.py`.
- `scripts/pipeline/`: the pipeline stages — `lens_corpus.py`, `fit_lenses.py`, `act_corpus.py`, `token_counts.py`,
  `export_rlens.py`, `fit_bases.py`, `activations.py`, `firings.py`, `drivers.py`, `reads.py`, `edges.py`, `tokens.py`,
  `labels.py`, `index.py` (coalesces `graph/L*.parquet`, builds `units.parquet` and `tokens/units.parquet`, writes
  `layers.parquet` and `manifest.json`), `figures.py`, and `media/{activations,tables,optimised}.py` for Gemma 4's
  images and sound.
- `scripts/release/`: `publish.py` plus Hub card rendering split across `cards.py`, `facts.py`, `lens_card.py` and
  `catalog_card.py`.
- `scripts/ops/`: `gpu_box.sh`, `catalog_box.sh`, `fit_queue.sh`, `catalog_queue.sh` and `multi_gpu_queue.sh` for box
  setup and GPU queues. `scripts/prompts/` holds the labellers' prompts and `scripts/fonts/` figure fonts.
- `scripts/checks/`: analyses, each behind a findings or design section. Most read the released tables, so they run
  from the Hub and the model's weights.
- `tests/`: `rslens` / `relp` integration checks against brute-force Jacobians on tiny random models (a file per family,
  a case per architecture), invariants (`test_invariants.py`), and the kernels against their torch references
  (`test_kernels.py` on CUDA, `test_mps_kernels.py` on MPS). They focus on silent errors in hand-written derivatives,
  kernels, and catalog invariants. On a GPU box with `fla` and `causal-conv1d`, transformers' DeltaNet modelling calls
  their CUDA kernels on CPU test tensors, so `tests/test_kernels.py` runs on CUDA boxes and the remaining tests where
  those packages are absent (`pytest --ignore=tests/test_kernels.py`).
- `data/` is ignored except `data/summary/` (compact results and logs, including `release_<model>.json`, what the cards
  say about each model) and the corpora's provenance files. `data/catalog/<model>/` is laid out as the v4.0 release:
  top-level `units.parquet`, `layers.parquet`, `manifest.json`, `docs.parquet`, `graph/L<layer>.parquet`,
  `tokens/{reads,units}.parquet`, plus per-site tables (`mlp_neurons/<table>/L<layer>.parquet`, `ov_neurons/`,
  `qk_neurons/`, `k_neurons/`, `q_neurons/`, `heads/<table>.parquet`, `experts/<table>.parquet`), with the canonical
  `(site, layer, unit, pole)` primary key in front. The dataset card documents every column.

## The two lenses

- **One estimator, two directions.** Both lenses are Jacobians averaged over a corpus and summed over positions (as
  the J-lens is), under RelP's propagation rules. The R-lens transports vectors (what a write makes the model say); the
  S-lens pulls back covectors (which input tokens put a direction there). Summing over positions and RelP are part of
  the definition, not options.
- **Where the R-lens ends:** on standard residual-stream models it ends at the penultimate layer (`n − 2`), fitted on
  the model cut before its last block and read with the model's own final norm and unembedding; from its target on, the
  read is the logit lens (`lenses.means` pads with the identity), because carrying through the last block leans reads
  toward Chinese tokens and noise (findings §30). On BAR models (`sprout-1.1`) it runs to the `readout_router`'s output
  (all `n` layers, adding `r-lens/{in,attn}.pt`); on Daughter (`daughter-eim1`) it runs to the final layer's output
  (`n − 1`, paired with `copy-lens/lens.pt`).
- **Two targets per lens.** `out` reads MLP outputs and attention inputs; `mid` reads MLP inputs and attention outputs
  (a parallel block's heads write at `out`: `lenses.head_write_lens`). A lens read at a point it wasn't fitted for, or a
  borrowed lens (the J-lens, the logit lens) in the catalog, gives a wrong-looking answer that isn't the lens's fault;
  comparisons with borrowed lenses live in the checks.
- **Canonical zero-tuning readout law (vectors, covectors, and Hessians).** Every fit stores raw lenses (`R`, `S`),
  raw streaming within-document U-statistic Hessians (`r-lens/hess.pt`, `s-lens/hess.pt`), and residual covariances
  (`cov.pt`) with zero `floor_frac` constants. Natural-handed reads (`R-out`, `R-residual`, `S-in`) apply two-sided
  `trace_floor` Hessian conditioning (`lenses.conditioned_lens`). Cross-handed reads (`R-in`, `S-out`, `S-residual`)
  use the raw lens paired with its vocab-Gram polar converter floored by the Hessian's trace noise energy:
  `metric.read_metric(model_id, J_raw, s2, sigma_in)` for `R-in` (covector → vector in the residual metric) and
  `metric.polar(model_id, K_raw, sigma_out)` for `S-out` (Euclidean embedding-Gram polar whitener). Pairing a covector
  with a vector needs no metric, and a length the model takes itself (an RMSNorm's rms) stays Euclidean.
- **Reads are scale-free.** A lens read describes a direction, not an effect; effect sizes come from activations
  (`act_top`). Lens probabilities aren't comparable across layers.
- **Which read works where depends on depth.** The S-lens's reads are legible early and fade in the middle, where the
  exact drivers describe the input side better; write reads say what a pole does on average before the motor band and
  what one firing does late. `plans.PLANS` holds each model's reading plan (which input, write and head reads a label
  card shows at each depth), and its edges cut the depth bands every summary uses (`python -m neuron_lens.models.plans`
  rewrites `data/summary/depth.json` after a change). A model that carries another's labels takes its plan too
  (`plans.sibling`: a base its post-trained model's, OLMo 3's and Olmo Hybrid's other checkpoints their labelled one's),
  and a summary cut before that is cut again (`checks/reads_at_firings.py --summary-only`). The plan is a prior: a
  description weighs a unit's reads, contexts and drivers together.
- **The lenses of record** are fitted on DCLM-shuffled by `scripts/pipeline/fit_lenses.py` (the R-lens with `--layers <n − 1>`) with a
  covariance fit and canonical R/S Hessians beside them (`--lens cov,R,S` fits all of them in one pass); split-half
  agreement is their stability measure. The pipeline reads local fits from `data/fits/` when present, else the
  released ones (`lenses.fits`). Replacing a lens means refitting, exporting to a new home under `data/lenses/`,
  rerunning the stages that read lenses (`firings.py --parts mlp`, `reads.py` and after), recording the comparison in findings,
  and releasing. Drowse holds whole-model R-lenses only (`export_rlens.py` refuses the penultimate fit); it loads
  exports and always writes to `local/r` under `$DROWSE_HOME`, so each export gets its own home.

## Reading units

- **Poles.** SwiGLU activations take both signs, so each MLP neuron has a `+` and a `−` pole, read and described apart;
  shards list the `+` poles of every neuron, then the `−` poles. A pole's read direction from the weights is `â ± b̂`
  (a heuristic; activations give the true poles), or the up row alone for a pole whose firings ride SiLU's negative
  lobe. Pythia's GELU and Daughter's ReLU are ungated and give one pole (`pole = +1`).
- **Indices.** MLP neuron `n` is coordinate `n` of `down_proj`'s input. In a sparse layer neuron `e·I + i` is neuron `i`
  of expert `e` (the shared expert last), and its activation includes the routing weight. Qwen3-4B and 0.6B are pruned
  from the 8B and 1.7B, and Qwen3.5-4B and 0.8B from the 9B and 2B, with neurons ordered by the parent's activation, so
  an index range there is a slice by rank (`checks/lineage.py` maps each to its parent; Qwen3.5's pruned models' OV and
  QK neurons keep their parent's indices, and `lineage` gives each its status).
- **OV neurons** (`units/ov.py`, findings §31): in a layer whose mixer output is gated elementwise (or has a fitted ICA
  basis from `fit_bases.py`), unit `n = h · d_head + c` is coordinate `n` of the output projection's input, the gate
  applied, with poles by sign as an MLP neuron's. The gate fixes a channel basis an ungated head lacks. Where gated
  layers differ in width (Olmicro), lists of units number poles on a grid of the widest (`ov.width`), and each layer's
  tables list its own. Heads are to OV neurons as experts are to MLP neurons: the head holds what its channels share
  (pattern, QK reads, the gate's shared direction), and every table an MLP neuron has, an OV neuron has under
  `ov_neurons/`, with the stages' `--site ov` or `--parts ov`. All inter-unit links into and out of OV neurons
  (`weight`, `context_driven`, `context_through`, `context_feed`, `context_with`) live in unified `graph/L*.parquet`.
- **QK neurons** (`units/qk.py`, findings §34): in a standard Gated DeltaNet layer or plain (non-bilinear) Token-Gated
  Attention layer (`sprout-1.1-tga-micro` all 16 layers), unit `n = h · d_k + c` is key head `h`'s channel `c`, a fused
  QK unit whose key (`β̄ k̂_c` on DeltaNet, `k̂_c` on TGA) and query (`q̂_c` times slot size on DeltaNet, `q̂_c` on TGA)
  pair 1-to-1. Its poles are by sign, each with a key side and a query side (on DeltaNet a `−` read mostly retrieves
  the `+` key's content negated; on plain TGA `lag = −1, tap = NaN` and writes/OV feeds use first-order softmax splits).
  In v4.0, `qk_neurons/{acts,drivers,reads,firings}` use long format (`4f` rows/layer with `side = "k" | "q"` and
  unified unprefixed column names, `side="k"` first then `side="q"`), while `labels` and `lineage` stay one row per
  slot pole (`2f` rows/layer, without `side`), with `--site qk`, `--parts qk` or `drivers.py --only qk`. Its read rows
  are fixed; its write is filled in context, so its write reads come from firings (`firings.py`), each query read split
  over the positions that wrote its slot / attended keys (`src_*` in `firings`) and the OV neurons it feeds
  (`context_feed` and `context_through` in `graph/L*.parquet`). It has no weight edges out. A list of QK neuron poles
  numbers them `layer · 2W + n` (`+ W` for the `−` pole); sided rows, the key and query side of each pole, are
  `qk.rows`.
- **K and Q neurons** (`units/kq.py`): natural per-channel key and query units on Sprout 1.1 `btga-bgdn-{pico,nano,micro}`
  (all 16 layers via per-head bilinear QK matrices `B_h`, which split plain TGA/GDN's fused QK channels into separate K
  and Q neurons), and per-head block-split RoPE/NoPE (or shifted/unshifted on Daughter) `logcosh` FastICA bases
  (`kq-basis.pt` via `fit_bases.py`) on softmax attention layers of other families. Stored under `k_neurons/` and
  `q_neurons/` keyed `(site, layer, unit, pole)` with `head` and `channel`; `firings` holds `match_*` positions and
  contexts, while `bilinear_M` K↔Q pairings, `context_match` matches, and `context_feed`/`context_through` into OV
  neurons live in `graph/L*.parquet`.
- **Experts** are units as heads are: every table a head has, an expert has under `experts/` (`activations.py` and
  `drivers.py` collect them with the heads, `firings.py --parts experts`, `edges.py --site experts`,
  `labels.py --side experts`). Its activation is its output's norm, its router read is the margin over the experts'
  mean row (the mean routes nothing and is most of each row), and its mean map is read and factored as a head's OV is.
- **Tokens** (`pipeline/tokens.py`, `tokens/reads.parquet`, `tokens/units.parquet`): each kept token's embedding row
  forward and unembedding row back through the S-lens's map from the embeddings to the R-lens's target (findings §28),
  plus the inverted `token → units` index (`tokens/units.parquet`, built by `pipeline/index.py`) across 5 roles
  (`write_R`, `write_R_z`, `read_S`, `read_R_z`, `drivers`).
- **Index, graph, and metadata** (`pipeline/index.py`, `data/graph.py`, `data/metadata.py`): `units.parquet` collects
  one lightweight row per unit across all sites (labels, previews, activity scalars, `silent` flags, folded lineage,
  graph degrees/hubness); `graph/L<m>.parquet` coalesces every inter-unit mechanism (`weight`, `bilinear_M`,
  `context_driven`, `context_through`, `context_feed`, `context_match`, `context_with`) by destination layer;
  `layers.parquet` records per-layer geometry, basis kinds, plans, per-site silent floors, RMS scales and BAR stats;
  `manifest.json` makes every model folder self-describing.
- **Sprout 1.1 & Daughter (EIM1):** Sprout 1.1 (`btga-bgdn-{pico,nano,micro}` 266M–903M and `tga-micro` 898M) uses
  16-layer Block Attention Residuals (BAR, cell size 4, `r-lens/{lens,mid,in,attn}.pt`, `sigmoid` output gates, natural
  OV + split K/Q channels on `btga-bgdn-*`, natural OV + fused QK channels on all 16 layers of `tga-micro`). Daughter (`Sauers/daughter-eim1`, 639K, 2 layers, shifted half-keys, ungated ReLU, frozen 128-feature
  descriptors, output copy head + `copy-lens/lens.pt`) is evaluated in `fp32` on 128-character generated Chinese poems
  (`free`, `prompted`, `dialogue`) and labelled with Gemini 4 Neon.
- **Heads** sit in a grid of `geometry.max_heads` a layer, and head tables list the heads that exist. A DeltaNet layer's
  heads are its value heads (V heads; attention's are Q heads). A head's keys and values are read with the S-lens; its query with the S-lens, or late in
  the model with the R-lens at the previous layer's output (or `r-lens/in.pt` on BAR models: what the position is about to say).
- **Firings are a sample.** A top firing is one context; a pole's firings need not predict each other, and a write read
  reads forward. A mismatch between a read and a firing's token says little about either on its own, which is why the
  catalog holds population checks (`reads_at_firings`) and no per-unit verdicts. Steering is the causal test of a write.
- **Relations between units,** kept apart in unified `graph/L*.parquet`: wired to (`weight` from weights, plus
  `bilinear_M` K↔Q pairings), driven by (`context_driven`, `context_through`, `context_feed`, `context_match` in
  context), and fires with (`context_with`). Aggregate RelP source shares (`emb_share`, `head_share`, `mlp_share`,
  `const_share`) fold directly into each site's `firings` table. What drives a firing pole is mostly units firing with
  it, which the wiring rarely lists. Two heads meet through a matrix, so there is no signed edge into a head.
- **The token mask.** Every token read covers `catalog.kept()`: tokens seen often enough in the activation corpora,
  without byte-fallback pieces. Undertrained tokens push some early MLP neurons to huge activations.
- **Gemma 4** starts every document with `<bos>`, a sink, so its statistics start at position 1, and its logits pass a
  softcap that R-lens probabilities include.
- **Label cards stay leak-free.** The label checks hold out a unit's top documents past the first `N_CONTEXTS`, so a
  card can't summarize them (no counts or shares over all top documents, no ablation in top contexts), and scoring
  contexts end at the marked token.
- **Descriptions are soft:** weighted labels with a confidence. Outside labels (`known.EXTERNAL`) are cross-references,
  weighed against our reads, activations and causal checks.

## Another model

Stages do not branch on the model: what differs comes from `models/anatomy.py` (`relp.adapters`),
`models/{registry,geometry,projections}.py`, and `units/mlp.py`. Only `relp.adapters.parts` reads a norm by name (`post_attention_layernorm` is the MLP's input norm in
Qwen3 and the attention output's norm in OLMo). Supporting an architecture involves composing its layers from
`relp.layers`'s components (extending `relp` when a component is missing) and adding a test file of tiny random models;
`relp.rules.check_layer` refuses what the components do not cover. Text lenses default to 512 DCLM documents stratified
across 128, 256 and 384 tokens (128-character generated poems for Daughter; findings §33). `docs/design.md` has a
section per family.

## Conventions

- **Single code path.** The codebase keeps one current path rather than compatibility shims for superseded options or
  formats.
- **Unified table format (v4.0).** Every unit table starts with the canonical 4-column primary key
  `(site, layer, unit, pole)` (`pole` is `+1`/`−1` for signed `mlp`, `ov`, `qk`, `k`, `q`, and strictly `0` for unsigned
  `head`, `expert`, `shared_expert`); display `unit_id` uses Unicode minus `−` (`U+2212`), so queries filter on
  `(site, layer, unit, pole)`. A token list is `<name>_ids`, `_val` (`tf32`-rounded `float32`), `_str`; short lists pad
  with −1, NaN and an empty preview. All inter-unit links live in the unified 14-column `graph/L*.parquet` rather than
  per-site wide columns. Parallel sources get parallel names (R and S reads differ only by `_R` / `_S`), each modality
  gets a table, and every model has the same columns and file names. `catalog.TOP` is the length of every stored ranked
  list. A unit's ID is lower case (`L8 mlp344 +`, `ov<n>`, `qk<n>`, `k<n>`, `q<n>`), a block's in capitals, named by the
  weights it owns (`geometry.head_id`): an attention layer's heads are Q heads (`L20Q17`), a DeltaNet's V heads
  (`L21V19`) reading QK heads (`L21QK9`), an expert is an MLP (`L24MLP17`); `KV` is kept for an attention layer's shared
  heads, which aren't catalogued.
- **Test coverage.** The test suite in `tests/` verifies estimator parity, MPS/CUDA kernels, and catalog invariants; CI
  runs the CPU suite as a signal.
- **Findings section numbers are global and stable,** since docstrings, figure footers and the Hub cards cite them as
  "findings §N", naming no document; `docs/findings/README.md` maps each number to its document. New results fold into
  their section or take the next free number in the document they belong to, and removed sections keep their row in the
  index pointing to where they went. Findings record what was measured (setup, results with controls, limits), without
  dates, run costs or earlier versions; compact outputs live in `data/summary/`, figures through
  `scripts/pipeline/figures.py`.

## Running and releasing

- An Apple-silicon Mac runs everything except the large lens fits and GPU passes. Long jobs run detached (`--detach`,
  under `caffeinate` on macOS), log to `logs/`, save periodically and resume when rerun.
- Each GPU job sizes its working set for one full GPU; on shared machines, running two GPU jobs concurrently contends
  for VRAM, and heavy CPU work competes with GPU passes on unified memory.
- **A pilot is a sanity check, one a model family.** The labeller's `pilot` checks the prompt and the parse and prices
  the run; the family's other models price from it (`labels.py submit` takes the family's newest), and Olmicro's
  five sizes, priced from two pilots, cost within 1% of the projection. A new family, prompt or card layout is what
  earns a new one.
- Models too big for a fit's working set keep their first `--offload N` layers on the GPU and stream the rest. Sparse
  models run `activations.py`, `drivers.py` and `firings.py`'s MLP neurons in layer groups (`activations.py`'s and
  `drivers.py`'s first group collects the heads).
- `scripts/ops/catalog_box.sh` and `catalog_queue.sh` run the catalog's GPU stages on a box, sending each table to a Hub
  branch as it finishes (`multi_gpu_queue.sh` schedules across multiple GPUs with LPT work-stealing); `fit_queue.sh`
  fits a list of models. The box scripts' headers say how to copy results back.
- **`scripts/release/publish.py` releases a model into its family's repos** (`registry.homes`, `stdlogits/rs-lenses-<family>` and
  `stdlogits/neuron-lens-<family>`; Qwen3's were renamed at 3.0 from the 2.x release's `stdlogits/rs-lenses` and
  `stdlogits/neuron-lens`, whose names now hold stub cards; the 2.x release is no longer hosted)
  and rebuilds both family cards from every model with a
  `data/summary/release_<model>.json`. A full release deletes what this machine's catalog lacks from the model's
  folder, so `--dry-run` (the cards in `data/release/<family>/`, and the deletions listed) comes first; `--parts ""`
  builds the cards alone, and `--hub-facts` first refreshes the records' lens, scale and catalog facts from the homes, where
  the boxes send them. A catalog a box sent to a branch reaches `main` with `--from-branch`, a server-side copy. Lens-only
  models release with `--parts lenses`. The Hub keeps every file a repo's history holds, so a replaced table costs its size
  again: `--squash` cuts a family's repos to one commit and deletes the files only their history held (then rebuild the
  cards, which name the lens repo's revision).
- The code, docs and lenses are MIT; the catalog is CC BY 4.0 (set in `scripts/release/`'s cards). Contributions come
  as branches and pull requests.
