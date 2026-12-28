# neuron-lens

What does each part of a large language model do? This project reads every MLP neuron and every attention head of
several open model families three ways: from their weights alone, through two Jacobian lenses; from what they do on 15M
tokens of real text; and from the exact tokens that drive them. Two models are read in the most depth,
[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (442,368 neurons, 1,152 heads) and
[Gemma 4 12B](https://huggingface.co/google/gemma-4-12B) (737,280 neurons, 768 heads), which also takes images and sound.
The rest of Qwen3 and Qwen3.5, OLMo 3 7B and its post-training checkpoints, Olmo Hybrid, Olmicro, Pythia, Sprout 1.1
(interpretable-by-design 16-layer BAR hybrids whose mixer channels are natural OV, QK, K, and Q neurons), and Daughter
(EIM1) run through the same stages, to see what changes with size, architecture and training. The result is a public
v4.0 catalog, the lenses that produced it, and measurements of how far each way of reading goes.

Use it to find out what a neuron or attention head does, find the units behind a concept or a behaviour, label neurons
automatically, read a direction from the weights without running the model, or run the same pipeline on another model.
[docs/for-ai-assistants.md](docs/for-ai-assistants.md) says which part does which, and the site's
[Guide](https://neuron-lens.com/guide) walks through each.

- **Lenses:** a model repo per family, `stdlogits/rs-lenses-<family>`:
  [Qwen3](https://huggingface.co/stdlogits/rs-lenses-qwen3),
  [Qwen3.5](https://huggingface.co/stdlogits/rs-lenses-qwen3.5),
  [Gemma 4](https://huggingface.co/stdlogits/rs-lenses-gemma-4),
  [OLMo 3](https://huggingface.co/stdlogits/rs-lenses-olmo-3),
  [Olmo Hybrid](https://huggingface.co/stdlogits/rs-lenses-olmo-hybrid),
  [Olmicro](https://huggingface.co/stdlogits/rs-lenses-olmicro),
  [Pythia](https://huggingface.co/stdlogits/rs-lenses-pythia),
  [Sprout 1.1](https://huggingface.co/stdlogits/rs-lenses-sprout-1.1) and
  [Daughter (EIM1)](https://huggingface.co/stdlogits/rs-lenses-daughter). Each model's R-lens, S-lens, streaming
  within-document Hessians (`{r,s}-lens/hess.pt`), full residual covariance (`cov.pt`), and synthetic ICA bases
  (`{kq,ov}-basis.pt`, where fitted); for Gemma 4, its media lenses fitted on images and sound; for Daughter, its
  copy-head R-lens (`copy-lens/lens.pt`).
- **Catalog:** a dataset per family, `stdlogits/neuron-lens-<family>`:
  [Qwen3](https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3),
  [Qwen3.5](https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3.5),
  [Gemma 4](https://huggingface.co/datasets/stdlogits/neuron-lens-gemma-4),
  [OLMo 3](https://huggingface.co/datasets/stdlogits/neuron-lens-olmo-3),
  [Olmo Hybrid](https://huggingface.co/datasets/stdlogits/neuron-lens-olmo-hybrid),
  [Olmicro](https://huggingface.co/datasets/stdlogits/neuron-lens-olmicro),
  [Pythia](https://huggingface.co/datasets/stdlogits/neuron-lens-pythia),
  [Sprout 1.1](https://huggingface.co/datasets/stdlogits/neuron-lens-sprout-1.1) and
  [Daughter (EIM1)](https://huggingface.co/datasets/stdlogits/neuron-lens-daughter). Every unit's reads, activation
  statistics, token drivers, and firing reads; the unified all-sites index (`units.parquet`), inter-unit circuit graph
  (`graph/L*.parquet`), inverted token index (`tokens/units.parquet`), per-layer metadata (`layers.parquet`), and
  `manifest.json`; every kept token read end to end (`tokens/reads.parquet`); OV, QK, K and Q mixer units; the experts
  of the 30B-A3B and 35B-A3B; and labels in words.
- Qwen3's two repos are the 2.x release's `stdlogits/rs-lenses` and `stdlogits/neuron-lens`, renamed; cards under the
  old names point to every family's. Each repo holds its current release only; the 2.x release is no longer hosted.
- **Browse it:** [neuron-lens.com](https://neuron-lens.com), or from an AI assistant through its MCP server,
  `https://neuron-lens.com/mcp` (no sign-in; in Claude, a custom connector).
- **Results:** [docs/findings/](docs/findings/README.md). **Methods:** [docs/design.md](docs/design.md).

| family | models in this release | labels |
|---|---|---|
| Qwen3 | 0.6B, 1.7B, 4B, 8B, 14B and their bases; 30B-A3B | every MLP neuron and head of the post-trained models; each base takes its sibling's; none for the 30B-A3B |
| Qwen3.5 | 0.8B, 2B, 4B, 9B and their bases; 35B-A3B | every MLP neuron, OV neuron, QK neuron and head of the post-trained models; each base takes its sibling's; none for the 35B-A3B |
| Gemma 4 | 12B IT and base in text, the base also in images and sound | each its own |
| OLMo 3 | 7B: the base ([Olmo-3-1025-7B](https://huggingface.co/allenai/Olmo-3-1025-7B)), Instruct-SFT, Instruct-DPO, Instruct, Think-SFT, Think-DPO, Think | the Instruct's, which the others take |
| Olmicro | 275M, 450M, 810M, 1.4B, 2.7B (base models) | each its own: every MLP neuron, OV neuron, QK neuron and head |
| Olmo Hybrid | 7B: the base ([Olmo-Hybrid-7B](https://huggingface.co/allenai/Olmo-Hybrid-7B)), Instruct-SFT, Instruct-DPO, Think-SFT | Instruct-DPO's, which the others take |
| Pythia | 14M, 70M, 160M, 410M, 1B, 1.4B, 2.8B, 6.9B, 12B | none |
| Sprout 1.1 | **Built for interpretability** — 16-layer BAR hybrids where every mixer channel is a natural privileged neuron (no ICA needed): `btga-bgdn-{pico,nano,micro}` (266M, 538M, 903M) split Q and K with bilinear `B_h` into natural **OV**, **K**, and **Q** neurons on all 16 layers; `tga-micro` (898M) has natural **OV** and fused **QK** neurons on all 16 layers (12 GDN + 4 plain TGA) | every MLP, OV, QK, K, Q neuron and head |
| Daughter (EIM1) | 639K character-level Chinese poetry transformer (2 layers, shifted half-keys, copy head) | every MLP, synthetic OV, K, Q neuron and head (by Gemini 4 Neon) |

The labels are Claude Haiku 5.5's (Gemini 4 Neon for Daughter).

**New since 2.x:** the R-lens of record ends at the penultimate layer (finding 30); read rows reach the R-lens through
its polar factor in the residual's metric (finding 29); text lenses take 512 DCLM documents stratified across 128, 256
and 384 tokens (128-character generated poems for Daughter; finding 33); gated attention's output channels and a Gated
DeltaNet's key channels are catalogued as units, OV neurons and QK neurons (findings 31 and 34), alongside synthetic ICA
OV/K/Q bases and Sprout 1.1's natural K/Q neurons; every kept token has its own reads (finding 28); and labels cover
Qwen3.5, Gemma 4's IT and OLMo 3 too, with bases and checkpoints taking their sibling's where post-training keeps the
MLP neurons (finding 32).

By [@_a9lim](https://x.com/_a9lim) and [@treetowntree](https://x.com/treetowntree).
[Matthew Khoriaty](https://www.lesswrong.com/users/matthew-khoriaty) raised the question of what MLPs add beyond
amplifying their input and suggested the orthogonal write read (finding 6), and spotted the junk input reads that led to
the residual's metric (finding 29).

## Background

### MLP neurons and heads

A transformer keeps one vector per token, the *residual stream* (4,096 numbers in Qwen3-8B). Each of its 36 layers reads
that stream and adds to it, in two steps:

- **Attention heads move information between tokens.** At each position, a head looks back over the earlier tokens and
  copies something from them into the current one. Its *QK circuit* decides where it looks; its *OV circuit* decides what
  it copies. Qwen3-8B has 32 heads a layer. Head L20Q17, for example, copies *she* forward and pushes against *he*.
- **MLP neurons transform what is already there, one position at a time.** A neuron measures how strongly the stream
  points along a direction it reads (its *activation*), then adds a fixed vector (its *write*) scaled by that activation.
  Qwen3-8B has 12,288 a layer. In Qwen's SwiGLU MLPs the activation is a gated projection of the stream times a plain
  linear one ("gate" times "up"), so it can be positive or negative, and each neuron has two *poles* that can mean
  different things. `L8 mlp344 +` (layer 8, MLP neuron 344, positive pole) fires on *owl* and writes toward owls and
  night.

At the bottom, the embedding matrix `W_E` turns each input token into its starting vector; after the last layer, a final
normalization (`norm`, an RMSNorm) and the unembedding matrix `W_U` turn each position's vector into next-token
probabilities. Gemma 4 12B is built the same way, with 48 layers, 16 heads and 15,360 neurons a layer (GELU in place of
SiLU in the gate, so its neurons have two poles too), and its input positions can also hold a patch of an image or 40 ms
of sound. Pythia's MLPs are ungated, so its neurons have one pole.

![What MLP neurons and heads do](docs/figures/01_anatomy.png)

So "what does this unit mean?" has two halves: what makes it fire (its *input side*) and what its output does to the
model's predictions (its *write side*). Running the model samples either one: activations over a corpus show where a unit
fired, and *steering* (adding a unit's write and watching the predictions move) shows what a push does. A *lens* answers
either half from the weights alone, by turning a vector inside the model into a ranking over tokens, averaged over the
contexts it was fitted on.

### Lenses: from the logit lens to the R-lens and S-lens

![The lens family](docs/figures/02_lenses.png)

- **Logit lens** ([nostalgebraist, 2020](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)).
  Read a vector `h` at layer `L` as if it were already at the output: `softmax(W_U · norm(h))`. This works near the
  output and reads mostly noise early on, because the remaining layers transform `h` heavily.
- **J-lens** ([Gurnee et al., 2026](https://transformer-circuits.pub/2026/workspace/)). Instead of ignoring the later
  layers, linearize them. `J_L` is the Jacobian of the final residual with respect to layer `L`'s, summed over the current
  and later positions (so effects carried by attention count) and averaged over a corpus. The read is
  `softmax(W_U · norm(J_L h))`: what `h` makes the model say, on average, after everything downstream has acted on it.
- **R-lens** ([camilablank et al., 2026](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers)).
  The same average Jacobian, taken under [RelP](https://arxiv.org/abs/2508.21258)'s propagation rules instead of the true
  gradient: norm scales held constant, the SwiGLU gate linearized, and the gate-times-up product passing half of each
  factor's change. The R-lens of record ends one block before the output: `J_L` maps layer `L` to the residual entering
  the last block, which the model's own final norm and unembedding then read, and the last block's units read with the
  logit lens. Through the whole model the lens is this one followed by the last block's averaged map, which leans its
  reads toward Chinese tokens and noise (finding 30). On Qwen3-8B it predicts what steering an MLP neuron does better
  than the J-lens from layer 3 to 17.
- **K-lens and S-lens.** The J-lens and R-lens look forward, to the output. Theia Vogel's K-lens
  ([@voooooogel, 2026](https://x.com/voooooogel/status/2084858861551526002), unpublished) takes the Jacobian the other
  way, back to the input embeddings: `K_L` averages the Jacobian of layer `L`'s residual with respect to the current and
  earlier token embeddings, and a direction `c` scores each token `v` by `c · K_L (W_E[v] − mean(W_E))`, answering which
  input tokens put that direction there. The S-lens, introduced here, is the K-lens under RelP's rules, as the R-lens is
  the J-lens under them. Under those rules the R-lens's backward map is exactly the transpose of the S-lens's forward one,
  so one estimator fits both.

| lens | maps a vector `h` at layer `L` with | reads with | answers |
|---|---|---|---|
| logit | nothing | `W_U` | what `h` says if nothing downstream acts on it |
| J / R | `J_L = mean_t Σ_{t'≥t} ∂h_T(t')/∂h_L(t)`, `T` the last layer (J) or the one before it (R) | `W_U` | what `h` makes the model say later (true / RelP derivatives) |
| K / S | `K_L = mean_t Σ_{s≤t} ∂h_L(t)/∂e(s)` | `W_E` | which input tokens put `h` there (true / RelP derivatives) |

For each text model, both lenses are fitted on the same 512 documents of
[DCLM](https://huggingface.co/datasets/HuggingFaceFW/dclm_100BT-shuffled) stratified across 128, 256 and 384 tokens
(128-character generated poems for Daughter; a lens moves with its documents' length, finding 33), at 11-16 s per
document per lens on one H100; Gemma 4's S-lens is also fitted on images (COCO) and sounds (ESC-50). Fitting needs no training objective: each is an average of exact
linearizations. Reads are scale-free (the final norm removes a vector's size), so they describe directions, not effect sizes. Beside
the raw lenses, each model has its residual's full covariance (`cov.pt`) and streaming within-document U-statistic
Hessians (`r-lens/hess.pt`, `s-lens/hess.pt`), powering the zero-tuning canonical readout law (finding 29): two-sided
`trace_floor` conditioning for natural-handed reads, and Hessian-floored `read_metric` / `polar` conversions for
cross-handed reads (`R-in`, `S-out`).

## The catalog

Each family's catalog is one dataset with a folder per model. Every gated MLP neuron has a `+` and a `−` pole, so the
catalog has 884,736 MLP neuron entries and 1,152 heads for Qwen3-8B, and 1,474,560 MLP neuron entries and 768 heads for
each Gemma 4 12B; the family cards give every model's counts. Each unit is read from three sides:

- **from the weights,** through both lenses: what a neuron writes and what its read direction responds to; what a head
  copies (OV) and attends to (QK), token by token;
- **from activations** over 15M positions of web, Chinese, Python and chat text: how hard and how often it fires, and its
  top contexts;
- **from exact token drivers:** every common token substituted at one position of 8 real documents, to measure which
  tokens directly make the unit fire.

Either lens can read either side of a neuron. Applied to its read direction, the R-lens says what the stream is about to
say when the neuron fires, and the S-lens which input tokens put it there; applied to its write, the R-lens says what the
write makes the model say, and the S-lens which tokens' *footprints* it imitates (a token's footprint is the average
change it makes to the stream at that layer). Raw reads share *hub tokens* that top many units' reads at once (` the`,
` and` early); *layer-contrastive* reads (`_z`), each token's score z-scored across the layer's units, remove them.

Some Qwen3-8B MLP neuron entries (top tokens, abridged; ⟦ ⟧ marks the token where it fires):

| pole | fires on | exact drivers | R-lens read of its input | R-lens read of its write |
|---|---|---|---|---|
| `L1 mlp11672 −` | 德⟦國⟧ (Germany) | 德国, german, Germany | noise (S-lens read: German, Germany, 德国) | German, Germany, then hub tokens |
| `L8 mlp344 +` | the sound of the⟦ ow⟧ls | owl, Owl, OWL, Athena | Owl, owl, 星空 (starry sky) | owl, noct, bedtime, night |
| `L8 mlp1931 +` | non-B⟦ib⟧lical, God's⟦ Word⟧ | biblical, 圣经 (Bible), Scripture | Bible, 圣经, scripture, Christianity | 圣经, Bible, 基督徒 (Christians), Scripture |
| `L28 mlp8868 −` | quite⟦ arist⟧ocratic, a⟦ plut⟧ocracy | arist, bureauc, democr, anarch | democracy, 民主 | democracy, 民主, democratic |
| `L30 mlp1034 +` | is⟦ once⟧ again | Once, once | again, 再次 | again, 再次, Again |
| `L35 mlp9510 +` | hashes and IDs: jsessionid=⟦0⟧000 | unrelated words | the, a and digits | none: it sets the output's temperature |

And some heads, read from the weights:

| head | what its weights say |
|---|---|
| `L20Q17` | copies *she, herself, 她* and suppresses *he, himself* (and the reverse when it reads *himself*) |
| `L26Q31` | copies quantities: weight, 体重 (body weight), strength, temperature |
| `L34Q1`, `L32Q9` | L34Q1 copies surnames (Heller, Crosby, Gallagher); L32Q9, a copy-suppression head, suppresses the same ones |
| `L1Q28` | a duplicate-token head: as a query it seeks the same token again (Paris → Paris), and copies almost nothing |
| `L0Q27` | attends to the starts of code and documents (`/*`, `import`) |

**OV neurons.** Where a layer's mixer output is gated elementwise, as in Qwen3.5's gated attention and Gated DeltaNet
layers, the gate fixes a basis an ungated head lacks, and each output channel is a unit with an MLP neuron's symmetry:
an *OV neuron*, with two poles, written `L3 ov165 +` (coordinate 165 of the input to layer 3's output projection). The
catalog reads each as it reads an MLP neuron, through its value row (read where its head attends), its gate row (read
at its own position) and its write; Qwen3.5-2B has 98,304 OV neuron poles beside its 294,912 MLP neuron poles (finding
31). `L3 ov165 +` fires in gambling text, and its value, gate and write all read gambling.

**QK neurons.** A Gated DeltaNet layer keeps a memory per key head, one slot per key channel: the key's channel writes
the slot and the query's channel reads it back later. Each channel passes its own convolution and SiLU, so the channels
are a basis the model uses, and each (key head, channel) pair is a unit, a *QK neuron*, written `L7 qk440 +`, with a
key side (where its slot is written) and a query side (where it is read) on each of its two poles (finding 34).
Olmicro-275M's `L7 qk440` writes its slot just after a modal verb (*will*, *would*) and reads it at a later modal. A
QK neuron's write is whatever its slot holds, so what it writes comes from its firings, through an exact split of
each read over the positions that wrote the slot.

**K and Q neurons.** Softmax attention layers lack a canonical key/query basis on standard transformers, so per-head
block-split RoPE/NoPE `logcosh` FastICA bases (`kq-basis.pt`, or shifted/unshifted halves on Daughter) define synthetic
**K** and **Q** neurons (`k_neurons/`, `q_neurons/`). **Sprout 1.1** is designed specifically for interpretability so
that every mixer channel is a natural privileged unit with no ICA basis needed: `tga-micro` has natural **OV** and
fused **QK** neurons on all 16 layers (both its 12 Gated DeltaNet layers and its 4 plain Token-Gated Attention layers,
where `QK-SiLU` pairs Q and K channels 1-to-1), while `btga-bgdn-{pico,nano,micro}` add per-head bilinear QK matrices
`B_h` on every layer to split those fused channels into independent natural **K** and **Q** neurons alongside natural
**OV** neurons across all 16 layers. Ungated softmax attention layers on other families likewise receive per-head
synthetic ICA OV bases (`ov-basis.pt`).

**Tokens.** Every S-lens's map from the embeddings to the penultimate layer, where the R-lens ends (or the final readout
on BAR models and Daughter), is its model's token map up to the last block. Each kept token's embedding row is read
forward through it (what the token leads the model to say) and its unembedding row back (which input tokens make the
model say it): in Qwen3-1.7B, ` Paris` → France, 巴黎, French, Jean, and ` king` ← kingdom, lord, throne, royal (finding
28). `tokens/units.parquet` inverts every unit site's token lists into a single `token → units` index across five roles
(`write_R`, `write_R_z`, `read_S`, `read_R_z`, `drivers`).

**Catalog v4.0 layout.** Every unit table starts with the canonical 4-column primary key `(site, layer, unit, pole)`
(`pole` is `+1`/`−1` for signed `mlp`, `ov`, `qk`, `k`, `q`, and `0` for unsigned `head`, `expert`, `shared_expert`):

- **Top-level index, graph and metadata:** `units.parquet` (default viewer config `units`: lightweight all-sites index
  with labels, depth-plan and top-8 previews, activity scalars, `silent` flags, folded lineage, and graph degrees/hubness),
  `graph/L<m>.parquet` (unified 14-column inter-unit circuit graph replacing earlier separate `edges/` and `sources/`
  tables — direct `weight` edges, `bilinear_M` K↔Q pairings, exact RelP `context_driven` drivers, intra-layer
  `context_through` and `context_feed`, `context_match` K↔Q matches, and `context_with` co-firing lift),
  `tokens/units.parquet`, `layers.parquet` (per-layer geometry, basis kinds, reading plans, silent floors, residual RMS
  scales and BAR routing stats), `manifest.json`, and `docs.parquet`.
- **Per-site tables:** `mlp_neurons/`, `ov_neurons/`, `qk_neurons/` (long format with `side = "k" | "q"` rows in `acts`,
  `drivers`, `reads`, and `firings`; one row per slot pole in `labels` and `lineage`), `k_neurons/`, `q_neurons/`,
  `heads/`, and `experts/`. Each holds `reads` (weight-only lens reads), `acts` (activation statistics, top firings, and
  multi-token `peak_ngrams`), `drivers` (exact token drivers), `firings` (what the residual holds, what the layer writes,
  what the model predicts, and folded aggregate RelP source shares), and `labels` (with `labelled_on` naming the model
  whose evidence was labelled). Qwen3's and Qwen3.5's pruned pairs and their bases add `lineage`; Gemma 4 adds `image`,
  `audio` and their optimised inputs; Daughter adds `copy_reads`, `descriptors/features.parquet`, and `tokens/glosses.parquet`.
  Each family's dataset card documents every column.

**Which read to use where.** No single read works at every depth. Each model's *reading plan* names the most coherent
read at each depth, and its edges cut the *depth bands* (findings [§8](docs/findings/reading-neurons.md#8-what-each-read-names-and-which-read-to-use-where)),
which the labels and the site use. For Qwen3-8B:

| band | layers | what drives a pole | what a pole writes |
|---|---|---|---|
| sensory | L0-L3 | the S-lens read of its read direction: literal tokens | the tokens it detects, written back (`write_S`) |
| association | L4-L8 | the R-lens read, often an associated concept; the S-lens still names many firing tokens | the R-lens read: what steering does |
| workspace | L9-L20 | the R-lens read, with exact drivers and top contexts beside it | the R-lens read |
| motor | L21-L35 | the R-lens read | the R-lens read: the next token from about L23, suppression from L32 |

Gemma 4's base has the same shape at its own depths (the S-lens names firing tokens through L13; association L0-L19,
workspace L20-L32, motor L33-L47), and its IT a plan of its own (sensory L0-L10, association L11-L30, workspace L31-L32,
motor L33-L47; finding 32).

![Which reads work at which depth](docs/figures/03_depth_map.png)

## Findings

Unless a finding names another model, its numbers are Qwen3-8B's. Numbers are medians or means over a layer's poles
unless stated. Each links to its findings section, with setup, controls and limits; the [index](docs/findings/README.md)
maps every number to its document.

### I. The lenses and the corpus

**1. The lenses are stable, and their corpus changes tokens, not concepts.** Lenses fitted on two halves of their corpus
differ by at most 6% at every layer, and the halves' reads of a write share their top token for 89-99% of neurons. An
R-lens fitted on chat conversations instead shares the top token with the web-text lens for only 31-51% of neurons
through L16, yet reads the same concepts in another order and scores the same on every causal test
([§1](docs/findings/lenses.md#1-the-lenses-stability-and-corpus-dependence)).

![Split-half reliability of the lenses](docs/figures/04_lens_reliability.png)

<details><summary>A chat-fitted lens predicts steering as well as the web-text lens</summary>

![Chat-fitted lens against the DCLM halves](docs/figures/05_chat_lens.png)

</details>

**2. Where MLP neurons fire.** Over 15M positions, the typical activation is flat at 3-5 from L5 to L21 and grows
tenfold to L35. At L1, 56% of poles are near-silent; at L2-L3, most do their work at the first position alone.
Chinese-selective poles sit at both ends of the network, code-selective ones at L10-L30, and poles selective for the
chat slice fire on ChatGPT's register (" delve", "As of 2021")
([§2](docs/findings/lenses.md#2-activations-over-15m-positions)).

![Activation statistics](docs/figures/06_activations.png)

**30. Where the R-lens ends.** An R-lens fitted through the whole model is the penultimate one followed by the last
block's averaged map: on Qwen3-8B that composite sits within 0.5-7.4% of the whole-model lens. The last map leans the
layer-contrastive write reads toward Chinese (Han characters fill 20-36% of their top 16, against 4-24% for the
penultimate lens) and adds noise. Ending before it, the lens reads the same concepts in cleaner tokens, its input reads
name a pole's exact drivers more often (0.11 → 0.15 of poles at L0-L3, 0.22 → 0.31 at L4-L8, 0.23 → 0.27 at L9-L20, 0.30
→ 0.33 at L21-L35), and its write reads promote what follows a motor-band firing more often (0.19 → 0.24). It predicts
steering within 0.04 at every layer, trailing by 0.01-0.03 late, where steering runs through the last block. On OLMo 3
7B Instruct its write reads gain and steering trails by at most 0.03, and on Gemma 4's base its input reads gain or tie,
so the penultimate lens is the lens of record for every model ([§30](docs/findings/lenses.md#30-where-the-r-lens-ends)).

**33. Document length.** A lens moves with the length of the documents it is fitted on, beyond its sampling error: a
softmax model's (Qwen3-0.6B) more than a DeltaNet hybrid's (Qwen3.5-0.8B), where the change sits in the late softmax
layers. Reads keep their meaning: at 128 tokens against 512 the 0.8B's top eight tokens are reordered with up to three
swapped, and in Qwen3.5's 0.8B, 2B and 4B the steering check moves by under 0.02 from L4. Text lenses default to 512
documents stratified across 128, 256 and 384 tokens (128-character generated poems for Daughter; earlier 3.x fits used
1,000 128-token documents; [§33](docs/findings/lenses.md#33-document-length)).

### II. Reading an MLP neuron from its weights

**3. A write's read predicts what steering it does.** Added at its typical activation to real text, a pole's write moves
the next-token probabilities the way the R-lens read of that vector says: median r 0.42-0.48 at L4-L8, 0.62-0.73 at
L12-L16 and 0.9 or more from L23, against ±0.04 for another neuron's read. The R-lens leads the J-lens by 0.02-0.13 from
L3 to L17; the two converge from L18, and from L29 the J-lens, which runs through the last block as steering does, leads
by 0.01-0.02. The logit lens trails until about L20. From L5, 95-100% of random poles' writes predict their own steering
effect ([§3](docs/findings/reading-neurons.md#3-a-writes-lens-read-predicts-what-steering-it-does)).

![Lens reads against steering](docs/figures/07_steering.png)

**4. One firing is one sample of what a write does.** Yet a write read rarely names the token after a firing: before
L22, 1-6% of poles (net of chance) promote what follows their top firings, against 34-35% at L28-L29. An exact
linearization at 2,290 poles' real firings shows why. Before L21 the same pole, firing equally hard, pushes the
predictions different ways in different documents, so its firings barely predict each other (r 0.04-0.10 by band; from
L28, 0.78). The lens and steering agree because both average over contexts: a write read is the pole's average push, and
a firing is one context's share of it ([§4](docs/findings/reading-neurons.md#4-one-firing-is-one-sample-of-a-write)).

![Amplified against in context](docs/figures/08_amplified_vs_in_context.png)

<details><summary>Per-context linearization</summary>

![Per-context linearization](docs/figures/09_context_linearity.png)

</details>

**5. Prediction and suppression are two signs of one neuron.** Late poles fire on the token before a word their write
promotes ("is⟦ once⟧" → *again*; "⟦arist⟧" → *-ocracy*). Prediction peaks at L28-L31, where 5-6% of poles have more than a
third of their top firings followed by a token they promote (control under 0.1%); suppression starts at L32 and overtakes
it at L34. This is the pattern Gurnee et al. (2024) found in GPT-2; in SwiGLU the two kinds sit on one neuron, the
promoting pole firing harder through L32 and the suppressing pole from L34
([§5](docs/findings/reading-neurons.md#5-prediction-and-suppression)).

![Prediction, suppression and the read side by layer](docs/figures/10_side_agreement.png)

**6. A neuron writes more than it reads.** If MLPs mainly amplified what attention brings them, a write would point along
what its neuron reads. Through L14 it does lean that way, almost all on the `up` side (cosine 0.35-0.55 at L6-L14), and the
lean is gone by L30. But the rest of the write carries 84-100% of its steering effect, and its meaning can differ:
`L21 mlp1180 −` reads *women* and writes women, wives and husbands; with what it reads removed, its write reads parenting,
childbirth and family education (育儿, 生育, 家庭教育)
([§6](docs/findings/reading-neurons.md#6-what-a-write-adds-beyond-what-it-reads)).

**7. The input side: the S-lens early, the R-lens later.** Early neurons detect tokens and token families (阔 "wide";
words starting with 出; English given names), which no output-facing lens reads: at L2, 95% of a typical write, carried
forward by the R-lens, lies along one direction. The S-lens recovers these detectors from the weights: at L0 its read names
the peak token of 36% of a pole's top firings (another pole's read: under 0.1%), and 2-10% at L1-L8, where the R-lens read
names under 0.5%. Early neurons also write back the footprint of what they detect, so layers 0-8 act as an extended
embedding. From L9 the R-lens read of the input names exact drivers more often. Where most of L1-L3's firings sit, on
SiLU's negative lobe, a pole reads its up row alone ([§7](docs/findings/reading-neurons.md#7-the-input-side)).

![Which reads name the exact drivers](docs/figures/11_drivers.png)

**8. What each read names.** Every pole's reads are scored against what can be counted around it: the S-lens read names
the firing token for 85% of poles at L0, the R-lens read names exact drivers for 37-49% at L8-L12 and 42-48% at L27-L31,
and the write names the next token for about a third at L28-L29. These are narrow targets, so a miss doesn't make a read
wrong: an R-lens read reads forward (`L30 mlp7004 +` fires on *play* and reads *role*), and from L7 a firing's own token
supplies under 0.5% of its activation directly. Coherence ratings by two raters of different lineages set each model's
reading plan, whose edges cut the depth bands above
([§8](docs/findings/reading-neurons.md#8-what-each-read-names-and-which-read-to-use-where)).

<details><summary>Read signal holds to rank 64</summary>

![Rank depth](docs/figures/12_rank_depth.png)

</details>

### III. Units in context

**9. Attention sinks and the output's temperature.** The final RMSNorm's weight is about 1e-4 on two residual dimensions,
so writes there move no prediction directly; but those dimensions hold 64% of the final residual's squared length, so they
set what everything is divided by, and with it how sharp every prediction is. Three L6 neurons fire at up to 10,752 on the
first token, writing onto one of them and creating the *attention sink* that later heads attend to by default; the trigger
is layer 0's MLP output at that position. L16 neurons make a second sink on the year after a date ("May 7, ⟦2⟧013"), which
four L34 neurons clear before the output. L35 mlp9510 + fires on hashes and IDs, where the next token is hard to guess, and
raises the output's entropy through this scale: an entropy neuron in the sense of Stolfo et al. (2024)
([§9](docs/findings/units-in-context.md#9-attention-sinks-the-outputs-temperature-and-entropy-neurons)).

**10. What each head copies and attends to, from the weights.** Qwen3-8B has 33 induction heads, 33 duplicate-token
heads, 4 previous-token heads and 16 sink heads, and removing any one head costs in-context copying at most 0.07 nats.
A head's keys and values read best through the S-lens (a head reads what a position holds), its output through the S-lens
early and the R-lens from L9. Feeding each token's footprint through a head's circuits gives token-by-token maps: the OV map
says what it copies and suppresses (L26Q31 copies quantities; L32Q9 suppresses the surnames L34Q1 copies) and predicts
where the attended token ranks in the head's actual output (Spearman +0.52; 0.00 under another head); the QK map finds the
duplicate-token heads (AUROC 0.96). With an R-lens query against S-lens keys (`qk_self_R`) it finds the late heads that
look up earlier copies of the token their position is about to say, copy suppression in context (17 heads at L21-L35, AUROC
0.91) ([§10](docs/findings/units-in-context.md#10-attention-heads-circuits-read-token-by-token)).

![Which lens on each side of a head](docs/figures/13_head_lens_sides.png)

**11. Late heads write the next token.** At their own top firings, 16% of the motor band's heads (26% at L28-L35) write
the next token as their OV read predicts, and few before; read from their outputs in context, 55% of the motor band's
heads promote the token after their strongest firings
([§11](docs/findings/units-in-context.md#11-attention-heads-what-their-reads-name)).

![What heads' reads name](docs/figures/14_head_census.png)

**12. What feeds an MLP neuron: the wiring is in the weights, the traffic in the context.** A neuron's write reaches
every later neuron's input unchanged, so the weights give an edge between every pair of poles. Concept poles are wired
from their concept (an L14 animals pole from L12's dogs-and-pets pole), and an edge ranks every upstream neuron's actual
effect at Spearman 0.88. But when a pole fires, a few units drive it, and they are units firing with it: its 64 largest
sources carry nearly all its activation, its 64 weight edges about a tenth. Heads carry a quarter to two fifths by band
(half at L13-L20). Into a head, the value and keys come mostly from MLP neurons, and the query a third to a half from
earlier heads ([§12](docs/findings/units-in-context.md#12-what-feeds-a-unit-edges-and-sources)).

### IV. Describing units in words

**13. Labels from the evidence.** Claude explainers labelled 160 random poles from only their lens reads, only their top
contexts, or both, never seeing steering. Scored by *detection* (can a fresh model, given the label, pick the pole's
held-out top firings out from quiet text; AUROC, 0.5 chance), lens-only firing labels score 0.75; scored by how a judge
ranks the pole's write label against three others from text steered by it (AUROC again, against other labels rather than
quiet text), lens-only write labels score 0.76 (0.87 in the motor band). Contexts lead for firing (0.87) and the lenses
for writes (contexts: 0.63), both on one card do best for writes (0.79), and Claude Opus explains no better than Sonnet:
the bottleneck is the evidence. The catalog's labels come from Claude Haiku on a lean card, the one
input and one write read the reading plan names for the pole's depth plus its top contexts, for twelve models at $427
in all; blind, they pick a pole's held-out firings out from another pole's at AUROC 0.76-0.89 (another pole's label:
0.47-0.53), an OV neuron's at 0.71-0.76 and a head's at 0.61-0.77. Asked to predict activations token by token, they
correlate at 0.16 on Qwen3-8B (another pole's label: 0.01): they name the context a pole fires in more often than the
token ([§13](docs/findings/labels.md#13-labels-from-the-evidence)).

![Blind test](docs/figures/15_lens_blind.png)

**14. Outside labels.** The [Neuron Persona Library](https://neuronpersonas.com) labels poles by steering each one while
the model answers "Who are you?". Judged generously and blind, 27% of its personas clearly match the pole's write read,
22% its input read and 34% both together (swapped names: 3-6%), most late and least mid-network. Labels from steering one
prompt disagree most often with where the pole fires (the library's "creator god" pole fires on time words), and the
library misses what can't be a persona: idiom completers, morphology, everyday concepts
([§14](docs/findings/labels.md#14-outside-labels)).

![Persona labels judged against each side](docs/figures/16_library_judge.png)

### V. A second model, three modalities

**15. A second model reads the same way.** Gemma 4 12B comes from another lab, with another activation, norm layout and
attention scheme. The R-lens read of a write predicts steering from L11 on (median r 0.40-0.53 from L11 into its
association band, 0.67 in its workspace band and 0.96 in motor), the S-lens names the firing token through L13, about
the same relative depth as Qwen3-8B's L8, and the write promotes the next token from L33. Its R-lens input reads name
the exact drivers for 29% of poles once the read row is taken in the residual's metric, and for 2% in the raw basis
([§15](docs/findings/gemma-4.md#15-gemma-4-12b-the-text-catalog-in-a-second-model),
[§29](docs/findings/metric.md#29-the-residuals-metric)).

![Both models by relative depth](docs/figures/17_two_models.png)

<details><summary>Gemma 4's steering and reads by layer</summary>

![Gemma 4: lens reads against steering](docs/figures/18_gemma_steering.png)

![Gemma 4: what each read names](docs/figures/19_gemma_census.png)

</details>

**16. Images and sound: what drives a neuron.** Gemma 4 has no separate encoder: each 48 × 48-pixel patch or 40 ms of
audio enters the residual stream through a few norms and one linear map, so the lenses can be fitted on images and sounds
and a read direction carried back to pixels or samples. Over 49,694 labelled images and 49,703 labelled sounds, a sixth to
two fifths of each band's poles have a label that holds on held-out documents (AUROC 0.97 for images, 0.78-0.89 for
sound): gratings, checkerboards and writing systems early, objects, scenes and languages later. The lens's patch read
shows what a neuron's input direction looks like, but raises the neuron only in the first six layers; optimised by
gradient ascent from the read, a single patch or 40 ms frame drives its neuron through L23
([§16](docs/findings/gemma-4.md#16-images-and-sound-what-drives-a-neuron)).

![What the image and sound reads are good for](docs/figures/20_media_reads.png)

![The patch each neuron reads, and the patch that drives it](docs/figures/21_media_gallery.png)

**17. One concept in text, images and sound.** At L12-L23, 42% of the poles with a reliable image label also fire on the
label's name in text (5% by chance). 4,382 poles pass every text test for their image label (its name fires them, the text
S-lens reads it, the text R-lens writes it), and 730 for their audio label. 19 pass all of them for both, where
independent lists would share 2.0: places and peoples, with their language
([§17](docs/findings/gemma-4.md#17-one-concept-in-text-images-and-sound)).

| pole | image label | audio label | exact text drivers | R-lens read of its write |
|---|---|---|---|---|
| `L14 mlp8313 +` | mosque indoor | Arabic | Amal, أ, Mohamed, Noor | Arabic, Quran, islamic, Saudi |
| `L33 mlp5249 +` | tacos | Spanish | Peruvian, Ecuadorian, Mexican, Aztecs | Mexican, 墨西哥 (Mexico), Mexico |
| `L33 mlp6099 +` | pagoda | Mandarin Chinese | WeChat, Xiaomi, Weibo, Shanghai | Chinese, China, Beijing, 中国 |
| `L37 mlp7165 +` | giant panda | Mandarin Chinese | 熊猫 (panda), 四川 (Sichuan), 成都 (Chengdu) | panda, 熊猫, Chengdu |

![One concept in text, images and sound](docs/figures/22_crossmodal.png)

**18. Heads carry what an image shows into the text.** With an image in the prompt followed by ` a`, Gemma 4 gives the
image's own label a lower loss than another class's 97% of the time. Early heads attend within the image, from a patch to
its neighbours; the text reads the image most at L23-L31. Zeroing single heads (L28Q6, L29Q1, L29Q9, L25Q2) costs the
right label more than a wrong one, and from L35 heads write the right class. With a sound, the model prefers the right
label only 55% of the time, and no head carries it
([§18](docs/findings/gemma-4.md#18-attention-heads-in-image-and-audio-contexts)).

![Heads in image and audio contexts](docs/figures/23_heads_media.png)

**32. Gemma 4 12B IT's neurons are not its base's.** In Qwen3 and Qwen3.5, post-training keeps the MLP neurons: neuron
`n` of a base fires where neuron `n` of its post-trained sibling does (median r 0.81-0.98 by layer in Qwen3-1.7B,
0.83-0.98 in the 8B, 0.90-0.98 in Qwen3.5-2B). OLMo 3 7B's checkpoints keep its Instruct's (0.96-1.00 along the Instruct
line, 0.75-0.98 along the Think line, 0.56-0.93 for the base) and share 27-98% of a pole's top documents with it (a
shuffled pairing: 0.1-0.2%). Gemma 4 12B's IT doesn't (0.06-0.66): its weights moved in a period of six layers that
follows its attention layout, and its late writes name the next token for 6-10% of poles, against the base's 26-27%. So
Qwen3's and Qwen3.5's bases and OLMo 3's checkpoints take their labelled sibling's labels, and each Gemma has its own
labels and reading plan ([§32](docs/findings/gemma-4.md#32-gemma-4-12b-its-neurons-are-not-its-bases)).

### VI. Across Qwen3's sizes

**19. Late reads hold with size, and early ones fall.** Nine more Qwen3 models, 0.6B to 14B, post-trained and base, each
with its own lenses and the same documents, show which reads depend on size. Late ones don't: at every size a late
write's R-lens read predicts steering at r 0.98-0.99 and promotes what follows the firings for a quarter of poles. Early
ones do: the S-lens names the firing token for 16-25% of mid-network poles in the 28-layer models but 2-8% from 36 layers
on, and early writes predict steering less at every step in size (first-quarter r 0.62 at 0.6B, 0.31 at 14B). The bases
read like their siblings once each pole is held to its own null. Post-training moves every matrix by 5-13% and keeps each
neuron's directions; its clearest added directions read as questions, hedges and contrast (and `Wait` in the 4B), likely
the style of the models' reasoning ([§19](docs/findings/qwen3-sizes.md#19-the-qwen3-family-what-changes-with-size)).

**20. Qwen3-4B and 0.6B are pruned from the 8B and the 1.7B.** In the 4B and the 0.6B a neuron's index tracks its
activation (Spearman ρ to −0.76), where every other model's indices are exchangeable (±0.03). Each pair shares its
attention heads one for one, the residual keeps a subset of the parent's coordinates (the 4B's tied embedding those of
the 8B's unembedding), a linear map fitted on the heads takes the parent's residual to the model's, and through it
99-100% of the 4B's neurons from L1 to L34 match a parent neuron that keeps their scale and promotes the same tokens.
The neurons cut were the parent's least active. This is what width pruning by activation leaves, as in Minitron, so
finding 19's five sizes are three lineages. Each neuron's parent is identified for 93% of the 4B's neurons and 85% of
the 0.6B's; the catalog's `lineage` table holds them. Qwen3.5's 0.8B and 4B descend from its 2B and 9B the same way:
their heads keep the parent's heads and channels in order, so every OV and QK neuron has its parent at the
same index (identified by its own rows for 99% and 89% of the 4B's, 96% and 77% of the 0.8B's), and each MLP neuron's
parent is identified for 97% of the 4B's MLP neurons and 90% of the 0.8B's
([§20](docs/findings/qwen3-sizes.md#20-qwen3-4b-and-06b-are-pruned-from-the-8b-and-the-17b)).

### VII. End to end

**28. Token rows read end to end.** Every S-lens's target at the penultimate layer is its model's token map up to the
last block, so embedding and unembedding rows read through it with no new fit. Through it a token reads as what it leads
to (` Paris` → `France`, `Jean`; ` Trump` → `Biden`, `Hillary`; ` king` ← `throne`, `royal`), where the logit lens
returns its own spellings, or in the untied 8B noise; the 8B reads a token's topic in common words (` cancer` → `health`,
`medical`, `drug`). The last block adds specific associates (` cancer` → `leukemia`, `chemotherapy`) and noise.
Post-training barely moves the rows (r 0.99) or the reads through the map (median r 0.93-0.94). Through the whole model
it moves them more, mostly in language: the bases' last block sends a concept to its Chinese tokens (58-63% of their top
reads are Han, against 10-16% after post-training and 0-3% up to the last block)
([§28](docs/findings/tokens.md#28-token-rows-read-end-to-end)).

### VIII. The residual's metric

**29. The residual's metric.** A unit's read row is a covector, what it applies to the residual; the R-lens transports
vectors, and fed a covector it treats the raw basis as if every coordinate had the same unit. They don't: Gemma 4's
coordinate scales span 80-1,600× by layer (Qwen3-8B's 3-6×), so raw reads land on a few low-variance coordinates and
their hub tokens. Taken in the residual's metric (from the full residual covariance `cov.pt`, superseding 3.x's
diagonal `scale.pt`), Gemma 4's input reads name the exact drivers for 29% of poles, against 2%. The catalog goes one
step further, to the R-lens's Hessian-floored polar factor in that metric (`read_metric`, using `cov.pt` and
`r-lens/hess.pt`), which whitens a read under the lens it is read through without hand-tuned floor constants: over every
Qwen3-8B pole, under the whole-model lens, the share of input reads naming the exact drivers rises from 0.18 to 0.25,
most early (0.04 to 0.11 at L0-L3). A vector set against the S-lens's footprints goes through the S-lens's
Hessian-floored embedding-Gram polar whitener (`s-lens/hess.pt`) the same way ([§29](docs/findings/metric.md#29-the-residuals-metric)).

### IX. OV neurons and QK neurons

**31. OV neurons: a gate makes a head's channels units.** An ungated head's value space has no preferred basis; a gate
on each output channel leaves only permutations and scales, so each channel is a unit with an MLP neuron's symmetry.
Qwen3.5 uses that basis: its channels' activity is 2.4-25 times as heavy-tailed (excess kurtosis) as a rotation's after
the gate, and 1.5-4 times before it, against 1.02-1.27 in Qwen3-1.7B's ungated heads. In Qwen3.5-2B, read as MLP
neurons are, a channel's value read names what drives it for 41% of poles (73% at the gated attention layers), its
gate's own read only early (30-73% at L0-L3), and its write promotes what follows from L15. The heads' own weight
reads, which average the gate out, barely beat chance. A gated attention layer's channels look far back and a DeltaNet
layer's near, and the gated layers go from an earlier copy of the current token to an earlier copy of the next, which
late channels write ([§31](docs/findings/ov-neurons.md#31-ov-neurons-a-gate-makes-a-heads-channels-units)).

**34. QK neurons: a Gated DeltaNet's key and query channels are units.** Rotating a DeltaNet head's keys and queries
together leaves it unchanged, but each channel passes its own convolution and SiLU, and the model uses that basis: a key
sits on 5-16 of its 128 channels against 42-45 after a rotation, and a position's readout on 3-13 QK neurons against
20-34. Blind raters, two Gemini and two Claude models, prefer native QK neurons to rotated ones in both Olmicro models
(AUC .67), though only about one in seven is rated clean; the clean ones write at an opener and read at its closer or
echo (an aside's parentheses, a modal and a later modal). The S-lens and R-lens reads of a side's row cover rows nearly
independently. A read splits exactly over the positions that wrote its slot, and a read of either sign mostly
retrieves what the `+` key side wrote, so each pole has a key column and a query column
([§34](docs/findings/qk-neurons.md#34-qk-neurons-a-gated-deltanets-key-and-query-channels-are-units)).

### X. Experiments built on the catalog

Three lines of work rest on their own checks and data more than on the catalog's tables, so they live in their own
repositories, under the same section numbers:

- [residual-geometry-experiment](https://github.com/stdlogits/residual-geometry-experiment): what the lenses miss, the
  dark sector (§21) and coordinate sectors (§22), and units matched across model families by where they fire (§27);
- [relict-experiment](https://github.com/stdlogits/relict-experiment): two mixed units and their fossils, relict
  generalization (§23), and secondary modes in Qwen3-8B (§24) and over training in Pythia and OLMo 3 7B (§25);
- [task-circuits-experiment](https://github.com/stdlogits/task-circuits-experiment): ten kinds of question traced
  through Qwen3-8B's neurons and heads (§26).

### Limits

- Two models read in depth, the rest through the same stages; labels for the models in the table above, Pythia and
  the two mixtures of experts (Qwen3-30B-A3B, Qwen3.5-35B-A3B) unlabelled. One lens corpus for text (English-heavy web text), COCO photos and ESC-50 sounds for Gemma 4's media
  lenses; text lenses averaged over 512 documents stratified across 128, 256 and 384 tokens (128-character poems for
  Daughter), which a lens depends on (finding 33).
- The R-lens ends at the penultimate layer, so the last block's units read with the logit lens (finding 30).
- Activations are bf16 passes over documents of up to 256 tokens; the exact drivers match an fp32 rerun through L9 on
  Qwen3-8B, and later layers are unchecked.
- The tests of each read are token-level; labels are written, scored and judged by Claude models, and a base's or a
  checkpoint's labels are its sibling's, read from the sibling's evidence (finding 32). Media labels name what a whole
  image or sound is about.
- Steering adds a write at every position of neutral text, up to many times its natural size: it measures a direction's
  average effect.

## Using the release

Read one MLP neuron's write through the R-lens:

```python
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
J = torch.load(hf_hub_download("stdlogits/rs-lenses-qwen3", "qwen3-8b/r-lens/lens.pt"), weights_only=True)["J"]

L, n, sign = 8, 344, +1                        # L8 mlp344 +
w = sign * model.model.layers[L].mlp.down_proj.weight[:, n].float()
h = J[L] @ w                                   # layer L's output -> the penultimate layer's output
h = h * torch.rsqrt(h.pow(2).mean() + 1e-6) * model.model.norm.weight.float()
print(tok.convert_ids_to_tokens((model.lm_head.weight.float() @ h).topk(8).indices))
```

Read which input tokens drive it, through the S-lens to the MLP input:

```python
K = torch.load(hf_hub_download("stdlogits/rs-lenses-qwen3", "qwen3-8b/s-lens/mid.pt"), weights_only=True)["K"]

layer = model.model.layers[L]
g = layer.post_attention_layernorm.weight.float()
a = g * layer.mlp.gate_proj.weight[n].float()
b = g * layer.mlp.up_proj.weight[n].float()
c = a / a.norm() + sign * b / b.norm()         # the pole's read direction
E = model.model.embed_tokens.weight.float()
scores = (E - E.mean(0)) @ (c @ K[L])          # token v: c · K_L (W_E[v] − mean(W_E))
print(tok.convert_ids_to_tokens(scores.topk(8).indices))   # the catalog also masks rare tokens
```

Query the catalog (one layer of MLP neuron reads is about 100 MB; every unit table keys on `(site, layer, unit, pole)`):

```python
import pandas as pd

base = "hf://datasets/stdlogits/neuron-lens-qwen3/qwen3-8b"
reads = pd.read_parquet(f"{base}/mlp_neurons/reads/L08.parquet")
reads.query("unit == 344 and pole == 1")[["write_R_str", "read_R_str", "read_S_str"]]

labels = pd.read_parquet(f"{base}/mlp_neurons/labels/L08.parquet")
labels.query("unit == 344 and pole == 1")[["fires", "fires_conf", "writes", "writes_conf", "labelled_on"]]

heads = pd.read_parquet(f"{base}/heads/reads.parquet").merge(
    pd.read_parquet(f"{base}/heads/acts.parquet"), on=["site", "layer", "unit", "pole", "kv_head"])
heads.query("layer == 20 and unit == 17")[["ov_R_str", "qk_S_str", "duplicate", "contexts"]]

# Lightweight all-sites index, circuit graph, and inverted token -> units index:
units = pd.read_parquet(f"{base}/units.parquet")
edges_in = pd.read_parquet(f"{base}/graph/L08.parquet").query("dst_site == 'mlp' and dst_unit == 344 and dst_pole == 1")
tok_units = pd.read_parquet(f"{base}/tokens/units.parquet").query("token_str == ' Paris' and role == 'write_R_z'")
```

An OV neuron of Qwen3.5-2B, and a token's reads end to end in Qwen3-1.7B:

```python
ov = pd.read_parquet("hf://datasets/stdlogits/neuron-lens-qwen3.5/qwen3.5-2b/ov_neurons/reads/L03.parquet")
ov.query("unit == 165 and pole == 1")[["head", "channel", "value_S_str", "gate_S_str", "write_R_str"]]

tokens = pd.read_parquet("hf://datasets/stdlogits/neuron-lens-qwen3/qwen3-1.7b/tokens/reads.parquet")
tokens.query("token_str == ' Paris'")[["write_R_z_str", "read_S_z_str"]]
```

Browse a local copy with `python -m neuron_lens.data.catalog show 8 344 +`, `head 20 17` or `search 'Bible|圣经'`.
[Drowse](https://github.com/stdlogits/drowse.ai)'s Python edition holds whole-model R-lenses only, so the R-lens of
record doesn't load there; `scripts/pipeline/export_rlens.py` exports a whole-model fit to a Drowse home.

For Gemma 4 12B, with this package installed (`neuron_lens.models.weights.tensors` reads only the named weights from the
checkpoint, so no model is loaded), read an MLP neuron's write:

```python
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from neuron_lens.units.mlp import directions
from neuron_lens.models.weights import tensors

M = "google/gemma-4-12B"
tok = AutoTokenizer.from_pretrained(M)
J = torch.load(hf_hub_download("stdlogits/rs-lenses-gemma-4", "gemma-4-12b/r-lens/lens.pt"), weights_only=True, mmap=True)["J"]
w = tensors(M, ["model.language_model.embed_tokens.weight", "model.language_model.norm.weight"])
E, g = w["model.language_model.embed_tokens.weight"].float(), w["model.language_model.norm.weight"].float()

L, n, sign = 33, 6099, +1                      # L33 mlp6099 +: pagodas, pandas, Mandarin speech
h = J[L].float() @ (sign * directions(M, L)["write"][:, n])   # the write: s · γ_post ⊙ W_down[:, n]
h = h * torch.rsqrt(h.pow(2).mean() + 1e-6) * g
print(tok.convert_ids_to_tokens((E @ h).topk(8).indices))      # tied unembedding
```

Its catalog is `hf://datasets/stdlogits/neuron-lens-gemma-4/gemma-4-12b` (the IT's, `gemma-4-12b-it`), laid out as
Qwen3's. The base's image and sound lenses are `gemma-4-12b/image/` and `gemma-4-12b/audio/`, each an `r-lens/` and an
`s-lens/`; the S-lens's `K[L]` is `[d, k]` with a `basis`: `K[L] @ basis` maps image or sound embeddings to layer `L`.
Its image and audio tables are `mlp_neurons/image/`, `mlp_neurons/audio/`, `mlp_neurons/{image,audio}_optimised.parquet`
and `heads/{image,audio}.parquet`. The IT's wait on a run in its chat template (finding 16).

## Reproducing

```bash
uv pip install -e ".[plots]"     # also: drowse (export to Drowse >= 6.0), media (Gemma 4's images and sound),
                                 # fla (DeltaNet kernels, CUDA)
python -m pytest -q              # estimator tests: brute-force Jacobians; kernel tests need CUDA
```

The pipeline, in run order. `NEURON_LENS_MODEL` picks the model (Qwen3-8B by default; `google/gemma-4-12B` for Gemma 4).
Runtime artifacts go to `data/` (ignored), compact results to `data/summary/` and figures to `docs/figures/`. Costs are
Qwen3-8B's unless marked; Gemma 4's lens fits take about 1.5× as long.

| script | what | cost |
|---|---|---|
| `pipeline/lens_corpus.py` | the lens corpus: the first 1,000 rows of DCLM-shuffled at a pinned revision (text lenses default to 512 documents stratified across 128, 256 and 384 tokens; 128-character generated poems for Daughter) | minutes |
| `pipeline/fit_lenses.py` | fit the R-lens, S-lens, streaming U-statistic Hessians (`{r,s}-lens/hess.pt`), and residual covariance (`cov.pt`) (`--lens R\|S\|cov`, or joint `cov,R,S`, and for Gemma 4 `--modality image\|audio`); the R-lens ends at the penultimate layer (or final readout on BAR / Daughter) unless `--layers` sets another target; resumable, shardable across GPUs, detachable | ~3 h per text lens on one H100; 45-90 min per media lens |
| `pipeline/act_corpus.py` | the activation corpora: web (held out from the lens), Chinese, Python, chat | minutes |
| `pipeline/token_counts.py` | token counts over the activation corpora, which set the kept tokens | minutes |
| `pipeline/export_rlens.py` | export a whole-model R-lens fit to a Drowse home | minutes |
| `pipeline/fit_bases.py` | fit ICA synthetic channel bases (`--sides k,q,ov`) for ungated softmax layers | minutes |
| `pipeline/activations.py` | one pass for every MLP neuron, head, and mixer unit (`--site mlp,ov,qk,k,q`): statistics, top firings, `peak_ngrams`, attention patterns, position 0 | ~70 min on an RTX 4090 |
| `pipeline/firings.py` | one pass over every unit's top firings (`--parts mlp,heads,ov,qk,kq,experts`): firing-averaged reads and folded aggregate RelP source shares (`firings`), plus in-context graph parts (`context_*` for `graph/L*.parquet`) | ~2 h for Gemma 4 on an H100 |
| `pipeline/drivers.py` | every kept token swept through 8 real documents: MLP neuron, head, OV neuron, QK neuron and K/Q drivers | 12 min (Qwen3-8B), 24 min (Gemma 4) on an H100 |
| `pipeline/reads.py` | weight-only reads of every unit through both lenses | 5-7 min on an H100, ~10 min per side on a Mac |
| `checks/reads_at_firings.py` | each read scored against the tokens around a unit's firings (findings §8) | |
| `pipeline/edges.py` | every unit's strongest direct weight edges (`--site mlp`, `ov`, `qk`, `kq`, `experts`; `--site kq` also writes `bilinear_M` graph parts) into graph parts | minutes |
| `pipeline/tokens.py` | every kept token's embedding and unembedding rows read end to end (`tokens/reads`) | |
| `pipeline/labels.py` | labels for every MLP, OV, QK, K, Q neuron, head and expert (`cards`, `pilot`, `submit`, `collect`, `shards`; `inherit` for a base or checkpoint), and blind checks | ~$34 for Qwen3-8B, ~$70 for Gemma 4 12B, ~$50 for Qwen3.5-9B with its OV neurons (Batch API) |
| `pipeline/index.py` | coalesce `graph/L*.parquet`, build `units.parquet` and `tokens/units.parquet`, and write `layers.parquet` and `manifest.json` | minutes |
| `pipeline/media/activations.py` | Gemma 4: every pole's activation over the labelled images and sounds; its exemplars | 25-40 min per modality on an H100, and 220 GB of RAM for the images |
| `pipeline/media/tables.py` | Gemma 4: the per-layer image and audio tables | ~15 min on an H100 |
| `pipeline/media/optimised.py` | Gemma 4: the optimised patches and sounds | ~25 min per modality on an H100 |
| `pipeline/figures.py` | every figure in `docs/figures/` | seconds |
| `release/publish.py` | release a model's lenses and catalog into its family's repos and rebuild both family cards (`--dry-run` first) | |

An Apple-silicon Mac runs everything but the lens fits and the GPU passes, which want a CUDA card (24 GB is enough for
the text passes). On a GPU machine, `scripts/ops/catalog_box.sh` sets up and runs the catalog's GPU stages in order
(`scripts/ops/catalog_queue.sh`, one queue per GPU; `scripts/ops/multi_gpu_queue.sh` for multi-GPU LPT scheduling), and `scripts/ops/fit_queue.sh` fits a list of models' lenses.
`scripts/checks/` holds the analyses behind the findings, each named in its findings section. [AGENTS.md](AGENTS.md)
describes the package and has the working notes.

<details><summary>Gemma 4 12B, in order</summary>

```bash
export NEURON_LENS_MODEL=google/gemma-4-12B   # or google/gemma-4-12B-it
python scripts/pipeline/fit_lenses.py --model $NEURON_LENS_MODEL --lens cov,R,S --docs 512
python scripts/pipeline/fit_lenses.py --model $NEURON_LENS_MODEL --lens S --modality image --docs 1000
python scripts/pipeline/fit_lenses.py --model $NEURON_LENS_MODEL --lens S --modality audio --docs 2000
python scripts/pipeline/fit_lenses.py --model $NEURON_LENS_MODEL --lens R --modality image --docs 512 --dim-batch 512
python scripts/pipeline/fit_lenses.py --model $NEURON_LENS_MODEL --lens R --modality audio --docs 512 --dim-batch 512
python scripts/pipeline/act_corpus.py --docs chat=8000    # Gemma's chat slice; the other slices are Qwen3-8B's
python scripts/pipeline/token_counts.py
python scripts/pipeline/activations.py --batch-docs 64
python scripts/pipeline/firings.py
python scripts/pipeline/drivers.py --batch 128
python scripts/pipeline/reads.py
python scripts/checks/reads_at_firings.py
python scripts/pipeline/edges.py
python scripts/pipeline/tokens.py
python scripts/pipeline/index.py
python scripts/pipeline/media/activations.py --modalities audio --batch 32   # then image: one at a time
python scripts/checks/crossmodal.py
python scripts/pipeline/media/tables.py
python scripts/pipeline/media/optimised.py --modality image                  # and audio
python scripts/checks/head_media.py
python scripts/checks/causal_lens.py measure --per-layer 24
python scripts/checks/causal_lens.py score --lenses logit,record
python scripts/pipeline/figures.py && python scripts/release/publish.py --dry-run   # the family's cards; then without --dry-run
```

</details>

## Related work

- Bills et al., [Language models can explain neurons in language
  models](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html) (2023): every GPT-2 XL neuron,
  from activations.
- Choi et al., [Scaling automatic neuron description](https://transluce.org/neuron-descriptions) (Transluce, 2024): every
  Llama-3.1-8B-Instruct neuron, both polarities.
- Gur-Arieh et al., [Enhancing automated interpretability with output-centric feature
  descriptions](https://arxiv.org/abs/2501.08319) (2025): descriptions from what a feature writes, combined with what makes
  it fire.
- Gurnee et al., [Universal neurons in GPT2 language models](https://arxiv.org/abs/2401.12181) (2024): prediction and
  suppression neurons; Stolfo et al., [Confidence regulation neurons in language models](https://arxiv.org/abs/2406.16254)
  (2024): entropy neurons.
- The lens sources above; [docs/design.md](docs/design.md#related-work) has the full list.

## Citing

Cite a unit by its address (`https://neuron-lens.com/qwen3-8b/L8/mlp344`), and the project as
[CITATION.cff](CITATION.cff) says:

```bibtex
@software{neuron_lens_2026,
  title  = {neuron-lens: every MLP neuron, attention head, expert, and mixer channel of open language models},
  author = {a9lim and treetowntree},
  year   = {2026},
  url    = {https://neuron-lens.com},
  note   = {Code: https://github.com/stdlogits/neuron-lens; data: https://huggingface.co/stdlogits (neuron-lens-<family>, rs-lenses-<family>)}
}
```

## License

The code, docs and lenses are [MIT](LICENSE). The catalog on the Hugging Face Hub is
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The upstream models are Apache 2.0 except Sprout 1.1 (MIT)
and Daughter (whose upstream model page states no license).
