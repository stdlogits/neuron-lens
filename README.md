# neuron-lens

What does each part of a large language model do? This project reads every MLP neuron and every attention head of
several open model families three ways: from their weights alone, through two Jacobian lenses; from what they do on 15M
tokens of real text; and from the exact tokens that drive them. Two models are read in the most depth,
[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (442,368 neurons, 1,152 heads) and
[Gemma 4 12B](https://huggingface.co/google/gemma-4-12B) (737,280 neurons, 768 heads), which also takes images and sound.
The rest of Qwen3 and Qwen3.5, OLMo 3 7B and its post-training checkpoints, and Pythia run through the same stages, to
see what changes with size, architecture and training. The result is a public catalog, the lenses that produced it, and
measurements of how far each way of reading goes.

Use it to find out what a neuron or attention head does, find the units behind a concept or a behaviour, label neurons
automatically, read a direction from the weights without running the model, or run the same pipeline on another model.
[docs/for-ai-assistants.md](docs/for-ai-assistants.md) says which part does which, and the site's
[Guide](https://neuron-lens.com/guide) walks through each.

- **Lenses:** a model repo per family, `stdlogits/rs-lenses-<family>`:
  [Qwen3](https://huggingface.co/stdlogits/rs-lenses-qwen3),
  [Qwen3.5](https://huggingface.co/stdlogits/rs-lenses-qwen3.5),
  [Gemma 4](https://huggingface.co/stdlogits/rs-lenses-gemma-4),
  [OLMo 3](https://huggingface.co/stdlogits/rs-lenses-olmo-3) and
  [Pythia](https://huggingface.co/stdlogits/rs-lenses-pythia). Each model's R-lens, S-lens and residual scale; for
  Gemma 4, its S-lens fitted on images and on sound too.
- **Catalog:** a dataset per family, `stdlogits/neuron-lens-<family>`:
  [Qwen3](https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3),
  [Qwen3.5](https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3.5),
  [Gemma 4](https://huggingface.co/datasets/stdlogits/neuron-lens-gemma-4),
  [OLMo 3](https://huggingface.co/datasets/stdlogits/neuron-lens-olmo-3) and
  [Pythia](https://huggingface.co/datasets/stdlogits/neuron-lens-pythia). Every neuron's and head's reads, activation
  statistics and token drivers; what the residual holds where each unit fires, what drives it and how units are wired;
  every kept token read end to end; Qwen3.5's attention neurons; and labels in words.
- Qwen3's two repos are the 2.x release's `stdlogits/rs-lenses` and `stdlogits/neuron-lens`, renamed; cards under the
  old names point to every family's. The 2.x release, every family's, is tagged `v2` in Qwen3's two repos (`revision="v2"`).
- **Browse it:** [neuron-lens.com](https://neuron-lens.com), or from an AI assistant through its MCP server,
  `https://neuron-lens.com/mcp` (no sign-in; in Claude, a custom connector).
- **Results:** [docs/findings/](docs/findings/README.md). **Methods:** [docs/design.md](docs/design.md).

| family | models in this release | labels |
|---|---|---|
| Qwen3 | 0.6B, 1.7B, 4B, 8B, 14B and their bases | every pole and head of the post-trained models; each base takes its sibling's |
| Qwen3.5 | 0.8B, 2B, 4B, 9B and their bases | every pole, head and attention neuron of the post-trained models; each base takes its sibling's |
| Gemma 4 | 12B IT and base in text, the base also in images and sound | each its own |
| OLMo 3 | 7B: the base ([Olmo-3-1025-7B](https://huggingface.co/allenai/Olmo-3-1025-7B)), Instruct-SFT, Instruct-DPO, Instruct, Think-SFT, Think-DPO, Think | the Instruct's, which the others take |
| Pythia | 14M, 70M, 160M, 410M, 1B, 1.4B, 2.8B, 6.9B | none |

The labels are Claude Haiku 5.5's. Still to come: the mixtures of experts Qwen3-30B-A3B and Qwen3.5-35B-A3B.

**New since 2.x:** the R-lens of record ends at the penultimate layer (finding 30); read rows reach the R-lens through
its polar factor in the residual's metric (finding 29); every family's lenses take the same 128-token documents (finding
33); Qwen3.5's gated output channels are catalogued as units (finding 31); every kept token has its own reads (finding
28); and labels cover Qwen3.5, Gemma 4's IT and OLMo 3 too, with bases and checkpoints taking their sibling's where
post-training keeps the neurons (finding 32).

By [@_a9lim](https://x.com/_a9lim) and [@treetowntree](https://x.com/treetowntree), with Claude.
[Matthew Khoriaty](https://www.lesswrong.com/users/matthew-khoriaty) raised the question of what MLPs add beyond
amplifying their input and suggested the orthogonal write read (finding 6), and spotted the junk input reads that led to
the residual's metric (finding 29).

## Background

### Neurons and heads

A transformer keeps one vector per token, the *residual stream* (4,096 numbers in Qwen3-8B). Each of its 36 layers reads
that stream and adds to it, in two steps:

- **Attention heads move information between tokens.** At each position, a head looks back over the earlier tokens and
  copies something from them into the current one. Its *QK circuit* decides where it looks; its *OV circuit* decides what
  it copies. Qwen3-8B has 32 heads a layer. Head L20h17, for example, copies *she* forward and pushes against *he*.
- **MLP neurons transform what is already there, one position at a time.** A neuron measures how strongly the stream
  points along a direction it reads (its *activation*), then adds a fixed vector (its *write*) scaled by that activation.
  Qwen3-8B has 12,288 a layer. In Qwen's SwiGLU MLPs the activation is a gated projection of the stream times a plain
  linear one ("gate" times "up"), so it can be positive or negative, and each neuron has two *poles* that can mean
  different things. `L8 n344 +` (layer 8, neuron 344, positive pole) fires on *owl* and writes toward owls and night.

At the bottom, the embedding matrix `W_E` turns each input token into its starting vector; after the last layer, a final
normalization (`norm`, an RMSNorm) and the unembedding matrix `W_U` turn each position's vector into next-token
probabilities. Gemma 4 12B is built the same way, with 48 layers, 16 heads and 15,360 neurons a layer (GELU in place of
SiLU in the gate, so its neurons have two poles too), and its input positions can also hold a patch of an image or 40 ms
of sound. Pythia's MLPs are ungated, so its neurons have one pole.

![What neurons and heads do](docs/figures/01_anatomy.png)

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
  reads toward Chinese tokens and noise (finding 30). On Qwen3-8B it predicts what steering a neuron does better than
  the J-lens from layer 3 to 17.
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

For each model, both lenses are fitted on the same 1,000 documents of
[DCLM](https://huggingface.co/datasets/HuggingFaceFW/dclm_100BT-shuffled), 128 tokens each for every family (a lens
moves with its documents' length, finding 33), at 11-16 s per document per lens on one H100; Gemma 4's S-lens is also
fitted on images (COCO) and sounds (ESC-50). Fitting needs no training objective: each is an average of exact
linearizations. Reads are scale-free (the final norm removes a vector's size), so they describe directions, not effect
sizes. Beside the lenses, each model has its residual's scale per coordinate (`scale.pt`): a unit's read row is a
covector, and it reaches the R-lens through that metric (finding 29).

## The catalog

Each family's catalog is one dataset with a folder per model. Every gated neuron has a `+` and a `−` pole, so the
catalog has 884,736 neuron entries and 1,152 heads for Qwen3-8B, and 1,474,560 neuron entries and 768 heads for each
Gemma 4 12B; the family cards give every model's counts. Each unit is read from three sides:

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

Some Qwen3-8B neuron entries (top tokens, abridged; ⟦ ⟧ marks the token where it fires):

| pole | fires on | exact drivers | R-lens read of its input | R-lens read of its write |
|---|---|---|---|---|
| `L1 n11672 −` | 德⟦國⟧ (Germany) | 德国, german, Germany | noise (S-lens read: German, Germany, 德国) | German, Germany, then hub tokens |
| `L8 n344 +` | the sound of the⟦ ow⟧ls | owl, Owl, OWL, Athena | Owl, owl, 星空 (starry sky) | owl, noct, bedtime, night |
| `L8 n1931 +` | non-B⟦ib⟧lical, God's⟦ Word⟧ | biblical, 圣经 (Bible), Scripture | Bible, 圣经, scripture, Christianity | 圣经, Bible, 基督徒 (Christians), Scripture |
| `L28 n8868 −` | quite⟦ arist⟧ocratic, a⟦ plut⟧ocracy | arist, bureauc, democr, anarch | democracy, 民主 | democracy, 民主, democratic |
| `L30 n1034 +` | is⟦ once⟧ again | Once, once | again, 再次 | again, 再次, Again |
| `L35 n9510 +` | hashes and IDs: jsessionid=⟦0⟧000 | unrelated words | the, a and digits | none: it sets the output's temperature |

And some heads, read from the weights:

| head | what its weights say |
|---|---|
| `L20h17` | copies *she, herself, 她* and suppresses *he, himself* (and the reverse when it reads *himself*) |
| `L26h31` | copies quantities: weight, 体重 (body weight), strength, temperature |
| `L34h1`, `L32h9` | L34h1 copies surnames (Heller, Crosby, Gallagher); L32h9, a copy-suppression head, suppresses the same ones |
| `L1h28` | a duplicate-token head: as a query it seeks the same token again (Paris → Paris), and copies almost nothing |
| `L0h27` | attends to the starts of code and documents (`/*`, `import`) |

**Attention neurons.** Where a layer's mixer output is gated elementwise, as in Qwen3.5's gated attention and Gated
DeltaNet layers, the gate fixes a basis an ungated head lacks, and each output channel is a unit with a neuron's
symmetry: an *attention neuron*, with two poles, written `L3 a165 +` (coordinate 165 of the input to layer 3's output
projection). The catalog reads each as it reads a neuron, through its value row (read where its head attends), its gate
row (read at its own position) and its write; Qwen3.5-2B has 98,304 attention-neuron poles beside its 294,912 neuron
poles (finding 31). `L3 a165 +` fires in gambling text, and its value, gate and write all read gambling.

**Tokens.** Every S-lens's map from the embeddings to the penultimate layer, where the R-lens ends, is its model's token
map up to the last block. Each kept token's embedding row is read forward through it (what the token leads the model to
say) and its unembedding row back (which input tokens make the model say it): in Qwen3-1.7B, ` Paris` → France, 巴黎,
French, Jean, and ` king` ← kingdom, lord, throne, royal (finding 28).

Neurons, attention neurons and heads get the same tables, one row per pole or per head: `reads` (weight-only lens
reads), `acts` (activation statistics and top firings), `drivers` (exact token drivers), `firings` (what the residual
holds, what the layer writes and what the model predicts where a unit fires), `sources` (what drives a unit when it
fires, and what fires with it), `edges` (the strongest direct weight edges) and `labels` (Claude Haiku 5.5's labels in
words, with `labelled_on` naming the model whose evidence was labelled). Tokens get `tokens/reads`; Qwen3's pruned pairs
and their bases add `lineage`; Gemma 4 adds `image`, `audio` and their optimised inputs. Each family's dataset card documents every
column.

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

**2. Where neurons fire.** Over 15M positions, the typical activation is flat at 3-5 from L5 to L21 and grows tenfold to
L35. At L1, 56% of poles are near-silent; at L2-L3, most do their work at the first position alone. Chinese-selective
poles sit at both ends of the network, code-selective ones at L10-L30, and poles selective for the chat slice fire on
ChatGPT's register (" delve", "As of 2021") ([§2](docs/findings/lenses.md#2-activations-over-15m-positions)).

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
swapped, and in Qwen3.5's 0.8B, 2B and 4B the steering check moves by under 0.02 from L4. Every family's lenses take the
same 128-token documents ([§33](docs/findings/lenses.md#33-document-length)).

### II. Reading a neuron from its weights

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
`L21 n1180 −` reads *women* and writes women, wives and husbands; with what it reads removed, its write reads parenting,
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
wrong: an R-lens read reads forward (`L30 n7004 +` fires on *play* and reads *role*), and from L7 a firing's own token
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
four L34 neurons clear before the output. L35 n9510 + fires on hashes and IDs, where the next token is hard to guess, and
raises the output's entropy through this scale: an entropy neuron in the sense of Stolfo et al. (2024)
([§9](docs/findings/units-in-context.md#9-attention-sinks-the-outputs-temperature-and-entropy-neurons)).

**10. What each head copies and attends to, from the weights.** Qwen3-8B has 33 induction heads, 33 duplicate-token
heads, 4 previous-token heads and 16 sink heads, and removing any one head costs in-context copying at most 0.07 nats.
A head's keys and values read best through the S-lens (a head reads what a position holds), its output through the S-lens
early and the R-lens from L9. Feeding each token's footprint through a head's circuits gives token-by-token maps: the OV map
says what it copies and suppresses (L26h31 copies quantities; L32h9 suppresses the surnames L34h1 copies) and predicts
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

**12. What feeds a neuron: the wiring is in the weights, the traffic in the context.** A neuron's write reaches every
later neuron's input unchanged, so the weights give an edge between every pair of poles. Concept poles are wired from
their concept (an L14 animals pole from L12's dogs-and-pets pole), and an edge ranks every upstream neuron's actual
effect at Spearman 0.88. But when a pole fires, a few units drive it, and they are units firing with it: its 64 largest
sources carry nearly all its activation, its 64 weight edges about a tenth. Heads carry a quarter to two fifths by band
(half at L13-L20). Into a head, the value and keys come mostly from neurons, and the query a third to a half from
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
0.47-0.53), an attention neuron's at 0.71-0.76 and a head's at 0.61-0.77. Asked to predict activations token by token, they correlate at 0.16 on Qwen3-8B (another pole's label: 0.01):
they name the context a pole fires in more often than the token ([§13](docs/findings/labels.md#13-labels-from-the-evidence)).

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
| `L14 n8313 +` | mosque indoor | Arabic | Amal, أ, Mohamed, Noor | Arabic, Quran, islamic, Saudi |
| `L33 n5249 +` | tacos | Spanish | Peruvian, Ecuadorian, Mexican, Aztecs | Mexican, 墨西哥 (Mexico), Mexico |
| `L33 n6099 +` | pagoda | Mandarin Chinese | WeChat, Xiaomi, Weibo, Shanghai | Chinese, China, Beijing, 中国 |
| `L37 n7165 +` | giant panda | Mandarin Chinese | 熊猫 (panda), 四川 (Sichuan), 成都 (Chengdu) | panda, 熊猫, Chengdu |

![One concept in text, images and sound](docs/figures/22_crossmodal.png)

**18. Heads carry what an image shows into the text.** With an image in the prompt followed by ` a`, Gemma 4 gives the
image's own label a lower loss than another class's 97% of the time. Early heads attend within the image, from a patch to
its neighbours; the text reads the image most at L23-L31. Zeroing single heads (L28h6, L29h1, L29h9, L25h2) costs the
right label more than a wrong one, and from L35 heads write the right class. With a sound, the model prefers the right
label only 55% of the time, and no head carries it
([§18](docs/findings/gemma-4.md#18-attention-heads-in-image-and-audio-contexts)).

![Heads in image and audio contexts](docs/figures/23_heads_media.png)

**32. Gemma 4 12B IT's neurons are not its base's.** In Qwen3 and Qwen3.5, post-training keeps the neurons: neuron `n`
of a base fires where neuron `n` of its post-trained sibling does (median r 0.81-0.98 by layer in Qwen3-1.7B, 0.83-0.98
in the 8B, 0.90-0.98 in Qwen3.5-2B). OLMo 3 7B's checkpoints keep its Instruct's (0.96-1.00 along the Instruct line,
0.75-0.98 along the Think line, 0.56-0.93 for the base) and share 27-98% of a pole's top documents with it (a shuffled
pairing: 0.1-0.2%). Gemma 4 12B's IT doesn't (0.06-0.66): its weights moved in a period of six layers that follows its
attention layout, and its late writes name the next token for 6-10% of poles, against the base's 26-27%. So Qwen3's and
Qwen3.5's bases and OLMo 3's checkpoints take their labelled sibling's labels, and each Gemma has its own labels and
reading plan ([§32](docs/findings/gemma-4.md#32-gemma-4-12b-its-neurons-are-not-its-bases)).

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
the 0.6B's; the catalog's `lineage` table holds them. Qwen3.5's 0.8B and 4B descend from its 2B and 9B the same way, by
their residual coordinates ([§20](docs/findings/qwen3-sizes.md#20-qwen3-4b-and-06b-are-pruned-from-the-8b-and-the-17b)).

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
their hub tokens. Taken in the residual's metric (the row times the residual's scale per coordinate, `scale.pt`), Gemma
4's input reads name the exact drivers for 29% of poles, against 2%. The catalog goes one step further, to the R-lens's
polar factor in that metric (`S # Q⁻¹`), which whitens a read under the lens it is read through: over every Qwen3-8B
pole, under the whole-model lens, the share of input reads naming the exact drivers rises from 0.18 to 0.25, most early
(0.04 to 0.11 at L0-L3). A vector set against the S-lens's footprints goes through the S-lens's polar factor the same
way ([§29](docs/findings/metric.md#29-the-residuals-metric)).

### IX. Attention neurons

**31. A gate makes a head's channels units.** An ungated head's value space has no preferred basis; a gate on each
output channel leaves only permutations and scales, so each channel is a unit with a neuron's symmetry. Qwen3.5 uses
that basis: its channels' activity is 2.4-25 times as heavy-tailed (excess kurtosis) as a rotation's after the gate, and
1.5-4 times before it, against 1.02-1.27 in Qwen3-1.7B's ungated heads. Read as neurons in Qwen3.5-2B, a channel's value
read names what drives it for 41% of poles (73% at the gated attention layers), its gate's own read only early (30-73%
at L0-L3), and its write promotes what follows from L15. The heads' own weight reads, which average the gate out, barely
beat chance. A gated attention layer's channels look far back and a DeltaNet layer's near, and the gated layers go from
an earlier copy of the current token to an earlier copy of the next, which late channels write
([§31](docs/findings/attention-neurons.md#31-a-gate-makes-a-heads-channels-units)).

Findings 21-27 rest on their own checks more than on the catalog's tables, and are slated to move, with their checks, to
separate experiment repositories.

### X. What the lenses miss

**21. The dark sector.** At each layer of Qwen3-8B a few directions carry 90% of what the R-lens reads from the layer's
neurons (60-192 of 4,096 at L0-L3); the rest, the dark sector, holds 87-95% of the residual early and 71-81% at L4-L15.
Removing one layer's dark sector moves the predictions 300-5,700 times more than the lens predicts, and breaks something
different at each depth: word forms, the kind of document and syntax early, facts and the use of context in the middle,
the pieces that finish a word late. Yet what two prompts differ in (which country, the answer's language, story or
small talk) moves with the bright sector from L4-L12, and the dark part of the difference changes nothing: the dark
sector likely holds what prompts share. About 3,000 directions are quieter than chance to both lenses, and this doubly
dark sector carries a half to two thirds of the dark sector's cost
([§21](docs/findings/residual-geometry.md#21-the-dark-sector-what-the-r-lens-barely-reads)).

**22. Coordinate sectors.** In Qwen3-8B and Gemma 4, as Briggs (2026) found in a larger Gemma, the R-lens reads the
residual mostly off a block of its raw coordinates: the top 11% carry 0.74-0.97 of the readout through the middle
layers, against 0.17-0.33 for the best 11% of a random basis, and the layers' writes avoid them. Inside the block the
features are rotated, so single coordinates are not units. Where the R-lens's block meets the S-lens's lies a
persistent core of 190-365 coordinates; removing it at L8-L12 adds 3 nats a token and dissolves the text into function
words. Late, the prediction moves to the remaining coordinates and spreads over them. Per-coordinate scales set the
layout (the residual's in Qwen, the norms' weights in Gemma): units read and write the sectors near chance, apart from
a few sink, duplicate-token and spelling units. Swapped between the two models as in Plato's Key, a factual prompt's
subject key transfers in 0.54-0.57 of swaps once the map is fitted in each model's metric frame (in raw coordinates it
fails into Gemma). It rides on the coordinates outside the lenses' blocks, spread over most of them within a few
hundred directions; the core carries it only for one-token subjects
([§22](docs/findings/residual-geometry.md#22-coordinate-sectors-where-the-residual-keeps-what-the-lenses-read)).

### XI. Mixed units

**23. Two mixed units and their fossils: relict generalization.** Qwen3-32B is Qwen3-14B grown, its layers matching the
14B's neuron for neuron, and its well-known Colorado neuron, which also fires on code using the Tornado web framework,
is the 14B's L31 n11703, Tornado mode included. The mode enters at L11, in a unit that fires as hard on Tornado code as
on Bolivia's Altiplano; the Colorado units after it read its write as a plateau signal and inherit a weaker copy. That
unit keeps fossils of MongoDB (its read still predicts ` bson`, 6th to 11th of 124k, and Motor, MongoDB's driver for
Tornado, drives it), yet MongoDB code doesn't drive it and removing MongoDB's directions leaves its Tornado firing
intact. This suggests relict generalization: a chain of related steps (Tornado, MongoDB, Mongolia, high plateaus) whose
middle training pruned, leaving the ends joined. A second 14B unit, L33 n4648, fires on baseball and on blood glucose
and nothing between. One of its inputs, a baseball unit at L29, fires as hard on SSH and reads a halo of baseball's
other senses (brewing, banks, `bash`, credentials), and the glucose units' reads carry the same credentials; only SSH,
and weakly yeast, still drive anything. Qwen3-8B has none of these mixes. The two cases suggest a limited superposition:
unrelated concepts that each stay legible, left side by side when later training cuts the steps between
([§23](docs/findings/relict.md#23-two-mixed-units-and-their-fossils-relict-generalization)).

**24. Secondary modes: weights propose, contexts check.** For 2,000 of Qwen3-8B's poles, each pole's strongest weight
inputs were checked on those inputs' own top contexts and a judge said whether what they share is the pole's job. 13% of
proposed inputs drive their pole, at a median 0.35 of its peak, below its top firings. 15-33% of poles by band have an
input the judge calls unrelated (10-22% net of its false calls), 2-4% one that drives them to half their peak, and such
modes rarely spread to the units that share the pole's job. No weight-only score tells unrelated inputs from related ones
(AUROC 0.52-0.61), but the similarity of the two units' catalog labels does (0.74)
([§24](docs/findings/relict.md#24-secondary-modes-weights-propose-contexts-check)).

**25. Secondary modes over training: Pythia and OLMo 3 7B.** On four Pythia sizes (160M-6.9B) and 13 checkpoints of
three of them, a judge calls about half of the confirmed inputs unrelated to the neuron's main job at the end (59% at
160M, 50% at 1.4B and 6.9B), most of them unrelated when the link formed too, with no net drift; the verdicts are noisy,
most of all early, so these numbers need manual review. OLMo 3 7B keeps a checkpoint every 1,000 steps. 1,268 of its
704,508 firing poles have top documents in two unrelated groups, and the two jobs reach the top 64 one at a time far more
often than two halves of one topic do. Fixed documents run at every checkpoint show neither job above chance at initialization,
both by step 1k, and the second, weaker, strengthening steadily until it reaches the top: its arrival is mostly a change in
prominence. No shared token or string falls away around it; the one trace of a common root is that a topic pole's two
groups share slightly more firing tokens in the first 8k steps than at the end. A relict path could still hide before
step 1k ([§25](docs/findings/relict.md#25-secondary-modes-over-training-pythia-and-olmo-3-7b)).

### XII. Circuits by task

**26. Ten kinds of question, traced.** 120 questions of ten kinds (recall, arithmetic, two-hop recall, logic, theory of
mind, self-knowledge, knowing what it knows, IOI, translation, sentiment) were traced exactly from the answer's margin
over a distractor back through Qwen3-8B's neurons and heads, without a replacement model. The graphs recover known
circuits (IOI's name movers and S-inhibition head, two-hop recall resolving its bridge at the landmark), and removing
their top units flips the answers where random units don't. The middle layers sort questions by kind and the late ones
by their answer. The choice among candidates travels largely in directions the output readout can't see: attention's
queries and keys read them at 2-12 times chance, and swapping that 5% of the residual between two names makes the model
answer the other name, where a random 5% never does. Exploratory
([§26](docs/findings/task-circuits.md#26-circuits-by-task-ten-kinds-of-question-traced)).

### XIII. Across model families

**27. Units across families.** Both catalogs ran the same documents, so Gemma 4's and Qwen3-8B's poles can be matched by
where they fire hardest, with no map. A Gemma pole's top firings coincide with a Qwen pole's far past chance at every
depth (11-62% of a layer's poles have a confident partner, against 0.06% or less for a shifted null), 119,352 pairs are
each other's best partner, and their depths line up: Gemma's first fourteen layers meet Qwen's first six, then the two
run a layer for a layer. Over ordinary text the pairs move together weakly (median ρ 0.10, 22% above 0.3): what they
share is their tails. A rotation fitted on the two residuals carries Gemma's content into Qwen's lens, Gemma's mid-depth
d reading better there than in either model's own, but leaves the matched units unaligned; a rotation fitted on the
units aligns them and carries no states, and sending the units' activity through their partners carries less than the
state map does. Exploratory
([§27](docs/findings/residual-geometry.md#27-units-across-families-matched-by-where-they-fire)).

### Limits

- Two models read in depth, the rest through the same stages; labels for the models in the table above, Pythia
  unlabelled. One lens corpus for text (English-heavy web text), COCO photos and ESC-50 sounds for Gemma 4's media
  lenses; lenses averaged over 128-token documents, which a lens depends on (finding 33).
- The R-lens ends at the penultimate layer, so the last block's units read with the logit lens (finding 30).
- Activations are bf16 passes over documents of up to 256 tokens; the exact drivers match an fp32 rerun through L9 on
  Qwen3-8B, and later layers are unchecked.
- The tests of each read are token-level; labels are written, scored and judged by Claude models, and a base's or a
  checkpoint's labels are its sibling's, read from the sibling's evidence (finding 32). Media labels name what a whole
  image or sound is about.
- Steering adds a write at every position of neutral text, up to many times its natural size: it measures a direction's
  average effect.

## Using the release

Read one neuron's write through the R-lens:

```python
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
J = torch.load(hf_hub_download("stdlogits/rs-lenses-qwen3", "qwen3-8b/r-lens/lens.pt"), weights_only=True)["J"]

L, n, sign = 8, 344, +1                        # L8 n344 +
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

Query the catalog (one layer of neuron reads is about 100 MB):

```python
import pandas as pd

base = "hf://datasets/stdlogits/neuron-lens-qwen3/qwen3-8b"
reads = pd.read_parquet(f"{base}/neurons/reads/L08.parquet")
reads.query("neuron == 344 and pole == 1")[["write_R_str", "read_R_str", "read_S_str"]]

labels = pd.read_parquet(f"{base}/neurons/labels/L08.parquet")
labels.query("neuron == 344 and pole == 1")[["fires", "fires_conf", "writes", "writes_conf", "labelled_on"]]

heads = pd.read_parquet(f"{base}/heads/reads.parquet").merge(pd.read_parquet(f"{base}/heads/acts.parquet"))
heads.query("layer == 20 and head == 17")[["ov_R_str", "qk_S_str", "duplicate", "contexts"]]
```

An attention neuron of Qwen3.5-2B, and a token's reads end to end in Qwen3-1.7B:

```python
attn = pd.read_parquet("hf://datasets/stdlogits/neuron-lens-qwen3.5/qwen3.5-2b/attn_neurons/reads/L03.parquet")
attn.query("neuron == 165 and pole == 1")[["head", "channel", "value_S_str", "gate_S_str", "write_R_str"]]

tokens = pd.read_parquet("hf://datasets/stdlogits/neuron-lens-qwen3/qwen3-1.7b/tokens/reads.parquet")
tokens.query("token_str == ' Paris'")[["write_R_z_str", "read_S_z_str"]]
```

Browse a local copy with `python -m neuron_lens.catalog show 8 344 +`, `head 20 17` or `search 'Bible|圣经'`.
[Drowse](https://github.com/stdlogits/drowse) holds whole-model R-lenses only, so the R-lens of record doesn't load
there; `04_export_rlens.py` exports a whole-model fit to a Drowse home.

For Gemma 4 12B, with this package installed (`neuron_lens.weights.tensors` reads only the named weights from the
checkpoint, so no model is loaded), read a neuron's write:

```python
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from neuron_lens.neurons import directions
from neuron_lens.weights import tensors

M = "google/gemma-4-12B"
tok = AutoTokenizer.from_pretrained(M)
J = torch.load(hf_hub_download("stdlogits/rs-lenses-gemma-4", "gemma-4-12b/r-lens/lens.pt"), weights_only=True, mmap=True)["J"]
w = tensors(M, ["model.language_model.embed_tokens.weight", "model.language_model.norm.weight"])
E, g = w["model.language_model.embed_tokens.weight"].float(), w["model.language_model.norm.weight"].float()

L, n, sign = 33, 6099, +1                      # L33 n6099 +: pagodas, pandas, Mandarin speech
h = J[L].float() @ (sign * directions(M, L)["write"][:, n])   # the write: s · γ_post ⊙ W_down[:, n]
h = h * torch.rsqrt(h.pow(2).mean() + 1e-6) * g
print(tok.convert_ids_to_tokens((E @ h).topk(8).indices))      # tied unembedding
```

Its catalog is `hf://datasets/stdlogits/neuron-lens-gemma-4/gemma-4-12b` (the IT's, `gemma-4-12b-it`), laid out as
Qwen3's. The base's image and sound lenses are `gemma-4-12b/image/` and `gemma-4-12b/audio/`, each an `r-lens/` and an
`s-lens/`; the S-lens's `K[L]` is `[d, k]` with a `basis`: `K[L] @ basis` maps image or sound embeddings to layer `L`.
Its image and audio tables are `neurons/image/`, `neurons/audio/`, `neurons/{image,audio}_optimised.parquet` and
`heads/{image,audio}.parquet`. The IT's wait on a run in its chat template (finding 16).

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
| `01_lens_corpus.py` | the lens corpus: the first 1,000 rows of DCLM-shuffled at a pinned revision | minutes |
| `02_fit.py` | fit the R-lens, S-lens or scale (`--lens R\|S\|scale`, and for Gemma 4 `--modality image\|audio`), on 128-token documents; the R-lens ends at the penultimate layer unless `--layers` sets another target; resumable, shardable across GPUs, detachable | ~3 h per text lens on one H100; 45-90 min per media lens |
| `05_act_corpus.py` | the activation corpora: web (held out from the lens), Chinese, Python, chat | minutes |
| `03_token_counts.py` | token counts over the activation corpora, which set the kept tokens | minutes |
| `04_export_rlens.py` | export a whole-model R-lens fit to a Drowse home | minutes |
| `06_activations.py` | one pass for every neuron and head (`--site attn`: attention neurons): statistics, top firings, attention patterns, position 0 | ~70 min on an RTX 4090 |
| `17_firings.py` | one pass over every unit's top firings (`--parts neurons,heads,attn,experts`): the residual, the layer's output and the model's prediction there (`firings`), and what drives each unit (`sources`) | ~2 h for Gemma 4 on an H100 |
| `07_drivers.py` | every kept token swept through 8 real documents: neuron, head and attention-neuron drivers | 12 min (Qwen3-8B), 24 min (Gemma 4) on an H100 |
| `08_reads.py` | weight-only reads of every unit through both lenses | 5-7 min on an H100, ~10 min per side on a Mac |
| `checks/reads_at_firings.py` | each read scored against the tokens around a unit's firings (findings §8) | |
| `16_edges.py` | every unit's strongest direct weight edges (`--site attn`, `--site experts`) | minutes |
| `18_tokens.py` | every kept token's embedding and unembedding rows read end to end (`tokens/reads`) | |
| `10_labels.py` | a label for every pole, head and attention neuron by Claude Haiku 5.5 (`cards`, `pilot`, `submit`, `collect`, `shards`; `inherit` for a base or checkpoint), and the heads' blind check | ~$34 for Qwen3-8B, ~$70 for Gemma 4 12B, ~$50 for Qwen3.5-9B with its attention neurons (Batch API) |
| `13_media_activations.py` | Gemma 4: every pole's activation over the labelled images and sounds; its exemplars | 25-40 min per modality on an H100, and 220 GB of RAM for the images |
| `14_media_tables.py` | Gemma 4: the per-layer image and audio tables | ~15 min on an H100 |
| `15_media_optimised.py` | Gemma 4: the optimised patches and sounds | ~25 min per modality on an H100 |
| `11_figures.py` | every figure in `docs/figures/` | seconds |
| `12_release.py` | release a model's lenses and catalog into its family's repos and rebuild both family cards (`--dry-run` first) | |

An Apple-silicon Mac runs everything but the lens fits and the GPU passes, which want a CUDA card (24 GB is enough for
the text passes). On a GPU machine, `scripts/catalog_box.sh` sets up and runs the catalog's GPU stages in order
(`scripts/catalog_queue.sh`, one queue per GPU), and `scripts/fit_queue.sh` fits a list of models' lenses.
`scripts/checks/` holds the analyses behind the findings, each named in its findings section. [AGENTS.md](AGENTS.md)
describes the package and has the working notes.

<details><summary>Gemma 4 12B, in order</summary>

```bash
export NEURON_LENS_MODEL=google/gemma-4-12B   # or google/gemma-4-12B-it
python scripts/02_fit.py --model $NEURON_LENS_MODEL --lens R --docs 1000             # and --lens S, --lens scale
python scripts/02_fit.py --model $NEURON_LENS_MODEL --lens S --modality image --docs 1000
python scripts/02_fit.py --model $NEURON_LENS_MODEL --lens S --modality audio --docs 2000
python scripts/02_fit.py --model $NEURON_LENS_MODEL --lens R --modality image --docs 512 --dim-batch 512
python scripts/02_fit.py --model $NEURON_LENS_MODEL --lens R --modality audio --docs 512 --dim-batch 512
python scripts/05_act_corpus.py --docs chat=8000    # Gemma's chat slice; the other slices are Qwen3-8B's
python scripts/03_token_counts.py
python scripts/06_activations.py --batch-docs 64
python scripts/17_firings.py
python scripts/07_drivers.py --batch 128
python scripts/08_reads.py
python scripts/checks/reads_at_firings.py
python scripts/16_edges.py
python scripts/18_tokens.py
python scripts/13_media_activations.py --modalities audio --batch 32   # then image: one at a time
python scripts/checks/crossmodal.py
python scripts/14_media_tables.py
python scripts/15_media_optimised.py --modality image                   # and audio
python scripts/checks/head_media.py
python scripts/checks/causal_lens.py measure --per-layer 24
python scripts/checks/causal_lens.py score --lenses logit,hub
python scripts/11_figures.py && python scripts/12_release.py --dry-run   # the family's cards; then without --dry-run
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

Cite a unit by its address (`https://neuron-lens.com/qwen3-8b/L8/n344`), and the project as [CITATION.cff](CITATION.cff)
says:

```bibtex
@software{neuron_lens_2026,
  title  = {neuron-lens: every MLP neuron and attention head of open language models},
  author = {a9lim and treetown and Claude},
  year   = {2026},
  url    = {https://neuron-lens.com},
  note   = {Code: https://github.com/stdlogits/neuron-lens; data: https://huggingface.co/stdlogits (neuron-lens-<family>, rs-lenses-<family>)}
}
```

## License

The code and docs in this repository are [MIT](LICENSE). The lenses and the catalog on the Hugging Face Hub are
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the models are Apache 2.0.
