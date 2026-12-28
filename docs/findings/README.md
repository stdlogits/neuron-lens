# Findings

What the catalog shows about the neurons and attention heads of Qwen3-8B, Gemma 4 12B (in text, images and sound) and the
rest of the Qwen3 family to 14B, and how far each way of reading them goes. Each section gives its setup, its results
against controls, and its limits; the methods are in [design.md](../design.md) and the overview in the
[README](../../README.md). The sections are grouped by topic into documents:

| | § | in one line |
|---|---|---|
| **[The lenses and the corpus](lenses.md)** | [§1](lenses.md#1-the-lenses-stability-and-corpus-dependence) | both lenses' halves agree within 0.06; a chat-fitted lens changes tokens, not concepts or causal scores |
| | [§2](lenses.md#2-activations-over-15m-positions) | scale, near-silent L1, first-position L2-L3, language and code selectivity at the ends of the network |
| | [§30](lenses.md#30-where-the-r-lens-ends) | the R-lens ends at the penultimate layer: through the last block, its averaged map leans reads to Chinese tokens and noise; ending before it reads cleaner and names drivers more often |
| | [§33](lenses.md#33-document-length) | a lens moves with its documents' length beyond its sampling error, a softmax model's more than a DeltaNet hybrid's; in Qwen3.5-0.8B the change sits in its late softmax layers, and its reads at 128 tokens keep their meaning |
| **[Reading an MLP neuron from its weights](reading-neurons.md)** | [§3](reading-neurons.md#3-a-writes-lens-read-predicts-what-steering-it-does) | the R-lens read of a write predicts steering (r 0.42-0.48 at L4-L8, 0.9+ from L23), ahead of the J-lens |
| | [§4](reading-neurons.md#4-one-firing-is-one-sample-of-a-write) | a write read is a pole's average push; before L21 a pole's firings don't predict each other |
| | [§5](reading-neurons.md#5-prediction-and-suppression) | late poles fire before the word they promote; suppression from L32; two signs of one neuron |
| | [§6](reading-neurons.md#6-what-a-write-adds-beyond-what-it-reads) | a write leans on its `up` row through L14, but the rest of it carries 84-100% of the steering effect |
| | [§7](reading-neurons.md#7-the-input-side) | the S-lens names early neurons' tokens through L8, the R-lens read from L9; on SiLU's negative lobe a pole reads its up row |
| | [§8](reading-neurons.md#8-what-each-read-names-and-which-read-to-use-where) | each read against the token under a firing, after it, or its drivers; the reading plans and the depth bands |
| **[Units in context](units-in-context.md)** | [§9](units-in-context.md#9-attention-sinks-the-outputs-temperature-and-entropy-neurons) | two null-space dimensions carry the attention sinks and set the output's temperature |
| | [§10](units-in-context.md#10-attention-heads-circuits-read-token-by-token) | a head's input reads with the S-lens; what each head copies and attends to, from the weights |
| | [§11](units-in-context.md#11-attention-heads-what-their-reads-name) | late heads write the next token; S-side reads are shared across a layer's heads |
| | [§12](units-in-context.md#12-what-feeds-a-unit-edges-and-sources) | weight edges rank every source's effect (ρ 0.88) but name a tenth of what drives a pole: co-firing does |
| **[Describing units in words](labels.md)** | [§13](labels.md#13-labels-from-the-evidence) | labels from the lenses alone: AUROC 0.75 for firing, 0.76 for writes; the catalog's labels, 0.76-0.89 on twelve models |
| | [§14](labels.md#14-outside-labels) | steering-labelled personas against the catalog's reads, from both sides |
| **[A second model, three modalities](gemma-4.md)** | [§15](gemma-4.md#15-gemma-4-12b-the-text-catalog-in-a-second-model) | Gemma 4 12B reads like Qwen3-8B |
| | [§16](gemma-4.md#16-images-and-sound-what-drives-a-neuron) | labelled images and sounds name what Gemma's neurons respond to; lens reads are projections, optimised ones drive the neuron |
| | [§17](gemma-4.md#17-one-concept-in-text-images-and-sound) | 4,382 poles keep their image label on every text test; 19 hold one concept across all three modalities |
| | [§18](gemma-4.md#18-attention-heads-in-image-and-audio-contexts) | single heads carry what an image shows into the text; sound is too weak to trace |
| | [§32](gemma-4.md#32-gemma-4-12b-its-neurons-are-not-its-bases) | post-training keeps Qwen3's and Qwen3.5's MLP neurons (same-index r 0.81-0.98) and OLMo 3's (0.56-1.00 against its Instruct) but not Gemma 4's (0.06-0.66): its weights moved in a period of six with the attention layout, and its IT's late writes seldom name the next token (6-10% of poles against the base's 26-27%), so each Gemma gets its own labels and reading plan |
| **[Across Qwen3's sizes](qwen3-sizes.md)** | [§19](qwen3-sizes.md#19-the-qwen3-family-what-changes-with-size) | late reads hold while early ones fall with size; bases read like their siblings; what post-training changed |
| | [§20](qwen3-sizes.md#20-qwen3-4b-and-06b-are-pruned-from-the-8b-and-the-17b) | the 4B and 0.6B are width-pruned from the 8B and 1.7B: three lineages, not five sizes; Qwen3.5's 0.8B and 4B likewise, from the 2B and 9B; the 32B and both mixtures of experts grown in depth from shallower parents |
| **[End to end](tokens.md)** | [§28](tokens.md#28-token-rows-read-end-to-end) | every S-lens holds the token map to the penultimate layer: through it a token reads as what it leads to; the last block adds specific associates and noise, and the bases' Chinese lean, which post-training removes |
| **[The residual's metric](metric.md)** | [§29](metric.md#29-the-residuals-metric) | a read that turns a covector into a vector needs the residual's metric; a read row goes to the R-lens through the lens's polar factor in it, `S # Q⁻¹` |
| **[OV neurons](ov-neurons.md)** | [§31](ov-neurons.md#31-ov-neurons-a-gate-makes-a-heads-channels-units) | a gated head's output channels are privileged (2-22× a rotation's kurtosis; an ungated head's, 1.0-1.3×), so each is a unit, an OV neuron, catalogued as an MLP neuron is; a channel's value read names what drives it (73% of poles at the gated layers), its gate's own read only early, its write from L15; the heads' own weight reads, which average the gate out, barely beat chance; a gated layer's firings look far back, a DeltaNet's near, and late DeltaNet channels at their own position; the gated layers go from an earlier copy of the token at hand to an earlier copy of the next, which late channels write |
| **[QK neurons](qk-neurons.md)** | [§34](qk-neurons.md#34-qk-neurons-a-gated-deltanets-key-and-query-channels-are-units) | a Gated DeltaNet's key and query channels are units too, QK neurons: keys, queries and reads sit on the channels (a key on 5-16 of 128, against 42-45 rotated), blind raters prefer native units to rotated ones (AUC .67; about one in seven rated clean), S and R reads cover rows independently, a read splits exactly over the positions that wrote its slot, and a read of either sign retrieves the `+` key side's content, so each pole has a key column and a query column |

Numbers are medians or means over a layer's poles unless stated. Each setup names its script: a pipeline stage
(`scripts/pipeline/*.py`) or a check (`scripts/checks/`). Compact outputs are in `data/summary/`, and figures are drawn by
`scripts/pipeline/figures.py`. Firings and token swaps are samples of what a unit does: a test against them says whether a read
names that target, not whether the read is right (§4, §8).

**Terms.** A *neuron* is an MLP neuron, an OV neuron (§31) or a QK neuron (§34). A *pole* is one sign of its activation
(SwiGLU activations take both, and so do the mixers' channels), written `L8 mlp344 +` for an MLP neuron, `L3 ov165 +` and
`L7 qk440 +` for the others. An MLP pole's *write* is `±W_down[:, n]`, its *read direction* `â ± b̂` (the gate and up
rows). Its *top firings* are its strongest position in each of its 64 top documents, and `act_top`, its typical high
activation, is the median of the first 24 (§3 and §4 use those 24). The *depth bands* are cut from each model's reading
plan (§8): for Qwen3-8B, sensory L0-L3, association L4-L8, workspace L9-L20 and motor L21-L35. Tables are by band,
except where a test was sampled or measured in other layer groups: §14's persona rows, §16's media panel and §19's
quarters of relative depth (to compare sizes). A *mismatched control* scores another unit of the same layer on this
unit's tokens. *Kept tokens* are the tokens seen 5+ times in the activation corpora, without byte-fallback pieces
(103,830 for Qwen3-8B, 123,774 for Gemma 4); every token read covers them.

§ numbers are global and permanent: code, figures and the Hub cards cite "findings §N" without naming a document,
and this index says which document holds each. A new result folds into its section or takes the next free number,
in the document it belongs to. A number is never reused, and a section that leaves keeps its row here, saying where
it went.

## Moved to experiment repositories

These sections rest on their own checks and data more than on the catalog's tables, so they moved, with their checks
and summaries, to experiment repositories of their own, under the same numbers.

| | § | in one line |
|---|---|---|
| **[What the lenses miss](https://github.com/stdlogits/residual-geometry-experiment/blob/main/docs/findings.md)** (residual-geometry-experiment) | [§21](https://github.com/stdlogits/residual-geometry-experiment/blob/main/docs/findings.md#21-the-dark-sector-what-the-r-lens-barely-reads) | the dark sector matters 300-5,700 times more than the lens predicts; what prompts differ in turns bright, and the rest is inert |
| | [§22](https://github.com/stdlogits/residual-geometry-experiment/blob/main/docs/findings.md#22-coordinate-sectors-where-the-residual-keeps-what-the-lenses-read) | the R-lens reads a block of raw coordinates that the writes avoid; where it meets the S-lens's, a core carries each position's token through mid-depth, and late the prediction moves into the rest |
| **[Mixed units](https://github.com/stdlogits/relict-experiment/blob/main/docs/findings.md)** (relict-experiment) | [§23](https://github.com/stdlogits/relict-experiment/blob/main/docs/findings.md#23-two-mixed-units-and-their-fossils-relict-generalization) | Qwen3-32B's Colorado neuron and its Tornado mode come from the 14B; one L11 unit joins Tornado code to high plateaus, and carries fossils of a MongoDB link it no longer uses. A baseball and blood-glucose unit is fed by a baseball unit that fires as hard on SSH, and their reads keep the senses between (credentials, yeast) with no working route |
| | [§24](https://github.com/stdlogits/relict-experiment/blob/main/docs/findings.md#24-secondary-modes-weights-propose-contexts-check) | 15-33% of Qwen3-8B's poles have a weight-wired input from an unrelated domain at a third of their peak, 2-4% at half; weights propose them, but only contexts and labels say which are unrelated |
| | [§25](https://github.com/stdlogits/relict-experiment/blob/main/docs/findings.md#25-secondary-modes-over-training-pythia-and-olmo-3-7b) | over Pythia's checkpoints (160M-6.9B), half of the confirmed inputs look unrelated at the end, with no net drift (a noisy first look); in OLMo 3 7B a mixed pole's two jobs both respond by step 1k, at chance at initialization, the second weaker, and no bridge the measures see comes and goes as it rises |
| **[Circuits by task](https://github.com/stdlogits/task-circuits-experiment/blob/main/docs/findings.md)** (task-circuits-experiment) | [§26](https://github.com/stdlogits/task-circuits-experiment/blob/main/docs/findings.md#26-circuits-by-task-ten-kinds-of-question-traced) | ten kinds of question traced whole: the middle layers sort them by kind, the late by answer; choices travel where the readout is blind and attention reads |
| **[Across model families](https://github.com/stdlogits/residual-geometry-experiment/blob/main/docs/findings.md)** (residual-geometry-experiment) | [§27](https://github.com/stdlogits/residual-geometry-experiment/blob/main/docs/findings.md#27-units-across-families-matched-by-where-they-fire) | Gemma 4's and Qwen3-8B's units matched by shared top firings, no map: they agree in their tails, and a map of the states, which carries next-token content across, doesn't align them |
