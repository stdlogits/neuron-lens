# A second model, three modalities

One of the [findings](README.md), whose index lists every section by number and defines the terms used here.

Gemma 4 12B, from another lab: whether the text results hold (§15), and what its MLP neurons and heads do with images
and sound (§16-§18).

### §15. Gemma 4 12B: the text catalog in a second model

**Setup.** The catalog's stages and `checks/causal_lens.py` run on the base model `google/gemma-4-12B`
(`NEURON_LENS_MODEL=google/gemma-4-12B`), on H100s in bf16: 48 layers × 15,360 GELU-tanh neurons and 16 heads a layer.
Its architecture differs in ways the readers follow (a norm after the MLP and a per-layer scalar on the write, shared keys
and values on global layers, a softcap on the logits; design.md, [Gemma 4 12B](../design.md#gemma-4-12b)). Both lenses are
fitted as Qwen3-8B's, on the same 1,000 DCLM documents (about 16 s a document per lens on one H100); split-half
differences are 0.01-0.12 by layer for the R-lens (median about 0.05) and 0.01-0.07 for the S-lens. The activation corpora
have Qwen3-8B's sizes (15.4M positions), with the chat slice as plain `User:` / `Assistant:` turns, since the base model
has no chat template. The causal sample is 24 random neurons a layer, both poles, with no J-lens to compare.

**Steering** (as §3: the write added at 1× and 4× the pole's `act_top` at positions 16-63 of 16 DCLM documents; Pearson r
with the lens's read, medians over the random poles; controls within ±0.05 at every layer):

| layer | logit lens, 1× | R-lens, 1× | R-lens, 4× | R-lens, ablation where it fires |
|---|---|---|---|---|
| L0 | 0.01 | 0.07 | 0.26 | 0.00 |
| L4 | 0.00 | 0.00 | 0.04 | 0.00 |
| L8 | 0.00 | 0.09 | 0.15 | 0.01 |
| L11 | 0.04 | 0.40 | 0.42 | 0.01 |
| L16 | 0.06 | 0.47 | 0.42 | 0.06 |
| L24 | 0.21 | 0.62 | 0.47 | 0.07 |
| L32 | 0.52 | 0.82 | 0.80 | 0.24 |
| L40 | 0.85 | 0.96 | 0.95 | 0.64 |
| L46 | 0.94 | 0.99 | 0.98 | 0.91 |

![Gemma 4: lens reads against steering and ablation](../figures/18_gemma_steering.png)

- **From L11 the R-lens read of a write predicts steering, as in Qwen3-8B:** a median r over each band's layers of 0.67 in
  the workspace band (L20-L32) and 0.96 in motor (L33-L47), and 0.40-0.53 from L11 into the association band, whose first
  eleven layers read nothing at 1× (its median: 0.08). The logit lens trails until the last layers (0.01, 0.29 and 0.84 by
  band).
- **Before L11 neither lens predicts a 1× push** (r 0.00-0.09). The correlation rises with the dose (L0: 0.07 at 1×, 0.26
  at 4×), which suggests the natural-scale pushes are too small to measure over the documents' own variation rather than
  misread. Ranked instead of correlated, an amplified write raises the tokens its R-lens read names above other poles'
  read tokens at a median rank of 0.98 at L0-L11 (`checks/write_steer.py`, a 192-pole panel, through an R-lens fitted on
  174 documents).
- **Ablation agrees only late,** as in Qwen3-8B (§4): 0.01, 0.08 and 0.64 by band.

**What each read names** (`checks/reads_at_firings.py`, as §8, BH over all poles at 5%):

| band | `read_S` | `read_R` | `write_R` | `write_S` | token mode | near-silent |
|---|---|---|---|---|---|---|
| association L0-L19 | 0.28 | 0.16 | 0.00 | 0.05 | 0.47 | 0.00 |
| workspace L20-L32 | 0.02 | 0.27 | 0.00 | 0.00 | 0.14 | 0.00 |
| motor L33-L47 | 0.04 | 0.49 | 0.20 | 0.00 | 0.16 | 0.00 |
| all | 0.13 | 0.29 | 0.07 | 0.02 | 0.29 | 0.00 |

![Gemma 4: what each read names, by layer](../figures/19_gemma_census.png)

- **The same shape as Qwen3-8B's.** The S-lens names the firing token for 88-95% of L0-L1's poles, and the R-lens write
  promotes the next token late (`write_R` 22-36% at L33-L40).
- **The R-lens read of the input names more than in Qwen3-8B.** `read_R` names the exact drivers for 28-49% of a layer's
  poles at L11-L23 (L12: 13%), 9-38% at L24-L33 and 59-69% at L34-L42 (Qwen3-8B, L27-L31: 31-41%), falling to 11% by
  L46-L47. Read in the raw basis, as a Euclidean vector, it names them for 0-4% by band (the residual's units, below).
- **The input-side stage reaches L13, at about Qwen3-8B's relative depth.** `read_S` falls to 4% at L8 and 1% at L9, then
  rises again to 48-65% at L10-L11 and 33-34% at L12-L13, where `write_S` also holds for 19-30% of poles (L11-L13): early
  neurons that write back the tokens they detect (§7), ending at 27% of the depth (Qwen3-8B: L8, 23%).
- **Late writes fall off at the end:** `write_R` drops from 27% at L40 to 7-13% at L44-L47, where Qwen3-8B's keeps rising
  to its last layer.
- **No poles are near-silent.** Gemma's activations take both signs at every layer, and none of its early layers is
  near-silent as Qwen3-8B's L1 is (§2).

![Both models: steering by relative depth](../figures/17_two_models.png)

**Heads** (`checks/reads_at_firings.py`, as §11). With 16 heads a layer, a head's mismatched control has 240 pairs, so no
p-value falls below 1/241, and BH over 768 heads passes none. At an uncorrected p ≤ 0.05 (5% by chance), `ov_R` holds for
22% of the motor band's heads and `ov_copy` for 17%. `qk_self_S` finds the 26 duplicate-token heads at AUROC 0.95 (Qwen3-8B:
0.96).
- **The cross-lens self-match points the same way** (`qk_self_R`, `checks/head_seek.py` as §10, 2,000 documents). A head's
  median `qk_self_R` tracks its seeking of the R-lens top-1 in context at Spearman +0.50 in the workspace band and +0.49
  in motor (another head's read −0.04 and +0.14; `qk_self_S` −0.01 and +0.07), and +0.46 and +0.44 with the model's final
  top-1 as the target (Qwen3-8B's motor band: +0.43). Motor heads seek less here: per matching key, 1.8× uniform against
  1.2× for a random earlier token (Qwen3-8B's: 2.6× against 0.8×). Of the top fifth of the motor band's heads by seeking,
  the 14 that lower the target's logit are found at AUROC 0.95 (`qk_self_S` 0.46; a negative OV copy score 0.87); many sit
  on the global layers (L35, L41). In the workspace band the R-lens on both sides tracks seeking about as well (+0.48). The
  association band's heads seek most of all (4.7× uniform), and no read tracks it well (+0.29 at best). With a Euclidean
  query the late heads scored +0.26 at L24-L35 and +0.18 at L36-L47.

**The residual's units:** why a read that turns a covector into a vector needs the residual's metric, found on Gemma 4
and used for every model, is [§29](metric.md#29-the-residuals-metric).

**Limits.** The base model, not a chat model; 24 random neurons a layer for the causal sample; no J-lens for Gemma 4. The
head tests have too little power for a false discovery rate.

### §16. Images and sound: what drives a neuron

Gemma 4 12B takes an image or a sound with no encoder network: each 48 × 48-pixel patch (an image is
an 8 × 8 grid of them, 384 pixels a side) or 40 ms frame of 16 kHz audio (64 of them, 2.56 s) enters
the residual stream through a few norms and one linear map. So the lenses can be fitted on images and
sounds, and a neuron's read direction can be carried back to pixels or samples.

**Setup.** *Media lenses* (`pipeline/fit_lenses.py --modality image|audio`): both lenses fitted on media documents
(a short prompt around one image or sound), seeded and read at its 64 slots: COCO 2014 validation
images (1,000 for the S-lens, 512 for the R-lens, which ends at the penultimate layer: §30) and ESC-50 clips (1,615 and 512). The S-lenses are
seeded only in the subspace the embedder reaches (2,048 directions for images, the patch embedder's
rank being 2,041; 640 for audio), which is exact and cuts their cost to 0.1-0.3 of a text document's.
Their maps match autograd to 1e-6. *Exemplars* (`pipeline/media/activations.py`): every pole's mean
activation over the slots of 49,694 labelled images (2,805 labels, from 49 datasets: ImageNet,
Places365, food, cars, sketches, documents, charts, art, medical scans, …, plus manga pages and
synthetic gratings, shapes and scripts) and 49,703 labelled sounds (1,167 labels, from 11 datasets:
AudioSet, FSD50K, ESC-50, speech in many languages and accents, music, plus synthetic tones, chirps,
beats and clicks; `data/corpus/media-*.provenance.json`). A pole's top label (by the z of its mean
activation over that label's documents) is *reliable* if it passes the 99th percentile of a
shuffled-label null for its layer and is in the top 5 of both halves of the documents; a held-out
AUROC scores it on the odd documents after choosing it on the even ones.

| modality | band | reliable label | held-out AUROC (median) |
|---|---|---|---|
| image | association L0-L19 | 28% | 0.97 |
| image | workspace L20-L32 | 43% | 0.97 |
| image | motor L33-L47 | 30% | 0.97 |
| audio | association L0-L19 | 37% | 0.89 |
| audio | workspace L20-L32 | 35% | 0.83 |
| audio | motor L33-L47 | 17% | 0.78 |

- **Labelled media name what a sixth to two fifths of poles respond to.** Early reliable labels are often primitives
  (checkerboards, gratings, click trains at a given rate, scripts by writing system); later ones are objects, scenes and
  languages. Audio labels hold less well in the later bands.

**Reads in pixels and samples** (`pipeline/media/tables.py`, tested by `checks/media_lens.py`). A pole's
read direction through the media S-lens, mapped back through the embedder, is a 48 × 48 patch
(`read_png`) or 640 samples (`read_wave`): what the direction looks like as input. To test it, a read
is added to 32 held-out images or sounds, and the pole's change is ranked among its changes under 191
other poles' reads (1 the most, 0.5 chance), over a panel of 192 poles (`checks/media_reads.py`), by the panel's layer
groups, which split Gemma 4's association band where the embedder's reach ends:

| layers | image read: its read projection | image read: its activation | optimised patch: its activation | optimised sound: its activation |
|---|---|---|---|---|
| L0-L5 | 0.99 | 0.92 | 1.00 | 1.00 |
| L6-L11 | 0.94 | 0.09 | 0.98 | 1.00 |
| L12-L23 | 0.89 | 0.29 | 0.86 | 1.00 |
| L24-L35 | 0.53 | 0.41 | 0.62 | 0.56 |
| L36-L47 | 0.48 | 0.49 | 0.43 | 0.47 |

![The media reads' held-out tests](../figures/20_media_reads.png)

- **The image read is a projection, not a stimulus.** It moves the pole's own read projection most
  through L23, but raises the pole's activation only at L0-L5, and lowers it at L6-L23 (0.09-0.29):
  past the first layers, what aligns with the read direction at the input is not what makes the
  neuron fire. The audio read is at chance on both counts.
- **Optimised reads drive the neuron.** Starting from the read, gradient ascent through the model
  (`pipeline/media/optimised.py`: one pattern tiled over all 64 slots, at 8% of the pixel range or 0.3 of a
  frame's RMS, 24 Adam steps over 128 images or clips) finds a patch or a 40 ms frame that raises its
  pole on held-out inputs through L23. For the catalog's 48 best-labelled poles a layer (L0-L35), it
  raises the pole on 8 held-out documents for 87% and 59% of image poles in the association and workspace bands (49% at
  L33-L35) and 97% and 57% of audio poles (44%); at L12-L23, 70% and 86%. Both are near chance past L35.
- **Deep neurons respond to whole sounds.** Past L35, where one repeated frame does nothing, a 10 s
  clip synthesised for each of 24 poles (one `+` pole a layer from L24, optimised as a spectrogram so
  it stays sound-like) drives its own pole more than the other 23 clips do in a different prompt, at a
  median rank of 0.87 (`checks/synth_audio.py`); one pole a layer is a small sample.
- **The patch reads share one pattern; the optimised patches don't.** Raw S-lens reads carry the same
  column streaks from neuron to neuron, a hub pattern like the hub tokens of text reads (§1); the
  optimised patches differ by neuron.

![The patch each neuron reads, and the patch that drives it](../figures/21_media_gallery.png)

**Limits.** A read is one slot pattern summed over the 64 slots, not a map of where in an image it
sits. Media lenses are fitted on photos (COCO) and environmental sounds (ESC-50) only. Labels name
what a document is about, not each patch or frame. The audio tests' held-out clips are among the audio
S-lens's fitting clips (all of ESC-50), though not the optimisation's. These are the base's results, and the release
holds the base's media lenses and tables alone. The IT doesn't take up the raw-text media prompt: it continues an
image's prompt with "It shows the. It shows the." and puts the right label below a wrong one for 56% of 16 images,
against 94% in its chat template, and from L12 on its image slots' activations depend more on the prompt than on the
image. Its media lenses and tables wait on a run in its chat template.

### §17. One concept in text, images and sound

**Setup** (`checks/crossmodal.py`). For every pole with a reliable image or audio label (§16; labels
that name a whole collection or a synthetic probe are left out), the label's rank among the
modality's labels on the text side, three ways: how hard the pole fires on `Here is an example:
{label}.`, its text S-lens read (`read_S`) and its write through the text R-lens (§30), each scoring
the label's tokens. A rank of 0.95 or more passes; a shuffled pairing passes 5%.

| | image labels: share passing | audio labels: share passing |
|---|---|---|
| its words fire it | 31% (by band 22 / 29 / 41%) | 9% |
| the text S-lens reads it | 8% | 9% |
| the text R-lens writes it | 13% (by band 13 / 12 / 15%) | 7% |
| all three | 4,192 poles | 687 poles |
| poles scored | 253,785 | 248,033 |

![One concept in text, images and sound](../figures/22_crossmodal.png)

- **Image concepts are text concepts from the middle on.** At L12-L23, 42% of the poles that respond to an image label also
  fire on its name in text, against 5% by chance, and 41% in the motor band; 8% at L0-L11, where image labels are mostly
  visual primitives.
- **Sound is weaker:** 9% fire on their label's name, about twice chance.
- **19 poles hold one concept across all three modalities.** Of 48,497 poles with a reliable label in
  both images and sound, 19 pass all three text tests for both, where independent lists would share
  1.8. They are places and peoples, with their language:

| pole | image label | audio label | exact text drivers | R-lens read of its write |
|---|---|---|---|---|
| `L14 mlp8313 +` | mosque indoor | Arabic | Amal, أ, Mohamed, Noor | Arabic, Saudi, Quran, islam |
| `L21 mlp3475 −` | hartebeest | Afrikaans | Gauteng, Pretoria, lekker (nice), baie (very) | Namib, Gauteng, Pretoria, Afrika |
| `L33 mlp5249 +` | tacos | Spanish | Peruvian, Ecuadorian, Mexican, Aztecs | Mexican, 墨西哥 (Mexico), Mexico |
| `L33 mlp6099 +` | pagoda | Mandarin Chinese | WeChat, Xiaomi, Weibo, Shanghai | China, Chinese, Beijing, 中国 |
| `L36 mlp14109 +` | totem pole | Maori | Cherokee, Navajo, Apache, Mohawk | Native, Indian, Indigenous, Cherokee |
| `L37 mlp7165 +` | giant panda | Mandarin Chinese | 熊猫 (panda), 四川 (Sichuan), 成都 (Chengdu) | panda, 熊猫, Chengdu |

  The others pair mosques, a pyramid or Arabian camels with Arabic (8 poles), a coral reef with Māori, a giant panda with
  Mandarin, tacos with Spanish, and Pembroke corgis with Welsh. Firing on both names alone is near chance (1,692 poles
  against 1,369 expected): the lenses' reads are what make the triple match specific.

**Limits.** Label words are English and scored in one template; a rank among the modality's labels
says the pole prefers this label to the others, not that the concept is all it does. Exemplar labels
come from the collections, whose coverage of a concept varies. The S-lens test reads every pole as `â ± b̂` with unit rows in
the raw basis; the catalog's `read_S` normalizes them in the residual's metric (§29; median cosine 0.995-1.000 by layer)
and reads negative-lobe poles by the up row alone (§7; 0.1-15% of a layer's poles, most at L4-L8).

### §18. Attention heads in image and audio contexts

**Setup** (`checks/head_media.py --n 64`). 64 mini-ImageNet validation images (64 classes) and 64
ESC-50 clips (49 classes), each in the media prompt and followed by ` a <label>`, its own and another
class's. Per head: attention from the text after the image or sound to its slots, against an even
spread over the keys; within the media, attention to the same slot, the other slots and grid
neighbours; each head zeroed in turn, the rise in the right label's loss minus a wrong one's, as a z
over documents (*content carriers*); and the head's output at the article read through the R-lens's
`mid` (§30), as the right class's mean percentile among the classes, against 200 label shuffles with BH
over heads (*label writers*). Per-head values are in `heads/image` and `heads/audio`.

- **The model knows what it sees, but barely what it hears.** The right label's loss is below a wrong
  one's for 97% of images (3.64 against 10.29 nats), 55% of sounds (6.48 against 6.56).
- **Images: early heads look within the image, later ones carry it out.** L0-L3 heads attend from a
  slot to its grid neighbours (L0Q13: 0.85). Reading from the text into the image peaks at L23-L31
  and L44 (L24Q13 and L44Q7 at 0.96 of an even spread). Zeroing single heads costs the right label
  more than a wrong one, most for L28Q6 (z 9.9), L29Q1 (9.7), L29Q9 (8.4) and L25Q2 (7.9): 33% of the
  workspace band's heads pass z > 3 (association 4%, motor 9%). By the size of the loss, early heads L8Q15 and L7Q13 cost the most
  (0.75 and 0.65 nats, z 5). 40% of the workspace band's heads and 38% of motor's write the right class
  (q ≤ 0.05; association 13%), most at L35-L46 (L44Q7 and L37Q10: the right class's mean percentile 0.954 and
  0.952).
- **Sound: heads read it early and nothing carries it.** The text attends to the audio most at L0-L10
  (L8Q5: 1.40 times an even spread), but no head passes z > 3 and no head writes the right class.
- Which heads read the media is shared across modalities (Spearman +0.51 between image and audio
  reading), and which carry content is not (+0.09).

![Heads in image and audio contexts](../figures/23_heads_media.png)

**Limits.** 64 documents a modality in one prompt; zeroing a head measures what the model loses
without it, not all it does. With the model near chance on sound, the audio results say little.

### §32. Gemma 4 12B IT's neurons are not its base's

**Setup** (`checks/base_pair.py`). A model against the sibling whose labels it would take, MLP neuron n against MLP
neuron n (training keeps the indices): a base against its post-trained sibling, or one of OLMo 3 7B's checkpoints
against its Instruct. Activations: the Pearson r of each neuron's activation (`down_proj`'s input) between
the two models over the same 96 documents (the first full 256-token rows of the dclm, zh and code activation slices, a
third each; from position 1), and for 256 random base neurons a layer, their r against every post-trained neuron of the
layer. Weights: the cosine of each unit's vector between the models (a neuron's gate and up rows and its `down_proj`
column, an attention channel's query row and output column) and each matrix's change `|ΔW| / |W_base|`. Gemma 4 12B
and its IT, with Qwen3's pairs beside them (activations for the 1.7B and 8B, weights for the 0.6B, 1.7B and 8B),
Qwen3.5-2B's, and OLMo 3 7B's Instruct against its base and its five other post-training checkpoints. For OLMo's
pairs, top documents too (`docs`): the share of the Instruct pole's top documents among the same pole's in the other
model (the activation corpora are shared), over poles with 12 or more distinct top documents in both, against a
shuffled pairing; and a page per pair read by eye, six random poles at five depths with their top contexts side by
side.

- **Qwen3's bases have their siblings' neurons.** The same-index r has a median of 0.81-0.98 by layer (1.7B) and
  0.83-0.98 (8B), over 0.8 for 61-100% of a layer's neurons. The same index is a sampled base neuron's best match for
  99-100% of them in the 1.7B and the 8B past L4 (59-93% at L1-L4, where a near-duplicate neuron scores nearly as high:
  runner-up r 0.22-0.90). Every unit's vector keeps a cosine of 0.98 or more, each matrix changes by 5-18% of its norm,
  and norms stay within 2% (§19 reads what that change says).
- **So do Qwen3.5's.** The 2B's same-index r has a median of 0.90-0.98 by layer, over 0.8 for 99-100% of a layer's
  neurons, and the same index is a sampled base neuron's best match for all of them (runner-up r 0.10-0.27). Unit
  vectors keep a median cosine of 0.993 or more (tenth percentile 0.989 or more), each matrix changes by 4-11% of its
  norm, and norms don't change.
- **OLMo 3's checkpoints have its Instruct's.** Its Instruct line's earlier checkpoints are nearly the Instruct: a
  same-index r of 0.96-1.00 by layer (Instruct-SFT) and 1.00 (Instruct-DPO), every matrix within 0.3% of its norm, and
  72-98% of a pole's top documents shared (median by layer). The Think line's three checkpoints sit at one distance from
  it: r 0.75-0.98, falling with depth, over 0.8 for 19-100% of a layer's neurons; unit cosines 0.99 or more (tenth
  percentile 0.98 or more), changes of 10-14%; 39-80% of top documents shared, a quarter or more for 90-100% of poles.
  The base is farthest: r 0.56-0.93, falling to 0.67 at L12-L16 and 0.56 at L31, over 0.8 for 2-100%; unit cosines
  0.95-0.98 (tenth percentile 0.88 or more), changes of 23-31%, norms ×1.03-1.05; 27-62% of top documents shared, a
  quarter or more for 55-99% of poles. A shuffled pairing shares 0.1-0.2%, and the same index is a sampled neuron's best
  match for 97-100% of them in every pair (runner-up r 0.07-0.15). By eye, a sharp pole keeps its peak tokens and its
  contexts in every checkpoint (citation numerals, paragraph breaks, a game's name), and a diffuse one drifts, most in
  the base. The weights also say which stage moved them: SFT, while DPO and the last RL stage barely did (the
  Instruct-SFT is within 0.3% of the Instruct, and the Think line's three checkpoints are equally far from it to three
  decimals).
- **Gemma 4's are not.** The same-index r has a median of 0.49-0.66 at L0-L1 and L6-L7, 0.19-0.48 at L2-L5 and L8-L9,
  and 0.06-0.30 from L10 on, over 0.8 for at most 18% of a layer's neurons (at most 6% past L9). The same index is
  still the best match far more often than chance (14-95% of sampled neurons by layer, 93-95% at L18-L19), at r around
  0.1-0.3 with the runner-up at 0.09-0.36: an echo of the base's neuron, not the same neuron.
- **Its weights moved by layer, in a period of six.** Gemma 4 12B's attention is global at L5, L11, ..., L47 and
  sliding-window between. In the two local layers after each global one (L0-L1, L6-L7, ..., L42-L43), every matrix
  changed modestly, if more than Qwen3's: per-unit cosines 0.89-0.98, changes 20-51% of the norm, norms
  ×1.02-1.22, `layer_scalar` within 4%. In the global layer and the three local layers before it, every matrix
  changed direction and grew: cosines 0.28-0.80, changes 1.2-4.4 times the base's norm, `down_proj` ×3.0-4.8 and the
  others ×1.5-2.9, with `layer_scalar` ×0.41-1.06.
- **Even the layers whose weights held fire differently** (r 0.10-0.27 at L12-L43's held pairs): a layer's input
  carries every earlier layer's change.
- **Its late writes reach the output less directly** (`checks/reads_at_firings.py`; §3's steering). Under the same
  penultimate R-lens, the base's `write_R` names the token after its firings for 26-27% of poles at L33, L36 and L40,
  the IT's for 6-10% (11% at most at any layer); its `read_R` names the exact drivers for 27-49% there against 38-65%.
  Steering through its last layers follows even the logit lens less closely: a median r of 0.25 at L33 and 0.79 at
  L46, against the base's 0.65 and 0.94 (the base's measured on 24 poles a layer, the IT's on 32). Blind raters scored
  its R-lens lists below its base's at every depth (Claude 0.95-1.04 against 1.47-1.54 on §8's 0-2 scale, the base's
  read through the whole-model lens, which on the base names drivers and next tokens as the penultimate one does).

So Gemma 4 12B's base gets labels of its own, while Qwen3's and Qwen3.5's bases take their siblings'
and OLMo 3's base and checkpoints take its Instruct's (`pipeline/labels.py inherit`), and each Gemma has its own reading plan
(§8).

**Limits.** One Gemma pair, two Qwen3 pairs and one Qwen3.5 pair (the other sizes are taken to follow their family's);
OLMo's checkpoints are measured against its Instruct, the model labelled, and their query rows, unlike their MLPs,
turned in part: most of layer 0's (median cosine 0.20-0.26) and a tenth or more of the rows in 9-14 other layers (tenth
percentile near 0), unexplained; in Qwen3.5 the weights compare the MLPs and the full-attention layers' query and output
channels, not the DeltaNet layers' projections; 96 documents. The base's census under the penultimate lens covers six
late layers (L20-L46). A same-index r says whether a neuron fires at the same
positions, not whether its reads or its label match. The weights don't say why the change follows the attention layout.

## Open questions

- Why Gemma 4's early writes barely move the output at their natural scale (§15), and why its weight edges at L1-L11 name
  almost none of what drives a pole (§12).
- Gemma 4's labels with its image and sound exemplars on the cards (§16), and media reads per slot, which would say where
  in an image a neuron looks.
