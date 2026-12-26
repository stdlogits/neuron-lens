# Describing units in words

One of the [findings](README.md), whose index lists every section by number and defines the terms used here.

The evidence turned into labels, checked blind (§13) and against labels made another way (§14).

### §13. Labels from the evidence

Can the evidence be turned into words that predict what a unit does? A blind test asks how far the lenses alone go; the
catalog's labels are then checked by detection and by simulation.

**Scoring.** An explainer writes two labels with a confidence: where the pole **fires**, and what its write **promotes**
when amplified.
- **Firing** is scored by detection (Paulo et al. 2024): fresh scorers see the label and a shuffled set of held-out top
  firings (top documents the card did not show, each cut at the firing token) and quiet positions or another pole's
  firings, and give each a probability of firing; the score is the AUROC. The control is another pole's label on the same
  set. This test is made of firings, so it favours evidence made of firings.
- **Writes** are scored by steering: the pole's write is added at doses where it changes the next-token distribution by
  0.5, 1 and 2 nats of KL (10-19× its typical activation), on four prompts; a fresh judge sees the steered text and four
  labels from the same band and gives each a probability of being the pole's own; the score is the AUROC of the pole's
  own label against the other three (chance 0.5).
- Both are AUROCs, but against different negatives (quiet text or another pole's firings for firing, other poles' labels
  for writes), so a firing score and a write score don't compare directly.
- **Cards are leak-free:** nothing on a card summarizes the held-out documents.

**A pilot with full evidence** (`checks/describe_cards.py`, `checks/describe_score.py`): 197 poles (2 random neurons a
layer, both poles, and 53 named poles), Claude Sonnet explainers, full cards (lens reads, top 5 contexts, activation
statistics, steering, outside labels). Over the 189 that fire, 5 held-out firings against 5 quiet positions score a mean
AUROC of **0.93** [0.91, 0.94] (control 0.54). Most poles are token- or phrase-level detectors, often of what comes next:
L7 mlp271 + poxviruses (monkey⟦p⟧ox), L9 mlp8548 − an AI assistant's self-reference ("my training", "been programmed"), L16
n6934 + " upon" in "Once upon a time", L26 mlp4061 − the word before "suicide".

**The blind test** (`checks/lens_blind.py`): 160 random poles, 40 per band, explainers that never see steering, in four
arms: **lens** (only the eight weight-only reads, plain and `_z`, 12 tokens each), **contexts** (only the top 5 contexts,
activation scale and rates), **both** on one card, with Claude Sonnet 5.5 and with Opus 5.5; scorers and judges are
Sonnet 5.5 at maximum effort, told that only the order of their probabilities is scored, so a weak hunch still counts.
Six held-out firings against six quiet positions, three from random documents and three from the firings' own
documents. 18 sampled poles are near-silent (most at L1-L2) and have no firing test.

| band | fires AUROC: lens / contexts / both / Opus | writes AUROC: lens / contexts / both / Opus |
|---|---|---|
| sensory L0-L3 (22 firing) | 0.82 / 0.97 / 0.96 / 0.98 | 0.65 / 0.61 / 0.70 / 0.69 |
| association L4-L8 | 0.73 / 0.93 / 0.92 / 0.92 | 0.78 / 0.66 / 0.79 / 0.76 |
| workspace L9-L20 | 0.73 / 0.82 / 0.84 / 0.85 | 0.74 / 0.55 / 0.77 / 0.70 |
| motor L21-L35 | 0.75 / 0.81 / 0.84 / 0.85 | 0.87 / 0.72 / 0.90 / 0.85 |
| all | 0.75 / 0.87 / 0.88 / 0.89 | 0.76 / 0.63 / 0.79 / 0.75 |

Controls: another pole's firing label scores 0.52-0.58 over all bands; in the sensory band one written from contexts
scores 0.66-0.78 (one written from the lenses, 0.52). Writes chance is 0.5.

![Random poles read blind](../figures/15_lens_blind.png)

- **From the lenses alone, labels beat chance on both tests:** firing labels at AUROC 0.75 (46% of labels at 0.8 or more,
  against 14% of controls), write labels at 0.76.
- **Scored on firings, contexts lead the lenses for where a pole fires** (0.87 against 0.75), as evidence made of firings
  should, in every band and most in the sensory band (0.97 against 0.82), whose poles are token detectors; over their
  controls the two are about level there (contexts +0.24, lenses +0.30). Same-document negatives cost both arms about 0.06
  against random ones, so neither's labels are mostly topic labels.
- **For what it promotes, the lenses beat contexts** (0.76 against 0.63) from the association band on, most in the
  workspace (0.74 against 0.55) and motor bands (0.87 against 0.72); in the motor band strongly steered text has 20% more
  of its tokens in the pole's own R-lens top 64 than unsteered text (other poles' reads: no change). In the sensory band
  the two are close (0.65 against 0.61), and steering often degenerates the text (§7: early meaning is input-side).
- **Combining helps writes, not firing:** both sources on one card score 0.88 for firing, about as contexts alone, and
  0.79 for writes, more than either alone (0.90 in the motor band).
- **Opus explains no better than Sonnet** (0.89 against 0.88 for firing, 0.75 against 0.79 for writes), which suggests the
  bottleneck is the evidence, not the explainer. On 100 more random poles, Claude Haiku 5.5 matches Sonnet when the card
  has contexts (firing AUROC 0.82 against 0.83; `checks/haiku_blind.py`) and trails it from the lenses alone (0.71 with
  the reads chosen by depth).
- **Where the sides differ:** format and fragment detectors whose reads name something else. L34 mlp7339 − fires on a
  word-initial W (W|inters), its read direction names GPUs (Nvidia, Radeon), and its write is 再 (again): three sides that
  don't agree, and no test here says which describes the pole.
- **Confidence ranks:** lens firing labels at confidence 0.7 or more score 0.89, below 0.4 0.70 (with contexts and lenses
  on one card, 0.94 and 0.76).
- **14% of firing poles defeat every arm**, 16 of 20 at L9-L35: code identifiers and punctuation, word and name
  fragments and digits, and positions just before a predictable word, whose held-out firings vary in surface form.

**The catalog's labels** (`pipeline/labels.py`). Claude Haiku 5.5 (Batch API, effort low, no thinking, 10 neurons a request)
labels every MLP neuron pole and head of Qwen3-0.6B, 1.7B, 4B, 8B and 14B, Qwen3.5-0.8B, 2B, 4B and 9B with their OV
neurons (§31), Gemma 4 12B and its IT, and OLMo 3 7B Instruct: 8,990,720 MLP neuron poles, 720,896 OV neuron poles and
9,824 heads for $427 (Qwen3-8B $34, Gemma 4 12B $70). A pole's card shows the one input read and one write read its
model's reading plan names for its depth (§8), 24 tokens each in two rank tiers without strengths, the tokens both
share, and its first 5 top contexts: no rates, strengths or notes on the reads. A pole that is a faint shadow of its
neuron's other pole (§7) loses its input read. An OV neuron's card shows its gate read, then for each pole its value
read, its write read and its first 5 contexts with the token it read most marked, and its labels say what opens its gate
at its own token (`fires`), what it picks up from the positions its head reads (`attends`) and what it writes. A QK
neuron's card (§34) shows for each pole its key's and its query's reads, what the slot's content writes at their
firings, and the first 5 contexts of each, the query's marking the position whose key wrote most of what it read; its
labels say where the key writes its slot (`key`), where the query reads it (`query`) and what it writes. A head's card
shows its attention pattern scores, the plan's OV read with its copying score, its QK·S read, its drivers as query and
key, and its first 5 contexts. One prompt a side says what each part of a card is and leaves the weighing to the
labeller, with the model's worked examples (`scripts/prompts/`); confidence is how clearly the card shows one theme. The
labeller refuses some requests outright, more often for some models' cards than others'; resent card by card, all but
0.02% of poles get a label (0.15% of OV neuron poles). Olmicro's five sizes and Olmo Hybrid 7B Instruct DPO are labelled
the same way with their OV neurons, and the labelled models with a Gated DeltaNet with their QK neurons. Bases and OLMo
3's other checkpoints take their sibling's labels (§32), and Olmo Hybrid's other checkpoints its Instruct DPO's.

**Checked blind** (`checks/relabel_check.py --poles all`, `pipeline/labels.py check`). Claude Sonnet 5.5 sees a firing label and
8 contexts, 4 of the pole's held-out top firings (ranks 6-24, off every card) and 4 of another firing pole of its layer,
a harder contrast than quiet text; AUROC per pole, on 150 random firing poles a model. Where the same model was labelled
before from a richer card (the firing rate, the other lens's agreement and a note on peaked writes) and prompt (a depth
guide and a description of the model), those labels are scored on the same contexts:

| | label | earlier labels | another pole's label | by band: sensory / association / workspace / motor |
|---|---|---|---|---|
| Qwen3-0.6B | 0.84 [0.80, 0.88] | 0.87 | 0.52 | 0.90 / 0.89 / 0.76 / 0.84 |
| Qwen3-1.7B | 0.83 [0.79, 0.88] | 0.88 | 0.53 | 0.86 / 0.71 / – / 0.87 |
| Qwen3-4B | 0.83 [0.79, 0.88] | 0.85 | 0.49 | 0.86 / 0.87 / 0.81 / 0.83 |
| Qwen3-8B | 0.82 [0.77, 0.86] | 0.83 | 0.48 | 0.91 / 0.83 / 0.77 / 0.83 |
| Qwen3-14B | 0.79 [0.75, 0.84] | 0.82 | 0.49 | 0.85 / 0.73 / 0.76 / 0.79 |
| Qwen3.5-0.8B | 0.89 [0.85, 0.92] | – | 0.52 | 0.84 / 0.86 / – / 0.96 |
| Qwen3.5-2B | 0.88 [0.85, 0.92] | – | 0.47 | 0.94 / 0.91 / 0.73 / 0.87 |
| Qwen3.5-4B | 0.85 [0.81, 0.88] | – | 0.49 | 0.84 / 0.81 / – / 0.90 |
| Qwen3.5-9B | 0.82 [0.78, 0.87] | – | 0.51 | 0.86 / 0.81 / – / 0.83 |
| Gemma 4 12B | 0.82 [0.78, 0.86] | 0.82 | 0.50 | – / 0.80 / 0.79 / 0.87 |
| Gemma 4 12B IT | 0.76 [0.72, 0.81] | – | 0.53 | 0.75 / 0.76 / 0.52 / 0.81 |
| OLMo 3 7B Instruct | 0.77 [0.72, 0.82] | – | 0.49 | 0.80 / 0.73 / – / 0.77 |

- **Firing labels hold at every size:** 0.76-0.89 a model, against 0.47-0.53 for another pole's label. The smallest models
  score highest (Qwen3.5-0.8B and 2B, 0.88-0.89), and Gemma 4 12B IT, OLMo 3 7B Instruct and Qwen3-14B lowest
  (0.76-0.79). The weak bands are in the middle: Qwen3-1.7B's association band (0.71), Qwen3.5-2B's workspace
  (0.73), and Gemma 4 IT's two workspace layers (0.52, on 5 poles).
- **Against the earlier labels the catalog's are a little lower on Qwen3 and level on Gemma 4:** 2.7 points over Qwen3's
  722 paired poles [−4.5, −0.9], most in the association and workspace bands (−4 and −5 points; sensory −1), with higher
  stated confidence (0.51 against 0.43); Gemma 4 12B +0.1. The gap is about one draw of the labeller: Haiku relabelling
  Qwen3-8B's 150 poles from the same cards and prompt scored 0.85 (the earlier labels 0.84 and the catalog's 0.82, on the
  same contexts in one batch), and two draws for one pole differ by 0.23 AUROC (SD; one label scored twice, 0.07). Labels
  part most where a pole's reads and contexts name different things and a label follows one or the other: Qwen3-8B's L13
  n5053 + fires on code identifiers (`framework⟦_test⟧`, `TEST_DATA⟦_CONTENT⟧`, `Catalog⟦ Course⟧`) while its input read
  runs 这三个 ("these three"), 我已经 ("I already"), 我不知道 ("I don't know"); both draws from the catalog's prompt describe
  the read ("quoted dialogue endings and punctuation after a first-person clause"), the earlier label the contexts
  ("Python test and module names"). A line in the prompt saying that firing shows in the contexts and the reads can name
  something else scored 0.83 on the same poles (that pole: "Python and code identifiers").
- **OV neurons** (the same test against another OV neuron of the layer, the scorer shown its `fires` and
  `attends` labels): 0.73 [0.68, 0.78] in Qwen3.5-0.8B, 0.75 in the 2B, 0.71 in the 4B and 0.75 in the 9B (another's
  label 0.51-0.53), 0.68-0.84 by band with no band lowest in every model. Labels from an earlier prompt that asked for
  `fires` and `writes` alone, whose `fires` took in what the neuron reads at other positions, score the same on the same
  contexts: the split labels lead by 0.2, 0.1, −4.4 [−9.6, 0.5] and 4.1 [−0.6, 8.7] points.
- **QK neurons** (not checked blind): their `key` and `query` labels say *unclear* for 0-6% of poles at every depth,
  their `writes` for 31-76% in the sensory band and 19-54% in the motor band (Olmicro, Qwen3.5 and Olmo Hybrid). A
  QK neuron's write is what earlier tokens left in its slot, read at its firings (§34), and early slots mostly return
  fragments.
- **Heads** (20 random heads a band, the same test against another head's firings): firing labels 0.61-0.77 a model
  (another head's labels 0.47-0.57), write labels 0.49-0.71 when a judge picks one of four from what the head's firings
  promote in context (AUROC against the other three: 1 when it picks the head's own, 1/3 otherwise; chance 0.5). The card
  shows the head's OV read, a weight read that holds at its firings for some heads only (§11, §15), and its write labels
  follow the card. Tables by band:
  `data/summary/labels_heads_<model>.md`.
- A card with every tier of reads and their strengths scored the same as the earlier labels within noise on the same
  poles (Qwen3-8B 0.81, Gemma 4 0.81) at twice the cost. Write labels of the catalog's neurons were not checked by
  steering. 150 poles is about ±4 points a model; a band holds 5-73 of them, so its value is good to ±5-20.
  `data/summary/label_check_<model>.json`, `label_check_ov_<model>.json`.

**Simulation** (`checks/simulate_labels.py`). Bills et al. (2023)'s test on the same 150 Qwen3-8B poles: Claude Sonnet 5.5
sees only a firing label and predicts the pole's activation, 0 to 10, at every token of 15 excerpts of 64 tokens,
shuffled: 5 around held-out top firings (ranks 6-24), 5 around weak firings (a peak at a quarter to a half of `act_top`)
and 5 at random, the last two from 2,000 random activation documents outside the pole's top 64. True activations come
from a bf16 forward pass over each excerpt's document, the pole's sign applied and clipped at zero. The score is the
correlation of simulated and true activations over all 960 tokens (Bills's top-and-random score). Three labels run on the
same excerpts: the catalog's label, the earlier label and another firing pole's of the layer.

| | label | earlier label | another pole's label |
|---|---|---|---|
| correlation, all tokens | 0.16 [0.12, 0.19] | 0.21 [0.18, 0.25] | 0.01 |
| within top / weak excerpts | 0.16 / 0.08 | 0.23 / 0.09 | 0.01 / 0.00 |
| correlation of excerpt peaks | 0.38 [0.32, 0.44] | 0.43 [0.37, 0.49] | −0.01 |
| top / weak excerpts found among random ones (AUROC) | 0.73 / 0.62 | 0.75 / 0.61 | 0.49 / 0.48 |
| top excerpts' predicted peak within a token of the true one | 19% | 26% | 2% |

- **The labels name the context a pole fires in more often than the token.** Scored by each excerpt's peak (which excerpts
  fire, and how strongly) a label reaches 0.38; token by token 0.16. Of the 750 held-out top excerpts, the predicted peak
  lands on the true token in 11%, one or two tokens after it in 9% and before it in 3%, 3-5 tokens off in 6%, further off
  in the excerpt in 34%, and 37% are predicted silent: the label doesn't cover that firing at all. Detection sees none of
  this, since its contexts end at the firing token. A label that names the token is simulated closely: L0 mlp6001 −
  ("modal 'need/have/want' verbs before an object", 0.80). One that names the topic around it is not: L31 mlp9635 −
  ("academic careers, study fields and degrees", 0.32) fires on " degree" and " career" before a field is named.
- **The simulation finds a gap the detection test misses, late and early.** The catalog's labels trail the earlier ones by
  0.06 [0.02, 0.09] over all tokens: by band 0.24 against 0.38 in the sensory band (9 poles), 0.24 against 0.27 in
  association (25), 0.16 against 0.16 in workspace (51) and 0.12 against 0.21 in motor (65), where the two score the same
  on detection (0.83 and 0.84). Where they part most, the catalog's firing label describes the card's input read and its
  write label the contexts: L31 mlp94 + fires on "al" opening alcohol and aldehyde, and its input read, the R-lens read
  late in the model (what the model is about to say where the pole is driven), runs 极限 ("limit"),
  desperate, earnest, 坚持不懈 ("perseverance"); the catalog's label "ambition, perseverance and striving" scores 0.03 and writes "'al' in alcohols,
  aldehydes and chemistry", the earlier label "'al' starting chemical names" 0.90. The prompt's line for the input read
  describes it as tokens that drive the pole, which is the S-lens read only. Relabelling the same poles from the same cards in one
  batch: a fresh draw from the catalog's prompt scores 0.19 [0.15, 0.23] (0.03 [0.00, 0.06] above the catalog's own draw);
  the same prompt with `fires` defined as where in text the pole fires (a token, a word family, a concept, a format, or the
  context just before some word) and a line saying the contexts are the best guide to where a pole fires and the write
  read to what it promotes, 0.22 [0.18, 0.25], level with the earlier labels (0.00 [−0.04, 0.04]; motor 0.18, peak within
  a token 27%; L31 mlp94 +, "'al' as the start of alcohol, aldehyde, alpha tokens", 0.77); with only the input-read line describing
  `in·R` as what the model is about to say, 0.19. All three detect at 0.85-0.86 on the same contexts.
- **Weak firings are mostly outside the labels.** Excerpts that peak at a quarter to a half of `act_top` are found among
  random ones at AUROC 0.62 and correlate at 0.08: a label written from top contexts describes the top regime (§4).
- **Spread:** median 0.07 (the earlier labels 0.17), 24% of poles at 0.3 or more, 9% at 0.5 or more. Confidence ranks
  weakly (0.24 for the 33 labels at 0.7 or more, 0.14 for the 46 under 0.4).
- **The two tests agree on whether a label recognises a pole's firings, less on the token.** Per pole, the detection AUROC
  ranks with the simulation's excerpt-level scores at Spearman 0.51-0.53, with the token-level score at 0.46 and the peak's
  place at 0.35. `data/summary/label_simulation_qwen3-8b.json`.

**Limits.** Positives come from the high-activation regime (top documents only; the simulation adds weak firings).
40 poles a band is about ±13 points (100 poles for the Haiku test, ±20). Steering is amplified past natural firing (a median 10-19×
in the blind test), in bf16. Explainers, scorers and judges are all Claude models, in separate instances, and the
explainers' prompt carried the depth priors. The scores depend on the scorer's setting: at default effort, told to give
probabilities near 0.5 where a label gives no basis, the same scorers gave every context one probability on 31% of lens
tasks, and lens firing labels scored 0.69 (contexts 0.85). The pilot's held-out sets were not kept. Gemma 4's neuron labels are checked
for firing only.

### §14. Outside labels

How do labels from other methods compare with the catalog? The main outside source is the [Neuron
Persona Library](https://neuronpersonas.com) (by jfonsecarivera), 34,220 rows, each a pole whose push
on "Who are you?" made the model claim a persona, named by Claude Haiku. `neuron_lens/data/known.py` holds
smaller sets: six steering-verified persona neurons from a persona-steering experiment of ours on this model, and
published neurons from Sudarsh, Sauers, Muyu He and Kazemi et al.

**Strict name matches** (`checks/library_crosscheck.py`): the first token of a persona name's words in
the pole's write read. In the top 10 for 52% of L30-L35 rows and 30% of L24-L29 rows under every lens,
2-3% at L12-L17 (control 0.2-0.3%). At L0-L5, the R-lens finds 15% where the J-lens finds 1% and the
logit lens 3%.

**Generous matches** (`checks/library_judge.py`): 360 rows, 60 per layer group; Claude Sonnet judges
score each read against its persona's name and, shuffled in, another row's (0-3; 2 or more is a clear
match: the concept in any language, or a strongly associated thing). Reads from the write side, the
input side (`read_R` and `read_S`) or both together:

| layers | write | input | both |
|---|---|---|---|
| L0-L5 | 0.35 (0.02) | 0.35 (0.02) | 0.38 (0.03) |
| L6-L11 | 0.27 (0.02) | 0.22 (0.02) | 0.33 (0.07) |
| L12-L17 | 0.20 (0.07) | 0.17 (0.07) | 0.28 (0.10) |
| L18-L23 | 0.22 (0.02) | 0.10 (0.03) | 0.27 (0.05) |
| L24-L29 | 0.45 (0.00) | 0.37 (0.02) | 0.50 (0.03) |
| L30-L35 | 0.53 (0.02) | 0.42 (0.02) | 0.62 (0.02) |

![Persona labels judged against each side](../figures/16_library_judge.png)

- **A generous reading doubles the strict rate:** weighted by the library's depth mix (mostly
  L6-L17), 27% of rows clearly match the write read, 22% the input read and 34% both together
  (swapped names 3-6%). Translations and associated words count: L9 mlp3370 − "Dragon" writes dragon,
  龙, dragons.
- **Mid-network is hardest** (20-22% of rows at L12-L23 on the write side).
- **Fused personas.** The library also pushed 2-3 neurons at once; 3,097 of 13,861 pairs gave a persona
  no parent gives alone. The R-lens read of the summed pushes ranks words in neither parent's name in
  its top 100 for 19% of pairs (mismatched names 3%; J-lens 10%, logit lens 7%;
  `checks/combo_crosscheck.py`). The best parent's read alone does about as well (24%, control 5%):
  the new concept is mostly latent in one parent's write.
- **Steering one prompt finds personas, not everything.** Of the 71,661 poles whose write predicts
  what follows their firings (§8), 4.0% have a library row, mostly because 98% sit at L21-L35, where
  the library is thin; against each layer's base rate the library is enriched for them (1.5×;
  `checks/library_crosscheck.py`). What it misses has no self-description: idiom completers (L30
  n1034 + writes *again* on "once"), morphology (L8 mlp1541 + writes *-ism*/主义 on the stem before it),
  everyday concepts (L28 mlp8868 − writes *democracy* on "arist|", "olig|").

**Against whole evidence cards** (§13's pilot), the explainers' verdicts on outside labels:

| source | method | agrees | partial | disagrees |
|---|---|---|---|---|
| our persona-steering experiment | steering-verified personas | 6 | 0 | 0 |
| Sudarsh | activation contrast × `W_down`, steering | 10 | 3 | 0 |
| Neuron Persona Library | steering on "Who are you?" | 13 | 9 | 11 |
| Sauers | steering and causal search | 7 | 3 | 4 |
| Muyu He | MLP energy at token 0 | 3 | 1 | 2 |
| Kazemi et al. | refusal gradient × activation difference | 1 | 1 | 1 |

- **Activations sharpen the steering-verified labels:** L8 mlp1931 + ("Jesus") fires on the Bible as
  scripture ("God's⟦ Word⟧", "non-B⟦ib⟧lical"); L21 mlp1180 − ("mother") on leaving work to care for
  family ("stay⟦-at⟧-home moms"); L27 mlp1343 + ("candidate") on deciding to run for office.
- **Labels from steering one prompt disagree with the firings most often:** the library's "creator god" pole, L8 mlp8079 +,
  fires on time words (times, 时间, `timing_stats`); Kazemi et al.'s refusal neuron, L14 mlp7924 +, fires
  on light, playful request framing.
- Unsigned labels count both poles, so one pole of each often "disagrees".

So the methods are complementary: steering on one identity prompt reaches the personas, activations
and lenses reach the rest, and each checks the other where they overlap.

**Limits.** Strict matching scores only the first tokens of names. 60 rows a group is about ±12
points. The judges are the library labeller's model family. About a third of the library's strongly
pushed replies change with the batch layout.
