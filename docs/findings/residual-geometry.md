# Residual geometry

One of the [findings](README.md), whose index lists every section by number and defines the terms used
here. These sections are slated to move to an experiment repository of their own.

## What the lenses miss

What lies outside the R-lens's reads and what removing it breaks (§21), and how the residual's raw coordinates divide
what the two lenses read (§22).

### §21. The dark sector: what the R-lens barely reads

**Setup** (`checks/dark_sector.py`: Qwen3-8B in bf16 on an RTX 4090 and an H100, statistics in fp32; the lens of record).
At each layer's output, the R-lens readout in the residual's metric, `W̄_U diag(γ_f) J_L diag(s)` (`W̄_U`: the kept
unembedding, centred over tokens), has eigenvectors ordered by gain. A layer's *bright sector* is the fewest of them that
carry 90% of the lens energy of the layer's writes; its *dark sector* is the rest, orthogonal in the metric. To *ablate*
a sector of an MLP output is to replace that part with its mean over 64 held-out DCLM documents, at every position but the
first. Controls remove random subspaces of the dark and the bright dimension, or the whole MLP output. Single layers are
scored on 64 other DCLM documents of 128 tokens (positions 16-126), bands of layers on 32 documents of each activation
slice. Generations are greedy, 48 tokens, from ten prompts (seven plain, three in the chat template without thinking).

**The sectors.** The bright sector has 60-192 directions at L0-L3, 610 at L9, 1,114 at L15, 1,920 at L21, 2,688 at L27 and
3,367 at L35, of 4,096. In context the residual is 87-95% dark at L0-L3, 71-81% at L4-L15 and 34-50% from L24 (energy in
the metric). An MLP output is about as dark as a vector with its energy per coordinate (L9: 0.91 against 0.93): its
darkness comes from which coordinates it uses, not from avoiding the lens's directions.
- **The readout's loudest direction is the residual's massive-activation offset.** At every layer one direction reads far
  louder than the rest (2,060-3,830 times a random direction at L0-L9, holding 50-93% of the readout's gain there; 50-730
  later), sitting on a few raw coordinates (eight at L0-L9; 4081 leads from L11). The residual barely varies along it at
  ordinary positions and is 7-115 times larger at the first position from L6. Setting it to its mean costs 0.01-0.15 nats
  a token, and setting it to zero 8.8-11.8 at L0-L8: the massive activations of Sun et al. (2024,
  [arXiv:2402.17762](https://arxiv.org/abs/2402.17762)), few, huge, fixed and needed as they are. Through the lens it
  reads as a frequency axis (its push on the kept tokens follows their log frequency, |ρ| 0.36-0.46), and from L10
  doubling it flattens the predictions. It carries nothing two prompts differ in, so the loudness and soft weights below
  leave it out.
- **Early dark directions stay dark; later ones are cancelled.** How loud a layer's dark sector is to each later layer's
  lens, against a random direction (1 = as loud): L1's and L3's are at most 0.11 to every lens through L15, and 0.17-0.39
  to the unembedding itself. L9's and L12's are at most 0.15 within three layers but up to 0.66-0.76 later: what keeps
  them dark is what the layers in between do to them.

**The lens misses what the dark sector does.** Ablating one layer's dark sector moves the output by a KL of 0.03-0.10 at
L1-L15, 300-5,700 times what the lens predicts (`W_U (γ_f ⊙ J_L Δm) / rms`). It raises the loss by 0.03-0.04 nats at
L2-L9, 2-5 times the bright sector's cost, though per unit of energy removed it matters less than the bright sector or a
random subspace of its size. From L22 the bright sector costs more, and one late layer's dark sector costs little alone
(≤ 0.006 nats at L27-L33). At L35, where the lens is the unembedding, it predicts the dark ablation (KL 0.076 against
0.107).
- **Neurons read the bright sector more than its share.** The dark sector supplies 60-93% of what drives the top 1% of
  activations through L21, less than a random subspace of its size would (79-99%). A dark perturbation stays dark (after
  L9's dark sector is removed, the bright share of the change over the next four layers is 0.08-0.17), carried forward
  mostly by later MLPs, and the later neurons it moves most are formatting and token units (code separators, punctuation,
  line-break runs, word fragments); removing the bright sector moves later neurons half as much, and more topical ones.
- **L16's MLP stands apart:** its output carries ten times its neighbours' energy, 91% of it dark, and dark perturbations
  from L9 and L12-L15 grow 8-12 fold there.

**Removing a sector over a band of layers.** Loss added, in nats per token:

| band | dark removed: DCLM / code / Chinese / chat | bright removed |
|---|---|---|
| L0 | +1.05 / +2.15 / +2.31 / +0.60 | +0.07-0.19 |
| L1-L8 | +1.41 / +1.76 / +1.12 / +1.02 | +0.35-0.67 |
| L9-L20 | +0.51 / +0.80 / +0.46 / +0.38 | +0.35 / +0.76 / +1.11 / +0.19 |
| L21-L35 | +0.77 / +0.91 / +1.02 / +0.45 | +4.16 / +6.81 / +9.54 / +4.51 |
| L1-L35 | +3.70 / +8.33 / +4.13 / +3.73 | +5.59 / +9.79 / +11.49 / +5.99 |

The whole MLP output removed at L9-L20 adds 1.11-3.52, and at L1-L35 6.16-12.76. One late layer's dark sector costs
little alone, but L21-L35's together cost 0.45-1.02: they cover for each other.

**Three depths, three kinds of damage**, from the generations and a comprehension test. Each test item asks who did the
action in one sentence (forced choice between the two nouns, both orders), over seven types sharing their nouns and verbs:
reversible active, subject relative, passive and object relative, and non-reversible (an inanimate patient) active,
passive and object relative. The clean model gets 94-100% of items of every type.
- **Early (L0, L1-L8): form and frame.** The text stays fluent. L0's ablation writes "rome", "madrid" and "Alibabaibaba",
  and its Chinese collapses into a loop ("是首长，首长是首长"); L1-L8's drifts in genre and fact ("The mitochondria is not
  the powerhouse of the cell"; The Hague for the Netherlands), and chat replies turn into reasoning traces ("Okay, so I
  need to explain…"). Comprehension fails on the sentences only syntax decides: with L0's dark sector removed, object
  relatives fall to 0.52 and the rest stay at 0.90-1.00, the pattern Caramazza & Zurif (1976) report for agrammatic
  patients. The pattern isn't specific to the dark sector: removing the whole MLP output or a random subspace at L1-L8, on
  the sentence alone, reverses passives (0.21-0.38).
- **Middle (L9-L20): facts and use of context.** The text loops and is wrong: "The capital of France is a city in the south
  of France, and the capital of the south is the city of Marseille"; code becomes a column of `# print(fibonacci(n))`;
  asked who it is, the model answers "I am an AI assistant", without its name. Comprehension fails broadly and
  specifically: at most 9% of the clean margin kept on any type, object relatives below chance (0.23), against 6-22% kept
  by a random subspace of the dimension. On the sentence alone or at the answer alone it keeps 66-98%: what fails is
  answering from the sentence, not reading it.
- **Late (L21-L35): pieces of words.** The content stays right and pieces go missing ("I am Q, a large language model",
  "due Ray scattering", "passes through Earth atmosphere"), and comprehension holds (92-100% of items). Removing the late
  bright sector instead reduces every prompt to "the, the, the", with comprehension kept.

**Swapping a sector between two prompts** (`patch`). A sector of one layer's residual, at chosen positions, takes its value
from another prompt's run, and the target's output is scored by how far it moves toward the source's: the share of the
gap in the two answers' log-prob difference, and how often the top token switches. Controls: random subspaces of each
sector's dimension, and the whole residual.
- **What two prompts differ in turns bright by L4-L10.** In 99 pairs like "The capital of Italy is" and "The capital of
  France is", patched at every position, the country moves with the dark sector at L0-L8 (0.67-0.99 of the gap), no more
  than a random subspace of its size, and with the bright sector from L10 (0.92-0.99; 90-100% of answers switch), when the
  dark sector, still 78% of the dimensions, moves 0.01-0.08 and switches none. Which piece finishes a word moves with the
  bright sector from L3. Patched at the last position of "中国的首都是" from an English prompt about another country, the
  bright sector at L6-L16 makes every pair answer its own capital in English ("Beijing"); the dark sector moves the
  answer's language at most 0.15 at any layer.
- **The rest of the difference changes nothing.** At L4-L16, 64-83% of the energy of the two prompts' difference is dark.
  Patched from L10, the dark sector moves the next token's distribution by a KL of 0.02-0.12 (the whole residual: 7.7) and
  the next 20 teacher-forced tokens' by at most 0.05 (0.29-0.44). Of 65 greedy continuations with the dark sector patched
  at L6 or later, 39 match the clean ones word for word; with the bright sector, 9.
- **Settings are read from the tokens that set them.** Pairs that keep the content and change a setting (a question asked
  plainly or in the chat template, thinking on or off, a word in capitals, a list after commas or bullets), 64 each:
  patching the tokens the two prompts share switches nothing before L20, even with the whole residual, since later layers
  read the setting again from its own tokens. At the last position the whole residual switches thinking from L11-L12, and
  the bright sector follows (L20-L21, 88-100% of pairs); the dark sector never does, except the list's comma or new line
  over the last layers (86% of pairs at L33, all at L34-L35).
- **Prompts with nothing in common but the template** (`far`): a story request against small talk, in the chat template,
  32 pairs each way. The reply's opening switches with the dark sector at L0-L2 (66-88%), less often than with a random
  subspace of its size from L4, and from L12 almost never (0-9%); the bright sector switches it from L12 (53-72% at
  L16-L20). In between the two mix: with the bright sector from the small talk and the rest from the story request, the
  reply at L6 is a story titled "Monday on the Moon".

**Brightness without a cut** (`soft`). Patching a pair's difference along the lens's directions in order of gain, half of a
swap's effect takes 400-880 directions for the country at L0-L8 and 160-290 at L10-L20, 105-150 for the next word piece
through L16 and 140-340 for the answer's language, where random subspaces take about 1,300-2,900: the lens ranks what
prompts differ in 2.5-20 times above chance at every layer, the early ones included, where the 90% cut (60-520 directions)
left it in the dark sector. A soft weighting, `g / (g + ḡ)` (a direction's gain against a random one's), hands over where
the hard cut does. Thinking mode is the exception: at L6-L16 it takes 2,100-2,700 directions, as random ones do.

**The middle layers** (`middle`), where neither bright sector carries the difference. Pairs split in halves; subspaces of
8-512 directions are patched on the second half: each lens's top directions, their blends, the union of both, and the top
directions of the first half's differences and of its answers' gradients.
- **Not a blend of the two lenses.** Points along the rotation from the S-lens's directions to the R-lens's hold about as
  much as its ends, and their apparent gains at L0-L4 vanish in the union of the two lenses' directions.
- **The country needs the R-lens's top directions and more of the difference besides.** At L4-L8 the R-lens's top 512
  carry 0.14-0.31 of the gap; adding the S-lens's top 512 brings 0.68-0.73, the R-lens's next 512 0.53-0.74 and 512 random
  directions 0.41-0.59, each about in proportion to the share of the difference's energy it adds. The country is compact:
  32 directions fitted on the capital prompts carry 0.63-0.86 of it on official-language prompts.
- **Some variables sit outside both lenses.** At L12, 8 directions fitted on other questions switch thinking mode in every
  pair (0.80 of the gap), while either lens's top 1,024 carries at most 0.18 and switches none. The answer's gradients are
  R-like (their top 32 directions overlap the R-lens's at 4-97 times chance) yet carry at most 0.37 of the gap.

**The two lenses together read every direction, and some barely** (`span`, `--doubly`, fp64). Every readout is full rank,
with singular values spread over many orders of magnitude; the residual's metric restores the two coordinates the final
norm nearly ignores (§9). Early on the R-lens barely reads about half the residual (its Jacobian's singular values span
10⁶-10⁸ at L0-L12), and the S-lens reads that half: with both Grams scaled and summed, every direction at every layer is
read by one lens or the other within a factor of about 1,000 of its second loudest. But 2,960-3,290 directions are quieter
than a random one to both lenses at L0-L22, so "dark to neither" holds only at that loose factor. The S-lens's own bright
sector (the same rule on its token footprints `K_L ē`) has 908 directions at L0, 761 at L9 and 59 at L35; outside the
R-lens's bright sector it is `s_only`, and the directions orthogonal to both bright sectors are the *doubly dark* sector:
3,030-3,340 at L0-L3, 2,330-2,940 at L4-L15 and 670-2,220 later, holding 55-73% of the residual's energy at L0-L3 and
49-60% at L4-L15 (a soft version from the two Grams holds it almost whole and ablates the same).
- **The doubly dark sector carries a half to two thirds of the dark sector's cost; `s_only` almost none.** Over bands, in
  nats per token (DCLM / code / Chinese / chat):

  | band | dark sector | doubly dark | `s_only` | random, doubly dark's size |
  |---|---|---|---|---|
  | L0 | +1.05 / 2.15 / 2.31 / 0.60 | +0.16 / 0.51 / 0.43 / 0.12 | +0.01-0.04 | +1.92-4.19 |
  | L1-L8 | +1.41 / 1.76 / 1.12 / 1.02 | +0.72 / 1.22 / 0.66 / 0.58 | +0.03-0.10 | +3.28-4.47 |
  | L9-L20 | +0.51 / 0.80 / 0.46 / 0.38 | +0.35 / 0.57 / 0.29 / 0.19 | +0.04-0.17 | +0.35-1.22 |
  | L21-L35 | +0.77 / 0.91 / 1.02 / 0.45 | +0.51 / 0.74 / 0.97 / 0.56 | −0.20 to +0.22 | +0.60-1.71 |
  | L1-L35 | +3.70 / 8.33 / 4.13 / 3.73 | +2.42 / 5.05 / 2.28 / 2.26 | −0.06 to +0.55 | +5.43-8.77 |

  With `s_only` removed from every MLP output from L1 to L35 the generations stay fluent and almost all right. Early, the
  lenses' quiet directions matter less than random ones: at L0-L4 a random subspace of the doubly dark dimension costs 9-29
  times as much a layer, and over L1-L8 it breaks words ("villagend", "SpainSpain is Beijing").
- **The named failures need both parts gone.** The costs don't add (L0's dark sector 1.05 nats, its parts 0.16 and 0.01).
  The form errors at L0, the reasoning traces at L1-L8, the agrammatic pattern, the middle's broad comprehension failure
  and the late missing pieces of words each appear only with both removed. What the doubly dark sector does alone is the
  middle's wrong facts ("a city in the south of France", code turned to comments) and early loops. At L35 the 59 `s_only`
  directions alone cost as much as the whole dark sector (0.104 nats against 0.101; 59 random directions 0.012).

**The lenses as sparse frames** (`sparse`). Gurnee et al. (2026) define the J-space as the sparse nonnegative combinations
of the J-lens's token vectors, a union of cones rather than a subspace. Residuals at 2,048 positions a layer (DCLM and
chat, centred, in the metric) are coded greedily with up to 64 nonnegative atoms from the 103,830 kept tokens' R-lens
readout rows, the logit lens's, the S-lens's footprints, or random unit vectors; a frame's occupancy is the number of atoms
after which it gains less than the random frame does.
- **The R-lens's sparse space is small and grows with depth, without a plateau.** Its median occupancy is 0 at L1-L3, 4-9
  at L4-L20, 11-22 at L21-L33 and 36-51 at L34-L35; 25 atoms explain at most 0.023 of the variance beyond random at L4-L20
  and 0.07-0.12 in the last layers. The ceiling is the residual's bright share: its 25-atom component sits 89-96% in the
  bright sector from L4, which holds 4-28% of the residual's energy through L15.
- **The S-lens's frame takes the early layers, the R-lens's the later ones.** Pooled, the first atom comes from the
  S-lens's footprints at 94-100% of positions through L5 and from the R-lens's at 67-84% at L10-L17. At the last position
  of "中国的首都是" the S-lens's atoms are the prompt's own tokens (都是, 首, 首都) through L6 and the R-lens's are 北京 and
  这座城市 ("this city") from L10; after "Monday, Tuesday, Wednesday,", " Days" and 星期 ("weekday") at L10-L18 and
  " Thursday" from L26.
- **What both leave is the doubly dark sector:** pooled, 64 atoms explain 0.18-0.22 of the residual at L4-L20, as 64
  random ones do, and the pooled 25-atom component puts 3-16% of its energy in the doubly dark sector, which holds 54-76%
  of the residual's at L0-L15.

**What this suggests.** What two prompts differ in turns bright by L4-L12, and the dark part of their difference is inert,
for prompts built alike and for prompts with nothing in common but the template. So the dark sector's ablations likely
remove what prompts share rather than what they differ in. That damage is mostly not in the directions neither lens reads:
the doubly dark sector alone costs a half to two thirds as much and leaves out most of the named failures, and only both
parts together give it all, as if what they remove is written into both, or read from both at once (untested). Later the
dark sector may hold the kind of document, position, or the residual's scale, which the R-lens's LN rule holds fixed
(untested). The one variable found in it by swapping is late formatting, in line with the late ablations dropping pieces
of words and with Gurnee et al. (2026), who find the features outside the J-space mostly low-level syntax and bookkeeping.
The 90% cut is a hard line on a graded spectrum: ranked by gain, the lens puts what prompts differ in well above chance at
every layer, so the early dark sector is the lens's middle ranks more than directions it can't see; some variables
(thinking mode at L6-L16) sit in compact directions it doesn't rank. As sparse frames the two lenses split the depth as
Gurnee et al.'s sensory and workspace bands do, the S-lens through L9 and the R-lens from L10, but the R-lens's sparse
space holds a few percent of the variance beyond random and grows into the last layers rather than holding a plateau. Some
of the depth profiles resemble aphasic syndromes, the early comprehension pattern most of all, but not closely enough to
name them after one; other work lesions language models against aphasia batteries (Roll et al. 2026,
[arXiv:2605.16222](https://arxiv.org/abs/2605.16222)).

**Limits.** One model and one lens. The sectors come from the R-lens averaged over contexts, so part of what it misses may
be its averaging rather than a separate channel. The means come from DCLM, which is off the distribution of code and
chat. The single-layer runs score 7,104 positions, the bands 3,552 a slice; each prompt has one greedy rollout; the
comprehension test is one template with 48 items a type, at ceiling when clean, so its margins say more than its
accuracies. The bands are chosen by hand. A swap changes one layer, so a setting the model reads again from its own tokens
can't move before late layers, and a pair shows only what it varies. The middle part's fitted directions transfer only for
what items share, from halves of 13-51 pairs. The S-lens's sector uses the footprints with the lens's stretch, not its
polar factor. The doubly dark sector rests on the two 90% cuts (its soft version agrees). The sparse coder is greedy with
least-squares refits (Gurnee et al. use gradient pursuit), its random frame is isotropic in the metric, and the R-lens is
not their J-lens. Compact outputs are
`data/summary/dark_sector_{trace,bands,comprehend,patch,middle,far,soft,span,sparse}_qwen3-8b.*`, and the doubly dark
ablations' `dark_sector_{trace,bands,comprehend}_dd_qwen3-8b.*`.

### §22. Coordinate sectors: where the residual keeps what the lenses read

**Setup** (`checks/sectors.py`: Qwen3-8B and Gemma 4 12B in bf16 on Apple silicon, statistics in fp32; the lenses of
record). Briggs (2026, [1](https://www.lesswrong.com/posts/7cmQGtJu4nXsi6pPu/an-attempt-at-top-down-interpretability),
[2](https://www.lesswrong.com/posts/SH7AnKDAiFFsNDWkq/j-lens-preferentially-reads-from-coordinate-aligned)) finds that in
Gemma-4-31B-base about 600 small, stable raw coordinates of the residual, and 530 more after two thirds of the depth, carry
80-95% of a J-lens readout. This section asks the same of both models and both lenses. On 96 DCLM documents (positions 1+;
the sinks' positions, §9, out of the statistics), each coordinate of a layer's output gets its signed share of the R-lens
readout (`Σ_t h_i (A h)_i / Σ_t hᵀ A h`, `A = Jᵀ W̄ᵀ W̄ J`, `W̄` the kept unembedding times the final norm's weight: the
shares sum to one and need no metric), its S-lens token share (the squared correlation over positions with the current
token's footprint `K ē`), its persistence (the correlation of the standardised coordinate two or four layers on) and its
write shielding (how little the layer's MLP and attention write there, against the residual's scale; from the weights).
With R and S the top 11% of coordinates by readout and by token share, five *sectors* follow: c = R∩S (the *core*),
r = R∖S, s = S∖R, d = the rest, and n, the *norm coordinates*: those with more than their fair share of the residual's
energy that the next layer's input norm reads at under 1/1000 of it, with the sinks' massive coordinates. n is never
ablated. To ablate a set is to put its coordinates at their means over 64 other documents, at every position but the
first; 64 more documents are scored (positions 16-126).

**The readout sits on a block of coordinates, and writes avoid it.** Picked on half the documents and scored on the other,
the top 11% of coordinates carry 0.74-0.84 of the R-lens readout at Qwen3-8B's L8-L20 and 0.82-0.97 at Gemma 4's L12-L28,
against about 0.1 for random coordinates and 0.17-0.33 for the best 11% of a random basis: the block belongs to the
coordinates, not to any subspace a rotation would find as well. Toward the output it loosens (0.52-0.62 at Qwen's L28-L35,
0.34-0.46 at Gemma's L40-L44).
- **It persists, and writes avoid it.** The core keeps its content four layers on at 0.90-0.95 through Qwen's L8-L28,
  where d keeps 0.30-0.67; the weights write to the top 11% at 0.08-0.19 of their size elsewhere, against the residual's
  scale (Qwen's L8-L28; Gemma's L12-L28, 0.02-0.35).
- **The two models build it two ways.** Qwen3-8B makes it loud: there the residual's variance is 4-8 times the rest's,
  the weights write there at ordinary size (MLP rows 0.6-0.9 times) and the final norm weighs it like any coordinate
  (0.87-1.2 times). Gemma 4 at L28 makes it quiet, as Briggs's model does: a fifth of the rest's variance, writes cut
  66-fold by the post-norms, a final norm weighing it 37 times as much (at L20 it is loud, 19 times the variance).

**Inside the block the units are rotated** (Qwen's L8, L14, L22; Gemma's L12, L20, L28). A single coordinate is no unit:
its activation is Gaussian (kurtosis 3.1-3.4) and its top firings share a token barely more than a random rotation of
the block's coordinates does (median 0.09-0.19 against 0.06-0.12). The readout leans on the coordinates only in part:
the block's top 10% of coordinates carry 0.28-0.59 of its readout, a random basis 0.15-0.27 and the block's own
eigenbasis 0.81-1.0. Its units are sparse directions across many coordinates. ICA sources fitted on half the documents
have kurtosis 4.3-11.8 on the other half (90th percentile 13-46), their top firings share a token (90th percentile
0.50-0.97), and 90% of a source's weight takes 172-198 of the block's 422-450 coordinates, as for a random direction
(187-202). They are features of the current token (and, of, in, digits, months, countries, byte-fallback pieces), the
S-lens names a source's firing token at every depth tested (90th percentile 0.77-1.00), past the L8 where §7's reads
fade, and the R-lens read names what follows (in: the, various; and: others, alike; a month: times of day). Neurons are
no more aligned with coordinates: the kurtosis of a write or gate row over coordinates is 3.03-3.28 against 3.00 after a
rotation, and rebuilding a write's R-lens read to cosine 0.5 takes 128-256 coordinates in Qwen and 16-64 in Gemma (a
random basis, 512-2,048).

**The two lenses meet in a persistent core; the norm coordinates are a kind apart.**
- **The core.** c is 290-365 coordinates at Qwen's L4-L20 and 190-235 at Gemma's L12-L28. Against either lens's top 11%
  alone it carries more of the current token (a lens-free token share of 0.23-0.34 against R's 0.12-0.24 at Qwen's
  L8-L20, 0.51-0.62 against 0.16-0.27 at Gemma's L16-L24) and it is mostly the most persistent coordinates (Jaccard
  0.58-0.78 with as many of them at Qwen's L4-L20 and 0.68-0.81 at Gemma's L12-L24; chance 0.04).
- **Lines.** The readout share is one heavy tail with no valley, so the core's size is a choice. Write shielding has
  valleys, in two depth ranges per model, and they cut two groups: Qwen's L0-L11 (179 coordinates) and L23-L35 (286),
  Gemma's L0-L33 (157, 151-152 of them in the core at L16-L24) and L36-L41 (525). Gemma's first group plays the part
  of Briggs's 279 persistent coordinates, and both late groups that of his 530.
- **The norm coordinates.** In Qwen the next layer's input norm reads them at 10⁻³·⁵-10⁻¹⁰ of their share of the energy
  (10⁻⁷·⁵ at the median layer), and every other coordinate with more than its fair share at 10⁻²·⁶ or more. In Gemma 4
  the line is as clear from L13 (10⁻³·⁶-10⁻⁶·³ against 10⁻²·⁹ or more), while at L0-L5 and L9-L12 the read share runs on
  through it. Qwen's n is mostly coordinate 1838, one of the two dimensions that set the output's temperature (§9): it
  holds 0.25-0.55 of the residual's energy at L8-L32, and counting the sinks' positions, where the other (2276) is
  huge, 0.76-0.98 at L16-L28. Gemma's, mostly coordinate 1750, holds 0.53-0.94 at L12-L36.
- **Depth.** Gemma's core forms at L11-L12, with its norm coordinate. An early block (the top 11% carry 0.90-1.03 of the
  readout at L0-L7) gives way at L8-L10 (0.43-0.64), and through L4-L10 nothing in the core persists four layers
  (0.01-0.17); at L12 the top 11% carry 0.97 and the core persists at 0.88. Qwen's core runs the whole depth, largest at
  L8 (365 coordinates) and 127 at L35, while r and s grow from 85 to 323 each as the two lenses' top coordinates part.

**Against §21's sectors** (`unions`, Qwen3-8B at L4, L8, L14, L22, L28). The coordinate sectors and §21's sectors in the
eigenbasis cut the same residual two ways. Early, §21's R-bright sector is centred on the core: at L4-L8 half its weight
(0.51-0.55) lies on the core's 7-9% of the coordinates, and a core coordinate's axis lies 0.62-0.89 in it through L22. The
doubly dark sector avoids the core (0.01-0.03 of its weight) and spreads over d: it holds three quarters of d's axes at
L4-L8 (0.74-0.76) and 0.30 at L28, where d's axes have turned R-bright (0.03 of them at L4, 0.67 at L28). The eigenbasis
has no core of its own: the R-bright and S-bright sectors overlap (their closest directions at cosine 0.80-0.98), and what
is S-bright outside R-bright, like s, costs almost nothing to remove.

**What each sector does** (`unions`, `depth`). Loss added when a set of the residual's coordinates is put at its mean, in
nats a token (clean: 2.72):

| removed | L4 | L8 | L14 | L22 | L28 |
|---|---|---|---|---|---|
| c (234-365 coordinates) | +1.12 | +3.05 | +2.99 | +0.68 | +0.23 |
| r, s, or both | ≤ 0.02 | ≤ 0.01 | ≤ 0.04 | ≤ 0.06 | 0.02-0.21 |
| d (3,428-3,556) | +0.60 | +1.11 | +0.39 | +0.39 | +0.93 |
| r+s+d (only c and n kept) | +1.32 | +1.26 | +0.56 | +1.10 | +2.91 |
| c+d | +6.74 | +6.67 | +5.45 | +3.59 | +2.70 |
| random coordinates, as many as c / as d | 0.00 / 5.37 | 0.02 / 5.24 | 0.02 / 5.27 | 0.02 / 4.72 | 0.01 / 4.52 |
| §21's R-bright sector | +1.36 | +2.84 | +5.86 | +5.70 | +3.49 |
| §21's dark sector | +1.18 | +0.56 | +0.14 | +0.07 | +0.36 |
| §21's doubly dark sector | +0.36 | +0.23 | +0.08 | +0.03 | +0.12 |

- **The core carries each position's own prediction, d what later positions read.** Removed at one position (100) alone,
  the core costs that position about what removing it everywhere does through L11 (2.89 against 3.08 at L11), and d at
  most 0.11 through L20 (0.31-1.11 everywhere). d is 85% of the coordinates, the cheap ones: as many random coordinates
  cost five times as much.
- **r and s are redundant with the core.** Alone or together they cost at most 0.06 through L22, but either adds to the
  core's cost (c+r 1.50-3.89, c+s 1.17-3.86 at L4-L22), and r+s+d costs more than d.
- **Across the depth** (every layer): removing the core costs most at L8-L12 (3.0-3.2) and at most 0.17 from L29; keeping
  only the core costs least at L11-L17 (0.56-0.64) and 5.76 at L35. The two cross at L21, where the motor band begins
  (§8). Removing d costs least at L18-L20 (0.31) and grows to 2.70 at L35, and by L34 it costs a position as much removed
  there alone (1.70 against 1.72): late, d carries the position's own prediction.
- **Rollouts** (greedy, 64 tokens; 30 prompts at seven layers). Without the core at L8-L14 the text dissolves into
  function words, punctuation and blank lines ("is be the the the"); from L28 it reads as clean. With only the core kept it
  stays fluent and on topic at L8-L14, facts slipping at L4-L8 (Neil Armstrong "became the first person to win the Nobel
  Prize in mathematics") and mostly right at L14, and from L28 it collapses ("the the the"). Without d the text holds its
  form through L28, losing facts from L22 ("The Eiffel Tower was built in 1888"), and at L34 falls into lists of
  numbers. Removing d at L8-L14, or keeping only the core at L2-L14, repeats §21's early and middle damage: chat answers
  turn into reasoning traces ("Okay, let's see", in 6-10 of 10 chat prompts, none without the core), and at L8-L14 "Who
  are you?" loses the model's name.

**Late, the prediction moves into d** (`late`, Qwen3-8B at L20-L35). Qwen's late shielded group (L23-L35, 286 coordinates,
138 of them outside its early group) plays the part of Briggs's 530, but lies in c, r and s (all but 11-20 of its
coordinates at L24-L35) and holds little of the late prediction. Its ICA sources (48, at L30) are current-token features
whose R-lens read names a kind of next word ("I": have, actually, really; "to": get, create, make; "In": the, various; a
paragraph break: The, There, First), and the true next token at 0.21-0.46 of their top firings for six of the twelve most
kurtotic. Read through the R-lens with one part kept and the rest at its means, d alone gives the next token a median rank
of 6, 2 and 2 at L32, L34 and L35 (the full residual 3, 1 and 1; c, r and s together 5, 6 and 13; the late group 18, 34
and 63; as many random coordinates 118-181). Removing the late group there costs 0.39-0.66 nats, d 1.20-2.70, and as many
random coordinates of d at most 0.01.
- **d's late readout is dense.** d holds 0.34-0.43 of the readout at L28-L35, its top 256 coordinates by readout share
  0.04-0.05 and its top 256 readout directions 0.15-0.18. Those directions are near-Gaussian (kurtosis 3.2-4.2 for six of
  eight) and read as broad kinds of continuation: after a paragraph break, the openers The, Author, This; digits; shops and
  stores; court cases.

**Neurons and heads** (`units`, weights only). A unit's read is the share of its activation energy that its rows draw
from each sector of its input, and its write the share of its energy on each sector in the σ frame (for n, raw). Chance is
what a row with equal weight on every coordinate would give, after the norm's weight and the residual's scale.
- **The core's place is set by the norms and the scale, not by the rows.** Neurons read c at a median 0.84 of chance in
  Qwen (0.70 in Gemma from L12) and d at 1.05 (1.08), and write to c at 0.65 (0.60) and to d at 1.01. Heads' query, key and
  value rows draw on c at 0.85, 1.03 and 0.55 of chance (0.70, 0.94, 0.61), and their outputs write there at 0.73 (0.62).
  The rows' lean away from the core is a factor of about two thirds; the rest of the shielding is the residual's scale in
  Qwen and the norms' weights in Gemma, the two routes above.
- **Few units lean on one sector.** Three of Qwen's 442,368 neurons put half their write on c, and one of Gemma's
  737,280. Those that stand out write or read the norm coordinates, read the core, or key on it. §9's date-digit neurons
  at L16 (n1875, n2271, n1756) put almost all of their raw write on the sinks' dimension 2276 (n1875 0.99), and 2,511
  neurons at L1 half of theirs on n, most of it on 1838 (a median 0.80). In Gemma 4 n's share of the energy goes from
  0.06 at L10 to 0.74 at L12, as coordinate 1750 joins it and the core forms; there 233 neurons at L11 put half their
  raw write on n, and L12-L13's heads a median 0.26-0.30. Qwen's neurons at L1-L2 draw a median 0.64-0.68 of their read
  from n, twice chance, and at L6-L7 they split in two: half read it at a median 0.44, above chance, the other half at
  0.003, a hundredth of it. The core's readers at L18-L23 (76-254 neurons a layer with half their read on c, where
  chance is 0.16-0.29) are letter and spelling units (the "Co" or "Ca" that starts a place name), and the read share on
  c follows how often a pole's top firings share one token (ρ 0.30 at L18-L26); no sector share follows the label
  confidences (|ρ| ≤ 0.21). The heads keyed most on the core are sink and duplicate-token heads (Qwen's L11 h8-h11, one
  key head with 0.72 of its key on c, 2.7 times chance; Gemma's L16 h12-h13, 0.64, 2.2 times; duplicate scores up to
  0.74 and 0.89), and over the middle layers a head's key share on c follows its sink score (ρ 0.27-0.30).

**Across models, a factual key rides on d** (`checks/key_transfer.py`: Qwen3-8B and Gemma 4 12B, each into the other).
Plato's Key ([Cheng, Liu, Yau and Ré 2026](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)) puts a donor
model's residual at the last token of a factual prompt's subject, mapped by a rotation and one scale fitted on centred
keys, into a recipient's prompt for another subject of the same relation, and counts how often the recipient then gives
the donor subject's answer. Here on 5,337 CounterFact facts both models give (21 relations, a template each; every
answer token the argmax): maps fitted on 3,265, layers chosen on 783, 1,000 pairs scored from the other 1,289. A sector
is kept from the donor with the rest at the recipient's training mean (*only*) or left as the recipient's own state.

- **The swap transfers, fitted in each model's metric frame** (`× 1/s` at the next norm). Into Qwen at L12 from
  Gemma's L22, 0.57 of swaps give the donor's answer; into Gemma at L18 from Qwen's L24, 0.54; the recipient's own key
  for the donor subject gives 0.60 and 0.66, a random rotation 0.02-0.03, the key at the mean 0.05-0.07, and the map in
  the top 256 PCs keeps 92-93%. Fitted in raw coordinates the map fails into Gemma (0.03 or less on held-out facts at
  L6-L14, 0.01-0.17 at four pairs from L14 to L26, where the metric frame gives 0.36-0.55): Gemma's next norm reads
  some coordinates through gains up to 364 (Qwen's 0.76), where a raw fit's error swamps the key. Into Qwen the frame
  changes little (0.55 raw); the next norm's gain alone, or the rms of every later gain, does worse.

  | swapped in | into Qwen3-8B L12 | into Gemma 4 L18 |
  |---|---|---|
  | the recipient's own key for the donor subject | 0.60 | 0.66 |
  | its d only / its c only | 0.52 / 0.23 | 0.54 / 0.19 |
  | its d / its c, into the recipient's own state | 0.21 / 0.02 | 0.19 / 0.02 |
  | the other model's key, mapped | 0.57 | 0.54 |
  | its d / c / r∪s alone through that map | 0.49 / 0.07 / 0.20 | 0.49 / 0.10 / 0.18 |
  | maps fitted d→d / c→c / c∪r∪s→c∪r∪s | 0.46 / 0.16 / 0.31 | 0.45 / 0.12 / 0.32 |
  | d's top-\|c\| PCs, mapped / random coordinates of c's size, mapped | 0.39 / 0.09 | 0.42 / 0.07 |

- **Depth.** Where the key forms the core carries none of it: c only is at the floor through Qwen's L8 and Gemma's L12,
  while d only gives 0.48 of Qwen's 0.50 at L8 and 0.61 of Gemma's 0.63 at L16. From Qwen's L10 and Gemma's L14 the
  core's part grows (0.27 at Qwen's L16, 0.19-0.23 at Gemma's L20-L26), and the recipient's own c, r and s hold its answer
  ever harder against a swapped-in d (Qwen 0.33 at L8 to 0.09 at L18, Gemma 0.42 at L16 to 0.01 at L24). At Qwen's L24
  every swap is at the floor, the answer having left the subject token, yet that state is Gemma's best donor.
- **The core holds the key when the subject is one token.** With c only, a one-token subject's key gives 0.67 in Qwen
  and 0.54 in Gemma (36 and 52 subjects; their own keys 0.92 and 0.87, the mean 0.00) against 0.23 and 0.19 for longer
  subjects; d only gives 0.75 for one-token subjects in both, and two-token subjects already behave like longer ones
  (c only 0.26 and 0.22).
- **d's part is dense in coordinates and low-rank in directions** (the recipient's own key at the best layer, k of d's
  coordinates from the donor, the rest at the mean). Ranked by attribution (gradient × change at the midpoint between the
  mean and the key, of the donor answer's logit over the recipient's), 1,024 of d's coordinates give 0.33 of Qwen's
  0.52 for all 3,548 and 0.40 of Gemma's 0.54 for all 3,215 (at random 0.16 and 0.20), and d without its top 512 still
  gives 0.35 and 0.39. d's top 128 principal components give 0.41 in both models, 256 give 0.45-0.47. Over every
  coordinate the top 512 by attribution give 0.39 and 0.47, led by the core (82 of Qwen's top 256 against its 9% of the
  coordinates): the core holds more of the key per coordinate, d most of it in all (0.75 of Qwen's attribution, 0.82 of
  Gemma's).
- **Where the map sends the core.** Of the donor's core content the full map puts 0.17 of the energy on Qwen's core and
  0.16 on Gemma's (a fit on shuffled pairs 0.08 and 0.06), most of the rest on d, and alike for subjects whose last
  token is the same string in both tokenizers (four in five) and for the others.

**What this suggests.** In both models the residual keeps its parts on separate coordinates while the units within each
part are rotated. n holds the scale the norms divide out. The core holds what the current token is, persistent and
shielded from the writes, and through mid-depth each position's own prediction rests on it. d is where the layers write
and what later positions read through the middle layers, and late it is where the prediction is built, densely and off
the coordinates. The layout lives in per-coordinate quantities, the residual's scale and the norms' weights, while the
units' rows are near chance across the sectors and their features rotated within them. Per-coordinate gains and a
per-coordinate optimiser would make such a layout cheap: they scale and update each coordinate on its own, so which
coordinates a part sits on is a choice training can make, while what the part holds, set by the data, has no reason to
align with them (speculation). §21's dark sector is mostly d through mid-depth (the doubly dark sector avoids the core,
the R-bright sector is centred on it early), but the two cuts weigh d differently: removed as coordinates it costs
1.7-13 times §21's doubly dark sector, whose cut leaves out the parts of d the lens reads, more of them with depth.
Briggs's three blocks map onto these with one change: the core and Gemma 4's first group play his quiet and persistent
blocks, but in Qwen the late shielded group carries forward-reading token features while the late prediction sits in d.
The factual key bears the split out causally and across models: the entity the layers build at a subject's last token
lies in d, spread over most of its coordinates within a few hundred directions, and the core holds it only where the
token is the subject. What a map carries from one model to the other is mostly d, which the two models align, and the
map needs each model's metric where a model reads quiet coordinates through large gains.

**Limits.** Two models and one corpus: 96 DCLM documents of 128 tokens define the sectors, 64 give the means and 64 are
scored. The 11% cuts are hard lines on graded measures (write shielding has valleys to cut the groups, the readout share
none). The ablations, rollouts and late tests are Qwen3-8B's, one layer at a time and to the mean, with one greedy rollout
a prompt. The S side is the current token's footprint, not the S-lens's reads of earlier tokens. The unit measures are
from the weights. The ICA sources (96 in the block, 48 in the late group) are fitted on half the documents. The key
transfer has one dataset, a post-trained Qwen against a base Gemma, success under teacher forcing, donor layers every
fourth, and few one-token subjects (36-52), of their own kind (countries, companies) and easier to transfer. Compact
outputs are `data/summary/sectors_{profile,basis,units}_{qwen3-8b,gemma-4-12b}.*`,
`data/summary/sectors_{unions,depth,late}_qwen3-8b.*` and
`data/summary/key_transfer_{swap,split,landing,sparse,frames}_{qwen3-8b,gemma-4-12b}.*` (raw-frame fits:
`key_transfer_*_raw_*`).

## Across model families

Whether Gemma 4 12B's and Qwen3-8B's units can be matched one for one, and whether the matches or a map carry one
model's residual into the other (§27). Exploratory.

### §27. Units across families: matched by where they fire

**Setup** (`checks/unit_match.py`, `checks/illuminate.py`; the released catalogs and both models' weights on a CPU; the
paired passes in bf16 on an M5 Max). Qwen3-8B is post-trained, Gemma 4 12B the base model.
- **Paired text** (`illuminate.py`): 264 DCLM documents through both models, read at the 40,187 positions where both
  tokenizers end a token (positions 1+, sinks out). The *text rotation* is a Procrustes map with one scale between the
  two residuals in each model's metric frame (§22's key transfer has the same form), fitted on even documents and scored
  on odd ones. A part of the donor's residual (its deviation from the mean) is read by the donor's R-lens and, mapped,
  by the recipient's: the median rank of the true next token among kept tokens, where reads against a shuffled next
  token give 40-63k. Parts: §22's sectors and, basis-free, the *dark* part (the directions with the least readout per
  unit variance, as much variance as d holds).
- **Matching by firings** (`match`). Both catalogs ran the same DCLM, Chinese and code documents (the chat slice is
  rendered for each model and left out, and so are the paired documents), so a top firing is a place in a text. A Gemma
  firing (its token's last character) meets a Qwen firing when it falls inside the Qwen token. Each place is keyed by
  the 48 characters of text ending at it, so repeated text such as licence boilerplate counts once, and a shared place
  earns a pair `1/n`, where `n` is how many Qwen poles peak there (*credit*); *shared* counts the places. Every live
  Gemma pole is matched against all 884,736 Qwen poles. Null: each Gemma firing moved to the next document of its slice
  at the same character. A pair is *mutual* when each pole is the other's best partner by credit; 119,352 mutual pairs
  share 5 or more of their 64 top firings.
- **Maps judged by units** (`maps`): 3,000 Gemma poles at L12, L20, L28 and L36 each take the Qwen write (at L8, L14,
  L22, L28) with the best |cos| to their mapped write, and the next layer's read rows likewise; a pair scores by whether
  the two poles share one of their 5 peak tokens. Maps, in the metric frame: ridge least squares on the 71,921 shared
  token strings' unembeddings or R-lens covectors, the latter with the tokens shuffled; Procrustes on §22's 3,265 train
  keys (Plato's key); the text rotation; a random rotation.
- **A map from the units** (`unitmap`): a rotation fitted on the mutual pairs within 3 layers of a layer pair, each
  giving its writes and its read rows as unit vectors in the metric frame, weighted by credit; alone, summed with the
  text fit's cross-covariance (each at unit norm), and with the pairs shuffled.
- **The pairs in context** (`acts`, `corr`, `translate`): both models' activations of the mutual pairs' neurons at the
  paired positions. Unit-wise translation takes the source's mutual-pair units in the 5 layers up to the source layer,
  and reads their contribution `Σ aᵢ wᵢ` (Gemma's divided by the MLP output's rms, as its post-feedforward norm does)
  with the source's R-lens; their activations sent through the partners' writes (`Σ aᵢ κᵢ w′ᵢ`, `κ` the ratio of the
  poles' `act_top`) with the recipient's; the same through shuffled partners and through the text rotation; and the
  partners' own contribution, from their own activations.

**Through the text rotation, Gemma reads in Qwen.** Gemma's whole residual read by Qwen's R-lens does about as well as
Qwen's own residual (median rank 2.4k against 2.3k from Gemma L20 into Qwen L8, 2.0k against 1.2k into L14, 613
against 317 from L28 into L22, 29 against 60 from L36 into L28), and Gemma's d, which its own lens reads at 20-30k
mid-depth, reads at 4.0-13.3k, better than Qwen's own d (8.9-34.2k). The other way always loses: Qwen's lens is the
better next-token reader through the middle layers. The dark part reads at chance in the other model at every
mid-depth pair (50-68k). The rotation aligns the recipient's core at ρ² 0.4-0.6 and d at 0.03-0.18 (`--grid`, every
pair of five layers each).

**Through a map, writes find few partners.**

| shared peak token, Gemma → Qwen | random partner | random rotation | unembeddings / R-lens | shuffled tokens | Plato's key | text rotation |
|---|---|---|---|---|---|---|
| writes, L12 → L8 | 0.01 | 0.02 | 0.02 / 0.01 | 0.02 | 0.03 | 0.12 |
| writes, L20 → L14 | 0.10 | 0.10 | 0.12 / 0.13 | 0.12 | 0.11 | 0.24 |
| writes, L28 → L22 | 0.19 | 0.20 | 0.31 / 0.33 | 0.29 | 0.20 | 0.35 |
| writes, L36 → L28 | 0.13 | 0.13 | 0.25 / 0.25 | 0.18 | 0.15 | 0.25 |
| reads, L13 → L9 | 0.02 | 0.03 | – | – | 0.03 | 0.06 |
| reads, L21 → L15 | 0.15 | 0.14 | – | – | 0.15 | 0.30 |
| reads, L29 → L23 | 0.18 | 0.21 | – | – | 0.22 | 0.30 |
| reads, L37 → L29 | 0.15 | 0.15 | – | – | 0.18 | 0.34 |

- The token-footprint maps beat random partners late, but with the tokens shuffled they do nearly as well, and both
  pick partners from a few hubs that fire on common tokens (with shuffled tokens, 3,000 poles go to about 360 Qwen poles
  at L36; random partners are 94% distinct, the text rotation's 87-90%). The best |cos| of a mapped write, 0.06-0.09,
  is close to a random rotation's (0.063), and the shuffled-token map's is the same.
- Plato's key map is at chance for writes and reads. Fitted on 3,265 keys, its rotation is likely constrained only
  where the keys vary (§22's key map keeps 92-93% of its transfer in the keys' top 256 principal components).
- The text rotation is above chance at every pair, writes and reads (best |cos| 0.07-0.13), without hubs.

**Matching by firings finds partners at every depth.** The share of live Gemma poles whose best partner has credit 2 or
more is 0.11-0.62 by layer, against 0.0006 or less for the null (5+ shared top firings: 0.14-0.72, null 0.0013 or
less). It peaks at L12-L13 (0.62), is lowest at L22-L28 (0.11-0.15) and rises again to 0.38 at L33. The mutual pairs'
depths line up monotonically: Gemma L0-L13 meets Qwen L1-L5 (median partner layer), then about a layer for a layer
(L20 meets L12, L28 L21, L36 L28) to L47, which meets L34. Read by their labels, 13 of 18 sampled mutual pairs at
Gemma L12-L36 name the same thing (`show`: "-rrh- word splits" and "h in Myrrh, Catarrh"; television channels and TV
networks; radiometric dating and dating rocks; Manchester in English and 曼彻斯特), 5 of the 6 with the most credit.

**A map fitted on the matched units carries no states.** At illumination's five layer pairs (3,776-16,912 pairs each):

| Gemma → Qwen | text rotation | units' rotation | both | shuffled pairs |
|---|---|---|---|---|
| ρ², whole residual | 0.15-0.24 | 0.00-0.05 | 0.12-0.20 | 0.00 |
| ρ², d | 0.09-0.16 | 0.00-0.03 | 0.07-0.12 | 0.00 |
| mean cos of the pairs' own directions | 0.00-0.09 | 0.23-0.40 | 0.16-0.38 | 0.00-0.03 |

- The text rotation leaves the matched units nearly orthogonal; the units' rotation aligns them and loses the states.
  Summed, the fit keeps most of each. Through it Qwen reads Gemma's d better at one pair (Gemma L12 into Qwen L8, 4.8k
  against 8.6k) and worse at the others; through the middle layers the dark part stays at chance through every map.
- From Gemma L20 the units do not sit in a quiet part of the residual: along their directions the states vary 0.65-1.13
  times as much as along an average direction (random directions 0.95-1.00), with about a random direction's share of
  the states' top 256 principal components (0.04-0.08 against 0.06-0.07). At the two early pairs Qwen's read rows sit
  in quieter directions (0.50-0.59) and Gemma's writes in louder ones (1.21-1.35).

**Matched units agree in their tails.** Over the 40,187 paired positions a mutual pair's two activations correlate at a
median ρ of 0.10 (partners permuted within each layer pair: 0.001); 22% of pairs pass 0.3 (0.1%) and 9% pass 0.5, 29%
and 14% in the tercile with the most credit. Their top 0.5% of positions overlap 5% (0.5%). The early pairs, the most
numerous, correlate least: Gemma L0-L15 at 0.02-0.05, L16-L23 0.12, L24-L39 0.15-0.18, L40-L47 0.12.

**Unit-wise translation carries less than the text rotation.** Median rank of the next token from the mutual-pair units'
contribution (Gemma's units, read in Qwen):

| Gemma → Qwen | Gemma's lens on its own | through the partners | shuffled partners | text rotation | the partners' own |
|---|---|---|---|---|---|
| L6 → L4 | 58.8k | 76.8k | 58.0k | 40.6k | 48.5k |
| L12 → L8 | 58.1k | 47.6k | 61.5k | 44.5k | 30.8k |
| L20 → L14 | 24.6k | 38.9k | 60.3k | 17.4k | 21.6k |
| L28 → L22 | 29.2k | 40.8k | 54.6k | 30.5k | 27.1k |
| L36 → L28 | 1.6k | 14.4k | 54.8k | 3.6k | 3.6k |

- From L12 the partners carry next-token content that shuffled partners don't, but the text rotation of the same
  content carries more at every pair. The units' activations sent across align only weakly with what the partners
  themselves add (median cos 0.00-0.29).
- The third of the units whose writes Gemma's lens reads least: through their partners at L12 → L8 they read at 47.8k,
  against 59.6k for Gemma's own lens and 55.7k shuffled, but at 44.9k through the text rotation, which wins for them at
  the later pairs too (16.9k against 32.7k at L36 → L28).
- Qwen's units through their Gemma partners read at chance at every pair (49-64k).

**What this suggests.** Gemma 4 and Qwen3-8B share many units, and the shared top firings name them without any map:
past chance at every depth, most at Gemma's L11-L13 and around L33, least through the middle layers, where a broadly
firing unit's 64 top firings also say less of it. Gemma's first fourteen layers meet Qwen's first six, and from there
the two run about a layer for a layer. What a pair shares is its tail: over ordinary text a matched pair moves together
weakly, and the early token and word-piece detectors, the most matched by their firings, least. A residual map and a matching of units then answer different questions: the text
rotation aligns the bulk of the states, which carries next-token content across better than any route through the
units, and leaves the units' directions unaligned; a rotation fitted to the units aligns them and loses the states. The
units' directions carry about average variance from mid-depth, so there the two fits do not split the residual between
them: they fit different statistics of it, ordinary positions against each unit's rarest. Which unit is which across models is a statement about
rare events, which a linear map of ordinary states does not see. Through the middle layers the dark part stayed dark
through every route.

**Limits.** One pair of models, a post-trained Qwen against a base Gemma; paired text from 264 DCLM documents at
character-aligned token ends; the catalog's 64 top firings per pole, which favour sparse units; mutual pairs from each
pole's 10 best partners; the maps at four or five layer pairs, the units' rotation from pairs within 3 layers, κ from
`act_top`, a partner's write read at the recipient's one layer; labels read for 18 pairs; next-token rank the only read.
Compact outputs are `data/summary/unit_match_{match,maps,unitmap,corr,translate}.json` and
`data/summary/illuminate_{reads,grid}.json`.

## Open questions

- What the dark sector's ablations remove, if not what two prompts differ in (the kind of document, position, the
  residual's scale), why its doubly dark and S-lens parts cost far more together than apart, and whether Gemma 4's has
  the same three depths; what L16's large dark write does; a lens for the middle layers' variables that neither lens
  weights, such as thinking mode at L12 (§21).
- Whether the heads keyed on the core match on it in context; whether Qwen3-8B's early neurons that read the norm
  coordinates use them as a bias or to find the sinks, and why at L6-L7 half of them cancel them; whether Gemma 4's late
  prediction also moves into d, and how §21's sectors sit on its coordinates (§22).
- Whether §27's matched units transfer where they fire: translation gated to a unit's tail, pairs weighted by their
  correlation on held-out text, matches from the activations' full correlation rather than the top firings, heads,
  and a third family; whether the lowest-matching layers are where the units fire broadly or where the models differ.
