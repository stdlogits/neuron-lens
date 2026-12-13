# Across Qwen3's sizes

One of the [findings](README.md), whose index lists every section by number and defines the terms used here.

Nine more Qwen3 models, 0.6B to 14B, post-trained and base: which reads change with size (§19), and why the family is
three lineages rather than five sizes (§20).

### §19. The Qwen3 family: what changes with size

**Setup** (`scripts/catalog_queue.sh` on two H100s, Qwen3-8B's stages and precision). Nine more catalogs: the post-trained
Qwen3-0.6B, 1.7B, 4B and 14B, and the bases 0.6B, 1.7B, 4B, 8B and 14B (Qwen's dense bases go up to 14B). Each model has
its own R-lens, S-lens and scale, fitted on the same 1,000 DCLM documents as Qwen3-8B's (split-half 0.06 or less at every
layer of every one), and its catalog covers the same 63,990 activation documents (a base renders the chat slice with its
post-trained sibling's template). Steering is §3's protocol through each model's own R-lens (`checks/causal_lens.py`: 32
random neurons a layer, 16 contexts of 64 tokens, 1× `act_top`); the reads are tested at the firings as in §8
(`checks/reads_at_firings.py`), as shares of the poles that fire (not near-silent) past the mismatched pairs' 99% point,
net of theirs. Models are compared by quarter of relative depth. Depth and width grow together in this family: 0.6B and
1.7B have 28 layers (1,024 and 2,048 wide), 4B and 8B 36 (2,560 and 4,096), 14B 40 (5,120). And the five are three
lineages: the 0.6B and the 4B are pruned from the 1.7B and the 8B (§20), so a pair of equal depth sets a pruned model
beside its parent, and a comparison between 28 and 36 layers crosses lineages too.

Post-trained models, by quarter (Q1 / Q2 / Q3 / Q4):

| model | `read_S` names the firing token | `read_R` names the drivers | `write_R` promotes the next token | steering r (median) | near-silent poles, Q1 |
|---|---|---|---|---|---|
| 0.6B | .60 / .23 / .18 / .23 | .37 / .33 / .31 / .34 | .02 / .02 / .09 / .24 | .62 / .80 / .90 / .99 | .00 |
| 1.7B | .57 / .25 / .19 / .16 | .15 / .21 / .26 / .19 | .02 / .01 / .08 / .29 | .49 / .73 / .90 / .99 | .01 |
| 4B | .40 / .08 / .08 / .05 | .15 / .19 / .21 / .27 | .02 / .02 / .08 / .24 | .40 / .65 / .87 / .98 | .14 |
| 8B | .32 / .04 / .05 / .02 | .09 / .16 / .23 / .23 | .03 / .02 / .07 / .24 | .36 / .66 / .90 / .99 | .19 |
| 14B | .43 / .05 / .04 / .02 | .10 / .17 / .22 / .28 | .03 / .02 / .07 / .23 | .31 / .58 / .87 / .98 | .20 |

- **The S-lens's input reads fall between 28 and 36 layers.** Past the first quarter it names the firing token for 16-25%
  of the 28-layer models' firing poles and 2-8% of the 36- and 40-layer models'. At 28 layers width changes little (0.6B
  and 1.7B within 0.07 of each other in every quarter); at 36 the wider 8B sits below the 4B (0.02-0.05 against
  0.05-0.08); the 14B, 4 layers deeper and 1,024 wider, matches the 8B. This suggests depth first, then a floor, but five
  sizes that grow in both can't separate the two, and the step from 28 to 36 layers is also a step from the 1.7B's lineage
  to the 8B's (§20). The 14B, a lineage of its own, is the one independent check of it.
- **The R-lens's input reads hold.** In the last quarter it names the drivers of 19-34% of firing poles at every size. The
  input side turns to it (the first layer where its read passes for as many firing poles as the S-lens's, on three-layer
  medians, and keeps doing so on half the layers after) at about a quarter of the depth: L7 of 28 (0.6B), L10 of 28
  (1.7B), L10 of 36 (4B), L9 of 36 (8B, §7), L10 of 40 (14B).
- **Late writes read the same at every size.** The write's R-lens read promotes what follows the firings for 23-29% of
  firing poles in the last quarter, and steering's median r is 0.87-0.90 in the third quarter and 0.98-0.99 in the last.
- **Early writes are less legible in larger models.** The first quarter's median steering r falls at every step in size,
  0.62, 0.49, 0.40, 0.36, 0.31 (second quarter 0.80, 0.73, 0.65, 0.66, 0.58), and the first layer from which it stays at
  0.35 or more moves from L0 (both 28-layer models) to L3 (4B), L4 (8B) and L7 (14B).
- **Near-silent poles appear at 36 layers** (§2): 1% or less of the 28-layer models' first-quarter poles, 14%, 19% and 20%
  of the 4B's, 8B's and 14B's, none later at any size. The 4B's are the 8B's, kept through its pruning (§20).
- **Fewer one-token detectors.** Poles with a third of their top firings on one token, of the first quarter's firing
  poles: 0.40, 0.35, 0.35, 0.33, 0.29. These are the poles the S-lens reads best, so their decline accounts for part of its
  drop.
- **Heads read less with size** (uncorrected p ≤ 0.05, 5% by chance; §11). In the last quarter the OV read promotes what
  follows the query for 45%, 44%, 40%, 41% and 37% of heads, and the QK read names the attended token for 32%, 31%, 27%,
  24% and 22%.
- **What drives a pole** (`sources`, §12) splits between earlier neurons and heads alike at every size: neurons carry
  54-59% of it on average from L4 through the third quarter (36-76% by layer) and 76-82% in the last quarter.

**The bases read like their siblings, but for a null.** On the S-lens's reads, steering and near-silent poles they match
within 0.03, and the write's next-token read trails a little (last quarter 0.19-0.24 against 0.23-0.29). The R-lens input
read seems to trail at every size: last quarter 0.19 against 0.34 (0.6B), 0.11 against 0.19 (1.7B), 0.14 against 0.27
(4B), 0.09 against 0.23 (8B), 0.21 against 0.28 (14B), so their input side would turn to the R-lens later, and the
1.7B-Base's never (by quarter its R-lens read passes for 6-16% of firing poles, its S-lens read for 18-58%). The gap is in
the test's null, not in the reads:
- Swapping read rows between a model and its base moves `read_R`'s share by 0.01 at most; swapping the R-lens moves all of
  it, through its Jacobian in the 8B (the base's Jacobian with the post-trained unembedding scores close to the base) and
  in the 4B's last quarter, while the 4B's readout, its tied embedding, carries most of it earlier.
- `reads_at_firings.py` scores each pole against a null pooled over its layer's mismatched pairs, and the base's lens widens
  that null with a few promiscuous reads: the 1% of poles that score highest on other poles' drivers (through the
  8B-Base's lens, mostly frequent function words across scripts such as `在`, `对`, `に`, `を`, tabs and single capitals)
  hold 53-81% of the null's 99%-point exceedances by quarter, against 34-60% through the post-trained lens, and lift that
  point from 1.2-1.5 to 1.6-2.4.
- Held to a null of its own (its score on its drivers against its score on 16 other poles'), a pole passes as often through
  either lens:

  | model, `read_R` | pooled null, by quarter | own null, by quarter |
  |---|---|---|
  | 8B, its lens | .06 / .16 / .25 / .25 | .29 / .36 / .41 / .61 |
  | 8B, its base's lens | .03 / .03 / .13 / .07 | .35 / .37 / .42 / .62 |
  | 4B, its lens | .13 / .20 / .23 / .33 | .40 / .36 / .38 / .59 |
  | 4B, its base's lens | .07 / .10 / .17 / .13 | .44 / .37 / .38 / .61 |

  The 8B-Base's own drivers give the same shares within 0.01. So post-training doesn't line up what neurons read with what
  the model says, or change how well a base's R-lens names a pole's drivers; it makes a few of the lens's reads less
  promiscuous. The logit lens on read directions (the identity in place of the Jacobian) has the 8B's narrowest null (a
  99% point of 0.85-1.13) but passes fewer poles against their own in both models (.16 / .31 / .34 / .55 in the 8B).

**What post-training changed** (`checks/post_training.py`: Qwen3-8B and Qwen3-4B against their bases, weights only, each
model's lenses of record; post-training keeps the neurons' indices). Every matrix moves by 5-11% of its norm in the 8B and
6-13% in the 4B, the norms by 6% or less and the final norm by 0.3-0.4%; the embedding and unembedding by 7% and 9% (the
4B's, tied, 12%). The change is spread out: `ΔW_down`'s participation ratio is 824-2,506 of the 8B's 4,096 dimensions
(664-1,667 of the 4B's 2,560), its top direction 0.2-2.6% of it. Neurons keep their directions (write and read cosines
0.991-0.998), and a write's R-lens top 10 keeps 4-5 of its tokens at L0-L3 and 7-9 in the last quarter (medians). The
clearest directions of `ΔW_down`, read through the post-trained R-lens from L12 on, are questions (`?`, `吗`), hedges
(`maybe`, `perhaps`, `也许`, `可能`), contrast (`但`, `but`), consequence (`因此`, `thus`) and explanation (`也就是说`,
`例如`), in both models; the 4B adds `Wait` (L34), `Let` and `让我们` (L29) and the chat template's `<think>` and
`<|im_start|>` (L31-L33). That suggests the style of the models' reasoning traces; a direction's sign isn't fixed (both
ends are listed), and each holds about 1% or less of a layer's change past L3. Through the end-to-end lens, what each token makes the
model say moves more than the rows themselves, most of it from Chinese tokens to English ones (§28).

**Limits.** One family, five sizes in three lineages (§20), and depth and width grow together; quarters average layers of
different roles; the shares are token-level (§8), not judgments of coherence; the post-trained models' labels are checked
for firing only (§13), and the bases have none. Every lens was fitted on 1,000 documents whatever the model's size. At
L1-L3, a few firings with near-zero gate or `up` dominate `sources`' layer means (a share's worst error reaches 533 at the
4B-Base's L2), so the sources bullet starts at L4. The pooled null's shares depend on its tail, which a few promiscuous
reads lift, so a comparison between lenses or models on them can move under a null per pole; only `read_R` between the
bases and their siblings was checked. The weight diff covers two sizes, reads the MLPs' writes and no heads, and uses the
post-trained model's lobe signs and near-silent poles for its base. Compact outputs are
`data/summary/{reads_at_firings,causal_lens,sources,head_sources,edges,reads,post_training}_<model>.*`.

### §20. Qwen3-4B and 0.6B are pruned from the 8B and the 1.7B

**Setup** (`checks/lineage.py`: weights and the catalogs' `acts` and `reads` tables, on a CPU). Each pair has the same
layers and heads: the 4B and the 8B 36 layers of 32 query and 8 key-value heads, the 0.6B and the 1.7B 28 layers of 16 and
8, all of 128 dimensions. They differ in width: residuals of 2,560 against 4,096 and 1,024 against 2,048, MLPs of 9,728
neurons against 12,288 and 3,072 against 6,144. A neuron's RMS activation comes from `acts`; near-silent neurons have both
poles' `act_top` under 0.05 (§2). To match neurons across a pair, a linear map from the parent's residual to the model's is
fitted on the heads' q and k rows (times the input norm's gain), which read the normed residual and keep their
head-internal basis; it is tested on held-out layers, then refitted on all of them. A neuron's score against a parent
neuron of the same layer is the mean cosine of their gate rows and of their up rows, the parent's taken through the map,
and its match comes from a one-to-one assignment (Hungarian). The null is its best score against the parent's layer half
the depth away.

- **In the 4B and the 0.6B, neuron index tracks activation.** In a model trained from a random start, indices are
  exchangeable: the 1.7B, 8B, 14B and Gemma 4 have Spearman ρ between a neuron's index and its RMS activation within ±0.03
  on every layer. The 4B ranges from −0.76 to +0.21 by layer (|ρ| > 0.1 on 34 of 36 layers) and the 0.6B from −0.63 to
  −0.09 (27 of 28); in both, the most active neurons come first. Other models' near-silent neurons sit at a mean position of
  0.49-0.50 in their layer; the 4B's fill the end of L1 (4,469 at a mean position of 0.76) and of L3 (2,302 at 0.85), and
  spread over L2, where the order doesn't follow activation. Post-training keeps each neuron's index and direction (§19),
  so the bases share the order.
- **The heads are the parent's, one for one.** By layer, the correlation over heads of their weight norms between the 4B
  and the 8B has medians of 0.96 (q) and 0.98 (k, v, o), 0.99 for the q_norm and k_norm gains, and −0.00 with the parent's
  heads shuffled; between the 0.6B and the 1.7B, 0.93-0.97, 0.97-0.99 and −0.07. Castin et al. (2026, KV-Lingo, their
  appendix G) report the same pairs' heads aligned one to one.
- **The residual keeps a subset of the parent's coordinates.** The 4B, the 0.6B and the 1.7B tie their embedding to
  their unembedding; the 8B doesn't. Most of the 0.6B's coordinates are the 1.7B's: 1,008 of its 1,024 embedding columns
  match distinct ones (median |r| 0.23, 0.08 for the second best). The 4B's are the 8B's unembedding's: 2,547 of its
  2,560 columns match distinct columns of the 8B's `lm_head` (median |r| 0.47, 0.05 for the second best), against
  1,523 distinct at a median |r| of 0.06 among its `embed_tokens`. Its tied matrix descends from the 8B's output side, so
  each input token enters the 4B along the direction the 8B unembeds it with, not the one it embeds it with. A linear map
  holds too: fitted on the even layers' q and k rows, it predicts the odd layers' at a median cosine of 0.55 (0.18-0.73
  by layer), and the next head's rows at 0.05. For the 0.6B these are 0.40 and 0.02.
- **Nearly every neuron of the 4B has a parent.** Its best score clears the null's 99% point for 99-100% of neurons at
  L1-L34, 90% at L0 and 95% at L35 (median best 0.13-0.59 by layer, null 0.07-0.12), and 92-100% of best matches are
  distinct, except at L1-L3 (53-79%), where near-silent neurons look alike. Matched pairs keep their scale (ρ 0.85-0.95
  between their RMS activations) and what they write: through each model's own R-lens, a pair's write reads share 10-30%
  of their top 16 tokens, random pairs 0.0-0.8% from L5. The 0.6B's matches are weaker, like its map: 36-54% clear the
  null at L0-L5 and 73-98% from L6, pairs' activations correlate at ρ 0.61-0.87, and their write reads share 4-24%.
- **The order follows the parent's activation, and the cut took the least active neurons.** A neuron's index has no
  relation to its parent's (ρ −0.04 to +0.03), but follows the parent's RMS activation, more closely than the model's own
  on 33 of the 4B's 36 layers and all 28 of the 0.6B's (to ρ −0.74 and −0.72). The parent neurons the assignment leaves out
  are the pruned ones. In the 4B, at L1-L3 they are almost all the 8B's near-silent neurons (93%, 89% and 96% of the
  2,560), and every near-silent neuron the 4B kept there matches one of the 8B's (99-100%, against 1-5% of its firing
  neurons); at L4 the cut took 973 of the 8B's 1,079 near-silent neurons, leaving none; later, the pruned neurons' median
  RMS activation is 0.70-1.02 of the kept ones', lowest at L5-L7 and L34-L35. In the 0.6B the ratio is 0.62-0.99.
- **Most parents are identified by signals that don't use the map:** the correlation of the two neurons' activations over
  the same documents (Pearson and Spearman from position 1; 49k positions for the 4B, 196k for the 0.6B, bf16 on an RTX
  4090), or the tokens their writes' R-lens reads share (at least 4 of 64 and a unique best). A parent counts as identified
  when the weight match is also some signal's best, which shuffled neurons reach for 0.0-0.2% of a layer. A second round
  fits each layer's own maps on the identified pairs (cross-fitted, so no pair is scored through a map it helped fit;
  held out, they recover 96-100% of the 4B's pairs and 82-97% of the 0.6B's) and rescores the rest against the parents no
  pair holds, so every neuron ends with a parent of its own:

  | model | identified | weight match in a signal's top 4 | weights alone | near-silent, as a class |
  |---|---|---|---|---|
  | Qwen3-4B | 93.3% (93-100% by layer at L4-L33, 91% at L34, 68% at L35, 85% at L0) | 1.2% | 2.2% | 3.3% |
  | Qwen3-0.6B | 85.3% (67-94% by layer; under 80% at L0-L2 and L27) | 5.0% | 9.7% | none |
  | Qwen3.5-4B (below) | 97.3% (94-100% by layer at L1-L30, 87% at L31, 78% at L0) | 1.2% | 1.5% | none |
  | Qwen3.5-0.8B (below) | 89.5% (69-96% by layer; under 80% at L0-L1) | 4.1% | 6.4% | none |

  That is 96.5% of the 4B's firing neurons. Its near-silent neurons at L1-L3 match the 8B's as a class but not one by
  one: their weights have shrunk toward a shared direction (best and second-best scores within 0.005, even with up to 64
  shared components removed), and their activations are noise. Pearson agrees with the weights most often (96.6-99.6% at
  the 4B's L8-L28); the write reads add most at the last layers, where the activations agree least.
- **Qwen3-32B is the 14B grown** ([relict-experiment](https://github.com/stdlogits/relict-experiment)'s `colorado_tornado.py lineage`, weights only). The two share the residual (5,120
  wide) in the same basis, so neurons compare directly. 32B L55's neurons match 14B L31's index for index: over a sample
  of the layer the same-index cosines have medians of 0.69 (gate rows), 0.68 (up rows) and 0.75 (down columns), against
  0.01 with the index shuffled, and §23's neuron, n11703, matches at 0.74, 0.74 and 0.91, its best match among every 14B
  neuron of every layer. 32B L11 and L35 both match 14B L11 (medians 0.35-0.47), and 32B L31 matches 14B L31 more weakly
  (0.11-0.14). The 32B's MLPs, 25,600 wide against 17,408, add neurons that match 14B neurons too (median best |cos| 0.51
  at L55): copies, not new ones. Layer for layer this fits the repeated block that comparisons of the two models' key and
  value weights show (inuEbisu 2026, [X](https://x.com/inuEbisu/status/2115712058608271471); Tigges et al. 2026 see
  32B L32-L55 copy L8-L31): the 14B's L0-L7, its L8-L31 twice and its L32-L39 make the 32B's 64 layers. The copy that
  sits at its origin's relative depth (14B L31, 78% of the way up, at 32B L55, 86%) kept closer to it than the copy at
  32B L31 (48%).
- **Both mixtures of experts are grown in depth** (`checks/depth_copies.py`, weights only). Each pair of a model's layers
  is compared on 4M sampled entries of each weight (the experts' down, gate and up projections, the shared expert's down,
  the mixer's output projection); a copied block shows as pairs `(i, i + k)` far above the rest, whose experts' down
  weights stay under 0.006. Qwen3-30B-A3B's L6-L17 recur twice, expert for expert: at L18-L29 (down weights 0.24-0.30)
  and at L30-L41 (0.08-0.24), with L18-L29 against L30-L41 at 0.12-0.34 and the attention's output projections pairing
  too (0.19-0.68). That is a 24-layer parent's L0-L5, its L6-L17 three times and its L18-L23. Qwen3.5-35B-A3B's L8-L19
  recur once, at L20-L31 (down 0.09-0.17, the shared expert's 0.24-0.39, the mixers' 0.23-0.42): the 32B's recipe from
  the same layer, a 28-layer parent's L0-L7, its L8-L19 twice and its L20-L27; a block of 12 keeps the 3:1 DeltaNet
  period of 4. Neuron by neuron the copies drifted far apart: same-index neurons' gate rows, up rows and down columns
  have median cosines of 0.07-0.34 in the 30B and 0.08-0.17 in the 35B, at most 5.5% past 0.5, against 0.05-0.07 for
  the 99th percentile with one layer's neurons shuffled; the 32B's L55 kept 0.68-0.75 to the 14B's L31. In the 30B the
  two later copies are the closest at the block's start (L18 against L30: down 0.33) and the furthest apart at its end
  (L29 against L41: 0.12). Qwen's Qwen3 report describes neither growth.
- **Dead neurons date the 35B's copy.** 59,093 of its 5,242,880 expert neurons are dead (54,257 of L0's 131,072; L1
  2,153, L2 952, L3 370, then 0-254 a layer; no expert wholly, none of the shared experts' down columns): their gate
  rows, up rows and down columns are all under 1e-30 in magnitude, near 1e-37, where the weakest live neuron's largest
  weight is 0.002. Products of weights that small underflow, so such a neuron gets no gradient and AdamW's step on it is
  0: weight decay only shrinks it, and a dead neuron stays dead. Within each copied pair the dead masks are identical
  neuron for neuron (24 at L8 and L20, 212 at L11 and L23, 35 at L17 and L29, ...), and no neuron died in one copy only:
  they died before the copy, and both copies inherited them. The 30B has none.
- **Qwen3.5 repeats the pattern** (`checks/lineage.py`, every part; `coact` on an M5 Max's GPU, bf16, through
  transformers' reference DeltaNet kernels). Its 0.8B and 2B share 24 layers and its 4B and 9B 32; three of every four
  are Gated DeltaNets (16 key heads and 16 or 32 value heads, of 128 dimensions) and the fourth softmax attention (8 or
  16 query heads and 2 or 4 key-value heads, of 256), each head's output gated elementwise. Each pair differs in width:
  residuals of 1,024 against 2,048 and 2,560 against 4,096, MLPs of 3,584 neurons against 6,144 and 9,216 against
  12,288. The map is fitted on both kinds of layer's q and k rows (a DeltaNet's are its key heads', which an L2 norm per
  head keeps in their basis). None of the four models has near-silent neurons. Neuron index tracks activation in the
  0.8B (ρ −0.61 to −0.16, |ρ| > 0.1 on all 24 layers) and the 4B (−0.69 to −0.09, 31 of 32), and the parent's activation
  more closely than the model's own on 23 of the 0.8B's layers and 26 of the 4B's (to ρ −0.81 and −0.74); in the 2B and
  9B ρ stays within ±0.02. 953 of the 0.8B's 1,024 embedding columns match distinct columns of the 2B's (median |r|
  0.25, 0.10 for the second best). The 4B's tied matrix descends from the 9B's unembedding: 2,493 of its 2,560 columns
  match distinct columns of the 9B's `lm_head` (median |r| 0.39, 0.07 for the second best), against 1,711 distinct at a
  median of 0.06 among its input embedding. The bases pair the same way (0.8B-Base: 954, 0.25). The map predicts
  held-out layers' rows at a median cosine of 0.54 for the 4B (0.14-0.70 by layer) and 0.26 for the 0.8B (0.14-0.53),
  and the next head's at 0.03 and 0.02. Qwen3.5's dense models to 9B are two lineages, the 2B's and the 9B's.
- **Qwen3.5's heads are the parent's, and so are their channels, in order.** Without the map: by layer, the correlation
  over heads of each head's weight norms has medians of 0.91-0.98 by kind of row (q, k, v, the gate's rows, o; for
  attention's 2 or 4 key-value heads, pooled over layers, 0.86-0.96), the DeltaNets' per-head decay parameters 0.98-1.00 (`A_log`, `dt_bias`), and channel for channel each q, k and v channel's
  convolution 0.95-0.99, a DeltaNet's output norm's gains 0.85 (0.8B) and 0.93 (4B), attention's q_norm and k_norm
  0.91-0.98; with heads or channels shuffled, within ±0.2. Through the map, each layer's rows (q, k, v, the gate's, and
  o's columns) taken through a map fitted on the other half of the layers, so every row is held out: every head's best
  match among the parent's heads, by the overlap of their rows' spans, has its own index, except at the 4B's L0 (3 of its
  16 q heads, 5 of 16 k, 3 of 32 v, 2 of 32 o) and one of the 0.8B's 16 q heads at L22. A channel's best match among all
  its layer's parent rows of its kind has its own index for medians of 98.3-100% by kind in the 4B, and in the 0.8B for
  89-99% of v, gate and o rows and 63-80% of q and k rows; the share falls where the map fits worst (the 4B's q, k, v
  and gate rows at L0, 15-41%; its q and k at L25, L26 and L29, 55-59%; the 0.8B's L0, 46-51% of q, k and v, and its last
  four layers, 28-78%). Qwen3's ungated heads, read the same way, keep their q and k channels (0.6B: 72-76%) but not
  their v and o channels (6-9%), whose basis nothing in a head fixes. With the same heads of the same size in both
  models, no channel was cut: each attention neuron (§31) and query neuron (§34) of the 0.8B and the 4B is the
  same-index unit of the 2B and the 9B, pole for pole. A unit counts as identified when one of its rows has its own
  index as its best match (an attention neuron's value row, gate row or write column; a query neuron's key or query
  row): 99.1% of the 4B's attention neurons and 88.6% of its query neurons, 95.8% and 77.0% of the 0.8B's, each lowest
  where the map fits worst (the 4B's query neurons at L0, 22%, and 62-82% at six of L24-L30; the 0.8B's at L20-L22,
  45-51%). Where both rows that carry a unit's sign (value and write, key and query) point away from their
  counterparts', the poles could have swapped; that holds for 4 of the 4B's attention neurons and 28 of the 0.8B's, and
  for 0.1% and 0.7% of their query neurons, and all but 4 of these units are matched on the index alone.
- **Qwen3.5's neurons have parents, as Qwen3's do.** Through the map, the 4B's best score clears the null's 99% point
  for 95-100% of neurons at L1-L31 and 82% at L0 (median best 0.13-0.61 by layer, null 0.09-0.17), and 94-100% of best
  matches are distinct; matched pairs' activations correlate at ρ 0.85-0.95, and their write reads share 7-31% of their
  top 16 tokens, random pairs at most 0.1% from L5. The 0.8B's matches are weaker, like its map: 81-98% clear the null
  from L3 and 41-49% at L0-L2, pairs' activations correlate at ρ 0.72-0.85, and their write reads share 3-31%. A neuron's
  index has no relation to its parent's (ρ −0.02 to +0.03). The pruned neurons' median RMS activation is 0.63-0.97 of
  the kept ones' in the 4B and 0.55-0.92 in the 0.8B, lowest at the last layers. The activations cover 49k positions for
  the 4B and 196k for the 0.8B, as for Qwen3's pairs; the identified shares are in the table above, against shuffled
  neurons' 0.02% (4B) and 0.11% (0.8B) at most, and held out, the second round's maps recover 95-100% of the 4B's
  anchor pairs and 77-99% of the 0.8B's. Pearson agrees with the weights for 98-99.6% of the 4B's neurons at L5-L24.
  Every pair keeps its poles: 3 of the 0.8B's 86,016 have up rows pointing apart (cosine under −0.2), none of the 4B's.
  Post-training keeps the indices (`checks/base_pair.py`: same-index gate, up and down rows of the 0.8B and its base,
  and of the 2B and its base, at median cosines of 0.99 or more on every layer), so the bases share the lineage.

**What this suggests.** This is what width pruning by activation leaves (Muralidharan et al. 2024, Minitron: rank each
layer's neurons, heads and embedding channels by their activations on calibration data, keep the top ones, then
distill): the heads stay in place; the residual narrows by channel (for the 4B, channels of the 8B's unembedding, which
became its tied matrix); each MLP's neurons are ranked by activation and cut, near-silent ones first, and the kept ones
stay in rank order. Qwen3.5's pairs show the same, and a kept head keeps its channels in their order. Both sides trained
a long way after the cut, so scores are 0.3-0.6 rather than 1, and the parent may have been an earlier checkpoint.
Qwen's technical report describes one pre-training recipe for every dense size and distillation from larger models in
post-training; it doesn't mention pruning.

**What it confounds.**
- **The size comparison (§19).** The five post-trained sizes are three lineages: the 1.7B's (0.6B and 1.7B, 28 layers),
  the 8B's (4B and 8B, 36 layers) and the 14B's (40 layers), and the 32B, grown from the 14B, is in the 14B's. The step in the S-lens's input reads from 28 to 36 layers is
  also a step between lineages, and the 14B, which reads like the 8B, is the only check that it goes with depth.
- **Width within a lineage (§19).** The 0.6B against the 1.7B and the 4B against the 8B set a cut-down, distilled model
  beside its parent, not two widths trained alike. The 4B's near-silent poles are the 8B's, inherited.
- **Index ranges.** In the four pruned models (Qwen3's 4B and 0.6B, Qwen3.5's 4B and 0.8B) a range of neuron indices is
  a slice by activation rank, not a random sample. The catalog's statistics cover every neuron and its steering check
  samples them at random, so its tables and §19's shares stand; a pilot, plot or test over an index range in these
  models doesn't.
- **Units across Qwen3.5's sizes.** The 0.8B's and the 4B's attention and query neurons are the 2B's and the 9B's, index
  for index, and most of their neurons have a parent there, so a unit compared across a pair (§31's four models) is
  compared with its own ancestor, not with an independent one.
- **Units across a mixture's layers.** In the copied blocks (the 30B's L6-L41, the 35B's L8-L31) a neuron or expert has
  index-mates in the other copies, related by descent though far drifted, so two units that read alike there may share
  an origin rather than converge.

**Limits.** The parents are the released models, so the network at the cut is inferred; the mixtures' parents (24 and
28 layers) are unreleased and inferred from the copies alone. The activations cover 49k-196k
positions of three slices (DCLM, Chinese web text, code), not chat. "Identified" means two methods agree, each over a whole
layer, and its error rate is estimated from shuffled neurons only: a wrong parent that both writes and fires like the true
one, such as a redundant neuron of the parent's, would pass. Where the signals don't agree, the weight match is a best
guess, forced one to one. The 0.6B's parent's 444 near-silent L1 neurons were not clearly cut first (the assignment leaves
out 52 of them). The key behind the 4B's order at L0, L2 and L8-L11 isn't recovered from the final weights. Qwen3.5's
heads and channels are matched by their weights alone, without the map and through it on rows it wasn't fitted on, not
by their activations; where the map fits worst, not every channel (nor, at the 4B's L0, every head) matches its own
index through it, and an attention or query neuron there is matched on the index alone. The
0.8B's map is the weakest here (0.26 on held-out layers), so its neurons' parents lean more on the activations.
Compact outputs are `data/summary/lineage_<model>.*`. Each neuron's parent and status are in the catalog's `lineage`
table (`lineage.py table`: each pruned model's neurons with their parent and each parent's with its child or `cut`, the
bases the same), and each of Qwen3.5's attention and query neurons' in its twin under `attn_neurons/` and
`query_neurons/`; neuron-lens.com links each Qwen3 neuron to its counterpart.

## Open questions

- Why a base's R-lens maps a few read directions onto frequent function words (§19), and whether a null per pole changes
  the other comparisons between lenses and models (§8, §19).
- Whether depth, width or lineage sets the S-lens's input reads (§19, §20): a family that varies one at a time, and
  Qwen3-32B (64 layers).
- What ranked the 4B's neurons at L0, L2 and L8-L11, where the order doesn't follow the 8B's activations, and what would
  identify the parents of the 0.6B's last 15% and the 4B's last layer (§20): chat documents, longer contexts, or matching
  the heads' and neurons' joint wiring.
- Whether Qwen3-30B-A3B's three copies came at once or in two steps (its L18 is closer to its L30 than either is to its
  L6), and whether a copy's units keep their origin's meaning (§20).
- Whether the poles of larger models read as coherently to a rater as they pass token-level tests (§19 counts hits only).
