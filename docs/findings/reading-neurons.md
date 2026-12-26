# Reading an MLP neuron from its weights

One of the [findings](README.md), whose index lists every section by number and defines the terms used here.

Whether a lens read says what an MLP neuron does: the write side against steering and firings (§3-§6), the input side
against the tokens that drive it (§7), and which read to trust at each depth (§8).

### §3. A write's lens read predicts what steering it does

**Setup** (`checks/causal_lens.py`, MPS, bf16). 32 random neurons per layer plus the named ones (`neuron_lens/data/known.py`),
1,194 neurons, both poles. **Steering** adds `±α·W_down[:, n]` to layer `L`'s MLP output at positions 16-63 of 16 DCLM
documents of 64 tokens, at 1× and 4× the pole's `act_top`, and records the mean change in log-probabilities. **Score:**
Pearson r over the tokens seen 5+ times between that change and a lens's logits for the write. **Control:** the next
random neuron's read from the same layer. Medians over the random picks (64 poles a layer).

| layer | logit lens | J-lens | R-lens | control |
|---|---|---|---|---|
| L0 | 0.08 | 0.37 | 0.33 | −0.03 |
| L4 | 0.09 | 0.37 | 0.42 | −0.01 |
| L8 | 0.12 | 0.39 | 0.48 | 0.01 |
| L12 | 0.25 | 0.57 | 0.62 | −0.03 |
| L16 | 0.36 | 0.66 | 0.73 | 0.02 |
| L20 | 0.59 | 0.81 | 0.84 | 0.00 |
| L24 | 0.83 | 0.92 | 0.92 | 0.00 |
| L28 | 0.90 | 0.96 | 0.96 | −0.01 |
| L32 | 0.94 | 0.98 | 0.97 | −0.01 |

![Lens reads against steering and ablation](../figures/07_steering.png)

- **A read of one write vector, with no forward pass, predicts what adding it does downstream.** The R-lens reaches
  0.42-0.48 at L4-L8, 0.62-0.73 at L12-L16 and 0.9 or more from L23; controls stay within ±0.04.
- **The R-lens leads the J-lens from L3 to L17** by 0.02-0.13 (L7: 0.48 against 0.37), and in top-10 overlap to L24.
  The J-lens leads at L0, they tie at L1-L2, and they converge from L18; from L29 the J-lens, which runs through the last
  block as steering does, leads by 0.01-0.02 (§30). The logit lens, which ignores the later layers, trails until about
  L20.
- **Nearly every pole has a specific effect when amplified.** From L5, 95-100% of random poles' writes predict their own
  steering effect (r past 0.20, the 99th percentile of mismatched pairs pooled over layers), against 0-3% of mismatched
  pairs. L1-L3 are lower (37-63% of the poles that fire pass; median r 0.09 at L1 and 0.14 at L2) because their poles
  barely fire, so their doses are tiny.
- **Named concept poles show the R-lens's largest leads:** L8 mlp5315 − ("nature") at r 0.57 against 0.14 for the J-lens
  (at 4×); steering it raises ` trees`, ` vegetation`, ` gardens` and 植物, while the J-lens reads its write as brackets.
  Named poles are otherwise no more readable than random ones.
- **Ablation where a pole fires** (zeroing the neuron at its peak in its first 8 top documents) agrees far less before L21
  (r under 0.15 to L16, 0.86 at L32), and the lenses tie there. §4 explains why.

**Limits.** 16 held-out DCLM documents of 64 tokens, the lens corpus's source (the chat lens ties, §1). Pearson r over
100k tokens is dominated by small changes; the top-10 overlap complements it. bf16 rounds weak poles' writes partly away,
so the ablation numbers are lower bounds (§4), and weak effects depend on the device: rerun on an RTX 4090 at the same
firings (390 poles of six layers), the ablations reproduce at a median r of 0.997 for the strongest quarter of effects and
0.55 for the weakest.

### §4. One firing is one sample of a write

Steering adds a pole's write at every position of neutral text and reads off its average effect. A firing is one
context. How much of what a write does can one firing show?

**The token after a firing is a narrow test of a write.** For every pole, §8 scores whether its write read promotes the
tokens that follow its top firings. Before L22, 1-6% of poles do (net of chance); from L23 it rises to 34-35% at
L28-L29, and is 16-26% at L32-L35, where suppression takes over (§5). The same write reads predict steering for 95-100%
of poles from L5 (§3). One read, two results: the difference is in what each test asks.

![Amplified against in context](../figures/08_amplified_vs_in_context.png)

**Per-context linearization** (`checks/context_linearity.py`; one H100, fp32 with TF32 matmuls). §3's random poles at
their top firings, the strongest position in each of their 24 top documents, scored where they fired at least twice
(2,290 of 2,304 poles). At each firing, one batch of four rows multiplies the neuron's activation `a` there by 1, 0, 1.25
and 0.75: the effect of removing the firing (clean − removed) and its first-order effect `a·∂logp/∂a` (the central
difference of the last two, over 0.5), each a change in log-probabilities summed over the firing position and the next 8.
Correlations are Pearson r over the kept tokens; per-firing values are a pole's median over its firings, and the table
gives medians over poles. "One context vs the pole's other 23" compares a firing's first-order effect with the mean of the
pole's other firings'; steering is §3's at 1×.

| band | removed vs first-order | one context vs the pole's other 23 | lens vs one context | lens vs the mean of 24 | steering vs the mean firing effect | steering vs lens |
|---|---|---|---|---|---|---|
| sensory L0-L3 | 0.69 | 0.04 | 0.02 | 0.06 | 0.05 | 0.22 |
| association L4-L8 | 0.96 | 0.06 | 0.04 | 0.13 | 0.10 | 0.48 |
| workspace L9-L20 | 0.98 | 0.10 | 0.07 | 0.23 | 0.24 | 0.70 |
| motor L21-L35 | 0.99 | 0.57 | 0.42 | 0.72 | 0.73 | 0.97 |

Every control (another pole's values) is within 0.01 of zero.

![Per-context linearization](../figures/09_context_linearity.png)

- **A firing's effect is close to linear:** removing it does what its first-order effect says (0.96-0.99 from L4; 0.69 in
  the sensory band, where L1-L2's poles barely fire and sit at the precision floor).
- **Before L21 a pole's firings don't predict each other.** The same pole firing equally hard pushes the logits different
  ways in different contexts: one context's effect correlates with the mean of its other 23 at 0.04-0.10 by band, and 12
  contexts against 12 others reach only 0.14-0.24. In the motor band it is 0.57, and from L28 the effect is nearly the same
  everywhere (0.78; 0.94 split-half).
- **The lens reads the shared part.** Against one context, the weight-only read gets two thirds to three quarters of the
  correlation the pole's own other firings get from L4 (0.67-0.78 of it by band; 0.42 in the sensory band's noise).
- **Lens and steering agree with each other, not with firings.** Before L21 the lens predicts steering at 0.22-0.70 by band,
  while steering predicts the pole's mean firing effect at 0.05-0.24. In the motor band all agree (0.97 and 0.73).
- **Precision matters.** In bf16 a weak pole's write partly rounds away in the residual: on five test neurons, removed
  against first-order was r 0.05-0.77 in bf16 and 0.83-0.99 in fp32.

**What this means.** The lens and steering agree because both average over contexts. Before L21, what a pole does at one
firing is mostly specific to that context, which no single vector, from a lens or from steering, can carry; the pole's own
other firings predict it little better than the read does, so this is a fact about the model and not the lens. A write
read is the pole's average push. A firing is one context's share of it, and from L28, where the context stops mattering,
the two agree.

**Limits.** 32 random neurons a layer; a 9-position window misses later effects; Pearson r weighs all tokens alike; TF32
makes weak early poles' values lower bounds.

### §5. Prediction and suppression

**Setup** (`checks/side_agreement.py`; no model). For each pole's top firings, the token after
the peak. **Predict:** the share of firings whose next token is in the write read's top 10.
**Suppress:** the same for its bottom 10 (the opposite pole's top 10). Control: a random pole of the
same layer and sign.

| layer | predict (control) | poles past ⅓ | suppress | poles past ⅓ |
|---|---|---|---|---|
| L8 | 0.006 (0.004) | 0.00 | 0.003 | 0.00 |
| L16 | 0.007 (0.005) | 0.00 | 0.005 | 0.00 |
| L22 | 0.013 (0.001) | 0.01 | 0.003 | 0.00 |
| L26 | 0.030 (0.000) | 0.02 | 0.003 | 0.00 |
| L28 | 0.057 (0.000) | 0.05 | 0.003 | 0.00 |
| L30 | 0.061 (0.000) | 0.06 | 0.005 | 0.00 |
| L32 | 0.049 (0.000) | 0.05 | 0.009 | 0.01 |
| L34 | 0.034 (0.000) | 0.03 | 0.036 | 0.04 |
| L35 | 0.030 (0.001) | 0.02 | 0.061 | 0.08 |

![Writes predict the next token late; reads name the firing token early](../figures/10_side_agreement.png)

- **Late poles fire on the token before a word their write promotes:** "is⟦ once⟧" → *again* (L30
  n1034 +), "⟦arist⟧" → *-ocracy* (L28 mlp8868 −). Prediction rises from L20 and peaks at L28-L31, where
  5-6% of poles have more than a third of their top firings followed by a token they promote (control
  under 0.1%).
- **Suppression starts at L32 and overtakes prediction at L34.** This is the pattern Gurnee et al.
  (2024) found in GPT-2 from weight statistics, here measured from activations.
- **Their weight classifier picks the same poles.** Among L24-L35 poles in the top 10% of kurtosis of
  their logit-lens logits, positive skew ("prediction") gives 20% of firings before a promoted token
  (other poles 3%), and negative skew 13% before a bottom-10 token (0.7%).
- **Two signs of one neuron.** Skew flips sign between a neuron's poles, so each high-kurtosis neuron
  has a promoting pole P and a suppressing pole S:

  | layer | P predicts (> ⅓) | S suppresses (> ⅓) | `act_top` P / S |
  |---|---|---|---|
  | L28 | 0.32 | 0.01 | 41 / 16 |
  | L30 | 0.41 | 0.02 | 62 / 23 |
  | L32 | 0.30 | 0.04 | 62 / 31 |
  | L34 | 0.08 | 0.39 | 48 / 54 |
  | L35 | 0.14 | 0.59 | 44 / 68 |

  Through L32 the promoting pole fires harder; from L34 the suppressing one. In SwiGLU, prediction and
  suppression neurons are not two kinds of weights but two signs of one neuron, and a weight-only
  classifier needs the activation statistics to say which a neuron is.

**Limits.** An exact token in a top 10 is strict (" par" against "airs" after "P" is a miss), so these
shares are lower bounds. A bottom-10 token is a directional association, not a measured suppression
after later layers.

### §6. What a write adds beyond what it reads

If MLPs mainly amplified what attention brings them, a neuron's write would point along what it reads. [Matthew
Khoriaty](https://www.lesswrong.com/users/matthew-khoriaty) questioned that, and suggested reading the part of an output
orthogonal to its input.

**Setup** (`checks/write_parts.py`; Qwen3-8B, MPS, fp32). Weights, 512 random neurons a layer: the cosine of a neuron's
write with its gate and up rows, and the top 12 of the R-lens read of the write, orthogonal to the read direction `â ± b̂`
or to the whole gate-up plane (`units.mlp.orthogonal_write`). Census, §3's random picks, 16 neurons a layer at even
layers L4-L34, both poles (511 live poles): the pole's write added at positions 16+ of 16 documents at 1× `act_top`
(§3's protocol), split into the part along `â ± b̂` and the rest; and removing the same parts of real firings (8 top
firings, 8 positions after each). Blind Sonnet ratings of two token lists per pole (same concept, related but distinct,
different, or unclear for lack of a theme), with shuffled pairs mixed in; the second rater judged the
orthogonal-to-read-direction list and the orthogonal-to-plane list for the same poles together. Pairs, keys and ratings
are in `data/summary/write_parts/`.

| layer | `cos(w, up)` | `\|cos(w, gate)\|` | the write's top 12 kept when orthogonalized to the plane: Euclidean / in the metric |
|---|---|---|---|
| L6 | +0.35 | 0.06 | 0.57 / 0.27 |
| L10 | +0.55 | 0.13 | 0.44 / 0.14 |
| L14 | +0.45 | 0.14 | 0.46 / 0.19 |
| L18 | +0.29 | 0.20 | 0.49 / 0.25 |
| L22 | +0.26 | 0.14 | 0.53 / 0.37 |
| L26 | +0.12 | 0.09 | 0.75 / 0.68 |
| L30 | −0.02 | 0.06 | 0.85 / 0.84 |
| L34 | −0.17 | 0.05 | 0.69 / 0.70 |

- **The self-alignment is with `up`.** Through L14 a neuron's write leans on the direction its `up` row carries; the gate
  row's cosine is small. At L18-L22 the two sizes close; by L30 the `up` alignment is gone, and it reverses at the last
  layers. Subtracting only the read direction leaves half of this in, which is why the catalog removes the plane.
  `cos_write_up`, `cos_write_gate` keep it per pole.
- **Effect sizes.** Steering, medians over layer ranges: the orthogonal part's effect is 84-100% of the whole write's, the
  along-read part's 8-34%; `r(whole, orth)` 0.94-1.00. `r(along, orth)` is about 0 at every depth, but any two orthogonal vectors would
  tend to that, and no random-split control was run.
- **Meaning, blind.** Orthogonal part against the pole's own read, per rater, among 240 real poles (same / related /
  different / unclear): rater 1, L4-L20 18/5/5/116, L22-L34 10/24/5/57; rater 2, L4-L20 16/8/18/102, L22-L34 10/22/6/58;
  orthogonal to the plane (rater 2), 18/8/14/104 and 10/21/6/59; shuffled pairs 0/3/6/51 and 0/0/16/44. The move to a
  related concept from L22 replicates; before it the part is as often unrelated as the same concept, and rarely related.
  Removing either part of real firings is too noisy for this: 83% of those lists are unclear.
- **Which kind of related.** Some late pairs are concept shifts (L22 mlp1988 +: faced, confronted → trying, navigating);
  others are collocates of a next word (L30 mlp165 +: dismantle → apart). `L21 mlp1180 −` reads *women* and writes women, wives
  and husbands; with what it reads removed, its write reads parenting, childbirth and family education (育儿, 生育, 家庭教育).
- **In the residual's metric** (§29). The measurements above split the write in the raw basis, removing the parts along
  the gate and up rows themselves. The catalog's `write_orth_*` remove the rows as vectors, `s² ⊙ a` and `s² ⊙ b`
  (`units.mlp.orthogonal_write`): still a write neither row reads, with a different part taken out. The cosines move
  by 0.02 at most, but the rest of the write keeps less of what the whole write's R-lens read names through L22 (the
  last column, over every `+` pole), and the two splits agree from L26. The massive-activation coordinates, where `s²`
  reaches 10⁵× its median, don't cause it: clipping `s²` at its 99th percentile changes the kept share by 0.02 at most.
  In the census, `write_orth_R` passes for 29% of L28-L35's poles (§8; under the whole-model lens, 23% with this split
  and 25% with the Euclidean one). The steering and blind ratings were not rerun with the metric's split.

**How much a pole amplifies** (`parallel`, `orthogonal` in the `firings` table, `pipeline/firings.py`; design.md): the factor a
firing adds along what its neuron reads, and what it adds off that direction, on the same scale. Medians over poles that
aren't quiet, Qwen3-8B by band (sensory, association, workspace, motor): `parallel` +0.13, +0.51, +0.35 and 0.00 (below
zero for 24%, 6%, 17% and 50% of poles), `orthogonal` 1.1-3.0. Association and workspace poles amplify the part they read;
motor poles split evenly, and the last layers suppress it mildly (L28-L35: −0.06, 71% below zero). Gemma 4 by band
(association, workspace, motor): `parallel` +0.06, +0.20, +0.02 (below zero for 36%, 20%, 39%); its `orthogonal`, 12-56,
carries the post-MLP norm's weights and doesn't compare across models. In
high dimension any write sits mostly off a given direction, so the sign and size of `parallel` are the informative part;
no random-direction control was run.

**Reads at the firings.** The same table reads what the residual holds where a pole fires (`before`), the layer's MLP
output there (`mlp`) and the model's prediction (`pred`). Of the top 16 tokens a pole's steering promotes, the share in
each read's top 16 (`checks/firing_reads.py`; controls 0.03 or less), in the motor band: Qwen3-8B `write_R` 0.72,
`mlp_R` 0.20, `before_R` 0.05; Gemma 4 12B 0.66, 0.14, 0.06. A read of the residual after the layer, the sum of `before`
and `mlp`, lands between them (0.09-0.11 at Qwen3-8B's L21-L35), so the table doesn't keep it.

**Limits.** One model; a rater per comparison and many unclear lists, so the counts describe poles legible on both sides.
The read direction is a heuristic, and the lens read of a pole's input at early layers is uninformative for many (§7).

### §7. The input side

Early neurons are best read from what drives them. This section asks which weight-only read names those tokens, at which
depth.

**Setup.**
- **The reads** (`pipeline/reads.py`) of a pole's read direction `c = â ± b̂`: `read_S`, the S-lens to the MLP input, scores
  token `v` by `c · K_L (W_E[v] − mean(W_E))` (which input tokens drive the pole); `read_R`, the R-lens from the MLP input
  (what the residual says when it drives the pole), of the read direction made a vector by the residual's metric (§29);
  each also layer-contrastive (`_z`). Gate and up rows are nearly orthogonal (median cosine 0.00 ± 0.005 at every layer,
  except L2), so each pole has a distinct direction.
- **Exact drivers** (`pipeline/drivers.py`): every kept token at position 24 of 8 real documents (4 web, 2 code, 2 chat),
  followed by the documents' own next 16 tokens; per pole, the 64 tokens with the largest activation at the token, and
  summed over the 16 after. An fp32 rerun through L9 shares 98-99% of a pole's top 20 on average at the token (94-99%
  summed; `checks/drivers_precision.py`); later layers are unchecked.

**Early neurons are token-family detectors.** Exact drivers of random early poles:

| pole | exact drivers |
|---|---|
| L0 mlp1208 − | 阔, 开阔, 开拓, 广阔, 宽阔 ("wide", "open up") |
| L0 mlp11206 − | 出生, 出行, 出入, 出门, 出土 (words starting with 出) |
| L1 mlp7735 + | 少年, 少女, 少量, 少许, 少数 (words with 少) |
| L1 mlp11672 − | 德国, german, Germany, German, Germans |
| L2 mlp6890 + | Whitney, Courtney, Chelsea, Kendall, Shelby, Lindsay |

**The S-lens names them from the weights, through L8.** Share of each read's top 10 among the pole's 20 exact drivers
(control 0.003 or less; `checks/side_agreement.py`):

| layer | `read_S` | `read_S_z` | `read_R` |
|---|---|---|---|
| L0 | 0.32 | 0.34 | 0.013 |
| L1 | 0.11 | 0.10 | 0.001 |
| L4 | 0.11 | 0.13 | 0.005 |
| L7 | 0.03 | 0.02 | 0.011 |
| L8 | 0.06 | 0.07 | 0.042 |
| L9 | 0.02 | 0.03 | 0.037 |
| L12 | 0.004 | 0.004 | 0.044 |
| L16 | 0.002 | 0.002 | 0.028 |
| L20 | 0.011 | 0.013 | 0.036 |
| L24 | 0.032 | 0.050 | 0.073 |
| L29 | 0.009 | 0.026 | 0.081 |
| L35 | 0.002 | 0.008 | 0.027 |

![Which reads name the exact drivers](../figures/11_drivers.png)

- **L0-L4:** `read_S` names exact drivers (32% of its top 10 at L0, 5-12% at L1-L4), and at L0 the peak token of 36% of
  top firings (another pole's read: under 0.1%); the R-lens read of the same direction almost none. At L1-L8 the S-lens
  read names 2-10% of peak tokens, against under 0.5% for the R-lens read (2% at L8).
- **L8 is the crossover:** both reads name drivers (the S-lens 6-7%, the R-lens 4%), and a pole's S-lens, R-lens and write
  reads share the most tokens (0.15-0.32 tokens of their top 10s on average; control 0.002 or less).
- **From L9 the R-lens read names more:** 4% at L9-L12, 6-8% at L22-L30. On the input side too, the R-lens takes over
  where the S-lens stops.
- **L13-L20 shares the fewest tokens with the exact drivers** (2-4% for the R-lens read). The drivers are also at their
  weakest there: the strongest single-token swap reaches a median 11% of a pole's typical firing in the workspace band
  (L9-L20), against 66% in the sensory band, 27% in association and 19% in motor (`checks/driver_reach.py`; Gemma 4: 10% in
  its workspace band, 48% in association, 31% in motor), so a low share in this stretch says little about either.
- **Past L8, raw S-lens reads are swamped by hub tokens** (rare CJK, spam-cluster and code pieces shared by most poles).
  `read_S_z` recovers concepts (L10 mlp9952 +: glaciers, terrain, 公里 "km", Mountains; L30 mlp2310 +, a "green" neuron: 繁殖
  "breeding", Lawn, rooting) but gives up the literal peak token, so both columns are kept.
- **Read and write often name one concept** from the middle on: L8 mlp1931 + reads 圣经 (Bible), 基督教, 信仰 (faith) and
  writes 圣经, 基督徒, Bible; L20 mlp2281 − reads else, 否则 (otherwise) and writes else, otherwise; L32 mlp2407 + reads 斗争
  (struggle), fight and writes fight, fighting, 战斗.

**Early neurons write back what they detect.** `write_S` reads a write through the S-lens to the layer's output: which
input token would put the write there (through the lens's polar factor, §29). It shares 1.73 tokens of 10 with the pole's
exact drivers at L0 (control 0.002), 0.20-0.44 at L1-L4, 0.11-0.27 at L5-L8 and 0.01-0.03 at L11-L18, then 0.10-0.19 again
at L21-L25 (control 0.003; the Euclidean read 0.02-0.04 there). L0 mlp1649 −, which fires on `ain`, writes `ain | ains |
AIN | aine | strain`, where its R-lens write read is `... | ..." | the`. MLP0-MLP8 in effect act as an extended embedding.

**On SiLU's negative lobe a pole reads its up row** (`checks/lobe_reads.py`). At L1-L3, 49-78% of top firings ride SiLU's
negative lobe (the gate below zero; 14% at L4, 2% or less from L5). SiLU is nearly flat there (its floor is −0.28; Gemma
4's GELU has the same shape), so the activation follows `up`, and which way of the gate raises it varies from pole to pole:
`â ± b̂` points the wrong way. For active poles with `neg_lobe` (`acts`) past a half, the rank of a pole's most frequent
firing token in its S-lens read, among the kept tokens (50 is chance), is 16-48 at Qwen3-8B's L0-L4 and 40-61 at Gemma 4's
L0-L10 with `â ± b̂`, 52-84 and 39-60 with its negative, and 71-81 and 63-82 with the up row alone, `∓b̂`, which the
catalog uses (`units.mlp.read_rows`); ordinary poles reach 69-95 and 75-95 with `â ± b̂`. The edges agree (§12): with
`â ± b̂`, an edge's push ranks the upstream neurons' contributions at Spearman −0.27, −0.61 and 0.52 at L1-L3, and with the
up row at 0.80, 0.77 and 0.80 (0.86-0.91 from L4).
- **The reads stay hard to interpret by eye.** In `read_S_z` at Qwen3-8B's L1-L4 a firing token is in the top 64 for 9-19%
  of such poles with the up row (8-17% with `â ± b̂`), against 47-73% for ordinary poles; of 30 random such poles, 1-3 have
  a firing token in their top 16. L0 is the exception (71% with the negative of `â ± b̂`, 20% with the up row).
- **Many are faint shadows of the neuron's other pole,** with the same up row and a shut gate: their `act_top` is a median
  0.24 of the other pole's in Qwen3-8B (0.70 in Gemma 4; 1.05 and 1.03 for ordinary poles), though about a quarter are the
  larger pole. L0 mlp3228 is one: its − pole is a clean 十 neuron (`act_top` 7.9; pushed at that size it raises what follows
  a number, `-year`, `-month`, 月份), and its + pole (0.31) fires on byte fragments sharing 十's bytes, its up row reading
  十. A shadow's label card leaves out its input read.

**Why the S-lens read fades: a token's effect is mostly nonlinear past L0** (`checks/s_linearity.py`; 96 tokens swapped
in at position 16 of 4 documents, MPS, fp32). R² of each predictor against the token's exact footprint on the MLP input,
at its own position and summed over later ones:

| layer | own position: exact linearization in context (true / RelP) | S-lens | embedding | summed: RelP linearization | S-lens |
|---|---|---|---|---|---|
| L0 | 0.86 / 0.86 | 0.63 | 0.51 | 0.56 | 0.50 |
| L1 | 0.30 / 0.33 | 0.20 | 0.08 | 0.30 | 0.28 |
| L5 | 0.12 / 0.15 | 0.09 | 0.03 | 0.07 | 0.06 |
| L15 | 0.07 / 0.17 | 0.10 | 0.01 | 0.02 | 0.02 |

- Even the exact linearization in the token's own context explains 86% of its footprint at L0 but 30% at L1 and 7% at
  L15: swapping a whole token is far outside the regime of local linearizations past L0's MLP (this bounds local
  linearizations, not every possible linear map).
- On the summed footprint, the quantity it estimates, the S-lens does about as well as that per-context linearization:
  averaging over contexts and summing over positions cost little.
- RelP beats the true derivative from L1 (0.17 against 0.07 at L15).
- **But nonlinearity does not explain the fall after L8.** The linear share is flat from L4 to L17 (R² about 0.10), while
  the S-lens read's driver hits peak at L8 and fall by L11. The cause is open (candidates: read-write alignment, the norm
  weight's selectivity, how much context L8 neurons use).

**Limits.** Drivers are measured at one position of 8 contexts. The S-lens footprint averages over contexts, so it reads
a direction on average: on the Qwen3-0.6B prototype a pole's exact top 20 tokens of 6,000 were 70% right at L0, 25% at L1
and about 0% from L5. The negative-lobe reads are tested on the S-lens only.

### §8. What each read names, and which read to use where

`checks/reads_at_firings.py` counts how often each weight-only read names what can be counted around a pole: the token
under each top firing, the token after it, and its exact drivers (§7). These targets are narrow, and a firing is one
context summarized by a token: a pass says a read names that target, a miss doesn't make the read wrong, and the shares
describe the reads at each depth, not single poles. The catalog keeps no per-pole test.

**Setup.** For each of the 884,736 poles, with its 64 top firings and 64 exact drivers:
- `read_S`: the mean layer-contrastive z of the peak tokens, under the read direction's S-lens read;
- `read_R`: of the exact drivers, under its R-lens read;
- `write_R`: of the tokens after the firings, under the write read; `write_S`: of the peak tokens, under the write's S-lens
  read; `write_orth_R`, `write_orth_S`: as the write's, for the write orthogonal to the neuron's gate and up rows (§6);
- p-values against mismatched pairs (another pole of the layer and sign, on this pole's tokens); Benjamini-Hochberg over
  the layer's poles at a 5% false discovery rate; *net of chance* is the share past the mismatched pairs' 99th percentile
  minus their own share;
- token modes: a third of the firings share one peak token, or one next token (`acts`' `cur_mode`, `next_mode`);
  near-silent: `act_top` under 0.05, not scored.

| band | `read_S` | `read_R` | `write_R` | `write_S` | `write_orth_R` | `write_orth_S` | token mode | next-token mode | near-silent |
|---|---|---|---|---|---|---|---|---|---|
| sensory L0-L3 | 0.35 [0.30] | 0.15 [0.14] | 0.00 [0.02] | 0.18 [0.17] | 0.00 [0.01] | 0.14 [0.13] | 0.27 | 0.05 | 0.40 |
| association L4-L8 | 0.25 [0.22] | 0.31 [0.27] | 0.00 [0.03] | 0.10 [0.11] | 0.00 [0.01] | 0.03 [0.05] | 0.25 | 0.05 | 0.02 |
| workspace L9-L20 | 0.01 [0.03] | 0.27 [0.25] | 0.01 [0.04] | 0.01 [0.03] | 0.00 [0.01] | 0.00 [0.01] | 0.09 | 0.04 | 0.00 |
| motor L21-L35 | 0.03 [0.04] | 0.33 [0.28] | 0.24 [0.22] | 0.02 [0.03] | 0.20 [0.19] | 0.00 [0.01] | 0.18 | 0.09 | 0.00 |
| all | 0.09 [0.09] | 0.29 [0.26] | 0.11 [0.11] | 0.04 [0.06] | 0.09 [0.09] | 0.02 [0.03] | 0.17 | 0.06 | 0.05 |

Shares of poles passing at 5% FDR, band means over layers; net of chance in brackets.

![Which reads work at which depth](../figures/03_depth_map.png)

- **Each read names its target at its own depth.** `read_S` passes for 85% of poles at L0 and 23-35% at L1, L3 and L4
  (L2: 9%, since 61% of its poles are near-silent), and almost none at L10-L20. `read_R` names exact drivers for 37-49%
  of poles at L8-L12, 19-29% at L13-L20 and 42-48% at L27-L31 (the read metric and the lens's end both count: §29, §30).
  `write_S` passes for 18% of the sensory band's poles and 10% of association's, nearly always together with `read_S`:
  early neurons write back what they detect (§7). `write_R` passes from L23, most at L28-L29 (34-35% net), and the part
  of a write off what the neuron reads holds nearly as well there: `write_orth_R` passes for 29% of L28-L35's poles,
  against 31% for the whole write (§6).
- **The token after a firing is a narrow target for a write.** A write read that misses it can still predict the pole's
  steering effect, as 95-100% do from L5 (§3), and before L21 a pole's firings don't predict each other (§4).
- **The token under a firing is a narrow target for a read.** An R-lens read reads forward: L30 mlp7004 + fires on ` play`
  and reads *role*, and L30 mlp2003 + fires on ` is` and ` way`, before ` too`, and reads *too*. And the token is rarely what
  drives the firing: the embedding's direct share of an activation is under 0.5% from L7, the rest coming through heads
  and earlier neurons (§12). L16 mlp101 + peaks on ` alone` and commas and reads *group, 团队, 小组*; L31 mlp1492 + fires on
  spaces and commas and reads *用电, 电阻, electric*.
- **Exact drivers are a token-level target too.** They swap one token at one position of 8 documents, and in the workspace
  band the strongest swap reaches a median 11% of a typical firing (§7). A concept carried by the surrounding text has no single
  token to find.

**Signal holds to rank 64** (`checks/rank_depth.py`; nine layers). Per rank, the share of poles whose token at that rank
shows up after a top firing (writes) or at the peak (reads), against a mismatched pole. Ranks 49-64 still run several
times above chance for most reads (L28's write read 22×, L12's `read_R` 9×), at a tenth to a half of a top-8 token's rate.
The exception is the plain write read before L21 (1.0-1.7× at ranks 49-64), hub tokens at every rank; its `_z` read keeps
signal there from L8 (3-5×). Gemma 4's late write reads hold the same way (L36-L40: 25×). The catalog keeps the top 64.

![Read signal by rank](../figures/12_rank_depth.png)

**The reading plans** (`checks/depth_reads.py`, `arch.PLANS`). Token hits are one guide to which read to trust; whether
a read is coherent is another. For each labelled model, 15-16 layers spread over the depth and around its transitions, 8
random firing poles a layer, the eight weight reads shuffled under neutral names: two raters of different lineages
(Claude Opus with Codex, or with Gemini for Qwen3.5-0.8B, 2B, 4B and 9B, Gemma 4 12B IT and OLMo 3 7B Instruct) rated each
list's coherence (0-2) and, for input reads, whether it agrees with the pole's five contexts (0-1). They agreed closely:
Pearson 0.83-0.90 over 1,024 lists a model, the same score for 76-87%, and 0.76 and 69% on Gemma 4 12B IT, whose lists
carry fewer clear themes (§32). A model's reading plan takes the most coherent read at each depth: the S-lens input read
in the first layers, the R-lens input read after, and the R-lens write read everywhere, which also predicts steering
(§3, §19). The label cards show the plan's reads (§13). Qwen3.5's OV neurons, rated the same way, switch lenses
where its MLP neurons do in the 0.8B, 2B and 9B, and three layers earlier in the 4B (§31).
- **Coherent is not the same as matching the contexts.** Gemma 4's R-lens input read rates 1.0-1.9 at L0-L18 but agrees
  with the contexts for 0-38% of poles there. Its themes are each pole's own (another pole of the layer shares under 1% of
  its first 24 tokens): British spellings or Spanish names on poles that fire on punctuation and possessives. A read can
  name what drives a pole through a concept, a style or a script that five firings don't show (§4), so agreement didn't
  decide the plans.
- **The census's weak band reads well.** At Qwen3-8B's L13-L20, where few reads name the exact firing token or drivers
  (above), the R-lens reads rate 1.0-1.9 and the write reads 1.6-1.75, among the most coherent of any depth.
- **Where the census differs, the plans follow coherence.** Through L8, `read_S` names Qwen3-8B's firing token more often
  than `read_R` does, though from L4 the R-lens read is the more coherent list.
- **The S-lens read's reach differs within a family.** In Qwen3.5-9B it leads only at L0 and is level at L2; from L4 it
  rates 0.00-0.50 against `read_R`'s 0.50-2.00. In the 4B, pruned from the 9B (§20), it leads or is level through L7.

**The depth bands** (`arch.depth_bands`, `data/summary/depth.json`). The plans' edges cut each model into the bands
every summary, label check and the site use. *Sensory*: the input read is the S-lens's. *Association*: the R-lens's,
which often names an associated concept. *Workspace*: the R-lens's, without that line. *Motor*: from where writes often
name the next word, Qwen3-8B's L21 (its writes name the next token from about L23, above) at the same relative depth in
the other sizes, Gemma 4's L33 (§15) in both its models, where the IT's steering also turns, and Qwen3.5-0.8B's and 2B's
L14, Qwen3.5-4B's L20, Qwen3.5-9B's L19 and OLMo 3 7B Instruct's L19, each the first layer where `write_R` names what follows the firings for over 10% of
firing poles. Motor holds where it starts first, and a base model takes its post-trained model's bands, except Gemma 4
12B's, whose neurons aren't its IT's (§32):

| model | sensory | association | workspace | motor |
|---|---|---|---|---|
| Qwen3-0.6B | L0-L5 | L6-L8 | L9-L15 | L16-L27 |
| Qwen3-1.7B | L0-L9 | L10-L15 | | L16-L27 |
| Qwen3-4B | L0-L5 (`read_S_z`) | L6-L8 | L9-L20 | L21-L35 |
| Qwen3-8B | L0-L3 | L4-L8 | L9-L20 | L21-L35 |
| Qwen3-14B | L0-L8 | L9-L11 | L12-L22 | L23-L39 |
| Gemma 4 12B | | L0-L19 | L20-L32 | L33-L47 |
| Gemma 4 12B IT | L0-L10 | L11-L30 | L31-L32 | L33-L47 |
| Qwen3.5-0.8B | L0-L8 | L9-L13 | | L14-L23 |
| Qwen3.5-2B | L0-L4 | L5-L11 | L12-L13 | L14-L23 |
| Qwen3.5-4B | L0-L7 | L8-L19 | | L20-L31 |
| Qwen3.5-9B | L0-L2 | L3-L18 | | L19-L31 |
| OLMo 3 7B Instruct | L0-L10 | L11-L18 | | L19-L31 |

For a single Qwen3-8B pole, weigh the sides together: the S-lens input read and `write_S` through L8, the R-lens input
read from L4 (`read_S_z` as a concept view), exact drivers and top contexts beside them at L13-L20, and the R-lens write
read for steering from about L4, the next token from about L23 and suppression from L32 (§5). Say which side a description
rests on.

**Limits.** The tests are token-level, so a read of a concept that shows in no single token scores low. Exact drivers come
from one position of 8 documents. Each pole must clear the FDR on its own evidence; net shares count weak cases in
aggregate. A third of firings is a chosen threshold. Only the plans' input edges were rated, each to within a rated layer
or two, by two raters on 8 poles a layer: a qualitative check, not a measurement of every pole. Ratings and keys are in
`data/summary/depth_reads/`.

## Open questions

- Why the S-lens read of input directions falls after L8, when the linear share of a token's effect is flat from L4 to
  L17 (§7).
- Whether the firing-averaged RelP direction (the gate's and `up`'s weights set by each firing's activation) improves on
  the up row at L1-L3 (§7).
