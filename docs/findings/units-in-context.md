# Units in context

One of the [findings](README.md), whose index lists every section by number and defines the terms used here.

Neurons that act through the residual's geometry rather than its vocabulary (§9), attention heads read as neurons are
(§10, §11), and what feeds a unit when it fires (§12).

### §9. Attention sinks, the output's temperature and entropy neurons

The largest activations in the model all act through two residual dimensions that the output ignores.

**Setup.** `checks/entropy_neurons.py` (ablations on 16,128 positions of 128 web, code and chat
documents; MPS), `checks/sinks.py` (128 documents with 65 distinct first tokens; position 0 sees only
its own token, so its values count each first token once) and `checks/external_crosscheck.py --sink`.

**Two dimensions set the output's temperature.** The final norm's weight is about 1e-4 on residual
dimensions 1838 and 2276 (median 2.0 elsewhere), so writes there move no logit directly. But they hold
64% of the final residual's squared norm at the median position, so they set the norm the final RMSNorm
divides by: the final RMS is 24.2 at the median and would be 14.6 without them. Writing to them
rescales every logit.

**The attention sink at position 0.** Three L6 neurons (n5723 +, n8518 −, n422 +) fire at up to 10,752
at the first position and write 95-96% of their squared norm onto dimension 2276, raising the
residual's norm from 44 to 12,091 (the three Muyu He reported, here with their poles). Later
layers' heads attend to that position by default. The trigger is layer 0's MLP output at position 0:

| at position 0 | L6 n5723 | first tokens with a sink | attention on position 0 at L9 / L21 / L33 | loss on token 2 / tokens 3+ |
|---|---|---|---|---|
| clean | 5,664 | 100% | 0.63 / 0.49 / 0.77 | 2.95 / 2.40 |
| L0's MLP zeroed | 39 | 38% | 0.03 / 0.04 / 0.03 | 8.02 / 2.74 |
| L0's MLP given the same token's output at position 1 | 262 | 17% | 0.54 / 0.42 / 0.66 | 6.05 / 2.56 |
| L0-L5's MLPs zeroed | 0 | 0% | 0.01 / 0.00 / 0.00 | 8.80 / 3.06 |
| L0's top 300 neurons (by attribution) zeroed | 4,016 | 95% | 0.61 / 0.48 / 0.75 | 3.23 / 2.43 |
| control: L0's MLP zeroed at position 5 | 5,664 | 100% | 0.62 / 0.49 / 0.76 | 2.95 / 2.43 |

- **Without L0's MLP at position 0 the sink mostly fails** and attention to position 0 collapses.
- **It is the MLP's response to being first,** not a few neurons: L0's top 300 neurons removed, the sink
  still forms for 95% of first tokens.
- **A smaller sink suffices:** halving it (zeroing L5) leaves the attention unchanged.

**A second sink on the year after a date.** Three L16 neurons (n2271 +, n1875 +, n1756 +; up to 5,984)
write 96-99% onto the same dimension at the first digit of a year ("Tuesday, May 7, ⟦2⟧013"), which
carries about 15,000 there by L20. The same massive activation appears on `__` in `from __future__`
and on position 1 of code files. Pooled over these 22 positions, later tokens attend to them from L9
as much as to position 0 (0.34 against 0.35 at L9; 0.48 against 0.38 at L30). Four L34 poles (n6620 +,
n3471 +, n8468 +, n3508 +) clear the activation before the output: at 11 year-digit and `__`
positions, n6620 + cuts the final RMS by 68%, lowers the output's entropy by 9.7 nats and the loss by
19.0; without them the output there is close to uniform. Massive activations fading in the last layers
matches Sun et al. (2024). Position 0's sink is halved by L34-L35, not cleared; the final norm divides
it away.

**Entropy neurons.** Stolfo et al. (2024) found last-layer neurons that act through the final norm's
scale. Freezing the scale at its clean value separates that path from the direct one.
- **L35 n9510 + raises entropy where the next token is hard to guess.** It is always on (median 268)
  and fires hard at 3.5% of positions: hashes, IDs and version numbers ("jsessionid=⟦0⟧000"). There
  it raises the final RMS by 9% and the entropy by 0.19 nats, though its direct effect alone would
  lower it by 0.21; it lowers the loss by 0.07 (the hedge pays).
- **L35 n9346 + does the opposite** on near-determined continuations ("Esch⟦ich⟧ia",
  `codecs⟦.char⟧map`): the largest L35 write (98% in the null space) cuts the final RMS by 31% and
  entropy by 1.58 nats, all through the scale (frozen: −0.02).
- **At L32-L33 no candidate acts mainly through the scale** (8 per layer by null-space write at typical
  activation, against 8 random).

**For the catalog.** These poles' lens reads are uninformative: the lenses keep only a direction, and
the readout ignores the two dimensions where these poles act. Their descriptions rest on activations
and on this measurement; `null_share` flags them only together with the activation scale.

**Limits.** 16,128 positions, and the second sink's clearing rests on 11 positions. Poles are ablated
one at a time, though the four L34 poles fire together. The sink share uses a cutoff (|dim 2276| over
2,000 after L6; clean, about 12,000), and under the position-1 swap four first tokens land within 15% of
it, among them the chat template's `<|im_start|>`, which crosses it with the batch size and the device; the table counts
distinct first tokens, each once, and `checks/sinks.py` lists the four.

### §10. Attention heads: circuits read token by token

A head moves information between positions: its QK circuit decides which earlier position it reads,
its OV circuit what it writes from there. Both can be read from the weights over the whole vocabulary,
one token at a time.

**Patterns** (`06_activations.py`, eager attention). Sink, previous-token and self attention from
queries at 16+; induction and duplicate-token scores from 64 sequences of 64 random kept tokens said
twice. Qwen3-8B copies such a sequence almost perfectly (13.55 nats a token on the first copy, 0.09 on
the second). It has 33 induction heads (score past 0.3; strongest L13h13 0.99, L22h23 0.97), 33
duplicate-token heads, mostly early (L1h31, L1h28, seven in L3), 4 previous-token heads (L0h1, L1h4,
L19h20, L12h0) and 16 sink heads (past 0.9; none before L7). Removing one head at a time
(`checks/head_patterns.py`) costs the second copy at most 0.07 nats (L1h28): copying is spread over
many heads, as is usual in large models. Duplicate-token heads cost as much as induction heads but copy
almost nothing; they likely write a marker that the token was seen.

**Where to read a head.** A head reads layer `L − 1`'s output and writes into layer `L`'s MLP input,
so its token map is read between those points. A token at its input can be its S-lens footprint (the
position holds token `v`) or its R-lens direction (the position says `v`); its output can be read with
the R-lens (the write makes the model say `u`) or the S-lens (the residual looks as if `u` were there).
`checks/head_lens_sides.py` tests the four brackets at each head's 64 top firings (61,774 firings from
L1): how well a target token's weight-only copy score predicts its rank in the head's actual output,
own head minus another head of the layer. The target is the attended token for an S-lens input, and
the token after the attended position for an R-lens input:

| band | S→R | S→S | R→R | R→S |
|---|---|---|---|---|
| sensory L1-L3 | +0.26 | +0.49 | +0.03 | +0.07 |
| association L4-L8 | +0.45 | +0.39 | +0.03 | +0.11 |
| workspace L9-L20 | +0.24 | +0.18 | +0.04 | +0.05 |
| motor L21-L35 | +0.74 | +0.14 | +0.30 | +0.11 |
| all | +0.52 | +0.23 | +0.13 | +0.09 |

![Which lens on each side of a head](../figures/13_head_lens_sides.png)

- **The input side is the S-lens, for both circuits.** An S input beats an R input with the same
  output lens in every band, on this test and on whole predicted columns (within the motor band, the
  copy test at L28-L35 with an S-lens output, which the catalog doesn't use there, is the exception); on the QK side
  too, the S-lens key read agrees with the attention keys receive (+0.18, control +0.07) better than
  the R-lens's (+0.05, control +0.01; `checks/head_qk.py`, over every 16th document). A head reads
  what a position holds, not what it is about to say. On the QK side this was tested on keys; a late
  head's query can read what its own position is about to say (cross-lens self-match, below).
- **The output side is the S-lens early and the R-lens late,** as for neuron writes: S→S leads in the sensory band, S→R
  from the association band on, narrowly in the workspace band (where S→S predicts whole columns better) and by far in
  motor. Induction heads favour S→R, duplicate-token heads S→S.
- A coarser test agrees: of the four brackets' copying scores, only S→R tracked single-head
  ablation better than the raw score (Spearman +0.22, +0.08 over raw, 95% interval +0.03 to +0.12;
  `checks/head_circuits.py`).
- The catalog reads keys and values with the S-lens; OV as `ov_R` (S→R, trusted from L9) and `ov_S` (S→S, trusted
  through L8 and a second view through L20); QK as `qk_S` (the mean query), and its diagonal twice: with the S-lens
  query, `qk_self_S` (a position holding `v` seeks `v`: duplicate-token heads, through L20), and with the R-lens query,
  `qk_self_R` (a position about to say `v` seeks `v`: late heads, L28-L35 clearly, L21-L27 mixed; below). Both are kept at
  every layer; the bands are a prior.

**What each head copies** (`ov_R`, `ov_S` in `heads/reads`): each token's z in its own column of the
OV map, that is, where `v` ranks in what the head writes when it reads `v`. At each firing this
weight-only read predicts where the attended token ranks in the head's actual output (Spearman +0.52
over firings; the same token under another head, 0.00), from +0.27 in the workspace band to +0.72 in motor
(`checks/head_census.py`). The S-lens input is what helps: against the same logit-lens read of the
output, an S-lens input scores +0.50 and the raw embedding +0.41. Examples:
- **Classes, across languages:** L26h31 copies quantities (` weight | 体重 | strength | temperature`);
  reading ` population` it writes `人口 | population | statistics`.
- **Pronouns by gender:** L20h17, reading ` herself`, writes ` herself | 她 | she` and suppresses
  ` himself | 他自己 | his`, and the reverse for ` himself`. L6h21 copies *you*.
- **Copy and copy suppression:** L34h1 copies surnames (` Heller | Crosby | Gallagher`); L32h9, a
  copy-suppression head (McDougall et al. 2023), suppresses the same ones.
- **Class suppressors, late:** L32h1 suppresses ` fluid | traffic | bridge | fuel`; L30h10 ` region |
  period | moment`. L19h7 and L10h21 suppress British spellings; reading `Whilst`, L19h7 writes
  American ones.
- **A class the single score misses:** L30h25 scores −0.10 as a copier, yet copies one class at z up to
  31 (`原始 | raw | formal | traditional | native`).
- Induction heads copy nearly everything (L22h23 and L24h22: median z +3.0 and +3.6); duplicate-token
  heads almost nothing.

**What each head attends to** (`qk_S`, `qk_self_S`): each key token's z under the head's mean query,
with the q/k norms' derivative and RoPE averaged over the head's own offsets.
- **Self-match finds duplicate-token heads from the weights** (`qk_self_S`, AUROC 0.96): as queries they
  favour a token's own surface form (L1h28 reading ` Paris` favours ` Paris | Paris | Parse`).
- **Attends-to agrees with the attention tokens receive in context early and late** (`qk_ctx_rho`,
  over tokens seen 10+ times as keys; `checks/head_qk.py`, every 16th document): Spearman over tokens +0.25 in the
  sensory band (control +0.09), +0.13 in workspace (+0.08), +0.20 in motor (+0.05); best at L0 (+0.42: L0h27 attends to
  the starts of code and documents, L0h0 to Chinese and Japanese function words). The S-lens beats raw embeddings wherever
  either reads anything.
- **Late heads attend to what they copy:** at L28-L35, 23% of heads attend mostly to tokens high in
  their own copy read (control 7%; `checks/head_census.py`), and class suppressors to the class they suppress (L31h23 attends to
  ` Combination | Equality` and suppresses ` alternative | balance | combination`). Mid-network, where a
  head looks says little about what it writes.
- **Cross-lens self-match finds the late heads that look up what is about to be said**
  (`qk_self_R`; `checks/head_seek.py`). With an R-lens query (the position says `v`) against S-lens keys (the
  position holds `v`), QK's diagonal asks whether a head seeks earlier copies of the token its query
  position predicts: the QK half of copy suppression (McDougall et al. 2023). A token's R and S
  directions are nearly orthogonal (median cosine 0.02-0.08), so this is not `qk_self_S` again. In
  context (2,000 documents), a head's *seeking* is its attention per key to earlier copies (two or
  more back, induction matches left out) of the R-lens top-1 at its input, relative to uniform, minus
  that to copies of a random earlier token. In the motor band the weight read's per-head median tracks it at
  Spearman +0.47 across heads (another head's read +0.09, `qk_self_S` −0.08), +0.43 with the model's final top-1 as the
  target, and +0.54 at L28-L35 alone; less in the workspace band (+0.29), where the R-lens on both sides does better
  (+0.60). The query is the R-lens row made a vector by the residual's metric (§29); at L28-L35 a Euclidean query scores
  +0.62.
  - Of the 20% of the motor band's heads that seek most, 17 lower the target's logit (direct effect, against a
    random earlier token's): copy suppression in context, among them L33h21, L32h9, L27h7, L29h16 and
    L31h30 (the list is in `data/summary/head_seek_qwen3-8b.log`). The weight read finds them at
    AUROC 0.91 (`qk_self_S` 0.41); a negative OV copy score does as well (0.91). Within about half of
    them the tokens sought most are the ones suppressed most (per-token Spearman with `ov_R` −0.19 at
    the median, −0.66 for L27h7).
    QK says what a head looks up and OV what it does with it: the read also finds the 79 that seek and
    boost (0.67).
  - Early the test is empty: at L3's input the R-lens top-1 is ` the` at 78% of positions (8 distinct
    tokens), so early heads' large "seeking" is attention to function words.
- **Query reads past L1 are noise with an S-lens query:** L20h17 favours nearly the same keys whether its
  query is ` she` or ` he`.

**Limits.** The OV read assumes the head reads one token's footprint; in context a head mixes several
positions. Reads are scale-free. The S-lens footprint is a context-averaged stand-in (§7). The QK read
is first-order: attention that depends on the query's context or on position alone (previous-token,
induction) is not read.

### §11. Attention heads: what their reads name

**Setup** (`checks/reads_at_firings.py`). Each head's weight-only reads are scored at its 64 top firings
(largest output norm, one per document) against the layer's other heads on the same firings; BH over
all 1,152 heads at 5%, as shares of each band's heads (no per-head test is kept). `ov_R`: the attended token's column promotes the next token; `ov_copy`: the head
promotes what it attends to; `ov_S`, `qk_S`: the attended token scores high in the head's own read. Token mode: a third of
firings sharing a query or attended token. Pattern: previous-token or self attention past 0.5, or an induction or
duplicate-token score past 0.3 (§10).

| band | `ov_R` | `ov_copy` | `ov_S` | `qk_S` | token mode: query / attended | pattern |
|---|---|---|---|---|---|---|
| sensory L0-L3 | 0.00 | 0.01 | 0.00 | 0.00 | 0.32 / 0.52 | 0.16 |
| association L4-L8 | 0.01 | 0.01 | 0.00 | 0.00 | 0.13 / 0.30 | 0.05 |
| workspace L9-L20 | 0.01 | 0.01 | 0.00 | 0.01 | 0.06 / 0.09 | 0.08 |
| motor L21-L35 | 0.16 | 0.09 | 0.00 | 0.05 | 0.19 / 0.19 | 0.05 |
| all | 0.07 | 0.05 | 0.00 | 0.02 | 0.15 / 0.21 | 0.07 |

![What each head's reads name](../figures/14_head_census.png)

- **Late heads write the next token:** `ov_R` holds for 16% of the motor band's heads, 26% at L28-L35 and 53% at L33. Read
  from their actual outputs in context, 55% of the motor band's heads promote the token that follows their
  strongest firings, and 42% the token they attend to, against 4-7% and 12-19% in the earlier bands
  (`heads/acts`' `out_R_z`; `checks/head_census.py`).
- **The S-side reads never separate a head from its layer.** S→S copying is common to nearly every
  head (`ov_S_copy` medians +0.31 to +0.68 by band), and the mean query's favourite keys are
  shared too. They stay useful as reads of what heads do (§10), not as evidence that a firing is this
  head's.

**Limits.** The tests compare a head with its own layer, so a property shared by a layer's heads never
passes: the right null for "this head", the wrong one for "these heads". Firings are the top 64 by
output norm, one per document, which favours heads with large outputs; sink heads fire where they leave
the sink.

### §12. What feeds a unit: edges and sources

What feeds a neuron? The residual stream is a sum: what a neuron writes reaches every later layer's MLP
input unchanged, so the direct path from one pole to a later one is a number from the weights. This
section builds those edges for Qwen3-8B and asks how much of what drives a pole when it fires they name.

**Setup.**
- **Edges** (`16_edges.py`; weights only, fp32, minutes). For a pole A of layer L and a pole B of a later layer M: `cos`,
  the cosine of A's write `±W_down[:, n]` with B's read direction (`â ± b̂`, or the up row for a negative-lobe pole, §7) in
  the residual's metric at B's MLP input (§29), and `push = cos · act_top_A · ‖w_A‖ / rms_M`, how far one of A's top firings moves B's normalized MLP
  input along B's read direction (`rms_M`: the median RMS of the residual entering layer M's MLP over
  64 documents, 0.1 at L0, 1.0 at L12, 6.6 at L28 and 26 at L35). Each pole keeps its 64 strongest
  in-edges (from earlier poles) and out-edges (to later ones) by |push| among those with
  |cos| ≥ 5/√d = 0.078, which random directions reach about once in 1.7 million (the `edges` table).
- **In context** (`checks/edges_in_context.py`; H100, fp32). §3's 32 random neurons a layer
  at L1-L35, both poles, at their first 5 top firings (2,228 poles). At a firing, B's MLP input is the
  normalized sum of the embedding, every head's write at layers up to M and every neuron's below M.
  Holding the norm's scale and SiLU's ratio `silu(g)/g` (RelP's rules), the half rule splits B's
  activation exactly over these sources (largest error 4·10⁻⁵).

**The wiring is real.** Against the layer before alone, the median pole's strongest |cos| is 0.12
(0.10-0.15 across depth), against 0.063 for the same writes under a random rotation. 92% of poles have an
in-edge above the floor (L0's have none to have), half of them strongest from the layer before. A
concept pole is wired from its concept: L14 n1561 + (animals, pets, livestock) has in-edges from L12
n7934 − (dogs, pets, veterinary), L9 n11117 + (pet words), L11 n9841 − (animals, birds, bees) and L10
n10730 + (animal and rodent nouns).

Shares of the activation at the pole's top firings (medians over poles of each pole's mean):

| band | heads | neurons | top 64 neuron poles | firing among them | the 64 in-edges | 64 random poles | in-edge sources firing | recall (control) | ρ |
|---|---|---|---|---|---|---|---|---|---|
| sensory L1-L3 | 0.27 | 0.71 | 0.82 | 0.37 | 0.06 | 0.00 | 0.02 | 0.08 (0.03) | 0.79 |
| association L4-L8 | 0.36 | 0.63 | 0.81 | 0.42 | 0.05 | 0.00 | 0.03 | 0.06 (0.00) | 0.90 |
| workspace L9-L20 | 0.40 | 0.60 | 1.07 | 0.52 | 0.10 | 0.00 | 0.03 | 0.07 (0.00) | 0.88 |
| motor L21-L35 | 0.27 | 0.73 | 0.76 | 0.61 | 0.09 | 0.00 | 0.06 | 0.06 (0.00) | 0.87 |

*Firing*: at `act_top / 4` or more in its pole (the `acts` tables' rate threshold). *Recall*: the share
of the 64 largest |contributions| that are in-edges (control: another pole's in-edges). *ρ*: Spearman
over every upstream neuron, in the pole it is in, between its push and its contribution.

- **A pole's direct input is concentrated.** The 64 upstream neuron poles that contribute most sum to 76-107% of its
  activation (signed: past 100%, the rest cancels), and 37-61% of them are firing there themselves. Heads carry a quarter to
  two fifths by band (half at L13-L20); the embedding 2% at most (at L1), under 0.5% from L7. Over every pole's first 5
  firings (the `sources` table) heads carry a median 27-43% by band.
- **The edges get the direction right, not the traffic.** An edge's push ranks every upstream neuron's
  contribution at Spearman 0.87-0.90 from L4 (0.79 at L1-L3): the weights say what each would do. But the in-edges are 6-8%
  of the 64 largest contributors and carry 5-10% of the activation, because their sources fire at only 2-6% of the pole's
  top firings. What drives a pole is which units fire with it, which no list from
  the weights can know (the same gap as between global weights and attribution graphs over transcoder
  features; Ameisen et al. 2025).
- **In context the sources read as one concept.** `explain 14 1561 +` gives the animal pole's sources
  at its five top firings: L12 n7934 − (11%), then animal, veterinary, pet and young-animal poles from
  L4-L13 (L12 n7182 −, L11 n2301 −, L13 n12072 +, L10 n11987 +, L4 n12138 + "vet", L10 n4140 − cats),
  topical copy heads (L12h18, L14h7, L14h6: +11.5%) and two heads that suppress topical nouns (L14h5,
  L12h8: −9%). Three of its ten largest neuron sources are among its 16 strongest in-edges (L12 n7934 −,
  L12 n7182 −, L11 n2301 −).
- **Early poles read their up row.** At L1-L3 most top firings ride SiLU's negative lobe, where `â ± b̂` points the wrong
  way (§7): with it, ρ is −0.27, −0.61 and 0.52 there; with the up row for those poles, 0.80, 0.77 and 0.80.
- **Early hubs.** A few L0-L1 neurons sit in most early in-lists: the 1% most-listed sources hold 59% of
  the in-list entries at L0-L8 (8-18% later), and L0 n11466 − (甩, "fling") is in 26% of L1-L8 poles'
  lists. Shared lists show as recall's control at L1-L2 (0.04-0.05).
- **Driven by differs from wired to and fires with** (every pole, its top 16 of each at its first 5 firings;
  `checks/relations.py`). A pole's top 16 driven-by sources are a median of 31-38% in its top 16 in-edges or fires-with
  lists (6-13% and 19-25% taken alone; another pole's lists 0): 62-69% of its largest contributors are in neither,
  because a source's contribution is its activation times its wiring, and the top of the product is not the top of either
  factor. Contributions are diffuse: in a 160-pole probe the top 16 carried only 1-5% of the summed absolute contribution.

**Into a head** (`17_firings.py --parts heads`, the `heads/sources` table; H100). A head's firing reduces to a read of the
residual entering its layer through each input (design.md): the value at the positions it attends to, and the query and
keys through the score margin between its most attended key and the mean of them (equal to the log-probability margin to
5·10⁻⁶). Every head's first 5 top firings (5,760 in Qwen3-8B, 3,840 in Gemma 4); the shares sum to 1 within 1.3·10⁻³.
Medians over a band's layers, share of neurons / earlier heads:

| band | value | query | key |
|---|---|---|---|
| Qwen3-8B sensory L1-L3 | 0.92 / 0.06 | 0.65 / 0.32 | 0.87 / 0.12 |
| association L4-L8 | 0.89 / 0.11 | 0.63 / 0.37 | 0.78 / 0.22 |
| workspace L9-L20 | 0.90 / 0.10 | 0.66 / 0.33 | 0.84 / 0.16 |
| motor L21-L35 | 0.86 / 0.14 | 0.56 / 0.44 | 0.78 / 0.22 |
| Gemma 4 association L1-L19 | 0.87 / 0.11 | 0.71 / 0.28 | 0.85 / 0.15 |
| workspace L20-L32 | 0.85 / 0.15 | 0.67 / 0.33 | 0.84 / 0.16 |
| motor L33-L47 | 0.84 / 0.16 | 0.66 / 0.34 | 0.76 / 0.24 |

What a head copies and what it can be found by come mostly from neurons; what it looks for takes a third to a half from
earlier heads, which suggests composition between heads runs mainly through the query (Q-composition, Elhage et al. 2021,
here measured at firings). There is no signed weight edge into a head: two heads meet through a matrix, not a dot product.

**Gemma 4** has the same split (the in-context sample, 3,008 poles): heads carry 15-25% of the activation by band, neurons
75-85%, and an edge's push ranks every upstream neuron at ρ 0.90-0.92. Over every pole's first 5 firings, heads carry a
median 15-25%. In its workspace and motor bands its edges behave as Qwen3-8B's: the in-edges are 4-8% of the 64 largest
contributors and carry 8-9% of the activation, their sources firing at 4-6% of the pole's firings (random sources 1%), and a
pole's top 16 driven-by sources are 13-19% in its top 16 in-edges, 25-31% in either list. In its association band they
name few (2% of the largest, 1.5% of the activation; 6% of the driven-by, 13% in either list), and at L1-L11 almost none
(0.6% of the activation). A pole's largest |cos| with the layer before's
writes is a median 0.08-0.15, against 0.066 for the same writes rotated at random, and the 1% most-listed sources hold
12-28% of the entries. Taken in the raw basis these were 0.002-0.018 and 52-66%, and the in-edges carried none of the
activation: the cosine that admits an edge pairs a write with a read row, which the raw basis weighs by each coordinate's
units, so it let through a few hub neurons and dropped the rest (§29).

**What this means.** The edges are the model's wiring: what a pole's firing would do to each later pole,
the counterpart of a write read (§3), and like it an average that leaves the context out (§4). Which
units drive a pole when it fires is the context's: a list of what feeds a pole needs activations, its
sources at its top firings, which `explain` gives one pole at a time.

**Limits.** Direct paths at one position: what heads carry between positions, and paths through other units, are not
edges. `push` holds each source at its typical top firing, and Gemma 4's `edges` take each write at its norm's typical
scale. 32 random neurons a layer, 5 firings each.

## Open questions

- What duplicate-token heads write (§10).
- Weight edges for heads (OV writes into neurons, neurons into QK); heads are covered in context (`heads/sources`, §12).
