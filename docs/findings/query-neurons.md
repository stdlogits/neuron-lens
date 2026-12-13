# Query neurons

One of the [findings](README.md), whose index lists every section by number and defines the terms used here.

What a Gated DeltaNet's key and query channels are, taken as units (§34).

### §34. A Gated DeltaNet's key and query channels are units

**The unit** (design.md, "The units"). A Gated DeltaNet layer keeps a memory per key head, one row, a *slot*, per key
channel. At each token the key's channel `c` writes slot `c` with the write strength `β`, and the query's channel `c`
reads it back. Rotating `q̂` and `k̂` together by any orthogonal map leaves every write and read unchanged, since the
delta rule meets keys and queries only through their inner products. But each channel passes its own short convolution
and SiLU before its head's L2 norm, and a rotation doesn't commute with those, so the channels are a basis the model
could use. A *query neuron* is one (key head, channel) pair, `n = h · d_k + c`, named `q` as attention neurons are named
`a`: L7 q440 + is channel 440 of layer 7's key heads, on its `+` pole. Its key side is `β̄ k̂_c`, its query side `q̂_c`
times the size of what it reads from the slot. Whether the model uses this basis is measured three ways: how
concentrated keys, queries and reads are in it, how legible its units are to blind raters against rotated units, and how
well the lenses read its rows.

**Concentration** (`checks/query_census.py`; 192 DCLM activation documents of 512 tokens; Olmicro-275M-base,
Olmicro-2.7B-base and Qwen3.5-2B). Per DeltaNet layer: each side's participation ratio over the head's `d_k` channels,
native and after a random rotation of the key space; the readout's participation ratio over query neurons per position
and head (the readout splits exactly over them, below); and how the convolution types each side by lag. A side is
*alive* where it carries 10% or more of its head at 0.5% of positions or more. Ranges over each model's DeltaNet layers:

| | Olmicro-275M | Olmicro-2.7B | Qwen3.5-2B |
|---|---|---|---|
| participation ratio of `k̂` over `d_k`, native / rotated | 10.7-14.4 / 43-44 | 5.1-15.8 / 43-45 | 5.8-13.6 / 42-45 |
| participation ratio of `q̂` | 4.0-8.8 / 43-45 | 4.3-10.7 / 43-45 | 1.2-9.4 / 43-46 |
| readout's participation ratio over query neurons, native / rotated | 4.8-13.1 / 27-34 | 3.8-10.2 / 21-32 | 3.4-11.7 / 20-32 |
| the top query neuron's share of a readout | .19-.40 | .23-.45 | .20-.46 |
| alive as key / query / both | 16-24% / 14-33% / 5-8% | 8-17% / 13-41% / 4-9% | 9-23% / 13-32% / 3-10% |
| the top tenth of query neurons' share of strong writes / reads | .82-.89 / .85-.90 | .93-.96 / .85-.92 | .87-.97 / .91-.93 |
| queries mostly at lag 0; keys mostly at lag 1 | 54-96%; 50-75% | 44-97%; 39-81% | 64-97%; 45-84% |

- **Keys, queries and reads sit on the channels.** A rotation spreads a key over 42-45 of its 128 channels; natively it
  sits on 5-16, a query on 1-11, and a position's readout on 3-13 query neurons, against 20-34 rotated. The two families
  agree.
- **Sparse in two ways.** A position uses a few query neurons, and a layer uses few of its own: a tenth of them carry
  82-97% of the strong writes and reads.
- **The convolution types the two sides.** Queries mostly read their own token, keys mostly the one before: the slot
  holds the previous token's class, read at the current one. Their tuning curves (each side's mean activation by the
  token at its lag) correlate above .3 in 3-41% of query neurons, against 0-7% for a query with another channel's key.
- **Olmicro's `β` overshoots 1** at some layers (2.7B L0: mean 1.12, above 1 at 59% of positions and heads), so a write
  there partly reflects the slot's old content rather than replacing it. The units read the same either way.

**Legibility, blind against rotated units** (`checks/query_blind.py`; 192 documents; 8 spread DeltaNet layers each of
Olmicro-2.7B-base and Olmicro-275M-base). At each layer, 6 query neurons drawn uniformly over (key head, channel) and 6
rotated units: the direction `b = R_h[c]` in the same key head's space, `R_h` a seeded random rotation, with key side
`b · k̂`, query side `b · q̂`, slot `bᵀS` and readout part `(b · q̂)(bᵀS) ⊙ gate / rms`. Since rotating both sides leaves the
readout unchanged, the rotated units are the null. Each card shows, computed the same way for both kinds, both sides'
top firings (strengths relative to the top one) with the slot's writer at each read, tuning curves at the lag that
explains the most variance (so the convolution's taps don't give a native unit away), S and R reads of `b`'s combination
of the projection rows, and what a read retrieves. Cards hide the head, channel and taps, carry a random id and are
shuffled, 192 in all. Four raters, two Gemini and two Claude models, see 16 cards a batch, are not told that half are
controls, and rate writes, reads and overall from 1 (no pattern) to 5 (crisp).

| rater | native overall | rotated overall | ≥ 4, native / rotated | AUC [95%] |
|---|---|---|---|---|
| Gemini (neon) | 2.85 | 2.12 | 30% / 6% | .68 [.60, .75] |
| Gemini (hydrogen) | 2.40 | 1.76 | 17% / 2% | .65 [.58, .72] |
| Claude Opus | 2.68 | 2.23 | 17% / 3% | .64 [.56, .72] |
| Claude Sonnet | 2.61 | 2.33 | 16% / 5% | .60 [.52, .67] |
| pooled (mean of four) | 2.64 | 2.11 | 11% / 1% | .67 [.60, .75] |

AUC is the chance a random native unit outrates a random rotated one, ties counted half, with a bootstrap over cards.

- **The basis carries meaning, not just statistics.** Every rater prefers native units, in both models (pooled AUC .64
  for the 2.7B, .71 for the 275M), and natives lead at 14 of the 16 layers. Raters agree at Spearman .51-.78. Writes
  separate more than reads (2.99 against 2.49, native against rotated, for writes; 2.79 against 2.36 for reads).
- **Clean query neurons are a minority.** Three or four raters give 4 or more to 14% of native units and 2% of rotated
  ones (two or more raters: 21% and 4%). The native median is 2.75, the rotated 2.0.
- **The clean ones are slot stories:** a write at an opener and a read at its closer or echo. An aside's opening
  parenthesis is read at its closing one (2.7B L16); *my* before a noun is read later at *me / mine / I* (2.7B L3); modal
  verbs are read at later modals (275M L7, all four raters 5); list commas and *or* are read at the final conjunct (275M
  L6); focus adverbs (*also / even / just / only*) are read at the verb that follows (2.7B L25).
- **The clean ones fire rarely.** Most top-rated natives fall below the alive thresholds, and firing rates barely predict
  ratings (Spearman .19-.26): as with MLP neurons, the sparse units are often the specific ones.
- **Some rotated units read clean** (2.7B L25, "the space or $ before a number"). A random direction's top firings may be
  led by its strongest component, inheriting that unit's class at the top of its range (untested).

**The lenses** (`checks/query_census.py`, the same runs). Each side's row is read through the S-lens at the mixer's
input and through the R-lens from the previous layer's output, as an attention neuron's value row (design.md, "Reading
query neurons"). A read *covers* a row where its lift is .2 or more: its hit rate on the row's top firings (the S read
and the tuning curve `M` against the token at the firing, the R read against the token after it), matched against
rolled pairings, top 64 of a common pool. Share of alive rows covered, keys / queries, by thirds of each model's DeltaNet
layers:

| model | third | S | R | S or R | tuning curve |
|---|---|---|---|---|---|
| Olmicro-275M | early | .67 / .50 | .16 / .11 | .73 / .57 | .78 / .59 |
| | middle | .55 / .36 | .19 / .12 | .63 / .41 | .67 / .44 |
| | late | .51 / .32 | .31 / .32 | .65 / .53 | .64 / .45 |
| Olmicro-2.7B | early | .59 / .33 | .24 / .18 | .69 / .43 | .69 / .45 |
| | middle | .41 / .25 | .24 / .13 | .55 / .34 | .57 / .37 |
| | late | .41 / .26 | .37 / .33 | .63 / .48 | .63 / .45 |
| Qwen3.5-2B | early | .27 / .20 | .20 / .16 | .40 / .31 | .63 / .44 |
| | middle | .16 / .11 | .15 / .08 | .28 / .18 | .50 / .33 |
| | late | .27 / .21 | .27 / .29 | .45 / .42 | .59 / .45 |

- **S and R hit rows nearly independently:** in every third of every model, the share both cover is the product of
  their rates to within .03. So the two lenses add rather than overlap, and a query neuron's card shows both. Late, R
  is the better read of the query side.
- **Olmicro's rows read better through the S-lens** at every depth (keys .41-.67 against Qwen3.5's .16-.27), while the
  tuning curve covers both families about equally: the difference is in the lens, whose mid-depth fade (§7) Qwen3.5's
  shows and Olmicro's doesn't. In Olmicro S and R together reach the tuning curve's coverage; in Qwen3.5 they fall short
  by .14-.23 on keys, and the exact drivers carry the rest.
- **By eye the R-lens glosses a class.** Olmicro-2.7B L20 q983's key fires at place names (*The USA⟦ spends⟧*): S reads
  *rural / African / economies*, R reads *where / 's / whose*, what follows.

**The exact split** (`neuron_lens/query_neurons.py`, `17_firings.py --parts query`). The memory's columns are
pseudo-values, `U = L⁻¹ diag(β) V`, so the slot at `t` is `S_t = Σ_{r≤t} Γ_tr k̂_r u_rᵀ`, a linear attention over
prediction errors. A read splits exactly over the positions that wrote its slot, `q̂_{t,c} Γ_tr k̂_{r,c} u_r`, and an
attention neuron's activation over its key head's query neurons, with the norms' scales held. On Olmicro-275M a read's
split matches the step-by-step delta rule within 5e-6 of its activation and its writers' shares sum to 1 within 1e-6; an
attention neuron's split over query neurons comes within 1.5e-4 of its activation. The split is
diagonal in the channel, without the pairs of query-side and key-side features a softmax head's bilinear score has.

- **A read has one or a few writers.** The top writer's median share is .27-.88 by layer, and a write survives intact
  but for the decay: the negative shares, corrections by later writes, sum to a median of −.01 to −.28.
- **Query neurons feed attention neurons, and the junctions read cleanly.** The modal query neuron (275M L7 q440) puts a
  third of its mean read on an attention neuron labelled hypothetical *would / could*, and its writers sit just after an
  earlier modal (*there will always⟪ be⟫*). The list query neuron (275M L6 q382) puts .93 on one attention neuron, labelled
  pairing words (*both, two, pair, neither*). Going back, an attention neuron's firing takes 3-5 query neurons to reach
  half of it.

**Two poles, two columns** (`checks/query_signs.py --source fresh`; Olmicro-275M, 192 DCLM documents, each query
neuron's top 16 reads, one a document, and the exact top three writers of each). Each side's activation is a SiLU output through its head's L2 norm, which rescales SiLU's shallow lobe
to full size wherever a head's channels are all small, so negative firings are full-sized. Does a read retrieve writes
of its own sign? Share of the top writers, weighted by exact share, whose `k̂_c` has the read's sign (independent signs:
.50):

| layer | reads with `q̂ > 0` | all reads | `q̂ > 0` | `q̂ < 0` |
|---|---|---|---|---|
| L0 | .60 | .42 | .58 | .20 |
| L1 | .80 | .68 | .78 | .34 |
| L2 | .75 | .58 | .71 | .20 |
| L3 | .71 | .53 | .65 | .25 |
| L5 | .73 | .40 | .47 | .21 |
| L6 | .75 | .65 | .76 | .32 |
| L7 | .82 | .69 | .80 | .29 |
| L8 | .61 | .42 | .58 | .17 |

A slot's content is mostly written with `k̂ > 0` (47-80% of a `+` read's writers by share, 66-83% of a `−` read's), and
reads of either sign retrieve it, so a `−` read mostly retrieves the `+` key side's content negated. That is how a
neuron's poles work, with the slot's content as the write: the query's sign picks `+S` or `−S`. So each pole has a key
column (that sign's writes) and a query column (that sign's reads), and the catalog lists a query neuron as a neuron, a
row per pole.

**Limits.**
- The blind test rates units; it doesn't predict held-out firings. One rotation seed and one draw of units, in one family
  (Olmicro, where the S-lens reads best). The rotated units' S and R reads use `b`'s combination of the rows, a linear proxy
  through the convolution and SiLU, and their flatter tails are visible to a rater.
- The rated cards named each read's writer by a diagonal approximation (its survival through later writes along its
  own channel), which picks the exact top writer at 51-77% of reads by layer; `query_blind.py cards` now shows the exact
  one, so its cards differ from the rated ones in that line. Both kinds of unit were shown the same approximation.
- Clean units are about one in seven. How the catalog's other units rate on the same test hasn't been measured.
- A row is the projection's times the convolution's taps summed, a token held over the window. The largest tap's sign
  differs from the sum's in 0-6% of channels (Olmicro-275M, Qwen3.5-2B), and the largest tap holds 61-85% of the taps'
  absolute sum, so a row's two poles can sit at two lags.
- The lens coverage test favours the tuning curve, which conditions on the token the test asks about. The census reads
  each row with the convolution's taps summed, as the catalog does; the Olmicro-2.7B and Qwen3.5-2B rows of its table
  read each row signed by its largest tap instead, which on Olmicro-275M gives S coverage up to .03 higher and leaves R
  and the tuning curve within .01.
- A query neuron's write is its slot's content, so its write reads come from its firings, not its weights, and its
  label cards show the write over the firings they show.
- Qwen3.5's 0.8B and 4B are pruned from the 2B and the 9B with every key head kept, its channels in order (§20), so
  their query neurons are the parents', index for index, and a query neuron compared across a pair is compared with its
  own ancestor.
