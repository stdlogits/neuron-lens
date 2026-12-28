# OV neurons

One of the [findings](README.md), whose index lists every section by number and defines the terms used here.

What a gated head's output channels are, taken as units: OV neurons (§31).

### §31. OV neurons: a gate makes a head's channels units

**Setup** (`checks/attn_privilege.py`; the first 118 DCLM activation documents of 512 tokens, past the first 4
positions, fp32). Where a head's output is gated elementwise, each output channel is a unit with an MLP neuron's
symmetry (design.md, "The units"). An ungated head's value space has no preferred basis: `W_V → A W_V`, `W_O → W_O A⁻¹`
leaves the head unchanged for any invertible `A`. A gate leaves only permutations and per-channel scales. Whether the
model uses that basis is measured per layer as the median excess kurtosis of each coordinate of the output projection's
input, against the same after a random rotation within each head. A ratio near 1 says the channels are like any other
basis of the head, and above 1 that activity concentrates on them. The models are Qwen3.5-0.8B-Base, 2B-Base, 2B and 4B,
with gated attention every fourth layer and Gated DeltaNet in the rest. Qwen3-1.7B, whose attention is ungated, is the
control.

| median kurtosis, channels ÷ rotated | 0.8B-Base | 2B-Base | 2B | 4B | Qwen3-1.7B |
|---|---|---|---|---|---|
| gated attention, after the gate | 2.5-20 | 2.4-25 | 2.4-22 | 2.4-19 | |
| gated attention, before the gate | 1.8-4.0 | 1.5-4.0 | 1.5-3.8 | 2.1-3.3 | |
| Gated DeltaNet, the output projection's input | 2.5-11.5 | 2.9-12.1 | 2.7-12.8 | 3.5-11.2 | |
| ungated attention | | | | | 1.02-1.27 |

- **The control sits at the rotation's level,** as the symmetry predicts.
- **Post-training leaves it as it was:** the 2B-Base and the 2B agree layer by layer (after the gate 14.1 and 13.6 at L3,
  2.4 and 2.4 at L19, 24.8 and 22.1 at L23), and so does the gates' structure below.
- **Before the gate the channels are already privileged.** The gate can't put kurtosis into what it multiplies, so the
  values themselves have lined up with the channels. Past the gate the ratio is highest at the first and last gated
  layers (2B: 13.6 at L3, 22 at L23, where a rotation's kurtosis is 0.4; 4B: 19 at L3, 12 at L31).
- **Gates are mostly shut, and mid-depth heads open together.** Mean `σ(g)` is 0.11-0.26 in the 2B, and 17-63% of gates
  sit under 0.1 (63% at L3). At L3, L7 and L23 a head's mean over its channels carries 8-13% of the gate's variance, and
  the gate logits span 10-17 effective dimensions of a head's 256. At L11-L19 the head's mean carries 41-48% and the
  logits span 1.3-2.5 (the 0.8B-Base and 2B-Base alike; in the 4B the shared part grows from 0.23 at L7 to 0.48 at L27,
  and the logits narrow from 6.9 to 1.8 dimensions). A mid-depth head's gates move along one or two directions, and
  what privileges its channels is the rest.
- **Gated DeltaNet's channels are units of the same kind:** its output is the output norm's channel times `silu(z)`, an
  elementwise gate.

**What the catalog reads** (`pipeline/reads.py`, `checks/reads_at_firings.py --parts ov`; Qwen3.5-2B, 98,304 poles in 24
layers). Each OV neuron has the three directions of `neuron_lens.units.ov`: its value row, read at the
positions its head attends to; its gate row less its head's shared direction, read at its own position; and its column
of the output projection, its write. The census asks of each what it asks of an MLP neuron's (§8): whether its read
names the tokens it should, against mismatched pairs, at a 5% false discovery rate. The value's reads are tested against
the tokens that drive the pole from the positions after them (`drivers_sum`) and, as `value_R_looked` and
`value_S_looked`, against the token each top firing looked at (below). The gate's R read is tested against the exact
drivers at the pole's own position, its S read against the peak tokens, and the write's R read against the tokens that
follow the firings and, as `write_R_looked`, against the looked-at token: whether the channel copies what it reads.
Units are named as MLP neurons are, with `ov` for `n`: L3 ov165 + is channel 165 of layer 3's output projection's input,
on its `+` pole.

| share of poles passing | `value_R` | `value_S` | `gate_R` | `gate_S` | `write_R` | `write_S` | `value_R_looked` | `value_S_looked` | `write_R_looked` |
|---|---|---|---|---|---|---|---|---|---|
| L0-L5 | 0.34 | 0.49 | 0.28 | 0.36 | 0.00 | 0.05 | 0.16 | 0.31 | 0.04 |
| L6-L11 | 0.28 | 0.34 | 0.11 | 0.01 | 0.00 | 0.00 | 0.05 | 0.01 | 0.01 |
| L12-L17 | 0.27 | 0.42 | 0.09 | 0.00 | 0.12 | 0.00 | 0.08 | 0.12 | 0.12 |
| L18-L23 | 0.16 | 0.41 | 0.09 | 0.00 | 0.30 | 0.00 | 0.03 | 0.23 | 0.19 |
| gated attention (6 layers) | 0.36 | 0.73 | 0.12 | 0.06 | 0.17 | 0.00 | 0.11 | 0.35 | 0.21 |
| Gated DeltaNet (18 layers) | 0.22 | 0.31 | 0.14 | 0.10 | 0.08 | 0.02 | 0.07 | 0.11 | 0.06 |

- **The value says what drives the channel.** `value_S` names the tokens that drive a pole from later positions for 41%
  of poles (37% past the mismatched pairs' 99% point, net of theirs), and for 56-94% at the gated layers (0.84 at L3,
  0.86 at L15, 0.94 at L19). A gated attention's value row is what its head reads at the positions it attends to. A
  DeltaNet's stands in for a token held over the convolution's window and passes through the delta rule, and it names
  its drivers less often (0.11-0.50).
- **The gate's own part reads the token early, and not after.** `gate_S` names the peak tokens for 30-73% of poles at
  L0-L3, under 10% from L4 and 0-2% from L8. `gate_R` names the exact drivers for 4-35%. This fits the gates' structure
  above: from mid-depth a head's gates move along one or two shared directions, and what is left to each channel says
  little about the token.
- **The write promotes what follows from L15:** `write_R` passes for 0-6% of poles before L15, 18-31% at L15-L18, 67% at
  L19 (a gated layer) and 12-26% after, as MLP neurons' writes start to pass where the motor band starts (§8).
  `write_S`, the write against the footprints, passes only at L0 (0.30).
- **The value names the looked-at token early and at the late gated layers.** `value_S_looked` passes for 31% of poles
  at L0-L5, 1% at L6-L11 (none at the gated L7 and L11), and at the late gated layers for 46% (L15), 88% (L19) and 44%
  (L23), where `value_S` against the drivers passes at every depth (34-49% by band). Mid-depth a value read names the
  context that drives the channel more than the token where it reads. A plausible part of why: a channel that looks at
  an earlier copy of the token it fires on (below) looks at whatever token repeats, which no one value row names, while
  a late gated channel's looked-at tokens share a kind (L19 ov1714 −, above, looks at *weight*, *color*, *speed*,
  *power*). `value_R_looked` passes for 3-16% by band: an R read reads forward.
- **Late gated channels copy what they look at.** `write_R_looked` passes for 32% of poles at L15, 65% at L19 and 18% at
  L23 (0-9% at the earlier gated layers), about as often as `write_R` against the token after the firing (18%, 67%,
  20%): there the looked-at token is often that very token (below).
- **The heads' own weight reads say little** (`--parts heads`, as §11). With 8 or 16 heads a layer, a head's
  mismatched control has 56 or 240 pairs, and BH over 336 heads passes none; Qwen3-1.7B, at 240 pairs too, passes 21%
  of its motor band's OV·R, so the floor alone doesn't hold the 2B's at zero. The uncorrected rate (p ≤ 0.05, 5% by
  chance) is the measure. OV·S, the early heads' write read, holds for 8% of the first band's heads (Qwen3-1.7B's 22%
  and Qwen3-8B's 20% under the same lenses), OV·R for 1-10% by band, 10% in the motor band (33% and 32%), and QK·S
  names the attended token for 0-7% at every depth (5-22% and 16%). The pattern and the detectors read as Qwen3's do:
  a third of a head's firings share a query or attended token for 11-35% of heads by band. A head's OV map is its mean
  over positions, which averages its gate out, while its channels' value and write reads (above) keep the gate's
  split; so a Qwen3.5 head's labels rest on its contexts, and its channels' reads carry what its own miss. The 2B's and
  0.8B's bases, under the 2.x lenses, read the same (OV·R 16-17% in the last quarter).
- **By eye** (four random firing poles per gated layer and two per sampled DeltaNet layer). Early gated channels read
  one topic on every side. L3 ov165 + fires in gambling text (bet365, 博彩公司, 时时彩), and its value (`casino`,
  `betting`, `gambling`), gate (`casino`, `博彩`, `赌场`) and write (`gambling`, `赌博`, `wager`) all read gambling. L3
  ov1754 + fires inside French names (Jean-Marc, Grenoble) and reads `法国`, `France`, `French` on all three. Past L8 most
  of the sample's weight reads are noise, and the reads at its firings carry the unit instead. L19 ov1714 − fires on the
  token before *weight*, *color* or *power*; its value and gate read noise, but the residual entering it, the attention's
  write and the model's prediction there all read `weight`, and it writes `segments`, `tiers`. One reads a concept and
  writes its opposite: L11 ov1682 − reads independence (`独立`, `Independ`), writes `紧密`, `proximity`, `closely` (cosine
  of write and value −0.73), and the model predicts `敢于` (dare), `emanc`, `摆脱` (break free) where it fires.
- **A passing pole's list can read as noise.** At L23 `value_S` passes for 56% of poles while the sample's lists read
  `pornstar`, `StatelessWidget`, `hasattr`: the census tests how a direction scores a pole's drivers against other poles'
  directions, not its top eight.
- **Two cases the tables handle.** A DeltaNet channel whose convolution's taps sum to exactly zero (bf16 cancellation,
  one to six channels in each of the 2B, 2B-Base, 4B, 4B-Base and 9B) has a zero value row: it reads nothing from a
  held token, and its value reads are empty. A gated attention fires with its gate near σ(0) at 1.5-4% of its top
  firings, since σ(0) = 0.5 leaves it half open and a large value fires the channel anyway, so the gate's shares in
  `ov_neurons/firings` (and per-unit `context_driven` links in `graph/L*.parquet`) weigh each firing by its pre-activation's size.

**Which read a card shows** (`checks/depth_reads.py --site ov`; Qwen3.5-0.8B, 2B and 4B, 12 layers each, 8 random firing
poles a layer). As for MLP neurons (§8, the reading plans), each pole's six weight reads were shuffled under neutral
names, and Claude and Gemini rated each list's coherence (0-2) and whether an input read agrees with the pole's five
contexts. They agreed as closely as on MLP neurons: Pearson 0.85-0.87 over 576 lists a model, the same score for 81-83%.
The value and the gate are read apart, not as an MLP neuron's `â ± b̂`: an MLP neuron's two rows read the same residual,
so its pole's strongest input is an eigenvector of the quadratic form they make, while the gate reads the firing's own
position and the value the positions the head attends to, so their joint maximum is the two rows read apart. Coherence,
0.8B / 2B (G gated attention, D Gated DeltaNet):

| layer | `value_S` | `value_R` | `gate_S` | `gate_R` | `write_R` | `write_S` |
|---|---|---|---|---|---|---|
| L1 (D) | 0.75 / 0.69 | 0.50 / 0.56 | 0.38 / 1.25 | 0.25 / 1.00 | 0.50 / 0.31 | 0.19 / 0.19 |
| L3 (G) | 1.19 / 1.31 | 1.31 / 0.62 | 0.81 / 0.69 | 0.56 / 0.88 | 0.69 / 0.62 | 0.38 / 0.38 |
| L5 (D) | 0.81 / 0.81 | 0.75 / 1.06 | 0.75 / 0.62 | 0.69 / 0.88 | 0.69 / 0.81 | 0.50 / 0.44 |
| L7 (G) | 1.50 / 0.62 | 1.12 / 0.81 | 0.88 / 0.31 | 0.75 / 1.00 | 1.00 / 1.12 | 0.50 / 0.44 |
| L9 (D) | 0.88 / 0.44 | 1.31 / 0.88 | 0.75 / 0.06 | 1.25 / 1.00 | 1.19 / 0.94 | 0.62 / 0.38 |
| L11 (G) | 0.94 / 0.88 | 1.06 / 1.19 | 0.44 / 0.31 | 0.50 / 0.50 | 1.06 / 1.31 | 0.56 / 0.62 |
| L13 (D) | 1.00 / 0.31 | 1.06 / 0.69 | 0.25 / 0.19 | 1.00 / 1.06 | 0.94 / 0.69 | 0.56 / 0.12 |
| L15 (G) | 0.94 / 0.81 | 1.12 / 0.25 | 0.31 / 0.31 | 0.38 / 0.19 | 0.81 / 0.81 | 0.44 / 0.38 |
| L17 (D) | 0.38 / 0.62 | 1.12 / 1.06 | 0.69 / 0.00 | 1.06 / 1.19 | 1.00 / 1.25 | 0.81 / 0.81 |
| L19 (G) | 0.88 / 0.56 | 0.31 / 0.25 | 0.12 / 0.06 | 0.44 / 0.06 | 1.31 / 1.31 | 0.94 / 0.75 |
| L21 (D) | 0.94 / 0.88 | 0.62 / 0.62 | 0.25 / 0.88 | 0.69 / 1.00 | 1.12 / 0.56 | 0.88 / 0.62 |
| L23 (G) | 0.56 / 0.69 | 0.88 / 0.50 | 0.62 / 0.12 | 0.69 / 0.50 | 1.12 / 0.88 | 0.56 / 0.31 |

- **In the 0.8B, 2B and 9B the inputs switch lenses where the MLP neurons' do, in the 4B earlier.** The 0.8B's and 2B's
  value and gate S reads lead through the MLP neurons' last S-lens layer (the 0.8B's L8, the 2B's L4), their R reads
  after, within a rated layer (the 0.8B's value is near even at L3, the 2B's gate turns at L3). The 4B's lead only at L1
  (`value_S` 0.69 against 0.38, `gate_S` 1.31 against 0.56), are level or behind at L3, and from L5 its `value_R` leads
  (0.62-1.06 against 0.06-0.50 at L5-L7), three layers before its MLP neurons' R read does (at L8; their S read is level
  with it at L6-L7). The plan (`arch.ov_reads`) takes an OV-neuron edge of its own, `ov_s_last`: the MLP
  neurons' in the 0.8B and 2B, L4 in the 4B. The 9B's (Pearson 0.88 between raters) lead at L1 (`value_S` 1.12 against
  0.44, `gate_S` 0.94 against 0.62) and its `value_R` from L3 (0.75 against 0.44; 1.12 against 0.12 at L7), where its
  MLP neurons switch too (their S read leads through L2), so it takes the MLP neurons' edge. A DeltaNet
  gate's R read is among the most coherent lists at L9-L17 (1.00-1.25 in both models).
- **In the motor band the value is mixed.** `value_S` leads at the 0.8B's L19 and L21 and the 2B's L15, L19, L21 and
  L23. Read by eye, a late `value_S` names a token the channel carries to be said again, by its form, while `value_R`
  names a concept brought forward: the 0.8B's L19 ov793 − fires just before a word for removing that came earlier in
  three of its five contexts (*Removal*, *delete*, *Disconnect*), and its `value_S` reads `eliminate`, `remove`,
  `removal`. From the motor band a card shows both value reads.
- **A gated attention's gate reads weakly from L11** in both lenses (0.06-0.69), while a DeltaNet's stays legible: past
  mid-depth a gated head's gates move along a shared direction (above), and what is left to each channel names little.
  The card still shows the gate at every depth, since the channels that share a value (GQA puts four of the 0.8B's and
  2B's gated channels on each value row) differ only by their gates and their heads' patterns.
- **The write's R read leads everywhere but one layer** (the 2B's L21, 0.56 against `write_S`'s 0.62), as an MLP
  neuron's does (§8).
- **Coherence and the census disagree mid-depth**, as for MLP neurons: `value_S` passes the census more often than
  `value_R` in every band (above) while `value_R` is the more coherent list from the MLP neurons' input edge to the
  motor band. The plan follows coherence.

**What a firing looked at** (`pipeline/firings.py --parts ov`, `neuron_lens.sources.OVSources`; Qwen3.5-0.8B, 2B and 4B,
every top firing of every pole). A channel's mixed value at a firing is a sum over earlier positions: each position's
weight (a gated attention's attention weight; in a DeltaNet, the position's weight through the convolution and the delta
rule's state) times the value row's read of the residual there. The catalog keeps, at each top firing, the position with
the largest share of that sum, past the first (`src_pos`, `src_share` in `ov_neurons/firings`, with per-unit
`context_through` / `context_feed` links in `graph/L*.parquet`), with its most common
tokens and the contexts with it marked `⟪ ⟫` beside the firing's `⟦ ⟧`, as a head's looked-at tokens are. The cards show
these contexts. Shares of top firings by how far back they looked, with the looked-at position's mean share of the
value, 0.8B / 2B / 4B (the motor band from L14 in the 0.8B and 2B, from L20 in the 4B):

| | own position | 1-3 back | 4 or more back | mean share |
|---|---|---|---|---|
| gated attention, all but the last | 0.12 / 0.09 / 0.08 | 0.12 / 0.11 / 0.15 | 0.76 / 0.80 / 0.77 | 0.67 / 0.68 / 0.69 |
| the last gated layer | 0.34 / 0.32 / 0.41 | 0.07 / 0.07 / 0.11 | 0.59 / 0.61 / 0.48 | 0.72 / 0.73 / 0.75 |
| Gated DeltaNet, L1 to the motor band | 0.07 / 0.05 / 0.09 | 0.46 / 0.46 / 0.47 | 0.47 / 0.48 / 0.45 | 0.53 / 0.53 / 0.55 |
| Gated DeltaNet, the motor band | 0.38 / 0.29 / 0.43 | 0.33 / 0.37 / 0.36 | 0.29 / 0.34 / 0.21 | 0.65 / 0.60 / 0.63 |

- **The gated layers read far back, the DeltaNet layers near.** At a gated layer but the last, 54-91% of a layer's top
  firings look four or more positions back, and one position carries two thirds of the value on average. Before the
  motor band a DeltaNet's firings split between the convolution's window (1-3 back, 46-47%) and its state (4 or more
  back, 45-48%), and rarely look at their own position (5-9%).
- **Late DeltaNet channels read the token at hand.** In the motor band the own-position share rises to 29-43% (by layer,
  the 0.8B's 0.25-0.57 and the 2B's 0.19-0.41 from L16, the 4B's 0.35-0.58 from L21, against 0.02-0.14 before but for
  the 4B's L2, 0.26), as it does at the last gated layer (32-41%, against 8-12% at the others): there a channel acts on
  its own position more as an MLP neuron does.
- **The gated layers go from an earlier copy of the token at hand to an earlier copy of the next one.** In the 2B the
  looked-at token is the token the firing is on for 25% of top firings at L7 (14% at L3, 10% at L11), and the token
  after the firing for 15% at L11, 22% at L15, 36% at L19 and 31% at L23 (exact matches, past the firing's own position;
  1-7% either way at every DeltaNet layer). These are a head's duplicate-token and induction patterns, per channel: a
  late gated channel looks back at the word about to be said and writes it (`write_R_looked`, above).
- **By eye** (the 2B, two random firing poles at each of L5, L7, L11, L19 and L21). The looked-at tokens name a pole's
  mechanism where its reads don't. L5 ov1821 − looks one back in 94% of its firings, at the previous token (at *to* in
  *how easy it is to*, at `DOCUMENT` after `<`). L5 ov512 − looks a median 28 back, at the colon of the `try:` whose
  `except` clause it fires in. At L7 and L11 a pole looks at an earlier form of the token it fires on: L11 ov923 + at
  *Builder* firing on *building*, at *checked* on *checking*, at 上 on 上; L7 ov1629 − at `-x` firing on `+x`, at the 7 of
  `-0.75` on the 7 of `0.75`. L19 ov1155 + looks at a word the next token repeats or abbreviates: at *even* firing on
  *spread* (the text goes on *evenly*), at *Immutable* on `as` in `ImmutableMatrix as Matrix`, at *epith* on the `(`
  before `EAC`, the abbreviation of *epithelioma adenoides cysticum*: the carried token of a late `value_S` (above). L21
  ov1689 − looks at its own position in every firing (*a*, *or*, *of*, mean share 0.88). One of the ten, L11 ov1366 −,
  reads as noise.

**Limits.** One family and two lineages: the 0.8B is pruned from the 2B and the 4B from the 9B (§20), so the
four models are the 2B's three and the 4B, and the 0.8B's and the 4B's OV neurons are the 2B's and the 9B's,
index for index. A kurtosis ratio says that activity concentrates on the channels, not that each
channel means one thing. The catalog's reads are of one model so far, the 2B, and its census tests a population, so a
passing pole's top eight can read as noise and a failing pole's can read well. A DeltaNet's value row is a stand-in for a
token held over the convolution's window, and what its value reads miss may be what the delta rule does to a value
between writing and reading. The looked-at position is the largest single share, which a firing that gathers from many
positions has only weakly (a DeltaNet's mean share is 0.53-0.65). Compact outputs are
`data/summary/attn_privilege_<model>.*`, `reads_at_firings_<model>.*` (its `attn` part) and `ov_sources_<model>.json`
(its `looked`).
