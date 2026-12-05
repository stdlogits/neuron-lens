# Attention neurons

One of the [findings](README.md), whose index lists every section by number and defines the terms used here.

What a gated attention's output channels are, taken as units (§31).

### §31. A gate makes a head's channels units

**Setup** (`checks/attn_privilege.py`; the first 118 DCLM activation documents of 512 tokens, past the first 4
positions, fp32). Where a head's output is gated elementwise, each output channel is a unit with a neuron's symmetry
(design.md, "The units"). An ungated head's value space has no preferred basis: `W_V → A W_V`, `W_O → W_O A⁻¹` leaves the
head unchanged for any invertible `A`. A gate leaves only permutations and per-channel scales. Whether the model uses
that basis is measured per layer as the median excess kurtosis of each coordinate of the output projection's input,
against the same after a random rotation within each head. A ratio near 1 says the channels are like any other basis of
the head, and above 1 that activity concentrates on them. The models are Qwen3.5-0.8B-Base, 2B-Base, 2B and 4B, with
gated attention every fourth layer and Gated DeltaNet in the rest. Qwen3-1.7B, whose attention is ungated, is the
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

**What the catalog reads** (`08_reads.py`, `checks/reads_at_firings.py --parts attn`; Qwen3.5-2B, 98,304 poles in 24
layers). Each attention neuron has the three directions of `neuron_lens.attn_neurons`: its value row, read at the
positions its head attends to; its gate row less its head's shared direction, read at its own position; and its column
of the output projection, its write. The census asks of each what it asks of a neuron's (§8): whether its read names the
tokens it should, against mismatched pairs, at a 5% false discovery rate. A firing doesn't record which positions the
head attended to, so the value's reads are tested against the tokens that drive the pole from the positions after them
(`drivers_sum`). The gate's R read is tested against the exact drivers at the pole's own position, its S read against
the peak tokens, and the write's R read against the tokens that follow the firings. Units are named as neurons are, `a`
for an attention neuron: L3 a165 + is channel 165 of layer 3's output projection's input, on its `+` pole.

| share of poles passing | `value_R` | `value_S` | `gate_R` | `gate_S` | `write_R` | `write_S` |
|---|---|---|---|---|---|---|
| L0-L5 | 0.34 | 0.49 | 0.28 | 0.36 | 0.00 | 0.05 |
| L6-L11 | 0.28 | 0.34 | 0.11 | 0.01 | 0.00 | 0.00 |
| L12-L17 | 0.27 | 0.42 | 0.09 | 0.00 | 0.12 | 0.00 |
| L18-L23 | 0.16 | 0.41 | 0.09 | 0.00 | 0.30 | 0.00 |
| gated attention (6 layers) | 0.36 | 0.73 | 0.12 | 0.06 | 0.17 | 0.00 |
| Gated DeltaNet (18 layers) | 0.22 | 0.31 | 0.14 | 0.10 | 0.08 | 0.02 |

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
  L19 (a gated layer) and 12-26% after, as neurons' writes start to pass where the motor band starts (§8). `write_S`, the
  write against the footprints, passes only at L0 (0.30).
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
  one topic on every side. L3 a165 + fires in gambling text (bet365, 博彩公司, 时时彩), and its value (`casino`,
  `betting`, `gambling`), gate (`casino`, `博彩`, `赌场`) and write (`gambling`, `赌博`, `wager`) all read gambling. L3
  a1754 + fires inside French names (Jean-Marc, Grenoble) and reads `法国`, `France`, `French` on all three. Past L8 most
  of the sample's weight reads are noise, and the reads at its firings carry the unit instead. L19 a1714 − fires on the
  token before *weight*, *color* or *power*; its value and gate read noise, but the residual entering it, the attention's
  write and the model's prediction there all read `weight`, and it writes `segments`, `tiers`. One reads a concept and
  writes its opposite: L11 a1682 − reads independence (`独立`, `Independ`), writes `紧密`, `proximity`, `closely` (cosine
  of write and value −0.73), and the model predicts `敢于` (dare), `emanc`, `摆脱` (break free) where it fires.
- **A passing pole's list can read as noise.** At L23 `value_S` passes for 56% of poles while the sample's lists read
  `pornstar`, `StatelessWidget`, `hasattr`: the census tests how a direction scores a pole's drivers against other poles'
  directions, not its top eight.
- **Two cases the tables handle.** A DeltaNet channel whose convolution's taps sum to exactly zero (bf16 cancellation,
  one to six channels in each of the 2B, 2B-Base, 4B, 4B-Base and 9B) has a zero value row: it reads nothing from a
  held token, and its value reads are empty. A gated attention fires with its gate near σ(0) at 1.5-4% of its top
  firings, since σ(0) = 0.5 leaves it half open and a large value fires the channel anyway, so the gate's shares in
  `attn_neurons/sources` weigh each firing by its pre-activation's size.

**Limits.** One family and two lineages: the 0.8B is pruned from the 2B and the 4B from the 9B (§20), so the
four models are the 2B's three and the 4B. A kurtosis ratio says that activity concentrates on the channels, not that each
channel means one thing. The catalog's reads are of one model so far, the 2B, and its census tests a population, so a
passing pole's top eight can read as noise and a failing pole's can read well. A DeltaNet's value row is a stand-in for a
token held over the convolution's window, and what its value reads miss may be what the delta rule does to a value
between writing and reading. Compact outputs are `data/summary/attn_privilege_<model>.*` and `reads_at_firings_<model>.*` (its `attn` part).
