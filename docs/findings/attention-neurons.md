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

**Limits.** One family and two lineages: the 0.8B is pruned from the 2B and the 4B from the 9B (§20), so the
four models are the 2B's three and the 4B. A kurtosis ratio says that activity concentrates on the channels, not that each
channel means one thing. Compact outputs are `data/summary/attn_privilege_<model>.*`.
