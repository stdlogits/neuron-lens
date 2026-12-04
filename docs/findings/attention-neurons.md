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
the head, and above 1 that activity concentrates on them. The models are Qwen3.5-2B and Qwen3.5-0.8B-Base, with gated
attention every fourth layer and Gated DeltaNet in the rest. Qwen3-1.7B, whose attention is ungated, is the control.

| median kurtosis, channels ÷ rotated | Qwen3.5-2B | Qwen3.5-0.8B-Base | Qwen3-1.7B |
|---|---|---|---|
| gated attention, after the gate (6 layers) | 2.4-22 | 2.5-20 | |
| gated attention, before the gate | 1.5-3.8 | 1.8-4.0 | |
| Gated DeltaNet, the output projection's input (18 layers) | 2.7-12.8 | 2.5-11.5 | |
| ungated attention (28 layers) | | | 1.02-1.27 |

- **The control sits at the rotation's level,** as the symmetry predicts.
- **Before the gate the channels are already privileged.** The gate can't put kurtosis into what it multiplies, so the
  values themselves have lined up with the channels. Past the gate the ratio is highest at the first and last gated
  layers (2B: 13.7 at L3, 22 at L23, where a rotation's kurtosis is 0.4).
- **Gates are mostly shut, and mid-depth heads open together.** Mean `σ(g)` is 0.11-0.26 in the 2B, and 17-63% of gates
  sit under 0.1 (63% at L3). At L3, L7 and L23 a head's mean over its channels carries 8-13% of the gate's variance, and
  the gate logits span 10-17 effective dimensions of a head's 256. At L11-L19 the head's mean carries 41-48% and the
  logits span 1.3-2.5 (the 0.8B-Base alike). A mid-depth head's gates move along one or two directions, and what
  privileges its channels is the rest.
- **Gated DeltaNet's channels are units of the same kind:** its output is the output norm's channel times `silu(z)`, an
  elementwise gate.

**Limits.** Two models of one family. A kurtosis ratio says that activity concentrates on the channels, not that each
channel means one thing. Compact outputs are `data/summary/attn_privilege_<model>.*`.
