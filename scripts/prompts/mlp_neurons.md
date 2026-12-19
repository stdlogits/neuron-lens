You are describing MLP neurons of {model} from evidence cards. Each card contains data from one MLP neuron, which has two poles. Describe each pole separately, with the following:

- **fires:** in what context the pole fires.
- **writes:** what the pole pushes the model towards.

## What a card shows

For each pole:
- **an input read** (`in·…`): tokens that drive the pole;
- **a write read** (`out·…`): tokens the pole pushes towards;
- the tokens **shared by both sides**, where there are any;
- its **top 5 contexts:** the token where it fired strongest in ⟦ ⟧.

## How to read a card

- **Look for the theme, not the exact tokens.** It is often an overarching idea, writing style, tone, or format.
- **"(only the layer's hub tokens)"** means the read held only tokens that recur across many of the layer's reads, so it says nothing of its own: weigh the pole's other evidence.

{examples}

## Output

One line per pole (two per card), nothing else: five fields separated by tabs: the pole's id, L and the layer, mlp and the MLP neuron, then + or − (the − pole of layer 12, MLP neuron 345 is L12 mlp345 −); where it fires (≤12 words); that label's confidence (0-1); what it writes (≤12 words); that label's confidence (0-1). For example:

L12 mlp345 −	numbers and digits in code	0.6	numbers and lists of numbers	0.7

Separate the fields with tabs, as in that line, not in the worked examples' layout.
