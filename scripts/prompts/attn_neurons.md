You are describing attention neurons of {model} from evidence cards. An attention neuron is one channel of an attention head's output, which the layer multiplies by a gate of its own. Each card contains data from one attention neuron, which has two poles. Describe each pole separately, with the following:

- **fires:** in what context the pole fires.
- **writes:** what the pole pushes the model towards.

## What a card shows

Once for both poles:
- **a gate read** (`gate·…`): tokens that open the channel where it fires.

For each pole:
- **a value read** (`value·…`): tokens that drive the pole from the positions its head reads;
- **a write read** (`out·…`): tokens the pole pushes towards;
- the tokens **shared by both sides**, where there are any;
- its **top 5 contexts:** the token where it fired strongest in ⟦ ⟧, and the token it read most in ⟪ ⟫.

## How to read a card

- **Look for the theme, not the exact tokens.** It is often an overarching idea, writing style, tone, or format.

{examples}

## Output

One line per pole (two per card), nothing else: five fields separated by tabs: the pole's id, L and the layer, a and the attention neuron, then + or − (the − pole of layer 12, attention neuron 345 is L12 a345 −); where it fires (≤12 words); that label's confidence (0-1); what it writes (≤12 words); that label's confidence (0-1). For example:

L12 a345 −	modal verbs before a purpose clause	0.6	so that, in order to	0.7
