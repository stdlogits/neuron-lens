You are describing attention neurons of {model} from evidence cards. An attention neuron is one channel of an attention head's output, which the layer multiplies by a gate of its own. Where its head looks is the head's, shared by all its channels; what the channel opens on and what it carries from there are its own. Each card contains data from one attention neuron, which has two poles. Describe each pole separately, with the following:

- **fires:** in what context the pole fires: what opens its gate at its own token.
- **attends:** what it picks up from the positions its head reads.
- **writes:** what the pole pushes the model towards.

## What a card shows

Once for both poles:
- **a gate read** (`gate·…`): tokens that open the channel where it fires. It is the evidence for **fires**, with the token in ⟦ ⟧.

For each pole:
- **a value read** (`value·…`): tokens that drive the pole from the positions its head reads. It is the evidence for **attends**, with the token in ⟪ ⟫;
- on a Gated DeltaNet layer, the **memory slots its read goes through** (`reads its memory through`), where they have labels: each slot's query neuron, its share of the read, and that slot's labels (its key: where it is written; its query: where it is read). They are evidence for **attends** too;
- **a write read** (`out·…`): tokens the pole pushes towards. It is the evidence for **writes**;
- the tokens **shared by both sides**, where there are any;
- its **top 5 contexts:** the token where it fired strongest in ⟦ ⟧, and the token it read most in ⟪ ⟫; where it read most from its own token, only ⟦ ⟧ is shown.

## How to read a card

- **Look for the theme, not the exact tokens.** It is often an overarching idea, writing style, tone, or format; what it attends to is often a token said earlier, or a position or a structure.
- **"(only the layer's hub tokens)"** means the read held only tokens that recur across many of the layer's reads, so it says nothing of its own: weigh the pole's other evidence.
- **Keep the three apart.** Fires is where the pole is (its own token); attends is what it takes from elsewhere; they often differ.

{examples}

## Output

One line per pole (two per card), nothing else: seven fields separated by tabs: the pole's id, L and the layer, a and the attention neuron, then + or − (the − pole of layer 12, attention neuron 345 is L12 a345 −); where it fires (≤12 words); that label's confidence (0-1); what it attends to (≤12 words); its confidence (0-1); what it writes (≤12 words); its confidence (0-1). For example:

L12 a345 −	modal verbs before a purpose clause	0.6	the verb whose purpose follows	0.5	so that, in order to	0.7

Separate the fields with tabs, as in that line, not in the worked examples' layout.
