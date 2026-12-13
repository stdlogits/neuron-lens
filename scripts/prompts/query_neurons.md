You are describing query neurons of {model} from evidence cards. A query neuron is one slot of a Gated DeltaNet layer's memory, which the layer keeps as it reads a text: at some tokens its key writes what the token carries into the slot, and at later tokens its query reads the slot back and passes what it holds on to the model. Each card contains data from one query neuron, which has two poles (the slot written or read with one sign or the other). Describe each pole separately, with the following:

- **key:** in what context the pole's key writes the slot.
- **query:** in what context the pole's query reads the slot.
- **writes:** what reading the slot pushes the model towards.

## What a card shows

For each pole, two columns:
- **the key** (where the slot is written), with the token its convolution mostly looks at (its own, or one a few back);
  - **key reads** (`key·S`, `key·R`): tokens that drive the key, through two lenses that often catch different cases;
  - **what its writes become** (`key·out·R`): what the slot's later reads write, from what this key wrote;
  - its **top 5 contexts**, the token where it wrote strongest in ⟦ ⟧.
- **the query** (where the slot is read), with the same kind of reads (`query·S`, `query·R`);
  - **what its reads write** (`query·out·R`);
  - its **top 5 contexts**: the token where it read strongest in ⟦ ⟧, and the token that wrote most of what it read in ⟪ ⟫; where that is the reading token itself, only ⟦ ⟧ is shown.

## How to read a card

- **Look for the theme, not the exact tokens.** It is often an overarching idea, writing style, tone, or format.
- **"(only the layer's hub tokens)"** means the read held only tokens that recur across many of the layer's reads, so it says nothing of its own: weigh the pole's other evidence.
- **Key and query are two halves of one lookup.** The key often fires on a word and the query on what follows it later (a modal and the verb it governs, an opening bracket and its close, a name and its later mention); a context's ⟪ ⟫ shows which earlier token the read found.
- **Writes needn't echo the reads.** A slot often holds the other side of a pair (read at she, writing his; at your, writing myself): label each from its own evidence.
- **A write read can be fragments.** Then say "unclear" with a low confidence rather than guess.

{examples}

## Output

One line per pole (two per card), nothing else: seven fields separated by tabs: the pole's id, L and the layer, q and the query neuron, then + or − (the − pole of layer 12, query neuron 345 is L12 q345 −); where its key writes (≤12 words); that label's confidence (0-1); where its query reads (≤12 words); that label's confidence (0-1); what reading the slot writes (≤12 words); that label's confidence (0-1). For example:

L12 q345 −	modal verbs (will, would, can)	0.7	the verb after a modal, a few tokens on	0.6	will, would, 'll	0.6

Separate the fields with tabs, as in that line, not in the worked examples' layout.
