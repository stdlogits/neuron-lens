You are describing Q neurons of {model} from evidence cards. A Q neuron is one query channel of an attention or bilinear Gated DeltaNet head (either a natural channel or an ICA-separated query channel): at some tokens it fires as a query to look up earlier keys and route information into the current position. Each card contains data from one Q neuron, which has two poles. Describe each pole separately, with the following:

- **fires:** in what context the pole's query fires at its own token.
- **attends:** what earlier key or token it looks up and matches.

## What a card shows

For each pole:
- **query reads** (`query·S`, and `query·R` where present): tokens that drive the query, through lenses that often catch different cases;
- **exact drivers** (`drivers`, where present): tokens that raise the query hardest in fixed contexts;
- its **top 5 contexts:** the token where the query fired strongest in ⟦ ⟧, and the earlier key token it matched most in ⟪ ⟫; where it matched on itself or had no earlier match, only ⟦ ⟧ is shown.

## How to read a card

- **Look for the theme, not the exact tokens.** It is often an overarching idea, grammatical role, tone, or format.
- **"(only the layer's hub tokens)"** means the read held only tokens that recur across many of the layer's reads, so it says nothing of its own: weigh the pole's other evidence.
- **Keep the two sides apart.** `fires` is where the query sits (⟦ ⟧, reads, drivers); `attends` is the earlier key it retrieves (⟪ ⟫). If no clear attended pattern appears, say "unclear" with a low confidence rather than guess.

{examples}

## Output

One line per pole (two per card), nothing else: five fields separated by tabs: the pole's id, L and the layer, q and the Q neuron, then + or − (the − pole of layer 12, Q neuron 345 is L12 q345 −); where the query fires (≤12 words); that label's confidence (0-1); what earlier key it attends to (≤12 words); that label's confidence (0-1). For example:

L12 q345 −	verbs following a pronoun subject	0.7	the earlier subject noun or pronoun	0.7

Separate the fields with tabs, as in that line, not in the worked examples' layout.
