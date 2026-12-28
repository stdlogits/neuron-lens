You are describing K neurons of {model} from evidence cards. A K neuron is one key channel of an attention or bilinear Gated DeltaNet head (either a natural channel or an ICA-separated key channel): at some tokens it fires as a key so that later queries can match it and route information from that position. Each card contains data from one K neuron, which has two poles. Describe each pole separately, with the following:

- **fires:** in what context the pole's key fires at its own token.
- **matched:** what later query token or context matches this key.

## What a card shows

For each pole:
- **key reads** (`key·S`, and `key·R` where present): tokens that drive the key, through lenses that often catch different cases;
- **exact drivers** (`drivers`, where present): tokens that raise the key hardest in fixed contexts;
- its **top 5 contexts:** the token where the key fired strongest in ⟦ ⟧, and the later query token that matched it most in ⟪ ⟫; where it matched on itself or had no later match, only ⟦ ⟧ is shown.

## How to read a card

- **Look for the theme, not the exact tokens.** It is often an overarching idea, grammatical role, tone, or format.
- **"(only the layer's hub tokens)"** means the read held only tokens that recur across many of the layer's reads, so it says nothing of its own: weigh the pole's other evidence.
- **Keep the two sides apart.** `fires` is what the key sits on (⟦ ⟧, reads, drivers); `matched` is the later query that retrieves it (⟪ ⟫). If no clear matching pattern appears, say "unclear" with a low confidence rather than guess.

{examples}

## Output

One line per pole (two per card), nothing else: five fields separated by tabs: the pole's id, L and the layer, k and the K neuron, then + or − (the − pole of layer 12, K neuron 345 is L12 k345 −); where the key fires (≤12 words); that label's confidence (0-1); what later query matches it (≤12 words); that label's confidence (0-1). For example:

L12 k345 −	opening parentheses and brackets	0.8	closing punctuation or tokens inside the group	0.6

Separate the fields with tabs, as in that line, not in the worked examples' layout.
