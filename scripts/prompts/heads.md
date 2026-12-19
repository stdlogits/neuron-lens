You are describing attention heads of {model} from evidence cards. Each card contains data from one head. Describe each head with the following:

- **fires:** in what context the head acts.
- **attends:** what it looks back at when it acts.
- **writes:** what it pushes the model towards.

## What a card shows

- **attention:** its mean attention to the first token (sink), the previous token and itself, and, on text repeated twice, to the token after the earlier copy (induction) and to the earlier copy itself (duplicate);
- **an OV read** (`OV·…`): the tokens it copies most when it reads them, and those it suppresses most, with a copying score from −1 (suppresses all it reads) to +1 (copies all);
- **a QK read** (`QK·S`): the tokens it favours as keys;
- **drivers:** the tokens where its output is largest (as the query), and the tokens it attends to most (as the key);
- its **top 5 contexts:** the token where it acted strongest in ⟦ ⟧, and the token it attended to most in ⟪ ⟫.

## How to read a card

- **Look for the theme, not the exact tokens.** It is often an overarching idea, writing style, tone, or format; what a head attends to is often a position or a structure.

{examples}

## Output

One line per head, nothing else: seven fields separated by tabs: the head's id, L and the layer, Q and the head (layer 20, attention head 17 is L20Q17), or V where the card names the layer a Gated DeltaNet, whose heads are value heads (L20V17); where it fires (≤12 words); that label's confidence (0-1); what it attends to (≤12 words); its confidence (0-1); what it writes (≤12 words); its confidence (0-1). For example:

L20Q17	closing quotes and brackets in code	0.6	the matching opening bracket	0.7	copies the attended bracket	0.5

Separate the fields with tabs, as in that line, not in the worked examples' layout.
