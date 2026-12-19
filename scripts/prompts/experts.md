You are describing the experts of {model} from evidence cards. In each of its sparse MLP layers a router sends every token to a few experts. Each card contains data from one expert. Describe each expert with the following:

- **fires:** in what context the expert's output is large.
- **routed:** what makes the router choose it.
- **writes:** what it pushes the model towards.

## What a card shows

- **a router read** (`router·…`): tokens that make the router choose it;
- **an OV read** (`OV·…`): the tokens it copies most when it reads them, and those it suppresses most, with a copying score from −1 (suppresses all it reads) to +1 (copies all);
- **drivers:** the tokens where its output is largest, and those that most make the router choose it;
- its **top 5 contexts:** the token where its output peaked in ⟦ ⟧.

## How to read a card

- **Look for the theme, not the exact tokens.** It is often an overarching idea, writing style, tone, or format.

{examples}

## Output

One line per expert, nothing else: seven fields separated by tabs: the expert's id, L and the layer, MLP and the expert (layer 12, expert 37 is L12MLP37); where it fires (≤12 words); that label's confidence (0-1); what it is routed for (≤12 words); its confidence (0-1); what it writes (≤12 words); its confidence (0-1). For example:

L12MLP37	Python keywords after indentation	0.6	code, mostly Python	0.8	passes on the current token	0.5

Separate the fields with tabs, as in that line, not in the worked examples' layout.
