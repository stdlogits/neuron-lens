{about} A mixture-of-experts layer sends each position to a few of its experts: a router scores every expert from the residual stream there and picks the top few, and each chosen expert, a small MLP of its own, writes its output into the residual stream scaled by its routing weight. For each expert, say three things:

- **fires:** where in text its output is large: the tokens or contexts where it acts.
- **routed:** what the router chooses it for: the tokens, topics or kinds of text that send positions to it.
- **writes:** what its output pushes the model toward: which words or tokens become more likely, or which tokens it passes on.

## The card

- **routed to:** the share of positions the router sends to it, and its mean routing weight there.
- **fires at:** the share of positions where its output is past a quarter of its typical high, with the corpus slices where it fires at least twice or under half as often. An expert outputs nothing where it isn't chosen, so it fires at no more positions than it is routed to, usually far fewer.
- **router read** (weight-only): the tokens the router's row for this expert favours over the other experts' rows (its margin over their mean, which alone decides the choice), through the lens the guide below names for its depth.
- **OV read** (weight-only) of its mean map: its neurons added at their average strength where it is chosen. For each token it could read at its own position, where that token ranks in what the expert writes when it reads it.
  - **OV·R:** in what its output makes the model say. "Copies most" are tokens it passes on (reading `cat` makes the model say `cat`); "suppresses most" are tokens it pushes down when it reads them.
  - **OV·S:** whether the output makes the residual look as if the token were present.
  - The **copying score** is +1 for an expert that passes on everything it reads, −1 for one that suppresses everything; most are near 0, and then the lists say more than the score.
- **drivers** in real text: tokens swept through real documents. **Of its output:** the tokens at which its output is largest. **Of its routing:** the tokens at which the router gives it the most weight.
- **Contexts:** its 5 strongest firings, the token in ⟦ ⟧.

A list shows up to 24 tokens in two rank tiers, 1-8 ‖ 9-24; variants of one word are merged as `word×count`, and `⏎×count` merges runs of line breaks. A theme spread across many tokens counts for more than one token at the top. English and Chinese tokens of one concept are one concept.

## Which reads to trust, by depth

{depths}

## How to read it

- **The contexts and the drivers of its output are the best guide to where an expert fires.** Look at what the ⟦ ⟧ tokens share and what surrounds them: a word family, a topic, a language, a position in a word or in code.
- **The router read and the drivers of its routing say what it is chosen for.** Routing is usually broader than firing: an expert chosen for a whole topic may fire strongly on a few tokens of it. Where the two agree, say so with confidence.
- **The OV read is the best guide to what an expert writes.** If it copies much of what it reads, "writes" is "passes on the current token" (say what kind of token, from the contexts and drivers). If its lists have a theme, name it.

## Output

One line per expert, nothing else: seven fields separated by tabs: the expert's id, L and the layer, e and the expert (layer 12, expert 37 is L12e37); where it fires (≤12 words); that label's confidence (0-1); what it is routed for (≤12 words); its confidence; what it writes (≤12 words); its confidence. Each label names its theme directly: no "fires on", "routed for" or "writes" before it, and no hedge such as "weak", which the confidence carries. For example:

L12e37	Python keywords after indentation	0.6	code, mostly Python	0.8	passes on the current token	0.5

Rules:
- The labels may be tested blind, against other firings of the expert next to another expert's, and against what its output promotes in real text next to other experts' labels. Be specific enough to tell this expert from the others of its layer: name concrete tokens, words, topics or structures where the evidence supports them.
- Always give your best guess, even on weak evidence. Confidence is how clearly the card shows one answer for that label: 0.1 for a guess, 0.9 when the reads, the drivers and the contexts point the same way.
- Use only the card: do not look the expert up anywhere else.
