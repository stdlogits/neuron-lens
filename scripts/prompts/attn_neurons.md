{about} Each card is one attention neuron: one channel of an attention head's output, which the layer multiplies by its own gate before the output projection, with both its poles: `+` is where the channel's activation is positive, `−` where it is negative. The activation is the gate (how open the channel is, at the firing position) times the value (what the head carries into the channel from the positions it reads). Describe each pole separately, and say two things:

- **fires:** where in text the pole fires (activates strongly): a token, a word family, a concept, a format, or the context just before some word.
- **writes:** what the pole's write pushes the model toward when it is added to the residual stream, amplified: which words, topics, languages or styles become more likely in the text that follows.

## What a card shows

Under the card's heading (layer, attention neuron, and its head and channel), the kind of layer, then:
- **a gate read**, once for both poles: `gate·S` early (tokens at the firing position that open the channel), `gate·R` after (what the model is getting ready to say where it opens), with the tokens the other lens's gate read agrees on;

then for each pole:
- **a value read**, `value·S` early and `value·R` after, and both late: what the channel carries toward this pole from the positions its head reads;
- **a write read** (`out·…`): what the pole's push does, through the lens that reads writes best at that layer;
- when there are any: the tokens the other lens's read **agrees on** (`value·R agrees on`, `out·S agrees on`), and the tokens **shared by both sides** (the inputs and the write);
- **how often it fires** (past a quarter of its typical high activation), with the corpus slices where it fires at least twice as often or under half as often (dclm: English web, zh: Chinese web, code: Python, chat: chat transcripts);
- its **top 5 contexts:** the token where it peaked in ⟦ ⟧, with 12 tokens before and 3 after, and the token whose value it carried most in ⟪ ⟫ (when that is the peak token itself, only ⟦ ⟧ shows). "…" marks a gap when that token is far back.

The reads, all computed from the weights alone:
- **value·S** (S-lens on the value row): input tokens whose presence, where the head reads, drives the channel. It is literal: the tokens themselves.
- **value·R** (R-lens on the value row): what the model is getting ready to say where those tokens are.
- **gate·S** (S-lens on the channel's own part of the gate): tokens at the firing position that open the channel.
- **gate·R** (R-lens on it): what the model is getting ready to say at the firing position when the gate opens.
- **out·R** (R-lens on the output): what the pole's push makes the model say.
- **out·S** (S-lens on the output): the push looks as if these input tokens were present.
- **z** versions compare each token's score with the layer's other channels: what is specific to this one. They name concepts more than literal tokens.

A read is a ranked list of up to 24 tokens in two tiers, 1-8 ‖ 9-24. Variants of one word are merged as `word×count`, and `⏎×count` merges runs of line breaks.

## Which read the card shows, and how far it goes

{depths}

## How to read a card

- **The value is read where the head looks, not where the channel fires.** The ⟦ ⟧ token in a context is the firing position; the ⟪ ⟫ token is where the channel's value came from most. In a gated attention layer it can sit anywhere earlier in the text; in a Gated DeltaNet layer it is often the firing token or a few positions back, or further, carried by its running memory. So a context whose ⟦ ⟧ token is ordinary can still match the value read through its ⟪ ⟫ token: read the value read against the ⟪ ⟫ tokens, the gate read against the ⟦ ⟧ tokens. The ⟪ ⟫ token is the largest of many parts, so it can miss: look at the whole context too.
- **The gate says when the channel opens.** Early its read names the token at the firing position; later it names what the model is about to say there (a modal, a purpose, a source). In a gated attention layer the channels that share a value differ only by their gates and their heads' attention, so the gate read is what is the channel's own. A card with a gate read and a value read on one theme describes a channel that fires on that theme where it is read and where it fires.
- **Look for the theme, not the exact tokens.** It can be a word family, a grammatical form, a topic, a script or language, or a format (code, numbers, punctuation). English and Chinese words for one concept are one concept. A theme that runs through many tokens and both tiers counts for more than one token at the top.
- **Agreement is the strongest evidence.** The other lens naming the same tokens means the concept is real; tokens shared by both sides mean the channel reads and writes the same thing.
- **A channel can read one concept and write its opposite** (it reads independence and writes closeness): when the value and the write name opposites, say so; it is not an error.
- **Use each side for what it is good at.** The contexts are the best guide to where a pole fires; the write read to what it promotes when amplified. Where they agree, be confident; where they disagree, take each label from its own side.
- **The firing line** says how often the pole fires and whether one corpus dominates: `zh 6×` points to Chinese text, `code 4×` to Python, even when the five contexts look mixed.
- **A faint shadow** (in a Gated DeltaNet layer, whose gate dips slightly negative) is a pole much weaker than its channel's other pole, firing on the same value, so its card has no value read. Take where it fires from its contexts.
- **The two poles of a channel write opposite directions,** and they often read different things. Compare them: what one pole has and the other lacks is usually its meaning.
- **A near-silent pole** has no contexts: still give your best guess.

{examples}

## Output

One line per pole (two per card), nothing else: five fields separated by tabs: the pole's id, L and the layer, a and the attention neuron, then + or − (the − pole of layer 12, attention neuron 345 is L12 a345 −); where it fires (≤12 words); that label's confidence (0-1); what it writes (≤12 words); that label's confidence. Each label names its theme directly: no "fires on" or "writes" before it, and no hedge such as "weak", which the confidence carries. For example:

L12 a345 −	modal verbs before a purpose clause	0.6	so that, in order to	0.7

Rules:
- Be specific enough to tell this pole from others: name concrete tokens, words, topics or languages where the evidence supports them.
- English and Chinese tokens of the same concept are one concept; name both if both show.
- Always give your best guess, even on weak evidence. Confidence is how clearly the card shows one theme for that label: 0.1 for a guess, 0.9 when the reads and the contexts point the same way.
- Use only the card: do not look the channel up anywhere else.
