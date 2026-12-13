# Query neurons rated blind against rotated units

`scripts/checks/query_blind.py` (findings §34): 192 cards (Olmicro-2.7B-base, Olmicro-275M-base), raters claude-opus, claude-sonnet, gemini-hydrogen, gemini-neon. AUC: the chance a random native unit outrates a random rotated one (ties half), with a bootstrap 95% interval over cards; pooled: each card's mean over raters.

## Olmicro-2.7B-base: 48 native, 48 rotated

| rater | native writes / reads / overall | rotated writes / reads / overall | ≥ 4 overall, native / rotated | AUC [95%] |
|---|---|---|---|---|
| claude-opus | 3.04 / 2.81 / 2.69 | 2.67 / 2.58 / 2.40 | 21% / 2% | 0.60 [0.49, 0.70] |
| claude-sonnet | 3.00 / 2.69 / 2.62 | 2.90 / 2.58 / 2.44 | 17% / 6% | 0.58 [0.47, 0.69] |
| gemini-hydrogen | 2.48 / 2.48 / 2.31 | 2.04 / 1.98 / 1.79 | 17% / 4% | 0.62 [0.52, 0.73] |
| gemini-neon | 2.85 / 2.81 / 2.75 | 2.50 / 2.60 / 2.10 | 27% / 2% | 0.66 [0.55, 0.76] |
| pooled | 2.84 / 2.70 / 2.59 | 2.53 / 2.44 / 2.18 | 15% / 2% | 0.64 [0.52, 0.74] |

## Olmicro-275M-base: 48 native, 48 rotated

| rater | native writes / reads / overall | rotated writes / reads / overall | ≥ 4 overall, native / rotated | AUC [95%] |
|---|---|---|---|---|
| claude-opus | 3.25 / 2.98 / 2.67 | 2.60 / 2.38 / 2.06 | 12% / 4% | 0.69 [0.59, 0.79] |
| claude-sonnet | 3.23 / 2.67 / 2.60 | 2.62 / 2.33 / 2.23 | 15% / 4% | 0.62 [0.52, 0.73] |
| gemini-hydrogen | 2.81 / 2.71 / 2.48 | 2.04 / 1.98 / 1.73 | 17% / 0% | 0.69 [0.59, 0.78] |
| gemini-neon | 3.23 / 3.17 / 2.96 | 2.58 / 2.48 / 2.15 | 33% / 10% | 0.70 [0.59, 0.80] |
| pooled | 3.13 / 2.88 / 2.68 | 2.46 / 2.29 / 2.04 | 8% / 0% | 0.71 [0.59, 0.80] |

## pooled: 96 native, 96 rotated

| rater | native writes / reads / overall | rotated writes / reads / overall | ≥ 4 overall, native / rotated | AUC [95%] |
|---|---|---|---|---|
| claude-opus | 3.15 / 2.90 / 2.68 | 2.64 / 2.48 / 2.23 | 17% / 3% | 0.64 [0.56, 0.72] |
| claude-sonnet | 3.11 / 2.68 / 2.61 | 2.76 / 2.46 / 2.33 | 16% / 5% | 0.60 [0.52, 0.67] |
| gemini-hydrogen | 2.65 / 2.59 / 2.40 | 2.04 / 1.98 / 1.76 | 17% / 2% | 0.65 [0.58, 0.72] |
| gemini-neon | 3.04 / 2.99 / 2.85 | 2.54 / 2.54 / 2.12 | 30% / 6% | 0.68 [0.60, 0.75] |
| pooled | 2.99 / 2.79 / 2.64 | 2.49 / 2.36 / 2.11 | 11% / 1% | 0.67 [0.60, 0.75] |

Rater agreement, Spearman on overall:

- claude-opus ~ claude-sonnet: 0.64 (n 192)
- claude-opus ~ gemini-hydrogen: 0.67 (n 192)
- claude-opus ~ gemini-neon: 0.71 (n 192)
- claude-sonnet ~ gemini-hydrogen: 0.62 (n 192)
- claude-sonnet ~ gemini-neon: 0.51 (n 192)
- gemini-hydrogen ~ gemini-neon: 0.78 (n 192)

Pooled overall by layer, native / rotated:

- Olmicro-2.7B-base L0: 2.42 / 2.17
- Olmicro-2.7B-base L3: 2.54 / 2.00
- Olmicro-2.7B-base L8: 2.08 / 2.33
- Olmicro-2.7B-base L12: 2.25 / 1.62
- Olmicro-2.7B-base L16: 2.75 / 2.12
- Olmicro-2.7B-base L20: 2.62 / 2.54
- Olmicro-2.7B-base L25: 3.38 / 2.54
- Olmicro-2.7B-base L28: 2.71 / 2.12
- Olmicro-275M-base L0: 2.29 / 2.46
- Olmicro-275M-base L1: 2.71 / 1.71
- Olmicro-275M-base L2: 2.54 / 1.75
- Olmicro-275M-base L3: 2.00 / 1.71
- Olmicro-275M-base L5: 2.71 / 2.17
- Olmicro-275M-base L6: 3.00 / 2.04
- Olmicro-275M-base L7: 3.58 / 2.08
- Olmicro-275M-base L8: 2.58 / 2.42

Native units' pooled overall against their rates (Spearman):

- write_rate: 0.19 (n 96)
- read_rate: 0.26 (n 96)
- lift_M_k: 0.29 (n 96)
- lift_M_q: 0.31 (n 96)
- lift_S_k: 0.10 (n 96)
- lift_S_q: 0.29 (n 96)

Native units rated lowest:

- kuemy Olmicro-2.7B-base L12 native, pooled 1.00: claude-opus 1: no clear pattern | claude-sonnet 1: no clear pattern | gemini-hydrogen 1: no clear pattern | gemini-neon 1: no clear pattern
- 76khp Olmicro-2.7B-base L12 native, pooled 1.00: claude-opus 1: no clear pattern | claude-sonnet 1: no clear pattern | gemini-hydrogen 1: no clear pattern | gemini-neon 1: no clear pattern
- buqzy Olmicro-2.7B-base L28 native, pooled 1.00: claude-opus 1: no clear pattern | claude-sonnet 1: no clear pattern | gemini-hydrogen 1: no clear pattern | gemini-neon 1: no clear pattern
- g25zs Olmicro-275M-base L6 native, pooled 1.00: claude-opus 1: loose clause-final content words written; reads heterogeneous; no clear pattern | claude-sonnet 1: no clear pattern | gemini-hydrogen 1: no clear pattern | gemini-neon 1: no clear pattern
- 8p47d Olmicro-2.7B-base L0 native, pooled 1.25: claude-opus 2: Read at the word before 'to'/'or' (live up to, stressed or) from distant writers; writes word-final pieces | claude-sonnet 1: no clear pattern | gemini-hydrogen 1: no clear pattern | gemini-neon 1: no clear pattern
- rnuru Olmicro-275M-base L0 native, pooled 1.25: claude-opus 2: writes agent plurals and ellipsis dots loosely; read at mid-word continuation pieces | claude-sonnet 1: no clear pattern | gemini-hydrogen 1: no clear pattern | gemini-neon 1: no clear pattern

Rotated units rated highest:

- 3y8hd Olmicro-2.7B-base L25 rotated, pooled 4.50: claude-opus 5: The space or $ token right before a number (at 3,000; cost $4,000): stored and read there | claude-sonnet 5: Space or currency symbol right before a number; read back at that spot to predict the numeral. | gemini-hydrogen 4: Fires on spaces or '$' before numbers and reads immediately, promoting 'while' | gemini-neon 4: Writes and immediately self-reads at spaces and '$' tokens directly preceding numbers.
- s78vq Olmicro-275M-base L0 rotated, pooled 3.75: claude-opus 4: word-internal pieces: stores a multi-token word's opening piece, read immediately to complete it | claude-sonnet 4: stores first fragment of a split word, read back at its continuation token (copy of previous token) | gemini-hydrogen 3: Mid-word subword continuations, written and immediately read at lag 0 | gemini-neon 4: Immediately writes and self-reads (0 back) on continuation subwords of multi-token words; tuning curves are noisy.
- 2bc2z Olmicro-2.7B-base L25 rotated, pooled 3.50: claude-opus 3: Numbers and 'up to': read at 'up' and century numerals (18th), promoting 'to'; writes at digits | claude-sonnet 4: Numerals and number pieces (18th, 0-0, 'up to'); read at the next digit or 'up' from the preceding token. | gemini-hydrogen 4: Stores numbers and reads on numbers or 'up' in numeric ranges, promoting 'to' | gemini-neon 3: Writes on numbers and quantity bounds; immediately reads back at digits and 'up' before 'to', promoting 'to'.
- 4heam Olmicro-2.7B-base L8 rotated, pooled 3.25: claude-opus 3: Verb frames: stores the determiner after a verb; read at the completing preposition (convert X into, interpret X as) | claude-sonnet 4: Determiners and possessives (the, their, his, our); read at prepositions and complementizers before such a determiner. | gemini-hydrogen 3: Stores determiners and possessives; read shortly after at prepositions and clauses | gemini-neon 3: Stores verb plus definite/possessive determiner at object start; reads after the NP at complement prepositions like 'into', 'from', 'as'.
- myfuw Olmicro-275M-base L3 rotated, pooled 3.25: claude-opus 3: read at 'in' after superlatives ('largest in', 'most expensive in history'), retrieving 'ever'; writes transitive verbs | claude-sonnet 4: writes transitive verbs before their object; reads at 'in' after superlatives ('the longest in', 'largest in') | gemini-hydrogen 3: Writes nouns after verbs; reads at superlatives ('longest in', 'most expensive in') promoting 'ever' | gemini-neon 3: Reads in superlative or negative-polarity phrases to promote 'ever'/NPI tokens; writes loosely on verbs and superlatives.
- ueu8x Olmicro-275M-base L5 rotated, pooled 3.25: claude-opus 3: coordination: writes the final conjunct before punctuation; read at the continuation after a comma ('or', 'particularly') | claude-sonnet 3: writes second conjunct word after 'and'; reads at comma/'or'/'and' continuing a coordinated list | gemini-hydrogen 3: Writes near clause endings/punctuation; reads at coordinating or elaborating conjunctions | gemini-neon 4: Writes at clause or coordinated-phrase ends before punctuation; reads shortly after at coordinating or elaborative conjunctions.
