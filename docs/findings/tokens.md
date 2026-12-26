# End to end

One of the [findings](README.md), whose index lists every section by number and defines the terms used here.

What the model makes of a token, read through the one matrix that spans it up to the last block: the S-lens's target at the
penultimate layer (§28).

### §28. Token rows read end to end

**Setup** (`checks/token_rows.py`; the lenses of record, fp32 on an M5 Max). The S-lens's `out` target at the
penultimate layer is `T = (1/N) Σ_t Σ_{s≤t} ∂h_⋆(t)/∂e(s)`, with `h_⋆` that layer's output, the R-lens's target (§30):
the same double sum over valid position pairs that an R-lens seeded at `h_⋆` and read at the embeddings would take, so
every S-lens holds the model's token map up to the last block. Read forward, a token's centred embedding row goes
through it and is read as the R-lens reads a write, `W_U (γ ⊙ norm(T x_v))`, z-scored per output token over every kept
row: what the token makes the model say, at its position and later. Read backward, an output token's covector
`γ ⊙ W_U[u]` is pulled back through `T` and read against the centred embeddings (z per input token over every kept
output token): which input tokens make the model say it. The catalog's token reads (`pipeline/tokens.py`) are these. The
logit lens (`T = I`) is one comparison; `T − I`, the part through the blocks, reads like `T`. The other is the whole
model's map, the S-lens's last `out` (`T` followed by the last block's averaged map; `token_rows.py --whole`).
Qwen3-1.7B (tied embeddings) and Qwen3-8B (untied), 51 rows and 30 output tokens chosen by hand.

- **Through `T` a token reads as what it leads to.** In the 1.7B, where the logit lens returns a token's own spellings and
  translations, ` Paris` reads `France`, `French`, `franc`, `Jean`; ` Trump` `Biden`, `Donald`, `Hillary`, `COVID`;
  ` God` `Jesus`, `spiritually`, `Bible`; ` Monday` the other weekdays; `(` closing brackets (`):`, `)}`, `?)`).
  Backward, ` king` is made by `kingdom`, `lord`, `throne`, `royal`, ` doctor` by `medical`, `hospital`, `medicine`,
  `surgery`, and ` assistant` by `助理`, `.reader`, `professional`, `teacher`, `delegate`.
- **In the untied 8B the logit lens reads an embedding row as noise, and `T` reads its topic in common words:** ` dog` →
  `animal`, `dogs`, `house`; ` cancer` → `onc`, `health`, `ill`, `medical`, `drug`; ` Python` → `programming`, `tools`,
  `version`; ` Monday` → the other weekdays; `1` → the other digits. Backward it is more specific: ` dog` ← `dogs`,
  `cats`, `fur`, `sheep`; ` money` ← `钱`, `dollar`, `pays`; ` computer` ← `电脑`, `programmer`, `计算机`; ` doctor` ←
  `医生`, `医院`, `病人`; ` war` ← `战争`, `weapon`. Chinese sources are translations: they hold 8-18% of the backward
  reads' top 16 (kept tokens: 20%).
- **The last block adds specific associates and noise.** Through the whole model's map the 8B's forward reads narrow to
  specific associates (` dog` → `puppies`, `puppy`, `sled`, `kennel`; ` cancer` → `leukemia`, `tumor`, `chemotherapy`;
  ` Python` → `Flask`, `Django`, `CentOS`, `MongoDB`) and gain noise: the chat template's tokens read as hex bytes
  (`xCF`, `xBF`), Han characters enter (` cozy` → `漫步`, `氛围`, `温馨`), and backward, accented fragments (`’é`, `sé`,
  `qué`) recur across output tokens (` doctor` ← `qué`, `ulin`, `’é`), which the 8B-Base's whole map doesn't show
  (` dog` ← `dog`, `vet`, `pets`, `fur`). In the 1.7B it adds mostly Han (` Monday` →
  `上午`, `周二`, `周一`; ` because` → `因为他们`, `就是因为`). This is §30's lean in the token map; whether the 8B's
  specific associates are the last block's computation or its averaged map's sharpening, these reads can't say.
- **What doesn't read:** in the 8B, the chat template's tokens (`<|im_end|>` → `辆车`, `看你`, `很重要`), which the
  1.7B reads as the template's other tokens; word pieces (`ing`, ` un`); function words backward (` the`, `.`, ` not`);
  and a few 8B words (` Claude` → `(?`, `(...)`; ` sorry` ← `again`, `yeah`, `too`).
- **A cut is no substitute for `T`.** The composite through layer `L`, `J_out[L] K_out[L]` (the R-lens from there after
  the S-lens to there), sits 0.28-0.42 (relative Frobenius) from `T` at L1-L21 in the 1.7B and 0.15-0.49 at L1-L27 in
  the 8B, and 0.14 next to the end in both. The lenses are fitted apart, and an average of products over positions isn't
  a product of averages.

**What post-training changed in these reads** (`checks/post_training.py --parts tokens,tokens_whole`: each model through
its own lenses; Pearson r between the two models' reads of a token, over output tokens forward and over input tokens
backward, through `d × d` Grams).
- **The rows barely move:** through the logit lens r is 0.99 at the median both ways, lowest for whitespace and the chat
  template, whose unembedding rows move most (backward r 0.81-0.87 in the 8B).
- **Through `T` the reads keep their sense:** median r 0.94 forward in the 8B (0.66 at the 1st percentile) and 0.93 in
  the 1.7B (0.84 at the 10th), 0.89 backward in the 1.7B. ` delve` reads its register in both 8Bs (`intricate`,
  `meticulous`, `insightful`), and ` refuse`, ` apologize`, ` honest`, ` illegal` read alike before and after. What
  moves is the template (the 1.7B-Base reads its four template tokens alike, as one another; after, `<|im_end|>`, r
  0.17, reads itself and Cyrillic letters) and the 8B's role token `assistant` (r 0.70: its own family, `Assistant`,
  `assistants`, `-manager`, in the base; formatting after, `]]\n\n`, `):\n\n`).
- **Through the whole map the move is language, and it sits in the bases' last block.** There median forward r falls to
  0.88 in the 8B and 0.89 in the 1.7B (0.70 backward in the 1.7B), and the bases' reads land on a concept's Chinese
  tokens (` dog` → `小狗`, `犬`, `狗`; ` think` → `我觉得`, `好像`), the post-trained models' on its English ones: Han
  characters fill 58% of the 8B-Base's forward reads (top 16) of 2,000 frequent tokens without them and 63% of the
  1.7B-Base's, against 10% and 16% after post-training. Through `T` they fill none of either 8B's and 3% of either
  1.7B's (kept tokens: 20%). So the bases' last block, averaged, sends a concept to its Chinese tokens, and
  post-training takes most of that out. The sense changes the whole map shows are mostly the same move (the 8B's
  ` sorry` reads sadness in Chinese in the base, `哭`, `伤心`, `疼`, and apology after), with one exception by eye:
  ` cannot` gains refusal (`refusal`, `barred`, `deny`, `refuse`), which neither 8B reads through `T`.
- **Backward, about a tenth of the 8B's frequent output tokens have negative r** through either map. Through `T` the
  lowest are code words (` lib`, ` prefix`, ` socket`, ` dictionary`, ` font`), which the base reads from their own
  spellings (`_prefix`, `(prefix`; `sockets`, `_socket`) and the post-trained model mostly from noise; through the whole
  map, Chinese characters, which the base reads from themselves and their English counterparts (`尾` from `尾`, `tail`,
  `.tail`). An r over every input token weighs the bulk of a read, not its top: ` anybody` has r −0.70 while both
  models' top reads are its own family (`nobody`, `Everybody`, `Whenever`).

**Limits.** Two models' lenses of record, fitted on English DCLM; rows chosen by hand. `T` averages over positions and
offsets, so a read is what a token tends to lead to over a document, not at the next position. The z-scores rank tokens
by how specifically a row raises them, so a Han share describes the map, not what the model samples. An r between two
models' reads compares their own lenses' maps. Compact outputs are `data/summary/token_rows_<model>[-whole].*` and
`post_training_<model>.*` (`tokens`, `tokens_whole`).
