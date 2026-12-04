# End to end

One of the [findings](README.md), whose index lists every section by number and defines the terms used here.

What the model makes of a token, read through the one matrix that spans it: the S-lens's last target (§28).

### §28. Token rows read end to end

**Setup** (`checks/token_rows.py`; the released lenses, fp32 on an M5 Max). The S-lens's last `out` target is
`T = (1/N) Σ_t Σ_{s≤t} ∂h_final(t)/∂e(s)`: the same double sum over valid position pairs that an R-lens seeded at
`h_final` and read at the embeddings would take, so every released S-lens holds the model's end-to-end token map. Read
forward, a token's centred embedding row goes through it and is read as the R-lens reads a write, `W_U (γ ⊙ norm(T x_v))`,
z-scored per output token over every kept row: what the token makes the model say, at its position and later. Read
backward, an output token's covector `γ ⊙ W_U[u]` is pulled back through `T` and read against the centred embeddings (z
per input token over every kept output token): which input tokens make the model say it. The logit lens (`T = I`) is the
comparison; `T − I`, the part through the blocks, reads like `T`. Qwen3-1.7B (tied embeddings) and Qwen3-8B (untied), 51
rows and 30 output tokens chosen by hand.

- **Through `T` a token reads as what it leads to.** In the 1.7B, where the logit lens returns a token's own spellings and
  translations, ` Paris` reads `Philippe`, `France`, `François`, `Julien`; ` Trump` `Ivanka`, `Melania`, `Biden`, `Elon`;
  ` God` `Almighty`, `Jesus`, `prayed`, `Bible`; `(` closing brackets (`%)`, `}):`, `++)`); ` because` `因为他们`,
  `就是因为`. Backward, ` king` is made by `kingdom`, `throne`, `royal`, `crown`, ` doctor` by `medical`, `medicine`,
  `patient`, `surgery`, and ` assistant`, through `T − I`, by `-ographer`, `reviewer`, `learner`, `guide`, `graduate`.
- **In the untied 8B the logit lens reads an embedding row as noise, and `T` reads it:** ` dog` → `puppies`, `puppy`,
  `sled`, `kennel`; ` cancer` → `leukemia`, `tumor`, `chemotherapy`; ` Python` → `Flask`, `Django`, `CentOS`, `MongoDB`;
  `1` → the other digits; ` the` → `usual`, `opposite`, `longest`, `earliest`. Backward is noisier: ` money` ← `Dollar`,
  `pays`, `bills`, `cash` and ` computer` ← `FPGA`, `hexadecimal`, `LAN`, `IBM`, but ` sorry` ← `Yeah`, `excuse` and
  accented fragments (`’é`, `sé`, `qué`) that recur across output tokens.
- **What doesn't read:** the chat template's tokens (noise past the template's own tokens), word pieces (`ing`, ` un`) and,
  in the 8B, a few words (` honest`).
- **A cut is no substitute for `T`.** The composite through layer `L`, `J_out[L] K_out[L]` (the R-lens from there after
  the S-lens to there), sits 0.25-0.36 (relative Frobenius) from `T` at L1-L21 in the 1.7B and 0.15-0.48 in the 8B, and
  0.06-0.08 next to the end. The lenses are fitted apart, and an average of products over positions isn't a product of
  averages.

**What post-training changed in these reads** (`checks/post_training.py --parts tokens`: each model through its own
lenses; Pearson r between the two models' reads of a token, over output tokens forward and over input tokens backward,
through `d × d` Grams).
- **The rows barely move:** through the logit lens r is 0.99 at the median both ways, lowest for whitespace and the chat
  template, whose unembedding rows move most (backward r 0.81-0.87 in the 8B).
- **What the blocks make of them moves more:** forward through `T`, median r 0.88 in the 8B (0.53 at the 1st percentile)
  and 0.89 in the 1.7B (0.73 at the 10th).
- **By eye most of that move is language.** The bases' forward reads land on a concept's Chinese tokens (` dog` → `小狗`,
  `犬`, `狗`; ` think` → `我觉得`, `好像`), the post-trained models' on its English ones (` dog` → `puppies`, `puppy`,
  `dogs`). Han characters fill 58% of the 8B-Base's reads (top 16) of 2,000 frequent tokens without them and 63% of the
  1.7B-Base's, against 10% and 16% after post-training (20% of kept tokens).
- **A few words change sense.** In the 8B, ` sorry` reads sadness and discomfort in the base (`哭`, `伤心`, `感冒`, `疼`)
  and apology after (`ashamed`, `apologize`, `apologized`); ` cannot` gains refusal (`refusal`, `barred`, `deny`,
  `refuse`); ` delve` reads the register it is known for (`captivating`, `intricate`, `meticulous`, `Mastery`), which
  the base reads in Chinese (`洞察`, `精湛`, `精通`).
- **Backward, Chinese output tokens lose their sources.** More than a tenth of the 8B's frequent output tokens have negative r,
  most of them Chinese characters. The base reads each from itself and its English counterpart (`尾` from `尾`, `tail`,
  `.tail`; `底` from `-bottom`, `BOTTOM`; `算` from `算`, `.calc`, `计算`), and the post-trained model's reads of them
  are noise.

**Limits.** Two models' lenses of record, fitted on English DCLM; rows chosen by hand. `T` averages over positions and
offsets, so a read is what a token tends to lead to over a document, not at the next position. The z-scores rank tokens
by how specifically a row raises them, so a Han share describes the map, not what the model samples. An r between two
models' reads compares their own lenses' maps. Compact outputs are `data/summary/token_rows_<model>.*` and
`post_training_<model>.*` (`tokens`).
