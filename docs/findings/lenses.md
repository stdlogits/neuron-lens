# The lenses and the corpus

One of the [findings](README.md), whose index lists every section by number and defines the terms used here.

The two instruments the other sections use: lenses fitted on 1,000 web documents, and activations over 15M positions of
four kinds of text.

### §1. The lenses: stability and corpus dependence

**Setup.** Both lenses are fitted by `pipeline/fit_lenses.py` on the first 1,000 rows of DCLM-shuffled, 128 tokens each, in bf16 with
fp32 sums on one H100 (about 11.5 s a document per lens). The documents alternate between an even and an odd half; the
split-half difference is `‖even − odd‖ / ‖mean‖` (Frobenius) per layer. Neuron-by-neuron agreement is from
`checks/lens_compare.py` over 12 layers; the J-lens is Neuronpedia's (461 wikitext prompts).

**The halves agree.** The R-lens's split-half difference is 0.04-0.06 at L0-L18, 0.03 at L19-L22, 0.02 at L23-L27 and
0.01 or less from L28, as expected from two documents' estimates differing by 65% (`0.65/√500` ≈ 0.03). Its `mid`
target is within 0.01 of that; the S-lens is 0.00-0.05 (`mid`) and 0.01-0.05 (`out`), highest at L16-L20. Neuron by
neuron, the halves' write reads share the top token for 89-99% of neurons:

| layer | halves: top-1 agree | halves: top-10 overlap | R-lens vs J-lens: top-1 agree |
|---|---|---|---|
| L2 | 0.89 | 0.92 | 0.02 |
| L8 | 0.89 | 0.91 | 0.05 |
| L14 | 0.91 | 0.93 | 0.06 |
| L20 | 0.94 | 0.95 | 0.20 |
| L26 | 0.97 | 0.98 | 0.47 |
| L32 | 0.99 | 0.99 | 0.73 |

![Split-half difference of each lens by layer](../figures/04_lens_reliability.png)

- **The R-lens and J-lens disagree most where the R-lens predicts steering better** (L4-L23, §3).
- **RelP's rules lower the noise.** On a Qwen3-0.6B prototype of the S-lens (12 documents), RelP halved the split-half
  noise of the true-gradient version (L7: 0.15 against 0.26) and fit exact token footprints slightly better (R² +0.02-0.03
  from L1). On Qwen3-8B, RelP beats the true derivative on both sides (§3, §7).
- **Early writes share one direction.** At L2 the R-lens's top singular direction holds 0.78 of `J_L`'s energy and 0.95
  of a median write (0.27 at L5, 0.02 or less from L23). It reads `the, a, in, and` one way and code tokens
  (`startIndex`) the other. The halves agree there (0.89), so this is the early Jacobian, not noise; early neurons are
  read from their inputs instead (§7).
- **Raw reads have hub tokens**, the same few tokens at the top of many poles' reads: at L1, ` the`, ` in` and ` and`
  sit in 30-31% of write reads' top 10s. Layer-contrastive reads (`_z`), which z-score each token across the layer's
  poles, remove them.

**The corpus changes tokens, not concepts.** An R-lens fitted the same way on 500 UltraChat conversations in the chat
template (split-half 0.05-0.07 early, 0.01 late) was compared with the DCLM lens's 500-document halves, so both sides
carry the same noise; both are whole-model R-lenses (§30):

| layer | top-1 agree: chat vs DCLM (DCLM halves) | top-10 overlap |
|---|---|---|
| L0 | 0.40 (0.90) | 0.55 (0.93) |
| L2 | 0.31 (0.89) | 0.54 (0.92) |
| L8 | 0.42 (0.89) | 0.54 (0.91) |
| L16 | 0.51 (0.92) | 0.62 (0.94) |
| L24 | 0.78 (0.96) | 0.84 (0.97) |
| L34 | 0.96 (1.00) | 0.96 (1.00) |

- **Every causal score is the same.** Steering prediction (§3) is within 0.04 at every layer but L3 (0.06), ablation
  identical, persona names (§14) equal from L6 (the DCLM lens is better at L0-L5: 15% of names in the top 10 against 9%),
  fused personas within 0.02. The chat lens is no better on chat-format tests.
- **Clear neurons read the same concept in another order** (L8 mlp1931 +: 圣经, Bible, 基督徒, Scripture under both).
  **Weak, diffuse writes drift toward each corpus's register:** markdown bold and `...⏎` under chat, `...⏎⏎` and curly
  quotes under DCLM. Where a read's top probability is low, register tokens are the lens's, not the neuron's.

![A chat-fitted lens against the DCLM halves](../figures/05_chat_lens.png)

**Limits.** One fitting corpus of record and 128-token documents (length: §33). Split-half agreement measures stability within a
corpus, not freedom from it; the chat lens is one alternative.

### §2. Activations over 15M positions

**Setup.** `pipeline/activations.py`, one bf16 pass with eager attention (about 70 minutes on an RTX 4090) over every document
of four slices, up to 256 tokens each, from position 1: 15.4M positions in all.

| slice | source | documents | positions |
|---|---|---|---|
| dclm | DCLM-shuffled from row 1,000 (none in the lens corpus) | 40,000 | 9.46M |
| zh | FineWeb-2 `cmn_Hani` | 8,000 | 1.89M |
| code | codeparrot-clean Python | 7,990 | 1.98M |
| chat | UltraChat-200k `test_sft`, in the chat template | 8,000 | 2.04M |

Position 0 attends only to itself, so every kept token run alone gives each pole's exact value there. `rate` is the
share of positions past `act_top / 4`, from exact counts. Checked on Qwen3-0.6B against an unpadded fp32 brute force:
counts exact, sums within 0.2%, top values within 0.9%.

| layer | `act_top` | quiet (`act_top` < 0.05) | fires harder at position 0 than anywhere (> 2×) | zh-selective | code-selective |
|---|---|---|---|---|---|
| L0 | 0.86 | 0.00 | 0.28 (0.01) | 0.033 | 0.023 |
| L1 | 0.006 | 0.56 | 0.22 (0.17) | 0.101 | 0.006 |
| L2 | 0.011 | 0.61 | 0.70 (0.62) | 0.016 | 0.013 |
| L3 | 0.70 | 0.42 | 0.57 (0.51) | 0.019 | 0.027 |
| L4 | 2.94 | 0.09 | 0.12 (0.06) | 0.028 | 0.034 |
| L8 | 4.09 | 0 | 0.001 | 0.007 | 0.029 |
| L16 | 3.22 | 0 | 0.000 | 0.004 | 0.047 |
| L24 | 11.4 | 0 | 0.000 | 0.021 | 0.048 |
| L28 | 22.5 | 0 | 0.000 | 0.018 | 0.056 |
| L35 | 50.8 | 0 | 0.020 | 0.037 | 0.024 |

Selective: the pole's rate in that slice is at least 10× every other slice's, and above 1e-3.

![Activation scale and quiet poles by layer](../figures/06_activations.png)

- **Scale is flat at 3-5 from L5 to L21, then grows tenfold to L35**, with the residual stream's norm.
- **L1 is mostly near-silent:** 56% of its poles stay under 0.05 everywhere, position 0 included, like the dead early
  neurons Voita et al. (2023) found in OPT (there zero under ReLU; here near zero).
- **L2 and L3 work at position 0.** 62% and 51% of their poles fire there more than twice as hard as at any later
  position (L2: median 3.7 there against `act_top` 0.011). They do not start the attention sink (zeroing their output
  there leaves it, §9), and matter little downstream (the loss rises 0.5 nats on the token predicted at position 0, 0.01
  from the third). What they compute is open.
- **Language and code features sit at the ends of the network.** Chinese-selective poles are 1.6-10% of L0-L4 (the most
  at L1), 1.8-3.7% of L24-L35 and 0.4-0.8% of L6-L20, the U shape reported for language-specific neurons (Tang et al.
  2024). Code-selective poles are 3.8-5.6% of L10-L30. L29 mlp8134 + fires at 45% of Chinese positions and under 0.04%
  elsewhere: a language identity, not a word.
- **Chat-selective poles read as ChatGPT's register**, since UltraChat was generated by ChatGPT on both sides: L3 mlp6404 −
  fires on " delve" and " adhere", in user turns too; L28 mlp11134 + peaks on the year in "As of 20⟦2⟧1", the
  knowledge-cutoff hedge.
- **Rare poles are counted exactly:** `rate` is 0 for 0.65% of poles, all silent, and L8 mlp344 + (owls) fires at 1.8 per
  100,000 positions.
- **`act_top` is a tail statistic** and grows with the corpus (1.4-1.8× from 7,000 documents to 64,000): compare poles
  within one corpus.

**Limits.** 256 tokens per document under-samples long-range features, and top firings are one per document. Only the
DCLM slice is a uniform sample; the zh slice is largely traditional script, code is Python only, and chat is one
synthetic dataset.

### §30. Where the R-lens ends

**Setup.** On Qwen3-1.7B (28 layers), three R-lenses on the same 1,000 DCLM documents: the *whole-model* lens of the
earlier releases (`pipeline/fit_lenses.py --layers 28`, its target the last layer's output), the *penultimate* lens (`--layers 27`,
its target the residual entering the last block, read by the model's own final norm and unembedding; split-half 0.06 or
less at every layer), and the *composite*, the penultimate lens followed by the whole-model lens's map from that residual
to the last layer's output, `J_whole[26] @ J_pen[L]` (the unembedding pulled back through the last block's averaged map;
`checks/lens_ends.py`). Each ran the catalog's tests: `checks/reads_at_firings.py`, `checks/causal_lens.py score` (§3) and
the share of Han characters in each pole's R reads, under the read metric `s² ⊙ c`; and 48 sampled poles were read by eye
(`data/summary/lens_ends_sample_qwen3-1.7b.json`). Bands as the 1.7B's reads-at-firings summaries cut them (L0-L9,
L10-L15, L16-L27).

**The whole-model lens is the penultimate lens through one averaged map.** Averaging over positions factors across the
last block: the composite sits 0.5-5.5% (Frobenius) from the whole-model lens at every layer, against 23-38% for the
penultimate lens. It also scores as the whole-model lens does on every test below (`read_R` within 0.03 and `write_R`
within 0.005 at every layer, steering's median r within 0.01, the same pooled shares, as much Han: 0.36-0.48 in
`write_R_z` at L0-L15), and shares 7-10 of each sampled pole's top 10 write reads with it. So the last block's averaged map carries what tells the two apart, and no
linear hybrid keeps the penultimate lens's reads with the whole-model lens's late steering.

**By eye, the penultimate lens reads the same concepts in cleaner tokens,** and some noise reads turn legible (write and
read reads, `_z`):

| pole (fires on) | read | whole-model | penultimate |
|---|---|---|---|
| L4 mlp1675 − (titles of nobility) | write | 殿下, 陛下, 宫廷, 皇帝, 大臣, Duchess | 殿下, palace, lord, Prince, emperor, Baron |
| L12 mlp5409 − (hedges: maybe, might) | read | basics, 等方面的, FAQs, 还有很多, Besides | basic, may, AM, include, especially |
| L12 mlp2581 − (before `who`) | read | istrator, stown, incompetent, (handler | whom, Who, who, civilian |
| L14 mlp3717 − (unclear, technical nouns) | read | 最佳, 因果, 維, 歐, _unc | Amb, Unc, sensible, doubts, pragmatic |

From L16 the two mostly share 5-9 of their top 12.

**The tests,** whole-model → penultimate (`data/summary/reads_at_firings_qwen3-1.7b-{whole,penultimate,composite}`,
`causal_lens_ends_qwen3-1.7b`, `lens_ends_qwen3-1.7b`):

| test | L0-L9 | L10-L15 | L16-L27 |
|---|---|---|---|
| `read_R` names the pole's exact drivers (share at 5% FDR) | 0.16 → 0.38 | 0.22 → 0.28 | 0.26 → 0.42 |
| `write_R` promotes what follows a firing (share at 5% FDR) | 0.00 → 0.00 | 0.00 → 0.01 | 0.24 → 0.30 |
| steering at 1×, median over layers of the median r (§3) | 0.55 → 0.55 | 0.80 → 0.78 | 0.97 → 0.96 |
| Han characters in `write_R_z`'s top 16 (kept tokens: 0.20) | 0.35 → 0.09 | 0.42 → 0.12 | 0.26 → 0.20 |

- **`write_R`'s gain sits where the motor band starts,** L17-L20 (0.01-0.22 → 0.09-0.35 of poles).
- **Steering ties through L16** (within 0.02) and trails by 0.01-0.02 after; pooled over layers, the share of poles whose
  read predicts their steering is 0.25 → 0.24 at 1× and 0.33 → 0.30 at 4× (the logit lens: 0.09). Steering runs through
  the whole model, last block included, so late layers favour the whole-model lens by construction.
- **The Han lean is in the layer-contrastive reads.** Raw `write_R` holds 0.18-0.35 Han under either lens; `write_R_z`
  and `read_R_z` hold 0.31-0.46 under the whole-model lens at L0-L18 and 0.05-0.20 under the penultimate one, near the
  kept tokens' 0.20 from L18.
- **Token rows show the same lean** (§28). Through the whole model's map the token reads gain Han characters and, in the
  8B, hex-byte and accented-fragment noise; the bases' last block sends a concept to its Chinese tokens (58-63% Han, 0-3%
  at the penultimate layer). It also narrows the 8B's forward reads to specific associates (` cancer` → `leukemia`,
  `chemotherapy` where the penultimate map reads `health`, `medical`).

**On Qwen3-8B** (36 layers; the penultimate lens `--layers 35`), the same comparison, with `read_R` under the read
metric `S # Q⁻¹` in both arms, bands as the 8B's summaries cut them, and 24 sampled poles read by eye
(`data/summary/reads_at_firings_qwen3-8b{-whole,}`, `causal_lens_ends_qwen3-8b`, `lens_ends_qwen3-8b`,
`lens_ends_sample_qwen3-8b.json`):

| test | L0-L3 | L4-L8 | L9-L20 | L21-L35 |
|---|---|---|---|---|
| `read_R` names the pole's exact drivers (share at 5% FDR) | 0.11 → 0.15 | 0.22 → 0.31 | 0.23 → 0.27 | 0.30 → 0.33 |
| `write_R` promotes what follows a firing (share at 5% FDR) | 0.00 → 0.00 | 0.00 → 0.00 | 0.00 → 0.01 | 0.19 → 0.24 |
| steering at 1×, median over layers of the median r (§3) | 0.22 → 0.24 | 0.47 → 0.46 | 0.71 → 0.70 | 0.97 → 0.96 |
| Han characters in `write_R_z`'s top 16 (kept tokens: 0.20) | 0.25 → 0.06 | 0.32 → 0.11 | 0.34 → 0.14 | 0.24 → 0.20 |

- **The factoring holds:** the composite sits 0.5-7.4% from the whole-model lens, closest late, and the penultimate
  lens 20-36%.
- **`read_R` gains at every layer but two** (L1 ties, L32 drops 0.30 → 0.28), most at L3-L5 (0.07-0.24 → 0.17-0.38).
  `write_R`'s gain again sits where the motor band starts: L23-L25, 0.06-0.10 → 0.16-0.19 of poles.
- **Steering is within 0.04 at every layer**, the penultimate lens trailing by 0.01-0.03 from L15 to L34; pooled,
  0.24 → 0.20 of poles at 1× and 0.30 → 0.28 at 4× (the logit lens: 0.08 and 0.09).
- **Only the contrastive write reads lean to Chinese.** `write_R_z` holds 0.20-0.36 Han under the whole-model lens and
  0.04-0.24 under the penultimate one. `read_R` and `read_R_z` hold the same under both (`read_R_z` 0.14-0.26, near the
  kept tokens' 0.20), unlike the 1.7B's `read_R_z`, so `read_R`'s gain here is not a language shift.
- **By eye the two differ less than in the 1.7B.** From L20 a sampled pole's two `write_R_z` lists share 4-8 of their
  top 8 (before L16, 0-2); `read_R_z` shares 4-8 throughout. Where the earlier reads differ, the whole-model one often
  puts a concept partly in Chinese and the penultimate one reads it in English; poles that read as noise under one mostly
  read as noise under the other. One goes the other way: a concept in Chinese under the whole-model lens, fragments under
  the penultimate.

| pole (fires on) | `write_R_z`, whole-model | penultimate |
|---|---|---|
| L8 mlp5271 − (imperative `see`, `hear`) | hearing, Seeing, 玹, 听到, tie, 能看到, Hear | hearing, hear, vision, See, heard, Seeing, tied |
| L20 mlp1228 + (blanks, postponed and optional items) | 独立, 即使, independents, 獨立, Independ, 非, 不只是 | independent, independents, Independ, 独立, independ, 獨立, 即使 |
| L23 mlp2816 + (comparatives before `than`) | 莫过于, 足够, 不算, 还算, resent, ossed, fairly | 足够, fairly, 莫过于, Quite, Enough, 不算, 够 |
| L16 mlp4339 − (academic degrees, theses) | 之人, 个体, 第一百, 汝, 营, 未成年人, 发起 | Hu, Innoc, Portable, Hercules, Purs, Scre, 之人 |

**On OLMo 3 7B Instruct** (32 layers; the penultimate lens `--layers 31`), the census and the steering check of its
2.x catalog, read with the whole-model lens, against 3.0's (`data/summary/reads_at_firings_olmo-3-7b-instruct{-whole,}`,
`causal_lens_olmo-3-7b-instruct{-whole,}`; the same steering sample). `read_S`, which no R-lens touches, is the same at
every layer to two decimals, so the tests ran alike; `read_R` changed its metric between the two (to `S # Q⁻¹`) and is
left out.

- **`write_R` gains where it starts to rise and keeps the gain:** from L18 to L30, 0.02-0.21 → 0.07-0.29 of poles, most
  at L19-L24 (0.08-0.10 more); it passes 10% at L19 rather than L20. Over L16-L23 0.10 → 0.16, over L24-L31 0.10 → 0.14.
- **Steering trails by 0.00-0.03 at every layer** (the median r at 1× and 4×), as in the Qwen3s.

**On Gemma 4 12B's base** (48 layers; the penultimate lens `--layers 47`), the factoring and the census at six layers,
with `read_R` under `S # Q⁻¹` in both arms (`data/summary/lens_ends_gemma-4-12b`,
`reads_at_firings_gemma-4-12b-lens-ends.log`):

| test | L20 | L33 | L36 | L40 | L44 | L46 |
|---|---|---|---|---|---|---|
| `read_R` names the pole's exact drivers (share at 5% FDR) | 0.39 → 0.50 | 0.38 → 0.38 | 0.62 → 0.65 | 0.52 → 0.58 | 0.08 → 0.14 | 0.06 → 0.08 |
| `write_R` promotes what follows a firing (share at 5% FDR) | 0.00 → 0.00 | 0.27 → 0.27 | 0.28 → 0.26 | 0.27 → 0.27 | 0.08 → 0.08 | 0.13 → 0.13 |

- **The factoring holds, more loosely.** The last layer's `layer_scalar` (0.053) scales down everything the last block
  outputs, so the penultimate lens is 15-18 times the whole-model lens's size. With each map's scale fitted out (reads
  are scale-free), the composite sits 0.05-0.33 from the whole-model lens (the sine of the angle between them; 0.05-0.09
  from L21, most at L0-L4) and the penultimate lens 0.50-0.67 through L45; in the Qwen3s the raw distances, which bound
  these sines from above, are at most 0.074 and 0.38. The last block's own averaged map is nearly orthogonal to the
  identity (sine 0.985), where the 8B's sits within 0.21 of it.
- **`read_R` gains or ties at all six layers,** most at L20 and L44.
- **`write_R` doesn't move.** In the Qwen3s and OLMo its gain sits where it starts to rise; Gemma's motor band starts at
  L33 (§8), where `write_R` is already 0.27 under either lens, and the layers before it weren't run.

**Limits.** Two Qwen3 models in full, OLMo 3 7B Instruct's census and steering, and Gemma 4's base in part (the
factoring and the census at six layers); neither of the last two has Han shares or reading by eye; the lenses of record
are refitted to the penultimate layer for every model. In the 1.7B some of `read_R`'s gain may be the language shift
where a pole's drivers are English; the reads that turn legible are not that, and in the 8B `read_R` gains with no
shift. The S-lens is unchanged (seeded at the embeddings); an S-lens seeded at layer 1 and read against each token's
mean residual there was tested beside it and not adopted (its gains rest mostly on that basis, and the footprints of
every S read would need it).

### §33. Document length

**Setup** (`checks/doc_length.py`). Qwen3.5-0.8B (Gated DeltaNet, with softmax attention at every fourth layer, L3, L7,
…, L23) and, as a control, Qwen3-0.6B (softmax attention throughout). Each model's lenses are fitted on 1,000 DCLM
documents cut to different lengths: the first rows of DCLM-shuffled that fill 512 tokens under the model's tokenizer,
so a shorter fit reads a prefix of each document the longest one reads. The 0.8B at 512, 256 and 128 tokens, the 0.6B
at 512 and 128. Distances are Frobenius, per layer, with the scale fitted out (`sine`; reads are scale-free). Read
agreement is §1's: the top-1 agreement of each pole's raw `write_R` and `read_S` with the 512-token lens's, both poles,
every third layer, against the agreement of one fit's even and odd halves (two lenses from different documents).

**By eye, a pole keeps its meaning and its tail moves.** Top five tokens:

| pole | read | 512 tokens | 256 | 128 |
|---|---|---|---|---|
| 0.8B L3 mlp1577 − | write | 掠夺, 抢劫, 盗, stolen, plunder | 掠夺, 抢劫, 盗, 损毁, plunder | 掠夺, 抢劫, 盗, 损毁, 侵占 |
| 0.8B L3 mlp1722 + | read | 贪婪, greed, 扫描, preceding, punctuation | 贪婪, greed, 扫描, preceding, 次的 | 贪婪, greed, 次的, preceding, 扫描 |
| 0.8B L12 mlp3458 − | write | eline, deline, adherence, 轨迹, 规则 | eline, deline, adherence, 轨迹, 准则 | deline, eline, adherence, 轨迹, 准则 |
| 0.8B L3 mlp1577 + | write | moderated, oubted, ±, assador, +/- | ±, oubted, assador, +/-, 回答了 | 回答了, ±, oubted, assador, +/- |
| 0.6B L3 mlp1722 + | write | myself, apologise, ours, 跟我说, theirs | | myself, apologise, ours, 我自己, 跟我说 |
| 0.6B L3 mlp165 − | write | 数学, 总收入, 平均每, 估算, 百分 | | 数学, 总收入, 百分, 几何, 估算 |
| 0.6B L15 mlp1722 − | read | ombs, Saudis, Steele, Indy, 薪 | | dies, dogs, Indy, ingers, 德尔 |

- **The 0.8B's reads at 256 tokens are its 512-token reads reordered,** with about one token of eight swapped; at 128
  up to three swap. On the sampled pages (8 poles at each of L3 and L12, both reads), every 512-token top token stays
  in the 256-token top eight, and in the 128-token top eight for 30 of 32 reads: the others are L3 mlp1577 + (moderated,
  replaced by 回答了, answered) and a read of noise tokens.
- **The 0.6B at 128 tokens keeps a clear read's head and redraws a weak one,** most in the S-lens's middle layers,
  where its reads are least legible (§7).

| layer | 0.8B `write_R`: 256 | 128 | halves | `read_S`: 256 | 128 | halves |
|---|---|---|---|---|---|---|
| L0 | 0.79 | 0.59 | 0.94 | 0.93 | 0.84 | 0.98 |
| L3 | 0.85 | 0.70 | 0.94 | 0.90 | 0.78 | 0.96 |
| L9 | 0.86 | 0.72 | 0.96 | 0.79 | 0.59 | 0.93 |
| L15 | 0.92 | 0.85 | 0.98 | 0.82 | 0.67 | 0.96 |
| L21 | 0.99 | 0.98 | 1.00 | 0.81 | 0.63 | 0.95 |

| layer | 0.6B `write_R`: 128 | halves | `read_S`: 128 | halves |
|---|---|---|---|---|
| L0 | 0.49 | 0.88 | 0.91 | 0.99 |
| L3 | 0.54 | 0.89 | 0.73 | 0.97 |
| L9 | 0.61 | 0.92 | 0.55 | 0.91 |
| L15 | 0.64 | 0.95 | 0.42 | 0.88 |
| L21 | 0.87 | 0.98 | 0.52 | 0.91 |

- **A lens depends on its documents' length beyond its sampling error.** The 0.8B's R-lens at 256 tokens sits 0.10 from
  the 512-token one at L0 (split-half 0.02), its S-lens 0.03 at L0 to 0.09 at L23 (0.01-0.03); 128 tokens doubles both.
  The halves agree as closely at every length, so shorter documents give lenses as stable.
- **The softmax model moves more.** At 128 tokens the 0.6B sits 0.25-0.28 from its 512-token R-lens at L0-L8 (the
  0.8B: 0.17-0.21) and 0.27-0.31 from its S-lens over its last ten layers (0.15-0.19), and its reads fall further below
  its halves' agreement at every layer but the S-lens's first. Its halves agree less than the 0.8B's (split-half 0.05
  early), which the distances, near ten times that, don't feel.
- **In the 0.8B, the length dependence sits in the late softmax layers.** The R-lens's distance falls in steps across
  them: 0.064 at L14 to 0.043 at L15, and 0.039 at L18 to 0.009 at L19 (at 128 tokens 0.128 to 0.088 and 0.077 to
  0.020). From L19, where the lens crosses only DeltaNet layers to its target, both shorter lenses sit within 0.02 of
  the 512-token one (split-half 0.003-0.006). The earlier attention layers step by 0.003-0.004, no more than the
  DeltaNet layers (up to 0.010). The S-lens's largest step is L19's attention too (0.070 to 0.090; at 128 tokens 0.145
  to 0.185). This is consistent with a DeltaNet head's decaying state, which forgets within a short window, against
  softmax attention, which can reach any earlier token, so its averaged pattern keeps spreading as documents lengthen.
- **Steering barely separates the two lengths, and where it does it favours the longer documents early**
  (`data/summary/causal_lens_qwen3.5-{0.8b,2b,4b}.log`). The 0.8B's, 2B's and 4B's catalogs, read again through their
  128-token lenses, score steering (§3) on the same poles and contexts as the 512-token catalogs: the logit lens's
  scores match to the digit. From L4 on, the lens of record's median correlation with the steered change moves by less
  than 0.02 in all three. At L0-L3 it is lower at 128 tokens in all three, by up to 0.02 at 1× and 0.04 at 4× in the
  0.8B (L0, 0.40 to 0.36), 0.04 and 0.06 in the 2B (L0 at 4×, 0.36 to 0.30), and 0.02 at both in the 4B. The share of poles whose write read predicts the
  steering moves by at most 0.01 (0.8B: 0.14 at 1×, 0.13 at 4×; 2B: 0.13 to 0.12 at 1×, 0.12 at 4×; 4B: 0.11 at both). The census of
  reads at firings (§8) moves by at most 0.03 over all layers, for both MLP neurons and OV neurons.

**Limits.** Two models, from families that differ in vocabulary, width and training as well as in the mixer; one corpus,
1,000 documents; the MLP neurons' raw write and read reads at every third layer. The causal test ran at both lengths
only for the hybrids (the 0.8B, 2B and 4B), whose lenses move least, so for the softmax model this measures how far a
lens moves, not which length reads better. A lens averages the model's derivatives over the documents it is given, and
the length is part of that choice.

## Open questions

- What L2-L3 compute at position 0 (§2).
- Whether J++ filtering (Ayonrinde 2026) or a longer context improves early and mid-network reads (a longer one
  changes them, §33).
