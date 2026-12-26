# The residual's metric

One of the [findings](README.md), whose index lists every section by number and defines the terms used here.

### §29. The residual's metric

**The residual's units** (`neuron_lens.estimator.metric`, `checks/read_metric.py`, `checks/polar_metrics.py`; design.md). [Matthew
Khoriaty](https://www.lesswrong.com/users/matthew-khoriaty) noticed that Gemma 4's input reads, taken in the raw basis,
were junk while its write reads were fine.

- **The cause: a covector read as a vector.** A pole's read row (its gate and up rows times the input norm's weight γ) is a
  covector: what the activation applies to the residual. The S-lens pulls covectors back; the R-lens transports vectors,
  and fed a covector it treats the raw basis as Euclidean. That basis carries a unit per coordinate: rescaling coordinate
  `i`, with every norm's `γ_i` and every write compensating, leaves the model nearly unchanged (only the rms sees it).
  Gemma 4's coordinate scales (of `x / rms` where a norm reads it) span 80-1,600× by layer (99th over 1st percentile),
  γ ≈ 1/σ (correlation 0.91-0.99), and the R-lens's columns track γ, so every read lands on the same few low-variance
  coordinates: the same hub tokens. Qwen3-8B's scales span 3-6×, and the error is mild there. The same error affects a
  head's R-lens query (`qk_self_R`) and the cosines between a write and its neuron's read rows.
- **The fix: a metric that moves with the units.** In the frame a norm reads, `y = γ ⊙ x / rms`, the coordinates don't
  move, so a vector built there and mapped back is free of them: `v = s² ⊙ c`, `s² = σ / |γ|`, with σ the residual's
  standard deviation per coordinate where the norm reads it (`pipeline/fit_lenses.py --lens scale`, the lens's 1,000 documents,
  split-half 0.01-0.04). For a pole that is `σ ⊙ w` in the norm's frame (`w` the raw row): the row times the residual's
  scale, between the row itself (`w / γ`, which needs a floor where γ ≈ 0) and the diagonal Haufe pattern (`σ²γ ⊙ w`). Net
  of chance on the exact drivers (as in §15) / the share of the read's top 64 in what the R-lens reads from the residual at
  the top firings (`before_R_z`; another pole's firings 0.001):

  | layer | Euclidean | `w / γ` | `σ ⊙ w` (the catalog's) | `σ²γ ⊙ w` | `1/‖J_i‖` (the lens's own) |
  |---|---|---|---|---|---|
  | Gemma 4 L12 | 0.02 / 0.002 | 0.03 / 0.002 | 0.17 / 0.019 | 0.16 / 0.019 | 0.02 / 0.002 |
  | L18 | 0.04 / 0.005 | 0.10 / 0.012 | 0.31 / 0.041 | 0.33 / 0.042 | 0.15 / 0.021 |
  | L30 | 0.09 / 0.004 | 0.26 / 0.089 | 0.26 / 0.105 | 0.21 / 0.096 | 0.15 / 0.044 |
  | L36 | 0.06 / 0.003 | 0.58 / 0.190 | 0.54 / 0.205 | 0.47 / 0.179 | 0.55 / 0.150 |
  | L42 | 0.07 / 0.001 | 0.49 / 0.118 | 0.42 / 0.127 | 0.35 / 0.115 | 0.45 / 0.107 |
  | Qwen3-8B L12 | 0.24 / 0.088 | 0.26 / 0.111 | 0.21 / 0.111 | 0.10 / 0.102 | 0.18 / 0.049 |
  | L20 | 0.17 / 0.100 | 0.18 / 0.114 | 0.17 / 0.124 | 0.10 / 0.097 | 0.16 / 0.081 |
  | L28 | 0.36 / 0.206 | 0.36 / 0.207 | 0.33 / 0.237 | 0.24 / 0.196 | 0.37 / 0.194 |
  | L31 | 0.32 / 0.224 | 0.31 / 0.218 | 0.26 / 0.242 | 0.18 / 0.194 | 0.35 / 0.220 |

  `w / γ` is floored at half the median |γ|. On Gemma 4, `σ ⊙ w` lifts both scores at every layer from L12. The floored
  row trails it at L12-L24, where its floor decides, and from L30 has the higher net and the lower share at the firings;
  the lens's own metric moves with the units too, and reads worse. On Qwen3-8B the metric matters little, and `σ ⊙ w`
  trades net for agreement at the firings: net down by up to 0.06 (L31), the firings' share up at every layer from L12. In
  the census `read_R` passes for 18% of Qwen3-8B's poles (Euclidean: 21%; 31-41% at L27-L31 against 44-51%) and 29% of
  Gemma 4's (2%). The catalog takes `σ ⊙ w`, which needs no floor, for `cos_write_*` and
  `write_orth_*` (oblique: what the neuron's read rows don't see), and the edges (§12); `read_R` goes one step further
  (below). At L6 no map helps (net 0.02 at best): the S-lens's depth.
- **Read rows through the R-lens: the lens's polar factor, in the residual's metric.** `σ ⊙ w` fixes the units but
  leaves the lens's own stretch in, as the Euclidean read leaves the S-lens's in `write_S` (below). Taking the R-lens's
  polar factor in the residual's metric, `v = (S # Q⁻¹) c` with `S = diag(s²)` and `Q = Jᵀ W̄ᵀ W̄ J` the lens's readout
  Gram (`W̄` the kept tokens' centred unembedding rows times the final norm's weight; `S^½ Q S^½`'s eigenvalues floored
  at 10% of their mean without the loudest one, the readout's offset), whitens the read under the lens it is read
  through; the R-lens's polar factor alone, `Q^-½`, is the same in the raw basis (`checks/polar_metrics.py`, 48 sampled
  poles a layer). Net of chance on the exact drivers, `σ ⊙ w` / `Q^-½` / `S # Q⁻¹`, on Qwen3-1.7B under its penultimate
  R-lens (§30) and Gemma 4 12B under its whole-model one:

  | Qwen3-1.7B | L2 | L5 | L8 | L11 | L14 | L17 | L20 | L23 | L26 |
  |---|---|---|---|---|---|---|---|---|---|
  | net | .34/.30/.41 | .38/.35/.43 | .34/.31/.34 | .32/.30/.35 | .20/.19/.21 | .36/.34/.37 | .48/.38/.34 | .44/.35/.26 | .17/.12/.16 |

  | Gemma 4 | L6 | L12 | L18 | L24 | L30 | L36 | L42 | L46 |
  |---|---|---|---|---|---|---|---|---|
  | net | .02/.01/.03 | .17/.02/.16 | .31/.05/.29 | .14/.02/.14 | .26/.11/.24 | .54/.09/.52 | .42/.10/.27 | .11/.02/.07 |

  - **Without the metric the lens's polar factor fails where the units are wide:** on Gemma 4, `Q^-½` is unrelated to the
    drivers at every depth (L36, a blockchain pole reads `就在`, `unum`, `initializing`); on Qwen3-1.7B, whose `s²` at
    the MLP input spans 4-62× (1st to 99th percentile; Gemma's 3,500× to 10⁸×), it comes close to `σ ⊙ w` late.
  - **With it, `S # Q⁻¹` leads `σ ⊙ w` on Qwen3-1.7B through L17 and reads cleaner where they differ:** at L11 an
    "example" pole reads `example`, `的例子`, `为例`, and a marketing pole (`网站建设`, `毛利率`, `营销`) reads `营收`,
    `行銷`, `Consumers`, `audiences` against `σ ⊙ w`'s `centralized`, `/public`, `orchest`. From L17 the two give the
    same lists by eye, even at L20-L23, where `σ ⊙ w`'s net is 0.14-0.18 higher; L5 is mixed.
  - **On Gemma 4 it ties `σ ⊙ w` by eye with fewer hub tokens** (from L18, its hub share below `σ ⊙ w`'s or within 0.01:
    L18 0.09 against 0.17), and from L30 gives its lists (talent → `skills`, `competencies`; blockchain → `NFT`,
    `blockchains`). It is sometimes cleaner (L30, a `">` pole reads `?"`, `."`, `.'` against `Craw`, `｢`, `Lou`) and
    trails at L42, the second-to-last read layer, as on Qwen3-1.7B at L20-L23.
  - **Over every pole of Qwen3-8B,** the whole-model R-lens in both (`reads_at_firings`' `read_R`, against the exact
    drivers; `data/summary/reads_at_firings_qwen3-8b-whole{-s2,}`), the share passing at a 5% FDR goes from `σ ⊙ w`'s
    0.04 to 0.11 at L0-L3, 0.09 to 0.22 at L4-L8, 0.16 to 0.23 at L9-L20 and 0.27 to 0.30 at L21-L35 (0.18 to 0.25
    over all), and the share past the mismatched pairs' 99% point alike. The gain is largest early and smallest late, as
    on Qwen3-1.7B; the write and S tests, which the metric doesn't touch, are unchanged.
  - **The floor is set for early layers, and late it costs some poles their reads.** Raising it moves `S # Q⁻¹` toward
    `S`, i.e. `σ ⊙ w`. A weak direction of the readout Gram is one the model rarely says, and late, where `Q` is the
    unembedding's geometry, the 10% floor amplifies those: under the penultimate R-lens, for 4-7 of 28 sampled poles a
    layer at Qwen3-4B's L29-L31 and Qwen3-0.6B's L20-L24, `read_R` turns a legible theme into subword pieces, and the
    lens read under `σ ⊙ w` names it (4B L29, an insects-and-mammals pole: `mammals`, `Species`, `genera` against
    `ection`, `mammals`, `晰`, `Industry`; 0.6B L24, a fruit-and-vegetables pole: `avocado`, `食材`, `vegetables` against
    `皿`, `avocado`, `汁`, `榴`). Swept on seven models (Qwen3 0.6B-8B, Qwen3.5-2B, OLMo 3 7B Instruct, Gemma 4 12B IT; two
    or three layers in each half; `polar_metrics.py read --floors`, `data/summary/read_metric_floor.json`), a floor at
    the mean (f = 1) raises net at 14 of the 15 layers in the models' second halves, by up to 0.10 (Gemma 4 L36 the
    exception, −0.01), and lowers it early by up to 0.04 (Qwen3-4B L5 0.37 → 0.33) with more hub tokens (0.20 → 0.29).
    By eye at Qwen3-8B's L4 and L8 f = 1 is mixed, adding a pole's neighbours in meaning (`Nietzsche`, `existential`)
    and losing others to punctuation and whitespace. A floor ramped with depth, f = 0.1 · 10^(l/(L−1)), loses no more
    than 0.008 at any layer tested (Gemma 4 L36) and gains up to 0.09 late (Qwen3-4B L31 0.24 → 0.33, Qwen3-1.7B L23
    0.27 → 0.35, Qwen3-8B L30 0.36 → 0.43). The catalog keeps one floor at every depth, and its late `read_R` is the
    weaker for it in the Qwen3s, where it trails `σ ⊙ w` from about two thirds of the way in (0.6B L20-L24 by 0.05-0.06,
    4B L29-L31 by 0.01-0.03, 8B L30 by 0.11, and the 1.7B above); in Qwen3.5-2B it is within 0.01 of `σ ⊙ w` or ahead
    late, and in OLMo 3 and Gemma 4 ahead.
  - The catalog takes `S # Q⁻¹` (`metric.read_metric`) for every read row sent through the R-lens: `read_R`, an
    OV neuron's `value_R` and `gate_R`, a head's `gate_R`, `beta_R` and `decay_R`, an expert's `router_R`, and
    `qk_self_R`'s query, the unembedding's covectors pulled back. For that query it separates duplicate-token heads as
    well or a little better under the penultimate lens: AUROC 0.73 against 0.68 with `σ ⊙ w`'s on Qwen3-8B, 0.96-0.97
    against 0.93-0.94 on Pythia 1B and 1.4B, 0.95 both ways on Pythia 410M.
- **Vectors against footprints: the lens's polar factor.** `write_S` sets a write, a vector, against the S-lens's token
  footprints `K ē_v`, vectors too: which input token would put the write there. That is an inverse problem, and the
  transpose (`ē_v · Kᵀ w`, the Euclidean read) answers it only where `K` doesn't stretch. A ridge inverse,
  `ē_v · Kᵀ (K Kᵀ + λ)⁻¹ w`, reads better on both models over a broad optimum, but λ is a knob that empirical Bayes doesn't
  pin (it picks 16 at Qwen3-8B L0, 474 at L8, 0.05 on Gemma 4). The polar factor has none: with `K = (K Kᵀ)^½ U`,
  `ē_v · Kᵀ (K Kᵀ)^-½ w = (U ē_v) · w`, the footprints with the lens's stretch removed by its nearest rotation, the
  midpoint between the transpose and the inverse. Over the powers `(K Kᵀ)^-p` it peaks at `p = ½` at 5 of 6 layers tested
  (Gemma 4 L12, net for ¼ / ½ / ¾: 0.22 / 0.24 / 0.16; Qwen3-8B L8: 0.10 / 0.12 / 0.08). The S-lenses are numerically
  singular (Gemma 4 L11-L13: 94-95% of `K Kᵀ`'s eigenvalues under 1% of their mean; Qwen3-8B L4-L8: 6-13%), so the factor
  is taken on the lens's range, its eigenvalues floored at 10% of their mean: floors from 1% to 50% read alike, and without
  one the read collapses below the Euclidean one. Net on the peak tokens, Euclidean / polar: Qwen3-8B L0 0.35 / 0.37, L4
  0.13 / 0.16, L8 0.08 / 0.13; Gemma 4 L0 0.06 / 0.08, L11 0.11 / 0.18, L12 0.18 / 0.24, L13 0.20 / 0.27. By eye, the polar
  read names more of a legible pole's firing tokens (Gemma 4 L13, in the top 10: a "bits" pole 0 → 4, an orchestra pole
  2 → 6, a border pole 2 → 5) and trades a word's spelling variants for its neighbours in meaning (Qwen3-8B L8: a "period"
  pole's `-period`, `_period` for ` cycle`, ` cycles`). Gemma 4's `write_S` stays illegible at L0-L6 under every read
  tested. The catalog takes the polar factor for every vector read against S-lens footprints: `write_S`, `write_orth_S`,
  `ov_S` and the firings' `before_S` and `mlp_S`. At the firings it matters most: the Euclidean `before_S` lists the
  layer's hubs (95-100% of its top 10 among the 100 tokens the layer's poles list most), and through the polar factor the
  share of a pole's top firings whose peak token is in its top 16 rises at Qwen3-8B L0-L28 from 0.02-0.14 to 0.13-0.56, and
  on Gemma 4 at L0, L8 and L12 from 0.00-0.07 to 0.17-0.37. From Gemma 4's L16 both list hubs only.
- **Tested and dropped for `write_S`:** whitening by the residual's covariance (total, between-token, or within-token as in
  LDA), metrics from what reads the write downstream (the next layer's read rows, the logit pullback), the reciprocal of
  `read_R`'s metric, and down-weighting coordinates by an estimate of their training noise (`w / γ_post²`): none reads
  better than the polar factor, and most no better than the Euclidean read.
- **What stays Euclidean: lengths the model takes itself.** Every RMSNorm divides by the raw basis's rms. A QK footprint is
  scaled to unit length, the input norm applied to the footprint as a position's content; raw sizes, or the norm applied
  on the real residual's background, read worse late (Qwen3-8B L33, `qk_ctx_rho` 0.30 against 0.19 and 0.20), a length in
  the metric lands between (0.24), and on Gemma 4 all four agree within 0.01. OV's value side needs nothing: `own_token_z`
  z-scores within a value token's column, so the footprint's size cancels.
- **Which symmetry.** With γ folded into the weights, the model's exact symmetry is a rotation of the residual, under which
  the Euclidean read is invariant and `σ ⊙ w` is not; rescaling a coordinate is only approximate. That a diagonal metric
  wins anyway suggests the trained basis is privileged (γ per coordinate, Adam's per-coordinate steps, outlier dimensions).
  The polar factor is rotation-invariant, as the transpose is.
