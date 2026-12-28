# Design and methods

How the lenses are fitted and the catalog is built, for understanding or reproducing them. Results are
in [findings/](findings/README.md) ("§N" refers to their sections; its index maps each to a document); the
pipeline's scripts and costs are in the [README](../README.md#reproducing).

## The units

The first model is Qwen3-8B (chat): 36 decoder layers, a 4,096-dimensional residual stream, 12,288
SwiGLU MLP neurons and 32 attention heads (8 key-value heads, `head_dim` 128) per layer, 151,936
tokens. The second, Gemma 4 12B, is read the same way where its architecture allows; [its
section](#gemma-4-12b) gives where it differs and how its images and sounds are read. The rest of the Qwen3 family
(0.6B, 1.7B, 4B and 14B, and the five bases) is read exactly as Qwen3-8B, each through its own lenses (findings §19).
`NEURON_LENS_MODEL` selects the model for every stage (Qwen3-8B by default).

**MLP neurons and poles.** MLP neuron `n` of layer `L` is coordinate `n` of `down_proj`'s input, 0-indexed. It
reads the normalized MLP input `x̂` (after the post-attention RMSNorm, weight `γ`) through two rows,
`a = γ ⊙ W_gate[n]` and `b = γ ⊙ W_up[n]`, and adds `act · W_down[:, n]` to the residual, with `act =
silu(a·x̂)(b·x̂)`. Since `up` is linear, `act` takes both signs: positive where `x̂` aligns with `a` and
`b`, negative where it aligns with `a` and against `b`. Each sign is a *pole*, catalogued separately:
the `+` pole writes `+W_down[:, n]` and reads along `â + b̂`, the `−` pole writes `−W_down[:, n]` and
reads along `â − b̂` (unit rows). The read direction is a heuristic (gate and up rows are nearly
orthogonal, median cosine 0.00 at every layer but L2); activations give the true poles.

**Heads.** Head `h` of layer `L` reads layer `L − 1`'s output (the embedding at L0) through its query,
key and value projections and writes `W_O^h z` into the residual before layer `L`'s MLP. Its QK circuit
decides which earlier position it reads, its OV circuit what it writes from there.

**OV neurons.** Where a head's output is gated elementwise (Qwen3.5, Olmicro, Sprout 1.1, and Olmo Hybrid's DeltaNet
layers), each of its output channels is a unit too, an OV neuron: coordinate `n = h · d_head + c` of the output
projection's input, the gate applied (`neuron_lens/units/ov.py`). An ungated head has no channel basis (`W_V → A W_V`,
`W_O → W_O A⁻¹` leaves it unchanged), but `A` would have to commute with every gate the model produces, so the gate
fixes one, and each channel is a GLU across positions, `z_n(t) = σ(g_n · x̂_t) Σ_s p_ts (v_n · x̂_s)` (DeltaNet: the
output norm's channel times `silu(z_n)` or `σ(z_n)` on Sprout 1.1, with `o = A v`). On ungated softmax attention layers
(including Olmo Hybrid's attention layers, Daughter, and non-DeltaNet families), per-head `logcosh` FastICA bases fitted
on pre-`o_proj` outputs (`ov-basis.pt` via `scripts/pipeline/fit_bases.py --sides ov`, backed by `rslens.ica`) define
**synthetic OV neurons** with the same schema (`gate_R`/`gate_S` empty, `neg_lobe`/`top_gate` NaN). Each OV neuron
reads its value row at the positions its head attends to (and its gate row at its own where gated), and writes its
column of the output projection; its poles are the activation's signs. Heads are to OV neurons as experts are to MLP
neurons: the head keeps what its channels share (the pattern, the QK reads, the gate's shared direction), the OV neuron
what is its own, and the catalog lists each as it lists an MLP neuron. An expert is listed as a head is (Sparse MLPs in
the catalog).

**QK neurons.** A standard Gated DeltaNet layer keeps, per key head, a memory `S` of `d_k` rows, one *slot* per key
channel (`neuron_lens/units/qk.py`). At each token the key's channel `c` writes slot `c` with the write strength `β`,
and the query's channel `c` reads it: the layer's readout is `Σ_c q̂_c S[c, :]`, gated and normed, and an OV neuron
`(v, j)` splits exactly over its key head's slots. Rotating `q̂` and `k̂` together leaves the layer unchanged, but each
channel passes its own convolution and SiLU before its head's L2 norm, so the channels are a basis the model can use,
and does (findings §34). Each pair is a unit, a *QK neuron*, `n = h · d_k + c`, with two sides: its key side, `β̄ k̂_c`
(`β̄` the write strength over the value heads the key head serves), and its query side, `q̂_c ‖S[c, :] ⊙ gate‖ / rms`
signed by `q̂_c` (its part of the readout's size). Each side takes both signs; a read of either sign mostly retrieves
what the `+` key side wrote, so the `−` pole reads the `+` pole's content negated, as an MLP neuron's `−` pole writes
its `+` pole's write negated, and a QK neuron has two poles, each with a key column and a query column (stored in v4.0
long format with `side = "k" | "q"` in `acts`, `drivers`, `reads`, and `firings`, and one row per slot pole in `labels`
and `lineage`). Its read rows are fixed, as an MLP neuron's; its write, the slot's content, is filled by the context
(fast weights), so what it writes comes from its firings. Key heads hold QK neurons, whose reads feed the value heads'
OV neurons, which feed the MLP neurons.

**K and Q neurons.** Softmax attention heads have no canonical key/query basis on standard transformers (`qᵀ k` is
invariant under `k → A k`, `q → A⁻ᵀ q`). Per-head block-split RoPE/NoPE (or shifted/unshifted half-keys on Daughter)
`logcosh` FastICA bases fitted separately on keys and queries (`kq-basis.pt` via `scripts/pipeline/fit_bases.py --sides
k,q`, `neuron_lens/units/kq.py`, backed by `rslens.ica`) define **synthetic K and Q neurons** (`k_neurons/`,
`q_neurons/`), oriented by positive skew and ordered by split-half stability. On Sprout 1.1 `btga-bgdn-{pico,nano,micro}`
(across all 16 layers), per-head bilinear QK matrices `B_h` and `QK-SiLU` split plain TGA/GDN's fused QK channels into
**natural K and Q neurons** with no ICA fit needed; `tga-micro` keeps fused **natural QK neurons** on all 16 layers
(12 DeltaNet + 4 plain TGA).

**Tokens.** Each kept token's embedding and unembedding rows, read end to end (`tokens/reads.parquet`, §28), plus the
inverted `token → units` index across all sites (`tokens/units.parquet`).

**Scale.** An R-lens read is scale-free (the final RMSNorm removes the norm), and the catalog's S-lens
reads use unit directions, so a read describes a direction, not an effect. Effect sizes need `act_top`
(a pole's typical high activation) and `w_norm = ‖W_down[:, n]‖`; don't rank units by lens probability
across layers.

## The lenses: one estimator in two directions

Both lenses average a Jacobian of the residual stream over a corpus and read it with a token matrix
(`rslens.transport`, wrapped by `neuron_lens/estimator/lenses.py`). `h_L(t)` is layer `L`'s residual at position `t`,
`h_⋆` the R-lens's target — the penultimate layer's output on standard residual-stream models (the residual entering the
last block, before the final norm), the `readout_router`'s output on BAR models (`sprout-1.1`), or the final layer's
output on Daughter (`daughter-eim1`) — and `e(s)` the token embedding at `s`.

| | R-lens | S-lens |
|---|---|---|
| Jacobian | `J_L = mean_t Σ_{t'≥t} ∂h_⋆(t')/∂h_L(t)` | `K_L = mean_t Σ_{s≤t} ∂h_L(t)/∂e(s)` |
| reads with | `W_U`: what a vector makes the model say, here and later | `W_E`: which tokens, here or earlier, put it there |
| read of `h` | `softmax(W_U · norm(J_L h))` | token `v` scores `h · K_L (W_E[v] − mean(W_E))` |
| mode | reverse: one cotangent per output direction | forward: one tangent per input direction |
| origin | the J-lens (Gurnee et al. 2026) under RelP: the R-lens (camilablank et al. 2026) | Theia Vogel's K-lens (the J-lens taken back to the embeddings) under RelP |

One pass per basis direction of the fixed end covers every layer at the other, so either lens costs
`d_model` passes per document, 256 at a time. Each is fitted at two points of every layer:

| | `out`: the layer's output | `mid`: the layer's MLP input (after attention) |
|---|---|---|
| R-lens | reads MLP writes (`write_R`) before the target; the logit lens from it on (Qwen3-8B: L34-L35) | reads MLP read directions (`read_R`) and attention writes (`ov_R`); the logit lens in the last layer |
| S-lens | reads MLP writes (`write_S`) and attention inputs (`ov_*`, `qk_*` at `L − 1`) | reads MLP read directions (`read_S`) |

**The lens rule:** `out` reads MLP outputs and attention inputs; `mid` reads MLP inputs and attention
outputs. A read anywhere else extrapolates, and the catalog ships none.

- **The R-lens target.** On standard residual-stream models, the R-lens ends at the penultimate layer (`pipeline/fit_lenses.py
  --layers <n − 1>`), and a read applies the model's own final norm and unembedding to that residual; the last block
  never runs on a read. From the target on (that layer's writes and the last block's units) the read is the logit lens
  (`lenses.means` pads the fitted maps with the identity). The lens through the whole model is, to 0.5-5.5% at every
  layer, this one followed by the last block's map averaged over the corpus, and that averaged map is what leans its
  reads toward Chinese tokens and noise: ending a block early reads the same concepts in cleaner tokens and names a
  pole's drivers more often, and gives up 0.01-0.02 of steering's median r late, where steering runs through the last
  block (§30). On BAR models (`sprout-1.1`), the R-lens runs to the `readout_router`'s output across all `n` layers and
  stores four sites (`r-lens/{lens,mid,in,attn}.pt`); on Daughter (`daughter-eim1`), it runs to the final layer's output
  (`n − 1`), paired with a copy-head R-lens (`copy-lens/lens.pt`). The S-lens is always seeded at the embeddings, with
  targets at every layer.

- **Positions.** Seeds go at positions `[16, T − 1)`: the first 16 are left out for the attention sink
  (Drowse's cut, which its loader requires) and the last has no later position. Attention is causal,
  so nothing seeded there reaches an earlier position. Stratified 128/256/384-token fits weigh documents by their valid
  position count (fixed-length fits weigh equally) and alternate between an even and an odd half.
- **Summed over offsets,** as in the J-lens: a read mixes "this token" with "an earlier token". The
  far offsets are noisy but may hold interesting behaviour, and the sum keeps them at no extra cost.
- **RelP's rules** (Rezaei Jafari et al. 2025) instead of the true derivative: decoder residual RMSNorms hold
  their `rsqrt` constant (LN rule), `silu(g)` is linearized as `sigmoid(g)·dg` (identity rule), and
  elementwise feature products (`silu(g)·up`, DeltaNet's `norm(o)·silu(z)`) pass half of each factor's change (half
  rule, β = 0.5). Attention, gated attention's `o·σ(gate)`, per-head/score norms (q/k norms, Gemma 4's value norm,
  DeltaNet's L2 norms and per-head output norm) and RoPE keep their true derivative; un-normed mixing controls
  (attention queries/keys without q/k norms in Pythia, and DeltaNet's `a_proj`/`b_proj`) read their input norm's true
  derivative (below). RelP matched or beat the true derivative wherever they were
  compared: the R-lens leads the J-lens at predicting steering from L4 to L23 (the J-lens leads at L0,
  they tie at L1-L3; §3), and on the input side RelP halves the S-lens's noise and fits footprints
  better from L1 (§1, §7).
- **Hand-written layer maps, by component.** Under the rules each decoder layer is, for a given
  document, a fixed linear map: the norms scale each position, the MLP scales its gate and up
  projections per position and neuron, and attention keeps its true derivative.
  `relp.layers` writes each component once (RMSNorms and LayerNorms, softmax attention with
  grouped heads or one fused projection, projection biases, q/k and value norms, partial RoPE,
  sliding-window and bidirectional masks, shifted half-keys, bilinear QK and output gates, Gated DeltaNet, BAR routers,
  dense MLPs gated or not, sparse MLPs, sequential and parallel blocks) and composes every model's layers from what they
  hold, so Qwen3, Gemma 4, Qwen3.5, GPT-NeoX, the OLMo family, Sprout 1.1 and Daughter share one implementation.
  `linearize` runs the model once per document and keeps those constants; `jvp` applies a layer's map to a block of
  tangents and `vjp` its transpose to cotangents, as a few matrix products. The R-lens's map is exactly the transpose of
  the S-lens's. `relp.rules` applies the same rules to the model as autograd patches, by operation, the tests' reference;
  `relp.rules.check_layer` refuses what the components don't cover (other norms or activations, Qwen3-Next's fused
  DeltaNet projections, convolution biases). Supporting another architecture means composing it from these components
  (extending `relp` when a part is new).
- **Tests** (`tests/test_transport.py`, on tiny Qwen3 models with grouped-query attention, dense and MoE): both
  lenses and both targets match brute-force Jacobians of the patched model (1e-4). `tests/test_gemma4.py` does the
  same for a small random Gemma 4, `tests/test_qwen35.py` for small Qwen3.5 models, MoE and dense, through HF's own
  delta-rule kernel, `tests/test_pythia.py` for a small GPT-NeoX with parallel blocks, `tests/test_olmo.py` for small
  OLMo 3 (OLMo 2's layers beside sliding ones, YaRN), OLMoE and Olmo Hybrid models, `tests/test_olmicro.py` for a
  small Olmicro (peri-norm, a gate of its own, the embedding norm), `tests/test_sprout.py` for Sprout 1.1 (BAR, bTGA,
  bGDN), and `tests/test_daughter.py` for Daughter (shifted half-keys, copy head): one case an architecture. Estimator
  changes must pass them.
- **Fit files** (`data/fits/<lens>-<model>[-<revision>]-L<layers>-<corpus>[-T<len>][-s<i>of<n>].pt`, a revision for a
  training checkpoint) hold even- and odd-half sums per target. Fits save every 10 minutes, resume when rerun (also onto a longer prefix of the
  corpus), and shard across GPUs (`--shard i/n`); `lenses.load_fits` adds shards and halves.
  `pipeline/export_rlens.py` writes an R-lens to its own Drowse home under `data/lenses/<name>/`, both
  targets with their split-half differences.

## Cost and precision

One 128-token document, every layer, bf16 (`scripts/checks/fit_bench.py`;
`data/summary/fit_bench_{h100,mps}_2026-10-28.log`):

| | R-lens (`out`) | S-lens (`mid` and `out`) |
|---|---|---|
| Qwen3-0.6B, Apple silicon (MPS) | 6.8 s | 7.6 s |
| Qwen3-0.6B, one H100 | 0.36 s | 0.36 s |
| Qwen3-8B, MPS | 231 s | 291 s |
| Qwen3-8B, one H100 | 11.2 s (autograd: 27.2 s) | 11.5 s (autograd: 63.6 s) |

That is about 6.4 PFLOP of matrix products per 8B document. On the H100 the hand-written maps under
`torch.compile` (fixed shapes; a shape-generic recompile made full-length documents 10% slower) spend
82% of the time in matrix products at about 670 TFLOP/s, against a floor of about 9 s a document.
Fused projections and CUDA graphs gave nothing more.

- **bf16 is accurate enough.** It is 0.72% (R) and 0.65% (S) from fp32 on 8B (median over layers),
  while two documents' estimates differ by 65%, so sampling error dominates: about 1.5% at 1,000
  documents.
- **The primal runs in fp32, and keys and values are centred.** The forward pass that fixes each document's maps
  runs at full fp32 (one pass, against `d` tangents through the maps), each layer's weights upcast while it runs;
  the maps keep the model's half dtype. Keys and values enter the scores and the derivative centred over positions,
  which changes nothing exactly (the softmax ignores a constant per query, and the derivative's rows sum to zero) but
  keeps a component every position shares out of the rounding. Pythia, the first model here without q/k norms, has
  key and value biases, and without both its bf16 attention flipped outright: on one Pythia-160M document the R-lens
  was 500× and the S-lens 67× from fp32 at their far ends. TF32 in the primal alone moved Pythia-1.4B's R-lens by 20%.
- **Each model runs in its checkpoint's half dtype** (`registry.half_dtype`): bf16 for Qwen3, Qwen3.5, Gemma 4, OLMo,
  Sprout 1.1; fp16 for Pythia (which was trained in it and ships fp16 weights); fp32 for Daughter (639K params). Pythia's
  bf16-rounded weights move late layers' attention by up to 0.2 in probability, and put Pythia-1.4B's R-lens 20% from
  fp32; in fp16 both lenses are within 0.2% of fp32 (1.4B, one document). Each tangent enters a sublayer's map at unit
  maximum and leaves it rescaled (the maps are linear), so fp16's range holds.
- **Deterministic FP8 is biased; stochastic-rounded FP8 (`--dtype fp8`) is auto-enabled on Hopper+.** Deterministic
  row-scaled FP8 products are 1.5× faster but put the estimate 3.8% (R) and 4.5% (S) from fp32, mostly as a bias from
  the rounded weights that does not average over documents (the mean of four keeps 3.6% of the 3.8%). Stochastic
  rounding (`--dtype fp8`, rounding values up or down in proportion on the Jacobian matmuls so bias averages out across
  documents) keeps weights in bf16, the primal forward pass and accumulator sums in fp32, and DeltaNet derivatives in
  bf16/fp32. `scripts/ops/fit_queue.sh` (`DTYPE=auto`) auto-enables `--dtype fp8` for bf16 models on Hopper+ GPUs
  (compute capability ≥ 8.9), while `--dtype bf16` (or `DTYPE=bf16`) overrides it; on smaller DeltaNet-heavy models
  (e.g. Qwen3.5-2B at 512 tokens, 5.8 s vs bf16's 5.7 s, 1.8% from bf16 over three documents), the DeltaNet derivative
  dominates runtime so bf16 runs at similar speed. Each fit records its actual `fit_dtype` in lens provenance and in
  `release_<model>.json`.
- **Multiplying out the gated MLP (`relp.layers.mlp` contraction) saves 20-30%.** One `[d, d]` matrix per row, `W_d (diag(cg) W_g + diag(cu) W_u)`, built 16 rows at a time, makes each tangent one `d × d` product where the map costs three
  through `d_ff`. On one H100, s per document with and without: Qwen3-8B R 13.65 / 17.06, S 13.81 / 17.28; Gemma 4 R 18.79 / 25.13, S 17.89 / 25.53. Dense gated MLPs only, at Gemma 4's S-lens peak of 52 GiB (the same as without).
- **Offload.** A stack whose layers don't fit on the GPU beside a fit's working set keeps its first `--offload N`
  layers there and streams the rest from pinned host memory; the sums come out the same to the bit. Qwen3-32B's 62 GB
  of layers meet about 50 GB of sums, tangents and multiplied-out MLPs, so it keeps 20 of its 64 (67 GiB at the peak,
  43 s a document).
- **Random-probe sketching doesn't pay** (an argument from Monte Carlo variance, not a measurement):
  each document's sketch noise scales with its whole Jacobian, not its deviation from the mean, so at
  equal compute it loses to exact probing.

## The lenses of record

- **Joint fit (`--lens cov,R,S`):** text lenses default to 512 rows of DCLM-shuffled stratified across 128, 256 and 384
  tokens (weighted by valid position count; Daughter uses 1,000 generated 128-character Chinese poems; earlier 3.x fits
  used 1,000 128-token documents), fitting the full residual covariance, raw R-lens, raw S-lens, and streaming
  within-document U-statistic Hessians in one pass on an H100.
- **R-lens:** both targets (`out`, `mid`; plus `in`, `attn` on BAR models) fitted to the penultimate layer with
  `pipeline/fit_lenses.py --lens R --layers <n − 1>` (or all `n` layers on BAR models and Daughter); released as
  `<model>/r-lens/{lens,mid,hess}.pt` (plus `{in,attn}.pt` on BAR, `copy-lens/lens.pt` on Daughter). Split-half 0.06 or
  less at every layer of Qwen3-1.7B's (§1, §30). Drowse holds whole-model R-lenses only, so `pipeline/export_rlens.py`
  exports whole-model fits (`--layers <n>`) and refuses the penultimate fit.
- **S-lens:** the same documents, `pipeline/fit_lenses.py --lens S`, released as `<model>/s-lens/{mid,out,hess}.pt`;
  split-half 0.00-0.05.
- **Covariance and Hessians (`cov.pt`, `{r,s}-lens/hess.pt`):** `pipeline/fit_lenses.py --lens cov` (or joint
  `--lens cov,R,S`) collects the residual's full `[d, d]` covariance `Cov(x / rms)` at every norm's input (`in[L]`,
  `mid[L]`; superseding 3.x's diagonal `scale.pt`), released as `<model>/cov.pt` (split-half 0.01-0.04). Beside the raw
  lenses, streaming within-document U-statistic Hessians `(Σ_out, Σ_in)` (`rslens.hessian`) are saved into
  `<model>/{r,s}-lens/hess.pt` and power the zero-tuning canonical readout law (Reading MLP neurons; §29).
- **For comparison:** an R-lens fitted on 500 UltraChat conversations (findings §1), and,
  in `checks/lens_compare.py`, the logit lens and Neuronpedia's J-lens. Borrowed lenses stay in checks;
  the catalog ships only the lenses of record.

**How lenses are judged:** on their merits, by whether their reads are coherent and make sense in
context, not by a fixed benchmark, which is fallible in its own ways. Every fit reports its split-half
difference per layer, which also says whether more documents would help. Causal checks (§3, §14)
inform; they are not gates. Many neurons reading alike is not a flaw in itself: J-lens reads
concentrate in a shared subspace, the J-space, loosely a global workspace (Gurnee et al. 2026).
Hub tokens, which top many reads at once from the lens's geometry, are another cause; layer-contrastive
reads remove them.

**Replacing a lens of record:** fit, export to a new home, rerun `pipeline/reads.py` and the stages after it,
record the comparison in the findings, and rerun `release/publish.py`.

## Reading MLP neurons

`pipeline/reads.py` reads every pole from the weights, with `w = ±W_down[:, n]`, `c = â ± b̂` (the read covector:
gate and up rows times the MLP input norm's weight, each at unit length in the residual's metric), `v = (S # Q⁻¹) c`
its vector for the R-lens (below), and `norm` the final RMSNorm with its weight (`neuron_lens/units/readout.py`):

| columns | read |
|---|---|
| `write_R` | `softmax(W_U · norm(J_L^out w))`, the R-lens read of the write |
| `write_S` | `w · U_L^out (W_E[v] − ē)`, `K_L^out = (K Kᵀ)^½ U`: the input tokens whose footprint the write imitates |
| `read_R` | `softmax(W_U · norm(J_L^mid v))`: what the residual says when it drives the pole |
| `read_S` | `c · K_L^mid (W_E[v] − ē)`: the input tokens that drive the pole |
| `w_norm`, `cos_gate_up` | `‖W_down[:, n]‖`, `cos(a, b)` in the metric |
| `cos_write_gate`, `cos_write_up` | the cosine in the metric of the pole's write with the gate and up sides of what it reads (`units.mlp.write_cosines`): positive where it writes toward them; continuous, and at chance about ±1/√d (§6) |
| `vocab_skew`, `vocab_kurt` | of the pole's logit-lens logits: prediction and suppression neurons (Gurnee et al. 2024; §5) |
| `null_share` | the write's share in the bottom 1% of singular directions of `W_U diag(γ)`: entropy neurons (Stolfo et al. 2024; §9) |

- **The residual's metric and canonical zero-tuning Hessian readout law** (`neuron_lens/estimator/metric.py`,
  `rslens.metric`, `rslens.hessian`, §29). A read row is a covector (what a unit applies to the residual), a write a
  vector; the R-lens transports vectors and the S-lens pulls back covectors. Pairing the two kinds needs nothing more,
  but turning one into the other, or comparing two of a kind, needs a metric, and the raw basis has none to offer:
  rescaling a residual coordinate, with every norm's weight compensating, leaves the model nearly unchanged, and Gemma
  4's coordinate scales span 80-1,600× (Qwen3-8B's 3-6×). In the frame a norm reads, `y = γ ⊙ x / rms`, the coordinates
  don't move with that rescaling, so the full residual covariance `Σ = Cov(x / rms)` (`pipeline/fit_lenses.py --lens cov`,
  released as `<model>/cov.pt`, superseding 3.x's diagonal `scale.pt`) defines the residual metric
  `S = L Lᵀ = D_|γ|⁻¹ (D_|γ| Σ D_|γ|)^½ D_|γ|⁻¹` (`v = S c` for metric cosines, orthogonal writes, and weight edges).
  Every fit stores raw lenses (`R`, `S`), raw streaming within-document U-statistic Hessians (`r-lens/hess.pt`,
  `s-lens/hess.pt`), and `cov.pt` with zero hand-tuned `floor_frac` constants, powering three canonical readout rules:
  1. **Natural-handed reads (`R-out`, `R-residual`, `S-in`):** two-sided `trace_floor` Hessian conditioning
     (`lenses.conditioned_lens`, `sides="both"`, `power=0.5`) applied directly to the raw lens using `(Σ_out, Σ_in)`
     from `{r,s}-lens/hess.pt`, with no polar/Gram converter.
  2. **Cross-handed R-in (`read_R`, `value_R`, `gate_R`, `beta_R`, `decay_R`, `router_R`, `qk_self_R`'s query):** the
     raw R-lens `J` paired with the Hessian-floored R-lens read metric `v = L (Lᵀ Q L + ν̄_R I)^−½ Lᵀ c`
     (`metric.read_metric`), with `S = L Lᵀ` from `cov.pt`, `Q = Jᵀ W̄ᵀ W̄ J` the readout Gram (`W̄` the kept tokens'
     centred unembedding rows times the final norm's weight), and canonical trace noise energy `ν̄_R = tr(Lᵀ Σ_in L) / d`
     from `r-lens/hess.pt`.
  3. **Cross-handed S-out / S-residual (`write_S`, `write_orth_S`, `ov_S`, firing `before_S`/`mlp_S`):** a vector set
     against the raw S-lens's token footprints uses the embedding-Gram polar whitener `(K Γ_E Kᵀ + ν̄_S I)^−½`
     (`metric.polar`), with `Γ_E = Ēᵀ Ē` and canonical output-side Hessian trace noise energy `ν̄_S = tr(Σ_out) / d`
     from `s-lens/hess.pt` (§29).
  A length the model takes itself stays Euclidean: every RMSNorm divides by the raw basis's rms, so a QK footprint's size
  as a head sees it, and a write's energy as the final norm sees it (`null_share`), are Euclidean.
- **Orthogonal writes** (`write_orth_R`, `write_orth_S`, each with `_z`): the write minus its parts along the
  neuron's gate and up patterns (`S â`, `S b̂` in the residual's metric `cov.pt`), so that neither row reads it
  (`units.mlp.orthogonal_write`), the part that adds something beyond anything it reads (§6). The idea of reading this
  part is [Matthew Khoriaty](https://www.lesswrong.com/users/matthew-khoriaty)'s.
- **The negative lobe.** A pole whose top firings ride SiLU's negative lobe (the gate below zero, `acts`'
  `neg_lobe` past a half) reads the up row alone, `∓b̂` (`units.mlp.read_rows`): SiLU is nearly flat there, so the
  activation follows `up`, and which way of the gate raises it varies from pole to pole. Its `read_*` and in-edges
  follow; `cos_write_gate` and `cos_write_up` take each row on the side its firings sit (§7). A pole on the negative
  lobe under a quarter of its partner's `act_top` is a faint shadow of it, and its label card leaves out its input read
  (`pipeline/labels.py`).
- **Layer-contrastive reads** (`_z`) z-score each token's score across the layer's poles (S-lens rows
  as unit vectors), which removes hub tokens. Raw `read_S` keeps literal tokens early; `read_S_z`
  gives concepts later but loses the literal peak token.
- **One top-k.** Every ranked list the catalog stores has `catalog.TOP` = 64 entries (token reads, top firings,
  edges, sources, media labels and documents).
- **Depth:** each read keeps its top 64 tokens with scores (`_ids`, `_val`; `_str` the top 8 decoded);
  signal holds to rank 64 (§8). Past the R-lens's target the R reads are the logit lens's: `write_R` from the
  penultimate layer on (Qwen3-8B's L34-L35), `read_R` in the last layer.
- **Which read to use where** depends on depth. Each model's reading plan (`plans.PLANS`, §8) names the most coherent
  read at each depth, and its edges cut the model's depth bands (`plans.depth_bands`): for Qwen3-8B the S-lens input
  read through L3, the R-lens's after, and the R-lens write read everywhere. These are priors: how often each read names
  what is counted at the firings (`checks/reads_at_firings.py`, §8) differs in places (`read_S` names Qwen3-8B's firing
  tokens through L8), so weigh a unit's sides by its reads, contexts and drivers together.

## Reading heads

A head's token maps are read between its own read and write points (§10): a token `v` at its input is
`X_v`, its S-lens footprint at `L − 1`'s output (`K^out_{L−1}(W_E[v] − ē)`; the embedding at L0).

- **OV** (`ov_R`, `ov_S`): the head's write for `X_v`, `W_O^h W_V^h (γ₁ ⊙ X_v)` with `γ₁` the input
  norm's weight, read through the R-lens `mid` (`ov_R`) or against the S-lens footprints at `mid` through the lens's
  polar factor, as `write_S` (`ov_S`). Per
  token, the map's diagonal z-scored within its column: where `v` ranks in what the head writes when
  it reads `v`. Top 64 copied, and `_neg` the 64 most suppressed. Columns' means and variances come
  from the mean and covariance of the head's 128-dimensional projections, so the 103,830² map is never
  built. `ov_R_copy` and `ov_S_copy` are Elhage et al.'s copying score `Σλ/Σ|λ|` of each map.
- **QK** (`qk_S`, `qk_self_S`, `qk_self_R`): the attention logit between a query and a key footprint,
  through `q_norm` and `k_norm` (their true derivative, averaged over real positions) and RoPE's
  relative rotation averaged over the head's own attention offsets. Directions are taken at unit
  length (Euclidean, as the input norm takes it), since attends-to ranks keys across tokens. `qk_S`: each key token's z over the vocabulary
  under the head's mean query (what it attends to, whatever the query); `qk_self_S`: each token's z in
  its own row with its footprint as the query too (a position holding `v` seeks `v`: duplicate-token
  heads); `qk_self_R`: the same diagonal with the query the R-lens direction at `L − 1`'s output that
  promotes `v`, the covector `W_U diag(γ_f) J^out_{L−1}` as a vector through `S # Q⁻¹` (a position about to say `v` seeks
  earlier copies of `v`, the QK half of copy suppression), from L1. The query reads what a position says, so it takes the R-lens; the
  key and the value read what a position holds, so they take the S-lens (the lens rule holds: R `out` at
  `L − 1`). The diagonal's z come from the mean and covariance of the keys' projections, as OV's. The
  scalar columns `qk_self_S_med` and `qk_self_R_med` are each diagonal's median over tokens; `qk_ctx_rho` and
  `qk_ov_rho`: Spearman of `qk_S` with the attention tokens receive in context, and with `ov_R`.

## Reading OV neurons

`pipeline/reads.py --parts ov` reads each OV neuron pole as an MLP neuron's, at the attention's two points: its input
(layer `L − 1`'s output, the embeddings at L0) and the MLP input it writes (`ov_neurons/reads/L<layer>.parquet`).

| columns | read |
|---|---|
| `write_R`, `write_S` | the column `±W_O[:, n]` through the R-lens from the MLP input, and against the S-lens's footprints there through its polar factor |
| `value_R`, `value_S` | the value row on the pole's sign, what the channel carries from the positions its head attends to: as a vector `(S # Q⁻¹) c` through the R-lens at `L − 1`'s output (from L1), and through the S-lens there |
| `gate_R`, `gate_S` | the gate row's own part, its head's shared gate direction projected out in the metric, the same way on both poles: when the channel opens |
| `gate_shared` | the full gate row's cosine with its head's shared direction, which is a head read (`heads/reads`' `gate_*`) |
| `cos_write_value`, `cos_write_gate` | cosines in the metric at the attention's input: positive where the channel writes toward what it carries (a copy) |
| `w_norm`, `null_share`, `vocab_skew`, `vocab_kurt` | as an MLP neuron's |

A DeltaNet channel's value row is its own row of the fused projection with the convolution's four taps summed (a
token held over the window), and its gate row is `z`'s. On ungated softmax attention layers with fitted synthetic ICA OV
bases (`ov-basis.pt`), `value_R`/`value_S` and `write_R`/`write_S` read the ICA filter and pattern columns while
`gate_R`/`gate_S` are empty (`neg_lobe`/`top_gate` NaN). `pipeline/activations.py --site ov` gives an OV neuron an MLP
neuron's statistics (`ov_neurons/acts`), and `pipeline/drivers.py` its exact drivers.

## Reading QK neurons

`pipeline/reads.py --parts qk` reads each side's row of the mixer's input projection on the pole's sign, at the layer's
input (`qk_neurons/reads/L<layer>.parquet`, v4.0 long format with `side = "k" | "q"` rows): through the R-lens at
`L − 1`'s output as a vector `(S # Q⁻¹) r` (from L1; or `r-lens/in.pt` from L0 on BAR models) and through the S-lens
there, as an OV neuron's value row. A row is the projection's times the convolution's taps summed, a token held over the
window, as the heads' QK reads take them; the largest tap's sign differs from the sum's in 0-6% of channels
(Olmicro-275M, Qwen3.5-2B). `lag` gives the largest tap's lag (keys mostly look one token back, queries at their own
token) and `tap` its share of the taps. The two lenses hit rows nearly independently (§34), so the card shows both.
`pipeline/activations.py --site qk` runs the delta rule exactly beside the model and collects both sides as MLP neurons
are collected (`qk_neurons/acts`, long format with `side = "k" | "q"`), and `pipeline/drivers.py` gives each side's
exact drivers, the delta rule continued from the memory and convolution state each document's prefix left.

## Reading K and Q neurons

`pipeline/fit_bases.py --sides k,q,ov` fits per-head `logcosh` FastICA bases (`rslens.ica`) on softmax attention keys,
queries, and ungated pre-`o_proj` outputs (`kq-basis.pt` and `ov-basis.pt`), block-splitting rotary RoPE coordinates
from free NoPE coordinates (or shifted/unshifted half-keys on Daughter) so rotary pairs never mix with non-rotary ones.
On Sprout 1.1 `btga-bgdn-{pico,nano,micro}` (all 16 layers), natural per-channel K and Q units need no ICA fit (while
`tga-micro` has fused natural QK neurons on all 16 layers, 12 DeltaNet + 4 plain TGA). `pipeline/reads.py --parts k,q` reads each K and Q neuron pole's row through both lenses (`read_R`,
`read_S`, `_z`), recording basis statistics (`live`, `stability`, `kurtosis`, `skew`, `rotary`) plus `beta` on K
neurons (the mean query's pull on the channel). `pipeline/activations.py --site k,q` collects activation statistics,
`pipeline/drivers.py` exact drivers, and `pipeline/firings.py --parts kq` firing-averaged reads (`write_R`/`write_S` via
`feeds_ov @ W_O`), folded source shares, and `match_*` positions and contexts, while `pipeline/edges.py --site kq`
computes direct weight edges and intra-layer `bilinear_M` K↔Q pairings into `graph/L*.parquet`.

## Reading tokens

`pipeline/tokens.py` reads each kept token's two rows end to end (`tokens/reads.parquet`, §28). The S-lens's `out` target at
the penultimate layer (or the final readout on BAR models and Daughter) is the corpus-averaged map `T` from the
embeddings to the R-lens's target, the same double sum over position pairs an R-lens seeded at the embeddings would be,
so it needs no new fit. `write_R` (what the token makes the model say, here and later): its centred embedding row through
`T`, read as a write is, `softmax(W_U · norm(T x_v))`. `read_S` (which input tokens make the model say it): its
unembedding row times the final norm's weight, pulled back through `T` at unit length against the centred embeddings, as a
pole's `read_S`. Each has a `_z` variant over every kept token's row, and the row carries the token's count in the
activation corpora. `pipeline/index.py` builds the companion inverted index `tokens/units.parquet` across all sites and
five roles (`write_R`, `write_R_z`, `read_S`, `read_R_z`, `drivers`; for `qk`, input roles index `side="k"` and write
roles index `side="q"` firing writes). The logit lens's reads (`T = I`) and the comparisons stay in `checks/token_rows.py`.

## Activations, drivers and tests

- **Activations** (`pipeline/activations.py`): one half-precision pass (fp32 on Daughter) with eager attention over the
  activation corpora (below), hooking each `down_proj` input and each head's output. Per pole: exact counts of `|act|`
  on a quarter-octave grid from 2⁻¹⁰ to 2¹⁰, which give `rate` (past `act_top / 4`) and the quantiles; the top firing in
  each document, keeping the 64 best, each with its gate pre-activation (`top_gate`; `neg_lobe`, the share below zero);
  multi-token triggers (`peak_ngrams`, `ngram_mode`, `ngram_lift`); and position 0 from every kept token run alone. Per
  head, the same for the output norm `‖W_O^h z‖`, plus attention patterns (sink, previous, self); induction and
  duplicate-token scores from 64 random sequences said twice (what its firings write is `heads/firings`' `attn_R`, from
  `pipeline/firings.py`). Per OV neuron (`--site ov`), the MLP neurons' statistics of its activation, the output
  projection's input (gated or projected into `ov-basis.pt`). Per QK neuron (`--site qk`), the same statistics in long
  format (`side = "k" | "q"`) with `top_side_val` holding the key's `β̄` or the query's `q̂_c` at each top firing. Per K
  and Q neuron (`--site k,q`), the same statistics on each side's channel activations. `cur_mode`, `next_mode` (neurons)
  and `cur_mode`, `src_mode` (heads): the share of top firings on the most common peak (or query) token, before the most
  common next token, or attending most to the most common token.
- **Firing reads and folded aggregate source shares** (`pipeline/firings.py`, each site's `firings` table). Per pole,
  the mean over its top firings of the residual entering the MLP (`before`, through `mid`), the layer's MLP output there
  (`mlp`, through `out`), and the final residual through the unembedding (`pred`, the model's mean next-token logit),
  each with a `_z` variant across the layer's poles that fired (a pole with no firing has −1, NaN and an empty preview).
  Each firing is scaled by its own residual's RMS. They average over every top firing, so they stay off the label cards.
  An OV neuron's (`--parts ov`, `ov_neurons/firings`) are `before`, `attn`, `pred`, and looked-at `src_*` positions and
  contexts. A QK neuron's (`--parts qk`, `qk_neurons/firings`, long format `side = "k" | "q"`) are `before`, `attn`,
  `pred`, `write` (a read's part of the mixer's output, or a key's term in every later read of its slot), first-5-firing
  `card_write_R_*`, and on `side="q"` rows the top writer's `src_*`. A K or Q neuron's (`--parts kq`) are `before`,
  `write` (via `feeds_ov @ W_O`), `pred`, and `match_*` positions and contexts.
- **What a pole does to what it reads** (`parallel`, `orthogonal`, in `mlp_neurons/firings`). Under RelP's rules a firing's
  activation is exactly linear in the residual, `a = c · x` with `c = ½ (φ(g) / g) k (u r_gate + g r_up)` (`k` the norm's scale,
  `g`, `u` the gate and up values there), so the neuron's contribution is the rank-one map `x → w (c · x)`. `parallel = c · w` is
  the factor it adds along what it reads (positive amplifies, negative suppresses: the residual's component along `c` becomes
  `1 + parallel` times itself). `orthogonal = √(‖c‖²‖w‖² − (c · w)²)` is what it adds off that direction, on the same scale. Both are means
  over the pole's firings, cannot be read from the weights alone (scaling `up` against `down` leaves the model unchanged but not
  `‖w‖ / ‖r‖`), and neither depends on the size of the input. `parallel` needs no metric on the residual; `orthogonal` uses the Euclidean one the lenses read in.
- **In-context RelP sources and graph parts** (`pipeline/firings.py`, unified into `firings` + `graph/L*.parquet`).
  At each unit's first 5 top firings, `sources.Stream` (and `sources.fused` across `heads`, `ov`, `qk`, `kq` in a single
  pass) computes the exact RelP split over the embedding, heads, OV neurons, earlier MLP neurons, and constant terms.
  Aggregate shares (`emb_share`, `head_share`, `mlp_share`, `const_share`, `n_contexts`; per-channel `{v,q,k}_*_share`
  on heads, `{v,g}_*_share` on OV, `{o,r}_*_share` on experts) fold directly into each site's `firings` table. All
  unit-to-unit links emit into disjoint destination-layer graph shards coalesced into `graph/L<m>.parquet`:
  - `context_driven`: upstream `mlp`, `head`, and `ov` RelP shares driving the firing unit (for heads: value `v`, query
    `q`, and key `k` channels, Elhage et al.'s Q-, K-, and V-composition; for OV neurons: value `v` and gate `g`; for
    QK neurons: `k` and `q` via `relp.layers`'s pseudo-values `U = L⁻¹ diag(β) V`; for experts: output `o` and router `r`).
  - `context_through` and `context_feed`: intra-layer routing from `qk`, `k`, and `q` neurons into same-layer `ov`
    neurons (exact slot decomposition for QK; first-order softmax logit derivative for K and Q).
  - `context_match`: in-context K↔Q attention matches (`channel = "k_match"` or `"q_match"`).
  - `context_with`: upstream MLP poles active at `act_top / 4` or more at the firing, scored by co-firing lift.
- **Drivers** (`pipeline/drivers.py`): every kept token at position 24 of 8 documents (4 web, 2 code, 2 chat; 8
  generated poems on Daughter), before the documents' own next 16 tokens. Per pole, the 64 tokens with the largest mean
  activation at the token and summed over the 16 after; per head, the largest output norm at the token (`drivers`) and
  the most attention received from the 16 after (`keys`); per OV, QK (`side = "k" | "q"`), K, and Q neuron pole, each
  side's activation, as an MLP pole's. Each document's prefix before the position is run once and its cache copied for
  every token, 12 minutes against 27 for Qwen3-8B and 24 against 53 for Gemma 4 on an H100 (the top 8 of the 64 tokens
  match a run without it 98.6-98.8% of the time).
- **Reads at firings** (`checks/reads_at_firings.py`, after `drivers.py` and `reads.py`; a check, not a table): how often
  each read names what is counted around a unit, as a z on a list of tokens against mismatched pairs, the share of each
  layer's units at a 5% false discovery rate: an MLP neuron's `read_S` on its peak tokens, `read_R` on its exact drivers,
  `write_R` on the tokens after its firings, `write_S` on its peak tokens; a head's reads on its own top firings (§8,
  §11). A firing is a sample, so these are population results about the reads; the catalog keeps no per-unit test.

## Edges and the v4.0 circuit graph (`graph/L*.parquet`)

`pipeline/edges.py` links units through the residual stream from the weights alone, writing canonical 14-column graph
shards (`graph/weights_<site>_L<m>.parquet`) that `pipeline/index.py` coalesces alongside `firings.py`'s in-context
shards into `<model>/graph/L<m>.parquet` (replacing the earlier separate `edges/` and `sources/` wide tables). Every
edge uses the residual's metric (`cov.pt`) at the receiving site (`mid` for MLPs/experts, `in` for heads/OV/QK/K/Q;
§29):

- **`--site mlp` (MLP poles and attention heads):** `mlp→mlp` (channel `read`, signed cosine `|cos| ≥ 5/√d`, ranked by
  `|push| = |cos| · act_top_A · ‖w_A‖ · gain / rms_M`), plus `head→mlp` (`read`), `mlp→head`, and `head→head` (channels
  `v`, `q`, `k`). Each head is represented by gauge-invariant, GQA-distinct factored operators
  (`neuron_lens.units.heads.operators`) — folding the orthogonal half-gram square roots `(V S_in² Vᵀ)^½`,
  `(Oᵀ S_w⁻² O)^½`, `(K S_in² Kᵀ)^½`, `(Q S_in² Qᵀ)^½`, plus activation-averaged q/k/v norm derivatives, per-head RoPE
  offset rotations, and output/SiLU gates. Head edges use the unsigned Frobenius composition cosine
  `cos = ‖B A‖_F / (‖B‖_F ‖A‖_F)`, filtered by a Haar-rotation tail-matched floor (`cos_floor`), and ranked by modeled
  RMS `push = cos · a_t · gain / rms_t`.
- **`--site ov` (OV neurons):** rank one as an MLP pole is — `ov→mlp` (`read`), `mlp→ov` and `ov→ov` (channels `v` and
  `g`). Where both poles of an OV neuron share a read sign (shared gate `g` or one-sided DeltaNet `v`), edges emit both
  `dst_pole = +1` and `dst_pole = −1` (never `0`, which is strictly reserved for unsigned `head` and `expert` units) so
  weight edges join 1-to-1 with `units.parquet` and `context_driven`.
- **`--site qk` (QK neurons):** rank one on each side at the mixer's input (`mlp→qk`, `ov→qk`, channels `k` and `q`). A
  QK neuron's write is filled in context, so it has no weight edges out; what it feeds into OV neurons is recorded as
  `context_feed` and `context_through`.
- **`--site kq` (K and Q neurons):** `mlp→k`, `mlp→q`, `ov→k`, `ov→q` (channels `k` and `q`), plus intra-layer
  `bilinear_M` K↔Q pairings (`src_site="k"`, `dst_site="q"`, `channel="pair"`, `value = |M|`).
- **`--site experts` (MoE experts):** mean maps factored as heads are (`mlp→expert`, `head→expert`, `expert→expert` on
  channels `o` and router margin `r`; `expert→mlp` and `expert→head`).

## Catalog v4.0 harmonized layout and indexing (`pipeline/index.py`)

Every model folder uses one harmonized layout and a canonical 4-column primary key `(site, layer, unit, pole)` across
all unit tables (`pole` is `+1`/`−1` for signed `mlp`, `ov`, `qk`, `k`, `q`, and strictly `0` for unsigned `head`,
`expert`, `shared_expert`). Display `unit_id` uses Unicode minus `−` (`U+2212`), so SQL queries filter on
`(site, layer, unit, pole)`. Scores are stored in `tf32`-rounded `float32` (`zstd` level 3, `BYTE_STREAM_SPLIT`).

`pipeline/index.py` is a fast, bounded-RAM CPU post-stage that produces the four top-level index and metadata artifacts:

- **`graph/L<m>.parquet`:** coalesced 14-column inter-unit circuit graph (`src_site`, `src_layer`, `src_unit`,
  `src_pole`, `dst_site`, `dst_layer`, `dst_unit`, `dst_pole`, `channel`, `mechanism`, `value`, `aux`, `rank_in`,
  `rank_out`) covering `weight`, `bilinear_M`, `context_driven`, `context_through`, `context_feed`, `context_match`, and
  `context_with`.
- **`units.parquet`:** lightweight all-sites catalog index (default HF viewer config `units`) with identity, `depth_band`,
  `live`, pre-evaluated `silent` (using per-layer `silent_floor`: `0.05` on pre-norm MLP/OV layers,
  `0.05 × min(1, median(act_top))` on post-norm/peri-norm layers and other sites), normalized labels, depth-plan and
  top-8 previews, activity scalars, folded lineage columns, and graph degrees/reverse hubness (`hub_weight_out`,
  `hub_ctx_out`).
- **`tokens/units.parquet`:** inverted `(token, token_str, role, site, rank) → (layer, unit, pole, value)` index across
  5 roles (`write_R`, `write_R_z`, `read_S`, `read_R_z`, `drivers`; top-32 per site).
- **`layers.parquet` and `manifest.json`:** per-layer geometry, basis kinds (`ov_basis_kind`, `kq_basis_kind`,
  `rotary_dims`), reading plans, per-site silent floors (`silent_floor_*`), residual RMS scales, BAR routing stats, and
  self-describing v4.0 format metadata and table inventory.

## Labels

`pipeline/labels.py` writes an evidence card per unit and has Claude Haiku 5.5 (Gemini 4 Neon for Daughter) label each
through the Message Batches API: where the unit fires, what it writes when amplified (and for heads/OV/Q, what it
attends to; for K, what matches it; for experts, what routes it), each with a confidence. A pole's card shows the one
input read and one write read its model's reading plan names for its depth (24 tokens each, without strengths), the
tokens the two share, and its first 5 top contexts; a head's card its attention patterns, the plan's OV read, its QK
read, its drivers and contexts. Nothing else goes on a card, and the prompt says what each part is without saying how to
weigh it: the labeller is left to read the evidence itself. One prompt serves every model, with the model's worked
examples (`scripts/prompts/<model>/`). Labels are soft: weighted, with a confidence. A QK neuron's card shows each
pole's two columns: the key (its row's S and R reads, the lag its convolution mostly looks back, what its writes become,
its top contexts) and the query (the same, with what its reads write, and its top contexts with each read's top writer
marked); it is labelled `key`, `query` and `writes`. K and Q cards (`--side k`, `--side q`) show S and R reads, exact
drivers, and the first 5 `match_contexts`, skipping dead (`live = false`) ICA channels. `inherit` copies a labelled
sibling's labels row for row on index-aligned sites (`mlp`, natural gated `ov`, `qk`, `heads`, `experts`) and skips or
refuses independently fitted synthetic ICA layers (`ov` with fitted bases, non-natural `k`/`q`), which are
checkpoint-specific.

**Cards stay leak-free.** Scoring uses a unit's top documents past the first 5 (`N_CONTEXTS`), so nothing on a card may
summarize them: no peak-token counts or agreement shares over all top documents, no ablation in top contexts. Scoring
contexts end at the firing token. `checks/relabel_check.py --poles all` and `pipeline/labels.py check` score the catalog's
MLP neuron, OV neuron, head and expert labels by detection, `checks/simulate_labels.py` by simulation, and
`checks/lens_blind.py` and `checks/haiku_blind.py` the blind test's arms by detection and steering (§13).

## Token mask

Undertrained tokens drive some early MLP neurons to huge activations (L2 mlp6311 + reaches 132.7 on `�`).
Every token read covers only `catalog.kept()`: tokens seen 5+ times in the four activation corpora
(87.9M tokens; `pipeline/token_counts.py`), without byte-fallback pieces, 103,830 of 151,669. A DCLM-only
count would keep 36,008 and drop most Chinese tokens.

## Corpora

**Lens corpus** (`pipeline/lens_corpus.py`): rows `[0, 1000)` of
[`HuggingFaceFW/dclm_100BT-shuffled`](https://huggingface.co/datasets/HuggingFaceFW/dclm_100BT-shuffled)
at revision `2fa015e4`, row ids in `data/corpus/dclm.provenance.json`. The set is globally shuffled, so
its first rows are a uniform sample, and a larger `--docs` extends the same list. Text lens fits default to 512
documents stratified across 128, 256, and 384 tokens (weighted by valid position count; earlier 3.x fits used 1,000
128-token documents). Daughter uses 1,000 generated 128-character Chinese poems (`data/corpus/daughter.jsonl`).

**Activation corpora** (`pipeline/act_corpus.py`, provenance in `data/corpus/act-<slice>.provenance.json`),
up to 256 tokens a document:

| slice | source | documents | positions |
|---|---|---|---|
| dclm | DCLM-shuffled from row 1,000 (none in the lens corpus) | 40,000 | 9.46M |
| zh | [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) `cmn_Hani` | 8,000 | 1.89M |
| code | [codeparrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) Python, leading comment and blank lines stripped | 7,990 | 1.98M |
| chat | [UltraChat-200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) `test_sft`, in the chat template | 8,000 | 2.04M |

DCLM alone would make Chinese- and code-specialized neurons look dead (they are 2-6% of some layers,
§2). The chat slice gives the speaker frame the chat model was trained for; frames matter for steering
(§3 steers in document contexts, §14 in "Who are you?", §13 both). Only the DCLM slice is a uniform
sample; the zh slice is largely traditional script, code is Python only, chat is one synthetic
dataset written by ChatGPT on both sides.

## Gemma 4 12B

The second model is the base model `google/gemma-4-12B` (`gemma4_unified`): 48 decoder layers, a
3,840-dimensional residual stream, 15,360 GELU-tanh MLP neurons and 16 query heads a layer, 262,144
tokens, and image and audio inputs. `NEURON_LENS_MODEL=google/gemma-4-12B` selects it for every
stage. `neuron_lens/models/{registry,geometry,projections}.py` hold its routing, geometry and weight projections, `neuron_lens/units/mlp.py` its MLP neurons' directions,
`neuron_lens/data/media.py` its image and audio documents (and `multimodal_embeds`, their residual input);
its layers are composed from `relp.layers`'s components. The
tables, tests and conventions are Qwen3-8B's, with these differences:

- **The write and read.** The MLP output passes a post-feedforward RMSNorm before the residual, and
  each layer's output is scaled by a learned `layer_scalar` `s`. A neuron's write is what reaches the
  residual, `s · γ_post ⊙ W_down[:, n]`, with the norm's scale held constant as the LN rule holds it
  (a direction: its size at a position also depends on that position's norm). The read rows are
  `W_gate[n]` and `W_up[n]` times the pre-feedforward norm's weight. Activations are
  `gelu_tanh(a·x̂)(b·x̂)` and take both signs, so each neuron has two poles. The residual's coordinates differ in
  scale by 80-1,600× (99th over 1st percentile) and the norms' weights undo it (`γ ≈ 1/σ`, correlation 0.91-0.99), so
  a read that turns a row into a vector goes through the metric, or it lands on the few coordinates where the residual
  barely moves (Reading MLP neurons; §29).
- **Heads.** Layers 5, 11, …, 47 are global; the others attend within a 1,024-token window. Sliding
  layers have 8 key-value heads of size 256; global layers one of size 512, whose keys are also its
  values (no `v_proj`), with RoPE on a quarter of each head. Values pass a weightless RMSNorm, read
  with its true derivative averaged over positions, as the q/k norms are. The attention output
  passes a post-attention RMSNorm, so a head's write is `W_O^h` times that norm's weight. `kv_head`
  in the head tables follows each layer's grouping.
- **RelP rules.** As for Qwen3-8B, with the four residual norms (input, post-attention, pre- and
  post-feedforward) holding their scale, and the identity rule for GELU-tanh: `gelu(g)` is linearized
  as `φ(g)·dg` with `φ(g) = gelu(g)/g`. The value norm sits inside attention and keeps its true
  derivative.
- **Tokens and output.** Embeddings enter the residual times √3840 and are tied to the unembedding;
  S-lens reads use them so scaled. Final logits pass a softcap, `30 · tanh(x / 30)`, which the
  catalog's R-lens probabilities and the causal checks include; `checks/reads_at_firings.py`'s z-scores use the
  logits before it (the cap keeps each token's order). Every document starts with `<bos>`, the
  attention sink, so activation statistics leave out position 0 and the `first_*` columns are at
  position 1. The kept tokens are 123,774 of 262,144 (the same corpora, 92.6M Gemma tokens).
- **Lenses.** Fitted as Qwen3-8B's, on the same 512 stratified DCLM documents (128, 256, and 384 tokens; earlier
  3.x fits used 1,000 128-token documents, at about 16 s a document per lens on one H100). Split-half differences are
  0.01-0.12 by layer for the R-lens (median about 0.05, largest early) and 0.01-0.07 for the S-lens.
- **Corpora.** The activation slices are Qwen3-8B's rows at the same revisions, except that the chat
  slice is rendered as plain `User:` / `Assistant:` turns (the base model has no chat template), in
  its own file, `act-chat-gemma-4-12b.jsonl`; `first_chat` is on the first token of `User:`.
- **Head tests.** A head test's p is bounded below by `1/(H(H − 1) + 1)`, its layer's mismatched pairs, which is 1/241
  with 16 heads a layer, so BH over all heads passes only when many heads sit near that floor; `checks/reads_at_firings.py` also reports the share at an
  uncorrected p of 0.05 (`_p05`, 5% by chance; §15).
- **The causal sample** (`checks/causal_lens.py`) is 24 random neurons a layer, both poles, with the
  write added after the post-feedforward norm at its scale.
- **Versions.** `google/gemma-4-12B` at revision `023679ed`, transformers 5.22.0 and PyTorch 2.13.0.

### Images and sound

Gemma 4 has no vision or audio encoder network. Each embedder is linear up to its norms: an image's
48 × 48-pixel patches pass `LN → Dense → LN → +position → LN → RMSNorm → Linear`, a sound's 40 ms
frames of 640 samples `RMSNorm → Linear`. Under the LN rule both are linear maps, so a covector on
the residual maps back exactly to pixels or samples. The patch embedder has rank 2,041; frames reach
a 640-dimensional subspace.

- **Documents** (`neuron_lens/data/media.py`). An image is 384 × 384 pixels, 64 slots of 48 × 48 patches
  (an 8 × 8 grid); a sound is the middle 2.56 s of a clip at 16 kHz, 64 slots of 40 ms. Each sits in
  a short text prompt. In sliding layers an image's slots attend to each other both ways, as the model
  does for one image. Clips with a digitally silent frame are skipped: it embeds to zero, where every
  norm's derivative is `1/√ε`.
- **Media lenses** (`pipeline/fit_lenses.py --modality image|audio`). The R-lens seeds every position from the
  first slot on and averages its sources over the slots; the S-lens seeds only the subspace the
  embedder reaches (`basis`: 2,048 directions for images, 640 for audio), which is exact for media
  inputs and costs 0.1-0.3 of a text document, and averages its targets over the slots. Images: COCO
  2014 validation (1,000 for the S-lens, 512 for the R-lens); sounds: ESC-50 (1,615 kept clips, 512).
  RelP's rules beat the true derivative on held-out images and sounds too (`checks/rule_diag.py`). The
  R-lens can't be seeded in a subspace the same way: writes are read along the unembedding's
  low-energy directions too.
- **Exemplars** (`pipeline/media/activations.py`, collections in `neuron_lens/data/media_sets.py`). 49,694
  images and 49,703 sounds streamed from 49 and 11 labelled Hub datasets with seed-0 shuffles, plus
  synthetic probes with exact labels, each labelled `source:label`. Images are centre-cropped,
  documents and drawings letterboxed. Per pole: its mean activation over each document's slots; each
  label's z over the documents; the top label is *reliable* if it passes the 99th percentile of a
  shuffled-label null for its layer and sits in the top 5 of both halves of the documents. A held-out
  AUROC scores the label chosen on even documents on the odd ones. Each pole keeps its 64 top
  documents. `data/corpus/media-{image,audio}.provenance.json` lists every source with its split,
  revision, sample size and license; `media/<modality>_docs.parquet` has each document's row and the
  SHA-1 of its bytes.
- **Reads** (`pipeline/media/tables.py`). A pole's read direction through the media S-lens `mid`, mapped back
  through the embedder: `read_png` (a 48 × 48 patch, ±3 standard deviations around grey) or
  `read_wave` (640 samples). Its write through the media R-lens: `write_R`, what it makes the model
  say in image or audio contexts. A read is one slot pattern summed over the slots, not a map of where.
- **Optimised reads** (`pipeline/media/optimised.py`). For the 48 poles a layer (L0-L35) with the strongest
  reliable label: one pattern in all 64 slots, started from the read and optimised by gradient ascent
  through the model (24 Adam steps over 128 images or clips; at most 8% of the pixel range, or 0.3 of
  each frame's RMS), scored by its gain on 8 held-out documents.
- **Cross-modal ranks** (`checks/crossmodal.py`) and **heads in media contexts**
  (`checks/head_media.py`): findings §17 and §18 give their setups.

## Qwen3.5

Qwen3.5 (dense 0.8B–9B and their bases, 27B, and the mixture of experts `Qwen/Qwen3.5-35B-A3B`) interleaves Gated
DeltaNet layers with gated softmax attention in a 3:1 pattern. `Qwen/Qwen3.5-35B-A3B` has 40 layers, a
2,048-dimensional residual stream, 30 Gated DeltaNet layers (16 key heads, 32 value heads of 128) and 10 gated
softmax-attention layers (16 query heads, 2 key-value heads of 256, RoPE on the first 64 dimensions of each head).
Every layer's MLP is 256 experts of 512 neurons, the router's top 8 weighted by its softmax renormalised over them, plus
a shared expert of 512 behind a sigmoid gate. `relp.layers` provides Gated DeltaNet, sparse MLPs, and the output gate on
attention (covering both Qwen3.5 dense models and the 35B-A3B MoE). The catalog stages read its DeltaNet heads, OV/QK/K/Q
neurons, and experts (below, and "Sparse MLPs in the catalog").

- **DeltaNet as attention.** Per value head the delta rule's output is `o = A v` with
  `A = W L⁻¹ diag(β)`, `W = (Q Kᵀ) ⊙ Γ` (causal, with its diagonal), `L = I + diag(β)((K Kᵀ) ⊙ Γ)`
  (strictly lower) and `Γ_ts = exp(gc_t − gc_s)` from the cumulative log decay: attention whose
  matrix does not depend on v (as in "The Hidden Attention of Mamba Models", Ali et al. 2024,
  [arXiv:2403.01590](https://arxiv.org/abs/2403.01590), for Mamba). The maps push tangents
  through q, k, β and the decay by hand, in chunks of 32 positions as flash-linear-attention runs
  the delta rule: within a chunk as small `Γ`-weighted matrices, across chunks through one
  `d_k × d_v` state per tangent and head. The decay's tangent moves `Γ` by `Γ_ts (dgc_t − dgc_s)`,
  and `L⁻¹` is a forward substitution with each chunk's `(I + diag(β) C)⁻¹` held, so cost and
  memory grow linearly with length. On CUDA the passes run as Triton kernels
  (`relp`'s CUDA kernels, products in TF32; MPS has matching Metal kernels); the torch passes in `relp.layers` are their
  reference and run elsewhere, and on CUDA too for heads whose sizes aren't powers of two (`supports`: Olmo Hybrid's
  keys of 96 and values of 192). Against the same kernels with exact fp32 products, one document's estimates move by a
  median 0.5% per layer for the R-lens and 0.2% for the S-lens (bf16 operands: 2.2% for the R-lens, for 3% more speed).
  The tests check the maps against autograd through HF's chunked kernel, and the kernels against the torch passes. The
  width-4 causal convolution is linear and exact.
- **Rules, by operation.** RelP's rules are applied to every operation of their kind, wherever it
  sits: residual-stream norms take the LN rule; activations of the form `x · g(x)` take the identity
  rule (SiLU in the experts, after the convolution and in DeltaNet's `silu(z)`). Elementwise products
  of two feature-like factors take the half rule (`β = 0.5`): SwiGLU's `act(g) · up`; DeltaNet's
  `norm(o) · silu(z)` takes `β_o = 0.5` on `norm(o)` (damping the recurrent-state Jacobian) and
  `β_z = 1.0` on `silu(z)` (preserving Euler degree-1 conservation, since `norm(o)` is degree 0 and
  `silu(z)` under the identity rule is degree 1). Scalar/sigmoid gates and mixing weights keep their
  true derivative: softmax attention's weights, gated attention's `o · σ(gate)` (true product rule,
  avoiding `0.5^L` cross-layer attenuation on a `(0, 1)` gate, matching the shared expert's gate),
  DeltaNet's `A` (through q, k, β and the decay), the router's weights over its chosen experts, and
  the shared expert's gate `σ(s)`. Per-head/score norms keep their true derivative too: q/k norms,
  Gemma 4's value norm, DeltaNet's L2 norms and DeltaNet's per-head output norm (`o_norm`, which
  removes radial scale inside each head as q/k/v norms do). Un-normed mixing and routing controls
  (gated attention's output gate, `a_proj`/`b_proj` in DeltaNet, MoE routers and shared-expert gates,
  like Pythia's un-normed queries and keys) read their input norm's true derivative (`_scores_norm`)
  so radial residual perturbations cannot leak into gates, `α`/`β`, or routing weights. Holding `A`
  and the router (as MambaLRP holds Mamba's input-dependent parameters) was weighed and set aside, so
  that DeltaNet and softmax layers are read alike and the lens keeps the routing paths the model uses.
- **Against the published R-lens** (Blank, Bhatia and Nanda; its rules are in the J++ code's
  `lrp.py`, preset `r+moe`, for Qwen3.6-35B-A3B, the same architecture). Its estimator reads the
  penultimate layer from 25 Pile prompts, skipping 4 positions, with an `out` target only; ours
  reads the same layer from 512 DCLM documents stratified across 128, 256 and 384 tokens (earlier
  releases: 1,000 of 128 tokens), skipping 16, weighted by valid position count, with `out` and `mid`
  targets and an S-lens. Its rule scope is by module: the token mixers (softmax attention and
  DeltaNet, everything inside them) keep plain autograd. The rules then differ in:

  | operation | published R-lens | here |
  |---|---|---|
  | residual norms; SwiGLU in routed and shared experts | LN; identity and half | the same |
  | softmax attention, q/k norms; DeltaNet's `A` and `o_norm` | true derivative | the same |
  | gated attention's `o · σ(gate)` and gate input norm | true derivative; LN rule | true derivative; true derivative (`_scores_norm`) |
  | DeltaNet's `a_proj`/`b_proj` input norm | LN rule | true derivative (`_scores_norm`) |
  | DeltaNet's convolution SiLU | true derivative | identity rule |
  | DeltaNet's `norm(o) · silu(z)` | true derivative | identity rule; `β_o = 0.5`, `β_z = 1.0` |
  | router weights over the chosen experts | held | true derivative (`_scores_norm`) |
  | shared expert's gate | held, and its branch's backward pass ×4 (swept) | true derivative (`_scores_norm`) |

  The DeltaNet SiLU and `norm(o) · silu(z)` rows apply RelP's own rules to operations the published
  module scope left out; the `_scores_norm`, router and shared-gate rows keep the mixing and routing
  paths active without radial leakage or swept scales.
- **Precedent.** AttnLRP keeps the router's path with a half rule, which its Mixtral test found more
  faithful than constant routing; MambaLRP holds Mamba's input-dependent parameters and puts the
  half rule on its output gate, which it found more faithful than holding the gate. None of the
  published lenses tested a rule for DeltaNet.
- **Document length.** Text lenses default to 512 DCLM documents stratified across 128, 256 and 384
  tokens (`LENS_SEQ_LENS`, pair-balanced across even/odd halves and weighted by valid position count,
  matching `metric.Sums`). All three bucket sizes are multiples of DeltaNet's `CHUNK = 32` and stay
  under `torch.compile`'s 8-shape cache limit. Earlier releases used 1,000 documents of 128 tokens;
  findings §33 measures length dependence across 128-512 tokens. A fit's cost per document grows
  linearly with length in Qwen3.5-0.8B, and five times from 128 to 512 tokens in Qwen3-0.6B.
- **DeltaNet heads in the catalog.** A head is a value head: its block of the output projection, its own value rows
  and its key head's query and key (Qwen3.5 has two value heads per key head, Olmo Hybrid one). DeltaNet layers have
  twice the heads of Qwen3.5's attention layers, so the stages keep heads in a grid of `geometry.max_heads` a layer and
  the head tables list the ones that exist. Its pattern is `A` itself (`relp.layers.delta_pattern`, exact: the tests
  rebuild the mixer's output from it), read as an attention pattern through `|A|` with each row at unit sum, the
  share of a position's output mixed from each earlier position's value: `A` can be negative (the delta rule
  subtracts what an earlier key wrote) and its rows don't sum to 1. Its OV map takes the value rows times the
  convolution summed over its four taps (the token held over the window), SiLU's ratio and the output's gate (the
  output norm's scale and `silu(z)`) averaged over positions; its QK map `q̂ · k̂` the query and key rows the same
  way, through their L2 norms' true derivative averaged over positions, without RoPE. Both leave out what else sets
  `A`: the decay, the write strength `β` and the delta rule's corrections. The decay and `β` get reads of their own
  (`beta_S`, `decay_S`: the input tokens that make a head write harder, or forget faster). The head sources split
  the value channel exactly, holding `A`, SiLU's ratio and the gate; the query, key, `β` and decay channels, which
  set `A` together, are left for later.
- **Memory.** The decoder stack is 68 GB in bf16, which leaves about 15 GiB of an 80 GB H100. A
  512-token document's maps take about 7 GiB and a layer step 1.5-2 GiB at a dim batch of 32, so
  both lenses fit with their sums on the GPU. A larger dim batch gains nothing: a step at 64 takes
  twice as long.

### Sparse MLPs in the catalog

Qwen3.5-35B-A3B, Qwen3-30B-A3B and OLMoE-1B-7B run through the catalog's MLP neuron stages as dense models do
(`neuron_lens/models/experts.py`).

- **MLP neurons.** A sparse layer's neurons are its experts' side by side, then its shared expert's: neuron `e · I + i`
  is neuron `i` of expert `e`, and `E · I + j` the shared expert's `j` (Qwen3.5-35B-A3B: 256 × 512 + 512 = 131,584 a
  layer; Qwen3-30B-A3B 128 × 768; OLMoE 64 × 1024). The catalog needs one width for every layer, so a model with dense
  layers between its sparse ones is refused. Index columns are int32 where a layer has 2¹⁵ neurons or more.
- **Activations.** A neuron's activation is the coefficient of its write in the MLP's output, so that the output is
  `Σ a_n w_n` as for a dense MLP: `ρ · silu(g) · u` where the router chooses its expert, `ρ` the routing weight there
  (renormalised over the top `k`, or OLMoE's softmax value), 0 elsewhere; a shared neuron's is `σ(s) · silu(g) · u`. The
  stages read the routing from the experts' own inputs and recompute the gate and up projections at the routed pairs
  (the experts' forward pass keeps them), which reproduce the MLP's output to fp32 rounding (relative 10⁻⁶ on the tiny
  test checkpoints). Rates and quantiles count every position, a routed neuron's unrouted ones at 0; its top documents
  are those its expert reaches, padded where fewer than 64 do (`top_doc` −1, `top_val` NaN), and `drivers.py`'s drivers
  average over the documents with the zeros where a token doesn't route to the expert.
- **Sources and firings.** The split of a routed neuron's activation holds its routing weight, as it holds the norm's
  scale; the weight multiplies the activation and every source's part alike, so it leaves the shares unchanged. As a
  source, an upstream neuron's part is its activation (with its weight) times its write, read a layer at a time from the
  experts' own weights rather than from a `[d, L·f]` matrix (43 GB in fp32 for the 35B-A3B). `parallel` and `orthogonal`
  carry the routing weight at the firing: the neuron's map is `x → ρ w (c · x)`.
- **Edges** are computed a block of source neurons at a time where a layer pair's cosines pass 2³¹ entries: a dense
  model's pairs stay whole. Qwen3.5-35B-A3B's 780 pairs of 263,168 poles take about 26,000 blocks.
- **Experts** are units as heads are, with every table a head has, collected where the heads are (`activations.py` and
  `drivers.py` in the pass from layer 0, `firings.py --parts experts`, `edges.py --site experts`, `labels.py --side
  experts`). An expert's activation is the norm of its output, `|ρ · W_down,e (act(g) ⊙ u)|` where the router chooses it
  and 0 elsewhere (its outputs add up to the MLP's to fp32 rounding), counted from position 1 on the grid a head's
  output norm is.
  - `experts/acts` (`activations.py`): its output statistics as a head's (`act_top`, `act_max`, `rate` past `act_top / 4`,
    quantiles, its top 64 documents by that norm with the routing weight there, `top_weight`), its routing (`routed`, the
    share of positions routed to it, and `weight`, its mean routing weight there), and its neurons' mean RelP factors
    over its routed positions (`mean_cg`, `mean_cu`, the routing weight included). `experts/drivers` (`drivers.py`): the
    tokens at which its output is largest (`drivers`) and at which the router weighs it most (`routes`).
  - `experts/reads` (`reads.py`): the router's row for the expert (times the MLP input norm's scale) less the rows' mean,
    read as a pole's read is (`router_R`, `router_S`). Adding a vector to every row changes no choice, so the margin over
    the mean is what routes; the mean is not small (in Qwen3-30B-A3B and Qwen3.5-35B-A3B it is 0.6-0.8 of a row's length
    and each row sits at cosine 0.6-0.8 with it), and an uncentred read is mostly that shared part. And its mean map
    `M = W_down (diag(cg) W_gate + diag(cu) W_up)`, the expert's linear map at its neurons' mean factors, read as a
    head's OV map (`ov_R`, `ov_S`, each token's z in its own column; `ov_R_copy`, `ov_S_copy`). The mean averages over
    gates that vary from position to position: it says what the expert does on average where it is chosen, as OV says
    what a head does per unit of attention.
  - `experts/firings` (`firings.py --parts experts`): at its top firings the residual entering the MLP, the MLP's write
    and the expert's own (`write_R`, `write_S`), and the prediction; plus folded aggregate RelP source shares at its
    first 5 top firings for two drives over the embedding, heads, neurons and constant terms — its output's norm
    (`o_*_share`: `|o| = Σ_i λ_i ρ a_i` over its neurons, `λ_i = ⟨w_i, o⟩ / |o|²`, each `a_i` by its RelP factors, the
    routing weight cancelling from the shares) and its router's margin (`r_*_share`) — while per-unit drivers and
    co-firing poles go into `graph/L*.parquet`.
  - Expert weight edges (`edges.py --site experts`): the mean map factored as a head's OV is, at full rank (a write
    factor with `src srcᵀ = M S_in² Mᵀ` and a receiving factor with `oᵀ o = Mᵀ S_w⁻² M`, from Cholesky factors of the
    `I × I` Grams, jittered where a neuron never contributes), into the output (`o`) and the router (`r`) from earlier
    poles, heads and experts and out of the write to later ones, written into `graph/L*.parquet`. The mean maps'
    effective ranks in the metrics, `(Σσ²)² / Σσ⁴`, go to `data/summary/edges_experts_<model>.log`.
  - `experts/labels` (`labels.py --side experts`): `fires`, `routed` and `writes`, from a card with its router read at a
    neuron's input depth and its OV read at a head's. `pipeline/labels.py check --side experts` tests them blind as the
    heads' are: `fires` and `routed` against held-out firings, `writes` against what the expert's own output promotes
    there (`write_R_z`).
- **Scale.** The MLP neuron stages grow with the neurons, twelve times Qwen3-8B's for the 35B-A3B. `activations.py`
  keeps 290 MB of device buffers a layer (11.6 GB for 40 layers beside 67 GB of weights and the heads' statistics) and
  runs in layer groups (`--layers a-b`; the group from layer 0 collects the heads, the others stop each pass after their
  last layer); `drivers.py` keeps 270 MB a layer and takes `--layers` too; `reads.py` makes the unembedding products a
  chunk at a time past 2³² entries; `firings.py`'s state is 2.2 GB a site a layer on the CPU (run a few layers at a
  time), and its fp32 pass keeps decoder layers in their checkpoint half dtype (or pinned host memory past `--offload N`)
  and upcasts one layer at a time to fp32 (`sources.Fp32Cast`), fitting 27B–35B models on an 80 GB GPU without extra
  weight copies.

## Pythia

The Pythia suite (EleutherAI's GPT-NeoX models, 14M to 12B) trains every size on the same data in the
same order, and keeps 154 checkpoints of each run (steps 0, 1, 2, 4, …, 512, then every 1,000 to
143,000; each a branch of the model's repo, `main` the last). It is the size ladder without
Qwen3's confounds (findings §20): one data order, sizes trained from scratch, and checkpoints that
compare sizes at equal tokens. The estimator and the catalog stages cover its architecture; three facts in
`models/geometry.py` (`n_poles`, `parallel`, `centred`) carry the differences, which the stages read instead of branching on
the model.

- **Architecture.** LayerNorms with biases; attention through one fused `query_key_value`
  projection (per head the query, key and value rows) with biases, RoPE on the first quarter of
  each head, no grouping; an ungated MLP, `W_out GELU(W_in x + b_in) + b_out` (the erf GELU); and
  parallel blocks, `h + attn(ln₁(h)) + mlp(ln₂(h))`, both sublayers reading the layer's input.
  The unembedding is untied.
- **Rules.** A LayerNorm takes the LN rule with its centring kept: `γ ⊙ (x − mean x) · r` with
  `r` held. The centring is linear, so only the rsqrt is a choice, the one made for RMSNorms; the
  bias is a constant. The GELU takes the identity rule, `φ = Φ`, the normal CDF; with no gate,
  there is no half rule. Biases enter the primal only (a q or k bias still moves the attention
  pattern's derivative, through the queries and keys it shifts).
- **The scores' input norm.** The queries and keys read the input LayerNorm's true derivative,
  `γ r (P − x̂x̂ᵀ/d)`, and the values its LN rule. The LN rule holds a norm's scale so that a linear reader decomposes
  the forward pass (`f(x) = A x`); the scores keep their true derivative (softmax attention's), and a held scale makes
  them quadratic in the residual where the model's are scale-free, so the true softmax derivative answers a rescaling of
  the residual (its radial part, along `x̂`) as a change of temperature that the model's norm divides out. With q/k norms
  (Qwen3, Gemma 4, Qwen3.5) the scores are scale-free already and their norms' true derivative removes the same part, so
  the rule changes nothing there and applies only where they are absent. Under the plain LN rule the error compounded:
  on Pythia-1.4B the R-lens gained 232× on one direction from L3 against the true Jacobian's 0.58×, the direction held
  86-96% of the lens at L0-L4, and every write read alike. With the rule, writes' transported directions meet the true
  Jacobian's at cosine 0.38-0.73 from L3 and 0.71-0.88 from L9 (against about 0 and 0.05-0.27; autograd under
  `relp_rules` on the real model, 8 documents), and in a 400-document fit the steering check's r rises from 0.05-0.38 to
  0.27-0.82 at L0-L11. A smaller mode stays at L0-L5 (0.41-0.85 of the lens), which the brute-force check puts on the
  identity rule; it is open. The catalog's QK reads (`pipeline/reads.py`) read the queries and keys the same way, through the
  input norm's true derivative averaged over positions (`pipeline/activations.py`'s `in_r`, `in_m`), as Qwen3's and Gemma 4's
  go through their q/k norms'.
- **Parallel blocks.** The MLP reads what the attention reads, so `mid`, the residual the MLP reads,
  is the layer's input: `mid[L]` is `out[L − 1]` for both lenses (the R-lens's `mid[0]` is its
  read of the embeddings, the S-lens's the identity). The fits keep both targets, so every
  stage reads Pythia's lenses as it reads the others'. Both sublayers write `out`, so a read of a
  head's write that takes the R-lens's `mid` on the other models takes its `out` here (`lenses.head_write_lens`).
- **Checkpoints.** `pipeline/fit_lenses.py --revision step<N>` fits a checkpoint, written as
  `<lens>-pythia-<size>-step<N>-L<layers>-dclm.pt`; `scripts/ops/fit_queue.sh` takes `model@step<N>`.
  The release has no place for checkpoints yet, so the queue keeps them local.
- **MLP neurons.** One pole each: GELU's negative side is a dip to −0.17, not a second direction as
  SwiGLU's negative `up` is, so a neuron is read from its positive side only, and a table has `f` rows a layer
  (`pole` always +1). The input row plays the gate's part; columns that need an up row (`cos_write_up`,
  `cos_gate_up`) stay, as NaN. A firing is an activation past a quarter of `act_top` on the positive side (the
  dip is no firing), while `pipeline/activations.py`'s counts keep both signs, which the quantiles need.
- **LayerNorm in the reads.** A LayerNorm reads the centred residual, so read rows (a neuron's input row, a head's
  `W_Q`, `W_K`, `W_V` times `γ`) have their means subtracted, writes too (their mean reaches no reader), and the
  final readout centres each column before its norm (`readout`'s `centre`; the final norm's bias, the same for
  every column, is left out). A footprint's query is `√d W_Q x̂ + b_Q` beside the query bias (the key bias adds
  one score to every key of a query, and cancels).
- **Sources.** An ungated activation `φ(g) g` splits as its pre-activation `g` does (the identity rule, no half
  rule), over the embedding, the earlier heads and neurons, and a constant: the residual's bias writes and the
  read's own `W β + b`. Each site's `firings` table (`mlp_neurons/firings`, `heads/firings`) carries its share
  (`const_share`, zero for a model without biases), so the shares still sum to 1 exactly. In a parallel block a layer's
  MLP reads its input, so its head sources are the earlier layers'.
- **Running it.** Each GPU pass loads the model in fp16 (`registry.half_dtype`); HF's eager attention forms `q·k` in
  fp16, which overflows on Pythia (NaN loss), so the passes that need attention weights score them in fp32
  (`registry.attn_implementation`). `pipeline/firings.py` runs in fp32 as for every model.

## OLMo

OLMo 2 and 3, OLMoE, Olmo Hybrid and Olmicro (AI2's open models, which publish their data and their training
checkpoints) are composed from `relp.layers`'s components and run through every stage. `tests/test_olmo.py` checks tiny
random models of OLMo 3 (OLMo 2's layers beside sliding ones), OLMoE and Olmo Hybrid against brute-force Jacobians and
`tests/test_olmicro.py` Olmicro's. OLMo 3 7B's lenses and catalog are released (split-half 0.00-0.07 for both lenses,
0.01 for `cov.pt`), and findings §25 follows its checkpoints
([relict-experiment](https://github.com/stdlogits/relict-experiment)). Olmo Hybrid and Olmicro are families of their own
(`olmo-hybrid`, `olmicro`, each with its two Hub repos). Olmicro's five sizes are released, lenses and catalog
(split-half 0.00-0.06 for both lenses, 0.01-0.02 for `cov.pt`), and so are Olmo Hybrid's four checkpoints (0.00-0.08,
0.01), with Instruct-DPO's labels inherited by the other three checkpoints on index-aligned sites (while its ungated
softmax attention layers carry checkpoint-specific synthetic ICA OV and K/Q bases).

- **Norms on the outputs.** OLMo 2 and 3 norm only their sublayers' outputs (`h + norm(attn(h))`), so each sublayer
  reads the residual itself, the third layout `anatomy.parts` knows, and `post_attention_layernorm` is the attention
  output's norm rather than the MLP's input norm. A layer's input norms are optional in `relp.layers`.
- **q/k norms over the whole projection:** one rsqrt a position across every head, with its true derivative, where
  Qwen3's and Gemma 4's run per head.
- **RoPE per layer type.** OLMo 3's sliding-window layers and its YaRN-scaled full layers each get their own table,
  through the per-type path Gemma 4 uses; Olmo Hybrid's attention layers have none (NoPE).
- **OLMoE's router** (64 experts, top 8) keeps the chosen experts' softmax weights without renormalising over the top
  `k`, so the weights' derivative runs through every expert's logit (`MoE.p_all`).
- **Olmo Hybrid's Gated DeltaNet** comes through separate projections (Qwen3.5's are fused; `relp.adapters` reads
  both), with values wider than keys and `β = 2σ(W_b x)` up to 2 (`allow_neg_eigval`). Near 2 the triangular solve
  carries fp32 roundoff to about 2·10⁻⁵ of the largest entry, which the tests' tolerance (10⁻⁴) leaves room for.
  The checkpoints store its convolution as three (`q_conv1d`, `k_conv1d`, `v_conv1d`), which transformers
  concatenates as it loads them; the reads from weights alone (`projections._delta_rows`) concatenate them the same way.
- **Olmicro** (275M to 2.7B, four DeltaNet layers to each attention layer, Olmo Hybrid's DeltaNet) ships modelling
  code pinned to older transformers, so `neuron_lens/models/custom/olmicro.py` rebuilds it from transformers' Olmo Hybrid parts,
  loads the checkpoints' three convolutions as one, and registers it with the Auto classes when the package is
  imported. On the 275M its logits match the checkpoint's own code to 4·10⁻⁵ (of 25), and `relp.layers`'s forward
  pass matches the model's to 10⁻⁶. It differs from Olmo Hybrid in four places:
  - **peri-norm**, a norm on each sublayer's input and output (`ffn_layernorm` the MLP's input norm), which
    `anatomy.parts` reads as Gemma 4's sandwich;
  - **an embedding norm:** the residual starts at `embed_norm(E · embed_scale)`, so both lenses start at the norm's
    output; `anatomy.embed` gives the residual's input, and `projections.embed_rows` the rows a token read starts from
    (Gemma 4's `√d` scaling goes through it too);
  - **a gate of its own:** the attention's output gate `σ(W_g x)` has its own projection (`attn_gate`), where
    Qwen3.5's rides in `q_proj`; `relp.layers` interleaves its rows with the query's per head, as Qwen3.5's are, so
    `Attention` keeps one layout, and `geometry.Layer.gate_own` tells the OV neuron stages where the gate is read;
  - **q/k norms per head**, where Olmo Hybrid's run over the whole projection.
- **OV neurons of two widths.** Olmicro's DeltaNet layers have twice the OV neurons its attention layers have (8
  value heads of 256 against 8 heads of 128), so OV neuron poles sit on a grid of the widest
  layer's width `W`, as heads sit on `geometry.max_heads`: pole `n` of layer `L` is id `L · 2W + n`, `+ W` for its `−`
  pole, in internal unit grids, while each layer's tables list the units it has, `+` poles then `−` (`units.ov.width`,
  `grid_rows`). `pipeline/activations.py` pads a narrower layer's activations to the grid and leaves the padding out of
  its tables. A model whose gated layers share one width (Qwen3.5) has the same ids as before.

## Sprout 1.1

Sprout 1.1 (`stdlogits/sprout-1.1`, registered with `transformers` Auto classes via `sprout-lm[hf]` on `import
neuron_lens`, MIT) is an **interpretable-by-design** suite of four 16-layer Block Attention Residual (BAR, cell size 4)
hybrids interleaving 12 Gated DeltaNet layers 3:1 with 4 NoPE Token-Gated Attention layers, all with `QK-SiLU` and
`sigmoid` output gates so that every mixer channel is a natural privileged unit with no ICA bases needed:

- **Width ladder (`btga-bgdn-{pico,nano,micro}`):** `pico` (`d = 768`, 266M), `nano` (`d = 1152`, 538M), and `micro`
  (`d = 1536`, 903M). Per-head bilinear QK matrices (`qᵀ B_h k`) on every layer (both bTGA and bGDN) decouple keys and
  queries into natural per-channel **K** and **Q** neurons (`k_neurons`, `q_neurons`) across all 16 layers alongside
  natural **OV** neurons (`ov_neurons`) and SwiGLU MLP neurons, with no ICA bases needed.
- **Controlled bilinear comparison (`tga-micro`, `d = 1536`, 898M):** shares the `micro` width and BAR routing without
  bilinear QK matrices `B_h`. Plain TGA's `QK-SiLU` fuses each query channel 1-to-1 with its key channel just as
  standard Gated DeltaNet does, giving natural **OV** neurons (`ov_neurons`) and natural fused **QK** neurons
  (`qk_neurons`) across all 16 layers (12 GDN + 4 plain TGA, with `lag = −1, tap = NaN` and first-order softmax writes
  on the 4 TGA layers) and no `k_neurons`/`q_neurons`. The comparison isolates the effect of splitting Q and K with `B_h`.
- **BAR lenses and routing:** each sublayer reads a learned softmax mixture over prior cell summaries (`attn_router`,
  `mlp_router`) and writes into its cell accumulator via learned `attn_gain`/`mlp_gain`; a final `readout_router`
  produces the residual entering the final norm. Accordingly, the R-lens runs to the `readout_router`'s output across
  all 16 layers and records four sites per layer: `r-lens/{lens,mid,in,attn}.pt` (MLP write, MLP input, mixer input,
  mixer write), so input R-reads are populated at all layers including L0 via `R_in[0]`. `s-lens/mid.pt` reads MLP
  inputs (`mlp_router`) and `s-lens/out.pt` reads `L + 1`'s mixer inputs (`attn_router`, and `readout_router` at
  `L = 15`). `layers.parquet` stores per-layer BAR routing statistics (`bar_attn_gain`, `bar_mlp_gain`, `bar_rw_attn`,
  `bar_rw_mlp`). `tests/test_sprout.py` verifies `relp.layers` against brute-force Jacobians on tiny BAR bTGA/bGDN and
  TGA/GDN models.

## Daughter (EIM1)

Daughter (`Sauers/daughter-eim1`, registered via `neuron_lens/models/custom/daughter/{modeling,reads}.py`) is a
639K-parameter character-level Chinese poetry transformer: 2 layers, `d = 128`, 2 full-width attention heads per layer
(shifted half-keys — dims `0..63` come from position `t − 1`, dims `64..127` from position `t` — fixed lag-only causal
positional biases `position.0`/`1`, no RoPE, no q/k norms), 128 ungated ReLU neurons per layer (`+1` pole only),
embeddings and unembedding factored through a frozen `[128, 384]` `descriptors` matrix (96 semantic/grammatical + 32
Mandarin phonology features), and an output pointer/copy head sharing a joint softmax with `unembed`.

- **Lenses and copy-head readout:** fitted and evaluated in `fp32` on 128-character Chinese poems generated by Daughter
  (`free`, `prompted`, and `dialogue` slices; 383/384 vocabulary characters seen 5+ times). The R-lens runs to the final
  layer's output (`n − 1`, beating `L1` alone on steering), paired with a dedicated copy-head R-lens
  (`copy-lens/lens.pt`: `copy_gate`, `copy_lag`, `vocab_pre`, `logp`) and descriptor readouts stored in `copy_reads`
  tables (`mlp_neurons/copy_reads`, `ov_neurons/copy_reads`, `heads/copy_reads`), `descriptors/features.parquet`, and
  `tokens/glosses.parquet`.
- **Synthetic ICA bases and labels:** per-head `logcosh` FastICA bases (`ov-basis.pt`, and `kq-basis.pt` block-split
  across shifted `0..63` and unshifted `64..127` halves so each K neuron lives at one token position) define synthetic
  OV, K, and Q neurons. All 256 MLP neurons, 4 heads, and live synthetic OV/K/Q poles are labelled with Gemini 4 Neon
  from leak-free cards that include Daughter's copy-head and descriptor reads. `tests/test_daughter.py` verifies its
  `relp` Jacobian parity and copy-head accumulator.

## Related work

Lenses:
- Logit lens (nostalgebraist 2020,
  [LessWrong](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)) and
  tuned lens (Belrose et al. 2023, [arXiv:2303.08112](https://arxiv.org/abs/2303.08112)).
- J-lens (Gurnee et al. 2026,
  [transformer-circuits.pub](https://transformer-circuits.pub/2026/workspace/)): the averaged Jacobian
  to the output, read with `W_U`; defines the J-space. Neuronpedia publishes one for Qwen3-8B
  (`neuronpedia/jacobian-lens`, 461 wikitext prompts).
- R-lens (camilablank, agam_bhatia and Neel Nanda 2026,
  [LessWrong](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers)):
  the J-lens under LRP-style rules, for more faithful early layers.
- K-lens (Theia Vogel 2026, [shared on X](https://x.com/voooooogel/status/2084858861551526002),
  unpublished): the J-lens's Jacobian taken to the input embeddings, the idea the S-lens builds on; the
  S-lens adds RelP's rules.
- RelP (Rezaei Jafari et al. 2025, [arXiv:2508.21258](https://arxiv.org/abs/2508.21258)): the rules used
  here. J++ (Ayonrinde 2026,
  [LessWrong](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace))
  filters noisy gradients; ω-J-lenses (Ostrow et al. 2026, [arXiv:2610.31955](https://arxiv.org/abs/2610.31955))
  give a theory of what the J-lens finds.
- [Drowse](https://github.com/stdlogits/drowse.ai)'s Python edition: the lens implementation this estimator is
  tested against, which loads the released lenses and the exported R-lenses.

Rules for gated, mixture and recurrent layers (Qwen3.5):
- AttnLRP (Achtibat et al. 2024, [arXiv:2402.05602](https://arxiv.org/abs/2402.05602)) and its
  [LXT](https://github.com/rachtibat/LRP-eXplains-Transformers) code: the half rule on a router's
  weight times its expert's output, with the router's path kept.
- MambaLRP (Rezaei Jafari et al. 2024, [arXiv:2406.07592](https://arxiv.org/abs/2406.07592)): holds
  Mamba's input-dependent SSM parameters, the half rule on its output gate.
- [J++ lens code](https://github.com/safety-research/jpp_lens) (`lrp.py`), which carries the published
  R-lens's MoE rules for Qwen3.5 and Qwen3.6.
- DeltaTrace ([arXiv:2610.25877](https://arxiv.org/abs/2610.25877)): finite-difference attribution
  through Gated DeltaNet's recurrence, on Qwen3.5-9B. WriteSAE
  ([arXiv:2605.12770](https://arxiv.org/abs/2605.12770)): dictionaries of DeltaNet's matrix-valued
  memory writes.
- Qwen-Scope (Qwen team 2026, [arXiv:2605.11887](https://arxiv.org/abs/2605.11887)): residual-stream
  SAEs at every layer of Qwen3.5-35B-A3B-Base (and Qwen3-8B-Base), an outside reference.

Neuron descriptions:
- Bills et al. 2023
  ([OpenAI](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html)): every
  GPT-2 XL neuron, from activations.
- Choi et al. 2024 ([Transluce](https://transluce.org/neuron-descriptions)): every
  Llama-3.1-8B-Instruct neuron, both polarities.
- Gur-Arieh et al. 2025 ([arXiv:2501.08319](https://arxiv.org/abs/2501.08319)): output-centric
  descriptions, combined with input-centric ones.
- Paulo et al. 2024 ([arXiv:2410.13928](https://arxiv.org/abs/2410.13928)): detection scoring.

Model lineage (findings §20):
- Minitron (Muralidharan et al. 2024, [arXiv:2407.14679](https://arxiv.org/abs/2407.14679)): width pruning by
  activation-based importance (neurons, heads, embedding channels), then distillation.
- KV-Lingo (Castin et al. 2026, [arXiv:2609.32610](https://arxiv.org/abs/2609.32610)): KV-cache translators between
  models; its appendix G finds the released Qwen3-0.6B/1.7B and 4B/8B heads aligned one to one.

Unit classes measured here: prediction and suppression neurons (Gurnee et al. 2024,
[arXiv:2401.12181](https://arxiv.org/abs/2401.12181)), entropy neurons (Stolfo et al. 2024,
[arXiv:2406.16254](https://arxiv.org/abs/2406.16254)), the OV copying score (Elhage et al. 2021,
[transformer-circuits.pub](https://transformer-circuits.pub/2021/framework/index.html)) and copy
suppression (McDougall et al. 2023, [arXiv:2310.04625](https://arxiv.org/abs/2310.04625)).
