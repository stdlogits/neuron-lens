# Figures

Drawn by `scripts/pipeline/figures.py`. Figures 1-16 are Qwen/Qwen3-8B's: 1 and 2 are schematics, the others draw `data/summary/` and the released lenses' provenance. Figure 17 sets it beside google/gemma-4-12B, and 18-23 are Gemma's, from `data/summary/` and its catalog's media and head tables; no image or sound from a dataset is drawn, only lens reads and optimised patterns. Each figure's footer names its findings section and source. They are drawn in [Logprob](https://github.com/stdlogits/logprob), the design of neuron-lens.com: the depth ramp's violet (layer 0) and cyan (the last layer) mark the S-lens and the R-lens, which read toward the input and toward the output.

## 1. What attention heads and MLP neurons do

![What attention heads and MLP neurons do](01_anatomy.png)

One layer acting on five positions of "she heard the owl and". At "and", an attention head's QK circuit weighs the earlier positions (arc widths) and its OV circuit copies what it reads from "she" into the current position. In the MLP, the same neuron sits at every position; it reads the stream along one direction, its activation `silu(gate)·up` takes either sign (the `+` and `−` poles), and it adds its write `W_down[:, n]`, scaled by that activation, back to the stream. Here it fires only at "owl" (L8 mlp344 +, which writes owl, nocturnal and bedtime words). Below each unit: what the catalog records for every head and every neuron pole.

## 2. The lenses: reading a neuron forward to the output and back to the input

![The lenses: reading a neuron forward to the output and back to the input](02_lenses.png)

The residual stream runs from the input tokens through the embedding `W_E`, layers L0-L35, the final norm and the unembedding `W_U` to next-token logits. A neuron at layer L reads the MLP input along `â ± b̂` (one direction per pole) and writes `W_down[:, n]` back. The logit lens reads a direction `h` at layer L as `W_U · norm(h)`; the J-lens and R-lens first carry it through `J_L`, the corpus-mean Jacobian of the final residual with respect to layer L (true gradients and RelP rules respectively); the K-lens and S-lens take the Jacobian from the input embeddings up to layer L instead (`K_L`, true gradients and RelP rules) and read with `W_E`.

## 3. What each read names, by depth: inputs early through the S-lens, writes through the R-lens

![What each read names, by depth: inputs early through the S-lens, writes through the R-lens](03_depth_map.png)

The S-lens names the firing token for 85% of L0's poles and 9-35% at L1-L8. The R-lens read of the input direction names exact drivers for 12-18% of L13-L20's poles and 6-41% from L21. The R-lens write predicts steering for 94-100% of random poles from L5. The token after a firing is a narrower target: at most 2% of poles before L23 and 33-36% at L28-L30.

## 4. The lenses are stable: fits on two halves of the corpus differ by under 6%

![The lenses are stable: fits on two halves of the corpus differ by under 6%](04_lens_reliability.png)

Split-half difference of each lens target by layer: the R-lens from each layer's output (reads MLP writes) and from each MLP input (reads read directions), and the S-lens to each MLP input and to each layer's output. All stay under 6%; the R-lens is least stable around L7, the S-lens from L16-L17.

## 5. An R-lens fitted on chat predicts steering as well as the web-text lens

![An R-lens fitted on chat predicts steering as well as the web-text lens](05_chat_lens.png)

Median r with 1× steering for the chat-fitted lens and the DCLM lens's two halves: within 0.04 at every layer but L3 (0.06, where the chat lens is highest; it is lowest at L12-L17), though its top tokens differ (findings §1).

## 6. Early poles are quiet or work at the first token; from L5 every pole fires

![Early poles are quiet or work at the first token; from L5 every pole fires](06_activations.png)

Left: median act_top by layer (log scale), flat at 3-5 from L5 to L20 and rising tenfold to 51 at L35. Right: 56-61% of L1-L2's poles are quiet (42% at L3), and 57-70% of L2-L3's fire harder at the first position than anywhere in the corpus; from L5 nearly every pole fires.

## 7. A neuron's write, read through the R-lens, predicts what steering it does

![A neuron's write, read through the R-lens, predicts what steering it does](07_steering.png)

Median r between each lens's write read and the measured effect, by layer. Left, steering at 1× the pole's typical activation: the R-lens reaches 0.45-0.50 at L4-L8 and 0.9 or more from L22, leads the J-lens by up to 0.13 from L4 to L23, and the logit lens trails until about L20 (L8: 0.49 against 0.12). Right, ablating the pole where it fires: far lower before L21, partly because this ran in bf16 and partly because a firing's effect depends on its context (figure 9).

## 8. Steering confirms nearly every write read; the token after one firing rarely does

![Steering confirms nearly every write read; the token after one firing rarely does](08_amplified_vs_in_context.png)

From L5, 94-100% of random poles' writes predict their steering effect; before L22, at most 4% of poles promote what follows their own firings, rising to 31-32% at L28-L29. The same reads pass one test and not the other: a write's average push is what steering shows, and one firing's context decides the rest (figure 9).

## 9. A firing's effect is linear but depends on context; the lens reads its average

![A firing's effect is linear but depends on context; the lens reads its average](09_context_linearity.png)

Left: ablation matches the linearized effect (r 0.78-1.00 by layer) except at L1-L2, whose poles barely fire and sit at the precision floor; before L20 one firing's effect barely predicts the others' (r 0.02-0.14). Right: the lens predicts steering (both average over contexts) far better than either predicts a single firing.

## 10. Writes predict the next token late; reads name the firing token early

![Writes predict the next token late; reads name the firing token early](10_side_agreement.png)

Left: prediction rises from L20 and peaks at 6.1% at L30; suppression overtakes it at L34 (early layers' writes match the control: hub tokens). Right: the S-lens names the firing token at L0-L8 (36% at L0), with a spike at L8; the R-lens read from the MLP input takes over from L9.

## 11. The S-lens names a neuron's real input tokens early, the R-lens from L9

![The S-lens names a neuron's real input tokens early, the R-lens from L9](11_drivers.png)

At L0, 32% of the S-lens read's top 10 are exact drivers, and 5-12% at L1-L4; the R-lens read of the input direction leads from L9 (4-8% at L9-L12 and L22-L29). L13-L20 is the weakest stretch for every weight-only input read (R-lens 2-4%, S-lens at most 1%).

## 12. A read's signal holds down to rank 64, not just its top tokens

![A read's signal holds down to rank 64, not just its top tokens](12_rank_depth.png)

Signal fades with rank but ranks 49-64 still run several times above a mismatched pole (L28's write read 22×, L12's read 9×), which is why the catalog keeps the top 64 of every read. L4's S-lens ratio is noisy: its mismatched rate is near zero.

## 13. Read a head's input with the S-lens; its output with the S-lens early, the R-lens late

![Read a head's input with the S-lens; its output with the S-lens early, the R-lens late](13_head_lens_sides.png)

Margins over a control head, by band. Solid bars (S-lens input) beat pale ones (R-lens input) with the same output lens in every band, on both tests. On the output side the S-lens leads in the sensory band (copy +0.49 against +0.26); the R-lens leads from the association band on, narrowly in the workspace band, where the S-lens predicts whole columns better, and by far in motor (+0.74).

## 14. Late heads' OV reads predict the next token

![Late heads' OV reads predict the next token](14_head_census.png)

`ov_R` (the attended token's column predicts the next token) passes for 16% of the motor band's heads (L21-L35), half at L33; the S-side reads (`ov_S`, `qk_S`) don't separate a head from its layer.

## 15. Labels written blind: lens reads predict what a pole promotes, contexts where it fires

![Labels written blind: lens reads predict what a pole promotes, contexts where it fires](15_lens_blind.png)

Both sides scored by AUROC (chance 0.5), against different negatives. Left: each arm's "fires" label, scoring 6 held-out top contexts against 6 quiet positions (half from the same documents): lens reads alone 0.75, contexts 0.87, both 0.88; dashed, another pole's label. Right: a judge reads greedy text steered at 0.5-2 nats and weighs the pole's own "promotes" label against three others from its band: lens reads 0.76 (0.87 at L21-L35), contexts 0.63, both 0.79. Bars: 95% bootstrap intervals over poles.

## 16. One persona label in three matches the pole's lens reads; swapped names rarely do

![One persona label in three matches the pole's lens reads; swapped names rarely do](16_library_judge.png)

Share of persona rows whose reads clearly match the name (the concept, a translation, or a strongly associated thing): 34% from the write side, 27% from the input side and 40% with both shown together, against 2-5% for swapped names. Matches are most common at L24-L35; the input side is weakest at L18-L23 (10%).

## 17. In both models, a write's lens read predicts what steering it does

![In both models, a write's lens read predicts what steering it does](17_two_models.png)

Median r between the R-lens read of a pole's write and its 1× steering effect, against relative depth. In Qwen3-8B it predicts steering from L4 (0.45-0.50 at L4-L8); in Gemma 4 12B it stays at 0.09 or less through L10 (relative depth 0.21), jumps to 0.40 at L11 and reaches 0.9 at L34 (Qwen3-8B: L22). The logit lens (dashed) trails the R-lens in both until late.

## 18. Gemma 4 12B: a neuron's write, read through the R-lens, predicts steering from L11

![Gemma 4 12B: a neuron's write, read through the R-lens, predicts steering from L11](18_gemma_steering.png)

Median r between each lens's write read and the measured effect, by layer, as figure 7 for Qwen3-8B (Gemma 4 12B has no J-lens). Left, steering at 1× the pole's typical activation: the R-lens stays at 0.09 or less through L10, jumps to 0.40 at L11, and reaches 0.82 at L29 and 0.96 at L40; the logit lens trails it by 0.33-0.49 from L11 to L30 and closes the gap only in the last layers. Right, ablating the pole where it fires: under 0.1 before L27, then rising to 0.67 at L41 and 0.91 at L46. Controls stay within ±0.04.

## 19. Gemma 4 12B: what each read names, by depth

![Gemma 4 12B: what each read names, by depth](19_gemma_census.png)

The S-lens read names the firing token for 89-95% of L0-L1's poles, falls to 0.9% at L9, and rises again at L10-L13 (33-65%), where the S-lens write also names it for 19-30% at L11-L13. The R-lens read of the input, made a vector by the residual's metric (§29), names exact drivers for 28-49% of poles at L13-L23 and 59-69% at L34-L42. The R-lens write promotes the token after a firing from L32, for 22-36% of poles at L33-L40, falling to 7-13% at L44-L47.

## 20. The S-lens's image read is a projection; an optimised read makes the neuron fire

![The S-lens's image read is a projection; an optimised read makes the neuron fire](20_media_reads.png)

Median rank of a pole's own change by band. Images: the S-lens read moves the pole's read projection (0.99, 0.94 and 0.89 at L0-L5, L6-L11 and L12-L23) but raises its activation only at L0-L5 (0.92; 0.09 at L6-L11). Sounds: the S-lens read is near chance on both (0.34-0.60 by band). The read optimised from it (one pattern tiled over the 64 slots, at 8% of the pixel range or 0.3 of a frame's RMS) raises its pole through L23 (images 0.86-1.00, sounds 1.00) and is near chance from L24.

## 21. The patch each neuron reads, and the patch that drives it

![The patch each neuron reads, and the patch that drives it](21_media_gallery.png)

Three poles from each six-layer band from L0 to L23, those with the strongest reliable exemplar labels (one pole per label) among the poles whose optimised patch raises them on held-out images. The S-lens reads share one pattern of column streaks from pole to pole, as text reads share hub tokens; the optimised patches, one pattern tiled over all 64 slots and added at 8% of the pixel range, differ by pole. Early labels are primitives (a checkerboard, a grating, scripts by writing system), later ones mostly objects.

## 22. Image labels hold on the text side, most in the motor band; sound labels only a little

![Image labels hold on the text side, most in the motor band; sound labels only a little](22_crossmodal.png)

Of 253,785 poles with an image label, the label's words fire the pole for 22%, 28%, 41% by band (L0-L19, L20-L32, L33-L47; 5% by chance), the text R-lens writes it for 13%, 12%, 15%, the text S-lens reads it for 7-9%. Audio labels pass 6-10% by band and test. 19 of 48,497 poles with both labels pass all three text tests for both (independent lists would share 2.0): places and peoples with their language, such as mosques and Arabic, pagodas and Mandarin, tacos and Spanish.

## 23. Single heads carry what an image shows into the text; for sound, none does

![Single heads carry what an image shows into the text; for sound, none does](23_heads_media.png)

Left: attention from the text after the image or sound to its 64 slots, as a multiple of an even spread over the keys, for the layer's strongest head and its median head. The text reads images most at L23-L31 and L44 (up to 0.96 of an even spread) and sounds most at L0-L10 (L8Q5: 1.40 times). Right: zeroing single heads raises the right image label's loss more than a wrong one's, most for L28Q6 (z 9.9), L29Q1 (z 9.7), L29Q9 (z 8.4), L25Q2 (z 7.9); 33% of the workspace band's heads (L20-L32) exceed z = 3. For sound none does (the largest z is 2.8), and the model ranks a sound's own label above another's only 55% of the time, too weakly to find its carriers.
