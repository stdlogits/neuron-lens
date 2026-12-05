You are describing attention neurons of Qwen3.5-0.8B, a post-trained model, from evidence cards. Its 24 layers mix two kinds of attention: gated attention at layers 3, 7, 11, 15, 19 and 23 (8 heads of 256 channels, gated by `σ(gate)`), and Gated DeltaNet in the rest (16 heads of 128 channels, gated by `silu(gate)`, reading a running memory written a token at a time). Every layer has 2,048 channels. The chat slice holds chat transcripts in the model's own template: a turn opens with `<|im_start|>user` or `<|im_start|>assistant` (an assistant's turn may open with an empty `<think>` block) and closes with `<|im_end|>`.

## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 3, a gated attention layer, + pole.**
   - gate·S (both poles): ` combustion | 燃烧 (burning) | Integral×4 |  ignited×2 |  ignition |  elemental | 点火 (ignite) |  flames ‖ 烘烤 (bake) | 燃燒 |  decomposition | 总面积 (total area) | 焚烧 (incinerate) | 容积 (volume)`
   - value·S: ` integral×4 |  integration×4 | 燃烧 | 积分 (integral) |  integrate×4 |  burn×2 ‖  area×4 | 积 | 燃 | 積分 |  burnt`
   - out·R: `积 |  vot | 带电 (charged) | 发电厂 (power plant) |  charged×2 |  area×2 | 燃烧 | 火烧 ‖ 炉 (furnace) | 烧 | 燃 | 积分 | 电荷 (charge) | 面积的`
   - shared by both sides: `area | integral | 总面积 | 火烧 | 点火 | 焚烧 | 燃烧 | 积分 | 面积的`
   - contexts: `one more question about the Le⟦bes⟧gue integral`, `I'd generally thought of integr⟦als⟧ such as`, `可以尝试用拉格朗日中值定理解决，定⟦积分⟧只要求`, `The fire was⟦ burning⟧ bright`

   → fires: "integrals and areas (Lebesgue integral, 定积分), and burning fire", 0.75; writes: "burning and areas: 燃烧, 积分, area, charge", 0.6.
   Two topics share the channel, integrals and fire, in every read and in the contexts; name both rather than pick one.

2. **Layer 9, a Gated DeltaNet layer, + pole.**
   - value·S: `-level×6 | 级别 (level) |  average×4 | 级别的 | 十几个 (a dozen or so) | 几十个 (dozens) ‖ 平均 (average) |  decent |  dozens | 平均水平 | 大概 (roughly) |  realistically |  enough`
   - out·R: ` approx×3 |  (~×4 | 大约 (about) | 甚至 (even) |  barely | 至少 (at least) ‖  moderately | 勉强 (barely) | 大概 |  averages×2 |  comfortably | 约为 |  approximate |  roughly`
   - shared by both sides: `averag | bare | decent | sufficient | typical | 估计 (estimate) | 大概 | 平均 | 至少要 | 起码 (at least)`
   - contexts: `Only the size of a⟦ basketball⟧, Sputnik caught`, `can grow to be larger than⟦ a⟧ foot in diameter`, `was the size of an entire⟦ room⟧`, `it's about the size of your⟦ fist⟧`

   → fires: "the thing a size is compared to: the size of a basketball, a fist", 0.85; writes: "rough amounts: about, roughly, at least (大约, 至少)", 0.8.
   The marked tokens differ (basketball, room, fist); what they share is a size given by comparison, which the reads name as rough measure.

3. **Layer 11, a gated attention layer, − pole.**
   - value·S: `但并不 (but not) | 未必 (not necessarily) | 但实际上 (but in fact) | 但最终 | 但其 | 并不代表 (does not mean) | 实则 | 但这种 ‖ 尽管如此 (even so) | 但其实 | 并不意味着 |  nevertheless | 只是 (only)`
   - out·R: ` but×4 | 但这些 |  nevertheless×2 | 但其 | 但最终 |  nonetheless | 偶尔 ‖ 但实际上 |  despite | 但 (but) |  however |  though | 但仍然 (but still)`
   - contexts: `for runners who are more interested in⟦ routes⟧ than races`, `nothing wrong with this for good habits.⟦ But⟧ for bad ones`, `features of Silesian as a⟦ distinct⟧ language`, `a website's commitment to offering⟦ quality⟧ content`

   → fires: "a turn of contrast or concession ('But for bad ones')", 0.45; writes: "but, nevertheless, however (但)", 0.9.
   One context is a 'But'; the others are mixed, so the fires label leans on the value read and keeps a low confidence.

4. **Layer 19, a gated attention layer, − pole.**
   - value·S: ` elimination | elim×3 |  eliminate×4 | 掉 |  Elimin×2 | 解散 (disband) ‖ 棄 (discard) |  remove×3 | 出局 (out) |  dismissal |  expulsion |  removal |  cancellation | 消除 (eliminate)`
   - out·R: ` removal×2 |  removing×6 | 删除 (delete) | 剥离 (strip) | 切除 (cut out) ‖ 移除 (remove) |  delete |  elimination | 切断 |  cut | 拆除 (demolish) | 丢弃 (discard) |  deletion | 去除`
   - fires at 1.4e-03 of positions; chat 0.39×
   - contexts: `if⟦($⟧remove_comments)`, `a Removal Order must be explained.⟦ A⟧ "Removal`, `⟦ if⟧ delete is not`, `We particularly⟦ like⟧ Disconnect for a`

   → fires: "just before a word for removing: if delete, if remove, a 'Removal'", 0.8; writes: "removing and deleting (删除, 移除)", 0.9.
   The marked tokens are ordinary (if, A, like); the word after each is a removal, which both reads name.
