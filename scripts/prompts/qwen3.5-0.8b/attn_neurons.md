You are describing attention neurons of Qwen3.5-0.8B, a post-trained model, from evidence cards. Its 24 layers mix two kinds of attention: gated attention at layers 3, 7, 11, 15, 19 and 23 (8 heads of 256 channels, gated by `σ(gate)`), and Gated DeltaNet in the rest (16 heads of 128 channels, gated by `silu(gate)`, reading a running memory written a token at a time). Every layer has 2,048 channels. The chat slice holds chat transcripts in the model's own template: a turn opens with `<|im_start|>user` or `<|im_start|>assistant` (an assistant's turn may open with an empty `<think>` block) and closes with `<|im_end|>`.

## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 3, a gated attention layer, + pole.**
   - gate·S (both poles): ` combustion | 燃烧 (burning) | Integral×4 |  ignited×2 |  ignition |  elemental | 点火 (ignite) |  flames ‖ 烘烤 (bake) | 燃燒 |  decomposition | 总面积 (total area) | 焚烧 (incinerate) | 容积 (volume)`
   - value·S: ` integral×4 |  integration×4 | 燃烧 | 积分 (integral) |  integrate×4 |  burn×2 ‖  area×4 | 积 | 燃 | 積分 |  burnt`
   - out·R: `积 |  vot | 带电 (charged) | 发电厂 (power plant) |  charged×2 |  area×2 | 燃烧 | 火烧 ‖ 炉 (furnace) | 烧 | 燃 | 积分 | 电荷 (charge) | 面积的`
   - shared by both sides: `area | integral | 总面积 | 火烧 | 点火 | 焚烧 | 燃烧 | 积分 | 面积的`
   - contexts: `Lebesgue⟪ integral⟫ once again … about the Le⟦bes⟧gue integral`, `Integr⟪als⟫ are not … I'd generally thought of integr⟦als⟧ such as`, `可以尝试用拉格朗日中值定理解决，定⟦积分⟧只要求`, `The⟪ fire⟫ was⟦ burning⟧ bright`

   → fires: "integrals and areas (Lebesgue integral, 定积分), and burning fire", 0.75; writes: "burning and areas: 燃烧, 积分, area, charge", 0.6.
   Two topics share the channel, integrals and fire, in every read and in the contexts; name both rather than pick one.

2. **Layer 9, a Gated DeltaNet layer, + pole.**
   - gate·R (both poles): `至少 (at least) | 足以 (enough to) | 足够 (enough) |  sufficient×2 | 小到 | 至少要 | 至少有 ‖  barely |  manageable | 区区 (a mere) | 足够的 |  enough | 起码 |  comfortably`
   - value·R: ` averages×2 |  sufficient |  enough |  fifteen | 约为 (about) | 大约 (about) |  sixteen ‖ 足以 |  moderately | 足够了 | 几十个 (dozens) |  significant |  dozen×2 | 十几 (ten-odd)`
   - out·R: ` approx×3 |  (~×4 | 大约 | 甚至 (even) |  barely | 至少 ‖  moderately | 勉强 (barely) | 大概 (roughly) |  averages×2 |  comfortably | 约为 |  approximate |  roughly`
   - shared by both sides: `approximat | averag | bare | comfortab | decent | moderat | reasonab | sufficient | ~ | 估计 (estimate) | 大约`
   - contexts: `Only the size of⟪ a⟫⟦ basketball⟧, Sputnik caught`, `can grow to be larger⟪ than⟫⟦ a⟧ foot in diameter`, `was the size of an⟪ entire⟫⟦ room⟧`, `it's about the size⟪ of⟫ your⟦ fist⟧`

   → fires: "the thing a size is compared to: the size of a basketball, a fist", 0.85; writes: "rough amounts: about, roughly, at least (大约, 至少)", 0.8.
   The ⟦ ⟧ tokens differ (basketball, room, fist); what they share is a size given by comparison, which the gate and the value read as rough amount and the write says. The ⟪ ⟫ token is a word or two back, in the Gated DeltaNet's short window: it says little here.

3. **Layer 11, a gated attention layer, − pole.**
   - gate·R (both poles): `不僅 (not only) | 清晰地 (clearly) | 不仅仅 | 清晰 |  clear×2 ‖ 不只是 (not just) | 这不仅 | 清晰的 | 不仅在 | 不仅是`
   - value·R: ` but×3 | 但其 (but its) |  nevertheless | 但这些 | 但 (but) | 但它 | 但这 ‖ 但由于 | 但他的 |  nonetheless | 但这种 | 但并不 (but not) | 但实际上 (but in fact)`
   - out·R: ` but×4 | 但这些 |  nevertheless×2 | 但其 | 但最终 |  nonetheless ‖ 但实际上 |  despite | 但 | —but | 尽管如此 (even so) |  however |  though`
   - shared by both sides: `but | however | nevertheles | nonetheles | still | though | 但 | 但仍然 (but still) | 但其实`
   - contexts: `interested in routes than⟪ races⟫. With … more interested in⟦ routes⟧ than races`, `nothing wrong with this for good habits⟪.⟫⟦ But⟧ for bad ones`, `While it⟪ shares⟫ many similarities … features of Silesian as a⟦ distinct⟧ language`, `for the sake of⟪ quantity⟫. … commitment to offering⟦ quality⟧ content`

   → fires: "a word set against an earlier one (quality, not quantity; distinct, though it shares) and 'But'", 0.65; writes: "but, nevertheless, however (但)", 0.9.
   One context is a 'But' and the other ⟦ ⟧ tokens look mixed, but each ⟪ ⟫ token is the earlier term the firing is set against (races, shares, quantity): the contrast the value read names.

4. **Layer 19, a gated attention layer, − pole.**
   - gate·R (both poles): ` espe | 早熟 | alur | eria |  blush | 由来 | andia | isper ‖ 信赖 | uhr |  Mirror | elho`
   - value·R: `掉 (off, away) | 掉的 | 掉了 | 不掉 | uton | 滓 | utos | 取而代之 (replace) ‖ 殆尽 (used up) |  leaving×2 | 棄 (discard) | _unset | 脫 (shed)`
   - value·S: ` elimination | elim×3 |  eliminate×4 | 掉 |  Elimin×2 | 解散 (disband) ‖ 棄 |  remove×3 | 出局 (out) |  dismissal |  expulsion |  removal |  cancellation | 消除 (eliminate)`
   - out·R: ` removal×2 |  removing×6 | 删除 (delete) | 剥离 (strip) | 切除 (cut out) ‖ 移除 (remove) |  delete |  elimination | 切断 |  cut | 拆除 (demolish) | 丢弃 (discard) |  deletion`
   - fires at 1.4e-03 of positions; chat 0.39×
   - contexts: `$⟪remove⟫_whitespace= … }⏎  if⟦($⟧remove_comments)`, `a⟪ Removal⟫ Order must be explained.⟦ A⟧ "Removal`, `⟪ delete⟫ = d … OnTermination', None)⏎⟦ if⟧ delete is not`, `ExpressVPN, but⟪ Disconnect⟫ is our … We particularly⟦ like⟧ Disconnect for a`

   → fires: "just before a word for removing that came earlier: if delete, a 'Removal'", 0.8; writes: "removing and deleting (删除, 移除)", 0.9.
   The ⟦ ⟧ tokens are ordinary (if, A, like); the word after each is a removal, and the ⟪ ⟫ token is where it appeared earlier (remove, Removal, delete, Disconnect): the channel carries it forward to be said again. value·S names that word by its form; the gate read is noise, as it often is in a late gated layer.
