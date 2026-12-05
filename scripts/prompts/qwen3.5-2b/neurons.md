You are describing MLP neurons of Qwen3.5-2B, a post-trained model (24 layers, 6,144 neurons each), from evidence cards. The activation is `silu(gate)·up`, and the chat slice holds chat transcripts in the model's own template: a turn opens with `<|im_start|>user` or `<|im_start|>assistant` (an assistant's turn may open with an empty `<think>` block) and closes with `<|im_end|>`, and a firing on those markers is a firing at a turn's edge.

## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 2, + pole.**
   - in·S: ` driving×10 | 驱动 (drive) |  driven×3 |  drove | 驅動 ‖ 驱动力 (driving force) | 推动 (push) | 驱使 (impel) |  driver×2`
   - out·R: `驱动 |  driven×3 |  driving×5 | 驅動 | 驱动的 | 动力的 (of power) ‖  drove | 的动力 |  driver×4 | 驱使 | 强劲的 (strong)`
   - shared by both sides: `driv | driven | driver | power | 动力 | 推动 | 驱动 | 驱动力`
   - fires at 2.0e-04 of positions
   - contexts: `Dr⟦iven⟧ by escaping capital`, `Dr⟦iven⟧ by the push`, `"dr⟦iven⟧ by a common`, `Dr⟦iven⟧ only by nuclear`

   → fires: "'driven' in 'driven by' (Dr|iven)", 0.9; writes: "driving and driving force (驱动, 动力)", 0.85.

2. **Layer 10, + pole.**
   - in·R: ` needy |  poorest | 弱势 (disadvantaged) |  poor |  vulnerable |  poorer | 弱势群体 (vulnerable groups) |  plight ‖  impoverished | 穷 (poor) |  disadvantaged | 弱者 (the weak) |  suffers |  fragile`
   - out·R: `弱势群体 |  plight |  charity×2 | 弱势 |  needy |  poorest | 救助 (relief) ‖  disadvantaged | 贫困 (poverty) |  humanitarian |  Donate |  compassionate |  charitable`
   - contexts: `never too busy to help⟦ someone⟧ in need`, `an old tortoise struggling to move across the forest floor⟦.⟧ He looked weak`, `always helping⟦ those⟧ in need`, `can't stand the sight of poor chickens and mo⟦les⟧ being captured`

   → fires: "stories of helping the weak and needy", 0.7; writes: "charity and the disadvantaged (弱势群体, 救助)", 0.85.
   The marked tokens are ordinary; the input read names the concept the contexts share.

3. **Layer 17, + pole.**
   - in·R: ` via×4 | 通过 (through) |  through×4 |  using×2 |  by | 通过在 ‖ 通過 | 通过使用 (by using) |  durch |  thru`
   - out·R: ` via×4 |  through×6 | 通过 | 通过将 ‖  durch | 通过使用 | 通過 |  using |  by |  thru`
   - shared by both sides: `by | durch | through | using | via | 借助 (with the help of) | 利用 (make use of) | 可通过`
   - contexts: `promote memory⟦ retention⟧ through mini-g`, `allowed it to find⟦ prey⟧ using pressure waves`, `improve candidate⟦ experience⟧ using video interviews`, `achieves pumping⟦ action⟧ by moving a`

   → fires: "just before 'through', 'using' or 'by' naming a means", 0.85; writes: "via, through, using (通过): the next word", 0.9.
   Each marked token is followed by the word the reads name: the pole predicts it.

4. **Layer 21, + pole.**
   - in·R: `ula×2 | ulo | ulas | ulation×2 | ular | ulator | ul | ule ‖ ulos | ulated×3 | ulum | ulant | ulus | ulous`
   - out·R: `ul×3 | ulo | ula | ulate×5 | uli | ular | ulation ‖ ule×2 | ulos | ulu | ulin | ulas | ules`
   - fires at 1.9e-04 of positions; zh 0.15×
   - contexts: `glycosaminoglycan metabolism⟦ mod⟧ulators`, `def load_module⟦(mod⟧ulename):`, `cultures to co⟦ag⟧ulate milk`, `anti-inflammatory and immun⟦omod⟧ulating activities`

   → fires: "a word's stem just before the piece 'ul' (mod|ulate, coag|ulate)", 0.85; writes: "the word piece 'ul-' (-ulate, -ular, -ulation)", 0.9.
