## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 2, + pole.**
   - in·S: ` urinary |  urin×2 | 尿液 (urine) |  bladder |  pee | 泌尿 (urinary) | 尿路 (urinary tract) ‖ 小便 (urinate) | 排尿 (urination) |  saliva | 尿 (urine) |  piss | 膀`
   - out·R: ` urin×2 | rine | 小便 |  ejac | 尿路 ‖ (ur×3 | 尿 | 泌尿 |  kidney |  ure |  semen`
   - shared by both sides: `pee | piss | ur | urin | urinary | 小便 | 尿 | 尿路 | 排尿 | 泌尿`
   - contexts: `U⟦rine⟧ Drops After`, `Ur⟦inary⟧ stones`, `a Healthy Ur⟦inary⟧ Tract`, `class LabTestResultU⟦rina⟧(models.Model)`

   → fires: "the rest of 'urine' or 'urinary' after a split-off 'U' or 'Ur'", 0.85; writes: "urine and urination (尿, 小便, 泌尿)", 0.8.

2. **Layer 10, − pole.**
   - in·R: ` submitted×4 |  submit×5 | _signed | 同意 (agree) |  waive | 的承诺 (commitment) ‖ 签署了 (signed) | 提交 (submit) | 签署 (sign) |  volunteered`
   - out·R: `同意 |  submitting×2 |  Agreement×3 | 提交 | 签署 |  submits×3 ‖  agreeing×3 |  submission×2 |  Consent×2 |  indemn |  signing |  acceptance`
   - shared by both sides: `accept | agre | agreement | claus | indemn | sign | submit | submitt | 同意 | 提交 | 签署`
   - contexts: `By submitting this form, I⟦ authorize⟧ TASSIMO`, `Terms of use⏎⏎By⟦ accessing⟧ “Winlog`, `By signing up⟦ you⟧ accept⏎terms`, `By Ent⟦ering⟧ This Site You`

   → fires: "a terms-of-use clause 'By submitting / accessing / signing up, you …'", 0.8; writes: "agreeing and submitting: consent, signing (同意, 提交, 签署)", 0.85.

3. **Layer 21, − pole.**
   - in·R: `相邻 (adjacent) |  neighboring×5 |  adjacent×2 | 隔壁 (next door) |  neighbouring×3 | 邻 (neighbour) ‖ 邻近 |  adjoining | 邻居 (neighbour) |  consecutive | 毗邻 (bordering) |  contiguous`
   - out·R: `相邻 |  adjacent×2 |  neighboring×5 | 邻 |  neighbouring×3 | 邻近 (nearby) | adj×3 ‖  adjoining | 隔壁 | 邻居 |  consecutive | 毗邻 |  neighb`
   - shared by both sides: `adj | adjacent | adjoin | consecutiv | contiguou | nearby | neighbor | neighbour | next | 下一个 (the next one)`
   - contexts: `asking the person⟦ sitting⟧ next to you`, `the sneezing⟦ passenger⟧ next to you`, `a woman screaming in terror at the⟦ house⟧ next door`, `My house and the⟦ house⟧ next door`

   → fires: "the word just before 'next to' or 'next door' (the person | next to you)", 0.9; writes: "adjacent, neighbouring (相邻, 隔壁)", 0.85.

4. **Layer 25, + pole.**
   - in·R: `这东西 (this thing) | 的东西 | 这个东西 | 玩意 (gadget, thingy) | 东西 (thing) |  thing×3 |  stuff ‖  something×2 | 这些东西 (these things) | 什么东西 | 家伙 (guy, thing) | 所谓的 (so-called)`
   - out·R: `东西 | 的东西 |  thing×10 | 東西 ‖  stuff | 什么东西 (what thing) |  cosas×2 | 这个东西 | 任何东西 (anything) |  something | 玩意`
   - shared by both sides: `anyth | cosa | someth | stuff | thing | もの | 东西 | 之物 | 什么东西 | 任何东西 | 玩意`
   - contexts: `to silence the⟦ damn⟧ ringer`, `I was terrified of the⟦ darn⟧ thing`, `because the⟦ dang⟧ thing is plugged`, `riding the⟦ damn⟧ thing every day`

   → fires: "'damn', 'darn' or 'dang' before a noun, mostly 'thing'", 0.85; writes: "thing, stuff (东西): the next word", 0.9.
