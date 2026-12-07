You are describing MLP neurons of Qwen3.5-4B, a post-trained model (32 layers, 9,216 neurons each), from evidence cards. The activation is `silu(gate)·up`, and the chat slice holds chat transcripts in the model's own template: a turn opens with `<|im_start|>user` or `<|im_start|>assistant` (an assistant's turn may open with an empty `<think>` block) and closes with `<|im_end|>`, and a firing on those markers is a firing at a turn's edge.

## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 5, + pole.**
   - in·S: `要求 (require) | 具体要求 (specific requirements) | 要求的 | 要求自己 |  demands×4 | 的要求 |  requirement×4 ‖  require×5 | 要求和 | 要求进行 |  req | 明确要求 (explicit requirement)`
   - out·R: `要求 |  demands×4 | 的要求 | 要求的 | 具体要求 |  requirements×4 ‖ 要求在 |  exig | 和要求 |  req | 明确要求 |  required×3`
   - shared by both sides: `demand | exig | req | requir | requirement | 严格要求 (strict requirements) | 基本要求 | 提出要求`
   - fires at 2.2e-04 of positions
   - contexts: `the Greek government requires⟦ of⟧ its citizens`, `if nobody demands it⟦ of⟧ them`, `what's expected⟦ of⟧ them`, `that Islam asks⟦ of⟧ its followers`

   → fires: "'of' after a verb of demanding (requires of, expected of, asks of)", 0.85; writes: "requirements and demands (要求)", 0.85.
   The marked token is 'of' every time; the input read names the verb just before it, which is what drives the pole.

2. **Layer 15, − pole.**
   - in·R: `特殊 (special) | 的特殊 | 比其他 (than the others) | 特殊的 | 比普通 (than ordinary) |  special×6 ‖ 格外 (exceptionally) |  unlike×3 | 特别的 | 不同于 (different from) |  especial | 与众不同的 (out of the ordinary)`
   - out·R: `比其他 | 比普通 | 不同于 | 特殊的 | 特殊 |  unlike×3 ‖ 区别于 (distinct from) |  special | 与众不同 |  compared | 不同的是 |  differs`
   - shared by both sides: `differ | special | uniqu | unlik | unusual | 不同于 | 与众不同 | 比以往 (than before)`
   - contexts: `But this⟦ time⟧, things were`, `But⟦ today⟧ was different.`, `But this⟦ time⟧, she was`, `The difference this⟦ time⟧ is that`

   → fires: "'this time' or 'today' set against what came before (But this time, …)", 0.75; writes: "special, unlike the others (特殊, 不同于)", 0.85.
   The marked tokens are ordinary; the input read names what the contexts share, a time that differs from the others.

3. **Layer 22, − pole.**
   - in·R: ` today×4 |  nowadays×2 | 今天 (today) |  currently×4 | 如今 (nowadays) ‖ 今天的 |  aujourd | 当今 | 现在的 |  hoy | 现在 (now) |  presently |  now`
   - out·R: ` today×6 | 今天 | 今日×2 | 今天的 ‖  hoy |  aujourd | 今日的 | 在今天 | 今 |  tonight`
   - write shape: peaked, a next-word predictor
   - contexts: `to what it⟦ is⟧ today--`, `the popular sport it⟦ is⟧ today.`, `the stark ruin that we⟦ see⟧ today.`, `grow into what they⟦ are⟧ today:`

   → fires: "'is', 'are' or 'see' just before 'today' (as it is today)", 0.9; writes: "today (今天, 今日): the next word", 0.9.
   Each marked token is followed by 'today', the word the reads name: the pole predicts it.

4. **Layer 30, − pole.**
   - in·R: `1 | -one×3 | -two | 2 | 三的 | 二的 ‖ 二 (two) | 3 | -three | -five | 4 | 5 | 五 (five)`
   - out·R: ` two×3 |  one×2 |  three×2 | 二 |  four |  five ‖ 三 (three) | 一 | 两 | 两个 |  six |  seven`
   - fires at 3.3e-04 of positions; zh 5.3×
   - contexts: `一百⟦零⟧六人次`, `二百⟦零⟧九名參加`, `二百⟦零⟧三人死亡`, `二⟦零零⟧二年推出`

   → fires: "'零' (zero) inside a Chinese numeral, before its last digit (二百零九)", 0.85; writes: "the next digit or number word (two, three, 二)", 0.8.
   The marked token is 零 itself; a digit always follows, which the write read names as a number word in either language.
