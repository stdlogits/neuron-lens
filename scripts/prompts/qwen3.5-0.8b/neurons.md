You are describing MLP neurons of Qwen3.5-0.8B, a post-trained model (24 layers, 3,584 neurons each), from evidence cards. The activation is `silu(gate)·up`, and the chat slice holds chat transcripts in the model's own template: a turn opens with `<|im_start|>user` or `<|im_start|>assistant` (an assistant's turn may open with an empty `<think>` block) and closes with `<|im_end|>`, and a firing on those markers is a firing at a turn's edge.

## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 3, + pole.**
   - in·S: `后 (after) | 后有 | 其后 (thereafter) |  preceded×2 |  after×3 | 末尾 (the end) |  followed ‖ 后面 (behind) | 下文 (what follows) |  appended |  trailing | 之后 (afterwards)`
   - out·R: ` preceding×2 |  appended | 末尾 | 结尾 (ending) |  sequence×3 | 停顿 (pause) ‖  coda | suffix×2 |  repeated | 缀 (affix) |  trailing |  preamble`
   - shared by both sides: `append | preambl | preced | prepend | suffix | trail | 其后 | 后缀 (suffix) | 后面 | 末尾 | 结尾`
   - fires at 1.3e-04 of positions; zh 0.44×, code 3.2×
   - contexts: `the current module name will be prep⟦ended⟧ to all`, `remove leading/tr⟦ailing⟧ whitespace`, `adding a # character to the⟦ beginning⟧`, `the directory that will be prep⟦ended⟧ to the path`

   → fires: "where text attaches to a string's ends: prep|ended, tr|ailing, the beginning", 0.8; writes: "position at a sequence's ends: preceding, appended, suffix (末尾, 结尾)", 0.75.

2. **Layer 11, − pole.**
   - in·R: `locked | 不能再 (can no longer) | 不容 (does not allow) | 绝对不能 (must never) | 僵硬 (rigid) | 不可 | 决定的 | 很难 (very hard) ‖ 决定了 | 不允许 | 已形成 (already formed) | 不可替代 | 僵局 (deadlock) |  cannot`
   - out·R: ` locked×14 |  entrenched | 锁 (lock) ‖ 已达 |  tightly |  firmly | 锁定 (lock in) | 就很难 |  closed |  sealed`
   - shared by both sides: `entrench | lock | permanent | 不能再 | 僵局 | 刚性 (rigid) | 固执 (stubborn) | 就很难 | 锁定`
   - contexts: `你可能因為線路已⟦固定⟧ (fixed)`, `shipping cannot be changed⟦ once⟧ an order was`, `the prover is not allowed to change its mind⟦ once⟧ it offers`, `也已經木已成舟⟦了⟧ (what's done is done)`

   → fires: "what can no longer be changed: 'cannot be changed once', 木已成舟", 0.8; writes: "locked in, entrenched, fixed (锁定)", 0.8.
   The marked tokens are ordinary (once, 了); the input read names what the contexts share.

3. **Layer 18, − pole.**
   - in·R: ` distances |  ratios |  prices×4 |  rates |  percentages |  heights |  velocities ‖  probabilities |  lengths |  sizes×2 |  durations |  proportions |  payouts |  salaries`
   - out·R: ` lengths |  values×4 |  ratios |  frequencies |  durations |  percentages |  distances |  widths ‖  sizes×2 |  heights |  probabilities |  pressures |  scores |  weights`
   - fires at 2.1e-04 of positions; zh 0.00027×
   - contexts: `Rising interest rates knocked⟦ down⟧ the price of`, `immigration holds⟦ down⟧ their wages`, `may lead to⟦ lower⟧ stock prices`, `used any excuse to jack⟦ up⟧ the ticket prices`

   → fires: "'up', 'down' or 'lower' moving an amount, just before prices, wages or costs", 0.85; writes: "measurable quantities: prices, rates, lengths, ratios", 0.8.
   Both reads name what follows the marked token (the price, the wages), not the token itself.

4. **Layer 20, − pole.**
   - in·R: `使之 (make it) | 使其 | 使得 | 使它 | 使 | 让它 (let it) | 让这个 | 可使 ‖  become×3 | 可以使 | 变得 (become) | 使人 | 让它们 | 变得更`
   - out·R: ` make×14 |  made×4 |  making×5 ‖ 做出 (make)`
   - write shape: peaked, a next-word predictor
   - fires at 2.3e-04 of positions; zh 0.0026×, code 0.32×, chat 3.6×
   - contexts: `some ways⟦ to⟧ make text more`, `Minimum Increment⟦ to⟧ Make Array Unique`, `colors and typography⟦ to⟧ make the`, `Here are some ideas⟦ to⟧ make your breakfast`

   → fires: "'to' just before 'make' (ways to make, ideas to make)", 0.9; writes: "make: the next word (made, making, 使)", 0.9.

5. **Layer 23, + pole.**
   - in·R: ` pattern×15 ‖ 图案 (pattern) |  patter | attern×2 | 模式 (mode) | 的模式 | 模式中`
   - out·R: `山海 | ager×2 | eous | Votes×5 | aised |  douche | zis ‖ elius | ledge | 试驾 | 维克 | 博士学位 | 选举 (election) | 票数 (vote count)`
   - fires at 2.5e-04 of positions; zh 0.082×, code 3.8×
   - contexts: `the purple bear⟦ish⟧ pattern also trigger`, `in a zig-zag or square⟦ wave⟧ pattern`, `to the pattern_inprogress list⏎⟦           ⟧ pattern_in_progress`, `either geometric or representational. Ge⟦ometric⟧ designs`

   → fires: "the token just before 'pattern' (bear|ish pattern, square wave pattern)", 0.8; writes: "votes and elections (Votes, 选举), among fragments", 0.2.
   This late, the input read names the next word; the write's theme is thin, so its confidence stays low.
