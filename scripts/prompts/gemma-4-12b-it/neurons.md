You are describing MLP neurons of Gemma 4 12B IT, a post-trained model (48 layers, 15,360 neurons each), from evidence cards. The activation is `gelu_tanh(gate)·up`, and the chat slice holds chat transcripts in the model's own template: a turn opens with `<|turn>user` or `<|turn>model` and closes with `<turn|>`, and a firing on those markers is a firing at a turn's edge.

## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 0, − pole.**
   - in·S: ` Québec |  Calgary |  Ontario×2 |  Quebec |  Toronto×2 | issauga | nipeg |  Canadian×2 ‖ monton |  Saskatchewan |  Guelph |  Saskatoon |  Mississauga |  Montréal |  Canada |  hockey`
   - out·R: `Phill |  HVAC |  PFAS | CHAP |  NSW |  SHALL |  Phillip |  Concerto ‖  egregious |  synagogues |  CANADA |  Zimbabwe`
   - shared by both sides: `canada`
   - fires at 1.8e-04 of positions; zh 0.15×, code 0.024×
   - contexts: `Win⟦nipeg⟧ is the capital`, `Claiming asylum in⟦ Canada⟧ – what happens`, `Spinal Cord Injury⟦ Ontario⟧`, `French⟦ Canadian⟧ Emigration to`

   → fires: "Canada and its provinces and cities (Ontario, Winnipeg, Saskatchewan)", 0.95; writes: "unclear: no theme", 0.1.
   Early, the input read lists the tokens that put a pole there, and the contexts show the same tokens; the write read is noise at this depth.

2. **Layer 18, + pole.**
   - in·R: `~$ |  incidence×2 | :$ | 數學 | =’ |  mathematician×2 | 数学 | ’: ‖ Estimate | $^ | Probability | 有多 |  cosmological |  math`
   - out·R: `谜 |  Theorem |  $| |  disamb |  computes×3 |  computation | Seq ‖  mathematicians |  lexic |  DBMS | 运算 |  computationally |  Suppose`
   - shared by both sides: `mathematician | precio`
   - fires at 1.7e-04 of positions; zh 0.16×, code 2.7×, chat 2.4×
   - contexts: `a worksheet titled "⟦adding⟧ and subtracting fractions`, `<|turn>user⏎4. Add⟦ ⟧2-3`, `perform matrix operations such as⟦ addition⟧, subtraction`, `use the same techniques to⟦ add⟧ other fractions together`

   → fires: "adding as an arithmetic operation (adding fractions, matrix addition, Add 2-3)", 0.85; writes: "mathematics and computation (Theorem, computes, mathematicians)", 0.5.
   The input read names the field, mathematics; the contexts name one operation in it. Take the firing label from the contexts, and say in the note what the read adds.

3. **Layer 20, + pole.**
   - in·R: ` very | 得很 | 的很 |  quickly | s |  mildly |  somewhat |  aggressively×2 ‖ 品 |  organically |  slowly |  excellent×2 | tolerant`
   - out·R: `~\ |  aggressiveness |  HB×2 |  Deferred | 明显的 |  exceeds×2 |  slightly×2 ‖ _\ | ly |  hourly |  accommodations |  satisfactory`
   - shared by both sides: `somewhat`
   - fires at 2.4e-04 of positions; dclm 0.21×, zh 0.082×, code 0.014×, chat 6.5×
   - contexts: `in a large nonstick skillet over medium-⟦high⟧ heat`, `Heat a skillet or frying pan over medium-⟦high⟧ heat.<turn|>`, `Increase speed to⟦ medium⟧ and mix`, `use an electric mixer on⟦ medium⟧ speed to beat`

   → fires: "a heat or speed setting in a recipe (medium-high heat, mixer on medium)", 0.85; writes: "degree words (slightly, exceeds, 明显 'noticeably')", 0.35.
   The input read names degree adverbs (very, mildly, somewhat): the scale a setting sits on, not the recipe it sits in.

4. **Layer 34, − pole.**
   - in·R: ` waters |  inland |  outfield |  airborne | 水中 | 干燥 |  marine×2 |  onshore ‖  seaw |  underwater |  Aerial×2 | dry×2 | 空中`
   - out·R: ` underwater×3 |  seawater |  swims×3 | 水中 |  waters |  swimming ‖ 海水 |  moored |  waterline |  aquatic×2 |  swimmer×2 |  submerged`
   - shared by both sides: `marin | seawater | underwater | water | waterway | 水中`
   - write shape: peaked, a next-word predictor
   - fires at 1.3e-04 of positions; dclm 0.25×, zh 0.032×, code 0.035×, chat 6.3×
   - contexts: `the growth and production of sea grasses.⟦<turn|>⟧`, `global sea levels have risen by ⟦1⟧5 cm since`, `is causing the seawater to expand, which is estimated to contribute⟦ about⟧ a third of`, `CO2: Medium⏎Temperature: ⟦7⟧0 -`

   → fires: "in passages about the sea and water (sea levels, seawater, sea grasses), on a number or a turn's end", 0.55; writes: "water and swimming (underwater, seawater, swims, 海水)", 0.85.
   The write's shape is a next word's, but the tokens after its firings are numbers and a turn's end, not water words: in this model a late write names the theme it pushes toward. The firing label rests on the passages around the marked tokens, hence its lower confidence.

5. **Layer 34, − pole.**
   - in·R: ` aeronaut |  aerospace×2 |  aircraft×2 | 航空 |  operand |  spacecraft |  hypersonic ‖  rockets |  Luftwaffe | AGER | Arguments |  timescales |  hangar`
   - out·R: `Spaces×3 |  UAS | plugins×4 |  Norweg | 叹 |  landscaped |  Arbeits ‖  Aeros | Assert×2 | Ethiop |  Aarti |  Scandinavia | 调用×2 |  Frid | Jet |  Luft`
   - fires at 1.9e-04 of positions; dclm 0.13×, zh 0×, code 2.7×, chat 4.3×
   - contexts: `NASA's Langley⟦ Research⟧ Center in Hampton`, `4. Japan⟦ Aerospace⟧ Exploration Agency (`, `the official journal of the International Academy of Astronautics⟦.⟧ In the abstract`, `summarize the recent achievement of the Indian Space⟦ Research⟧ Organization`

   → fires: "inside names of space agencies and research centres (Langley Research Center, Japan Aerospace Exploration Agency)", 0.85; writes: "unclear: noise with a few flight fragments (Aeros, Jet, Luft)", 0.15.
   The input read and the contexts share a topic, aerospace; the write read has none, so its label says so with low confidence.
