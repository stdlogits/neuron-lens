## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 1, + pole.** The key is written mostly from the token 1 back, the query read at its own token.
   - key·S: ` questions×14 | 问 (ask) ‖ 疑问 (doubt) | 询问 (inquire) | 追问 (press with questions)`
   - key·R: ` questions×10 |  answers×8 | 答 (answer) ‖ 疑问 | 答案 (answer) | 回答 (reply)`
   - key·out·R: `反正 (anyway) | ergy | 直接或间接 (directly or indirectly) | INUX | 自古以来 (since ancient times) |  Mayweather`
   - key contexts: `…Frequently Asked Questions⟦ (⟧FAQ)…`, `questions⟦ &⟧ answers: using`, `Basic questions⟦ that⟧ HR should know`
   - query·S: ` Question×14 | 问 | 疑问 ‖  answers×5 | 问答 (Q&A)`
   - query·out·R: ` Levitra | 反正 | INUX |  keras | ingerie |  Mayweather`
   - query contexts: `⏎⏎Question⟪:⟫ What is the population of Tianguá?⟦ Answer⟧: Tiangu`, `…key questions⟪ every⟫ congressman should be compelled to⟦ answer⟧ at their “`, `…a very complicated question⟪ to⟫⟦ answer⟧. Since I`

   → key: "just after questions (Questions | (, Basic questions | that)", 0.85; query: "a later answer, reading back the question before it", 0.85; writes: "unclear: fragments (Levitra, 反正 (anyway), Mayweather)", 0.15.

2. **Layer 13, + pole.** The key is written mostly from the token 1 back, the query read at its own token.
   - key·R: ` vs×5 |  versus | vers×2 |  Whereas×2 | 而其他 (whereas others) ‖ while×2 | 而自己 (whereas oneself)`
   - key·out·R: ` Others×3 |  another×4 | 另一 (another) |  ones | 另一方 (the other side) ‖ 另一个 (another one) | 后者 (the latter)`
   - key contexts: `…Why are some⟦ women⟧ “news avoid`, `…Who decides that some⟦ books⟧ are more worthy`, `…Why do some⟦ schools⟧ perform outstandingly`
   - query·R: ` versus |  vs×3 | 而不是 (rather than) | 而同 |  others×3 | 而其他 | 而非 (rather than)`
   - query·out·R: ` Others×3 | 另一 |  another×4 | 另一个 | 另一方 | 另 (other)`
   - query contexts: `…why some⟪ people⟫ survive avalanches⟦ and⟧ some don’t`, `⏎⏎Why did some⟪ companies⟫ make the transition to hybrid work more⟦ successfully⟧ than others?`, `Why do some⟪ GG⟫1's have large vents in the hood⟦ and⟧ some don't`

   → key: "the noun after some (some | women, some | books)", 0.85; query: "the turn from some X to the rest (and | some don't)", 0.75; writes: "others, another (另一 (another), 另一方 (the other side))", 0.85.

3. **Layer 16, + pole.** The key is written mostly from the token 1 back, the query read at its own token.
   - key·R: `当时 (at the time) | 当时的 | 就曾 (once did) | 當時 | 后来的 (later) | 那时的 (of that time) | 那样 (like that) | 也曾 (also once)`
   - key·out·R: `’ve | 've |  hasn |  haven×2 |  has×5 | been×4 |  have×4 ‖  telah |  gewesen | 已从 (already from) | 已 (already)`
   - key contexts: `…which had⟦ thousands⟧ of Specc`, `…The clock—which once upon a time had⟦ measured⟧ the hours of`, `…Recall also that we set⟦ the⟧ group permissions on`
   - query·R: `当时 | 当时的 | 我当时 (I at the time) |  was×2 | 當時 | 那时候 (back then) | 就曾`
   - query·out·R: `’ve | 've |  hasn |  haven×2 |  been×4 |  telah |  has×5 ‖  have×4 |  hadn`
   - query contexts: `…Darren who had⟪ pretended⟫ to be …  or emails. When they had first met⟦ they⟧ spent hours on`, ` she had gone into hiding was when she had⟪ turned⟫ five.⟦ She⟧ was trying to`, ` Emperor Turhan had⟪ died⟫. They …  bond. Like all their predecessors, they⟦ had⟧ been selected from`

   → key: "just after had or another past verb (had | measured, we set | the)", 0.7; query: "later in a past-perfect passage, reading back an earlier had's verb", 0.7; writes: "perfect auxiliaries: has, have, been, 've, 已 (already)", 0.85.

4. **Layer 20, + pole.** The key is written at its own token, the query read at its own token.
   - key·R: `ighb | 等地区 (and other regions) |  Loop×4 |  district×5 | 工业区 (industrial zone) |  cant`
   - key·out·R: `全省 (the whole province) |  state×8 | 省 (province) | 省内 (within the province) | 省的 | 在全省 (across the province)`
   - key contexts: `…申報地區或單位：河北省蔚⟦縣⟧⏎剪紙 (applicant region or unit: Hebei Province, Yu | County; paper-cutting)`, `…did seem to vary by⟦ state⟧, though realistically`, `…declined to extend the ruling to⟦ Nebraska⟧ or New York`
   - query·R: `当地的 (local) |  Country×4 | 地名 (place name) |  reim | 那里的 (of there) | atted | 那边的 (over there) | 地区 (region)`
   - query·out·R: `全省 |  state×8 | 省 | 省内 | 在全省 | 省的 | 由省 (by the province) ‖ 状态 (state, as in condition) |  province×2 |  statewide`
   - query contexts: `…some lawmakers in⟪ states⟫ where voting …  when Texas Attorney General Greg Abbott tweeted that⟦ his⟧ state's new`, `…resentment from eastern⟪ states⟫.⏎⏎Brandenburg⟦’s⟧ state prime minister`, `范围为：连⟪南⟫、连山、乳源3个⟦民族⟧自治县和 (the area: Liannan, Lianshan and Ruyuan, 3 | ethnic autonomous counties and)`

   → key: "place names and region words (縣 (county), state, Nebraska)", 0.8; query: "just before a later state or county, reading back earlier places", 0.75; writes: "state and province: state, 省 (province), 全省 (the whole province)", 0.9.
