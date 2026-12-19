## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 1, + pole.** The key is written mostly from the token 1 back, the query read at its own token.
   - key·S: `控制 (control) |  govern×3 |  rule×3 |  regulations×2 |  regulates×4 ‖  laws | 监管 (supervision) | 管 (manage) |  control×3`
   - key·R: `oire |  Rule×10 | 规矩 (rules) |  gov ‖  governing | 遵守 (obey) | 条例 (regulations)`
   - key·out·R: `什么呢 (what is it) |  McCart | 台股 (Taiwan stocks) | ingas |  physic | ingroup`
   - key contexts: `…these new emergency regulations⟦ released⟧ by the Trump`, `…How does the author regulate⟦ her⟧ kids' sugar`, `World split on how to regulate⟦ ‘⟧killer robots`
   - query·S: `控制 |  regulated×4 | 监管 |  laws |  governing×2 |  rule×3 | 制定 (draw up)`
   - query·out·R: `什么呢 | 中央社記者 (CNA reporter) | achel | iami | orsk | 本身的 (its own)`
   - query contexts: `…Charlie Brown is considering rules⟪ that⟫ would⟦ regulate⟧ them in the`, ` the radical regulations⟪ that⟫ are causing harmful consequences. They explain how⟦ regulations⟧ do not fix`

   → key: "just after a rule word (regulations | released, regulate | her)", 0.8; query: "a later regulate or regulations, reading back the earlier rule word", 0.85; writes: "unclear: fragments (什么呢 (what is it), McCart, 台股 (Taiwan stocks))", 0.15.

2. **Layer 9, − pole.** The key is written mostly from the token 1 back, the query read at its own token.
   - key·S: `汉语 (Chinese) |  breast |  semantic | 艺术 (art) |  Granny | 魔女 (witch) |  witch |  Kathleen`
   - key·R: `她们的 (their, of women) | 她们 (they, women) |  herself | 她們 | 母女 (mother and daughter) | 她自己 (herself) | 和她的 (and her) |  she`
   - key contexts: `…brought trouble on herself⟦ as⟧ she accepted the`, `…Otkrij koju muziku vole ove devojke⟦!⟧…`, `Ladies that you think!⟦ Can⟧ We Drink Water`
   - query·R: `她们的 | 她们 | 母女 | 各自的 (each one's) | 各自 | 她們 |  juntas |  herself ‖ 嫁给 (marry) | 高跟鞋 (high heels) | 出嫁 (marry off)`
   - query·out·R: ` herself | 她们的 | 她们 | 母女 | 她自己 | 娘家 (a wife's parents' home) |  her | 她們`
   - query contexts: ` of her⟪ on⟫ his phone and threatened to send them to her⟦ husband⟧`, `’t told his wife, and thus believes she⟪ ⟫cheated⟦ on⟧ him and the`, `要求时，他⟪回答说⟫：“她在 … ，所以他现在没有权利向她提出这样的⟦要求⟧… (he replied: "she … so he has no right to make such a demand of her")`

   → key: "just after a word for women (herself | as, devojke 'girls' | !)", 0.65; query: "later words about her and a man (her | husband, cheated | on)", 0.6; writes: "she, her, herself (她们 (they, women), 母女 (mother and daughter))", 0.85.

3. **Layer 18, − pole.** The key is written mostly from the token 1 back, the query read at its own token.
   - key·R: ` etc | 等其他 (and others) | 等多个 (and several) |  pedig | 加起来 (added up) | 或多个 (or more) |  ones | 被他 (by him)`
   - key·out·R: `这两个 (these two) | 这两 | 这两种 (these two kinds) |  both×6 | 這兩個 | 這兩 | 这两位 (these two people)`
   - key contexts: `…Viewing 1 - 2⟦ of⟧ 2 products`, `Results 1 to 2⟦ of⟧ 2⏎⏎`, `idi on Jays: Don’t sleep on Rasmus, Lind⟦⏎⏎⟧Colby R`
   - query·R: `前者 (the former) | 两者 (both) | 所有这些 (all these) | 这些地方 (these places) | 这些都 | 这些 (these) | 后者 (the latter) | 各自 (each)`
   - query·out·R: `各自 | 各自的 | 这三个 (these three) | 分别是 (are respectively) | 这三种 | 各有 (each has) | 分别 (respectively) | 每种 (each kind)`
   - query contexts: `…這是好事呢？⟪還是⟫壞⟦事⟧呢？… (a good thing? or | a bad thing?)`, `, Conagra and⟪ NL⟫ Industries responsible …  homes built before 1951⟦.⟧ That date is`, ` day or at night⟪ --⟫ and you might not even know it⟦.⟧ But either way`

   → key: "the end of a short count or list (2 | of 2)", 0.45; query: "clause end after a named pair (Conagra and NL; good or bad)", 0.5; writes: "each, respectively, of two or three (各自 (each), 分别 (respectively))", 0.8.

4. **Layer 22, + pole.** The key is written mostly from the token 1 back, the query read at its own token.
   - key·R: `比如 (for example) | 比如在 (for example in) | 例如 (e.g.) | 比如说 (for instance) | 譬如 (for instance) | 诸如 (such as) |  those | 如意 (as one wishes)`
   - key·out·R: `例如 | 比如说 | 比如 | 比如在 | 比方 (analogy) | 譬如 |  example×7 | 举例 (give an example)`
   - key contexts: `…heavy surface wear. For instance⟦ ore⟧ crushers, and`, `…at the same time, for example⟦ the⟧ Bong Sao and`, `…on their posters, for example⟦ activities⟧ they do with`
   - query·S: `處的 | 的態度 (attitude)`
   - query·R: `例如 |  etc×2 | 比如说 | 为例 (as an example) | 比如 | 為例 | 比如在 | 或者其他 (or others)`
   - query·out·R: `例如 | 比如 | 比如说 | 比如在 | 譬如 | 比方 | 举例 | 举个例子 (to give an example) ‖  example×5`
   - query contexts: `…Take⟪ the⟫ business card exchange⟦,⟧ for example.`, `…not just mathematics.⏎⏎Take⟪ music⟫ theory⟦,⟧ for example.`, ` minor –⟪ you⟫ can replace your pedestal sink with a vanity,⟦ for⟧ example, or`

   → key: "the word after an example marker (for example | the, Take | the)", 0.75; query: "the comma before a trailing 'for example', back to Take's object", 0.85; writes: "'for example' next: example, 例如 (for example), 比如说 (for instance)", 0.9.
