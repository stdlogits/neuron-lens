## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 1, + pole.** The key is written mostly from the token 1 back, the query read at its own token.
   - key·S: `⏎×3 | Here×3 | ",- | 作用的 (functional)`
   - key·R: `ttes | ": | iel |  indign | ," |  deja`
   - key contexts: `…I cannot do everything,⏎⏎⟦Edward⟧ Everett Hale…`, `* Four 6-ounce skinless salmon fillets⏎⏎⟦1⟧. In a`, `4⏎1) person1: *licks*⏎⏎⟦person⟧2: *`
   - query·R: ` however×4 |  indeed |  )) |  these |  this×2 | BadRequest`
   - query·out·R: `。” | ？” | ！” | ?” | [,] | !” | ?" | YYY`
   - query contexts: ` commissioner.⏎⏎"A⟪ board⟫ of three …  goes a long way toward supporting that viewpoint⟦.⟧…`, ` together:⏎⏎"The⟪ tempo⟫ was set …  more options for volume control of each line⟦."⟧…`, `Part II⏎⏎"To⟪ disse⟫minate information …  of posting notices later became known as publishing⟦."⟧…`

   → key: "the first word of a new paragraph (⏎⏎ | Edward, ⏎⏎ | 1.)", 0.7; query: "sentence ends in a paragraph that opened with a quote mark", 0.8; writes: "closing quotation marks (。”, ？”, ?”)", 0.8.

2. **Layer 10, − pole.** The key is written mostly from the token 2 back, the query read at its own token.
   - key·S: ` masculinity |  Mascul×2 | 帅气 (handsome) | 帅气的 |  himself | 男子 (man) | 帅 (handsome) | 绅士 (gentleman)`
   - key·R: ` himself×2 |  masculinity | 父子 (father and son) | 绅士 | 小子 (lad) | 帅气 |  grandson`
   - key·out·R: ` uncompressed | 三尺 (three feet) |  unre | 达克 | ammad |  requester | Nobody |  Renders`
   - key contexts: `Why It's so Difficult to Talk to a Man⏎⏎⟦Joe⟧ talking to his`, `: Why Men have Difficulty with Intimacy⏎⏎Men and⟦ Marriage⟧: Why Men`
   - query·S: ` Mascul×2 |  masculinity | 帅气 |  masculine |  himself | 男子 | 男生 (boy) | 男性 (male)`
   - query·out·R: `使他们 (makes them) |  indebted | ))); |  blackmail | 烟雾 (smoke) |  lad | 供血 (blood supply) | mith`
   - query contexts: ` introduced herself because Henry's appearance took her breath away.⏎⟦Henry⟧ would get the`, `貌美溫婉賢淑的董鄂氏，⟪九⟫⟦阿哥⟧自然是很滿 (the lovely, gentle Lady Dong'e; the ninth | prince was naturally pleased)`, ` there, leaning against the wall. He wondered⟪ if⟫ the young⟦ man⟧ wanted to speak`

   → key: "just after a word for men or masculinity (Men and | Marriage)", 0.7; query: "a man named or meant later (Henry, 阿哥 (prince), the young man)", 0.75; writes: "unclear: fragments (indebted, blackmail, 烟雾 (smoke))", 0.15.

3. **Layer 18, − pole.** The key is written mostly from the token 1 back, the query read at its own token.
   - key·R: `分别 (respectively) |  respectively×2 | 分别在 (respectively at) | 分别是 (are respectively) | 分別 | 分别为 | 各自 (each)`
   - key·out·R: ` each×7 | 各不相同 (each different) | 由各 (by each) | 各 (each) | 每个 (every)`
   - key contexts: ` Trump at $5.30 per vote and Clinton at⟦ $⟧12 per`, ` off the floor. Then put it down and lift the other⟦ foot⟧ a couple of`, `情人運動對錶，男錶帥氣時尚、女⟦錶⟧簡約優雅… (couple's watches: the men's stylish, the women's | watch simple…)`
   - query·S: `各有 (each has) |  yourselves | 把它们 (them) |  respective×2 |  collectively | 它们的 (their) | 各自的 (each one's)`
   - query·out·R: `这三个 (these three) | 这三 | 各自 | 这三种 (these three kinds) | 各自的 |  each×4 | 分别 | 这四个 (these four)`
   - query contexts: `os A and⟪ B⟫ are, respectively, multiples of 2⟦1⟧.`, `…a combination of n- and⟦ p⟧-doped semiconductor`, ` "string theories"⟪ in⟫ the old … ified vacua of string/M-theory⟦ in⟧ the new…`

   → key: "the second of a contrasting pair (Clinton at | $12, the other | foot)", 0.75; query: "the second half of a later parallel (n- and | p, old … new)", 0.6; writes: "each, respectively (各自 (each), 分别 (respectively), 这三个 (these three))", 0.85.

4. **Layer 22, + pole.** The key is written at its own token, the query read at its own token.
   - key·S: `.day | 又或者 (or else) |  delights |  neighb`
   - key·R: `晚上 (evening) |  night×3 | 晚上的 | 夜晚 (night) | 清晨 (early morning) | 夜里 (at night) ‖  morning×3 |  day×2 |  noon`
   - key·out·R: `晨 (morning) | 早餐 (breakfast) | 早起 (rise early) |  breakfast×2 | 清晨 |  dawn |  Morning×3 | 起床 (get up)`
   - key contexts: `…在目前的社會中，常常存在著一些讓人⟦白天⟧無法專心 (in society there is often something that keeps people, in the | daytime, from focusing)`, `推薦你住在台中市，戶外旅遊玩在台中縣，⟦晚上⟧逛街吃在 (stay in Taichung, tour the county, and in the | evening shop and eat in)`
   - query·R: ` night×5 |  midnight×2 | 夜 (night) |  daytime | 晚上 |  evening`
   - query·out·R: `晨 | 早餐 | 清晨 | 早晨 (morning) | 晨光 (morning light) |  morning×3 | 起床`
   - query contexts: ` on creating a successful⟪ morning⟫ workout routine …  different types of workouts you can do in⟦ the⟧ morning, from`, ` him to work harder. Every⟪ morning⟫ he would wake up at⟦ ⟧6:3`

   → key: "times of day, mostly Chinese (白天 (daytime), 早上 (morning), 晚上 (evening))", 0.85; query: "later in a daily routine, reading back an earlier 'morning'", 0.8; writes: "morning and waking up: 早餐 (breakfast), 起床 (get up), dawn", 0.85.
