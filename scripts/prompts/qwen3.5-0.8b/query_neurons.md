## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 4, + pole.** The key is written mostly from the token 1 back, the query read at its own token.
   - key·S: ` locations×12 |  located×7 ‖ 地理位置 (geographic location) | 地名 (place name) |  vicinity | 附近 (nearby) |  nearby`
   - key·out·R: ` itself |  custom×4 | 视察 (inspect) | /index |  renamed | averse | 宪法 (constitution)`
   - key contexts: `Dealing with a location⟦?⟧ Help Needed!`, `優越的地理位置⟦⏎⟧來自世界各地的學生 (an excellent location | students from all over the world)`, `…How to move with child at your new location⟦⏎⏎⟧You are close`
   - query·R: ` locations×9 |  located×4 ‖  nearby | 当前位置 (current location) | 选址 (site selection) | 的区域 (the area)`
   - query·out·R: ` itself | 视察 | /index | ites | aversal | ier | Custom×4 ‖ averse | 宪法 | 行政法规 (administrative regulations)`
   - query contexts: `…Where is⟪ Cop⟫ieweg …  near Copieweg⏎Where to stay⟦ near⟧ Copieweg`, `…Where is⟪ Kle⟫ymik …  Kleymikha⏎Where to stay⟦ near⟧ Kleymik`, `…eat in Prague near⟪ these⟫ landmarks? …  recommendations for good places to eat in Prague⟦ near⟧ the landmarks mentioned`

   → key: "just after the word location (location | ?, 地理位置 (location) | ⏎)", 0.8; query: "near before a place, reading back its earlier mention (Where is Kleymik)", 0.7; writes: "unclear: fragments (itself, 视察 (inspect), 宪法 (constitution))", 0.15.

2. **Layer 12, + pole.** The key is written mostly from the token 1 back, the query read at its own token.
   - key·R: `eces | 或者说 (in other words) | 因为它们 (because they) | 换算 (convert units) |  equival`
   - key contexts: `…retails for around six hundred rand⟦ (⟧54).`, `…最低配版本售價為5588港元⟦，⟧約合人民幣 (the base model sells for 5,588 Hong Kong dollars | , about RMB)`, `…丁,华氏⟦1⟧00度 (D: Fahrenheit | 100 degrees)`
   - query·R: ` equival | 不代表 (doesn't mean) | ogonal | 并不代表 | <x | OX | 可以理解 (can be understood) | 等价 (equivalent)`
   - query·out·R: `换算 |  translating×3 | 转换为 (convert to) |  convert×7 | 转化为 (turn into) |  equivalent×3 | 转换成 ‖  equival |  conversion×2 | 折合 (amount to)`
   - query contexts: `…最長的指令長達15 bytes⟪，⟫⟦等於⟧120 (the longest instruction runs to 15 bytes, | equal to 120)`, `…每晚80馬幣⟪(⟫⟦1⟧70元 (80 ringgit a night | 170 yuan)`, `2 km⟪/hr⟫⏎…⟦ =⟧ 20`

   → key: "just after a unit or currency (rand | (, 港元 (HK dollars) | ，)", 0.75; query: "an amount restated in another unit (15 bytes，| 等於 (equals) 120)", 0.8; writes: "unit conversion: convert, equivalent, 换算 (convert units), 折合 (amount to)", 0.9.

3. **Layer 16, + pole.** The key is written at its own token, the query read at its own token.
   - key·S: `出來的 (that came out) |  drew |  painted×2 |  Draws×3 |  Pays`
   - key·out·R: ` taken×5 | 取 (take) | 取的 | 取了 |  take×7 |  taking×5 ‖ 取其 |  took`
   - key contexts: `…This lotion allows you to look good and still⟦ take⟧ great care of`, `Luke Tomlinson表示：「這場比賽為本賽季⟦打出⟧ (Luke Tomlinson said: “this game, for the season, | played out)`, `…then you haven’t been⟦ taking⟧ pictures long enough`
   - query·out·R: ` taken×5 | 取 | 取了 |  take×8 | 取的 |  taking×5 ‖ 取其 |  took`
   - query contexts: `…catastrophic.⏎⏎⟪Taking⟫ the⟦ right⟧ steps can help`, `…because Congress⟪ took⟫ the worst⟦ possible⟧ path when deciding`, `…and thus can⟪ take⟫⟦ necessary⟧ measures if one`

   → key: "take and taking (still | take great care), and 打出 (play out)", 0.8; query: "the adjective in take's object (took the worst | possible path)", 0.85; writes: "take, taken, took, 取 (take)", 0.9.

4. **Layer 22, + pole.** The key is written at its own token, the query read at its own token.
   - key·R: `也不 (not either) | elves | 也不太 (not very) | 環節 (link) | 项规定 (regulation) | 也不敢 (dare not either) | existent | 他也不 (he doesn't either)`
   - key·out·R: ` pas×5 |  point×5 | pass×7 | 点对 (point-to) | 点 (point)`
   - key contexts: `Rien⟦ ne⟧ se perd`, `…il⟦ ne⟧ voit pas un`, `…on⟦ ne⟧ peut que s`
   - query·R: `aus | 也不要 (don't either) | opher | 不要用 (don't use) | 不起 | いて |  importe | åd`
   - query·out·R: ` pas×4 |  point×5 | pass×8 | 点 ‖ 点的 | 点对 | 点和 | 點`
   - query contexts: `…Si vous⟪ n⟫'⟦êtes⟧ pas Tim Gr`, `…il⟪ ne⟫⟦ cherche⟧ pas à effectuer`, `…Vous⟪ ne⟫⟦ pouvez⟧ mettre à jour`

   → key: "French ne before a verb (il | ne voit, on | ne peut)", 0.9; query: "the French verb after ne, reading the ne back (ne | cherche)", 0.9; writes: "pas or point, the second half of French negation", 0.9.
