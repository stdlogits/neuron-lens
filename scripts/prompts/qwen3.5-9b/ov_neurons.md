## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 1, Gated DeltaNet, − pole.**
   - gate·S (both poles): ` muz |  sopr |  Bach |  harmon |  musician |  percussion | 古典 (classical) |  Guitar ‖  singer |  drum |  instrument | 音符 (musical note) |  harmony |  Blues×2 | 作曲家 (composer)`
   - value·S: ` music×2 |  musician×2 |  guitar×2 | 作曲家 |  composer×2 | 音乐 (music) |  harmon ‖  piano |  musical |  melody |  orchestra |  bass | 音乐学院 (conservatory)`
   - out·R: `演奏 (perform) | genres×2 | 伴奏 (accompaniment) | 音乐的 | 的音乐 | 音乐 | 乐器 (instrument) ‖  melodies |  listeners×2 |  Lyrics | 唱片 (record) |  songwriter |  composers`
   - shared by both sides: `audio | composer | guitar | melody | music | musical | percussion | song | sound | vocal`
   - contexts: `To build any⟪ chord⟫ you need to know your⟦ scales⟧`, `In modern⟪ music⟫ it’s … I have a 7⟦-note⟧ scale`, `eleventh⟪ chords⟫. The … tri-tone substitutions, and altered⟦ scales⟧`, `我希望把一些⟪音乐学院⟫⟦指挥⟧系学生 (conservatory | conducting department)`

   → fires: "music-theory terms (scales, 7-note, 指挥 (conducting))", 0.85; attends: "an earlier music word (chord, music, 音乐学院 (conservatory))", 0.85; writes: "music and playing it (音乐, 演奏, genres)", 0.85.

2. **Layer 7, global attention, + pole.**
   - gate·R (both poles): `也对 | 可以看出 (it can be seen) | orate |  whenever | 但并不 (but not) | ): ‖  Shame | .catch | 不觉 | 并不会 (will not) | 不难 |  virtually`
   - value·R: ` nor×5 | 而是 (but rather) | 也没有 (nor has) |  anymore |  sondern | 而是在 ‖ 更没有 (even less) | 也不可能 (nor can) | 更不能 | 而是因为 | 也不需要 |  whatsoever`
   - out·R: ` nor×5 | 而是 |  anymore |  sondern | 而是因为 (but because) | 也没有 | 而是在 ‖  sino | 而是要 | 也不可能 | 也不需要 | 反而 (instead) |  neither`
   - shared by both sides: `anymor | neither | nor | sino | sondern | whatsoever | 也不 (nor) | 也不会 | 也不可能 | 也不能`
   - contexts: `there were no signs that⟪ told⟫ me I⟦ shouldn⟧'t be parked`, `the suggested price doesn't⟪ count⟫ because that⟦'s⟧ typically not`, `never⟪ know⟫ this is her first year … and⟦ that⟧ she was probably`, `I seldom⟪ mention⟫ them so they⟦ can⟧ define their own`

   → fires: "later words of a negated sentence (I | shouldn't, they | can)", 0.55; attends: "the verb an earlier 'no', 'never' or 'doesn't' negates (told, know)", 0.7; writes: "carrying a negation on: nor, not … but rather (也没有, 而是)", 0.85.

3. **Layer 21, Gated DeltaNet, − pole.**
   - gate·R (both poles): ` we×2 |  there×4 |  you×2 | 我们需要 (we need) | 我们可以 (we can) | 让人 ‖ 我们来 | 让人们 | 人们 (people) | 我们在 | 你我 (you and me)`
   - value·R: ` ourselves | ’e | ’ve | 've ‖  personally×2 | _can | 自己想要 (what one wants) |  myself |  suspect`
   - value·S: ` We×7 |  you×7 | —we ‖ >We | 我们 (we) | 我 (I) |  I | "We | —you`
   - out·R: `我们 | 我们就 | 我们在 |  we×2 | 我们去 |  you | 我们从 ‖ 我们将 (we will) | 我们可以 | 我们必须 (we must) | 你不能 (you can't) |  nous | 你可以 (you can)`
   - shared by both sides: `we | you | 你 (you) | 你可以 | 如果我们 | 我们 | 我们会 | 我们可以 | 我们应该 | 我们需要`
   - contexts: `⟪ You⟫ can pay … the routine social media marketing efforts⟦.⟧ It is the`, `⟪You⟫ can get … a small warehouse can be turned into a home⟦.⟧ The outside`, `⟪You⟫ obtain the … track what’s happening in your house remotely⟦.⟧ You are able`, `⟪ We⟫ should encrypt … not all security costs a fortune⟦.⟧ Many of us`

   → fires: "sentence ends in text addressing the reader as 'you' or 'we'", 0.7; attends: "the sentence's subject 'you' or 'we' (You can, We should)", 0.85; writes: "we, you as the next sentence's subject (我们, 你)", 0.85.

4. **Layer 23, global attention, − pole.**
   - gate·R (both poles): `formance | eking | 章 | 意义的 | 门上 | .chrome ‖ lap | lay | 幕后 | volt |  mal | 海港`
   - value·R: ` lengths×10 | 长度 (length) | 长度的 | 长度为 ‖ 全长 (full length) | 長度 | 这条 (this [line]) | 是一条 | 很长 (very long)`
   - value·S: ` Straight×3 |  lines×3 | 曲线 (curve) |  string×2 | 直线 (straight line) |  timeline ‖ 绳 (rope) | 导线 (wire) |  linear |  chain | 線 |  pipeline`
   - out·R: ` lines×7 | 的一条 | 一条 (one [line]) | 线条 (lines) | 那条 | 這條 | 这条 | 一條 ‖ 两条 | 有一条 | 是一条 | 五条 |  linhas | 第一条`
   - shared by both sides: `chain | line | linha | stream | string | 一条 | 线 (line) | 线条 | 这条 | 连线`
   - contexts: `display of tough⟪ line⟫ … vow to US people to display a⟦ tough⟧ line against China`, `equipment in the new⟪ line⟫ to extend … each piece of equipment in the⟦ new⟧ line`, `.10 per⟪ line⟫ plus $ … Without information on how⟦ many⟧ lines the ad`, `就要配屌⟪線⟫ … 就送一條怪⟦獸⟧線 (a cable … a Monster | cable)`

   → fires: "the word before a repeated 'line' (tough | line, new | line)", 0.8; attends: "an earlier 'line' (tough line, per line, 線 (cable))", 0.9; writes: "line, lines (线, 一条): the next word", 0.9.
