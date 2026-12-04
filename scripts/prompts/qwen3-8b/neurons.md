You are describing MLP neurons of Qwen3-8B, a post-trained model (36 layers, 12,288 neurons each), from evidence cards. The activation is `silu(gate)·up`.

## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 0, + pole.**
   - in·S: `'        ' | '    ' | '            ' | '                ' | ⏎×9 | '\t\t    '` (runs of spaces)
   - out·R: `'  ' | ⏎×17 ‖ '    ' | '   ' | '     ' | '      ' | --- | '        '`
   - shared by both sides: `'        ' | '      ' | '    ' | ⏎`
   - fires at 2.4e-04 of positions; code 7×
   - contexts: `_defaults = {⏎⟦        ⟧ 'start_date`, `def __init__(self):⏎⟦        ⟧ super(`, `'depends': ['marketing',⏎⟦                ⟧ 'document'`

   → fires: "the indentation that starts a line of code", 0.95; writes: "more indentation and line breaks", 0.7.

2. **Layer 8, + pole.**
   - in·R: ` Owl×4 | 本网 (this site) | 星空 (starry sky) |  Ow×3 |  Twig | ibern ‖ -night | 蜷 (curl up) | 产权 (property rights) |  UW`
   - out·R: ` owl×3 |  noct |  bedtime |  autumn |  cosy |  night×2 |  pupils×2 |  ow ‖ 夜间 (night) |  evening |  nighttime |  spell`
   - in·S agrees on: `ow | owl`
   - contexts: `hear the sound of the⟦ ow⟧ls`, `behaviors of different⟦ owl⟧ species`, `nocturnal animals, such as⟦ ow⟧ls and bats`, `in forest⟦ ow⟧ls`

   → fires: "owls (ow|ls, owl)", 0.9; writes: "owls, night and bedtime", 0.85.
   The input read names owls among noise (本网, 产权); the S-lens agrees on owl and the contexts settle it.

3. **Layer 17, + pole.**
   - in·R: `学子 (students) |  textbook |  educating | emp |  undergraduate |  educ | lecture |  Teach ‖  undergrad |  empir | students | 高中生 (high schoolers)`
   - out·R: `教材 (textbook) | 课本 | 教学 | 学生 |  Teaching×4 | 让学生 |  textbook×2 ‖  Students×4 |  Classroom×2 | 课堂 |  instructor`
   - shared by both sides: `student | teach | textbook | 学员 | 教材 | 让学生 | 课本`
   - contexts: `From Marcus's Number⟦ Fields⟧, I'm`, `2014, p. 29⟦8⟧)`, `provides some early lessons⟦ in⟧ meeting`, `ISBN: 9⟦7⟧808`

   → fires: "academic and textbook text: citations, ISBNs, lessons", 0.6; writes: "teaching, students and textbooks (教学, 学生)", 0.85.
   The marked tokens are ordinary; what the contexts share is the topic the reads name.

4. **Layer 30, + pole.**
   - in·R: ` again×7 | 再次 | 再一次 | 又一次 ‖ 再度 |  wieder |  lagi |  weer | 又是`
   - out·R: ` again×7 | 再次 | 再一次 | 再度 ‖  wieder | 又一次 |  lagi |  weer | 又`
   - write shape: peaked, a next-word predictor
   - contexts: `property values are⟦ once⟧ again`, `(FOEM) is⟦ once⟧ again asking`, `to have it look decent⟦ once⟧ more`, `⟦Once⟧ again, thank`

   → fires: "'once' in once again, once more", 0.95; writes: "'again' in any language (再次, wieder, lagi)", 0.95.
   Late, the input read names the word coming next and the write predicts it.

5. **Layer 2, − pole.**
   - in·S: ` topics |  sky |  sk |  beauty |  prov |  prey |  Fal |  cottage ‖  Bal |  satisfaction |  suitable`
   - out·R: `—but | —you |  th×2 | —in |  dis | —if |  un ‖  short |  after | -s |  too`
   - contexts: `You, he i⟦ morning⟧ investments`, `The B⟦administrator⟧ Administrator`, `Q⟦Dear⟧ Eva`, `in our daily a⟦activities⟧ shall`

   → fires: "a word right after a stray letter or broken word (a activities, Q Dear)", 0.6; writes: "unclear: word starts and punctuation", 0.1.
   No read has a theme, but the contexts share one: label it from them.
