You are describing MLP neurons of Qwen3-14B, a post-trained model (40 layers, 17,408 neurons each), from evidence cards. The activation is `silu(gate)·up`.

## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 3, + pole.**
   - in·S: `党委 (party committee) |  party×4 | 党组织 | 党支部 | 党员 | 党和国家 | 党内 ‖ 党 | 党委书记 | 黨`
   - out·R: `党内 | 支部 | 党支部 | 党 | 副书记 | 党风 | 黨 | 民心 ‖ .vote | 初心 | 党的建设 | 党组织 | 廉政 |  Voter`
   - shared by both sides: `党 | 党内 | 党员 | 党支部 | 党的建设 | 党组织 | 工会 | 黨`
   - fires at 1.4e-05 of positions; zh 4.2×
   - contexts: `1940年4月，党⟦卫⟧军`, `instructed to serve Party⟦ Wall⟧ Notice(s)`, `密切了党⟦群⟧关系`, `凝结的是x局⟦党委⟧的拳拳`

   → fires: "the token after 党 or Party: party bodies (党委, 党群, Party Wall)", 0.8; writes: "Party organisation words (党支部, 党员, 党内)", 0.85.

2. **Layer 6, + pole.**
   - in·S: `SEND×2 |  safeguard | SEN×2 |  assessment |  timetable | eguard ‖ 进修 |  nursery |  wellbeing |  vulnerable |  mainstream |  staff`
   - out·R: ` £×3 |  UK×3 |  postcode |  NHS |  Welsh ‖  bespoke |  organisation |  Wales |  initialise |  organisers |  Yorkshire |  Cornwall |  Scotland`
   - shared by both sides: `specialist | uk`
   - contexts: `covered in fixed⟦ penalty⟧ notices`, `qualified CR⟦B⟧ checked`, `Effective partnership⟦ working⟧ is a must`, `references and DBS (CR⟦B⟧) checks`

   → fires: "British public-service and schools jargon (CRB checks, fixed penalty)", 0.75; writes: "British English and UK things (£, NHS, postcode, organisation)", 0.85.
   Both reads point to British usage; the contexts show where it surfaces.

3. **Layer 9, − pole.**
   - in·R: `样的 | 麝 | ched | 呗 | еж | ADM | 勇于 |  hare ‖ 葩 | 被动 | 品位 | 舵 |  chemist |  trapping | 握住 | .datetime`
   - out·R: `哪儿 (where) | 都没 | 还没 (not yet) |  bigger | 那儿 | 就没 | 没人 (nobody) | 让它 ‖ 点儿 |  ça | 就行 |  kids |  veggies |  weren | 怎么 | ’ll`
   - contexts: `I shall proceed to explain those opinions⟦ that⟧ have been derived`, `distinguishing them from those portions⟦ that⟧ have`, `his account of an attempt⟦ that⟧ he once made`, `The same principle⟦ that⟧ determines the flow`

   → fires: "relative 'that' after a noun in formal prose (opinions that, portions that)", 0.85; writes: "casual speech: contractions and colloquial Chinese (’ll, 哪儿, 没人)", 0.5.
   The input read is noise here; the contexts agree with each other, so take where it fires from them, and say so in the note.

4. **Layer 33, + pole.**
   - in·R: `演讲 (speech) | 讲课 (lecture) |  speeches×2 |  lectures×3 | 讲座 | 讲话 | 讲师 (lecturer) |  speaker×6 ‖  lect×3 |  keynote | 宣讲 |  lecturer | 发言 | peaker`
   - out·R: ` speaker×6 | 演讲 | 讲话 |  speaking×3 | spe×7 ‖ 讲 | 发言 | 演 | 講 |  speeches×2`
   - write shape: peaked, a next-word predictor
   - contexts: `the main⟦ or⟧ation was given`, `the Phi Beta Kappa lecture at Harvard. His⟦ or⟧ation`, `an accomplished⟦ public⟧ speaker`, `Key⟦note⟧ Speaker`

   → fires: "the word before speech or speaker: or|ation, public speaker, keynote", 0.85; writes: "speaker, speech and lecture words (演讲, 讲话)", 0.9.
   Late, the input read names the concept coming next, and the write predicts it.

5. **Layer 39, − pole.**
   - in·R: `口头 |  Erd | ustin | .Release×2 |  tard |  sez | 懂得 | 任意 ‖ 市区 | wend | .pem | .addTarget | 顶端`
   - out·R: `揽 | 撇 | 东部 | Cfg | 愍 | 燃料 | 擦拭 | 海滩 ‖ 仇 | 执政 | 切尔 | 而是 | 办公楼`
   - contexts: `細聽著河水汨汨而流。⟦�⟧�多拉`, `鋼弾模型店 世⟦�⟧�機車`, `都有一條運河，和⟦�⟧�多拉`, `壓力症候群⏎⟦�⟧�、精神`

   → fires: "the first byte of a Chinese character split across tokens", 0.6; writes: "unclear: no theme", 0.1.
