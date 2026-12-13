## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 3, global attention, + pole.**
   - gate·S (both poles): `amai | roker | inkan | oty | lost | GRA | 正常使用 | 不堪 (unbearable) ‖ Stage | thal | prost | 严重的 (severe) | acor | Scout | 难的`
   - value·S: `救援 (rescue) |  emergency×2 | 抢救 (resuscitate) |  rescue×2 | 救助 | 严重 (severe) | 救灾 | 崩溃 (collapse) ‖ 急救 | 悲痛 (grief) | 灾难 (disaster) | 受灾 |  catastrophic | 伤亡 (casualties) | 惨`
   - out·R: `严重 |  damage×3 |  catastrophic | 遭受 (suffer) |  loss | 绝望 (despair) | 严重的 ‖ 悲痛 |  missing | 灾 |  lost×2 |  suffering | 损失 (loss) |  victims`
   - shared by both sides: `catastrophic | lost | recovery | suffer | 严重 | 崩溃 | 悲痛 | 遭受`
   - contexts: `Julia Gillard's father ''d⟪ied⟫⟦ of⟧ shame''`, `8.2 million people⟪ die⟫ annually⟦ of⟧ cancer`, `The mother⟪ dies⟫⟦ of⟧ grief`, `Mick ended up in intensive care,⟪ dying⟫⟦ of⟧ a disease`

   → fires: "'of' after 'died' or 'dying' (died of cancer, dies of grief)", 0.9; attends: "the 'died' or 'dying' just before, read as death and disaster", 0.8; writes: "suffering, loss and catastrophe (遭受, 损失)", 0.8.

2. **Layer 9, Gated DeltaNet, + pole.**
   - gate·R (both poles): ` someone | 不由 |  anyone | 队友 (teammate) | 对方 (the other party) ‖  oneself | 我们的 (our) |  comrades |  ourselves |  alike`
   - value·R: ` himself |  his |  themselves | 所以他们 (so they) |  their×3 |  they×2 | 他们的 (their) | 如果他们 ‖ 他们 (they) | 因为他们 | 但他们 |  mereka |  ihrer | 他自己 (himself) |  ihre`
   - out·R: ` his×2 |  himself |  their×3 |  they×2 | 他们的 |  themselves | 所以他们 | 他自己 ‖ 他们 | 他們的 | 他想 |  ihren | 但他们 | 他的 (his)`
   - shared by both sides: `himself | his | ihre | ils | leur | their | themselv | they | 他们`
   - contexts: `summer hair that needs help.⟪ her⟫⟦ hair⟧ is a little`, `recommendation at⟪ their⟫⟦ shop⟧ or ours.`, `Trio⟪ made⟫ an effort of his own⟦.⟧`, `Out⟪ she⟫ goes, her intent to shoot some old friends⟦.⟧`

   → fires: "a noun or sentence end in text about other people (hair, shop)", 0.5; attends: "an earlier third-person pronoun or possessive (her, their, she)", 0.8; writes: "third-person pronouns and possessives: his, their, themselves (他们的)", 0.85.

3. **Layer 23, global attention, + pole.**
   - gate·R (both poles): ` his×5 |  him |  lui | 把他的 | 给他的 (to his) ‖ 跟他 (with him) | 将他 |  ihm | 给他 | 让他 | 为他 | 和他 | 他的`
   - value·R: ` himself×2 |  his×4 | 他自己的 (his own) | 父子 (father and son) | 他自己 | 和他的 ‖ 娶 (marry a wife) | 岳父 (father-in-law) | 英俊 (handsome) | 他现在 | 他的 | 帅气 |  masculinity |  beard`
   - value·S: ` himself×2 | 父子 | 岳父 | 英俊 | 他就是 | 影帝 (best-actor winner) |  father×4 ‖  brothers | 兄弟 (brothers) | 哥们 |  dude | 他与 | 他是一个 | 胡子 (beard)`
   - out·R: ` himself |  his×4 |  him |  he | 他和 | 他自己 | 他与 | 他也 ‖ 他的作品 | 他没有 | 他的 | 他 (he) | 他在 | 他就是 | 他是`
   - contexts: `動作天王傑森史塔森⟪Jason⟫⟦ St⟧atham`, `star Sylvester Stallone are⟪ Jason⟫⟦ St⟧atham, Jet`, `Edward Norton, Seth Green,⟪ Jason⟫⟦ St⟧atham`, `路易斯(強納⟪森⟫萊⟦斯⟧梅葉`

   → fires: "the start of a man's surname (Jason St|atham)", 0.85; attends: "his first name just before (Jason, 強納森 (Jonathan)), read as male", 0.85; writes: "he, him, his (他)", 0.85.

4. **Layer 26, Gated DeltaNet, + pole.**
   - gate·R (both poles): ` children×3 |  kids |  women | 上当 | 小朋友 (children) ‖  people |  girls | 孩子的 |  students | 男孩 (boy) | 患儿 | 年轻人 (young people)`
   - value·R: ` young×4 |  youth×3 | 青年 (youth) | 青春 (youth, adolescence) | 的青年 | 青年的 ‖ 青春的 |  youthful | 年轻人 |  adolescent |  teen×2 | 的少年 (teenager)`
   - value·S: `青春 |  adolescent×3 | 的青春 |  youth×3 | 青年的 | 青年 ‖  youthful | 青春的 |  adolescence |  Young×2 |  teens | 青春期 (puberty) |  punk`
   - out·R: `青年 | 青年的 |  young×4 |  youth×3 | 青春 ‖ 年轻人 | 年轻 | 的青年 | 青春的 | 青少年 (teenagers) | 少年 |  youthful |  teens×2`
   - contexts: `An Orange City⟪ teen⟫ died Tuesday … ⟦The⟧ Daytona Beach News`, `14⟪ year⟫ old Brandon … and that⟦ the⟧ young man is`, `A young⟪ man⟫ was getting … As graduation approached,⟦ the⟧ young man awaited`, `his killing of the⟪ young⟫ Davis, … music coming from⟦ the⟧ vehicle`

   → fires: "'the' just before a word for people (the | young man)", 0.6; attends: "an earlier mention of a young person (teen, 14 year old, young)", 0.9; writes: "youth and young people (青年, young, teens)", 0.9.
