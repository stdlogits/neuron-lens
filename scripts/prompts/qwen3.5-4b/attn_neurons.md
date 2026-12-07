You are describing attention neurons of Qwen3.5-4B, a post-trained model, from evidence cards. Its 32 layers mix two kinds of attention: gated attention at layers 3, 7, 11, 15, 19, 23, 27 and 31 (16 heads of 256 channels, gated by `σ(gate)`), and Gated DeltaNet in the rest (32 heads of 128 channels, gated by `silu(gate)`, reading a running memory written a token at a time). Every layer has 4,096 channels. The chat slice holds chat transcripts in the model's own template: a turn opens with `<|im_start|>user` or `<|im_start|>assistant` (an assistant's turn may open with an empty `<think>` block) and closes with `<|im_end|>`.

## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 3, a gated attention layer, + pole.**
   - gate·S (both poles): `amai | roker | inkan | oty | lost | GRA | 正常使用 | 不堪 (unbearable) ‖ Stage | thal | prost | 严重的 (severe) | acor | Scout | 难的`
   - value·S: `救援 (rescue) |  emergency×2 | 抢救 (resuscitate) |  rescue×2 | 救助 | 严重 (severe) | 救灾 | 崩溃 (collapse) ‖ 急救 | 悲痛 (grief) | 灾难 (disaster) | 受灾 |  catastrophic | 伤亡 (casualties) | 惨`
   - out·R: `严重 |  damage×3 |  catastrophic | 遭受 (suffer) |  loss | 绝望 (despair) | 严重的 ‖ 悲痛 |  missing | 灾 |  lost×2 |  suffering | 损失 (loss) |  victims`
   - shared by both sides: `catastrophic | lost | recovery | suffer | 严重 | 崩溃 | 悲痛 | 遭受`
   - contexts: `Julia Gillard's father ''d⟪ied⟫⟦ of⟧ shame''`, `8.2 million people⟪ die⟫ annually⟦ of⟧ cancer`, `The mother⟪ dies⟫⟦ of⟧ grief`, `Mick ended up in intensive care,⟪ dying⟫⟦ of⟧ a disease`

   → fires: "'of' after 'died' or 'dying' (died of cancer, dies of grief)", 0.9; writes: "suffering, loss and catastrophe (遭受, 损失)", 0.8.
   The ⟪ ⟫ token is a form of die every time, the word the channel reads back to; the value read names its domain (disaster, rescue, grief) rather than the word, so the fires label takes the word from the ⟪ ⟫ tokens and the ⟦ ⟧ token after it.

2. **Layer 9, a Gated DeltaNet layer, + pole.**
   - gate·R (both poles): ` someone | 不由 |  anyone | 队友 (teammate) | 对方 (the other party) ‖  oneself | 我们的 (our) |  comrades |  ourselves |  alike`
   - value·R: ` himself |  his |  themselves | 所以他们 (so they) |  their×3 |  they×2 | 他们的 (their) | 如果他们 ‖ 他们 (they) | 因为他们 | 但他们 |  mereka |  ihrer | 他自己 (himself) |  ihre`
   - out·R: ` his×2 |  himself |  their×3 |  they×2 | 他们的 |  themselves | 所以他们 | 他自己 ‖ 他们 | 他們的 | 他想 |  ihren | 但他们 | 他的 (his)`
   - shared by both sides: `himself | his | ihre | ils | leur | their | themselv | they | 他们`
   - contexts: `summer hair that needs help.⟪ her⟫⟦ hair⟧ is a little`, `recommendation at⟪ their⟫⟦ shop⟧ or ours.`, `Trio⟪ made⟫ an effort of his own⟦.⟧`, `Out⟪ she⟫ goes, her intent to shoot some old friends⟦.⟧`

   → fires: "the noun after a third-person possessive (her hair, their shop), and sentence ends in text about 'he', 'she' or 'they'", 0.6; writes: "third-person pronouns and possessives: his, their, themselves (他们的)", 0.85.
   The value read and the write agree on third-person pronouns; the ⟪ ⟫ tokens are a possessive just before or a pronoun from earlier in the sentence, which the running memory has held.

3. **Layer 23, a gated attention layer, + pole.**
   - gate·R (both poles): ` his×5 |  him |  lui | 把他的 | 给他的 (to his) ‖ 跟他 (with him) | 将他 |  ihm | 给他 | 让他 | 为他 | 和他 | 他的`
   - value·R: ` himself×2 |  his×4 | 他自己的 (his own) | 父子 (father and son) | 他自己 | 和他的 ‖ 娶 (marry a wife) | 岳父 (father-in-law) | 英俊 (handsome) | 他现在 | 他的 | 帅气 |  masculinity |  beard`
   - value·S: ` himself×2 | 父子 | 岳父 | 英俊 | 他就是 | 影帝 (best-actor winner) |  father×4 ‖  brothers | 兄弟 (brothers) | 哥们 |  dude | 他与 | 他是一个 | 胡子 (beard)`
   - out·R: ` himself |  his×4 |  him |  he | 他和 | 他自己 | 他与 | 他也 ‖ 他的作品 | 他没有 | 他的 | 他 (he) | 他在 | 他就是 | 他是`
   - write shape: peaked, its bottom tokens may be the next word it suppresses
   - contexts: `動作天王傑森史塔森⟪Jason⟫⟦ St⟧atham`, `star Sylvester Stallone are⟪ Jason⟫⟦ St⟧atham, Jet`, `Edward Norton, Seth Green,⟪ Jason⟫⟦ St⟧atham`, `路易斯(強納⟪森⟫萊⟦斯⟧梅葉`

   → fires: "the start of a man's surname, read back to his first name (Jason St|atham)", 0.85; writes: "he, him, his (他)", 0.85.
   The ⟪ ⟫ token is the man's first name, carried to the surname; both value reads name a man (himself, father, 他), and the write is the pronoun the text will use for him.

4. **Layer 26, a Gated DeltaNet layer, + pole.**
   - gate·R (both poles): ` children×3 |  kids |  women | 上当 | 小朋友 (children) ‖  people |  girls | 孩子的 |  students | 男孩 (boy) | 患儿 | 年轻人 (young people)`
   - value·R: ` young×4 |  youth×3 | 青年 (youth) | 青春 (youth, adolescence) | 的青年 | 青年的 ‖ 青春的 |  youthful | 年轻人 |  adolescent |  teen×2 | 的少年 (teenager)`
   - value·S: `青春 |  adolescent×3 | 的青春 |  youth×3 | 青年的 | 青年 ‖  youthful | 青春的 |  adolescence |  Young×2 |  teens | 青春期 (puberty) |  punk`
   - out·R: `青年 | 青年的 |  young×4 |  youth×3 | 青春 ‖ 年轻人 | 年轻 | 的青年 | 青春的 | 青少年 (teenagers) | 少年 |  youthful |  teens×2`
   - contexts: `An Orange City⟪ teen⟫ died Tuesday … ⟦The⟧ Daytona Beach News`, `14⟪ year⟫ old Brandon … and that⟦ the⟧ young man is`, `A young⟪ man⟫ was getting … As graduation approached,⟦ the⟧ young man awaited`, `his killing of the⟪ young⟫ Davis, … music coming from⟦ the⟧ vehicle`

   → fires: "'the' in a story about a teenager, often just before 'young man' or 'girls'", 0.7; writes: "youth and young people (青年, young, teens)", 0.9.
   The ⟦ ⟧ tokens are plain 'the'; the ⟪ ⟫ tokens show the young person mentioned far back (teen, 14 year old, a young man), whom the running memory carries forward and the write names.
