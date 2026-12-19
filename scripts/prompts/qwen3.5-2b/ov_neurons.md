## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 3, global attention, + pole.**
   - gate·S (both poles): ` casino×5 |  odds×2 | 博彩 (gambling) |  betting×2 |  RTP ‖  gambling | 赌场 (casino) |  wager |  blackjack |  Vegas | 投注 (place a bet)`
   - value·S: ` casino×4 |  gambling×3 |  betting×2 | 投注 | 博彩 |  wager ‖ Xem |  RTP |  winnings | ropol | 赌场`
   - out·R: ` gambling×3 |  betting×2 | 赌 | 赌博 (gambling) |  wager |  casino×3 ‖ 赌场 |  bet | 博彩 |  winnings |  lottery`
   - shared by both sides: `bet | casino | gambl | odds | wager | winning | 博彩 | 投注 | 赌`
   - contexts: `一家负责任并且被监管的⟪博彩⟫⟦公司⟧`, `bet⟪3⟫⟦6⟧5`, `peer-to-peer⟪ betting⟫. One person⟦ places⟧ the wager`, `时时⟦彩⟧技巧`

   → fires: "gambling and betting sites (bet365, 博彩, wagers)", 0.9; attends: "an earlier gambling word (博彩 (gambling), betting, wager)", 0.85; writes: "gambling, betting and casinos (赌博, 博彩)", 0.9.

2. **Layer 9, Gated DeltaNet, + pole.**
   - gate·R (both poles): `两侧 (both sides) | 左右 (left and right) | 一侧 (one side) | 分左右 | 另一方 (the other party) |  symmetric | 两边 |  opposite ‖ 两支 | 两边的 | 一方的 |  sides×2 | 两面 |  Both×3 |  halves`
   - value·R: `两侧 | 左右 | split×7 | 分左右 (split left and right) | 两边 (both sides) ‖  splitting |  halves | 两边的 | 双侧 | 双面 (two-sided) |  doubles |  half×2 |  bilateral`
   - out·R: `两侧 | 两边 |  symmetric |  both×5 | 两边的 | 这两个 (these two) |  halves ‖  split×3 | 左右 | 双方 (both parties) | 对称 (symmetry) |  two | 任何一方 (either party)`
   - shared by both sides: `both | half | opposit | side | split | symmetric | symmetry | two | 一方 | 不对称 (asymmetric)`
   - contexts: `the classic dip⟪ole⟫ antenna has … In a simple dipole,⟦ one⟧ side of the`, `An⟪aph⟫ase: … pull the sister chromatids apart towards⟦ opposite⟧ ends of the`, `it back in the⟪ middle⟫ where it … the airflow capacity of⟦ each⟧ nostril`, `Zone (DM⟪Z⟫) is … the future.⏎⟦South⟧ and North Kore`

   → fires: "one of a pair: one side, opposite ends, each of two", 0.85; attends: "the thing split in two (dip|ole, An|aph|ase, DMZ)", 0.55; writes: "both sides, halves, symmetry (两侧, 双方)", 0.85.

3. **Layer 11, global attention, − pole.**
   - gate·R (both poles): `不容 (allow no) |  immediate |  tightly |  closes | same×2 | 自然的 ‖ 向下 (downward) | 牢牢 (firmly) | 严 |  heavily | gether`
   - value·R: `独立 (independent) | 独立的 | 独立性 |  independent×4 |  independence×2 | 獨立 ‖ Independ×3 | 独立自主 |  separate×4 | 摆脱 (break free) | 独立思考 |  isolated | 独自 (alone)`
   - out·R: `紧密 (close-knit) | ximity | 密集 (dense) |  proximity |  close×6 | 重合 (coincide) ‖ 紧密结合 | 重叠 (overlap) | 凝聚 (cohere) | 密切 |  overlap |  tightly`
   - contexts: `or does man have⟪ Fre⟫ewill … Does God Elect or does man⟦ have⟧ Freewill`, `People need to develop⟪ free⟫ will so … People with a⟦ free⟧ will don't`, `a work of modern⟪ art⟫. The … can be seen today as part⟦ of⟧ a permanent collection`

   → fires: "words in 'free will' and 'part of' phrases (have, free, of)", 0.4; attends: "independence and free will (Freewill, free, 独立 (independent))", 0.7; writes: "closeness and overlap: close, proximity, 紧密", 0.8.

4. **Layer 19, global attention, − pole.**
   - gate·R (both poles): `即逝 | 委员 | 分之 | 途 | chon | 辰 | 室 |  axial ‖ 并不多 |  rect | zik | eve`
   - value·R: `fully | roid | 爵 | 源的 | 力和 | 力的 |  Qui×3 |  emplacement ‖ ambo | chini | apiers |  embar`
   - value·S: `感恩的心 (grateful heart) | 荣 | 智 | 力的 | 父爱 (fatherly love) | 母爱 |  Courage | 金玉 ‖  intelligence |  Rights×4 |  Lives | 法律效力 | 光荣 | Death`
   - out·R: ` segments×3 |  sections×3 |  groups×5 |  regions ‖  blocks×3 |  tiers |  sectors |  zones |  clusters |  panels |  layers |  modules`
   - contexts: `of the⟪ colors⟫ is noticeable … (or lack thereof) of⟦ the⟧ colors is noticeable`, `Keto Burn Advanced⟪ Weight⟫ Loss Pills … Keto Burn⟦ Advanced⟧ Weight Loss Pills`, `def⟪ speed⟫(self):⏎        return self._⟦parent⟧.speed()`, `def⟪ distance⟫(self, … ):⏎        return self.get_query_set⟦().⟧distance(`

   → fires: "the token before a property word recurs (the | colors, _parent | .speed)", 0.65; attends: "that word's earlier mention (colors, Weight, speed, distance)", 0.45; writes: "parts and groupings: segments, sections, tiers, groups", 0.85.
