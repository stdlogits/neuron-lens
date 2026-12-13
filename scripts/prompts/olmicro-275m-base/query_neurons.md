## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 2, + pole** (key at its own token; query at its own token).
   - key·S: ` doctoral |  namely | communic |  motivational |  moistur |  migr |  legendary |  oily`
   - key contexts: `…the signatures⟦ (⟧hand-written name`, `…away from any temptation⟦ (⟧as in women`, `…the timing⟦ (⟧probably just coinc`
   - query·S: `"))) | )] | ()))) | :)×2 | )v | )m | -) |  potion`
   - query·out·R: `apse×2 |  terminator | anches |  successors×2 |  taxpayers |  toll | éd ‖  Actors×3`
   - query contexts: `together buyers⟪ (⟫demanders) and sellers (suppliers)⟦ of⟧ particular goods and`, `observed after exposure to deposits⟪ (⟫25 g/m2)⟦ of⟧ a new`, `holder of common stock⟪ (⟫ordinary shares …  of preferred stock (preference shares)⟦ of⟧ a company.`

   → key: "an opening parenthesis mid-sentence (signatures (, timing ()", 0.85; query: "'of' after a parenthetical closes, reading the '(' that opened it", 0.85; writes: "unclear: fragments (apse, terminator, toll)", 0.1.

2. **Layer 3, + pole** (key mostly from the token 1 back; query at its own token).
   - key·S: ` entrances |  opened×7 |  Door×4 |  sealed×3 |  locked×4 ‖  unlocks×3 |  escapes |  chests`
   - key contexts: `What do doors⟦ typically⟧ symbolize?⏎⏎`, `163. The Locked Door⟦⏎⏎⟧It was Sunday`, `A Closed Door⟦⏎⏎⟧Available Now⏎`
   - query·S: ` Door×5 |  opened×4 |  entrances |  unlocks×4 ‖  escapes |  secret×5 |  sealed |  locked×2`
   - query·R: ` unlock×8 |  secrets×4 |  doors×4 ‖  locked×2 |  looph |  handc`
   - query·out·R: ` compartments |  doors |  Authentication×2 |  safely |  securely | keeper | /access×2 |  navigation`
   - query contexts: `systems are keypad locks⟪,⟫ card locks …  user has to enter a PIN code to⟦ open⟧ the door.`, `one very important door⟪,⟫ but others …  bombers.  This is the key which⟦ unlocks⟧ a very important`

   → key: "the token after a door or lock word (Locked Door, doors typically)", 0.85; query: "a later open or unlock verb, reading an earlier door or lock", 0.85; writes: "access and security: doors, authentication, securely", 0.55.

3. **Layer 6, − pole** (key mostly from the token 1 back; query at its own token).
   - key·S: ` resource×4 |  Materials×4 |  locations×2 |  locales×2 |  jurisdictions ‖  venues |  organizations`
   - key contexts: `…using 3 ingredients⟦ and⟧ 5 steps`, `…Here are some suggested organisations⟦ that⟧ offer expert advice`, `Pantheon, Part One: The Call Up"⏎⏎Featured Characters⟦:⏎⏎⟧Supporting Characters`
   - query·S: ` contradictory |  fail×3 |  agreeing×4 |  contradict |  CEOs`
   - query·out·R: ` Others×4 |  theirs×2 |  else |  andere×2 |  otra |  Another×3 ‖ ones |  yours |  elsewhere`
   - query contexts: `…Each league⟪ plays⟫ the⟦ other⟧ and a champion`, `each conflict, each side⟪ views⟫ (or at least portrays)⟦ the⟧ other side as`, `…the perceptions each side⟪ has⟫ of⟦ the⟧ other.⏎⏎Among`

   → key: "the word after a plural noun (ingredients and, organisations that)", 0.45; query: "'the other' after 'each side …', reading the verb after 'each X'", 0.8; writes: "other, others, another (andere, otra)", 0.85.

4. **Layer 8, − pole** (key at its own token; query at its own token).
   - key·S: ` Determin×4 |  strengths |  Evalu |  Compar×2 | +", ‖  Calcul |  EDUC×2`
   - key·out·R: ` line×14 |  purchase ‖  Product×4 |  sale | isi |  buyers |  analysts |  retailers`
   - key contexts: `Just what was wrong with him, wasn't his sense of⟦ crisis⟧ a bit too`, `Wiseman milk price warning as⟦ costs⟧ soar⏎⏎Click`, `Protocol Online logo⏎⟦Top⟧ : Forum Archives`
   - query·out·R: ` application×11 |  app×9 |  apps ‖  apply |  applied |  appl`
   - query contexts: `User: Design an⟪ app⟫ that provides … itations.⏎⏎2. Mindfulness practices:⟦ The⟧ app provides a`, `plan for a wellness⟪ center⟫ that includes …  and 1 email newsletter per week.⟦ The⟧ content should be`, `promoting a mental health⟪ app⟫ that has … , Twitter, Instagram, and LinkedIn.⟦ The⟧ content should be`

   → key: "assorted nouns (crisis, costs); reads lean to evaluating products", 0.3; query: "'The' opening a sentence, reading a product named earlier (app, center)", 0.75; writes: "app, application: the earlier-named product again", 0.85.
