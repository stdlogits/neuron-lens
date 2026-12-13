## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 4, + pole** (key at its own token; query at its own token).
   - key contexts: `…treat his lack of character as an actual flaw he'll⟦ (⟧hopefully) grow`, `…of National Chung Hsing University’s⟦ (⟧NCHU`, `Michael Hobbs's⟦ (⟧michaelh`
   - query·S: `!") | .*) | ;) |  ...)×4 | :) | .')×2`
   - query·out·R: ` atleast |  own |  utilizing×3 |  respective | ' |  ability |  high ‖  alot |  compliment |  plethora`
   - query contexts: `…Shehrina’s⟪ (⟫Maria Wasti⟦)⟧ life takes a`, `…in Sapphire's⟪ (⟫Fairuza Balk⟦)⟧ speech about the`, `…FedEx Corporation's⟪ (⟫NYSE:FDX⟦)⟧ recent earnings presentations`

   → key: "'(' just after a possessive or subject (Hobbs's (, he'll ()", 0.75; query: "the ')' closing that aside, reading its '(' (Shehrina's (Maria Wasti))", 0.9; writes: "mixed: own, respective, and informal atleast, alot, utilizing", 0.4.

2. **Layer 10, + pole** (key mostly from the token 2 back; query at its own token).
   - key·R: ` underwater |  swim×2 |  swimming |  drowned×3 |  water×3 | 水`
   - key contexts: `The Sea:⟦ In⟧ Time⏎⏎⏎`, `The Sea:⟦ Expl⟧oring Our Blue`, `Swim sighting⟦ in⟧ open water swimming`
   - query·R: ` underwater |  swim×2 |  swimming |  climbing×2 |  drowned×3 |  water×2`
   - query·out·R: ` defs | emachine | asics | -comments | .native | byn`
   - query contexts: `…walking on water and⟪ say⟫ it's because you can't⟦ swim⟧.⏎⏎⏎⏎Be wise`, `…like the ocean.⟪ You⟫ can⟦ swim⟧ in both but`, `⏎⏎Michael Phelps⏎⟪In⟫ 200 …  Michael Phelps has not only plunged into the⟦ water⟧, but into`

   → key: "two tokens past a sea or swim word (The Sea: In)", 0.7; query: "later water words (swim, currents, water), reading back the earlier topic", 0.8; writes: "unclear: fragments (defs, emachine, asics)", 0.15.

3. **Layer 20, − pole** (key at its own token; query at its own token).
   - key·out·R: ` mourn×2 |  grief |  grieving |  bere×3 |  condolences |  preparation |  funeral`
   - key contexts: `…to elect a clear winner in Thursday’s national⟦ election⟧ appeared to be`, `The Great American⟦ Eclipse⟧ – critical thinking`, `…My dad's⟦ funeral⟧ was on a`
   - query·R: `lesc |  latest×2 | AVA | oj |  Abrams | @email | ablo |  azure`
   - query·out·R: ` entries×3 |  slides×7 |  entry×4 |  speech×3 |  speaker×2 ‖  audience |  lecture |  diary`
   - query contexts: `user⏎Write a⟪ diary⟫ entry in …  apply in their everyday life. Make your⟦ diary⟧ entry engaging and`, `user⏎Write a⟪ diary⟫ entry reflecting …  of personal growth.<|im_end|>⏎<|im_start|>assistant⟦⏎⟧Dear Diary,⏎⏎`, `⏎Write a persuasive⟪ speech⟫ advocating for …  your speech more engaging and convincing. Your⟦ speech⟧ should be no`

   → key: "an event noun (election, Eclipse, funeral)", 0.5; query: "the reply's start or 'Your diary', reading the user's 'Write a diary'", 0.8; writes: "the requested piece's parts: entry, slides, speech, speaker, audience", 0.8.

4. **Layer 22, + pole** (key at its own token; query at its own token).
   - key·R: ` three×4 |  Hacker |  third×3 |  fourth×2 |  slim`
   - key·out·R: ` other×12 |  another×4`
   - key contexts: `…He placed a⟦ hand⟧ against the door`, `…He said (with one⟦ hand⟧ on his hip`, `…caught with one⟦ hand⟧ in the nuclear`
   - query·R: ` four×3 |  two×2 |  a |  five |  three×2 |  hands |  an |  one`
   - query·out·R: ` other×11 |  another×4`
   - query contexts: `…He said (with one⟪ hand⟫ on his hip⟦ and⟧ the other extended`, `avender glared and put one⟪ hand⟫ on her hip and⟦ the⟧ other on her`, `…Mars globe in one⟪ hand⟫ and pointing …  2020's planned landing spot with⟦ the⟧ other hand.`

   → key: "'hand' after one or a (with one hand on his hip)", 0.8; query: "after 'one hand …', just before 'the other' (hip and | the)", 0.85; writes: "other, another: the second of a pair (the other hand)", 0.9.
