You are describing MLP neurons of OLMo 3 7B Instruct, a post-trained model (32 layers, 11,008 neurons each), from evidence cards. The activation is `silu(gate)·up`, and the chat slice holds chat transcripts in the model's own template: a turn opens with `<|im_start|>user` or `<|im_start|>assistant` and closes with `<|im_end|>`, and a firing on those markers is a firing at a turn's edge.

## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 4, − pole.**
   - in·S: ` celui |  Yours | paced | 693 | compareTo |  Thirty×2 |  nond | inherit ‖  전 |  theirs | Contr | .Many |  accr |  Hers | ScrollBar`
   - out·R: `– | ; |  among |  merely |  while | : |  along |  thereby ‖  encompass |  varied |  under |  well |  comprising`
   - in·R agrees on: `hers | their`
   - fires at 1.7e-04 of positions; code 0.2×
   - contexts: `separate her own thoughts from⟦ theirs⟧. She struggled`, `Flying from my heart to⟦ yours⟧.`, `Your Opinions Are Just As Important as⟦ Mine⟧.`, `"my console is better than⟦ yours⟧" news,`

   → fires: "possessive pronouns standing alone (theirs, yours, mine)", 0.9; writes: "unclear: connectives and punctuation (–, ;, among, while)", 0.2.
   The input read holds the theme among noise (Yours, theirs, Hers, celui), and the contexts make it plain; this early the write read says little.

2. **Layer 15, + pole.**
   - in·R: ` unrelated |  mismatch | wrong×2 |  originally |  nomin |  fora |  only | ett ‖ notin | ovich | orig |  expecting |  despite |  Relevant`
   - out·R: ` despite×3 |  regardless×3 |  unrelated |  spite ‖  yet |  irrespective |  but |  actual×4 |  anyway |  although |  nevertheless×2`
   - shared by both sides: `actual | bell | despit | distant | expect | indirect | only | ostensib | ovich | unrelat`
   - fires at 1.1e-04 of positions; zh 0.44×, code 0.45×, chat 0.4×
   - contexts: `giving tests written in English⟦ to⟧ students who just`, `process a file for SPARC⏎      ⟦ processors⟧ on an Intel`, `drop 500ci of Cadillac mill⟦ into⟧ a 4`, `Even though the page is now considered the Mentions page⟦,⟧ some Twitterers`

   → fires: "where something meets what it doesn't fit (tests in English given to students, SPARC files processed on Intel, 'even though …,')", 0.55; writes: "concession (despite, regardless, irrespective, nevertheless)", 0.85.
   The marked tokens are function words; the input read names the situation around them, a mismatch, and the write the concession that tends to follow one.

3. **Layer 15, + pole.**
   - in·R: `eer |  música | erson | otts | hit |  mand |  straightforward |  snag ‖ Anyway | mond | 020 | ohana |  Magnet |  situations`
   - out·R: ` transition×3 |  peculiar |  actively |  hmm |  confusion |  Pom ‖  somehow |  gospel | otts | ensa |  mention×2 | 具 |  fascinated`
   - shared by both sides: `anyway | focus | ison | nom | otts | snag | straightforward | tupl`
   - fires at 4.5e-04 of positions; dclm 0.24×, zh 0.072×, chat 5.5×
   - contexts: `rates of amphibians and reptiles in tropical rainforests⟦?⟧<|im_end|>⏎<|im_start|>`, `impact the overall satisfaction of the viewing experience⟦?⟧<|im_end|>⏎<|im_start|>`, `what it takes to effectively prepare for negotiation success⟦?⟧ An understanding of`, `the new updates that have been made to a project's scope⟦.⟧ In the email`

   → fires: "the '?' or '.' that ends a user's request, just before the turn closes", 0.75; writes: "unclear: turns in discourse (transition, hmm, anyway, somehow)", 0.3.
   The chat slice (5.5×) and two contexts ending at `<|im_end|>` place it at the end of a request. Neither read names that, so the firing label rests on the contexts.

4. **Layer 27, + pole.**
   - in·R: ` decoding×9 |  unpack×2 |  decipher |  unravel ‖  decom |  decoder |  unr |  decrypt×2 |  decryption |  parsing |  reconstruct | 解`
   - out·R: ` dec×8 | 解×2 |  decoding×4 ‖  de×2 |  deco |  decay |  decimals×2 |  déc |  decoder |  decryption |  decom`
   - shared by both sides: `decipher | decod | decoder | decom | decomposition | decrypt | decryption | unp | unr | 解`
   - write shape: peaked, a next-word predictor
   - fires at 1.9e-04 of positions; zh 0.2×, code 2.1×
   - contexts: `If the message is⟦ not⟧ decoded in time`, `we spent weeks trying⟦ to⟧ decode the arcane`, `hidden clues that the detective⟦ must⟧ uncover in order`, `She had spent years studying them, trying⟦ to⟧ unravel their secrets`

   → fires: "just before a verb of decoding or uncovering (trying to decode, must uncover)", 0.9; writes: "decode and decipher as the next word (decoding, decrypt, 解)", 0.95.
   Late, both reads name the word about to come, and the marked token is the one before it.

5. **Layer 27, − pole.**
   - in·R: ` much×5 |  far×2 |  many×5 | 么 ‖  viel | -called |  soon | ya | ъ | ftware | cribed | aks | 운 |  vast |  follows`
   - out·R: ` enough×3 | eki | ihn | ovsky | 。「 |  anonym |  Bez ‖ UGHT | asan |  so |  sufficient | ож | plits |  more×2`
   - write shape: peaked, its bottom tokens may be the next word it suppresses
   - fires at 2.4e-04 of positions; zh 0.37×, code 0.092×
   - contexts: `no legal basis for anything⟦ that⟧ drastic.`, `and listening. Its just⟦ that⟧ complicated.`, `instead of snarling up Heathrow⟦ so⟧ badly that travellers`, `With cats⟦ that⟧ ranged in size`

   → fires: "'that' or 'so' as a degree word before an adjective (that drastic, that complicated, so badly)", 0.75; writes: "'enough' and 'sufficient', among noise", 0.35.
   The input read names degree (much, far, many), and three of the contexts agree; one ('cats that ranged') is a relative 'that'. The write's theme is thin, so its confidence stays low.
