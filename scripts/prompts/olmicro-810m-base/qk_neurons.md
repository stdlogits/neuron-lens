## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 1, − pole** (key mostly from the token 2 back; query at its own token).
   - key·S: `aty |  Cassidy |  Dillon | odigo | damage | oti |  suk | noise`
   - key contexts: `June 28, 2009⏎⏎Boeuf of⟦ the⟧ Week⏎⏎Well`, `…the Southern Athletic Association Pitcher of⟦ the⟧ Year and a`, `…Scott Lauber of⟦ the⟧ Boston Herald tweets`
   - query·R: `ty |  decades |  Years×2 | QRSTUVWXYZ |  helm |  Phase×2`
   - query·out·R: ` abl |  scared |  hell |  fuck |  god×2 | ´s |  clashes |  who`
   - query contexts: `…1. Employee of⟪ the⟫⟦ Month⟧⏎- Each`, `from May, 2016⏎⏎Diatom of⟪ the⟫⟦ month⟧ – May`, `…After quilting a lot of Quilt Block of⟪ the⟫⟦ Month⟧ Samplers this`

   → key: "'the' in 'X of the …' titles (Pitcher of the Year)", 0.8; query: "Month or Year closing 'X of the', reading that 'the'", 0.85; writes: "unclear: fragments (scared, hell, god)", 0.15.

2. **Layer 5, − pole** (key at its own token; query at its own token).
   - key·S: ` douche |  disastrous |  horrified | -ish |  cruiser |  careful |  wildly |  quick`
   - key·out·R: ` gradually×2 |  progressively |  until×3 |  steadily |  progresses×2 |  indefinitely |  increasingly ‖  slowly`
   - key contexts: `…CoinDesk is a media outlet that strives for the highest⟦ journalistic⟧ requirements and ab`, `…Connecting to %s⏎⏎%d⟦ bloggers⟧ like this:`
   - query·out·R: ` farewell |  final×4 |  wiped |  survivors |  cleanup |  reset×4 |  endings |  goodbye`
   - query contexts: `f.write("Info about this package")⏎       ⟪ finally⟫:⏎⟦           ⟧ f.close()⏎⏎`, `…try:⏎        yield td⏎   ⟪ finally⟫:⏎⟦       ⟧ shutil.rmtree(td`

   → key: "unclear: boilerplate and adjectives (journalistic, bloggers)", 0.2; query: "the indented line after 'finally:', reading 'finally'", 0.85; writes: "endings and cleanup: final, reset, cleanup, goodbye", 0.8.

3. **Layer 6, + pole** (key mostly from the token 1 back; query at its own token).
   - key·S: `which×6 |  whereby | —which | who×4 ‖  Whereas×2 |  whose×2 |  whom`
   - key contexts: `…Hypertext Transfer Protocol Secure (HTTP) which is⟦ a⟧ secure communication on`, `…There is wisdom in experience -  which is⟦ why⟧ I never take`, `…Anthony Ross was born on the , which was a⟦ Tuesday⟧. Anthony Ross`
   - query·S: `which×6 |  whereby | —which | who×4 ‖  Whereas×2 | Although×3 |  whom`
   - query·out·R: ` which |  according |  amidst |  aka |  regarding |  whose |  depending |  such`
   - query contexts: `, which is an⟪ affordable⟫ area. …  St. Paul's Rondo neighborhood,⟦ which⟧ is an affordable`, `or an inspiration which⟪ others⟫ should be …  the target readers with a sense of insight⟦ which⟧ you acquired from`

   → key: "the word after 'which is' or 'which was' (which is why)", 0.7; query: "a later 'which', reading what followed the previous 'which'", 0.8; writes: "relative and linking words: which, whose, regarding", 0.6.

4. **Layer 12, + pole** (key at its own token; query at its own token).
   - key·S: ` 分 |  additive×2 |  denotes |  Associated×2 |  considerations |  biodiversity |  radiation ‖  manifestations`
   - key contexts: `…approach to development⟦,⟧ operation, and`, `escape into the world of working adults from which they have been⟦,⟧ until this point`, `…as if all human desires are reducible⟦,⟧ in principle,`
   - query·S: `\', | {}, | :], | ...", | ]; | ;, | #, | ;',`
   - query·out·R: ` to |  into×3 |  said×3 |  say×4 |  itself |  about |  onto`
   - query contexts: `as if all human desires are reducible⟪,⟫ in principle⟦,⟧ to the desire`, `…spend much⟪,⟫ much⟦,⟧ more time together`, `…breaking a cardinal rule – never⟪,⟫ ever⟦,⟧ split one’s`

   → key: "a comma opening an aside mid-clause (reducible, in principle)", 0.75; query: "the comma closing the aside, reading the comma that opened it", 0.85; writes: "the clause resuming after the aside: to, into, say", 0.5.
