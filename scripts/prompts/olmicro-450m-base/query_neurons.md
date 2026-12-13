## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 1, + pole** (key mostly from the token 1 back; query at its own token).
   - key·S: ` Trent |  Lexington |  Monica | nesday |  Patricia | anganese |  Benton | orgetown ‖  Kendrick`
   - key contexts: `Tue⟦,⟧ 21 Sep`, `Horoscope for Tuesday⟦,⟧ July 5`, `Wednesday⟦,⟧ 29 August`
   - query·out·R: `tempt | finalize | tie |  veto |  Jahres |  endif | seek | anine`
   - query contexts: `Wednesday⟪,⟫ June  …  it seem like a light-hearted comedy.⏎⏎⟦3⟧. Design a`, `Thursday⟪,⟫ October  … , so don't ask that either.⏎⏎⟦3⟧) This week`, `Monday⟪,⟫ January  …  the mostly Latino crowd with Aqua Net.⏎⏎⟦2⟧. With a`

   → key: "the comma after a weekday in a date (Tue, Wednesday,)", 0.85; query: "list numbers (2., 3.) later in the post, reading the date's comma", 0.65; writes: "unclear: fragments (tempt, finalize, veto)", 0.1.

2. **Layer 5, + pole** (key mostly from the token 1 back; query at its own token).
   - key·R: ` which×3 | —which | ية |  next |  finale | ..., |  findings ‖  котор`
   - key·out·R: ` containing×7 |  contents×3 |  its×4 |  titled ‖  incomplete |  consisting×2 |  featuring`
   - key contexts: `…goes on to the second level⟦,⟧ where the descriptor`, `…all of this did inspired today's post⟦,⟧ which I will`, `…Here I'm getting ready for my exhibition⟦ at⟧ Metro Pictures.`
   - query·S: `(which×4 | —which |  assertions | whose×2 | ACHI`
   - query·out·R: ` venue×2 |  involving |  location |  locale |  attended |  titled |  occasion |  located×2 ‖  postponed`
   - query contexts: `…married in the church⟪,⟫⟦ which⟧ was built in`, `…When the court reaches its verdict⟪,⟫⟦ which⟧ could take weeks`, `…prominent in the music video⟪ for⟫ the song,⟦ which⟧ debuted on Idol`

   → key: "the comma before which or where (post, which; level, where)", 0.6; query: "'which' opening a relative clause, reading the comma or noun before", 0.8; writes: "what the clause adds: located, venue, titled, containing", 0.6.

3. **Layer 8, − pole** (key at its own token; query at its own token).
   - key·S: ` dashboard |  collage |  whales | etection | (tab |  tallest |  wildcard |  chimney`
   - key contexts: `Create a Python program that checks whether a given list is a⟦ palindrome⟧ or not.⏎⏎`, `…Create a Scala function that checks if a number is a⟦ palindrome⟧ or not.⏎⏎`
   - query·out·R: ` parenting×11 |  parental |  child×3 ‖  nanny |  nursery |  fathers |  husband |  families×2 |  grandparents | amilies`
   - query contexts: `…If your⟪ child⟫'s teeth …  if he's younger than three. If⟦ your⟧ child is between`, `…After your⟪ child⟫ is diagnosed … nea, you will have a discussion with⟦ your⟧ sleep specialist about`, `How to Treat a⟪ Dog⟫'s Bl … , it is important to seek help from⟦ your⟧ dog’s vet`

   → key: "'palindrome' in coding prompts; reads scattered", 0.4; query: "'your' in advice text, reading the earlier child or pet (your child)", 0.8; writes: "parenting and family: child, nanny, nursery", 0.85.

4. **Layer 11, + pole** (key mostly from the token 1 back; query at its own token).
   - key·S: ` MORE×5 |  Better×4 |  stricter |  更×2 ‖  Less×3 | LEM | Higher×2 |  worse×2`
   - key·R: ` than×7 |  compared×4 ‖  niż | comp |  => |  -->×2 |  comparison`
   - key contexts: `…raise Exception('Board size cannot be less⟦ then⟧ 8.')⏎⏎`, `…The treatment is descriptive rather⟦ then⟧ mathematical, and`, `…He had no special talent other⟦ then⟧ looking good and`
   - query·S: ` More×6 |  stricter |  Less×5 |  worse×2 |  Better×4`
   - query·out·R: ` then×8 |  than×7 | ，则 ‖  dann | 然 | 则 |  maka |  alors`
   - query contexts: `your presentations for less⟪ then⟫ $50 …  a couple of short bullet points (not⟦ more⟧ than four)`, `less⟪ then⟫ 900 km and our record breaker Aja counted⟦ more⟧ then 10`

   → key: "'then' written for 'than' after comparatives (rather then, less then)", 0.9; query: "a later comparative (more), reading the earlier 'then'", 0.85; writes: "then and than, across languages (dann, alors)", 0.85.
