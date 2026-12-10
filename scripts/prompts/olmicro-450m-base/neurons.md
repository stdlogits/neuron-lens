## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 1, − pole.**
   - in·S: ` TOUR×9 |  stint |  contractual ‖  Career×4 |  reunited |  appearances |  ventures |  unsuccessfully |  tenure`
   - out·R: ` debut |  later |  comeback |  hiatus |  reun | ).[ |  reunited |  thereafter ‖  singer |  fame | .wikipedia |  maiden |  reunion |  singles`
   - shared by both sides: `appearanc | career | collaboration | comeback | début | reunion | reunit | solo | tour`
   - contexts: `the band also completed an extensive UK and Europe headline⟦ tour⟧.`, `As Coalesce prepares for its longest⟦ tour⟧ since 200`, `After a lengthy⟦ tour⟧ in support of`, `who quit the group following their European⟦ tour⟧. Candidates must`

   → fires: "a band's concert tour (a headline | tour, its longest | tour, a lengthy | tour)", 0.9; writes: "turns in a music career (debut, comeback, hiatus, reunion)", 0.85.

2. **Layer 4, + pole.**
   - in·S: ` Essays |  Cairo |  york |  Mahm | __':⏎ |  Lahore |  london |  Jakarta ‖  bookstore |  Kyoto |  NY | ;i | "% |  ): |  Bah |  Paris×2`
   - out·R: ` elsewhere | .ix | iter |  formerly | essential |  invaded |  burned | ertext ‖ .us | [last | lust | .gl | eria | isser`
   - shared by both sides: `pp`
   - contexts: `Washington, DC⟦:⟧ Association of American`, `Poetry New Zealand Yearbook, 4. Auckland⟦:⟧ Massey University`, `of the Printed Graphic Work. Munich⟦:⟧ Edition Schell`, `with special reference to education. Chicago⟦:⟧ The University of`

   → fires: "the colon after the publisher's city in a reference (Munich: | Edition Schell, Chicago: | The University of)", 0.85; writes: "unclear: fragments", 0.1.

3. **Layer 7, − pole.**
   - in·S: `',[' | 	for×2 | ,[' |  citizenship | ('-', | (fb |  bones | .des ‖ (bytes | (':', | [:,:, |  (?, | ['__`
   - out·R: ` example×11 |  for×4 | 例如 (for example) |  exemple×2 ‖  instance | 例 (example) |  e |  such |  exemp |  especially`
   - shared by both sides: `for`
   - contexts: `On a guitar,⟦ for⟧ example, lightly`, `In Yugoslavia,⟦ for⟧ example, the`, `In winter,⟦ for⟧ instance, many`, `In the field of search engine optimization,⟦ for⟧ example, a`

   → fires: "'for' in 'for example' or 'for instance', after the case it introduces (In winter, | for instance)", 0.9; writes: "example, instance: the next word (例如, exemple)", 0.9.

4. **Layer 10, − pole.**
   - in·R: ` shops |  hospitals×2 |  museums×3 |  clinics×2 |  laboratories |  bookstore |  libraries×2 |  dispensaries ‖  kitchens |  warehouses |  stores |  supermarkets |  restaurants |  prisons`
   - out·R: ` hospitals×3 |  laboratories |  museums×2 |  libraries |  shops |  prisons |  stores ‖  shelters |  labs |  supermarkets×2 |  offices |  clinics |  cafes`
   - shared by both sides: `bookstor | caf | cafe | casino | clinic | grocery | hospital | hotel | jail | kitchen`
   - contexts: `visiting the⟦ local⟧ animal shelter,`, `a visit to a⟦ local⟧ market to shop`, `had to visit the⟦ local⟧ Social Security office`, `wing of his⟦ local⟧ hospital, and`

   → fires: "'local' before a place in town (the local | animal shelter, a local | market, his local | hospital)", 0.9; writes: "places and institutions: the next word (hospitals, museums, shelters, shops)", 0.85.

5. **Layer 13, + pole.**
   - in·R: ` zero×8 |  nonexistent |  negligible |  insignificant | none×2 |  nil ‖  <$ |  prohib |  moot |  nothing×3 | 不存在 (does not exist) |  insign |  vanished |  nada`
   - out·R: ` non×9 | umped ‖ umm | anness | üm | fts | итель | cer`
   - shared by both sides: `nil | noth`
   - contexts: `near misses would be⟦ almost⟧ nonexistent.`, `ranges from widespread to⟦ almost⟧ ubiquitous.`, `if you go over $600k it's⟦ almost⟧ ZERO in the`, `its direct military impact on 15 September1916 was⟦ almost⟧ negligible,`

   → fires: "'almost' before an extreme, mostly none (almost | nonexistent, almost | ZERO, almost | negligible)", 0.85; writes: "'non' as in nonexistent, with nothing and nil, among fragments", 0.5.
