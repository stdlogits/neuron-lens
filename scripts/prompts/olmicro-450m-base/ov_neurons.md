## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 2, Gated DeltaNet, − pole.**
   - gate·S (both poles): ` Higher×3 | _additional |  varied | 大 (big) |  slower |  bigger |  expands×4 ‖  older |  expansion |  SUMMARY |  extensive | rates |  broad`
   - value·S: ` partly |  scheduled | potential×3 | ред |  slightly |  partially |  sem | .correct ‖  Cons×2 | .symmetric |  CIS |  Quart |  consistent`
   - out·R: ` millions×2 |  thousands×2 |  billions |  ever |  forever |  countless |  never ‖  vast |  literally |  truly |  worldwide |  hundreds |  everything`
   - contexts: `will protect you 100⟪0⟫s⟦ of⟧ dollars, and`, `POSSIBLE MILL⟪IONS⟫⟦ OF⟧ TIMES LARGER`, `could be valued today in the quadr⟪illions⟫⟦ of⟧ US dollars.`, `you can records hours of movies or 100⟪0⟫'s⟦ of⟧ songs on a`

   → fires: "'of' after a huge round number (1000s | of, MILLIONS | OF)", 0.85; attends: "the number's last piece (100|0s, MILL|IONS, quadr|illions)", 0.55; writes: "vast numbers (millions, thousands, billions, countless)", 0.7.

2. **Layer 4, global attention, − pole.**
   - gate·S (both poles): ` argparse |  }␍⏎␍⏎×2 | —you |  plaintiff |  MyApp | }⏎⏎⏎⏎ |  };⏎⏎×2 ‖ }⏎⏎⏎ |  }⏎⏎ |  coalition |  mech |  Alice×2`
   - value·S: ` plunge | relude | skin |  Landing×2 | hift |  palace |  brunch | headline ‖ shed |  fiscal |  coin |  ignition |  mild`
   - out·R: ` postings |  professional×2 | oeff |  prolific |  hobby |  latex |  repositories ‖  publications | -prof | Keeper |  profession×2`
   - contexts: `try:⏎⟪   ⟫ data = json.load(urllib.urlopen(URL))⏎⟦ ⟧ except Exception as`, `try:⏎⟪       ⟫ testLoader … (test_case_name))⏎        driver.quit()⏎⟦   ⟧ finally:`, `try:⏎⟪       ⟫ parser.parse …  """)⏎        results = parser.finish()⏎⟦   ⟧ except:`, `try:⏎⟪       ⟫ main()⏎⟦   ⟧ except:`

   → fires: "the indent before 'except' or 'finally' in Python", 0.85; attends: "the first indent inside the matching 'try:'", 0.7; writes: "unclear: unrelated words (postings, professional, hobby)", 0.1.

3. **Layer 13, Gated DeltaNet, + pole.**
   - gate·R (both poles): ` Jr×3 |  etc | too×2 |  ..., |  aka |  respectively |  which ‖  LLC |  namely |  who | we |  please`
   - value·R: ` Inc×4 |  Jr×2 |  LLC |  Incorporated |  thousand |  Ltd×2 ‖  Sr |  million×2 |  Corp |  Sons |  hundred`
   - value·S: ` Calif | .Free×2 |  Von |  Florida×2 |  Wisconsin | Favorite | Real×3 ‖  ZIP |  Vacation | REL |  Tampa | Wizard`
   - out·R: ` Inc×9 |  LLC | 000 |  Ltd×4 |  Incorporated ‖  Jr×2 |  LLP |  Sr |  Corp | 500`
   - shared by both sides: `corp | corporation | gmbh | inc | incorporat | jr | llc | llp | ltd | pty`
   - contexts: `Copyright 2009-2015 Glencoe⟪ Software⟫⟦,⟧ Inc. All`, `Copyright (C) 2014, Dig⟪ium⟫⟦,⟧ Inc.`, `© 2015 Pix⟪ologic⟫⟦,⟧ Inc.`, `IBM Corp., Management Systems Design⟪ers⟫⟦,⟧ Science Applications International`

   → fires: "the comma after a company's name, before 'Inc.' or the next company", 0.85; attends: "the name's last word (Glencoe Software, Pix|ologic, Designers), calling for Inc", 0.75; writes: "Inc, LLC, Ltd: the company suffix as the next word", 0.9.

4. **Layer 14, global attention, − pole.**
   - gate·R (both poles): `.P×2 | .F | .S | .M | .L | .A | .B | .T ‖ .H | .N | .R | .G | .C`
   - value·R: `)⏎×2 | ):⏎ | ): | );⏎ | ), | ).⏎ | )⏎⏎×2 ‖ ); | atte | ). | )?⏎ | ),⏎`
   - value·S: ` paradise |  paranoia |  joked |  vibe | (phi |  ideology | (todo | (relative ‖  erotica |  combo |  lite | (mu | (message`
   - out·R: `.indent | .Constants | .Attribute | .controls | .required | .Bitmap | .ReadOnly | .Execution ‖ .Fetch | .Formatter | .Validate | .Currency | .Comparator`
   - shared by both sides: `local | tile`
   - contexts: `TestConfigData(unittest⟪.TestCase⟫):⏎    … .assertEqual(conf.get([]), conf)⏎       ⟦ self⟧.assertFalse(conf.get`, `CppDerivedTest(unittest⟪.TestCase⟫):⏎    … Hi")⏎        s.setObjectName(s)⏎       ⟦ self⟧.assertEqual(s.object`, `class TestCase(unittest⟪.TestCase⟫):⏎⏎    … ,2,3,4)⏎           ⟦ self⟧.assertEqual(s['`, `UnicodeCSVReader(unittest⟪.TestCase⟫):⏎    … ', 'b', 'c'])⏎           ⟦ self⟧.assertEqual(next(reader`

   → fires: "'self' opening an assertion in a Python unittest (self | .assertEqual)", 0.85; attends: "'unittest.TestCase' in its class line, before '):'", 0.75; writes: "a dotted attribute to follow (.Constants, .Attribute, .Validate), not the .assert that comes", 0.45.
