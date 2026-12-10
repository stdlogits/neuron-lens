## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 2, Gated DeltaNet, + pole.**
   - gate·S (both poles): `({" | ("(% | <Image | [:, |  %{ | ({' |  "( | _(" ‖  "... | <const | <char | <double | (_, | ("<`
   - value·S: `}_ | }\×2 | }px | }}} | ](⏎ | ()} | }}×2 ‖ }s | ']} |  Cruiser |  collo | }".`
   - out·R: `}×2 | }} | ]} | 】 | }( | }[ | ]×2 | }] ‖ ]] | }. | }-> | 』 | }, | }-`
   - shared by both sides: `)} | ] | ]] | ]} | }( | }- | }. | }\ | }_ | }}`
   - contexts: `run_str='${CC}⟪ ${⟫ARCH_ST⟦:⟧ARCH} ${`, `template_*.txt; do cp $f foo⟪_${⟫f⟦#⟧template_};`, `bound $2^{2⟪^{⟫(\log_2 3⟦)n⟧(\log_`, `alpha}}{1+e⟪^{⟫-(t4+t6⟦)/⟧\alpha}`

   → fires: "inside a ${…} or ^{…} group (shell variables, LaTeX exponents), read back to its opening ${ or ^{", 0.8; writes: "closing braces and brackets (}, }}, ]})", 0.8.

2. **Layer 9, global attention, + pole.**
   - gate·S (both poles): ` tonight×3 |  anytime |  Tuesday |  ping | 228 | Instead×2 |  total×2 ‖  TU |  Netanyahu |  kickoff |  couldn |  today`
   - value·S: ` camp×2 | Camb×2 | .ro | ultip |  multiplying |  Movement ‖ ICIAL | mj | .skin |  Colbert | /blue`
   - out·R: ` every×5 |  everytime |  ever |  increasingly |  whenever×2 |  regularly×2 |  everyday |  frequent×2 ‖  constantly |  routinely |  always |  occasional |  consistently | 每 (every)`
   - shared by both sides: `anytim | constant | whenever`
   - contexts: `at least 5⟪ tweets⟫ discussing the …  topic.⏎⏎Assistant: 1/5⟦:⟧ Did you know`, `- Create a bul⟪leted⟫ list of …  methods to improve mental health.⏎⏎Assistant:⟦ •⟧ Regular exercise`, `at least 7⟪ items⟫ on the …  ideas of each section.⏎⏎Assistant: ⟦1⟧. Practice mindfulness`, `User: Create a⟪ chart⟫ comparing and …  ------------- | ------------ | ------------ | -----------------⟦ |⏎⟧| Hand-held`

   → fires: "the first item of an answer laid out as asked, read back to the format asked for (5 tweets | 1/5:, a bulleted list | •, 7 items | 1.)", 0.75; writes: "how often: every, whenever, regularly, always", 0.6.

3. **Layer 14, global attention, − pole.**
   - gate·R (both poles): `oire | mere |  other×6 | ffe |  downstream |  softer ‖ и |  oppos |  poorer |  reverse | ше |  complimentary`
   - value·R: `ahead×4 | onia | eft | fram×2 | en | 'id |  unb ‖ atel | se | velt | unn | icity`
   - value·S: `Before×5 |  predecessors×2 |  Intel×2 | _prefix ‖  Tre×2 |  prefetch |  Mao | Pref×2 |  primary×2 |  pre`
   - out·R: ` afterward×3 |  after×7 |  post×5 ‖  aft | 后 (after) |  thereafter |  aftermath |  secondary |  later`
   - shared by both sides: `downstream`
   - contexts: `，⟪前⟫者為事務之廣⟦，⟧後者意`, `'name', 'task_id', '⟪pre⟫bound_ports',⟦ '⟧bindings', '`, `self.decode⟪_pre⟫_ids = …           dtype=tf.int64)⏎      self⟦.decode⟧_post_ids =`, `How to: Add and Remove⟪ Prefix⟫es⟦ and⟧ Suffixes`

   → fires: "just before the counterpart of an earlier pre-, Prefix or 前 (the former), read back to it (Prefixes | and Suffixes, decode_pre_ids … self|.decode_post_ids, 前者 … | ，後者)", 0.8; writes: "after, post, afterward: the counterpart as the next word (后)", 0.8.

4. **Layer 16, Gated DeltaNet, − pole.**
   - gate·R (both poles): ` Russian×5 |  Soviet |  Russia×2 |  Moscow |  Ukraine |  Ukrainian |  USSR ‖  Kiev | akov |  Sergei |  Dmit |  Kazakhstan |  Vladimir`
   - value·R: ` ki×2 |  Lucas |  abs |  Hicks×2 | ullen | grave | æk |  absorption ‖  mote |  fraternity | ecast | .getContent | arend`
   - value·S: ` California×3 |  Adelaide | Furthermore×3 |  onwards | _combo ‖  posting |  semua |  twelve |  secara |  Similarly`
   - out·R: ` Russian×5 |  Moscow |  Russia×2 |  Sergei |  Putin |  Dmitry ‖  Kremlin |  Soviet |  Mikhail |  Sergey |  Dmit |  Vladimir`
   - shared by both sides: `akov | alek | azerbaijan | belaru | bolshevik | bori | chern | crimea | dmit | dmitry`
   - contexts: `(2003), “Interpretatsi⟪ia⟫ tab⟦lich⟧nogo op`, `carbon prostheses and an iron will.⏎⏎Serge⟪y⟫⟦ Aleks⟧androv,`, `According to SVR (Foreign Intelligence Service) Colonel⟪ Yuri⟫ Perf⟦ily⟧ev, who`, `Current status:⏎⏎Igor Litvinov (I⟪gor⟫⟦ Vlad⟧imirov`

   → fires: "inside transliterated Russian names and words, read back to the piece before (Serge|y | Aleks|androv, Yuri | Perf|ily|ev, I|gor | Vlad|imirov)", 0.85; writes: "Russian names and places (Moscow, Sergei, Putin, Kremlin)", 0.85.
