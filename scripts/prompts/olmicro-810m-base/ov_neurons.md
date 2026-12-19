## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 2, Gated DeltaNet, + pole.**
   - gate·S (both poles): `—which | —that | ,- | ,— | ",- | :-×2 | .Vertical | -\ ‖ ):- | ;-×2 | -that |  picnic | ,\ | |--`
   - value·S: ` tasked |  {}: | /UI |  captures×2 |  Oliveira |  anymore |  fueled | ercial ‖ /docker | zano | _aux | ?: | ças | renderer`
   - out·R: ` accordingly |  thereby |  therefore |  version |  members×2 |  ranks |  stating |  consisting ‖  hence |  substantially |  presumably |  subsequently |  corresponding`
   - contexts: ` matrix of patch points⟪ that⟫ let you …  what I remember it just made binary connections⟦ which⟧ controlled a software`, ` (L004)⟪ that⟫ contained dressed …  were the voussoirs of an arch⟦ that⟧ was part of`, ` plethora of different products⟪ that⟫ range from …  to capitalize on the e-commerce distribution chain⟦ which⟧ totally eliminates the`, ` once incredible ancient civilization⟪ that⟫ made them …  culture is barely known today, a culture⟦ which⟧ is believed to`

   → fires: "'which' or 'that' opening a relative clause", 0.85; attends: "an earlier relative 'that' (products that range, points that let)", 0.7; writes: "connectives of consequence (accordingly, thereby, therefore, hence)", 0.5.

2. **Layer 9, global attention, + pole.**
   - gate·S (both poles): `etas | _texts | elas |  ;⏎⏎⏎ | _sets | _utilities | _THREADS | )⏎⏎⏎⏎ ‖ ertas |  )␍⏎␍⏎ | ometrics | ensitivity | '⏎⏎⏎⏎ | queda`
   - value·S: ` Or×7 | (bc | (b ‖ Bu | /she | /her | 'r |  (( | vor | (bb`
   - out·R: ` or×7 |  eller | instead×4 |  Alternatively×2 | 或 (or) ‖  oder |  vs×3 | /her |  versus | -vers |  atau`
   - shared by both sides: `her | or | ou | she`
   - contexts: ` quasi-upper⟪ triangular⟫.  In⏎    the quasi-tri⟦angular⟧ form,`, ` attempt from Friday to⟪ Monday⟫?⏎⏎Pass …  on the rocket’s upper stage.⏎A⟦ Monday⟧ liftoff`, `ippage from the⟪ August⟫ date he …  actually told Enderle it would be⟦ August⟧, and Microsoft`, ` Studio revert to Mono⟪Develop⟫?⏎⏎This …  fails to load key add-ins. Mono⟦Develop⟧ appears because it`

   → fires: "a word said again (A | Monday, it would be | August)", 0.75; attends: "that word's earlier mention (Monday, August, tri|angular)", 0.6; writes: "alternatives: or, instead, alternatively (或, oder)", 0.8.

3. **Layer 12, Gated DeltaNet, + pole.**
   - gate·R (both poles): ` Haram | :param |  Heb | rente | ITS | *D | lest | antium ‖  Uhr | stime |  engagements | us | getc | asso`
   - value·R: `avad | .pkg | hev | al | き | erk | och | riba ‖ hti | anter | NOWLED | ehler | .Package | tdown`
   - value·S: ` distribution×5 |  packages×7 |  distribute×4 ‖ istributions×2 | 93 | 33 |  installation | Partition | .restart | istributed`
   - out·R: ` distribution×6 |  package×7 |  distribute×4 ‖  Distrib×2 |  pack×5`
   - shared by both sides: `box | distribut | distribution | istribution | pack | packag | pkg | redistribut | redistribution`
   - contexts: `init__(self,⟪ package⟫, metadata … .modules[package]⏎        else:⏎           ⟦ self⟧.package_name =`, `.commit_logical(self.bundle1, None)⏎⏎   ⟪ distribution⟫ = metrics⟦._⟧distributions['`, `('.deb'):⏎       ⟪ packaging⟫ = ' … _pkg.header⏎⏎⏎def package_from_stream(stream⟦,⟧ packaging):⏎`, `util)⏎        self⟪.pkg⟫_query_cmd …  'important':⏎            return 0,⟦ self⟧.security_download_list`

   → fires: "in packaging code, the token before 'package' or 'distribution' recurs", 0.75; attends: "an earlier 'package', 'distribution' or 'pkg' in the code", 0.85; writes: "package, distribution, distribute: the next word", 0.85.

4. **Layer 14, global attention, + pole.**
   - gate·R (both poles): `antar |  Marin | iores | eci |  zie | .seed |  playa |  kappa ‖  beta×2 | alfa | Omega |  mu | ecal | xcb`
   - value·R: `-speaking | -spe×2 |  spoken | dia | matic | combe |  speakers×3 | abo ‖ -language | uce |  franca |  Foreign | 言 (speech) | eme`
   - value·S: ` languages×7 |  SQL×2 |  Ruby×2 | JavaScript×2 |  Python×2 ‖ German×2 |  deutsch |  Ling | ograms | greSQL |  Programmer×2`
   - out·R: ` languages×10 |  linguistic |  lingu×2 |  English×3 ‖  Mandarin |  lang×3 |  SQL |  bilingual |  ling |  grammar`
   - shared by both sides: `grammar | lang | languag | ling | linguistic | sql | tongu`
   - contexts: ` Atmospheric Waves Experiment and⟪ DAL⟫I Awards …  NASA's AWEsome Atmospheric Waves Experiment⟦ and⟧ DALI Awards`, ` Siren Haunts⟪ English⟫ Town⏎⏎ … kguy⏎Ghostly Siren Ha⟦unts⟧ English Town⏎⏎`, `440⏎Susan⟪ Lang⟫enstein⏎ …  267-354-6816⏎⟦Susan⟧ Langenstein⏎`, `set import BucketList⟪ResultSet⟫⏎⏎class … __(self):⏎        return iter(Bucket⟦List⟧ResultSet(self))⏎⏎`

   → fires: "the token before a repeated name's next part (Susan | Langenstein, Bucket|List)", 0.7; attends: "the name's next part at its first mention (English, Lang, DALI)", 0.55; writes: "languages, spoken or programming (languages, English, SQL)", 0.8.
