## Worked examples

These are real poles of this model, not in your sample, each with part of its card and the labels it should get.

1. **Layer 3, + pole** (key mostly from the token 1 back; query at its own token).
   - key·S: ` didnt |  doesnt |  dont×3 |  isnt | ’t×2 | cannot×2 | 't`
   - key contexts: `Wavelength Effect on Visual Latency⏎⏎See allHide⟦ authors⟧ and affiliations`, `Drink Your Blood (1970)⏎⏎by Steve Habrat⟦⏎⏎⟧What do you`
   - query·S: ` dont×3 |  didnt |  doesnt |  cannot×3 |  isnt | ’t`
   - query·out·R: ` moms×2 |  gotta |  ain |  cuz |  kidding | oref |  kinda |  gonna ‖  gotten | behavior |  wanna`
   - query contexts: `and said, Dont⟪ bother⟫, sister …  reasons the manufacturers and sellers of these products⟦ dont⟧ offer…`, `but he wasn’t⟪ able⟫ to get …  Slats, the first lion, did⟦ not⟧ actually roar.`, `implement and did not⟪ require⟫ a lot …  water engine of any kind and you do⟦ not⟧ need to be`

   → key: "the word after a negation (dont, didnt, isnt); contexts are boilerplate", 0.5; query: "a later not or dont, reading the word after an earlier negation", 0.8; writes: "casual speech: gotta, ain, cuz, kinda, wanna", 0.75.

2. **Layer 11, + pole** (key at its own token; query at its own token).
   - key·S: ` retrieval |  returns×4 |  Medicare |  revenge×2 |  recursion |  disposable`
   - key·out·R: ` super×8 |  superclass ‖  sibling | uper |  relatives×2 |  ancestor |  parental |  inherited`
   - key contexts: `…class ApiError(Error):⏎    def __⟦init⟧__(self,`, `…@contextlib.context⟦manager⟧⏎def indent`, `…class MainWindow(QtGui.QMainWindow):⏎    def __⟦init⟧__(self):⏎`
   - query·out·R: ` superclass |  super×9 ‖  sibling×2 |  relatives×2 |  parent×2 |  parental |  ancestor`
   - query contexts: `__⟪init⟫__(self, socketDescriptor, fortune, parent):⏎⟦       ⟧ super(Fort`, `(BaseHash):⏎    def __⟪init⟫__(self, name):⏎⟦       ⟧ BaseHash.__`

   → key: "the name in 'def __init__' or '@contextmanager'", 0.75; query: "the first line of an __init__ body, reading 'init'", 0.85; writes: "super (calling the parent class); also parent, ancestor", 0.85.

3. **Layer 12, − pole** (key at its own token; query at its own token).
   - key·S: ` purs |  Each×3 |  Sur |  discovery |  accum | Eff×3`
   - key·out·R: ` soon |  later |  afterwards×2 |  sooner |  nowadays |  thereafter |  shortly ‖  tomorrow`
   - key contexts: `A loan⟦ of⟧ $850 helped`, `A loan⟦ of⟧ $225 helped`
   - query·out·R: ` until×5 |  till |  years×5 |  since×5 |  forever ‖  decades |  lately |  depuis |  long`
   - query contexts: `…Bird’s been⟪ retired⟫⟦ for⟧ two decades now`, `…The Great War has been⟪ over⟫⟦ for⟧ five years,`, `…It's been⟪ marketing⟫⟦ for⟧ decades⏎that`

   → key: "'of' in 'A loan of $…' boilerplate; reads scattered", 0.45; query: "'for' after 'has been X', reading the word after 'been'", 0.85; writes: "durations: since, until, years, decades, forever", 0.85.

4. **Layer 18, + pole** (key at its own token; query at its own token).
   - key·S: ` provocative |  terrific |  perpetrators |  mosquitoes |  firearms |  possibilities`
   - key contexts: `…PostPosted: Wed May 14,⟦ ⟧2008`, `…Tue, 23 Sep⟦ ⟧2014`, `Saturday, 8 March⟦ ⟧2014⏎⏎`
   - query·out·R: ` God×4 |  man×3 |  Extr |  mat×2 ‖  Fol |  Lord×2 | edom`
   - query contexts: `…Thursday, March 13,⟪ ⟫⟦200⟧8⏎⏎T`, `Saturday, January 26,⟪ ⟫⟦200⟧8⏎⏎Got`, `…Monday 19 May⟪ ⟫⟦200⟧3 12`

   → key: "the space before a date's year (Tue, 23 Sep 2014)", 0.85; query: "the year's '200' after a written date, reading the space before it", 0.85; writes: "unclear: God, Lord, man among fragments", 0.15.
