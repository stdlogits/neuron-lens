# Mixed units

One of the [findings](README.md), whose index lists every section by number and defines the terms used
here. These sections are slated to move to an experiment repository of their own.

A unit is mixed when it serves two jobs that share no feature. §23 traces two in Qwen3-14B, one of them from Qwen3-32B
back, to where the mixing enters; §24 counts such second jobs across Qwen3-8B; §25 follows them through Pythia's and
OLMo 3 7B's training.

### §23. Two mixed units and their fossils: relict generalization

Cammarata (2026, [Neural networks are already clean](https://already-clean.goodfire.com/)) described a Qwen3-32B
neuron that tracks Colorado (L55 n11703); Brangus (2026, [X](https://x.com/RatOrthodox/status/2110976835089809678)) found that
it also fires on code using Tornado, a Python web framework, and that zeroing it moves the model's answer to where Tornado
was developed away from Colorado. Tigges et al. (2026, [Neurons as an interpretable
basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)) found the Tornado mode rare (98.5% of the
neuron's strong firings on ordinary text are about places) and supposed it came from copying the 14B's layers. Its parent
is 14B L31 n11703 (§20). A second unit of the 14B, L33 n4648, fires on baseball and on blood glucose; it is traced after
the first.

**Setup** (`checks/colorado_tornado.py`; Qwen3-14B, bf16 on an M5 Max, the released lenses). A unit's activation on a
text is its pole-signed peak over positions, as a share of its `act_top`. The texts are 32 short hand-written passages
(`checks/colorado_tornado_texts.json`): Colorado, highland, plateau, steppe and prairie prose, Tornado code and prose
(and the same code with the library renamed), other web libraries, MongoDB code, storm reports, Chinese-commented code.
The code slice's 23 files that import Tornado are run against 23 files of other web libraries and 23 random files (their
first 512 tokens). Splits of an activation over its sources are exact (half rule, the norm's rms held; Qwen3 is
pre-norm, so a layer's MLP input is the sum of the embedding, every head's write and every earlier neuron's).

- **The 14B parent already has the mode.** 14B L31 n11703+ is a Colorado neuron on every side the catalog keeps (its
  write, read and drivers name Colorado, Denver, Boulder, the Rockies; all 64 top documents are Colorado's). On the files
  that import Tornado it peaks at a median 0.26 of its `act_top` (max 0.45; 35% of files at 0.3 or more), against 0.01 on
  other web libraries' files and on random code. Colorado prose gives 0.93-1.09, Bolivia 0.42, storm reports 0.05, and
  the Tornado code with the library renamed 0.51. The 32B inherited the mode from the 14B with the layers.
- **It enters at L11, in a unit with two jobs.** Of every pole whose reads or drivers name Colorado, those at L0-L12
  barely respond to the Tornado files (medians 0.00-0.16, against 0.00-0.11 on the other libraries'); from L13 a run of
  Colorado and Mountain West units fire on them at medians of 0.21-0.32 of their `act_top`, against 0.01-0.07 (L13
  n11715−, L14 n489−, L17 n4541−, L21 n15023+, L23 n2209−, L29 n10886+, then L31), while others in the same layers don't. Upstream of them, L11 n6575− fires at 1.0-1.15 on Tornado
  code (renamed too) and at 1.09 on Bolivia's Altiplano, 0.63 on Inner Mongolia's grassland, 0.53 on Wyoming's high
  plains, 0.39 on Colorado and on Qinghai, against 0.11 on the Kansas prairie, 0.14 on the Swiss Alps and 0.01 on
  Shanghai: a high-plateau unit, with Tornado code among at least 20 of its 64 top documents. Its strongest weight inputs
  include a Colorado unit (L6 n7831+) and two Tornado-library units (L6 n7200−, L7 n12137−), which fire on Tornado code at
  0.9-1.5 of their `act_top` and not on storm reports, other libraries or Chinese text. Run on each input's own five top
  contexts, L11 n6575− fires at 0.81 and 0.91 on the Tornado units', 0.56 on a Peru unit's, 0.44 on the Colorado unit's,
  0.34 on a Swiss unit's and 0.03 on random poles'.
- **Late, the same heads carry both jobs.** At the Colorado neuron, heads give 56-96% of the activation at its Colorado
  and its Tornado firings alike, the largest the same ones: L31h21 (whose OV read names Qinghai and Xining), L30h5 and
  L26h27. The MLP input's R-lens read there names the next token at a Tornado firing (` response`, `.listen`) and Denver
  or Colorado at a Colorado firing.
- **Weights name the entry, not the inheritors.** Through the `edges` tables, the Tornado units are L11 n6575−'s second
  and fourth strongest ancestors at L0-L10, L14 n489−'s about 120th-170th and the Colorado neuron's about 300th-400th. No
  token read of the mixed units names the mode: in the S-lens read of L11 n6575− the best Tornado token (` tornado`,
  ` coroutine`, `.settings`, ...) ranks past 19,000 of 124k kept tokens, and removing the layer's top 8-512 read
  directions, or the read's own top 8-32 R-lens tokens one at a time, leaves them past 1,000. The S-lens read of the L7
  Tornado unit names the framework's API instead: `.cookies` 9th, `.settings` 142nd, `_secure` 150th.
- **The link carries fossils of MongoDB.** The output tokens the Tornado units' writes share most with L11 n6575−'s read
  (R-lens, z-scored over the layer's rows) are ` bson`, ` mongo`, ` pymongo` and ` mongodb`, beside ` Mongolia`, 蒙古 and
  内蒙古. Motor, MongoDB's asynchronous driver for Tornado, is among the L7 Tornado unit's drivers (` motor`, ` Motor`).
  In L11 n6575−'s own read ` bson` ranks 6th-11th, ` mongo` 17th and ` mongodb` 18th-35th, beside Colorado (10th) and
  Mongolia (15th); 0.07% of 4,096 random poles of L11 have a MongoDB token in their top 20, and a plateau reader off the
  path (L7 n5551+, Inner Mongolia and Hebei) has Mongolia 461st and ` bson` 16,780th. Removing the Tornado units' writes,
  or the writes of L11 n6575−'s top 64 weight inputs, from its read leaves ` bson` 12th-13th. The Colorado neuron's read
  keeps them too (` mongo` 51st, ` bson` 161st; 0.27% of random L31 poles have one in their top 50), and a spelling unit
  at L3 (n3032+) fires on both "Mongolia" (0.89) and `pymongo` (0.86). The token directions of `mongo` and of Mongolia at
  L11's MLP input lie at a mean cosine of 0.40 (against random tokens', −0.01).
- **No route through MongoDB is in use.** MongoDB code doesn't drive L11 n6575− (0.03-0.06 for pymongo, Motor, bson and
  mongoose code) or the Colorado neuron (0.01 or less). The writes of five MongoDB-detecting units reach L11 n6575−'s
  read at chance (|cosine| 0.002-0.012, random poles' median 0.008-0.010), where the Tornado units' (0.080, 0.100) and its plateau
  inputs' (0.076-0.113) pass the random poles' 99th percentile. Projecting the `mongo` tokens' directions out of its MLP
  input leaves its Tornado firing at 1.02-1.04 of itself, while projecting out place names' directions cuts its Colorado
  firing to 0.45 and its Wyoming firing to 0.61 and leaves Tornado at 0.95-0.97. The Tornado drive runs along a direction
  no output token names. Chinese comments neither drive it (Flask code with them, 0.02) nor add to Tornado's (1.16 against
  1.15).

**A second case: baseball and blood glucose** (`checks/baseball_glucose.py`; the same model, precision and lenses; 87
hand-written passages in `checks/baseball_glucose_texts.json`, the code slice's files and 8,000 random activation
documents). Both poles of 14B L33 n4648 share its gate and both jobs. The + pole's top documents are baseball games and,
in 15 of 64, diabetes, glucose and sugar chemistry; the − pole's are baseball, much of it the front office (drafts,
general managers, contracts), and a few on sugars.

- **Two topics and nothing between.** The + pole fires at 0.16-1.05 of its `act_top` on baseball and softball prose, box
  scores and Chinese baseball news. It fires at 0.36-1.13 on diabetes, glycolysis, D- and L-glucose, metformin and A1C.
  It stays at 0.01-0.11 on cricket, basketball, football, golf and tennis (hockey 0.20). It also stays low on recipe
  sugar, candy and sports drinks, on hypertension, cancer, thyroid disease and blood-pressure numbers, and on growth
  hormone and steroids without insulin (0.01-0.05). The − pole leans to baseball's transactions (0.80-0.96 on a trade and
  a scouting report) and fires more weakly on glucose (up to 0.52). Of 8,000 random activation documents, 26 reach 0.3 on
  the + pole and 36 on the −. All are baseball or glucose but two, at 0.30-0.33 (children in Havana, a fungus importing
  copper). The neuron is the same in Qwen3-14B-Base (rows at cosine 0.996) and at Qwen3-32B's L57 (0.63, against the
  layer's median of 0.70).
- **The mix forms at L33.** Its strongest weight inputs read one topic each: a sugar unit (L32 n15513+), a diabetes and
  insulin unit (L32 n1921−) and baseball units (L32 n2063+, L31 n6703−, L29 n16174+). Each fires at 0.00-0.10 on the
  other topic. Every pole in the model was run on six baseball and six glucose texts. It is the only one at a median of
  0.3 or more on both whose controls' 90th percentile stays under 0.15 (0.47 and 0.57, controls 0.10). Qwen3-8B has none.
- **One input has a second job: SSH.** L29 n16174+ fires at a median 0.83 on the baseball texts and 0.73 on SSH configs
  and code, and at 0.02 on the controls. It is the only pole in the model at half its peak on both, the base model has it
  too, and Qwen3-8B has none. The code slice has 39 files that use SSH (paramiko, Twisted Conch, `known_hosts`). On
  them it peaks at a median 0.66, with 85% at 0.3 or more. On files that hold passwords, run shell `pwd`, mention
  baseball, or none of these, its median is 0.01-0.02. The mode needs no path or dot (`ssh deploy@…` 1.25). Senses the two
  might share don't drive it: dotfiles, `.gitignore`, p-values and calibers (`.05`, `.308`) give 0.00-0.05, and
  network, web and party hosts 0.00-0.03. L33 n4648's − pole inherits a weak copy, a median 0.14 on the SSH files with
  15% at 0.3 or more, against 0.03-0.04 and none on the other files.
- **The SSH unit's read is a halo of baseball's other senses.** Beside baseball and ` ssh` (2nd), each of these families
  ranks within the top 0.2-0.8% of 4,096 random L29 poles' reads (R-lens, z-scored):
  - brewing and beer (酿酒 49th), the sense of the Brewers;
  - yeast, fungi and fermentation (` yeast` 17th);
  - banks and mortgages (` bank` 69th);
  - Havana and cigars (79th), and Harry Potter (` Rowling` 29th);
  - devops: `bash`, `Jenkins`, `.bat`, `git` and FTP (25th);
  - credentials: `passwd`, `pwd`, `username`, `bcrypt` (50th);
  - glucose (108th).

  The other baseball inputs carry these families more weakly, most past the top 2%. Only two of them drive the unit.
  SSH drives it at full strength, and yeast weakly: 0.21-0.26 on pitching yeast into wort, on fungi and on fermentation,
  against 0.01 on a brewery's menu and on wine. Banks, sailing, trout, a Jenkins pipeline, a bash script, a `.bat` file
  and git with FTP give 0.00-0.04.
- **Credentials join the two sides.** Outside its two topics, the target's read ranks credentials highest (` PWD` 34th
  on the + pole, `pwd` 16th on the −), beside `gl`-tokens (OpenGL's, spelled like glucose), git, `Repo` and FTP
  (99th-146th) and `_ssh` (119th on the −). Under 1% of random L33 poles reach those ranks for credentials or `_ssh`.
  The glucose inputs carry the credentials too: the diabetes unit ranks `(pwd` 28th and the sugar unit ` password` 36th.
  That is the spelling the shell's `pwd` shares with PWD, a person with diabetes. The SSH unit ranks them 50th. Nothing
  drives along them. Files with passwords or shell `pwd` drive none of these units (medians 0.04 or less). Projecting
  the SSH, credential or git directions out of the target's MLP input leaves its + pole's baseball and glucose firings at
  0.96-1.01 of themselves (the − pole's at 0.83-1.03). Projecting out each topic's own directions cuts them to 0.57-0.76.
  Yeast reaches the target's read as well (` yeast` 207th on the + pole). The gate keeps 12.5% of its squared norm in its
  64 strongest inputs' writes, and with its two topics' 109 token directions removed what is left reads as no topic.

**What this suggests.** One unit, L11 n6575−, mixes two jobs at full strength, high plateaus and Tornado code, and the
units after it read its write as a plateau signal: they inherit a weaker copy of the mode while reading one thing each.
Projected that far, a mixed unit early makes several units look mixed late. The fossils suggest how it formed: Tornado
code predicts MongoDB (Motor), `mongo` lies next to Mongolia, and Mongolia next to the other high plateaus, a chain of
related steps of the kind Cammarata calls recursive generalization; training would then have cut the MongoDB step, which
would fire wrongly on every MongoDB file, and left the Tornado end, which costs anything only when a place is at stake in
Tornado code, almost never. We call this **relict generalization**: recursive generalization whose middle steps were
pruned, leaving the two ends joined with no working path between them, as a relict population outlives the range that
once connected it. In the final model it looks like the arbitrary packing superposition predicts, but it carries fossils
of the missing step. Without checkpoints the history is inferred: the final model shows that the fossils are there and
that the route is gone.

The baseball unit has the same shape across two units. L29 n16174+ joins baseball to SSH at full strength, and L33
n4648 joins its baseball inputs to glucose's. Neither the SSH nor the glucose end has a working route to baseball. The
reads keep the steps between:
- a halo of baseball's other senses, one of which, SSH, became a second job;
- the credentials that SSH and PWD both spell;
- yeast, which ferments glucose.

Two routes fit the fossils. In one, baseball reaches the shell and SSH, SSH reaches passwords and `pwd`, and `pwd` is
PWD's spelling. In the other, the Brewers reach brewing, yeast and fermentation. The second is a tree grown from
baseball. The first needs two ends that grew from separate roots (baseball, and diabetes through PWD) and met on
credentials: a merge. The fossils tell neither the routes nor the shapes apart.

Together the two cases suggest a limited superposition. Units do carry unrelated concepts, but each concept stays legible
on its own: a read, a context or a driver names it. Relict generalization would join this to recursive generalization.
Concepts grow along chains of related steps, further training cuts the roots, and the concepts left sharing a unit look
superposed.

**Limits.** Two units and their chains, in one model. Hand-written texts and a few dozen files, in bf16. A lens read is
an average over contexts, and the fossils are R-lens ranks of read rows. The R-lens at L29-L32 also sees through L33's
mixed unit, which may lift glucose in the baseball inputs' reads. The routes tried for the baseball unit were chosen
by hand from its reads. Qwen has no checkpoints, so the history is inferred twice over. The code slice can't say how
often Tornado, MongoDB or both occur in Qwen's training data (23 and 15 files of 8,000, none with both). Compact outputs
are `data/summary/colorado_tornado_{lineage,probe,files,split,wiring,mongo}.log` and
`data/summary/baseball_glucose_{lineage,probe,scan,files,routes,reads,sweep}.log`, with `baseball_glucose_scan_qwen3-8b.log`.

### §24. Secondary modes: weights propose, contexts check

§23's mode entered through weight edges: the mixed unit's in-edges include its second job's units, and that job's own
contexts drive it. This counts such inputs across a model.

**Setup** (`checks/secondary_modes.py`; Qwen3-8B, bf16 on an M5 Max). 2,000 firing poles (`act_top` ≥ 0.05), 500 from
each depth band (layers 1+, seed 0). Each pole's first 16 positive in-edges propose its inputs (23,429 in all). Every
input's five top contexts (the 64 tokens before its firing and the 8 after) are run, with each pole's own five as the
reference and one top context each of 400 random poles as the control (97,511 unique contexts), and every pole's peak over
positions t − 2 to t + 8 around the input's firing is recorded as a share of its `act_top`. An input is *confirmed* when
the pole reaches the larger of 0.3 and its 95th percentile over the control contexts on at least two of the five; five
random control contexts pass that 0.1% of the time. A judge, Sonnet 5.5 at maximum effort, reads each pole's label and
three of its own contexts, then each confirmed input as the two of its contexts where the pole fired most, with no
activation values, and gives the probability that what they share is the pole's main job, a related neighbour of it, or
unrelated to it (ranked, as in §13). Two decoys sit among the inputs on each card: the pole's own fourth and fifth
contexts, and two random poles' contexts.

- **Weights propose, a minority are confirmed.** 13% of the proposed inputs are confirmed, 6% in the sensory band and 20%
  in the motor band; 58% of poles have at least one. Weight strength matters: 21% of the first four in-edges are
  confirmed and 7% of the 13th-16th. A confirmed input drives its pole at a median 0.35 of its `act_top` (quartiles
  0.27-0.48), below its top firings.
- **The judge.** It reads the poles' own held-out contexts as their main job 80% of the time (calling 5.6% unrelated), and
  random poles' contexts as unrelated 96% of the time (AUROC 0.99 between the two).
- **How often an input is unrelated:**

  | band | inputs confirmed | poles with one | same / related / unrelated | poles with an unrelated input (floor) | at 0.5× or more |
  |---|---|---|---|---|---|
  | sensory L1-L3 | 6.0% | 42% | 39 / 30 / 31% | 16.6% (4.1%) | 4.2% |
  | association L4-L8 | 8.8% | 50% | 45 / 32 / 23% | 15.4% (5.5%) | 2.8% |
  | workspace L9-L20 | 17.5% | 74% | 36 / 35 / 29% | 33.2% (11.1%) | 3.2% |
  | motor L21-L35 | 20.0% | 65% | 46 / 38 / 17% | 20.2% (9.7%) | 2.4% |

  "Unrelated" is the judge's p ≥ 0.5; the floor is what its rate on own contexts would give each pole from its number of
  confirmed inputs. Early, the unrelated inputs mostly share a word piece with the pole's job (` couchpotato` driving a
  knee and body-part pole through "ato"): one token-level job read as two meanings. Deeper they include second jobs
  (L32 n1202+, `import` in numpy code and translated web novels, both in its own top contexts; L11 n2419−, research on
  young children and key names in code configs) and labels narrower than the pole (L9 n1024−, second-person address,
  driven by phrases about the future).
- **The modes rarely spread.** For each unrelated input, the poles that share the pole's job (firing at 0.3 or more on
  three of its five own contexts and on at most 2% of 200 control contexts) were run on the input's contexts. About 1% of
  the job-sharers after the pole fire on them too (0.8-1.0% by band, chance 0.0%), and 16-37% of the modes reach one at
  all; §23's spread over a run of Colorado units is the tail.
- **No weight score says which inputs are unrelated.** Against the judge, the AUROC of twelve weight-only scores is
  0.52-0.61 over all confirmed inputs (0.54-0.64 on the clearest cases, p ≥ 0.8 against p_same ≥ 0.6, and at most 0.74 in
  one band): the edge's push and
  cosine; the input's write beyond the pole's read direction (in the metric) against the same remainders of its other
  inputs; write against read and read against read through either lens, z-scored per token, with or without the layer's
  top 64 read directions removed; the input against the pole's other inputs. Per-pole weight signatures (the gate-up
  cosine, how peaked the reads are, the write's norm) give 0.35-0.64.
- **Labels do.** The cosine of the pole's and the input's catalog labels under a text-embedding model
  (Qwen3-Embedding-0.6B) has an AUROC of 0.74 (0.89 on the clearest cases; 0.70-0.78 by band). It holds within one pole's
  inputs (0.71 over 1,097 pairs), on clear labels only (0.78), past word overlap (0.67 for shared words; 0.66 on pairs
  that share none) and within each quartile of weight strength (0.71-0.82); shuffled verdicts give 0.505. Median cosines:
  random poles' labels 0.44, unrelated inputs 0.48, related 0.54, same 0.64.

**What this suggests.** Weight edges point to a pole's second jobs, but don't say which inputs really drive it, or whether
what drives it is related: a confirmed input writes along the pole's read direction by construction, so the pole's own
weights see every input the same way, and §23's second job arrives along a direction no token names. Contexts confirm
and labels relate, and the label and the judge agree because both summarize the same contexts. By count, about a fifth of
poles (10-22% net of the judge's floor) have an input from an unrelated domain that drives them to a third of their
peak; by strength, 2-4% have one at half their peak. Such modes sit below a pole's top firings, which is why its top 64
documents and its reads don't show them, and they rarely spread.

**Limits.** One model and one sample. Only positive in-edges are proposed, one hop back, with no head inputs (late
neurons are driven mostly by heads, §12), so these are lower bounds. The judge compares inputs with one label of the pole,
so a narrow label inflates "unrelated" (its floor is measured on own contexts, not on related ones). The 0.3 and 0.5
thresholds and the window are choices. Outputs are in `data/summary/secondary_modes_{score,inherit,weights,labels}_qwen3-8b.log`;
the matrix and the judge's verdicts stay local (`data/secondary_modes/qwen3-8b/`).

### §25. Secondary modes over training: Pythia and OLMo 3 7B

§23 inferred a mode's history from fossils in the final model. Pythia and OLMo 3 train on one recorded data order and keep
their checkpoints, so the history can be watched. Two questions:
- Was a second job that is unrelated to its unit at the end related when it formed (relict generalization), or
  unrelated from the start (packing)?
- Does the share of unrelated inputs fall with size? Cammarata's argument that larger models give each neuron more room
  to specialize predicts it should.

Pythia's part is a census of weight-wired inputs over four sizes. Its measures disagree in places, and their verdicts
are noisy, most of all early in training: it is a first look, and needs manual review before it can support a
conclusion. OLMo 3 7B's part asks the first question of every pole whose top documents hold two unrelated topics, from
initialization to the end, and checks the top documents against fixed documents at every checkpoint.

**Pythia: setup** (`checks/secondary_modes.py`, `checks/relict.py`; Pythia-160M, 1.4B, 2.8B and 6.9B in fp16; 160M on an
M5 Max, the others on one H100).
- **The census.** §24's census runs on each model's final checkpoint (step 143,000). It takes 500 firing neurons from
  each quarter of depth, each proposing its first 16 positive in-edges. Pythia's GELU gives each neuron one pole, so units
  are named without a sign.
- **The edge floor.** Pythia's weight graph is sparse: the median 160M neuron has no in-edge past 5/√d. So the edges are
  recomputed past 3/√d for 160M and 4/√d for the others.
- **Checkpoints.** There are 13: steps 512, 1k, 2k, 4k, 8k, 16k, 32k, 48k, 64k, 80k, 100k, 120k and 143k. At each one,
  every neuron's top 64 documents are recomputed over the catalog's activation documents; at the last they match the
  catalog. Every target is then run on the census's contexts, and on its own and its confirmed inputs' top five contexts
  at that checkpoint. 2.8B takes the final checkpoint only (see the limits).
- **Onset.** A link's *onset* is the first checkpoint at which the input's own top contexts there drive the target, by
  the census's rule with that checkpoint's `act_top` and control.
- **Measuring likeness, two ways.** Both say how alike a pair's jobs are:
  - **Context embeddings:** the mean cosine of the two units' top-context embeddings (Qwen3-Embedding-0.6B), as z over
    pairs of 500 random census units at the same checkpoint.
  - **The judge:** §24's, without a label, since the catalog has none for Pythia. It reads five of the target's own
    contexts instead, with a prompt (`checks/relict_judge.md`) that asks it to read the marked token and the words before
    it. It covers 200 targets with a confirmed input per model (50 a quarter) for 160M, 1.4B and 6.9B.
- **Retest and onset cards.** Every judged card is judged again, reshuffled and with new random decoys (the *retest*).
  For 70 targets per model with an unrelated input at the end, every input is also judged at its onset, on both units' top
  contexts there.

**Pythia: results.**

- **The census at the end.**

  | | inputs proposed | confirmed, by quarter of depth | neurons with a confirmed input |
  |---|---|---|---|
  | 160M | 26,710 | 7 / 11 / 17 / 24% | 31 / 75 / 88 / 91% |
  | 1.4B | 23,738 | 7 / 22 / 21 / 20% | 29 / 71 / 82 / 81% |
  | 2.8B | 28,751 | 9 / 22 / 21 / 19% | 46 / 86 / 87 / 85% |
  | 6.9B | 30,694 | 8 / 23 / 28 / 24% | 53 / 91 / 98 / 92% |

- **Context embeddings measure the passage, not the job.** Most of these units fire on a word, a word piece or a
  construction, whatever the passage is about: " time" after "last", "who" after a person, a number after "/". The
  embedding ranks pairs by topic.
  - Against the judge's "unrelated" its AUROC is 0.63-0.65. A simpler test, whether the two units share a marked token
    among their top 20 contexts, does no better (0.61-0.65).
  - On this measure, linked pairs that are unlike at the end were compared with random pairs of census units. The random
    pairs were matched on layer gap and on final likeness: the two contexts each that selected them, and a retest on the
    other three.
  - The linked pairs are a little more alike at every checkpoint, by z 0.04 at 160M, 0.08-0.13 at 1.4B and 0.13-0.15 at
    6.9B.
  - They are no more alike early than late. Early (4k-16k) minus late (64k-120k), linked against random: −0.01 ± 0.03,
    +0.05 ± 0.03 and +0.03 ± 0.02.
- **The judge at the end.** It calls half of the confirmed inputs unrelated (p ≥ 0.5, as in §24): 59% at 160M, 50% at
  1.4B and 50% at 6.9B. §24 found 17-31% by band for Qwen3-8B, judged with labels.

  | | 160M | 1.4B | 6.9B |
  |---|---|---|---|
  | target's held-out contexts judged "same" | 84% | 74% | 68% |
  | target's held-out contexts judged unrelated | 5.5% | 8.0% | 13.0% |
  | random contexts judged unrelated | 90% | 93% | 89% |
  | "unrelated" verdicts the retest repeats | 95% | 90% | 87% |
  | other inputs the retest calls unrelated | 4% | 6% | 7% |
- **At onset**, for the 70 targets per model:

  | | 160M | 1.4B | 6.9B |
  |---|---|---|---|
  | unrelated at the end: unrelated at onset | 67% | 69% | 70% |
  | not unrelated at the end: unrelated at onset | 44% | 52% | 40% |
  | median onset step (those / these) | 8k / 4k | 16k / 4k | 8k / 4k |
  | all judged inputs reweighted, unrelated at onset / at the end | 58 / 59% | 61 / 50% | 55 / 50% |

  - **Late onsets keep their verdict.** For links whose onset is at 32k or later, 73-83% of the unrelated ones were
    unrelated at onset, against 25-36% of the others.
  - **Early onsets change in both directions.** These are the links that start by 16k.
  - **With a margin**, the counts below keep inputs with p ≤ 0.3 or p ≥ 0.7 at both times, where the retest agrees with
    the end:

    | | related → unrelated | unrelated → unrelated | unrelated → related | related → related |
    |---|---|---|---|---|
    | 160M | 15 | 57 | 5 | 18 |
    | 1.4B | 11 | 35 | 22 | 24 |
    | 6.9B | 5 | 24 | 6 | 33 |
- **What a reading of the cards shows.** These are seeded draws, three per transition at 6.9B.
  - **Much of the movement comes from the measure itself.** Some onsets are at step 512, before the units have jobs. Some
    verdicts sit either side of 0.5. Some turn on the two contexts a card shows: L21 n8076 fires on `except ImportError:`
    at both times, but one of the two contexts shown at its onset was "out of his head", which its target L28 n1018's own
    "Pull His Sleigh" echoes.
  - **Some changes are real**, and in several the input kept its job while the target moved onto it:
    - L14 n4463 fires on place ranges at 4k ("from Pakistan and India to …") and on "pertaining to" at the end. L12 n15223
      feeds it throughout, firing on "corresponds to", then "adhering to".
    - L15 n4483 ends on free-choice words ("no matter what", "whatever device"). L8 n7486 feeds it with "anything from X
      to Y" at 8k and "be it X or Y" at the end.
  - **"Unrelated to the main job" includes inputs that feed a minor mode of a mixed target.** L11 n15655 fires on verbs of
    beginning at 4k and of ending at the end. L14 n5273's top contexts are mostly recipes, but they include "begins to
    brown" at 4k and `DTEND:` (an iCalendar event's end time) at the end. The judge calls this input unrelated both times.

**Pythia: what this suggests.**
- **No net drift.** On these measures, most inputs that are unrelated at the end were unrelated at their onset too.
  Inputs that were related at onset and unrelated at the end are matched by the reverse. So the checkpoints show no net
  drift of inputs away from their targets' jobs. If relict generalization happens, it isn't the main source of unrelated
  inputs here.
- **Size.** The share of unrelated inputs falls from 160M to 1.4B but not from 1.4B to 6.9B, while the judge's false
  "unrelated" rate on own contexts rises with size.
- **The caveat.** Both readings rest on verdicts that the cards show to be noisy, and on a judge that sees a target's job
  only through five contexts.

**Pythia: limits.**
- One census per model, with 200 judged targets per model and 70 at onset.
- The onset sample is chosen by the end verdict, and the reweighted rate corrects for that only in part.
- There are 13 checkpoints, so an onset is placed no finer than the gap before it. Links that form by step 2k form while
  the units are still forming.
- The edge floor differs between 160M and the larger models.
- The judge reads two contexts per input.
- 2.8B is in the census only. At all 12 of its intermediate revisions used here, the weights that load by default from
  the Hub are the final checkpoint's: every neuron's top documents match the final model's exactly.
  - Read directly, its `model.safetensors` at steps 1k, 64k and 120k holds the final weights, and at 64k its
    `pytorch_model.bin` does too.
  - Some branches keep the real checkpoint in sharded files (step 512) or in `pytorch_model.bin` (step 120k).
  - `relict.py` refuses a checkpoint whose top documents are the final model's.

**What Pythia's part needs.** Before these results can support a conclusion:
- a manual review of the cards in each transition: do the verdicts hold, and is the target's job well defined?
- labels for Pythia's units, so the judge compares against a described job;
- a test against each of a target's own modes, not only its main job;
- onsets from units that have formed (from about step 2k), with finer checkpoints around them;
- more targets per size, and 2.8B's checkpoints from the files that hold them.

Outputs are in `data/summary/relict_{census,score,judge,judge_score}_pythia-*.log` and
`data/summary/secondary_modes_measure_pythia-*.log`. The top documents, matrices, embeddings and verdicts stay local
(`data/relict/`, `data/secondary_modes/`).

**OLMo 3 7B: setup** (`checks/mixed_units.py`, `checks/relict.py`; OLMo-3-1025-7B in bf16 on one H100, with the catalog's
tables for its final model). OLMo 3 7B keeps a checkpoint every 1,000 steps of its 1,413,814 pretraining steps (a step is
about 4.2M tokens), then its midtraining (47,684 steps) and a long-context stage (11,921 steps) whose last checkpoint is
the final model.
- **Mixed poles.** Each firing pole's 64 top documents in the final model are embedded (Qwen3-Embedding-0.6B, centred on
  the documents' mean) and split in two (spherical 2-means with restarts). A pole is *mixed* when both groups hold 8+
  distinct documents, each is coherent (its documents' mean pairwise likeness 1.5 z or more over random pairs) and the two
  are no more alike than 0.5 z. A *token* mix peaks on one token in half of a group's documents, a *code* mix has one group
  from the code slice and the other not, and the rest are *topic* mixes. §23's Qwen3-14B L33 n4648+ passes as a topic mix
  (39 and 12 distinct documents, 2.0 and 1.9 z, 0.1 across). The *controls* are 5,072 poles whose two groups are as
  coherent but alike (1.5 z or more across): one topic split in two, four per mixed pole from its layer.
- **Histories.** At 35 checkpoints and the final model, every pole's top 64 documents are recomputed over the catalog's
  63,990 activation documents (in the final model they match the catalog's, overlap 0.98-1.00). The checkpoints are steps
  1k, 2k, 3k, 4k, 6k, 8k, 12k, 16k, 24k, 32k, 48k, 64k, every 8k from 72k to 192k, 256k, 384k, 512k, 768k and 1,024k, and
  the ends of pretraining and midtraining. A document counts as the final group *a*'s or *b*'s when its likeness to that
  group's centroid passes all but 1% of random documents and beats the other's, else as *other*. A group's *onset* is the
  first checkpoint from which it holds 4+ of the 64 at every later one. Of a pole's two groups the earlier to arrive is its
  *root*, the later its *second*.
- **A fixed panel.** A group can drive its pole without reaching the top 64, where its documents compete with the other
  group's. So every mixed pole and 400 controls are also run, at initialization (step 0) and at every checkpoint, on fixed
  sets of documents. Each group has two sets: 12 of its own documents, and 12 *held-out* documents like it (the nearest to
  its centroid outside the pole's top 64 and short of the other group's cutoff).
  - A set's median peak is ranked among the pole's medians on 20 held-out sets of other poles of its kind (chance 0.5).
    Against random documents, any prose would pass for a prose pole.
  - The 20 are chosen to be as like the pole's other group as the set's own group is, so a response carried by the other
    group's features doesn't count.
  - A group is *live* from the first checkpoint from which its held-out set ranks 0.9 or more at every later one.

**OLMo 3 7B: results.**
- **The scan.** 1,268 of 704,508 firing poles are mixed (0.18%; Qwen3-14B's scan finds 0.42%): 266 topic, 389 code and
  613 token mixes. Token mixes sit early (339 at L0-L7) and topic mixes late (130 at L24-L31). In the final model the
  cutoff counts a median 80-82% of a topic mix's documents in their own group (51-74% for the other kinds, 58-63% for the
  controls).
- **In the top 64 the two jobs arrive one at a time.** Often one group holds the pole alone (8+ of the 64, the other 1
  or none) before the other's onset:

  | | poles (b of 8-23 / 24-64 documents) | b alone before a arrives | a alone before b arrives |
  |---|---|---|---|
  | topic | 116 / 150 | 0.28 / 0.33 | 0.50 / 0.38 |
  | code | 192 / 197 | 0.39 / 0.43 | 0.61 / 0.48 |
  | token | 288 / 325 | 0.39 / 0.36 | 0.59 / 0.40 |
  | control | 227 / 4,842 | 0.12 / 0.14 | 0.19 / 0.19 |

  The second's onsets spread over training for topic mixes (from step 2k to the final model, 128 of 245 by step 128k).
  Code and token mixes' seconds mostly arrive late: of the token mixes', 149 are first counted at the end of midtraining
  and 182 only in the final model.
- **Below the top 64 both jobs respond from the first checkpoint.** At initialization the panel sets' mean ranks are
  at chance (0.46-0.54 for each kind of pole and set), and the second's rank there doesn't predict its final rank (r
  −0.02 to +0.07). By step 1k the root's and the second's held-out sets both rank above chance on average, the second's
  lower. Their mean rank in topic mixes, by when the second reaches the top 64:

  | second's onset | poles | | step 0 | 1k | 4k | 16k | 64k | 256k | final |
  |---|---|---|---|---|---|---|---|---|---|
  | to step 64k | 101 | second | 0.42 | 0.71 | 0.89 | 0.96 | 0.97 | 0.97 | 0.98 |
  | | | root | 0.52 | 0.84 | 0.94 | 0.97 | 0.98 | 0.98 | 0.99 |
  | 64k-256k | 76 | second | 0.48 | 0.70 | 0.84 | 0.87 | 0.91 | 0.96 | 0.97 |
  | | | root | 0.56 | 0.73 | 0.87 | 0.92 | 0.95 | 0.97 | 0.98 |
  | after 256k | 68 | second | 0.49 | 0.59 | 0.64 | 0.71 | 0.75 | 0.82 | 0.88 |
  | | | root | 0.51 | 0.64 | 0.78 | 0.86 | 0.89 | 0.92 | 0.93 |

  - At step 1k the second's held-out set ranks 0.9 or more in a third of topic poles, whenever its onset (0.32-0.36;
    0.08-0.16 at initialization).
  - It then strengthens steadily rather than switching on. Of the topic poles whose second becomes live, 54% have it
    live three or more checkpoints before its top-64 onset, at a median 2.7 times fewer steps (the root: 19%, 1.0).
    Over the eight checkpoints before its onset its rank climbs from 0.85 to 0.91, with no jump at the onset.
  - Where both groups become live, the order is much as in controls: the second follows the root in 61% of 206 topic
    poles, at a median of twice the steps, and in 60% of 85 controls, at 2.9 times.
  - Code and token mixes follow the same course, more weakly: at step 1k their seconds rank 0.58 and 0.52 (topic 0.67).
    A token mix's held-out documents needn't hold its token, so they test it least (its second's held-out set ranks 0.73
    in the final model).
- **No bridge comes and goes.** Relict generalization predicts documents between the two jobs before the second arrives,
  or a passing mode, a shared token or a shared string that falls away.
  - **Documents like the second before its onset.** Of the pole's documents like the second (past random documents' 90th
    percentile), 43-45% are like the root too. For a stranger's second at the same distance from the root, 58-64% are.
    Both shares rise one checkpoint before the onset (to 0.50 and 0.69), which the count of second-like documents
    selects (fewer than four pass the strict cutoff there, by the onset's definition).
  - **Other documents before b's onset** (b is the second in 56% of topic poles and arrives first in 36%) are more like
    b than like a matched stranger's b (+0.31 ± 0.03 z, topic). The smaller of their likenesses to the two jobs exceeds
    the same with the stranger's b in place of the pole's by +0.13 ± 0.02 z (topic; code +0.04, token +0.06): a
    precursor of b, of unclear nature.
  - **Passing modes.** A coherent mode of its own (16+ other documents unlike both jobs) at a checkpoint between
    formation and the end occurs in 5.3 ± 1.4% of topic poles and 6.0 ± 1.0% of token mixes (code 2.8 ± 0.8%), against
    3.6 ± 0.3% of controls: a small excess. A topic pole's passing modes are like its group b (0.38 z) and not its a
    (0.00).
  - **Tokens and strings.** In a cohort of poles taken two and three checkpoints before the second's onset and again at
    the end, the share of the second's firing tokens among the root's is +0.02 ± 0.02 higher before (topic). The share
    that shares four letters in a row with a different root firing token is 0.016 ± 0.008 lower before.
  - **A token root.** Paired over checkpoints to step 8k against the end, a topic pole's two groups share slightly more
    of their firing tokens early: 0.26 against 0.21, +0.056 ± 0.021 over the 131 poles with both groups in the top 64
    that early (code and token mixes flat). The controls move the other way, −0.097 ± 0.008: alike groups converge on
    their tokens. A detector shared early by both jobs is one reading; changes in which documents and tokens reach the
    top 64 are another.
- **Drift.** The second's documents at its onset are more like the root than at the end: +0.13 ± 0.02 z for topic mixes,
  +0.01-0.02 for code and token mixes. A weak response enters the top 64 on documents that carry some of the root's
  features, as two additive responses would.
- **Both jobs are served at the end.** At L16-L31, the next tokens after a topic pole's firings appear in its write
  (R-lens, top 64) more than in 32 random poles' writes of its layer, for both groups. The smaller group's excess is
  0.73-0.76 of the larger's (0.69-0.73 over next tokens unique to each group; controls 1.00-1.01). Pooled over the kinds
  of mix, both groups keep an excess whichever arrived first.
- **Two cases.**
  - L26 n9044+: baseball documents hold the pole alone from step 8k to 128k (up to 45 of the 64). Stand mixers and
    dough arrive from 96k, with motors and drives around them. No batter documents come between.
  - L19 n6340+ fires on criminal sentencing and on chilling times in recipes. From 24k to 96k its commonest firing
    token is ` or` ("the death penalty or imprisonment for life", "4 hours or overnight"), and 46-90% of the second's
    firing tokens are among the root's. In the final model it fires on durations in both, six and a half days in jail
    before being charged, at least an hour in the fridge, and 5% are shared: a token root of the kind above.

**OLMo 3 7B: what this suggests.**
- **No relict path the measures can see.** In OLMo 3 7B a mixed pole's second job doesn't show a chain that comes and
  falls away. On average neither job is told apart from strangers at initialization, and both are by the first
  checkpoint, 1,000 steps in, the second more weakly (a third of them already at 0.9). The second then strengthens
  steadily until it reaches the top documents.
- **Prominence more than recruitment.** Through the top 64 alone the history looks like recruitment, a working unit
  taking on a second job. The panel shows the second responding long before it reaches the top, so a top-64 onset mostly
  records a change in prominence, and the solo phases are at least partly a competition for the top. Whether the second
  was taken on before step 1k, refined later, or driven by a feature both jobs share, the panel doesn't say. The bridge
  measures don't agree on an intermediate: passing modes are a little more common than in controls, but they lean to
  one job, and no shared token or string falls away around the second's arrival.
- **Where a relict could still hide.** Within the first thousand steps; as a refinement of a response already there at
  1k; or through local steps near either end that a document embedding doesn't resolve. The one trace in the
  population is the token root.
- **§23's cases.** Units mixed at full strength with fossils of a pruned step, like §23's, would be a tail that this
  population doesn't show.
- **Pythia agrees.** Pythia's census (above) finds no net drift either.

**OLMo 3 7B: limits.**
- One model and one training run.
- Mixes are defined in the final model by an embedding of whole documents. That misses a step within one topic's
  vocabulary or at the level of tokens, and a mode pruned before the end.
- The first checkpoint is at step 1k (about 4B tokens), and they are 1k-16k steps apart to 192k, wider after. A bridge
  inside the first thousand steps, or shorter than a gap, isn't resolved.
- The panel's sets are chosen by the final groups' centroids, and each is scored by its documents' median peak. Its null
  matches one similarity, the sets' mean embedding likeness to the pole's other group, so shared local cues, firing
  positions and the feature itself are left open. Ranks are relative to the strangers: a rising rank is a sharper
  preference, not a larger activation. The cutoff counts 51-82% of a final group's documents as its own at the end.
- No lens was fitted at the checkpoints. The writes are read in the final model only, and their alignment with what
  follows isn't a causal test.

Outputs are in `data/summary/mixed_units_{,history_,writes_,live_}olmo-3-1025-7b.log` and
`data/summary/relict_tops_olmo-3-1025-7b.log`. The top documents, the panel and its peaks stay local (`data/relict/`,
`data/mixed_units/`).

## Open questions

- Whether relict generalization happens as §23 infers. In OLMo 3 7B (§25) a mixed pole's two jobs are both there by
  the first checkpoint, step 1k, with no bridge as the second rises; what happens in the first thousand steps, where the
  only trace is a token root, would need finer early checkpoints (Pythia's are log-spaced to step 512). Whether units
  mixed at full strength with fossils, like §23's, have the same history, and whether a relay of local contexts, each
  related to the next, joins the two ends below what a document embedding resolves. §25's first look at Pythia's
  checkpoints finds no net drift of inputs away from their targets' jobs either, but its verdicts need a manual review,
  labels, onsets after the units form and finer checkpoints. Open too: whether the step that survives is the one its
  data exercises least. Whether a mixed
  unit's two ends grow from one root (a tree) or from separate roots that meet on a shared middle (a merge), as the
  credentials route of §23's baseball unit would need, and which of its routes (credentials or fermentation) carried it.
- §24's census with head inputs, more than one hop back and a second model, and what weight-level quantity, if any, tells
  a related input from an unrelated one (§24 found none among twelve). Whether Pythia's share of unrelated inputs falls
  with size once the judge's rising floor is understood, and how much of it is inputs that feed a mixed target's minor
  mode (§25).
