# Handoff: state of the deliverables

Written document and zip due **Fri 2026-12-04, 11:59 pm**. Course grace days do
not apply to projects.

Branch `report`, PR #2, discussion in issue #3. This file is the offline copy of
that discussion, kept so it does not live only on GitHub.

## Done and verified

| | |
|---|---|
| Document | `report/report.docx` (submitted as a PDF export), 4 pages plus the contributions paragraph, which the rubric excludes from the limit |
| Regeneration | `uv sync --frozen && bash reproduce.sh`, about 20 CPU-minutes, no GPU and no API key |
| Full regeneration | `bash reproduce.sh --with-training` also retrains the three deep arms and compares them with the committed figures (GPU, ~135 T4-minutes) |
| Verification | unzipped into an empty directory with the venv and every generated file deleted; `numbers.json`, `trivial_baseline.json`, `protein_identity.json` and both figures come back byte-identical |
| Tests | 109, all passing |
| Zip | 147 MB against a 500 MB limit, no secrets, `data/raw` and `data/clean` included |
| Canvas | team agreement, proposal and status check confirmed submitted |

## Reproducibility, which is 5 of the 100 marks

The rubric row reads: "The zip regenerates the reported numbers from its
README; no secrets." The zip section adds that it "must let a grader check your
numbers without contacting you and without an API key" and wants "one notebook
or script that regenerates the numbers and figures in your talk". The page says
nothing either way about retraining models, and nothing about GPUs or runtime.

So the literal bar is a script that regenerates the numbers, which
`reproduce.sh` clears on CPU in twenty minutes. The weaker spot was that the
three deep arms came from committed artifacts, and an artifact shows a number
was once produced rather than that the code still produces it. Two things now
close that.

**Step 5, on every reproduction.** `scripts/verify_training_determinism.py`
trains a scaled-down but otherwise complete run twice on CPU and compares every
reported metric bit for bit, then checks that two different seeds do *not*
agree, which would mean the seed was being ignored. It passes, and it takes a
minute, so the claim "this code reproduces its own numbers from its seed" is
tested on every reproduction rather than asserted.

**The full retrain.** `bash reproduce.sh --with-training`, or
`notebooks/colab_retrain_all.ipynb` on a free T4, retrains all nine runs and
tabulates each against its committed figure. It writes to `runs-retrained/` and
never to `results/runs/`, so a retrain cannot overwrite what the document is
built from.

What we do not claim: that a GPU rerun is bit-identical. Both encoders
aggregate messages with `index_add_`, every node receives several, and CUDA does
not fix the order in which duplicate indices accumulate; ten epochs amplify it.
The comparison tolerance is 0.01 AUROC, inside the seed spread the report
already quotes (0.006 to 0.014), so it cannot hide anything the report claims.
On CPU that order is fixed and runs are exact. `--deterministic` asks torch for
order-independent kernels and fails rather than falling back, and is off by
default because the committed runs were made without it.

**The document checks itself.** `report/numbers.json` is generated;
`report/report.docx` is typed by hand; nothing connected the two, which is how
the prevalence row came to carry its neighbour's AUPRC while the generated file
said otherwise all along. `tests/test_report_matches_numbers.py` now reads the
rendered document and checks every mean and standard deviation in the results
table, all three trivial rows, both prespecified conditions and their per-seed
differences, the split sizes, the store's row counts, the collapse figure, the
overlap shares, the identity audit's figures and medians, the stereocentre
shares and the GPU minutes. Confirmed against the real bug: putting 0.526 back
fails the suite. It also derives the test count from the suite and compares it
with the two places the document states it, because that had gone stale twice,
and checks every figure the document references exists.

Also checked for the "no secrets" half: no `.env`, no keys, no tokens. The only
matches for a secrets scan are the phrases "no API key" and "no secrets" in our
own prose.

## Open items

Three runs are left. Each is one click on a free T4, each has its own notebook,
and they are independent, so any one of them is worth doing alone. They are
listed in the order I would run them.

**Second, worth about 50 GPU-minutes.** Re-run the 2D baseline with
`--masked-protein-norm`. `notebooks/colab_masked_norm.ipynb` does it: set the
Colab runtime to T4 and Run all. It runs both arms, three seeds each, in one
session on one GPU, because comparing a fixed run against the committed CUDA
runs would confound the fix with the hardware. The unmasked arm doubles as a
check on the setup. The last cell prints the verdict, including the case where
condition (i) is overturned.

Why it matters: the baseline's protein CNN computed BatchNorm statistics over
the padded tensor, so during training a protein's features moved with the
longest protein batched beside it. E3DTI uses LayerNorm per node and never had
this, so the arms were matched on capacity to 0.14% but not on normalisation,
and the handicap fell on the arm that lost condition (i). The document reports
+0.046 as an upper bound because of it.

If nobody runs it the document is still correct, because it states the
limitation and the bound.

**DONE, and the answer is reassuring.** `notebooks/colab_cold_validation.ipynb`
has been run: both arms, three seeds, on a T4, artifacts committed under
`results/runs-coldval/`.

**Condition (i) under a protein-disjoint validation set is +0.0505, against
+0.0460 committed.** Per seed +0.0434, +0.0494, +0.0589, same sign throughout.
Both arms lose about 0.01 absolute (E3DTI 0.7134, baseline 0.6629), and the
selected epoch does move, E3DTI taking 7/9/8 where the committed runs took
9/9/10, so the mechanism is real. It does not change the comparison.

It also gave the report its first real confidence interval, because these runs
carry per-pair predictions and the committed nine do not. Resampling proteins,
the gap between the arm means is **+0.0505, 95% CI [+0.0038, +0.0980]**, above
zero in 98.3% of resamples. Narrowly above zero, and the per-seed intervals all
include zero, which the document says in those words.

Two things the Colab run exposed and that are fixed: the notebooks did not
install `edlib`, so five tests failed to import there, and
`test_masking_changes_nothing_in_eval_mode` demanded bit-equality between two
paths that compute the same value differently, which CUDA broke by 3.7e-09. The
tolerance is now float32 noise instead of zero.

### Background on why this run mattered

The cluster splits ship no validation file, so one is carved out of
`source_train.csv` by splitting rows. That leaves **99.7% of biosnap/cluster
validation rows on a protein that is also in training**, and 94.8% on a drug
that is, against 0.0% for test rows on both. The checkpoint and the decision
threshold are both chosen on that set. So every selection decision in the
project was made in-domain to support a claim about pairs where neither entity
has been seen, which is the objection we raise against the random splits.

It is measured, not suspected. `scripts/selection_set_audit.py` sweeps the
regularisation of the fingerprint-plus-composition baseline over seven values
under two carve-outs of the same pool. The in-domain set orders the candidates
anti-correlated with the test set, Spearman -0.71, and picks the worst in the
grid: 0.538 where 0.596 was available. A protein-disjoint carve-out ranks them
+0.39 and picks the best. The selection set alone is worth **+0.054 test
AUROC**, more than our +0.046 headline. The deep arms show the same
disagreement from the other side: the baseline wins validation by +0.038 and
loses test by -0.046.

What the sweep cannot give is the size or the direction on the deep arms, which
select an epoch rather than a regularisation strength.
`--protein-disjoint-val` implements the fix and the notebook runs both arms,
three seeds, about 80 minutes. Honest caveat for whatever we write: the flag
changes the selection set *and* about 1% of the training rows, so it compares
two carve-outs rather than isolating selection.

**Third, worth about an hour.** `notebooks/colab_scrambled_graph.ipynb`, same single click. It runs
`--ablation shuffled_coords --scramble-protein-graph`, three seeds.

Why it matters: the deciding arm of the whole report is the shuffled one, and
on the protein side it is only a partial control. The spatial k-NN edges are
built once from the true coordinates in `e3dti.data.protein_graph` and are
never rebuilt, and each edge keeps its true sequence separation, so the
shuffled model still sees the fold. That is now measured rather than asserted:
`scripts/control_strength_audit.py` finds the surviving edges still name 99.97%
of long-range Ca contacts, worst protein 95.0%, over 393 structures, and that
31.7% of those edges join residues more than 16 apart in sequence. Essentially
the whole contact map survives.

So §5 of the document says only that the coordinate *values* add nothing beyond
the contact graph they were used to build. The new flag permutes the
coordinates before the edges are chosen, which drops contact recovery to 4.7%
at identical node count, edge count and parameter count. Running it decides
between two quite different sentences:

- if the scrambled-graph arm falls well below the shuffled arm, predicted
  structure *does* help on unseen targets, through the fold rather than through
  coordinate values, which is a better result than the document now claims and
  the one that fits predicted structures;
- if it stays level, protein geometry contributes nothing at any resolution and
  the negative half of the conclusion gets stronger.

The notebook's last cell states which happened. Either way the document as it
stands is correct; this widens what it is entitled to say.

**An explanation we tested and had to drop.** The drug geometry is one
arbitrary RDKit conformer per compound, which invites the reading that
condition (ii) failed because there was no stable geometry to destroy. Over 400
compounds, re-generating a conformer moves a typical interatomic distance by
0.46 A against the shuffle's 3.34, so the control removes about seven times
what re-generation does. The explanation does not hold and the document says
so. It does leave a ceiling worth knowing: 26% of atom pairs move by more than
one RBF centre spacing, so a quarter of the pairwise geometry is not stable at
the resolution the encoder reads.

**A capacity detail worth knowing.** `EGNN.forward` returns node features and
discards the updated coordinates, so each branch's final coordinate MLP, 33,280
parameters or 2.02% of E3DTI, takes no gradient. The capacity match therefore
holds at 0.14% on nominal parameters and 2.2% on parameters that can move, with
the baseline the larger model on the second count. That is the direction that
does not flatter us, so the document states both. A test pins it, by taking a
gradient rather than by reading the source.

**Per-pair predictions, now written by every run.** The nine committed runs
store only aggregate metrics, so nobody can put an interval on a reported
AUROC, break it down by protein, or check calibration without retraining on a
GPU. The trainer now writes `predictions.csv` beside `results.json`, and
`scripts/bootstrap_ci.py` turns it into a protein-clustered 95% interval for
each arm and for the paired difference against the baseline. Rows sharing a
protein are not independent, so resampling rows would understate it. Both
notebooks above produce runs it can read, which means either of them also buys
us an interval on that arm. The script is tested against predictions whose
answer is known, since the committed runs cannot exercise it.

**Two reviews, neither blocking.** The contributions paragraph is the last
paragraph of the document, written from the task table in `README.md`; correct
it if anyone's part is wrong, since individual scores can be adjusted from it.
And if anyone knows which bars in the six-benchmark chart were our runs rather
than quoted from the DrugBAN paper, the sourceable half can go back in.

**Lower priority.** Rebuilding the protein k-NN edges from shuffled coordinates
would close the one loophole in the geometry control: the shuffle randomises
which residue holds which coordinate but leaves the contact graph intact, so the
precise claim is that geometry beyond the contact graph contributes nothing.

## The result, as the document states it

BioSNAP cluster, three seeds, 10 epochs, matched capacity and matched budget.

| Arm | validation AUROC | test AUROC |
|---|---|---|
| Fingerprint + AA composition (trivial) | 0.674 | 0.530 |
| DrugBAN matched (2D) | 0.885 ± 0.002 | 0.678 ± 0.006 |
| E3DTI full (3D) | 0.847 ± 0.004 | 0.723 ± 0.009 |
| E3DTI, coordinates shuffled | 0.849 ± 0.003 | 0.711 ± 0.014 |

Condition (i), beat the capacity-matched baseline, passed at +0.046 with the
same sign on every seed. Condition (ii), beat the shuffled arm by more than seed
spread, failed at +0.0128 against a paired SD of 0.0193. Both conditions were
fixed before any test number was looked at.

## Things a reader of the talk should be told

**The talk's results table is superseded and its control arm has the opposite
sign.** The talk reported one seed: baseline 0.6590, full 0.7085, shuffled
0.7267, shuffled ahead by 0.018. The document reports three seeds with full
ahead by 0.0128. The slide's runs predate the validation-carve-out fix, and
every cluster run made before that fix was discarded and re-run. The verdict is
unchanged either way, since a difference that far inside the seed spread is not
interpretable. No number from that slide should be quoted.

**The sequence-identity audit is reproducible here now and agrees with the
slide.** `scripts/protein_identity_audit.py`, global alignment with gaps
charged, three CPU-minutes inside `reproduce.sh`.

| split | ≥50% identity | ≥90% | exactly identical | median |
|---|---|---|---|---|
| biosnap/random | 99.9% | 99.9% | 99.9% | 1.00 |
| biosnap/cluster | 18.6% | 0.0% | 0.0% | 0.32 |
| bindingdb/random | 94.4% | 91.2% | 88.0% | 1.00 |
| bindingdb/cluster | 23.6% | 0.0% | 0.0% | 0.38 |
| human/random | 82.7% | 78.1% | 78.0% | 1.00 |
| human/cold | 44.9% | 29.5% | 29.0% | 0.43 |

18.6% against the slide's 17%, from a different metric, so the slide holds. Two
results fell out of rebuilding it. No cluster-split test protein reaches 90%
identity to anything trained or tuned on, so the headline rests on targets held
apart by similarity and not only by string equality. And 29% of `human/cold`
test proteins are byte-identical to a protein in its own train or validation
frames, despite that split reporting 0.0% training overlap.

**The six-benchmark bar chart is withdrawn rather than reprinted.** Its
in-domain bars sit on DrugBAN's published values (BindingDB 0.960 against
0.960±0.001, Human 0.983 against a published "≫0.98") while its cluster bars
match neither those nor any run we hold (0.563 and 0.539 against published
0.654±0.023 and 0.575±0.025). No committed artifact reproduces either set, and
`docs/experiment_protocol.md` forbids mixing measured with quoted values in one
chart. Nothing in the document depends on it.

**Cost of the full matrix.** The talk said 277 GPU-hours, from a pre-run
estimate of 4.6 min/epoch. The measured rate is 12.8 ms per
training-pair-epoch, which puts the 72-run matrix at 178.5 hours. The document
says 180 and says where the 277 came from. The slides are left as delivered.

## Corrections made to the document

- Prevalence baseline test AUPRC was 0.526, the value from the row below it. A
  constant score cannot rank, so its AUPRC is the test positive rate, 0.503.
- RDKit is pinned at 2026.09.3, not 2026.03.3.
- Section 7 and `reproduce.sh` both claimed the generator re-verifies each run's
  best epoch against its own history. Nothing compared them. It does now and
  refuses to write `numbers.json` on a mismatch.
- The three trivial-baseline rows were the only numbers not coming from
  `numbers.json`, which is how the 0.526 got in. They come from it now.
- Data (25 points) asks that measured and filled values be kept apart and the
  document did not say which was which. One column is measured, the interaction
  label; everything else is predicted or computed; no value anywhere is filled
  in, since a missing structure dropped its row rather than taking a default.
- Integration (15 points) asks for a failure case shown and explained, and ours
  were categorical. There is now a named one, below.

## The named failure case

BindingDB carries both enantiomers of 2-phenylcyclopropan-1-amine,
`N[C@H]1C[C@@H]1c1ccccc1` and `N[C@@H]1C[C@H]1c1ccccc1`, against the same
protein, one labelled active and one inactive. Reflecting either conformer moves
atoms by up to 6.44 Å and leaves the interatomic distance matrix exactly
unchanged, so the drug encoder returns a bit-identical embedding: maximum
difference 0.000000 with every non-stereo feature held equal. The model has to
score the two alike and is guaranteed to get one wrong, whatever it has learned.
`--drug-chirality` separates them, difference 1.33, which is what makes the
diagnosis testable. `tests/test_chirality.py` pins it on the real molecules.

A first candidate pair was wrong and is worth recording as a near miss: two
stereoisomer specifications of one skeleton with different numbers of defined
centres. Those are diastereomers, whose distance geometry genuinely differs, so
the blindness argument would not have held. The committed case is a true mirror
image, confirmed by inverting every tetrahedral tag.

## Latent bugs now under test

Nothing was checking any of these before.

- `--max-*-pairs` keyed its subsample to the training seed, so a capped seed
  sweep would have reported split-resampling variance as model variance. Same
  bug class as the validation carve-out, in a place nobody audits, since caps
  apply only to smoke runs. Now keyed to a fixed `CAP_SEED`.
- `build_data_store.read_split` duplicates `e3dti.data.read_splits` so the store
  can be rebuilt without torch, and nothing tied them together. They agree on
  all 18 frames.
- Nothing checked that `drug_graph`'s eight integer columns stay inside the
  embedding widths `model.py` declares.
- The baseline's protein CNN padding independence held in `eval()` but not in
  `train()`, which is why the original test passed.
- The generator wrote figures without creating `report/figures` first, so a
  clean-room check of the reproduction path failed after doing all the work.
- The arm name was written out by hand in three places: the trainer, the
  Kaggle matrix runner and `summarize_results.py`. Each copy had drifted
  differently. `summarize_results.py` grouped on `ablation` alone, and
  `--arch drugban_matched` records `ablation: "full"` exactly as `--arch e3dti`
  does, so it averaged the 2D baseline and the 3D model into one row and
  printed an ordinary-looking table. The matrix runner's copy predated
  `--masked-protein-norm` and left the suffix off, so a masked-norm entry would
  have been looked up at the shipped run's path, found that run's
  `results.json`, and been skipped as finished. Both now call
  `train_e3dti.run_arm_name`, and a test checks the nine committed runs name
  the directories they sit in.
- `scripts/finalize_run.py` marks a recovered partial run `finalized_early` so
  it "can never be mistaken for a completed run when tabulated". Nothing was
  checking the flag. The generator now refuses such a run, because it had a
  shorter budget than the arm it would be averaged into.
- The sequence-identity screen used `(max_len - distance) / max_len` as an
  upper bound on identity. It is a lower bound: identity is
  `1 - distance / alignment_length` and alignment length can exceed `max_len`,
  so the quantity rises with it. The screen therefore pruned candidates that
  would have won, and which ones depended on dictionary iteration order, so the
  audit's own output differed between runs. Caught by rebuilding the report in
  a clean directory and finding the output no longer matched the committed copy.
  Two sound ceilings replace it. The headline figures were unaffected; the
  medians moved from 0.31 and 0.37 to 0.32 and 0.38.
- Sequence identity is not symmetric, which was an assumption rather than a
  finding until a test failed on it: several alignments can share the minimum
  edit distance while differing in length, and edlib returns one of them, so
  swapping the pair moves identity by a point or two. The audit always passes
  the test protein as the query, and that convention is now stated and pinned.

## Earlier findings, still relevant

- `.gitignore`'s `runs*/` matches at any depth, so `results/runs/` was ignored
  and the first push of this branch contained a report nothing in the repo could
  regenerate. Caught by the clean-room unzip; running `reproduce.sh` in the
  working tree would never have caught it.
- `human/cold` reports 0.0% protein overlap with training while 60 of its 123
  validation proteins are also test proteins, covering 41.5% of its test rows.
  `--clean-splits` does not fix it, because it removes shared pairs rather than
  shared entities. Both cluster splits are clean.
- There was no trivial baseline. Fingerprint plus amino-acid composition scores
  0.530 test AUROC against 0.674 on validation, near chance out of domain.
