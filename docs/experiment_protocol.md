# Experiment protocol

## Correctness gates

Do not start full training unless both model tests pass and the split audit has
been recorded with the run. The audit describes the supplied benchmark; it does
not silently remove pairs, because doing so would change comparability.

## Seeds and reporting

Use the same fixed CSV split for every seed. Seeds change initialization,
dropout, and batch order, not train/validation/test membership. Report test
AUROC and AUPRC as mean +/- sample standard deviation, plus the number of seeds.

## The validation set

The cluster splits ship no validation file, so one is carved out of
`source_train.csv`. Two things have gone wrong there, and only the first is
fixed in the committed runs.

**Fixed.** The carve-out once used the training seed as its `random_state`, so
seeds 1/2/3 trained against near-disjoint validation sets and the reported
spread mixed split resampling into model variance. It is pinned to
`VALIDATION_SPLIT_SEED` now and guarded by `tests/test_split_stability.py`.

**Not fixed in the committed runs.** Splitting rows leaves the validation set
in-domain while the test set is not. On biosnap/cluster, 99.7% of validation
rows sit on a protein that is also in training and 94.8% on a drug that is;
for test rows both are 0.0%. The checkpoint and the decision threshold are
both chosen on that set, so every selection decision was made in-domain to
support an out-of-domain claim, which is the objection this project raises
against the random splits.

It is not hypothetical. `scripts/selection_set_audit.py` sweeps the
regularisation of the fingerprint-plus-composition baseline over seven values
under two carve-outs of the same pool:

| carve-out | ranks candidates like test (Spearman) | picks | test AUROC |
|---|---|---|---|
| shipped, rows | **-0.71** | worst in grid | 0.538 |
| protein-disjoint | +0.39 | best in grid | 0.592 |

The selection set alone is worth +0.054 test AUROC, more than the +0.046 this
project reports as its headline. Across the deep arms the same disagreement is
visible: the 2D baseline wins validation by +0.038 and loses test by -0.046.

Both deep arms have now been re-run under `--protein-disjoint-val`, three seeds
each, on one T4, with artifacts under `results/runs-coldval/`. Condition (i)
comes to +0.0505 against the committed +0.0460; both arms lose about 0.01
absolute and E3DTI's selected epoch moves to 7/9/8 from 9/9/10, so the
mechanism is real and the comparison is unaffected. Those runs also carry
per-pair predictions, which gives the project its first protein-clustered
interval: +0.0505, 95% CI [+0.0038, +0.0980], above zero in 98.3% of
resamples, while every per-seed interval includes zero.

`--protein-disjoint-val` carves whole proteins instead. Prefer it for any claim
about unseen targets. It is off by default because the committed runs were made
without it, and it changes split membership, so its runs go to a
`*_coldval` directory and must not be tabulated beside the others. Note when
reporting it that it changes the selection set *and* about 1% of the training
rows, so the comparison is between carve-outs, not selection alone. Residual
drug overlap is unchanged at 94.8%: removing it would cost a large part of a
small training set, and the split clusters on the protein axis.

## Geometry ablations

All E3DTI ablations keep the BAN and decoder fixed. These are controlled E3DTI
ablations, not DrugBAN. There are two families, and they answer different
questions.

**Switch-off family.** `no_drug_3d`, `no_protein_3d`, `no_3d`. Disabling drug
geometry removes distance features and coordinate updates from the drug EGNN.
Disabling protein geometry additionally replaces spatial-nearest protein edges
with sequence-nearest edges.

These remove an input pathway: the RBF features go to zero and the
coordinate-update MLP stops contributing. A drop in score is therefore open to
the objection that the model simply had less to work with, which is the
confound raised in the check-in feedback.

**Shuffle family.** `shuffled_coords`, `shuffled_drug_coords`,
`shuffled_protein_coords`. This is the capacity-matched control. Architecture,
parameter count and every code path are identical to `full`; a fresh random
permutation reassigns the coordinates among the nodes of each graph on every
forward pass, so each molecule keeps its own coordinate set and only the
question of which atom sits where is destroyed. A model that scores the same as
`full` under this ablation was not using the geometry.

Prefer the shuffle family for any claim of the form "3D structure helps".
Report the switch-off family alongside it, not instead of it.

Two caveats to state when reporting the shuffle family:

- It randomises *metric* geometry only. The protein graph's spatial k-NN edges
  are built once from the true coordinates and are not rebuilt, so contact
  topology survives the shuffle. The protein result therefore measures whether
  continuous geometry helps *beyond* the contact graph. The drug graph is fully
  connected, so it carries no such topology and the drug result is clean.

  How much survives is measured, not assumed:
  `scripts/control_strength_audit.py` reports that the retained edges still
  name **99.97%** of long-range Ca contacts (under 8 A, more than 16 apart in
  sequence) across 393 structures, with the worst protein at 95.0%, and that
  31.7% of the spatial edges join residues a sequence model could not have
  placed. So this is not a small residue of geometry: on the protein side the
  shuffle is a control on coordinate values and on nothing else.

  `--scramble-protein-graph` permutes the coordinates *before* the k-NN is
  built, which takes the contact map with them (recovery drops to 4.7%) while
  leaving node count, edge count and parameter count unchanged. It is the
  complete protein control; `--ablation shuffled_coords
  --scramble-protein-graph` is the arm to run for any claim of the form "3D
  structure does not help". The permutation is keyed to the protein id, not to
  the training seed, because the edge set is part of the input.
- Because the permutation is redrawn each forward pass, evaluation of these
  ablations is stochastic. It is seeded and is restored with the rest of the
  RNG state on resume, so a run is reproducible, but the shuffle arms carry an
  extra source of within-run noise that `full` does not.

## What the drug geometry is

Every compound has one ETKDGv3+MMFF94 conformer, generated once. It is a
low-energy guess, not the bound pose, and a second run of the generator returns
a different one. That invites an explanation of the failed condition (ii): if
the stored conformer were arbitrary, the shuffle would be destroying nothing.

`scripts/conformer_stability_audit.py` tests that explanation and it does not
hold. Over 400 compounds, re-generating a conformer moves a typical
interatomic distance by 0.46 A against the shuffle's 3.34, so the control
destroys roughly seven times what re-generation does. The shuffle is removing
something the input really had.

What the same measurement does establish is a ceiling: 26% of atom pairs move
by more than one RBF centre spacing (0.65 A), which is the scale at which the
encoder can tell two distances apart. So about a quarter of the pairwise
geometry is not reproducible at the model's own resolution. Any claim that
fine geometric detail carries signal has to survive that, and it is consistent
with the protein-side result, where what survives the shuffle is the contact
graph rather than the distances on it.

A multi-conformer ensemble is the obvious next step and is not implemented:
it would change the data model everywhere and was out of scope here.

## Official DrugBAN baseline

Use the official repository in a separate legacy environment because its
documented stack uses Python 3.8, PyTorch 1.7.1, DGL, and DGLLife. Do not mix its
dependencies into the E3DTI Python 3.11 environment.

Official in-domain command:

```bash
python main.py --cfg configs/DrugBAN.yaml --data biosnap --split random
```

Before comparing results, make these protocol items identical:

1. CSV rows and split membership.
2. Seeds.
3. Early-stopping metric and patience.
4. Validation-selected decision threshold.
5. AUROC/AUPRC implementations.
6. Whether exact duplicate pairs are retained.

For cluster experiments, do not use `target_test.csv` for both validation and
testing. Create the same stratified 10% source validation split used by E3DTI,
or clearly label the protocols as non-comparable. The official DrugBAN runner's
non-adaptation cross-domain path uses `test_target_dataset` for both validation
and test, so its unmodified output is not a fair comparison to this runner.

Record official DrugBAN results separately as:

```text
runs-drugban/<dataset>_<split>/seed_<seed>/results.json
```

Do not merge DrugBAN and E3DTI tables until the protocol checklist above is
satisfied.
