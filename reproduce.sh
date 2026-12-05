#!/usr/bin/env bash
# Regenerate every number and figure in report/report.docx.
#
#   bash reproduce.sh                  CPU only, ~20 min, no GPU, no API key
#   bash reproduce.sh --with-training  also retrains the nine 10-epoch runs
#                                      (3 deep arms x 3 seeds; GPU, ~135
#                                      T4-minutes) and checks them against the
#                                      committed numbers
#
# The default path rebuilds everything except the deep-model runs, whose per-run
# artifacts are committed, and then proves the training code is reproducible by
# training a scaled-down run twice and comparing it bit for bit. --with-training
# retrains only the nine 10-epoch runs, and wants a GPU to be worth starting.
#
# The 42 50-epoch runs (34.5 RTX PRO 4000 GPU-hours; results/runs_planb/) are
# verified and plotted from committed artifacts by summarize_planb.py and the
# plot scripts, but are NOT retrained by this script, with or without
# --with-training. To retrain them, submit the Slurm array:
#     sbatch slurm/slurm_train_matrix.sh      (reads slurm/matrix_planb.tsv)
set -euo pipefail
cd "$(dirname "$0")"

WITH_TRAINING=0
for arg in "$@"; do
  case "$arg" in
    --with-training) WITH_TRAINING=1 ;;
    -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

TOTAL=5
[ "$WITH_TRAINING" -eq 1 ] && TOTAL=6

echo "== 1/$TOTAL  environment"
if [ -n "${PYTHON:-}" ]; then
  RUN=("$PYTHON")
elif command -v uv >/dev/null 2>&1; then
  uv sync --frozen
  RUN=(uv run python)
else
  RUN=(python3)
  echo "uv not found; falling back to ${RUN[0]} (install deps with: pip install -e .)"
fi

echo "== 2/$TOTAL  data store (downloads the pinned dataset revision, ~90 MB)"
"${RUN[@]}" scripts/build_data_store.py

echo "== 3/$TOTAL  correctness gates"
"${RUN[@]}" -m unittest discover -s tests

echo "== 4/$TOTAL  baselines, audits, then numbers and figures"
"${RUN[@]}" scripts/trivial_baseline.py
"${RUN[@]}" scripts/protein_identity_audit.py
"${RUN[@]}" scripts/control_strength_audit.py
"${RUN[@]}" scripts/selection_set_audit.py
"${RUN[@]}" scripts/conformer_stability_audit.py
"${RUN[@]}" scripts/bootstrap_ci.py --runs results/runs-coldval
"${RUN[@]}" scripts/make_report_numbers.py
"${RUN[@]}" scripts/summarize_planb.py
"${RUN[@]}" scripts/plot_fig1_nature.py
"${RUN[@]}" scripts/plot_fig2_nature.py
# Again, now that numbers.json exists: this module compares the document with
# it, and step 3 can only skip it when a clean-room run has deleted the file.
"${RUN[@]}" -m unittest tests.test_report_matches_numbers

echo "== 5/$TOTAL  is the training code reproducible? (trains twice on CPU, ~1 min)"
"${RUN[@]}" scripts/verify_training_determinism.py --seeds 1 2

if [ "$WITH_TRAINING" -eq 1 ]; then
  echo "== 6/$TOTAL  retraining the nine 10-epoch runs, then comparing (GPU, ~135 min)"
  "${RUN[@]}" scripts/retrain_and_compare.py
fi

cat <<'MSG'

Done.
  report/numbers.json                 every number in the 10-epoch report
  report/planb_summary.json           verified 50-epoch matrix & Novel Target Benchmark summary
  report/figures/*.png                Figures 1, 2, and clean bold Nature-style Figures 1 & 2 (PNG + PDF)
  results/trivial_baseline.json  the trivial baselines, retrained here
  results/protein_identity.json  sequence-identity audit of every split
  results/control_strength.json  how much the geometry controls remove
  results/selection_set.json     what selecting on in-domain validation costs
  results/conformer_stability.json  how stable the drug geometry is
  results/bootstrap_ci.json      protein-clustered intervals for the cold-validation arms
  data/clean/dti.duckdb          queryable store (also Parquet beside it)
MSG

if [ "$WITH_TRAINING" -eq 0 ]; then
cat <<'MSG'

Not retrained on this path: the nine 10-epoch runs (about 135 T4-minutes) and
the 42 50-epoch runs (34.5 GPU-hours). Their per-run artifacts are committed
under results/runs/ and results/runs_planb/. make_report_numbers.py re-verifies
each 10-epoch run's reported best epoch and validation AUROC against that run's
own history.csv and refuses to write numbers.json if they disagree;
summarize_planb.py does the same for the 50-epoch matrix. Step 5 covers the one
thing a committed artifact cannot show: that the training code reproduces its
own numbers from its seed.

To retrain the nine 10-epoch runs, on a machine with a GPU:

    bash reproduce.sh --with-training

or open notebooks/colab_retrain_all.ipynb, which does the same on a free T4 and
prints the comparison. To retrain the 42 50-epoch runs, which this script never
does:

    sbatch slurm/slurm_train_matrix.sh
MSG
else
cat <<'MSG'
  runs-retrained/                the retrained 10-epoch runs and the comparison

Not retrained here: the 42 50-epoch runs (34.5 GPU-hours), which are verified
and plotted from results/runs_planb/. To retrain them:

    sbatch slurm/slurm_train_matrix.sh
MSG
fi
