#!/usr/bin/env bash
# Regenerate every number and figure in report/report.pdf.
#
#   bash reproduce.sh                  CPU only, ~20 min, no GPU, no API key
#   bash reproduce.sh --with-training  also retrains the three deep arms (GPU,
#                                      ~135 T4-minutes) and checks the result
#                                      against the committed numbers
#
# The default path rebuilds everything except the three deep arms, whose per-run
# artifacts are committed, and then proves the training code is reproducible by
# training a scaled-down run twice and comparing it bit for bit. --with-training
# removes the "except", and wants a GPU to be worth starting.
set -euo pipefail
cd "$(dirname "$0")"

WITH_TRAINING=0
for arg in "$@"; do
  case "$arg" in
    --with-training) WITH_TRAINING=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

TOTAL=5
[ "$WITH_TRAINING" -eq 1 ] && TOTAL=6

echo "== 1/$TOTAL  environment"
uv sync --frozen

echo "== 2/$TOTAL  data store (downloads the pinned dataset revision, ~90 MB)"
uv run python scripts/build_data_store.py

echo "== 3/$TOTAL  correctness gates"
uv run python -m unittest discover -s tests

echo "== 4/$TOTAL  baselines, audits, then numbers and figures"
uv run python scripts/trivial_baseline.py
uv run python scripts/protein_identity_audit.py
uv run python scripts/control_strength_audit.py
uv run python scripts/selection_set_audit.py
uv run python scripts/conformer_stability_audit.py
uv run python scripts/bootstrap_ci.py --runs results/runs-coldval
uv run python scripts/make_report_numbers.py
# Again, now that numbers.json exists: this module compares the document with
# it, and step 3 can only skip it when a clean-room run has deleted the file.
uv run python -m unittest tests.test_report_matches_numbers

echo "== 5/$TOTAL  is the training code reproducible? (trains twice on CPU, ~1 min)"
uv run python scripts/verify_training_determinism.py --seeds 1 2

if [ "$WITH_TRAINING" -eq 1 ]; then
  echo "== 6/$TOTAL  retraining the three deep arms, then comparing (GPU, ~135 min)"
  uv run python scripts/retrain_and_compare.py
fi

cat <<'MSG'

Done.
  report/numbers.json            every number in the document
  report/figures/*.png           Figures 1 and 2, regenerated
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

Not retrained on this path: the three deep arms, about 135 T4-minutes. Their
per-run artifacts are committed under results/runs/ and are what
make_report_numbers.py reads; it re-verifies each run's reported best epoch and
validation AUROC against that run's own history.csv and refuses to write
numbers.json if they disagree. Step 5 covers the one thing a committed artifact
cannot show: that the training code reproduces its own numbers from its seed.

For the whole thing including training, on a machine with a GPU:

    bash reproduce.sh --with-training

or open notebooks/colab_retrain_all.ipynb, which does the same on a free T4 and
prints the comparison.
MSG
else
cat <<'MSG'
  runs-retrained/                the retrained arms and the comparison
MSG
fi
