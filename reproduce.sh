#!/usr/bin/env bash
# Regenerate every number and figure in report/report.pdf.
# CPU only. No GPU, no API key, no secrets. ~10 minutes.
set -euo pipefail
cd "$(dirname "$0")"

echo "== 1/4  environment"
uv sync --frozen

echo "== 2/4  data store (downloads the pinned dataset revision, ~90 MB)"
uv run python scripts/build_data_store.py

echo "== 3/4  correctness gates"
uv run python -m unittest discover -s tests

echo "== 4/4  trivial baselines, then report numbers and figures"
uv run python scripts/trivial_baseline.py
uv run python scripts/make_report_numbers.py

cat <<'MSG'

Done.
  report/numbers.json            every number in the document
  report/figures/*.png           Figures 1 and 2, regenerated
  results/trivial_baseline.json  the trivial baselines, retrained here
  data/clean/dti.duckdb          queryable store (also Parquet beside it)

The three deep-model arms are GPU work and are NOT retrained by this script.
Their raw per-run artifacts are committed under results/runs/ and are what
make_report_numbers.py reads; it re-verifies each run's reported best epoch
and validation AUROC against that run's own history.csv before using it, and
refuses to write numbers.json if they disagree. To retrain them (~135
GPU-minutes on a T4) see docs/results.md.
MSG
