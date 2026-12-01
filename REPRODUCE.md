# Reproducing the written document

One command, CPU only, about ten minutes. No GPU and no API key are needed,
and this bundle contains no secrets.

```bash
uv sync --frozen      # or: pip install -e .
bash reproduce.sh
```

## What it checks

| Step | What it does |
|---|---|
| data store | Downloads `Xingqiao-2002/DTI` **pinned to revision `498c529b`** and builds `data/clean/dti.duckdb` plus Parquet tables |
| tests | 26 correctness gates: batch independence, E(3) invariance, chirality blindness, parameter matching, split stability |
| trivial baselines | Retrains all three from scratch here (prevalence, Morgan fingerprint, fingerprint + AA composition) |
| report numbers | Recomputes every table, paired difference and figure in `report/report.pdf` |

## What it does not do

It does not retrain the three deep arms — that is ~135 GPU-minutes on a T4.
Their raw `results.json` and `history.csv` for all nine runs (3 arms x 3 seeds)
are committed under `results/runs/biosnap_cluster/`, and
`scripts/make_report_numbers.py` re-verifies each run's reported best epoch
against its own `history.csv` before using it, so a tampered or truncated run
is caught rather than trusted. To retrain:

```bash
for seed in 1 2 3; do
  python train_e3dti.py --dataset biosnap --split cluster --seed $seed --epochs 10 \
    --output-root runs                                       # E3DTI full
  python train_e3dti.py --dataset biosnap --split cluster --seed $seed --epochs 10 \
    --arch drugban_matched --output-root runs                # capacity-matched 2D baseline
  python train_e3dti.py --dataset biosnap --split cluster --seed $seed --epochs 10 \
    --ablation shuffled_coords --output-root runs            # geometry control
done
```

## Querying the data store

```python
import duckdb
con = duckdb.connect("data/clean/dti.duckdb", read_only=True)
con.execute("SELECT frame, count(*) FROM pairs "
            "WHERE dataset='biosnap' AND split='cluster' GROUP BY frame").df()
```

Tables: `pairs` (113,816 rows, all six splits), `drugs`, `proteins`,
`structures`, `stereo`. Parquet copies sit beside the database.

## Data licence

Interaction CSVs and RDKit conformers are MIT. The AlphaFold 3 protein
structures are **not** MIT: they carry the AlphaFold 3 Output Terms of Use,
included in the raw download under `data/raw/main/protein_af3/`.
