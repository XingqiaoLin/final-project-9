#!/usr/bin/env python3
"""Aggregate results.json files as mean +/- sample standard deviation.

Arms are named by train_e3dti.run_arm_name rather than by reading `ablation`
out of the config. Reading `ablation` was wrong: `--arch drugban_matched`
records `ablation: "full"` just as `--arch e3dti` does, so the 2D baseline and
the 3D model were grouped together and averaged into one row. The table still
looked like a table.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_e3dti import run_arm_name, run_dataset_name  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs", default="runs",
        help="directory holding <dataset_split>/<arm>/seed_*/results.json")
    parser.add_argument(
        "--out", help="where to write the CSV (default: <runs>/summary.csv)")
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.runs)
    rows = []
    for path in sorted(root.glob("*/*/seed_*/results.json")):
        result = json.loads(path.read_text())
        config = result["config"]
        rows.append({
            "dataset_split": run_dataset_name(config),
            "arm": run_arm_name(config),
            "seed": config["seed"],
            "epochs": config["epochs"],
            "auroc": result["test"]["auroc"],
            "auprc": result["test"]["auprc"],
        })

    if not rows:
        raise SystemExit(f"No {root}/*/*/seed_*/results.json files found")

    frame = pd.DataFrame(rows)

    # Averaging across different epoch budgets would compare runs that were
    # never comparable, which is the whole point of the matched-budget design.
    mixed = (frame.groupby(["dataset_split", "arm"])["epochs"].nunique() > 1)
    for (dataset_split, arm) in mixed[mixed].index:
        print(f"WARNING: {dataset_split}/{arm} mixes epoch budgets "
              f"{sorted(frame[(frame.dataset_split == dataset_split) & (frame.arm == arm)].epochs.unique())}; "
              "these are not one arm", file=sys.stderr)

    summary = (
        frame.groupby(["dataset_split", "arm"])[["auroc", "auprc"]]
        .agg(["count", "mean", "std"])
        .reset_index()
    )
    out = Path(args.out) if args.out else root / "summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    print(summary.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
