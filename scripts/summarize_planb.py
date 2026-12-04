#!/usr/bin/env python3
"""Verify and summarize the 50-epoch experiment matrix and Novel Target Benchmark.

Reads committed artifacts under results/runs_planb/ (42 runs) and results/novel/
(42 evaluations), checks every run's reported best_epoch against its history.csv,
computes three-seed means/SDs and paired BioSNAP-cluster differences, and writes
report/planb_summary.json. CPU only, zero external dependencies beyond stdlib +
numpy + pandas.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "results/runs_planb"
NOVEL_DIR = ROOT / "results/novel"
OUT_PATH = ROOT / "report/planb_summary.json"

STOCHASTIC_ARMS = {"shuffled_coords", "shuffled_topology"}
VAL_TOL = 5e-3


def mean_sd(xs: list[float]) -> tuple[float, float]:
    return float(statistics.mean(xs)), float(statistics.stdev(xs) if len(xs) > 1 else 0.0)


def verify_run(ds: str, arm: str, seed: str, res: dict, hist: pd.DataFrame) -> float:
    where = f"{ds}/{arm}/{seed}"
    argmax = int(np.argmax(hist["val_auroc"].values)) + 1
    if argmax != int(res["best_epoch"]):
        raise SystemExit(f"{where}: best_epoch={res['best_epoch']} != history peak {argmax}")
    gap = float(res["validation"]["auroc"] - hist["val_auroc"].max())
    limit = VAL_TOL if arm in STOCHASTIC_ARMS else 1e-6
    if abs(gap) > limit:
        raise SystemExit(f"{where}: val AUROC gap {gap:+.2e} exceeds {limit:.0e}")
    return gap


def main():
    runs_by_ds = defaultdict(lambda: defaultdict(dict))
    total_seconds = 0.0
    n_runs = 0

    for res_path in sorted(RUNS_DIR.rglob("results.json")):
        rel = res_path.relative_to(RUNS_DIR)
        ds, arm, seed_dir = rel.parts[0], rel.parts[1], rel.parts[2]
        seed = int(seed_dir.split("_")[-1])
        res = json.loads(res_path.read_text())
        hist = pd.read_csv(res_path.parent / "history.csv")
        gap = verify_run(ds, arm, seed_dir, res, hist)
        total_seconds += float(res["elapsed_seconds"])
        n_runs += 1
        runs_by_ds[ds][arm][seed] = {
            "best_epoch": int(res["best_epoch"]),
            "epochs_completed": int(len(hist)),
            "val_auroc": float(res["validation"]["auroc"]),
            "test_auroc": float(res["test"]["auroc"]),
            "test_auprc": float(res["test"]["auprc"]),
            "elapsed_seconds": float(res["elapsed_seconds"]),
            "val_auroc_vs_history": gap,
        }

    benchmark_summary = {}
    print("=== 50-epoch benchmark summary (verified against history.csv) ===")
    for ds in sorted(runs_by_ds):
        benchmark_summary[ds] = {}
        print(f"\n[{ds}]")
        for arm in sorted(runs_by_ds[ds]):
            items = [runs_by_ds[ds][arm][s] for s in sorted(runs_by_ds[ds][arm])]
            mv, sv = mean_sd([x["val_auroc"] for x in items])
            mt, st = mean_sd([x["test_auroc"] for x in items])
            ma, sa = mean_sd([x["test_auprc"] for x in items])
            mmin = statistics.mean([x["elapsed_seconds"] / 60.0 for x in items])
            benchmark_summary[ds][arm] = {
                "n_seeds": len(items),
                "val_auroc_mean": mv,
                "val_auroc_sd": sv,
                "test_auroc_mean": mt,
                "test_auroc_sd": st,
                "test_auprc_mean": ma,
                "test_auprc_sd": sa,
                "mean_minutes": mmin,
                "per_seed": {str(s): runs_by_ds[ds][arm][s] for s in sorted(runs_by_ds[ds][arm])},
            }
            print(
                f"  {arm:36s} val={mv:.3f}±{sv:.3f}  test={mt:.3f}±{st:.3f}  "
                f"auprc={ma:.3f}±{sa:.3f}  min/run={mmin:.1f}"
            )

    paired = {}
    bc = runs_by_ds.get("biosnap_cluster", {})
    if "full" in bc:
        print("\n=== Paired BioSNAP-cluster test AUROC differences (full - arm) ===")
        for ref in ("drugban_matched", "drugban_matched_maskednorm", "shuffled_coords", "shuffled_topology", "no_3d"):
            if ref in bc:
                diffs = [bc["full"][s]["test_auroc"] - bc[ref][s]["test_auroc"] for s in (1, 2, 3)]
                m, sd = mean_sd(diffs)
                paired[f"full_minus_{ref}"] = {
                    "per_seed": {str(s): d for s, d in zip((1, 2, 3), diffs)},
                    "mean": m,
                    "sd": sd,
                }
                print(f"  full - {ref:28s}: {m:+.4f} ± {sd:.4f}  per-seed={[round(d, 4) for d in diffs]}")

    novel_summary = {}
    if NOVEL_DIR.exists():
        grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for p in sorted(NOVEL_DIR.rglob("novel_metrics.json")):
            rel = p.relative_to(NOVEL_DIR)
            ds, arm = rel.parts[0], rel.parts[1]
            d = json.loads(p.read_text())
            for subset, m in d["metrics"].items():
                grouped[ds][arm][subset].append((int(d["seed"]), float(m["auroc"]), float(m["auprc"]), int(m["n_pairs"])))

        print("\n=== External Novel Target Benchmark (frozen zero-shot) ===")
        for ds in sorted(grouped):
            novel_summary[ds] = {}
            print(f"\n[{ds}]")
            for arm in sorted(grouped[ds]):
                novel_summary[ds][arm] = {}
                for subset, rows in grouped[ds][arm].items():
                    rows.sort()
                    ma, sa = mean_sd([r[1] for r in rows])
                    mp, sp = mean_sd([r[2] for r in rows])
                    novel_summary[ds][arm][subset] = {
                        "n_pairs": rows[0][3],
                        "auroc_mean": ma,
                        "auroc_sd": sa,
                        "auprc_mean": mp,
                        "auprc_sd": sp,
                        "per_seed_auroc": {str(r[0]): r[1] for r in rows},
                    }
                a = novel_summary[ds][arm]["all"]
                l = novel_summary[ds][arm]["ligand_novel"]
                print(
                    f"  {arm:36s} all={a['auroc_mean']:.3f}±{a['auroc_sd']:.3f}  "
                    f"ligand_novel={l['auroc_mean']:.3f}±{l['auroc_sd']:.3f}"
                )

    payload = {
        "n_runs": n_runs,
        "total_gpu_hours": total_seconds / 3600.0,
        "benchmarks": benchmark_summary,
        "paired_differences_biosnap_cluster": paired,
        "novel_target_benchmark": novel_summary,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {OUT_PATH.relative_to(ROOT)} ({n_runs} runs verified, {total_seconds / 3600.0:.2f} GPU-hours)")


if __name__ == "__main__":
    main()
