#!/usr/bin/env python3
"""Train the same small run twice and check the two agree bit for bit.

The three deep arms in the report cost about 135 T4-minutes, so `reproduce.sh`
rebuilds the tables from their committed artifacts rather than retraining them.
That leaves one thing unchecked, and it is the thing that matters: whether the
training code is reproducible at all. A committed `results.json` proves a number
was once produced; it does not prove the same code and seed would produce it
again.

So this trains twice, on CPU, with the full pipeline (real dataset, real
splits, real model, real optimiser) scaled down until it finishes in a couple of
minutes, and asserts every reported metric is identical to the last bit. If it
passes, the pipeline is deterministic given its seed, and the only thing
separating a grader from the committed numbers is GPU time.

What it cannot show: that a *CUDA* rerun would be bit-identical. Both encoders
aggregate messages with `index_add_`, every node receives several, and CUDA does
not fix the order in which duplicate indices accumulate. A GPU rerun therefore
lands within roughly 1e-3 of the committed figure rather than on it. That is a
property of float addition on a GPU, not of this code, and it is why the report
quotes three-seed means with a standard deviation rather than single runs to
four decimals.

    python scripts/verify_training_determinism.py
    python scripts/verify_training_determinism.py --seeds 1 2   # also check
                                                                # seeds differ
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Small enough for a laptop, large enough to be the real thing: several
# batches, both classes present, and every code path a full run takes. The cap
# is stratified and keyed to a fixed seed, so it is the same subset each time.
SCALE = [
    "--max-train-pairs", "256",
    "--max-val-pairs", "128",
    "--max-test-pairs", "128",
    "--batch", "8",
    "--dim", "32",
    "--drug-layers", "1",
    "--protein-layers", "1",
    "--epochs", "2",
]

# Everything a run reports. Comparing only AUROC would miss a pipeline that is
# deterministic in its ranking and not in its threshold.
METRICS = ("auroc", "auprc", "loss", "threshold", "accuracy",
           "sensitivity", "specificity", "precision", "f1")


def train(out_root, seed, arch, deterministic):
    command = [
        sys.executable, "train_e3dti.py",
        "--dataset", "biosnap", "--split", "cluster",
        "--arch", arch, "--seed", str(seed),
        "--device", "cpu", "--workers", "0",
        "--output-root", str(out_root),
        *SCALE,
    ]
    if deterministic:
        command.append("--deterministic")
    done = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if done.returncode != 0:
        print(done.stdout[-3000:], file=sys.stderr)
        print(done.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"training failed for seed {seed}")
    found = list(Path(out_root).glob("*/*/seed_*/results.json"))
    if len(found) != 1:
        raise SystemExit(f"expected one results.json, found {len(found)}")
    return json.loads(found[0].read_text())


def compare(left, right, label):
    """Report every metric that differs, rather than stopping at the first."""
    problems = []
    for frame in ("validation", "test"):
        for key in METRICS:
            if key not in left[frame]:
                continue
            a, b = left[frame][key], right[frame][key]
            if a != b:
                problems.append(f"  {frame}.{key}: {a!r} vs {b!r}")
    if left["best_epoch"] != right["best_epoch"]:
        problems.append(
            f"  best_epoch: {left['best_epoch']} vs {right['best_epoch']}")
    if problems:
        print(f"{label}: NOT reproducible", file=sys.stderr)
        print("\n".join(problems), file=sys.stderr)
        return False
    print(f"{label}: identical to the last bit")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--arch", default="e3dti",
                        choices=("e3dti", "drugban", "drugban_matched"))
    parser.add_argument("--deterministic", action="store_true",
                        help="also pass --deterministic to the training runs")
    args = parser.parse_args()

    workdir = Path(tempfile.mkdtemp(prefix="determinism-"))
    ok = True
    results = {}
    try:
        for seed in args.seeds:
            first = train(workdir / f"a{seed}", seed, args.arch, args.deterministic)
            second = train(workdir / f"b{seed}", seed, args.arch, args.deterministic)
            ok &= compare(first, second, f"{args.arch} seed {seed}, run twice")
            results[seed] = first

        # A pipeline that returned the same numbers for every seed would also
        # pass the check above, and would mean the seed was being ignored.
        if len(results) > 1:
            seeds = sorted(results)
            distinct = {round(results[s]["test"]["auroc"], 12) for s in seeds}
            if len(distinct) == 1:
                print("seeds produced identical test AUROC; the seed is not "
                      "reaching the run", file=sys.stderr)
                ok = False
            else:
                print(f"seeds {seeds} differ as they should: "
                      + ", ".join(f"{s}={results[s]['test']['auroc']:.6f}"
                                  for s in seeds))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    print("\ntraining is reproducible on CPU given its seed" if ok else
          "\ntraining is NOT reproducible; do not trust the committed numbers")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
