#!/usr/bin/env python3
"""Retrain the three deep arms and compare them with the committed numbers.

`reproduce.sh` rebuilds the report from committed run artifacts, because the
three arms cost about 135 T4-minutes between them. This is the path that does
not take them on trust: it retrains all nine runs from the same seeds and the
same pinned data, then reports how far each one landed from the figure in
`results/runs/`.

It writes to `runs-retrained/` and never touches `results/runs/`, so a retrain
cannot overwrite the artifacts the document is built from. Compare first,
replace deliberately or not at all.

On the tolerance. A GPU rerun is not expected to be bit-identical and the
script does not demand it. Both encoders aggregate messages with `index_add_`,
every node receives several, and CUDA does not fix the order in which duplicate
indices accumulate, so sums differ in the last bits and the difference grows
over ten epochs of optimisation. The default tolerance is 0.01 AUROC, which is
inside the seed spread the report already quotes (0.006 to 0.014) and so cannot
hide anything the report claims. On CPU, where that ordering is fixed, runs are
bit-identical; scripts/verify_training_determinism.py checks that in a minute.

The shuffled_coords arm is looser still and by design: it redraws its
coordinate permutation on every forward pass, so even its own evaluation is
stochastic. The committed artifacts already show validation AUROC differing
from the epoch log by up to 6e-4 for that reason.

    python scripts/retrain_and_compare.py                  # all nine runs
    python scripts/retrain_and_compare.py --arms full       # just one
    python scripts/retrain_and_compare.py --dry-run         # print the plan
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / "results/runs/biosnap_cluster"
ARMS = {
    "drugban_matched": ["--arch", "drugban_matched"],
    "full": ["--arch", "e3dti", "--ablation", "full"],
    "shuffled_coords": ["--arch", "e3dti", "--ablation", "shuffled_coords"],
}
SEEDS = (1, 2, 3)
TOLERANCE = 0.01
STOCHASTIC_TOLERANCE = 0.03


def committed(arm, seed):
    path = COMMITTED / arm / f"seed_{seed}/results.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing; this is the baseline to compare against")
    return json.loads(path.read_text())


def retrain(arm, seed, out_root, epochs, device, extra):
    command = [
        sys.executable, "train_e3dti.py",
        "--dataset", "biosnap", "--split", "cluster",
        *ARMS[arm], "--seed", str(seed),
        "--epochs", str(epochs), "--device", device,
        "--resume", "--output-root", str(out_root),
        *extra,
    ]
    print("  $ " + " ".join(command[1:]), flush=True)
    started = time.time()
    done = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if done.returncode != 0:
        print(done.stdout[-3000:], file=sys.stderr)
        print(done.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"{arm} seed {seed} failed")
    print(f"  took {(time.time() - started) / 60:.1f} min", flush=True)
    path = out_root / "biosnap_cluster" / arm / f"seed_{seed}/results.json"
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", choices=sorted(ARMS),
                        default=sorted(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=10,
                        help="must match the committed runs to be comparable")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-root", default="runs-retrained")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    parser.add_argument("--deterministic", action="store_true",
                        help="pass --deterministic to each run")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_root = ROOT / args.output_root
    extra = ["--deterministic"] if args.deterministic else []
    plan = [(arm, seed) for arm in args.arms for seed in args.seeds]

    if args.dry_run:
        print(f"would retrain {len(plan)} runs into {out_root}:")
        for arm, seed in plan:
            print(f"  {arm} seed {seed}  (committed test AUROC "
                  f"{committed(arm, seed)['test']['auroc']:.6f})")
        return 0

    if args.epochs != 10:
        print(f"WARNING: --epochs {args.epochs} differs from the committed runs' "
              "10; the comparison below is not like-for-like", file=sys.stderr)

    rows = []
    for arm, seed in plan:
        print(f"\n=== {arm} seed {seed} ===", flush=True)
        fresh = retrain(arm, seed, out_root, args.epochs, args.device, extra)
        old = committed(arm, seed)
        limit = (STOCHASTIC_TOLERANCE if arm == "shuffled_coords"
                 else args.tolerance)
        rows.append({
            "arm": arm, "seed": seed,
            "committed": old["test"]["auroc"],
            "retrained": fresh["test"]["auroc"],
            "delta": fresh["test"]["auroc"] - old["test"]["auroc"],
            "committed_epoch": old["best_epoch"],
            "retrained_epoch": fresh["best_epoch"],
            "tolerance": limit,
            "device_then": old.get("device"),
            "device_now": fresh.get("device"),
        })

    print("\n" + "=" * 78)
    print(f"{'arm':17s}{'seed':>5s}{'committed':>12s}{'retrained':>12s}"
          f"{'delta':>10s}{'tol':>8s}  verdict")
    failures = 0
    for r in rows:
        within = abs(r["delta"]) <= r["tolerance"]
        failures += not within
        print(f"{r['arm']:17s}{r['seed']:5d}{r['committed']:12.6f}"
              f"{r['retrained']:12.6f}{r['delta']:+10.4f}{r['tolerance']:8.3f}"
              f"  {'ok' if within else 'OUTSIDE TOLERANCE'}")

    report = {
        "tolerance": args.tolerance,
        "stochastic_tolerance": STOCHASTIC_TOLERANCE,
        "epochs": args.epochs,
        "deterministic": args.deterministic,
        "runs": rows,
        "outside_tolerance": failures,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "comparison.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out_root / 'comparison.json'}")

    if failures:
        print(f"\n{failures} of {len(rows)} runs landed outside tolerance. That is "
              "a finding, not a crash: record it rather than adjusting the "
              "tolerance to fit.", file=sys.stderr)
        return 1
    print("\nevery retrained arm reproduces its committed figure within tolerance")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
