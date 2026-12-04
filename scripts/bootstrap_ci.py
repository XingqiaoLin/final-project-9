#!/usr/bin/env python3
"""Confidence intervals for a reported AUROC, clustered by protein.

Seed spread answers one question, "would a rerun land here", and the report
uses it for that. It does not answer the other one, "would a different sample
of proteins land here", and on a cluster split with 901 test pairs over a few
hundred proteins that is the question with the bigger answer. Rows sharing a
protein are not independent, so an ordinary bootstrap over rows understates the
interval; this resamples whole proteins instead.

How much the clustering buys depends on the split, and on this one it is less
than it sounds: BioSNAP cluster's 901 test rows come from 468 proteins, 58.3%
of which contribute exactly one pair. For those the cluster is a single row and
this reduces to an ordinary bootstrap. It still matters for the 41.7% with two
or more, and it can only ever be the more conservative of the two, so it is the
right default. The same count rules something else out: a per-protein, or
macro, AUROC cannot be computed on this split, because a protein with one pair
has no within-protein ranking to score. Pooled AUROC is not a preference here,
it is the only option, and any reading of it should keep in mind that it is
partly a comparison between proteins rather than within them.

It needs per-pair predictions. The nine committed runs predate the trainer
writing them, so this prints what is missing and exits 0 rather than failing: a
reproduction must not break because an optional analysis has nothing to read.
Any run trained from the current code writes predictions.csv, including the
runs the Colab notebooks produce.

    python scripts/bootstrap_ci.py                      # results/runs
    python scripts/bootstrap_ci.py --runs runs-retrained
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RESAMPLES = 2000
# Fixed, so two people running this on the same predictions get the same
# interval. The interval is a property of the predictions, not of the analyst.
BOOTSTRAP_SEED = 0


def cluster_bootstrap(frame, resamples=RESAMPLES, seed=BOOTSTRAP_SEED):
    """Percentile interval for AUROC, resampling proteins rather than rows.

    Returns None when a resample cannot produce both classes often enough for
    the statistic to exist, which is the honest answer for a tiny split rather
    than a number computed on the subset that happened to work.
    """
    generator = np.random.default_rng(seed)
    groups = [group for _, group in frame.groupby("pid", sort=True)]
    scores = []
    for _ in range(resamples):
        picked = generator.integers(0, len(groups), len(groups))
        sample = pd.concat([groups[i] for i in picked], ignore_index=True)
        if sample["y"].nunique() < 2:
            continue
        scores.append(roc_auc_score(sample["y"], sample["p"]))
    if len(scores) < resamples // 2:
        return None
    scores = np.array(scores)
    return {
        "point": float(roc_auc_score(frame["y"], frame["p"])),
        "low": float(np.percentile(scores, 2.5)),
        "high": float(np.percentile(scores, 97.5)),
        "proteins": len(groups),
        "pairs": len(frame),
        "resamples": len(scores),
    }


def paired_bootstrap(left, right, resamples=RESAMPLES, seed=BOOTSTRAP_SEED):
    """Interval for the difference between two arms on the same test rows.

    The same protein resample is applied to both arms, which is what makes the
    interval paired: the arms share a split, so the comparison should not pay
    for variation the two have in common.
    """
    merged = left.merge(right, on=["did", "pid", "y"], suffixes=("_l", "_r"))
    if len(merged) != len(left):
        raise SystemExit(
            f"the two arms do not share their test rows ({len(merged)} of "
            f"{len(left)} matched); they cannot be paired"
        )
    generator = np.random.default_rng(seed)
    groups = [group for _, group in merged.groupby("pid", sort=True)]
    differences = []
    for _ in range(resamples):
        picked = generator.integers(0, len(groups), len(groups))
        sample = pd.concat([groups[i] for i in picked], ignore_index=True)
        if sample["y"].nunique() < 2:
            continue
        differences.append(
            roc_auc_score(sample["y"], sample["p_l"])
            - roc_auc_score(sample["y"], sample["p_r"])
        )
    if not differences:
        return None
    differences = np.array(differences)
    return {
        "point": float(
            roc_auc_score(merged["y"], merged["p_l"])
            - roc_auc_score(merged["y"], merged["p_r"])
        ),
        "low": float(np.percentile(differences, 2.5)),
        "high": float(np.percentile(differences, 97.5)),
        "excludes_zero": bool(
            np.percentile(differences, 2.5) > 0
            or np.percentile(differences, 97.5) < 0
        ),
    }


def arm_mean_paired_bootstrap(left, right, resamples=RESAMPLES, seed=BOOTSTRAP_SEED):
    """Interval on the difference between two arms' THREE-SEED MEANS.

    The per-seed intervals above answer "would this seed's gap survive another
    sample of proteins", and on this split each of them includes zero. That is
    the honest per-seed statement and it is not the claim the report makes: the
    report compares arm means over three seeds. The matching interval therefore
    resamples proteins once and recomputes both arms' three-seed mean AUROC on
    that resample, so seed noise and protein noise are both inside it.

    `left` and `right` are lists of frames, one per seed, all on the same test
    rows.
    """
    key = ["did", "pid", "y"]
    merged = None
    columns = {"left": [], "right": []}
    for side, frames in (("left", left), ("right", right)):
        for index, frame in enumerate(frames):
            name = f"{side}{index}"
            columns[side].append(name)
            piece = frame.rename(columns={"p": name})[key + [name]]
            merged = piece if merged is None else merged.merge(piece, on=key)
    if merged is None or len(merged) != len(left[0]):
        raise SystemExit(
            "the arms do not share their test rows, so their means cannot be "
            "paired"
        )

    def gap(frame):
        means = {
            side: sum(roc_auc_score(frame["y"], frame[c]) for c in names)
            / len(names)
            for side, names in columns.items()
        }
        return means["left"], means["right"], means["left"] - means["right"]

    point_left, point_right, point = gap(merged)
    generator = np.random.default_rng(seed)
    groups = [group for _, group in merged.groupby("pid", sort=True)]
    gaps = []
    for _ in range(resamples):
        picked = generator.integers(0, len(groups), len(groups))
        sample = pd.concat([groups[i] for i in picked], ignore_index=True)
        if sample["y"].nunique() < 2:
            continue
        gaps.append(gap(sample)[2])
    if not gaps:
        return None
    gaps = np.array(gaps)
    return {
        "seeds": len(left),
        "left_mean": float(point_left),
        "right_mean": float(point_right),
        "point": float(point),
        "low": float(np.percentile(gaps, 2.5)),
        "high": float(np.percentile(gaps, 97.5)),
        "share_above_zero": float((gaps > 0).mean()),
        "excludes_zero": bool(np.percentile(gaps, 2.5) > 0),
    }


def load(runs_root):
    """Test-split predictions, keyed by (dataset_split, arm, seed)."""
    found = {}
    for path in sorted(Path(runs_root).glob("*/*/seed_*/predictions.csv")):
        frame = pd.read_csv(path)
        frame = frame[frame["split"] == "test"].reset_index(drop=True)
        seed = int(path.parent.name.removeprefix("seed_"))
        found[(path.parents[2].name, path.parents[1].name, seed)] = frame
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="results/runs")
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--against", default="drugban_matched",
                        help="arm to pair every other arm against")
    args = parser.parse_args()

    runs_root = ROOT / args.runs
    predictions = load(runs_root)
    if not predictions:
        print(
            f"No predictions.csv under {args.runs}. The nine committed runs "
            "were trained before the trainer wrote them, so there is nothing "
            "to interval here; any run from the current code has them, "
            "including the ones the Colab notebooks produce. Nothing is wrong."
        )
        return

    # Say what the clustering is working with, beside the intervals it
    # produces: a reader cannot judge one without the other.
    sizes = next(iter(predictions.values())).groupby("pid").size()
    print(
        f"{int(sizes.sum())} test rows over {len(sizes)} proteins, "
        f"{100 * (sizes == 1).mean():.1f}% of them contributing one pair; for "
        "those the cluster is a single row and this reduces to a row bootstrap"
    )

    report = {"arms": {}, "paired": {}}
    for (dataset, arm, seed), frame in sorted(predictions.items()):
        interval = cluster_bootstrap(frame, args.resamples)
        if interval is None:
            print(f"{dataset} {arm} seed {seed}: too few proteins to bootstrap")
            continue
        report["arms"][f"{dataset}/{arm}/seed_{seed}"] = interval
        print(
            f"{dataset} {arm} seed {seed}: AUROC {interval['point']:.4f} "
            f"[{interval['low']:.4f}, {interval['high']:.4f}] over "
            f"{interval['proteins']} proteins, {interval['pairs']} pairs"
        )

    for (dataset, arm, seed), frame in sorted(predictions.items()):
        reference = predictions.get((dataset, args.against, seed))
        if reference is None or arm == args.against:
            continue
        difference = paired_bootstrap(frame, reference, args.resamples)
        if difference is None:
            continue
        key = f"{dataset}/{arm}-minus-{args.against}/seed_{seed}"
        report["paired"][key] = difference
        verdict = "excludes 0" if difference["excludes_zero"] else "includes 0"
        print(
            f"{dataset} {arm} - {args.against} seed {seed}: "
            f"{difference['point']:+.4f} "
            f"[{difference['low']:+.4f}, {difference['high']:+.4f}] {verdict}"
        )

    # The claim the report makes is about arm means, so give that its own
    # interval rather than leaving a reader to combine three per-seed ones.
    by_arm = {}
    for (dataset, arm, _), frame in sorted(predictions.items()):
        by_arm.setdefault((dataset, arm), []).append(frame)
    for (dataset, arm), frames in sorted(by_arm.items()):
        reference = by_arm.get((dataset, args.against))
        if reference is None or arm == args.against or len(frames) < 2:
            continue
        if len(frames) != len(reference):
            continue
        aggregate = arm_mean_paired_bootstrap(frames, reference, args.resamples)
        if aggregate is None:
            continue
        report["arm_means"] = report.get("arm_means", {})
        report["arm_means"][f"{dataset}/{arm}-minus-{args.against}"] = aggregate
        print(
            f"\n{dataset} {arm} - {args.against}, mean of "
            f"{aggregate['seeds']} seeds: {aggregate['point']:+.4f} "
            f"[{aggregate['low']:+.4f}, {aggregate['high']:+.4f}], "
            f"{100 * aggregate['share_above_zero']:.1f}% of resamples above "
            f"zero ({'excludes' if aggregate['excludes_zero'] else 'includes'}"
            " 0)"
        )

    out = ROOT / "results/bootstrap_ci.json"
    with open(out, "w") as handle:
        json.dump(
            {"runs": args.runs, "resamples": args.resamples, **report},
            handle,
            indent=2,
        )
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
