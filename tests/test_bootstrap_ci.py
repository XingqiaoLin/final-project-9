"""The protein-clustered bootstrap, on predictions whose answer is known.

The committed runs carry no per-pair predictions, so the script that computes
these intervals cannot be exercised on real data from inside this repository.
Shipping it untested would be worse than not shipping it: an interval that is
quietly wrong is more damaging than no interval, because it looks like
evidence.

So the tests construct predictions with a known structure and check the
properties that matter: that the interval brackets the point estimate, that
clustering by protein widens it relative to ignoring the clustering (which is
the entire reason for the script), that a paired comparison of an arm with
itself is exactly zero, and that mismatched rows are refused rather than
silently inner-joined.
"""

import unittest

import numpy as np
import pandas as pd

from scripts.bootstrap_ci import (
    arm_mean_paired_bootstrap,
    cluster_bootstrap,
    paired_bootstrap,
)


def predictions(n_proteins=60, per_protein=8, skill=1.0, seed=0):
    """Rows grouped by protein, with per-protein offsets.

    The offset is what makes rows within a protein dependent: a protein the
    model happens to score high lifts all of its rows together, which is why
    resampling rows understates the uncertainty and resampling proteins does
    not.
    """
    generator = np.random.default_rng(seed)
    rows = []
    for protein in range(n_proteins):
        offset = generator.normal(scale=1.5)
        for pair in range(per_protein):
            label = generator.integers(0, 2)
            score = skill * label + offset + generator.normal(scale=0.5)
            rows.append(
                {
                    "did": f"d{protein}_{pair}",
                    "pid": f"p{protein}",
                    "y": float(label),
                    "p": float(1 / (1 + np.exp(-score))),
                }
            )
    return pd.DataFrame(rows)


class ClusterBootstrapTests(unittest.TestCase):
    def test_the_interval_brackets_the_point_estimate(self):
        result = cluster_bootstrap(predictions(), resamples=400)
        self.assertIsNotNone(result)
        self.assertLessEqual(result["low"], result["point"])
        self.assertGreaterEqual(result["high"], result["point"])

    def test_clustering_by_protein_widens_the_interval(self):
        """If it did not, there would be no reason to prefer it, and the
        script's whole claim is that row resampling is too optimistic here."""
        frame = predictions()
        clustered = cluster_bootstrap(frame, resamples=600)
        # The same computation with every row its own cluster is an ordinary
        # bootstrap over rows.
        unclustered = cluster_bootstrap(
            frame.assign(pid=[f"row{i}" for i in range(len(frame))]),
            resamples=600,
        )
        self.assertGreater(
            clustered["high"] - clustered["low"],
            unclustered["high"] - unclustered["low"],
        )

    def test_it_is_deterministic_given_the_predictions(self):
        """An interval is a property of the data, not of who ran the script."""
        frame = predictions()
        first = cluster_bootstrap(frame, resamples=200)
        again = cluster_bootstrap(frame, resamples=200)
        self.assertEqual(first, again)

    def test_it_reports_the_population_it_resampled(self):
        result = cluster_bootstrap(predictions(n_proteins=25), resamples=200)
        self.assertEqual(result["proteins"], 25)
        self.assertEqual(result["pairs"], 25 * 8)


class PairedBootstrapTests(unittest.TestCase):
    def test_an_arm_against_itself_is_exactly_zero(self):
        frame = predictions()
        result = paired_bootstrap(frame, frame, resamples=200)
        self.assertEqual(result["point"], 0.0)
        self.assertEqual(result["low"], 0.0)
        self.assertEqual(result["high"], 0.0)
        self.assertFalse(result["excludes_zero"])

    def test_a_clearly_better_arm_gives_an_interval_above_zero(self):
        weak = predictions(skill=0.2, seed=1)
        strong = weak.copy()
        strong["p"] = predictions(skill=4.0, seed=1)["p"]
        result = paired_bootstrap(strong, weak, resamples=400)
        self.assertGreater(result["point"], 0)
        self.assertGreater(result["low"], 0)
        self.assertTrue(result["excludes_zero"])

    def test_arms_that_do_not_share_their_rows_are_refused(self):
        """Silently inner-joining would compare two arms on whichever rows
        happened to match, and report it as a paired difference."""
        left = predictions(n_proteins=40)
        right = predictions(n_proteins=40, seed=9)
        right["did"] = right["did"] + "_other"
        with self.assertRaises(SystemExit):
            paired_bootstrap(left, right, resamples=50)


class ArmMeanBootstrapTests(unittest.TestCase):
    """The interval that matches the claim the report actually makes.

    The report compares arm means over three seeds, so the per-seed intervals
    answer a question it does not ask. This one resamples proteins once and
    recomputes both arms' seed-mean AUROC on that resample, which is what puts
    seed noise and protein noise in the same number.
    """

    def seeds(self, skill, n=3, base_seed=0):
        """Three runs of one arm on identical rows, differing only in noise."""
        frames = []
        for offset in range(n):
            frame = predictions(skill=skill, seed=base_seed)
            jitter = np.random.default_rng(100 + offset).normal(
                scale=0.02, size=len(frame)
            )
            frame["p"] = np.clip(frame["p"] + jitter, 0.001, 0.999)
            frames.append(frame)
        return frames

    def test_the_mean_interval_is_tighter_than_the_per_seed_ones(self):
        """The reason for having it: averaging seeds removes seed noise from
        the estimate, so demanding the per-seed intervals exclude zero sets a
        bar the report's own claim never needed to clear."""
        strong, weak = self.seeds(skill=1.2), self.seeds(skill=0.2)
        aggregate = arm_mean_paired_bootstrap(strong, weak, resamples=400)
        per_seed = [
            paired_bootstrap(s, w, resamples=400)
            for s, w in zip(strong, weak)
        ]
        widest = max(p["high"] - p["low"] for p in per_seed)
        self.assertLessEqual(aggregate["high"] - aggregate["low"], widest)

    def test_it_reports_both_arm_means_and_their_difference(self):
        strong, weak = self.seeds(skill=1.2), self.seeds(skill=0.2)
        result = arm_mean_paired_bootstrap(strong, weak, resamples=200)
        self.assertEqual(result["seeds"], 3)
        self.assertAlmostEqual(
            result["point"], result["left_mean"] - result["right_mean"], places=9
        )
        self.assertGreater(result["left_mean"], result["right_mean"])

    def test_an_arm_against_itself_is_exactly_zero(self):
        frames = self.seeds(skill=1.0)
        result = arm_mean_paired_bootstrap(frames, frames, resamples=200)
        self.assertEqual(result["point"], 0.0)
        self.assertFalse(result["excludes_zero"])

    def test_the_share_above_zero_agrees_with_the_bound(self):
        """Two ways of saying the same thing, reported side by side, so a
        disagreement between them is a bug rather than a nuance."""
        strong, weak = self.seeds(skill=1.2), self.seeds(skill=0.2)
        result = arm_mean_paired_bootstrap(strong, weak, resamples=400)
        if result["excludes_zero"]:
            self.assertGreater(result["share_above_zero"], 0.95)

    def test_arms_that_do_not_share_their_rows_are_refused(self):
        strong = self.seeds(skill=1.0)
        weak = self.seeds(skill=1.0, base_seed=9)
        with self.assertRaises(SystemExit):
            arm_mean_paired_bootstrap(strong, weak, resamples=50)


if __name__ == "__main__":
    unittest.main()
