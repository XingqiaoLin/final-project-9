"""The cluster validation carve-out must not depend on the training seed.

docs/experiment_protocol.md: "Use the same fixed CSV split for every seed.
Seeds change initialization, dropout, and batch order, not train/validation/test
membership."

Before this was enforced, read_splits() passed the training seed as the
random_state of the source_train.csv carve-out, so seeds 1/2/3 produced
near-disjoint validation sets (9 of 977 biosnap/cluster validation pairs were
common to all three).  Seed spread on cluster splits then measured model
variance *and* split-resampling variance together, on exactly the splits that
carry the project's out-of-domain claim.
"""

import inspect
import pathlib
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from e3dti.data import pair_set, read_splits
from train_e3dti import CAP_SEED, stratified_cap


def write_cluster_split(root, n_source=200, n_target=40):
    directory = Path(root) / "main" / "demo" / "cluster"
    directory.mkdir(parents=True)

    # Every (SMILES, Protein) pair is distinct, so a pair appearing in two
    # frames means the split leaked rather than that the fixture repeated one.
    source = pd.DataFrame(
        {
            "SMILES": [f"C{i}" for i in range(n_source)],
            "Protein": [f"PROT{i % 23}" for i in range(n_source)],
            "Y": [i % 2 for i in range(n_source)],
        }
    )
    target = pd.DataFrame(
        {
            "SMILES": [f"N{i}" for i in range(n_target)],
            "Protein": [f"TGT{i % 11}" for i in range(n_target)],
            "Y": [i % 2 for i in range(n_target)],
        }
    )
    source.to_csv(directory / "source_train.csv", index=False)
    target.to_csv(directory / "target_test.csv", index=False)
    return root


class ClusterSplitStabilityTests(unittest.TestCase):
    def test_read_splits_takes_no_seed(self):
        """A seed parameter is how the bug was reintroduced last time."""
        parameters = list(inspect.signature(read_splits).parameters)
        self.assertNotIn(
            "seed",
            parameters,
            "read_splits must not accept a seed: the validation carve-out has "
            "to be identical for every training seed.",
        )

    def test_cluster_validation_membership_is_stable(self):
        with tempfile.TemporaryDirectory() as root:
            write_cluster_split(root)
            first = read_splits(root, "demo", "cluster")
            second = read_splits(root, "demo", "cluster")

            self.assertEqual(pair_set(first["val"]), pair_set(second["val"]))
            self.assertEqual(pair_set(first["train"]), pair_set(second["train"]))

    def test_cluster_train_and_validation_do_not_overlap(self):
        with tempfile.TemporaryDirectory() as root:
            write_cluster_split(root)
            frames = read_splits(root, "demo", "cluster")

            self.assertEqual(
                pair_set(frames["train"]) & pair_set(frames["val"]),
                set(),
                "the carve-out must partition source_train, not sample from it",
            )
            self.assertEqual(
                len(frames["train"]) + len(frames["val"]),
                200,
                "every source_train row must land in exactly one of train/val",
            )


class CapStabilityTests(unittest.TestCase):
    """--max-*-pairs must not make split membership depend on the training seed.

    tests above guard the cluster validation carve-out, which is where this
    project already got caught once. The cap is the same hazard in a quieter
    place: it only applies to the small runs used for smoke tests, so a seed
    sweep over capped runs would report split-resampling variance as model
    variance and nothing would look wrong.
    """

    def setUp(self):
        self.frame = pd.DataFrame({
            "SMILES": [f"C{'C' * (i % 11)}O" for i in range(400)],
            "Protein": ["ACDEFGHIK"[: 3 + i % 6] for i in range(400)],
            "Y": [i % 2 for i in range(400)],
        })

    def rows(self, seed):
        capped = stratified_cap(self.frame, 64, CAP_SEED + seed)
        return set(zip(capped["SMILES"], capped["Protein"], capped["Y"]))

    def test_the_cap_does_not_read_the_training_seed(self):
        """The regression itself: prepare_data must pass CAP_SEED, not args.seed.

        Read as source rather than executed, because reaching that line needs
        the dataset download. A string check is crude but it is the thing that
        broke, and it breaks silently.
        """
        source = pathlib.Path(__file__).resolve().parents[1] / "train_e3dti.py"
        text = source.read_text()
        self.assertIn("stratified_cap(frame, caps[name], CAP_SEED + i)", text)
        self.assertNotIn("stratified_cap(frame, caps[name], args.seed", text)

    def test_the_same_cap_seed_selects_the_same_rows(self):
        self.assertEqual(self.rows(0), self.rows(0))

    def test_different_frames_get_different_subsets(self):
        """The per-frame offset is what stops train, val and test from being
        handed the same subsample of their own frames."""
        self.assertNotEqual(self.rows(0), self.rows(1))

    def test_a_cap_at_or_above_the_frame_size_is_a_no_op(self):
        for maximum in (len(self.frame), len(self.frame) + 10, None):
            kept = stratified_cap(self.frame, maximum, CAP_SEED)
            self.assertEqual(len(kept), len(self.frame))

    def test_a_cap_below_the_class_count_is_refused(self):
        """Silently returning a single-class frame would make AUROC undefined
        several minutes later, inside the first evaluation."""
        with self.assertRaises(ValueError):
            stratified_cap(self.frame, 1, CAP_SEED)

    def test_the_cap_keeps_both_classes_in_proportion(self):
        kept = stratified_cap(self.frame, 64, CAP_SEED)
        self.assertEqual(len(kept), 64)
        self.assertAlmostEqual(kept["Y"].mean(), self.frame["Y"].mean(), places=1)


if __name__ == "__main__":
    unittest.main()
