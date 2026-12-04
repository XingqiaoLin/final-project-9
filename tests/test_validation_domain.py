"""The set we select on must resemble the set we report on.

The cluster splits ship no validation file, so one is carved out of
source_train.csv. The shipped carve-out splits rows, which leaves 99.7% of
biosnap/cluster validation rows on a protein that is also in training against
0.0% of test rows. Both the checkpoint and the decision threshold are chosen on
that set, so every selection decision in the project was made in-domain to
support an out-of-domain claim.

`protein_disjoint_carve` moves whole proteins instead. These tests pin the
property that makes it worth having, which is not "it is random" but "its
protein overlap with training matches the test set's", and they pin that it is
a partition of the pool and is keyed to its own seed rather than the training
one.

The real splits need a 90 MB download, so the fixture is a small split tree
shaped like the real one, as in test_store_matches_trainer.
"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from e3dti.data import protein_disjoint_carve, read_splits


def pool(proteins=40, per_protein=10):
    """Rows grouped by protein, both classes inside every protein.

    Both classes per protein matters: a carve-out that took whole proteins out
    of a pool where each protein had one label would leave a single-class
    validation set, and the function is supposed to refuse that rather than
    return it.
    """
    rows = []
    for protein in range(proteins):
        for pair in range(per_protein):
            rows.append(
                {
                    "SMILES": f"C{pair}",
                    "Protein": f"P{protein}",
                    "Y": pair % 2,
                }
            )
    return pd.DataFrame(rows)


def write_fixture(root):
    """cluster has source_train.csv and target_test.csv and no val file."""
    directory = Path(root) / "main/biosnap/cluster"
    directory.mkdir(parents=True)
    pool().to_csv(directory / "source_train.csv", index=False)
    test = pool(proteins=8).assign(Protein=lambda f: "T" + f["Protein"])
    test.to_csv(directory / "target_test.csv", index=False)

    random = Path(root) / "main/biosnap/random"
    random.mkdir(parents=True)
    for name in ("train", "val", "test"):
        pool(proteins=5).to_csv(random / f"{name}.csv", index=False)


class CarveTests(unittest.TestCase):
    def setUp(self):
        self.source = pool()

    def test_no_validation_protein_appears_in_training(self):
        train, validation = protein_disjoint_carve(self.source)
        self.assertTrue(set(validation["Protein"]).isdisjoint(set(train["Protein"])))

    def test_it_is_a_partition_of_the_pool(self):
        """Nothing duplicated into both frames, nothing dropped on the floor."""
        train, validation = protein_disjoint_carve(self.source)
        self.assertEqual(len(train) + len(validation), len(self.source))
        rows = pd.concat([train, validation]).sort_values(
            ["Protein", "SMILES", "Y"]
        ).reset_index(drop=True)
        expected = self.source.sort_values(
            ["Protein", "SMILES", "Y"]
        ).reset_index(drop=True)
        pd.testing.assert_frame_equal(rows, expected)

    def test_it_holds_out_roughly_the_fraction_asked_for(self):
        for fraction in (0.1, 0.2, 0.3):
            _, validation = protein_disjoint_carve(self.source, fraction=fraction)
            share = len(validation) / len(self.source)
            # Whole proteins move, so the share lands on a protein boundary
            # rather than exactly on the target.
            self.assertAlmostEqual(share, fraction, delta=0.05)

    def test_both_classes_survive_in_both_frames(self):
        train, validation = protein_disjoint_carve(self.source)
        self.assertEqual(train["Y"].nunique(), 2)
        self.assertEqual(validation["Y"].nunique(), 2)

    def test_a_single_class_carve_out_is_refused_not_returned(self):
        """One label per protein, so any whole-protein carve-out is one-class."""
        single = pool()
        single["Y"] = (
            single["Protein"].str.removeprefix("P").astype(int) < 20
        ).astype(int)
        # Proteins P0-P19 are all positive and P20-P39 all negative, and a
        # fraction this small takes exactly one protein, so validation cannot
        # contain both classes whichever protein it lands on.
        with self.assertRaises(ValueError):
            protein_disjoint_carve(single, fraction=0.01)

    def test_it_is_keyed_to_its_own_seed(self):
        """Not to the training seed: membership must be identical across seeds
        or the reported spread stops being model variance."""
        first = protein_disjoint_carve(self.source, seed=0)[1]
        again = protein_disjoint_carve(self.source, seed=0)[1]
        other = protein_disjoint_carve(self.source, seed=1)[1]
        self.assertEqual(set(first["Protein"]), set(again["Protein"]))
        self.assertNotEqual(set(first["Protein"]), set(other["Protein"]))

    def test_an_impossible_fraction_is_refused(self):
        for fraction in (0, 1, -0.1, 1.5):
            with self.assertRaises(ValueError):
                protein_disjoint_carve(self.source, fraction=fraction)


class ReadSplitsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        write_fixture(self.directory.name)

    def overlap(self, frames, frame):
        training = set(frames["train"]["Protein"])
        return frames[frame]["Protein"].isin(training).mean()

    def test_the_shipped_carve_out_is_in_domain_and_the_test_set_is_not(self):
        """The defect itself, pinned, so the fix cannot be mistaken for a
        no-op and so a future change to the default is visible here."""
        frames = read_splits(self.directory.name, "biosnap", "cluster")
        self.assertGreater(self.overlap(frames, "val"), 0.9)
        self.assertEqual(self.overlap(frames, "test"), 0.0)

    def test_the_disjoint_carve_out_matches_the_test_condition(self):
        frames = read_splits(
            self.directory.name, "biosnap", "cluster", protein_disjoint_val=True
        )
        self.assertEqual(self.overlap(frames, "val"), 0.0)
        self.assertEqual(self.overlap(frames, "test"), 0.0)

    def test_it_changes_the_validation_set_and_not_the_test_set(self):
        """A selection change must not touch what is being reported on."""
        shipped = read_splits(self.directory.name, "biosnap", "cluster")
        cold = read_splits(
            self.directory.name, "biosnap", "cluster", protein_disjoint_val=True
        )
        pd.testing.assert_frame_equal(shipped["test"], cold["test"])
        self.assertNotEqual(
            set(shipped["val"]["Protein"]), set(cold["val"]["Protein"])
        )

    def test_asking_for_it_on_a_split_that_ships_a_validation_file_is_refused(self):
        """Silently doing nothing would be the worst answer: the run would be
        named _coldval and would not be."""
        with self.assertRaises(ValueError):
            read_splits(
                self.directory.name, "biosnap", "random", protein_disjoint_val=True
            )


if __name__ == "__main__":
    unittest.main()
