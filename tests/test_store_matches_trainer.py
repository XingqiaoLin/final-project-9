"""The data store and the trainer must carve the same validation set.

scripts/build_data_store.py deliberately duplicates e3dti.data.read_splits
rather than importing it, so the store can be rebuilt on a machine with no
torch. The cost of that choice is two copies of the one piece of logic that
decides which rows are training and which are validation -- and the cluster
splits ship no validation file, so that logic is a seeded carve-out, not a file
read.

If the copies drift, nothing fails loudly. The runs would train on one split and
every count in the written document would describe another, including the
trivial baselines, which read the store while the deep arms read the trainer.
The two would still sit in the same table.

The real splits need a 90 MB download, so this builds a small split tree on disk
instead and checks the two functions agree row for row on it.
"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from e3dti.data import VALIDATION_SPLIT_SEED, read_splits


def _load_store_module():
    """Import scripts/build_data_store.py by path; `scripts` is not a package."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts/build_data_store.py"
    spec = importlib.util.spec_from_file_location("build_data_store", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_fixture(root):
    """A split tree shaped like the real one: cluster has no validation file."""
    rows = [
        {"SMILES": f"C{'C' * (i % 7)}O", "Protein": "ACDEFGHIK"[: 3 + i % 6], "Y": i % 2}
        for i in range(400)
    ]
    frame = pd.DataFrame(rows)
    cluster = root / "main/biosnap/cluster"
    cluster.mkdir(parents=True)
    frame.iloc[:300].to_csv(cluster / "source_train.csv", index=False)
    frame.iloc[300:].to_csv(cluster / "target_test.csv", index=False)

    random = root / "main/biosnap/random"
    random.mkdir(parents=True)
    for name, chunk in [
        ("train", frame.iloc[:200]),
        ("val", frame.iloc[200:300]),
        ("test", frame.iloc[300:]),
    ]:
        chunk.to_csv(random / f"{name}.csv", index=False)


class StoreMatchesTrainerTests(unittest.TestCase):
    def setUp(self):
        self.store = _load_store_module()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_fixture(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def assert_same(self, split):
        trainer = read_splits(self.root, "biosnap", split)
        store = self.store.read_split(self.root, "biosnap", split)
        self.assertEqual(sorted(trainer), sorted(store))
        for frame in trainer:
            left = trainer[frame][["SMILES", "Protein", "Y"]].reset_index(drop=True)
            right = store[frame][["SMILES", "Protein", "Y"]].reset_index(drop=True)
            pd.testing.assert_frame_equal(
                left,
                right,
                obj=f"biosnap/{split}/{frame}: the store and the trainer "
                "disagree about which rows this frame holds",
            )

    def test_the_cluster_carve_out_is_identical(self):
        """The case that matters: there is no validation file to agree on, so
        agreement rests entirely on the two copies of the carve-out."""
        self.assert_same("cluster")

    def test_the_read_from_file_splits_are_identical(self):
        self.assert_same("random")

    def test_both_copies_use_the_same_validation_seed(self):
        """A drifting seed is the cheapest way for these to come apart, and it
        would look like nothing: both sides would still be seeded and stable."""
        self.assertEqual(VALIDATION_SPLIT_SEED, self.store.VALIDATION_SPLIT_SEED)


if __name__ == "__main__":
    unittest.main()
