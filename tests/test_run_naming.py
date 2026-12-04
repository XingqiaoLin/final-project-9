"""One definition of what an experimental arm is called.

The trainer uses `run_arm_name` to lay out `<output_root>/<dataset_split>/<arm>/
seed_N`, and `scripts/summarize_results.py` uses it to group finished runs back
together. Those were separate pieces of logic, and the grouping one read
`config["ablation"]` on its own. That is not enough to identify an arm:
`--arch drugban_matched` records `ablation: "full"` exactly as `--arch e3dti`
does, so the 2D baseline and the 3D model landed in one group and were averaged
into a single mean. The report never came through that path, but the script
ships in the zip and the table it printed looked perfectly normal.

The invariant these tests protect: two configs that are different experiments
must not share an arm name, and a config must name the directory its own run
was written to.
"""

import unittest

from train_e3dti import run_arm_name, run_dataset_name


def config(**overrides):
    base = {
        "dataset": "biosnap", "split": "cluster", "seed": 1,
        "arch": "e3dti", "ablation": "full",
        "drug_chirality": False, "masked_protein_norm": False,
        "clean_splits": False,
    }
    base.update(overrides)
    return base


class ArmNameTests(unittest.TestCase):
    def test_the_baseline_and_the_3d_model_are_not_the_same_arm(self):
        """The regression. Both carry ablation 'full'."""
        self.assertNotEqual(
            run_arm_name(config(arch="e3dti", ablation="full")),
            run_arm_name(config(arch="drugban_matched", ablation="full")),
        )

    def test_every_distinct_experiment_gets_a_distinct_name(self):
        variants = [
            config(arch="e3dti", ablation=a)
            for a in ("full", "no_drug_3d", "no_protein_3d", "no_3d",
                      "shuffled_coords", "shuffled_drug_coords",
                      "shuffled_protein_coords", "shuffled_topology",
                      "shuffled_protein_topology")
        ] + [
            config(arch="drugban"),
            config(arch="drugban_matched"),
            config(arch="drugban_matched", masked_protein_norm=True),
            config(arch="drugban_matched", drug_chirality=True),
            config(arch="e3dti", drug_chirality=True),
            config(arch="e3dti", ablation="shuffled_coords", drug_chirality=True),
        ]
        names = [run_arm_name(c) for c in variants]
        self.assertEqual(len(names), len(set(names)), f"collision in {names}")

    def test_the_masked_norm_run_cannot_overwrite_the_shipped_one(self):
        """--resume treats a present results.json as 'finished', so sharing a
        directory would let one arm silently stand in for the other."""
        plain = run_arm_name(config(arch="drugban_matched"))
        masked = run_arm_name(config(arch="drugban_matched",
                                     masked_protein_norm=True))
        self.assertNotEqual(plain, masked)
        self.assertTrue(masked.endswith("_maskednorm"))

    def test_cleaned_runs_live_in_their_own_dataset_directory(self):
        self.assertNotEqual(
            run_dataset_name(config(clean_splits=False)),
            run_dataset_name(config(clean_splits=True)),
        )

    def test_a_config_missing_the_newer_keys_still_names_an_arm(self):
        """results.json files written before a flag existed have no key for it.
        The grouping script reads those, so absence has to mean off."""
        old = {"dataset": "biosnap", "split": "cluster", "ablation": "full"}
        self.assertEqual(run_arm_name(old), "full")
        self.assertEqual(run_dataset_name(old), "biosnap_cluster")

    def test_the_committed_runs_name_the_directories_they_sit_in(self):
        """The two halves agreeing on real artifacts, not just on fixtures."""
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / "results/runs"
        found = sorted(root.glob("*/*/seed_*/results.json"))
        self.assertEqual(len(found), 9, "expected the nine committed runs")
        for path in found:
            c = json.loads(path.read_text())["config"]
            self.assertEqual(run_arm_name(c), path.parent.parent.name, str(path))
            self.assertEqual(
                run_dataset_name(c), path.parent.parent.parent.name, str(path)
            )


if __name__ == "__main__":
    unittest.main()
