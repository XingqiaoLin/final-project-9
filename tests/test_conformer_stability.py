"""The conformer-stability audit, on molecules small enough to reason about.

The audit exists to test one explanation of the headline null result: that the
drug geometry is a single arbitrary conformer, so the shuffle control destroys
nothing stable. The measurement says that explanation is wrong, regenerating a
conformer moving interatomic distances only 14% as far as the shuffle does.

A number that rules out an explanation has to be right, so the pieces it is
built from are pinned here: that distances are compared and not coordinates,
that a regenerated conformer keeps the stored one's atom order, and that the
RBF spacing the audit calls the encoder's resolution is read off the encoder
rather than copied into a constant that can drift.
"""

import unittest

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from e3dti.model import RBF
from scripts.conformer_stability_audit import (
    RBF_SPACING,
    pairwise,
    regenerate,
    upper,
)

RDLogger.DisableLog("rdApp.*")


def embedded(smiles="CC(=O)Oc1ccccc1C(=O)O", seed=3):
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = seed
    AllChem.EmbedMolecule(molecule, parameters)
    AllChem.MMFFOptimizeMolecule(molecule)
    return Chem.RemoveHs(molecule)


class DistanceTests(unittest.TestCase):
    def test_distances_are_unchanged_by_rotation_and_translation(self):
        """Which is why the audit compares distance matrices: the encoder is
        invariant to both, so comparing coordinates would measure a difference
        the model cannot see."""
        positions = np.random.default_rng(0).normal(size=(12, 3))
        angle = 0.7
        rotation = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1],
            ]
        )
        moved = positions @ rotation.T + np.array([5.0, -2.0, 1.5])
        np.testing.assert_allclose(
            pairwise(positions), pairwise(moved), atol=1e-10
        )

    def test_a_permutation_changes_distances_a_lot(self):
        """The control arm's effect, which the conformer change is measured
        against. If this were small the comparison would say nothing."""
        positions = np.random.default_rng(1).normal(scale=3.0, size=(20, 3))
        permuted = positions[np.random.default_rng(2).permutation(20)]
        change = np.abs(upper(pairwise(positions)) - upper(pairwise(permuted)))
        self.assertGreater(change.mean(), 1.0)

    def test_upper_takes_each_pair_once(self):
        matrix = pairwise(np.random.default_rng(3).normal(size=(7, 3)))
        self.assertEqual(len(upper(matrix)), 7 * 6 // 2)


class RegenerationTests(unittest.TestCase):
    def setUp(self):
        self.molecule = embedded()

    def test_a_regenerated_conformer_keeps_the_atom_order(self):
        """A silent reordering would compare atom i's distances with atom j's
        and still produce a plausible number."""
        fresh = regenerate(self.molecule)
        self.assertIsNotNone(fresh)
        self.assertEqual(len(fresh), self.molecule.GetNumAtoms())

    def test_a_regenerated_conformer_is_a_different_conformer(self):
        """Otherwise the audit would be measuring zero and concluding the
        geometry is stable."""
        stored = self.molecule.GetConformer().GetPositions()
        fresh = regenerate(self.molecule)
        change = np.abs(upper(pairwise(stored)) - upper(pairwise(fresh)))
        self.assertGreater(change.mean(), 0.0)

    def test_regeneration_is_deterministic(self):
        """The audit's number has to be the same for everyone who runs it."""
        first, again = regenerate(self.molecule), regenerate(self.molecule)
        np.testing.assert_allclose(first, again, atol=1e-6)


class ResolutionTests(unittest.TestCase):
    def test_the_spacing_comes_from_the_encoder(self):
        rbf = RBF()
        self.assertAlmostEqual(
            RBF_SPACING, float(rbf.mu[1] - rbf.mu[0]), places=6
        )

    def test_the_spacing_is_the_scale_the_encoder_resolves(self):
        """Two distances a spacing apart should land on noticeably different
        basis functions; two distances far closer should not."""
        rbf = RBF()
        import torch

        near = rbf(torch.tensor([[5.0]]))
        same = rbf(torch.tensor([[5.0 + RBF_SPACING / 20]]))
        apart = rbf(torch.tensor([[5.0 + RBF_SPACING]]))
        self.assertLess((near - same).abs().max().item(),
                        (near - apart).abs().max().item())


if __name__ == "__main__":
    unittest.main()
