"""What the geometry controls actually remove, pinned as tests.

Two claims in the report are claims about the controls themselves rather than
about any run, so they can be checked here instead of on a GPU:

1. The in-model coordinate shuffle leaves the protein contact map intact,
   because the spatial k-NN edges were chosen before the shuffle and are not
   rebuilt. A reader could take "coordinates shuffled" to mean the protein
   geometry is gone, and it is not.
2. --scramble-protein-graph removes it, by permuting the coordinates before the
   edges are chosen, while keeping node count, edge count and every tensor
   shape the same so capacity stays matched.

The numbers themselves are measured over the real structures by
scripts/control_strength_audit.py. These tests use a synthetic helix-like
structure so they need no download and no network.
"""

import unittest

import numpy as np
import torch

from e3dti.data import K_NEIGHBORS, protein_graph
from e3dti.model import E3DTI, DrugBAN2D


def synthetic_protein(strands=10, strand=20, seed=0):
    """A chain folded back on itself, the way a beta sheet is.

    The fold is what matters: a residue's spatial neighbours include residues
    from the strands either side of its own, which are 20 to 39 positions away
    along the chain. A straight or loosely coiled chain would have spatial
    neighbours that are also its sequence neighbours, and then there would be no
    tertiary structure for a control to remove. Spacings are the real ones, 3.8
    A between consecutive Ca atoms and 4.8 A between strands.
    """
    generator = np.random.default_rng(seed)
    points = []
    for s in range(strands):
        along = np.arange(strand) * 3.8
        if s % 2:
            along = along[::-1]
        points.append(np.stack([along, np.full(strand, s * 4.8), np.zeros(strand)], 1))
    xyz = np.concatenate(points).astype(np.float32)
    xyz += generator.normal(scale=0.15, size=xyz.shape).astype(np.float32)
    n = len(xyz)
    sequence = "".join(generator.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=n))
    plddt = generator.uniform(60, 95, size=n).astype(np.float32)
    return sequence, xyz, plddt


def long_range_contacts(xyz, cutoff=8.0):
    position = torch.tensor(xyz)
    distance = torch.cdist(position, position)
    index = torch.arange(len(position))
    far = (index[:, None] - index[None, :]).abs() > K_NEIGHBORS
    return ((distance < cutoff) & far).nonzero().tolist()


def share_named(graph, contacts):
    edges = set(map(tuple, graph["edge"].t().tolist()))
    if not contacts:
        raise AssertionError("the synthetic structure has no long-range contacts")
    named = sum(1 for i, j in contacts if (i, j) in edges or (j, i) in edges)
    return named / len(contacts)


class ShuffleLeavesTheContactMapTests(unittest.TestCase):
    def setUp(self):
        self.sequence, self.xyz, self.plddt = synthetic_protein()
        self.contacts = long_range_contacts(self.xyz)

    def test_the_spatial_edges_name_the_long_range_contacts(self):
        """Which is why the in-model shuffle is only a partial control: it never
        touches these edges."""
        graph = protein_graph(self.sequence, self.xyz, self.plddt)
        self.assertGreater(share_named(graph, self.contacts), 0.9)

    def test_the_spatial_topology_is_not_the_sequence_topology(self):
        """If it were, there would be no structural information to control for."""
        spatial = protein_graph(self.sequence, self.xyz, self.plddt)
        sequential = protein_graph(
            self.sequence, self.xyz, self.plddt, geometry_neighbors=False
        )
        a = set(map(tuple, spatial["edge"].t().tolist()))
        b = set(map(tuple, sequential["edge"].t().tolist()))
        self.assertLess(len(a & b) / len(a | b), 0.8)

    def test_scrambling_the_graph_removes_the_contact_map(self):
        scrambled = protein_graph(
            self.sequence, self.xyz, self.plddt, scramble_seed=11
        )
        self.assertLess(share_named(scrambled, self.contacts), 0.3)

    def test_scrambling_keeps_capacity_and_shapes_identical(self):
        """The point of a control is that only the thing under test changes."""
        plain = protein_graph(self.sequence, self.xyz, self.plddt)
        scrambled = protein_graph(
            self.sequence, self.xyz, self.plddt, scramble_seed=11
        )
        self.assertEqual(set(plain), set(scrambled))
        for key in plain:
            self.assertEqual(
                plain[key].shape, scrambled[key].shape, f"{key} changed shape"
            )
        # Node identity, and so every node feature, is untouched: only the
        # coordinates attached to the nodes move.
        torch.testing.assert_close(plain["feat"], scrambled["feat"])
        torch.testing.assert_close(plain["plddt"], scrambled["plddt"])

    def test_scrambling_is_keyed_to_the_protein_not_to_chance(self):
        """Runs and seeds must see the same edges, or seed spread stops being
        model variance. See docs/experiment_protocol.md."""
        first = protein_graph(self.sequence, self.xyz, self.plddt, scramble_seed=7)
        again = protein_graph(self.sequence, self.xyz, self.plddt, scramble_seed=7)
        other = protein_graph(self.sequence, self.xyz, self.plddt, scramble_seed=8)
        torch.testing.assert_close(first["edge"], again["edge"])
        self.assertFalse(torch.equal(first["edge"], other["edge"]))

    def test_scrambling_without_a_spatial_graph_is_refused(self):
        with self.assertRaises(ValueError):
            protein_graph(
                self.sequence,
                self.xyz,
                self.plddt,
                geometry_neighbors=False,
                scramble_seed=7,
            )


class EffectiveCapacityTests(unittest.TestCase):
    """EGNN.forward returns node features and discards the updated coordinates,
    so the last layer's coordinate MLP in each branch takes no gradient. The
    baseline is matched on nominal parameter count, and these parameters are
    nominal only, so the report states both numbers."""

    def gradient_free_parameters(self):
        torch.manual_seed(0)
        model = E3DTI()
        n_graphs, n_drug, n_protein = 4, 6, 10

        def skeleton(n_nodes, fan):
            total = n_graphs * n_nodes
            return {
                "pos": torch.randn(total, 3),
                "batch": torch.arange(n_graphs).repeat_interleave(n_nodes),
                "idx": torch.arange(n_nodes).repeat(n_graphs),
                "edge": torch.stack(
                    [
                        torch.arange(total).repeat_interleave(fan),
                        torch.randint(0, total, (total * fan,)),
                    ]
                ),
                "n_graphs": torch.tensor(n_graphs),
            }

        drug = skeleton(n_drug, 3)
        drug["feat"] = torch.zeros(n_graphs * n_drug, 8, dtype=torch.long)
        drug["eattr"] = torch.randint(0, 5, (n_graphs * n_drug * 3,))
        protein = skeleton(n_protein, 3)
        protein["feat"] = torch.zeros(n_graphs * n_protein, dtype=torch.long)
        protein["eattr"] = torch.randint(0, 8, (n_graphs * n_protein * 3,))
        protein["plddt"] = torch.rand(n_graphs * n_protein)

        logits, _ = model(drug, protein)
        torch.nn.functional.binary_cross_entropy_with_logits(
            logits, torch.ones(n_graphs)
        ).backward()
        return model, {
            name: parameter.numel()
            for name, parameter in model.named_parameters()
            if parameter.grad is None or parameter.grad.abs().sum().item() == 0
        }

    def test_only_the_final_coordinate_mlps_take_no_gradient(self):
        """Pinned so that a future change which strands other parameters is a
        test failure rather than a quiet drift in what "matched" means."""
        _, dead = self.gradient_free_parameters()
        self.assertTrue(dead, "expected the known gradient-free parameters")
        for name in dead:
            self.assertRegex(name, r"^(drug|protein)\.egnn\.layers\.3\.coord\.")

    def test_the_capacity_match_holds_on_effective_parameters_too(self):
        """It is the baseline that ends up slightly larger, which is the
        direction that does not flatter E3DTI."""
        model, dead = self.gradient_free_parameters()
        total = sum(p.numel() for p in model.parameters())
        effective = total - sum(dead.values())
        baseline = sum(p.numel() for p in DrugBAN2D(dim=202).parameters())
        self.assertLess(abs(baseline - total) / total, 0.02)
        self.assertLess(abs(baseline - effective) / effective, 0.05)
        self.assertGreater(baseline, effective)


if __name__ == "__main__":
    unittest.main()
