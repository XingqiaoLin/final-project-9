"""The feature builder and the embedding table have to agree on every column.

e3dti.data.drug_graph writes eight integer columns per atom; e3dti.model's
ATOM_VOCAB plus CHIRALITY_VOCAB declare how wide each one's embedding is. The
two live in different files and are coupled by nothing but arithmetic: the first
column's vocabulary is 13 because ELEMENTS holds 12 entries and index 12 means
"something else". Add an element and forget to bump the vocabulary and the
mismatch surfaces as an IndexError somewhere inside a training epoch, on
whichever molecule happens to contain that atom -- possibly not on the laptop,
only on the GPU run that costs an hour.

data.py imports both constants without using them, which is how the coupling was
documented. These tests are what makes it enforced.
"""

import unittest

import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from e3dti.data import ELEMENTS, HYBRIDIZATIONS, drug_graph, protein_graph
from e3dti.model import ATOM_VOCAB, CHIRALITY_VOCAB, N_BOND, SEP_BINS

# Chosen to exercise the columns rather than to be representative: a charged
# centre, an aromatic ring, a defined stereocentre, a halogen, a ring sulfur,
# a triple bond, and one atom outside ELEMENTS entirely.
MOLECULES = [
    "CC(=O)Oc1ccccc1C(=O)[O-]",
    "C[C@H](N)C(=O)O",
    "C[C@@H](N)C(=O)O",
    "ClC(Cl)(Cl)Cl",
    "c1ccsc1",
    "CC#CC",
    "[Na+].[Cl-]",
    "O=[As](O)(O)O",
    "C1CC2CCC1CC2",
    "FC(F)(F)S(=O)(=O)O",
]


def conformer(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=0xF00D) != 0:
        return None
    mol = Chem.RemoveHs(mol)
    mol.SetProp("_Name", "test")
    return mol


class AtomFeatureVocabTests(unittest.TestCase):
    def setUp(self):
        self.graphs = []
        for smiles in MOLECULES:
            mol = conformer(smiles)
            if mol is not None:
                self.graphs.append((smiles, drug_graph(mol)))
        self.assertGreaterEqual(len(self.graphs), 6, "fixture failed to embed")

    def test_every_atom_column_fits_its_declared_vocabulary(self):
        widths = list(ATOM_VOCAB) + [CHIRALITY_VOCAB]
        for smiles, graph in self.graphs:
            feat = graph["feat"]
            self.assertEqual(feat.shape[1], len(widths), smiles)
            for column, width in enumerate(widths):
                values = feat[:, column]
                self.assertGreaterEqual(int(values.min()), 0, f"{smiles} col {column}")
                self.assertLess(
                    int(values.max()),
                    width,
                    f"{smiles}: atom feature column {column} reaches "
                    f"{int(values.max())} but its embedding has {width} rows",
                )

    def test_the_declared_widths_match_how_the_columns_are_built(self):
        """Each vocabulary restated from its own source, so a change to one of
        the lists below fails here instead of mid-epoch."""
        self.assertEqual(
            list(ATOM_VOCAB),
            [
                len(ELEMENTS) + 1,  # element, plus one slot for anything else
                7,  # min(degree, 6)
                5,  # formal charge clamped to [-2, 2], shifted by 2
                2,  # aromatic
                len(HYBRIDIZATIONS) + 1,  # plus one slot for anything else
                5,  # min(total Hs, 4)
                2,  # in a ring
            ],
        )

    def test_bond_types_fit_the_bond_embedding(self):
        for smiles, graph in self.graphs:
            self.assertLess(int(graph["eattr"].max()), N_BOND, smiles)
            self.assertGreaterEqual(int(graph["eattr"].min()), 0, smiles)

    def test_embedding_lookup_actually_succeeds_for_every_column(self):
        """The arithmetic above is the claim; this is the thing it protects."""
        tables = [torch.nn.Embedding(v, 4) for v in list(ATOM_VOCAB) + [CHIRALITY_VOCAB]]
        for smiles, graph in self.graphs:
            for column, table in enumerate(tables):
                table(graph["feat"][:, column])  # raises IndexError if out of range


class ProteinFeatureVocabTests(unittest.TestCase):
    def test_sequence_separation_fits_its_embedding(self):
        """`bucketize` against SEP_BINS yields len(SEP_BINS) + 1 buckets, which
        is exactly what ProteinEncoder allocates. Long proteins are the case
        that reaches the top bucket."""
        for n in (2, 17, 64, 600):
            graph = protein_graph(
                "A" * n,
                torch.randn(n, 3).numpy(),
                torch.full((n,), 80.0).numpy(),
            )
            self.assertLess(int(graph["eattr"].max()), len(SEP_BINS) + 1)
            self.assertLess(int(graph["feat"].max()), 21)

    def test_an_unknown_residue_lands_in_the_spare_slot(self):
        """ProteinEncoder's embedding has 21 rows for 20 amino acids; the
        twenty-first is where X and friends go."""
        n = 5
        graph = protein_graph(
            "AXCZB",
            torch.randn(n, 3).numpy(),
            torch.full((n,), 80.0).numpy(),
        )
        self.assertEqual(graph["feat"].tolist()[1], 20)
        self.assertLess(int(graph["feat"].max()), 21)


if __name__ == "__main__":
    unittest.main()
