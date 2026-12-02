"""The 2D baseline's protein CNN, in training mode.

tests/test_drugban_baseline.py asserts the baseline is padding-safe, but it
builds the model with `.eval()`, where BatchNorm reads frozen running statistics
and every position is normalised independently of the batch. That hid a real
defect: in `.train()` the normalisation averaged over the padded dense tensor,
so a protein's features moved with the amount of padding beside it -- which the
longest protein in the batch decides.

These tests isolate the padding specifically. Batch content is held fixed and
only the number of all-padding columns changes, so nothing here can be explained
by the second protein's residues differing.
"""

import unittest

import torch

from e3dti.model import DrugBANProteinEncoder, collate_graphs
from e3dti.testing import synthetic_protein


def embed_with_extra_padding(encoder, graph, extra):
    """Run the encoder's forward pass with `extra` columns of pure padding.

    A copy of DrugBANProteinEncoder.forward whose dense width is inflated. The
    added columns hold no residues and are masked out of the result, so a
    padding-safe encoder must return exactly what it returns at extra=0.
    """
    batch, index = graph["batch"], graph["idx"]
    n_graphs = int(batch.max()) + 1
    length = int(index.max()) + 1 + extra
    h = encoder.aa(graph["feat"])
    dense = h.new_zeros(n_graphs, length, h.size(-1))
    dense[batch, index] = h
    mask = torch.zeros(n_graphs, length, dtype=torch.bool)
    mask[batch, index] = True

    x = dense.transpose(1, 2)
    for conv, norm in zip(encoder.convs, encoder.norms):
        normed = conv(x)[..., :length]
        normed = norm(normed, mask) if encoder.masked_norm else norm(normed)
        x = torch.nn.functional.relu(normed) * mask[:, None, :]
    return x.transpose(1, 2)[batch, index]


class ProteinNormPaddingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.graph = collate_graphs(
            [synthetic_protein(20, seed=2), synthetic_protein(61, seed=4)]
        )

    def embeddings(self, masked_norm, extras=(0, 20, 100, 500)):
        torch.manual_seed(0)
        encoder = DrugBANProteinEncoder(dim=32, masked_norm=masked_norm).train()
        out = []
        with torch.no_grad():
            for extra in extras:
                for norm in encoder.norms:
                    norm.reset_running_stats()
                out.append(
                    embed_with_extra_padding(encoder, self.graph, extra)[
                        self.graph["batch"] == 0
                    ]
                )
        return out

    def test_masked_norm_is_indifferent_to_pure_padding(self):
        """The fix, stated as the property it has to have.

        Columns that hold no residue must not reach any statistic. Tolerance is
        for float accumulation order alone, not for a real dependence.
        """
        base, *rest = self.embeddings(masked_norm=True)
        for other in rest:
            torch.testing.assert_close(base, other, atol=1e-5, rtol=1e-5)

    def test_the_shipped_behaviour_really_does_depend_on_padding(self):
        """The defect, pinned rather than described.

        The nine committed runs were trained this way, so the behaviour stays
        reachable and is not something to quietly assert away. If a later change
        makes the default padding-safe, this fails and says to retire the flag.
        """
        base, *rest = self.embeddings(masked_norm=False)
        worst = max((other - base).abs().max().item() for other in rest)
        self.assertGreater(
            worst,
            1.0,
            "the unmasked path no longer depends on padding; if that is "
            "deliberate, make masked_norm the default and delete this test",
        )

    def test_masking_changes_nothing_in_eval_mode(self):
        """Why the original test could not have caught this.

        With frozen running statistics the two paths agree, so every number
        reported from a restored checkpoint was computed padding-safely. The
        defect is confined to training.

        The tolerance is float32 noise rather than zero. It was zero, and that
        was wrong: the two paths compute the same value by different sequences
        of operations, so they agree to the last bit only where the hardware
        happens to order those operations identically. A CUDA run of this suite
        failed it on 2 of 2592 elements by 3.7e-09. The number this test is
        distinguishing from is the 28.1-to-72.9 shift in the test above, so a
        1e-5 tolerance cannot hide the defect while demanding bit-equality
        across devices can hide a real failure behind an unrelated one.
        """
        torch.manual_seed(0)
        plain = DrugBANProteinEncoder(dim=32, masked_norm=False).eval()
        torch.manual_seed(0)
        masked = DrugBANProteinEncoder(dim=32, masked_norm=True).eval()
        with torch.no_grad():
            torch.testing.assert_close(
                plain(self.graph), masked(self.graph), atol=1e-5, rtol=1e-4
            )

    def test_masking_does_not_change_the_parameter_count(self):
        """The baseline is capacity-matched to E3DTI within 0.14%. A fix that
        added parameters would spend that budget and break the comparison."""
        plain = DrugBANProteinEncoder(dim=32, masked_norm=False)
        masked = DrugBANProteinEncoder(dim=32, masked_norm=True)
        self.assertEqual(
            sum(p.numel() for p in plain.parameters()),
            sum(p.numel() for p in masked.parameters()),
        )
        self.assertEqual(
            sorted(plain.state_dict()), sorted(masked.state_dict())
        )


if __name__ == "__main__":
    unittest.main()
