"""The sequence-identity screen must never prune a candidate that would win.

`protein_identity_audit.best_identity` computes an edit distance for every
candidate pair, ranks them by a ceiling on what their identity could be, and
stops as soon as the ceiling drops below the best exact identity already found.
That is only sound if the ceiling is a true upper bound. If it is not, the
search silently returns something lower than the real maximum, and *which*
candidates get wrongly pruned depends on the order they were visited in.

The first version of this script divided the edit distance by
max(len_a, len_b). Identity is matches / alignment_length, which is
1 - distance / alignment_length, and that rises as the alignment gets longer;
since an alignment can be longer than max(len_a, len_b), dividing by max_len
understates identity. It is a floor, not a ceiling. The audit still produced
plausible numbers, and it was only caught by rebuilding the whole report in a
clean directory and finding the output no longer matched the committed copy.

So: a property test on the ceiling, and a test that the old formula really was
unsound, so nobody reintroduces it as an optimisation.
"""

import importlib.util
import random
import unittest
from pathlib import Path

import edlib


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts/protein_identity_audit.py"
    spec = importlib.util.spec_from_file_location("protein_identity_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUDIT = _load()
AMINO = "ACDEFGHIKLMNPQRSTVWY"


def sequences(count, seed):
    """Pairs built to exercise the awkward cases: very unequal lengths, near
    duplicates, and sequences sharing only a short stretch."""
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        base = "".join(rng.choice(AMINO) for _ in range(rng.randint(5, 120)))
        kind = rng.choice(("same", "mutated", "truncated", "padded", "unrelated"))
        if kind == "same":
            other = base
        elif kind == "mutated":
            chars = list(base)
            for _ in range(max(1, len(base) // 6)):
                chars[rng.randrange(len(chars))] = rng.choice(AMINO)
            other = "".join(chars)
        elif kind == "truncated":
            other = base[: max(1, len(base) // 3)]
        elif kind == "padded":
            tail = "".join(rng.choice(AMINO) for _ in range(len(base) * 2))
            other = base + tail
        else:
            other = "".join(rng.choice(AMINO) for _ in range(rng.randint(5, 120)))
        out.append((base, other))
    return out


class CeilingTests(unittest.TestCase):
    def test_the_ceiling_is_never_below_the_true_identity(self):
        """The property the early exit depends on."""
        for a, b in sequences(400, seed=11):
            distance = edlib.align(a, b, mode="NW", task="distance")["editDistance"]
            ceiling = AUDIT.identity_ceiling(a, b, distance)
            exact = AUDIT.exact_identity(a, b)
            self.assertLessEqual(
                exact, ceiling + 1e-12,
                f"identity {exact:.4f} exceeds its ceiling {ceiling:.4f} for "
                f"lengths {len(a)}/{len(b)}, distance {distance}",
            )

    def test_the_old_max_len_formula_was_not_a_ceiling(self):
        """Pins the bug rather than describing it.

        If this ever stops finding a counterexample, the reasoning in the module
        docstring is wrong and worth revisiting. It should not: any pair needing
        gaps on both sides makes the alignment longer than max_len.
        """
        violations = 0
        for a, b in sequences(400, seed=11):
            distance = edlib.align(a, b, mode="NW", task="distance")["editDistance"]
            longer = max(len(a), len(b))
            old = (longer - distance) / longer
            if AUDIT.exact_identity(a, b) > old + 1e-12:
                violations += 1
        self.assertGreater(
            violations, 0,
            "the max_len formula held on every pair here; the screen's "
            "soundness argument needs rechecking",
        )

    def test_identical_sequences_score_one(self):
        for a, _ in sequences(40, seed=3):
            self.assertAlmostEqual(AUDIT.exact_identity(a, a), 1.0, places=12)

    def test_identity_is_orientation_dependent_and_the_audit_fixes_one(self):
        """Not symmetric, which is worth knowing rather than assuming.

        Edit distance is symmetric, but identity is matches / alignment length
        and several alignments can share the minimum cost while differing in
        length. edlib returns one of them, and which one depends on argument
        order, so identity can differ by a few points when the pair is swapped.

        That makes the metric well defined only under a stated convention.
        `best_identity` always passes the test protein as the query, so every
        number the audit reports is "identity of this test protein against that
        reference protein" and is comparable across rows. This test pins the
        asymmetry so the convention does not look like an accident.
        """
        gaps = [abs(AUDIT.exact_identity(a, b) - AUDIT.exact_identity(b, a))
                for a, b in sequences(200, seed=5)]
        self.assertGreater(
            max(gaps), 1e-9,
            "identity came out symmetric on every pair; if edlib now returns a "
            "canonical alignment, the convention note in best_identity can go",
        )
        # Whatever edlib picks, it is stable for a given argument order.
        for a, b in sequences(40, seed=7):
            self.assertEqual(AUDIT.exact_identity(a, b), AUDIT.exact_identity(a, b))

    def test_best_identity_ignores_the_order_of_its_candidates(self):
        """The symptom that exposed the bad bound: a maximum that moved when
        the candidate list was shuffled."""
        rng = random.Random(17)
        pairs = sequences(12, seed=23)
        reference = [b for _, b in pairs]
        for query, _ in pairs[:6]:
            forward = AUDIT.best_identity(query, sorted(reference))
            shuffled = list(reference)
            rng.shuffle(shuffled)
            self.assertAlmostEqual(
                forward, AUDIT.best_identity(query, shuffled), places=12
            )

    def test_the_screen_agrees_with_checking_every_candidate(self):
        """The early exit is an optimisation, so it has to return exactly what
        the exhaustive search would."""
        pairs = sequences(14, seed=29)
        reference = sorted(b for _, b in pairs)
        for query, _ in pairs[:7]:
            exhaustive = max(AUDIT.exact_identity(query, r) for r in reference)
            self.assertAlmostEqual(
                AUDIT.best_identity(query, reference), exhaustive, places=12
            )


if __name__ == "__main__":
    unittest.main()
