#!/usr/bin/env python3
"""How similar are test proteins to the ones the model was fitted on?

Figure 1a measures *exact entity* overlap: is this test protein byte-identical
to one in training? That is the right question for the headline claim and it is
the one the cluster splits are built to answer. It is also the weakest possible
version of the question. A test protein that shares 95% of its sequence with a
training protein is not a held-out target in any useful sense, and exact
matching scores it as fully held out.

This closes that gap without depending on an external tool. The talk showed an
MMseqs2 audit from a teammate's run that this repository cannot regenerate; the
numbers below are computed here, from the committed store, by `reproduce.sh`.

Method, stated because it is not MMseqs2 and the numbers are not interchangeable
with it:

  * Needleman-Wunsch global alignment, every test protein against every protein
    in that split's train and validation frames. Validation is included because
    it selects the checkpoint and the threshold, so similarity to it is the same
    kind of problem as similarity to training.
  * Identity is matches / alignment length, read off the alignment path, so gaps
    count against it. The test protein is always the query: several alignments
    can share the minimum edit distance while differing in length, and edlib
    returns one of them, so identity shifts by a point or two if the pair is
    swapped. Fixing the orientation is what makes the numbers comparable across
    rows; tests/test_identity_ceiling.py pins it.
  * Two stages for speed. `edlib` returns an edit distance in a bit-parallel
    pass, which is far cheaper than recovering an alignment path, and that
    distance bounds the identity from above. Exact identity is computed only
    for candidates that could still beat the best found so far. The bound and
    the iteration order are both exact, so the screen changes the time taken
    and nothing else.

    The bound takes care: identity is matches / alignment_length, and
    alignment_length is not known without the path. Writing it as
    1 - distance / alignment_length shows the quantity *rises* with alignment
    length, so dividing the distance by max(len_a, len_b) gives a lower bound,
    not an upper one. Using it as an upper bound is wrong and silently so: it
    prunes candidates that would have won, and which ones depends on the order
    they happen to be visited in, which made this script's output differ
    between runs that should have agreed. Two valid ceilings are used instead.
    An alignment is at most len_a + len_b columns, giving
    1 - distance / (len_a + len_b); and matches cannot exceed the shorter
    sequence while the alignment cannot be shorter than the longer one, giving
    min_len / max_len.

Global identity with gaps charged is *stricter* than the local, aligned-region
identity MMseqs2 reports, so these percentages read lower than an MMseqs2 run
on the same data. Comparing the two directly would be a mistake. What transfers
is the shape: which splits hold their targets apart and which do not.
"""
import argparse
import json
from pathlib import Path

import duckdb
import edlib

ROOT = Path(__file__).resolve().parents[1]
SPLITS = [("biosnap", "random"), ("biosnap", "cluster"),
          ("bindingdb", "random"), ("bindingdb", "cluster"),
          ("human", "random"), ("human", "cold")]
THRESHOLDS = (0.3, 0.5, 0.9, 1.0)


def proteins(con, dataset, split, frame):
    rows = con.execute(
        """SELECT DISTINCT p.pid, p.seq FROM pairs x JOIN proteins p USING (pid)
           WHERE x.dataset = ? AND x.split = ? AND x.frame = ?""",
        [dataset, split, frame]).fetchall()
    return dict(rows)


def exact_identity(query, target):
    """matches / alignment length, from the alignment path."""
    result = edlib.align(query, target, mode="NW", task="path")
    matches = aligned = 0
    number = ""
    for char in result["cigar"]:
        if char.isdigit():
            number += char
            continue
        count = int(number or 1)
        number = ""
        aligned += count
        if char == "=":
            matches += count
    return matches / aligned if aligned else 0.0


def identity_ceiling(query, target, distance):
    """An upper bound on the identity of this pair. See the module docstring.

    Both terms are necessary. The distance term is loose for a pair of very
    different lengths, where the length-ratio term is tight; the length-ratio
    term is useless for equal-length sequences, where the distance term is
    tight.
    """
    span = len(query) + len(target)
    from_distance = 1 - distance / span if span else 0.0
    shorter, longer = sorted((len(query), len(target)))
    from_lengths = shorter / longer if longer else 0.0
    return min(from_distance, from_lengths)


def best_identity(query, reference):
    """Highest identity between `query` and any sequence in `reference`.

    `reference` is taken in a fixed order and ties in the ceiling are broken by
    the sequence itself, so the candidate order is a function of the data and
    not of how the caller built its collection. That matters because the result
    is a maximum taken under early exit: with a sound ceiling the maximum is
    order-independent anyway, but pinning the order keeps the work done, and so
    the runtime, reproducible too.
    """
    ranked = []
    for sequence in reference:
        distance = edlib.align(query, sequence, mode="NW",
                               task="distance")["editDistance"]
        ranked.append((identity_ceiling(query, sequence, distance), sequence))
    ranked.sort(key=lambda pair: (-pair[0], pair[1]))

    best = 0.0
    for ceiling, sequence in ranked:
        if ceiling <= best:
            break          # sorted, so nothing later can beat `best` either
        best = max(best, exact_identity(query, sequence))
    return best


def audit(con, dataset, split):
    test = proteins(con, dataset, split, "test")
    reference = proteins(con, dataset, split, "train")
    reference.update(proteins(con, dataset, split, "val"))
    sequences = list(reference.values())

    # Both loops take a fixed order so neither the result nor the work done
    # depends on how DuckDB happened to return the rows.
    sequences = sorted(sequences)
    identities = {pid: best_identity(seq, sequences)
                  for pid, seq in sorted(test.items())}
    values = sorted(identities.values())
    n = len(values)
    row = {
        "dataset": dataset,
        "split": split,
        "test_proteins": n,
        "reference_proteins": len(reference),
        "median_best_identity": values[n // 2] if n else None,
        "mean_best_identity": sum(values) / n if n else None,
    }
    for threshold in THRESHOLDS:
        share = sum(1 for v in values if v >= threshold) / n if n else 0.0
        row[f"share_at_or_above_{int(threshold * 100)}pct"] = share
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/protein_identity.json")
    args = parser.parse_args()

    con = duckdb.connect(str(ROOT / "data/clean/dti.duckdb"), read_only=True)
    rows = [audit(con, dataset, split) for dataset, split in SPLITS]
    con.close()

    out = {
        "method": "Needleman-Wunsch global identity (matches / alignment "
                  "length) against the split's train and validation proteins, "
                  "via edlib; not comparable with MMseqs2's local identity",
        "splits": rows,
    }
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))

    header = f"{'split':20s} {'test':>6s} {'ref':>6s} {'median':>8s}"
    header += "".join(f"{'>=' + str(int(t * 100)) + '%':>9s}" for t in THRESHOLDS)
    print(header)
    for row in rows:
        line = f"{row['dataset'] + '/' + row['split']:20s}"
        line += f"{row['test_proteins']:6d} {row['reference_proteins']:6d}"
        line += f"{row['median_best_identity']:8.3f}"
        line += "".join(
            f"{100 * row[f'share_at_or_above_{int(t * 100)}pct']:8.1f}%"
            for t in THRESHOLDS)
        print(line)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
