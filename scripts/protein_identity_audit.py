#!/usr/bin/env python3
"""Best global sequence identity of each test protein to the training/tuning set.

Exact entity overlap (scripts/make_report_numbers.py) answers "is this protein
literally in training". It says nothing about a test protein that is a close
homologue of a training one, which is the weaker and more informative question.
This computes that, independently of the MMseqs2 audit in the deck.

Method, stated because it is not MMseqs2: Needleman-Wunsch global alignment
(Biopython PairwiseAligner, BLASTP scoring) of every test protein against every
protein in the split's train+val set; identity is matched columns divided by
aligned length, and we keep the maximum over the training set. Proteins present
verbatim in train+val short-circuit to 1.0.

Slow by design (~1.97M alignments, 20-40 min on 8 cores), so the output is
committed and make_report_numbers.py reads it. Re-run with --recompute.
"""
import argparse, json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb
import pandas as pd
from Bio import Align

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/protein_identity.csv"
SPLITS = [("biosnap", "cluster"), ("bindingdb", "cluster"), ("human", "cold"),
          ("biosnap", "random"), ("bindingdb", "random"), ("human", "random")]
_G = {}


def _init(train_seqs):
    _G["train"] = train_seqs
    aligner = Align.PairwiseAligner(scoring="blastp")
    aligner.mode = "global"
    _G["aligner"] = aligner


def _best(args):
    pid, seq = args
    aligner, best = _G["aligner"], 0.0
    for other in _G["train"]:
        try:
            alignment = aligner.align(seq, other)[0]
        except Exception:
            continue
        identities = alignment.counts().identities
        identity = identities / alignment.length if alignment.length else 0.0
        if identity > best:
            best = identity
            if best >= 1.0:
                break
    return pid, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    con = duckdb.connect(str(ROOT / "data/clean/dti.duckdb"), read_only=True)
    seqs = dict(con.execute("SELECT pid, seq FROM proteins").fetchall())

    rows = []
    for dataset, split in SPLITS:
        def pids(frames):
            marks = ",".join("?" * len(frames))
            return [r[0] for r in con.execute(
                f"""SELECT DISTINCT pid FROM pairs WHERE dataset=? AND split=?
                    AND frame IN ({marks})""", [dataset, split, *frames]).fetchall()]
        test = pids(["test"])
        train = pids(["train", "val"])
        train_set, train_seqs = set(train), [seqs[p] for p in train if p in seqs]

        exact = [p for p in test if p in train_set]
        todo = [(p, seqs[p]) for p in test if p not in train_set and p in seqs]
        print(f"{dataset}/{split}: {len(test)} test proteins, {len(exact)} exact, "
              f"{len(todo)} to align against {len(train_seqs)}", flush=True)

        best = {p: 1.0 for p in exact}
        if todo:
            with ProcessPoolExecutor(args.workers, initializer=_init,
                                     initargs=(train_seqs,)) as pool:
                for i, (pid, value) in enumerate(pool.map(_best, todo, chunksize=4), 1):
                    best[pid] = value
                    if i % 100 == 0:
                        print(f"  {dataset}/{split} {i}/{len(todo)}", flush=True)
        for pid, value in best.items():
            rows.append({"dataset": dataset, "split": split, "pid": pid,
                         "best_identity": value, "exact": pid in train_set})

    frame = pd.DataFrame(rows).sort_values(["dataset", "split", "pid"])
    OUT.parent.mkdir(exist_ok=True)
    frame.to_csv(OUT, index=False)
    summary = (frame.groupby(["dataset", "split"])
               .agg(n=("pid", "size"), median=("best_identity", "median"),
                    frac_ge_50=("best_identity", lambda s: (s >= 0.5).mean()))
               .reset_index())
    print(summary.round(4).to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
