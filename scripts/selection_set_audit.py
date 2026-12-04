#!/usr/bin/env python3
"""Does it matter that we select on an in-domain validation set?

The cluster splits ship no validation file, so one is carved out of
source_train.csv by splitting rows. That leaves 99.7% of biosnap/cluster
validation rows on a protein that is also in training, against 0.0% of test
rows. Every selection decision in this project reads that set: which epoch's
weights to keep, and where to put the decision threshold.

Whether it matters is an empirical question and does not need a GPU to answer.
This runs the same model family under two selection regimes that differ in
nothing but the carve-out:

  in-domain  the shipped carve-out, 10% of rows at random
  cold       10% of rows, chosen as whole proteins, so validation proteins are
             unseen exactly as test proteins are

Each regime fits on its own 90%, picks a regularisation strength on its own
10%, and is then scored once on the real target-domain test set. The model is
the fingerprint-plus-composition baseline, chosen because it trains in seconds
and because a selection rule that misleads a linear model on these features
will mislead a network on richer ones.

Three things come out, and the third is the one that matters:

  1. which strength each regime picks, and what the test score of that pick is;
  2. the oracle, the best test score in the grid, which no honest rule reaches
     but which bounds what selection can cost;
  3. how well each validation set ranks the candidates against how the test set
     ranks them. A selection set that ranks them differently is not measuring
     the quantity being optimised, however large it is.

Writes results/selection_set.json. CPU, about a minute.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from e3dti.data import VALIDATION_SPLIT_SEED, protein_disjoint_carve

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
AA = "ACDEFGHIKLMNPQRSTVWY"
# One hyperparameter, swept wide enough that the regimes can disagree. The
# point is not to tune this baseline; it is to see whether the two validation
# sets order the same candidates the same way.
GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
FIT_SEED = 0


def load_pool():
    """source_train.csv, reassembled, plus the target-domain test set.

    The store holds the shipped carve-out, and train plus val is exactly the
    file it was carved from, so nothing needs re-downloading.
    """
    con = duckdb.connect(str(ROOT / "data/clean/dti.duckdb"), read_only=True)
    frames = {
        frame: con.execute(
            """SELECT did, pid, y AS Y, SMILES, Protein FROM pairs
               WHERE dataset='biosnap' AND split='cluster' AND frame=?""",
            [frame],
        ).df()
        for frame in ("train", "val", "test")
    }
    con.close()
    import pandas as pd

    pool = pd.concat([frames["train"], frames["val"]], ignore_index=True)
    return pool, frames["test"]


def featuriser():
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    drugs, proteins = {}, {}

    def featurise(frame):
        rows = []
        for smiles, protein in zip(frame.SMILES, frame.Protein):
            if smiles not in drugs:
                molecule = Chem.MolFromSmiles(smiles)
                drugs[smiles] = (
                    np.zeros(1024, dtype=np.float32)
                    if molecule is None
                    else np.array(
                        generator.GetFingerprintAsNumPy(molecule), dtype=np.float32
                    )
                )
            if protein not in proteins:
                counts = np.array(
                    [protein.count(a) for a in AA], dtype=np.float32
                )
                proteins[protein] = counts / max(len(protein), 1)
            rows.append(np.concatenate([drugs[smiles], proteins[protein]]))
        return np.vstack(rows)

    return featurise


def sweep(train, validation, test, featurise):
    """Every candidate's validation and test score, under one regime."""
    x_train, x_val, x_test = (
        featurise(frame) for frame in (train, validation, test)
    )
    y_train = train["Y"].to_numpy()
    rows = []
    for strength in GRID:
        model = LogisticRegression(
            C=strength, max_iter=3000, random_state=FIT_SEED
        )
        model.fit(x_train, y_train)
        rows.append(
            {
                "C": strength,
                "val_auroc": float(
                    roc_auc_score(
                        validation["Y"], model.predict_proba(x_val)[:, 1]
                    )
                ),
                "test_auroc": float(
                    roc_auc_score(test["Y"], model.predict_proba(x_test)[:, 1])
                ),
            }
        )
    return rows


def summarise(name, rows, train, validation, test):
    chosen = max(rows, key=lambda row: row["val_auroc"])
    oracle = max(rows, key=lambda row: row["test_auroc"])
    rank = spearmanr(
        [row["val_auroc"] for row in rows], [row["test_auroc"] for row in rows]
    )
    train_proteins = set(train["Protein"])
    train_drugs = set(train["SMILES"])
    return {
        "regime": name,
        "rows": {"train": len(train), "val": len(validation)},
        "val_proteins": int(validation["Protein"].nunique()),
        "val_rows_on_a_training_protein": float(
            validation["Protein"].isin(train_proteins).mean()
        ),
        "val_rows_on_a_training_drug": float(
            validation["SMILES"].isin(train_drugs).mean()
        ),
        "prevalence": {
            "train": float(train["Y"].mean()),
            "val": float(validation["Y"].mean()),
            "test": float(test["Y"].mean()),
        },
        "chosen_C": chosen["C"],
        "chosen_val_auroc": chosen["val_auroc"],
        "chosen_test_auroc": chosen["test_auroc"],
        "oracle_C": oracle["C"],
        "oracle_test_auroc": oracle["test_auroc"],
        "selection_cost": oracle["test_auroc"] - chosen["test_auroc"],
        "val_test_rank_correlation": float(rank.statistic),
        "sweep": rows,
    }


def main():
    pool, test = load_pool()
    featurise = featuriser()

    in_domain_train, in_domain_val = train_test_split(
        pool,
        test_size=0.1,
        random_state=VALIDATION_SPLIT_SEED,
        stratify=pool["Y"],
    )
    cold_train, cold_val = protein_disjoint_carve(pool)

    report = {"test_rows": len(test), "grid": GRID, "regimes": []}
    for name, train, validation in (
        ("in-domain", in_domain_train.reset_index(drop=True), in_domain_val.reset_index(drop=True)),
        ("cold", cold_train, cold_val),
    ):
        rows = sweep(train, validation, test, featurise)
        summary = summarise(name, rows, train, validation, test)
        report["regimes"].append(summary)
        print(
            f"\n{name}: {summary['rows']['train']} train / "
            f"{summary['rows']['val']} val, "
            f"{100 * summary['val_rows_on_a_training_protein']:.1f}% of "
            f"validation rows on a training protein"
        )
        print("     C    val AUROC   test AUROC")
        for row in rows:
            mark = " <- picked" if row["C"] == summary["chosen_C"] else ""
            print(
                f"  {row['C']:>5}      {row['val_auroc']:.4f}      "
                f"{row['test_auroc']:.4f}{mark}"
            )
        print(
            f"  picked C={summary['chosen_C']} -> test "
            f"{summary['chosen_test_auroc']:.4f}; oracle C="
            f"{summary['oracle_C']} -> test {summary['oracle_test_auroc']:.4f} "
            f"(selection cost {summary['selection_cost']:.4f})"
        )
        print(
            "  how this validation set ranks the candidates against how test "
            f"does: Spearman {summary['val_test_rank_correlation']:+.3f}"
        )

    in_domain, cold = report["regimes"]
    report["cold_minus_in_domain_test_auroc"] = (
        cold["chosen_test_auroc"] - in_domain["chosen_test_auroc"]
    )
    report["picked_the_same"] = in_domain["chosen_C"] == cold["chosen_C"]

    out = ROOT / "results/selection_set.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as handle:
        json.dump(report, handle, indent=2)

    print(
        f"\ncold minus in-domain, on the test set: "
        f"{report['cold_minus_in_domain_test_auroc']:+.4f}"
    )
    print(
        "The rank correlations are the result to read. A validation set that "
        "orders candidates differently from the test set is not measuring what "
        "is being optimised, whatever its own score says."
    )
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
