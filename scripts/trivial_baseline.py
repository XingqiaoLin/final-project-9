#!/usr/bin/env python3
"""Trivial baselines on BioSNAP cluster, CPU only, a couple of minutes.

Three of them, in increasing order of effort:
  prevalence  - predict the training positive rate for every pair
  drug_only   - logistic regression on the drug's Morgan fingerprint alone
  fp_plus_aac - Morgan fingerprint + amino-acid composition of the protein

Writes results/trivial_baseline.json. No GPU, no network beyond the pinned
dataset snapshot already in data/raw.
"""
import json
from pathlib import Path

import duckdb
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
AA = "ACDEFGHIKLMNPQRSTVWY"
SEEDS = [1, 2, 3]


def frames():
    con = duckdb.connect(str(ROOT / "data/clean/dti.duckdb"), read_only=True)
    out = {}
    for frame in ("train", "val", "test"):
        out[frame] = con.execute(
            """SELECT did, pid, y, SMILES, Protein FROM pairs
               WHERE dataset='biosnap' AND split='cluster' AND frame=?""",
            [frame]).df()
    con.close()
    return out


def featurise(df, gen, cache):
    """Morgan fingerprint per drug, amino-acid composition per protein.

    The two caches are separate because a single dict keyed by the raw string
    would share one namespace between SMILES and sequences, and the alphabets
    overlap: "C" is a valid SMILES and also a one-residue sequence. A collision
    would hand a protein a fingerprint, or the reverse, with no error.
    """
    drug_cache, protein_cache = cache
    fps, aacs = [], []
    for smiles, protein in zip(df.SMILES, df.Protein):
        if smiles not in drug_cache:
            mol = Chem.MolFromSmiles(smiles)
            drug_cache[smiles] = (np.zeros(1024, dtype=np.float32) if mol is None
                                  else np.array(gen.GetFingerprintAsNumPy(mol), dtype=np.float32))
        fps.append(drug_cache[smiles])
        if protein not in protein_cache:
            counts = np.array([protein.count(a) for a in AA], dtype=np.float32)
            protein_cache[protein] = counts / max(len(protein), 1)
        aacs.append(protein_cache[protein])
    return np.vstack(fps), np.vstack(aacs)


def main():
    data = frames()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    cache = ({}, {})
    feats = {k: featurise(v, gen, cache) for k, v in data.items()}
    y = {k: v.y.values for k, v in data.items()}

    results = {"n_pairs": {k: int(len(v)) for k, v in data.items()},
               "train_positive_rate": float(y["train"].mean()),
               "test_positive_rate": float(y["test"].mean())}

    # 1. prevalence: one constant score for everything
    const = np.full(len(y["test"]), y["train"].mean())
    results["prevalence"] = {
        "test_auroc": float(roc_auc_score(y["test"], const)),
        "test_auprc": float(average_precision_score(y["test"], const)),
        "note": "constant score; AUROC is 0.5 by construction and AUPRC is the test positive rate",
    }

    for name, build in [("drug_only", lambda f: f[0]),
                        ("fp_plus_aac", lambda f: np.hstack(f))]:
        per_seed = []
        for seed in SEEDS:
            model = LogisticRegression(max_iter=3000, C=1.0, random_state=seed, n_jobs=-1)
            model.fit(build(feats["train"]), y["train"])
            p_val = model.predict_proba(build(feats["val"]))[:, 1]
            p_test = model.predict_proba(build(feats["test"]))[:, 1]
            per_seed.append({
                "seed": seed,
                "val_auroc": float(roc_auc_score(y["val"], p_val)),
                "test_auroc": float(roc_auc_score(y["test"], p_test)),
                "test_auprc": float(average_precision_score(y["test"], p_test)),
            })
        arr = np.array([r["test_auroc"] for r in per_seed])
        results[name] = {
            "per_seed": per_seed,
            "test_auroc_mean": float(arr.mean()),
            "test_auroc_sd": float(arr.std(ddof=1)),
            "test_auprc_mean": float(np.mean([r["test_auprc"] for r in per_seed])),
            "val_auroc_mean": float(np.mean([r["val_auroc"] for r in per_seed])),
        }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/trivial_baseline.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
