#!/usr/bin/env python3
"""Build data/clean/dti.duckdb + Parquet from the pinned HF dataset revision.

Every count reported in the written document comes out of this store.
CPU only; no GPU and no API key needed.
"""
import argparse, gzip, hashlib, json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from rdkit import Chem

REVISION = "498c529b226f0229c5d54c06b07f1cade64e4a45"
REPO = "Xingqiao-2002/DTI"
SPLITS = [("biosnap", "random"), ("biosnap", "cluster"),
          ("bindingdb", "random"), ("bindingdb", "cluster"),
          ("human", "random"), ("human", "cold")]
VALIDATION_SPLIT_SEED = 0  # must match e3dti.data


def md5(text):
    return hashlib.md5(text.encode()).hexdigest()[:16]


def fetch(raw_dir):
    path = snapshot_download(
        REPO, repo_type="dataset", revision=REVISION, local_dir=raw_dir,
        allow_patterns=["main/*/*/*.csv", "main/drug_sdf/drugs.csv",
                        "main/protein_af3/proteins.csv",
                        "main/protein_af3/protein_ca.npz",
                        "main/protein_af3/*TERMS*", "README.md"])
    return Path(path)


def read_split(root, dataset, split):
    """Exactly e3dti.data.read_splits, duplicated here so the store can be
    rebuilt without importing torch."""
    from sklearn.model_selection import train_test_split
    directory = root / "main" / dataset / split
    if split == "cluster":
        source = pd.read_csv(directory / "source_train.csv")
        train, validation = train_test_split(
            source, test_size=0.1, random_state=VALIDATION_SPLIT_SEED,
            stratify=source["Y"])
        return {"train": train.reset_index(drop=True),
                "val": validation.reset_index(drop=True),
                "test": pd.read_csv(directory / "target_test.csv")}
    return {name: pd.read_csv(directory / f"{name}.csv")
            for name in ("train", "val", "test")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "clean").mkdir(parents=True, exist_ok=True)
    root = fetch(out / "raw")

    pairs = []
    for dataset, split in SPLITS:
        for frame_name, frame in read_split(root, dataset, split).items():
            frame = frame.copy()
            frame["dataset"], frame["split"], frame["frame"] = dataset, split, frame_name
            pairs.append(frame)
    pairs = pd.concat(pairs, ignore_index=True)
    pairs["did"] = pairs["SMILES"].map(md5)
    pairs["pid"] = pairs["Protein"].map(md5)
    pairs = pairs.rename(columns={"Y": "y"})[
        ["dataset", "split", "frame", "did", "pid", "y", "SMILES", "Protein"]]

    drugs = pd.read_csv(root / "main/drug_sdf/drugs.csv")
    proteins = pd.read_csv(root / "main/protein_af3/proteins.csv")
    z = np.load(root / "main/protein_af3/protein_ca.npz")
    offset = z["offset"]
    structures = pd.DataFrame({
        "pid": z["pid"],
        "n_residues": np.diff(offset),
        "mean_plddt_npz": [float(z["plddt"][a:b].mean()) for a, b in zip(offset[:-1], offset[1:])],
    })

    # Stereocentres: read from the SMILES graph, not the conformer.
    stereo = []
    for did, smiles in zip(drugs["did"], drugs["smiles"]):
        mol = Chem.MolFromSmiles(smiles)
        n = 0 if mol is None else len(Chem.FindMolChiralCenters(
            mol, includeUnassigned=False, useLegacyImplementation=False))
        stereo.append({"did": did, "n_stereocentres": n, "parsed": mol is not None})
    stereo = pd.DataFrame(stereo)

    con = duckdb.connect(str(out / "clean" / "dti.duckdb"))
    for name, frame in [("pairs", pairs), ("drugs", drugs), ("proteins", proteins),
                        ("structures", structures), ("stereo", stereo)]:
        con.register("t", frame)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM t")
        con.unregister("t")
        frame.to_parquet(out / "clean" / f"{name}.parquet", index=False)
    manifest = {
        "repo": REPO, "revision": REVISION,
        "validation_split_seed": VALIDATION_SPLIT_SEED,
        "rows": {name: int(len(f)) for name, f in
                 [("pairs", pairs), ("drugs", drugs), ("proteins", proteins),
                  ("structures", structures), ("stereo", stereo)]},
    }
    (out / "clean" / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    con.close()


if __name__ == "__main__":
    main()
