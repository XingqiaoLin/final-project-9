#!/usr/bin/env python3
"""Prepare and pack the 474-row Novel Target Benchmark (FoldBench/ChEMBL/BindingDB).

Two stages:
  1. --prepare:
     Reads `novel target benchmark/{targets_id50,negatives_id50}.csv` from the
     pinned HF dataset revision, writes a unified `novel_pairs.csv` (474 rows),
     generates RDKit ETKDGv3+MMFF94 3D conformers (`novel_drug_conformers.sdf.gz`)
     using the exact pipeline documented in `data/raw/README.md`, and emits
     sharded Boltz-2 monomer YAML files for the 189 unique target proteins.

  2. --pack-structures <boltz_out_dir>:
     Reads every Boltz-2 predicted mmCIF under <boltz_out_dir>, extracts CA
     coordinates and per-residue pLDDT (normalised to 0-100 to match AF3's
     `protein_ca.npz`), verifies sequence-length identity for every protein,
     and writes `novel_protein_ca.npz` plus `novel_structures.csv`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

REPO = "Xingqiao-2002/DTI"
REVISION = "498c529b226f0229c5d54c06b07f1cade64e4a45"


def stable_id(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:16]


def largest_fragment(mol):
    chooser = rdMolStandardize.LargestFragmentChooser()
    return chooser.choose(mol)


def embed_conformer(smiles: str, seed: int = 42):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "parse_failed"
    mol = largest_fragment(mol)
    mol = Chem.AddHs(mol)

    attempts = [
        ("etkdg+mmff", dict(randomSeed=seed, useRandomCoords=False, enforceChirality=True)),
        ("etkdg_random+mmff", dict(randomSeed=seed, useRandomCoords=True, enforceChirality=True)),
        ("etkdg_nochiral+mmff", dict(randomSeed=seed, useRandomCoords=True, enforceChirality=False)),
    ]
    for label, kwargs in attempts:
        params = AllChem.ETKDGv3()
        params.randomSeed = kwargs["randomSeed"]
        params.useRandomCoords = kwargs["useRandomCoords"]
        params.enforceChirality = kwargs["enforceChirality"]
        if AllChem.EmbedMolecule(mol, params) == 0:
            if AllChem.MMFFHasAllMoleculeParams(mol):
                AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
                return mol, label
            AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
            return mol, label.replace("+mmff", "+uff")
    return None, "embed_failed"


def resolve_novel_dir(data_root: str | None) -> Path:
    if data_root:
        root = Path(data_root)
    else:
        root = Path(
            snapshot_download(
                REPO,
                repo_type="dataset",
                revision=REVISION,
                allow_patterns=["novel target benchmark/*"],
            )
        )
    novel_dir = root / "novel target benchmark"
    if not novel_dir.exists():
        raise FileNotFoundError(f"Expected {novel_dir}")
    return novel_dir


def prepare(args):
    novel_dir = resolve_novel_dir(args.data_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pos = pd.read_csv(novel_dir / "targets_id50.csv")
    neg = pd.read_csv(novel_dir / "negatives_id50.csv")

    neg_pids = set(neg["pid"])
    pos_df = pd.DataFrame(
        {
            "pair_id": pos["target_id"],
            "did": pos["ligand_smiles"].map(stable_id),
            "pid": pos["sequence"].map(stable_id),
            "y": 1,
            "SMILES": pos["ligand_smiles"],
            "Protein": pos["sequence"],
            "max_train_identity": pos["max_train_identity"],
            "max_tanimoto_to_train": pos["max_tanimoto_to_train"],
            "in_matched_proteins": pos["pid"].isin(neg_pids),
        }
    )
    # Sanity-check our md5 IDs match the published pid/did columns.
    if not (pos_df["pid"].values == pos["pid"].values).all():
        raise RuntimeError("Positive pid mismatch against md5(sequence)[:16]")
    if not (pos_df["did"].values == pos["did"].values).all():
        raise RuntimeError("Positive did mismatch against md5(SMILES)[:16]")

    neg_df = pd.DataFrame(
        {
            "pair_id": neg["neg_id"],
            "did": neg["ligand_smiles"].map(stable_id),
            "pid": neg["sequence"].map(stable_id),
            "y": 0,
            "SMILES": neg["ligand_smiles"],
            "Protein": neg["sequence"],
            "max_train_identity": neg["max_train_identity"],
            "max_tanimoto_to_train": np.nan,
            "in_matched_proteins": True,
        }
    )
    if not (neg_df["pid"].values == neg["pid"].values).all():
        raise RuntimeError("Negative pid mismatch against md5(sequence)[:16]")
    if not (neg_df["did"].values == neg["did"].values).all():
        raise RuntimeError("Negative did mismatch against md5(SMILES)[:16]")

    pairs = pd.concat([pos_df, neg_df], ignore_index=True)
    pairs.to_csv(out / "novel_pairs.csv", index=False)

    # Generate RDKit conformers for all unique ligands.
    unique_drugs = pairs[["did", "SMILES"]].drop_duplicates("did").sort_values("did")
    buf = io.StringIO()
    writer = Chem.SDWriter(buf)
    drug_meta = []
    n_ok = 0
    for row in unique_drugs.itertuples(index=False):
        mol, method = embed_conformer(row.SMILES, seed=42)
        ok = mol is not None
        if ok:
            n_ok += 1
            mol.SetProp("_Name", row.did)
            mol.SetProp("smiles", row.SMILES)
            writer.write(mol)
        drug_meta.append(
            {
                "did": row.did,
                "smiles": row.SMILES,
                "has_conformer": ok,
                "method": method,
            }
        )
    writer.close()
    with gzip.open(out / "novel_drug_conformers.sdf.gz", "wt") as handle:
        handle.write(buf.getvalue())
    pd.DataFrame(drug_meta).to_csv(out / "novel_drugs.csv", index=False)

    # Emit sharded Boltz-2 monomer YAMLs sorted longest-first for load balance.
    prots = (
        pairs[["pid", "Protein"]]
        .drop_duplicates("pid")
        .assign(length=lambda d: d["Protein"].str.len())
        .sort_values(["length", "pid"], ascending=[False, True])
        .reset_index(drop=True)
    )
    prots.to_csv(out / "novel_proteins.csv", index=False)

    yaml_root = out / "boltz_inputs"
    for s in range(args.num_shards):
        (yaml_root / f"shard_{s}").mkdir(parents=True, exist_ok=True)

    # Snake-distribute longest->shortest across shards so every GPU gets similar work.
    for idx, row in enumerate(prots.itertuples(index=False)):
        block = idx // args.num_shards
        rem = idx % args.num_shards
        shard = rem if (block % 2 == 0) else (args.num_shards - 1 - rem)
        yaml_text = (
            "version: 1\n"
            "sequences:\n"
            "  - protein:\n"
            "      id: A\n"
            f"      sequence: {row.Protein}\n"
        )
        (yaml_root / f"shard_{shard}" / f"{row.pid}.yaml").write_text(yaml_text)

    summary = {
        "n_pairs": len(pairs),
        "n_pos": int((pairs["y"] == 1).sum()),
        "n_neg": int((pairs["y"] == 0).sum()),
        "n_unique_proteins": len(prots),
        "n_unique_drugs": len(unique_drugs),
        "n_conformers_ok": n_ok,
        "num_shards": args.num_shards,
    }
    print(json.dumps(summary, indent=2))


def parse_cif_ca(path: Path):
    """Extract (ca_xyz, plddt) from a Boltz-2 mmCIF file for chain A CA atoms."""
    lines = path.read_text().splitlines()
    cols = []
    coords = []
    plddts = []
    in_atom_site = False
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line == "loop_":
            i += 1
            header = []
            while i < len(lines) and lines[i].strip().startswith("_"):
                header.append(lines[i].strip())
                i += 1
            if header and header[0].startswith("_atom_site."):
                cols = [h.split(".", 1)[1] for h in header]
                col_idx = {name: idx for idx, name in enumerate(cols)}
                in_atom_site = True
                seen_seq = set()
                while i < len(lines):
                    raw = lines[i].strip()
                    if not raw or raw.startswith("#") or raw == "loop_" or raw.startswith("_"):
                        break
                    parts = raw.split()
                    if len(parts) >= len(cols):
                        group = parts[col_idx["group_PDB"]]
                        atom_id = parts[col_idx["label_atom_id"]].strip("\"'")
                        alt_id = parts[col_idx["label_alt_id"]] if "label_alt_id" in col_idx else "."
                        seq_id = parts[col_idx["label_seq_id"]]
                        if group == "ATOM" and atom_id == "CA" and alt_id in (".", "?", "A") and seq_id not in seen_seq:
                            seen_seq.add(seq_id)
                            coords.append(
                                [
                                    float(parts[col_idx["Cartn_x"]]),
                                    float(parts[col_idx["Cartn_y"]]),
                                    float(parts[col_idx["Cartn_z"]]),
                                ]
                            )
                            plddts.append(float(parts[col_idx["B_iso_or_equiv"]]))
                    i += 1
                break
            continue
        i += 1
    if not in_atom_site or not coords:
        raise ValueError(f"No CA atoms parsed from {path}")
    xyz = np.asarray(coords, dtype=np.float32)
    plddt = np.asarray(plddts, dtype=np.float32)
    # Boltz-2 may store pLDDT on [0, 1] or [0, 100]; protein_ca.npz uses [0, 100].
    if plddt.max() <= 1.05:
        plddt = plddt * 100.0
    return xyz, plddt


def pack_structures(args):
    out = Path(args.out)
    prots = pd.read_csv(out / "novel_proteins.csv")
    boltz_root = Path(args.pack_structures)

    # Index all *_model_0.cif files by pid.
    cifs = {}
    for cif in boltz_root.rglob("*_model_0.cif"):
        pid = cif.name.replace("_model_0.cif", "")
        cifs[pid] = cif

    pids, offsets, aa_list, xyz_list, plddt_list = [], [0], [], [], []
    meta = []
    missing = []
    for row in prots.sort_values("pid").itertuples(index=False):
        cif = cifs.get(row.pid)
        if cif is None:
            missing.append(row.pid)
            continue
        xyz, plddt = parse_cif_ca(cif)
        if len(xyz) != len(row.Protein):
            raise RuntimeError(
                f"{row.pid}: parsed {len(xyz)} CA atoms, expected {len(row.Protein)}"
            )
        pids.append(row.pid)
        aa_list.extend(list(row.Protein))
        xyz_list.append(xyz)
        plddt_list.append(plddt)
        offsets.append(offsets[-1] + len(xyz))
        meta.append(
            {
                "pid": row.pid,
                "length": len(xyz),
                "mean_plddt": float(plddt.mean()),
                "source_cif": str(cif.name),
            }
        )

    if not pids:
        raise SystemExit(f"No structures found under {boltz_root}")

    np.savez_compressed(
        out / "novel_protein_ca.npz",
        pid=np.asarray(pids),
        offset=np.asarray(offsets, dtype=np.int64),
        aa=np.asarray(aa_list),
        ca_xyz=np.vstack(xyz_list).astype(np.float32),
        plddt=np.concatenate(plddt_list).astype(np.float32),
    )
    meta_df = pd.DataFrame(meta)
    meta_df.to_csv(out / "novel_structures.csv", index=False)
    print(
        json.dumps(
            {
                "packed": len(pids),
                "missing": len(missing),
                "median_mean_plddt": float(meta_df["mean_plddt"].median()),
                "min_mean_plddt": float(meta_df["mean_plddt"].min()),
                "max_mean_plddt": float(meta_df["mean_plddt"].max()),
            },
            indent=2,
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/novel")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--pack-structures", default=None)
    args = ap.parse_args()
    if args.pack_structures:
        pack_structures(args)
    else:
        prepare(args)


if __name__ == "__main__":
    main()
