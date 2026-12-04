#!/usr/bin/env python3
"""Frozen zero-shot evaluation of trained checkpoints on the Novel Target Benchmark.

Never tunes, selects epochs, or fits thresholds on novel targets: loads each
run's frozen `best.pt`, runs one forward pass over `novel_pairs.csv`, writes
`novel_predictions.csv`, and summarizes AUROC/AUPRC with protein-clustered
bootstrap 95% confidence intervals across three views:
  - all: all covered pairs (274 pos / 200 neg)
  - matched_proteins: only the 25 proteins that have both positives and negatives
  - ligand_novel: positives with max_tanimoto_to_train < 0.5 against all negatives
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from e3dti.data import (
    PairDataset,
    collate_pairs,
    drug_graph,
    load_drug_conformers,
    load_protein_structures,
    protein_graph,
)
from e3dti.model import E3DTI
from train_e3dti import (
    build_model,
    choose_device,
    move_graph,
    run_arm_name,
    run_dataset_name,
    seed_everything,
)


def protein_clustered_bootstrap(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0):
    """Bootstrap AUROC and AUPRC by resampling unique proteins with replacement."""
    rng = np.random.default_rng(seed)
    groups = [g[["y", "prob"]].to_numpy() for _, g in df.groupby("pid", sort=True)]
    n_groups = len(groups)
    aurocs, auprcs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n_groups, size=n_groups)
        sample = np.vstack([groups[i] for i in idx])
        y, p = sample[:, 0], sample[:, 1]
        if y.min() == y.max():
            continue
        aurocs.append(roc_auc_score(y, p))
        auprcs.append(average_precision_score(y, p))
    aurocs = np.asarray(aurocs)
    auprcs = np.asarray(auprcs)
    return {
        "n_pairs": int(len(df)),
        "n_pos": int((df["y"] == 1).sum()),
        "n_neg": int((df["y"] == 0).sum()),
        "n_proteins": int(n_groups),
        "auroc": float(roc_auc_score(df["y"], df["prob"])),
        "auroc_ci95": [float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5))],
        "auprc": float(average_precision_score(df["y"], df["prob"])),
        "auprc_ci95": [float(np.percentile(auprcs, 2.5)), float(np.percentile(auprcs, 97.5))],
        "valid_bootstraps": int(len(aurocs)),
    }


def score_subsets(df: pd.DataFrame, n_boot: int = 2000):
    matched = df[df["in_matched_proteins"].astype(bool)]
    lig_novel = df[(df["y"] == 0) | (df["max_tanimoto_to_train"] < 0.5)]
    return {
        "all": protein_clustered_bootstrap(df, n_boot=n_boot, seed=0),
        "matched_proteins": protein_clustered_bootstrap(matched, n_boot=n_boot, seed=1),
        "ligand_novel": protein_clustered_bootstrap(lig_novel, n_boot=n_boot, seed=2),
    }


@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    probs = []
    for drug, protein, _ in loader:
        logits, _ = model(move_graph(drug, device), move_graph(protein, device))
        probs.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--novel-dir", default="results/novel_benchmark")
    ap.add_argument("--runs-root", required=True, help="directory containing <dataset_split>/<arm>/seed_*/best.pt")
    ap.add_argument("--out-dir", default="results/novel")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    device = choose_device(args.device)
    novel_dir = Path(args.novel_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(novel_dir / "novel_pairs.csv")
    conformers = load_drug_conformers(novel_dir / "novel_drug_conformers.sdf.gz")
    structures = load_protein_structures(novel_dir / "novel_protein_ca.npz")

    covered = pairs["did"].isin(conformers) & pairs["pid"].isin(structures)
    dropped = int((~covered).sum())
    pairs = pairs[covered].reset_index(drop=True)
    pairs["Y"] = pairs["y"]
    print(f"novel pairs covered: {len(pairs)} (dropped {dropped}), device={device}", flush=True)

    drug_graphs = {did: drug_graph(conformers[did]) for did in pairs["did"].unique()}
    protein_graphs_cache = {}

    def get_protein_graphs(use_geo: bool):
        if use_geo not in protein_graphs_cache:
            protein_graphs_cache[use_geo] = {
                pid: protein_graph(*structures[pid], geometry_neighbors=use_geo)
                for pid in pairs["pid"].unique()
            }
        return protein_graphs_cache[use_geo]

    ckpts = sorted(Path(args.runs_root).glob("*/*/seed_*/best.pt"))
    if not ckpts:
        raise SystemExit(f"No best.pt checkpoints found under {args.runs_root}")

    records = []
    for ckpt_path in ckpts:
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = payload["args"]
        ds_name = run_dataset_name(cfg)
        arm_name = run_arm_name(cfg)
        seed = int(cfg["seed"])

        # Seed deterministically so stochastic shuffle controls are reproducible.
        seed_everything(seed)
        ns = SimpleNamespace(**cfg)
        model = build_model(ns).to(device)
        model.load_state_dict(payload["model"])

        use_geo = E3DTI.ABLATIONS[cfg["ablation"]][1]
        ds = PairDataset(pairs, drug_graphs, get_protein_graphs(use_geo))
        loader = torch.utils.data.DataLoader(
            ds, batch_size=args.batch, shuffle=False, collate_fn=collate_pairs, num_workers=0
        )
        probs = predict_probs(model, loader, device)

        pred_df = pairs[
            ["pair_id", "did", "pid", "y", "max_train_identity", "max_tanimoto_to_train", "in_matched_proteins"]
        ].copy()
        pred_df["prob"] = probs

        run_out = out_dir / ds_name / arm_name / f"seed_{seed}"
        run_out.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(run_out / "novel_predictions.csv", index=False)

        metrics = score_subsets(pred_df, n_boot=args.n_boot)
        entry = {
            "train_source": ds_name,
            "arm": arm_name,
            "seed": seed,
            "checkpoint_epoch": int(payload.get("epoch", -1)),
            "metrics": metrics,
        }
        (run_out / "novel_metrics.json").write_text(json.dumps(entry, indent=2))
        records.append(entry)
        print(
            f"{ds_name}/{arm_name}/seed_{seed}: "
            f"all={metrics['all']['auroc']:.4f} "
            f"matched={metrics['matched_proteins']['auroc']:.4f} "
            f"lig_novel={metrics['ligand_novel']['auroc']:.4f}",
            flush=True,
        )

    (out_dir / "novel_summary.json").write_text(
        json.dumps(
            {
                "n_covered": len(pairs),
                "n_dropped": dropped,
                "runs": records,
            },
            indent=2,
        )
    )
    print(f"wrote {out_dir / 'novel_summary.json'}")


if __name__ == "__main__":
    main()
