#!/usr/bin/env python3
"""Train one reproducible E3DTI run from the command line."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from e3dti.data import (
    PairDataset,
    audit_splits,
    clean_splits,
    collate_pairs,
    drug_graph,
    load_drug_conformers,
    load_protein_structures,
    protein_graph,
    read_splits,
    stable_id,
)
from e3dti.model import E3DTI, DrugBAN2D


VALID_SPLITS = {
    "bindingdb": ("random", "cluster"),
    "biosnap": ("random", "cluster"),
    "human": ("random", "cold"),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=VALID_SPLITS, default="biosnap")
    parser.add_argument("--split", default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--drug-layers", type=int, default=4)
    parser.add_argument("--protein-layers", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--ablation", choices=sorted(E3DTI.ABLATIONS), default="full")
    parser.add_argument(
        "--drug-chirality",
        action="store_true",
        help="give the drug branch the tetrahedral chirality tag. The "
        "encoders see only interatomic distances, which reflection preserves, "
        "so without this the branch cannot distinguish a molecule from its "
        "mirror image -- and ~45%% of benchmark drugs have a stereocentre.",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="ask torch for order-independent kernels and fail rather than "
        "fall back. Off by default: the committed runs were made without it, "
        "and on CUDA it can change which kernel runs. See seed_everything.",
    )
    parser.add_argument(
        "--masked-protein-norm",
        action="store_true",
        help="2D baseline only: compute the protein CNN's BatchNorm statistics "
        "over real residues instead of over the padded dense tensor. Without "
        "it a protein's embedding depends in training on the longest protein "
        "batched beside it. Off by default so the committed runs stay "
        "reproducible; see e3dti.model.MaskedBatchNorm1d.",
    )
    parser.add_argument(
        "--protein-disjoint-val",
        action="store_true",
        help="carve the cluster split's validation set out as whole proteins, "
        "so the set every selection decision reads is out-of-domain the way "
        "the test set is. The shipped carve-out splits rows, leaving 99.7%% of "
        "biosnap/cluster validation rows on a training protein against 0.0%% of "
        "test rows. Off by default so the committed runs stay reproducible; "
        "see e3dti.data.protein_disjoint_carve.",
    )
    parser.add_argument(
        "--scramble-protein-graph",
        action="store_true",
        help="build the protein's k-NN edges from permuted coordinates, so the "
        "contact map goes too. --ablation shuffled_coords alone permutes "
        "coordinates after the edges were chosen, leaving a topology that names "
        "99.97%% of long-range contacts; adding this makes the protein side a "
        "complete geometry control at the same capacity and edge count. The "
        "run the report names as the one that would close that gap is "
        "--ablation shuffled_coords --scramble-protein-graph.",
    )
    parser.add_argument(
        "--arch",
        choices=ARCHITECTURES,
        default="e3dti",
        help="e3dti is the 3D model; drugban is the 2D baseline at --dim; "
        "drugban_matched widens it to E3DTI's parameter count, which is the "
        "comparison the check-in feedback asked for",
    )
    parser.add_argument(
        "--clean-splits",
        action="store_true",
        help="drop duplicate rows and cross-split pair leakage before "
        "training. Off by default: the shipped rows keep results comparable "
        "with published DrugBAN numbers. Intended for human/cold, whose "
        "validation and test sets share 12 pairs. See "
        "docs/data_integrity_audit.md.",
    )
    parser.add_argument("--max-train-pairs", type=int)
    parser.add_argument("--max-val-pairs", type=int)
    parser.add_argument("--max-test-pairs", type=int)
    parser.add_argument(
        "--data-root",
        default=None,
        help="optional local directory containing main/ (skips Hugging Face "
        "download; useful on offline compute nodes)",
    )
    parser.add_argument("--output-root", default="runs")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from last.pt in the output directory if one exists, and "
        "skip the run entirely if results.json is already there. Intended for "
        "session-limited platforms such as Kaggle and Colab.",
    )
    return parser.parse_args()


def choose_device(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed, deterministic=False):
    """Seed every generator the run draws from.

    `deterministic` additionally asks torch for kernels whose output does not
    depend on scheduling. It is off by default and must stay off to reproduce
    the committed runs, which were made without it: on CUDA the flag can select
    a different kernel for the same operation, and a different kernel is a
    different summation order.

    It is not cosmetic here. Both encoders aggregate messages with
    `index_add_`, and every node receives several, so the indices are full of
    duplicates. CUDA does not fix the order in which duplicate indices
    accumulate, which is why a rerun of a GPU arm lands within about 1e-3 of
    the committed figure rather than on it exactly. On CPU the same code is
    bit-reproducible, which is what scripts/verify_training_determinism.py
    checks. If a deterministic kernel is unavailable torch raises rather than
    quietly carrying on, and that is the behaviour we want from this flag.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Must be set before the first CUDA matmul; harmless on CPU.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


CHECKPOINT_NAME = "last.pt"

# Width chosen so the baseline's parameter count lands within 0.2% of E3DTI's
# at the default settings (1,649,040 against 1,646,686). The check-in feedback
# asked for a capacity-matched control: without it, a win for E3DTI could be
# explained by it simply being the larger model. Verified by
# tests/test_drugban_baseline.py, which fails if the gap exceeds 2%.
MATCHED_BASELINE_DIM = 202

# Base seed for --max-*-pairs subsampling, deliberately not the training seed.
# A cap decides which rows are in a frame, which is split membership, and
# membership has to be identical across seeds or the reported spread stops
# being model variance. Offset per frame so train/val/test draw different
# subsets, and fixed so seeds 1/2/3 draw the same ones.
CAP_SEED = 0

ARCHITECTURES = ("e3dti", "drugban", "drugban_matched")


def build_model(args):
    """One place where architecture choice happens, so the trainer, the
    parameter-count script and the tests cannot disagree about what
    `--arch drugban_matched` means."""
    if args.arch == "e3dti":
        if getattr(args, "masked_protein_norm", False):
            raise ValueError(
                "--masked-protein-norm applies to the 2D baseline's protein "
                "CNN; E3DTI's protein branch normalises per node with "
                "LayerNorm and has no padded BatchNorm to mask"
            )
        return E3DTI(
            dim=args.dim,
            drug_layers=args.drug_layers,
            protein_layers=args.protein_layers,
            ablation=args.ablation,
            drug_chirality=args.drug_chirality,
        )
    if args.ablation != "full":
        raise ValueError(
            f"--ablation {args.ablation} is a geometry ablation and means "
            f"nothing for --arch {args.arch}, which has no geometry"
        )
    dim = MATCHED_BASELINE_DIM if args.arch == "drugban_matched" else args.dim
    return DrugBAN2D(
        dim=dim,
        drug_chirality=args.drug_chirality,
        masked_protein_norm=getattr(args, "masked_protein_norm", False),
    )


def run_arm_name(config):
    """The name identifying one experimental arm, from a run's own config.

    One definition, used both to lay out the output directory and to group
    finished runs afterwards. They were separate, and the copy in
    scripts/summarize_results.py grouped on `ablation` alone: a
    `--arch drugban_matched` run and an `--arch e3dti --ablation full` run both
    record `ablation: "full"`, so the baseline and the 3D model were averaged
    into a single row. Nothing in the report came through that path, but it
    ships in the zip and the table it printed looked ordinary.

    Takes a mapping so it works on `vars(args)` during a run and on
    `results.json["config"]` long after.
    """
    arch = config.get("arch", "e3dti")
    name = config["ablation"] if arch == "e3dti" else arch
    if config.get("drug_chirality"):
        name += "_chiral"
    if config.get("masked_protein_norm"):
        name += "_maskednorm"
    if config.get("scramble_protein_graph"):
        name += "_scrambledgraph"
    return name


def run_dataset_name(config):
    """Dataset and split, with runs on different data kept apart.

    Both suffixes change which rows are in which frame, so they belong here
    and not in the arm name: two arms are only comparable when they saw the
    same split, and a shared directory would let --resume treat one as the
    other's finished run.
    """
    suffix = "_cleaned" if config.get("clean_splits") else ""
    if config.get("protein_disjoint_val"):
        suffix += "_coldval"
    return f"{config['dataset']}_{config['split']}{suffix}"


def capture_rng_state():
    """Batch order and dropout draw from these, so a resumed run must restore
    them or it is not the same run the seed promised."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # torch.set_rng_state insists on a CPU uint8 tensor and raises
    # "RNG state must be a torch.ByteTensor" otherwise. A checkpoint reloaded
    # on a different torch build can hand back something that is uint8 in
    # value but not that exact type, which killed every resumed run on
    # torch 2.14 while passing on 2.15. Coercing costs nothing and makes the
    # checkpoint portable across the versions a free GPU session happens to
    # give you.
    torch.set_rng_state(state["torch"].cpu().to(torch.uint8))


def save_checkpoint(path, payload):
    """Write via a temporary file: a session killed mid-write must not leave a
    corrupt checkpoint behind, which would cost the whole run."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def stratified_cap(frame, maximum, seed):
    """Take a stratified subsample of `frame`, keyed to `seed`.

    `seed` here must not be the training seed. Which rows a cap keeps is split
    membership, and docs/experiment_protocol.md requires membership to be
    identical across seeds so that seed spread measures model variance alone.
    Keying this to the training seed is the same defect as the validation
    carve-out bug in the report's Section 4, and it would be harder to notice:
    it only bites when a cap is in force, which is exactly the quick smoke runs
    nobody audits. See CAP_SEED.
    """
    if maximum is None or maximum >= len(frame):
        return frame.reset_index(drop=True)
    if maximum < frame["Y"].nunique():
        raise ValueError("Sample cap must be at least the number of label classes")
    selected, _ = train_test_split(
        frame,
        train_size=maximum,
        random_state=seed,
        stratify=frame["Y"],
    )
    return selected.reset_index(drop=True)


DATASET_REVISION = "498c529b226f0229c5d54c06b07f1cade64e4a45"


def prepare_data(args):
    if getattr(args, "data_root", None):
        root = args.data_root
    else:
        root = snapshot_download(
            "Xingqiao-2002/DTI",
            repo_type="dataset",
            revision=DATASET_REVISION,
            allow_patterns=[
                f"main/{args.dataset}/{args.split}/*",
                "main/drug_sdf/drug_conformers.sdf.gz",
                "main/protein_af3/protein_ca.npz",
            ],
        )
    frames = read_splits(
        root,
        args.dataset,
        args.split,
        protein_disjoint_val=getattr(args, "protein_disjoint_val", False),
    )
    # Audit the files as shipped, before any cleaning, so the record in
    # results.json always describes what the published split actually contains.
    original_audit = audit_splits(frames)
    cleaning_report = None
    if args.clean_splits:
        frames, cleaning_report = clean_splits(frames)
        print("cleaned=", cleaning_report, flush=True)
        remaining = audit_splits(frames)
        if any(remaining[key] for key in remaining):
            raise RuntimeError(
                f"cleaning left leakage behind: {remaining}"
            )
    caps = {
        "train": args.max_train_pairs,
        "val": args.max_val_pairs,
        "test": args.max_test_pairs,
    }
    frames = {
        name: stratified_cap(frame, caps[name], CAP_SEED + i)
        for i, (name, frame) in enumerate(frames.items())
    }

    conformers = load_drug_conformers(
        Path(root) / "main/drug_sdf/drug_conformers.sdf.gz"
    )
    structures = load_protein_structures(
        Path(root) / "main/protein_af3/protein_ca.npz"
    )
    for name, frame in frames.items():
        frame = frame.copy()
        frame["did"] = frame["SMILES"].map(stable_id)
        frame["pid"] = frame["Protein"].map(stable_id)
        covered = frame["did"].isin(conformers) & frame["pid"].isin(structures)
        if not covered.all():
            print(f"{name}: dropping {(~covered).sum()} pairs without both structures")
        frames[name] = frame[covered].reset_index(drop=True)

    combined = pd.concat(frames.values(), ignore_index=True)
    drug_graphs = {
        drug_id: drug_graph(conformers[drug_id])
        for drug_id in combined["did"].unique()
    }
    # Read the flag off the ablation table rather than restating the list here,
    # so a new ablation cannot silently get the wrong protein edge topology.
    # Spatial k-NN edges are built only when the protein branch keeps geometry;
    # the shuffled_* ablations do keep it, and randomise the coordinates inside
    # the model instead.
    protein_uses_geometry = E3DTI.ABLATIONS[args.ablation][1]
    # Keyed to the protein id, so the permutation is the same in every run and
    # for every seed: the edge set is part of the input, not part of the model.
    scramble = getattr(args, "scramble_protein_graph", False)
    protein_graphs = {
        protein_id: protein_graph(
            *structures[protein_id],
            geometry_neighbors=protein_uses_geometry,
            scramble_seed=int(protein_id[:8], 16) if scramble else None,
        )
        for protein_id in combined["pid"].unique()
    }
    return frames, drug_graphs, protein_graphs, original_audit, cleaning_report


def make_loaders(args, frames, drug_graphs, protein_graphs):
    loaders = {}
    for name, frame in frames.items():
        shuffle = name == "train"
        dataset = PairDataset(frame, drug_graphs, protein_graphs)
        loaders[name] = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch,
            shuffle=shuffle,
            collate_fn=collate_pairs,
            num_workers=args.workers,
            persistent_workers=args.workers > 0,
            drop_last=shuffle,
        )
    if len(loaders["train"]) == 0:
        raise ValueError("Training set is smaller than one full batch")
    return loaders


def move_graph(graph, device):
    return {key: value.to(device, non_blocking=True) for key, value in graph.items()}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    labels, probabilities = [], []
    for drug, protein, label in loader:
        logits, _ = model(move_graph(drug, device), move_graph(protein, device))
        labels.append(label.numpy())
        probabilities.append(torch.sigmoid(logits).float().cpu().numpy())
    y = np.concatenate(labels)
    probability = np.concatenate(probabilities)
    loss = F.binary_cross_entropy(
        torch.tensor(probability).clamp(1e-7, 1 - 1e-7), torch.tensor(y)
    ).item()
    return y, probability, {
        "auroc": roc_auc_score(y, probability),
        "auprc": average_precision_score(y, probability),
        "loss": loss,
    }


def main():
    args = parse_args()
    if args.split not in VALID_SPLITS[args.dataset]:
        raise ValueError(f"{args.dataset} supports {VALID_SPLITS[args.dataset]}, not {args.split!r}")
    if args.scramble_protein_graph:
        if args.arch != "e3dti":
            raise ValueError(
                "--scramble-protein-graph rebuilds the E3DTI protein branch's "
                f"spatial k-NN; --arch {args.arch} has no spatial graph to "
                "rebuild"
            )
        if not E3DTI.ABLATIONS[args.ablation][1]:
            raise ValueError(
                f"--ablation {args.ablation} already switches the protein "
                "geometry pathway off, so permuting the coordinates its edges "
                "were built from changes nothing that reaches the model"
            )
    seed_everything(args.seed, deterministic=args.deterministic)
    device = choose_device(args.device)
    # The cleaned and shipped versions of a split are different experiments and
    # must not share a directory: results.json is what --resume uses to decide a
    # run is finished, so a shared path would let one silently stand in for the
    # other.
    output = (
        Path(args.output_root)
        / run_dataset_name(vars(args))
        / run_arm_name(vars(args))
        / f"seed_{args.seed}"
    )
    output.mkdir(parents=True, exist_ok=True)
    print(f"device={device} output={output}")

    if args.resume and (output / "results.json").exists():
        print(f"{output / 'results.json'} already exists; nothing to do")
        return

    started = time.time()
    frames, drug_graphs, protein_graphs, split_audit, cleaning_report = prepare_data(args)
    print(
        "pairs=",
        {name: len(frame) for name, frame in frames.items()},
        "split_audit=",
        split_audit,
    )
    loaders = make_loaders(args, frames, drug_graphs, protein_graphs)
    model = build_model(args).to(device)
    print(
        f"arch={args.arch} parameters="
        f"{sum(p.numel() for p in model.parameters()):,}"
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    total_steps = args.epochs * len(loaders["train"])
    warmup_steps = max(1, args.warmup_epochs * len(loaders["train"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1, (step + 1) / warmup_steps)
        * 0.5
        * (1 + math.cos(math.pi * min(step, total_steps) / total_steps)),
    )

    history = []
    best_auroc = -math.inf
    best_state = None
    bad_epochs = 0
    start_epoch = 1

    checkpoint_path = output / CHECKPOINT_NAME
    if args.resume and checkpoint_path.exists():
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        history = checkpoint["history"]
        best_auroc = checkpoint["best_auroc"]
        best_state = checkpoint["best_state"]
        bad_epochs = checkpoint["bad_epochs"]
        start_epoch = checkpoint["epoch"] + 1
        restore_rng_state(checkpoint["rng"])
        print(
            f"resumed at epoch {start_epoch} of {args.epochs} "
            f"(best val_auroc={best_auroc:.4f}, {bad_epochs} epochs without "
            f"improvement)"
        )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for drug, protein, label in loaders["train"]:
            logits, _ = model(move_graph(drug, device), move_graph(protein, device))
            loss = F.binary_cross_entropy_with_logits(logits, label.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
        _, _, validation = predict(model, loaders["val"], device)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / len(loaders["train"]),
            **{f"val_{key}": value for key, value in validation.items()},
        }
        history.append(row)
        improved = validation["auroc"] > best_auroc
        if improved:
            best_auroc = validation["auroc"]
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
            torch.save(
                {"model": best_state, "args": vars(args), "epoch": epoch},
                output / "best.pt",
            )
        else:
            bad_epochs += 1
        print(
            f"epoch={epoch} train_loss={row['train_loss']:.4f} "
            f"val_auroc={validation['auroc']:.4f} val_auprc={validation['auprc']:.4f}"
            + (" *" if improved else "")
        )
        save_checkpoint(
            checkpoint_path,
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
                "best_auroc": best_auroc,
                "best_state": best_state,
                "bad_epochs": bad_epochs,
                "rng": capture_rng_state(),
                "args": vars(args),
            },
        )
        # Written every epoch, not once at the end. A run killed by a session
        # timeout used to leave no readable progress file at all: the history
        # survived only inside last.pt, which is fine for resuming but useless
        # for watching a long run. Fifty rows of CSV costs nothing.
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        if bad_epochs >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("No valid checkpoint was produced")
    model.load_state_dict(best_state)
    val_y, val_p, validation = predict(model, loaders["val"], device)
    test_y, test_p, test = predict(model, loaders["test"], device)
    precision, recall, thresholds = precision_recall_curve(val_y, val_p)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    threshold = float(thresholds[np.argmax(f1[:-1])])
    tn, fp, fn, tp = confusion_matrix(
        test_y, test_p >= threshold, labels=[0, 1]
    ).ravel()
    test.update(
        threshold=threshold,
        accuracy=(tp + tn) / len(test_y),
        sensitivity=tp / max(tp + fn, 1),
        specificity=tn / max(tn + fp, 1),
        precision=tp / max(tp + fp, 1),
        f1=2 * tp / max(2 * tp + fp + fn, 1),
    )
    # Per-pair predictions, which the aggregate metrics cannot substitute for.
    # Without them nobody can put an interval on a reported AUROC, break it
    # down by protein, or check calibration, and recovering them means
    # retraining on a GPU. They are a few hundred kilobytes.
    #
    # The validation and test loaders do not shuffle and do not drop a partial
    # batch, so row order is frame order; the assertion is there because that
    # is a property of make_loaders rather than of anything local, and a future
    # change to it would silently mislabel every row.
    predictions = []
    for name, labels, probabilities in (
        ("val", val_y, val_p),
        ("test", test_y, test_p),
    ):
        frame = frames[name]
        if len(frame) != len(labels):
            raise RuntimeError(
                f"{name}: {len(labels)} predictions for {len(frame)} rows; "
                "the loader must not shuffle or drop rows for these to line up"
            )
        predictions.append(
            pd.DataFrame(
                {
                    "split": name,
                    "did": frame["did"].to_numpy(),
                    "pid": frame["pid"].to_numpy(),
                    "y": labels,
                    "p": probabilities,
                }
            )
        )
    pd.concat(predictions, ignore_index=True).to_csv(
        output / "predictions.csv", index=False
    )

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    result = {
        "config": vars(args),
        "device": str(device),
        "gpu_name": gpu_name,
        "best_epoch": int(np.argmax([row["val_auroc"] for row in history]) + 1),
        "n_pairs": {name: len(frame) for name, frame in frames.items()},
        "split_audit": split_audit,
        "cleaning": cleaning_report,
        "validation": validation,
        "test": test,
        "elapsed_seconds": time.time() - started,
    }
    with open(output / "results.json", "w") as handle:
        json.dump(result, handle, indent=2, default=float)
    print(json.dumps(result["test"], indent=2))


if __name__ == "__main__":
    main()
