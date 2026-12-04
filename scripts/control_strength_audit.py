#!/usr/bin/env python3
"""How much of the thing a control is meant to remove does it actually remove?

The report's deciding arm is shuffled_coords, and its strength is an empirical
question, not a design claim. Two measurements here, both cheap and both
previously asserted in prose rather than measured:

1. The protein contact map survives the in-model shuffle. The spatial k-NN
   edges are built once from the true coordinates in e3dti.data.protein_graph
   and never rebuilt, and each edge keeps its true sequence separation in
   `eattr`. So the shuffled arm still sees which residues are close together.
   This script measures how much that is worth: what share of genuine
   long-range Ca contacts the surviving edge set still names. If that share is
   high, "coordinates contribute nothing" is too strong a reading of a failed
   condition (ii), and the supportable statement is narrower: continuous
   distance beyond the contact graph contributes nothing.

2. --scramble-protein-graph closes it, and this checks that it does, by
   repeating the same measurement on edges built from permuted coordinates.

It also counts the parameters that cannot affect the output. EGNN.forward
returns node features and discards the updated coordinates, so the final
layer's coordinate MLP in each branch receives no gradient and moves nothing.
That matters for the capacity-matched comparison: the baseline is matched on
nominal parameter count, and these parameters are nominal only.

Writes results/control_strength.json. Reads the pinned dataset revision, CPU
only, about one minute.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

from e3dti.data import K_NEIGHBORS, load_protein_structures, protein_graph
from e3dti.model import SEP_BINS, E3DTI, DrugBAN2D

ROOT = Path(__file__).resolve().parents[1]

# Sequence separation beyond which a contact is "long-range", i.e. tertiary
# structure rather than the local chain order a sequence model already has.
LONG_RANGE = K_NEIGHBORS
CONTACT_ANGSTROM = 8.0
# Enough proteins for a stable share; the measurement is per-protein and the
# spread is small, so reading all 4,517 would cost minutes to change nothing.
SAMPLE = 400
MIN_RESIDUES = 60


def contact_recovery(sequence, xyz, plddt, scramble_seed=None):
    """Share of true long-range contacts named by an edge the model still sees.

    Both directions count: an edge (i, j) carries information from i to j, so a
    contact is represented in the graph if either direction is present.
    """
    graph = protein_graph(
        sequence, xyz, plddt, geometry_neighbors=True, scramble_seed=scramble_seed
    )
    edges = set(map(tuple, graph["edge"].t().tolist()))
    position = torch.tensor(xyz, dtype=torch.float32)
    distance = torch.cdist(position, position)
    index = torch.arange(len(position))
    far = (index[:, None] - index[None, :]).abs() > LONG_RANGE
    contacts = ((distance < CONTACT_ANGSTROM) & far).nonzero().tolist()
    if not contacts:
        return None, 0
    named = sum(1 for i, j in contacts if (i, j) in edges or (j, i) in edges)
    return named / len(contacts), len(contacts)


def long_range_edge_share(sequence, xyz, plddt):
    """Share of the spatial k-NN edges that a sequence model could not have."""
    graph = protein_graph(sequence, xyz, plddt, geometry_neighbors=True)
    src, dst = graph["edge"]
    separation = (src - dst).abs()
    return float((separation > LONG_RANGE).float().mean())


def topology_agreement(sequence, xyz, plddt):
    """Jaccard overlap of the spatial k-NN edge set with the sequence k-NN one.

    Near 1 would mean the spatial graph is the sequence graph in disguise and
    carries no structural information worth controlling for.
    """
    spatial = protein_graph(sequence, xyz, plddt, geometry_neighbors=True)
    sequential = protein_graph(sequence, xyz, plddt, geometry_neighbors=False)
    a = set(map(tuple, spatial["edge"].t().tolist()))
    b = set(map(tuple, sequential["edge"].t().tolist()))
    return len(a & b) / len(a | b)


def dead_parameters():
    """Parameters that receive no gradient, found by taking a gradient.

    Asserting this from the source would be a reading of the code; running one
    backward pass is a measurement of it, and it keeps working if the
    architecture changes.
    """
    torch.manual_seed(0)
    model = E3DTI()
    n_drug, n_protein, n_graphs = 6, 10, 4

    def skeleton(n_nodes, n_edges_per_node):
        total = n_graphs * n_nodes
        return {
            "pos": torch.randn(total, 3),
            "batch": torch.arange(n_graphs).repeat_interleave(n_nodes),
            "idx": torch.arange(n_nodes).repeat(n_graphs),
            "edge": torch.stack(
                [
                    torch.arange(total).repeat_interleave(n_edges_per_node),
                    torch.randint(0, total, (total * n_edges_per_node,)),
                ]
            ),
            "n_graphs": torch.tensor(n_graphs),
        }

    drug = skeleton(n_drug, 3)
    drug["feat"] = torch.zeros(n_graphs * n_drug, 8, dtype=torch.long)
    drug["eattr"] = torch.randint(0, 5, (n_graphs * n_drug * 3,))
    protein = skeleton(n_protein, 3)
    protein["feat"] = torch.zeros(n_graphs * n_protein, dtype=torch.long)
    protein["eattr"] = torch.randint(0, len(SEP_BINS) + 1, (n_graphs * n_protein * 3,))
    protein["plddt"] = torch.rand(n_graphs * n_protein)

    logits, _ = model(drug, protein)
    F.binary_cross_entropy_with_logits(logits, torch.ones(n_graphs)).backward()

    dead = {
        name: parameter.numel()
        for name, parameter in model.named_parameters()
        if parameter.grad is None or parameter.grad.abs().sum().item() == 0
    }
    total = sum(p.numel() for p in model.parameters())
    baseline = sum(p.numel() for p in DrugBAN2D(dim=202).parameters())
    effective = total - sum(dead.values())
    return {
        "e3dti_parameters": total,
        "e3dti_effective_parameters": effective,
        "baseline_parameters": baseline,
        "dead_parameters": sum(dead.values()),
        "dead_share": sum(dead.values()) / total,
        "dead_names": sorted(dead),
        "nominal_gap": (baseline - total) / total,
        "effective_gap": (baseline - effective) / effective,
    }


def main():
    root = snapshot_download(
        "Xingqiao-2002/DTI",
        repo_type="dataset",
        allow_patterns=["main/protein_af3/protein_ca.npz"],
    )
    structures = load_protein_structures(
        Path(root) / "main/protein_af3/protein_ca.npz"
    )
    chosen = [
        protein_id
        for protein_id in sorted(structures)
        if len(structures[protein_id][1]) >= MIN_RESIDUES
    ][:SAMPLE]

    kept, scrambled, long_range, agreement, contact_counts = [], [], [], [], []
    for protein_id in chosen:
        sequence, xyz, plddt = structures[protein_id]
        share, count = contact_recovery(sequence, xyz, plddt)
        if share is None:
            continue
        kept.append(share)
        contact_counts.append(count)
        scrambled.append(
            contact_recovery(
                sequence, xyz, plddt, scramble_seed=int(protein_id[:8], 16)
            )[0]
        )
        long_range.append(long_range_edge_share(sequence, xyz, plddt))
        agreement.append(topology_agreement(sequence, xyz, plddt))

    report = {
        "proteins": len(kept),
        "median_residues": int(
            np.median([len(structures[p][1]) for p in chosen])
        ),
        "long_range_definition": {
            "sequence_separation_above": LONG_RANGE,
            "ca_distance_below_angstrom": CONTACT_ANGSTROM,
        },
        "median_long_range_contacts_per_protein": int(np.median(contact_counts)),
        "contacts_named_under_shuffle": {
            "mean": float(np.mean(kept)),
            "min": float(np.min(kept)),
        },
        "contacts_named_under_scrambled_graph": {
            "mean": float(np.mean(scrambled)),
            "max": float(np.max(scrambled)),
        },
        "long_range_share_of_edges": float(np.mean(long_range)),
        "spatial_vs_sequence_jaccard": float(np.mean(agreement)),
        "capacity": dead_parameters(),
    }

    out = ROOT / "results/control_strength.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as handle:
        json.dump(report, handle, indent=2)

    capacity = report["capacity"]
    print(f"{report['proteins']} proteins, median {report['median_residues']} residues")
    print(
        "long-range contacts still named by an edge under the in-model shuffle: "
        f"{100 * report['contacts_named_under_shuffle']['mean']:.2f}% "
        f"(worst protein {100 * report['contacts_named_under_shuffle']['min']:.2f}%)"
    )
    print(
        "the same, with --scramble-protein-graph: "
        f"{100 * report['contacts_named_under_scrambled_graph']['mean']:.2f}% "
        f"(best protein {100 * report['contacts_named_under_scrambled_graph']['max']:.2f}%)"
    )
    print(
        f"{100 * report['long_range_share_of_edges']:.1f}% of spatial edges are "
        f"long-range; Jaccard with the sequence k-NN is "
        f"{report['spatial_vs_sequence_jaccard']:.3f}"
    )
    print(
        f"E3DTI {capacity['e3dti_parameters']:,} parameters, of which "
        f"{capacity['dead_parameters']:,} ({100 * capacity['dead_share']:.2f}%) "
        f"take no gradient; baseline {capacity['baseline_parameters']:,}, so the "
        f"gap is {100 * capacity['nominal_gap']:+.3f}% nominal and "
        f"{100 * capacity['effective_gap']:+.3f}% effective"
    )
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
