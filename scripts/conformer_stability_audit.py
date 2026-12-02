#!/usr/bin/env python3
"""Is the drug geometry under test stable enough to carry signal?

Every compound in this project has exactly one 3D structure: a single
ETKDGv3+MMFF94 conformer, generated once and stored. The drug branch reads it
as if it were the molecule's shape. It is not; it is one low-energy guess among
many, it is not the bound pose, and a second run of the same generator on the
same molecule returns a different one.

That matters for how the headline null result should be read. Condition (ii)
asked whether the full model beats one whose coordinates are shuffled among its
atoms every forward pass, and it failed. The usual reading is "the model was
not using the geometry". There is a second reading, and this script measures
which one the data supports: if re-generating a conformer perturbs interatomic
distances about as much as the shuffle does, then the shuffle is not destroying
a signal the model had, because at that scale there was no stable signal to
have.

The comparison is between distance matrices rather than coordinates, because
the encoder reads only distances and is invariant to rotation and translation
by construction. Three quantities per molecule, over every atom pair:

  regenerated  mean |d - d'| between the stored conformer and a fresh one
  shuffled     mean |d - d'| between the stored conformer and itself with the
               coordinates permuted among its atoms, which is the control arm
  resolution   the RBF's centre spacing, 20 A over 32 centres, below which two
               distances are nearly the same input to the model

Writes results/conformer_stability.json. CPU, under a minute.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from e3dti.data import load_drug_conformers
from e3dti.model import RBF

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]

# Read off the encoder rather than restated here, so a change to the RBF cannot
# leave this audit quietly describing the old one.
RBF_SPACING = float(RBF().mu[1] - RBF().mu[0])

SAMPLE = 400
MIN_ATOMS = 6
# Not the seed the shipped conformers were made with: the question is what a
# second, equally valid generation looks like, not whether the generator is
# deterministic (it is, given a seed).
REGENERATION_SEED = 20260101
SHUFFLE_SEED = 7


def pairwise(positions):
    delta = positions[:, None, :] - positions[None, :, :]
    return np.sqrt((delta**2).sum(-1))


def upper(matrix):
    return matrix[np.triu_indices(len(matrix), k=1)]


def regenerate(molecule):
    """A second conformer for the same molecule, heavy atoms in the same order.

    Hydrogens are added for the embedding because ETKDG and MMFF94 both need
    them to produce a sensible geometry, and removed afterwards; RDKit appends
    them, so the heavy-atom order the stored conformer uses is preserved. The
    caller checks that anyway, since a silent reordering would turn this
    measurement into nonsense that still produces a number.
    """
    probe = Chem.AddHs(Chem.Mol(molecule))
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = REGENERATION_SEED
    if AllChem.EmbedMolecule(probe, parameters) != 0:
        return None
    AllChem.MMFFOptimizeMolecule(probe)
    probe = Chem.RemoveHs(probe)
    if probe.GetNumAtoms() != molecule.GetNumAtoms():
        return None
    if [a.GetSymbol() for a in probe.GetAtoms()] != [
        a.GetSymbol() for a in molecule.GetAtoms()
    ]:
        return None
    return probe.GetConformer().GetPositions()


def main():
    root = snapshot_download(
        "Xingqiao-2002/DTI",
        repo_type="dataset",
        allow_patterns=["main/drug_sdf/drug_conformers.sdf.gz"],
    )
    conformers = load_drug_conformers(
        Path(root) / "main/drug_sdf/drug_conformers.sdf.gz"
    )

    generator = np.random.default_rng(SHUFFLE_SEED)
    regenerated, shuffled, exceeds, atoms = [], [], [], []
    failed = 0
    for drug_id in sorted(conformers):
        if len(regenerated) >= SAMPLE:
            break
        molecule = conformers[drug_id]
        if molecule.GetNumAtoms() < MIN_ATOMS:
            continue
        stored = molecule.GetConformer().GetPositions()
        fresh = regenerate(molecule)
        if fresh is None:
            failed += 1
            continue
        base = upper(pairwise(stored))
        other = upper(pairwise(fresh))
        permuted = upper(pairwise(stored[generator.permutation(len(stored))]))
        regenerated.append(float(np.abs(base - other).mean()))
        shuffled.append(float(np.abs(base - permuted).mean()))
        exceeds.append(float((np.abs(base - other) > RBF_SPACING).mean()))
        atoms.append(molecule.GetNumAtoms())

    report = {
        "molecules": len(regenerated),
        "regeneration_failed": failed,
        "median_atoms": int(np.median(atoms)),
        "rbf_centre_spacing_angstrom": RBF_SPACING,
        "mean_distance_change_angstrom": {
            "regenerated_conformer": float(np.median(regenerated)),
            "shuffled_coordinates": float(np.median(shuffled)),
        },
        "regenerated_as_share_of_shuffled": float(
            np.median(regenerated) / np.median(shuffled)
        ),
        "pairs_moving_more_than_one_rbf_spacing": float(np.median(exceeds)),
    }

    out = ROOT / "results/conformer_stability.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as handle:
        json.dump(report, handle, indent=2)

    change = report["mean_distance_change_angstrom"]
    print(
        f"{report['molecules']} molecules, median {report['median_atoms']} atoms"
        + (f", {failed} failed to re-embed" if failed else "")
    )
    print(
        "median change in a typical interatomic distance:\n"
        f"  regenerating the conformer   {change['regenerated_conformer']:.2f} A\n"
        f"  shuffling the coordinates    {change['shuffled_coordinates']:.2f} A"
    )
    print(
        f"so re-generating moves distances "
        f"{100 * report['regenerated_as_share_of_shuffled']:.0f}% as far as the "
        "control arm does"
    )
    print(
        f"{100 * report['pairs_moving_more_than_one_rbf_spacing']:.0f}% of atom "
        f"pairs move by more than one RBF centre spacing ({RBF_SPACING:.2f} A), "
        "which is the scale at which the encoder can tell two distances apart"
    )
    print(f"wrote {out.relative_to(ROOT)}")



if __name__ == "__main__":
    main()
