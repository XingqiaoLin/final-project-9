#!/usr/bin/env python3
"""Regenerate every number and figure in the written document.

Reads only data/clean/dti.duckdb (built by build_data_store.py) and the
committed run artifacts in results/runs/. CPU only, no GPU, no API key.
Writes report/numbers.json and report/figures/*.png.
"""
import json
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/runs/biosnap_cluster"
ARMS = [("drugban_matched", "DrugBAN matched (2D)"),
        ("full", "E3DTI full (3D)"),
        ("shuffled_coords", "E3DTI shuffled coords")]
SEEDS = [1, 2, 3]
INK, GRID = "#1f2933", "#d6dbe1"
COLOR = {"drugban_matched": "#7b9fd4", "full": "#e08a7d", "shuffled_coords": "#b9b2d9"}


def style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)


# The shuffled_coords arm draws a fresh coordinate permutation on every forward
# pass, so its evaluation is stochastic: the final re-scoring of the restored
# best checkpoint is a different draw from the one recorded during training, and
# the two validation AUROCs differ in the fourth decimal. The choice of epoch is
# not affected -- the gap is ~6e-4 against a seed spread of ~4e-3 -- so the epoch
# is checked exactly and the score within tolerance. The deterministic arms are
# held to 0.
STOCHASTIC_EVAL_ARMS = {"shuffled_coords"}
VAL_AUROC_TOLERANCE = 2e-3


def verify_run(arm, seed, result, history):
    """Check a run's reported best epoch against its own history.

    The report and reproduce.sh both promise this check, and it is the only
    thing standing between a committed artifact and a table built from a number
    that the run's own epoch log contradicts. Returns the observed gap so
    numbers.json records it rather than merely asserting it was small.
    """
    where = f"{arm}/seed_{seed}"
    # scripts/finalize_run.py sets this when it recovers numbers from a run
    # that was killed before its epoch loop ended. Such a run is legitimate to
    # look at and not legitimate to average into an arm: it had a shorter
    # budget than the arm it would sit in, and the matched budget is the whole
    # basis of the comparison. The flag existed for this check; nothing was
    # performing it.
    if result.get("finalized_early"):
        raise SystemExit(
            f"{where}: results.json is marked finalized_early, so this run was "
            "stopped before its epoch budget was spent. Re-run it or drop it; "
            "do not average it into an arm."
        )
    argmax = int(np.argmax(history["val_auroc"].values)) + 1
    if argmax != result["best_epoch"]:
        raise SystemExit(
            f"{where}: results.json reports best_epoch={result['best_epoch']} "
            f"but history.csv peaks at epoch {argmax}"
        )
    if len(history) != result["config"]["epochs"] and result["best_epoch"] != len(history):
        raise SystemExit(
            f"{where}: history has {len(history)} epochs, config asked for "
            f"{result['config']['epochs']}, and early stopping did not fire"
        )
    gap = float(result["validation"]["auroc"] - history["val_auroc"].max())
    limit = VAL_AUROC_TOLERANCE if arm in STOCHASTIC_EVAL_ARMS else 0.0
    if abs(gap) > limit:
        raise SystemExit(
            f"{where}: reported validation AUROC "
            f"{result['validation']['auroc']:.6f} differs from its history's "
            f"best {history['val_auroc'].max():.6f} by {gap:+.2e}, above the "
            f"{limit:.0e} allowed for this arm"
        )
    return gap


def load_runs():
    rows = []
    for arm, label in ARMS:
        for seed in SEEDS:
            d = json.loads((RUNS / arm / f"seed_{seed}/results.json").read_text())
            h = pd.read_csv(RUNS / arm / f"seed_{seed}/history.csv")
            rows.append(dict(
                val_auroc_vs_history=verify_run(arm, seed, d, h),
                arm=arm, label=label, seed=seed,
                best_epoch=d["best_epoch"], epochs=d["config"]["epochs"],
                val_auroc=d["validation"]["auroc"], val_auprc=d["validation"]["auprc"],
                test_auroc=d["test"]["auroc"], test_auprc=d["test"]["auprc"],
                threshold=d["test"]["threshold"], accuracy=d["test"]["accuracy"],
                sensitivity=d["test"]["sensitivity"], specificity=d["test"]["specificity"],
                precision=d["test"]["precision"], f1=d["test"]["f1"],
                n_train=d["n_pairs"]["train"], n_val=d["n_pairs"]["val"], n_test=d["n_pairs"]["test"],
                seconds=d["elapsed_seconds"], history=h,
                audit=d["split_audit"]))
    return pd.DataFrame(rows)


def trivial_table():
    """The three trivial baselines, as table rows.

    These used to live only in results/trivial_baseline.json while the three
    deep arms came through numbers.json, which left the top three rows of the
    results table as the only numbers in the document typed in by hand. That is
    how the prevalence row came to claim an AUPRC of 0.526 -- the value from the
    row below it -- when a constant score's AUPRC is the test positive rate,
    0.503. Everything in the table now comes from one file.
    """
    path = ROOT / "results/trivial_baseline.json"
    if not path.exists():
        raise SystemExit(
            f"{path} is missing; run scripts/trivial_baseline.py first "
            "(reproduce.sh does this in step 4)"
        )
    t = json.loads(path.read_text())
    rows = [dict(arm="prevalence", label="Prevalence (constant score)",
                 val_auroc=None, test_auroc=t["prevalence"]["test_auroc"],
                 test_auprc=t["prevalence"]["test_auprc"], test_auroc_sd=0.0)]
    for arm, label in [("drug_only", "Morgan fingerprint only (LR)"),
                       ("fp_plus_aac", "Fingerprint + AA composition (LR)")]:
        rows.append(dict(arm=arm, label=label,
                         val_auroc=t[arm]["val_auroc_mean"],
                         test_auroc=t[arm]["test_auroc_mean"],
                         test_auprc=t[arm]["test_auprc_mean"],
                         test_auroc_sd=t[arm]["test_auroc_sd"]))
    # A constant score cannot rank, so its AUPRC must equal the test positive
    # rate exactly. If this ever drifts, the baseline is not what it claims.
    if abs(t["prevalence"]["test_auprc"] - t["test_positive_rate"]) > 1e-12:
        raise SystemExit(
            "prevalence AUPRC {:.6f} is not the test positive rate {:.6f}"
            .format(t["prevalence"]["test_auprc"], t["test_positive_rate"])
        )
    return rows, t


def identity_table():
    """Sequence-identity audit, loaded from the file the script writes.

    Kept out of this module because it takes about three minutes of alignment
    and everything else here is a SQL query. reproduce.sh runs it first.
    """
    path = ROOT / "results/protein_identity.json"
    if not path.exists():
        raise SystemExit(
            f"{path} is missing; run scripts/protein_identity_audit.py first "
            "(reproduce.sh does this in step 4)"
        )
    return json.loads(path.read_text())


def control_strength_table():
    """How much the geometry controls remove, loaded from its own script.

    Separate for the same reason as identity_table: it reads every structure in
    the pinned release and the rest of this module is SQL. reproduce.sh runs it
    before this one.
    """
    path = ROOT / "results/control_strength.json"
    if not path.exists():
        raise SystemExit(
            f"{path} is missing; run scripts/control_strength_audit.py first "
            "(reproduce.sh does this in step 4)"
        )
    report = json.loads(path.read_text())
    # The document reads a failed condition (ii) narrowly because of this
    # number. If a change to the graph ever made the in-model shuffle a
    # complete control, the narrow reading would be wrong, so refuse rather
    # than publish a stale qualification.
    kept = report["contacts_named_under_shuffle"]["mean"]
    if kept < 0.5:
        raise SystemExit(
            f"the in-model shuffle now leaves only {100 * kept:.1f}% of "
            "long-range contacts in the graph; the document's limitation "
            "paragraph describes a partial control and would need rewriting"
        )
    return report


def selection_set_table():
    """What selecting on an in-domain validation set costs, from its script."""
    path = ROOT / "results/selection_set.json"
    if not path.exists():
        raise SystemExit(
            f"{path} is missing; run scripts/selection_set_audit.py first "
            "(reproduce.sh does this in step 4)"
        )
    report = json.loads(path.read_text())
    regimes = {entry["regime"]: entry for entry in report["regimes"]}
    # The document reports the shipped carve-out as in-domain and the
    # protein-disjoint one as matching the test condition. If either stopped
    # being true the paragraph would be describing something else.
    if regimes["in-domain"]["val_rows_on_a_training_protein"] < 0.9:
        raise SystemExit("the shipped carve-out is no longer in-domain")
    if regimes["cold"]["val_rows_on_a_training_protein"] > 0.0:
        raise SystemExit("the protein-disjoint carve-out is no longer disjoint")
    return report


def conformer_stability_table():
    """Whether the drug geometry is stable enough to carry signal."""
    path = ROOT / "results/conformer_stability.json"
    if not path.exists():
        raise SystemExit(
            f"{path} is missing; run scripts/conformer_stability_audit.py "
            "first (reproduce.sh does this in step 4)"
        )
    report = json.loads(path.read_text())
    # The document uses this to rule out an explanation of the headline null
    # result. If regeneration ever moved distances as far as the shuffle does,
    # the explanation would be back and the sentence would be wrong.
    if report["regenerated_as_share_of_shuffled"] > 0.5:
        raise SystemExit(
            "regenerating a conformer now moves distances "
            f"{100 * report['regenerated_as_share_of_shuffled']:.0f}% as far "
            "as the shuffle; the document rules that explanation out and would "
            "need rewriting"
        )
    return report


def cold_validation_table():
    """The protein-disjoint-validation runs, and the interval on their gap.

    These are not in results/runs/ and must not be: they saw a different
    validation carve-out, so they are a different experiment and belong beside
    the committed nine rather than inside them.
    """
    root = ROOT / "results/runs-coldval/biosnap_cluster_coldval"
    if not root.exists():
        raise SystemExit(f"{root} is missing; unpack the cold-validation runs")
    arms = {}
    for path in sorted(root.glob("*/seed_*/results.json")):
        run = json.loads(path.read_text())
        arm = path.parents[1].name
        arms.setdefault(arm, {})[run["config"]["seed"]] = run
    if set(arms) != {"full", "drugban_matched"}:
        raise SystemExit(f"expected two arms under {root}, found {sorted(arms)}")

    seeds = sorted(set(arms["full"]) & set(arms["drugban_matched"]))
    per_seed = {
        seed: arms["full"][seed]["test"]["auroc"]
        - arms["drugban_matched"][seed]["test"]["auroc"]
        for seed in seeds
    }
    interval = json.loads((ROOT / "results/bootstrap_ci.json").read_text())
    key = "biosnap_cluster_coldval/full-minus-drugban_matched"
    aggregate = interval.get("arm_means", {}).get(key)
    if aggregate is None:
        raise SystemExit(
            "results/bootstrap_ci.json has no arm-mean interval for the "
            "cold-validation arms; run scripts/bootstrap_ci.py --runs "
            "results/runs-coldval"
        )
    return {
        "seeds": seeds,
        "arms": {
            arm: {
                "test_auroc_mean": sum(
                    runs[s]["test"]["auroc"] for s in seeds
                ) / len(seeds),
                "best_epochs": [runs[s]["best_epoch"] for s in seeds],
            }
            for arm, runs in arms.items()
        },
        "gap_per_seed": per_seed,
        "gap_mean": sum(per_seed.values()) / len(per_seed),
        "interval": aggregate,
    }


def full_matrix_cost(con, runs):
    """What the 72-run matrix would have cost, derived rather than asserted.

    The document says one dataset only, and has to say what the alternative
    would have cost. That figure began as a pre-run estimate of 4.6 minutes per
    epoch, which our own artifacts do not support: the E3DTI arm ran 8,787
    training pairs for 10 epochs in 18.8 minutes, so 12.8 ms per
    (training pair x epoch). Scaling that by each split's own training size is
    a number a reader can check from this store and the committed runs, which
    the 4.6 was not.

    The matrix is scripts/run_experiment_matrix.py with --all-datasets
    --all-ablations: 6 splits x 4 geometry ablations x 3 seeds = 72 runs.
    """
    arm = runs[runs.arm == "full"].iloc[0]
    seconds_per_pair_epoch = arm.seconds / (arm.epochs * arm.n_train)
    train_pairs = con.execute(
        "SELECT sum(c) FROM (SELECT count(*) AS c FROM pairs "
        "WHERE frame='train' GROUP BY dataset, split)"
    ).fetchone()[0]
    runs_per_split = 4 * 3  # four geometry ablations, three seeds
    return {
        "seconds_per_train_pair_epoch": float(seconds_per_pair_epoch),
        "train_pairs_across_six_splits": int(train_pairs),
        "runs": 6 * runs_per_split,
        "epochs_assumed": 50,
        "gpu_hours": float(
            seconds_per_pair_epoch * train_pairs * runs_per_split * 50 / 3600
        ),
    }


def overlap_table(con):
    """Share of test pairs whose drug and protein both appear in training."""
    rows = []
    for dataset, split in [("biosnap", "random"), ("biosnap", "cluster"),
                           ("bindingdb", "random"), ("bindingdb", "cluster"),
                           ("human", "random"), ("human", "cold")]:
        q = """
        WITH tr AS (SELECT DISTINCT did, pid FROM pairs
                    WHERE dataset=? AND split=? AND frame='train'),
             te AS (SELECT did, pid FROM pairs
                    WHERE dataset=? AND split=? AND frame='test')
        SELECT count(*) AS n,
               avg(CASE WHEN te.did IN (SELECT did FROM tr) THEN 1 ELSE 0 END) AS drug_seen,
               avg(CASE WHEN te.pid IN (SELECT pid FROM tr) THEN 1 ELSE 0 END) AS prot_seen,
               avg(CASE WHEN te.did IN (SELECT did FROM tr)
                         AND te.pid IN (SELECT pid FROM tr) THEN 1 ELSE 0 END) AS both_seen
        FROM te"""
        n, d, p, b = con.execute(q, [dataset, split] * 2).fetchone()
        # Entity overlap with VALIDATION, not just training. Validation selects
        # the checkpoint and the decision threshold, so a test protein seen
        # there is leakage too -- and it is invisible to the train-only audit
        # above, which reports 0.0% for human/cold while 41.5% of its test rows
        # use a protein its validation set contains.
        v = con.execute(
            """SELECT avg(CASE WHEN pid IN (SELECT DISTINCT pid FROM pairs
                   WHERE dataset=? AND split=? AND frame='val') THEN 1 ELSE 0 END)
               FROM pairs WHERE dataset=? AND split=? AND frame='test'""",
            [dataset, split] * 2).fetchone()[0]
        rows.append(dict(dataset=dataset, split=split, test_pairs=int(n),
                         drug_seen=d, protein_seen=p, both_seen=b,
                         protein_in_val=v))
    return pd.DataFrame(rows)


def integrity_table(con):
    rows = []
    for dataset, split in [("biosnap", "random"), ("biosnap", "cluster"),
                           ("bindingdb", "random"), ("bindingdb", "cluster"),
                           ("human", "random"), ("human", "cold")]:
        # Explicit frame order: a bare GROUP BY returns rows in whatever order
        # the hash table yields, which made numbers.json differ between runs
        # that computed identical values.
        sizes = {frame: con.execute(
            "SELECT count(*) FROM pairs WHERE dataset=? AND split=? AND frame=?",
            [dataset, split, frame]).fetchone()[0]
            for frame in ("train", "val", "test")}
        dups = {}
        for frame in ("train", "val", "test"):
            dups[frame] = con.execute(
                """SELECT count(*) - count(DISTINCT (did, pid)) FROM pairs
                   WHERE dataset=? AND split=? AND frame=?""",
                [dataset, split, frame]).fetchone()[0]
        over = {}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            over[f"{a}_{b}"] = con.execute(
                """SELECT count(*) FROM (
                     SELECT DISTINCT did, pid FROM pairs WHERE dataset=? AND split=? AND frame=?
                     INTERSECT
                     SELECT DISTINCT did, pid FROM pairs WHERE dataset=? AND split=? AND frame=?)""",
                [dataset, split, a, dataset, split, b]).fetchone()[0]
        rows.append(dict(dataset=dataset, split=split, **{f"n_{k}": v for k, v in sizes.items()},
                         **{f"dup_{k}": v for k, v in dups.items()}, **over))
    return pd.DataFrame(rows)


def stereo_table(con):
    q = """
    WITH d AS (SELECT DISTINCT dataset, split, did FROM pairs)
    SELECT d.dataset, d.split, count(*) AS drugs,
           avg(CASE WHEN s.n_stereocentres > 0 THEN 1 ELSE 0 END) AS with_stereocentre
    FROM d JOIN stereo s USING (did) GROUP BY 1, 2 ORDER BY 1, 2"""
    return con.execute(q).df()


def fig_overlap_and_collapse(overlap, runs, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.3), facecolor="white",
                                   gridspec_kw={"width_ratios": [1.35, 1]})
    sub = overlap.copy()
    sub["name"] = sub.dataset + "/" + sub.split
    sub = sub.sort_values("both_seen")
    bars = ax1.barh(sub.name, sub.both_seen * 100, color="#7b9fd4", height=0.62)
    bars[-1].set_color("#e08a7d"); bars[-2].set_color("#e08a7d")
    for y, v in zip(range(len(sub)), sub.both_seen * 100):
        ax1.text(v + 1.5, y, f"{v:.1f}%", va="center", fontsize=8.5, color=INK)
    style(ax1); ax1.xaxis.grid(True, color=GRID, lw=0.7); ax1.yaxis.grid(False)
    ax1.set_xlim(0, 112); ax1.set_xlabel("test pairs with drug and protein seen in training (%)", fontsize=9)
    ax1.set_title("a   How much of each benchmark is recognition", loc="left", fontsize=10.5, color=INK, pad=10)

    base = runs[runs.arm == "drugban_matched"]
    x = np.arange(2)
    for seed, g in base.groupby("seed"):
        ax2.plot(x, [g.val_auroc.iloc[0], g.test_auroc.iloc[0]], "-o", ms=5,
                 color="#7b9fd4", alpha=0.85, lw=1.6)
    mv, mt = base.val_auroc.mean(), base.test_auroc.mean()
    ax2.annotate(f"−{mv - mt:.3f} AUROC", xy=(0.5, (mv + mt) / 2), ha="center",
                 fontsize=9.5, color=INK, fontweight="bold")
    ax2.text(0, mv + 0.012, f"{mv:.3f}", ha="center", fontsize=9, color=INK)
    ax2.text(1, mt - 0.025, f"{mt:.3f}", ha="center", fontsize=9, color=INK)
    style(ax2); ax2.set_xticks(x); ax2.set_xticklabels(["validation\n(in-domain)", "test\n(unseen drugs + proteins)"], fontsize=9)
    ax2.set_xlim(-0.35, 1.35); ax2.set_ylim(0.6, 0.94); ax2.set_ylabel("AUROC", fontsize=9)
    ax2.set_title("b   2D baseline, BioSNAP cluster (3 seeds)", loc="left", fontsize=10.5, color=INK, pad=10)
    fig.tight_layout(); fig.savefig(path, dpi=200, facecolor="white"); plt.close(fig)


def fig_arms(runs, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.3), facecolor="white",
                                   gridspec_kw={"width_ratios": [1, 1.15]})
    order = [a for a, _ in ARMS]
    labels = ["DrugBAN\nmatched (2D)", "E3DTI\nfull (3D)", "E3DTI\nshuffled coords"]
    for i, arm in enumerate(order):
        g = runs[runs.arm == arm]
        m, s = g.test_auroc.mean(), g.test_auroc.std(ddof=1)
        ax1.bar(i, m, yerr=s, capsize=4, color=COLOR[arm], width=0.6,
                error_kw=dict(ecolor=INK, lw=1.1))
        ax1.plot(np.full(3, i) + np.linspace(-0.14, 0.14, 3), g.test_auroc.values, "o",
                 ms=4, color=INK, alpha=0.55, zorder=3)
        ax1.text(i, m + s + 0.012, f"{m:.3f}", ha="center", fontsize=9, color=INK)
    style(ax1); ax1.set_xticks(range(3)); ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0.6, 0.79); ax1.set_ylabel("test AUROC", fontsize=9)
    ax1.set_title("a   Held-out test, BioSNAP cluster", loc="left", fontsize=10.5, color=INK, pad=10)

    for arm in order:
        g = runs[runs.arm == arm]
        hs = np.vstack([h.val_auroc.values for h in g.history])
        ep = g.history.iloc[0].epoch.values
        ax2.plot(ep, hs.mean(0), "-o", ms=3.5, lw=1.7, color=COLOR[arm],
                 label=dict(ARMS)[arm])
        ax2.fill_between(ep, hs.min(0), hs.max(0), color=COLOR[arm], alpha=0.18, lw=0)
    style(ax2); ax2.set_xlabel("epoch", fontsize=9); ax2.set_ylabel("validation AUROC", fontsize=9)
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax2.set_title("b   Validation curves (mean, min–max over 3 seeds)", loc="left", fontsize=10.5, color=INK, pad=10)
    fig.tight_layout(); fig.savefig(path, dpi=200, facecolor="white"); plt.close(fig)


def main():
    con = duckdb.connect(str(ROOT / "data/clean/dti.duckdb"), read_only=True)
    runs = load_runs()
    trivial, trivial_raw = trivial_table()
    overlap, integrity, stereo = overlap_table(con), integrity_table(con), stereo_table(con)

    summary = (runs.groupby(["arm", "label"])
               .agg(test_auroc_mean=("test_auroc", "mean"), test_auroc_sd=("test_auroc", lambda s: s.std(ddof=1)),
                    test_auprc_mean=("test_auprc", "mean"), test_auprc_sd=("test_auprc", lambda s: s.std(ddof=1)),
                    val_auroc_mean=("val_auroc", "mean"), val_auroc_sd=("val_auroc", lambda s: s.std(ddof=1)),
                    gpu_minutes=("seconds", lambda s: s.mean() / 60))
               .reset_index())

    def arm(a):
        return runs[runs.arm == a].set_index("seed")

    paired_full_base = (arm("full").test_auroc - arm("drugban_matched").test_auroc)
    paired_full_shuf = (arm("full").test_auroc - arm("shuffled_coords").test_auroc)

    out = {
        "runs": runs.drop(columns=["history"]).to_dict("records"),
        "summary": summary.to_dict("records"),
        "trivial_baselines": trivial,
        "protein_identity": identity_table(),
        "control_strength": control_strength_table(),
        "selection_set": selection_set_table(),
        "conformer_stability": conformer_stability_table(),
        "cold_validation": cold_validation_table(),
        "trivial_baseline_pairs": trivial_raw["n_pairs"],
        "overlap": overlap.to_dict("records"),
        "integrity": integrity.to_dict("records"),
        "stereo": stereo.to_dict("records"),
        "paired_differences": {
            "full_minus_baseline": {"per_seed": paired_full_base.round(6).to_dict(),
                                    "mean": float(paired_full_base.mean()),
                                    "sd": float(paired_full_base.std(ddof=1))},
            "full_minus_shuffled": {"per_seed": paired_full_shuf.round(6).to_dict(),
                                    "mean": float(paired_full_shuf.mean()),
                                    "sd": float(paired_full_shuf.std(ddof=1))},
        },
        "baseline_collapse": {
            "val_mean": float(arm("drugban_matched").val_auroc.mean()),
            "test_mean": float(arm("drugban_matched").test_auroc.mean()),
            "drop": float(arm("drugban_matched").val_auroc.mean() - arm("drugban_matched").test_auroc.mean()),
        },
        "split_sizes": {"train": int(runs.n_train.iloc[0]), "val": int(runs.n_val.iloc[0]),
                        "test": int(runs.n_test.iloc[0])},
        "full_matrix_cost": full_matrix_cost(con, runs),
        "total_gpu_minutes": float(runs.seconds.sum() / 60),
        "store": json.loads((ROOT / "data/clean/manifest.json").read_text()),
    }
    (ROOT / "report/numbers.json").write_text(json.dumps(out, indent=2, default=float))

    # The figures are committed, so a fresh clone already has this directory --
    # but deleting the generated outputs and rebuilding them is exactly how you
    # check that they regenerate, and without this that check dies on a
    # FileNotFoundError from matplotlib after all the work is done.
    (ROOT / "report/figures").mkdir(parents=True, exist_ok=True)
    fig_overlap_and_collapse(overlap, runs, ROOT / "report/figures/fig1_split_audit.png")
    fig_arms(runs, ROOT / "report/figures/fig2_results.png")

    pd.set_option("display.width", 200, "display.max_columns", 50)
    print(pd.DataFrame(trivial).round(4).to_string(index=False))
    print()
    print(summary.round(4).to_string(index=False))
    print("best-epoch check vs history (reported val AUROC - history max):",
          {f"{r.arm}/{r.seed}": round(r.val_auroc_vs_history, 6)
           for r in runs.itertuples()})
    print()
    print(overlap.round(4).to_string(index=False))
    print()
    print(integrity.to_string(index=False))
    print()
    print(stereo.round(4).to_string(index=False))
    print()
    print("full - baseline per seed:", paired_full_base.round(4).to_dict())
    print("full - shuffled per seed:", paired_full_shuf.round(4).to_dict())
    print("total GPU minutes:", round(out["total_gpu_minutes"], 1))
    con.close()


if __name__ == "__main__":
    main()
