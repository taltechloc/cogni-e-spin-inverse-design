"""Baselines and paired statistics for the parameter-recovery study.

Reads results/recovery_per_sample.csv (from recovery_study.py) and adds, per held-out
target, four reference strategies that need no optimisation:

    random-1 / random-5   one or five recipes drawn uniformly from the design space
                          (expected distance, 20000 Monte Carlo draws)
    lookup-1 / lookup-5   the one or five development experiments whose measured
                          diameter is closest to the target, i.e. reusing past runs

Compared quantities (bounds-normalised distance / sqrt(d), in [0, 1]):
    single recipe   d_best of an optimiser   vs random-1 and lookup-1
    recipe set      d_min of an optimiser    vs random-5 and lookup-5
    robust vs plain data_distance, d_min and abs_error (same optimiser)

Paired two-sided Wilcoxon signed-rank tests over the 20 targets; 95 % bootstrap CIs of
the mean paired difference. Writes results/recovery_stats.csv and results/recovery_stats.txt.

Usage:
    python paper/extension/analyze_recovery.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / "results"
OPTIMIZERS = ["PSO", "DE", "BO", "GRID_SEARCH", "GA", "RANDOM_SEARCH", "SA"]


def boot_ci(diff, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, size=(n, len(diff)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def paired(a, b, label_a, label_b, quantity):
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    p = wilcoxon(a, b).pvalue if np.any(diff != 0) else 1.0
    lo, hi = boot_ci(diff)
    return {"quantity": quantity, "a": label_a, "b": label_b, "mean_a": a.mean(), "mean_b": b.mean(),
            "mean_diff": diff.mean(), "ci_low": lo, "ci_high": hi, "a_better_count": int(np.sum(diff < 0)),
            "n": len(diff), "wilcoxon_p": p}


def baselines():
    dev = pd.read_csv(ROOT / "data" / "dev.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    names = [c for c in dev.columns if c != "diameter"]
    lo, hi = dev[names].min().to_numpy(float), dev[names].max().to_numpy(float)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    d = len(names)
    rng = np.random.default_rng(7)
    rows = []
    for i, rec in test.iterrows():
        x = rec[names].to_numpy(float)
        R = rng.uniform(lo, hi, size=(20000, 5, d))
        dist = np.linalg.norm((R - x) / span, axis=2) / np.sqrt(d)
        order = np.argsort(np.abs(dev["diameter"].to_numpy() - rec["diameter"]))
        look = np.linalg.norm((dev[names].to_numpy(float)[order[:5]] - x) / span, axis=1) / np.sqrt(d)
        rows.append({"sample": i, "random1": dist[:, 0].mean(), "random5": dist.min(axis=1).mean(),
                     "lookup1": look[0], "lookup5": look.min(),
                     "lookup1_abs_error": abs(dev["diameter"].iloc[order[0]] - rec["diameter"])})
    return pd.DataFrame(rows)


def main():
    per = pd.read_csv(RES / "recovery_per_sample.csv")
    per = per[per.optimizer != "RANDOM_RECIPES"]
    base = baselines()
    stats = []
    for opt in OPTIMIZERS:
        for obj in ("SURROGATE", "ROBUST"):
            r = per[(per.optimizer == opt) & (per.objective == obj)].sort_values("sample")
            b = base.set_index("sample").loc[r["sample"]]
            tag = f"{opt}/{obj}"
            stats.append(paired(r.d_best, b.random1, tag, "random-1", "single recipe distance (d_best)"))
            stats.append(paired(r.d_best, b.lookup1, tag, "lookup-1", "single recipe distance (d_best)"))
            stats.append(paired(r.d_min, b.random5, tag, "random-5", "recipe set distance (d_min)"))
            stats.append(paired(r.d_min, b.lookup5, tag, "lookup-5", "recipe set distance (d_min)"))
        s = per[(per.optimizer == opt) & (per.objective == "SURROGATE")].sort_values("sample")
        q = per[(per.optimizer == opt) & (per.objective == "ROBUST")].sort_values("sample")
        for col, name in (("data_distance", "distance to nearest training point"), ("d_min", "recipe set distance (d_min)"),
                          ("abs_error", "prediction error of best recipe (nm)")):
            stats.append(paired(q[col], s[col], f"{opt}/ROBUST", f"{opt}/SURROGATE", name))

    out = pd.DataFrame(stats)
    out.to_csv(RES / "recovery_stats.csv", index=False)
    base.to_csv(RES / "recovery_baselines.csv", index=False)

    with open(RES / "recovery_stats.txt", "w") as f:
        f.write("Baselines (mean over 20 held-out targets)\n")
        f.write(base[["random1", "random5", "lookup1", "lookup5", "lookup1_abs_error"]].mean().round(4).to_string())
        f.write("\n\nPaired comparisons (a - b; negative = a closer/better); Wilcoxon signed-rank, n = 20\n")
        with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 500):
            f.write(out.round(4).to_string(index=False))
        f.write("\n")
    print((RES / "recovery_stats.txt").read_text())


if __name__ == "__main__":
    main()
