"""Second polymer system: polyacrylonitrile (PAN) in DMF, pooled from four studies.

Data: all electrospinning-data.org v5 records of neat PAN with concentration in wt%,
complete process parameters and fibre diameter (selection as in screen_datasets.py; the
only other PAN study in the release reports PAN/ZnO composite fibres with concentration
in mg/mL and is therefore not pooled).

1. Model check: cross-validation on unseen settings (as `cogniespinid train`), on unseen
   studies, and without the one study that collected fibres over an ethanol bath.
2. Parameter recovery: grouped 5-fold split by setting. For every held-out record the
   measured diameter is the target; recipes are designed from a model trained on the
   other folds and compared with the settings actually used. Baselines: five uniformly
   random recipes, and the five training runs with the closest measured diameters.
   Squared-error objective on one XGBoost model vs robust objective on a 20-member ensemble.
3. Worked example: five recipes for 200 nm PAN fibres from a model trained on all data.

Writes results/pan_check.csv, pan_recovery_per_target.csv, pan_recovery_stats.txt and
pan_worked_example.csv.

Usage:
    python scripts/fetch_esd_data.py          # provides data/esd_v5_full.csv
    python paper/extension/pan_study.py
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from screen_datasets import INPUTS, leave_study_out_r2, qualifying_records
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from cogniespinid.cli import XGB_DEFAULTS
from cogniespinid.design import design
from cogniespinid.models.ensemble import BootstrapEnsemble
from cogniespinid.validation import _setting_groups, cross_validate

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
K, TOL, RESTARTS = 5, 2.0, 3
ROBUST_PARAMS = {"uncertainty_weight": 1.0, "domain_weight": 100.0}
WORKED_TARGET = 200.0


def single():
    return XGBRegressor(**XGB_DEFAULTS, n_jobs=1)


def ensemble():
    return BootstrapEnsemble(single(), n_members=20, seed=0)


def norm_dist(A, b, span):
    A = np.atleast_2d(A)
    return np.linalg.norm((A - b) / span, axis=1) / np.sqrt(A.shape[1])


def pan_data():
    rec = qualifying_records()
    return rec[rec["polymer_1"] == "PAN"].reset_index(drop=True)


def model_check(g):
    X, y = g[INPUTS].to_numpy(float), g["diameter"].to_numpy(float)
    rows = [{"check": "unseen settings (5-fold, replicates grouped)", **cross_validate(ensemble(), X, y)}]
    rows.append({"check": "unseen study (leave one study out)", "r2": leave_study_out_r2(g),
                 "n_rows": len(g)})
    bath = g["collector_type"].astype(str).str.contains("bath", case=False)
    h = g[~bath]
    rows.append({"check": "unseen settings, without ethanol-bath study",
                 **cross_validate(ensemble(), h[INPUTS].to_numpy(float), h["diameter"].to_numpy(float))})
    return pd.DataFrame(rows)


def recovery(g):
    X, y = g[INPUTS].to_numpy(float), g["diameter"].to_numpy(float)
    groups = _setting_groups(X)
    rng = np.random.default_rng(7)
    rows = []
    for fold, (train, test) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
        Xtr, ytr = X[train], y[train]
        lo, hi = Xtr.min(axis=0), Xtr.max(axis=0)
        span = np.where(hi - lo > 0, hi - lo, 1.0)
        bounds = list(zip(lo, hi))
        models = {"SURROGATE": single().fit(Xtr, ytr), "ROBUST": ensemble().fit(Xtr, ytr)}
        for i in test:
            truth, target = X[i], y[i]
            row = {"record": int(i), "fold": fold, "target": target, "study": g["doi"].iloc[i]}
            R = rng.uniform(lo, hi, size=(20000, K, len(INPUTS)))
            row["random5"] = (np.linalg.norm((R - truth) / span, axis=2) / np.sqrt(len(INPUTS))).min(axis=1).mean()
            closest = np.argsort(np.abs(ytr - target))[:K]
            row["lookup5"] = norm_dist(Xtr[closest], truth, span).min()
            for name, m in models.items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rec = design(m, target, bounds, feature_names=INPUTS, objective=name,
                                 objective_params=ROBUST_PARAMS if name == "ROBUST" else None,
                                 reference_X=Xtr, n_recipes=K, tolerance=TOL, n_restarts=RESTARTS, seed=fold)
                P = rec[INPUTS].to_numpy(float)
                dist_to_data = np.array([norm_dist(Xtr, p, span).min() for p in P])
                row[f"{name}_abs_error"] = rec["abs_error"].iloc[0]
                row[f"{name}_d_min"] = norm_dist(P, truth, span).min()
                row[f"{name}_data_distance"] = dist_to_data[0]
            rows.append(row)
    return pd.DataFrame(rows)


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(0)
    d = a - b
    boot = rng.choice(d, size=(10000, len(d))).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return (f"{a.mean():.3f} vs {b.mean():.3f}; difference {d.mean():+.3f} [95% CI {lo:+.3f}, {hi:+.3f}], "
            f"a better in {int((d < 0).sum())}/{len(d)}, Wilcoxon p = {wilcoxon(a, b).pvalue:.2g}")


def main():
    g = pan_data()
    OUT.mkdir(exist_ok=True)
    lines = [f"PAN data: {len(g)} records, {g['doi'].nunique()} studies, "
             f"{len(g[INPUTS].drop_duplicates())} distinct settings, solvents {sorted(g['solvents'].unique())}, "
             f"diameter {g['diameter'].min():.0f}-{g['diameter'].max():.0f} nm"]

    check = model_check(g)
    check.to_csv(OUT / "pan_check.csv", index=False)
    lines += ["", "Model check"] + [f"  {r.check}: R2 = {r.r2:.3f}" for r in check.itertuples()]

    per = recovery(g)
    per.to_csv(OUT / "pan_recovery_per_target.csv", index=False)
    lines += ["", f"Parameter recovery ({len(per)} held-out targets; normalised distance, lower is better)",
              f"  nearest of 5 recipes, robust vs random-5:      {paired(per.ROBUST_d_min, per.random5)}",
              f"  nearest of 5 recipes, robust vs lookup-5:      {paired(per.ROBUST_d_min, per.lookup5)}",
              f"  nearest of 5 recipes, squared error vs random-5: {paired(per.SURROGATE_d_min, per.random5)}",
              f"  nearest of 5 recipes, squared error vs lookup-5: {paired(per.SURROGATE_d_min, per.lookup5)}",
              f"  distance to training data, robust vs squared error: "
              f"{paired(per.ROBUST_data_distance, per.SURROGATE_data_distance)}",
              f"  prediction error (nm), robust vs squared error: {paired(per.ROBUST_abs_error, per.SURROGATE_abs_error)}"]

    X, y = g[INPUTS].to_numpy(float), g["diameter"].to_numpy(float)
    model = ensemble().fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recipes = design(model, WORKED_TARGET, pd.DataFrame(X, columns=INPUTS), objective="ROBUST",
                         objective_params=ROBUST_PARAMS, reference_X=X, n_recipes=K, seed=0)
    recipes.to_csv(OUT / "pan_worked_example.csv", index=False)
    lines += ["", f"Worked example, target {WORKED_TARGET:g} nm "
                  f"({recipes.attrs['n_within_tolerance']} of {recipes.attrs['n_evaluated']} candidates within "
                  f"+/-{recipes.attrs['tolerance']:.3g} nm)", recipes.round(3).to_string(index=False)]

    text = "\n".join(lines)
    (OUT / "pan_recovery_stats.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
