"""Parameter-recovery study on the 20 held-out experiments.

For every held-out experiment the measured diameter is used as the design target, and
Cogni-e-SpinID is asked for a set of recipes. Because the experiment's real process parameters
are known, we can measure how close the proposed recipes come to a recipe that is known
to produce that diameter, beyond the usual check of how well the surrogate's prediction
matches the target.

Metrics per sample (distances in bounds-normalised units, divided by sqrt(d) so they lie in [0, 1]):
    abs_error      |surrogate prediction - target| of the best recipe (nm)
    d_best         distance from the best recipe to the true parameters
    d_min          distance from the nearest of the k recipes to the true parameters
    hit            d_min <= RADIUS
    diversity      mean pairwise distance between the k recipes
    ambiguity      share of evaluated candidates predicted within +/-TOL nm of the target
    data_distance  distance from the best recipe to the nearest training point

Two objectives are compared: SURROGATE (squared error, saved XGBoost model of the
original study) and ROBUST (bootstrap ensemble of 20 XGBoost models, with uncertainty
and distance-to-data penalties). A random-recipe baseline gives the d_min and hit rate
expected from k uniformly drawn recipes.

Usage (from the repository root, after `python scripts/make_split.py`):
    python paper/extension/recovery_study.py [--restarts 3] [--only PSO DE]
"""

import argparse
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from cogniespinid.design import design
from cogniespinid.models.ensemble import BootstrapEnsemble

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
OPTIMIZERS = ["PSO", "DE", "BO", "GRID_SEARCH", "GA", "RANDOM_SEARCH", "SA"]
K = 5            # recipes returned per target
RADIUS = 0.10    # hit radius (normalised distance)
TOL = 2.0        # nm, tolerance for recipes and for the ambiguity share
ROBUST_PARAMS = {"uncertainty_weight": 1.0, "domain_weight": 100.0}
XGB_PARAMS = {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8,
              "colsample_bytree": 1.0, "random_state": 42, "n_jobs": 1}


def norm_dist(A, b, lo, span):
    A = np.atleast_2d(A)
    return np.linalg.norm((A - b) / span, axis=1) / np.sqrt(A.shape[1])


def mean_pairwise(A, lo, span):
    Z = (np.atleast_2d(A) - lo) / span
    if len(Z) < 2:
        return 0.0
    d = np.linalg.norm(Z[:, None] - Z[None], axis=2) / np.sqrt(Z.shape[1])
    return float(d[np.triu_indices(len(Z), 1)].mean())


def ambiguity(model, target, lo, hi, n=20000, seed=0):
    X = np.random.default_rng(seed).uniform(lo, hi, size=(n, len(lo)))
    return float(np.mean(np.abs(np.asarray(model.predict(X)) - target) <= TOL))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--only", nargs="+", choices=OPTIMIZERS)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)

    dev = pd.read_csv(ROOT / "data" / "dev.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    Xd, yd = dev.drop(columns="diameter"), dev["diameter"]
    names = list(Xd.columns)
    lo, hi = Xd.min().to_numpy(float), Xd.max().to_numpy(float)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    bounds = dict(zip(names, zip(lo, hi)))

    single = joblib.load(ROOT / "paper" / "saved_models" / "XGBoost_model.pkl")
    single.set_params(n_jobs=1)
    ensemble = BootstrapEnsemble(XGBRegressor(**XGB_PARAMS), n_members=20, seed=0).fit(Xd.values, yd.values)
    configs = {"SURROGATE": (single, {}), "ROBUST": (ensemble, ROBUST_PARAMS)}

    rows = []
    rng = np.random.default_rng(2026)
    for i, rec in test.iterrows():
        x_true, target = rec[names].to_numpy(float), float(rec["diameter"])
        rand = rng.uniform(lo, hi, size=(5000, K, len(names)))
        d_rand = np.linalg.norm((rand - x_true) / span, axis=2).min(axis=1) / np.sqrt(len(names))
        rows.append({"sample": i, "target": target, "optimizer": "RANDOM_RECIPES", "objective": "-",
                     "d_min": float(d_rand.mean()), "hit": float(np.mean(d_rand <= RADIUS))})
        amb = ambiguity(single, target, lo, hi)
        for opt in args.only or OPTIMIZERS:
            for obj_name, (model, params) in configs.items():
                t0 = time.time()
                recipes = design(model, target, bounds, optimizer=opt, objective=obj_name, objective_params=params,
                                 reference_X=Xd.values, n_recipes=K, tolerance=TOL, n_restarts=args.restarts,
                                 seed=1000 * i)
                R = recipes[names].to_numpy(float)
                d = norm_dist(R, x_true, lo, span)
                rows.append({
                    "sample": i, "target": target, "optimizer": opt, "objective": obj_name,
                    "abs_error": float(recipes["abs_error"].iloc[0]),
                    "predicted_std": float(recipes["predicted_std"].iloc[0]),
                    "d_best": float(d[0]), "d_min": float(d.min()), "hit": float(d.min() <= RADIUS),
                    "diversity": mean_pairwise(R, lo, span), "n_recipes": len(R),
                    "data_distance": float(recipes["data_distance"].iloc[0]),
                    "ambiguity": amb, "seconds": time.time() - t0,
                })
        timing = ", ".join(f"{r['optimizer']}/{r['objective'][0]} {r['seconds']:.0f}s"
                           for r in rows[-2 * len(args.only or OPTIMIZERS):])
        print(f"sample {i + 1}/{len(test)} done ({timing})", flush=True)

    per_sample = pd.DataFrame(rows)
    per_sample.to_csv(OUT / "recovery_per_sample.csv", index=False)
    summary = (per_sample.groupby(["optimizer", "objective"], sort=False)
               .agg(abs_error_mean=("abs_error", "mean"), d_best_mean=("d_best", "mean"),
                    d_min_mean=("d_min", "mean"), hit_rate=("hit", "mean"), diversity_mean=("diversity", "mean"),
                    data_distance_mean=("data_distance", "mean"), predicted_std_mean=("predicted_std", "mean"),
                    seconds_mean=("seconds", "mean"))
               .reset_index())
    summary.to_csv(OUT / "recovery_summary.csv", index=False)
    amb = per_sample.dropna(subset=["ambiguity"]).groupby("sample")["ambiguity"].first()
    with open(OUT / "ambiguity.txt", "w") as f:
        f.write(f"Share of the design space predicted within +/-{TOL} nm of each held-out target "
                f"(saved XGBoost surrogate, 20000 uniform samples):\n")
        f.write(f"mean {amb.mean():.4f}, median {amb.median():.4f}, min {amb.min():.4f}, max {amb.max():.4f}\n")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
