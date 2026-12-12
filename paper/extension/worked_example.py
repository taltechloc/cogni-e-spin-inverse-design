"""Worked example: recipes for 250 nm PVA fibres with the solution fixed at 10 wt%.

Compares the single answer of the original workflow (PSO on the saved XGBoost surrogate)
with Cogni-e-SpinID's set of distinct, uncertainty-aware recipes (bootstrap ensemble, ROBUST
objective) under instrument resolutions of 0.5 cm, 0.5 kV and 0.05 mL/h.

Usage (from the repository root, after `python scripts/make_split.py`):
    python paper/extension/worked_example.py
Writes paper/extension/results/worked_example.csv
"""

import warnings
from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBRegressor

from cogniespinid.design import design
from cogniespinid.models.ensemble import BootstrapEnsemble

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
TARGET = 250.0
FIXED = {"concentration": 10.0}
STEPS = {"distance": 0.5, "voltage": 0.5, "flow_rate": 0.05}
XGB_PARAMS = {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8,
              "colsample_bytree": 1.0, "random_state": 42, "n_jobs": 1}


def main():
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    dev = pd.read_csv(ROOT / "data" / "dev.csv")
    X, y = dev.drop(columns="diameter"), dev["diameter"]

    single = joblib.load(ROOT / "paper" / "saved_models" / "XGBoost_model.pkl")
    single.set_params(n_jobs=1)
    original = design(single, TARGET, X, fixed=FIXED, steps=STEPS, optimizer="PSO", n_recipes=1, n_restarts=1,
                      reference_X=X.values, seed=0)
    original.insert(0, "method", "single PSO answer (original workflow)")

    ensemble = BootstrapEnsemble(XGBRegressor(**XGB_PARAMS), n_members=20, seed=0).fit(X.values, y.values)
    recipes = design(ensemble, TARGET, X, fixed=FIXED, steps=STEPS, optimizer="PSO", objective="ROBUST",
                     objective_params={"uncertainty_weight": 1.0, "domain_weight": 100.0},
                     reference_X=X.values, n_recipes=5, tolerance=5.0, n_restarts=5, seed=0)
    recipes.insert(0, "method", "Cogni-e-SpinID recipe set (ROBUST)")
    print(f"{recipes.attrs['n_within_tolerance']} of {recipes.attrs['n_evaluated']} evaluated candidates "
          f"within ±{recipes.attrs['tolerance']} nm")

    table = pd.concat([original, recipes], ignore_index=True)
    table.to_csv(OUT / "worked_example.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
