"""Cogni-e-SpinID quick start: recipes for 250 nm PVA fibres.

Run from the repository root after `python scripts/make_split.py`:
    python examples/quickstart.py
"""

import pandas as pd
from xgboost import XGBRegressor

from cogniespinid import BootstrapEnsemble, design

dev = pd.read_csv("data/dev.csv")
X, y = dev.drop(columns="diameter"), dev["diameter"]

# 1. Surrogate with uncertainty: 20 XGBoost models on bootstrap resamples
model = BootstrapEnsemble(
    XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, n_jobs=1),
    n_members=20,
    seed=0,
).fit(X.values, y.values)

# 2. Inverse design: concentration fixed, instrument resolution respected
recipes = design(
    model,
    target=250,
    bounds=X,
    fixed={"concentration": 10},
    steps={"distance": 0.5, "voltage": 0.5, "flow_rate": 0.05},
    objective="ROBUST",
    objective_params={"uncertainty_weight": 1.0, "domain_weight": 100.0},
    reference_X=X.values,
    n_recipes=5,
)

print(f"{recipes.attrs['n_within_tolerance']} of {recipes.attrs['n_evaluated']} candidates "
      f"were within ±{recipes.attrs['tolerance']:.2f} nm of the target")
print(recipes.round(3).to_string(index=False))
