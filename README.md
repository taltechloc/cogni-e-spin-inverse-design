# Cogni-e-SpinID: inverse design of electrospinning process parameters

[![CI](https://github.com/taltechloc/cogni-e-spin-inverse-design/actions/workflows/ci.yml/badge.svg)](https://github.com/taltechloc/cogni-e-spin-inverse-design/actions/workflows/ci.yml)
[![Docs](https://github.com/taltechloc/cogni-e-spin-inverse-design/actions/workflows/docs.yml/badge.svg)](https://taltechloc.github.io/cogni-e-spin-inverse-design/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Cogni-e-SpinID** (Cogni-e-Spin **I**nverse **D**esign) answers the question *"which process settings give me fibres of a given diameter?"*. It trains a surrogate model on electrospinning experiments and then searches the process space for settings whose predicted diameter matches the target. It is part of the Cogni-e-Spin family of open electrospinning resources, together with the Cogni-e-SpinDB dataset and the [electrospinning-data.org](https://electrospinning-data.org) platform, from which it reads its data.

Several different settings usually give the same diameter. So Cogni-e-SpinID returns a **ranked set of distinct recipes**, not a single point. Each recipe comes with its predicted diameter, an uncertainty estimate and its distance from the training data. Lab constraints are supported directly: you can fix a parameter (for example, a solution that is already prepared) or set instrument resolution (for example, 0.5 kV steps).

## Features

- **Surrogates:** XGBoost, any scikit-learn-compatible regressor, or a bootstrap ensemble that adds predictive uncertainty.
- **Seven optimisers behind one interface:** particle swarm (PSO), differential evolution (DE), genetic algorithm (GA), simulated annealing (SA), Bayesian optimisation (BO), random search and grid search.
- **Objectives:** squared error to the target, or a robust objective that also penalises predictive variance and distance from the training data.
- **Recipe sets:** every candidate evaluated is archived. Recipes within a tolerance of the target are kept, and the most mutually different ones are returned.
- **Constraints:** fixed parameters and per-parameter step sizes.
- **Evaluation:** held-out evaluation with replicas, t-based and bootstrap confidence intervals, timing and plots; optimiser hyperparameter tuning.
- **Model check:** cross-validation on unseen settings before design, with a warning when the surrogate is too weak to trust (`cogniespinid.validation`).
- **Interfaces:** a Python API (`cogniespinid.design`), a command-line tool (`cogniespinid train`, `cogniespinid design`) and JSON-configurable pipelines.

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/taltechloc/cogni-e-spin-inverse-design.git
cd cogni-e-spin-inverse-design
pip install -e .                # core package: distribution cogni-e-spinid, import name cogniespinid
pip install -e ".[analysis]"    # optional: SHAP, seaborn and Jupyter for the notebooks
pip install -e ".[dev]"         # optional: pytest and ruff
pip install -e ".[docs]"        # optional: build the documentation
```

**Documentation:** https://taltechloc.github.io/cogni-e-spin-inverse-design/

## Quick start

### Command line

```bash
python scripts/make_split.py                                    # data/dev.csv and data/test.csv
cogniespinid train --data data/dev.csv --out pva_model.joblib        # bootstrap ensemble of 20 XGBoost models
cogniespinid design --model pva_model.joblib --target 250 \
    --fix concentration=10 --step distance=0.5 voltage=0.5 flow_rate=0.05 \
    --objective ROBUST --n-recipes 5 --out recipes.csv
```

`cogniespinid train` first checks whether the model can predict settings it has not seen. It runs 5-fold cross-validation, keeping replicate runs of the same settings in one fold, and prints R² and MAE. Below R² = 0.5 (`--min-r2`) it warns that designed recipes are not trustworthy, and `cogniespinid design` repeats the warning; `--strict` makes training fail instead. On `data/dev.csv` the check gives R² = 0.89.

### Python

```python
import pandas as pd
from xgboost import XGBRegressor
from cogniespinid import BootstrapEnsemble, design

dev = pd.read_csv("data/dev.csv")
X, y = dev.drop(columns="diameter"), dev["diameter"]
model = BootstrapEnsemble(XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8),
                          n_members=20).fit(X.values, y.values)

recipes = design(model, target=250, bounds=X, fixed={"concentration": 10},
                 steps={"distance": 0.5, "voltage": 0.5, "flow_rate": 0.05},
                 objective="ROBUST", objective_params={"uncertainty_weight": 1.0, "domain_weight": 100.0},
                 reference_X=X.values, n_recipes=5)
print(recipes)   # parameters, predicted, abs_error, predicted_std, data_distance
```

A runnable version is in [`examples/quickstart.py`](examples/quickstart.py).

## Data

The 96 PVA experiments of Ziabari et al. (2010) are included in `data/`. They are extracted from the open [electrospinning-data.org](https://electrospinning-data.org) database (release v5, [doi:10.5281/zenodo.25019659](https://doi.org/10.5281/zenodo.25019659), CC BY 4.0). See [`data/README.md`](data/README.md) for attribution.

```bash
python scripts/fetch_esd_data.py   # download the latest release and extract the Ziabari subset
python scripts/make_split.py       # the development/test split of the original study (76/20 rows)
```

| Column | Description |
|---|---|
| `concentration` | solution concentration (wt%) |
| `distance` | tip-to-collector distance (cm) |
| `voltage` | applied voltage (kV) |
| `flow_rate` | feed rate (mL/h) |
| `diameter` | average fibre diameter (nm), the target |

## Reproducing the studies

| What | How |
|---|---|
| Held-out evaluation of all seven optimisers | `python paper/run_all.py` (results in `paper/<optimizer>/`) |
| Optimiser hyperparameter tuning | `cd paper/pso && python pso_parameter_tuning.py` (likewise for the others) |
| EDA, regressor benchmark, SHAP | notebooks in `paper/` (needs the `[analysis]` extra) |
| Parameter-recovery study | `python paper/extension/recovery_study.py && python paper/extension/analyze_recovery.py` |
| Screening the data release for further datasets | `python paper/extension/screen_datasets.py` |
| Second polymer system (PAN, four studies): model check, recovery, worked example | `python paper/extension/pan_study.py` |
| Worked example and figures | `python paper/extension/worked_example.py && python paper/extension/make_figures.py` |

The code as published with the original article is tagged [`v1.0.0`](https://github.com/taltechloc/cogni-e-spin-inverse-design/tree/v1.0.0). See [`CHANGELOG.md`](CHANGELOG.md) for later corrections, which change some of the optimiser results.

## Project layout

```
src/cogniespinid/        the package: models, objectives, optimizers, design API, CLI, evaluation
data/               dataset and attribution
scripts/            data download and train/test split
paper/              scripts, configs, results and notebooks of the studies
tests/              pytest suite
```

## Citation

If you use Cogni-e-SpinID, please cite:

Mahdian, M., Ender, F. & Pardy, T. A surrogate-based inverse design framework for targeted diameter control of electrospun nanofibers. *Scientific Reports* 16, 11034 (2026). https://doi.org/10.1038/s41598-026-40692-3

Machine-readable metadata are in [`CITATION.cff`](CITATION.cff).

## Contributing

Bug reports and pull requests are welcome; see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Authors and funding

Mehrab Mahdian, Ferenc Ender and Tamas Pardy. Funded by the Estonian Research Council (grant PSG897).
