# Contributing to Cogni-e-SpinID

Thank you for your interest in improving Cogni-e-SpinID.

## Reporting problems

Open an issue on GitHub. Include what you ran, what you expected, what happened, and your versions of Python, Cogni-e-SpinID, scikit-learn and XGBoost.

## Development setup

```bash
git clone https://github.com/taltechloc/cogni-e-spin-inverse-design.git
cd cogni-e-spin-inverse-design
pip install -e ".[dev]"
pytest            # run the test suite
ruff check src tests scripts
```

## Pull requests

- Base your work on the `dev` branch and keep each pull request focused on one change.
- Add or update tests for any behaviour you change; `pytest` and `ruff check` must pass (CI runs both on Python 3.10–3.12).
- Use NumPy-style docstrings for public functions and classes.
- Record user-visible changes in `CHANGELOG.md` under *Unreleased*.

## Extending Cogni-e-SpinID

- **New optimizer:** subclass `cogniespinid.optimizers.base_optimizer.BaseOptimizer`. Draw random numbers from `self.rng`, score candidates with `self.objective.evaluate` / `evaluate_many`, return an `OptimizationResult`, and register the class in `OptimizerType`.
- **New objective:** subclass `cogniespinid.objective.base_objective.BaseObjective`, implement `predict_many` and `evaluate_many`, and register it in `ObjectiveType`.
- **New surrogate:** any object with `predict(X)` works. Add `predict_dist(X)` returning (mean, std) to enable uncertainty-aware design.

## Data contributions

New electrospinning datasets are best contributed to [electrospinning-data.org](https://electrospinning-data.org), so that the whole community can use them.
