# Changelog

## [Unreleased] (1.1.0)

### Added
- Sphinx documentation (user guide, CLI and API reference), built in CI and published at https://taltechloc.github.io/cogni-e-spin-inverse-design/.
- `cogniespinid.design()`: multi-start inverse design that returns a ranked set of distinct recipes within a tolerance of the target, instead of a single point.
- Fixed parameters and instrument step sizes as design constraints.
- `BootstrapEnsemble` (predictive uncertainty for any scikit-learn-compatible regressor) and `RobustObjective` (squared error plus variance and distance-to-data penalties).
- `ModelBundle`: a trained model saved with its feature names, bounds, training inputs and package versions.
- Command-line interface: `cogniespinid train`, `cogniespinid design`.
- `cogniespinid.validation`: cross-validation on unseen settings (replicates kept in one fold). `cogniespinid train` runs it by default, stores the report in the model bundle and warns below R² = 0.5; `cogniespinid design` repeats the warning; `--strict` makes training fail.
- `paper/extension/screen_datasets.py`: screens the data release for datasets suitable for four-parameter design, single studies and polymers pooled across studies (concentration in wt%), including a leave-one-study-out test.
- `paper/extension/pan_study.py`: model check, parameter recovery and a worked example on polyacrylonitrile pooled from four studies.
- Dataset from electrospinning-data.org (release v5, CC BY 4.0), with `scripts/fetch_esd_data.py` and `scripts/make_split.py`; the split reproduces the original held-out set exactly.
- Parameter-recovery study and worked example (`paper/extension/`).
- pytest suite, GitHub Actions CI, ruff, `CITATION.cff`, `paper/run_all.py`.

### Changed
- Renamed to **Cogni-e-SpinID**, in line with the Cogni-e-Spin family (Cogni-e-SpinDB, electrospinning-data.org): install `cogni-e-spinid`, import `cogniespinid`, command `cogniespinid`. Version 1.0.0 was installed from source as `eSpinID` (import name `eSpinID`).
- Installable `src/` layout with `pyproject.toml`. Study scripts, configs and results moved to `paper/`.
- All optimizers score candidates through the objective, in batches. PSO evaluation is about 8× faster.
- Bayesian optimisation and the evaluator use a single thread for their small numerical kernels. On multi-core machines this was 30–60× slower than necessary.

### Fixed
- **Search bounds:** the held-out evaluation derived search bounds from the test samples. Bounds now come from the development data (`design_space` in the evaluation configs).
- **Reproducibility:** optimizers used the global NumPy random state, and the BO Gaussian process was unseeded. Every optimizer now owns a seeded generator, and the evaluator gives each sample/replica its own seed.
- **Differential evolution:** the configured strategy name `rand/1/bin` was not recognised, so DE silently ran `current-to-best/1/bin`. Early stopping also counted individuals rather than generations, so most runs stopped after one or two generations. With both fixed, DE's held-out MAE improves from 11.1 nm to 2.7 nm.
- `SurrogateObjective` silently ignored unknown parameters (such as `regularization`); it now rejects them.
- The spaghetti plot failed on matplotlib ≥ 3.9.

### Results
- Held-out results in `paper/` were regenerated with the corrected code and the saved surrogate. The results reported in the original article were produced with an earlier surrogate fit, and they remain available at tag `v1.0.0`.

## [1.0.0]
- Code accompanying the Scientific Reports article (doi:10.1038/s41598-026-40692-3).
