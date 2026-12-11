# validation.py
"""Check whether a surrogate predicts well enough to be used for inverse design.

Inverse design is only as good as the forward model it searches. ``cross_validate``
estimates how well a model predicts the output at process settings it has not seen:
rows with identical settings (replicates) are kept in the same fold, so a model cannot
score well by recalling a replicate of the test point.
"""

import copy
import warnings

import numpy as np
from sklearn.model_selection import GroupKFold

#: Default minimum cross-validated R² below which design results should not be trusted.
MIN_R2 = 0.5


def _setting_groups(X):
    """Integer group id per row; rows with identical inputs share an id."""
    _, groups = np.unique(np.round(np.asarray(X, dtype=float), 12), axis=0, return_inverse=True)
    return groups.ravel()


def cross_validate(model, X, y, n_splits=5):
    """
    Grouped k-fold cross-validation of an unfitted model.

    Parameters
    ----------
    model : estimator with fit(X, y) and predict(X); copied for every fold, never fitted in place.
    X, y : training inputs and outputs.
    n_splits : number of folds; reduced to the number of distinct settings if that is smaller.

    Returns
    -------
    dict with r2, mae, rmse, baseline_mae (always predicting the training mean),
    n_rows, n_settings and n_splits. Raises ValueError with fewer than 3 distinct settings.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    groups = _setting_groups(X)
    n_settings = int(groups.max()) + 1
    if n_settings < 3:
        raise ValueError(f"cross-validation needs at least 3 distinct settings, got {n_settings}")
    k = min(n_splits, n_settings)

    pred = np.empty_like(y)
    baseline = np.empty_like(y)
    for train, test in GroupKFold(n_splits=k).split(X, y, groups):
        fold_model = copy.deepcopy(model)
        fold_model.fit(X[train], y[train])
        pred[test] = fold_model.predict(X[test])
        baseline[test] = y[train].mean()

    resid = y - pred
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "r2": 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else float("nan"),
        "mae": float(np.mean(np.abs(resid))),
        "rmse": float(np.sqrt(np.mean(resid**2))),
        "baseline_mae": float(np.mean(np.abs(y - baseline))),
        "n_rows": int(len(y)),
        "n_settings": n_settings,
        "n_splits": int(k),
    }


def is_reliable(report, min_r2=MIN_R2):
    """True if the cross-validated R² reaches ``min_r2``."""
    return report is not None and np.isfinite(report["r2"]) and report["r2"] >= min_r2


def describe(report, min_r2=MIN_R2):
    """One-paragraph, human-readable summary of a cross-validation report."""
    text = (f"Cross-validated on unseen settings ({report['n_splits']}-fold, {report['n_settings']} distinct settings "
            f"in {report['n_rows']} rows): R² = {report['r2']:.3f}, MAE = {report['mae']:.4g}, "
            f"RMSE = {report['rmse']:.4g} (always predicting the mean: MAE = {report['baseline_mae']:.4g}).")
    if not is_reliable(report, min_r2):
        text += (f"\nWARNING: R² is below {min_r2:g}. The model does not predict new settings reliably, so recipes "
                 f"designed with it are not trustworthy. Collect more or cleaner data before using it for design.")
    return text


def warn_if_unreliable(report, min_r2=MIN_R2, stacklevel=2):
    """Emit a UserWarning if the report shows an unreliable model; return whether it is reliable."""
    ok = is_reliable(report, min_r2)
    if report is not None and not ok:
        warnings.warn(f"surrogate cross-validated R² = {report['r2']:.3f} is below {min_r2:g}; "
                      f"designed recipes are not trustworthy", UserWarning, stacklevel=stacklevel)
    return ok
