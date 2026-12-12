# design.py
"""High-level inverse design: from a target fibre diameter to a ranked set of distinct recipes."""

import copy

import numpy as np
import pandas as pd

from cogniespinid.objective.objective_type import ObjectiveType
from cogniespinid.objective.recording_objective import RecordingObjective
from cogniespinid.optimizers.optimizer_type import OptimizerType

# Settings tuned in the original study (paper/*/eval_config.json).
DEFAULT_OPTIMIZER_PARAMS = {
    "PSO": {"n_iter": 50, "n_particles": 50, "w_max": 0.9, "w_min": 0.3, "c1": 1.5, "c2": 1.5,
            "max_velocity": 0.3, "early_stop_patience": 20},
    "DE": {"population_size": 70, "generations": 170, "crossover_rate": 0.6, "mutation_factor": 0.6,
           "strategy": "rand/1/bin", "early_stop_patience": 20},
    "GA": {"population_size": 50, "generations": 100, "crossover_rate": 0.8, "mutation_rate": 0.05,
           "mutation_scale": 0.2},
    "SA": {"initial_temperature": 200, "cooling_rate": 0.98, "iterations_per_temp": 50, "step_size": 0.2,
           "early_stop_patience": 20},
    "BO": {"n_init": 10, "n_iter": 50, "acquisition_function": "EI", "kappa": 2.5, "xi": 0.01,
           "early_stop_patience": 20},
    "RANDOM_SEARCH": {"n_iter": 50},
    "GRID_SEARCH": {},
}


def _resolve_bounds(bounds, feature_names, fixed):
    if isinstance(bounds, pd.DataFrame):
        feature_names = feature_names or list(bounds.columns)
        bounds = {c: (float(bounds[c].min()), float(bounds[c].max())) for c in feature_names}
    if isinstance(bounds, dict):
        feature_names = feature_names or list(bounds)
        bounds = [tuple(map(float, bounds[c])) for c in feature_names]
    bounds = [tuple(map(float, b)) for b in bounds]
    if feature_names is None:
        feature_names = [f"x{i}" for i in range(len(bounds))]
    if len(feature_names) != len(bounds):
        raise ValueError("feature_names and bounds differ in length")
    for name, value in (fixed or {}).items():
        if name not in feature_names:
            raise ValueError(f"fixed parameter '{name}' is not a feature ({feature_names})")
        i = feature_names.index(name)
        lo, hi = bounds[i]
        if not lo <= value <= hi:
            raise ValueError(f"fixed value {name}={value} lies outside its bounds [{lo}, {hi}]")
        bounds[i] = (float(value), float(value))
    return list(feature_names), bounds


def select_diverse(X, scores, k, boundaries):
    """
    Greedy max-min selection: start from the best-scoring candidate, then repeatedly
    add the candidate farthest (in bounds-normalised space) from those already chosen.
    Returns indices into X.
    """
    X = np.asarray(X, dtype=float)
    if len(X) == 0:
        return []
    lo, hi = np.array(boundaries, dtype=float).T
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    Z = (X - lo) / span
    chosen = [int(np.argmin(scores))]
    dmin = np.linalg.norm(Z - Z[chosen[0]], axis=1)
    while len(chosen) < min(k, len(X)):
        nxt = int(np.argmax(dmin))
        if dmin[nxt] <= 1e-9:
            break
        chosen.append(nxt)
        dmin = np.minimum(dmin, np.linalg.norm(Z - Z[nxt], axis=1))
    return chosen


def design(
    model,
    target,
    bounds,
    *,
    feature_names=None,
    fixed=None,
    steps=None,
    optimizer="PSO",
    optimizer_params=None,
    objective="SURROGATE",
    objective_params=None,
    reference_X=None,
    n_recipes=5,
    tolerance=None,
    n_restarts=5,
    seed=0,
):
    """
    Find a set of distinct process recipes whose predicted output matches ``target``.

    The optimizer is restarted ``n_restarts`` times with different seeds. Every candidate
    evaluated is archived; candidates whose predicted output lies within ``tolerance`` of
    the target are kept, and ``n_recipes`` of them are chosen to be as different from each
    other as possible (greedy max-min distance in bounds-normalised space), starting from
    the best one.

    Parameters
    ----------
    model : object
        Trained surrogate with ``predict`` (and ``predict_dist`` for uncertainty).
    target : float
        Desired output, for example a fibre diameter in nm.
    bounds : DataFrame, dict or list of (min, max)
        Search space. A DataFrame is reduced to the min/max of each column.
    feature_names : list of str, optional
        Parameter names, in model input order (taken from ``bounds`` when it is a DataFrame or dict).
    fixed : dict, optional
        Parameters held at a given value, for example ``{"concentration": 10}``.
    steps : dict, optional
        Instrument resolution per parameter, for example ``{"voltage": 0.5, "flow_rate": 0.05}``.
    optimizer : str
        One of PSO, DE, GA, SA, BO, RANDOM_SEARCH, GRID_SEARCH.
    optimizer_params : dict, optional
        Overrides of the default (tuned) optimizer settings.
    objective : str
        SURROGATE (squared error) or ROBUST (adds uncertainty and domain penalties).
    objective_params : dict, optional
        For ROBUST: ``uncertainty_weight`` and ``domain_weight``.
    reference_X : array-like, optional
        Training inputs, for the domain penalty and the reported distance to data.
    n_recipes : int
        Number of recipes to return.
    tolerance : float, optional
        Maximum ``abs(prediction - target)`` for a recipe. Default: max(2 x best error, 1 % of target).
    n_restarts : int
        Independent optimizer runs.
    seed : int
        Base seed.

    Returns
    -------
    pandas.DataFrame
        One row per recipe: the parameters, ``predicted``, ``abs_error``, ``predicted_std``
        (NaN without an uncertainty model) and ``data_distance`` (normalised distance to the
        nearest reference point, NaN without reference data), best first. ``df.attrs`` holds
        the target, tolerance and the number of candidates evaluated.
    """
    feature_names, boundaries = _resolve_bounds(bounds, feature_names, fixed)
    optimizer = optimizer.upper()
    if optimizer not in DEFAULT_OPTIMIZER_PARAMS:
        raise ValueError(f"unknown optimizer '{optimizer}'")
    step_list = [((steps or {}).get(name)) for name in feature_names]
    unknown = set(steps or {}) - set(feature_names)
    if unknown:
        raise ValueError(f"steps given for unknown parameters: {sorted(unknown)}")

    ref = None if reference_X is None else np.asarray(reference_X, dtype=float)
    inner = ObjectiveType[objective.upper()].create(
        model, data_x=ref, boundaries=boundaries, **(objective_params or {})
    )
    recorder = RecordingObjective(inner, boundaries, steps=step_list)

    params = copy.deepcopy(DEFAULT_OPTIMIZER_PARAMS[optimizer])
    params.update(optimizer_params or {})
    for r in range(n_restarts):
        definition = {**params, "optimizer_type": optimizer, "seed": seed + r}
        OptimizerType[optimizer].create(definition=definition, objective=recorder, boundaries=boundaries).optimize(target)

    X, _ = recorder.archive
    X = np.unique(np.round(X, 10), axis=0)
    pred = inner.predict_many(X)
    abs_err = np.abs(pred - target)
    score = inner.evaluate_many(X, target)

    tol = tolerance if tolerance is not None else max(2.0 * abs_err.min(), 0.01 * abs(target))
    keep = np.flatnonzero(abs_err <= tol)
    if keep.size == 0:
        keep = np.array([int(np.argmin(abs_err))])
    picked = keep[select_diverse(X[keep], score[keep], n_recipes, boundaries)]

    if hasattr(inner, "predict_dist_many"):
        _, sd = inner.predict_dist_many(X[picked])
        sd = sd if hasattr(model, "predict_dist") else np.full(len(picked), np.nan)
    elif hasattr(model, "predict_dist"):
        sd = np.asarray(model.predict_dist(X[picked])[1], dtype=float)
    else:
        sd = np.full(len(picked), np.nan)

    if ref is not None:
        from cogniespinid.objective.robust_objective import RobustObjective

        dist = RobustObjective(model, reference_X=ref, boundaries=boundaries).domain_distance(X[picked])
    else:
        dist = np.full(len(picked), np.nan)

    out = pd.DataFrame(X[picked], columns=feature_names)
    out["predicted"] = pred[picked]
    out["abs_error"] = abs_err[picked]
    out["predicted_std"] = sd
    out["data_distance"] = dist
    out["_score"] = score[picked]
    out = out.sort_values("_score", kind="stable").drop(columns="_score").reset_index(drop=True)
    out.attrs.update({"target": float(target), "tolerance": float(tol), "n_evaluated": int(len(X)),
                      "n_within_tolerance": int(keep.size), "optimizer": optimizer, "objective": objective.upper()})
    return out
