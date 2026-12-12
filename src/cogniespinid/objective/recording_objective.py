# objective/recording_objective.py
import numpy as np

from cogniespinid.objective.base_objective import BaseObjective


class RecordingObjective(BaseObjective):
    """
    Wraps an objective to (1) snap candidates to instrument resolution before they are
    scored and (2) keep an archive of every candidate evaluated.

    The archive lets any optimizer return a *set* of good recipes instead of a single
    point, which matters because electrospinning inverse design is many-to-one.

    Parameters
    ----------
    inner : BaseObjective
        Objective that does the actual scoring.
    boundaries : list of (min, max)
        Search bounds; snapping is anchored at the lower bound and clipped to the bounds.
    steps : sequence of float or None, optional
        Resolution per parameter (for example 0.5 kV); None or 0 means continuous.
    """

    def __init__(self, inner, boundaries, steps=None):
        self.inner = inner
        lo, hi = np.array(boundaries, dtype=float).T
        self._lo, self._hi = lo, hi
        if steps is None:
            steps = [None] * len(lo)
        if len(steps) != len(lo):
            raise ValueError("steps must have one entry per parameter")
        self._steps = np.array([s if s else 0.0 for s in steps], dtype=float)
        if np.any(self._steps < 0):
            raise ValueError("steps must be non-negative")
        self.reset()

    def reset(self):
        """Empty the archive of evaluated candidates."""
        self._X, self._loss = [], []

    def snap(self, X):
        """Round candidates to the instrument resolution (anchored at the lower bound) and clip to the bounds."""
        X = np.asarray(X, dtype=float)
        single = X.ndim == 1
        X = np.atleast_2d(X).copy()
        mask = self._steps > 0
        if mask.any():
            s, lo = self._steps[mask], self._lo[mask]
            X[:, mask] = lo + np.round((X[:, mask] - lo) / s) * s
        X = np.clip(X, self._lo, self._hi)
        return X[0] if single else X

    def predict_many(self, X):
        """Predictions of the inner objective for the snapped candidates."""
        return self.inner.predict_many(self.snap(np.atleast_2d(X)))

    def evaluate_many(self, X, target):
        """Score the snapped candidates with the inner objective and add them to the archive."""
        Xs = self.snap(np.atleast_2d(X))
        loss = np.asarray(self.inner.evaluate_many(Xs, target), dtype=float)
        self._X.append(Xs)
        self._loss.append(loss)
        return loss

    @property
    def archive(self):
        """(X, loss) of every evaluated candidate, after snapping."""
        if not self._X:
            return np.empty((0, len(self._lo))), np.empty(0)
        return np.vstack(self._X), np.concatenate(self._loss)
