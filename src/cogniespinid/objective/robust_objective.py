# objective/robust_objective.py
import numpy as np
from scipy.spatial import cKDTree

from cogniespinid.objective.base_objective import BaseObjective


class RobustObjective(BaseObjective):
    """
    Uncertainty- and domain-aware inverse-design objective:

        loss(x) = (mu(x) - target)^2 + lambda * sigma(x)^2 + gamma * d(x)^2

    where mu and sigma are the surrogate's mean and standard deviation (a model with
    ``predict_dist``, such as ``BootstrapEnsemble``; sigma = 0 otherwise), and d(x) is the
    distance from x to the nearest reference (training) point, with every parameter
    scaled to [0, 1] over the search bounds. The first two terms are in output units
    squared (nm^2); gamma is in nm^2 per unit of squared normalised distance.

    With lambda = gamma = 0 the objective equals ``SurrogateObjective``.

    Parameters
    ----------
    model : object
        Surrogate exposing ``predict`` and optionally ``predict_dist``.
    uncertainty_weight : float
        lambda, penalty on predictive variance.
    domain_weight : float
        gamma, penalty on squared distance to the reference data.
    reference_X : array-like, optional
        Reference inputs (usually the training data); required when domain_weight > 0.
    boundaries : list of (min, max), optional
        Used to normalise distances; defaults to the range of reference_X.
    """

    def __init__(self, model, uncertainty_weight=0.0, domain_weight=0.0, reference_X=None, boundaries=None):
        if uncertainty_weight < 0 or domain_weight < 0:
            raise ValueError("weights must be non-negative")
        if domain_weight > 0 and reference_X is None:
            raise ValueError("domain_weight > 0 requires reference_X")
        if uncertainty_weight > 0 and not hasattr(model, "predict_dist"):
            raise ValueError("uncertainty_weight > 0 requires a model with predict_dist (e.g. BootstrapEnsemble)")
        self.model = model
        self.uncertainty_weight = float(uncertainty_weight)
        self.domain_weight = float(domain_weight)
        self._tree = None
        if reference_X is not None:
            ref = np.asarray(reference_X, dtype=float)
            if boundaries is None:
                lo, hi = ref.min(axis=0), ref.max(axis=0)
            else:
                lo, hi = np.array(boundaries, dtype=float).T
            self._lo = lo
            self._span = np.where(hi - lo > 0, hi - lo, 1.0)
            self._tree = cKDTree((ref - self._lo) / self._span)

    @staticmethod
    def _as_2d(X):
        X = np.asarray(X, dtype=float)
        return X.reshape(1, -1) if X.ndim == 1 else X

    def predict_many(self, X):
        """Ensemble-mean predictions, shape (n,), for candidates X of shape (n, dim)."""
        return np.asarray(self.model.predict(self._as_2d(X)), dtype=float).reshape(-1)

    def predict_dist_many(self, X):
        """Mean and standard deviation; std is zero for models without predict_dist."""
        X = self._as_2d(X)
        if hasattr(self.model, "predict_dist"):
            mu, sd = self.model.predict_dist(X)
            return np.asarray(mu, dtype=float).reshape(-1), np.asarray(sd, dtype=float).reshape(-1)
        mu = self.predict_many(X)
        return mu, np.zeros_like(mu)

    def domain_distance(self, X):
        """Normalised distance to the nearest reference point (NaN without reference data)."""
        X = self._as_2d(X)
        if self._tree is None:
            return np.full(len(X), np.nan)
        d, _ = self._tree.query((X - self._lo) / self._span)
        return np.asarray(d, dtype=float)

    def evaluate_many(self, X, target):
        """Robust loss ``(mu - target)**2 + lambda * sigma**2 + gamma * d**2`` for each candidate."""
        X = self._as_2d(X)
        mu, sd = self.predict_dist_many(X)
        loss = (mu - target) ** 2
        if self.uncertainty_weight:
            loss = loss + self.uncertainty_weight * sd**2
        if self.domain_weight:
            loss = loss + self.domain_weight * self.domain_distance(X) ** 2
        return loss
