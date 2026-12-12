# models/ensemble.py
"""Bootstrap ensemble that adds a predictive spread to any scikit-learn-compatible regressor."""

import numpy as np
from sklearn.base import clone


class BootstrapEnsemble:
    """
    Bootstrap ensemble of any scikit-learn-compatible regressor.

    Each member is trained on a bootstrap resample of the training data. The ensemble
    mean is the point prediction and the spread across members is an estimate of the
    model (epistemic) uncertainty.

    Parameters
    ----------
    base_estimator : regressor
        Unfitted estimator with ``fit``/``predict`` (for example ``xgboost.XGBRegressor``).
    n_members : int
        Number of bootstrap members.
    seed : int
        Seed for the bootstrap resampling and the members' ``random_state``.
    """

    def __init__(self, base_estimator, n_members=20, seed=0):
        if n_members < 2:
            raise ValueError("n_members must be at least 2")
        self.base_estimator = base_estimator
        self.n_members = int(n_members)
        self.seed = seed
        self.members_ = []

    def fit(self, X, y):
        """Fit ``n_members`` clones of the base estimator on bootstrap resamples of (X, y); returns self."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.seed)
        n = len(y)
        self.members_ = []
        for _ in range(self.n_members):
            idx = rng.integers(0, n, n)
            member = clone(self.base_estimator)
            params = member.get_params()
            if "random_state" in params:
                member.set_params(random_state=int(rng.integers(2**31 - 1)))
            if "n_jobs" in params:
                member.set_params(n_jobs=1)
            member.fit(X[idx], y[idx])
            self.members_.append(member)
        return self

    def _member_predictions(self, X):
        if not self.members_:
            raise RuntimeError("BootstrapEnsemble is not fitted")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return np.stack([np.asarray(m.predict(X), dtype=float).reshape(-1) for m in self.members_])

    def predict(self, X):
        """Ensemble mean prediction."""
        return self._member_predictions(X).mean(axis=0)

    def predict_dist(self, X):
        """Return (mean, standard deviation) across ensemble members."""
        preds = self._member_predictions(X)
        return preds.mean(axis=0), preds.std(axis=0, ddof=1)
