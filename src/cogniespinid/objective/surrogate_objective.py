# objective/surrogate_objective.py
import numpy as np

from cogniespinid.objective.base_objective import BaseObjective


class SurrogateObjective(BaseObjective):
    """
    Squared error between a surrogate model's prediction and the target value:
    loss(x) = (model(x) - target)^2.
    """

    def __init__(self, model, **kwargs):
        """
        Parameters
        ----------
        model : object
            Trained surrogate model exposing ``predict(X)`` for a 2D array X.
        """
        if kwargs:
            raise TypeError(f"SurrogateObjective got unsupported parameters: {sorted(kwargs)}")
        self.model = model

    def predict_many(self, X):
        """Model predictions, shape (n,), for candidates X of shape (n, dim)."""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return np.asarray(self.model.predict(X), dtype=float).reshape(-1)

    def evaluate_many(self, X, target):
        """Squared error ``(prediction - target)**2`` for each candidate."""
        return (self.predict_many(X) - target) ** 2
