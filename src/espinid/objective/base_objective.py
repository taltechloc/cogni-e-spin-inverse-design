# objective/base_objective.py
from abc import ABC, abstractmethod

import numpy as np


class BaseObjective(ABC):
    """
    Abstract base class for optimization objectives.

    Subclasses implement ``predict_many`` (model output for a batch of candidates)
    and ``evaluate_many`` (loss for a batch). Single-candidate helpers are derived.
    """

    @abstractmethod
    def predict_many(self, X):
        """Return model predictions, shape (n,), for candidates X of shape (n, dim)."""

    @abstractmethod
    def evaluate_many(self, X, target):
        """Return loss values, shape (n,), for candidates X of shape (n, dim)."""

    def predict(self, x):
        """Model prediction for a single candidate."""
        return float(self.predict_many(np.asarray(x, dtype=float).reshape(1, -1))[0])

    def evaluate(self, x, target):
        """Loss for a single candidate."""
        return float(self.evaluate_many(np.asarray(x, dtype=float).reshape(1, -1), target)[0])
