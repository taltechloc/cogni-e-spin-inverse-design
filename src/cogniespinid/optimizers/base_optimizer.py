# optimizers/base_optimizer.py
from abc import ABC, abstractmethod

import numpy as np
from matplotlib import pyplot as plt

from cogniespinid.optimizers.optimization_result import OptimizationResult


class BaseOptimizer(ABC):
    """
    Abstract base class for optimization algorithms.
    """

    def __init__(self, objective, boundaries, seed=None):
        """
        Parameters:
            objective: An instance of BaseObjective
            boundaries (list of tuples): [(min1, max1), (min2, max2), ...]
            seed (int, optional): seed for this optimizer's random number generator
        """
        self.objective = objective
        self.boundaries = boundaries
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    @abstractmethod
    def optimize(self, target)  -> OptimizationResult:
        """
        Run optimization to minimize objective for given target.
        Returns best_solution, best_score.
        """
        pass

    @staticmethod
    def plot_cost_history(cost_history,
                          xlabel="Iteration",
                          ylabel="Cost",
                          title="Convergence",
                          label="Best Cost"):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(cost_history, label=label)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        plt.close(fig)
        return fig
