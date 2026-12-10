import numpy as np
import pytest

BOUNDS = [(8.0, 12.0), (10.0, 20.0), (15.0, 25.0), (0.2, 0.4)]

OPTIMIZER_CONFIGS = {
    "PSO": {"n_iter": 40, "n_particles": 20, "w_max": 0.9, "w_min": 0.4, "c1": 1.5, "c2": 1.5,
            "max_velocity": 0.3, "early_stop_patience": 15},
    "RANDOM_SEARCH": {"n_iter": 400},
    "GA": {"population_size": 30, "generations": 40, "crossover_rate": 0.8, "mutation_rate": 0.2,
           "mutation_scale": 0.5, "early_stop_patience": 15},
    "DE": {"population_size": 20, "generations": 40, "crossover_rate": 0.7, "mutation_factor": 0.8,
           "early_stop_patience": 200},
    "SA": {"initial_temperature": 100.0, "cooling_rate": 0.9, "iterations_per_temp": 20, "step_size": 0.5,
           "early_stop_patience": 100},
    "BO": {"n_init": 8, "n_iter": 12, "acquisition_function": "ei", "early_stop_patience": 12},
    "GRID_SEARCH": {"steps_per_param": 5, "replicas": 1, "jitter": 0.0},
}


class LinearSurrogate:
    """Smooth analytic stand-in for a trained model: y = X @ w + b."""

    def __init__(self, w=(10.0, 2.0, 3.0, 100.0), b=50.0):
        self.w = np.asarray(w, dtype=float)
        self.b = b

    def predict(self, X):
        X = np.asarray(X, dtype=float).reshape(-1, len(self.w))
        return X @ self.w + self.b


@pytest.fixture
def model():
    return LinearSurrogate()


@pytest.fixture
def bounds():
    return list(BOUNDS)


def pipeline_definition(optimizer_type, seed=0, bounds=None):
    opt = {"optimizer_type": optimizer_type, "seed": seed, **OPTIMIZER_CONFIGS[optimizer_type]}
    return {
        "boundaries": {"method": "fixed", "values": bounds or BOUNDS},
        "objective": {"type": "SURROGATE"},
        "optimizer": opt,
    }
