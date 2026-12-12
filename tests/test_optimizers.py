import numpy as np
import pandas as pd
import pytest
from conftest import BOUNDS, OPTIMIZER_CONFIGS, pipeline_definition

from cogniespinid.objective.surrogate_objective import SurrogateObjective
from cogniespinid.pipeline_factory import PipelineFactory

ALL_OPTIMIZERS = sorted(OPTIMIZER_CONFIGS)
X_DUMMY = pd.DataFrame(np.array(BOUNDS).T, columns=["concentration", "distance", "voltage", "flow_rate"])

# Linear surrogate range over BOUNDS: 50 + 80 + 20 + 45 + 20 = 215 ... 50 + 120 + 40 + 75 + 40 = 325
TARGET = 270.0
TOLERANCE = {"RANDOM_SEARCH": 2.0, "GRID_SEARCH": 5.0, "BO": 2.0}


def run(optimizer_type, model, seed=0, target=TARGET):
    pipeline = PipelineFactory.create_pipeline(pipeline_definition(optimizer_type, seed), X_DUMMY, model)
    return pipeline.run(target)


@pytest.mark.parametrize("optimizer_type", ALL_OPTIMIZERS)
def test_reaches_target(optimizer_type, model):
    result = run(optimizer_type, model)
    assert abs(result.best_prediction - TARGET) < TOLERANCE.get(optimizer_type, 0.5)


@pytest.mark.parametrize("optimizer_type", ALL_OPTIMIZERS)
def test_candidates_within_bounds(optimizer_type, model):
    result = run(optimizer_type, model)
    lo, hi = np.array(BOUNDS).T
    for candidate in [result.best_candidates, *result.top_candidates]:
        candidate = np.asarray(candidate)
        assert np.all(candidate >= lo - 1e-9) and np.all(candidate <= hi + 1e-9)


@pytest.mark.parametrize("optimizer_type", [o for o in ALL_OPTIMIZERS if o != "GRID_SEARCH"])
def test_seed_reproducibility(optimizer_type, model):
    a = run(optimizer_type, model, seed=7)
    b = run(optimizer_type, model, seed=7)
    np.testing.assert_allclose(a.best_candidates, b.best_candidates)
    assert a.cost_history == b.cost_history


@pytest.mark.parametrize("optimizer_type", ["PSO", "GA", "DE", "SA", "RANDOM_SEARCH"])
def test_different_seeds_explore_differently(optimizer_type, model):
    a = run(optimizer_type, model, seed=1)
    b = run(optimizer_type, model, seed=2)
    assert not np.allclose(a.best_candidates, b.best_candidates)


def test_best_prediction_matches_model(model):
    result = run("PSO", model)
    assert result.best_prediction == pytest.approx(float(model.predict(result.best_candidates)[0]))


def test_objective_rejects_unknown_parameters(model):
    with pytest.raises(TypeError):
        SurrogateObjective(model, regularization=0.1)


def test_objective_batch_matches_single(model):
    obj = SurrogateObjective(model)
    X = np.array([[9.0, 12.0, 18.0, 0.25], [11.0, 18.0, 22.0, 0.35]])
    np.testing.assert_allclose(obj.evaluate_many(X, 250.0), [obj.evaluate(x, 250.0) for x in X])


def test_minmax_bounds_from_data(model):
    definition = pipeline_definition("PSO")
    definition["boundaries"] = {"method": "minmax"}
    pipeline = PipelineFactory.create_pipeline(definition, X_DUMMY, model)
    assert [tuple(map(float, b)) for b in pipeline.boundaries] == BOUNDS


def test_unknown_optimizer_type(model):
    definition = pipeline_definition("PSO")
    definition["optimizer"]["optimizer_type"] = "NOPE"
    with pytest.raises(KeyError):
        PipelineFactory.create_pipeline(definition, X_DUMMY, model)
