import numpy as np
import pandas as pd
import pytest
from conftest import BOUNDS, LinearSurrogate
from sklearn.linear_model import LinearRegression

from cogniespinid.bundle import ModelBundle
from cogniespinid.cli import main as cli_main
from cogniespinid.design import design, select_diverse
from cogniespinid.models.ensemble import BootstrapEnsemble
from cogniespinid.objective.recording_objective import RecordingObjective
from cogniespinid.objective.robust_objective import RobustObjective
from cogniespinid.objective.surrogate_objective import SurrogateObjective

NAMES = ["concentration", "distance", "voltage", "flow_rate"]
BOUNDS_DICT = dict(zip(NAMES, BOUNDS))
FAST = {"n_iter": 20, "n_particles": 20}


def training_data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = np.array(BOUNDS).T
    X = pd.DataFrame(rng.uniform(lo, hi, size=(n, 4)), columns=NAMES)
    y = pd.Series(LinearSurrogate().predict(X.values) + rng.normal(0, 1.0, n), name="diameter")
    return X, y


# --- ensemble and objectives -------------------------------------------------------

def test_bootstrap_ensemble_reports_spread():
    X, y = training_data()
    ens = BootstrapEnsemble(LinearRegression(), n_members=5, seed=0).fit(X, y)
    mu, sd = ens.predict_dist(X.values[:3])
    assert mu.shape == sd.shape == (3,)
    assert np.all(sd > 0)
    np.testing.assert_allclose(ens.predict(X.values[:3]), mu)


def test_robust_objective_reduces_to_squared_error(model):
    X = np.array([[9.0, 12.0, 18.0, 0.25], [11.0, 18.0, 22.0, 0.35]])
    robust = RobustObjective(model)
    np.testing.assert_allclose(robust.evaluate_many(X, 250.0), SurrogateObjective(model).evaluate_many(X, 250.0))


def test_domain_penalty_grows_away_from_data(model):
    ref = np.array([[8.0, 10.0, 15.0, 0.2]])
    obj = RobustObjective(model, domain_weight=100.0, reference_X=ref, boundaries=BOUNDS)
    near, far = np.array([8.0, 10.0, 15.0, 0.2]), np.array([12.0, 20.0, 25.0, 0.4])
    assert obj.domain_distance(near)[0] == pytest.approx(0.0)
    assert obj.domain_distance(far)[0] == pytest.approx(2.0)  # sqrt(4 x 1^2)
    target = float(model.predict(far)[0])
    assert obj.evaluate(far, target) == pytest.approx(100.0 * 4.0)


def test_uncertainty_weight_requires_distribution_model(model):
    with pytest.raises(ValueError):
        RobustObjective(model, uncertainty_weight=1.0)


def test_recording_objective_snaps_and_archives(model):
    rec = RecordingObjective(SurrogateObjective(model), BOUNDS, steps=[None, 0.5, 0.5, 0.05])
    rec.evaluate_many(np.array([[9.3, 12.3, 18.2, 0.262], [11.0, 19.9, 24.9, 0.399]]), 250.0)
    X, loss = rec.archive
    np.testing.assert_allclose(X[0], [9.3, 12.5, 18.0, 0.25])
    np.testing.assert_allclose(X[1], [11.0, 20.0, 25.0, 0.4])
    assert loss.shape == (2,)


def test_select_diverse_spreads_out():
    X = np.array([[0.0, 0.0], [0.01, 0.0], [1.0, 1.0], [0.5, 0.5]])
    idx = select_diverse(X, scores=np.array([0.0, 0.1, 0.2, 0.3]), k=2, boundaries=[(0, 1), (0, 1)])
    assert idx == [0, 2]


# --- design() --------------------------------------------------------------------

def test_design_returns_distinct_recipes_on_target(model):
    recipes = design(model, 270.0, BOUNDS_DICT, n_recipes=4, tolerance=1.0, optimizer_params=FAST, n_restarts=2)
    assert len(recipes) == 4
    assert list(recipes.columns[:4]) == NAMES
    assert (recipes["abs_error"] <= 1.0).all()
    assert len(recipes[NAMES].round(6).drop_duplicates()) == 4
    assert recipes.attrs["n_within_tolerance"] >= 4


def test_design_respects_fixed_and_steps(model):
    recipes = design(model, 270.0, BOUNDS_DICT, fixed={"concentration": 10.0}, steps={"voltage": 0.5},
                     n_recipes=3, optimizer_params=FAST, n_restarts=2)
    assert (recipes["concentration"] == 10.0).all()
    assert np.allclose((recipes["voltage"] - 15.0) / 0.5, np.round((recipes["voltage"] - 15.0) / 0.5))


def test_design_reports_uncertainty_and_data_distance():
    X, y = training_data()
    ens = BootstrapEnsemble(LinearRegression(), n_members=5, seed=0).fit(X, y)
    recipes = design(ens, 270.0, X, objective="ROBUST",
                     objective_params={"uncertainty_weight": 1.0, "domain_weight": 10.0},
                     reference_X=X.values, n_recipes=2, optimizer_params=FAST, n_restarts=1)
    assert recipes["predicted_std"].notna().all()
    assert recipes["data_distance"].notna().all()


@pytest.mark.parametrize("optimizer", ["DE", "GA", "SA", "RANDOM_SEARCH"])
def test_design_works_with_other_optimizers(model, optimizer):
    recipes = design(model, 270.0, BOUNDS_DICT, optimizer=optimizer, n_recipes=2, n_restarts=1)
    assert len(recipes) >= 1


def test_design_rejects_bad_inputs(model):
    with pytest.raises(ValueError):
        design(model, 270.0, BOUNDS_DICT, fixed={"concentration": 99.0})
    with pytest.raises(ValueError):
        design(model, 270.0, BOUNDS_DICT, steps={"humidity": 1.0})
    with pytest.raises(ValueError):
        design(model, 270.0, BOUNDS_DICT, optimizer="NOPE")


# --- bundle and CLI --------------------------------------------------------------

def test_bundle_round_trip(tmp_path):
    X, y = training_data()
    model = LinearRegression().fit(X.values, y.values)
    path = ModelBundle.from_training_data(model, X, y).save(tmp_path / "m.joblib")
    bundle = ModelBundle.load(path)
    assert bundle.feature_names == NAMES
    assert bundle.target_name == "diameter"
    assert bundle.reference_X.shape == (60, 4)
    np.testing.assert_allclose(bundle.model.predict(X.values[:2]), model.predict(X.values[:2]))
    assert bundle.versions["scikit-learn"]


def test_cli_train_and_design(tmp_path, capsys):
    X, y = training_data()
    pd.concat([X, y], axis=1).to_csv(tmp_path / "data.csv", index=False)
    cli_main(["train", "--data", str(tmp_path / "data.csv"), "--ensemble", "3", "--out", str(tmp_path / "m.joblib")])
    cli_main(["design", "--model", str(tmp_path / "m.joblib"), "--target", "270", "--fix", "concentration=10",
              "--n-recipes", "2", "--restarts", "1", "--out", str(tmp_path / "recipes.csv")])
    recipes = pd.read_csv(tmp_path / "recipes.csv")
    assert (recipes["concentration"] == 10.0).all()
    assert "within" in capsys.readouterr().out
