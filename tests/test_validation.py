import joblib
import numpy as np
import pandas as pd
import pytest
from conftest import BOUNDS, LinearSurrogate
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

from cogniespinid.bundle import ModelBundle
from cogniespinid.cli import main as cli_main
from cogniespinid.validation import cross_validate, describe, is_reliable, warn_if_unreliable

NAMES = ["concentration", "distance", "voltage", "flow_rate"]


def linear_data(n=60, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = np.array(BOUNDS).T
    X = rng.uniform(lo, hi, size=(n, 4))
    return X, LinearSurrogate().predict(X) + rng.normal(0, noise, n)


def replicated_noise(n_settings=20, reps=4, seed=0):
    """Pure noise per setting, repeated almost exactly: only memorising replicates 'predicts' it."""
    rng = np.random.default_rng(seed)
    lo, hi = np.array(BOUNDS).T
    settings = rng.uniform(lo, hi, size=(n_settings, 4))
    level = rng.normal(250, 50, n_settings)
    X = np.repeat(settings, reps, axis=0)
    y = np.repeat(level, reps) + rng.normal(0, 1.0, n_settings * reps)
    return X, y


def test_learnable_signal_is_reliable():
    X, y = linear_data()
    report = cross_validate(LinearRegression(), X, y)
    assert report["r2"] > 0.9
    assert report["mae"] < report["baseline_mae"]
    assert report["n_settings"] == 60 and report["n_splits"] == 5
    assert is_reliable(report)
    assert "WARNING" not in describe(report)


def test_replicates_do_not_leak_between_folds():
    # A 1-nearest-neighbour model would score near-perfectly if a replicate of each test
    # point were in the training fold; grouping by setting must prevent that.
    X, y = replicated_noise()
    report = cross_validate(KNeighborsRegressor(n_neighbors=1), X, y)
    assert report["n_settings"] == 20
    assert report["r2"] < 0.3
    assert not is_reliable(report)
    assert "WARNING" in describe(report)
    with pytest.warns(UserWarning, match="not trustworthy"):
        assert not warn_if_unreliable(report)


def test_model_is_not_fitted_in_place():
    X, y = linear_data()
    model = LinearRegression()
    cross_validate(model, X, y)
    assert not hasattr(model, "coef_")


def test_too_few_settings_rejected():
    X = np.repeat(np.array([[8, 15, 20, 0.5], [9, 16, 21, 0.6]]), 3, axis=0)
    with pytest.raises(ValueError, match="at least 3"):
        cross_validate(LinearRegression(), X, np.arange(6.0))


def test_cli_train_stores_report_and_design_warns(tmp_path, capsys):
    X, y = replicated_noise()
    pd.concat([pd.DataFrame(X, columns=NAMES), pd.Series(y, name="diameter")], axis=1).to_csv(
        tmp_path / "noise.csv", index=False)
    cli_main(["train", "--data", str(tmp_path / "noise.csv"), "--ensemble", "3", "--out", str(tmp_path / "m.joblib")])
    out = capsys.readouterr().out
    assert "Cross-validated" in out and "WARNING" in out
    bundle = ModelBundle.load(tmp_path / "m.joblib")
    assert bundle.validation["r2"] < 0.5 and bundle.validation["min_r2"] == 0.5

    cli_main(["design", "--model", str(tmp_path / "m.joblib"), "--target", "250", "--n-recipes", "2",
              "--restarts", "1"])
    assert "unreliable" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc:
        cli_main(["train", "--data", str(tmp_path / "noise.csv"), "--ensemble", "1", "--strict",
                  "--out", str(tmp_path / "m2.joblib")])
    assert exc.value.code == 2


def test_bundle_saved_without_validation_field_still_loads(tmp_path):
    X, y = linear_data()
    bundle = ModelBundle.from_training_data(LinearRegression().fit(X, y), pd.DataFrame(X, columns=NAMES),
                                            pd.Series(y, name="diameter"))
    del bundle.validation  # simulate a bundle pickled by an earlier version
    joblib.dump(bundle, tmp_path / "old.joblib")
    assert ModelBundle.load(tmp_path / "old.joblib").validation is None
