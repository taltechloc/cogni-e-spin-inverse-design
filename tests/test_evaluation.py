import json

import numpy as np
import pandas as pd
import pytest
from conftest import OPTIMIZER_CONFIGS

from cogniespinid.evaluation.evaluator import run_evaluation

COLUMNS = ["concentration", "distance", "voltage", "flow_rate"]


class RecordingSurrogate:
    """Linear surrogate that records every candidate it is asked to score."""

    def __init__(self):
        self.seen = []

    def predict(self, X):
        X = np.asarray(X, dtype=float).reshape(-1, 4)
        self.seen.append(X.copy())
        return X @ np.array([10.0, 2.0, 3.0, 100.0]) + 50.0


@pytest.fixture
def eval_setup(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    design = pd.DataFrame(rng.uniform([8, 10, 15, 0.2], [12, 20, 25, 0.4], size=(30, 4)), columns=COLUMNS)
    # held-out samples deliberately occupy a narrow corner of the design space
    test = pd.DataFrame(rng.uniform([8, 10, 15, 0.2], [9, 11, 16, 0.22], size=(3, 4)), columns=COLUMNS)
    model = RecordingSurrogate()
    for df in (design, test):
        df["diameter"] = model.predict(df[COLUMNS].values)
    model.seen.clear()
    design.to_csv(tmp_path / "dev.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)

    config = {
        "dataset": {"file_path": str(tmp_path / "test.csv"), "target_column": "diameter"},
        "design_space": {"file_path": str(tmp_path / "dev.csv"), "target_column": "diameter"},
        "pipeline": {
            "boundaries": {"method": "minmax"},
            "objective": {"type": "SURROGATE"},
            "optimizer": {"optimizer_type": "PSO", **OPTIMIZER_CONFIGS["PSO"]},
        },
    }
    (tmp_path / "eval_config.json").write_text(json.dumps(config))
    monkeypatch.chdir(tmp_path)
    return tmp_path, model, design


def test_bounds_come_from_design_space_not_test_set(eval_setup):
    tmp_path, model, design = eval_setup
    run_evaluation(model, config_path=str(tmp_path / "eval_config.json"), optimizer_name="run", n_replicas=2,
                   n_bootstrap=50)
    seen = np.vstack(model.seen)
    # the search must range beyond the test samples' narrow corner, up to the design-space limits
    assert seen[:, 0].max() > 9.5
    assert seen[:, 0].max() <= design["concentration"].max() + 1e-9


def test_evaluation_requires_design_space(eval_setup):
    tmp_path, model, _ = eval_setup
    cfg = json.loads((tmp_path / "eval_config.json").read_text())
    del cfg["design_space"]
    (tmp_path / "eval_config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="design_space"):
        run_evaluation(model, config_path=str(tmp_path / "eval_config.json"), optimizer_name="run", n_replicas=1)


def test_evaluation_writes_outputs(eval_setup):
    tmp_path, model, _ = eval_setup
    run_evaluation(model, config_path=str(tmp_path / "eval_config.json"), optimizer_name="run", n_replicas=2,
                   n_bootstrap=50)
    run_dirs = list((tmp_path / "run").iterdir())
    assert len(run_dirs) == 1
    for name in ("log.txt", "candidates.csv", "targets.csv"):
        assert (run_dirs[0] / name).exists()
