# bundle.py
"""Save and load a trained surrogate together with the metadata needed to use it safely."""

import platform
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd


def _version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


@dataclass
class ModelBundle:
    """
    A trained surrogate plus its feature names, target name, search bounds and the
    reference (training) inputs, saved as a single joblib file.

    The bundle records the package versions used to train it; loading with different
    major versions of scikit-learn or XGBoost raises a warning, because pickled models
    are not guaranteed to be portable across versions.
    """

    model: object
    feature_names: List[str]
    target_name: str
    bounds: List[Tuple[float, float]]
    reference_X: Optional[np.ndarray] = None
    versions: dict = field(default_factory=dict)
    validation: Optional[dict] = None  # cross-validation report from cogniespinid.validation

    @classmethod
    def from_training_data(cls, model, X: pd.DataFrame, y: pd.Series):
        """
        Build a bundle from a fitted model and the data it was trained on.

        Feature names come from the columns of ``X``, the target name from ``y.name``,
        the search bounds from the min/max of each column, and ``X`` is kept as the
        reference data for the domain penalty and the reported data distance.
        """
        return cls(
            model=model,
            feature_names=list(X.columns),
            target_name=str(y.name),
            bounds=[(float(X[c].min()), float(X[c].max())) for c in X.columns],
            reference_X=X.to_numpy(dtype=float),
        )

    def save(self, path):
        """Record the installed package versions and write the bundle to ``path`` (joblib)."""
        self.versions = {
            "cogni-e-spinid": _version("cogni-e-spinid"),
            "scikit-learn": _version("scikit-learn"),
            "xgboost": _version("xgboost"),
            "numpy": _version("numpy"),
            "python": platform.python_version(),
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path, warn=True):
        """
        Load a bundle written by :meth:`save`.

        With ``warn=True`` a warning is raised when the bundle was saved with a different
        major version of scikit-learn or XGBoost than the one installed.
        """
        bundle = joblib.load(path)
        if not isinstance(bundle, ModelBundle):
            raise TypeError(f"{path} does not contain a ModelBundle")
        if not hasattr(bundle, "validation"):  # bundles saved before the field existed
            bundle.validation = None
        if warn:
            import warnings

            for pkg in ("scikit-learn", "xgboost"):
                saved, now = bundle.versions.get(pkg), _version(pkg)
                if saved and now and saved.split(".")[0] != now.split(".")[0]:
                    warnings.warn(
                        f"{path} was saved with {pkg} {saved}; installed version is {now}", stacklevel=2
                    )
        return bundle

    def bounds_dict(self):
        """Search bounds as ``{feature_name: (min, max)}``, ready for :func:`cogniespinid.design`."""
        return dict(zip(self.feature_names, self.bounds))
