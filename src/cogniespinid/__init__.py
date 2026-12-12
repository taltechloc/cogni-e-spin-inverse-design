"""Cogni-e-SpinID: inverse design of electrospinning process parameters."""

from importlib import metadata

from cogniespinid.bundle import ModelBundle
from cogniespinid.design import design  # the function shadows the submodule name on purpose
from cogniespinid.models.ensemble import BootstrapEnsemble

try:
    __version__ = metadata.version("cogni-e-spinid")
except metadata.PackageNotFoundError:  # running from a source tree without installation
    __version__ = "unknown"

__all__ = ["design", "ModelBundle", "BootstrapEnsemble", "__version__"]
