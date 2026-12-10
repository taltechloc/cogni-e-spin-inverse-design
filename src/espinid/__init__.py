"""eSpinID: inverse design of electrospinning process parameters."""

from importlib import metadata

from espinid.bundle import ModelBundle
from espinid.design import design  # the function shadows the submodule name on purpose
from espinid.models.ensemble import BootstrapEnsemble

try:
    __version__ = metadata.version("espinid")
except metadata.PackageNotFoundError:  # running from a source tree without installation
    __version__ = "unknown"

__all__ = ["design", "ModelBundle", "BootstrapEnsemble", "__version__"]
