"""eSpinID: inverse design of electrospinning process parameters."""

from importlib import metadata

try:
    __version__ = metadata.version("espinid")
except metadata.PackageNotFoundError:  # running from a source tree without installation
    __version__ = "unknown"


def __getattr__(name):
    # lazy imports keep `import espinid` light
    if name == "design":
        from espinid.design import design

        return design
    if name == "ModelBundle":
        from espinid.bundle import ModelBundle

        return ModelBundle
    if name == "BootstrapEnsemble":
        from espinid.models.ensemble import BootstrapEnsemble

        return BootstrapEnsemble
    raise AttributeError(name)


__all__ = ["design", "ModelBundle", "BootstrapEnsemble", "__version__"]
