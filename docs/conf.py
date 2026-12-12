"""Sphinx configuration for the Cogni-e-SpinID documentation."""

import os
import sys
from importlib import metadata

sys.path.insert(0, os.path.abspath("../src"))

project = "Cogni-e-SpinID"
author = "Mehrab Mahdian, Ferenc Ender, Tamas Pardy"
copyright = "2025-2026, Mehrab Mahdian, Ferenc Ender, Tamas Pardy"
try:
    release = metadata.version("cogni-e-spinid")
except metadata.PackageNotFoundError:
    release = "dev"
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinxarg.ext",
    "myst_parser",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build"]

autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_typehints = "description"
autosummary_generate = False
napoleon_numpy_docstring = True
napoleon_google_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
}

html_theme = "furo"
html_title = f"Cogni-e-SpinID {release}"
html_static_path = ["_static"]
html_theme_options = {
    "source_repository": "https://github.com/taltechloc/cogni-e-spin-inverse-design/",
    "source_branch": "main",
    "source_directory": "docs/",
}
