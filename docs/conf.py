import os
import sys

# make `litho` / `optflowapp` importable for autodoc when building from docs/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

project = "litho"
version = "0.0.1"
copyright = "2020, vincent"
author = "vincent"

master_doc = "index"
html_theme = "sphinx_rtd_theme"

source_suffix = {
    ".rst": "restructuredtext",
    ".txt": "markdown",
    ".md": "markdown",
}

html_static_path = ["_static"]
htmlhelp_basename = project

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinx.ext.viewcode",
    "matplotlib.sphinxext.plot_directive",
    "sphinx.ext.doctest",
    "myst_parser",
]

autodoc_member_order = "bysource"


myst_enable_extensions = ["colon_fence", "dollarmath"]
myst_heading_anchors = 3
