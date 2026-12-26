# -*- coding: utf-8 -*-

import re
from pathlib import Path

version_file = Path(__file__).resolve().parents[2] / "lib" / "mlx" / "version.rb"
release = re.search(r'VERSION = "([^"]+)"', version_file.read_text()).group(1)
autodoc_mock_imports = ["mlx", "mlx.core"]


# -- Project information -----------------------------------------------------

project = "MLX"
copyright = "MLX Contributors"
author = "MLX Contributors"
version = release

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx_copybutton",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "breathe",
]

python_use_unqualified_type_names = True
autosummary_generate = True
autosummary_filename_map = {"mlx.core.Stream": "stream_class"}
suppress_warnings = [
    # CI builds docs without importing a real mlx extension module.
    "autodoc.mocked_object",
    # Autosummary-generated leaf pages are intentionally created under _autosummary.
    "toc.not_included",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

breathe_projects = {"mlx": "../build/xml"}
breathe_default_project = "mlx"

templates_path = ["_templates"]
html_static_path = ["_static"]
exclude_patterns = [
    "python/**",
]
source_suffix = ".rst"
main_doc = "index"
highlight_language = "python"
pygments_style = "sphinx"
add_module_names = False

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_book_theme"

html_theme_options = {
    "show_toc_level": 2,
    "repository_url": "https://github.com/skryl/mlx-ruby",
    "use_repository_button": True,
    "navigation_with_keys": False,
    "logo": {
        "image_light": "_static/mlx_logo.png",
        "image_dark": "_static/mlx_logo_dark.png",
    },
}

html_favicon = html_theme_options["logo"]["image_light"]

# -- Options for HTMLHelp output ---------------------------------------------

htmlhelp_basename = "mlx_doc"


def format_native_signatures(app, what, name, obj, options, lines):
    # Nanobind includes the signature in its docstring. The argument
    # separator * and variadic arguments are literal code in these lines.
    if not name.startswith("mlx.core."):
        return
    for i, line in enumerate(lines):
        if re.fullmatch(r"\w+\(.*\)(?: -> .+)?", line):
            lines[i] = f"``{line}``"


def setup(app):
    app.connect("autodoc-process-docstring", format_native_signatures, priority=300)
    from sphinx.util import inspect

    wrapped_isfunc = inspect.isfunction

    def isfunc(obj):
        type_name = str(type(obj))
        if "nanobind.nb_method" in type_name or "nanobind.nb_func" in type_name:
            return True
        return wrapped_isfunc(obj)

    inspect.isfunction = isfunc


# -- Options for LaTeX output ------------------------------------------------

latex_documents = [(main_doc, "MLX.tex", "MLX Documentation", author, "manual")]
latex_elements = {
    "preamble": r"""
    \usepackage{enumitem}
    \setlistdepth{5}
    \setlist[itemize,1]{label=$\bullet$}
    \setlist[itemize,2]{label=$\bullet$}
    \setlist[itemize,3]{label=$\bullet$}
    \setlist[itemize,4]{label=$\bullet$}
    \setlist[itemize,5]{label=$\bullet$}
    \renewlist{itemize}{itemize}{5}
""",
}
