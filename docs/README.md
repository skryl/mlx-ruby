# MLX Ruby documentation

Start with the [installation guide](src/install.rst), [first array and gradient](src/usage/quick_start.rst) or [upgrade guide for 0.33](src/usage/upgrading.rst). The [Ruby API reference](src/ruby/api_reference.rst) maps Python modules to their Ruby counterparts.

## Build a local copy

Run these commands from the repository root. Use the [native build prerequisites](src/install.rst) for your platform, plus Doxygen, Python 3.12 with venv support, and Make. The documentation uses Python for Sphinx, Breathe and the upstream MLX API signatures.

```sh
git submodule update --init submodules/mlx submodules/mlx-onnx
bundle install
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
bundle exec rake docs:build
python -m http.server 8000 --bind 127.0.0.1 --directory docs/build/html
```

Open [the local guide](http://127.0.0.1:8000/). The build generates C++ XML with Doxygen and renders the HTML with Sphinx. To preview a change to an existing page after the initial build, keep the virtual environment active and run `make -C docs html`.

## Edit and publish

Edit the reStructuredText files in [src](src). Add new pages to the appropriate table of contents in [src/index.rst](src/index.rst). Keep Ruby examples runnable with `require "mlx"` and use `MLX::Core` for array operations. Explain any dependencies on generated weights or a particular device.

The [Documentation workflow](../.github/workflows/documentation.yml) builds the site and browser demos when documentation changes reach `main`. GitHub Pages deploys that build. Keep generated HTML and XML out of source control.
