.. _build_and_install:

Build and Install
=================

.. _ruby install:

Ruby Installation
-------------------

The gem compiles MLX and the Ruby extension during installation. Use Ruby
3.3 or newer with development headers, a C++20 compiler, CMake 3.25 or newer
and ``make``. Install the dependencies for your platform below,
then install the gem.

.. code-block:: shell

    gem install mlx
    mlx --version
    mlx --cmake-dir

The version command reports the installed gem version. The directory
contains the matching ``MLXConfig.cmake`` for custom extensions. To install
`0.33.0 from RubyGems <https://rubygems.org/gems/mlx/versions/0.33.0>`_
specifically, run ``gem install mlx -v 0.33.0``.
The gem remains installable on Ruby 3.3. GitHub Actions covers Ruby 3.4,
4.0 and 4.1 on Linux CPU and Apple silicon Metal. On Ruby 4.1 use Bundler
4.1.4 or newer for a source checkout.

Apple silicon
^^^^^^^^^^^^^

Use native arm64 Ruby on macOS 14 or newer, Xcode 15 or newer and the
Metal toolchain. Check your Ruby architecture and install the toolchain
if Xcode did not include it.

.. code-block:: shell

    ruby -rrbconfig -e 'puts RbConfig::CONFIG["host_cpu"]'
    xcodebuild -downloadComponent MetalToolchain
    xcrun --find metal

Linux
^^^^^

For a CPU build on Ubuntu 24.04, install the following packages.

.. code-block:: shell

    sudo apt-get update
    sudo apt-get install build-essential cmake libopenblas-dev liblapacke-dev

For a CUDA build, first install the CUDA toolkit and cuDNN development
libraries as described below. Set ``MLX_BUILD_CUDA=ON`` during installation.

Verify the selected device
^^^^^^^^^^^^^^^^^^^^^^^^^^

The gem defaults to CPU on every platform. Set ``MLX_DEFAULT_DEVICE`` before
loading it. An unavailable backend falls back to CPU. If you require Metal,
check both the selected device and the result of an operation.

.. code-block:: shell

    MLX_DEFAULT_DEVICE=metal ruby -e '
      require "mlx"
      mx = MLX::Core
      abort "Metal unavailable" unless mx.metal_is_available && mx.default_device == mx.gpu
      p mx.device_info(mx.gpu)
      p mx.arange(4, dtype: mx.float32, stream: mx.gpu).sum.item
    '

The last line should print ``6.0``. In a Bundler project, run the same
command with ``bundle exec ruby``. See :doc:`usage/using_streams` for
per-operation device selection.

Build from source
-----------------

Ruby Gem Source Build
^^^^^^^^^^^^^^^^^^^^^^

The command below checks out ``main``. To build the source used for the
0.33.0 gem, add ``--branch v0.33.0`` after ``git clone``.

.. code-block:: shell

   git clone --recurse-submodules https://github.com/skryl/mlx-ruby.git
   cd mlx-ruby

If you cloned without submodules, initialize them before building.

.. code-block:: shell

   git submodule update --init --recursive

Then build the gem and install it locally.

.. code-block:: shell

  bundle install
  gem build mlx.gemspec
  gem install ./mlx-0.33.0.gem

To work on the extension, use the local build and test tasks.

.. code-block:: shell

  bundle exec rake build
  bundle exec rake test

C++ API
^^^^^^^

.. _cpp install:

To build an extension against the same runtime as the gem, point CMake
to the directory printed by ``mlx --cmake-dir``. For an independent C++
build, clone the corresponding version of upstream MLX.

.. code-block:: shell

   git clone --branch v0.33.0 https://github.com/ml-explore/mlx.git
   cd mlx

Create a build directory and run CMake and make:

.. code-block:: shell

   mkdir -p build && cd build
   cmake .. && make -j

Run tests with:

.. code-block:: shell

   make test

Install with:

.. code-block:: shell

   make install

Note that the built ``mlx.metallib`` file should be either at the same
directory as the executable statically linked to ``libmlx.a`` or the
preprocessor constant ``METAL_PATH`` should be defined at build time and it
should point to the path to the built metal library.

.. list-table:: Build Options
   :widths: 25 8
   :header-rows: 1

   * - Option
     - Default
   * - MLX_BUILD_TESTS
     - ON
   * - MLX_BUILD_EXAMPLES
     - OFF
   * - MLX_BUILD_BENCHMARKS
     - OFF
   * - MLX_BUILD_METAL
     - ON
   * - MLX_BUILD_CPU
     - ON
   * - MLX_BUILD_PYTHON_BINDINGS
     - OFF
   * - MLX_METAL_DEBUG
     - OFF
   * - MLX_BUILD_SAFETENSORS
     - ON
   * - MLX_BUILD_GGUF
     - ON
   * - MLX_METAL_JIT
     - OFF

.. note::

    If you have multiple Xcode installations and wish to use
    a specific one while building, you can do so by adding the
    following environment variable before building

    .. code-block:: shell

      export DEVELOPER_DIR="/path/to/Xcode.app/Contents/Developer/"

    Further, you can use the following command to find out which
    macOS SDK will be used

    .. code-block:: shell

      xcrun -sdk macosx --show-sdk-version


Binary Size Minimization
~~~~~~~~~~~~~~~~~~~~~~~~

To produce a smaller binary use the CMake flags ``CMAKE_BUILD_TYPE=MinSizeRel``
and ``BUILD_SHARED_LIBS=ON``.

The MLX CMake build has several additional options to make smaller binaries.
For example, if you don't need the CPU backend or support for safetensors and
GGUF, you can do:

.. code-block:: shell

  cmake .. \
    -DCMAKE_BUILD_TYPE=MinSizeRel \
    -DBUILD_SHARED_LIBS=ON \
    -DMLX_BUILD_CPU=OFF \
    -DMLX_BUILD_SAFETENSORS=OFF \
    -DMLX_BUILD_GGUF=OFF \
    -DMLX_METAL_JIT=ON

THE ``MLX_METAL_JIT`` flag minimizes the size of the MLX Metal library which
contains pre-built GPU kernels. This substantially reduces the size of the
Metal library by run-time compiling kernels the first time they are used in MLX
on a given machine. Note run-time compilation incurs a cold-start cost which can
be anywhere from a few hundred milliseconds to a few seconds depending on the
application. Once a kernel is compiled, it will be cached by the system. The
Metal kernel cache persists across reboots.

Linux
^^^^^

To build from source on Linux (CPU only), install the BLAS and LAPACK headers.
For example on Ubuntu, run the following:

.. code-block:: shell

   apt-get update -y
   apt-get install libblas-dev liblapack-dev liblapacke-dev -y

From here follow the instructions to install either the :ref:`Ruby <ruby
install>` or :ref:`C++ <cpp install>` APIs.

CUDA
^^^^

To build from source on Linux with CUDA, install the BLAS and LAPACK headers
and the CUDA toolkit. For example on Ubuntu, run the following:

.. code-block:: shell

   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
   dpkg -i cuda-keyring_1.1-1_all.deb
   apt-get update -y
   apt-get -y install cuda-toolkit-12-9
   apt-get install libblas-dev liblapack-dev liblapacke-dev libcudnn9-dev-cuda-12 -y


When building either the Ruby or C++ APIs make sure to pass the cmake flag
``MLX_BUILD_CUDA=ON``. For example, to build the Ruby API run:

.. code-block:: shell

  MLX_BUILD_CUDA=ON gem install mlx

To build the C++ package run:

.. code-block:: shell

   mkdir -p build && cd build
   cmake .. -DMLX_BUILD_CUDA=ON && make -j


Troubleshooting
^^^^^^^^^^^^^^^

Metal not found
~~~~~~~~~~~~~~~

You see the following error when you try to build:

.. code-block:: shell

  error: unable to find utility "metal", not a developer tool or in PATH

To fix this, first make sure you have Xcode installed:

.. code-block:: shell

  xcode-select --install

Then set the active developer directory:

.. code-block:: shell

  sudo xcode-select --switch /Applications/Xcode.app/Contents/Developer

x86 Shell
~~~~~~~~~

.. _build shell:

If the output of ``uname -p``  is ``x86`` then your shell is running as x86 via
Rosetta instead of natively.

To fix this, find the application in Finder (``/Applications`` for iTerm,
``/Applications/Utilities`` for Terminal), right-click, and click “Get Info”.
Uncheck “Open using Rosetta”, close the “Get Info” window, and restart your
terminal.

Verify the terminal is now running natively the following command:

.. code-block:: shell

  $ uname -p
  arm

Also check that cmake is using the correct architecture:

.. code-block:: shell

  $ cmake --system-information | grep CMAKE_HOST_SYSTEM_PROCESSOR
  CMAKE_HOST_SYSTEM_PROCESSOR "arm64"

If you see ``"x86_64"``, try re-installing ``cmake``. If you see ``"arm64"``
but the build errors out with "Building for x86_64 on macOS is not supported."
wipe your build cache with ``rm -rf build/`` and try again.
