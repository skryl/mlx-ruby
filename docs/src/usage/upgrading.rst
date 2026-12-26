Moving to MLX Ruby 0.33
=======================

Version 0.33.0 pairs the ``mlx`` gem with MLX 0.33.0. The binding still
supports Ruby 3.3. The companion language model gem requires Ruby 3.4 or
newer. For build tools and the Ruby 4.1 Bundler requirement, start with
:doc:`../install`.

Check an existing project
-------------------------

After updating your Gemfile and lockfile, rebuild any local C++ extensions
against the new runtime. Run the following commands from the project
directory to find the installed version and CMake configuration.

.. code-block:: shell

   bundle exec mlx --version
   bundle exec mlx --cmake-dir

Projects moving from 0.30.7.6 should check three defaults.

* **Array creation.** Integer arguments to ``arange`` infer ``int32``.
  Pass ``dtype: mx.float32`` for inputs that will be differentiated.
* **Sorting.** ``sort`` and ``argsort`` operate along the last axis by
  default. Pass ``axis: nil`` to flatten the input before sorting.
* **Optimizer filters.** ``MultiOptimizer`` rechecks the filters as
  parameters change. Use ``cache_filters: true`` only if assignments
  depend on stable properties such as parameter names.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   values = mx.array([[3, 1], [4, 2]])
   p mx.sort(values).to_a             # [[1, 3], [2, 4]]
   p mx.sort(values, axis: nil).to_a  # [1, 2, 3, 4]

Moving code from Python
-----------------------

Ruby accepts keyword arguments for axes, dtypes, devices and many named
inputs. Existing positional calls still work. Use ``mx = MLX::Core``
after ``require "mlx"``. The :doc:`../ruby/api_reference` lists the Ruby
constant for each Python module.

.. list-table::
   :header-rows: 1

   * - Python
     - Ruby
   * - ``mx.arange(4, dtype=mx.float32)``
     - ``mx.arange(4, dtype: mx.float32)``
   * - ``mx.sum(x, axis=1, keepdims=True)``
     - ``mx.sum(x, axis: 1, keepdims: true)``
   * - ``x[..., 0]``
     - ``x[:ellipsis, 0]``
   * - ``mx.grad(loss)(x)``
     - ``mx.grad(loss).call(x)``
   * - ``mx.linalg.inv(a, stream=mx.cpu)``
     - ``mx::Linalg.inv(a, stream: mx.cpu)``
   * - ``mx.random.key(42)``
     - ``mx::Random.key(42)``

``allclose`` and ``array_equal`` return Ruby booleans by default. For a
comparison that must stay in a lazy graph, request ``as_array: true``.
Use ``item`` only when Ruby needs the computed scalar.

See :doc:`indexing` for mask assignment, ranges and repeated indices,
:doc:`function_transforms` for parameter trees, and :doc:`using_streams`
for per-operation device selection.

Additional operations
---------------------

The gem implements several operations introduced after the Python 0.33.0
release using the 0.33.0 runtime. A Python environment pinned to that release
may lack those names.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   x = mx.array([3.0, 5.0])
   y = mx.array([4.0, 12.0])
   p mx.hypot(x, y).to_a               # [5.0, 13.0]
   p mx.isin(x, mx.array([5.0])).to_a  # [false, true]

   a = mx.array([[2.0, 0.0], [0.0, 3.0]])
   p mx::Linalg.matrix_power(a, 2).to_a  # [[4.0, 0.0], [0.0, 9.0]]
   p mx::Linalg.matrix_rank(a, stream: mx.cpu).item  # 2

``svdvals`` and ``matrix_rank`` use the CPU LAPACK implementation for the
singular values. For ``sum`` and ``prod``, ``dtype:`` selects the input
conversion and the result dtype. Choose a wide enough integer type for
large reductions.

For quantized products, ``qqmm`` and ``gather_qqmm`` accept independent
activation and weight formats. The original ``mode:`` calls still work.
For prepacked weights, supply the scales alongside the packed array.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   x = mx.arange(32 * 64, dtype: mx.float32).reshape(32, 64).sin
   w = mx.arange(32 * 64, dtype: mx.float32).reshape(32, 64).cos
   packed, scales = mx.quantize(w, mode: "mxfp8")
   y = mx.qqmm(x, packed, scales, mode_x: "mxfp4", mode_w: "mxfp8")
   p y.shape  # [32, 32]

Global scales apply to ``nvfp4``. The separate ``mode: "fp8"`` path in
``quantized_matmul`` and ``gather_qmm`` uses one scale per 128 by 128
tile, including partial tiles at the edges. Allow memory for expanded
float32 weights during multiplication.

Saved arrays and models
-----------------------

* Use :doc:`saving_and_loading` for array files and checkpoints.
  See :doc:`numpy` for buffer lifetimes and DLPack exchange.
* Re-export saved functions whose constants included transposed or sliced
  weights if the original writer stored them in the wrong order. When
  writing with upstream Python MLX 0.33.0, call ``mx.contiguous`` on those
  constants first. The :doc:`export` guide covers the file format.
* For ONNX, check the graph with the same opset you intend to export.
  Compare a prediction with the original model in the target runtime.
  See :doc:`../onnx_webgpu/validation_and_compatibility`.
