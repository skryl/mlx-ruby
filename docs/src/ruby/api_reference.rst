Ruby API Reference
==================

This page summarizes the Ruby-facing API surface for MLX Ruby.

The runtime entry point is:

.. code-block:: ruby

  require "mlx"
  mx = MLX::Core
  nn = MLX::NN
  optim = MLX::Optimizers

Core Operations
---------------

Core tensor and math operations live in ``MLX::Core``. The Ruby gem
tracks the MLX 0.33.0 Python bindings. Use ``MLX::Core.__version__``
to check the native runtime.

.. list-table:: Python and Ruby namespaces
   :header-rows: 1

   * - Python
     - Ruby
   * - ``mlx.core``
     - ``MLX::Core``
   * - ``mlx.core.array``
     - ``MLX::Core::Array``, constructed with ``MLX::Core.array``
   * - ``mlx.core.fft``, ``mlx.core.linalg``
     - ``MLX::Core::FFT``, ``MLX::Core::Linalg``
   * - ``mlx.core.random``, ``mlx.core.fast``
     - ``MLX::Core::Random``, ``MLX::Core::Fast``
   * - ``mlx.core.metal``, ``mlx.core.cuda``
     - ``MLX::Core::Metal``, ``MLX::Core::Cuda``
   * - ``mlx.core.config``, ``mlx.core.distributed``
     - ``MLX::Core::Config``, ``MLX::Core::Distributed``
   * - ``mlx.nn``, ``mlx.nn.init``, ``mlx.nn.losses``
     - ``MLX::NN``, ``MLX::NN::Init``, ``MLX::NN::Losses``
   * - ``mlx.optimizers``, ``mlx.utils``, ``mlx.extension``
     - ``MLX::Optimizers``, ``MLX::Utils``, ``MLX::Extension``

``array_equal`` and ``allclose`` produce Ruby booleans by default. Pass
``as_array: true`` to get a lazy scalar array for use inside a graph.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   x = mx.arange(8, dtype: mx.float32)
   spectrum = mx::FFT.rfft(x)
   restored = mx::FFT.irfft(spectrum)
   raise unless mx.allclose(x, restored, atol: 1e-6)
   raise unless mx.array_equal(x, x, as_array: true).item


Use ``mx::Config.get``, ``mx::Config.update`` and
``mx::Config.scoped_update`` to manage runtime settings. With a block,
``scoped_update`` restores settings on exit. Without a block, it returns
a ``ScopedUpdate`` context. The
``mx.printoptions(precision: 3) { ... }`` block restores the previous
``PrintOptions`` on exit. Named constants include ``mx.pi``, ``mx.e``,
``mx.euler_gamma``, ``mx.inf``, ``mx.nan`` and ``mx.newaxis``.

Check dtypes with ``mx.issubdtype`` and categories such as
``mx.generic``, ``mx.complexfloating``, ``mx.inexact``,
``mx.signedinteger`` and ``mx.unsignedinteger``. ``ArrayLike``
describes inputs accepted by the array constructor. Array indexing
helpers include ``ArrayAt`` and ``ArrayIterator``.

Representative groups include:

- Array creation and shape ops: ``array``, ``arange``, ``reshape``, ``transpose``, ``concatenate``, ``stack``
- Math ops: ``add``, ``subtract``, ``multiply``, ``divide``, ``exp``, ``log``, ``sqrt``
- Reductions/statistics: ``sum``, ``mean``, ``max``, ``min``, ``argmax``, ``argmin``
- Device/memory helpers: ``cpu``, ``gpu``, ``default_device``, ``set_default_device``

See implementation:

- ``lib/mlx/core.rb``
- ``ext/mlx/native.cpp``

Function Transforms
-------------------

MLX Ruby exposes higher-order transformations via ``MLX::Core`` and ``MLX::NN``.

- ``MLX::Core.grad``
- ``MLX::Core.value_and_grad``
- ``MLX::Core.vmap``
- ``MLX::Core.jvp``
- ``MLX::Core.vjp``
- ``MLX::Core.compile``
- ``MLX::NN.value_and_grad`` (module-parameter convenience wrapper)

Neural Network Module
---------------------

The base class for models and layers is ``MLX::NN::Module``.
``MLX::NN::Upsample`` supports nearest, linear and cubic interpolation.
Use ``MLX::NN.upsample_nearest``, ``MLX::NN.upsample_linear`` and
``MLX::NN.upsample_cubic`` to call these functions directly.

Key methods:

- Parameter and state handling: ``parameters``, ``trainable_parameters``, ``state``, ``update``
- Mode control: ``train``, ``eval``
- Persistence: ``save_weights``, ``load_weights``

Important pattern: register trainable members with ``self.<name> = ...`` so
they are tracked by module state and optimizer updates. Direct ivar assignment
(``@name = ...``) bypasses module-state registration and those members will be
missed by traversal helpers (for example ``children``/``parameters``),
``load_weights``, and quantization updates.

See implementation:

- ``lib/mlx/nn/base.rb``
- ``lib/mlx/nn/layers/*.rb``

.. _ruby_dsl:

Ruby DSL
--------

Ruby DSL now lives in a separate top-level docs section.

See :doc:`../ruby_dsl/index` for the complete DSL reference, including model
declaration, builder/graph composition, training, data pipelines, experiments,
and split plans.

Optimizers
----------

Optimizers are under ``MLX::Optimizers``.

Common classes:

- ``SGD``
- ``Adam``
- ``AdamW``
- ``RMSprop``
- ``Adagrad``
- ``AdaDelta``
- ``Adamax``
- ``Lion``
- ``Adafactor``
- ``Muon``

Schedulers are under ``MLX::Optimizers::Schedulers``.

See implementation:

- ``lib/mlx/optimizers/optimizers.rb``
- ``lib/mlx/optimizers/schedulers.rb``

Export and Import
-----------------

MLX Ruby can serialize and load compiled function artifacts.
``MLX::Core.exporter`` returns a ``FunctionExporter`` or yields it
to a block that closes the exporter on exit.

Core entry points in ``MLX::Core``:

- ``export_function``
- ``import_function``
- ``exporter``
- ``save`` / ``load``
- ``savez`` / ``savez_compressed``

Graph IR / ONNX / WebGPU entry points in ``MLX::ONNX``:

- ``export_graph_ir`` / ``export_graph_ir_json``
- ``graph_ir_to_onnx`` / ``graph_ir_to_onnx_json``
- ``export_onnx`` / ``export_onnx_json``
- ``export_onnx_compatibility_report``
- ``MLX::ONNX::WebGPUHarness.export_onnx_webgpu_harness``
- ``MLX::ONNX::WebGPUHarness.smoke_test_onnx_webgpu_harness``

The native gem enables safetensors and GGUF by default. See
:doc:`../usage/saving_and_loading` for file and binary IO examples.

Distributed
-----------

Distributed helpers are exposed via:

- ``MLX::Core::Distributed`` provides collectives including ``all_sum``,
  ``all_gather``, ``all_min``, ``all_max`` and ``sum_scatter``.
- ``MLX::NN.fully_shard`` partitions parameters across workers.
  ``MLX::NN.clip_grad_norm_sharded`` clips using the global gradient norm.
- ``MLX::DistributedUtils`` supplies the ``mlx.launch`` and
  ``mlx.distributed_config`` commands.

See implementation:

- ``lib/mlx/distributed_utils/common.rb``
- ``lib/mlx/distributed_utils/config.rb``
- ``lib/mlx/distributed_utils/launch.rb``
