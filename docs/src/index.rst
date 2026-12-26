MLX for Ruby
============

The ``mlx`` gem lets you build arrays, differentiate Ruby functions and train
neural networks with the native MLX runtime. Version 0.33.0 targets the
`MLX 0.33.0 release <https://github.com/ml-explore/mlx/tree/v0.33.0>`_.
You can run a Ruby model without a Python interpreter.

Start with :doc:`installation <install>` and the :doc:`quick start <usage/quick_start>`.
If you already use MLX, see :doc:`usage/upgrading` for changes to dtypes,
sorting, optimizer state and saved functions.

* Use :doc:`ruby/api_reference` to find a Python operation in Ruby.
* Read :doc:`usage/indexing` to translate slices and indexed updates.
* Use :doc:`usage/using_streams` to choose CPU or Metal for an operation.
* Follow :doc:`onnx_webgpu/index` to export a model and check its predictions.
* Explore the `paired Ruby and DSL examples <https://github.com/skryl/mlx-ruby-examples>`_
  or `load a language model <https://github.com/skryl/mlx-ruby-lm>`_.

MLX records operations as a graph and evaluates results when you request them.
The same graph can combine operations on different devices. On Apple silicon,
CPU and GPU share memory, so you can select a device for each operation
without manually copying its inputs.

.. toctree::
   :caption: Install
   :maxdepth: 1

   install

.. toctree::
   :caption: Usage
   :maxdepth: 1

   usage/quick_start
   usage/upgrading
   usage/lazy_evaluation
   usage/unified_memory
   usage/indexing
   usage/saving_and_loading
   usage/function_transforms
   usage/compile
   usage/numpy
   usage/distributed
   usage/using_streams
   usage/export

.. toctree::
   :caption: ONNX and WebGPU
   :maxdepth: 1

   onnx_webgpu/index
   onnx_webgpu/mlx_to_onnx
   onnx_webgpu/validation_and_compatibility
   onnx_webgpu/onnx_to_onnx
   onnx_webgpu/webgpu_harness_and_smoke
   onnx_webgpu/end_to_end_examples

.. toctree::
   :caption: Examples
   :maxdepth: 1

   examples/linear_regression
   examples/mlp
   examples/llama-inference
   examples/data_parallelism
   examples/tensor_parallelism

.. toctree::
   :caption: Ruby API Reference
   :maxdepth: 1

   ruby/api_reference
   ruby/export

.. toctree::
   :caption: Ruby DSL
   :maxdepth: 1

   ruby_dsl/index
   ruby_dsl/model_declaration
   ruby_dsl/builder_and_graphs
   ruby_dsl/runtime_primitives
   ruby_dsl/train_step
   ruby_dsl/trainer_core
   ruby_dsl/trainer_data
   ruby_dsl/trainer_presets
   ruby_dsl/checkpoints_and_resume
   ruby_dsl/artifact_policy
   ruby_dsl/data_pipeline
   ruby_dsl/experiment
   ruby_dsl/split_plan
   ruby_dsl/examples

.. toctree::
   :caption: C++ API Reference
   :maxdepth: 1

   cpp/ops

.. toctree::
   :caption: Further Reading
   :maxdepth: 1

   dev/extensions
   dev/metal_debugger
   dev/metal_logging
   dev/custom_metal_kernels
   dev/mlx_in_cpp
