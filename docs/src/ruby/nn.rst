.. _nn:

.. currentmodule:: mlx.nn

Neural Networks
===============

Writing arbitrarily complex neural networks in MLX can be done using only
:class:`mlx.core.array` and :meth:`mlx.core.value_and_grad`. However, this requires the
user to write again and again the same simple neural network operations as well
as handle all the parameter state and initialization manually and explicitly.

The module :mod:`mlx.nn` solves this problem by providing an intuitive way of
composing neural network layers, initializing their parameters, freezing them
for finetuning and more.

Quick Start with Neural Networks
---------------------------------

.. code-block:: ruby

    require "mlx"
    mx = MLX::Core
    nn = MLX::NN

    class MLP < MLX::NN::Module
      def initialize(in_dims, out_dims)
        super()
        @layer1 = MLX::NN::Linear.new(in_dims, 128)
        @layer2 = MLX::NN::Linear.new(128, 128)
        @layer3 = MLX::NN::Linear.new(128, out_dims)
      end

      def call(x)
        x = @layer1.call(x)
        x = MLX::Core.maximum(x, 0)
        x = @layer2.call(x)
        x = MLX::Core.maximum(x, 0)
        x = @layer3.call(x)
        x
      end
    end

    # The model is created with all its parameters but nothing is initialized
    # yet because MLX is lazily evaluated
    mlp = MLP.new(2, 10)

    # We can access its parameters by calling mlp.parameters
    params = mlp.parameters
    flat_params = MLX::Utils.tree_flatten(params, destination: {})
    first_param = flat_params.values.first || mx.array(0.0)
    puts first_param.shape

    # Printing a parameter will cause it to be evaluated and thus initialized
    puts first_param

    # We can also force evaluate all parameters to initialize the model
    mx.eval(mlp.parameters)

    # A simple loss function.
    # NOTE: It doesn't matter how it uses the mlp model. It currently captures
    #       it from the local scope. It could be a positional argument or a
    #       keyword argument.
    l2_loss = ->(x, y) do
      y_hat = mlp.call(x)
      (y_hat - y).square.mean
    end

    # Calling `nn.value_and_grad` instead of `mx.value_and_grad` returns the
    # gradient with respect to `mlp.trainable_parameters`
    loss_and_grad = nn.value_and_grad(mlp, l2_loss)

.. _module_class:

The Module Class
----------------

The workhorse of any neural network library is the :class:`Module` class. In
MLX the :class:`Module` class is a container of :class:`mlx.core.array` or
:class:`Module` instances. Its main function is to provide a way to
recursively **access** and **update** its parameters and those of its
submodules.

Parameters
^^^^^^^^^^

A parameter of a module is any public member of type :class:`mlx.core.array` (its
name should not start with ``_``). It can be arbitrarily nested in other
:class:`Module` instances or lists and dictionaries.

:meth:`Module.parameters` can be used to extract a nested dictionary with all
the parameters of a module and its submodules.

A :class:`Module` can also keep track of "frozen" parameters. See the
:meth:`Module.freeze` method for more details. :meth:`mlx.nn.value_and_grad`
the gradients returned will be with respect to these trainable parameters.


Updating the Parameters
^^^^^^^^^^^^^^^^^^^^^^^

MLX modules allow accessing and updating individual parameters. However, most
times we need to update large subsets of a module's parameters. This action is
performed by :meth:`Module.update`.


Inspecting Modules
^^^^^^^^^^^^^^^^^^

The simplest way to see the model architecture is to print it. Following along with
the above example, you can print the ``MLP`` with:

.. code-block:: ruby

  puts mlp.class

This will display:

.. code-block:: shell

  MLP(
    (layers.0): Linear(input_dims=2, output_dims=128, bias=True)
    (layers.1): Linear(input_dims=128, output_dims=128, bias=True)
    (layers.2): Linear(input_dims=128, output_dims=10, bias=True)
  )

To get more detailed information on the arrays in a :class:`Module` you can use
:func:`MLX::Utils.tree_map` on the parameters. For example, to see the shapes of
all the parameters in a :class:`Module` do:

.. code-block:: ruby

   # Ruby: implement tree_map on nested structures via MLX utilities
   shapes = MLX::Utils.tree_map(->(p) { p.shape }, mlp.parameters)

As another example, you can count the number of parameters in a :class:`Module`
with:

.. code-block:: ruby

   flat_params = MLX::Utils.tree_flatten(mlp.parameters, destination: {})
   num_params = flat_params.values.map { |param| param.size }.sum


Value and Grad
--------------

Using a :class:`Module` does not preclude using MLX's high order function
transformations (:meth:`mlx.core.value_and_grad`, :meth:`mlx.core.grad`, etc.). However,
these function transformations assume pure functions, namely the parameters
should be passed as an argument to the function being transformed.

There is an easy pattern to achieve that with MLX modules

.. code-block:: ruby

    model = MLX::NN::Linear.new(10, 4)

    f = ->(params, other_inputs) do
      model.update(params) # <---- Necessary to make the model use the passed parameters
      model.call(other_inputs)
    end

    f.call(model.trainable_parameters, mx.zeros([10]))

However, :meth:`mlx.nn.value_and_grad` provides precisely this pattern and only
computes the gradients with respect to the trainable parameters of the model.

In detail:

- it wraps the passed function with a function that calls :meth:`Module.update`
  to make sure the model is using the provided parameters.
- it calls :meth:`mlx.core.value_and_grad` to transform the function into a function
  that also computes the gradients with respect to the passed parameters.
- it wraps the returned function with a function that passes the trainable
  parameters as the first argument to the function returned by
  :meth:`mlx.core.value_and_grad`

.. autosummary::
   :toctree: _autosummary

   value_and_grad
   quantize
   average_gradients
   utils.checkpoint

.. toctree::

   nn/module
   nn/layers
   nn/functions
   nn/losses
   nn/init
   nn/distributed
