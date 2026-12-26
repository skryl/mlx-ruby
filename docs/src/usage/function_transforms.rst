.. _function_transforms:

Function transforms
===================

MLX transforms accept a Ruby callable and return another callable. Use
``call`` to evaluate it. Lambdas capture local variables such as ``mx``.
For a named method, pass ``method(:name)`` and refer to ``MLX::Core``
inside the method.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   sine = ->(x) { mx.sin(x) }
   first = mx.grad(sine)
   second = mx.grad(first)

   p first.call(mx.array(0.0)).item    # 1.0
   p second.call(mx.array(0.0)).item   # 0.0

The derivative of sine is cosine. Differentiating again gives negative sine.
See the :ref:`transform reference <transforms>` for the full API.

.. _auto diff:

Automatic differentiation
--------------------------

For a scalar-valued loss, ``grad`` differentiates with respect to the first
argument by default. Use ``argnums:`` to select another input. If you also
need the loss, ``value_and_grad`` returns the loss and its gradient together.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   loss = ->(w, x, y) { mx.mean(mx.square(w * x - y)) }
   w = mx.array(1.0)
   x = mx.array([0.5, -0.5])
   y = mx.array([1.5, -1.5])

   value, dw = mx.value_and_grad(loss).call(w, x, y)
   dx = mx.grad(loss, argnums: 1).call(w, x, y)
   p value.item   # 1.0
   p dw.item      # -1.0
   p dx.to_a      # [-1.0, 1.0]

Gradients preserve the structure of nested Ruby hashes and arrays. A model
can keep its weight and bias together in the first argument.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   params = { weight: mx.array(1.0), bias: mx.array(0.0) }
   x = mx.array([0.5, -0.5])
   y = mx.array([1.5, -1.5])

   loss = lambda do |p|
     prediction = p[:weight] * x + p[:bias]
     mx.mean(mx.square(prediction - y))
   end

   gradients = mx.grad(loss).call(params)
   p gradients.transform_values(&:item)  # {weight: -1.0, bias: 0.0}

Use ``mx.stop_gradient(value)`` when a value should contribute to the
forward computation without contributing a derivative.

.. _vmap:

Automatic vectorization
-----------------------

``vmap`` applies a callable across an axis of each input. Suppose one
matrix stores pairs by row, and a second stores them by column. Select
axis 0 of the first matrix and axis 1 of the second.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   rows = mx.array([[1.0, 2.0], [3.0, 4.0]])
   columns = mx.array([[10.0, 30.0], [20.0, 40.0]])
   add_pairs = mx.vmap(->(a, b) { a + b }, in_axes: [0, 1])
   p add_pairs.call(rows, columns).to_a  # [[11.0, 22.0], [33.0, 44.0]]

The first call pairs ``[1, 2]`` with ``[10, 20]``. The second pairs
``[3, 4]`` with ``[30, 40]``. The default output axis is 0. Use
``out_axes:`` to put it elsewhere, and ``nil`` in ``in_axes:`` for an
input shared by all calls.

Some primitives lack a vectorization rule. If a transformed function raises
an error, isolate the operation with a small input and check whether an
ordinary batched array operation expresses it directly. Here,
``rows + columns.transpose`` gives the same result.

See :doc:`compile` for compiling a callable and :doc:`lazy_evaluation` for
when to evaluate a result before measuring the time it took.
