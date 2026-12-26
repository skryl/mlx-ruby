Quick start
===========

After :doc:`installing the gem <../install>`, save the first example as
``distance.rb``. Run ``ruby distance.rb``, or ``bundle exec ruby distance.rb``
if your project uses a Gemfile.

Compute two distances
---------------------

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core

   points = mx.array([[3.0, 4.0], [5.0, 12.0]])
   distances = mx.sqrt(mx.sum(mx.square(points), axis: 1))
   p points.shape     # [2, 2]
   p distances.to_a   # [5.0, 13.0]
   p distances.mean.item  # 9.0

Each row holds the coordinates of a point. Squaring each element and summing
along axis 1 gives one squared distance per row. The square root gives the
distance from the origin.

The array operations build a lazy graph. Reading ``shape`` leaves the values
unevaluated. Calling ``to_a`` materializes a Ruby array, and ``item`` extracts
a single value. Use ``mx.eval(distances)`` to finish pending work while
keeping the result in MLX. See :doc:`lazy_evaluation`.

Differentiate a Ruby function
------------------------------

Pass a callable to ``value_and_grad``. The result is another callable that
returns the scalar loss and its derivative together.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core

   loss = ->(weight) { mx.square(weight - 3.0) }
   evaluate = mx.value_and_grad(loss)
   weight = mx.array(1.0)
   value, derivative = evaluate.call(weight)
   p [value.item, derivative.item]   # [4.0, -4.0]

   weight = weight - 0.25 * derivative
   p weight.item                     # 2.0
   p loss.call(weight).item          # 1.0

The negative derivative moves the weight toward 3.0, lowering the loss
from 4.0 to 1.0. The same pattern works with a parameter hash. See
:doc:`function_transforms` and :doc:`../examples/linear_regression`.

Next steps
----------

* Select rows, add axes and update values with :doc:`indexing`.
* Choose CPU or GPU execution with :doc:`using_streams`.
* Save arrays and weights with :doc:`saving_and_loading`.
* Look up a function in the :doc:`Ruby API reference <../ruby/api_reference>`.
