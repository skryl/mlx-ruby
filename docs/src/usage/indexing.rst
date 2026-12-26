.. _indexing:

Indexing arrays
===============

A Ruby index can be a single integer, a range, an integer array or an MLX
array. Each index consumes one axis, except for ``nil``, ``:newaxis`` and
``:ellipsis``. You can omit trailing axes to take them in full.

Slice rows and columns
----------------------

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   x = mx.arange(12).reshape(3, 4)

   p x[1, 2].item               # 6
   p x[-1, 2..].to_a            # [10, 11]
   p x[0..1, 1...3].to_a        # [[1, 2], [5, 6]]
   p x[:all, (3..0).step(-2)].to_a  # [[3, 1], [7, 5], [11, 9]]

Ruby's ``..`` includes the last index and ``...`` excludes it.
Use ``:all`` for an entire axis. The stepped range above starts at the last
column, moves left by two columns at a time and stops before it passes zero.

.. list-table:: Translating Python indices
   :header-rows: 1

   * - Python
     - Ruby
     - Meaning
   * - ``x[:, 1]``
     - ``x[:all, 1]``
     - Second column
   * - ``x[:2, 1:3]``
     - ``x[0...2, 1...3]``
     - First two rows, columns 1 and 2
   * - ``x[..., 0]``
     - ``x[:ellipsis, 0]``
     - First entry along the last axis
   * - ``x[None, ...]``
     - ``x[nil, :ellipsis]``
     - Insert a leading axis of length one

An ellipsis covers all axes needed to complete the index. Each expression
can contain one ellipsis. Use ``:newaxis`` in place of ``nil`` when that
makes the intended shape clearer.

Pick individual entries
-----------------------

Two integer arrays select pairs of coordinates. Reshape one of the indices
to broadcast across the other and select the Cartesian product instead.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   x = mx.arange(12).reshape(3, 4)
   columns = mx.array([1, 2])

   p x[[0, 2], columns].to_a     # [1, 10]
   p x[[[0], [2]], columns].to_a # [[1, 2], [9, 10]]
   p x[nil, :ellipsis, 0].shape  # [1, 3]

Ruby integer and list indices are bounds checked. MLX integer arrays stay
on the device and use modular indexing for nonempty axes. Check the range
of tensor indices yourself if an out-of-bounds value should be an error.
For explicit axis selection, see ``mx.take`` and ``mx.take_along_axis``.

Assignment and functional updates
---------------------------------

``x[index] = value`` changes the Ruby array object. Other variables that
refer to that object see the change. The functional form
``x.__setitem__(index, value)`` returns an updated MLX array and leaves the
input unchanged. Use its return value when building a computation.

.. code-block:: ruby

   require "mlx"
   x = MLX::Core.array([1, 2, 3])
   updated = x.__setitem__(1, 9)
   p updated.to_a  # [1, 9, 3]
   p x.to_a        # [1, 2, 3]

   same_object = x
   same_object[1] = 7
   p x.to_a        # [1, 7, 3]

When several updates target the same location, plain assignment can leave
any one of the values there. To accumulate contributions, use ``at`` with
``add``, ``subtract``, ``multiply``, ``divide``, ``minimum`` or ``maximum``.
These methods return a new array.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   x = mx.arange(12).reshape(3, 4)
   y = x.at[1, [0, 0, 2]].add([2, 1, 8])
   p x[1].to_a   # [4, 5, 6, 7]
   p y[1].to_a   # [7, 5, 14, 7]

The first value of the second row receives both 2 and 1. Repeated reads
also accumulate when differentiated. The gradient of a sum counts how
many times each input contributed.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   total = ->(v) { v[[1, 1, 2], 0].sum }
   gradient = mx.grad(total).call(mx.ones([3, 4]))
   p gradient[:all, 0].to_a  # [0.0, 2.0, 1.0]

.. _boolean-mask-assignment:

Boolean mask assignment
-----------------------

Pass a boolean MLX array or a Ruby array of booleans as the sole index
on the left side of an assignment. Its shape must match the leading axes
it covers. A scalar value fills all selected positions. A mask covering
only the first axis selects whole rows.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   x = mx.arange(6).reshape(2, 3)
   x[[true, false]] = [6, 7, 8]
   p x.to_a   # [[6, 7, 8], [3, 4, 5]]

   mask = mx.array([[true, false, false], [false, false, true]])
   x[mask] = [1, 2]
   p x.to_a   # [[1, 7, 8], [3, 4, 2]]

Masked reads with a data-dependent output length are unsupported. Use
``mx.where(mask, x, replacement)`` to select values while preserving the
broadcast shape.
