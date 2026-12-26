.. _numpy:

Conversion to Other Array Frameworks
====================================

Ruby arrays
-----------

Use ``to_a`` to materialize an MLX array as nested Ruby values. Use
``MLX::Core.array`` with an explicit dtype to convert back.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   original = mx.arange(6).reshape(2, 3)
   values = original.to_a
   restored = mx.array(values, dtype: original.dtype)
   raise unless mx.array_equal(original, restored)

Binary buffers
--------------

For binary consumers, use ``to_buffer``. Its block receives an
``IO::Buffer`` that holds the array data alive. Noncontiguous views are
packed in logical order. The block releases the buffer and invalidates
its slices on exit. Ruby may issue an experimental API warning.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   x = mx.arange(6).reshape(2, 3).T
   values = x.to_buffer { |buffer| buffer.get_string.unpack("l*") }
   raise unless values == [0, 3, 1, 4, 2, 5]

Buffers are read-only by default. With ``writable: true``, MLX gives the
array private storage before the write, keeping existing lazy expressions
intact. Finish writing before constructing operations that use the new
contents. To release a buffer obtained without a block, call
``x.__release_buffer__(buffer)``.

DLPack
------

Ruby bridges can exchange tensors through ``array.__dlpack__`` and
``MLX::Core.from_dlpack``. Use ``array.__dlpack_device__`` to inspect
the device. MLX 0.33 supports CPU and Metal exports.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   source = mx.ones([2, 3])
   capsule = source.__dlpack__(dl_device: [1, 0])
   restored = mx.from_dlpack(capsule)
   raise unless mx.array_equal(source, restored)

For a native bridge, load ``mlx`` before the consumer and include
``<mlx_ruby/dlpack.h>``. Use ``mlx_rb_dlpack_export`` and
``mlx_rb_dlpack_import`` for legacy managed tensors. Both functions
also have ``_versioned`` variants. Call these entry points with the
Ruby GVL held. The consumer must call an exported tensor's deleter
exactly once. Import transfers ownership even if conversion fails. A
producer's deleter can run on an MLX worker and must avoid the Ruby API.

For MLX-to-MLX extensions that need gradients, use the graph handles
in :doc:`../dev/extensions`.
