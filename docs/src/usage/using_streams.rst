.. _using_streams:

Devices and streams
===================

A stream orders operations on a device. Most array operations accept a
``stream:`` keyword. Omit it to use the current default stream, pass a
device to use that device's default stream, or pass a specific stream.

Choosing a device
-----------------

The gem reads ``MLX_DEFAULT_DEVICE`` when you load it, falling back to
``DEVICE`` and then CPU. Both variables accept ``cpu``, ``gpu``, ``metal``
and ``cuda``. A request for an unavailable backend can fall back to CPU.
For a job that must use Metal, check the device as shown in
:doc:`../install`.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   p mx.default_device
   p mx.is_available(mx.gpu)

   x = mx.arange(4, dtype: mx.float32, stream: mx.cpu)
   total = mx.sum(x, stream: mx.cpu)
   p total.item  # 6.0

Use a block to select a device temporarily. MLX restores the previous
stream and device on exit, including when the block raises. A CPU block
is useful for float64 arrays and LAPACK routines.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   inverse = mx.stream(mx.cpu) do
     matrix = mx.array([[2.0, 0.0], [0.0, 4.0]], dtype: mx.float64)
     mx::Linalg.inv(matrix)
   end
   p inverse.to_a  # [[0.5, 0.0], [0.0, 0.25]]

Concurrent work
---------------

Use ``mx.new_thread_local_stream(mx.cpu)`` when the same Ruby callable
runs in multiple threads. Each thread resolves the handle to its own
stream. To measure work, evaluate the result inside the timed section and
synchronize the stream before stopping the timer. Timing graph construction
alone misses the cost of lazy operations.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   worker_stream = mx.new_thread_local_stream(mx.cpu)
   result = mx.stream(worker_stream) do
     values = mx.arange(4, dtype: mx.float32)
     y = mx.square(values)
     mx.eval(y)
     mx.synchronize
     y
   end
   p result.to_a  # [0.0, 1.0, 4.0, 9.0]
