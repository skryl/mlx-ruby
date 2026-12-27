Memory Management
=================

.. currentmodule:: mlx.core

.. autosummary::
  :toctree: _autosummary

  get_active_memory
  get_peak_memory
  reset_peak_memory
  get_cache_memory
  set_memory_limit
  set_cache_limit
  set_wired_limit
  clear_cache
  get_array_buffer_size
  get_memory_limit

Ruby garbage collection
-----------------------

After synchronous ``MLX::Core.eval``, the binding reports large buffers
to Ruby's garbage collector. This helps Ruby recognize memory pressure
when a loop creates many small Ruby objects backed by large MLX arrays.
The binding reports a materialized allocation of at least 1 MiB only
when that array owns its storage exclusively. It skips borrowed buffers
and shared views. Asynchronous submission does not wait for an allocation
to become available.

For device measurements, use ``MLX::Core.get_active_memory`` and
``MLX::Core.get_peak_memory``. Ruby's object sizes cover only the storage
reported to the garbage collector. The MLX allocator also maintains a
cache of reusable buffers.
