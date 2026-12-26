.. _saving_and_loading:

Saving and Loading Arrays
=========================

.. currentmodule:: mlx.core

MLX supports multiple array serialization formats.

.. list-table:: Serialization Formats
   :widths: 20 8 25 25
   :header-rows: 1

   * - Format
     - Extension
     - Function
     - Notes
   * - NumPy
     - ``.npy``
     - :func:`save`
     - Single arrays only
   * - NumPy archive
     - ``.npz``
     - :func:`savez` and :func:`savez_compressed`
     - Multiple arrays
   * - Safetensors
     - ``.safetensors``
     - :func:`save_safetensors`
     - Multiple arrays
   * - GGUF
     - ``.gguf``
     - :func:`save_gguf`
     - Multiple arrays

Use ``MLX::Core.load`` for all four formats. A path supplies the file
extension. For a binary IO without a filename, pass ``format:``.
NPY returns a single array. NPZ, safetensors and GGUF return a hash of
named arrays. Only GGUF requires a filesystem path.

NPY and NPZ
-----------

.. code-block:: ruby

   require "mlx"
   require "stringio"
   mx = MLX::Core
   x = mx.arange(4)
   file = StringIO.new("".b)
   mx.save(file, x)
   file.rewind
   raise unless mx.array_equal(mx.load(file, format: "npy"), x)

``savez`` and ``savez_compressed`` assign names like ``arr_0`` to
positional arrays. Keyword arguments supply explicit names. The archive
uses Python 3's standard ``zipfile`` module. Set ``PYTHON`` to choose an
interpreter.

.. code-block:: ruby

   require "mlx"
   require "tmpdir"
   mx = MLX::Core
   Dir.mktmpdir do |dir|
     path = File.join(dir, "weights.npz")
     x = mx.arange(4)
     mx.savez_compressed(path, x, bias: x + 1)
     weights = mx.load(path)
     raise unless mx.array_equal(weights.fetch("arr_0"), x)
     raise unless mx.array_equal(weights.fetch("bias"), x + 1)
   end

Safetensors and GGUF
--------------------

Supply a hash of named arrays and an optional metadata hash.
``return_metadata: true`` returns both hashes. Safetensors metadata
keys and values must be strings.

.. code-block:: ruby

   require "mlx"
   require "stringio"
   mx = MLX::Core
   output = StringIO.new("".b)
   mx.save_safetensors(output, {"w" => mx.ones([2, 3])}, metadata: {"model" => "demo"})
   output.rewind
   weights, info = mx.load(output, format: "safetensors", return_metadata: true)
   raise unless weights.fetch("w").shape == [2, 3] && info.fetch("model") == "demo"

Use ``mx.save_gguf(path, weights, metadata: info)`` to write GGUF.
GGUF is enabled by default. Setting ``MLX_BUILD_GGUF=OFF`` at build time
omits it. Ruby's ``Marshal.dump`` and ``Marshal.load`` also preserve
array shape, dtype and data for trusted Ruby inputs.
