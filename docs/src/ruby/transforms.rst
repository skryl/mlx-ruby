.. _transforms:

Transforms
==========

In Ruby, ``MLX::Core.gpu_compile_key(x)`` returns an integer generation
for a plain floating-point MLX array on the default GPU. It returns
``nil`` on CPU, during tracing of ``x``, while compilation is disabled,
or for unsupported inputs. The check does not evaluate the array.

Use the generation to invalidate cached GPU functions after
``MLX::Core.enable_compile``. Call the original function when the key is
``nil``. The key describes compile mode only. Pass changing weights as
arguments and keep track of any other values captured by the function.

Replaying a fixed-shape function
-------------------------------

Use ``MLX::Core::Fast.compile_graph(callable, fuse: false)`` to reuse
a pure computation. By default the first call records ordinary MLX
operations. Subsequent calls rebuild lazy arrays from the saved operations
and the new inputs. The caller still chooses when to evaluate the output.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   project = mx::Fast.compile_graph(->(x, w) { mx.matmul(x, w.T) })
   x = mx.array([[1.0, 2.0]])
   w = mx.array([[2.0, 1.0]])
   project.call(x, w).to_a       # [[4.0]]
   project.call(x + 1, w).to_a   # [[7.0]]

Pass every changing tensor as a positional argument, including updated
weights. Return one array or a flat list of arrays. A single output is
unwrapped. The function caches only the latest input shapes, dtypes and
default stream. Changing the signature records the callable again.
Captured tensors and Ruby values are constants for that signature.
Gradients, vectorization and export trace the original function.

Pass ``fuse: true`` to have MLX optimize and fuse the operations before
recording the graph. This can help on Metal when the same shapes occur
many times. It adds work on the first call and can change floating-point
rounding. Both modes respect the current compilation setting and leave
the global mode unchanged.

Keep the callable free of side effects. Avoid reading array values,
changing state, drawing random samples or using custom kernels inside
the graph. Unsupported primitives raise while recording. Use
``MLX::Core.compile`` for structured inputs and outputs.

``MLX::Core.compile_key(x)`` extends the generation check to plain MLX
arrays on either device, including integer token IDs. It returns ``nil``
when compilation is disabled, for tracing inputs and while recording
a replay graph. Both key methods leave device and compiler settings intact.

Checking captured state
------------------------

``MLX::Core.capture_guard([layer, layer.state, layer.weight])`` takes a
shallow snapshot of the listed objects. Call ``guard.unchanged?`` before
reusing a trace. The guard checks instance variables, ordered array and
hash entries by identity, string contents and MLX tensor handles. It
detects tensor writes through ``[]=`` without evaluating the tensor.

List every mutable dependency explicitly. For example, watching a layer
alone detects replacement of its state hash. To detect updates inside that
hash, also watch ``layer.state``. The guard holds references until discarded.
It does not track global state, class definitions or external buffer writes.
The constructor returns ``nil`` for unsupported dependencies, including
tracers and objects with singleton methods. Use ordinary dispatch in that case.

.. currentmodule:: mlx.core

.. autosummary::
  :toctree: _autosummary

   eval
   async_eval
   compile
   checkpoint
   custom_function
   disable_compile
   enable_compile
   grad
   value_and_grad
   jvp
   vjp
   vmap
