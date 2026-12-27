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
