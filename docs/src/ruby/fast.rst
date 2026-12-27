.. _fast:

Fast
====

.. currentmodule:: mlx.core.fast

.. autosummary:: 
  :toctree: _autosummary

  rms_norm
  layer_norm
  rope
  scaled_dot_product_attention
  metal_kernel
  cuda_kernel
  cross_entropy
  gated_delta_update
  precompiled_cuda_kernel

Attention over a cache prefix
-----------------------------

Ruby's ``MLX::Core::Fast.prefix_attention(q, k, v, length, scale:, mask: nil,
sinks: nil, stream: nil)`` reads the first ``length`` positions from the
key and value buffers. It builds the same attention graph as passing
``k[:ellipsis, 0...length, :all]`` and ``v[:ellipsis, 0...length, :all]``
to ``scaled_dot_product_attention``. Keeping those slices inside MLX lets
later writes reuse cache storage after evaluation when no other views
still reference it.

Both buffers have shape ``[batch, heads, capacity, head_dim]``. Use a
positive integer length within both capacities. Supply a mask for the
selected positions, for example ``"causal"`` or a tensor that broadcasts
to the attention scores for that prefix.

.. code-block:: ruby

   require "mlx"
   mx = MLX::Core
   keys = mx.zeros([1, 2, 128, 64])
   values = mx.zeros([1, 2, 128, 64])
   query = mx.ones([1, 2, 1, 64])
   keys[:ellipsis, 0...1, :all] = query
   values[:ellipsis, 0...1, :all] = mx.full(query.shape, 2.0)
   context = mx::Fast.prefix_attention(query, keys, values, 1, scale: 0.125)
   mx.eval(context)
