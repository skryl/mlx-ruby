.. _ops:

Operations
==========

.. currentmodule:: mlx.core

.. autosummary::
  :toctree: _autosummary

   abs
   acos
   acosh
   add
   addmm
   all
   allclose
   any
   arange
   arccos
   arccosh
   arcsin
   arcsinh
   arctan
   arctan2
   arctanh
   argmax
   argmin
   argpartition
   argsort
   array_equal
   as_strided
   asarray
   asin
   asinh
   astype
   atan
   atan2
   atanh
   atleast_1d
   atleast_2d
   atleast_3d
   bartlett
   bitwise_and
   bitwise_invert
   bitwise_left_shift
   bitwise_or
   bitwise_right_shift
   bitwise_xor
   blackman
   block_masked_mm
   broadcast_arrays
   broadcast_shapes
   broadcast_to
   can_cast
   ceil
   clip
   concat
   concatenate
   conj
   conjugate
   contiguous
   conv1d
   conv2d
   conv3d
   conv_general
   conv_transpose1d
   conv_transpose2d
   conv_transpose3d
   convolve
   cos
   cosh
   count_nonzero
   cummax
   cummin
   cumprod
   cumsum
   cumulative_prod
   cumulative_sum
   degrees
   depends
   dequantize
   diag
   diagonal
   diff
   divide
   divmod
   einsum
   einsum_path
   empty
   empty_like
   equal
   erf
   erfinv
   exp
   expand_dims
   expm1
   eye
   flatten
   flip
   floor
   floor_divide
   from_dlpack
   from_fp8
   full
   full_like
   gather_mm
   gather_qmm
   gather_qqmm
   get_printoptions
   greater
   greater_equal
   grouped_mm
   hadamard_transform
   hamming
   hanning
   identity
   imag
   inner
   isclose
   isdtype
   isfinite
   isinf
   isnan
   isneginf
   isposinf
   issubdtype
   kron
   left_shift
   less
   less_equal
   linspace
   load
   log
   log10
   log1p
   log2
   logaddexp
   logcumsumexp
   logical_and
   logical_not
   logical_or
   logical_xor
   logsumexp
   matmul
   matrix_transpose
   max
   maximum
   mean
   median
   meshgrid
   min
   minimum
   minmax
   moveaxis
   multiply
   nan_to_num
   negative
   not_equal
   ones
   ones_like
   outer
   pad
   partition
   permute_dims
   positive
   pow
   power
   printoptions
   prod
   put_along_axis
   qqmm
   quantize
   quantized_matmul
   radians
   real
   reciprocal
   remainder
   repeat
   reshape
   result_type
   right_shift
   roll
   round
   rsqrt
   save
   save_gguf
   save_safetensors
   savez
   savez_compressed
   searchsorted
   segmented_mm
   set_printoptions
   sigmoid
   sign
   signbit
   sin
   sinh
   slice
   slice_update
   softmax
   sort
   split
   sqrt
   square
   squeeze
   stack
   std
   stop_gradient
   subtract
   sum
   swapaxes
   take
   take_along_axis
   tan
   tanh
   tensordot
   tile
   to_fp8
   topk
   trace
   transpose
   tri
   tril
   triu
   trunc
   unflatten
   unique
   unstack
   var
   vecdot
   view
   where
   zeros
   zeros_like

Additional Ruby operations
--------------------------

``MLX::Core.hypot(x, y)`` computes a broadcast Euclidean length with
scaling to avoid overflowing or underflowing the intermediate squares.
``MLX::Core.isin(values, candidates, invert: false)`` tests membership
against flattened candidates and keeps the shape of ``values``.

For ``sum`` and ``prod``, pass ``dtype:`` to cast the inputs before
reduction and specify the result type. Boolean sums use ``any`` and
boolean products use ``all``.

Use ``mode_x:`` and ``mode_w:`` to select the activation and weight
formats independently for ``qqmm`` and ``gather_qqmm``. These accept
``"mxfp4"``, ``"mxfp8"`` and ``"nvfp4"``. When omitted, the weight format
follows the activation format. A global scale applies only to NVFP4.

``quantized_matmul`` and ``gather_qmm`` accept ``mode: "fp8"`` for
E4M3 weights packed into uint32, with one float32 or bfloat16 scale per
128 × 128 tile. This implementation expands the weights to float32.
