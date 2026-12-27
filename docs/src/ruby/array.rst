.. _array:

Array
=====

Use ``x.shape_at(index)`` to read a single dimension in Ruby without
allocating the full shape array. It accepts negative indices and returns
``nil`` for an index outside the rank, just like ``x.shape[index]``.
For example, an array of shape ``[2, 3, 4]`` has ``x.shape_at(-1) == 4``
and ``x.shape_at(3).nil?``.

``x.tracer?`` reports whether MLX is tracing an array for a transformation.
Use this predicate to select a differentiable implementation when an
inference kernel does not support gradients. It does not evaluate the array.

.. currentmodule:: mlx.core

.. autosummary:: 
   :toctree: _autosummary 

    array
    array.astype
    array.at
    array.item
    array.tolist
    array.dtype
    array.itemsize
    array.nbytes
    array.ndim
    array.shape
    array.size
    array.real
    array.imag
    array.abs
    array.all
    array.any
    array.argmax
    array.argmin
    array.conj
    array.cos
    array.cummax
    array.cummin
    array.cumprod
    array.cumsum
    array.diag
    array.diagonal
    array.exp
    array.flatten
    array.log
    array.log10
    array.log1p
    array.log2
    array.logcumsumexp
    array.logsumexp
    array.max
    array.mean
    array.min
    array.moveaxis
    array.prod
    array.reciprocal
    array.reshape
    array.round
    array.rsqrt
    array.sin
    array.split
    array.sqrt
    array.square
    array.squeeze
    array.std
    array.sum
    array.swapaxes
    array.transpose
    array.T
    array.var
    array.view
    array.mT
