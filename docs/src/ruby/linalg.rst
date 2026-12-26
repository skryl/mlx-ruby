.. _linalg:

Linear Algebra
==============

.. currentmodule:: mlx.core.linalg

.. autosummary::
   :toctree: _autosummary

    inv
    tri_inv
    norm
    cholesky
    cholesky_inv
    cross
    qr
    svd
    eigvals
    eig
    eigvalsh
    eigh
    lu
    lu_factor
    pinv
    solve
    solve_triangular
    det
    diagonal
    matrix_norm
    slogdet
    trace
    vector_norm
    matmul
    matrix_transpose
    outer
    tensordot
    vecdot

Additional Ruby functions
-------------------------

``MLX::Core::Linalg.svdvals(a, stream: nil)`` returns just the singular
values. ``matrix_rank(a, rtol: nil, stream: nil)`` counts singular values
above the relative threshold for each matrix in a batch. Pass a scalar
or one tolerance per matrix. Both operations use the CPU decomposition
available in MLX 0.33.0.

``MLX::Core::Linalg.matrix_power(a, n, stream: nil)`` raises a square
matrix or batch of square matrices to an integer power. A zero exponent
returns an identity matrix for each batch entry. Negative powers require
float32 or float64 inputs on a CPU stream.
