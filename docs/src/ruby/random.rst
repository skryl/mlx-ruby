.. _random:

Random
======

Use ``MLX::Core::Random`` to draw samples. Calls without a key advance
the current thread's implicit state. Resetting the seed reproduces the
same sequence.

.. code-block:: ruby

   require "mlx"
   random = MLX::Core::Random
   random.seed(7)
   first = random.uniform(shape: [3])
   second = random.uniform(shape: [3])
   random.seed(7)
   raise unless MLX::Core.array_equal(first, random.uniform(shape: [3]))
   raise if MLX::Core.array_equal(first, second)

An explicit key leaves the implicit state unchanged. Reusing the key
reproduces a sample. Split it to get independent keys.

.. code-block:: ruby

   require "mlx"
   random = MLX::Core::Random
   key = random.key(42)
   samples = 2.times.map { random.normal([4], key: key) }
   raise unless MLX::Core.array_equal(*samples)
   keys = random.split(key, num: 3)
   raise unless keys.shape == [3, 2]

When compiling a sampler with implicit keys, include
``random.state`` in both ``inputs:`` and ``outputs:``.

.. currentmodule:: mlx.core.random

.. autosummary::
   :toctree: _autosummary

   bernoulli
   categorical
   gumbel
   key
   laplace
   multivariate_normal
   normal
   permutation
   randint
   seed
   split
   truncated_normal
   uniform
