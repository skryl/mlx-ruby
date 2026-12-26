.. _distributed:

.. currentmodule:: mlx.core.distributed

Distributed Communication
==========================

Use ``MLX::Core::Distributed.init`` to initialize a group and
``MLX::Core::Distributed.is_available`` to query an optional backend.
See :doc:`../usage/distributed` for multi-process examples.

.. autosummary::
   :toctree: _autosummary

    Group
    is_available
    init
    all_sum
    all_gather
    send
    recv
    recv_like
    all_max
    all_min
    sum_scatter
