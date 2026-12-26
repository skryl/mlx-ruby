.. _utils:

Tree Utils
==========

MLX trees can contain nested Ruby arrays, hashes, records and modules.
Use ``MLX::Utils`` to map over leaves, combine matching trees, or
convert nested values to and from dotted paths. Keys containing a dot
are interpreted as nested paths by ``tree_unflatten``.

.. currentmodule:: mlx.utils

.. autosummary:: 
  :toctree: _autosummary

   tree_flatten
   tree_unflatten
   tree_map
   tree_map_with_path
   tree_reduce
   tree_merge
