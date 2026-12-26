#pragma once

#include <ruby.h>

#include <mlx/array.h>

// Build against the same MLX CMake package as the gem. Load "mlx" before
// loading the extension, and call these functions with the Ruby GVL held.
namespace mlx_ruby {

// Return an owning handle to the same MLX graph node, without evaluating or
// copying its storage. Throws std::invalid_argument for non-array objects.
mlx::core::array unwrap_array(VALUE object);

// Wrap a graph node as a new MLX::Core::Array. The Ruby wrapper retains
// the node after the local C++ handle goes out of scope.
VALUE wrap_array(const mlx::core::array& array);

} // namespace mlx_ruby
