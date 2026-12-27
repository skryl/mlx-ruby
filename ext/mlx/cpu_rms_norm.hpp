#pragma once

#include <cmath>

#include "mlx/allocator.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/primitives.h"

namespace mlx_ruby {

// Keep MLX's float32 reduction and apply the resulting row scale and the
// weight without materializing normalized tensors or broadcasting them.
class ApplyRMSNorm final : public mlx::core::UnaryPrimitive {
 public:
  ApplyRMSNorm(mlx::core::Stream stream, float eps)
      : UnaryPrimitive(stream), eps_(eps) {}

  const char* name() const override { return "ApplyRMSNorm"; }

  void eval_cpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    namespace mx = mlx::core;
    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto& encoder = mx::cpu::get_command_encoder(stream());
    for (const auto& input : inputs) {
      encoder.set_input_array(input);
    }
    encoder.set_output_array(out);
    encoder.dispatch(
        [x = mx::array::unsafe_weak_copy(inputs[0]),
         means = mx::array::unsafe_weak_copy(inputs[1]),
         weight = mx::array::unsafe_weak_copy(inputs[2]),
         eps = eps_,
         result = mx::array::unsafe_weak_copy(out)]() mutable {
          if (result.dtype() == mx::float32) {
            normalize<float>(x, means, weight, eps, result);
          } else if (result.dtype() == mx::float16) {
            normalize<mx::float16_t>(x, means, weight, eps, result);
          } else {
            normalize<mx::bfloat16_t>(x, means, weight, eps, result);
          }
        });
  }

  void eval_gpu(
      const std::vector<mlx::core::array>&,
      mlx::core::array&) override {
    throw std::logic_error("ApplyRMSNorm requires a CPU stream");
  }

 private:
  const float eps_;

  static size_t row_offset(const mlx::core::array& input, size_t row) {
    if (input.flags().row_contiguous) {
      return row * input.shape().back();
    }
    size_t location = 0;
    for (int d = static_cast<int>(input.ndim()) - 2; d >= 0; --d) {
      const size_t length = input.shape(d);
      location += row % length * input.strides()[d];
      row /= length;
    }
    return location;
  }

  template <typename T>
  static void normalize(
      const mlx::core::array& x,
      const mlx::core::array& means,
      const mlx::core::array& weight,
      float eps,
      mlx::core::array& out) {
    const size_t width = x.shape().back();
    const size_t step = x.strides().back();
    const size_t weight_step = weight.strides()[0];
    const T* w = weight.data<T>();
    T* dst = out.data<T>();
    for (size_t row = 0; row < means.size(); ++row) {
      const float mean_square = means.data<float>()[row_offset(means, row)];
      const float scale = 1.0f / std::sqrt(mean_square + eps);
      const T* src = x.data<T>() + row_offset(x, row);
      for (size_t j = 0; j < width; ++j) {
        const T normalized = static_cast<T>(static_cast<float>(src[j * step]) * scale);
        dst[j] = normalized * w[j * weight_step];
      }
      dst += width;
    }
  }
};

} // namespace mlx_ruby
