#pragma once

#include "mlx/allocator.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/primitives.h"

namespace mlx_ruby {

// The CPU implementation of fast::rope normally builds two separate graphs
// for sine and cosine, followed by slicing, six pointwise ops and a concat.
// Given the same coefficients, apply both halves in one scheduled operation.
class ApplyRotary final : public mlx::core::UnaryPrimitive {
 public:
  explicit ApplyRotary(mlx::core::Stream s) : UnaryPrimitive(s) {}

  const char* name() const override { return "ApplyRotary"; }

  void eval_cpu(
      const std::vector<mlx::core::array>& inputs,
      mlx::core::array& out) override {
    namespace mx = mlx::core;
    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto& encoder = mx::cpu::get_command_encoder(stream());
    encoder.set_input_array(inputs[0]);
    encoder.set_input_array(inputs[1]);
    encoder.set_output_array(out);
    encoder.dispatch(
        [x = mx::array::unsafe_weak_copy(inputs[0]),
         phases = mx::array::unsafe_weak_copy(inputs[1]),
         result = mx::array::unsafe_weak_copy(out)]() mutable {
          if (result.dtype() == mx::float32) {
            rotate<float>(x, phases, result);
          } else if (result.dtype() == mx::float16) {
            rotate<mx::float16_t>(x, phases, result);
          } else {
            rotate<mx::bfloat16_t>(x, phases, result);
          }
        });
  }

  void eval_gpu(
      const std::vector<mlx::core::array>&,
      mlx::core::array&) override {
    throw std::logic_error("ApplyRotary requires a CPU stream");
  }

 private:
  template <typename T>
  static void rotate(
      const mlx::core::array& x,
      const mlx::core::array& phases,
      mlx::core::array& out) {
    // Keep the rounding after each product, as in the original MLX operations.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const auto& strides = x.strides();
    const int half = x.shape(3) / 2;
    auto* destination = out.data<T>();
    for (int batch = 0; batch < x.shape(0); ++batch) {
      for (int h = 0; h < x.shape(1); ++h) {
        const auto* head = x.data<T>() + batch * strides[0] + h * strides[1];
        for (int t = 0; t < x.shape(2); ++t) {
          const auto* row = head + t * strides[2];
          const auto* cosines = phases.data<T>() + t * phases.strides()[1];
          const auto step = phases.strides()[2];
          const auto* sines = cosines + half * step;
          for (int i = 0; i < half; ++i) {
            const T a = row[i * strides[3]];
            const T b = row[(i + half) * strides[3]];
            const T ac = a * cosines[i * step];
            const T bs = b * sines[i * step];
            const T as = a * sines[i * step];
            const T bc = b * cosines[i * step];
            destination[i] = ac - bs;
            destination[i + half] = as + bc;
          }
          destination += 2 * half;
        }
      }
    }
  }
};

} // namespace mlx_ruby
