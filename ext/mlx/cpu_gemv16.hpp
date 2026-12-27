#pragma once

#include <cstdint>
#include <emmintrin.h>
#include <type_traits>

#include "mlx/allocator.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

namespace mlx_ruby {

// On x86-64 MLX's CPU half-precision GEMM widens 16x16 tiles, even for
// a single row. Compute eight independent outputs with baseline SSE2.
// Each lane visits K in exactly MLX's scalar float32 accumulation order.
class DenseGemv16 final : public mlx::core::Primitive {
  using Array = mlx::core::array;
  using Arrays = std::vector<Array>;
  static constexpr int rows = 8;

 public:
  explicit DenseGemv16(std::shared_ptr<Primitive> original)
      : Primitive(original->stream()), original_(std::move(original)) {}

  const char* name() const override { return "DenseGemv16"; }

  static Array project(const Array& input, const Array& transposed) {
    namespace mx = mlx::core;
    if ((input.dtype() != mx::bfloat16 && input.dtype() != mx::float16) ||
        transposed.dtype() != input.dtype() || input.ndim() == 0 || !input.size() ||
        input.size() != input.shape(-1) || input.shape(-1) % 4 ||
        transposed.ndim() != 2 || transposed.shape(1) < rows || transposed.shape(1) % rows ||
        mx::default_device().type != mx::Device::cpu || input.is_tracer() || transposed.is_tracer()) {
      return mx::matmul(input, transposed);
    }

    // Preserve MLX's dimension checks and its own primitive for strided views.
    auto result = mx::matmul(mx::reshape(input, {1, input.shape(-1)}), transposed);
    auto projected = Array(
        result.shape(), result.dtype(),
        std::make_shared<DenseGemv16>(result.primitive_ptr()), result.inputs());
    auto shape = input.shape();
    shape.back() = transposed.shape(1);
    return mx::reshape(projected, std::move(shape));
  }

  void eval_gpu(const Arrays& inputs, Arrays& outputs) override {
    original_->eval_gpu(inputs, outputs);
  }

  void eval_cpu(const Arrays& inputs, Arrays& outputs) override {
    namespace mx = mlx::core;
    const auto& input = inputs[0];
    const auto& weight = inputs[1];
    const int k = input.shape(1);
    const int n = weight.shape(1);
    // The right operand is a transposed [n, k] weight. A replay with the
    // same shapes and dtypes can still supply a different physical layout.
    if (!input.flags().row_contiguous || weight.strides(0) != 1 || weight.strides(1) != k ||
        reinterpret_cast<uintptr_t>(input.data<void>()) % input.itemsize() ||
        reinterpret_cast<uintptr_t>(weight.data<void>()) % weight.itemsize()) {
      return original_->eval_cpu(inputs, outputs);
    }

    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto& encoder = mx::cpu::get_command_encoder(stream());
    encoder.set_input_array(input);
    encoder.set_input_array(weight);
    encoder.set_output_array(out);
    encoder.dispatch(
        [x = Array::unsafe_weak_copy(input), w = Array::unsafe_weak_copy(weight),
         result = Array::unsafe_weak_copy(out), n, k]() mutable {
          if (result.dtype() == mx::bfloat16) {
            multiply<mx::bfloat16_t>(x, w, result, n, k);
          } else {
            multiply<mx::float16_t>(x, w, result, n, k);
          }
        });
  }

 private:
  std::shared_ptr<Primitive> original_;

  // Widen four adjacent values. For float16, use the same exponent
  // adjustment and subnormal conversion as MLX's scalar half type.
  template <class T>
  static __m128 load_four(const T* ptr) {
    const auto raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
    const auto words = _mm_unpacklo_epi16(_mm_setzero_si128(), raw);
    if constexpr (std::is_same_v<T, mlx::core::bfloat16_t>) {
      return _mm_castsi128_ps(words);
    }
    const auto sign = _mm_and_si128(words, _mm_set1_epi32(INT32_MIN));
    const auto magnitude = _mm_add_epi32(words, words);
    const auto normal = _mm_mul_ps(
        _mm_castsi128_ps(_mm_add_epi32(_mm_set1_epi32(0x70000000), _mm_srli_epi32(magnitude, 4))),
        _mm_set1_ps(0x1p-112f));
    const auto subnormal = _mm_sub_ps(
        _mm_castsi128_ps(_mm_or_si128(_mm_set1_epi32(0x3f000000), _mm_srli_epi32(magnitude, 17))),
        _mm_set1_ps(0.5f));
    const auto small = _mm_cmpeq_epi32(_mm_srli_epi32(magnitude, 27), _mm_setzero_si128());
    const auto value = _mm_or_si128(
        _mm_and_si128(small, _mm_castps_si128(subnormal)),
        _mm_andnot_si128(small, _mm_castps_si128(normal)));
    return _mm_castsi128_ps(_mm_or_si128(sign, value));
  }

  // Even if the extension is built for an FMA-capable target, perform
  // separate products and additions as in the portable MLX kernel.
  template <class T>
#if defined(__GNUC__) && !defined(__clang__)
  __attribute__((optimize("fp-contract=off")))
#endif
  static void multiply(const Array& input, const Array& weight, Array& out, int n, int k) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const auto* x = input.data<T>();
    const auto* w = weight.data<T>();
    auto* y = out.data<T>();
    for (int row = 0; row < n; row += rows) {
      __m128 sums[rows / 4]{};
      for (int i = 0; i < k; i += 4) {
        const auto v = load_four(x + i);
        for (int r = 0; r < rows; r += 4) {
          const auto* p = w + static_cast<size_t>(r) * k + i;
          auto a = load_four(p);
          auto b = load_four(p + k);
          auto c = load_four(p + 2ul * k);
          auto d = load_four(p + 3ul * k);
          _MM_TRANSPOSE4_PS(a, b, c, d);
          auto& sum = sums[r / 4];
          sum = _mm_add_ps(sum, _mm_mul_ps(_mm_shuffle_ps(v, v, 0x00), a));
          sum = _mm_add_ps(sum, _mm_mul_ps(_mm_shuffle_ps(v, v, 0x55), b));
          sum = _mm_add_ps(sum, _mm_mul_ps(_mm_shuffle_ps(v, v, 0xaa), c));
          sum = _mm_add_ps(sum, _mm_mul_ps(_mm_shuffle_ps(v, v, 0xff), d));
        }
      }
      float values[rows];
      for (int r = 0; r < rows; r += 4) {
        _mm_storeu_ps(values + r, sums[r / 4]);
      }
      for (int r = 0; r < rows; ++r) {
        y[row + r] = T(values[r]);
      }
      w += static_cast<size_t>(rows) * k;
    }
  }
};

} // namespace mlx_ruby
