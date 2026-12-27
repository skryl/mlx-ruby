#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <emmintrin.h>
#include <memory>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/primitives.h"

namespace mlx_ruby {

// MLX's generic x86 CPU kernel converts both a half input and a 4-bit
// code through an emulated half type for every multiply. Convert each
// input once and share a decoded weight across several prompt rows.
// Accumulate each row in the original order, in float32.
class PackedAffine4 final : public mlx::core::Primitive {
  using Array = mlx::core::array;
  using Arrays = std::vector<Array>;
  static constexpr int tile = 8;
  static constexpr int prompt_tile = 32;

 public:
  explicit PackedAffine4(std::shared_ptr<Primitive> original)
      : Primitive(original->stream()), original_(std::move(original)) {}

  const char* name() const override { return "PackedAffine4"; }

  void eval_gpu(const Arrays& inputs, Arrays& outputs) override {
    original_->eval_gpu(inputs, outputs);
  }

  void eval_cpu(const Arrays& inputs, Arrays& outputs) override {
    namespace mx = mlx::core;
    // Views may change their strides or begin at an unaligned byte offset
    // even when the replayed shapes and dtypes are unchanged.
    for (const auto& a : inputs) {
      if (!a.flags().row_contiguous ||
          reinterpret_cast<uintptr_t>(a.data<void>()) % a.itemsize() != 0) {
        return original_->eval_cpu(inputs, outputs);
      }
    }

    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto& encoder = mx::cpu::get_command_encoder(stream());
    for (const auto& a : inputs) {
      encoder.set_input_array(a);
    }
    encoder.set_output_array(out);
    const int k = inputs[0].shape(-1);
    const auto rows = inputs[0].size() / k;
    const auto cols = inputs[1].shape(0);
    const int block = rows == 1 ? 1 : (rows >= prompt_tile ? prompt_tile : tile);
    Array scratch({block, k}, mx::float32, nullptr, {});
    scratch.set_data(mx::allocator::malloc(scratch.nbytes()));
    auto* work = scratch.data<float>();
    encoder.add_temporary(std::move(scratch));
    encoder.dispatch(
        [work, rows, cols, k, block,
         x = Array::unsafe_weak_copy(inputs[0]),
         w = inputs[1].data<uint32_t>(),
         scales = Array::unsafe_weak_copy(inputs[2]),
         biases = Array::unsafe_weak_copy(inputs[3]),
         result = Array::unsafe_weak_copy(out)]() mutable {
          auto apply = [&]<typename T>() {
            auto kernel = block == 1 ? multiply<1, T> :
                (block == prompt_tile ? multiply<prompt_tile, T> : multiply<tile, T>);
            kernel(x.data<T>(), w, scales.data<T>(), biases.data<T>(),
                   result.data<T>(), rows, cols, k, work);
          };
          if (result.dtype() == mx::float16) {
            apply.template operator()<mx::float16_t>();
          } else {
            apply.template operator()<mx::bfloat16_t>();
          }
        });
  }

 private:
  std::shared_ptr<Primitive> original_;

  // A single decoding token has no other input rows to tile with. Use
  // baseline x86-64 SSE2 to accumulate four independent output columns
  // instead. Keep each dot product in the same order as the scalar path.
  template <typename T>
#if defined(__GNUC__) && !defined(__clang__)
  __attribute__((optimize("fp-contract=off")))
#endif
  static void matvec(
      const float* x, const uint32_t* weight, const T* scales, const T* biases,
      T* result, size_t n, size_t k) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const size_t groups = k / 64;
    const size_t words = k / 8;
    for (size_t col = 0; col < n; col += 4) {
      auto sums = _mm_setzero_ps();
      const float* input = x;
      for (size_t group = 0; group < groups; ++group) {
        auto load = [&](const T* data) {
          const auto* p = data + col * groups + group;
          return _mm_setr_ps(p[0], p[groups], p[2 * groups], p[3 * groups]);
        };
        const auto scale = load(scales);
        const auto bias = load(biases);
        const auto* p = weight + col * words + group * 8;
        for (int word = 0; word < 8; ++word, ++p) {
          auto packed = _mm_setr_epi32(p[0], p[words], p[2 * words], p[3 * words]);
          for (int i = 0; i < 8; ++i) {
            auto codes = _mm_cvtepi32_ps(_mm_and_si128(packed, _mm_set1_epi32(15)));
            auto values = _mm_add_ps(_mm_mul_ps(scale, codes), bias);
            sums = _mm_add_ps(sums, _mm_mul_ps(_mm_set1_ps(*input++), values));
            packed = _mm_srli_epi32(packed, 4);
          }
        }
      }
      float values[4];
      _mm_storeu_ps(values, sums);
      for (float value : values) {
        *result++ = T(value);
      }
    }
  }

  template <size_t Rows, typename T>
#if defined(__GNUC__) && !defined(__clang__)
  __attribute__((optimize("fp-contract=off")))
#endif
  static void multiply(
      const T* input, const uint32_t* weight, const T* scales, const T* biases,
      T* result, size_t m, size_t n, size_t k, float* work) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    for (size_t row = 0; row < m; row += Rows) {
      const auto valid = std::min(Rows, m - row);
      if constexpr (Rows == prompt_tile) {
        // Avoid filling a wide tile with mostly padding at the end.
        if (valid <= Rows / 2) {
          return multiply<tile, T>(
              input, weight, scales, biases, result + row * n, valid, n, k, work);
        }
      }
      if (valid != Rows) {
        std::fill(work, work + Rows * k, 0.0f);
      }
      for (size_t j = 0; j < valid; ++j) {
        for (size_t i = 0; i < k; ++i) {
          work[i * Rows + j] = *input++;
        }
      }

      if constexpr (Rows == 1) {
        if (n % 4 == 0) {
          matvec(work, weight, scales, biases, result + row * n, n, k);
          continue;
        }
      }
      auto* packed = weight;
      auto* scale = scales;
      auto* bias = biases;
      for (size_t col = 0; col < n; ++col) {
        std::array<float, Rows> sums{};
        const auto* x = work;
        for (size_t group = 0; group < k; group += 64) {
          const float s = *scale++;
          const float b = *bias++;
          // Each affine group stores 64 unsigned nibbles in 8 words.
          for (int word = 0; word < 8; ++word) {
            uint32_t q = *packed++;
            for (int i = 0; i < 8; ++i, q >>= 4) {
              const float value = s * static_cast<float>(q & 15) + b;
              for (size_t j = 0; j < Rows; ++j) {
                sums[j] += x[j] * value;
              }
              x += Rows;
            }
          }
        }
        for (size_t j = 0; j < valid; ++j) {
          result[(row + j) * n + col] = sums[j];
        }
      }
    }
  }
};

} // namespace mlx_ruby
