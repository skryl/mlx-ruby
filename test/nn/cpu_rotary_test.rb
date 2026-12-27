# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class CPURotaryTest < Minitest::Test
  MX = MLX::Core

  def test_eval_matches_native_rope_on_strided_inputs_with_changing_positions
    MX.stream(MX.cpu) do
      layer = MLX::NN::RoPE.new(16, base: 13_500.0, scale: 0.7).eval
      [MX.float32, MX.bfloat16, MX.float16].each do |dtype|
        [7, 1, 7].each_with_index do |n, i|
          x = MX.arange(2 * 3 * n * 16, dtype: MX.float32).reshape(2, 3, 16, n)
          x = ((x - 24.0) / 17).astype(dtype).transpose(0, 1, 3, 2)
          offset = [-1, 12345, 3][i]
          expected = MX.rope(x, 16, false, 13_500.0, 0.7, offset)
          actual = layer.call(x, offset: offset)
          assert_equal dtype, actual.dtype
          assert MX.array_equal(expected, actual)
          assert MX.array_equal(-expected, layer.call(-x, offset: offset))
        end
      end
    end
  end

  def test_coefficients_depend_on_configuration_and_stream_but_never_on_input_values
    x = MX.ones([1, 4, 3, 8])
    [MX.cpu, MX.new_stream(MX.cpu)].each do |stream|
      MX.stream(stream) do
        [10_000.0, 500_000.0, 10_000.0].each do |base|
          layer = MLX::NN::RoPE.new(8, base: base).eval
          result = layer.call(x, offset: 15)
          assert MX.array_equal(MX.rope(x, 8, false, base, 1.0, 15), result)
        end
      end
    end
  end

  def test_eval_preserves_transforms_and_nonstandard_rotations
    MX.stream(MX.cpu) do
      x = MX.ones([2, 3, 4, 8])
      layer = MLX::NN::RoPE.new(8).eval
      MX.eval(layer.call(x))
      original = ->(v) { MX.rope(v, 8, false, 10_000.0) }
      grad = ->(f) { MX.grad(->(v) { f.call(v).sum }).call(x) }
      assert MX.array_equal(grad.call(original), grad.call(layer))
      assert_equal MLX::ONNX.export_graph_ir(original, x), MLX::ONNX.export_graph_ir(layer.method(:call), x)
      offsets = MX.array([0, 1])
      assert MX.array_equal(MX.rope(x, 8, false, 10_000.0, 1.0, offsets), layer.call(x, offset: offsets))
      partial = MLX::NN::RoPE.new(4, traditional: true).eval
      assert MX.array_equal(MX.rope(x, 4, true, 10_000.0), partial.call(x))
      freqs = MX.array([1.0, 2.0, 3.0, 4.0])
      layer.freqs = freqs
      assert MX.array_equal(MX.rope(x, 8, false, nil, 1.0, 0, freqs), layer.call(x))
    end
  end
end
