# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class CPURMSNormTest < Minitest::Test
  MX = MLX::Core

  def test_noncontiguous_inputs_and_weights_use_live_parameters
    MX.stream(MX.cpu) do
      [MX.float32, MX.bfloat16, MX.float16].each do |dtype|
        [1, 31, 64].each do |width|
          layer = MLX::NN::RMSNorm.new(width, eps: 1e-6).eval
          x = (MX.arange(2 * width * 3, dtype: MX.float32) / 7 - 1).astype(dtype)
          x = x.reshape(2, width, 3).transpose(0, 2, 1)
          layer.weight = MX.ones([width], dtype)
          first = layer.call(x)
          expected = MX.rms_norm(x, layer.weight, 1e-6)
          layer.weight = MX.arange(width * 2, dtype: MX.float32).astype(dtype).reshape(width, 2)[:all, 1]
          second = layer.call(x)
          assert_equal dtype, second.dtype
          assert MX.array_equal(expected, first)
          assert MX.array_equal(MX.rms_norm(x, layer.weight, 1e-6), second)
          broadcast = MX.broadcast_to(x[0, 0, :all], [3, 2, width])
          assert MX.array_equal(MX.rms_norm(broadcast, layer.weight, 1e-6), layer.call(broadcast))
        end
      end
    end
  end

  def test_mixed_precision_and_invalid_inputs_keep_mlx_semantics
    MX.stream(MX.cpu) do
      layer = MLX::NN::RMSNorm.new(4).eval
      x = MX.ones([2, 4], MX.float16)
      assert_equal MX.float32, layer.call(x).dtype
      assert MX.array_equal(MX.rms_norm(x, layer.weight), layer.call(x))
      assert_raises(RuntimeError) { layer.call(MX.ones([2, 3])) }
      layer.weight = MX.zeros([4], MX.float16)
      assert MX.array_equal(MX.zeros_like(x), layer.call(x))
    end
  end

  def test_transforms_keep_the_ordinary_rms_graph_in_eval_mode
    MX.stream(MX.cpu) do
      x = MX.arange(8, dtype: MX.float32).reshape(2, 4)
      layer = MLX::NN::RMSNorm.new(4).eval
      expected = ->(v) { MX.rms_norm(v, layer.weight, 1e-5) }
      MX.eval(layer.call(x))
      assert_equal MLX::ONNX.export_graph_ir(expected, x), MLX::ONNX.export_graph_ir(layer.method(:call), x)
      gradient = ->(f) { MX.grad(->(v) { f.call(v).sum }).call(x) }
      assert MX.array_equal(gradient.call(expected), gradient.call(layer))
    end
  end
end
