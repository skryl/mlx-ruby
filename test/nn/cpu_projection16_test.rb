# frozen_string_literal: true

require "stringio"
require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class CPUProjection16Test < Minitest::Test
  MX = MLX::Core
  NN = MLX::NN

  def test_only_eligible_projections_use_the_vectorized_kernel
    MX.stream(MX.cpu) do
      layer = NN::Linear.new(64, 16, bias: false).eval
      [MX.float16, MX.bfloat16].each do |dtype|
        layer.weight = data([16, 64], dtype)
        [1, 8].each do |length|
          graph = MX.export_to_dot(StringIO.new, layer.call(data([length, 64], dtype)))
          assert_equal RUBY_PLATFORM.start_with?("x86_64-linux"), graph.include?("DenseProjection16")
        end
        mixed = MX.export_to_dot(StringIO.new, layer.call(data([1, 64], MX.float32)))
        refute_includes mixed, "DenseProjection16"
      end
    end
  end

  def test_linear_and_tied_embedding_match_mlx_across_tile_boundaries
    MX.stream(MX.cpu) do
      [MX.bfloat16, MX.float16].each do |dtype|
        [[4, 8], [12, 24], [64, 16], [576, 192], [63, 8], [64, 9]].each do |width, outputs|
          layer = NN::Linear.new(width, outputs, bias: false).eval
          layer.weight = data([outputs, width], dtype)
          embedding = NN::Embedding.new(outputs, width).eval
          embedding.weight = layer.weight
          [[width], [1, width], [1, 1, width], [2, width], [1, 8, width], [3, 5, width]].each do |shape|
            x = data(shape, dtype)
            expected = MX.matmul(x, layer.weight.T)
            check(expected, layer.call(x))
            check(expected, embedding.as_linear(x))
          end
        end
      end
    end
  end

  def test_prompt_tiles_and_noncontiguous_batch_dimensions
    MX.stream(MX.cpu) do
      [MX.bfloat16, MX.float16].each do |dtype|
        layer = NN::Linear.new(64, 32, bias: false).eval
        layer.weight = data([32, 64], dtype)
        [7, 8, 9, 15, 16, 17, 127].each do |length|
          x = data([length, 2, 64], dtype)
          [x[:all, 0, :all], x.transpose(1, 0, 2), data([length, 64], dtype)].each do |input|
            check(MX.matmul(input, layer.weight.T), layer.call(input))
          end
        end
      end
    end
  end

  def test_all_half_bit_patterns_including_subnormals_and_nonfinite_values
    MX.stream(MX.cpu) do
      [MX.bfloat16, MX.float16].each do |dtype|
        values = MX.view(MX.arange(65_536).astype(MX.uint16), dtype)
        zero = MX.zeros_like(values)
        layer = NN::Linear.new(4, 65_536, bias: false).eval
        layer.weight = MX.stack([values, zero, zero, zero], -1)
        x = MX.array([[1.0, 0.0, 0.0, 0.0]], dtype)
        check(MX.matmul(x, layer.weight.T), layer.call(x))
      end
    end
  end

  def test_replay_keeps_weights_live_and_handles_strides_and_unaligned_views
    MX.stream(MX.cpu) do
      [MX.bfloat16, MX.float16].each do |dtype|
        graph = MX::Fast.compile_graph(->(x, weight) { MX.__send__(:native_linear, x, weight) })
        [1, 17].each do |length|
          x = data([1, length, 128], dtype)
          weight = data([24, 128], dtype)
          cases = [
            [x, weight],
            [x, -weight],
            [MX.stack([x, x], -1)[:ellipsis, 0], weight],
            [x, MX.stack([weight, weight], -1)[:ellipsis, 0]],
            [x, data([128, 24], dtype).T],
            [x, MX.broadcast_to(weight[0], weight.shape)],
            [unaligned(x), weight],
            [x, unaligned(weight)]
          ]
          cases.each do |input, w|
            check(MX.matmul(input, w.T), graph.call(input, w))
          end
        end
      end
    end
  end

  def test_pending_outputs_and_fallbacks_for_bias_mixed_types_and_bad_dimensions
    MX.stream(MX.cpu) do
      x = data([1, 64], MX.bfloat16)
      layer = NN::Linear.new(64, 16, bias: false).eval
      layer.weight = data([16, 64], MX.bfloat16)
      original = MX.matmul(x, layer.weight.T)
      pending = layer.call(x)
      MX.async_eval(pending)
      layer.weight = -layer.weight
      GC.start
      check(original, pending)
      check(MX.matmul(x, layer.weight.T), layer.call(x))
      float = x.astype(MX.float32)
      check(MX.matmul(float, layer.weight.T), layer.call(float))
      assert_raises(RuntimeError) { layer.call(MX.zeros([1, 60], MX.bfloat16)) }
      layer.bias = MX.ones([16], MX.bfloat16)
      check(MX.addmm(layer.bias, x, layer.weight.T), layer.call(x))
    end
  end

  def test_transforms_keep_the_matmul_graph
    MX.stream(MX.cpu) do
      [MX.bfloat16, MX.float16].each do |dtype|
        layer = NN::Linear.new(64, 16, bias: false).eval
        layer.weight = data([16, 64], dtype)
        x = data([1, 64], dtype)
        expected = ->(v) { MX.matmul(v, layer.weight.T) }
        actual = layer.method(:call)
        assert_equal MLX::ONNX.export_graph_ir(expected, x), MLX::ONNX.export_graph_ir(actual, x)
        gradient = ->(fn) { MX.grad(->(v) { fn.call(v).sum }).call(x) }
        check(gradient.call(expected), gradient.call(actual))
        dw = MX.grad(->(w) { MX.matmul(x, w.T).sum }).call(layer.weight)
        projected = MX.grad(->(w) { MX.__send__(:native_linear, x, w).sum }).call(layer.weight)
        check(dw, projected)
        batch = MX.stack([x, -x])
        check(MX.vmap(expected).call(batch), MX.vmap(actual).call(batch))
      end
    end
  end

  private

  def data(shape, dtype)
    MX.sin(MX.arange(shape.inject(:*), dtype: MX.float32) * 0.119).reshape(shape).astype(dtype)
  end

  def unaligned(x)
    bytes = MX.view(x, MX.uint8).reshape(-1)
    storage = MX.concatenate([MX.zeros([1], MX.uint8), bytes])
    MX.view(storage[1..], x.dtype).reshape(x.shape)
  end

  def check(expected, actual)
    assert_equal expected.dtype, actual.dtype
    assert_equal expected.shape, actual.shape
    assert MX.array_equal(MX.view(expected, MX.uint16), MX.view(actual, MX.uint16))
  end
end
