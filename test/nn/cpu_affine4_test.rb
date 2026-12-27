# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class CPUAffine4Test < Minitest::Test
  MX = MLX::Core
  NN = MLX::NN

  def test_all_nibbles_with_distinct_group_offsets_and_pending_outputs
    MX.stream(MX.cpu) do
      [MX.float16, MX.bfloat16].each do |dtype|
        layer = quantized_linear(128, 2, dtype)
        codes = [0x76543210, 0xfedcba98] * 8
        layer.weight = MX.array([codes, codes.reverse], MX.uint32)
        layer.scales = MX.array([[0.061, -0.064], [-0.073, 0.092]], dtype)
        layer.biases = MX.array([[-0.08, 0.25], [0.34, -0.17]], dtype)
        inputs = [[128], [1, 128], [3, 5, 128], [40, 128]].map { |shape| input(shape, dtype) }
        outputs = inputs.map { |x| layer.call(x) }
        expected = inputs.map { |x| reference(layer, x) }
        MX.async_eval(*outputs)
        layer.weight = MX.zeros_like(layer.weight)
        GC.start
        outputs.zip(expected) { |actual, original| assert MX.array_equal(actual, original) }
        assert MX.array_equal(reference(layer, inputs.last), layer.call(inputs.last))
      end
    end
  end

  def test_packed_linear_matches_mlx_across_tiles_and_dtypes
    MX.stream(MX.cpu) do
      [MX.float16, MX.bfloat16].each do |dtype|
        [64, 192, 576].each do |width|
          layer = quantized_linear(width, 11, dtype)
          [1, 2, 7, 8, 9, 16, 17, 31, 32, 33, 48, 49, 64, 127].each do |n|
            x = input([1, n, width], dtype)
            expected = reference(layer, x)
            y = layer.call(x)
            assert_equal [1, n, 11], y.shape
            assert_equal dtype, y.dtype
            assert MX.array_equal(expected, y), "mismatch for #{dtype}, #{n} x #{width}"
          end
        end
      end
    end
  end

  def test_one_token_projects_adjacent_columns_in_scalar_reduction_order
    MX.stream(MX.cpu) do
      [MX.bfloat16, MX.float16].each do |dtype|
        [[64, 4], [128, 12], [576, 192], [1024, 16], [3072, 64]].each do |width, size|
          layer = quantized_linear(width, size, dtype)
          x = input([1, 1, width], dtype)
          # Mix large and tiny operands to catch regrouped additions.
          x = x * MX.array([1.0, 0.003, -64.0, 0.17] * (width / 4), dtype)
          expected = reference(layer, x)
          output = layer.call(x)
          MX.async_eval(expected, output)
          assert MX.array_equal(expected, output), "#{dtype}, #{width} x #{size}"
          assert MX.array_equal(expected.reshape(-1), layer.call(x.reshape(-1)))
        end
      end
    end
  end

  def test_contiguous_replay_falls_back_for_strided_inputs_and_weights
    MX.stream(MX.cpu) do
      dtype = MX.float16
      layer = quantized_linear(128, 5, dtype)
      fn = MX::Fast.compile_graph(->(x, w, s, b) do
        projected = MX.__send__(:native_cpu_affine4, x, w, s, b) if native?
        projected || MX.quantized_matmul(x, w, s, b, true, 64, 4)
      end)
      x = input([7, 128], dtype)
      cases = [[x, layer.weight, layer.scales, layer.biases]]
      4.times do |index|
        args = cases.first.dup
        arg = args[index]
        # Keep the same signature while passing a non-unit inner stride.
        args[index] = MX.stack([arg, arg], -1)[:ellipsis, 0]
        cases << args
      end
      bytes = MX.view(layer.weight, MX.uint8).reshape(-1)
      storage = MX.concatenate([MX.zeros([1], MX.uint8), bytes])
      unaligned = MX.view(storage[1..], MX.uint32).reshape(layer.weight.shape)
      cases << [x, unaligned, layer.scales, layer.biases]
      cases.each do |args|
        actual = fn.call(*args)
        expected = MX.quantized_matmul(*args, true, 64, 4)
        assert MX.array_equal(expected, actual)
      end

      broadcast = MX.broadcast_to(x[0, :all], [2, 7, 128])
      assert MX.array_equal(reference(layer, broadcast), layer.call(broadcast))
    end
  end

  def test_tied_embedding_and_bias_use_live_state
    MX.stream(MX.cpu) do
      embedding = NN::QuantizedEmbedding.new(9, 128).eval
      layer = quantized_linear(128, 9, MX.bfloat16)
      embedding.weight, embedding.scales, embedding.biases = layer.weight, layer.scales, layer.biases
      x = input([1, 128], MX.bfloat16)
      layer.bias = MX.ones([9], MX.bfloat16)
      original = embedding.as_linear(x)
      scaled = reference(layer, x)
      assert MX.array_equal(scaled + layer.bias, layer.call(x))
      embedding.scales = MX.zeros_like(embedding.scales)
      assert MX.array_equal(reference(embedding, x), embedding.as_linear(x))
      assert MX.array_equal(scaled, original)
      refute MX.array_equal(original, embedding.as_linear(x))

      layer.train
      assert MX.array_equal(scaled + layer.bias, layer.call(x))
    end
  end

  def test_transforms_and_mixed_precision_keep_mlx_behavior
    MX.stream(MX.cpu) do
      layer = quantized_linear(128, 7, MX.float16)
      x = input([1, 128], MX.float16)
      eager = ->(value) { reference(layer, value) }
      actual = layer.method(:call)
      assert_equal MLX::ONNX.export_graph_ir(eager, x), MLX::ONNX.export_graph_ir(actual, x)
      gradient = ->(fn) { MX.grad(->(v) { fn.call(v).sum }).call(x) }
      assert MX.array_equal(gradient.call(eager), gradient.call(actual))
      float = x.astype(MX.float32)
      assert MX.array_equal(eager.call(float), actual.call(float))
      assert_raises(RuntimeError) { layer.call(MX.ones([1, 64], MX.float16)) }
      if native?
        projected = MX.__send__(:native_cpu_affine4, x, layer.weight, layer.scales, layer.biases)
        refute_nil projected
        assert MX.array_equal(eager.call(x), projected)
        assert_nil MX.__send__(:native_cpu_affine4, float, layer.weight, layer.scales, layer.biases)
        assert_raises(RuntimeError) do
          MX.__send__(:native_cpu_affine4, x, layer.weight, layer.scales[0...1], layer.biases[0...1])
        end
      end
    end
  end

  private

  def native?
    MX.respond_to?(:native_cpu_affine4, true)
  end

  def input(shape, dtype)
    values = MX.arange(shape.inject(:*), dtype: MX.float32) * 0.117
    MX.sin(values).reshape(shape).astype(dtype)
  end

  def quantized_linear(width, size, dtype)
    layer = NN::QuantizedLinear.new(width, size, bias: false).eval
    weights = input([size, width], dtype)
    layer.weight, layer.scales, layer.biases = MX.quantize(weights, 64, 4)
    layer
  end

  def reference(layer, x)
    MX.quantized_matmul(x, layer.weight, layer.scales, layer.biases, true, 64, 4)
  end
end
