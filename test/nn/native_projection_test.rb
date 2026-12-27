# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class NativeProjectionTest < Minitest::Test
  M = MLX::Core
  N = MLX::NN

  def test_dense_projection_and_silu_preserve_graph_and_gradients
    x = M.array([[[-0.25, 1.0], [2.0, -0.5]]])
    [false, true].each do |biased|
      layer = N::Linear.new(2, 3, bias: biased)
      layer.weight = M.array([[0.25, -0.5], [1.0, 2.0], [1.5, -1.0]])
      layer.bias = M.array([-0.5, 0.25, 0.0]) if biased
      actual = ->(input) { N.silu(layer.call(input)) }
      reference = lambda do |input|
        y = if biased
          M.addmm(layer.bias, input, layer.weight.T)
        else
          M.matmul(input, layer.weight.T)
        end
        M.multiply(y, M.sigmoid(y))
      end
      assert_equal MLX::ONNX.export_graph_ir(reference, x), MLX::ONNX.export_graph_ir(actual, x)
      assert M.allclose(reference.call(x), actual.call(x))
      assert M.allclose(M.vmap(reference).call(x), M.vmap(actual).call(x))
      grad = ->(f) { M.grad(->(y) { M.sum(f.call(y)) }).call(x) }
      assert M.allclose(grad.call(reference), grad.call(actual))
      assert_raises(RuntimeError) { layer.call(M.ones([1, 4])) }
    end
  end

  def test_live_weight_and_bias_readers_are_called_once_in_order
    calls = []
    klass = Class.new(N::Linear) do
      define_method(:bias) { calls << :bias; M.array([0.5]) }
      define_method(:weight) { calls << :weight; M.array([[2.0, -1.0]]) }
    end
    layer = klass.new(2, 1)
    input = M.array([[2.0, 3.0]])
    assert_equal [[1.5]], layer.call(input).to_a
    assert_equal %i[bias weight], calls
    calls.clear
    layer.state.delete("bias")
    assert_equal [[1.0]], layer.call(input).to_a
    assert_equal [:weight], calls
    embedding = N::Embedding.new(1, 2)
    embedding.define_singleton_method(:weight) { M.array([[3.0, 2.0]]) }
    assert_equal [[12.0]], embedding.as_linear(input).to_a
  end

  def test_custom_transpose_dispatch_and_scalar_fallback
    input = M.ones([1, 2])
    layer = N::Linear.new(2, 1, bias: false)
    layer.weight.define_singleton_method(:T) { M.array([[1.0], [2.0]]) }
    assert_equal [[3.0]], layer.call(input).to_a
    custom = Class.new(M::Array) do
      def transpose
        M.array([[2.0], [3.0]])
      end
    end
    layer.weight = custom.new([[0.0, 0.0]])
    assert_equal [[5.0]], layer.call(input).to_a
    assert_equal M.multiply(-1.0, M.sigmoid(-1.0)).item, N.silu(-1.0).item
  end

  def test_native_helpers_are_private_and_only_accept_plain_arrays
    refute M.respond_to?(:native_linear)
    refute M.respond_to?(:native_silu)
    input = M.ones([1, 2])
    assert_instance_of M::Array, M.__send__(:native_linear, input, input)
    assert_instance_of M::Array, M.__send__(:native_silu, input)
    assert_nil M.__send__(:native_linear, input, input, nil)
    assert_nil M.__send__(:native_silu, 0.5)
  end
end
