# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class ActivationFusionTest < Minitest::Test
  M = MLX::Core
  N = MLX::NN
  ACTIVATIONS = %i[relu2 relu6 softsign silu log_sigmoid gelu gelu_approx gelu_fast_approx selu mish hardswish].freeze

  def test_unary_outputs_match_ordinary_dispatch_across_shapes
    x = M.array([-4.0, -1.5, -0.25, 0.0, 0.75, 3.0])
    M.eval(x)
    [[1, 6], [2, 3], [1, 2, 3]].each do |shape|
      input = x.reshape(shape)
      custom = input.dup
      custom.define_singleton_method(:marker) { true }
      assert_nil M.gpu_compile_key(custom)
      ACTIVATIONS.each do |name|
        expected = N.public_send(name, custom)
        result = N.public_send(name, x: input)
        assert_equal shape, result.shape, name
        assert M.allclose(expected, result, atol: 1e-5), name
      end
    end
  end

  def test_compile_eligibility_respects_device_and_global_mode
    x = M.ones([2, 3])
    gpu = M.default_device.type == :gpu
    was_disabled = gpu ? M.gpu_compile_key(x).nil? : ENV.key?("MLX_DISABLE_COMPILE")
    M.enable_compile
    key = M.gpu_compile_key(x)
    if gpu
      assert_kind_of Integer, key
      assert_equal key, M.gpu_compile_key(x)
    else
      assert_nil key
    end
    assert_nil M.gpu_compile_key(M.array([1, 2, 3]))
    assert_nil M.gpu_compile_key(1.0)
    assert_nil M.gpu_compile_key(Class.new(M::Array).new([1.0]))
    M.disable_compile
    begin
      assert_nil M.gpu_compile_key(x)
      expected = N.gelu(x)
    ensure
      M.enable_compile
    end
    refute_equal key, M.gpu_compile_key(x) if key
    assert M.allclose(expected, N.gelu(x))
  ensure
    M.disable_compile if was_disabled
  end

  def test_tracing_keeps_elementwise_operations_visible
    x = M.array([-1.0, 0.0, 1.0])
    trace_keys = []
    f = lambda do |a|
      trace_keys << M.gpu_compile_key(a)
      N.gelu(a)
    end
    gradient = M.grad(->(a) { f.call(a).sum }).call(x)
    assert_in_delta 0.5, gradient[1].item, 1e-6
    graph = MLX::ONNX.export_graph_ir(f, x)
    assert_includes graph.fetch("nodes").map { |n| n.fetch("op") }, "Erf"
    assert_operator trace_keys.length, :>=, 2
    assert trace_keys.all?(&:nil?)
  end

  def test_approximate_gelu_keeps_half_precision_values_and_gradients_finite
    x = M.array([-65_504, -512, -255, 0, 255, 512, 65_504], M.float16)
    layer = N::GELU.new("tanh")
    result = layer.call(x)
    gradient = M.grad(->(input) { layer.call(input).sum }).call(x)
    assert_equal M.float16, result.dtype
    assert_equal [0, 0, 0, 0, 255, 512, 65_504], result.to_a
    assert_equal [0, 0, 0, 0.5, 1, 1, 1], gradient.to_a
  end
end
