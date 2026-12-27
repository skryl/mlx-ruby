# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class PrefixAttentionTest < Minitest::Test
  M = MLX::Core
  F = M::Fast

  def setup
    @q = M.sin(M.arange(64, dtype: M.float32)).reshape(1, 4, 2, 8)
    @k = M.cos(M.arange(80, dtype: M.float32)).reshape(1, 2, 5, 8)
    @v = M.arange(80, dtype: M.float32).reshape(1, 2, 8, 5).transpose(0, 1, 3, 2) / 10
  end

  def test_grouped_queries_and_strided_values_match_explicit_views
    [1, 3, 5].each do |length|
      expected = explicit(@q, @k, @v, length, scale: 0.35)
      result = F.prefix_attention(@q, @k, @v, length, scale: 0.35)
      assert_equal [1, 4, 2, 8], result.shape
      assert M.allclose(expected, result)
    end
    assert_equal [1, 2, 5, 8], @k.shape
    assert_equal [1, 2, 5, 8], @v.shape
  end

  def test_mask_modes_and_sinks_on_an_explicit_stream
    masks = [
      nil, "causal", :causal,
      M.array([[true, true, false], [false, true, true]]),
      M.array([[0.0, 0.0, -1000.0], [0.0, -1000.0, -1000.0]])
    ]
    sinks = M.array([1.0, 2.0, 3.0, 4.0])
    original = M.default_device
    stream = M.new_stream(M.cpu)
    masks.each do |mask|
      options = { scale: 0.35, mask: mask, sinks: sinks, stream: stream }
      expected = explicit(@q, @k, @v, 3, **options)
      result = F.prefix_attention(@q, @k, @v, 3, **options)
      assert M.allclose(expected, result)
    end
    assert_equal original, M.default_device
  end

  def test_single_token_decode_with_half_precision_buffers
    q = M.ones([1, 4, 1, 64], M.float16)
    k = M.sin(M.arange(1024, dtype: M.float32)).reshape(1, 2, 8, 64).astype(M.float16)
    v = M.cos(k)
    expected = explicit(q, k, v, 5, scale: 0.125)
    result = F.prefix_attention(q, k, v, 5, scale: 0.125, stream: M.default_device)
    assert_equal expected.dtype, result.dtype
    assert M.allclose(expected, result, atol: 1e-3)
  end

  def test_attention_graph_and_gradients_include_only_the_valid_prefix
    reference = ->(q, k, v) { explicit(q, k, v, 3, scale: 0.35, mask: "causal") }
    actual = ->(q, k, v) { F.prefix_attention(q, k, v, 3, scale: 0.35, mask: "causal") }
    inputs = [@q, @k, @v]
    assert_equal MLX::ONNX.export_graph_ir(reference, *inputs), MLX::ONNX.export_graph_ir(actual, *inputs)
    gradients = lambda do |f|
      M.grad(->(q, k, v) { f.call(q, k, v).sum }, argnums: [0, 1, 2]).call(*inputs)
    end
    got = gradients.call(actual)
    gradients.call(reference).zip(got).each { |a, b| assert M.allclose(a, b) }
    got.drop(1).each { |g| assert_equal 0.0, g[:ellipsis, 3.., :all].abs.sum.item }
  end

  def test_length_and_tensor_validation
    assert_raises(ArgumentError) { F.prefix_attention(@q, @k, @v, 2) }
    assert_raises(ArgumentError) { F.prefix_attention(@q, @k, @v, 0, scale: 1) }
    assert_raises(ArgumentError) { F.prefix_attention(@q, @k, @v, -1, scale: 1) }
    assert_raises(TypeError) { F.prefix_attention(@q, @k, @v, 1.5, scale: 1) }
    assert_raises(RuntimeError) { F.prefix_attention(@q, @k[0], @v, 1, scale: 1) }
    assert_raises(RuntimeError) { F.prefix_attention(@q, @k, @v[0], 1, scale: 1) }
    short = @k[:ellipsis, 0...2, :all]
    assert_raises(RuntimeError) { F.prefix_attention(@q, short, @v, 3, scale: 1) }
    assert_raises(RuntimeError) { F.prefix_attention(@q, @k, short, 3, scale: 1) }
    assert_raises(RuntimeError) { F.prefix_attention(@q, @k, @v, 3, scale: 1, mask: "bogus") }
    assert_raises(ArgumentError) { F.scaled_dot_product_attention(@q, @k, @v, length: 2, scale: 1) }
  end

  def test_evaluated_prefix_does_not_retain_the_entire_buffer_between_steps
    env = { "DEVICE" => "cpu", "MLX_DEFAULT_DEVICE" => "cpu" }
    out, err, status = Open3.capture3(env, RbConfig.ruby, "-I#{RUBY_ROOT}/lib", "-e", <<~'RUBY')
      require "mlx"
      require "json"
      mx = MLX::Core
      keys, values = Array.new(2) { mx.arange(4096, dtype: mx.float32).reshape(1, 2, 128, 16) }
      query = mx.ones([1, 2, 1, 16])
      update = mx.full([1, 2, 1, 16], 2.0)
      mx.eval(keys, values, query, update)
      mx.synchronize
      GC.start
      GC.disable
      before = mx.get_active_memory
      context = nil
      8.times do |step|
        keys[:ellipsis, step...(step + 1), :all] = query
        values[:ellipsis, step...(step + 1), :all] = update
        context = mx::Fast.prefix_attention(query, keys, values, step + 1, scale: 0.25)
        mx.eval(context)
      end
      mx.synchronize
      growth = mx.get_active_memory - before
      puts JSON.generate([growth, keys.nbytes + values.nbytes, context.sum.item])
    RUBY
    assert status.success?, err
    growth, size, sum = JSON.parse(out)
    assert_operator growth, :<=, size
    assert_in_delta 64.0, sum, 1e-5
  end

  private

  def explicit(q, k, v, length, **options)
    F.scaled_dot_product_attention(q, k[:ellipsis, 0...length, :all], v[:ellipsis, 0...length, :all], **options)
  end
end
