# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class GraphReplayTest < Minitest::Test
  M = MLX::Core
  F = M::Fast

  def setup
    @was_disabled = M.compile_key(M.array(1)).nil?
    M.enable_compile if @was_disabled
  end

  def teardown
    M.disable_compile if @was_disabled
  end

  def test_signature_includes_dtype_shape_and_stream
    calls = []
    graph = F.compile_graph(lambda do |x|
      calls << [x.shape, x.dtype, M.compile_key(x)]
      x * 3 + x
    end)
    x = M.arange(6).reshape(2, 3)
    [x, x + 1, M.arange(6).reshape(3, 2).T].each do |input|
      assert M.array_equal(input * 4, graph.call(input))
    end
    assert_equal 1, calls.size
    assert M.array_equal(x.T * 4, graph.call(x.T))
    assert M.array_equal(x * 4, graph.call(x.astype(M.float32)))
    assert_equal 3, calls.size
    M.stream(M.new_stream(M.default_device)) do
      2.times { assert M.array_equal(x * 4, graph.call(x.astype(M.float32))) }
    end
    assert_equal 4, calls.size
    graph.call(x.astype(M.float32))
    assert_equal 5, calls.size
    assert calls.all? { |_, _, key| key.nil? }
  end

  def test_replay_with_changing_weights_leaves_outstanding_outputs_independent
    graph = F.compile_graph(->(x, weight, bias) { M.matmul(x, weight.T) + bias })
    input = M.array([[2.0, 5.0]])
    weight = M.array([[1.0, 0.0], [0.0, 2.0]])
    bias = M.array([1.0, 1.0])
    first = graph.call(input, weight, bias)
    weight[0, 0] = 3
    second = graph.call(input, weight, bias)
    bias[0] = -1
    third = graph.call(input, weight, bias)
    GC.start
    M.eval(third, first, second)
    assert_equal [[3, 11]], first.to_a
    assert_equal [[7, 11]], second.to_a
    assert_equal [[5, 11]], third.to_a
    assert_equal [[2, 5]], input.to_a
    assert_equal [[3, 0], [0, 2]], weight.to_a
    assert_equal [-1, 1], bias.to_a
  end

  def test_fused_replay_preserves_live_parameters_and_ordered_outputs
    calls = []
    graph = F.compile_graph(lambda do |x, weight|
      calls << [x.dtype, x.shape, M.compile_key(x)]
      h = x * weight + x
      [M.square(h), h, x, h]
    end, fuse: true)
    x = M.array([1.0, 3.0])
    weight = M.array([1.0, 2.0])
    first = graph.call(x, weight)
    weight[0] = 4.0
    second = graph.call(x, weight)
    M.eval(second, first)
    assert_equal [[4, 81], [2, 9], [1, 3], [2, 9]], first.map(&:to_a)
    assert_equal [[25, 81], [5, 9], [1, 3], [5, 9]], second.map(&:to_a)
    assert_equal 1, calls.size
    graph.call(x.reshape(1, 2), weight)
    graph.call(x.astype(M.float16), weight)
    M.stream(M.new_stream(M.default_device)) do
      2.times { graph.call(x, weight) }
    end
    graph.call(x, weight)
    assert_equal 5, calls.size
    assert calls.all? { |_, _, key| key.nil? }
  end

  def test_fusion_respects_disable_and_retraces_for_transforms
    x = M.array([1.0, 2.0, 3.0])
    calls = 0
    eager = ->(a) { M.square(a) + a }
    graph = F.compile_graph(->(a) { calls += 1; eager.call(a) }, fuse: true)
    2.times { graph.call(x) }
    assert_equal 1, calls
    M.disable_compile
    begin
      2.times { assert M.array_equal(eager.call(x), graph.call(x)) }
      assert_equal 3, calls
    ensure
      M.enable_compile
    end
    2.times { graph.call(x) }
    assert_equal 4, calls
    assert_equal [3, 5, 7], M.grad(->(a) { graph.call(a).sum }).call(x).to_a
    assert M.array_equal(eager.call(x), M.vmap(graph).call(x))
    assert_equal MLX::ONNX.export_graph_ir(eager, x), MLX::ONNX.export_graph_ir(->(a) { graph.call(a) }, x)
  end

  def test_multiple_outputs_include_reordered_siblings_constants_and_inputs
    bias = M.arange(2) + 3
    graph = F.compile_graph(lambda do |x|
      a, b, c = M.split(x, 3)
      [c, b + bias, a, c, x, bias]
    end)
    3.times do |i|
      x = M.arange(6) + i
      actual = graph.call(x)
      M.eval(actual.reverse)
      a, b, c = M.split(x, 3)
      assert_equal [c, b + bias, a, c, x, bias].map(&:to_a), actual.map(&:to_a)
    end
  end

  def test_shared_inputs_outputs_and_array_conversion_stay_independent
    x = M.array([1.0, 2.0])
    operand = Object.new
    calls = 0
    operand.define_singleton_method(:__mlx_array__) { calls += 1; x }
    fn = ->(a, b, c) { h = a + b; [a, h, h * h, h * c, h] }
    [M.native_compile(fn), F.compile_graph(fn)].each do |graph|
      result = graph.call(x, operand, 3.0)
      result.last[0] = -1
      GC.start
      assert_equal [[1, 2], [2, 4], [4, 16], [6, 12], [-1, 4]], result.map(&:to_a)
      assert_equal [1, 2], x.to_a
      assert_equal [[1, 2], [2, 4], [4, 16], [6, 12], [2, 4]], graph.call(x, x, 3.0).map(&:to_a)
    end
    assert_equal 2, calls
    value, grads = M.native_value_and_grad(->(a, b) { (a * b).sum }, [0, 1]).call(x, x)
    assert_equal 5, value.item
    assert_equal [[1, 2], [1, 2]], grads.map(&:to_a)
  end

  def test_gradient_vmap_and_export_use_the_original_function
    x = M.array([1.0, 2.0, 3.0])
    eager = ->(a) { M.square(a) + a }
    graph = F.compile_graph(eager)
    assert_equal eager.call(x).to_a, graph.call(x).to_a
    assert_equal [3, 5, 7], M.grad(->(a) { graph.call(a).sum }).call(x).to_a
    assert_equal eager.call(x).to_a, M.vmap(graph).call(x).to_a
    assert_equal MLX::ONNX.export_graph_ir(eager, x), MLX::ONNX.export_graph_ir(->(a) { graph.call(a) }, x)
    assert_equal eager.call(x).to_a, graph.call(x).to_a
  end

  def test_mode_key_respects_compilation_and_plain_arrays
    x = M.array(2)
    key = M.compile_key(x)
    assert_kind_of Integer, key
    assert_equal key, M.compile_key(M.array(3.5))
    assert_nil M.compile_key(2)
    assert_nil M.compile_key(Class.new(M::Array).new([1]))
    calls = 0
    graph = F.compile_graph(->(v) { calls += 1; v * 2 })
    2.times { assert_equal 4, graph.call(x).item }
    assert_equal 1, calls
    M.disable_compile
    begin
      assert_nil M.compile_key(x)
      2.times { assert_equal 4, graph.call(x).item }
      assert_equal 3, calls
    ensure
      M.enable_compile
    end
    refute_equal key, M.compile_key(x)
    2.times { assert_equal 4, graph.call(x).item }
    assert_equal 4, calls
  end

  def test_bad_traces_do_not_poison_the_next_capture
    x = M.array([3.0, 4.0])
    assert_raises(TypeError) { F.compile_graph(nil) }
    bad = [
      ->(a) { [a, nil] },
      ->(a) { a + x },
      ->(a) { a + a.sum.item },
      ->(a) { a[0] = -1; a },
      ->(a) { a + M::Random.normal(shape: a.shape, key: M::Random.key(42)) },
      ->(_) { raise "failure" }
    ]
    [false, true].each do |fuse|
      bad.each do |fn|
        assert_raises(RuntimeError) { F.compile_graph(fn, fuse: fuse).call(x) }
        assert_kind_of Integer, M.compile_key(x)
      end
    end
    assert_equal [3, 4], x.to_a
    calls = 0
    graph = F.compile_graph(lambda do |a|
      calls += 1
      raise "retry" if calls == 1

      a + 1
    end)
    assert_raises(RuntimeError) { graph.call(x) }
    2.times { assert_equal [4, 5], graph.call(x).to_a }
    assert_equal 2, calls
  end

  def test_custom_transforms_are_not_reused_as_stateless_primitives
    custom = M.custom_function { |x| M.square(x) }
    custom.vjp { |primals, _, _| [M.ones_like(primals[0]) * 7] }
    x = M.array([1.0, 2.0])
    [false, true].each do |fuse|
      graph = F.compile_graph(custom, fuse: fuse)
      error = assert_raises(RuntimeError) { graph.call(x) }
      assert_match(/CustomTransforms/, error.message)
      assert_equal [7.0, 7.0], M.grad(->(a) { graph.call(a).sum }).call(x).to_a
    end
  end

  def test_recording_in_another_thread_does_not_disable_compilation
    started = Queue.new
    resume = Queue.new
    graph = F.compile_graph(lambda do |a|
      started << M.compile_key(a)
      resume.pop
      a + 2
    end)
    worker = Thread.new do
      M.stream(M.cpu) { graph.call(M.array(3)).item }
    ensure
      M.clear_streams
    end
    begin
      assert_nil started.pop
      assert_kind_of Integer, M.compile_key(M.array(1))
      assert_equal 4, F.compile_graph(->(x) { x + 1 }).call(M.array(3)).item
    ensure
      resume << true
    end
    assert_equal 5, worker.value
  end

  def test_only_output_buffers_survive_repeated_evaluation
    # Use an isolated allocator. Disable Ruby GC only in this subprocess to
    # prove intermediate storage is released by MLX as evaluation finishes.
    env = { "DEVICE" => "cpu", "MLX_DEFAULT_DEVICE" => "cpu" }
    out, err, status = Open3.capture3(env, RbConfig.ruby, "-I#{RUBY_ROOT}/lib", "-e", <<~'RUBY')
      require "mlx"
      require "json"
      mx = MLX::Core
      mx.enable_compile
      input = mx.ones([65_536])
      offset = mx.arange(input.size, dtype: mx.float32).reshape(input.shape) * 0.25
      graph = mx::Fast.compile_graph(->(x) { mx.sin(x + offset).sum })
      expected = mx.sin(input + offset).sum.item
      first = graph.call(input).item
      mx.synchronize
      GC.start
      GC.disable
      before = mx.get_active_memory
      last = nil
      16.times do
        last = graph.call(input)
        mx.eval(last)
      end
      mx.synchronize
      after = mx.get_active_memory
      GC.enable

      # Each signature records its own large, non-leaf constant. Keeping
      # all signatures would retain 3 MiB after these twelve calls.
      changing = mx::Fast.compile_graph(lambda do |x|
        fixed = mx.cos(mx.arange(65_536, dtype: mx.float32))
        (fixed * x.sum).sum
      end)
      GC.start
      base = mx.get_active_memory
      1.upto(12) { |n| mx.eval(changing.call(mx.ones([n]))) }
      mx.synchronize
      GC.start
      growth = mx.get_active_memory - base
      puts JSON.generate([before, after, expected, first, last.item, growth])
      mx.eval(changing.call(mx.ones([12])))
    RUBY
    assert status.success?, err
    before, after, expected, first, last, growth = JSON.parse(out)
    assert_equal expected, first
    assert_equal expected, last
    assert_operator after - before, :<, 4096
    assert_operator growth, :<, 1_048_576
  end

  def test_input_independent_lazy_constants_and_replacement_signatures
    factor = M.array([1.0, 2.0, 3.0])
    bias = M.square(factor) + 1
    graph = F.compile_graph(->(x) { x + bias })
    one = graph.call(M.zeros([1, 3]))
    two = graph.call(M.ones([2, 3]))
    three = graph.call(M.full([3, 3], 2.0))
    GC.start
    assert_equal [[2, 5, 10]], one.to_a
    assert_equal [[3, 6, 11]] * 2, two.to_a
    assert_equal [[4, 7, 12]] * 3, three.to_a
    assert_equal [1, 2, 3], factor.to_a
    assert_equal [2, 5, 10], bias.to_a
  end
end
