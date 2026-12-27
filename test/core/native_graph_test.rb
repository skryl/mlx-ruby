# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class NativeGraphTest < Minitest::Test
  def test_shape_at_reads_one_dimension_like_indexing_the_shape
    x = MLX::Core.zeros([2, 0, 5])
    assert_respond_to x, :shape_at
    assert_equal [2, 0, 5, 2, 0, 5], (-3..2).map { |i| x.shape_at(i) }
    assert_nil x.shape_at(-4)
    assert_nil x.shape_at(3)
    assert_nil MLX::Core.array(1).shape_at(-1)
    assert_raises(TypeError) { x.shape_at("0") }
    assert_raises(ArgumentError) { x.shape_at }
    assert_raises(ArgumentError) { x.shape(0) }
    x.shape.clear
    assert_equal 5, x.shape_at(-1)
    assert_equal 5, x.T.shape_at(0)
  end

  def test_binary_inputs_survive_ruby_conversion_of_the_other_operand
    [false, true].each do |reverse|
      input = MLX::Core.array([1.0, 2.0])
      other = Object.new
      other.define_singleton_method(:__mlx_array__) do
        input[0] = 100
        GC.start
        MLX::Core.array([3.0, 4.0])
      end
      operands = reverse ? [other, input] : [input, other]
      expected = reverse ? [2.0, 2.0] : [-2.0, -2.0]
      assert_equal expected, MLX::Core.subtract(*operands).to_a
      assert_equal [100.0, 2.0], input.to_a
    end
  end

  def test_function_argument_failures_preserve_ruby_exceptions_and_throws
    mx = MLX::Core
    graph = mx.native_compile(->(a, b) { a + b })
    x = mx.ones([2])
    invalid = Object.new
    failure = ArgumentError.new("bad tensor")
    invalid.define_singleton_method(:__mlx_array__) { raise failure }
    assert_same failure, assert_raises(ArgumentError) { graph.call(x, invalid) }
    aborted = Object.new
    aborted.define_singleton_method(:__mlx_array__) { throw :cancelled, 42 }
    assert_equal 42, catch(:cancelled) { graph.call(x, aborted) }
    assert_equal [2, 2], graph.call(x, x).to_a
  end

  def test_failed_conversions_release_previous_positional_and_keyword_tensors
    env = { "DEVICE" => "cpu", "MLX_DEFAULT_DEVICE" => "cpu" }
    out, err, status = Open3.capture3(env, RbConfig.ruby, "-I#{RUBY_ROOT}/lib", "-e", <<~'RUBY')
      require "mlx"
      require "tmpdir"
      mx = MLX::Core
      graph = mx.native_compile(->(a, b) { a + b })
      invalid = Object.new
      invalid.define_singleton_method(:__mlx_array__) { raise ArgumentError, "bad tensor" }
      Dir.mktmpdir do |dir|
        path = File.join(dir, "fn.mlxfn")
        sample = mx.ones([2])
        mx.export_function(path, ->(a, b:, c:) { a + b + c }, sample, b: sample, c: sample)
        imported = mx.import_function(path)
        attempt = lambda do |i|
          large = mx.ones([65_536])
          mx.eval(large)
          if i.even?
            graph.call(large, invalid)
          else
            imported.call(sample, b: large, c: invalid)
          end
          raise "expected a conversion error"
        rescue ArgumentError, TypeError
          nil
        end
        GC.start
        before = mx.get_active_memory
        12.times { |i| attempt.call(i) }
        mx.synchronize
        GC.start
        puts mx.get_active_memory - before
      end
    RUBY
    assert status.success?, err
    assert_operator Integer(out), :<, 1_048_576
  end

  def test_native_operators_capture_both_arrays_before_later_assignments
    x = MLX::Core.array([6.0, 10.0])
    y = Class.new(MLX::Core::Array).new([2.0, 5.0])
    results = [x + y, x - y, x * y, x / y]
    x[0] = 1
    y[1] = 2
    GC.start
    assert_equal [[8, 15], [4, 5], [12, 50], [3, 2]], results.map(&:to_a)
    assert_equal [3.0, 12.0], (x + y).to_a
    assert_equal [0.5, 5.0], (x / 2.0).to_a
  end

  def test_static_slices_accept_negative_indices_and_validate_integer_vectors
    x = MLX::Core.arange(12).reshape(3, 4)
    y = MLX::Core.slice(x, [0, -1], [3, -5], [2, -2])
    assert_equal [[3, 1], [11, 9]], y.to_a
    assert_raises(TypeError) { MLX::Core.slice(x, [0, "0"], [3, 4]) }
    assert_raises(TypeError) { x.reshape([1.5, 8]) }
    assert_raises(RangeError) { x.transpose([1 << 65, 0]) }
  end

  def test_building_lazy_views_and_products_needs_no_temporary_device_buffers
    # Allocator counters are process-wide. Exercise both a lone interpreter
    # thread and the path which releases the GVL, outside the test runner.
    env = { "DEVICE" => "cpu", "MLX_DEFAULT_DEVICE" => "cpu" }
    out, err, status = Open3.capture3(env, RbConfig.ruby, "-I#{RUBY_ROOT}/lib", "-e", <<~'RUBY')
      require "mlx"
      require "json"
      mx = MLX::Core
      input = mx.array([[1.0, 2.0], [3.0, 4.0]])
      mx.eval(input)
      mx.synchronize
      measure = lambda do
        GC.start
        mx.reset_peak_memory
        active = mx.get_active_memory
        flat = input.reshape(4)
        sum = mx.add(input, input)
        product = mx.matmul(input, input.T)
        peak = mx.get_peak_memory
        [active, peak, flat.to_a, sum.to_a, product.to_a]
      end
      first = measure.call
      stop = Queue.new
      worker = Thread.new { stop.pop }
      begin
        puts JSON.generate([first, measure.call])
      ensure
        stop << true
        worker.join
      end
    RUBY
    assert status.success?, err
    measurements = JSON.parse(out)
    assert_equal 2, measurements.size
    measurements.each do |active, peak, flat, sum, product|
      assert_operator peak, :<=, active
      assert_equal [1.0, 2.0, 3.0, 4.0], flat
      assert_equal [[2.0, 4.0], [6.0, 8.0]], sum
      assert_equal [[5.0, 11.0], [11.0, 25.0]], product
    end
  end

  def test_explicit_allocation_and_lazy_wrappers_survive_collection
    mx = MLX::Core
    assert_equal 0.0, mx::Array.allocate.item
    input = mx::Array.new([1, 2, 3])
    result = mx.divide(mx.multiply(mx.subtract(input, 1), 4), 2.0)
    input[1] = 12
    GC.start
    assert_equal [0.0, 2.0, 4.0], result.to_a
    assert_equal [1, 12, 3], input.to_a
    assert_raises(RuntimeError) { mx.add(result, mx.ones(4)) }
  end

  def test_rectangular_writes_do_not_hold_a_copy_for_each_update
    # Disable collection only in this child so that an otherwise unreachable
    # Ruby handle cannot hide a retained copy of the old tensor.
    env = { "DEVICE" => "cpu", "MLX_DEFAULT_DEVICE" => "cpu" }
    out, err, status = Open3.capture3(env, RbConfig.ruby, "-I#{RUBY_ROOT}/lib", "-e", <<~'RUBY')
      require "mlx"
      require "json"
      mx = MLX::Core
      x = mx.arange(4096, dtype: mx.float32).reshape(1, 2, 128, 16)
      patch = mx.ones([1, 2, 1, 16])
      mx.eval(x, patch)
      mx.synchronize
      GC.start
      GC.disable
      before = mx.get_active_memory
      8.times do |i|
        x[:all, :all, i...(i + 1), :all] = patch
        mx.eval(x)
      end
      mx.synchronize
      growth = mx.get_active_memory - before
      puts JSON.generate([growth, x.nbytes, x[:all, :all, 0...8, :all].sum.item])
    RUBY
    assert status.success?, err
    growth, size, sum = JSON.parse(out)
    assert_operator growth, :<=, size
    assert_equal 256.0, sum
  end
end
