# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class NativeMemoryTest < Minitest::Test
  M = MLX::Core
  BYTES = 2**20

  def test_only_materialized_owned_storage_is_accounted_once
    results = cpu_memory_checks(<<~'RUBY')
      x = tensor
      y = tensor.freeze
      small = M.arange(1024)
      broadcast = M.broadcast_to(M.array(3), [N])
      parent = tensor
      view = parent.reshape(256, 1024)
      other = M.arange(N * 2)
      slice = other[8...(N + 8)]
      objects = [x, y, small, broadcast, parent, view, other, slice]
      results = [usage(*objects)]
      M.eval([x, x, {frozen: y}], small, broadcast, parent, view, other, slice)
      results << usage(*objects)
      M.eval(x, y, x)
      results << usage(*objects)
      copy = x.dup
      M.eval(copy, x)
      results << usage(x, copy)
      x.send(:replace_array, x)
      results << usage(x)
      puts JSON.generate(results)
    RUBY
    assert_equal [0] * 8, results[0]
    assert_equal [BYTES, BYTES, 0, 0, 0, 0, 0, 0], results[1]
    assert_equal results[1], results[2]
    assert_equal [BYTES, 0], results[3]
    assert_equal [BYTES], results[4]
  end

  def test_replacement_keeps_old_views_and_balances_storage_when_donated
    results = cpu_memory_checks(<<~'RUBY')
      x = tensor
      M.eval(x)
      old = x[0...4]
      M.eval(old)
      results = [usage(x, old)]
      x[0...1] = M.array([27])
      results << usage(x, old)
      M.eval(x)
      results << usage(x, old)
      4.times do |i|
        x[1...2] = M.array([30 + i])
        M.eval(x)
      end
      results << usage(x)
      results << [x[0...4].to_a, old.to_a]
      x.send(:replace_array, M.array([2]))
      results << usage(x)
      puts JSON.generate(results)
    RUBY
    assert_equal [BYTES, 0], results[0]
    assert_equal [0, 0], results[1]
    assert_equal [BYTES, 0], results[2]
    assert_equal [BYTES], results[3]
    assert_equal [[27, 33, 2, 3], [0, 1, 2, 3]], results[4]
    assert_equal [0], results[5]
  end

  def test_temporary_tree_owners_survive_collection_and_threaded_eval
    result = cpu_memory_checks(<<~'RUBY')
      # Drop the earlier tensor's only Ruby container before eval releases the GVL.
      trigger = Struct.new(:items) do
        def deconstruct
          items.clear
          GC.start
          GC.compact
          []
        end
      end
      x = tensor
      M.async_eval(x)
      before = usage(x)
      M.eval(x)
      after = usage(x)
      thread = Thread.new do
        M.set_default_device(M.cpu)
        items = [tensor]
        surviving = tensor
        M.eval(items, trigger.new(items), surviving)
        [usage(surviving), surviving[-1].item]
      end
      values = thread.value
      begin
        GC.stress = true
        M.eval(x, [tensor])
      ensure
        GC.stress = false
      end
      puts JSON.generate([before, after, values, x[-1].item])
    RUBY
    assert_equal [[0], [BYTES], [[BYTES], 2**18 - 1], 2**18 - 1], result
  end

  def test_compiled_graph_outputs_and_gradients_preserve_retained_values
    x = M.ones([BYTES / 4], M.float32)
    f = M::Fast.compile_graph(->(a) { a * a + a })
    first = f.call(x)
    M.eval(first)
    other = f.call(x + 1)
    grad = M.grad(->(a) { f.call(a).sum }).call(x)
    M.eval(other, grad)
    GC.start
    assert_equal 2.0, first[0].item
    assert_equal 6.0, other[-1].item
    assert_equal 3.0, grad[0].item
  end

  def test_compaction_preserves_ruby_callbacks_for_new_traces
    results = cpu_memory_checks(<<~'RUBY')
      require "tmpdir"
      def increment(x) = x + 1
      M.enable_compile
      Dir.mktmpdir do |dir|
        file = File.join(dir, "trace.mlxfn")
        exporter = M.exporter(file, ->(x) { x + 3 })
        compiled = M.native_compile(method(:increment))
        graph = M::Fast.compile_graph(->(x) { x + 2 })
        grad = M.native_grad(->(x) { M.square(x).sum })
        x = M.array([1.0, 2.0])
        exporter.call(x)
        M.eval(compiled.call(x), graph.call(x), grad.call(x))
        GC.verify_compaction_references(double_heap: true)
        # A new rank forces the compiler to invoke its retained callable.
        x = x.reshape(1, 2)
        exporter.call(x)
        exporter.close
        imported = M.import_function(file)
        puts JSON.generate([compiled, graph, grad, imported].map { |fn| fn.call(x).to_a })
      end
    RUBY
    assert_equal [[[2, 3]], [[3, 4]], [[2, 4]], [[4, 5]]], results
  end

  def test_tree_conversion_releases_tensors_on_ruby_exceptions_and_throws
    growth = cpu_memory_checks(<<~'RUBY')
      failure = Struct.new(:error) do
        def deconstruct
          throw :cancel, :cancelled if error.nil?
          raise error
        end
      end
      reason = ArgumentError.new("invalid tree")
      check = lambda do |operation, error|
        x = tensor
        M.eval(x)
        M.public_send(operation, x, { nested: [failure.new(error)] })
        raise "missing tree error"
      rescue ArgumentError => exception
        raise unless exception.equal?(error)
      end
      M.synchronize
      GC.start
      before = M.get_active_memory
      [:eval, :async_eval, :get_array_buffer_size].each do |operation|
        4.times do
          check.call(operation, reason)
          raise "lost throw" unless catch(:cancel) { check.call(operation, nil) } == :cancelled
        end
      end
      M.synchronize
      GC.start
      puts JSON.generate(M.get_active_memory - before)
    RUBY
    assert_operator growth, :<, 2 * BYTES
  end

  private

  # Keep ownership checks independent of other test buffers and device queues.
  def cpu_memory_checks(source)
    prelude = <<~'RUBY'
      require "json"
      require "objspace"
      require "mlx"

      M = MLX::Core
      M.set_default_device(M.cpu)
      N = 2**18
      BASE = ObjectSpace.memsize_of(M.array(0))
      def tensor = M.arange(N, dtype: M.int32)
      def usage(*arrays) = arrays.map { |a| ObjectSpace.memsize_of(a) - BASE }
    RUBY
    env = { "DEVICE" => "cpu", "MLX_DEFAULT_DEVICE" => "cpu" }
    out, err, status = Open3.capture3(env, RbConfig.ruby, "-I#{RUBY_ROOT}/lib", "-e", prelude + source)
    assert status.success?, err
    JSON.parse(out)
  end
end
