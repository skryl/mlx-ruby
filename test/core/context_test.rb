# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class ContextTest < Minitest::Test
  M = MLX::Core

  def test_nested_stream_context_and_restore_after_error
    before = M.default_device
    initial = M.default_stream(before)
    target = M.new_stream(M.cpu)
    context = M::StreamContext.new(s: target)
    assert_raises(RuntimeError) do
      context.with do
        assert_equal target, M.default_stream(M.cpu)
        context.__enter__
        context.__exit__
        assert_equal target, M.default_stream(M.cpu)
        assert_instance_of ThreadError, exit_from_another_thread(context)
        raise "abort"
      end
    end
    assert_equal before, M.default_device
    assert_equal initial, M.default_stream(before)
    assert_equal :cpu, M::Device.new(type: :cpu, index: 0).type
    assert_equal :value, { before => :value }.fetch(M.default_device)
    assert_equal :value, { initial => :value }.fetch(M.default_stream(before))
  end

  def test_device_capabilities_and_explicit_stream
    [M.cpu, M.gpu].each do |device|
      assert_equal device, M::Device.new(device)
      assert_equal M.device_count(device.type), M.device_count(device)
      assert_equal M.is_available(device.type), M.is_available(device)
    end
    stream = M.new_thread_unsafe_stream(device: M.cpu)
    assert_instance_of M::Stream, stream
    assert_equal 3, M.add(1, 2, stream: stream).item
    assert_operator M.get_memory_limit, :>, 0
    assert_instance_of Array, M::Cuda.get_arch_list
    assert_includes [true, false], M::Metal.is_nax_available
    return if M::Metal.is_available

    # A non-Metal build accepts the capture API as a no-op.
    Dir.mktmpdir do |dir|
      path = File.join(dir, "trace.gputrace")
      assert_nil M::Metal.start_capture(path)
      assert_nil M::Metal.stop_capture
      refute File.exist?(path)
    end
  end

  def test_thread_local_stream_resolves_independently_on_each_thread
    stream = M.new_thread_local_stream(M.cpu)
    assert_instance_of M::ThreadLocalStream, stream
    refute_equal stream, M::Stream.new(stream.index, stream.device)
    refute_equal M::Stream.new(stream.index, stream.device), stream
    assert_includes stream.inspect, "ThreadLocalStream"
    current = M.stream(stream) { M.default_stream(M.cpu) }
    other = Thread.new { M.stream(stream) { M.default_stream(M.cpu) } }.value
    refute_equal other, current
    assert_equal current, M.stream(stream) { M.default_stream(M.cpu) }
  end

  def test_concurrent_transforms_share_a_compiled_sampler_without_sharing_keys
    M.stream(M.cpu) do
      x = M.array([1.0, 2.0, 3.0])
      batch = M.broadcast_to(x, [2, 3])
      M.eval(x, batch)
      transforms = [
        [M.grad(->(a) { (a * a).sum }), x, [2.0, 4.0, 6.0]],
        [M.compile(->(a) { a * a + 1 }), x, [2.0, 5.0, 10.0]],
        [M.vmap(->(a) { a * a }), batch, [[1.0, 4.0, 9.0]] * 2]
      ]

      rng = M::Random
      parent_key = rng.state.first
      sample = M.compile(-> { rng.uniform(shape: [4]) }, inputs: rng.state, outputs: rng.state)
      workers = transforms.each_with_index.map do |(fn, input, _), i|
        Thread.new do
          M.stream(M.cpu) do
            rng.seed(100 + i)
            Array.new(12) { [fn.call(input).to_a, sample.call.to_a] }
          end
        ensure
          M.clear_streams
        end
      end

      workers.map(&:value).each_with_index do |results, i|
        key = rng.key(100 + i)
        results.each do |output, draw|
          keys = rng.split(key)
          key = keys[0]
          assert_equal transforms[i].last, output
          assert_equal rng.uniform(shape: [4], key: keys[1]).to_a, draw
        end
      end
      assert_same parent_key, rng.state.first
    end
  end

  def test_manual_and_block_configuration_scopes_are_thread_local
    name = "MLX_RUBY_SCOPE_TEST"
    M::Config.update(name, 2)
    context = M::Config.scoped_update(MLX_RUBY_SCOPE_TEST: 5)
    assert_instance_of M::Config::ScopedUpdate, context
    assert_equal 2, M::Config.get(name: name, default_value: 0)
    context.with do |scope|
      assert_same context, scope
      assert_equal 5, M::Config.get(name)
      M::Config.scoped_update(MLX_RUBY_SCOPE_TEST: 7) do
        assert_equal 7, M::Config.get(name)
        context.__enter__
        assert_equal 5, M::Config.get(name)
        context.__exit__
        assert_equal 7, M::Config.get(name)
      end
      assert_equal 5, M::Config.get(name)
      assert_equal 2, Thread.new { M::Config.get(name) }.value
      assert_instance_of ThreadError, exit_from_another_thread(context)
    end
    assert_equal 2, M::Config.get(name)
  end

  def test_print_options_are_mutable_and_scoped
    saved = M.get_printoptions
    options = M::PrintOptions.new
    assert_equal(-1, options.precision)
    options.precision = 3
    context = M.printoptions(precision: options.precision)
    assert_equal saved, M.get_printoptions
    context.with do
      assert_equal 3, M.get_printoptions.precision
      M.printoptions(precision: 1) do
        assert_equal 1, M.get_printoptions.precision
        context.__enter__
        assert_equal 3, M.get_printoptions.precision
        context.__exit__
        assert_equal 1, M.get_printoptions.precision
        M.set_printoptions(precision: 6)
        assert_equal 6, M.get_printoptions.precision
      end
    end
    assert_equal saved, M.get_printoptions
    assert_equal M.integer, M::DtypeCategory.integer
    assert M.issubdtype(M.float16, M::DtypeCategory.floating)
    assert_kind_of M::DLPackCompatible, M.array(1)
  end

  def test_exporter_block_closes_on_error
    Dir.mktmpdir do |dir|
      path = File.join(dir, "scoped.mlxfn")
      x = M.array([1.0, 2.0])
      assert_raises(ArgumentError) do
        M.exporter(file: path, fun: ->(z) { z.square }, metadata: "scoped export") do |exporter|
          assert_instance_of M::FunctionExporter, exporter
          exporter.call(x)
          raise ArgumentError, "abort"
        end
      end
      fn, metadata = M.import_function(path, return_metadata: true)
      assert_equal "scoped export", metadata
      assert_equal [1.0, 4.0], fn.call(x).to_a
    end
  end

  private

  def exit_from_another_thread(context)
    Thread.new do
      context.exit
    rescue ThreadError => error
      error
    end.value
  end
end
