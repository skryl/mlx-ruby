# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class ArrayProtocolTest < Minitest::Test
  M = MLX::Core

  def setup
    TestSupport.build_native_extension!
    @x = M::Array.new([1, 2, 3], dtype: M.int32)
  end

  def test_tracer_identifies_inputs_during_transforms_without_evaluating_them
    x = M.array([2.0, 3.0])
    refute x.tracer?
    refute (x + x).tracer?
    square = lambda do |a|
      assert a.tracer?
      result = a * a
      assert result.tracer?
      result
    end
    assert_equal [4, 6], M.grad(->(a) { square.call(a).sum }).call(x).to_a
    assert_equal [4, 9], M.vmap(square).call(x).to_a
    assert_equal MLX::ONNX.export_graph_ir(->(a) { a * a }, x), MLX::ONNX.export_graph_ir(square, x)
    events = []
    M.export_function(events.method(:<<), square, x)
    refute_empty events
    refute x.tracer?
  end

  def test_integer_division_at_zero_and_signed_limits
    [8, 16, 32, 64].each do |bits|
      [true, false].each do |signed|
        type = M.public_send("#{signed ? 'int' : 'uint'}#{bits}")
        min = signed ? -(1 << (bits - 1)) : 0
        max = signed ? -min - 1 : (1 << bits) - 1
        x = M.array([max, 7, 9, min, min] * 5, type)
        y = M.array([3, 2, 0, signed ? -1 : 1, 0] * 5, type)
        quotient = [max / 3, 3, 0, min, 0] * 5
        remainder = [max % 3, 1, 9, 0, min] * 5
        assert_equal quotient, M.floor_divide(x, y).to_a
        assert_equal remainder, M.remainder(x, y).to_a
        assert_equal [quotient, remainder], M.divmod(x, y).map(&:to_a)
      end
    end
  end

  def test_scalar_promotion_and_operators
    assert_equal [0.5, 1.0, 1.5], (0.5 * @x).to_a
    assert_equal M.float16, (1.5 + M.ones(2, M.float16)).dtype
    assert_equal [1, 4, 9], (@x**2).to_a
    assert_equal [2, 4, 8], (2**@x).to_a
    assert_equal [1, 0, 1], (@x % 2).to_a
    assert_equal [1, 0, 1], (@x & 1).to_a
    assert_equal [3, 2, 3], (@x | 2).to_a
    assert_equal [0, 3, 2], (@x ^ 1).to_a
    assert_equal [2, 4, 6], (@x << 1).to_a
    assert_equal [0, 1, 1], (@x >> 1).to_a
    assert_equal [-2, -3, -4], (~@x).to_a
  end

  def test_scalar_conversion_and_iteration
    refute M.array(0).__bool__
    refute M.array(false).__bool__
    assert M.array(-1).__bool__
    assert_equal 2.0, Float(@x[1])
    assert_equal 3, @x.length
    assert_equal [1, 2, 3], @x.each.map(&:item)
    assert_raises(ArgumentError) { @x.__bool__ }
    assert_raises(TypeError) { M.array(1).length }
  end

  def test_integer_overflow_is_checked_on_both_sides
    [[M.int8, 128], [M.uint8, -1], [M.int32, 2**32 + 5]].each do |type, value|
      x = M.array(1, type)
      assert_raises(RuntimeError) { x + value }
      assert_raises(RuntimeError) { value + x }
      assert_raises(RuntimeError) { value < x }
      assert_raises(RuntimeError) { M.add(value, x) }
    end

    # A Python integer combined with a boolean promotes to int32.
    flag = M.array(true)
    large = 2**32 + 5
    [flag + large, large + flag, M.add(large, flag)].each do |result|
      assert_equal M.int32, result.dtype
      assert_equal 6, result.item
    end
  end

  def test_copy_and_conversion
    dup = @x.dup
    assert_equal @x.to_a, dup.to_a
    dup[0] = 10
    assert_equal [1, 2, 3], @x.to_a
    assert_equal [10, 2, 3], dup.to_a
    assert_same @x, @x.__array__(copy: false)
    refute_same @x, @x.__array__(copy: true)
    assert_equal M.float32, @x.__array__(dtype: M.float32).dtype
    assert_raises(ArgumentError) { @x.__array__(M.float32, copy: false) }

    source = Object.new
    array = @x
    source.define_singleton_method(:__mlx_array__) { array }
    assert_equal array.to_a, M.array(M::ArrayLike.new(source)).to_a
    assert_equal array.to_a, M.array(source).to_a
  end

  def test_dlpack_options_and_import
    capsule = @x.__dlpack__(stream: 0, max_version: [1, 0], dl_device: [1, 0], copy: true)
    assert_equal [1, 0], capsule.device
    assert_equal 0, capsule.stream
    refute_same @x, M.from_dlpack(capsule)
    assert_equal @x.to_a, M.array(capsule).to_a
    producer = Object.new
    producer.define_singleton_method(:__dlpack__) { capsule }
    assert_equal @x.to_a, M.array(producer).to_a
    assert_same capsule.array, M.asarray(producer, copy: false)
    assert_raises(ArgumentError) { @x.__dlpack__(dl_device: [2, 0]) }
  end

  def test_dlpack_retains_the_exported_descriptor_after_assignment
    capsule = @x.__dlpack__
    assert_same @x, M.from_dlpack(capsule)
    @x[1] = 99
    assert_equal [1, 99, 3], @x.to_a
    assert_equal [1, 2, 3], M.from_dlpack(capsule).to_a
    M.from_dlpack(capsule)[0] = 20
    assert_equal [1, 2, 3], M.from_dlpack(capsule).to_a
  end

  def test_constructing_from_arrays_preserves_type_promotion_and_graphs
    types = %i[bool_ uint8 uint16 uint32 uint64 int8 int16 int32 int64 float16 bfloat16 float32 complex64]
    types.permutation(2).each do |left, right|
      a = M.array([1], M.public_send(left))
      b = M.array([2], M.public_send(right))
      combined = M.array([a, b])
      expected = M.stack([a, b])
      assert_equal expected.dtype, combined.dtype
      assert_equal expected.to_a, combined.to_a
    end

    a = M.array([1.0])
    a.define_singleton_method(:to_a) { raise "array inputs must stay in the graph" }
    result = M.array([[a, [2]], [[3.0], M.array([4])]], M.float16)
    assert_equal M.float16, result.dtype
    assert_equal [[[1.0], [2.0]], [[3.0], [4.0]]], result.to_a
    assert_equal [1, 2], M.array([M.array(1), 2]).to_a
    assert_raises(RuntimeError) { M.array([a, 1]) }
    assert_raises(RuntimeError) { M.array([1, a]) }
    grad = M.grad(->(x) { M.array([x, M.array([2.0]), x * 2]).sum })
    assert_equal [3.0], grad.call(a).to_a
  end

  def test_import_binary_strings_and_buffer_slices
    bytes = [0, 127, 128, 255].pack("C*")
    array = M.array(bytes)
    assert_equal M.uint8, array.dtype
    assert_equal [0, 127, 128, 255], array.to_a
    assert_equal [], M.array("".b).to_a
    assert_raises(ArgumentError) { M.asarray(bytes, copy: false) }

    buffer = IO::Buffer.new(bytes.bytesize)
    buffer.set_string(bytes)
    slice = buffer.slice(1, 2)
    assert_equal [127, 128], M::Array.new(slice).to_a
    assert_equal [127.0, 128.0], M.asarray(slice, dtype: M.float32).to_a
    assert_raises(ArgumentError) { M.asarray(slice, copy: false) }
    owned = M.asarray(buffer, copy: true)
    buffer.set_string("data")
    buffer.free
    assert_equal [0, 127, 128, 255], owned.to_a
    assert_raises(IO::Buffer::InvalidatedError) { M.asarray(slice) }
  end

  def test_reimported_buffer_retains_storage_after_release
    source = M.arange(8)[2..5]
    shared, copied = source.to_buffer(writable: true) do |buffer|
      assert_raises(ArgumentError) { M.asarray(buffer, dtype: M.int32, copy: false) }
      bytes = M.asarray(buffer, copy: false)
      copy = M.asarray(buffer, copy: true)
      assert_equal source.nbytes, bytes.size
      assert_equal M.get_array_buffer_size(source), M.get_array_buffer_size(source, bytes)
      buffer.set_string([99].pack("l"), 0)
      [bytes, copy]
    end
    source[1] = 0
    GC.start
    GC.compact
    assert_equal [99, 3, 4, 5], M.view(shared, M.int32).to_a
    assert_equal [2, 3, 4, 5], M.view(copied, M.int32).to_a
    assert_equal [], M.zeros([2, 0]).to_buffer { |buffer| M.asarray(buffer, copy: false).to_a }
  end

  def test_page_aligned_buffer_and_pending_work_on_stream_cleanup
    buffer = IO::Buffer.new(IO::Buffer::PAGE_SIZE * 2, IO::Buffer::MAPPED)
    buffer.set_string([1, 2, 3].pack("C*"))
    if M::Metal.is_available
      shared = M.asarray(buffer, copy: false)
      assert buffer.locked?
      assert_raises(IO::Buffer::LockedError) { buffer.free }
    else
      assert_raises(ArgumentError) { M.asarray(buffer, copy: false) }
      shared = M.asarray(buffer)
    end
    GC.compact
    assert_equal [1, 2, 3], shared[0...3].to_a
    Thread.new do
      result = M.stream(M.cpu) { shared + 1 }
      M.async_eval(result)
      M.clear_streams
    end.value
    assert_equal [1, 2, 3], buffer.get_string(0, 3).bytes
  end

  def test_buffer_retains_the_original_view_and_releases_slices
    x = M.arange(6).reshape(2, 3).T
    buffer = x.__buffer__
    assert_kind_of IO::Buffer, buffer
    assert buffer.external?
    assert buffer.locked?
    assert buffer.readonly?
    assert_equal x.nbytes, buffer.size
    assert_raises(IO::Buffer::LockedError) { buffer.transfer }
    slice = buffer.slice(4, 8)
    x[0] = [8, 9]
    GC.start
    GC.compact
    assert_equal [0, 3, 1, 4, 2, 5], buffer.get_string.unpack("l*")
    assert_equal [3, 1], slice.get_string.unpack("l*")
    assert_raises(ArgumentError) { @x.__release_buffer__(buffer) }
    x.__release_buffer__(buffer)
    assert buffer.null?
    refute slice.valid?
    assert_raises(IO::Buffer::InvalidatedError) { slice.get_string }
    assert_equal 0, M.zeros([2, 0]).to_buffer(&:size)
  end

  def test_release_keeps_borrowed_memory_valid_during_nested_locks
    buffer = @x.__buffer__
    if defined?(IO::Buffer::Storage)
      assert_instance_of IO::Buffer::Storage, buffer
      buffer.slice(0, 4).locked do
        assert_raises(IO::Buffer::LockedError) { @x.__release_buffer__(buffer) }
        assert_equal [1, 2, 3], buffer.get_string.unpack("l*")
      end
      assert buffer.locked?
    end
    buffer.freeze
    @x.__release_buffer__(buffer)
    assert buffer.null?
    assert_raises(ArgumentError) { @x.__release_buffer__(buffer) }
  end

  def test_scoped_writable_buffer_uses_copy_on_write
    old = @x + 1
    access = nil
    assert_raises(ArgumentError) do
      @x.to_buffer(writable: true) do |buffer|
        access = buffer
        refute buffer.readonly?
        buffer.set_string([42].pack("l"), 0)
        raise ArgumentError, "end scope"
      end
    end
    assert access.null?
    assert_equal [42, 2, 3], @x.to_a
    assert_equal [2, 3, 4], old.to_a
    assert_raises(FrozenError) { @x.freeze.to_buffer(writable: true) }
  end

  def test_marshal_preserves_bytes_dtype_and_shape
    M.stream(M.cpu) do
      %i[bool_ uint8 uint16 uint32 uint64 int8 int16 int32 int64 float16 bfloat16 float32 float64 complex64].each do |name|
        a = M.array([[1, 2, 3], [4, 5, 6]], M.public_send(name))
        [a, a.T, a[:all, 1..], a[0, 0], a[0...0]].each do |x|
          restored = Marshal.load(Marshal.dump(x))
          assert_instance_of M::Array, restored
          assert_equal x.shape, restored.shape
          assert_equal x.dtype, restored.dtype
          assert_equal x.__bytes__, restored.__bytes__
        end
      end
    end
    x = M.array([1.0, -0.0, Float::NAN, Float::INFINITY, -Float::INFINITY])
    assert_equal x.__bytes__, Marshal.load(Marshal.dump(x)).__bytes__
    [M.array(false), M.zeros([0, 1, 2]), M.zeros([2, 0, 4]), M.array(Complex(1, 2))].each do |a|
      restored = a.__setstate__(a.__getstate__)
      assert_equal a.to_a, restored.to_a
      assert_equal a.shape, restored.shape
    end
  end

  def test_marshal_validates_shape_dtype_and_byte_count_before_replacing_an_array
    assert_raises(ArgumentError) { @x.marshal_load([]) }
    assert_raises(ArgumentError) { @x.marshal_load([[1], :unknown, ""]) }
    assert_raises(RuntimeError) { @x.marshal_load([[3], :int32, "short"]) }
    assert_raises(RuntimeError) { @x.marshal_load([[2**30, 2**30, 2**30], :int32, ""]) }
    assert_equal [1, 2, 3], @x.to_a
  end

  def test_index_conversion_numeric_limits_and_formatting
    assert_equal 2, [3, 2, 1][M.array(1)]
    assert_raises(TypeError) { M.array([1]).__index__ }
    assert_raises(TypeError) { M.array(3.0).__index__ }
    assert_equal 1, M.array(true).__int__
    assert_equal 0.0, M.array(false).__float__
    assert_equal Complex(1), M.array(true).__complex__
    assert_equal M.float32, M.finfo(M.complex64).dtype
    assert_equal 2.0**-23, M.finfo(M.float32).eps
    assert_equal 3.4028234663852886e38, M.finfo(M.float32).max
    assert_raises(ArgumentError) { M.iinfo(M.bool_) }
    assert_equal "array([1, 2, 3], dtype=int32)", @x.__repr__
    assert_equal @x.to_s, @x.__format__
    assert_raises(TypeError) { M.array([1.0]).__format__(".1f") }
    assert_equal "0.4", M.array(0.35487).__format__(".1f")
    assert_equal "3.00", @x[-1].__format__(".2f")
    assert_equal "0.50", M.array(0.5).__format__("%0.2f")
    assert_equal "0003", @x[-1].__format__("0>4d")
    assert_equal "12.5%", M.array(0.125).__format__(".1%")
  end

  def test_dynamic_slicing
    start = M.array([1])
    assert_equal [2, 3], M.slice(@x, start_indices: start, axes: [0], slice_size: [2]).to_a
    result = M.slice_update(@x, M.array([8]), start_indices: start, axes: [0], stream: M.cpu)
    assert_equal [1, 8, 3], result.to_a
    assert_equal [1, 3], M.slice(@x, [0], [3], [2]).to_a
  end
end
