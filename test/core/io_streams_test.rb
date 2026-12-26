# frozen_string_literal: true

require "pathname"
require "stringio"
require "tempfile"
require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class IOStreamsTest < Minitest::Test
  M = MLX::Core

  def setup
    @x = M.array([[true, false], [false, true]])
  end

  def test_save_and_load_from_current_io_position
    buffer = StringIO.new(+"header".b)
    buffer.seek(6)
    assert_nil M.save(buffer, @x)
    assert_operator buffer.pos, :>, 6
    buffer.seek(6)
    value = M.load(buffer, format: :npy, stream: M.cpu)
    refute buffer.closed?
    buffer.close
    assert_same_array @x, value
  end

  def test_load_named_io_and_pathname
    Tempfile.create(["array", ".npy"], binmode: true) do |file|
      M.save(file, @x)
      file.rewind
      assert_same_array @x, M.load(file)
      refute file.closed?
      path = Pathname.new(file.path)
      M.save(path, M.arange(4))
      assert_same_array M.arange(4), M.load(path)
    end
  end

  def test_safetensors_metadata_survives_io_close
    buffer = StringIO.new(+"".b)
    metadata = { "version" => "0.33" }
    assert_nil M.save_safetensors(buffer, { "mask" => @x }, metadata: metadata)
    buffer.rewind
    values, info = M.load(buffer, format: "safetensors", return_metadata: true)
    buffer.close
    assert_equal metadata, info
    assert_same_array @x, values.fetch("mask")
  end

  def test_npz_retains_dtype_and_arbitrary_archive_keys
    %i[savez savez_compressed].each do |save|
      buffer = StringIO.new(+"".b)
      names = { "layer/weight" => M.arange(3), "β.npy" => M.ones([2], dtype: M.float16) }
      assert_nil M.public_send(save, buffer, @x, **names)
      buffer.rewind
      values = M.load(buffer, format: "npz")
      buffer.close
      assert_same_array @x, values.fetch("arr_0")
      names.each { |name, expected| assert_same_array expected, values.fetch(name) }
    end
  end

  def test_format_errors_do_not_consume_io
    file = StringIO.new("content")
    assert_raises(ArgumentError) { M.load(file) }
    assert_raises(ArgumentError) { M.load(file, format: "not-a-format") }
    assert_raises(ArgumentError) { M.load(file, format: "npy", return_metadata: true) }
    assert_raises(ArgumentError) { M.load(file, format: "npz", return_metadata: true) }
    assert_equal 0, file.pos
  end

  private

  def assert_same_array(expected, actual)
    assert_equal expected.dtype, actual.dtype
    assert_equal expected.shape, actual.shape
    assert_equal expected.to_a, actual.to_a
  end
end
