# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class KernelsAndIOTest < Minitest::Test
  M = MLX::Core

  def setup
    TestSupport.build_native_extension!
    @x = M.arange(4, dtype: M.float32)
  end

  def test_gated_delta_state_and_windowed_attention
    q = M.ones([1, 2, 1, 2])
    gates = M.ones([1, 2, 1])
    y, states = M::Fast.gated_delta_update(q, q, q, gates, gates, state_at: 1)
    assert_equal [2, 2, 0, 0], y.to_a.flatten
    assert_equal [2, 1, 1, 2, 2], states.shape
    assert_equal [1, 1, 1, 1, 0, 0, 0, 0], states.to_a.flatten
    _, every = M::Fast.gated_delta_update(q, q, q, gates, gates, intermediate_states: true)
    assert_equal states.to_a, every.to_a

    q = M.ones([1, 1, 3, 2])
    v = M.arange(6, dtype: M.float32).reshape(1, 1, 3, 2)
    out = M::Fast.scaled_dot_product_attention(q, q, v, scale: 1.0, mask: "causal", window_size: 2)
    assert_equal [0, 1, 1, 2, 3, 4], out.to_a.flatten
  end

  def test_nvfp4_global_scales
    x = M.ones([1, 32])
    w = M.ones([4, 32])
    scale = M.array(1.0)
    packed, scales = M.quantize(w, mode: "nvfp4", global_scale: scale)
    assert_equal [4, 4], packed.shape
    assert_equal [4, 2], scales.shape
    assert_equal w.to_a, M.dequantize(packed, scales, mode: "nvfp4", global_scale: scale).to_a
    expected = [[32, 32, 32, 32]]
    assert_equal expected, M.quantized_matmul(x, packed, scales, mode: "nvfp4", global_scale: scale).to_a
    assert_equal expected, M.qqmm(x, packed, scales, global_scale_x: scale, global_scale_w: scale).to_a
  end

  def test_grouped_and_gathered_products_on_the_selected_backend
    gpu = M.default_device.type == :gpu
    x = M.ones([32, 64], dtype: M.float16)
    w = M.ones([64, 32], dtype: M.float16)
    offsets = M.array([0, 16]).reshape(2, 1, 1)
    grouped = M.grouped_mm(x, M.stack([w, -w]), token_offsets: offsets)
    assert_equal [32, 32], grouped.shape
    if gpu && M::Cuda.is_available && M.device_info.fetch("compute_capability_major") >= 8
      expected = M.concatenate([M.full([16, 32], 64.0), M.full([16, 32], -64.0)])
      assert M.allclose(expected, grouped)
    else
      error = assert_raises(RuntimeError) { M.eval(grouped) }
      assert_match(/grouped_mm|GroupedMM/, error.message)
    end

    x = M.ones([1, 1, 32])
    w = M.ones([32, 32])
    packed, scales = M.quantize(M.stack([w, -w]), mode: "mxfp8")
    out = M.gather_qqmm(x, packed, scales, rhs_indices: M.array([1, 0]), mode: "mxfp8")
    assert_equal [2, 1, 32], out.shape
    if gpu
      assert M.allclose(M.stack([x * -32, x * 32]).reshape(2, 1, 32), out)
    else
      error = assert_raises(RuntimeError) { M.eval(out) }
      assert_match(/GatherQQMM|gather_qqmm/, error.message)
    end
  end

  def test_export_callbacks_retain_typed_constants
    events = []
    M.export_function(events.method(:<<), ->(x) { x + 1.0 }, @x)
    assert_equal %w[inputs keyword_inputs outputs constants], events.first(4).map { |event| event.fetch("type") }
    _, shape, dtype = events.first.fetch("inputs").first
    assert_equal [4], shape
    assert_equal M.float32, dtype
    constant = events[3].fetch("constants").first.last
    assert_instance_of M::Array, constant
    assert_equal 1.0, constant.item
    assert_equal "Add", events.last.fetch("name")
  end

  def test_function_exporter_and_metadata
    Dir.mktmpdir do |dir|
      path = File.join(dir, "function.mlxfn")
      exporter = M.exporter(path, ->(x) { x + 2 }, metadata: "two shapes")
      exporter.call(@x)
      exporter.call(@x.reshape(2, 2))
      exporter.close
      fn, metadata = M.import_function(path, return_metadata: true)
      assert_equal "two shapes", metadata
      assert_equal [2, 3, 4, 5], fn.call(@x).to_a
      assert_equal [[2, 3], [4, 5]], fn.call(@x.reshape(2, 2)).to_a
    end
  end

  def test_gguf_with_metadata
    skip "Built without GGUF" if ENV["MLX_BUILD_GGUF"] == "OFF"

    Dir.mktmpdir do |dir|
      path = File.join(dir, "model.gguf")
      M.save_gguf(path, { "weight" => @x }, metadata: { "model" => "tiny" })
      values, metadata = M.load(path, return_metadata: true)
      assert_equal @x.to_a, values.fetch("weight").to_a
      assert_equal "tiny", metadata.fetch("model")
    end
  end

  def test_shared_buffers_are_counted_once
    view = @x[0...1]
    other = M.array([2, 3])
    assert_raises(RuntimeError) { M.get_array_buffer_size(lazy: @x + 1) }
    M.eval(@x, view)
    # An allocator may return a larger block than the logical array size.
    allocated = M.get_array_buffer_size(@x)
    assert_operator allocated, :>=, @x.nbytes
    assert_operator view.nbytes, :<, @x.nbytes
    assert_equal allocated, M.get_array_buffer_size(view)
    assert_equal allocated, M.get_array_buffer_size(@x, { tensors: [@x, nil, view] })
    assert_equal allocated + M.get_array_buffer_size(other), M.get_array_buffer_size(@x, other)
    assert_equal 0, M.get_array_buffer_size
    assert_equal 0, M.get_array_buffer_size(M.array([]))
  end
end
