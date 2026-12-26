# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class QuantizedProductsTest < Minitest::Test
  M = MLX::Core

  def setup
    TestSupport.build_native_extension!
    @x = M.arange(32 * 64, dtype: M.float32).reshape(32, 64).sin
    @w = M.arange(32 * 64, dtype: M.float32).reshape(32, 64).cos
  end

  def test_packed_and_floating_weights_with_independent_activation_formats
    modes = %w[nvfp4 mxfp4 mxfp8]
    modes.product(modes).each do |xmode, wmode|
      sx = xmode == "nvfp4" ? M.array(1.8) : nil
      sw = wmode == "nvfp4" ? M.array(2.3) : nil
      x = round_trip(@x, xmode, sx)
      w = round_trip(@w, wmode, sw)
      packed, scales = M.quantize(@w, mode: wmode, global_scale: sw)
      options = { mode_x: xmode, mode_w: wmode, global_scale_x: sx, global_scale_w: sw }
      expected = M.matmul(x, w.mT)
      result = M.qqmm(x: @x, w: packed, scales: scales, **options)
      assert_equal [32, 32], result.shape
      assert M.allclose(expected, result, atol: 1e-3), options.inspect
      assert M.allclose(expected, M.qqmm(@x, @w, **options), atol: 1e-3), options.inspect
      assert M.allclose(expected, M.qqmm(@x, packed, scales, xmode, wmode, sx, sw, M.cpu), atol: 1e-3)
    end
    vector = M.qqmm(@x[0], @w, mode_x: :mxfp4, mode_w: :mxfp8)
    assert_equal [32], vector.shape
    assert M.allclose(vector, M.qqmm(@x, @w, mode_x: "mxfp4", mode_w: "mxfp8")[0], atol: 1e-3)
  end

  def test_gathered_products_with_scales_per_expert
    ids = M.array([1, 0, 1])
    weights = [@w, -@w]
    factors = M.array([1.75, 2.5])
    parts = weights.each_with_index.map { |w, i| M.quantize(w, mode: "nvfp4", global_scale: factors[i]) }
    packed, scales = parts.transpose.map { |arrays| M.stack(arrays) }
    expanded = weights.each_with_index.map { |w, i| round_trip(w, "nvfp4", factors[i]) }
    x = round_trip(@x, "mxfp8")
    expected = M.gather_mm(x, M.stack(expanded).mT, rhs_indices: ids)
    options = { mode_x: "mxfp8", mode_w: "nvfp4", global_scale_w: factors, rhs_indices: ids }
    y = M.gather_qqmm(@x, packed, scales, **options)
    assert_equal [3, 32, 32], y.shape
    assert M.allclose(expected, y, atol: 1e-3)
    assert M.allclose(expected, M.gather_qqmm(@x, M.stack(weights), **options), atol: 1e-3)
    packed, scales = M.quantize(M.stack(weights), mode: "mxfp4")
    expected = M.gather_mm(x, M.dequantize(packed, scales, mode: "mxfp4", dtype: M.float32).mT, rhs_indices: ids)
    gathered = M.gather_qqmm(@x, packed, scales, nil, ids, "mxfp8", "mxfp4")
    assert M.allclose(expected, gathered, atol: 1e-3)
  end

  def test_weight_and_input_gradients_use_their_respective_formats
    f = ->(x, w) { M.qqmm(x, w, mode_x: "mxfp4", mode_w: "nvfp4") }
    dy = M.ones([32, 32])
    _, (dx, dw) = M.vjp(f, [@x, @w], [dy])
    assert M.allclose(M.qqmm(dy, @w.mT, mode_x: "mxfp4", mode_w: "nvfp4"), dx)
    assert M.allclose(M.qqmm(dy.mT, @x.mT, mode_x: "mxfp4"), dw)
  end

  def test_partial_fp8_tiles_with_transposed_and_gathered_weights
    packed = M.to_fp8(M.ones([130, 132])).view(M.uint32)
    scales = M.array([[1.25, 4.0], [2.0, 10.0]], M.bfloat16)
    x = M.ones([3, 132])
    out = M.quantized_matmul(x, packed, scales: scales, mode: "fp8")
    assert_equal [3, 130], out.shape
    assert_equal [176.0, 296.0], [out[0, 0].item, out[-1, -1].item]
    y = M.ones([1, 130], M.float16)
    out = M.quantized_matmul(y, packed, scales, nil, false, 128, 8, "fp8", stream: M.cpu)
    assert_equal [1, 132], out.shape
    assert_equal M.float16, out.dtype
    assert_equal [164.0, 532.0], [out[0, 0].item, out[-1, -1].item]
    weights = M.stack([packed, packed])
    factors = M.stack([scales, -scales])
    out = M.gather_qmm(x, weights, factors, mode: "fp8", rhs_indices: M.array([1, 0]))
    assert_equal [2, 3, 130], out.shape
    assert_equal [-176.0, 296.0], [out[0, 0, 0].item, out[1, -1, -1].item]
  end

  def test_invalid_formats_and_scale_layouts
    packed, scales = M.quantize(@w, mode: "mxfp4")
    assert_raises(ArgumentError) { M.qqmm(@x, packed, mode_x: "mxfp4") }
    assert_raises(ArgumentError) { M.qqmm(@x, @w, scales, mode_x: "mxfp4") }
    assert_raises(ArgumentError) { M.qqmm(@x, @w, mode_x: "mxfp4", global_scale_x: M.array(1.0)) }
    assert_raises(ArgumentError) { M.qqmm(@x, @w, mode_x: "affine") }
    assert_raises(ArgumentError) { M.qqmm(@x, @w, mode_x: "nvfp4", mode: "mxfp4") }
    assert_raises(ArgumentError) { M.quantized_matmul(@x, packed, scales, mode: "fp8") }
    assert_raises(ArgumentError) { M.quantized_matmul(@x, packed, M.ones([1, 2]), mode: "fp8") }
    assert_raises(ArgumentError) { M.quantized_matmul(@x, packed, M.ones([1, 1]), mode: "fp8", bits: 4) }
  end

  private

  def round_trip(x, mode, scale = nil)
    parts = M.quantize(x, mode: mode, global_scale: scale)
    M.dequantize(*parts, mode: mode, global_scale: scale, dtype: x.dtype)
  end
end
