# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

# Operations added in ml-explore/mlx between v0.33.0 and 9c1911c.
# Keep the installed gem tests independent of an unreleased Python build.
class AdditionalOperationsTest < Minitest::Test
  M = MLX::Core
  L = M::Linalg

  def test_hypot_uses_stable_scaling_and_weak_scalar_promotion
    [M.bfloat16, M.float16, M.float32].each do |dtype|
      x = M.array([[3.0], [-5.0]], dtype)
      y = M.array([[4.0, 12.0]], dtype)
      values = M.hypot(x, y)
      assert_equal [2, 2], values.shape
      assert_equal dtype, values.dtype
      assert_equal dtype, M.hypot(x, 4.0).dtype
      assert_equal 5.0, values[0, 0].item
      assert_equal 13.0, values[1, 1].item
    end
    assert_equal M.float32, M.hypot(3, 4).dtype
    assert_equal M.float64, M.hypot(M.array(3, M.float64), 4, stream: M.cpu).dtype
    assert_raises(ArgumentError) { M.hypot(1i, 3) }

    inf = Float::INFINITY
    nan = Float::NAN
    x = M.array([3e30, -3e-30, inf, nan, -0.0, nan])
    y = M.array([4e30, 4e-30, nan, -inf, -0.0, 1.0])
    r = M.hypot(x, y).to_a
    assert_in_epsilon 5e30, r[0], 1e-5
    assert_in_epsilon 5e-30, r[1], 1e-5
    assert_equal [inf, inf], r[2..3]
    assert_equal inf, 1.0 / r[4]
    assert r[5].nan?
  end

  def test_hypot_gradient_and_compilation
    x = M.array([-3.0, 3.0])
    grad = M.grad(->(a) { M.hypot(a, 4.0).sum }).call(x)
    assert M.allclose(grad, M.array([-0.6, 0.6]))
    both = M.grad(->(a) { M.hypot(a, a).sum }).call(x)
    assert M.allclose(both, M.array([-Math.sqrt(2), Math.sqrt(2)]))
    compiled = M.compile(->(a, b) { M.hypot(a, b) + 1 })
    assert_equal [6.0, 6.0], compiled.call(x, M.array(4.0)).to_a
  end

  def test_isin_preserves_shape_for_scalar_nested_and_empty_inputs
    x = M.arange(6).reshape(2, 3)
    set = M.array([[4], [2], [2]])
    expected = [[false, false, true], [false, true, false]]
    assert_equal expected, M.isin(x, set).to_a
    assert_equal expected, M.logical_not(M.isin(x, set, invert: true)).to_a
    assert M.isin(M.array(2), set).item
    refute M.isin(M.array(Float::NAN), M.array([Float::NAN])).item
    assert_equal [0, 2], M.isin(M.zeros([0, 2]), set).shape
    empty = M.isin(x, M.array([]), invert: true, stream: M.cpu)
    assert_equal M.bool_, empty.dtype
    assert_equal x.shape, empty.shape
    assert empty.all.item
  end

  def test_reduction_dtype_casts_before_accumulation_and_preserves_positional_stream
    x = M.array([[1.75, 2.5], [0.0, 3.75]])
    assert_equal [[3], [3]], M.sum(x, axis: -1, keepdims: true, dtype: M.int32).to_a
    assert_equal [2, 0], x.prod(1, false, M.cpu, dtype: M.int32).to_a
    assert_equal [true, false], x.prod(axis: 1, dtype: M.bool_).to_a
    assert_equal [true, true], x.sum(axis: 1, dtype: M.bool_).to_a
    assert_equal [true, true], M.ones([2, 0]).prod(axis: -1, dtype: M.bool_).to_a
    assert_equal [false, false], M.ones([2, 0]).sum(axis: -1, dtype: M.bool_).to_a
    assert_equal M.float16, x.sum(axis: [], dtype: M.float16).dtype
    narrow = M.array([126, 126], M.int8)
    assert_equal 252, narrow.sum.item
    assert_equal(-4, narrow.sum(dtype: M.int8).item)
    assert_equal M.uint16, x.prod(dtype: M.uint16).dtype
    assert_raises(ArgumentError) { x.sum(0, axis: 1, dtype: M.float32) }
  end

  def test_singular_values_and_rank_for_batches_and_empty_dimensions
    a = M.array([[[1.0, 0], [0, 1e-4]], [[1.0, 0], [0, 1e-4]]])
    assert M.allclose(L.svdvals(a: a), M.array([[1.0, 1e-4], [1.0, 1e-4]]))
    assert_equal [2, 2], L.matrix_rank(a).to_a
    assert_equal [1, 1], L.matrix_rank(a, rtol: 1e-2).to_a
    ranks = L.matrix_rank(a, rtol: M.array([1e-2, 1e-6]), stream: M.cpu)
    assert_equal [1, 2], ranks.to_a
    assert_equal M.int32, ranks.dtype
    assert_equal 1, L.matrix_rank(M.array([[1.0, 2, 3], [2.0, 4, 6]])).item
    assert_equal 0, L.matrix_rank(M.zeros([0, 4])).item
    assert_equal [0, 0], L.matrix_rank(M.zeros([2, 4, 0])).to_a
    assert_equal [0, 2], L.svdvals(M.zeros([0, 2, 3])).shape
    assert_equal M.float32, L.svdvals(M.eye(2).astype(M.complex64), stream: M.cpu).dtype
    assert_raises(ArgumentError) { L.matrix_rank(M.ones([3])) }
    assert_raises(ArgumentError) { L.matrix_rank(M.ones([2, 2], M.int32)) }
  end

  def test_matrix_power_handles_batches_and_negative_powers
    a = M.array([[[1.0, 1], [0, 1]], [[2.0, 0], [0, 1]]])
    assert_equal [[[1, 0], [0, 1]]] * 2, L.matrix_power(a, 0).to_a
    assert_equal [[[1, 7], [0, 1]], [[128, 0], [0, 1]]], L.matrix_power(a, 7).to_a
    assert_equal [[[1, -2], [0, 1]], [[0.25, 0], [0, 1]]], L.matrix_power(a, -2, stream: M.cpu).to_a
    assert_equal M.complex64, L.matrix_power(a.astype(M.complex64), 0).dtype
    assert_raises(TypeError) { L.matrix_power(a, 1.5) }
    assert_raises(ArgumentError) { L.matrix_power(M.ones([2, 3]), 2) }
    assert_raises(ArgumentError) { L.matrix_power(M.ones([2, 2], M.int32), 2) }
    assert_raises(ArgumentError) { L.matrix_power(a.astype(M.float16), -1, stream: M.cpu) }
  end

  def test_integer_and_boolean_max_pooling_use_the_dtype_minimum_at_edges
    pool = MLX::NN::MaxPool1d.new(2, stride: 1, padding: 1)
    [M.int8, M.int16, M.int32, M.int64].each do |type|
      input = M.array([[[-4], [-2]]], type)
      assert_equal [[[-4], [-2], [-2]]], pool.call(input).to_a
    end
    flags = M.array([[[false], [true], [false]]])
    assert_equal [[[false], [true], [true], [false]]], pool.call(flags).to_a
    pool2d = MLX::NN::MaxPool2d.new(2, stride: 1, padding: 1)
    assert_equal [0, 0, 0, 0], pool2d.call(M.zeros([1, 1, 1, 1], M.uint8)).flatten.to_a
  end
end
