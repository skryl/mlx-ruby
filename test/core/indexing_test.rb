# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class MlxIndexingTest < Minitest::Test
  M = MLX::Core

  def setup
    @x = M.arange(12).reshape(3, 4)
  end

  def test_multi_axis_ranges_steps_and_new_axes
    assert_equal [[1, 2], [5, 6]], @x[0..1, 1...3].to_a
    assert_equal [[3, 1], [7, 5], [11, 9]], @x[:all, (3..0).step(-2)].to_a
    assert_equal [[0, 4, 8]], @x[nil, :ellipsis, 0].to_a
    assert_equal [0, 4], @x[0...0].shape
    assert_equal [10, 11], @x[-1, 2..].to_a
    assert_raises(IndexError) { @x[1, 4] }
    assert_raises(IndexError) { @x[:ellipsis, :ellipsis] }
  end

  def test_tensor_indices_are_broadcast_and_keep_their_axes
    indices = M.array([1, 2])
    indices.define_singleton_method(:to_a) { raise "index must stay on the device" }
    assert_equal [[1, 2], [5, 6], [9, 10]], @x[:all, indices].to_a
    assert_equal [4, 9], @x[indices, [0, 1]].to_a
    assert_equal [[1, 2], [9, 10]], @x[[[0], [2]], indices].to_a
    assert_equal [[8, 9, 10, 11], [0, 1, 2, 3]], @x[[-1, 0]].to_a
    x = M.arange(24).reshape(2, 3, 4)
    assert_equal [[1, 5, 9], [14, 18, 22]], x[[0, 1], :all, indices].to_a
  end

  def test_assignment_and_functional_updates
    copy = @x.__setitem__(1, [9, 8, 7, 6])
    assert_equal [9, 8, 7, 6], copy[1].to_a
    assert_equal [4, 5, 6, 7], @x[1].to_a
    @x[:all, 1..2] = 9
    assert_equal [[0, 9, 9, 3], [4, 9, 9, 7], [8, 9, 9, 11]], @x.to_a
    @x[M.array([false, true, false])] = [0, 1, 2, 3]
    assert_equal [0, 1, 2, 3], @x[1].to_a
    @x.freeze
    assert_raises(FrozenError) { @x[0] = 1 }
  end

  def test_repeated_indices_accumulate_in_forward_and_backward_passes
    assert_equal [7, 5, 14, 7], @x.at[1, [0, 0, 2]].add([2, 1, 8])[1].to_a
    assert_equal [4, 30, 6, 7], @x.at[1, [1, 1]].multiply([2, 3])[1].to_a
    assert_equal [4, 5, 6, 7], @x[1].to_a
    gradient = M.grad(->(v) { v[[1, 1, 2], 0].sum }).call(M.ones([3, 4]))
    assert_equal [0, 2, 1], gradient[:all, 0].to_a
  end

  def test_boolean_masks_and_redundant_singletons
    x = M.arange(6).reshape(2, 3)
    x[false] = 9
    assert_equal [[0, 1, 2], [3, 4, 5]], x.to_a
    x[true] = [6, 7, 8]
    assert_equal [[6, 7, 8], [6, 7, 8]], x.to_a
    x[[[true, false, false], [false, false, true]]] = [1, 2]
    assert_equal [[1, 7, 8], [6, 7, 2]], x.to_a
    x[:ellipsis] = M.array([[[1, 2, 3]]])
    x[1, 2] = M.array([[[8]]])
    assert_equal [[1, 2, 3], [1, 2, 8]], x.to_a
    assert_equal [2, 3], x.shape
    assert_raises(RuntimeError) { x[:ellipsis] = M.zeros([2, 1, 3]) }
    scalar = M.array(1)
    scalar[:ellipsis] = [[9]]
    assert_equal 9, scalar.item
    assert_equal [], scalar.shape
  end

  def test_slice_reductions_match_mlx_for_reverse_order_and_integer_division
    x = M.arange(4, dtype: M.float32)
    index = (3..0).step(-1)
    y = M.array([1, 2, 3, 4])
    assert_equal [4, 4, 4, 4], x.at[index].add(y).to_a
    assert_equal [-4, -2, 0, 2], x.at[index].subtract(y).to_a
    assert_equal [0, 3, 4, 3], x.at[index].multiply(y).to_a
    assert_in_delta 1.0 / 3, x.at[index].divide(y)[1].item
    assert_equal [0, 1, 2, 1], x.at[index].minimum(y).to_a
    assert_equal [4, 3, 2, 3], x.at[index].maximum(y).to_a
    assert_equal [0, 0, 0, 0], y.at[:all].divide(2).to_a
    assert_equal [0.5, 1, 1.5, 2], y.at[:ellipsis].divide(2).to_a
    grad = M.grad(->(z) { z.at[index].multiply(y).sum }).call(x)
    assert_equal [4, 3, 2, 1], grad.to_a
  end

  def test_integer_index_protocol
    index = Object.new
    index.define_singleton_method(:__index__) { -1 }
    assert_equal [8, 9, 10, 11], @x[index].to_a
    @x[0, index] = 20
    assert_equal 20, @x[0, 3].item
    bad_index = Object.new
    bad_index.define_singleton_method(:__index__) { "1" }
    assert_raises(TypeError) { @x[bad_index] }
  end

  def test_dynamic_slicing
    start = M.array([1])
    assert_equal [[4, 5, 6, 7]], M.slice(@x, start, [0], [1, 4]).to_a
    changed = M.slice_update(@x, M.zeros([1, 4]), start, [0])
    assert_equal [0, 0, 0, 0], changed[1].to_a
    assert_equal [4, 5, 6, 7], @x[1].to_a
  end
end
