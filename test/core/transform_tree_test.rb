# frozen_string_literal: true

require_relative "../support/test_helper"
require_relative "../../lib/mlx"

class TransformTreeTest < Minitest::Test
  M = MLX::Core

  def setup
    TestSupport.build_native_extension!
    @x = M.array([[1.0, 2, 3], [4.0, 5, 6]])
  end

  def test_vmap_over_prefix_tree_with_unmapped_arguments
    calls = 0
    fn = lambda do |state, bias|
      calls += 1
      value = state[:values][0] + state[:values][1] + bias
      { sums: [value.sum], values: value }
    end
    mapped = M.vmap(fn, in_axes: [{ values: 0 }, nil], out_axes: { sums: 0, values: -1 })
    result = mapped.call({ values: [@x, @x] }, M.array([1, 2, 3]))

    assert_equal 1, calls
    assert_equal [18, 36], result[:sums][0].to_a
    assert_equal [[3, 9], [6, 12], [9, 15]], result[:values].to_a
  end

  def test_vmap_negative_axes_and_one_leaf_trees
    columns = M.vmap(->(d) { [d[:x].sum] }, in_axes: { x: -1 })
    result = columns.call({ x: @x })
    assert_instance_of Array, result
    assert_equal [5, 7, 9], result.first.to_a
    add = M.vmap(->(a, b) { a + b }, in_axes: 1, out_axes: 1)
    assert_equal (@x * 2).to_a, add.call(@x, @x).to_a
  end

  def test_vmap_validates_axis_structure_and_bounds
    assert_raises(ArgumentError) { M.vmap(->(x) { x }, in_axes: 2).call(@x) }
    assert_raises(ArgumentError) { M.vmap(->(x) { x }, out_axes: -3).call(@x) }
    assert_raises(ArgumentError) { M.vmap(->(x) { x }, in_axes: { z: 0 }).call({ x: @x }) }
    assert_raises(ArgumentError) { M.vmap(->(x, y) { x + y }, in_axes: [nil, nil]).call(@x, @x) }
    assert_raises(TypeError) { M.vmap(->(x) { x }).call({ x: 2 }) }
  end

  def test_grad_through_vmap
    squared_norm = M.vmap(->(row) { { loss: row.square.sum } })
    grad = M.grad(->(matrix) { squared_norm.call(matrix)[:loss].sum })
    assert_equal (@x * 2).to_a, grad.call(@x).to_a
  end

  def test_custom_rules_inside_a_larger_graph_survive_gc
    custom = M.custom_function { |x| x.square }
    custom.vjp { |_inputs, cotangents, _outputs| [cotangents.first * 7] }
    custom.jvp { |_inputs, tangents| [tangents.first * 9] }
    custom.vmap { |inputs, axes| [inputs.first + 2, axes] }
    loss = lambda do |x|
      output = custom.call(x * 2)
      GC.start
      (output * 3).sum
    end
    assert_equal M.full(@x.shape, 42).to_a, M.grad(loss).call(@x).to_a
    assert_equal 324, M.jvp(loss, [@x], [M.ones_like(@x)]).last.first.item
    mapped = M.vmap(->(x) { custom.call(x * 2) + 1 })
    assert_equal (@x * 2 + 3).to_a, mapped.call(@x).to_a
  end

  def test_custom_vjp_handles_tree_outputs_and_argument_selection
    custom = M.custom_function { |state| { a: state[:x] * 2, b: state[:y] * 3 } }
    custom.vjp do |_primals, cotangents, _outputs|
      [{ x: cotangents[:a] * 7, y: cotangents[:b] * 4 }]
    end
    loss = lambda do |x, y|
      result = custom.call({ x: x, y: y })
      (result[:a] + result[:b]).sum
    end
    assert_equal M.full(@x.shape, 4).to_a, M.grad(loss, argnums: 1).call(@x, @x).to_a
    both = M.grad(loss, argnums: [0, 1]).call(@x, @x)
    assert_equal M.full(@x.shape, 7).to_a, both.first.to_a
    assert_equal M.full(@x.shape, 4).to_a, both.last.to_a
  end
end
