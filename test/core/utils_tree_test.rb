# frozen_string_literal: true

require_relative "../support/test_helper"
require_relative "../../lib/mlx"

class UtilsTreeTest < Minitest::Test
  U = MLX::Utils

  def test_numeric_paths_keep_spelling_and_fill_sparse_slots
    tree = U.tree_unflatten(tree: {"02.k" => 7, "3" => 12})
    assert_equal [{}, {}, {"k" => 7}, 12], tree
    refute_same tree[0], tree[1]
    assert_equal({"01" => 4, "1" => 9}, U.tree_unflatten([["01", 4], ["1", 9]]))
    assert_equal({"a" => {"b" => 3}}, U.tree_unflatten("a.b" => 3))
    assert_equal 7, U.tree_unflatten([["", 7]])
    assert_equal [], U.tree_unflatten([])
  end

  def test_merge_empty_containers_and_overlapping_values
    assert_equal({}, U.tree_merge({}, {}))
    assert_equal [], U.tree_merge([], [])
    assert_raises(ArgumentError) { U.tree_merge([], {}, ->(*) { nil }) }
    assert_equal [4, 5, 7], U.tree_merge([3, {}, 7], [1, 5], :+.to_proc)
    assert_equal({"x" => []}, U.tree_merge(tree_a: {"x" => []}, tree_b: {"x" => []}))
    assert_raises(ArgumentError) { U.tree_merge(1, 2) }
  end

  def test_flatten_prefix_and_destination_follow_python
    destination = {"earlier" => 42}
    assert_same destination, U.tree_flatten([[3]], ".layer", nil, destination)
    assert_equal({"earlier" => 42, "layer.0.0" => 3}, destination)
    assert_equal [["oot", 2]], U.tree_flatten(tree: 2, prefix: "root")
    assert_equal [["", 7]], U.tree_flatten(7)
    assert_raises(ArgumentError) { U.tree_flatten([], destination: false) }
  end

  def test_map_and_reduce_matching_trees
    assert_equal [1, 4], U.tree_map(tree: [1, 2], fn: ->(x) { x**2 })
    assert_equal ["p.0"], U.tree_map_with_path(fn: ->(p, _) { p }, tree: [3], path: "p")
    assert_raises(KeyError) { U.tree_map(->(*) {}, {a: 1}, {}) }
    assert_raises(IndexError) { U.tree_map_with_path(->(*) {}, [1], []) }
    assert_equal 16, U.tree_reduce(fn: :+.to_proc, tree: [1, 2, 3], initializer: 10)
    assert_equal 3, U.tree_reduce(:+.to_proc, [1, [2]], 0, ->(v) { v.is_a?(Integer) })
  end
end
