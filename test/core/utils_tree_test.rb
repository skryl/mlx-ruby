# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class UtilsTreeTest < Minitest::Test
  U = MLX::Utils

  Params = Struct.new(:weight, :bias, keyword_init: true)
  Pair = Data.define(:a, :b)
  Vector = Class.new(Array)

  def test_preserve_named_tuples_and_array_subclasses
    [Params.new(weight: 1, bias: 2), Pair.new(1, 2), Vector.new([1, 2])].each do |params|
      mapped = U.tree_map(->(x) { x + 1 }, params)
      assert_instance_of params.class, mapped
      assert_equal [2, 3], mapped.deconstruct
      paths = U.tree_map_with_path(->(path, x, y) { [path, x + y] }, params, mapped)
      assert_instance_of params.class, paths
      assert_equal [["0", 3], ["1", 5]], paths.deconstruct
      merged = U.tree_merge(params, mapped, :+.to_proc)
      assert_instance_of params.class, merged
      assert_equal [3, 5], merged.deconstruct
      assert_equal 8, U.tree_reduce(:+.to_proc, merged)
      assert_equal [["0", 1], ["1", 2]], U.tree_flatten(params)
    end
  end

  def test_structured_parameters_flow_through_transforms
    m = MLX::Core
    x = m.array([1.0, 2.0])
    params = Params.new(weight: x, bias: x + 1)
    pair = Pair.new(x, x + 1)
    transform = m.compile(->(state) { U.tree_map(->(a) { a * 2 }, state) })
    [params, pair, Vector.new([x, x + 1]), params].each do |tree|
      result = transform.call(tree)
      assert_instance_of tree.class, result
      assert_equal [[2, 4], [4, 6]], result.deconstruct.map(&:to_a)
    end
    gradient = m.grad(->(p) { (p.weight * p.bias).sum }).call(params)
    assert_instance_of Params, gradient
    assert_equal [2, 3], gradient.weight.to_a
    mapped = m.vmap(->(p) { Pair.new(p.b, p.a) }, in_axes: Pair.new(0, 0)).call(pair)
    assert_instance_of Pair, mapped
    assert_equal [2, 3], mapped.a.to_a
    assert_equal [1, 2], mapped.b.to_a
    assert_match(/square/i, m.export_to_dot(StringIO.new, Pair.new(params, x.square)))
    m.eval(pair, params)
  end

  def test_mutable_struct_as_captured_state
    m = MLX::Core
    state = Params.new(weight: m.array(2.0), bias: m.array(1.0))
    update = m.compile(->(x) { state.weight = state.weight + x }, inputs: state, outputs: state)
    update.call(m.array(1.0))
    update.call(m.array(2.0))
    assert_equal 5, state.weight.item
    assert_equal 1, state.bias.item
  end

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
