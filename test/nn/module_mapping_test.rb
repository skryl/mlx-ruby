# frozen_string_literal: true

require "pathname"
require "stringio"
require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class ModuleMappingTest < Minitest::Test
  M = MLX::Core
  N = MLX::NN
  U = MLX::Utils

  def test_mapping_and_ruby_attributes_share_state
    model = N::Module.fromkeys(%w[a b], M.array(1))
    assert_equal %w[a b], model.keys
    assert_equal [1, 1], model.values.map(&:item)
    assert_equal model.state.to_a, model.items
    assert_equal model.items, model.each.to_a
    assert_equal 3, model.get(:not_present, 3)
    assert_equal 1, model.setdefault("b", 4).item
    assert_equal 5, model.setdefault("c", 5)
    assert_equal 5, model.c
    assert_equal ["c", 5], model.popitem
    assert_equal 1, model.pop(:b).item
    assert_raises(KeyError) { model.pop(:b) }
    assert_nil model.pop(:b, nil)
    assert model.key?(:a)
    snapshot = model.copy
    model.clear
    assert_empty model.state
    assert_equal ["a"], snapshot.keys
    refute model.respond_to?(:not_defined?)
    assert_raises(NoMethodError) { model.not_defined? }
    model.items = [N::ReLU.new]
    assert_same model.state["items"], model.items
  end

  def test_read_only_properties_cannot_corrupt_module_state
    model = N::Linear.new(2, 2)
    state = model.state
    refute model.respond_to?(:state=)
    refute model.respond_to?(:training=)
    assert_raises(NoMethodError) { model.state = {} }
    assert_raises(NoMethodError) { model.training = false }
    assert_same state, model.state
    assert model.training

    model.no_grad = M.array(1)
    model.freeze(keys: "weight")
    assert_equal 1, model.no_grad.item
    refute model.trainable_parameters.key?("weight")
    assert model.trainable_parameters.key?("no_grad")
    model.metadata = Data.define(:step).new(M.array(2))
    assert_same model.metadata, model.state["metadata"]
    assert_includes U.tree_flatten(model).map(&:first), "metadata.0"
  end

  def test_static_parameter_filters_and_explicit_leaves
    layer = N::Linear.new(2, 3)
    layer.freeze(keys: "bias")
    model = N::Sequential.new(layer, N::ReLU.new)
    assert N::Module.is_module(model)
    assert model.is_module(layer)
    assert N::Module.valid_child_filter(model, "layers", model.layers)
    assert N::Module.valid_parameter_filter(layer, "bias", layer.bias)
    refute N::Module.trainable_parameter_filter(layer, "bias", layer.bias)
    shapes = model.filter_and_map(N::Module.method(:trainable_parameter_filter)) { |x| x.shape }
    assert_equal({ "layers" => [{ "weight" => [3, 2] }, {}] }, shapes)
    assert_equal ["layers.0", "layers.1"], U.tree_flatten(model.children, is_leaf: model.method(:is_module)).map(&:first)
    model.eval
    refute layer.training
  end

  def test_tree_operations_traverse_modules_and_preserve_paths
    layer = N::Linear.new(2, 3)
    model = N::Sequential.new(layer)
    expected = %w[layers.0.weight layers.0.bias]
    assert_equal expected, U.tree_flatten(model).map(&:first)
    assert_equal 9, U.tree_reduce(->(n, x) { n + x.size }, model, 0)
    paths = U.tree_map_with_path(->(path, _) { path }, model)
    assert_equal expected, paths["layers"][0].values
    assert_equal({ "weight" => [3, 2], "bias" => [3] }, U.tree_map(->(x) { x.shape }, layer))
    assert_equal layer.state, U.tree_merge(layer, {})
    assert_same layer, U.tree_flatten(layer, is_leaf: layer.method(:is_module)).first.last
    M.eval(model)
    assert_equal M.get_array_buffer_size(layer.weight, layer.bias), M.get_array_buffer_size(model)
  end

  def test_arrays_in_model_reach_the_graph_and_transforms
    layer = N::Module.new
    layer.weight = M.arange(4, dtype: M.float32).square
    assert_match(/square/i, M.export_to_dot(StringIO.new, layer))
    grad = M.grad(->(params) { params["weight"].square.sum })
    assert_equal [0, 2, 8, 18], grad.call(layer)["weight"].to_a
    rows = M.vmap(->(params) { params["weight"] + 1 })
    assert_equal [1, 2, 5, 10], rows.call(layer).to_a
  end

  def test_load_and_save_with_pathnames
    layer = N::Linear.new(2, 4)
    Dir.mktmpdir do |dir|
      %w[npz safetensors].each do |suffix|
        path = Pathname.new(dir).join("model.#{suffix}")
        layer.save_weights(path)
        copy = N::Linear.new(2, 4).load_weights(path)
        assert_equal layer.weight.to_a, copy.weight.to_a
        assert_equal layer.bias.to_a, copy.bias.to_a
      end
    end
  end
end
