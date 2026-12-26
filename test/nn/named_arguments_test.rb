# frozen_string_literal: true

require_relative "../support/test_helper"
require_relative "../../lib/mlx"

class NNArgumentsTest < Minitest::Test
  M = MLX::Core
  N = MLX::NN
  O = MLX::Optimizers

  def test_constructor_arguments_and_mixed_calling_styles
    linear = N::Linear.new(output_dims: 4, input_dims: 2, bias: false)
    assert_equal [4, 2], linear.weight.shape
    refute linear.state.key?("bias")
    assert_equal [4, 2], N::Linear.new(2, output_dims: 4).weight.shape
    assert_equal [4, 2], N::Linear.new(2, 4, false).weight.shape
    assert_equal [2, 3, 3, 2], N::Conv2d.new(in_channels: 4, out_channels: 2, kernel_size: 3, groups: 2).weight.shape
    assert_equal [0, 1, 1], N::Step.new(threshold: 1).call(M.arange(3)).to_a
    assert_equal [0.0, 0.0], N::Dropout.new(p: 0.5).eval.call(M.zeros(2)).to_a
    assert_same linear, N.fully_shard(module: linear)
    assert_raises(ArgumentError) { N::Linear.new(2, input_dims: 3, output_dims: 4) }
    assert_raises(ArgumentError) { N::Linear.new(2, 4, false, bias: true) }
  end

  def test_quantized_options_can_skip_defaults
    layer = N::QuantizedLinear.new(64, 2, bits: 8)
    assert_equal [2, 16], layer.weight.shape
    assert_equal 64, layer.group_size
    assert layer.state.key?("bias")
    no_bias = N::QuantizedLinear.new(64, 2, false, 32, 4)
    refute no_bias.state.key?("bias")
    assert_equal 32, no_bias.group_size
    original = N::Linear.new(64, 4)
    restored = N::QuantizedLinear.from_linear(linear_layer: original, group_size: 32, bits: 8)
    assert_equal [4, 16], restored.weight.shape
    assert_equal 32, restored.group_size
    assert_equal [2, 4], restored.call(M.ones([2, 64])).shape
  end

  def test_losses_initializers_and_optimizers
    x = M.array([-1.0, 0.5])
    y = M.array([0.5, 1.0])
    assert_equal [0.0, 0.5], N.relu(x: x).to_a
    assert_equal [3.0, 3.0], N::Init.constant(value: 3.0).call(x).to_a
    assert_equal 2.0, N.l1_loss(x, y, "sum").item
    assert_equal 1.25, N::Losses.mse_loss(predictions: x, targets: y).item
    assert_in_delta 0.025, O::AdamW.new(0.025).learning_rate.item, 1e-7
    assert_in_delta 0.5, O.linear_schedule(init: 0.0, end: 1.0, steps: 4).call(2), 1e-7
    assert_in_delta 0.2, O.cosine_decay(init: 1.0, end: 0.2, decay_steps: 4).call(5), 1e-7
    assert_in_delta 0.5, O.exponential_decay(init: 1.0, decay_rate: 0.5).call(1), 1e-7
  end

  def test_ruby_subclass_signatures_are_unchanged
    layer = Class.new(N::Linear) do
      attr_reader :settings

      def initialize(settings = {})
        @settings = settings
        super(2, 3)
      end
    end
    assert_equal({ input_dims: "metadata" }, layer.new(input_dims: "metadata").settings)
    assert_equal({ settings: "metadata" }, layer.new(settings: "metadata").settings)
  end
end
