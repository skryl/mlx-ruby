# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class OptimizerGraphTest < Minitest::Test
  M = MLX::Core
  O = MLX::Optimizers

  def self.current_test_timeout_seconds
    # Allow for a cold MLX CPU compiler cache.
    [super, 120].max
  end

  def test_compiled_adamw_updates_schedule_step_and_moments
    options = { learning_rate: O.linear_schedule(0.1, 0.05, 5), bias_correction: true }
    optimizer = O::AdamW.new(**options)
    reference = O::AdamW.new(**options)
    actual = expected = { "w" => M.array([0.5, 1.0]) }
    optimizer.init(actual)
    update = M.compile(
      ->(params, grad) { optimizer.apply_gradients({ "w" => grad }, params) },
      inputs: optimizer.state, outputs: optimizer.state
    )
    4.times do |i|
      grad = M.array([0.25, -0.5]) * (i + 1)
      actual = update.call(actual, grad)
      expected = reference.apply_gradients({ "w" => grad }, expected)
      assert_equal i + 1, optimizer.step
      assert_in_delta 0.1 - i * 0.01, optimizer.learning_rate.item, 1e-6
      assert M.allclose(expected["w"], actual["w"])
      %w[m v].each do |key|
        assert M.allclose(reference.state["w"][key], optimizer.state["w"][key])
      end
    end
  end

  def test_scalar_checkpoints_and_non_hash_parameter_trees
    opt = O::SGD.new(momentum: 0.5)
    opt.state = { "step" => 3, "learning_rate" => 0.25 }
    grad = M.array([0.5, -0.25], M.float16)
    first = opt.apply_gradients([grad], [M.ones_like(grad)])
    second = opt.apply_gradients([grad], first)
    assert_equal 5, opt.step
    assert_equal M.uint64, opt.state.fetch("step").dtype
    assert_equal M.float16, second.first.dtype
    assert_equal [0.6875, 1.15625], second.first.to_a

    adam = O::Adam.new(learning_rate: 0.1, bias_correction: true)
    result = adam.apply_gradients(M.ones([2]), M.ones([2]))
    assert M.allclose(M.full([2], 0.9), result)
  end

  def test_adafactor_factors_each_matrix_in_a_batch
    params = M.ones([2, 3, 4])
    gradients = M.arange(1, 25, dtype: M.float32).reshape(2, 3, 4)
    actual = O::Adafactor.new.apply_gradients(gradients, params)
    expected = 2.times.map { |i| O::Adafactor.new.apply_gradients(gradients[i], params[i]) }
    assert M.allclose(M.stack(expected), actual)
  end

  def test_clip_grad_norm_uses_float32_and_preserves_gradient_dtype
    grad = M.array([300, 400], M.float16)
    clipped, norm = O.clip_grad_norm([grad], 5.0)
    assert_equal M.float32, norm.dtype
    assert_in_delta 500.0, norm.item, 1e-6
    assert_equal M.float16, clipped.first.dtype
    assert_equal [3.0, 4.0], clipped.first.to_a
  end
end
