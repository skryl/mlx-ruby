# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class Mlx033NNTest < Minitest::Test
  M = MLX::Core
  N = MLX::NN
  O = MLX::Optimizers

  def assert_values(expected, actual, delta = 1e-5)
    values = actual.to_a.flatten
    assert_equal expected.length, values.length
    expected.zip(values) { |a, b| assert_in_delta a, b, delta }
  end

  def test_layers_use_updated_spatial_options_without_registering_parameters
    x = M.arange(30, dtype: M.float32).reshape(1, 5, 6, 1)
    convolution = N::Conv2d.new(1, 1, 2)
    convolution.stride = [2, 1]
    convolution.padding = [1, 0]
    convolution.dilation = [1, 2]
    expected = M.conv2d(x, convolution.weight, stride: [2, 1], padding: [1, 0], dilation: [1, 2])
    assert M.allclose(expected + convolution.bias, convolution.call(x))
    assert_equal %w[bias weight], convolution.parameters.keys.sort

    transpose = N::ConvTranspose2d.new(1, 1, 2)
    transpose.stride = [2, 1]
    transpose.output_padding = [1, 0]
    assert_equal [1, 11, 7, 1], transpose.call(x).shape
    assert_equal %w[bias weight], transpose.parameters.keys.sort

    upsample = N::Upsample.new(2)
    upsample.scale_factor = [3, 1]
    assert_equal [1, 15, 6, 1], upsample.call(x).shape
    assert_empty upsample.parameters
  end

  def test_module_activations_participate_in_training_and_parameter_updates
    x = M.ones([1, 2, 4])
    [N::TransformerEncoderLayer, N::TransformerDecoderLayer, N::RNN].each do |klass|
      fn = N::PReLU.new
      name = klass == N::RNN ? "nonlinearity" : "activation"
      layer = klass.new(4, 1, **{ name.to_sym => fn })
      assert_same fn.weight, layer.parameters.fetch(name).fetch("weight")
      layer.eval
      refute fn.training
      layer.update({name => {"weight" => M.array([0.75])}})
      assert_equal [0.75], fn.weight.to_a
      args = case layer
      when N::TransformerEncoderLayer then [x, nil]
      when N::TransformerDecoderLayer then [x, x, nil, nil]
      else [x]
      end
      assert_equal [1, 2, klass == N::RNN ? 1 : 4], layer.call(*args).shape
      layer.public_send("#{name}=", ->(v) { v })
      refute layer.parameters.key?(name)
      assert_equal [1, 2], layer.call(*args).shape.first(2)
    end
  end

  def test_interpolation_modes_and_antialias
    x = M.arange(1, 5, M.float32).reshape(1, 4, 1)
    [
      ["linear", false, [1.5, 3.5]],
      ["linear", true, [1.7142857, 3.2857141]],
      ["cubic", false, [1.40625, 3.59375]],
      ["cubic", true, [1.5867769, 3.4132233]]
    ].each do |mode, antialias, expected|
      layer = N::Upsample.new(scale_factor: 0.5, mode: mode, antialias: antialias)
      assert_values expected, layer.call(x)
      gradient = M.grad(->(input) { layer.call(input).sum }).call(x)
      assert_in_delta 2.0, gradient.sum.item, 1e-5
    end
    aligned = N::Upsample.new(scale_factor: 0.5, mode: "linear", align_corners: true)
    assert_values [1, 4], aligned.call(x)
    assert_raises(ArgumentError) { N::Upsample.new(scale_factor: 2, antialias: true) }
  end

  def test_batch_norm_tracks_unbiased_variance
    bn = N::BatchNorm.new(2, momentum: 1.0)
    x = M.array([[1.0, 2], [3, 6]])
    assert_values [-1, -1, 1, 1], bn.call(x)
    assert_values [2, 4], bn.running_mean
    assert_values [2, 8], bn.running_var
    assert_raises(ArgumentError) { bn.call(M.ones([1, 2])) }
    bn.eval
    assert_values [0, 0], bn.call(M.array([[2.0, 4]]))
    assert_values [2, 8], bn.running_var
  end

  def test_recursive_dtype_and_training_state
    model = N::Sequential.new(N::Linear.new(2, 4), N::ReLU.new, N::Linear.new(4, 2))
    model.indices = M.arange(2)
    model.set_dtype(M.float16)
    assert_equal :float16, model.layers.first.weight.dtype.name
    assert_equal :int32, model.indices.dtype.name
    model.eval
    assert model.modules.none?(&:training)
    model.train
    assert model.modules.all?(&:training)
    assert_raises(KeyError) { model.freeze(keys: ["missing"], strict: true) }
    model.freeze(keys: ["weight"], strict: true)
    assert_empty model.layers.first.trainable_parameters.keys & ["weight"]
    model.unfreeze
    assert_includes model.layers.first.trainable_parameters.keys, "weight"
  end

  def test_rotary_frequency_selection_and_hard_shrink
    x = M.arange(1, 5, M.float32).reshape(1, 1, 4)
    rope = N::RoPE.new(4, partial_rotary_factor: 0.5)
    assert_values [-1.9841106, 2, 2.4623778, 4], rope.call(x, offset: 1)
    custom = N::RoPE.new(4, freqs: M.array([1.0, Float::INFINITY]))
    assert_values [-1.9841106, 2, 2.4623778, 4], custom.call(x, offset: 1)
    assert_values [-1, 0, 0, 1], N::HardShrink.new(lambd: 0.3).call(M.array([-1.0, -0.2, 0.3, 1.0]))
  end

  def test_sharded_to_all_linear_starts_with_zero_bias
    projection = N::ShardedToAllLinear.new(4, 3)
    assert_equal [0.0, 0.0, 0.0], projection.bias.to_a
    assert_equal [[0.0, 0.0, 0.0]], projection.call(M.zeros([1, 4])).to_a
  end

  def test_gru_uses_hidden_bias_even_when_the_initial_state_is_implicit
    gru = N::GRU.new(1, 1)
    gru.Wx = M.zeros([3, 1])
    gru.Wh = M.zeros([3, 1])
    gru.b = M.zeros(3)
    gru.bhn = M.array([2.0])
    x = M.zeros([1, 2, 1])
    assert_values [0.5 * Math.tanh(1), 0.75 * Math.tanh(1)], gru.call(x)
    assert_equal gru.call(x, M.zeros([1, 1])).to_a, gru.call(x).to_a
  end

  def test_sparse_and_rectangular_orthogonal_initialization
    sparse = N::Init.sparse(sparsity: 0.4).call(M.zeros([4, 5]))
    assert_equal [2] * 4, M.count_nonzero(M.equal(sparse, 0), axis: 1).to_a
    weights = N::Init.orthogonal.call(M.zeros([2, 4]))
    assert_values [1, 0, 0, 1], M.matmul(weights, weights.T)
  end

  def test_stable_cross_entropy_and_gradients
    logits = M.array([[20.0, 0], [0, 20]])
    targets = M.array([0, 1])
    # MLX 0.33 uses the fused kernel on GPU for integer targets. The
    # cancellation-resistant logaddexp path is used on CPU.
    if M.default_device.type == :gpu
      assert_equal M::Fast.cross_entropy(logits, targets).to_a, N::Losses.cross_entropy(logits, targets).to_a
    end
    losses = M.stream(M.cpu) { N::Losses.cross_entropy(logits, targets) }
    assert_values [Math.exp(-20), Math.exp(-20)], losses, 1e-12
    assert_values [Math.exp(-20), Math.exp(-20)], N::Losses.cross_entropy(logits, M.eye(2)), 1e-12
    assert_values [1, 1], N::Losses.cross_entropy(logits, targets, label_smoothing: 0.1)
    grad = M.grad(->(x) { N::Losses.cross_entropy(x, targets, reduction: "sum") }).call(M.zeros([2, 2]))
    assert_values [-0.5, 0.5, 0.5, -0.5], grad
    assert_values [1.3132617, 0.3132615], M::Fast.cross_entropy(M.array([[1.0, 2], [3, 4]]), targets)
  end

  def test_sharded_helpers_on_one_rank
    layer = N::Linear.new(2, 4)
    assert_same layer, N.fully_shard(layer)
    gradients = { "w" => M.array([3.0, 4.0], M.float16) }
    clipped, norm = N.clip_grad_norm_sharded(gradients, 2.5)
    assert_in_delta 5.0, norm.item, 1e-6
    assert_equal :float16, clipped["w"].dtype.name
    assert_values [1.5, 2], clipped["w"]
    assert_same gradients, N.average_gradients(gradients)
  end

  def test_schedulers_accept_scalar_and_device_steps
    steps = M.arange(5)
    assert_values [1, 1, 0.5, 0.5, 0.25], O.step_decay(1.0, 0.5, step_size: 2).call(steps)
    linear = O.linear_schedule(0.0, 1.0, steps: 2)
    decay = O.cosine_decay(1.0, decay_steps: 2)
    combined = O.join_schedules([linear, decay], [2])
    assert_values [0, 0.5, 1, 0.5, 0], combined.call(steps)
    assert_in_delta 0.5, combined.call(3), 1e-6
    assert_raises(ArgumentError) { O.cosine_decay(1, 0) }
    assert_raises(ArgumentError) { O.step_decay(1, 0.9, 0) }
  end

  def test_instance_norm_normalizes_all_spatial_dimensions
    norm = MLX::NN::InstanceNorm.new(2, affine: true)
    norm.weight = MLX::Core.array([2.0, 1.0])
    norm.bias = MLX::Core.array([3.0, 2.0])
    assert_raises(ArgumentError) { norm.call(MLX::Core.ones([2, 2])) }

    x = MLX::Core.arange(32, dtype: MLX::Core.float32).reshape(2, 2, 2, 2, 2)
    result = norm.call(x)
    assert_equal x.shape, result.shape
    means = result.mean(axis: [1, 2, 3]).to_a
    variances = result.var(axis: [1, 2, 3]).to_a
    [0, 1].each do |batch|
      assert_in_delta 3, means[batch][0], 1e-5
      assert_in_delta 2, means[batch][1], 1e-5
      assert_in_delta 4, variances[batch][0], 1e-5
      assert_in_delta 1, variances[batch][1], 1e-5
    end
  end

  def test_grouped_convolution_initializes_from_channels_per_group
    random = MLX::Core::Random
    old = random.state.dup
    [[MLX::NN::Conv1d, 3, 6], [MLX::NN::Conv2d, [3, 2], 12]].each do |layer, kernel, fan_in|
      random.seed(13)
      weights = layer.new(8, 12, kernel, groups: 4).weight
      random.seed(13)
      scale = 1.0 / Math.sqrt(fan_in)
      expected = random.uniform(-scale, scale, shape: weights.shape)
      assert_equal expected.to_a, weights.to_a
    end
  ensure
    random.state.replace(old)
  end
end
