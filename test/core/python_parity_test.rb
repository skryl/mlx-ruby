# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

# Use one process per group to amortize Python startup. The ordinary Ruby
# regression tests can also be run on machines without the Python package.
class PythonParityTest < Minitest::Test
  M = MLX::Core
  REFERENCE = File.expand_path("../support/parity/python_reference.py", __dir__)
  MODULES = { core: M, linalg: M::Linalg, fft: M::FFT, random: M::Random, fast: M::Fast,
              nn: MLX::NN, losses: MLX::NN::Losses, upsample: MLX::NN }.freeze

  def test_public_api_in_each_namespace
    if ENV["MLX_REQUIRE_GPU"] == "1"
      assert_equal M.gpu, M.default_device
      assert M.is_available(M.gpu)
    end
    namespaces = MODULES.merge(config: M::Config, cuda: M::Cuda, metal: M::Metal,
                               distributed: M::Distributed, init: MLX::NN::Init, optimizers: MLX::Optimizers,
                               utils: MLX::Utils, extension: MLX::Extension, nn_utils: MLX::NN::Utils,
                               nn_distributed: MLX::NN)
    class_names = {"array" => :Array, "custom_function" => :CustomFunction, "finfo" => :Finfo, "iinfo" => :Iinfo}
    api = run_reference("--inventory")
    assert_equal namespaces.keys.map(&:to_s).sort, api.keys.sort
    api.each do |key, members|
      namespace = namespaces.fetch(key.to_sym)
      refute_empty members, key
      members.each do |name, methods|
        if methods.nil?
          assert namespace.respond_to?(name) || namespace.constants(false).include?(name.to_sym), "#{key}.#{name}"
          next
        end
        klass = namespace.const_get(class_names.fetch(name, name), false)
        missing = methods - (klass.public_instance_methods + klass.singleton_methods).map(&:to_s)
        assert_empty missing, "#{key}.#{name}"
      end
    end
  end

  def test_elementwise_and_reductions
    compare do
      x = M.array([[0.125, 0.25], [0.5, 0.75]])
      y = M.array([0.5, -1.25])
      ints = M.array([[3, 1], [3, 2]])
      %i[abs sign negative positive square sqrt rsqrt reciprocal logical_not exp expm1 erf erfinv sin cos tan
         arcsin arccos arctan sinh cosh tanh arcsinh arctanh asin acos atan asinh atanh
         degrees radians log log2 log10 log1p
         sigmoid floor ceil trunc isnan isinf isfinite isposinf isneginf conj conjugate signbit real imag
         stop_gradient].each { |name| check(name, x) }
      %i[arccosh acosh].each { |name| check(name, x + 1) }
      %i[add subtract multiply divide divmod floor_divide remainder equal not_equal less less_equal greater
         greater_equal logical_and logical_or logical_xor logaddexp arctan2 atan2 power pow minimum maximum
         isclose array_equal allclose].each { |name| check(name, x, y) }
      %i[bitwise_and bitwise_or bitwise_xor left_shift right_shift bitwise_left_shift bitwise_right_shift].each do |name|
        check(name, ints, 1)
      end
      check(:bitwise_invert, ints)
      %i[add multiply power divide].each { |name| check(name, x.astype(M.float16), 0.5) }
      %i[count_nonzero minmax sum prod mean max min any all argmin argmax logsumexp median].each do |name|
        check(name, x, axis: -1, keepdims: true)
      end
      %i[var std].each { |name| check(name, x, axis: [0, 1], correction: 1) }
      %i[cumsum cumprod].each { |name| check(name, ints, axis: 0, dtype: M.int64, inclusive: false) }
      %i[cumulative_prod cumulative_sum].each { |name| check(name, ints, axis: 0) }
      %i[cummin cummax logcumsumexp].each { |name| check(name, x, axis: 1, reverse: true) }
      check(:softmax, x, axis: -1, precise: true)
      check(:round, y, decimals: 1)
      check(:clip, y, -1.0, 0.25)
      check(:where, ints > 1, x, y)
    end
  end

  def test_construction_indexing_and_transforms
    compare do
      x = M.arange(12).reshape(3, 4)
      i = M.array([2, 0])
      check(:arange, 0.25, 2.0, 0.25)
      check(:linspace, 0, 1, num: 4, endpoint: false)
      %i[zeros ones empty].each { |name| check(name, [2, 3], dtype: M.float16) }
      %i[zeros_like ones_like empty_like].each { |name| check(name, x, dtype: M.float32) }
      check(:full_like, x, 1.25, dtype: M.float16)
      check(:eye, 3, 4, k: 1)
      check(:tri, 3, 4, k: -1)
      %i[bartlett blackman hamming hanning].each { |name| check(name, 8) }
      check(:flatten, x)
      check(:reshape, x, [2, -1])
      check(:unflatten, x, -1, [2, 2])
      check(:unflatten, x, -1, [2, -1])
      check(:split, x, [1, 3], axis: 1)
      check(:stack, [x, x], axis: 1)
      check(:concatenate, [x, x], axis: 1)
      check(:take, x, i, axis: 0)
      check(:take_along_axis, x, i.reshape(1, 2), axis: 1)
      check(:put_along_axis, x, i.reshape(1, 2), M.array([-1, -2]), axis: 1)
      check(:slice, x, i, [0, 1], [1, 2])
      check(:slice_update, x, i.reshape(1, 2), i, [0, 1])
      check(:flip, x, axis: [0, 1])
      check(:unstack, x, axis: -1)
      check(:pad, x, [[1, 1], [1, 0]], constant_values: -2)
      check(:expand_dims, x, [0, 2])
      check(:broadcast_arrays, x, i.reshape(2, 1, 1))
      check(:meshgrid, i, M.arange(3), indexing: "ij")
      check(:repeat, i, 2)
      check(:tile, i, [2, 2])
      check(:roll, x, [1, -1], axis: [0, 1])
      check(:diff, x, n: 2, axis: 1)
      check(:unique, i, size: 3, return_index: true, return_inverse: true, return_counts: true, fill_value: -1)
      check(:searchsorted, M.arange(4), i, side: "right")
      %i[sort argsort].each { |name| check(name, M.flip(x)) }
      %i[partition argpartition topk].each { |name| check(name, M.flip(x), 2) }
    end
  end

  def test_array_layout_casts_and_dtype_rules
    compare do
      a = M.arange(12).reshape(3, 4)
      v = M.array([-2.5, 0.0, 0.75, 2.0])
      check(:array, [[1, 2], [3, 4]], dtype: M.float32)
      check(:asarray, a, dtype: M.int16, copy: true)
      check(:from_dlpack, a, copy: true)
      check(:full, [2, 3], 1.25, dtype: M.float16)
      check(:identity, 3, dtype: M.int32)
      check(:squeeze, a.reshape(1, 3, 1, 4), axis: [0, 2])
      check(:moveaxis, a, 0, -1)
      check(:swapaxes, a, 1, 0)
      check(:transpose, a)
      check(:matrix_transpose, a)
      check(:permute_dims, a, [1, 0])
      check(:broadcast_shapes, [2, 1, 3], [2, 3])
      check(:broadcast_to, v, [3, 4])
      check(:concat, [a, a], axis: 1)
      check(:as_strided, a, shape: [2, 3], strides: [4, 1], offset: 1)
      check(:contiguous, a.T)
      check(:astype, a, M.float16)
      check(:view, a, M.uint8)
      check(:depends, [a, v], [v.sum])
      check(:nan_to_num, M.array([Float::NAN, Float::INFINITY, -Float::INFINITY]), nan: 3, posinf: 4, neginf: -2)
      check(:to_fp8, v)
      check(:from_fp8, M.to_fp8(v), dtype: M.float16)
      %i[atleast_1d atleast_2d atleast_3d].each { |name| check(name, M.array(0), v, a) }
      check(:isdtype, M.int16, "signed integer")
      check(:issubdtype, M.float16, M.float32)
      check(:can_cast, M.float16, M.float32)
      check(:result_type, a, v)
    end
    # MLX constructs an identity matrix with scatter. Its GPU kernel
    # cannot write 64-bit integers, so exercise that dtype on CPU.
    compare(device: M.cpu) { check(:identity, 3, dtype: M.int64) }
    if M.default_device.type == :gpu
      error = assert_raises(RuntimeError) { M.identity(3, dtype: M.int64).to_a }
      assert_match(/GPU scatter.*int64/, error.message)
    end
  end

  def test_convolutions_and_matrix_products
    compare do
      x = M.arange(12, dtype: M.float32).reshape(3, 4) / 8
      y = M.arange(8, dtype: M.float32).reshape(4, 2) / 4
      %i[matmul kron].each { |name| check(name, x, y) }
      %i[tril triu diagonal trace].each { |name| check(name, x) }
      check(:diag, x[1], k: -1)
      check(:matrix_norm, x)
      check(:tensordot, x, y, axes: [[1], [0]])
      check(:vecdot, x, x + 0.5, axis: -1)
      check(:inner, x, x[0])
      check(:outer, x[0], y[0])
      check(:addmm, y[0], x, y, alpha: 0.25, beta: 0.75)
      check(:block_masked_mm, x, y, block_size: 32, mask_out: M.array([[true]]))
      check(:segmented_mm, x, y, M.array([[0, 1], [1, 4]], M.uint32))
      indices = M.array([1, 0], M.uint32)
      check(:gather_mm, M.stack([x, -x]), y, lhs_indices: indices)
      check(:hadamard_transform, x, scale: 0.5)
      %i[einsum einsum_path].each { |name| check(name, "ik,kj->ij", x, y) }
      check(:convolve, x[0], y[0], mode: "same")
      (1..3).each do |rank|
        input = M.arange(3**rank, dtype: M.float32).reshape(1, *[3] * rank, 1)
        kernel = M.arange(2**rank, dtype: M.float32).reshape(1, *[2] * rank, 1)
        check(:"conv#{rank}d", input, kernel, stride: 2, padding: 1)
        check(:"conv_transpose#{rank}d", input, kernel, stride: 2, padding: 1, output_padding: 1)
        check(:conv_general, input, kernel, padding: 1, kernel_dilation: 2, flip: true)
      end
    end
  end

  def test_linalg
    # The LAPACK decompositions and solvers require the CPU.
    compare(device: M.cpu) do
      a = M.array([[3.0, 1], [1, 2]])
      b = M.array([3.0, 2])
      %i[det slogdet inv pinv matrix_transpose norm matrix_norm eigvalsh cholesky].each do |name|
        check(name, a, namespace: :linalg)
      end
      %i[lu lu_factor qr].each { |name| check(name, a, namespace: :linalg) }
      check(:tri_inv, M.tril(a), namespace: :linalg)
      check(:cross, M.array([1.0, -1, 2]), M.array([2.0, 1, 0]), namespace: :linalg)
      check(:outer, b, b, namespace: :linalg)
      check(:tensordot, a, b, axes: 1, namespace: :linalg)
      # Use a diagonal matrix to avoid backend-dependent rotations of eigenspaces.
      %i[eig eigvals eigh].each { |name| check(name, M.diag(b), namespace: :linalg) }
      check(:cholesky_inv, M::Linalg.cholesky(a, upper: true), upper: true, namespace: :linalg)
      check(:eigvalsh, a, UPLO: "U", namespace: :linalg)
      check(:solve, a, b, namespace: :linalg)
      check(:solve_triangular, a, b, upper: true, namespace: :linalg)
      check(:svd, a, compute_uv: false, namespace: :linalg)
      check(:vector_norm, a, ord: 1, axis: 1, keepdims: true, namespace: :linalg)
      check(:matmul, a, b, namespace: :linalg)
      check(:vecdot, a, a, namespace: :linalg)
      %i[trace diagonal].each { |name| check(name, M.stack([a, a]), offset: 1, namespace: :linalg) }
    end
  end

  def test_fourier_transforms
    compare do
      a = M.array([[3.0, 1], [1, 2]])
      %i[fft ifft rfft irfft hfft ihfft].each { |name| check(name, a, n: 4, norm: "ortho", namespace: :fft) }
      %i[fft2 ifft2 rfft2 irfft2 fftn ifftn rfftn irfftn].each do |name|
        check(name, a, axes: [0, 1], norm: "forward", namespace: :fft)
      end
      %i[fftshift ifftshift].each { |name| check(name, a, axes: 0, namespace: :fft) }
      %i[fftfreq rfftfreq].each { |name| check(name, 5, d: 0.5, namespace: :fft) }
      signal = M.arange(10, dtype: M.float32)
      check(:stft, signal, n_fft: 4, hop_length: 2, namespace: :fft)
      spectrum = M::FFT.stft(signal, n_fft: 4, hop_length: 2)
      check(:istft, spectrum, n_fft: 4, hop_length: 2, length: signal.size, namespace: :fft)
    end
  end

  def test_random_with_explicit_keys
    compare do
      r = :random
      key = M::Random.key(42)
      check(:key, 42, namespace: r)
      check(:split, key, num: 3, namespace: r)
      check(:uniform, -1.5, 0.3, [2, 3], M.float32, key, namespace: r)
      %i[normal laplace].each { |name| check(name, [2], M.float32, -0.5, 2.0, key, namespace: r) }
      check(:categorical, M.ones([2, 4]), -1, nil, 3, key, namespace: r)
      check(:uniform, -1.5, 0.3, shape: [2, 3], key: key, namespace: r)
      %i[normal laplace].each { |name| check(name, [2, 2], loc: -0.5, scale: 2.0, key: key, namespace: r) }
      check(:randint, -4, 5, shape: [6], key: key, namespace: r)
      check(:bernoulli, 0.6, shape: [6], key: key, namespace: r)
      check(:truncated_normal, -1.5, 0.5, shape: [6], key: key, namespace: r)
      check(:gumbel, shape: [6], key: key, namespace: r)
      check(:permutation, M.arange(9).reshape(3, 3), axis: 1, key: key, namespace: r)
      check(:categorical, M.ones([2, 4]), num_samples: 3, key: key, namespace: r)
    end
    # The covariance factorization uses LAPACK's SVD.
    compare(device: M.cpu) do
      check(:multivariate_normal, M.zeros([2]), M.eye(2), shape: [2], key: M::Random.key(42), namespace: :random)
    end
  end

  def test_fast_kernels_and_quantization
    compare do
      x = M.arange(16, dtype: M.float32).reshape(1, 1, 4, 4) / 16.0
      w = M.ones([4])
      check(:rms_norm, x, w, 1e-5, namespace: :fast)
      check(:layer_norm, x, w, w, 1e-5, namespace: :fast)
      check(:rope, x, 4, traditional: false, base: 10_000.0, scale: 0.5, offset: 2, namespace: :fast)
      check(:scaled_dot_product_attention, x, x, x, scale: 0.5, mask: "causal", window_size: 2, namespace: :fast)
      qkv = M.sin(M.arange(384, dtype: M.float32)).reshape(1, 2, 3, 64)
      check(:scaled_dot_product_attention, qkv, qkv, qkv, scale: 0.125,
            force_fused: M.default_device.type == :gpu && M::Metal.is_available, namespace: :fast)
      check(:cross_entropy, x.reshape(4, 4), M.arange(4), namespace: :fast)
      q = M.ones([1, 2, 1, 2])
      g = M.ones([1, 2, 1])
      check(:gated_delta_update, q, q, q, g, g, state_at: 1, namespace: :fast)
      weights = M.arange(128, dtype: M.float32).reshape(2, 64) / 16.0
      %w[affine mxfp4 mxfp8 nvfp4].each do |mode|
        check(:quantize, weights, mode: mode)
        packed = M.quantize(weights, mode: mode)
        check(:dequantize, *packed, mode: mode)
        check(:quantized_matmul, weights, *packed, mode: mode)
        check(:qqmm, weights, *packed, mode: mode) unless mode == "affine"
        batch = M.quantize(M.stack([weights, -weights]), mode: mode)
        check(:gather_qmm, weights, *batch, mode: mode, rhs_indices: M.array([1, 0]))
      end
    end
  end

  def test_activations_and_losses
    compare do
      x = M.array([[-3.5, -2.0, 0.5, 0], [0.125, 1.5, 3.25, 6.5]])
      y = M.array([[0.0, 0.25, 0.5, 0.25], [0.25, 0.5, 0.25, 0]])
      labels = M.array([2, 1])
      %i[celu elu gelu gelu_approx gelu_fast_approx glu hard_shrink hard_tanh hardswish leaky_relu log_sigmoid
         log_softmax mish relu relu2 relu6 selu sigmoid silu softmax softmin softplus softshrink softsign step
         tanh].each { |name| check(name, x, namespace: :nn) }
      check(:prelu, x, M.ones([4]), namespace: :nn)
      %i[binary_cross_entropy cosine_similarity_loss hinge_loss huber_loss kl_div_loss l1_loss
         log_cosh_loss mse_loss smooth_l1_loss].each { |name| check(name, x, y, namespace: :losses) }
      check(:cross_entropy, x, labels, label_smoothing: 0.1, namespace: :losses)
      check(:cross_entropy, x, y, namespace: :losses)
      check(:nll_loss, x, labels, namespace: :losses)
      check(:margin_ranking_loss, x, y, M.sign(x), margin: 0.5, namespace: :losses)
      check(:gaussian_nll_loss, x, y, y + 0.1, namespace: :losses)
      check(:triplet_loss, x, y, -y, namespace: :losses)
    end
  end

  def test_approximate_gelu_half_precision_extremes
    compare do
      x = M.array([-65_504, -512, -255, 0, 255, 512, 65_504], M.float16)
      check(:gelu_approx, x, namespace: :nn)
      check(:gelu_approx_gradient, x, M.array([1, 2, 3, 4, 3, 2, 1], M.float16), namespace: :training)
    end
  end

  def test_gradients_and_optimizer_state_across_steps
    compare do
      x = M.array([[0.5, -0.25, 2.0], [1.25, -0.5, 0.125]])
      g = M.array([[0.125, 0.25, -0.75], [0.5, -0.25, 0.375]])
      check(:value_and_grad, x, g, namespace: :training)
      check(:MultiOptimizer, M.array([2.0]), M.array([1.0]), namespace: :training)
      check(:clip_grad_norm, x, g, namespace: :training)
      check(:clip_grad_norm, x.astype(M.float16) * 512, g.astype(M.float16), namespace: :training)
      %i[SGD RMSprop Adagrad AdaDelta Adam AdamW Adamax Lion Adafactor Muon].each do |name|
        check(name, x, g, learning_rate: 0.01, namespace: :training)
      end
      check(:SGD, x, g, learning_rate: 0.05, momentum: 0.9, nesterov: true, namespace: :training)
      check(:AdamW, x, g, learning_rate: 0.01, bias_correction: true, namespace: :training)
      check(:Muon, x.reshape(2, 3, 1), g.reshape(2, 3, 1), learning_rate: 0.01, namespace: :training)
    end
  end

  def test_checkpointed_training_and_quantized_inference
    compare do
      x = M.arange(8, dtype: M.float32).reshape(2, 4) / 4
      y = M.array([[0.25, 0.5], [0.75, 1.0]])
      check(:checkpointed_steps, x, y, namespace: :training)
      check_layer(:Sequential, M.tile(x, [1, 16]))
    end
  end

  def test_initializers_and_learning_rate_schedules
    compare do
      x = M.zeros([3, 4])
      check(:constant, x, value: 0.25, namespace: :init)
      check(:identity, M.zeros([3, 3]), namespace: :init)
      check(:uniform, x, low: -2.0, high: 0.5, namespace: :init)
      check(:normal, x, mean: -0.5, std: 0.25, namespace: :init)
      check(:sparse, x, sparsity: 0.5, namespace: :init)
      check(:orthogonal, x, gain: 0.75, namespace: :init)
      %i[glorot_normal glorot_uniform he_normal he_uniform].each do |name|
        check(name, M.zeros([3, 2, 4]), namespace: :init)
      end
      steps = M.arange(9)
      check(:exponential_decay, steps, init: 0.9, decay_rate: 0.5, namespace: :schedule)
      check(:step_decay, steps, init: 0.9, decay_rate: 0.5, step_size: 3, namespace: :schedule)
      check(:cosine_decay, steps, init: 0.9, decay_steps: 6, end: 0.2, namespace: :schedule)
      check(:linear_schedule, steps, init: 0.3, end: 0.6, steps: 5, namespace: :schedule)
      check(:join_schedules, steps, namespace: :schedule)
    end
  end

  def test_quantized_and_distributed_layers
    compare do
      x = (M.arange(128, dtype: M.float32) - 64).reshape(2, 64) / 16
      %i[QuantizedLinear AllToShardedLinear ShardedToAllLinear
         QuantizedAllToShardedLinear QuantizedShardedToAllLinear].each do |name|
        check_layer(name, x, input_dims: 64, output_dims: 4)
      end
      check_layer(:QuantizedEmbedding, M.array([1, 0, 2]), num_embeddings: 4, dims: 64)
      %w[mxfp4 nvfp4 mxfp8].each do |mode|
        check_layer(:QuantizedLinear, x, input_dims: 64, output_dims: 4, bias: false, mode: mode)
        check_layer(:QQLinear, x, input_dims: 64, output_dims: 4, mode: mode)
      end
    end
  end

  def test_layer_outputs_parameters_and_random_state
    compare do
      x = (M.arange(24, dtype: M.float32) - 8).reshape(2, 3, 4) / 8
      h = M.array([[0.2, 0.1], [0.0, 0.3]])
      image = x.reshape(1, 3, 4, 2)
      volume = x.reshape(1, 2, 2, 3, 2)
      %i[CELU ELU GELU GLU HardShrink HardTanh Hardswish Identity LeakyReLU LogSigmoid LogSoftmax Mish
         PReLU ReLU ReLU2 ReLU6 SELU SiLU Sigmoid Softmax Softmin Softplus Softshrink Softsign Step Tanh].each do |name|
        check_layer(name, x)
      end
      check_layer(:Linear, x, input_dims: 4, output_dims: 2)
      check_layer(:Bilinear, x, x, input1_dims: 4, input2_dims: 4, output_dims: 3)
      check_layer(:Embedding, M.array([[0, 1, 2], [1, 3, 2]]), num_embeddings: 4, dims: 3)
      check_layer(:Conv1d, x, in_channels: 4, out_channels: 4, kernel_size: 2, groups: 2)
      check_layer(:Conv2d, image, in_channels: 2, out_channels: 4, kernel_size: 2, groups: 2)
      check_layer(:Conv3d, volume, in_channels: 2, out_channels: 3, kernel_size: 2)
      [x, image, volume].each_with_index do |input, i|
        check_layer(:"ConvTranspose#{i + 1}d", input, in_channels: input.shape.last, out_channels: 2,
                    kernel_size: 2, stride: 2, padding: 1, output_padding: 1)
        check_layer(:"MaxPool#{i + 1}d", input, kernel_size: 2, stride: 1, padding: 1)
        check_layer(:"AvgPool#{i + 1}d", input, kernel_size: 2, stride: 1)
      end
      %i[RNN GRU LSTM].each do |name|
        check_layer(name, x, input_size: 4, hidden_size: 2)
        check_layer(name, x, h, input_size: 4, hidden_size: 2, bias: false)
      end
      check_layer(:Dropout, x, p: 0.3)
      check_layer(:Dropout2d, image, p: 0.3)
      check_layer(:Dropout3d, volume, p: 0.3)
      check_layer(:LayerNorm, x, dims: 4, bias: false)
      check_layer(:RMSNorm, x, dims: 4)
      check_layer(:BatchNorm, x, num_features: 4)
      check_layer(:InstanceNorm, image, dims: 2, affine: true)
      [false, true].each { |flag| check_layer(:GroupNorm, x, num_groups: 2, dims: 4, pytorch_compatible: flag) }
      check_layer(:RoPE, x, dims: 4, partial_rotary_factor: 0.5)
      check_layer(:ALiBi, x.reshape(1, 2, 3, 4))
      check_layer(:SinusoidalPositionalEncoding, x[0, 0], dims: 4)
      check(:upsample_nearest, image, [1.5, 1.25], namespace: :upsample)
      check(:upsample_linear, image, [0.75, 1.5], antialias: true, namespace: :upsample)
      check(:upsample_cubic, image, [1.25, 1.5], align_corners: true, namespace: :upsample)
      check_layer(:Upsample, image, scale_factor: 1.5)
      %w[linear cubic].each do |mode|
        check_layer(:Upsample, image, scale_factor: 1.5, mode: mode, align_corners: true)
        check_layer(:Upsample, image, scale_factor: 0.75, mode: mode, antialias: true)
      end
      check_layer(:MultiHeadAttention, x, x, x, dims: 4, num_heads: 2, bias: true)
      check_layer(:TransformerEncoderLayer, x, nil, dims: 4, num_heads: 2, mlp_dims: 8)
      check_layer(:TransformerDecoderLayer, x, x, nil, nil, dims: 4, num_heads: 2, norm_first: false)
      check_layer(:TransformerEncoder, x, nil, num_layers: 2, dims: 4, num_heads: 2, checkpoint: true)
      check_layer(:TransformerDecoder, x, x, nil, nil, num_layers: 2, dims: 4, num_heads: 2, checkpoint: true)
      check_layer(:Transformer, x, x, nil, nil, nil, dims: 4, num_heads: 2, mlp_dims: 8,
                  num_encoder_layers: 1, num_decoder_layers: 1)
    end
  end

  private

  def check_layer(name, *inputs, **options)
    check(name, *inputs, namespace: :layer, **options)
  end

  def schedule_result(name, steps, **options)
    schedules = MLX::Optimizers
    schedule = if name == :join_schedules
      schedules.join_schedules([schedules.linear_schedule(0.25, 1.0, 3), schedules.cosine_decay(1.0, 4)], [3])
    else
      schedules.public_send(name, **options)
    end
    schedule.call(steps)
  end

  def seeded
    previous = M::Random.state.dup
    M::Random.seed(1729)
    yield
  ensure
    M::Random.state.replace(previous)
  end

  def layer_result(name, *inputs, **options)
    if name == :Sequential
      layer = MLX::NN::Sequential.new(MLX::NN::Linear.new(64, 4), MLX::NN::ReLU.new)
      MLX::NN.quantize(layer, mode: "mxfp4")
    else
      layer = MLX::NN.const_get(name).new(**options)
    end
    layer.eval if name == :QQLinear # CPU kernels require packed weights.
    output = layer.call(*inputs)
    parameters = MLX::Utils.tree_flatten(layer.parameters).sort_by(&:first)
    [output, parameters, M::Random.state.first]
  end

  def checkpointed_steps(x, y)
    model = MLX::NN::Sequential.new(MLX::NN::Linear.new(4, 8), MLX::NN::Tanh.new, MLX::NN::Linear.new(8, 2))
    forward = MLX::NN::Utils.checkpoint(model)
    loss = ->(a, b) { MLX::NN::Losses.mse_loss(forward.call(a), b) }
    step = MLX::NN.value_and_grad(model, loss)
    optimizer = MLX::Optimizers::MultiOptimizer.new(
      [MLX::Optimizers::Adam.new(0.003, bias_correction: true), MLX::Optimizers::SGD.new(0.01, momentum: 0.9)],
      filters: [->(path, _) { path.end_with?(".weight") }]
    )
    3.times.map do
      value, grads = step.call(x, y)
      optimizer.update(model, MLX::NN.average_gradients(grads))
      [value, *[grads, model.parameters, optimizer.state].map { |tree| MLX::Utils.tree_flatten(tree).sort_by(&:first) }]
    end
  end

  def training(name, value, gradient, **options)
    return seeded { checkpointed_steps(value, gradient) } if name == :checkpointed_steps
    if name == :gelu_approx_gradient
      return M.grad(->(a) { (MLX::NN.gelu_approx(a) * gradient).sum }).call(value)
    end
    if name == :value_and_grad
      loss = ->(w, x) { MLX::NN.silu(M.matmul(x, w.T)).square.mean }
      return M.value_and_grad(loss, argnums: [0, 1]).call(value, gradient)
    end
    return MLX::Optimizers.clip_grad_norm([value, gradient], 0.75) if name == :clip_grad_norm

    if name == :MultiOptimizer
      rates = [0.1, 1.0].map { |rate| MLX::Optimizers::SGD.new(learning_rate: rate) }
      optimizer = MLX::Optimizers::MultiOptimizer.new(rates, filters: [->(_, g) { g.item.positive? }])
      params = { "x" => value }
      return [gradient, -gradient, gradient].map do |grad|
        grads = { "x" => grad }
        optimizer.init(grads)
        params = optimizer.apply_gradients(grads, params)
        params.fetch("x")
      end
    end

    optimizer = MLX::Optimizers.const_get(name).new(**options)
    params = { "x" => value }
    [gradient, 0.125 - gradient, -gradient].map do |grad|
      params = optimizer.apply_gradients({ "x" => grad }, params)
      params.fetch("x")
    end
  end

  def check(name, *args, namespace: :core, **options)
    @cases << [namespace, name, args, options]
  end

  def compare(device: M.default_device)
    @cases = []
    M.stream(device) do
      yield
      reference_results.zip(@cases).each do |expected, (namespace, name, args, options)|
        options = options.merge(as_array: true) if %i[allclose array_equal].include?(name)
        result = case namespace
        when :init
          seeded { MLX::NN::Init.public_send(name, **options).call(*args) }
        when :schedule
          schedule_result(name, *args, **options)
        when :layer
          seeded { layer_result(name, *args, **options) }
        when :training
          training(name, *args, **options)
        else
          MODULES.fetch(namespace).public_send(name, *args, **options)
        end
        compare_result(expected, result, "#{namespace}.#{name}")
      end
    end
  end

  def reference_results
    results = run_reference("--device", M.default_device.type.to_s, stdin_data: JSON.generate(operand(@cases)))
    assert_equal @cases.size, results.size
    results
  end

  def run_reference(*args, stdin_data: "")
    stdout, stderr, status = Open3.capture3(ENV.fetch("PYTHON", "python3"), REFERENCE, *args, stdin_data: stdin_data)
    if status.exitstatus == 77 && ENV["MLX_TEST_REQUIRE_PYTHON"] != "1"
      skip "Python MLX is unavailable (#{stderr.strip})"
    end
    assert status.success?, stderr
    response = JSON.parse(stdout)
    assert_equal M.__version__, response.fetch("version")
    response.fetch("results")
  rescue Errno::ENOENT
    raise if ENV["MLX_TEST_REQUIRE_PYTHON"] == "1"

    skip "Python is unavailable"
  end

  def operand(value)
    case value
    when M::Array
      values = [value.to_a].flatten.map do |v|
        case v
        when Complex then [v.real, v.imaginary]
        when Float then v.finite? ? v : v.to_s
        else v
        end
      end
      { dtype: value.dtype.name, shape: value.shape, values: values }
    when M::Dtype then { dtype: value.name }
    when Array then value.map { |x| operand(x) }
    when Hash then value.transform_values { |x| operand(x) }
    else value
    end
  end

  def compare_result(expected, actual, label)
    actual = actual.name.to_s.delete_suffix("_") if actual.is_a?(M::Dtype)
    case expected
    when Hash
      assert_instance_of M::Array, actual, label
      assert_equal expected.fetch("dtype"), actual.dtype.name.to_s.delete_suffix("_"), label
      assert_equal expected.fetch("shape"), actual.shape, label
      compare_result(expected.fetch("values"), [actual.to_a].flatten, label)
    when Array
      actual = [actual.real, actual.imag] if actual.is_a?(Complex)
      assert_instance_of Array, actual, label
      assert_equal expected.size, actual.size, label
      expected.zip(actual).each { |e, a| compare_result(e, a, label) }
    when Float then assert_in_delta expected, actual, 1e-5 * [1, expected.abs].max, label
    when "nan" then assert actual.nan?, label
    when "inf", "-inf" then assert_equal expected == "inf" ? 1 : -1, actual.infinite?, label
    else assert_equal expected, actual, label
    end
  end
end
