# frozen_string_literal: true

require_relative "../support/test_helper"
require_relative "../../lib/mlx"

# Use one process per group to amortize Python startup. The ordinary Ruby
# regression tests can also be run on machines without the Python package.
class PythonParityTest < Minitest::Test
  M = MLX::Core
  REFERENCE = File.expand_path("../support/parity/python_reference.py", __dir__)
  MODULES = { core: M, linalg: M::Linalg, fft: M::FFT, random: M::Random, fast: M::Fast,
              nn: MLX::NN, losses: MLX::NN::Losses }.freeze

  def test_elementwise_and_reductions
    compare do
      x = M.array([[0.125, 0.25], [0.5, 0.75]])
      y = M.array([0.5, -1.25])
      ints = M.array([[3, 1], [3, 2]])
      %i[abs sign negative positive square sqrt rsqrt reciprocal logical_not exp expm1 erf erfinv sin cos tan
         arcsin arccos arctan sinh cosh tanh arcsinh arctanh degrees radians log log2 log10 log1p
         sigmoid floor ceil trunc isnan isinf isfinite isposinf isneginf conj conjugate signbit real imag
         stop_gradient].each { |name| check(name, x) }
      check(:arccosh, x + 1)
      %i[add subtract multiply divide divmod floor_divide remainder equal not_equal less less_equal greater
         greater_equal logical_and logical_or logical_xor logaddexp arctan2 power minimum maximum
         isclose array_equal allclose].each { |name| check(name, x, y) }
      %i[bitwise_and bitwise_or bitwise_xor left_shift right_shift].each { |name| check(name, ints, 1) }
      check(:bitwise_invert, ints)
      %i[add multiply power divide].each { |name| check(name, x.astype(M.float16), 0.5) }
      %i[count_nonzero minmax sum prod mean max min any all argmin argmax logsumexp median].each do |name|
        check(name, x, axis: -1, keepdims: true)
      end
      %i[var std].each { |name| check(name, x, axis: [0, 1], correction: 1) }
      %i[cumsum cumprod].each { |name| check(name, ints, axis: 0, dtype: M.int64, inclusive: false) }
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
      %i[zeros ones].each { |name| check(name, [2, 3], dtype: M.float16) }
      %i[zeros_like ones_like].each { |name| check(name, x, dtype: M.float32) }
      check(:full_like, x, 1.25, dtype: M.float16)
      check(:eye, 3, 4, k: 1)
      check(:tri, 3, 4, k: -1)
      %i[bartlett blackman hamming hanning].each { |name| check(name, 8) }
      check(:flatten, x)
      check(:reshape, x, [2, -1])
      check(:unflatten, x, -1, [2, 2])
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

  def test_linalg_and_fourier_transforms
    compare do
      a = M.array([[3.0, 1], [1, 2]])
      b = M.array([3.0, 2])
      %i[det slogdet inv pinv matrix_transpose norm matrix_norm eigvalsh cholesky].each do |name|
        check(name, a, namespace: :linalg)
      end
      check(:cholesky_inv, M::Linalg.cholesky(a, upper: true), upper: true, namespace: :linalg)
      check(:eigvalsh, a, UPLO: "U", namespace: :linalg)
      check(:solve, a, b, namespace: :linalg)
      check(:solve_triangular, a, b, upper: true, namespace: :linalg)
      check(:svd, a, compute_uv: false, namespace: :linalg)
      check(:vector_norm, a, ord: 1, axis: 1, keepdims: true, namespace: :linalg)
      check(:matmul, a, b, namespace: :linalg)
      check(:vecdot, a, a, namespace: :linalg)
      %i[trace diagonal].each { |name| check(name, M.stack([a, a]), offset: 1, namespace: :linalg) }
      %i[fft ifft rfft irfft hfft ihfft].each { |name| check(name, a, n: 4, norm: "ortho", namespace: :fft) }
      %i[fft2 ifft2 rfft2 irfft2 fftn ifftn rfftn irfftn].each do |name|
        check(name, a, axes: [0, 1], norm: "forward", namespace: :fft)
      end
      %i[fftshift ifftshift].each { |name| check(name, a, axes: 0, namespace: :fft) }
      %i[fftfreq rfftfreq].each { |name| check(name, 5, d: 0.5, namespace: :fft) }
      check(:stft, M.arange(10, dtype: M.float32), n_fft: 4, hop_length: 2, namespace: :fft)
    end
  end

  def test_random_with_explicit_keys
    compare do
      r = :random
      key = M::Random.key(42)
      check(:key, 42, namespace: r)
      check(:split, key, num: 3, namespace: r)
      check(:uniform, -1.5, 0.3, shape: [2, 3], key: key, namespace: r)
      %i[normal laplace].each { |name| check(name, [2, 2], loc: -0.5, scale: 2.0, key: key, namespace: r) }
      check(:randint, -4, 5, shape: [6], key: key, namespace: r)
      check(:bernoulli, 0.6, shape: [6], key: key, namespace: r)
      check(:truncated_normal, -1.5, 0.5, shape: [6], key: key, namespace: r)
      check(:gumbel, shape: [6], key: key, namespace: r)
      check(:permutation, M.arange(9).reshape(3, 3), axis: 1, key: key, namespace: r)
      check(:categorical, M.ones([2, 4]), num_samples: 3, key: key, namespace: r)
      check(:multivariate_normal, M.zeros([2]), M.eye(2), shape: [2], key: key, namespace: r)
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
      check(:cross_entropy, x.reshape(4, 4), M.arange(4), namespace: :fast)
      q = M.ones([1, 2, 1, 2])
      g = M.ones([1, 2, 1])
      check(:gated_delta_update, q, q, q, g, g, state_at: 1, namespace: :fast)
      weights = M.arange(128, dtype: M.float32).reshape(2, 64) / 16.0
      %w[affine mxfp4 mxfp8 nvfp4].each do |mode|
        check(:quantize, weights, mode: mode)
        packed = M.quantize(weights, mode: mode)
        check(:dequantize, *packed, mode: mode)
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

  def test_gradients_and_optimizer_state_across_steps
    compare do
      x = M.array([[0.5, -0.25, 2.0], [1.25, -0.5, 0.125]])
      g = M.array([[0.125, 0.25, -0.75], [0.5, -0.25, 0.375]])
      check(:value_and_grad, x, g, namespace: :training)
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

  private

  def training(name, value, gradient, **options)
    if name == :value_and_grad
      loss = ->(w, x) { MLX::NN.silu(M.matmul(x, w.T)).square.mean }
      return M.value_and_grad(loss, argnums: [0, 1]).call(value, gradient)
    end
    return MLX::Optimizers.clip_grad_norm([value, gradient], 0.75) if name == :clip_grad_norm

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

  def compare
    @cases = []
    M.stream(M.cpu) do
      yield
      reference_results.zip(@cases).each do |expected, (namespace, name, args, options)|
        options = options.merge(as_array: true) if %i[allclose array_equal].include?(name)
        result = if namespace == :training
          training(name, *args, **options)
        else
          MODULES.fetch(namespace).public_send(name, *args, **options)
        end
        compare_result(expected, result, "#{namespace}.#{name}")
      end
    end
  end

  def reference_results
    stdout, stderr, status = Open3.capture3(ENV.fetch("PYTHON", "python3"), REFERENCE,
                                             stdin_data: JSON.generate(operand(@cases)))
    skip "Python MLX is unavailable (#{stderr.strip})" if status.exitstatus == 77
    assert status.success?, stderr
    response = JSON.parse(stdout)
    assert_equal M.__version__, response.fetch("version")
    results = response.fetch("results")
    assert_equal @cases.size, results.size
    results
  rescue Errno::ENOENT
    skip "Python is unavailable"
  end

  def operand(value)
    case value
    when M::Array then { dtype: value.dtype.name, shape: value.shape, values: value.to_a }
    when M::Dtype then { dtype: value.name }
    when Array then value.map { |x| operand(x) }
    when Hash then value.transform_values { |x| operand(x) }
    else value
    end
  end

  def compare_result(expected, actual, label)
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
