# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class NamedArgumentsTest < Minitest::Test
  M = MLX::Core

  def test_view_signatures_preserve_streams_and_keyword_conflicts
    x = M.arange(12)
    stream = M.new_stream(M.cpu)
    a = M.reshape(x, shape: [2, 2, 3], stream: stream)
    assert_equal [2, 2, 3], a.shape
    assert_equal [3, 2, 2], M.transpose(a).shape
    expected = M.transpose(a, [1, 2, 0]).to_a
    assert_equal expected, M.permute_dims(a, axes: [1, 2, 0], stream: stream).to_a
    assert_equal expected, a.transpose(1, 2, 0, stream: stream).to_a
    assert_raises(ArgumentError) { M.reshape(a, [12], shape: [12]) }
    assert_raises(ArgumentError) { M.transpose(a, nil, axes: [0, 1, 2]) }
    assert_raises(ArgumentError) { M.permute_dims(a, axes: [0, 1, 2], axis: 0) }
  end

  def test_unflatten_infers_one_dimension
    x = M.arange(6).reshape(2, 3)
    assert_equal [2, 1, 3], M.unflatten(x, -1, [1, -1]).shape
    assert_equal x.reshape(2, 3, 1).to_a, M.unflatten(x, axis: 1, shape: [-1, 1]).to_a
    assert_raises(ArgumentError) { M.unflatten(x, 1, [1, -2]) }
    assert_raises(RuntimeError) { M.unflatten(x, 1, [-1, -1]) }
    assert_raises(RuntimeError) { M.unflatten(x, 1, [2, -1]) }
  end

  def test_creation_and_arithmetic
    x = M.ones(shape: [2, 2], dtype: M.float16)
    y = M.full(shape: [2, 2], vals: 2, dtype: M.float16)
    assert_equal y.to_a, M.add(b: 1, a: x).to_a
    assert_equal x.to_a, M.subtract(y, b: 1).to_a
    assert_equal [2, 3, 4], M.arange(start: 2, stop: 5).to_a
    assert_equal [2, 4], M.arange(2, stop: 5, step: 2).to_a
    assert_equal [0, 1], M.arange(stop: 2).to_a
    assert_equal [0, 1], M.arange(2, nil).to_a
    assert_equal [0.0, 0.5], M.linspace(start: 0, stop: 1, num: 2, endpoint: false).to_a
    assert_equal [0.0, 0.5], M.linspace(0, 1, 2, false, M.float16, M.cpu).to_a
    assert_equal M.float16, M.linspace(0, 1, 2, M.float16).dtype
    assert M.allclose(M.array([0.0, 1, 0]), M.hanning(M: 3))
    assert_equal [2, 2], M.eye(n: 2).shape
    assert_equal [2, 1, 2], M.unflatten(y, axis: 1, shape: [1, 2]).shape
    assert_equal [2, 2], M.broadcast_to(x[0], shape: [2, 2]).shape
    assert_equal [1, 1], M.take(x, indices: M.array(0), axis: 1).to_a
    assert M.can_cast(from_: M.float16, to: M.float32)
    assert M.isdtype(dtype: M.float32, kind: "real floating")
    assert M.issubdtype(arg1: M.float16, arg2: M.floating)
  end

  def test_namespaces_and_transforms
    x = M.eye(2)
    assert_equal x.to_a, M::Linalg.solve(a: x, b: x, stream: M.cpu).to_a
    assert_equal M::FFT.fft(x).to_a, M::FFT.fft(a: x, axis: 1).to_a
    r = M::Random
    key = r.key(seed: 1)
    assert_equal [3, 2], r.split(key: key, num: 3).shape
    assert_equal [2], r.randint(low: 0, high: 4, key: key, shape: [2]).shape
    assert_equal x.to_a, M::Distributed.all_sum(x: x).to_a
    assert_equal [2, 2], M::Fast.layer_norm(x: x, weight: nil, bias: nil, eps: 1e-5).shape
    assert_equal [1, 1], M.grad(fun: ->(a) { a.sum }).call(x[0]).to_a
    assert_equal M.cpu, M.stream(s: M.cpu) { M.default_device }
    assert M.is_available(device: M.cpu)
    assert_equal 1, M.device_count(device_type: :cpu)
  end

  def test_attention_and_norm_signatures_accept_mixed_inputs
    x = M.arange(16, dtype: M.float32).reshape(1, 1, 2, 8)
    weight = M.ones([8])
    s = M.new_stream(M.cpu)
    assert_equal M.rms_norm(x, weight, 1e-5, s).to_a,
                 M::Fast.rms_norm(weight: weight, x: x, eps: 1e-5, stream: s).to_a
    assert_equal M.rope(x, 8, false, 10_000, 1, 2, nil, s).to_a,
                 M::Fast.rope(a: x, dims: 8, offset: 2, base: 10_000, stream: s).to_a
    expected = M.scaled_dot_product_attention(x, x, x, 0.5, "causal", nil, s)
    actual = M::Fast.scaled_dot_product_attention(x, v: x, k: x, scale: 0.5, mask: "causal", stream: s)
    assert_equal expected.to_a, actual.to_a
    assert_raises(ArgumentError) { M.rope(x, 8, dims: 8) }
    assert_raises(ArgumentError) { M.rope(dims: 8, offset: 2) }
    assert_raises(ArgumentError) { M.rms_norm(x, x: x) }
    assert_raises(ArgumentError) { M.layer_norm(x, weight, weight: weight) }
    assert_raises(ArgumentError) { M.scaled_dot_product_attention(x, v: x) }
    assert_raises(ArgumentError) { M.scaled_dot_product_attention(x, x, x, unknown: true) }
  end

  def test_random_positional_arguments_and_streams
    random = M::Random
    key = random.key(12)
    before = random.state.first
    assert M.array_equal(random.split(key, 3, M.cpu), random.split(key: key, num: 3))
    assert M.array_equal(random.uniform(-1, 2, [3], M.float16, key, M.cpu),
                         random.uniform(low: -1, high: 2, shape: [3], dtype: M.float16, key: key))
    assert M.array_equal(random.randint(-1, 2, [3], M.int32, key, M.cpu),
                         random.randint(-1, 2, shape: [3], key: key))
    logits = M.ones([2, 4])
    samples = random.categorical(logits, -1, nil, 3, key, M.cpu)
    assert_equal [2, 3], samples.shape
    assert M.array_equal(samples, M.categorical(logits, -1, 3, key))
    assert M.array_equal(samples, random.categorical(logits, -1, nil, num_samples: 3, key: key))
    assert_raises(ArgumentError) { random.categorical(logits, -1, [2], 3) }
    assert_raises(ArgumentError) { random.normal([2], shape: [4]) }
    assert_same before, random.state.first
  end

  def test_named_quantization_and_io
    w = M.ones([2, 64])
    packed, scales, biases = M.quantize(w)
    assert_equal w.to_a, M.dequantize(packed, scales: scales, biases: biases).to_a
    product = M.quantized_matmul(w, packed, scales: scales, biases: biases)
    assert_equal [[64, 64], [64, 64]], product.to_a
    Dir.mktmpdir do |dir|
      path = File.join(dir, "x.npy")
      M.save(file: path, arr: w)
      assert M.array_equal(a: w, b: M.load(path))
    end
  end

  def test_invalid_and_duplicate_parameters
    assert_raises(ArgumentError) { M.add(1, a: 2, b: 3) }
    assert_raises(ArgumentError) { M.add(a: 2) }
    assert_raises(ArgumentError) { M.arange(0, start: 2, stop: 3) }
    assert_raises(ArgumentError) { M.arange(start: 2) }
    assert_raises(ArgumentError) { M.take(a: M.arange(3), indices: M.array(2)) }
    assert_raises(ArgumentError) { M.ones(2, shape: 3) }
  end
end
