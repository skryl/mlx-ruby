# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

# Reference values use mlx==0.33.0 on CPU. Keep this suite runnable without Python.
class Mlx033Test < Minitest::Test
  M = MLX::Core

  def setup
    TestSupport.build_native_extension!
    @x = M.array([1.0, 2, 3, 4])
    @a = @x.reshape(2, 2)
  end

  def test_shape_and_dtype_inference
    assert_equal :int32, M.arange(4).dtype.name
    assert_equal :float32, M.arange(4.0).dtype.name
    assert_equal [1, 3, 5], M.arange(1, 6, step: 2, dtype: M.int64).to_a
    assert_equal [2], M.zeros(2, dtype: M.float16).shape
    assert_equal :int64, M.array(2**31).dtype.name
    assert_equal [1, 2], M.array([true, 2]).to_a
    assert_equal [1 + 2i, 3 + 0i], M.array([1 + 2i, 3]).to_a
    assert_equal :float16, (M.ones(3, M.float16) + 0.1).dtype.name
    assert_equal :float16, M.result_type(M.float16, 0.1).name
    assert_equal :float64, M.full_like(@x, 2, dtype: M.float64, stream: M.cpu).dtype.name
    assert_equal [0.0, 0.25, 0.5, 0.75], M.linspace(0, 1, 4, endpoint: false).to_a
    assert_equal [2, 2], @x.reshape(-1, 2).shape
    assert_raises(ArgumentError) { M.ones([-1, 3]) }
  end

  def test_dtype_categories_and_constants
    assert M.issubdtype(M.complex64, M.complexfloating)
    assert M.issubdtype(M.complex64, M.inexact)
    assert M.issubdtype(M.bfloat16, M.floating)
    assert M.issubdtype(M.int16, M.signedinteger)
    assert M.issubdtype(M.uint16, M.unsignedinteger)
    assert M.issubdtype(M.uint64, M.number)
    assert M.issubdtype(M.bool_, M.generic)
    refute M.issubdtype(M.int8, M.inexact)
    refute M.issubdtype(M.uint8, M.signedinteger)
    assert_equal Math::PI, M.pi
    assert_in_delta 0.5772156649015329, M.euler_gamma, 1e-15
    assert_nil M.newaxis
    assert_equal [1, 4], @x[M.newaxis].shape
  end

  def test_array_api_and_copy_contract
    assert_equal "0.33.0", M.__version__
    assert_equal "2025.12", M.__array_api_version__
    assert_same M, @a.__array_namespace__
    assert_raises(NotImplementedError) { @a.__array_namespace__(api_version: "2025.12") }
    info = M.__array_namespace_info__
    assert_includes info.devices, M.default_device
    assert_equal M.int32, info.default_dtypes.fetch("indexing")
    assert_equal %w[float32 float64], info.dtypes(device: M.cpu, kind: "real floating").keys
    assert_equal 32, M.finfo(M.complex64).bits
    assert_equal 8, M.iinfo(M.uint8).bits
    assert M.isdtype(M.uint8, ["bool", "unsigned integer"])
    refute M.can_cast(M.float32, M.int32)
    assert_same @x, M.asarray(@x, copy: false)
    refute_same @x, M.asarray(@x, copy: true)
    assert_raises(ArgumentError) { M.asarray(@x, dtype: M.int32, copy: false) }
    assert_raises(ArgumentError) { M.asarray([1], copy: false) }
    assert_equal [[1.0, 3.0], [2.0, 4.0]], @a.mT.to_a
    assert_equal [2.0, 4.0], @a.mT[1].to_a
    assert_equal 3 + 2i, M.array(3 + 2i).__complex__
  end

  def test_scalar_comparisons_can_stay_in_the_graph
    %i[allclose array_equal].each do |name|
      assert_equal false, M.public_send(name, @x, @x + 1)
      predicate = M.public_send(name, @x, @x, as_array: true)
      assert_equal M.bool_, predicate.dtype
      assert_equal [], predicate.shape
      assert_equal true, predicate.item
      compiled = M.compile(->(a, b) { M.public_send(name, a, b) })
      assert_equal false, compiled.call(@x, @x + 1).item
      assert_equal true, compiled.call(@x, @x).item
    end
  end

  def test_native_mean_handles_empty_and_multiple_axes
    x = M.arange(8).reshape(2, 2, 2)
    unchanged = M.mean(x, axis: [])
    assert_equal M.float32, unchanged.dtype
    assert_equal x.to_a, unchanged.to_a
    assert_equal [[[2.5], [4.5]]], x.mean(axis: [0, -1], keepdims: true, stream: M.cpu).to_a
    assert_raises(ArgumentError) { M.mean(x, axis: [2, -1]) }
  end

  def test_sort_search_and_differences
    data = M.array([3, 1, 3, 2])
    output = M.unique(data, size: 4, return_index: true, return_inverse: true,
                     return_counts: true, fill_value: -1)
    assert_equal [[1, 2, 3, -1], [1, 3, 0, 1], [2, 0, 2, 1], [1, 1, 2, 0]], output.map(&:to_a)
    assert_equal 2, M.searchsorted(@x, 2, side: :right).item
    assert_equal [0, 1, 3], M.searchsorted(@x, M.array([0, 2, 4])).to_a
    assert_equal [1, 1, 1, 1], M.diff(@x, prepend: M.array([0])).to_a
    assert_equal [[2, 1], [4, 3]], M.flip(@a, axis: -1).to_a
    assert_equal [[1, 3], [2, 4]], M.unstack(@a, axis: 1).map(&:to_a)
    assert_raises(ArgumentError) { M.flip(@x, axis: 0, axes: 0) }
  end

  def test_reductions
    assert_equal [[1, 3], [2, 4]], M.minmax(@a, axis: 1).map(&:to_a)
    assert_equal [[3]], M.count_nonzero(@a - 1, axis: [0, 1], keepdims: true).to_a
    assert_equal [[4, 6]], @a.sum(axis: 0, keepdims: true).to_a
    assert_equal [0.5, 0.5], @a.var(axis: 1, correction: 1).to_a
    cs = @a.cumsum(axis: 0, reverse: true, inclusive: false, dtype: M.float64, stream: M.cpu)
    assert_equal :float64, cs.dtype.name
    assert_equal [[3, 4], [0, 0]], cs.to_a
    assert_equal [[3, 0], [4, 0]], M.transpose(cs, stream: M.cpu).to_a
    assert_equal [true, false], M.logical_xor(M.array([true, false]), false).to_a
    assert_equal [true, false, false], M.signbit(M.array([-0.0, 0.0, 1.0])).to_a
    assert_equal [-2, 1], M.trunc(M.array([-2.7, 1.7])).to_a
  end

  def test_fft_and_time_frequency_transforms
    fft = M::FFT.fft(@x, norm: :ortho)
    assert_equal [5 + 0i, -1 + 1i, -1 + 0i, -1 - 1i], fft.to_a
    assert_equal @x.to_a, M::FFT.ifft(fft, norm: "ortho").real.to_a
    assert_equal @a.to_a, M::FFT.irfft2(M::FFT.rfft2(@a, norm: :forward), norm: :forward).to_a
    assert_equal @x.to_a, M.hfft(M.ihfft(@x)).to_a
    spectrogram = M::FFT.stft(@x, n_fft: 4, hop_length: 1)
    assert_equal [3, 5], spectrogram.shape
    assert_equal [8, 8, 10, 12, 12], spectrogram[0].real.to_a
    assert_equal @x.to_a, M::FFT.istft(spectrogram, n_fft: 4, hop_length: 1, length: 4).to_a
    assert_equal [0.0, 0.25, -0.5, -0.25], M::FFT.fftfreq(4).to_a
    assert_equal [0, 1, 0], M.bartlett(3).to_a
    assert_in_delta 1, M.blackman(5)[2].item, 1e-6
    assert_raises(ArgumentError) { M.fft(@x, norm: "invalid") }
  end

  def test_linalg
    assert_in_delta(-2, M::Linalg.det(@a, stream: M.cpu).item, 1e-5)
    sign, logabsdet = M::Linalg.slogdet(@a, stream: M.cpu)
    assert_equal(-1, sign.item)
    assert_in_delta Math.log(2), logabsdet.item, 1e-5
    assert_in_delta Math.sqrt(30), M::Linalg.matrix_norm(@a).item, 1e-5
    assert_equal [3, 7], M::Linalg.vector_norm(@a, ord: 1, axis: -1).to_a
    assert_equal [5, 25], M::Linalg.vecdot(@a, @a).to_a
    assert_equal [1, 4], M::Linalg.diagonal(@a).to_a
    assert_equal 5, M::Linalg.trace(@a).item
  end

  def test_compiled_random_state_follows_the_calling_thread
    random = M::Random
    state = random.state
    parent_key = state.first
    assert_equal 1, state.length
    assert_equal [parent_key], state.to_a
    assert_same parent_key, state[-1]
    assert_raises(IndexError) { state[1] }

    [state, [{ unused: M.array(0.0) }, state]].each do |captured|
      sample = M.compile(-> { random.uniform(shape: [10]) }, inputs: captured, outputs: captured)
      worker_state, a, b, c, d, reset = Thread.new do
        samples = M.stream(M.cpu) do
          [42, nil, 42, 1234].map do |seed|
            random.seed(seed) if seed
            sample.call.to_a
          end
        end
        key = random.state.first
        M.clear_streams
        [random.state, *samples, !key.equal?(random.state.first)]
      end.value
      assert_same state, worker_state
      refute_equal a, b
      assert_equal a, c
      refute_equal a, d
      assert reset
      assert_same parent_key, state.first
    end
  end

  def test_random_state_alongside_other_captured_outputs
    saved = M::Random.state.dup
    counter = { value: M.array(0) }
    state = [counter, M::Random.state]
    step = M.compile(lambda {
      counter[:value] += 1
      M::Random.uniform(shape: [2])
    }, inputs: state, outputs: state)
    3.times { step.call }
    M.eval(state)
    assert_equal 3, counter[:value].item
    bytes = M.get_array_buffer_size(M::Random.state[0])
    assert_operator bytes, :>, 0
    assert_equal bytes, M.get_array_buffer_size(nested: [M::Random.state])
    assert_equal bytes + M.get_array_buffer_size(counter), M.get_array_buffer_size(state)
  ensure
    M::Random.state.replace(saved)
  end

  def test_random_state_and_explicit_key
    old = M::Random.state.dup
    M::Random.seed(42)
    key = M::Random.state.first
    explicit = M::Random.normal([2], key: key)
    assert_same key, M::Random.state.first
    assert_equal explicit.to_a, M::Random.normal([2], key: key).to_a
    sample = M::Random.normal([2]).to_a
    assert_in_delta 1.705842, sample[0], 1e-6
    assert_in_delta(-0.244885, sample[1], 1e-6)
    refute_equal key.to_a, M::Random.state.first.to_a
    M.seed(42)
    assert_equal sample, M.normal(shape: [2]).to_a
  ensure
    M::Random.state.replace(old)
  end

  def test_state_is_restored_on_error
    initial = M.get_printoptions
    assert_raises(RuntimeError) do
      M.printoptions(precision: 2) do
        assert_equal 2, M.get_printoptions.precision
        raise "abort"
      end
    end
    assert_equal initial, M.get_printoptions
    key = "MLX_RUBY_CONFIG_TEST"
    M::Config.update(key, 3)
    assert_raises(RuntimeError) do
      M::Config.scoped_update(MLX_RUBY_CONFIG_TEST: 7) do
        assert_equal 7, M::Config.get(key)
        raise "abort"
      end
    end
    assert_equal 3, M::Config.get(key)
  end

  def test_compiled_state_is_read_and_updated_on_every_call
    state = { counter: [M.array(0)] }
    increment = M.compile(->(x) { state[:counter][0] += x }, inputs: state, outputs: state)
    assert_equal 1, increment.call(M.array(1)).item
    assert_equal 3, increment.call(M.array(2)).item
    assert_equal 3, state[:counter][0].item
    state[:counter][0] = M.array(10)
    assert_equal 14, increment.call(M.array(4)).item
  end

  def test_export_metadata_and_imported_execution
    Dir.mktmpdir do |dir|
      path = File.join(dir, "double.mlxfn")
      M.export_function(path, ->(x) { x + x }, @x, metadata: "double")
      double, metadata = M.import_function(path, return_metadata: true)
      assert_equal "double", metadata
      assert_equal [2, 4, 6, 8], double.call(@x).to_a
    end
  end

  def test_export_round_trips_evaluated_noncontiguous_weights
    weight = M.arange(12, dtype: M.float32).reshape(4, 3).T
    bias = M.arange(8, dtype: M.float32)[(1...8).step(2)]
    M.eval(weight, bias)
    x = M.ones([2, 3])
    Dir.mktmpdir do |dir|
      path = File.join(dir, "linear.mlxfn")
      M.export_function(path, ->(a) { M.matmul(a, weight) + bias }, x, metadata: "linear")
      imported, metadata = M.import_function(path, return_metadata: true)
      assert_equal "linear", metadata
      assert_equal [[4, 15, 26, 37]] * 2, imported.call(x).to_a
    end
  end
end
