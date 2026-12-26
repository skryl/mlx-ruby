# frozen_string_literal: true

require "json"
require "open3"
require "stringio"
require "tmpdir"
require_relative "test_helper"

class Phase287ExportOnnxRuntimeParityTest < Minitest::Test
  PY_RUN_ONNX = <<~PY.freeze
    import json
    import sys

    import numpy as np
    import onnx
    import onnxruntime as ort

    model_path = sys.argv[1]
    feeds = json.loads(sys.argv[2])

    onnx.checker.check_model(model_path, full_check=True)
    model = onnx.load(model_path, load_external_data=False)
    input_types = {
      item.name: onnx.helper.tensor_dtype_to_np_dtype(item.type.tensor_type.elem_type)
      for item in model.graph.input
    }
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    runtime_inputs = {}
    for inp in session.get_inputs():
      value = feeds[inp.name]
      runtime_inputs[inp.name] = np.array(value, dtype=input_types[inp.name])

    outputs = session.run(None, runtime_inputs)
    print(json.dumps([out.tolist() for out in outputs]))
  PY

  def setup
    TestSupport.build_native_extension!
    $LOAD_PATH.unshift(File.join(RUBY_ROOT, "lib"))
    require "mlx"
    @previous_device = MLX::Core.default_device
    MLX::Core.set_default_device(MLX::Core.cpu)
    skip "python onnx module is required for phase287 tests" unless python_module_available?("onnx")
    skip "python onnxruntime module is required for phase287 tests" unless python_module_available?("onnxruntime")
  end

  def teardown
    MLX::Core.set_default_device(@previous_device) if defined?(@previous_device) && @previous_device
    $LOAD_PATH.delete(File.join(RUBY_ROOT, "lib"))
  end

  def test_exported_onnx_executes_with_expected_output_for_exp_add
    x = MLX::Core.array([1.0, 2.0], MLX::Core.float32)
    y = MLX::Core.array([3.0, 4.0], MLX::Core.float32)
    fun = lambda do |x_arg, y:|
      MLX::Core.add(MLX::Core.exp(x_arg), y)
    end
    payload = JSON.parse(MLX::ONNX.export_graph_ir_json(fun, x, y: y))
    expected = MLX::Core.add(MLX::Core.exp(x), y).to_a

    result = run_exported_onnx(payload, {
      payload.fetch("inputs")[0].fetch("name") => x.to_a,
      payload.fetch("inputs")[1].fetch("name") => y.to_a
    })
    assert_nested_close(expected, result.first)
  end

  def test_exported_onnx_executes_with_initializer_constants
    payload = {
      "ir_version" => 1,
      "shapeless" => false,
      "inputs" => [{ "name" => "x", "shape" => [2], "dtype" => "float32" }],
      "keyword_inputs" => [],
      "outputs" => [{ "name" => "z", "shape" => [2], "dtype" => "float32" }],
      "constants" => [{ "name" => "c", "shape" => [2], "dtype" => "float32", "values" => [10.0, 20.0] }],
      "nodes" => [{ "op" => "Add", "inputs" => %w[x c], "outputs" => ["z"] }]
    }

    x = [1.0, 2.0]
    result = run_exported_onnx(payload, { "x" => x })
    expected = [11.0, 22.0]
    assert_nested_close(expected, result.first)
  end

  def test_masked_argmax_indices_can_feed_gather_elements
    mx = MLX::Core
    x = mx.array([[1.0, 0.0, 2.0], [-2.0, 0.0, -1.0]])
    fun = lambda do |values|
      masked = mx.where(mx.not_equal(values, 0.0), values, -Float::INFINITY)
      indices = mx.argmax(masked, axis: 1, keepdims: true)
      mx.take_along_axis(values, indices, axis: 1)
    end
    payload = JSON.parse(MLX::ONNX.export_graph_ir_json(fun, x))
    input = payload.fetch("inputs").first.fetch("name")

    assert_nested_close [[2.0], [-1.0]], run_exported_onnx(payload, { input => x.to_a }).first
  end

  def test_narrow_min_max_preserve_integer_values
    mx = MLX::Core
    x = mx.array([-129.0, 33.0, 132.0])
    fun = lambda do |values|
      a = values.astype(mx.int16)
      clipped = mx.maximum(mx.minimum(a, mx.array(128, mx.int16)), mx.array(-128, mx.int16))
      clipped.astype(mx.float32)
    end
    payload = JSON.parse(MLX::ONNX.export_graph_ir_json(fun, x))
    input = payload.fetch("inputs").first.fetch("name")

    assert_nested_close [-128, 33, 128], run_exported_onnx(payload, { input => x.to_a }).first
  end

  def test_bfloat16_round_trip_preserves_rounding
    mx = MLX::Core
    x = mx.array([1.00390625, 1.01171875, -0.999, 257.0])
    fun = ->(a) { a.astype(mx.bfloat16).astype(mx.float32) }
    expected = fun.call(x).to_a
    refute_equal x.to_a, expected

    payload = JSON.parse(MLX::ONNX.export_graph_ir_json(fun, x))
    input = payload.fetch("inputs").first.fetch("name")
    assert_equal expected, run_exported_onnx(payload, { input => x.to_a }).first
  end

  def test_direct_binary_weights_match_graph_ir_for_each_float_dtype
    mx = MLX::Core
    x = mx.array([[1.0, 2.0, 3.0]])
    Dir.mktmpdir do |dir|
      path = File.join(dir, "model.onnx")
      [mx.float16, mx.bfloat16, mx.float32, mx.float64].each do |dtype|
        w = mx.array([[0.25, 1.0, 3.0], [-1.5, -2.0, 2.25]], dtype)
        fn = ->(a) { mx.matmul(a, w.T.astype(mx.float32)) }
        graph = MLX::ONNX.export_graph_ir_json(fn, x)
        MLX::ONNX.graph_ir_to_onnx(path, graph)
        expected = File.binread(path)

        MLX::ONNX.export_onnx(path, fn, x)
        assert_equal expected, File.binread(path), "mismatched #{dtype.name} initializer"

        MLX::ONNX.export_onnx(path, fn, x, external_data: true, external_data_size_threshold: 0)
        input = JSON.parse(graph).fetch("inputs").first.fetch("name")
        result = run_model(path, { input => x.to_a })
        assert_nested_close [[11.25, 1.25]], result.first
      end
    end
  end

  def test_mlx_033_arithmetic_and_search
    mx = MLX::Core
    x = mx.array([-4.0, -0.0, 0.0, 2.0, 3.0])
    y = mx.array([-2.0, 0.0, 4.0])
    fun = lambda do |a, b|
      [mx.floor_divide(a, 3.0), mx.signbit(a), mx.searchsorted(a, b, side: :right)]
    end

    report = MLX::ONNX.export_onnx_compatibility_report(fun, x, y)
    assert_empty report.fetch("unsupported_ops")
    payload = MLX::ONNX.export_graph_ir(fun, x, y)
    names = payload.fetch("inputs").map { |tensor| tensor.fetch("name") }
    feeds = names.zip([x.to_a, y.to_a]).to_h
    assert_equal fun.call(x, y).map(&:to_a), run_exported_onnx(payload, feeds)
  end

  def test_unique_preserves_integer_outputs
    mx = MLX::Core
    x = mx.array([3, 1, 3, 2])
    fun = lambda do |a|
      mx.unique(a, size: 4, return_counts: true, return_index: true, return_inverse: true, fill_value: -1)
    end
    payload = MLX::ONNX.export_graph_ir(fun, x)
    feeds = { payload.fetch("inputs").first.fetch("name") => x.to_a }
    assert_equal fun.call(x).map(&:to_a), run_exported_onnx(payload, feeds)
  end

  def test_keyed_random_export_uses_the_runtime_key
    random = MLX::Core::Random
    fun = ->(key) { random.uniform(shape: [5], key: key) }
    payload = MLX::ONNX.export_graph_ir(fun, random.key(42))
    key = random.key(7)
    feeds = { payload.fetch("inputs").first.fetch("name") => key.to_a }
    assert_equal fun.call(key).to_a, run_exported_onnx(payload, feeds).first
  end

  def test_block_masked_matrix_product_with_a_partial_block
    mx = MLX::Core
    x = mx.ones([2, 35])
    weights = mx.ones([35, 3])
    mx.eval(weights)
    trace = ->(a, mask) { mx.block_masked_mm(a, weights, block_size: 32, mask_lhs: mask) }
    graph = MLX::ONNX.export_graph_ir(trace, x, mx.array([[true, false]]))
    names = graph.fetch("inputs").map { |item| item.fetch("name") }
    feeds = names.zip([x.to_a, [[false, true]]]).to_h
    assert_nested_close [[3.0] * 3] * 2, run_exported_onnx(graph, feeds).first
  end

  def test_grouped_matrix_product_with_an_empty_group
    mx = MLX::Core
    x = mx.arange(12).reshape(4, 3).astype(mx.float32)
    w = mx.ones([3, 2])
    weights = mx.stack([w, w * 2, -w])
    mx.eval(weights)
    trace = ->(a, offsets) { mx.grouped_mm(a, weights, token_offsets: offsets) }
    graph = MLX::ONNX.export_graph_ir(trace, x, mx.array([0, 1, 3]))
    inputs = graph.fetch("inputs").map { |item| item.fetch("name") }
    feeds = inputs.zip([x.to_a, [0, 2, 2]]).to_h
    expected = [[3, 3], [12, 12], [-21, -21], [-30, -30]]
    assert_nested_close expected, run_exported_onnx(graph, feeds).first
  end

  def test_gather_qqmm_with_packed_weights
    mx = MLX::Core
    x = mx.ones([1, 1, 32])
    w = mx.ones([32, 32])
    packed, scales = mx.quantize(mx.stack([w, -w]), mode: "mxfp8")
    mx.eval(packed, scales)
    trace = lambda do |a, indices|
      mx.gather_qqmm(a, packed, scales, rhs_indices: indices, mode: "mxfp8")
    end
    graph = MLX::ONNX.export_graph_ir(trace, x, mx.array([0, 1]))
    names = graph.fetch("inputs").map { |item| item.fetch("name") }
    feeds = names.zip([x.to_a, [1, 0]]).to_h
    assert_nested_close [[[-32.0] * 32], [[32.0] * 32]], run_exported_onnx(graph, feeds).first
  end

  def test_one_bit_quantization_and_inferred_unflatten
    mx = MLX::Core
    x = mx.arange(64).reshape(2, 32).astype(mx.float32)
    trace = lambda do |a|
      packed, scales, biases = mx.quantize(a, group_size: 32, bits: 1)
      y = mx.quantized_matmul(a, packed, scales, biases, group_size: 32, bits: 1)
      mx.unflatten(y, -1, [1, -1])
    end
    graph = MLX::ONNX.export_graph_ir(trace, x)
    feeds = { graph.fetch("inputs").first.fetch("name") => x.to_a }
    assert_nested_close trace.call(x).to_a, run_exported_onnx(graph, feeds).first
  end

  private

  def python_module_available?(name)
    _out, _err, status = Open3.capture3(
      "python3",
      "-c",
      "import importlib.util; raise SystemExit(0 if importlib.util.find_spec('#{name}') else 1)"
    )
    status.success?
  end

  def run_exported_onnx(payload, feeds)
    Dir.mktmpdir do |dir|
      onnx_path = File.join(dir, "graph.onnx")
      TestSupport.export_onnx_from_graph_ir_source(onnx_path, payload, model_name: "runtime_case")
      run_model(onnx_path, feeds)
    end
  end

  def run_model(onnx_path, feeds)
    out, err, status = Open3.capture3("python3", "-c", PY_RUN_ONNX, onnx_path, JSON.generate(feeds))
    raise "onnxruntime execution failed:\n#{err}" unless status.success?

    JSON.parse(out)
  end

  def assert_nested_close(expected, actual, atol: 1e-5)
    if expected.is_a?(Array)
      assert_equal expected.length, actual.length
      expected.each_with_index do |item, index|
        assert_nested_close(item, actual[index], atol: atol)
      end
    else
      assert_in_delta expected.to_f, actual.to_f, atol
    end
  end
end
