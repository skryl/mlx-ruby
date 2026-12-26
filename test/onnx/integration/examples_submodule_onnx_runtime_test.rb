# frozen_string_literal: true

require "json"
require "open3"
require "rbconfig"
require "tempfile"
require "tmpdir"
require_relative "test_helper"
require_relative "../../../examples/benchmark/benchmark_mlx_examples/catalog"

class Phase324ExamplesSubmoduleOnnxRuntimeParityTest < Minitest::Test
  def self.current_test_timeout_seconds
    1200
  end

  PY_RUN_ONNX_TYPED = <<~PY.freeze
    import json
    import sys

    import numpy as np
    import onnx
    import onnxruntime as ort

    model_path = sys.argv[1]
    fixture = json.load(sys.stdin)
    onnx.checker.check_model(model_path, full_check=True)
    model = onnx.load(model_path, load_external_data=False)
    feeds = {
        item.name: np.asarray(
            fixture["feeds"][item.name],
            dtype=onnx.helper.tensor_dtype_to_np_dtype(item.type.tensor_type.elem_type),
        )
        for item in model.graph.input
    }
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
    outputs = session.run(None, feeds)
    names = [item.name for item in session.get_outputs()]
    expected = fixture["expected_outputs"]
    np.testing.assert_array_equal(names, list(expected))
    for name, meta, actual in zip(names, fixture["outputs"], outputs, strict=True):
        dtype = np.dtype("float32" if meta["dtype"] == "bfloat16" else meta["dtype"])
        np.testing.assert_equal(actual.dtype, dtype, err_msg=name)
        np.testing.assert_equal(actual.shape, tuple(meta["shape"]), err_msg=name)
        reference = np.asarray(expected[name])
        np.testing.assert_equal(reference.shape, actual.shape, err_msg=name)
        if dtype.kind in "biu":
            np.testing.assert_array_equal(actual, reference, err_msg=name)
        else:
            np.testing.assert_allclose(actual, reference, atol=1e-4, rtol=1e-5, err_msg=name)
  PY

  def setup
    TestSupport.build_native_extension!
    @repo_root = RUBY_ROOT
    @submodule_root = File.join(@repo_root, "submodules", "mlx-ruby-examples")
    @submodule_runner = File.join(@submodule_root, "benchmark", "runner.rb")
    @force_cpu = File.join(@submodule_root, "benchmark", "ruby", "force_cpu.rb")
    @capture_hook = File.join(@repo_root, "examples", "benchmark", "benchmark_mlx_examples", "onnx_capture_hook.rb")
    @lib_root = File.join(@repo_root, "lib")

    skip "mlx-ruby-examples submodule is not available" unless File.exist?(@submodule_runner)
    skip "python onnx module is required for phase324 tests" unless python_module_available?("onnx")
    skip "python onnxruntime module is required for phase324 tests" unless python_module_available?("onnxruntime")

    $LOAD_PATH.unshift(@lib_root)
    require "mlx"
    @previous_device = MLX::Core.default_device
    MLX::Core.set_default_device(MLX::Core.cpu)
  end

  def teardown
    if defined?(@previous_device) && @previous_device
      MLX::Core.set_default_device(@previous_device)
    end
    $LOAD_PATH.delete(@lib_root) if defined?(@lib_root)
  end

  def test_all_examples_submodule_models_export_and_run_in_onnxruntime
    specs = ExamplesBenchmarkCatalog.new(@submodule_runner).specs
    assert_includes specs.map { |spec| spec.fetch("id") }, "video/wan2.1"
    assert_operator specs.length, :>=, 24, "expected full examples model set, got #{specs.length}"

    specs.each do |spec|
      model_id = spec.fetch("id")
      capture = capture_onnx_fixture(spec)
      payload = capture.fetch("payload")
      compatibility = JSON.parse(
        MLX::ONNX::Native.ir_compatibility_report_json(payload)
      )
      assert_equal 0, compatibility.fetch("unsupported_nodes"), "#{model_id} unsupported ops: #{compatibility.fetch('unsupported_ops').inspect}"

      assert_exported_onnx(capture, model_id)
    end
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

  def capture_onnx_fixture(spec)
    Tempfile.create(["phase324_examples_capture", ".json"]) do |capture|
      env = unbundled_env(
        "MLX_BENCHMARK" => "1",
        "MLX_BENCHMARK_DEVICE" => "cpu",
        "MLX_BENCHMARK_DRYRUN" => "1",
        "MLX_EXAMPLES_SUBMODULE_ROOT" => @submodule_root,
        "MLX_EXAMPLES_ONNX_CAPTURE_FILE" => capture.path
      )

      command = [
        RbConfig.ruby,
        "-I#{@lib_root}",
        "-r",
        @force_cpu,
        "-r",
        @capture_hook,
        spec.fetch("ruby_script")
      ]

      stdout, stderr, status = Open3.capture3(env, *command, chdir: @submodule_root)
      assert status.success?, "capture failed for #{spec.fetch('id')}\nstdout:\n#{stdout}\nstderr:\n#{stderr}"
      assert File.exist?(capture.path), "capture file missing for #{spec.fetch('id')}"
      refute File.zero?(capture.path), "capture file empty for #{spec.fetch('id')}"

      payload = JSON.parse(File.read(capture.path))
      if payload.key?("error")
        flunk("capture hook failed for #{spec.fetch('id')}: #{payload.fetch('error')}")
      end

      graph_payload = payload.fetch("payload")
      node_count = graph_payload.fetch("nodes", []).length
      assert_operator node_count, :>, 0, "empty graph payload for #{spec.fetch('id')}"
      return payload
    end
  end

  def assert_exported_onnx(capture, model_id)
    payload = capture.fetch("payload")
    fixture = capture.slice("feeds", "expected_outputs").merge("outputs" => payload.fetch("outputs"))
    Dir.mktmpdir("phase324-onnx-#{model_id.tr('/', '_')}-") do |dir|
      onnx_path = File.join(dir, "graph.onnx")
      TestSupport.export_onnx_from_graph_ir_source(onnx_path, payload, model_name: "phase324_#{model_id.tr('/', '_')}")
      out, err, status = Open3.capture3(
        "python3", "-c", PY_RUN_ONNX_TYPED, onnx_path, stdin_data: JSON.generate(fixture)
      )
      assert status.success?, "ONNX parity failed for #{model_id}\nstdout:\n#{out}\nstderr:\n#{err}"
    end
  end

  def unbundled_env(overrides = {})
    env = {}
    ENV.each_key do |key|
      env[key] = nil if key.start_with?("BUNDLE_") || key.start_with?("BUNDLER_")
    end

    rubyopt_tokens = ENV.fetch("RUBYOPT", "").split
    rubyopt_tokens.reject! { |token| token.include?("bundler/setup") }
    env["RUBYOPT"] = rubyopt_tokens.empty? ? nil : rubyopt_tokens.join(" ")
    env["RUBYGEMS_GEMDEPS"] = nil if ENV.key?("RUBYGEMS_GEMDEPS")

    overrides.each do |key, value|
      env[key] = value
    end
    env
  end
end
