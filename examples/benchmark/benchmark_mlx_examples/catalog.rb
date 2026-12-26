# frozen_string_literal: true

# Load the pinned examples runner in its own namespace. The adapter, Rake
# tasks and ONNX checks should exercise exactly the models the runner lists.
class ExamplesBenchmarkCatalog
  attr_reader :specs

  def initialize(runner_path)
    namespace = Module.new
    Kernel.load(File.expand_path(runner_path), namespace)
    @runner = namespace.const_get(:BenchmarkRunner, false)
    @specs = @runner::MODEL_SPECS.map do |spec|
      { "id" => spec.fetch(:id), "ruby_script" => spec.fetch(:ruby_script) }
    end
    raise "No benchmark models in #{runner_path}" if @specs.empty?
  end

  def python
    @runner.setup_python_environment!(python_base: @runner.resolve_python_base_command)
  end
end
