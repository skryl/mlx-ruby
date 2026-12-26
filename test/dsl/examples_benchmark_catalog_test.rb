# frozen_string_literal: true

require "tmpdir"
require_relative "../support/test_helper"
require_relative "../../examples/benchmark/benchmark_mlx_examples/catalog"

class ExamplesBenchmarkCatalogTest < Minitest::Test
  def test_model_list_and_environment_come_from_the_same_runner
    Dir.mktmpdir do |dir|
      path = File.join(dir, "runner.rb")
      File.write(path, <<~'RUBY')
        module BenchmarkRunner
          MODEL_SPECS = %w[vision video/wan2.1].map do |name|
            { id: name, ruby_script: "#{name}/test.rb" }
          end

          def self.resolve_python_base_command
            ["python3.12"]
          end

          def self.setup_python_environment!(python_base:)
            "env/bin/#{python_base.first}"
          end
        end
      RUBY

      catalog = ExamplesBenchmarkCatalog.new(path)
      assert_equal %w[vision video/wan2.1], catalog.specs.map { |spec| spec.fetch("id") }
      assert_equal "video/wan2.1/test.rb", catalog.specs.last.fetch("ruby_script")
      assert_equal "env/bin/python3.12", catalog.python
      refute Object.const_defined?(:BenchmarkRunner, false)
    end
  end
end
