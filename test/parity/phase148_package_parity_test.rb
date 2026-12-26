# frozen_string_literal: true

require "open3"
require "json"
require_relative "test_helper"

class Phase148PackageParityTest < Minitest::Test
def setup
  skip "Python sources are unavailable in this environment" unless TestSupport.python_sources_available?
  TestSupport.build_native_extension!
  $LOAD_PATH.unshift(File.join(RUBY_ROOT, "lib"))
  require "mlx"
end

def teardown
  $LOAD_PATH.delete(File.join(RUBY_ROOT, "lib"))
end

  def test_phase_148_contract
    tool = File.join(RUBY_ROOT, "test", "support", "parity", "generate_package_parity_report.rb")
    out_file = TestSupport.parity_generated_report_path("package_report.json")
    stdout, stderr, status = Open3.capture3("ruby", tool)
    assert status.success?, "package report failed\nstdout:\n#{stdout}\nstderr:\n#{stderr}"
    payload = JSON.parse(File.read(out_file))
    summary = payload.fetch("summary")
    %w[files_missing_in_ruby nn_missing_in_ruby nn_extra_in_ruby optimizers_missing_in_ruby optimizers_extra_in_ruby extension_missing_in_ruby extension_extra_in_ruby distributed_utils_missing_in_ruby].each { |k| assert_equal 0, summary.fetch(k) }
    # These Ruby implementation files and distributed helpers have no Python counterpart.
    inventory = JSON.parse(File.read(TestSupport.parity_generated_report_path("package_inventory.json")))
    diff = inventory.fetch("diff")
    ruby_files = %w[
      arguments.rb core/indexing.rb core/namespaces.rb core/operations.rb core/quantized_products.rb
      nn/layers/fully_sharded.rb onnx.rb tree.rb
    ]
    assert_equal ruby_files, diff.fetch("files_extra_in_ruby")
    assert_equal %w[CommandResult config_main], diff.fetch("distributed_utils_extra_in_ruby")
    assert_equal true, payload.fetch("checks").fetch("overall_package_parity")
  end
end
