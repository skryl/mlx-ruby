# frozen_string_literal: true

require "open3"
require "rbconfig"
require_relative "../support/test_helper"

class OnnxRevisionTest < Minitest::Test
  def test_matching_revisions_pass_without_starting_the_build
    out, status = validate_revisions("a" * 40, "a" * 40)
    assert status.success?, out
    assert_includes out, "compatibility check passed"
    refute_includes out, "extconf.rb failed"
  end

  def test_old_adapter_with_mlx_033_is_rejected
    mlx = "e3bfb83227c593f289824ee011d1e13e1f44ceb7"
    old = "d4c81062ad0dacd8ea7afaf09311997956a56911"
    out, status = validate_revisions(mlx, old)
    refute status.success?, out
    assert_includes out, "revision mismatch"
    assert_includes out, mlx
    assert_includes out, old
  end

  private

  def validate_revisions(mlx, pinned)
    env = {
      "MLX_EXTCONF_VALIDATE_ONLY" => "1",
      "MLX_EXTCONF_TEST_MLX_REVISION" => mlx,
      "MLX_EXTCONF_TEST_MLX_ONNX_PINNED_MLX_REVISION" => pinned
    }
    Open3.capture2e(env, RbConfig.ruby, File.expand_path("../../ext/mlx/extconf.rb", __dir__))
  end
end
