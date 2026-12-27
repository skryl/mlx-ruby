# frozen_string_literal: true

require_relative "../support/test_helper"
require_relative "../../ext/mlx/build_flags"

class NativeBuildFlagsTest < Minitest::Test
  def test_cpp_extension_inherits_ruby_optimization_level_only
    actual = MLXBuildFlags.cxxflags("-fPIC", cppflags: "-Iinclude", optflags: "-O3 -ffast-math -Wold-style-definition")
    assert_equal "-fPIC -O3 -std=c++20", actual
    assert_equal "-O2 -std=c++20", MLXBuildFlags.cxxflags("", cppflags: "", optflags: nil)
  end

  def test_respects_explicit_levels_and_make_variable_expansions
    %w[-O -O0 -O1 -O2 -O3 -Og -Os -Oz -Ofast $(optflags) ${optflags}].each do |level|
      supplied = "-arch arm64 #{level} -fno-fast-math"
      actual = MLXBuildFlags.cxxflags(supplied, cppflags: "", optflags: "-O3")
      assert_equal "#{supplied} -std=c++20", actual
    end
    assert_equal "-g -std=c++20", MLXBuildFlags.cxxflags("-g", cppflags: "-Iinclude -O0", optflags: "-O3")
  end

  def test_environment_supplies_missing_compiler_flags_only
    flags = { cppflags: "", optflags: "-O3", environment: "-g -O0" }
    assert_equal "-g -O0 -std=c++20", MLXBuildFlags.cxxflags("", **flags)
    assert_equal "-Os -std=c++20", MLXBuildFlags.cxxflags("-Os", **flags)
  end
end
