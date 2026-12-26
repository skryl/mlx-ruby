# frozen_string_literal: true

require_relative "../support/test_helper"
require_relative "../../lib/mlx"

class ExtensionTest < Minitest::Test
  E = MLX::Extension

  def self.current_test_timeout_seconds
    [super, 90].max
  end

  def test_cmake_builds_importable_extension_against_bundled_mlx
    Dir.mktmpdir("mlx-extension") do |dir|
      source = File.join(dir, "extension source")
      FileUtils.mkdir_p(source)
      File.write(File.join(source, "CMakeLists.txt"), <<~'CMAKE')
        cmake_minimum_required(VERSION 3.25)
        project(mlx_probe LANGUAGES CXX)
        find_package(MLX CONFIG REQUIRED)
        add_library(mlx_probe MODULE probe.cpp)
        set_target_properties(mlx_probe PROPERTIES PREFIX "" SUFFIX "${Ruby_EXTENSION_SUFFIX}" CXX_STANDARD 20)
        target_include_directories(mlx_probe PRIVATE ${Ruby_INCLUDE_DIRS})
        target_link_libraries(mlx_probe PRIVATE mlx)
        if(APPLE)
          target_link_options(mlx_probe PRIVATE -undefined dynamic_lookup)
        endif()
      CMAKE
      File.write(File.join(source, "probe.cpp"), <<~'CPP')
        #include <ruby.h>
        #include <mlx/version.h>

        static VALUE mlx_version(VALUE) {
          return rb_str_new_cstr(mlx::core::version());
        }

        extern "C" void Init_mlx_probe() {
          VALUE probe = rb_define_module("MlxProbe");
          rb_define_singleton_method(probe, "version", RUBY_METHOD_FUNC(mlx_version), 0);
        }
      CPP

      ext = E::CMakeExtension.new("fixtures.mlx_probe", source)
      builder = E::BuildExtension.with_options(use_ninja: true, generate_stubs: true)
      command = builder.new([ext], output_dir: dir, parallel: 1)
      assert command.generate_stubs
      capture_subprocess_io { assert command.run }
      output, error, status = Open3.capture3(RbConfig.ruby, "-I", dir, "-rfixtures/mlx_probe", "-e", "puts MlxProbe.version")
      assert status.success?, error
      assert_equal MLX::Core.version, output.strip
      signature = File.read(File.join(dir, "fixtures", "mlx_probe.rbs"))
      assert_includes signature, "module MlxProbe"
      assert_includes signature, "def self.version"
    end
  end

  def test_metal_arguments_and_multiple_libraries
    metal = E::MetalLibrary.new("ops", ["source file.metal"], deployment_target: "14.2", extra_compile_args: ["-O3"])
    util = E::MetalLibrary.new("utils", ["other.metal"])
    ext = E::MetalExtension.new("package.my_extension", ["host.cpp"], metal_libraries: [metal, util],
                                extra_compile_args: { cxx: ["-Wall"], metal: ["-g"] },
                                define_macros: [["TEST", "a b"]], include_dirs: ["dir with spaces"])
    assert_equal "my_extension", ext.metal_library_name
    builder = E::BuildExtension.with_options(generate_stubs: false).new
    refute builder.generate_stubs
    project = builder.send(:metal_project, ext, "out")
    assert_equal 2, project.scan("mlx_build_metallib(").length
    assert_includes project, 'MLX_METAL_LIBRARY_NAME="my_extension"'
    assert_includes project, "DEPLOYMENT_TARGET [=[14.2]=]"
    assert_includes project, "COMPILE_OPTIONS [=[-g]=] [=[-O3]=]"
    assert_includes project, "[=[TEST=a b]=]"
  end

  def test_build_validation
    assert_raises(ArgumentError) { E::MetalLibrary.new("../ops", ["ok.metal"]) }
    assert_raises(ArgumentError) { E::MetalLibrary.new("ops", ["ok.metal"], deployment_target: "13.5") }
    assert_raises(ArgumentError) { E::MetalExtension.new("ops", ["only.cpp"]) }
    assert_raises(ArgumentError) { E::MetalExtension.new("ops", ["only.metal"]) }
    assert_raises(ArgumentError) { E::MetalExtension.new("ops", ["a.cpp", "b.metal"], extra_compile_args: { c: [] }) }
    assert_raises(ArgumentError) { E::CMakeBuild.new.build_extension(E::CMakeExtension.new("../bad")) }
    assert_raises(ArgumentError) do
      lib = E::MetalLibrary.new("ops", ["ok.metal"])
      E::MetalExtension.new("ops", ["host.cc"], metal_libraries: [lib, lib])
    end
  end
end
