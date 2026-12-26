# frozen_string_literal: true

require_relative "../support/test_helper"
require_relative "../../lib/mlx"

class ExtensionTest < Minitest::Test
  E = MLX::Extension

  def self.current_test_timeout_seconds
    [super, 90].max
  end

  def test_mlx_command_reports_installed_version_and_cmake_directory
    root = File.expand_path("../..", __dir__)
    spec = Gem::Specification.load(File.join(root, "mlx.gemspec"))
    assert_includes spec.executables, "mlx"
    assert_includes spec.files, "bin/mlx"
    command = [RbConfig.ruby, "-I#{root}/lib", File.join(root, "bin/mlx")]
    output, error, status = Open3.capture3(*command, "--version", "--cmake-dir")
    assert status.success?, error
    assert_equal [MLX::Core.__version__, E::CMakeBuild.cmake_dir], output.lines(chomp: true)
    assert File.file?(File.join(E::CMakeBuild.cmake_dir, "MLXConfig.cmake"))
    _, error, status = Open3.capture3(*command, "--missing")
    assert_equal 2, status.exitstatus
    assert_includes error, "Usage: mlx"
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

  def test_external_dlpack_consumer_and_producer
    TestSupport.build_native_extension!
    Dir.mktmpdir("mlx-dlpack") do |dir|
      FileUtils.cp(File.join(__dir__, "fixtures/dlpack_probe.cpp"), dir)
      File.write(File.join(dir, "CMakeLists.txt"), <<~'CMAKE')
        cmake_minimum_required(VERSION 3.25)
        project(dlpack_probe LANGUAGES CXX)
        add_library(dlpack_probe MODULE dlpack_probe.cpp)
        set_target_properties(dlpack_probe PROPERTIES PREFIX "" SUFFIX "${Ruby_EXTENSION_SUFFIX}" CXX_STANDARD 17)
        target_include_directories(dlpack_probe PRIVATE ${Ruby_INCLUDE_DIRS} ${MLX_RUBY_INCLUDE_DIR})
        if(APPLE)
          target_link_options(dlpack_probe PRIVATE -undefined dynamic_lookup)
        endif()
      CMAKE
      extension = E::CMakeExtension.new("dlpack_probe", dir)
      capture_subprocess_io { assert E::CMakeBuild.new([extension], output_dir: dir).run }
      require File.join(dir, "dlpack_probe")

      m = MLX::Core
      source = m.arange(12).reshape([3, 4])
      view = source[1.., 1..].transpose
      shared = view.__dlpack__(dl_device: [1, 0])
      assert_equal [true, 1], DLPackProbe.shared_storage(shared, view.__dlpack__(dl_device: [1, 0]))
      assert_equal [false, 2], DLPackProbe.shared_storage(shared, view.__dlpack__(dl_device: [1, 0], copy: true))
      assert_equal [false, 1], DLPackProbe.shared_storage(shared, m.asarray(view, copy: true).__dlpack__(dl_device: [1, 0]))
      assert_equal [[5, 9], [6, 10], [7, 11]], DLPackProbe.round_trip(shared).to_a
      [m.array(2), m.zeros([0, 2]), m.array([true, false]), m.array([1.5], m.bfloat16),
       m.array([Complex(1, 2)]), m.broadcast_to(m.array(3), [2, 3])].each do |x|
        result = DLPackProbe.round_trip(x.__dlpack__(dl_device: [1, 0]))
        assert_equal x.dtype, result.dtype
        assert_equal x.shape, result.shape
        assert_equal x.to_a, result.to_a
      end
      start = DLPackProbe.release_count
      foreign = DLPackProbe.from_foreign(1, nil)
      assert_equal m.float32, foreign.dtype
      assert_equal [[1, 4], [2, 5], [3, 6]], foreign.to_a
      assert_equal start + 1, DLPackProbe.release_count
      assert_raises(RuntimeError) { DLPackProbe.from_foreign(-1, nil) }
      assert_raises(RuntimeError) { DLPackProbe.from_foreign(1, false) }
      assert_equal start + 3, DLPackProbe.release_count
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
