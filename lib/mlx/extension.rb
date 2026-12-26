# frozen_string_literal: true

require "fileutils"
require "rbconfig"
require "shellwords"
require "tmpdir"

module MLX
  module Extension
    class CMakeExtension
      attr_reader :name, :sourcedir

      def initialize(name, sourcedir = "")
        @name = name
        @sourcedir = sourcedir
      end
    end

    class CMakeBuild
      def initialize(extensions = [], output_dir: "build", debug: false, parallel: nil)
        @extensions = extensions
        @output_dir = File.expand_path(output_dir)
        @config = debug ? "Debug" : "Release"
        @parallel = parallel
      end

      def build_extension(ext)
        output = File.join(@output_dir, *ext.name.split(".")[0...-1])
        build = File.join(@output_dir, "cmake", ext.name)
        execute("cmake", "-S", File.expand_path(ext.sourcedir), "-B", build,
                "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=#{output}", "-DCMAKE_BUILD_TYPE=#{@config}",
                *Shellwords.split(ENV.fetch("CMAKE_ARGS", "")))
        execute("cmake", "--build", build, "--config", @config, "--parallel", *@parallel&.to_s)
      end

      def run
        @extensions.each { |ext| build_extension(ext) }
        true
      end

      private

      def execute(*args)
        raise "Build failed: #{args.shelljoin}" unless system(*args)

        true
      end
    end

    class MetalLibrary
      attr_reader :name, :sources, :extra_compile_args, :deployment_target

      def initialize(name, sources, extra_compile_args: [], deployment_target: nil)
        raise ArgumentError, "invalid library name" if name.empty? || File.basename(name) != name || %w[. ..].include?(name)
        unless sources.any? && sources.all? { |path| File.extname(path).downcase == ".metal" }
          raise ArgumentError, "expected one or more .metal source files"
        end
        raise TypeError, "expected an array of flags" unless extra_compile_args.is_a?(Array)
        if deployment_target && !deployment_target.match?(/\A\d+(?:\.\d+){0,2}\z/)
          raise ArgumentError, "invalid macOS deployment target"
        end

        @name = name
        @sources = sources.map(&:to_s)
        @extra_compile_args = extra_compile_args
        @deployment_target = deployment_target
      end
    end

    class MetalExtension
      attr_reader :name, :sources, :metal_libraries, :extra_compile_args, :include_dirs, :extra_link_args

      def initialize(name, sources, metal_libraries: nil, extra_compile_args: {}, include_dirs: [], extra_link_args: [])
        @name = name
        metal, host = sources.map(&:to_s).partition { |path| File.extname(path).downcase == ".metal" }
        unless host.any? && host.all? { |path| %w[.cc .cpp .cxx].include?(File.extname(path).downcase) }
          raise ArgumentError, "expected C++ sources and Metal libraries"
        end
        raise ArgumentError, "specify Metal sources only once" if metal_libraries && metal.any?

        @sources = host
        @metal_libraries = metal_libraries || [MetalLibrary.new(name.split(".").last, metal)]
        unless @metal_libraries.any? && @metal_libraries.all? { |lib| lib.is_a?(MetalLibrary) }
          raise ArgumentError, "expected MetalLibrary instances"
        end
        raise ArgumentError, "duplicate Metal library name" if @metal_libraries.uniq(&:name).size != @metal_libraries.size

        flags = extra_compile_args.is_a?(Array) ? { cxx: extra_compile_args } : extra_compile_args
        raise TypeError, "expected array or hash of flags" unless flags.is_a?(Hash)

        @extra_compile_args = { cxx: [], metal: [] }.merge(flags.transform_keys(&:to_sym))
        unless @extra_compile_args.size == 2 && @extra_compile_args.values.all? { |args| args.is_a?(Array) }
          raise ArgumentError, "expected arrays of cxx and metal flags"
        end
        @include_dirs = include_dirs
        @extra_link_args = extra_link_args
      end
    end

    class BuildExtension < CMakeBuild
      def self.with_options(**defaults)
        Class.new(self) do
          define_method(:initialize) { |*args, **options| super(*args, **defaults.merge(options)) }
        end
      end

      def build_extension(ext)
        return super if ext.is_a?(CMakeExtension)
        raise TypeError, "expected a MetalExtension" unless ext.is_a?(MetalExtension)
        raise RuntimeError, "Metal builds require macOS and Xcode" unless RUBY_PLATFORM.include?("darwin")

        *package, name = ext.name.split(".")
        dir = File.join(@output_dir, *package)
        FileUtils.mkdir_p(dir)
        config = RbConfig::CONFIG
        mlx = File.expand_path("../../ext/mlx/build/install", __dir__)
        includes = [File.join(mlx, "include"), *ext.include_dirs].map { |path| "-I#{path}" }
        lib = File.join(mlx, "lib")
        Dir.mktmpdir do |tmp|
          ext.metal_libraries.each do |library|
            target = library.deployment_target || ENV.fetch("MACOSX_DEPLOYMENT_TARGET", "14.0")
            objects = library.sources.each_with_index.map do |source, index|
              object = File.join(tmp, "#{index}.air")
              execute("xcrun", "-sdk", "macosx", "metal", "-c", source, "-o", object,
                      "-mmacosx-version-min=#{target}", *includes, *ext.extra_compile_args[:metal],
                      *library.extra_compile_args)
              object
            end
            execute("xcrun", "-sdk", "macosx", "metallib", *objects, "-o", File.join(dir, "#{library.name}.metallib"))
          end
        end
        execute(*Shellwords.split(config.fetch("CXX")), "-std=c++20", "-bundle", "-undefined", "dynamic_lookup",
                "-I#{config.fetch('rubyhdrdir')}", "-I#{config.fetch('rubyarchhdrdir')}", *includes,
                *ext.extra_compile_args[:cxx], *ext.sources, "-L#{lib}", "-Wl,-rpath,#{lib}", "-lmlx",
                *ext.extra_link_args, "-o", File.join(dir, "#{name}.#{config.fetch('DLEXT')}"))
      end
    end
  end
end
