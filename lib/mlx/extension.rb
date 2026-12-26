# frozen_string_literal: true

require "fileutils"
require "rbconfig"
require "shellwords"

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
      attr_reader :use_ninja, :generate_stubs

      MLX_PREFIX = File.expand_path("../../ext/mlx/build/install", __dir__)
      private_constant :MLX_PREFIX

      def self.cmake_dir
        File.join(MLX_PREFIX, "share/cmake/MLX")
      end

      def initialize(extensions = [], output_dir: "build", debug: ENV["DEBUG"] == "1", parallel: nil,
                     use_ninja: false, generate_stubs: false)
        @extensions = extensions
        @output_dir = File.expand_path(output_dir)
        @config = debug ? "Debug" : "Release"
        @parallel = parallel
        @use_ninja = use_ninja && system("ninja", "--version", out: File::NULL, err: File::NULL)
        warn "Ninja is unavailable, using the default CMake generator" if use_ninja && !@use_ninja
        @generate_stubs = generate_stubs
      end

      def build_extension(ext)
        raise TypeError, "expected a CMakeExtension" unless ext.is_a?(CMakeExtension)

        build_project(ext.name, File.expand_path(ext.sourcedir))
      end

      def run
        @extensions.each { |ext| build_extension(ext) }
        true
      end

      private

      def output_directory(name)
        raise ArgumentError, "invalid extension name" unless name.match?(/\A[\w-]+(?:\.[\w-]+)*\z/)

        File.join(@output_dir, *name.split(".")[0...-1])
      end

      def generator(args)
        # Keep the cache of each generator in its own directory.
        args.each_with_index do |arg, i|
          return args.fetch(i + 1) if %w[-G --generator].include?(arg)
          return Regexp.last_match(1) if arg.match(/\A(?:-G|--generator=)(.+)/)
        end
        if use_ninja
          args.push("-G", "Ninja")
          return "Ninja"
        end
        ENV.fetch("CMAKE_GENERATOR", "default")
      end

      def build_project(name, source, defaults = [])
        output = output_directory(name)
        FileUtils.mkdir_p(output)
        args = Shellwords.split(ENV.fetch("CMAKE_ARGS", ""))
        generator_name = generator(args).downcase.gsub(/\W+/, "_")
        build = File.join(@output_dir, "cmake", name, "build-#{generator_name}")
        if RUBY_PLATFORM.include?("darwin")
          archs = ENV.fetch("ARCHFLAGS", "").scan(/-arch\s+(\S+)/).flatten
          args << "-DCMAKE_OSX_ARCHITECTURES=#{archs.join(';')}" unless archs.empty?
        end
        config = RbConfig::CONFIG
        headers = [config.fetch("rubyhdrdir"), config.fetch("rubyarchhdrdir")]
        cmake = ENV.fetch("CMAKE", "cmake")
        execute(cmake, "-S", source, "-B", build, "--no-warn-unused-cli",
                "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=#{output}", "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_#{@config.upcase}=#{output}",
                "-DCMAKE_BUILD_TYPE=#{@config}", "-DBUILD_SHARED_LIBS=ON",
                "-DMLX_RUBY_INCLUDE_DIR=#{File.expand_path("../../ext/mlx/include", __dir__)}",
                "-DMLX_DIR=#{ENV.fetch('MLX_DIR', self.class.cmake_dir)}",
                "-DCMAKE_BUILD_RPATH=#{File.join(MLX_PREFIX, 'lib')}",
                "-DRuby_EXECUTABLE=#{RbConfig.ruby}", "-DRuby_INCLUDE_DIRS=#{headers.join(';')}",
                "-DRuby_EXTENSION_SUFFIX=.#{config.fetch('DLEXT')}", *defaults, *args)
        jobs = []
        unless ENV.key?("CMAKE_BUILD_PARALLEL_LEVEL")
          jobs << "--parallel"
          jobs << @parallel.to_s if @parallel
        end
        execute(cmake, "--build", build, "--config", @config, *jobs)
        write_stubs(File.join(output, name.split(".").last)) if generate_stubs
        true
      end

      # Load the finished extension in a child interpreter. Its constants and
      # initialization code should not change the running build process.
      def write_stubs(path)
        script = <<~'RUBY'
          begin
            require "rbs"
          rescue LoadError
            abort "Install the rbs gem or set generate_stubs: false"
          end
          require "mlx"
          before = ObjectSpace.each_object(Module).to_a
          require ARGV.fetch(0)
          names = (ObjectSpace.each_object(Module).to_a - before).filter_map(&:name)
          runtime = RBS::Prototype::Runtime.new(patterns: names, env: RBS::Environment.new, merge: false)
          File.open(ARGV.fetch(1), "w") { |out| RBS::Writer.new(out: out).write(runtime.decls) }
        RUBY
        execute(RbConfig.ruby, "-I", File.expand_path("..", __dir__), "-e", script,
                "#{path}.#{RbConfig::CONFIG.fetch('DLEXT')}", "#{path}.rbs")
      end

      def execute(*args)
        raise "Build failed: #{args.shelljoin}" unless system(*args)

        true
      end
    end

    class MetalLibrary
      attr_reader :name, :sources, :extra_compile_args, :deployment_target

      def self.validate_target(target)
        unless target.match?(/\A\d+(?:\.\d+)*\z/) && target.to_i >= 14
          raise ArgumentError, "Metal extensions require macOS 14.0 or later"
        end
        target
      end

      def initialize(name, sources, extra_compile_args: [], deployment_target: nil)
        raise ArgumentError, "invalid library name" if name.empty? || File.basename(name) != name || %w[. ..].include?(name)
        unless sources.any? && sources.all? { |path| File.extname(path).downcase == ".metal" }
          raise ArgumentError, "expected one or more .metal source files"
        end
        raise TypeError, "expected an array of flags" unless extra_compile_args.is_a?(Array)
        self.class.validate_target(deployment_target) if deployment_target

        @name = name
        @sources = sources.map(&:to_s)
        @extra_compile_args = extra_compile_args
        @deployment_target = deployment_target
      end
    end

    class MetalExtension
      attr_reader :name, :sources, :metal_libraries, :extra_compile_args, :include_dirs, :extra_link_args

      attr_reader :metal_library_name, :depends, :libraries, :library_dirs, :extra_objects, :define_macros, :undef_macros

      def initialize(name, sources, metal_libraries: nil, extra_compile_args: {}, include_dirs: [], extra_link_args: [],
                     depends: [], libraries: [], library_dirs: [], extra_objects: [], define_macros: [], undef_macros: [])
        @name = name
        @metal_library_name = name.split(".").last
        @depends = depends
        @libraries = libraries
        @library_dirs = library_dirs
        @extra_objects = extra_objects
        @define_macros = define_macros
        @undef_macros = undef_macros
        metal, host = sources.map(&:to_s).partition { |path| File.extname(path).downcase == ".metal" }
        unless host.any? && host.all? { |path| %w[.cc .cpp .cxx].include?(File.extname(path).downcase) }
          raise ArgumentError, "expected C++ sources and Metal libraries"
        end
        raise ArgumentError, "specify Metal sources only once" if metal_libraries && metal.any?

        @sources = host
        @metal_libraries = metal_libraries || [MetalLibrary.new(metal_library_name, metal)]
        unless @metal_libraries.any? && @metal_libraries.all? { |lib| lib.is_a?(MetalLibrary) }
          raise ArgumentError, "expected MetalLibrary instances"
        end
        raise ArgumentError, "duplicate Metal library name" if @metal_libraries.uniq(&:name).size != @metal_libraries.size

        extra_compile_args ||= {}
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

      def initialize(*args, generate_stubs: true, **options)
        super(*args, generate_stubs: generate_stubs, **options)
      end

      def build_extension(ext)
        return super if ext.is_a?(CMakeExtension)
        raise TypeError, "expected a MetalExtension" unless ext.is_a?(MetalExtension)
        raise RuntimeError, "Metal builds require macOS and Xcode" unless RUBY_PLATFORM.include?("darwin")

        output = output_directory(ext.name)
        source = File.join(@output_dir, "cmake", ext.name, "source")
        FileUtils.mkdir_p(source)
        cmake = File.join(source, "CMakeLists.txt")
        content = metal_project(ext, output)
        File.write(cmake, content) unless File.file?(cmake) && File.read(cmake) == content
        build_project(ext.name, source, ["-DCMAKE_OSX_DEPLOYMENT_TARGET=#{deployment_target}"])
      end

      private

      def deployment_target
        target = ENV["MACOSX_DEPLOYMENT_TARGET"]
        unless target
          library = File.join(MLX_PREFIX, "lib", "libmlx.dylib")
          info = IO.popen(["xcrun", "vtool", "-show-build", library], &:read)
          target = info[/\bminos\s+(\d+(?:\.\d+)*)/, 1] || "14.0"
        end
        Shellwords.split(ENV.fetch("CMAKE_ARGS", "")).each do |arg|
          override = arg[/\A(?:-D)?CMAKE_OSX_DEPLOYMENT_TARGET(?::[^=]+)?=(.*)\z/, 1]
          target = override if override
        end
        MetalLibrary.validate_target(target)
      end

      # CMake bracket arguments keep source paths and compiler flags literal.
      def quote(*values)
        values.map do |value|
          sep = "="
          sep += "=" while value.to_s.include?("]#{sep}]")
          "[#{sep}[#{value}]#{sep}]"
        end.join(" ")
      end

      def paths(values)
        quote(*values.map { |path| File.expand_path(path) })
      end

      def metal_project(ext, output)
        name = ext.metal_library_name
        definitions = ["MLX_EXTENSION_NAME=#{name}", %(MLX_METAL_LIBRARY_NAME="#{name}")]
        ext.define_macros.each { |key, value| definitions << (value.nil? ? key : "#{key}=#{value}") }
        cxx = ext.extra_compile_args[:cxx] + ext.undef_macros.map { |key| "-U#{key}" }
        project = <<~CMAKE
          cmake_minimum_required(VERSION 3.25)
          project(mlx_extension LANGUAGES CXX)
          find_package(MLX CONFIG REQUIRED)
          if(NOT MLX_BUILD_METAL)
            message(FATAL_ERROR "MetalExtension requires an MLX build with Metal support")
          endif()
          add_library(mlx_extension MODULE #{paths(ext.sources)})
          set_target_properties(mlx_extension PROPERTIES PREFIX "" OUTPUT_NAME #{quote(name)}
            SUFFIX "${Ruby_EXTENSION_SUFFIX}" CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
          target_include_directories(mlx_extension PRIVATE ${Ruby_INCLUDE_DIRS} ${MLX_RUBY_INCLUDE_DIR} #{paths(ext.include_dirs)})
          target_compile_definitions(mlx_extension PRIVATE #{quote(*definitions)})
          target_compile_options(mlx_extension PRIVATE #{quote(*cxx)})
          target_link_directories(mlx_extension PRIVATE #{paths(ext.library_dirs)})
          target_link_libraries(mlx_extension PRIVATE mlx #{quote(*ext.libraries)} #{paths(ext.extra_objects)})
          target_link_options(mlx_extension PRIVATE -undefined dynamic_lookup #{quote(*ext.extra_link_args)})
        CMAKE
        ext.metal_libraries.each_with_index do |library, i|
          flags = ext.extra_compile_args[:metal] + library.extra_compile_args
          target = "mlx_metallib_#{i}"
          project << <<~CMAKE
            mlx_build_metallib(
              TARGET #{target} TITLE #{quote(library.name)}
              SOURCES #{paths(library.sources)}
              INCLUDE_DIRS #{paths(ext.include_dirs)} ${MLX_INCLUDE_DIRS}
              DEPS #{paths(ext.depends)}
              COMPILE_OPTIONS #{quote(*flags)}
              #{"DEPLOYMENT_TARGET #{quote(library.deployment_target)}" if library.deployment_target}
              OUTPUT_DIRECTORY #{quote(output)})
            add_dependencies(mlx_extension #{target})
          CMAKE
        end
        project
      end
    end
  end
end
