# frozen_string_literal: true

require_relative "lib/mlx/version.rb"

Gem::Specification.new do |spec|
  spec.name = "mlx"
  spec.version = MLX::VERSION
  spec.authors = ["MLX Contributors", "Aleksey Skryl"]
  spec.email = ["mlx@group.apple.com", "aleksey.skryl@gmail.com"]

  spec.summary = "Ruby bindings for the native MLX library"
  spec.description = "A Ruby wrapper for the native MLX machine learning runtime."
  spec.homepage = "https://github.com/skryl/mlx-ruby"
  spec.license = "MIT"

  spec.required_ruby_version = ">= 3.3"

  spec.files = Dir.chdir(__dir__) do
    include_globs = [
      "LICENSE",
      "README.md",
      "CHANGELOG.md",
      "bin/mlx",
      "bin/mlx.*",
      "lib/*.rb",
      "lib/mlx/**/*",
      "lib/mlx-onnx/**/*",
      "ext/mlx/include/dlpack/LICENSE",
      "ext/mlx/**/*.{rb,c,cc,cpp,cxx,h,hpp,hh}",
      "ext/mlx-onnx/**/*.{rb,c,cc,cpp,cxx,h,hpp,hh}",
      "submodules/mlx/CMakeLists.txt",
      "submodules/mlx/LICENSE",
      "submodules/mlx/ACKNOWLEDGMENTS.md",
      "submodules/mlx/mlx.pc.in",
      "submodules/mlx/cmake/**/*",
      "submodules/mlx/mlx/**/*",
      "submodules/mlx-onnx/CMakeLists.txt",
      "submodules/mlx-onnx/cmake/MLXRuntime.cmake",
      "submodules/mlx-onnx/LICENSE",
      "submodules/mlx-onnx/include/**/*",
      "submodules/mlx-onnx/src/**/*"
    ]

    Dir.glob(include_globs, File::FNM_DOTMATCH)
      .reject { |path| File.directory?(path) }
      .reject { |path| path.start_with?("ext/mlx/build/") }
      .reject { |path| path.end_with?(".o", ".bundle", ".so", ".pyc", "/.gitignore") }
      .uniq
      .sort
  end
  spec.executables = %w[mlx mlx.launch mlx.distributed_config]
  spec.require_paths = ["lib"]
  spec.extensions = ["ext/mlx/extconf.rb"]
  spec.add_development_dependency "rake", "~> 13.0"
  spec.add_development_dependency "rbs", "~> 3.0"
  spec.add_development_dependency "tsort", "~> 0.2" # RBS uses this bundled gem on Ruby 4.1
  spec.add_development_dependency "base64", "~> 0.2"
  spec.add_development_dependency "ostruct", "~> 0.5"
  spec.add_development_dependency "minitest", ">= 5.20", "< 7"
  spec.add_development_dependency "benchmark", "~> 0.3"

  spec.metadata["homepage_uri"] = spec.homepage
  spec.metadata["source_code_uri"] = "#{spec.homepage}/tree/main"
  spec.metadata["changelog_uri"] = "#{spec.homepage}/blob/main/CHANGELOG.md"
  spec.metadata["github_uri"] = "https://github.com/skryl"
end
