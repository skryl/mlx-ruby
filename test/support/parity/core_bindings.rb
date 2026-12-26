# frozen_string_literal: true

require_relative "../../../lib/mlx"

# The Ruby extension exposes the original flat Core API and namespaced methods.
# Resolve each upstream definition in its own namespace to avoid false positives
# for names shared by modules (e.g. random.split and core.split).
module CoreBindings
  NAMESPACES = {
    "config.cpp" => MLX::Core::Config, "cuda.cpp" => MLX::Core::Cuda,
    "distributed.cpp" => MLX::Core::Distributed, "fast.cpp" => MLX::Core::Fast,
    "fft.cpp" => MLX::Core::FFT, "linalg.cpp" => MLX::Core::Linalg,
    "metal.cpp" => MLX::Core::Metal, "random.cpp" => MLX::Core::Random
  }.freeze

  def self.methods_for(python_root)
    methods = MLX::Core.singleton_methods.to_h { |name| [name.to_s, MLX::Core.method(name)] }
    return methods unless python_root

    NAMESPACES.each do |source, namespace|
      next unless python_root.join(source).file?

      namespace.singleton_methods(false).each do |name|
        methods[name.to_s] ||= namespace.method(name)
      end
    end
    methods
  end

  def self.names(source)
    names = source.scan(/\bm\.def\(\s*"([^"]+)"/m).flatten
    names.concat(source.scan(/\bm\.attr\("([^"]+)"\)\s*=\s*m\.attr\("/).flatten)
    # Python uses a module-level attribute hook to lazily expose random.state.
    names.map { |name| name == "__getattr__" ? "state" : name }.uniq
  end
end
