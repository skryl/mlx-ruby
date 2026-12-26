# frozen_string_literal: true

require "json"
require "open3"
require "tmpdir"
require_relative "onnx"
require_relative "tree"

module MLX
  module Core
    class NativeUnavailableError < StandardError; end

    module DeviceType
      module_function

      def cpu
        :cpu
      end

      def gpu
        :gpu
      end
    end

    module DtypeCategory
      %i[complexfloating floating inexact signedinteger unsignedinteger integer number generic].each do |category|
        define_singleton_method(category) { Core.public_send(category) }
      end
    end

    module DLPackCompatible
      def self.===(object)
        object.respond_to?(:__dlpack__) && object.respond_to?(:__dlpack_device__)
      end
    end

    class Finfo
      FLOAT_INFO = {
        "float16" => { min: -65_504.0, max: 65_504.0, eps: 9.765625e-4 },
        "bfloat16" => { min: -3.3895313892515355e38, max: 3.3895313892515355e38, eps: 7.8125e-3 },
        "float32" => { min: -3.4028234663852886e38, max: 3.4028234663852886e38, eps: 1.1920928955078125e-7 },
        "float64" => { min: -Float::MAX, max: Float::MAX, eps: Float::EPSILON },
      }.freeze

      attr_reader :dtype, :min, :max, :eps

      def initialize(dtype)
        name = dtype_name(dtype)
        name = "float32" if name == "complex64"
        info = FLOAT_INFO.fetch(name) { raise ArgumentError, "unsupported dtype for finfo: #{name}" }
        @dtype = Core.public_send(name)

        @min = info[:min]
        @max = info[:max]
        @eps = info[:eps]
      end

      private

      def dtype_name(dtype)
        if dtype.respond_to?(:name)
          dtype.name.to_s
        else
          dtype.to_s
        end
      end
    end

    class Iinfo
      INT_INFO = {
        "uint8" => { min: 0, max: 255 },
        "uint16" => { min: 0, max: 65_535 },
        "uint32" => { min: 0, max: 4_294_967_295 },
        "uint64" => { min: 0, max: 18_446_744_073_709_551_615 },
        "int8" => { min: -128, max: 127 },
        "int16" => { min: -32_768, max: 32_767 },
        "int32" => { min: -2_147_483_648, max: 2_147_483_647 },
        "int64" => { min: -9_223_372_036_854_775_808, max: 9_223_372_036_854_775_807 }
      }.freeze

      attr_reader :dtype, :min, :max

      def initialize(dtype)
        name = dtype_name(dtype)
        info = INT_INFO.fetch(name) { raise ArgumentError, "unsupported dtype for iinfo: #{name}" }
        @dtype = Core.public_send(name)

        @min = info[:min]
        @max = info[:max]
      end

      private

      def dtype_name(dtype)
        if dtype.respond_to?(:name)
          dtype.name.to_s
        else
          dtype.to_s
        end
      end
    end

    class ArrayLike
      attr_reader :object

      def initialize(object)
        @accessor = %i[__mlx_array__ __mlx__array__].find { |name| object.respond_to?(name) }
        raise TypeError, "ArrayLike requires an object with an MLX array accessor" unless @accessor

        @object = object
      end

      def to_a
        out = @object.public_send(@accessor)
        raise TypeError, "#{@accessor} must return MLX::Core::Array" unless out.is_a?(MLX::Core::Array)

        out
      end
      alias __mlx_array__ to_a
    end

    class ArrayIterator
      def initialize(array)
        @array = array
        @index = 0
      end

      def __iter__
        self
      end

      def __next__
        raise StopIteration if @index >= @array.__len__

        out = @array.__getitem__(@index)
        @index += 1
        out
      end

      alias next __next__
    end

    class DLPackCapsule
      attr_reader :dtype, :shape, :device, :stream, :copied

      def initialize(array, device:, stream: nil, copied: false)
        unless array.is_a?(MLX::Core::Array)
          raise TypeError, "DLPackCapsule requires an MLX::Core::Array"
        end

        Core.eval(array)
        @source = array
        @snapshot = array.dup
        @copied = copied
        @dtype = array.dtype
        @shape = array.shape.dup.freeze
        @device = device.dup.freeze
        @stream = stream
      end

      # Assignment replaces an MLX array's descriptor. Keep a reference to
      # the original buffer even if the source has since been reassigned.
      def array
        @source.__send__(:same_descriptor?, @snapshot) ? @source : @snapshot.dup
      end
      alias __mlx_array__ array

      def to_h
        {
          "dtype" => (dtype.respond_to?(:name) ? dtype.name.to_s : dtype.to_s),
          "shape" => shape,
          "device" => device,
          "stream" => stream
        }
      end
    end

    class CustomFunction
      def initialize(fun)
        raise TypeError, "expected callable object" unless fun.respond_to?(:call)

        @fun = fun
        @vjp = nil
        @jvp = nil
        @vmap = nil
      end

      def call(*args, **kwargs, &block)
        return @fun.call(*args, **kwargs, &block) unless @vjp || @jvp || @vmap

        Trace.new(self, @fun).apply(args, kwargs)
      end

      def vjp(fun = nil, &block)
        @vjp = fun || block
        raise ArgumentError, "expected callable object" unless @vjp.respond_to?(:call)

        @vjp
      end

      def jvp(fun = nil, &block)
        @jvp = fun || block
        raise ArgumentError, "expected callable object" unless @jvp.respond_to?(:call)

        @jvp
      end

      def vmap(fun = nil, &block)
        @vmap = fun || block
        raise ArgumentError, "expected callable object" unless @vmap.respond_to?(:call)

        @vmap
      end

      def custom_vjp?
        !@vjp.nil?
      end

      def custom_jvp?
        !@jvp.nil?
      end

      def custom_vmap?
        !@vmap.nil?
      end

      def call_custom_vjp(primals, cotangents, outputs, **kwargs)
        raise ArgumentError, "custom vjp is not defined" unless custom_vjp?

        @vjp.call(primals, cotangents, outputs, **kwargs)
      end

      def call_custom_jvp(primals, tangents)
        raise ArgumentError, "custom jvp is not defined" unless custom_jvp?

        @jvp.call(primals, tangents)
      end

      def call_custom_vmap(inputs, axes)
        raise ArgumentError, "custom vmap is not defined" unless custom_vmap?

        @vmap.call(inputs, axes)
      end

      # One trace per invocation keeps nested and concurrent transforms from
      # sharing the input/output trees. The native primitive sees flat arrays.
      class Trace
        def initialize(function, forward)
          @function = function
          @forward = forward
        end

        def apply(args, kwargs)
          inputs = []
          @inputs = Core.__send__(:flatten_tree_spec, [args, kwargs], inputs, false)
          callbacks = [
            method(:forward),
            @function.custom_vjp? ? method(:vjp) : nil,
            @function.custom_jvp? ? method(:jvp) : nil,
            @function.custom_vmap? ? method(:vmap) : nil
          ]
          outputs = MLX::Native.custom_apply(inputs, callbacks)
          rebuild(@outputs, outputs)
        end

        private

        def forward(primals)
          args, kwargs = rebuild(@inputs, primals)
          outputs = []
          @outputs = Core.__send__(:flatten_tree_spec, @forward.call(*args, **kwargs), outputs, false)
          @output_count = outputs.size
          outputs
        end

        def vjp(primals, cotangents, outputs)
          args, kwargs = rebuild(@inputs, primals)
          cotangent = rebuild(@outputs, cotangents)
          # Preserve the Ruby convention of passing a list for one cotangent.
          cotangent = [cotangent] if cotangent.is_a?(Array)
          result = @function.call_custom_vjp(args, cotangent, rebuild(@outputs, outputs), **kwargs)
          flatten(result)
        end

        def jvp(primals, tangents, argnums)
          args, kwargs = rebuild(@inputs, primals)
          raise ArgumentError, "custom jvp requires positional arguments" unless kwargs.empty?

          partials = ::Array.new(primals.size)
          argnums.zip(tangents).each { |i, tangent| partials[i] = tangent }
          tangent_args, = rebuild(@inputs, partials)
          flatten_outputs(@function.call_custom_jvp(args, tangent_args))
        end

        def vmap(primals, axes)
          args, kwargs = rebuild(@inputs, primals)
          raise ArgumentError, "custom vmap requires positional arguments" unless kwargs.empty?

          axis_args, = rebuild(@inputs, axes)
          result = @function.call_custom_vmap(args, axis_args)
          unless result.is_a?(::Array) && result.size == 2
            raise ArgumentError, "custom vmap must return [output, axes]"
          end
          output, output_axes = result
          [flatten_outputs(output), Core.__send__(:vmap_axes, output, output_axes)]
        end

        def rebuild(spec, arrays)
          Core.__send__(:inflate_tree_from_arrays, spec, arrays, 0).first
        end

        def flatten(value)
          arrays = []
          Core.__send__(:flatten_tree_spec, value, arrays, true)
          arrays
        end

        def flatten_outputs(value)
          arrays = flatten(value)
          raise ArgumentError, "custom transform returned the wrong number of arrays" unless arrays.size == @output_count

          arrays
        end
      end
      private_constant :Trace
    end

    # The block forms are the idiomatic way to guarantee restoration. Explicit
    # enter and exit are also useful for code that manages several resources.
    module Context
      def __enter__
        enter
      end

      def __exit__(*args)
        exit(*args)
      end

      def with
        enter
        begin
          yield self
        ensure
          exit
        end
      end
    end
    private_constant :Context

    class StreamContext
      include Context

      def initialize(target = nil, s: target)
        raise ArgumentError, "expected a stream or device" if s.nil?

        @target = s
        @previous = []
      end

      def enter
        device = Core.default_device
        previous = [Thread.current, device, Core.default_stream(device)]
        Core.native_stream(@target)
        @previous << previous
        self
      end

      def exit(*)
        return self if @previous.empty?

        thread, device, stream = @previous.last
        raise ThreadError, "stream must be restored on the entering thread" unless thread == Thread.current

        Core.set_default_device(device)
        Core.set_default_stream(stream)
        @previous.pop
        self
      end
    end

    class FunctionExporter
      include Context

      def enter
        self
      end

      def exit(*)
        close
      end
    end

    # Archive keys can contain separators. Keep them separate from temporary
    # paths so that a key never determines where a file is written.
    PY_EXTRACT_NPZ = <<~PY.freeze
      import json, os, shutil, sys, zipfile
      src, out_dir = sys.argv[1:]
      with zipfile.ZipFile(src, "r") as zf:
          members = [entry for entry in zf.infolist() if not entry.is_dir()]
          for i, member in enumerate(members):
              with zf.open(member) as array, open(os.path.join(out_dir, f"{i}.npy"), "wb") as output:
                  shutil.copyfileobj(array, output)
          print(json.dumps([entry.filename for entry in members]))
    PY

    PY_BUILD_NPZ = <<~PY.freeze
      import json, os, shutil, sys, zipfile
      out_path, in_dir, compressed = sys.argv[1:]
      mode = zipfile.ZIP_DEFLATED if compressed == "1" else zipfile.ZIP_STORED
      with zipfile.ZipFile(out_path, "w", compression=mode, allowZip64=True) as zf:
          for i, name in enumerate(json.load(sys.stdin)):
              with open(os.path.join(in_dir, f"{i}.npy"), "rb") as array, zf.open(name + ".npy", "w", force_zip64=True) as output:
                  shutil.copyfileobj(array, output)
    PY

    module_function

    def ensure_native!
      return if MLX.native_available?

      raise NativeUnavailableError,
            "MLX native extension is unavailable. Build ext/mlx first."
    end

    def available?
      MLX.native_available?
    end

    class << self
      %i[load save save_safetensors save_gguf].each do |name|
        next unless method_defined?(name)

        alias_method :"native_#{name}", name
        remove_method(name)
      end
      alias_method :native_grad, :grad if method_defined?(:grad) && !method_defined?(:native_grad)
      alias_method :native_value_and_grad,
                   :value_and_grad if method_defined?(:value_and_grad) && !method_defined?(:native_value_and_grad)
      alias_method :native_compile, :compile if method_defined?(:compile) && !method_defined?(:native_compile)
      alias_method :native_checkpoint,
                   :checkpoint if method_defined?(:checkpoint) && !method_defined?(:native_checkpoint)
      alias_method :native_stream, :stream if method_defined?(:stream) && !method_defined?(:native_stream)
      alias_method :native_jvp, :jvp if method_defined?(:jvp) && !method_defined?(:native_jvp)
      alias_method :native_vjp, :vjp if method_defined?(:vjp) && !method_defined?(:native_vjp)
      alias_method :native_vmap, :vmap if method_defined?(:vmap) && !method_defined?(:native_vmap)
      alias_method :native_export_to_dot,
                   :export_to_dot if method_defined?(:export_to_dot) && !method_defined?(:native_export_to_dot)
      alias_method :native_array, :array if method_defined?(:array) && !method_defined?(:native_array)
      alias_method :native_mean, :mean if method_defined?(:mean) && !method_defined?(:native_mean)

      ARRAY_LEAF = :__mlx_array_leaf__

      def array(value, positional_dtype = nil, dtype: nil)
        ensure_native!
        target_dtype = resolve_array_dtype(positional_dtype, dtype)
        native_array(value, target_dtype)
      end

      def mean(array, dim = nil, positional_keepdims = nil, axis: dim, keepdims: nil, stream: nil)
        ensure_native!
        keepdims = resolve_keepdims_argument(positional_keepdims, keepdims)
        native_mean(array, axis, keepdims, stream)
      end

      def load(file, type = nil, metadata = false, format: type, return_metadata: metadata, stream: nil)
        return self.stream(stream) { load(file, format, return_metadata) } if stream
        ensure_native!
        format_name = (format || infer_format(file)).to_s
        if return_metadata && %w[npy npz].include?(format_name)
          raise ArgumentError, "metadata not supported for format #{format_name}"
        end
        if path_like?(file)
          return load_path(File.path(file), format_name, return_metadata)
        end
        unless file.respond_to?(:read) && %w[npy npz safetensors].include?(format_name)
          raise ArgumentError, "expected a path or readable IO for npy, npz or safetensors"
        end

        # MLX opens file-backed arrays lazily. Finish reading while the
        # temporary file exists, without taking ownership of the caller's IO.
        Dir.mktmpdir("mlx-ruby-load") do |dir|
          path = File.join(dir, "weights.#{format_name}")
          IO.copy_stream(file, path)
          result = load_path(path, format_name, return_metadata)
          eval(result)
          result
        end
      end

      def save(file, array)
        ensure_native!
        with_output_path(file, "npy") { |path| native_save(path, array) }
      end

      def save_safetensors(file, arrays, info = nil, metadata: info)
        ensure_native!
        with_output_path(file, "safetensors") { |path| native_save_safetensors(path, arrays, metadata) }
      end

      def save_gguf(file, arrays, info = nil, metadata: info)
        ensure_native!
        native_save_gguf(File.path(file), arrays, metadata)
      end

      def savez(file, *args, **kwargs)
        ensure_native!
        save_npz(file, args, kwargs, false)
      end

      def savez_compressed(file, *args, **kwargs)
        ensure_native!
        save_npz(file, args, kwargs, true)
      end

      def export_to_dot(target, *outputs)
        ensure_native!
        raise ArgumentError, "export_to_dot expects at least one output" if outputs.empty?

        if target.respond_to?(:write)
          Dir.mktmpdir do |dir|
            path = File.join(dir, "graph.dot")
            native_export_to_dot(path, *outputs)
            content = File.binread(path)
            target.write(content)
            target.rewind if target.respond_to?(:rewind)
            content
          end
        else
          native_export_to_dot(target, *outputs)
        end
      end

      def grad(fun, numbers = nil, names = nil, argnums: numbers, argnames: names)
        ensure_native!

        argnums_v, argnames_v = normalize_diff_targets(argnums, argnames)
        build_grad_like_function(fun, argnums_v, argnames_v, false)
      end

      def value_and_grad(fun, numbers = nil, names = nil, argnums: numbers, argnames: names)
        ensure_native!

        argnums_v, argnames_v = normalize_diff_targets(argnums, argnames)
        build_grad_like_function(fun, argnums_v, argnames_v, true)
      end

      def compile(fun, in_state = nil, out_state = nil, dynamic = false,
                  inputs: in_state, outputs: out_state, shapeless: dynamic)
        ensure_native!
        cache = {}
        lambda do |*args, **kwargs|
          flat_inputs = []
          input_spec = flatten_tree_spec([args, kwargs], flat_inputs, false)
          slots = capture_slots(inputs)
          slots.each { |container, key| flat_inputs << container[key] }
          # The native compiler caches separate traces for each stream,
          # dtype and shape (rank when shapeless). Each trace can return a
          # different Ruby tree, even if its flattened array count is equal.
          signature = flat_inputs.map { |x| [x.dtype.name, shapeless ? x.ndim : x.shape] }
          key = [structure_cache_key(input_spec), default_stream(default_device), signature]
          entry = cache[key] ||= compile_tree(fun, input_spec, inputs, outputs, shapeless)

          flat_output = normalize_array_sequence(entry[:fn].call(*flat_inputs), "compiled output")
          spec = entry[:output_spec].call
          raise RuntimeError, "missing output structure from compiled function" if spec.nil?

          rebuilt, cursor = inflate_tree_from_arrays(spec, flat_output, 0)
          destinations = capture_slots(outputs)
          unless cursor + destinations.length == flat_output.length
            raise RuntimeError, "compiled output state changed structure between calls"
          end
          destinations.each_with_index { |(obj, k), i| obj[k] = flat_output[cursor + i] }
          rebuilt
        end
      end

      def checkpoint(fun)
        ensure_native!
        cache = {}

        lambda do |*args, **kwargs|
          flat_inputs = []
          input_spec = flatten_tree_spec([args, kwargs], flat_inputs, false)
          key = structure_cache_key(input_spec)

          entry = cache[key]
          unless entry
            output_spec = nil
            lifted = lambda do |*flat_vars|
              rebuilt, cursor = inflate_tree_from_arrays(input_spec, flat_vars, 0)
              unless cursor == flat_vars.length
                raise RuntimeError, "internal input reconstruction mismatch"
              end

              call_args = rebuilt[0]
              call_kwargs = rebuilt[1]
              raw_output = fun.call(*call_args, **call_kwargs)

              flat_output = []
              output_spec = flatten_tree_spec(raw_output, flat_output, false)
              flat_output
            end

            checkpointed = native_checkpoint(lifted)
            entry = { fn: checkpointed, output_spec: -> { output_spec } }
            cache[key] = entry
          end

          flat_output = normalize_array_sequence(entry[:fn].call(*flat_inputs), "checkpoint output")
          spec = entry[:output_spec].call
          raise RuntimeError, "missing output structure from checkpoint function" if spec.nil?

          rebuilt, cursor = inflate_tree_from_arrays(spec, flat_output, 0)
          unless cursor == flat_output.length
            raise RuntimeError, "internal output reconstruction mismatch"
          end
          rebuilt
        end
      end

      def stream(stream_or_device, &block)
        ensure_native!
        if block_given?
          native_stream(stream_or_device, &block)
        else
          StreamContext.new(stream_or_device)
        end
      end

      def jvp(fun, primals, tangents)
        ensure_native!
        native_jvp(fun, primals, tangents)
      end

      def vjp(fun, primals, cotangents)
        ensure_native!
        native_vjp(fun, primals, cotangents)
      end

      def vmap(fun, in_dims = nil, out_dims = nil, in_axes: in_dims, out_axes: out_dims)
        ensure_native!
        raise TypeError, "expected callable object" unless fun.respond_to?(:call)

        lambda do |*args, **kwargs|
          raise TypeError, "[vmap] keyword arguments are not supported" unless kwargs.empty?

          inputs = []
          input_spec = flatten_tree_spec(args, inputs, true)
          axes = vmap_axes(args.length == 1 ? args.first : args, in_axes || 0)
          raise ArgumentError, "[vmap] expected at least one mapped input" if axes.all?(&:negative?)

          # The result's structure is only known after tracing. Ask MLX to
          # put each batch dimension first and then place it on the requested
          # axis using views. The user function is traced just once per call.
          output_spec = nil
          lifted = lambda do |*flat_args|
            rebuilt, = inflate_tree_from_arrays(input_spec, flat_args, 0)
            outputs = []
            output_spec = flatten_tree_spec(fun.call(*rebuilt), outputs, true)
            outputs
          end
          result = native_vmap(lifted, axes).call(*inputs)
          arrays = normalize_array_sequence(result, "vmap output")
          output, = inflate_tree_from_arrays(output_spec, arrays, 0)
          targets = vmap_axes(output, out_axes || 0)
          unless targets.all?(&:zero?)
            arrays = arrays.zip(targets).map { |a, axis| axis.zero? ? a : moveaxis(a, 0, axis) }
            output, = inflate_tree_from_arrays(output_spec, arrays, 0)
          end
          output
        end
      end

      def custom_function(fun = nil, &block)
        callable = fun || block
        raise ArgumentError, "custom_function requires a callable" if callable.nil?

        CustomFunction.new(callable)
      end

      def finfo(dtype)
        Finfo.new(dtype)
      end

      def iinfo(dtype)
        Iinfo.new(dtype)
      end

      def from_dlpack(dlpack_value, copy: nil)
        if !dlpack_value.is_a?(Array) && dlpack_value.respond_to?(:__dlpack__)
          dlpack_value = dlpack_value.__dlpack__
        end
        array = case dlpack_value
        when MLX::Core::DLPackCapsule
          dlpack_value.array
        when MLX::Core::Array
          dlpack_value
        else
          raise TypeError, "from_dlpack expects MLX::Core::DLPackCapsule or MLX::Core::Array"
        end
        copy ? self.copy(array) : array
      end

      private

      def resolve_array_dtype(positional_dtype, keyword_dtype)
        normalized_positional = normalize_dtype_alias(positional_dtype)
        normalized_keyword = normalize_dtype_alias(keyword_dtype)
        return normalized_keyword if normalized_positional.nil?
        return normalized_positional if normalized_keyword.nil?

        if dtype_name_for_compare(normalized_positional) != dtype_name_for_compare(normalized_keyword)
          raise ArgumentError,
                "array received conflicting dtype arguments (positional=#{positional_dtype.inspect}, keyword=#{keyword_dtype.inspect})"
        end

        normalized_positional
      end

      def normalize_dtype_alias(dtype)
        return nil if dtype.nil?
        return dtype if dtype.respond_to?(:name)
        return dtype unless dtype.is_a?(::Symbol) || dtype.is_a?(::String)

        case dtype.to_s.strip.downcase
        when "bool", "bool_"
          :bool_
        when "f16", "fp16", "float16"
          :float16
        when "bf16", "bfloat16"
          :bfloat16
        when "f32", "fp32", "float32"
          :float32
        when "f64", "fp64", "float64"
          :float64
        when "c64", "complex64"
          :complex64
        else
          dtype
        end
      end

      def dtype_name_for_compare(dtype)
        return nil if dtype.nil?
        dtype = normalize_dtype_alias(dtype)

        if dtype.respond_to?(:name)
          dtype.name.to_s
        else
          dtype.to_s
        end
      end

      def resolve_keepdims_argument(positional_keepdims, keyword_keepdims)
        if !positional_keepdims.nil? && !keyword_keepdims.nil? && !!positional_keepdims != !!keyword_keepdims
          raise ArgumentError,
                "mean received conflicting keepdims arguments (positional=#{positional_keepdims.inspect}, keyword=#{keyword_keepdims.inspect})"
        end
        return !!keyword_keepdims unless keyword_keepdims.nil?
        return !!positional_keepdims unless positional_keepdims.nil?

        false
      end

      def path_like?(file)
        file.is_a?(String) || (file.respond_to?(:to_path) && !file.respond_to?(:to_io))
      end

      def infer_format(file)
        path = path_like?(file) ? File.path(file) : (file.path if file.respond_to?(:path))
        ext = File.extname(path.to_s).delete_prefix(".")
        raise ArgumentError, "could not infer load format from file extension" if ext.empty?

        ext
      end

      def load_path(path, format, metadata)
        format == "npz" ? load_npz(path) : native_load(path, format, metadata)
      end

      def with_output_path(file, format)
        return yield(File.path(file)) if path_like?(file)
        raise ArgumentError, "expected a path or writable IO" unless file.respond_to?(:write)

        Dir.mktmpdir("mlx-ruby-save") do |dir|
          path = File.join(dir, "weights.#{format}")
          yield(path)
          IO.copy_stream(path, file)
        end
        nil
      end

      def python_bin
        ENV.fetch("PYTHON", "python3")
      end

      def run_python!(*argv, stdin_data: "")
        stdout, stderr, status = Open3.capture3(*argv, stdin_data: stdin_data)
        return stdout if status.success?

        raise RuntimeError, <<~MSG
          python command failed: #{argv.join(" ")}
          stdout:
          #{stdout}
          stderr:
          #{stderr}
        MSG
      end

      def load_npz(path)
        Dir.mktmpdir("mlx-ruby-npz-load") do |dir|
          names = JSON.parse(run_python!(python_bin, "-c", PY_EXTRACT_NPZ, path, dir))
          names.each_with_index.to_h do |name, index|
            value = native_load(File.join(dir, "#{index}.npy"), "npy", false)
            eval(value)
            [name.delete_suffix(".npy"), value]
          end
        end
      end

      def save_npz(file, args, kwargs, compressed)
        arrays = kwargs.transform_keys(&:to_s)
        args.each_with_index do |value, i|
          key = "arr_#{i}"
          if arrays.key?(key)
            raise ArgumentError, "Cannot use un-named variables and keyword #{key}"
          end
          arrays[key] = value
        end

        with_output_path(file, "npz") do |path|
          path = "#{path}.npz" unless path.end_with?(".npz")
          Dir.mktmpdir("mlx-ruby-npz-save") do |dir|
            arrays.each_value.with_index do |value, index|
              array_value = value.is_a?(MLX::Core::Array) ? value : MLX::Core.array(value)
              native_save(File.join(dir, "#{index}.npy"), array_value)
            end
            run_python!(python_bin, "-c", PY_BUILD_NPZ, path, dir, compressed ? "1" : "0",
                        stdin_data: JSON.generate(arrays.keys))
          end
        end
        nil
      end

      def normalize_diff_targets(argnums, argnames)
        argnames_v = normalize_argnames(argnames)
        argnums_v = normalize_argnums(argnums, argnames_v)
        if argnums_v.empty? && argnames_v.empty?
          raise ArgumentError, "Gradient wrt no argument requested"
        end
        [argnums_v, argnames_v]
      end

      def normalize_argnums(argnums, argnames)
        if argnums.nil?
          return argnames.empty? ? [0] : []
        end
        values = if argnums.is_a?(::Integer)
          [argnums]
        elsif argnums.is_a?(::Array)
          argnums
        else
          raise TypeError, "argnums must be an Integer, an Array of Integer, or nil"
        end
        out = values.map do |value|
          raise TypeError, "argnums entries must be Integer" unless value.is_a?(::Integer)
          raise ArgumentError, "argnums cannot contain negative values" if value.negative?
          value
        end
        raise ArgumentError, "duplicate argnums are not allowed" if out.uniq.length != out.length

        out
      end

      def normalize_argnames(argnames)
        return [] if argnames.nil?
        values = if argnames.is_a?(::String) || argnames.is_a?(::Symbol)
          [argnames]
        elsif argnames.is_a?(::Array)
          argnames
        else
          raise TypeError, "argnames must be a String, Symbol, Array, or nil"
        end
        out = values.map(&:to_s)
        raise ArgumentError, "duplicate argnames are not allowed" if out.uniq.length != out.length

        out
      end

      def build_grad_like_function(fun, argnums, argnames, with_value)
        cache = {}

        lambda do |*args, **kwargs|
          selections, flat_inputs = build_target_selections(args, kwargs, argnums, argnames)
          cache_key = grad_selection_cache_key(selections)
          entry = cache[cache_key]
          unless entry
            call_state = { mutex: Mutex.new, stacks: {} }
            lifted = lambda do |*flat_vars|
              state = grad_call_state_current(call_state)
              if state.nil?
                raise RuntimeError, "gradient transform invoked without call state"
              end

              call_args, call_kwargs = apply_flat_vars_to_targets(
                state[:args],
                state[:kwargs],
                state[:selections],
                flat_vars
              )
              raw_value = fun.call(*call_args, **call_kwargs)
              state[:captured_value] = raw_value
              extract_loss(raw_value)
            end

            native_argnums = (0...flat_inputs.length).to_a
            native_fn = if with_value
              native_value_and_grad(lifted, native_argnums)
            else
              native_grad(lifted, native_argnums)
            end

            entry = {
              native_fn: native_fn,
              call_state: call_state
            }
            cache[cache_key] = entry
          end

          state = {
            args: args,
            kwargs: kwargs,
            selections: selections,
            captured_value: nil
          }
          grad_call_state_push(entry[:call_state], state)

          if with_value
            _loss, raw_grads = entry[:native_fn].call(*flat_inputs)
            value = state[:captured_value]
            value = fun.call(*args, **kwargs) if value.nil?
            [value, rebuild_grad_result(raw_grads, selections, argnames)]
          else
            raw_grads = entry[:native_fn].call(*flat_inputs)
            rebuild_grad_result(raw_grads, selections, argnames)
          end
        ensure
          grad_call_state_pop(entry[:call_state]) unless entry.nil?
        end
      end

      def grad_call_state_current(call_state)
        thread = Thread.current
        call_state[:mutex].synchronize do
          stack = call_state[:stacks][thread]
          stack&.last
        end
      end

      def grad_call_state_push(call_state, state)
        thread = Thread.current
        call_state[:mutex].synchronize do
          stack = call_state[:stacks][thread]
          if stack.nil?
            stack = []
            call_state[:stacks][thread] = stack
          end
          stack << state
        end
      end

      def grad_call_state_pop(call_state)
        thread = Thread.current
        call_state[:mutex].synchronize do
          stack = call_state[:stacks][thread]
          return if stack.nil?

          stack.pop
          call_state[:stacks].delete(thread) if stack.empty?
        end
      end

      def extract_loss(output)
        return output if output.is_a?(MLX::Core::Array)

        if output.is_a?(::Array) && !output.empty? && output[0].is_a?(MLX::Core::Array)
          return output[0]
        end

        raise ArgumentError,
              "function must return an MLX::Core::Array or an Array whose first element is an MLX::Core::Array"
      end

      def build_target_selections(args, kwargs, argnums, argnames)
        positional = []
        keyword = []
        flat_inputs = []

        argnums.each do |index|
          if index >= args.length
            raise ArgumentError,
                  "Can't compute gradient for positional argument #{index} when #{args.length} positional arguments were provided"
          end
          spec = flatten_tree_spec(args[index], flat_inputs, true)
          positional << { index: index, spec: spec }
        end

        argnames.each do |name|
          key = kwarg_key_for_name(kwargs, name)
          unless key
            raise ArgumentError,
                  "Can't compute gradient for keyword argument '#{name}' because it was not provided"
          end
          spec = flatten_tree_spec(kwargs[key], flat_inputs, true)
          keyword << { key: key, name: name, spec: spec }
        end

        [{ positional: positional, keyword: keyword }, flat_inputs]
      end

      def grad_selection_cache_key(selections)
        positional = selections[:positional].map do |entry|
          "#{entry[:index]}:#{structure_cache_key(entry[:spec])}"
        end
        keyword = selections[:keyword].map do |entry|
          "#{entry[:name]}:#{entry[:key]}:#{structure_cache_key(entry[:spec])}"
        end
        "P[#{positional.join(',')}]K[#{keyword.join(',')}]"
      end

      def normalize_raw_grads(raw)
        normalize_array_sequence(raw, "gradient")
      end

      def rebuild_grad_result(raw_grads, selections, argnames)
        grad_arrays = normalize_raw_grads(raw_grads)
        cursor = 0

        positional_grads = selections[:positional].map do |entry|
          value, cursor = inflate_tree_from_arrays(entry[:spec], grad_arrays, cursor)
          value
        end
        keyword_grads = {}
        selections[:keyword].each do |entry|
          value, cursor = inflate_tree_from_arrays(entry[:spec], grad_arrays, cursor)
          keyword_grads[entry[:name]] = value
        end
        unless cursor == grad_arrays.length
          raise RuntimeError, "internal gradient reconstruction mismatch"
        end

        if argnames.empty?
          return positional_grads[0] if positional_grads.length == 1
          return positional_grads
        end

        positional_out = if positional_grads.empty?
          nil
        elsif positional_grads.length == 1
          positional_grads[0]
        else
          positional_grads
        end
        [positional_out, keyword_grads]
      end

      def apply_flat_vars_to_targets(args, kwargs, selections, flat_vars)
        rebuilt_args = args.dup
        rebuilt_kwargs = kwargs.dup
        cursor = 0

        selections[:positional].each do |entry|
          value, cursor = inflate_tree_from_arrays(entry[:spec], flat_vars, cursor)
          rebuilt_args[entry[:index]] = value
        end

        selections[:keyword].each do |entry|
          value, cursor = inflate_tree_from_arrays(entry[:spec], flat_vars, cursor)
          rebuilt_kwargs[entry[:key]] = value
        end

        unless cursor == flat_vars.length
          raise RuntimeError, "internal target reconstruction mismatch"
        end
        [rebuilt_args, rebuilt_kwargs]
      end

      def kwarg_key_for_name(kwargs, name)
        symbol = name.to_sym
        return symbol if kwargs.key?(symbol)
        return name if kwargs.key?(name)

        nil
      end

      # A scalar axis applies to every leaf of the corresponding subtree.
      # MLX uses -1 for unmapped inputs, so normalize negative axes first.
      def vmap_axes(tree, axes, flat = [])
        tree = tree.state if tree.is_a?(MLX::NN::Module)
        tree = Tree.sequence(tree)
        axes = Tree.sequence(axes)
        subtree = axes.is_a?(::Array) || axes.is_a?(::Hash)
        case tree
        when ::Array
          if subtree && (!axes.is_a?(::Array) || axes.size != tree.size)
            raise ArgumentError, "[vmap] axes must match the array structure"
          end
          tree.each_with_index { |child, i| vmap_axes(child, subtree ? axes[i] : axes, flat) }
        when ::Hash
          if subtree && (!axes.is_a?(::Hash) || tree.size != axes.size || (tree.keys - axes.keys).any?)
            raise ArgumentError, "[vmap] axes must match the hash structure"
          end
          tree.each { |k, child| vmap_axes(child, subtree ? axes.fetch(k) : axes, flat) }
        when Array
          axis = axes.is_a?(::Array) && axes.size == 1 ? axes.first : axes
          if axis.nil?
            flat << -1
          elsif axis.is_a?(Integer) && axis.between?(-tree.ndim, tree.ndim - 1)
            flat << (axis.negative? ? tree.ndim + axis : axis)
          else
            raise ArgumentError, "[vmap] invalid vectorization axis #{axis.inspect} for shape #{tree.shape}"
          end
        else
          raise TypeError, "[vmap] expected a tree of MLX arrays"
        end
        flat
      end

      # Store locations instead of copies so externally held nested state (for
      # example an optimizer or the random key) keeps its identity.
      def capture_slots(tree, slots = [])
        return slots if tree.nil?
        return slots << [tree, 0] if tree.is_a?(RandomState)

        tree = tree.state if tree.is_a?(MLX::NN::Module)
        keys = case tree
        when ::Hash then tree.each_key
        when ::Array then tree.each_index
        when ::Struct then tree.members
        else raise ArgumentError, "compiled state must be an array, hash, mutable struct, module or random state"
        end
        keys.each do |key|
          case (item = tree[key])
          when MLX::Core::Array then slots << [tree, key]
          when ::Array, ::Hash, ::Struct, MLX::NN::Module, RandomState then capture_slots(item, slots)
          end
        end
        slots
      end

      def compile_tree(fun, input_spec, inputs, outputs, shapeless)
        output_spec = nil
        lifted = lambda do |*flat_vars|
          (args, kwargs), cursor = inflate_tree_from_arrays(input_spec, flat_vars, 0)
          slots = capture_slots(inputs)
          originals = slots.map { |obj, key| obj[key] }
          begin
            slots.each_with_index { |(obj, key), i| obj[key] = flat_vars.fetch(cursor + i) }
            output = fun.call(*args, **kwargs)
            arrays = []
            output_spec = flatten_tree_spec(output, arrays, false)
            capture_slots(outputs).each { |obj, key| arrays << obj[key] }
            arrays
          ensure
            slots.each_with_index { |(obj, key), i| obj[key] = originals[i] }
          end
        end
        { fn: native_compile(lifted, inputs, outputs, shapeless), output_spec: -> { output_spec } }
      end

      def flatten_tree_spec(value, arrays, strict_arrays)
        value = value.state if value.is_a?(MLX::NN::Module)
        if value.is_a?(MLX::Core::Array)
          arrays << value
          return ARRAY_LEAF
        end
        sequence = Tree.sequence(value)
        if sequence.is_a?(::Array)
          return [:array, sequence.map { |item| flatten_tree_spec(item, arrays, strict_arrays) }, value.class]
        end
        if value.is_a?(::Hash)
          return [:hash, value.map { |k, v| [k, flatten_tree_spec(v, arrays, strict_arrays)] }]
        end
        if strict_arrays
          raise TypeError, "[tree_flatten] The argument should contain only arrays"
        end
        if value.nil? || value.is_a?(::Numeric) || value.is_a?(::String) ||
            value.is_a?(::Symbol) || value == true || value == false
          return [:const, value]
        end
        raise TypeError,
              "[compile] Function arguments and outputs must be trees of arrays or constants (Numeric, String, Symbol, true/false, nil)"
      end

      def structure_cache_key(spec)
        return "A" if spec == ARRAY_LEAF

        tag, payload = spec
        case tag
        when :array
          "L#{spec[2].object_id}[#{payload.map { |entry| structure_cache_key(entry) }.join(",")}]"
        when :hash
          pairs = payload.map do |key, child|
            "#{key.inspect}:#{structure_cache_key(child)}"
          end
          "H{#{pairs.join(",")}}"
        when :const
          "C(#{payload.class}:#{payload.inspect})"
        else
          raise ArgumentError, "invalid tree specification"
        end
      end

      def inflate_tree_from_arrays(spec, arrays, cursor)
        return [arrays.fetch(cursor), cursor + 1] if spec == ARRAY_LEAF

        tag, payload = spec
        case tag
        when :array
          out = []
          payload.each do |child_spec|
            item, cursor = inflate_tree_from_arrays(child_spec, arrays, cursor)
            out << item
          end
          [Tree.rebuild(spec[2], out), cursor]
        when :hash
          out = {}
          payload.each do |key, child_spec|
            item, cursor = inflate_tree_from_arrays(child_spec, arrays, cursor)
            out[key] = item
          end
          [out, cursor]
        when :const
          [payload, cursor]
        else
          raise ArgumentError, "invalid tree specification"
        end
      end

      def normalize_array_sequence(raw, context)
        return [raw] if raw.is_a?(MLX::Core::Array)

        if raw.is_a?(::Array) && raw.all? { |item| item.is_a?(MLX::Core::Array) }
          return raw
        end
        raise TypeError, "unexpected #{context} return type"
      end

      def normalize_array_output(raw, context)
        if raw.is_a?(MLX::Core::Array)
          [raw]
        elsif raw.is_a?(::Array) && raw.all? { |item| item.is_a?(MLX::Core::Array) }
          raw
        else
          raise TypeError, "unexpected #{context} type"
        end
      end

    end

    class Device
      def self.new(kind = nil, number = 0, type: kind, index: number)
        super(type, index)
      end

      def hash
        [type, index].hash
      end

      alias_method :native_equal, :== if method_defined?(:==) && !method_defined?(:native_equal)

      def ==(other)
        if other.is_a?(::Symbol) || other.is_a?(::String)
          type == other.to_sym
        else
          native_equal(other)
        end
      end

      remove_method(:eql?) if method_defined?(:eql?) && instance_method(:eql?).owner == self
      alias_method :eql?, :native_equal
    end

    class Stream
      def hash
        [is_a?(ThreadLocalStream), index, device].hash
      end
    end

    class Array
      include DLPackCompatible

      EPSILON_BY_DTYPE = {
        "float16" => 9.765625e-4,
        "bfloat16" => 7.8125e-3,
        "float32" => 1.1920928955078125e-7,
        "float64" => Float::EPSILON,
        "complex64" => 1.1920928955078125e-7
      }.freeze

      def T
        transpose
      end

      def at
        ArrayAt.new(self)
      end

      def itemsize
        dtype.size
      end

      def nbytes
        size * itemsize
      end

      %i[
        real imag add subtract multiply divide exp sin cos mean sum var std max min squeeze square
        sqrt rsqrt reciprocal abs all any argmax argmin astype conj cummax cummin cumprod cumsum
        diag diagonal flatten log log10 log1p log2 logcumsumexp logsumexp maximum minimum moveaxis
        prod round split swapaxes view
      ].each do |name|
        define_method(name) { |*args, **opts| Core.public_send(name, self, *args, **opts) }
      end

      def reshape(*shape, stream: nil)
        target = shape.length == 1 && shape.first.is_a?(::Array) ? shape.first : shape
        Core.reshape(self, target, stream: stream)
      end

      def transpose(*args, axes: nil, stream: nil)
        raise ArgumentError, "multiple values for axes" if axes && !args.empty?

        axes ||= args.length > 1 || args.first.is_a?(Integer) ? args : args.first
        Core.transpose(self, axes, stream: stream)
      end

      def eps
        dtype_name = if dtype.respond_to?(:name)
          dtype.name.to_s
        else
          dtype.to_s
        end
        EPSILON_BY_DTYPE.fetch(dtype_name, Float::EPSILON)
      end

      def tolist
        to_a
      end

      def __add__(other)
        add(other)
      end

      def __sub__(other)
        subtract(other)
      end

      def __mul__(other)
        multiply(other)
      end

      def __truediv__(other)
        divide(other)
      end

      def __div__(other)
        __truediv__(other)
      end

      def __matmul__(other)
        MLX::Core.matmul(self, other)
      end

      def __imatmul__(other)
        __matmul__(other)
      end

      def __len__
        shape.first || raise(TypeError, "scalar arrays have no length")
      end
      alias length __len__

      def each
        return enum_for(__method__) { length } unless block_given?

        length.times { |index| yield self[index] }
        self
      end

      def __iter__
        ArrayIterator.new(self)
      end

      def __next__
        @__mlx_array_iterator ||= __iter__
        @__mlx_array_iterator.__next__
      end

      def __init__(*_)
        self
      end

      def __repr__
        to_s
      end

      def __bool__
        raise ArgumentError, "The truth value of an array with more than one element is ambiguous" if size != 1

        value = item
        value.is_a?(Numeric) ? !value.zero? : !!value
      end

      def __int__
        raise ArgumentError, "only size-1 arrays can be converted to Integer" if size != 1

        Integer(numeric_item)
      end

      def __float__
        raise ArgumentError, "only size-1 arrays can be converted to Float" if size != 1

        Float(numeric_item)
      end

      def __hash__
        object_id.hash
      end

      def __array_namespace__(api_version: nil)
        raise NotImplementedError, "Explicitly specifying api_version is not yet implemented." if api_version

        MLX::Core
      end

      def __eq__(other)
        MLX::Core.equal(self, other)
      end

      def __ne__(other)
        MLX::Core.not_equal(self, other)
      end

      def __abs__
        MLX::Core.abs(self)
      end

      def __neg__
        MLX::Core.negative(self)
      end

      def -@
        __neg__
      end

      def __pow__(other)
        MLX::Core.power(self, other)
      end

      def __rpow__(other)
        MLX::Core.power(other, self)
      end

      def __floordiv__(other)
        MLX::Core.floor_divide(self, other)
      end

      def __mod__(other)
        MLX::Core.remainder(self, other)
      end

      def __rmod__(other)
        MLX::Core.remainder(other, self)
      end

      def __radd__(other)
        MLX::Core.add(other, self)
      end

      def __rsub__(other)
        MLX::Core.subtract(other, self)
      end

      def __rmul__(other)
        MLX::Core.multiply(other, self)
      end

      def __rtruediv__(other)
        MLX::Core.divide(other, self)
      end

      def __rdiv__(other)
        __rtruediv__(other)
      end

      def __and__(other)
        MLX::Core.bitwise_and(self, other)
      end

      def __or__(other)
        MLX::Core.bitwise_or(self, other)
      end

      def __xor__(other)
        MLX::Core.bitwise_xor(self, other)
      end

      def __invert__
        MLX::Core.bitwise_invert(self)
      end

      def __lshift__(other)
        MLX::Core.left_shift(self, other)
      end

      def __rshift__(other)
        MLX::Core.right_shift(self, other)
      end

      def __lt__(other)
        MLX::Core.less(self, other)
      end

      def <(other)
        __lt__(other)
      end

      def __le__(other)
        MLX::Core.less_equal(self, other)
      end

      def <=(other)
        __le__(other)
      end

      def __gt__(other)
        MLX::Core.greater(self, other)
      end

      def >(other)
        __gt__(other)
      end

      def __ge__(other)
        MLX::Core.greater_equal(self, other)
      end

      def >=(other)
        __ge__(other)
      end

      def __iadd__(other)
        __add__(other)
      end

      def __isub__(other)
        __sub__(other)
      end

      def __imul__(other)
        __mul__(other)
      end

      def __itruediv__(other)
        __truediv__(other)
      end

      def __ifloordiv__(other)
        __floordiv__(other)
      end

      def __imod__(other)
        __mod__(other)
      end

      def __ipow__(other)
        __pow__(other)
      end

      def __iand__(other)
        __and__(other)
      end

      def __ior__(other)
        __or__(other)
      end

      def __ixor__(other)
        __xor__(other)
      end

      def __ilshift__(other)
        __lshift__(other)
      end

      def __irshift__(other)
        __rshift__(other)
      end

      def __rfloordiv__(other)
        MLX::Core.floor_divide(other, self)
      end

      alias ** __pow__
      alias % __mod__
      alias & __and__
      alias | __or__
      alias ^ __xor__
      alias ~ __invert__
      alias << __lshift__
      alias >> __rshift__
      alias to_i __int__
      alias to_f __float__

      def coerce(other)
        if other.is_a?(MLX::Core::Array)
          [other, self]
        elsif other.is_a?(::Numeric)
          [scalar_operand(other), self]
        else
          raise TypeError, "#{other.class} can't be coerced into MLX::Core::Array"
        end
      end

      def __copy__
        Core.copy(self)
      end

      def __deepcopy__(_memo = nil)
        __copy__
      end

      def marshal_dump
        [shape, dtype.name, __bytes__]
      end

      def __getstate__
        { "values" => to_a, "dtype" => dtype.name.to_s, "shape" => shape }
      end

      def __setstate__(state)
        values = state.fetch("values") { state.fetch(:values) }
        dtype_name = state["dtype"] || state[:dtype]
        dims = state["shape"] || state[:shape]
        array = Core.array(values, dtype_name)
        dims ? array.reshape(dims) : array
      end

      def __format__(format_spec = "")
        # Continue to accept Ruby printf specifications as well as the
        # precision, sign and width syntax used by MLX scalar formats.
        spec = format_spec.to_s
        if spec.start_with?("%") && spec != "%"
          return size == 1 ? ::Kernel.format(spec, numeric_item) : to_a.to_s
        end
        unless ndim.zero?
          raise TypeError, "only scalar arrays support format specifications" unless spec.empty?

          return to_s
        end

        value = item
        if spec.empty?
          return value ? "True" : "False" if dtype == Core.bool_

          return value.to_s
        end
        value = value ? 1 : 0 if dtype == Core.bool_
        match = /\A(?:(.?)([<^>]))?([+ -]?[#]?0?)(\d*)(\.\d+)?([bcdeEfFgGoxX%]?)\z/.match(spec)
        raise ArgumentError, "invalid number format #{spec.inspect}" unless match

        fill, alignment, flags, width, precision, kind = match.captures
        kind = (precision || value.is_a?(Float)) ? "g" : "d" if kind.empty?
        percent = kind == "%"
        kind = "f" if percent || kind == "F"
        value *= 100 if percent
        formatted = ::Kernel.format("%#{flags}#{width unless alignment}#{precision}#{kind}", value)
        formatted += "%" if percent
        fill = " " if fill.to_s.empty?
        case alignment
        when "<" then formatted.ljust(width.to_i, fill)
        when ">" then formatted.rjust(width.to_i, fill)
        when "^" then formatted.center(width.to_i, fill)
        else formatted
        end
      end

      private def numeric_item
        value = item
        dtype == Core.bool_ ? (value ? 1 : 0) : value
      end

      def __dlpack__(queue = nil, stream: queue, max_version: nil, dl_device: nil, copy: nil)
        unless stream.nil? || stream.is_a?(::Integer)
          raise ArgumentError, "__dlpack__ stream must be nil or Integer"
        end
        device = dl_device || __dlpack_device
        unless device.is_a?(::Array) && device.size == 2 && device.all?(Integer)
          raise ArgumentError, "dl_device must be a pair of integers"
        end
        unless device[0] == 1 || (device[0] == 8 && Core.metal_is_available)
          raise ArgumentError, "cannot export to the requested DLPack device"
        end

        DLPackCapsule.new(copy ? Core.copy(self) : self, device: device, stream: stream, copied: !!copy)
      end

      def __dlpack_device
        # MLX exports CPU or Metal buffers, regardless of the active stream.
        [Core.metal_is_available ? 8 : 1, 0]
      end

      alias __dlpack_device__ __dlpack_device
    end
  end
end

require_relative "core/operations"
require_relative "core/array_api"
require_relative "core/indexing"
require_relative "core/quantized_products"
require_relative "core/namespaces"
