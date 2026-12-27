# frozen_string_literal: true

module MLX
  module Core
    # The flat Core API predates the Python submodules. Share the implementations
    # while preserving distinct names for functions such as split and trace.
    module Namespace
      def forward(*methods, **renamed)
        methods.each { |name| renamed[name] = name }
        renamed.each do |name, target|
          define_singleton_method(name) { |*args, **kwargs, &block| Core.public_send(target, *args, **kwargs, &block) }
        end
      end
    end

    module FFT
      extend Namespace
      forward :fft, :fft2, :fftn, :ifft, :ifft2, :ifftn, :rfft, :rfft2, :rfftn, :irfft, :irfft2,
              :irfftn, :fftshift, :ifftshift, :fftfreq, :rfftfreq, :hfft, :ihfft, :stft, :istft
    end

    module Linalg
      extend Namespace
      forward :cholesky, :cholesky_inv, :cross, :det, :eig, :eigh, :eigvals, :eigvalsh,
              :inv, :lu, :lu_factor, :matmul, :matrix_norm, :matrix_power, :matrix_rank,
              :matrix_transpose, :norm, :outer, :pinv, :qr, :slogdet, :solve, :solve_triangular,
              :svd, :svdvals, :tensordot, :tri_inv,
              :vecdot, :vector_norm

      def self.diagonal(x, offset: 0, stream: nil)
        Core.diagonal(x, offset, -2, -1, stream)
      end

      def self.trace(x, offset: 0, dtype: nil, stream: nil)
        Core.trace(x, offset, -2, -1, dtype, stream)
      end
    end

    module Fast
      extend Namespace
      forward :cross_entropy, :cuda_kernel, :gated_delta_update, :layer_norm, :metal_kernel,
              :precompiled_cuda_kernel, :rms_norm, :rope, :scaled_dot_product_attention

      if Core.respond_to?(:native_compile_graph, true)
        # Replay a pure function over a flat list of tensors. Reuse only the
        # most recent shape, dtype and stream signature. Pass changing weights
        # explicitly. With fuse: true, MLX optimizes the graph once and may
        # compile kernels on first evaluation. The default avoids JIT work.
        def self.compile_graph(fun, fuse: false)
          return Core.__send__(:native_compile_graph, fun, true) if fuse

          Core.__send__(:native_compile_graph, fun)
        end
      end

      if Core.respond_to?(:native_prefix_attention, true)
        def self.prefix_attention(q, k, v, length, scale:, mask: nil, sinks: nil, stream: nil)
          Core.__send__(:native_prefix_attention, q, k, v, length, scale, mask, sinks, stream)
        end
      end

      if Core.respond_to?(:native_try_prefix_update_attention, true)
        # Append K and V to fixed-capacity buffers and attend to their valid
        # prefix. Return nil without modifying either buffer when the update
        # needs growth, custom indexing or a graph transformation.
        def self.try_prefix_update_attention!(q, k, v, keys, values, offset, scale:, mask: nil, sinks: nil, stream: nil)
          Core.__send__(:native_try_prefix_update_attention, q, k, v, keys, values, offset, scale, mask, sinks, stream)
        end
      end
    end

    module Distributed
      extend Namespace
      Group = Core::Group if MLX.native_available?
      forward :all_gather, :all_max, :all_min, :all_sum, :init, :recv, :recv_like, :send,
              :sum_scatter, is_available: :distributed_is_available
    end

    module Metal
      extend Namespace
      forward :clear_cache, :get_active_memory, :get_cache_memory, :get_peak_memory,
              :reset_peak_memory, :set_cache_limit, :set_memory_limit, :set_wired_limit,
              device_info: :metal_device_info, is_available: :metal_is_available,
              is_nax_available: :metal_is_nax_available, start_capture: :metal_start_capture,
              stop_capture: :metal_stop_capture
    end

    module Cuda
      extend Namespace
      forward get_arch_list: :cuda_get_arch_list, is_available: :cuda_is_available
    end

    # Compiled functions may capture this object on one thread and run on
    # another. Resolve the mutable key at each access, including during tracing.
    class RandomState
      include Enumerable

      def size = 1
      alias length size

      def [](index)
        check_index(index)
        thread = Thread.current
        thread.thread_variable_get(:mlx_random_key) ||
          thread.thread_variable_set(:mlx_random_key, Core.key(::Random.new_seed % (1 << 64)))
      end

      def []=(index, key)
        check_index(index)
        raise TypeError, "expected an MLX array for the random key" unless key.is_a?(Core::Array)

        Thread.current.thread_variable_set(:mlx_random_key, key)
      end

      def each
        return enum_for(:each) { size } unless block_given?

        yield self[0]
        self
      end

      # Retain the Ruby snapshot and restore idiom from the Array-based state.
      def dup = to_a

      def replace(snapshot)
        raise ArgumentError, "expected a single random key" unless snapshot.size == 1

        self[0] = snapshot.first
        self
      end

      private

      def check_index(index)
        raise IndexError, "random state index out of range" unless index == 0 || index == -1
      end
    end
    private_constant :RandomState

    module Random
      extend Namespace
      STATE = RandomState.new.freeze
      private_constant :STATE

      forward :seed, :key, :randint, :bernoulli, :truncated_normal, :gumbel, :categorical,
              :permutation, :multivariate_normal

      def self.split(key, num: 2, stream: nil)
        Core.random_split(key, num, stream: stream)
      end

      def self.uniform(low: 0, high: 1, shape: [], dtype: nil, key: nil, stream: nil)
        Core.uniform(shape, low, high, dtype, key, stream: stream)
      end

      %i[normal laplace].each do |name|
        define_singleton_method(name) do |shape: [], dtype: nil, loc: nil, scale: nil, key: nil, stream: nil|
          Core.public_send(name, shape, loc, scale, dtype, key, stream: stream)
        end
      end

      Arguments.functions(self, :split, :uniform, :normal, :laplace)

      def self.state = STATE

      def self.next_key
        next_state, key = Core.random_split(state[0])
        state[0] = next_state
        key
      end
    end

    module Operations
      def metal_kernel(*args, compile_options: nil, **options)
        if compile_options
          raise TypeError, "compile_options must be a Hash" unless compile_options.is_a?(Hash)

          compile_options = compile_options.transform_keys(&:to_sym)
          unknown = compile_options.keys - [:math_mode]
          raise ArgumentError, "unknown Metal compile options: #{unknown}" unless unknown.empty?
        end
        values = kernel_arguments(args, options, header: "", ensure_row_contiguous: true, atomic_outputs: false)
        super(*values, compile_options&.fetch(:math_mode, nil))
      end

      def cuda_kernel(*args, **options)
        super(*kernel_arguments(args, options, header: "", ensure_row_contiguous: true, shared_memory: 0))
      end

      def precompiled_cuda_kernel(*args, **options)
        fields = %i[name compiled_source inputs output_shapes output_dtypes scalars grid threadgroup]
        super(*kernel_arguments(args, options, fields, shared_memory: 0, init_value: nil,
                               ensure_row_contiguous: false, stream: nil))
      end

      def kernel_arguments(args, options, required = %i[name input_names output_names source], **defaults)
        names = required + defaults.keys
        raise ArgumentError, "too many kernel arguments" if args.length > names.length

        values = names.drop(args.length).map do |key|
          options.key?(key) ? options.delete(key) : defaults.fetch(key) { raise ArgumentError, "missing #{key}" }
        end
        raise ArgumentError, "unexpected kernel options: #{options.keys}" unless options.empty?

        args + values
      end
      private :kernel_arguments

      operation :init, 0, strict: false, backend: "any", all_gather_factory: nil
      operation :distributed_is_available, 0, backend: nil
      %i[all_gather all_max all_min all_sum sum_scatter].each do |name|
        operation name, 1, group: nil, stream: nil
      end
      %i[send recv_like].each { |name| operation name, 2, group: nil, stream: nil }
      operation :recv, 3, group: nil, stream: nil
      %i[fftshift ifftshift].each { |name| operation name, 1, axes: nil, stream: nil }
      %i[qr inv pinv lu lu_factor eig eigvals].each { |name| operation name, 1, stream: nil }
      %i[tri_inv cholesky cholesky_inv].each { |name| operation name, 1, upper: false, stream: nil }
      %i[eigh eigvalsh].each do |name|
        define_method(name) do |a, triangle = "L", target = nil, uplo: triangle, stream: target, **options|
          raise ArgumentError, "unknown #{name} options" unless (options.keys - [:UPLO]).empty?

          super(a, options.fetch(:UPLO, uplo), stream)
        end
      end
      operation :solve, 2, stream: nil
      operation :solve_triangular, 2, upper: false, stream: nil
      operation :cross, 2, axis: -1, stream: nil
      operation :svd, 1, compute_uv: true, stream: nil

      def svdvals(a, stream: nil)
        return self.stream(stream) { svdvals(a) } if stream

        a = asarray(a)
        raise ArgumentError, "svdvals expects at least two dimensions" if a.ndim < 2
        unless [float32, float64, complex64].include?(a.dtype)
          raise ArgumentError, "svdvals expects float32, float64 or complex64"
        end
        if a.size.zero?
          return zeros([*a.shape[0...-2], a.shape.last(2).min], dtype: a.dtype == complex64 ? float32 : a.dtype)
        end

        # MLX 0.33.0 provides LAPACK SVD on the CPU. Preserve the caller's
        # stream for the result and all subsequent operations.
        return svd(a, compute_uv: false) if default_device == cpu

        copy(svd(a, compute_uv: false, stream: cpu))
      end

      def matrix_rank(a, rtol: nil, stream: nil)
        return self.stream(stream) { matrix_rank(a, rtol: rtol) } if stream

        a = asarray(a)
        values = svdvals(a)
        return zeros(a.shape[0...-2], dtype: int32) if values.size.zero?

        tolerance = if rtol.nil?
          a.shape.last(2).max * finfo(values.dtype).eps
        else
          expand_dims(asarray(rtol, dtype: values.dtype), -1)
        end
        cutoff = max(values, axis: -1, keepdims: true) * tolerance
        sum(values > cutoff, axis: -1, dtype: int32)
      end

      def matrix_power(a, n, stream: nil)
        return self.stream(stream) { matrix_power(a, n) } if stream

        a = asarray(a)
        raise TypeError, "matrix_power expects an integer exponent" unless n.is_a?(Integer)
        raise ArgumentError, "matrix_power expects square matrices" if a.ndim < 2 || a.shape[-1] != a.shape[-2]
        raise ArgumentError, "matrix_power expects an inexact dtype" unless issubdtype(a.dtype, inexact)
        return broadcast_to(eye(a.shape.last).astype(a.dtype), a.shape) if n.zero?

        if n.negative?
          raise ArgumentError, "negative powers require a CPU stream" unless default_device == cpu
          unless [float32, float64].include?(a.dtype)
            raise ArgumentError, "negative powers require float32 or float64"
          end
          a = inv(a)
          n = -n
        end
        result = nil
        while n.positive?
          result = result ? matmul(result, a) : a if n.odd?
          n >>= 1
          a = matmul(a, a) if n.positive?
        end
        result
      end

      def clear_streams
        Thread.current.thread_variable_set(:mlx_random_key, nil)
        super
      end

      def seed(value)
        super(value)
        Random.state[0] = key(value)
        nil
      end
      alias random_seed seed

      def random_split(key, count = nil, num: count, stream: nil)
        return self.stream(stream) { super(key, num) } if stream

        super(key, num)
      end

      def random_uniform(*args, **opts)
        uniform(*args, **opts)
      end

      def self.distribution(name, required, **defaults)
        keys = defaults.keys + [:stream]
        define_method(name) do |*args, **options|
          # Earlier Ruby calls used one slot for shape or num_samples,
          # immediately followed by the key.
          args.insert(3, nil) if name == :categorical && args[3].is_a?(Core::Array)
          unless args.size.between?(required, required + keys.size)
            raise ArgumentError, "invalid argument count for #{name}"
          end
          remaining = keys.drop(args.size - required)
          unknown = options.keys - remaining
          raise ArgumentError, "invalid or duplicate keywords: #{unknown}" unless unknown.empty?

          args.concat(remaining.map { |k| options.fetch(k, defaults[k]) })
          stream = args.pop
          if name == :categorical
            count = args.delete_at(3)
            raise ArgumentError, "specify only one of shape and num_samples" if args[2] && count
            args[2] ||= count
          end
          args[-1] ||= Random.next_key
          stream ? self.stream(stream) { super(*args) } : super(*args)
        end
      end

      distribution :uniform, 0, shape: [], low: nil, high: nil, dtype: nil, key: nil
      %i[normal laplace].each { |name| distribution name, 0, shape: [], loc: nil, scale: nil, dtype: nil, key: nil }
      distribution :randint, 2, shape: [], dtype: nil, key: nil
      distribution :bernoulli, 0, p: 0.5, shape: nil, key: nil
      distribution :truncated_normal, 2, shape: nil, dtype: nil, key: nil
      distribution :gumbel, 0, shape: [], dtype: nil, key: nil
      distribution :categorical, 1, axis: -1, shape: nil, num_samples: nil, key: nil
      distribution :permutation, 1, axis: 0, key: nil
      distribution :multivariate_normal, 2, shape: [], dtype: nil, key: nil

      # Python allows some required arguments to be named. Resolve these
      # before dispatching optional arguments to the Ruby or native method.
      # A leading :_ marks a parameter that is positional-only upstream.
      def self.inputs(keys, *methods, on: Core)
        return unless MLX.native_available?

        Arguments.functions(on, *methods, inputs: keys)
      end

      inputs %i[a], :asarray, :isnan, :isinf, :isfinite, :isposinf, :isneginf, :conj, :conjugate,
             :bitwise_invert, :nan_to_num, :diagonal, :hadamard_transform, :slice, :view, :pad
      inputs %i[a b], :add, :subtract, :multiply, :divide, :divmod, :floor_divide, :remainder,
             :equal, :not_equal, :less, :less_equal, :greater, :greater_equal, :array_equal, :kron,
             :bitwise_and, :bitwise_or, :bitwise_xor, :left_shift, :right_shift
      inputs %i[a update], :slice_update
      inputs %i[shape], :zeros, :ones
      inputs %i[shape vals], :full
      inputs %i[a vals], :full_like
      inputs %i[n], :eye, :tri, :identity, :fftfreq, :rfftfreq
      inputs %i[M], :bartlett, :blackman, :hamming, :hanning
      inputs %i[start stop], :linspace
      inputs %i[x], :tril, :triu, :from_fp8, :to_fp8
      inputs %i[_ indices], :take, :take_along_axis
      inputs %i[_ indices values], :put_along_axis
      inputs %i[_ shape], :broadcast_to
      inputs %i[_ axis shape], :unflatten
      inputs %i[arrays], :concat, :concatenate, :stack
      inputs %i[array], :repeat
      inputs %i[_ _ scales], :quantized_matmul, :gather_qmm
      inputs %i[_ scales], :dequantize
      inputs %i[_ _ segments], :segmented_mm
      inputs %i[x w], :qqmm
      inputs %i[arg1 arg2], :issubdtype
      inputs %i[dtype kind], :isdtype
      inputs %i[from_ to], :can_cast
      inputs %i[subscripts], :einsum, :einsum_path
      inputs %i[inputs dependencies], :depends
      inputs %i[fun], :grad, :value_and_grad, :checkpoint, :compile, :vmap
      inputs %i[fun primals tangents], :jvp
      inputs %i[fun primals cotangents], :vjp
      inputs %i[file], :savez, :savez_compressed, :import_function, :export_to_dot
      inputs %i[file arr], :save
      inputs %i[file arrays], :save_safetensors, :save_gguf
      inputs %i[file_or_callback fun], :export_function
      inputs %i[file fun], :exporter
      inputs %i[device], :set_default_device, :default_stream, :new_stream, :new_thread_local_stream,
             :new_thread_unsafe_stream, :is_available
      inputs %i[device_type], :device_count
      inputs %i[stream], :set_default_stream
      inputs %i[s], :stream
      inputs %i[limit], :set_memory_limit, :set_cache_limit, :set_wired_limit
      inputs %i[path], :metal_start_capture
      inputs %i[name default_value], :get, on: Config
      inputs %i[name value], :update, on: Config

      inputs %i[a], :fft, :ifft, :fft2, :ifft2, :fftn, :ifftn, :rfft, :irfft, :rfft2, :irfft2,
             :rfftn, :irfftn, :hfft, :ihfft, :fftshift, :ifftshift, :qr, :inv, :pinv, :eig,
             :eigvals, :eigh, :eigvalsh, :lu, :lu_factor, :cholesky, :cholesky_inv, :tri_inv,
             :det, :slogdet, :svd, :svdvals
      inputs %i[x], :stft, :all_sum, :all_max, :all_min, :all_gather, :sum_scatter
      inputs %i[stft_matrix], :istft
      inputs %i[a b], :cross, :solve, :solve_triangular
      inputs %i[logits targets], :cross_entropy
      inputs %i[x dst], :send
      inputs %i[x src], :recv_like
      inputs %i[shape dtype src], :recv
      inputs %i[seed], :seed, :key
      inputs %i[low high], :randint
      inputs %i[lower upper], :truncated_normal
      inputs %i[logits], :categorical
      inputs %i[mean cov], :multivariate_normal
      inputs %i[x], :permutation
    end
  end
end
