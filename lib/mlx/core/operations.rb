# frozen_string_literal: true

module MLX
  module Core
    # Keep the original positional order, including stream arguments, while
    # accepting named options from the Python API.
    module Operations
      UNSET = Object.new.freeze
      private_constant :UNSET

      # Preserve a bound method before installing a Ruby signature. Defining
      # these methods directly on Core keeps ordinary Ruby overrides and
      # alias_method working for DSL extensions.
      def self.native_method(name)
        original = Core.method(name)
        Core.singleton_class.remove_method(name)
        original
      end

      def self.operation(name, required, scoped: false, **defaults)
        return unless MLX.native_available?

        native = native_method(name)
        # When the required arguments have names, bind them here. Wrapping
        # this method a second time allocates another argument list even
        # on the common path where every input is positional.
        if required.is_a?(::Array)
          inputs = required
          binding = Arguments.new(inputs)
          required = inputs.length
        end
        indices = defaults.keys.each_with_index.to_h.freeze
        maximum = required + indices.length
        # Cache missing trailing arguments at definition time. Tensor
        # operations often pass all parameters except the stream.
        values = defaults.values
        suffixes = (0...values.size).map { |i| values.drop(i).freeze }.freeze
        Core.define_singleton_method(name) do |*args, **options|
          binding.bind(args, options) if binding && args.length < required && !options.empty?
          unless args.length.between?(required, maximum)
            raise ArgumentError, "#{name} expects #{required}..#{maximum} positional arguments"
          end
          target = options.delete(:stream) if scoped
          supplied = args.length - required
          args.concat(suffixes[supplied]) if args.length < maximum
          options.each do |key, value|
            index = indices[key]
            raise ArgumentError, "multiple values for #{key}" if !index && inputs&.include?(key)
            raise ArgumentError, "unknown keyword for #{name}: #{key}" unless index
            raise ArgumentError, "multiple values for #{key}" if index < supplied

            args[required + index] = value
          end
          target ? self.stream(target) { native.call(*args) } : native.call(*args)
        end
      end

      # Wrappers that predate explicit stream arguments rely on the current
      # stream. Scope only these calls, leaving direct native dispatch intact.
      def self.scoped(name, required, **defaults)
        operation(name, required, scoped: true, **defaults)
      end

      %i[
        abs sign negative square sqrt rsqrt reciprocal logical_not exp expm1 erf erfinv sin cos tan
        arcsin arccos arctan sinh cosh tanh arcsinh arccosh arctanh degrees radians log log2 log10 log1p
        stop_gradient sigmoid floor ceil isnan isinf isfinite isposinf isneginf conj conjugate bitwise_invert
        real imag to_fp8 add subtract multiply divide divmod floor_divide remainder equal not_equal less
        less_equal greater greater_equal matmul logical_and logical_or logaddexp arctan2 power kron minimum
        maximum inner outer bitwise_and bitwise_or bitwise_xor left_shift right_shift where einsum
        segmented_mm broadcast_to tile unflatten
      ].each do |name|
        next unless MLX.native_available?

        native = native_method(name)
        Core.define_singleton_method(name) do |*args, stream: nil|
          stream ? self.stream(stream) { native.call(*args) } : native.call(*args)
        end
      end

      %i[zeros ones identity].each { |name| scoped name, 1, dtype: nil }
      scoped :full, 2, dtype: nil
      scoped :clip, 1, a_min: nil, a_max: nil
      scoped :round, 1, decimals: 0
      scoped :nan_to_num, 1, nan: 0.0, posinf: nil, neginf: nil
      # Keep Ruby predicates usable in conditionals. Traced calls and
      # as_array: true return lazy scalar arrays for further MLX operations.
      scoped :array_equal, 2, equal_nan: false, as_array: false
      scoped :allclose, 2, rtol: 1e-5, atol: 1e-8, equal_nan: false, as_array: false
      scoped :isclose, 2, rtol: 1e-5, atol: 1e-8, equal_nan: false
      %i[diag tril triu].each { |name| scoped name, 1, k: 0 }
      # These two view operations account for most shape changes in an
      # attention layer. Give them fixed signatures so that simple views
      # require no positional array or keyword hash on the Ruby side.
      if MLX.native_available?
        reshape = native_method(:reshape)
        Core.define_singleton_method(:reshape) do |a, dims = UNSET, shape: UNSET, stream: nil|
          if UNSET.equal?(shape)
            shape = UNSET.equal?(dims) ? nil : dims
          elsif !UNSET.equal?(dims)
            raise ArgumentError, "multiple values for shape"
          end
          stream ? self.stream(stream) { reshape.call(a, shape) } : reshape.call(a, shape)
        end

        %i[transpose permute_dims].each do |name|
          transpose = native_method(name)
          Core.define_singleton_method(name) do |a, dims = UNSET, axes: UNSET, stream: nil|
            if UNSET.equal?(axes)
              axes = UNSET.equal?(dims) ? nil : dims
            elsif !UNSET.equal?(dims)
              raise ArgumentError, "multiple values for axes"
            end
            stream ? self.stream(stream) { transpose.call(a, axes) } : transpose.call(a, axes)
          end
        end
      end
      scoped :view, 1, dtype: nil
      scoped :flatten, 1, start_axis: 0, end_axis: -1
      %i[squeeze expand_dims].each { |name| scoped name, 1, axis: nil }
      scoped :moveaxis, 1, source: nil, destination: nil
      scoped :swapaxes, 1, axis1: nil, axis2: nil
      scoped :split, 1, indices_or_sections: nil, axis: 0
      # The existing positional start/stop/strides form selects static slicing.
      # An array of start indices selects MLX's dynamic slice overload.
      scoped :slice, 1, start_indices: nil, axes: nil, slice_size: nil
      scoped :slice_update, 2, start_indices: nil, axes: nil, strides: nil
      scoped :take, 2, axis: nil
      scoped :put_along_axis, 3, axis: nil
      scoped :pad, 1, pad_width: nil, mode: "constant", constant_values: 0
      scoped :contiguous, 1, allow_col_major: false
      scoped :roll, 1, shift: nil, axis: nil
      scoped :repeat, 1, repeats: nil, axis: nil
      %i[concat concatenate stack].each { |name| scoped name, 1, axis: 0 }
      %i[sort argsort].each { |name| scoped name, 1, axis: -1 }
      %i[partition argpartition].each { |name| scoped name, 1, kth: nil, axis: -1 }
      scoped :topk, 1, k: nil, axis: -1
      scoped :median, 1, axis: nil, keepdims: false
      %i[cummin cummax logcumsumexp].each { |name| scoped name, 1, axis: nil, reverse: false, inclusive: true }
      scoped :tensordot, 2, axes: 2
      scoped :addmm, 3, alpha: 1.0, beta: 1.0
      scoped :block_masked_mm, 2, block_size: 64, mask_out: nil, mask_lhs: nil, mask_rhs: nil
      scoped :gather_mm, 2, lhs_indices: nil, rhs_indices: nil, sorted_indices: false
      scoped :hadamard_transform, 1, scale: nil
      scoped :from_fp8, 1, dtype: nil
      scoped :convolve, 2, mode: "full"
      %i[conv1d conv2d conv3d].each { |name| scoped name, 2, stride: 1, padding: 0, dilation: 1, groups: 1 }
      %i[conv_transpose1d conv_transpose2d conv_transpose3d].each do |name|
        scoped name, 2, stride: 1, padding: 0, dilation: 1, output_padding: 0, groups: 1
      end
      scoped :conv_general, 2, stride: 1, padding: 0, kernel_dilation: 1, input_dilation: 1, groups: 1, flip: false
      operation :synchronize, 0, stream: nil
      operation :device_info, 0, d: nil
      def exporter(file, fun, flexible = false, info = nil, shapeless: flexible, metadata: info, &block)
        context = super(file, fun, shapeless, metadata)
        block ? context.with(&block) : context
      end

      def arange(*args, start: UNSET, stop: UNSET, step: nil, dtype: nil, stream: nil)
        if args.last.is_a?(Dtype) || args.last.is_a?(String) || args.last.is_a?(Symbol)
          dtype = resolve_array_dtype(args.pop, dtype)
        end
        unless start.equal?(UNSET)
          raise ArgumentError, "multiple values for start" unless args.empty?
          raise ArgumentError, "missing stop for arange" if stop.equal?(UNSET)

          args << start
        end
        unless stop.equal?(UNSET)
          raise ArgumentError, "multiple values for stop" if args.length > 1

          args << stop
        end
        raise ArgumentError, "arange expects stop or start, stop, [step]" unless args.length.between?(1, 3)
        raise ArgumentError, "multiple values for step" if step && args.length == 3

        first, last, stride = args
        first, last = 0, first if last.nil?
        stride ||= step || 1
        dtype ||= [first, last, stride].all?(Integer) ? int32 : float32
        return self.stream(stream) { super(first, last, stride, dtype) } if stream

        super(first, last, stride, dtype)
      end

      %i[eye tri].each do |name|
        define_method(name) do |n, cols = nil, diagonal = 0, type = nil, m: cols, k: diagonal, dtype: type, stream: nil|
          if m.is_a?(Dtype) || m.is_a?(Symbol) || m.is_a?(String)
            dtype, m = m, nil
          elsif k.is_a?(Dtype) || k.is_a?(Symbol) || k.is_a?(String)
            dtype, k = k, 0
          end
          stream ? self.stream(stream) { super(n, m || n, k, dtype) } : super(n, m || n, k, dtype)
        end
      end

      def take_along_axis(a, indices, dim = :default, axis: dim, stream: nil)
        # Retain the existing flattened form for lower-rank index arrays.
        axis = (indices.is_a?(Array) && indices.ndim != a.ndim ? nil : -1) if axis == :default
        stream ? self.stream(stream) { super(a, indices, axis) } : super(a, indices, axis)
      end

      def as_strided(a, dims = nil, steps = nil, start = 0, shape: dims, strides: steps, offset: start, stream: nil)
        shape ||= a.shape
        unless strides
          step = 1
          strides = shape.reverse.map { |n| current = step; step *= n; current }.reverse
        end
        stream ? self.stream(stream) { super(a, shape, strides, offset) } : super(a, shape, strides, offset)
      end

      def broadcast_arrays(*arrays, stream: nil)
        arrays = arrays.first if arrays.size == 1 && arrays.first.is_a?(::Array)
        stream ? self.stream(stream) { super(arrays) } : super(arrays)
      end

      def meshgrid(*arrays, sparse: false, indexing: "xy", stream: nil)
        if arrays.first.is_a?(::Array)
          raise ArgumentError, "invalid meshgrid options" if arrays.length > 3
          indexing = arrays[2] if arrays.length > 2
          sparse = arrays[1] if arrays.length > 1
          arrays = arrays.first
        end
        return self.stream(stream) { super(arrays, sparse, indexing.to_s) } if stream

        super(arrays, sparse, indexing.to_s)
      end

      %i[atleast_1d atleast_2d atleast_3d].each do |name|
        define_method(name) do |*arrays, stream: nil|
          return self.stream(stream) { public_send(name, *arrays) } if stream

          arrays.length == 1 ? super(arrays.first) : arrays.map { |a| super(a) }
        end
      end

      %i[hanning hamming positive signbit trunc matrix_transpose bartlett blackman det slogdet].each do |name|
        operation name, 1, stream: nil
      end
      %i[logical_xor cross_entropy].each { |name| operation name, 2, stream: nil }
      %i[zeros_like ones_like].each { |name| operation name, 1, dtype: nil, stream: nil }
      operation :full_like, 2, dtype: nil, stream: nil
      operation :flip, 1, axis: nil, stream: nil
      operation :unstack, 1, axis: 0, stream: nil
      operation :vecdot, 2, axis: -1, stream: nil
      operation :diff, 1, n: 1, axis: -1, prepend: nil, append: nil, stream: nil
      operation :searchsorted, 2, side: "left", sorter: nil, stream: nil
      operation :unique, 1, size: nil, return_index: false, return_inverse: false,
                            return_counts: false, fill_value: nil, stream: nil
      operation :softmax, 1, axis: nil, precise: false, stream: nil
      operation :norm, 1, ord: nil, axis: nil, keepdims: false, stream: nil
      operation :vector_norm, 1, ord: 2, axis: nil, keepdims: false, stream: nil
      operation :trace, 1, offset: 0, axis1: 0, axis2: 1, dtype: nil, stream: nil
      operation :diagonal, 1, offset: 0, axis1: 0, axis2: 1, stream: nil
      operation :astype, 1, dtype: nil, stream: nil
      operation :import_function, 1, return_metadata: false
      %i[count_nonzero minmax sum prod max min any all argmin argmax logsumexp].each do |name|
        operation name, 1, axis: nil, keepdims: false, stream: nil
      end
      # Keep the original positional stream slot. Cast before reducing, then
      # restore narrow integer types after MLX's 32-bit accumulation.
      { sum: :any, prod: :all }.each do |name, logical|
        define_method(name) do |x, *args, dtype: nil, **options|
          return super(x, *args, **options) if dtype.nil?

          stream = options.fetch(:stream, args[2])
          input = astype(x, dtype, stream)
          return public_send(logical, input, *args, **options) if input.dtype == bool_

          result = super(input, *args, **options)
          result.dtype == input.dtype ? result : astype(result, input.dtype, stream)
        end
      end

      # Scale both operands before squaring. The scale cancels analytically,
      # so its derivative should not depend on which operand was larger.
      def hypot(x1, x2, stream: nil)
        return self.stream(stream) { hypot(x1, x2) } if stream

        type = result_type(x1, x2)
        raise ArgumentError, "hypot does not support complex inputs" if type == complex64

        type = float32 unless issubdtype(type, floating)
        work_type = type == float64 ? float64 : float32
        x = asarray(x1, dtype: type).astype(work_type)
        y = asarray(x2, dtype: type).astype(work_type)
        largest = stop_gradient(maximum(abs(x), abs(y)))
        scale = where(equal(largest, 0), 1.0, largest)
        norm = scale * sqrt(square(x / scale) + square(y / scale))
        # An infinite operand takes precedence over a NaN in the other operand.
        where(logical_or(isinf(x), isinf(y)), Float::INFINITY, norm).astype(type)
      end

      def isin(element, test_elements, invert: false, stream: nil)
        return self.stream(stream) { isin(element, test_elements, invert: invert) } if stream

        values = asarray(element)
        candidates = asarray(test_elements)
        return full(values.shape, invert, dtype: bool_) if candidates.size.zero?

        matches = any(equal(expand_dims(values, -1), candidates.reshape(-1)), axis: -1)
        invert ? logical_not(matches) : matches
      end

      %i[cumsum cumprod].each do |name|
        operation name, 1, axis: nil, reverse: false, inclusive: true, dtype: nil, stream: nil
      end
      %i[var std].each do |name|
        define_method(name) do |x, dim = nil, keep = false, delta = 0, axis: dim, keepdims: keep,
                                ddof: delta, correction: nil, stream: nil|
          super(x, axis, keepdims, correction || ddof, stream)
        end
      end

      def linspace(start, stop, count = 50, include_stop = nil, type = nil, target = nil,
                   num: count, dtype: type, endpoint: true, stream: target)
        # The original Ruby signature allowed dtype in the fourth position.
        if include_stop == true || include_stop == false
          endpoint = include_stop
        elsif !include_stop.nil?
          dtype = resolve_array_dtype(include_stop, dtype)
        end
        if num.is_a?(Dtype) || num.is_a?(Symbol) || num.is_a?(String)
          dtype = num
          num = 50
        end
        super(start, stop, num, dtype, endpoint, stream)
      end

      def matrix_norm(x, order = "fro", ord: order, keepdims: false, stream: nil)
        norm(x, ord, [-2, -1], keepdims, stream)
      end

      %i[fft ifft rfft irfft hfft ihfft].each do |name|
        define_method(name) do |x, length = nil, dim = -1, target = nil, n: length, axis: dim,
                               norm: "backward", stream: nil|
          if target.is_a?(String) || %i[forward backward ortho].include?(target)
            norm = target
          else
            stream ||= target
          end
          super(x, n, axis || -1, norm, stream)
        end
      end
      %i[fft2 ifft2 rfft2 irfft2 fftn ifftn rfftn irfftn].each do |name|
        define_method(name) do |x, lengths = nil, dims = nil, target = nil, n: lengths, s: n, axes: dims,
                               norm: "backward", stream: nil|
          if target.is_a?(String) || %i[forward backward ortho].include?(target)
            norm = target
          else
            stream ||= target
          end
          axes ||= [-2, -1] if name.to_s.end_with?("2")
          raise ArgumentError, "axes are required when shape is provided" if s && !axes
          super(x, s, axes, norm, stream)
        end
      end
      %i[fftfreq rfftfreq].each { |name| operation name, 1, d: 1.0, dtype: nil, stream: nil }
      operation :stft, 1, n_fft: 2048, hop_length: nil, win_length: nil, window: nil, center: true,
                          pad_mode: "reflect", norm: "backward", onesided: nil, stream: nil
      operation :istft, 1, n_fft: nil, hop_length: nil, win_length: nil, window: nil, center: true,
                           norm: "backward", onesided: nil, length: nil, stream: nil

      operation :grouped_mm, 2, token_offsets: nil, stream: nil
      operation :quantize, 1, group_size: nil, bits: nil, mode: "affine", global_scale: nil, stream: nil
      operation :dequantize, 2, biases: nil, group_size: nil, bits: nil, mode: "affine", dtype: nil,
                                global_scale: nil, stream: nil
      operation :quantized_matmul, 3, biases: nil, transpose: true, group_size: nil, bits: nil,
                                      mode: "affine", global_scale: nil, stream: nil
      operation :qqmm, 2, scales: nil, group_size: nil, bits: nil, mode: "nvfp4",
                          global_scale_x: nil, global_scale_w: nil, stream: nil
      operation :gather_qmm, 3, biases: nil, lhs_indices: nil, rhs_indices: nil, transpose: true,
                                group_size: nil, bits: nil, mode: "affine", sorted_indices: false,
                                global_scale: nil, stream: nil
      operation :gather_qqmm, 2, scales: nil, lhs_indices: nil, rhs_indices: nil, group_size: nil,
                                 bits: nil, mode: "nvfp4", global_scale_x: nil, global_scale_w: nil,
                                 sorted_indices: false, stream: nil
      operation :scaled_dot_product_attention, %i[q k v], scale: 1.0, mask: nil, sinks: nil, stream: nil,
                                                        window_size: -1, force_fused: false
      operation :gated_delta_update, %i[q k v gamma beta], initial_state: nil, mask: nil, state_at: nil,
                                                          intermediate_states: false, stream: nil
      operation :rms_norm, %i[x], weight: nil, eps: nil, stream: nil
      operation :layer_norm, %i[x], weight: nil, bias: nil, eps: nil, stream: nil
      operation :rope, %i[a dims], traditional: false, base: nil, scale: 1.0, offset: 0, freqs: nil, stream: nil

      def get_printoptions
        PrintOptions.new(super)
      end

      def set_printoptions(value = -1, precision: value)
        super(precision)
      end

      def printoptions(value = -1, precision: value, &block)
        context = PrintOptionsContext.new(precision)
        block ? context.with(&block) : context
      end
    end

    class PrintOptions < Struct.new(:precision)
      def initialize(value = -1, precision: value)
        super(precision)
      end
    end

    class PrintOptionsContext
      include Context

      def initialize(precision)
        @precision = precision
        @previous = []
      end

      def enter
        old = Core.get_printoptions.precision
        Core.set_printoptions(@precision)
        @previous << old
        self
      end

      def exit(*)
        Core.set_printoptions(@previous.pop) unless @previous.empty?
      end
    end

    module Config
      class ScopedUpdate
        include Context

        def initialize(configs)
          @configs = configs.to_a
          @scopes = []
        end

        def enter
          @scopes << [Thread.current, Core.config_scoped_update(@configs)]
          self
        end

        def exit(*)
          return if @scopes.empty?

          thread, token = @scopes.last
          raise ThreadError, "configuration must be restored on the entering thread" unless thread == Thread.current

          Core.__send__(:finish_config_scope, token)
          @scopes.pop
          nil
        end
      end

      module_function

      def get(name, default_value = 0)
        Core.config_get(name, default_value)
      end

      def update(name, value)
        Core.config_update(name, value)
      end

      def scoped_update(**configs, &block)
        return ScopedUpdate.new(configs) unless block

        Core.config_scoped_update(configs.to_a, &block)
      end
    end

    singleton_class.prepend(Operations) if MLX.native_available?
  end
end
