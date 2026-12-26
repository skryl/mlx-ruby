# frozen_string_literal: true

module MLX
  module Core
    module Operations
      # Preserve native dispatch for the MLX 0.33 signatures. In the newer
      # signatures mode_x replaces a positional integer group_size.
      {
        qqmm: %i[scales mode_x mode_w global_scale_x global_scale_w stream],
        gather_qqmm: %i[scales lhs_indices rhs_indices mode_x mode_w global_scale_x global_scale_w sorted_indices stream]
      }.each do |name, fields|
        binding = Arguments.new([], fields)
        mode_index = fields.index(:mode_x)
        define_method(name) do |x, w, *args, **options|
          unless options.key?(:mode_x) || options.key?(:mode_w) ||
                 args[mode_index].is_a?(String) || args[mode_index].is_a?(Symbol)
            return super(x, w, *args, **options)
          end

          binding.bind(args, options)
          target = options.delete(:stream)
          run = proc { mixed_product(name, x, w, **options) }
          target ? self.stream(target, &run) : run.call
        end
      end

      {
        quantized_matmul: %i[biases transpose group_size bits mode global_scale stream],
        gather_qmm: %i[biases lhs_indices rhs_indices transpose group_size bits mode sorted_indices global_scale stream]
      }.each do |name, fields|
        binding = Arguments.new([], fields)
        mode_index = fields.index(:mode)
        define_method(name) do |x, w, scales, *args, **options|
          unless options.fetch(:mode, args[mode_index]).to_s == "fp8"
            return super(x, w, scales, *args, **options)
          end

          binding.bind(args, options)
          options.delete(:mode)
          target = options.delete(:stream)
          run = proc { fp8_product(name, x, w, scales, **options) }
          target ? self.stream(target, &run) : run.call
        end
      end

      private

      # MLX 0.33 can multiply packed weights in all three formats. Round
      # activations separately so their format and scale are independent.
      def mixed_product(name, x, w, scales: nil, mode_x: "nvfp4", mode_w: nil,
                        global_scale_x: nil, global_scale_w: nil, **indices)
        mode_x = mode_x.to_s
        mode_w = (mode_w || mode_x).to_s
        unless [mode_x, mode_w].all? { |mode| %w[nvfp4 mxfp4 mxfp8].include?(mode) }
          raise ArgumentError, "expected nvfp4, mxfp4 or mxfp8"
        end
        if (global_scale_x && mode_x != "nvfp4") || (global_scale_w && mode_w != "nvfp4")
          raise ArgumentError, "global scales require nvfp4"
        end
        unless [float16, bfloat16, float32].include?(x.dtype)
          raise ArgumentError, "expected float32, float16 or bfloat16 activations"
        end
        if w.dtype == uint32
          raise ArgumentError, "packed weights require scales" unless scales
        else
          raise ArgumentError, "floating weights do not take scales" if scales
          unless [float16, bfloat16, float32].include?(w.dtype)
            raise ArgumentError, "expected packed uint32 or floating weights"
          end
        end
        validate_product_indices(name, indices)

        forward = lambda do |a, b|
          packed_x = quantize(a.ndim == 1 ? expand_dims(a, 0) : a, mode: mode_x, global_scale: global_scale_x)
          rounded = dequantize(*packed_x, mode: mode_x, dtype: a.dtype, global_scale: global_scale_x).reshape(a.shape)
          if name == :gather_qqmm && global_scale_w
            return scaled_expert_product(rounded, b, scales, global_scale_w, **indices)
          end

          packed, factors = scales ? [b, scales] : quantize(b, mode: mode_w, global_scale: global_scale_w)
          if name == :gather_qqmm
            gather_qmm(rounded, packed, factors, mode: mode_w, **indices)
          else
            quantized_matmul(rounded, packed, factors, mode: mode_w, global_scale: global_scale_w)
          end
        end
        return forward.call(x, w) if scales || name == :gather_qqmm

        # Gradients for floating weights use quantized products on the
        # transposed inputs, with an independent scale for the cotangent.
        product = custom_function(forward)
        product.vjp do |(a, b), (dy), _|
          scale = abs(dy).max.astype(float32) if global_scale_x
          dx = qqmm(dy, b.mT, mode_x: mode_x, mode_w: mode_w, global_scale_x: scale, global_scale_w: global_scale_w)
          dw = qqmm(dy.mT, a.mT, mode_x: mode_x, mode_w: mode_x, global_scale_x: scale, global_scale_w: global_scale_x)
          [dx, dw]
        end
        product.call(x, w)
      end

      def scaled_expert_product(x, w, scales, global_scale, **indices)
        batch = w.shape[0...-2]
        raise ArgumentError, "expected at least one expert" if batch.include?(0)

        if global_scale.dtype != float32 || !(global_scale.size == 1 || global_scale.shape == batch)
          raise ArgumentError, "expected a float32 global scale or one scale per expert"
        end
        global_scale = global_scale.reshape([]) if global_scale.size == 1
        factors = broadcast_to(global_scale, batch)
        if scales && default_device == gpu
          return gather_qmm(x, w, scales, mode: "nvfp4", global_scale: factors, **indices)
        end

        # The 0.33 CPU gather kernel has no per-expert scale parameter.
        factors = factors.reshape(-1)
        packed = w.reshape(-1, *w.shape.last(2))
        scales = scales.reshape(-1, *scales.shape.last(2)) if scales
        weights = ::Array.new(packed.shape.first) do |i|
          factor = factors[i]
          parts = scales ? [packed[i], scales[i]] : quantize(packed[i], mode: "nvfp4", global_scale: factor)
          dequantize(*parts, mode: "nvfp4", global_scale: factor, dtype: x.dtype)
        end
        expanded = stack(weights).reshape(*batch, *weights.first.shape)
        gather_mm(x, expanded.mT, **indices)
      end

      # Packed FP8 uses one scale for each 128 x 128 E4M3 tile. Gather
      # just the rows and columns needed for partial tiles at either edge.
      def fp8_product(name, x, w, scales, biases: nil, transpose: true, group_size: nil, bits: nil,
                      global_scale: nil, **indices)
        validate_product_indices(name, indices)
        if biases || global_scale || (bits && bits != 8) || (group_size && group_size != 128)
          raise ArgumentError, "FP8 expects 128 x 128 tiles, 8 bits, no biases and no global scale"
        end
        unless w.ndim >= 2 && w.dtype == uint32 && [float32, bfloat16].include?(scales.dtype)
          raise ArgumentError, "FP8 requires packed uint32 weights and float32 or bfloat16 scales"
        end
        unless [float32, float16, bfloat16].include?(x.dtype)
          raise ArgumentError, "FP8 expects float32, float16 or bfloat16 activations"
        end
        rows, words = w.shape.last(2)
        cols = words * 4
        expected = [*w.shape[0...-2], (rows + 127) / 128, (cols + 127) / 128]
        raise ArgumentError, "expected FP8 tile scales with shape #{expected}" unless scales.shape == expected

        factors = take(scales.astype(float32), floor_divide(arange(rows), 128), axis: -2)
        factors = take(factors, floor_divide(arange(cols), 128), axis: -1)
        weights = from_fp8(w.view(uint8), dtype: float32) * factors
        weights = weights.mT if transpose
        result = if name == :gather_qmm
          gather_mm(x.astype(float32), weights, **indices)
        else
          matmul(x.astype(float32), weights)
        end
        result.astype(x.dtype)
      end

      def validate_product_indices(name, options)
        return if options.empty?

        keys = %i[gather_qmm gather_qqmm].include?(name) ? %i[lhs_indices rhs_indices sorted_indices] : []
        unexpected = options.keys - keys
        raise ArgumentError, "unexpected #{name} keywords: #{unexpected}" unless unexpected.empty?
      end
    end
  end
end
