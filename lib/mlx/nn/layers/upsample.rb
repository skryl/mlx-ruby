# frozen_string_literal: true

module MLX
  module NN
    class << self
      def upsample_nearest(x, scale_factor)
        dims = x.ndim - 2
        if dims != scale_factor.length
          raise ArgumentError, "A scale needs to be provided for each spatial dimension"
        end

        result = x
        x.shape[1...-1].zip(scale_factor).each_with_index do |(n, scale), i|
          indices = nearest_indices(n, scale)
          result = MLX::Core.take(result, indices, 1 + i)
        end
        result
      end

      def upsample_linear(x, scale_factor, align_corners: false, antialias: false)
        interpolate(x, scale_factor, :linear, align_corners, antialias)
      end

      def upsample_cubic(x, scale_factor, align_corners: false, antialias: false)
        interpolate(x, scale_factor, :cubic, align_corners, antialias)
      end

      private

      # Separable interpolation keeps the work linear in the number of spatial axes.
      # Only the grid depends on shape. The gathered values stay in the MLX graph.
      def interpolate(x, scales, mode, align_corners, antialias)
        raise ArgumentError, "one scale per spatial dimension is required" unless scales.size == x.ndim - 2
        raise ArgumentError, "antialias requires align_corners: false" if antialias && align_corners

        scales.each_with_index.reduce(x) do |input, (scale, dim)|
          axis = dim + 1
          n = input.shape[axis]
          m = (n * scale).to_i
          raise ArgumentError, "scale_factor must produce a positive output size" unless m.positive?

          width = antialias ? [1.0 / scale, 1.0].max : 1.0
          radius = ((mode == :linear ? 1 : 2) * width).ceil
          offsets = ((antialias ? -radius : 1 - radius)..radius)
          step = align_corners ? (n - 1).to_f / [m - 1, 1].max : 1.0 / scale
          start = align_corners ? 0.0 : (n - 1 - (m - 1) * step) / 2
          indices = []
          weights = []
          m.times do |i|
            position = start + i * step
            taps = offsets.map { |k| position.floor + k }
            indices << taps.map { |j| j.clamp(0, n - 1) }
            row = taps.map do |j|
              next 0.0 if antialias && !j.between?(0, n - 1)

              distance = (position - j).abs / width
              mode == :linear ? [1 - distance, 0.0].max : cubic_weight(distance, antialias ? -0.5 : -0.75)
            end
            total = row.sum
            weights << (antialias && total.positive? ? row.map { |w| w / total } : row)
          end
          shape = Array.new(input.ndim + 1, 1)
          shape[axis, 2] = [m, offsets.size]
          values = MLX::Core.take(input, MLX::Core.array(indices, MLX::Core.uint32), axis)
          factors = MLX::Core.array(weights, MLX::Core.float32).reshape(shape)
          MLX::Core.sum(values * factors, axis + 1)
        end
      end

      def cubic_weight(x, a)
        return ((a + 2) * x - (a + 3)) * x * x + 1 if x <= 1
        return (((x - 5) * x + 8) * x - 4) * a if x <= 2

        0.0
      end

      def nearest_indices(n, scale)
        m = (scale * n).to_i
        if m <= 0
          raise ArgumentError, "scale_factor must produce a positive output size"
        end

        if m > n
          indices = Array.new(m) do |i|
            (((i + 0.5) * (n.to_f / m)) - 0.5).round(half: :even)
          end
        else
          indices = Array.new(m) do |i|
            (i * (n.to_f / m)).floor
          end
        end
        indices.map { |idx| [[idx, 0].max, n - 1].min }
      end
    end

    class Upsample < Module
      attr_reader :scale_factor

      def initialize(scale_factor:, mode: "nearest", align_corners: false, antialias: false)
        super()
        unless %w[nearest linear cubic].include?(mode)
          raise ArgumentError, "[Upsample] Got unsupported upsampling algorithm: #{mode}"
        end

        if antialias && (align_corners || mode == "nearest")
          raise ArgumentError, "antialias requires linear or cubic interpolation and align_corners: false"
        end
        @antialias = antialias
        self.scale_factor = scale_factor
        @mode = mode
        @align_corners = align_corners
      end

      def scale_factor=(value)
        @scale_factor = value.is_a?(Array) ? value.map(&:to_f) : value.to_f
      end

      def call(x)
        dims = x.ndim - 2
        if dims <= 0
          raise ArgumentError,
                "[Upsample] The input should have at least 1 spatial dimension which means it should be at least 3D but #{x.ndim}D was provided"
        end

        scale = @scale_factor
        if scale.is_a?(Array)
          if scale.length != dims
            raise ArgumentError,
                  "[Upsample] One scale per spatial dimension is required but scale_factor=#{scale} and the number of spatial dimensions were #{dims}"
          end
        else
          scale = Array.new(dims, scale)
        end

        case @mode
        when "nearest"
          MLX::NN.upsample_nearest(x, scale)
        when "linear"
          MLX::NN.upsample_linear(x, scale, align_corners: @align_corners, antialias: @antialias)
        when "cubic"
          MLX::NN.upsample_cubic(x, scale, align_corners: @align_corners, antialias: @antialias)
        else
          raise ArgumentError, "Unknown interpolation mode: #{@mode}"
        end
      end
    end
  end
end
