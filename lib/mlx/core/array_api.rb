# frozen_string_literal: true

module MLX
  module Core
    class Finfo
      def bits
        dtype.size * 8
      end

      def smallest_normal
        case dtype.name.to_s
        when "float16" then 2.0**-14
        when "float64" then Float::MIN
        else 2.0**-126
        end
      end
    end

    class Iinfo
      def bits
        dtype.size * 8
      end
    end

    class Array
      def mT
        Core.matrix_transpose(self)
      end

      def +@
        Core.positive(self)
      end
      alias __pos__ +@

      def __index__
        unless ndim.zero? && Core.isdtype(dtype, "integral")
          raise TypeError, "only a scalar integer array can be used as an index"
        end

        __int__
      end
      alias to_int __index__

      def __complex__
        raise ArgumentError, "expected a single element" unless size == 1

        Complex(numeric_item)
      end

      def __array__(type = nil, dtype: type, copy: nil)
        Core.asarray(self, dtype: dtype, copy: copy)
      end

      def __buffer__(flags = 0)
        native_buffer((Integer(flags) & 1) != 0)
      end

      def to_buffer(writable: false)
        buffer = native_buffer(writable)
        return buffer unless block_given?

        begin
          yield buffer
        ensure
          __release_buffer__(buffer)
        end
      end

      def initialize_copy(source)
        super
        replace_array(source)
      end
    end

    class ArrayNamespaceInfo
      def capabilities
        { "boolean indexing" => false, "data-dependent shapes" => false, "max dimensions" => 10 }
      end

      def default_device
        Core.default_device
      end

      def devices
        %i[cpu gpu].flat_map do |type|
          ::Array.new(Core.device_count(type)) { |i| Device.new(type, i) }
        end
      end

      def default_dtypes(device: nil)
        validate_device(device)
        { "real floating" => Core.float32, "complex floating" => Core.complex64,
          "integral" => Core.int32, "indexing" => Core.int32 }
      end

      def dtypes(device: nil, kind: nil)
        validate_device(device)
        types = %w[int8 int16 int32 int64 uint8 uint16 uint32 uint64 float32 complex64]
        types << "float64" if (device || default_device).type == :cpu
        result = { "bool" => Core.bool_ }.merge(types.to_h { |name| [name, Core.public_send(name)] })
        return result if kind.nil?

        result.select { |_, dtype| Core.isdtype(dtype, kind) }
      end

      private

      def validate_device(device)
        raise TypeError, "expected an MLX device" unless device.nil? || device.is_a?(Device)
      end
    end

    DTYPE_KINDS = {
      "signed integer" => :signedinteger, "unsigned integer" => :unsignedinteger,
      "integral" => :integer, "real floating" => :floating,
      "complex floating" => :complexfloating, "numeric" => :number
    }.freeze

    class << self
      def __version__
        Core.version
      end

      def __array_api_version__
        "2025.12"
      end

      def asarray(value, type = nil, dtype: nil, copy: nil)
        type = resolve_array_dtype(type, dtype)
        return native_buffer_array(value, type, copy) if value.is_a?(IO::Buffer)
        value = from_dlpack(value) if !value.is_a?(Array) && (value.respond_to?(:__dlpack__) || value.is_a?(DLPackCapsule))
        if value.is_a?(Array) && (!type || dtype_name_for_compare(type) == dtype_name_for_compare(value.dtype))
          return copy ? self.copy(value) : value
        end
        raise ArgumentError, "cannot avoid copying this input" if copy == false

        array(value, type)
      end

      def __array_namespace_info__
        ArrayNamespaceInfo.new
      end

      def isdtype(dtype, kind)
        case kind
        when ::Array then kind.any? { |entry| isdtype(dtype, entry) }
        when Dtype then dtype == kind
        when String, Symbol
          return dtype == bool_ if kind.to_s == "bool"

          category = DTYPE_KINDS.fetch(kind.to_s) { raise ArgumentError, "unknown dtype kind #{kind}" }
          issubdtype(dtype, public_send(category))
        else
          raise TypeError, "expected a dtype, kind name, or list of kinds"
        end
      end

      def can_cast(from, to)
        promote_types(from.is_a?(Array) ? from.dtype : from, to) == to
      end

      def result_type(*values)
        raise ArgumentError, "expected at least one array or dtype" if values.empty?

        # MLX first promotes array types. Scalars only widen the type category.
        types, scalars = values.partition { |v| v.is_a?(Array) || v.is_a?(Dtype) }
        dtype = types.map { |v| v.is_a?(Array) ? v.dtype : v }.reduce { |x, y| promote_types(x, y) }
        scalars.each do |v|
          case v
          when true, false then dtype ||= bool_
          when Integer then dtype = int32 unless dtype && issubdtype(dtype, number)
          when Float then dtype = float32 unless dtype && issubdtype(dtype, inexact)
          when Complex then dtype = complex64
          else raise TypeError, "unsupported value type #{v.class}"
          end
        end
        dtype
      end

      {
        acos: :arccos, acosh: :arccosh, asin: :arcsin, asinh: :arcsinh,
        atan: :arctan, atan2: :arctan2, atanh: :arctanh, pow: :power,
        bitwise_left_shift: :left_shift, bitwise_right_shift: :right_shift,
        empty: :zeros, empty_like: :zeros_like, cumulative_prod: :cumprod, cumulative_sum: :cumsum
      }.each do |name, target|
        define_method(name) { |*args, **opts| public_send(target, *args, **opts) }
      end
    end
  end
end
