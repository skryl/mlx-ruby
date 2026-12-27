# frozen_string_literal: true

module MLX
  module Core
    class Array
      def [](*indices)
        return index_first(indices.first) if indices.length == 1 && indices.first.is_a?(Integer)

        basic_slice(indices, nil) || Index.new(self, indices).read
      end
      alias __getitem__ []

      # Keep the functional form for callers building an immutable computation.
      def __setitem__(index, value)
        update_at([index], value, :set)
      end

      def []=(*indices, value)
        result = basic_slice(indices, value) if value.is_a?(Array)
        return self if result.equal?(self)

        replace_array(result || update_at(indices, value, :set))
      end

      private

      def update_at(indices, value, operation)
        if indices.length == 1 && operation == :set
          mask = indices.first
          if mask.equal?(true) || mask.equal?(false) ||
              (mask.is_a?(::Array) && !mask.empty? && mask.flatten.all? { |v| v == true || v == false })
            mask = Core.array(mask)
          end
          return masked_scatter(mask, value) if mask.is_a?(Array) && mask.dtype == Core.bool_
        end

        Index.new(self, indices).update(value, operation)
      end

      # Slice ranges first, then gather or scatter all integer arrays together.
      # MLX puts the broadcast index dimensions first. For adjacent indices the
      # array API inserts those dimensions where the indices appeared instead.
      class Index
        def initialize(array, indices)
          @array = array
          @whole_array = array.ndim.zero? || (indices.size == 1 && [nil, :ellipsis, :newaxis].include?(indices.first))
          @starts = ::Array.new(array.ndim, 0)
          @stops = array.shape
          @steps = ::Array.new(array.ndim, 1)
          @axes = []
          @tensors = []
          @basic_shape = []
          @insert_at = nil
          @separated = false
          @sliced = false
          axis = 0
          expand_ellipsis(indices).each do |index|
            if !index.is_a?(Array) && index.respond_to?(:__index__)
              index = index.__index__
              raise TypeError, "__index__ must return an integer" unless index.is_a?(Integer)
            end
            if index.nil? || index == :newaxis
              @basic_shape << 1
              next
            end
            size = array.shape.fetch(axis)
            case index
            when Integer
              mark_index
              start = checked_index(index, size)
              @starts[axis] = start
              @stops[axis] = start + 1
              @sliced = true
            when :all
              @basic_shape << size
            when Range, Enumerator::ArithmeticSequence
              @basic_shape << slice_range(index, size, axis)
            when ::Array, Array
              mark_index
              @axes << axis
              @tensors << tensor_index(index, size)
            else
              raise TypeError, "unsupported array index #{index.inspect}"
            end
            axis += 1
          end
          @view = @sliced ? Core.slice(array, @starts, @stops, @steps) : array
          @advanced_shape = @tensors.empty? ? [] : Core.broadcast_shapes(*@tensors.map(&:shape))
          @permutation = permutation
          @shape = (@advanced_shape + @basic_shape).values_at(*@permutation)
        end

        def read
          return @view.reshape(@shape) if @tensors.empty?
          return Core.zeros(@shape, @array.dtype) if @shape.include?(0)

          gathered = @view.__send__(:gather_indices, @tensors, @axes)
          gathered.reshape(@advanced_shape + @basic_shape).transpose(@permutation)
        end

        def update(value, operation)
          return @array.dup if @shape.include?(0)

          values = Core.array(value, @array.dtype)
          # Python accepts redundant leading singletons on the right hand
          # side of an assignment. Preserve every dimension of the target.
          if values.ndim > @shape.size
            dims = values.shape
            dims.shift while dims.size > @shape.size && dims.first == 1
            values = values.reshape(dims)
          end
          values = Core.broadcast_to(values, @shape)
          if @tensors.empty?
            updated = values.reshape(@view.shape)
            if operation != :set
              return Core.public_send(operation, @view, updated) if @whole_array

              return @array.__send__(:slice_reduce, operation, updated, @starts, @stops, @steps)
            end
          else
            sizes = @view.shape
            @axes.each { |axis| sizes[axis] = 1 }
            inverse = @permutation.each_index.sort_by { |i| @permutation[i] }
            updates = values.transpose(inverse).reshape(@advanced_shape + sizes)
            updated = @view.__send__(:scatter_indices, @tensors, @axes, updates, operation)
          end
          @sliced ? Core.slice_update(@array, updated, @starts, @stops, @steps) : updated
        end

        private

        def expand_ellipsis(indices)
          raise IndexError, "only one ellipsis is allowed" if indices.count(:ellipsis) > 1

          count = indices.count { |idx| !idx.nil? && idx != :newaxis && idx != :ellipsis }
          raise IndexError, "too many indices for array" if count > @array.ndim

          missing = ::Array.new(@array.ndim - count, :all)
          pos = indices.index(:ellipsis)
          pos ? indices[0...pos] + missing + indices.drop(pos + 1) : indices + missing
        end

        def mark_index
          @insert_at ||= @basic_shape.length
          @separated ||= @basic_shape.length != @insert_at
        end

        def permutation
          rank = @advanced_shape.length
          position = @separated ? 0 : @insert_at.to_i
          axes = (rank...(rank + @basic_shape.length)).to_a
          axes.insert(position, *(0...rank))
        end

        def checked_index(index, size)
          raise TypeError, "index must be an integer" unless index.is_a?(Integer)
          raise IndexError, "index #{index} outside dimension of size #{size}" unless index.between?(-size, size - 1)

          index.negative? ? index + size : index
        end

        def tensor_index(index, size)
          if index.is_a?(::Array)
            index.flatten.each { |v| checked_index(v, size) }
            index = Core.array(index, Core.int32)
          end
          raise TypeError, "index tensor must be integral" unless Core.isdtype(index.dtype, "integral")
          raise IndexError, "cannot index an empty dimension" if size.zero? && index.size.positive?

          # Keep tensor indexing lazy and guarantee in-bounds scatter addresses.
          size.zero? ? index : Core.remainder(index.astype(Core.int32), size)
        end

        def slice_range(range, size, axis)
          step = range.is_a?(Range) ? 1 : range.step
          raise ArgumentError, "step must be a nonzero integer" unless step.is_a?(Integer) && !step.zero?

          start = range.begin || (step.positive? ? 0 : size - 1)
          start += size if start.negative?
          stop = range.end
          if stop
            stop += size if stop.negative?
            stop += step <=> 0 unless range.exclude_end?
          else
            stop = step.positive? ? size : -1
          end
          low = step.positive? ? 0 : -1
          start = start.clamp(low, size + low)
          stop = stop.clamp(low, size + low)
          length = [0, -((start - stop).div(step))].max
          @starts[axis] = length.zero? ? 0 : start
          @stops[axis] = length.zero? ? 0 : (stop.negative? ? -size - 1 : stop)
          @steps[axis] = step
          @sliced = true
          length
        end
      end
      private_constant :Index
    end

    class ArrayAt
      def initialize(array)
        @array = array
      end

      def [](*indices)
        @indices = indices
        self
      end

      %i[add subtract multiply divide maximum minimum].each do |operation|
        define_method(operation) do |value|
          raise ArgumentError, "must provide indices to array.at first" unless @indices

          @array.__send__(:update_at, @indices, value, operation)
        end
      end
    end
  end
end
