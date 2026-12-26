# frozen_string_literal: true

module MLX
  module NN
    def self.fully_shard(layer, group: nil, compute_dtype: nil)
      group ||= Core.init(false, "any")
      return layer if group.size == 1 || layer.is_a?(FullyShardedModule)

      wrapper = FullyShardedModule.new(layer, group: group, compute_dtype: compute_dtype)
      wrapper.paths.empty? ? layer : wrapper
    end

    class FullyShardedModule < Module
      attr_reader :paths

      def initialize(layer, group: nil, compute_dtype: nil)
        super()
        @group = group || Core.init(false, "any")
        @compute_dtype = compute_dtype
        self.module = layer
        parameters = shard_parameters
        flat = MLX::Utils.tree_flatten(parameters)
        flat.each do |path, value|
          if value.ndim.zero? || (value.shape.first % @group.size) != 0
            raise ArgumentError, "cannot shard #{path} with shape #{value.shape} across #{@group.size} ranks"
          end
        end
        @paths = flat.map(&:first)
        @shapes = flat.map { |_, value| value.shape }
        layer.update(NN.__send__(:shard, parameters, ->(_, _) { 0 }, @group))
      end

      def call(*args, **kwargs)
        gathered_call { self.module.call(*args, **kwargs) }
      end

      def as_linear(*args, **kwargs)
        gathered_call { self.module.as_linear(*args, **kwargs) }
      end

      private

      def shard_parameters
        self.module.filter_and_map(lambda do |mod, key, value|
          !value.is_a?(FullyShardedModule) && mod.valid_parameter_filter(mod, key, value)
        end)
      end

      def gathered_call
        return yield if paths.empty?

        shards = shard_parameters
        rows = MLX::Utils.tree_flatten(shards).map do |_, value|
          value = value.astype(@compute_dtype) if @compute_dtype && value.dtype != @compute_dtype
          value.reshape(1, -1)
        end
        full = Core.gather_shards(Core.concatenate(rows, 1), @group)
        offset = 0
        splits = rows[0...-1].map { |row| offset += row.size }
        parts = splits.empty? ? [full] : Core.split(full, splits, 1)
        values = parts.zip(@shapes).map { |part, shape| part.reshape(shape) }
        begin
          self.module.update(MLX::Utils.tree_unflatten(paths.zip(values)))
          yield
        ensure
          self.module.update(shards)
        end
      end
    end
  end
end
