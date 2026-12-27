# frozen_string_literal: true

require "set"
require_relative "../arguments"

module MLX
  module NN
    class Module
      def initialize
        @training = true
        @_no_grad = Set.new
        @state = {}
      end

      attr_reader :training

      # A dynamic writer must never replace the live state hash, training
      # mode or freeze mask with a parameter of the same name.
      READ_ONLY_WRITERS = %i[state= training= _no_grad=].freeze
      private_constant :READ_ONLY_WRITERS

      # These parameters are present on every ordinary projection. Read the
      # live hash so replacement via load_weights, []= or update is visible.
      # Preserve dynamic attribute lookup for non-tensor values.
      module WeightReader
        def weight
          @state.fetch("weight") { super }
        end
      end

      module QuantizedReaders
        include WeightReader

        def scales
          @state.fetch("scales") { super }
        end

        def biases
          @state.fetch("biases") { super }
        end
      end
      private_constant :WeightReader, :QuantizedReaders

      # Python's Module is a dict. Keep Ruby's live state hash, and expose
      # the same filters both on the class and on individual layers.
      module Filters
        def is_module(value)
          value.is_a?(Module)
        end

        def valid_child_filter(module_obj, key, value)
          is_module(value) || value.is_a?(Hash) || value.is_a?(Array)
        end

        def valid_parameter_filter(module_obj, key, value)
          (valid_child_filter(module_obj, key, value) || value.is_a?(MLX::Core::Array)) &&
            !key.to_s.start_with?("_")
        end

        def trainable_parameter_filter(module_obj, key, value)
          valid_parameter_filter(module_obj, key, value) && !module_obj.__send__(:no_grad).include?(key.to_s)
        end
      end
      Arguments.adapt_instance_methods(Filters, :is_module, :valid_child_filter, :valid_parameter_filter,
                                       :trainable_parameter_filter)
      include Filters
      extend Filters
      private_constant :Filters

      def [](key)
        @state[key.to_s]
      end

      def []=(key, value)
        @state[key.to_s] = value
      end

      def state
        @state
      end

      def each(&block)
        return enum_for(:each) unless block

        @state.each(&block)
        self
      end

      def key?(key)
        @state.key?(key.to_s)
      end

      def keys
        @state.fetch("keys") { @state.keys }
      end

      def values
        @state.fetch("values") { @state.values }
      end

      def items
        @state.fetch("items") { @state.to_a }
      end

      def get(key, default = nil)
        @state.fetch(key.to_s, default)
      end

      def setdefault(key, default = nil)
        @state.fetch(key.to_s) { self[key] = default }
      end

      def pop(key, *default)
        raise ArgumentError, "expected at most one default" if default.size > 1

        @state.delete(key.to_s) do
          raise KeyError, "key not found: #{key}" if default.empty?

          default.first
        end
      end

      def popitem
        key = @state.keys.last
        raise KeyError, "module is empty" if key.nil?

        [key, @state.delete(key)]
      end

      def clear
        @state.clear
        self
      end

      def copy
        @state.dup
      end
      alias to_h copy

      def self.fromkeys(keys, value = nil)
        new.tap { |mod| keys.each { |key| mod[key] = value } }
      end

      def load_weights(file_or_weights, strict: true)
        weights = file_or_weights
        if weights.is_a?(String) || weights.respond_to?(:to_path)
          loaded = MLX::Core.load(weights)
          weights = loaded.to_a
        elsif weights.is_a?(Hash)
          weights = weights.to_a
        end

        normalized_weights = weights.map { |k, v| [k.to_s, v] }
        if strict
          new_weights = normalized_weights.to_h
          current_weights = MLX::Utils.tree_flatten(parameters, destination: {})
          extras = new_weights.keys - current_weights.keys
          unless extras.empty?
            raise ArgumentError, "Received #{extras.length} parameters not in model: \n#{extras.sort.join(",\n")}."
          end

          missing = current_weights.keys - new_weights.keys
          unless missing.empty?
            raise ArgumentError, "Missing #{missing.length} parameters: \n#{missing.sort.join(",\n")}."
          end

          current_weights.each do |key, value|
            new_value = new_weights[key]
            unless new_value.is_a?(MLX::Core::Array)
              raise ArgumentError, "Expected MLX::Core::Array but received #{new_value.class} for parameter #{key}"
            end
            if new_value.shape != value.shape
              raise ArgumentError,
                    "Expected shape #{value.shape} but received shape #{new_value.shape} for parameter #{key}"
            end
          end
        end

        update(MLX::Utils.tree_unflatten(normalized_weights), strict: false) unless normalized_weights.empty?
        self
      end

      def save_weights(file)
        file = File.path(file)
        params_dict = MLX::Utils.tree_flatten(parameters, destination: {})

        if file.end_with?(".npz")
          MLX::Core.savez(file, **params_dict)
        elsif file.end_with?(".safetensors")
          MLX::Core.save_safetensors(file, params_dict)
        else
          raise ArgumentError, "Unsupported file extension for #{file}. Use '.npz' or '.safetensors'."
        end
      end

      def parameters
        filter_and_map(method(:valid_parameter_filter))
      end

      def trainable_parameters
        filter_and_map(method(:trainable_parameter_filter))
      end

      def children
        filter_and_map(
          method(:valid_child_filter),
          is_leaf_fn: lambda do |_module, _key, value|
            value.is_a?(Module)
          end
        )
      end

      def leaf_modules
        filter_and_map(
          method(:valid_child_filter),
          is_leaf_fn: lambda do |_module, _key, value|
            value.is_a?(Module) && MLX::Utils.tree_flatten(value.children).empty?
          end
        )
      end

      def modules
        module_list = []
        apply_to_modules { |_key, mod| module_list << mod }
        module_list
      end

      def named_modules
        module_list = []
        apply_to_modules { |key, mod| module_list << [key, mod] }
        module_list
      end

      def update(parameters = {}, strict: true)
        apply_update(@state, parameters, strict)
        self
      end

      def apply(map_fn = nil, filter_fn: nil, &block)
        callback = map_fn || block
        if callback
          update(filter_and_map(filter_fn || method(:valid_parameter_filter), callback))
        end
        self
      end

      def update_modules(modules = {}, strict: true)
        update_modules_impl(@state, modules, strict)
        self
      end

      def apply_to_modules(apply_fn = nil, &block)
        callback = apply_fn || block
        return self unless callback

        module_stack = [["", self]]
        until module_stack.empty?
          prefix, mod = module_stack.pop
          callback.call(prefix, mod)
          MLX::Utils.tree_flatten(mod.children, is_leaf: Module.method(:is_module)).each do |path, child|
            next unless child.is_a?(Module)

            child_prefix = prefix.empty? ? path : "#{prefix}.#{path}"
            module_stack << [child_prefix, child]
          end
        end
        self
      end

      def freeze(recurse: true, keys: nil, strict: false)
        if strict && recurse && keys
          validate_recursive_keys(keys)
          strict = false
        end
        freeze_impl = lambda do |_name, mod|
          local_keys = keys
          if local_keys.nil?
            flat = MLX::Utils.tree_flatten(
              mod.__send__(
                :filter_and_map,
                lambda do |m, key, value|
                  !value.is_a?(Module) && m.__send__(:valid_parameter_filter, m, key, value)
                end
              )
            )
            local_keys = flat.map { |key, _| key }
          end

          local_keys = mod.__send__(:validate_keys, local_keys, strict)
          local_keys.each { |key| mod.__send__(:no_grad).add(key) }
        end

        if recurse
          apply_to_modules(&freeze_impl)
        else
          freeze_impl.call("", self)
        end
        self
      end

      def unfreeze(recurse: true, keys: nil, strict: false)
        if strict && recurse && keys
          validate_recursive_keys(keys)
          strict = false
        end
        unfreeze_impl = lambda do |_name, mod|
          if keys.nil?
            mod.__send__(:no_grad).clear
          else
            local_keys = mod.__send__(:validate_keys, keys, strict)
            local_keys.each { |key| mod.__send__(:no_grad).delete(key) }
          end
        end

        if recurse
          apply_to_modules(&unfreeze_impl)
        else
          unfreeze_impl.call("", self)
        end
        self
      end

      def train(mode = true)
        @training = !!mode
        MLX::Utils.tree_flatten(children, is_leaf: Module.method(:is_module)).each do |_, child|
          child.train(mode) if child.is_a?(Module)
        end
        self
      end

      def eval
        train(false)
      end

      def set_dtype(dtype, predicate: ->(type) { MLX::Core.issubdtype(type, MLX::Core.floating) }, &block)
        predicate = block if block
        apply { |x| !predicate || predicate.call(x.dtype) ? x.astype(dtype) : x }
      end

      def method_missing(name, *args, &block)
        return super if READ_ONLY_WRITERS.include?(name)

        # Inference reads a layer's parameters and children many times per
        # token. Symbol#name returns a frozen string that we can look up in
        # the live hash without allocating or parsing a writer name.
        method_name = name.name
        if args.empty? && block.nil?
          return @state[method_name] if @state.key?(method_name)

          return super unless method_name.match?(/\A[[:alpha:]_]\w*\z/)

          ivar = :"@#{method_name}"
          return instance_variable_get(ivar) if instance_variable_defined?(ivar)
        elsif args.size == 1 && method_name.match?(/\A[[:alpha:]_]\w*=\z/)
          return assign_member(method_name[0...-1], args.first)
        end

        super
      end

      def respond_to_missing?(name, include_private = false)
        return super if READ_ONLY_WRITERS.include?(name)

        method_name = name.to_s
        return true if method_name.match?(/\A[[:alpha:]_]\w*=\z/)
        return true if @state.key?(method_name)
        return super unless method_name.match?(/\A[[:alpha:]_]\w*\z/)

        ivar = :"@#{method_name}"
        return true if instance_variable_defined?(ivar)

        super
      end

      def call(*_args, **_kwargs)
        raise NotImplementedError, "#{self.class}#call is not implemented"
      end

      private

      def no_grad
        @_no_grad
      end

      def assign_member(key, value)
        if storable_member?(value)
          @state[key] = value
          ivar = :"@#{key}"
          remove_instance_variable(ivar) if instance_variable_defined?(ivar)
        else
          instance_variable_set(:"@#{key}", value)
          @state.delete(key)
        end
        value
      end

      def storable_member?(value)
        value.is_a?(MLX::Core::Array) || value.is_a?(Hash) || value.is_a?(Array) ||
          value.is_a?(Struct) || value.is_a?(Data) || value.is_a?(Module)
      end

      def filter_and_map(filter_fn, map_fn = nil, is_leaf_fn: nil, &block)
        map_fn ||= block
        map_fn ||= lambda { |x| x }
        is_leaf_fn ||= lambda do |_module, _key, value|
          !(value.is_a?(Module) || value.is_a?(Hash) || value.is_a?(Array))
        end

        @state.each_with_object({}) do |(key, value), out|
          next unless filter_fn.call(self, key, value)

          out[key] = unwrap(self, key, value, filter_fn, map_fn, is_leaf_fn)
        end
      end

      def unwrap(model_obj, value_key, value, filter_fn, map_fn, is_leaf_fn)
        if is_leaf_fn.call(model_obj, value_key, value)
          map_fn.call(value)
        elsif value.is_a?(Module)
          value.state.each_with_object({}) do |(k, v), out|
            next unless filter_fn.call(value, k, v)

            out[k] = unwrap(value, k, v, filter_fn, map_fn, is_leaf_fn)
          end
        elsif value.is_a?(Hash)
          value.each_with_object({}) do |(k, v), out|
            tk = "#{value_key}.#{k}"
            out[k] = filter_fn.call(model_obj, tk, v) ? unwrap(model_obj, tk, v, filter_fn, map_fn, is_leaf_fn) : {}
          end
        elsif value.is_a?(Array)
          value.each_with_index.map do |v, i|
            tk = "#{value_key}.#{i}"
            filter_fn.call(model_obj, tk, v) ? unwrap(model_obj, tk, v, filter_fn, map_fn, is_leaf_fn) : {}
          end
        else
          raise RuntimeError, "Unexpected leaf found while traversing the module"
        end
      end

      public :filter_and_map

      def validate_recursive_keys(keys)
        members = modules.flat_map { |mod| mod.state.keys }
        Array(keys).each do |key|
          raise KeyError, "Module doesn't contain member #{key}." unless members.include?(key.to_s)
        end
      end

      def validate_keys(keys, strict)
        key_list = keys.is_a?(Array) ? keys : [keys]
        key_list = key_list.map(&:to_s)
        if strict
          key_list.each do |key|
            raise KeyError, "Module doesn't contain member #{key}." unless @state.key?(key)
          end
        end
        key_list
      end

      def update_modules_impl(dst, modules, strict)
        dst = dst.state if dst.is_a?(Module)
        if modules.is_a?(Hash)
          modules.each do |k, new_value|
            if dst.key?(k)
              current_value = dst[k]
              if current_value.is_a?(Module) && new_value.is_a?(Module)
                dst[k] = new_value
              elsif current_value.is_a?(Module) && (new_value.is_a?(Hash) || new_value.is_a?(Array))
                update_modules_impl(current_value, new_value, strict)
              elsif current_value.is_a?(Hash) || current_value.is_a?(Array)
                update_modules_impl(current_value, new_value, strict)
              elsif strict && new_value != {}
                raise ArgumentError, "Received invalid type: #{new_value.class}."
              end
            elsif strict
              raise ArgumentError, "Module does not have sub-module named \"#{k}\"."
            end
          end
        elsif modules.is_a?(Array) && dst.is_a?(Array)
          modules.each_with_index do |new_value, i|
            current_value = dst[i]
            if current_value.is_a?(Module) && new_value.is_a?(Module)
              dst[i] = new_value
            elsif current_value.is_a?(Module) && (new_value.is_a?(Hash) || new_value.is_a?(Array))
              update_modules_impl(current_value, new_value, strict)
            elsif current_value.is_a?(Hash) || current_value.is_a?(Array)
              update_modules_impl(current_value, new_value, strict)
            elsif strict && new_value != {}
              raise ArgumentError, "Received invalid type: #{new_value.class}."
            end
          end
        elsif strict
          raise ArgumentError, "Received invalid type: #{modules.class}."
        end
      end

      def apply_update(dst, parameters, strict)
        dst = dst.state if dst.is_a?(Module)

        if parameters.is_a?(Hash)
          parameters.each do |key, new_value|
            if dst.key?(key)
              current_value = dst[key]
              if current_value.is_a?(MLX::Core::Array)
                if strict && !new_value.is_a?(MLX::Core::Array)
                  raise ArgumentError, "Received invalid type: #{new_value.class}."
                end
                dst[key] = new_value
              else
                apply_update(current_value, new_value, strict)
              end
            elsif strict
              raise ArgumentError, "Module does not have parameter named \"#{key}\"."
            end
          end
        elsif parameters.is_a?(Array) && dst.is_a?(Array)
          parameters.each_with_index do |new_value, i|
            current_value = dst[i]
            if current_value.is_a?(MLX::Core::Array)
              if strict && !new_value.is_a?(MLX::Core::Array)
                raise ArgumentError, "Received invalid type: #{new_value.class}."
              end
              dst[i] = new_value
            else
              apply_update(current_value, new_value, strict)
            end
          end
        elsif strict
          raise ArgumentError, "Received invalid type: #{parameters.class}."
        end
      end
    end
  end
end
