# frozen_string_literal: true

module MLX
  # Python accepts both positional and named arguments for many APIs. Bind
  # the supplied values once, then let the Ruby method apply its own defaults.
  class Arguments
    MISSING = Object.new.freeze
    private_constant :MISSING

    def initialize(positional, keywords = [])
      @positional = positional
      @keywords = keywords
      # "module" and "end" are reserved words in Ruby.
      @aliases = {}
      (positional + keywords).each do |key|
        @aliases[:module] = key if %i[layer module_obj].include?(key)
        @aliases[:end] = key if key == :end_value
        @aliases[:N] = key if key == :n
      end
    end

    def bind(args, options)
      if !@keywords.empty? && args.length > @positional.length
        extra = args.slice!(@positional.length..)
        raise ArgumentError, "too many positional arguments" if extra.size > @keywords.length

        extra.each_with_index do |value, i|
          key = @keywords[i]
          raise ArgumentError, "multiple values for #{key}" if options.key?(key)

          options[key] = value
        end
      end
      return if options.empty?

      @aliases.each do |from, to|
        next unless options.key?(from)
        raise ArgumentError, "multiple values for #{from}" if options.key?(to)

        options[to] = options.delete(from)
      end
      @positional.each_with_index do |key, i|
        next if key == :_ || !options.key?(key)
        raise ArgumentError, "multiple values for #{key}" if i < args.size
        raise ArgumentError, "missing argument before #{key}" if i > args.size

        args << options.delete(key)
      end
    end

    def self.signature(method)
      params = method.parameters
      return if params.any? { |kind, _| %i[rest keyrest].include?(kind) }

      positions = params.filter_map { |kind, key| key if %i[req opt].include?(kind) }
      keywords = params.filter_map { |kind, key| key if %i[keyreq key].include?(kind) }
      new(positions, keywords) unless positions.empty? && keywords.empty?
    end

    def self.constructors(namespace, base, methods: [])
      # Restrict adaptation to the built-in layers and optimizers. A user's
      # own Module subclass can have an unrelated Ruby calling convention.
      bindings = {}
      namespace.constants(false).each do |key|
        klass = namespace.const_get(key)
        next unless klass.is_a?(Class) && klass < base

        next if bindings.key?(klass)

        bindings[klass] = signature(klass.instance_method(:initialize))
        (methods & klass.public_instance_methods(false)).each do |name|
          adapt_instance_method(klass, name)
        end
      end
      base.define_singleton_method(:new) do |*args, **options, &block|
        bindings[self]&.bind(args, options)
        super(*args, **options, &block)
      end
    end

    def self.adapt_instance_methods(klass, *names)
      names.each { |name| adapt_instance_method(klass, name) }
    end

    def self.adapt_instance_method(klass, name)
      original = klass.instance_method(name)
      binding = signature(original)
      return unless binding

      klass.remove_method(name)
      if original.parameters == [[:req, :x]]
        # Linear, normalization and many other layers take just one tensor.
        # Avoid materializing an argument array and a keyword hash per call.
        klass.define_method(name) do |input = MISSING, x: MISSING, &block|
          unless MISSING.equal?(x)
            raise ArgumentError, "multiple values for x" unless MISSING.equal?(input)
            input = x
          end
          raise ArgumentError, "missing argument x" if MISSING.equal?(input)

          original.bind_call(self, input, &block)
        end
      else
        klass.define_method(name) do |*args, **options, &block|
          binding.bind(args, options)
          original.bind_call(self, *args, **options, &block)
        end
      end
    end

    def self.functions(target, *names, inputs: nil)
      names = target.singleton_methods(false) if names.empty?
      names.each do |name|
        original = target.method(name)
        binding = inputs ? new(inputs) : signature(original)
        next unless binding

        owner = original.owner
        owner.remove_method(name)
        owner.define_method(name) do |*args, **options, &block|
          # Named inputs are optional on native functions. Their own
          # positional defaults already handle calls without keywords.
          next original.call(*args, &block) if inputs && options.empty?

          binding.bind(args, options)
          original.call(*args, **options, &block)
        end
      end
    end
  end
  private_constant :Arguments
end
