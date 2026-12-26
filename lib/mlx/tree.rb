# frozen_string_literal: true

module MLX
  # Ruby counterparts of MLX's tuple subclasses and named tuples. Paths
  # use numeric positions just as they do for plain arrays.
  module Tree
    module_function

    def sequence(value)
      value.is_a?(Struct) || value.is_a?(Data) ? value.deconstruct : value
    end

    def rebuild(type, items)
      return items if type == Array
      return type.new(items) if type < Array
      return type.new(**type.members.zip(items).to_h) if type < Struct && type.keyword_init?

      type.new(*items)
    end
  end
  private_constant :Tree
end
