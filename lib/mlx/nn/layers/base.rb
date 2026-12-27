# frozen_string_literal: true

module MLX
  module NN
    # Keep the public layer readers in Ruby. Ordinary MLX arrays can build
    # the graph in one native call, without wrapping the transposed weight.
    module LinearProjection
      def self.call(x, weight)
        if Core.respond_to?(:native_linear, true)
          result = Core.__send__(:native_linear, x, weight)
          return result if result
        end
        Core.matmul(x, weight.T)
      end

      def self.with_bias(bias, x, weight)
        if Core.respond_to?(:native_linear, true)
          result = Core.__send__(:native_linear, x, weight, bias)
          return result if result
        end
        Core.addmm(bias, x, weight.T)
      end
    end
    private_constant :LinearProjection
  end
end
