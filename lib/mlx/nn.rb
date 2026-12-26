# frozen_string_literal: true

require_relative "nn/base"
require_relative "nn/init"
require_relative "nn/losses"
require_relative "nn/utils"
require_relative "nn/layers"

module MLX
  module NN
    Arguments.constructors(self, Module)
    Arguments.functions(self)
    Arguments.functions(Init)
    Arguments.functions(Losses)
    Arguments.functions(Utils)
    Arguments.functions(QuantizedEmbedding, :from_embedding)
    Arguments.functions(QuantizedLinear, :from_linear)
    Arguments.functions(QQLinear, :from_linear)
  end
end
