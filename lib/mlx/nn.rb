# frozen_string_literal: true

require_relative "nn/base"
require_relative "nn/init"
require_relative "nn/losses"
require_relative "nn/utils"
require_relative "nn/layers"

module MLX
  module NN
    Arguments.adapt_instance_methods(Module, :load_weights, :save_weights, :filter_and_map, :update, :apply,
                                    :update_modules, :apply_to_modules, :freeze, :unfreeze, :train, :set_dtype)
    Arguments.constructors(self, Module, methods: %i[call as_linear to_quantized train])
    Arguments.functions(self)
    Arguments.functions(Init)
    Arguments.functions(Losses)
    Arguments.functions(Utils)
    Arguments.functions(QuantizedEmbedding, :from_embedding)
    Arguments.functions(QuantizedLinear, :from_linear)
    Arguments.functions(QQLinear, :from_linear)
    Arguments.functions(AllToShardedLinear, :from_linear)
    Arguments.functions(ShardedToAllLinear, :from_linear)
    Arguments.functions(QuantizedAllToShardedLinear, :from_quantized_linear)
    Arguments.functions(QuantizedShardedToAllLinear, :from_quantized_linear)
    Arguments.functions(ALiBi, :create_alibi_matrix, :create_alibi_slope)
    Arguments.functions(MultiHeadAttention, :create_additive_causal_mask)
  end
end
