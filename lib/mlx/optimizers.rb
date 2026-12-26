# frozen_string_literal: true

require_relative "optimizers/schedulers"
require_relative "optimizers/optimizers"

module MLX
  module Optimizers
    updates = %i[update init init_single apply_gradients apply_single]
    Arguments.adapt_instance_methods(Optimizer, *updates)
    Arguments.constructors(self, Optimizer, methods: updates)
    Arguments.functions(self, :clip_grad_norm)
    Arguments.functions(Schedulers)
  end
end
