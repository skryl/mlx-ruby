# frozen_string_literal: true

require_relative "optimizers/schedulers"
require_relative "optimizers/optimizers"

module MLX
  module Optimizers
    Arguments.constructors(self, Optimizer)
    Arguments.functions(self, :clip_grad_norm)
    Arguments.functions(Schedulers)
  end
end
