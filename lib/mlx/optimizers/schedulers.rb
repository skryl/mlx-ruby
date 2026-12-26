# frozen_string_literal: true

module MLX
  module Optimizers
    module Schedulers
      module_function

      def exponential_decay(init, decay_rate)
        lambda do |step|
          step.is_a?(Core::Array) ? Core.power(decay_rate, step) * init : init * (decay_rate**step)
        end
      end

      def step_decay(init, decay_rate, size = nil, step_size: size)
        raise ArgumentError, "step_size must be greater than 0" unless step_size && step_size >= 1

        lambda do |step|
          if step.is_a?(Core::Array)
            Core.power(decay_rate, Core.floor_divide(step, step_size)) * init
          else
            init * (decay_rate**(step / step_size).floor)
          end
        end
      end

      def cosine_decay(init, count = nil, final = 0.0, decay_steps: count, end_value: final)
        raise ArgumentError, "decay_steps must be greater than 0" unless decay_steps && decay_steps >= 1

        lambda do |step|
          if step.is_a?(Core::Array)
            bounded = Core.minimum(step, decay_steps)
            decay = (Core.cos(bounded * (Math::PI / decay_steps)) + 1.0) * 0.5
            next decay * (init - end_value) + end_value
          end
          bounded_step = [step.to_f, decay_steps.to_f].min
          ratio = bounded_step / decay_steps.to_f
          end_value + 0.5 * (init - end_value) * (1.0 + Math.cos(Math::PI * ratio))
        end
      end

      def join_schedules(schedules, boundaries)
        if schedules.empty?
          raise ArgumentError, "Must provide at least 1 schedule to join."
        end

        if schedules.length != boundaries.length + 1
          raise ArgumentError,
                "Received #{boundaries.length} boundaries but expected #{schedules.length - 1}."
        end

        lambda do |step|
          output = schedules[0].call(step)
          boundaries.each_with_index do |boundary, idx|
            if step.is_a?(Core::Array)
              output = Core.where(step < boundary, output, schedules[idx + 1].call(step - boundary))
            elsif step >= boundary
              output = schedules[idx + 1].call(step - boundary)
            end
          end
          output
        end
      end

      def linear_schedule(init, end_value, count = nil, steps: count)
        raise ArgumentError, "steps must be greater than 0, but got #{steps}." unless steps && steps >= 1

        lambda do |step|
          if step.is_a?(Core::Array)
            bounded = Core.minimum(step, steps)
            rate = bounded * ((end_value - init) / steps.to_f) + init
            next Core.where(Core.equal(bounded, steps), end_value, rate)
          end
          next end_value if step >= steps

          bounded_step = step.to_f
          bounded_step * ((end_value - init) / steps.to_f) + init
        end
      end
    end

    class << self
      %i[exponential_decay step_decay cosine_decay join_schedules linear_schedule].each do |name|
        define_method(name) { |*args, **opts| Schedulers.public_send(name, *args, **opts) }
      end
    end
  end
end
