# frozen_string_literal: true

require_relative "test_helper"

class Phase69MetalKernelTest < Minitest::Test
  def setup
    TestSupport.build_native_extension!
    $LOAD_PATH.unshift(File.join(RUBY_ROOT, "lib"))
    require "mlx"
  end

  def teardown
    $LOAD_PATH.delete(File.join(RUBY_ROOT, "lib"))
  end

  def test_metal_kernel_surface_and_call_contract
    mx = MLX::Core
    x = mx.array([1.0, 2.0, 3.0, 4.0])
    run = lambda do
      kernel = mx::Fast.metal_kernel(
        name: "add_one", input_names: ["inp"], output_names: ["out"],
        source: "uint elem = thread_position_in_grid.x; out[elem] = inp[elem] + (T)1;",
        compile_options: { math_mode: "safe" }
      )
      assert_instance_of mx::Kernel, kernel
      kernel.call(
        inputs: [x], output_shapes: [x.shape], output_dtypes: [x.dtype],
        grid: [4, 1, 1], threadgroup: [4, 1, 1], template: [["T", x.dtype]], stream: mx.gpu
      ).first.to_a
    end

    if mx::Metal.is_available && mx.device_count(:gpu).positive?
      assert_equal [2.0, 3.0, 4.0, 5.0], run.call
    else
      error = assert_raises(RuntimeError, &run)
      assert_match(/metal|gpu|backend/i, error.message)
    end
  end
end
