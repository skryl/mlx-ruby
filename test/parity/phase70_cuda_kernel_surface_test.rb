# frozen_string_literal: true

require_relative "test_helper"

class Phase70CudaKernelSurfaceTest < Minitest::Test
  def setup
    TestSupport.build_native_extension!
    $LOAD_PATH.unshift(File.join(RUBY_ROOT, "lib"))
    require "mlx"
  end

  def teardown
    $LOAD_PATH.delete(File.join(RUBY_ROOT, "lib"))
  end

  def test_cuda_kernel_no_longer_not_implemented
    mx = MLX::Core
    x = mx.array([1.0, 2.0, 3.0, 4.0])
    run = lambda do |expr|
      kernel = mx::Fast.cuda_kernel(
        name: "arithmetic", input_names: ["inp"], output_names: ["out"],
        source: "int i = blockIdx.x * blockDim.x + threadIdx.x; out[i] = inp[i] #{expr};"
      )
      assert_instance_of mx::Kernel, kernel
      kernel.call(
        inputs: [x], output_shapes: [x.shape], output_dtypes: [x.dtype],
        grid: [4, 1, 1], threadgroup: [4, 1, 1], stream: mx.gpu
      ).first.to_a
    end

    if mx::Cuda.is_available && mx.device_count(:gpu).positive?
      # Two different sources with the same name exercise the CUDA module cache.
      assert_equal [2.0, 3.0, 4.0, 5.0], run.call("+ 1.0f")
      assert_equal [2.0, 4.0, 6.0, 8.0], run.call("* 2.0f")
    else
      error = assert_raises(RuntimeError) { run.call("+ 1.0f") }
      assert_match(/cuda|gpu|backend/i, error.message)
    end
  end
end
