# frozen_string_literal: true

require_relative "test_helper"

class Phase71PrecompiledCudaKernelTest < Minitest::Test
  def setup
    TestSupport.build_native_extension!
    $LOAD_PATH.unshift(File.join(RUBY_ROOT, "lib"))
    require "mlx"
  end

  def teardown
    $LOAD_PATH.delete(File.join(RUBY_ROOT, "lib"))
  end

  def test_precompiled_cuda_kernel_surface
    mx = MLX::Core
    # One thread, one element. MLX passes input and output pointers followed
    # by scalar arguments to a precompiled PTX entry point.
    ptx = <<~PTX
      .version 7.0
      .target sm_70
      .address_size 64
      .visible .entry add_bias(.param .u64 x, .param .u64 y, .param .f32 bias) {
        .reg .b64 %rd<3>;
        .reg .f32 %f<3>;
        ld.param.u64 %rd1, [x];
        ld.param.u64 %rd2, [y];
        ld.param.f32 %f1, [bias];
        ld.global.f32 %f2, [%rd1];
        add.rn.f32 %f2, %f2, %f1;
        st.global.f32 [%rd2], %f2;
        ret;
      }
    PTX
    run = lambda do
      mx::Fast.precompiled_cuda_kernel(
        name: "add_bias", compiled_source: ptx, inputs: [mx.array([2.0])],
        output_shapes: [[1]], output_dtypes: [mx.float32], scalars: [0.5],
        grid: [1, 1, 1], threadgroup: [1, 1, 1], stream: mx.gpu
      ).first.item
    end

    if mx::Cuda.is_available && mx.device_count(:gpu).positive?
      assert_equal 2.5, run.call
    else
      error = assert_raises(RuntimeError, &run)
      assert_match(/cuda|gpu|backend/i, error.message)
    end
  end
end
