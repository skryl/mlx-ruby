# Changelog

## 0.33.0.1

This Ruby revision keeps the native MLX runtime at 0.33.0. The `mlx --version`
command and `MLX::VERSION` report the gem version. Use
`MLX::Core.__version__` for the native runtime version.

- Reuse fixed-shape graphs with live tensor inputs. Check dependencies
  before replay and preserve normal tracing for differentiation.
- Reduce allocations for arithmetic, slicing, linear layers and attention.
  Append to fixed-capacity key and value buffers without extra Ruby views.
- Speed up rotary embeddings and RMS normalization on CPU. On Linux
  x86-64, vectorize 4-bit affine and half-precision projections for prompt
  processing and single-token decoding.
- Add optional graph fusion for Metal inference. Keep Ruby callbacks
  valid across heap compaction and release temporary graph inputs after
  exceptions.

## 0.33.0

This release targets [MLX 0.33.0](https://github.com/ml-explore/mlx/tree/v0.33.0)
and its Python bindings. Ruby 3.3 or newer and a C++20 compiler are required.

### Upgrading from 0.30.7.6

- Integer arguments to `arange` infer `int32`. Use `dtype: MLX::Core.float32`
  when subsequent operations require floating point.
- `sort` and `argsort` default to the last axis. Pass `axis: nil` to sort
  the flattened array.
- `MultiOptimizer` reevaluates filters as tensors change. Use
  `cache_filters: true` for filters that only depend on parameter names.
- Use a CPU stream for float64 and LAPACK decompositions. Metal support
  requires the Xcode Metal toolchain on Apple silicon.

### Bindings

- Added keyword arguments, broadcasting and indexing behavior matching
  MLX Python, including mixed scalar operations and indexed updates.
- Expanded the FFT, linear algebra, random, quantization, fast kernel and
  distributed APIs. Added sharded layers and synchronized gradient helpers.
- Added `hypot`, `isin`, `svdvals`, `matrix_rank`, `matrix_power` and explicit
  dtypes for sums and products. Integer and boolean max pooling preserve
  border values when padding is enabled.
- Support independent activation and weight formats in `qqmm` and
  `gather_qqmm`. Packed FP8 matrix multiplication handles partial scale
  tiles and indexed batches.
- Updated neural network layers, losses, initializers, optimizer state and
  schedules. Compiled functions preserve nested Ruby containers and random
  state. CPU compilation tolerates Ruby thread wakeups.
- Added buffer and DLPack interoperability, native extension helpers, the
  `mlx`, `mlx.launch` and `mlx.distributed_config` commands, and GGUF support.
- Support Ruby 4.1's reference-counted `IO::Buffer` locks and storage views.
  Ruby 3.3 remains the minimum version for the gem.
- Fixed integer division traps and device-dependent results. For integer
  division by zero, `floor_divide` returns zero and `remainder` returns the
  dividend. Dividing the minimum signed value by `-1` wraps to that value.
  `divmod` follows the same rules.
- Updated the ONNX exporter to the matching MLX revision. Browser harnesses
  now accept one-pass input streams. Binary conversion can yield the input
  specifications used by the exported model.
- ONNX exports preserve the rounding from explicit bfloat16 casts on
  opset 13 or newer, including when computations return to float32.
- Exported MLX functions now preserve the logical order of transposed
  and sliced weights. The file format remains compatible with Python MLX.
