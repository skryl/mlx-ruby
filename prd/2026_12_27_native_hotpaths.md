# Ruby binding performance for MLX 0.33.0

**Status** Completed

## Native graph construction

- [x] Check the generated C++ flags on Linux with Ruby 3.4, 4.0 and 4.1.
  All three reported empty `CXXFLAGS` even though Ruby specified an
  optimization level for C. Use the configured level or default to `-O2`,
  respecting explicit compiler and preprocessor settings.
- [x] Construct a Ruby wrapper from the result's MLX handle directly.
  Keep the scalar default for explicit `MLX::Core::Array.allocate`.
- [x] Avoid a placeholder MLX scalar in the GVL handoff for arithmetic
  and matrix multiplication. A lone Ruby thread can build the graph
  directly. Keep the GVL handoff when other Ruby threads are present.
- [x] Add optional MLX fusion to fixed-shape graph replay. Validate the
  source graph before optimization. Exercise changing parameters, stream
  and dtype changes, ordered outputs, tracing and disabled compilation.
- [x] Reuse the input slots during replay and transfer output handles to
  Ruby directly. Check repeated inputs, shared outputs and gradients.
  Release previous arguments if a positional or keyword conversion fails.
  Preserve the original Ruby exception or throw.
- [x] Report large, uniquely owned MLX buffers to Ruby after synchronous
  evaluation. Let Ruby choose when to collect. Check nested outputs,
  views, repeated evaluation, replacement, donation and compaction.
- [x] Keep native function and exporter callbacks valid during Ruby heap
  compaction. Retrace a new rank after compaction. Release tensors from
  partially collected trees when Ruby methods raise or throw.
- [x] Check lazy construction in an isolated process with and without
  another Ruby thread. On Linux CPU, the original code raised the peak
  from 16 to 20 bytes before evaluation. The revised path needs no
  temporary data buffer. Check values after evaluation and collection.
- [x] Run the targeted array, stream, GVL, allocator, argument and build
  tests. The initial Linux CPU run passed 67 tests and 1,174 assertions.

## Shape, indexing and layer dispatch

- [x] Use native MLX slice and slice update for rectangular ranges and
  simple integer reads. Keep tensor, stepped, empty and custom indexing
  on the general path. Check scalar dimensions, old views, casts,
  broadcasting, gradients and frozen arrays.
- [x] Reduce argument and state lookup allocations. Check positional
  and named inputs, conflicting keywords, explicit streams and live
  parameter replacement.
- [x] Read a single shape axis without materializing a Ruby array. Build
  dense projections and SiLU with the same MLX primitives and retain
  ordinary dispatch for nonstandard inputs.
- [x] Append keys and values to existing cache storage in one call with
  prefix attention. Verify deferred reads, casts, streams, error recovery,
  unchanged buffer identity, bounded storage and fallback on growth.
- [x] Run the combined targeted CPU tests on Ruby 4.0.1. All 65 tests
  and 1,094 assertions passed, including the native projection checks.
  Another 61 cache, sampling and generation tests passed in Ruby LM.

## CPU execution and GPU tracing

- [x] Keep rotary position encoding and RMS normalization lazy on CPU.
  Compare outputs with MLX across dtypes and layouts. Retain the
  differentiable implementation for traced inputs and training.
- [x] Decode 4-bit affine weights across multiple input rows on x86-64
  Linux CPU. Match MLX's reduction order, retain strided and unaligned
  view support and check asynchronous reads, transforms and live weights.
- [x] Process four independent 4-bit output channels together for a
  single token. Share weights across 32 input rows for longer prompts.
  Verify 127-token prefill and single-token decoding on SmolLM and
  Qwen3 with exact cache contents and logits.
- [x] Apply bias-free half-precision linear and tied embedding projections
  with SSE2 on Linux x86-64. Share weights across prompt rows while
  preserving the float32 reduction order for each output. Check all
  float16 and bfloat16 bit patterns, dynamic layouts on replay, pending
  outputs, transforms and complete SmolLM2 logits and cache contents
  during both prefill and single-token decoding.
- [x] Respect compilation mode, device, custom operands and transforms
  when fusing GPU activations. Verify saturation and half precision.
- [x] Replay fixed-shape pure MLX graphs without a CPU JIT. Accept live
  tensor arguments, replace the single cached signature when needed,
  and reject stateful operations. Check variable inputs, multiple
  outputs, device streams, gradients and recovery after failed traces.
- [x] Detect changes to explicitly watched model state, array handles
  and configuration data. Check parameter replacement, in-place writes,
  changes to child lists, singleton methods and Ruby GC compaction.
- [x] Run the combined targeted checks with Ruby 4.0.1 on Linux CPU.
  All 209 tests and 4,322 assertions passed, including the generated
  parity test inventory. A separate compaction check with the failing
  Metal run's seed passed all six activation tests on CPU.

## Integration

- [x] Test [the measured core revision](https://github.com/skryl/mlx-ruby/commit/c1a834c407b3ed310677cc483186c54bd6d9a771)
  on Ruby 3.4, 4.0 and 4.1. Each [Linux CPU](https://github.com/skryl/mlx-ruby/actions/runs/52059613374)
  and [macOS Metal](https://github.com/skryl/mlx-ruby/actions/runs/52059613592)
  job completed 1,062 tests with zero failures and errors. The Linux
  jobs skipped five tests and the Metal jobs skipped three.
- [x] Run the full suite against the integrated extension. The local
  Linux CPU run on Ruby 4.0.1 completed 1,062 tests and 371,441
  assertions with zero failures or errors. It skipped the two Metal
  tests for default device selection and nested array construction.
  Both ran successfully on macOS. The GPT-2, NanoGPT and Stable
  Diffusion browser tests ran locally with the generated assets.
  GitHub skips these three because the clean checkout has no assets.
- [x] Build a source gem from the performance branch and install it in
  a separate directory on Ruby 3.3.14. Verify the CLI and native
  extension paths. The core, NN and packaging suites passed all
  249 tests with 20,640 assertions and no skips.
- [x] Run the 130 text architectures through heap compaction with an
  active graph. Check lazy outputs across a live weight edit, retrace
  with the new weights and restore the originals. All 130 matched eager
  execution and the independent Python reference for the unmodified
  weights.
- [x] Compare generation with Python on identical checkpoints, devices
  and inputs. Record prefill and cached decoding separately. Include
  numerical checks before interpreting timing differences.
  The [paired run](https://github.com/skryl/mlx-ruby-lm/actions/runs/52059653592) used
  [MLX Ruby LM `748abc52`](https://github.com/skryl/mlx-ruby-lm/commit/748abc52ac70b9934dcbf523ebfc1973c2e183df)
  and the core revision above. All 130 full-logit comparisons passed on
  each device in both timing modes. Ruby and Python agreed on all 33
  generated IDs per request for SmolLM, SmolLM2 and Qwen3 on each device.

### Results

The [full comparison](https://github.com/skryl/mlx-ruby-lm/blob/main/README.md#performance)
includes the timings and setup costs for every model. Values below are
geometric means of Ruby throughput divided by Python throughput. Each
architecture or trained checkpoint carries equal weight within its group.

| Workload | Linux CPU | macOS Metal |
| --- | ---: | ---: |
| 130 architectures, four warm forwards together | 1.726× | 1.136× |
| 130 architectures, wait after each warm forward | 1.711× | 1.081× |
| 130 architectures, 268 calls including setup | 2.122× | 1.177× |
| Three trained models, 128-token prompts | 11.079× | 0.816× |
| Three trained models, 32 cached decoding steps | 5.379× | 1.056× |

The architecture suite uses small seeded models with fixed input shapes.
Trained models spend more time on memory access and numerical kernels.
On the hosted Mac, prompt processing remained slower than Python.
