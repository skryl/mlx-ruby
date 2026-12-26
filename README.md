# MLX Ruby

[![Build and Test](https://github.com/skryl/mlx-ruby/actions/workflows/build_and_test.yml/badge.svg)](https://github.com/skryl/mlx-ruby/actions/workflows/build_and_test.yml)
[![RubyGems](https://img.shields.io/gem/v/mlx.svg)](https://rubygems.org/gems/mlx)
[![Documentation](https://img.shields.io/badge/docs-MLX%20Ruby-blue)](https://skryl.github.io/mlx-ruby)

## Index

- [Full Docs](https://skryl.github.io/mlx-ruby)
- [Examples](https://github.com/skryl/mlx-ruby-examples)
- [Ruby DSL Docs](https://skryl.github.io/mlx-ruby/ruby_dsl/index.html)
- [ONNX/WebGPU Docs](https://skryl.github.io/mlx-ruby/ruby/export.html#onnx-webgpu-support)
- [WebGPU Demo](https://skryl.github.io/mlx-ruby/demo/)

## About

Ruby bindings for [MLX](https://github.com/ml-explore/mlx): a NumPy-like array framework for machine learning.

This repository packages:

- A native Ruby extension backed by the upstream C++ MLX runtime.
- Ruby APIs for `MLX::Core`, `MLX::NN`, `MLX::Optimizers`, `MLX::Utils`,
  distributed helpers, and `MLX::DSL`.
- Graph IR -> ONNX export plus browser harness tooling for WebGPU/wasm paths.
- Parity/contract tooling and benchmark adapters for local models and
  `mlx-ruby-examples`.

## Highlights

- Lazy arrays and dynamic graph construction.
- Function transforms (`grad`, `value_and_grad`, `vmap`, `jvp`, `vjp`, `compile`, and more).
- Neural-network layers, losses, initialization, and optimizers.
- Ruby DSL model/training primitives (`train_step`, trainer, checkpoints,
  data pipelines, experiments).
- CPU, Metal on Apple silicon, and CUDA on supported Linux hosts.
- Graph IR validation, ONNX export, and WebGPU browser harness generation.
- Extensive parity testing (op-level, model fixture, browser harness, and
  examples-submodule coverage).

## MLX 0.33.0 compatibility

The gem builds against [MLX v0.33.0](https://github.com/ml-explore/mlx/tree/v0.33.0).
The Python reference package in `requirements.txt` uses the same version.
Python is optional for core array and NN operations.

- Array operations accept Ruby keywords such as `axis:`, `keepdims:`, `dtype:`
  and `stream:`. Existing positional forms remain available. Python submodules
  map to Ruby constants such as `MLX::Core::FFT`, `MLX::Core::Linalg`,
  `MLX::Core::Fast` and `MLX::Core::Random`.
- `allclose` and `array_equal` return Ruby booleans by default. Use
  `as_array: true` to keep the scalar result in a lazy or compiled graph.
- Supply an explicit `key:` to reproduce a random sample. Without a key,
  sampling advances the calling thread's key in `MLX::Core::Random.state`.
  Include this state in both `inputs:` and `outputs:` when compiling a
  function that draws new samples. The same function can run on another
  thread without changing the original thread's key.
- Trees can contain arrays, hashes, modules, and Ruby `Struct` or `Data`
  records. Transforms preserve the record type. For mutable captured state,
  use a hash, array, module or mutable struct.
- `MLX::Optimizers::MultiOptimizer` evaluates filters on the current tensors.
  For filters that only depend on the parameter path, pass
  `cache_filters: true` to reuse assignments. The DSL enables this for
  string, symbol and regular expression matchers.
- `sort` and `argsort` now sort along the last axis by default. Use
  `axis: nil` to flatten across all dimensions first.
- `arange` with integer arguments defaults to `int32`. Supply a floating
  argument or set `dtype:` explicitly for floating point output.
- GGUF and safetensors support are built by default. Set `MLX_BUILD_GGUF=OFF`
  during installation to omit GGUF. The native ONNX exporter uses the
  same MLX 0.33.0 revision as the Ruby extension.
- NPY, NPZ and safetensors accept file paths or binary IO. Pass `format:`
  when loading an IO with no filename. NPZ uses Python 3's standard
  `zipfile` module. GGUF takes a file path. Ruby `Marshal` round trips also
  preserve an array's shape, dtype and bytes.
- On supported Linux hosts, pass `MLX_BUILD_CUDA=ON` when building with the
  CUDA toolkit. Use `MLX_DEFAULT_DEVICE=gpu` to select an available GPU.
  The Ruby default is CPU. Availability depends on the MLX backend and host.

### Additional array operations

The gem also implements the five functions added in the
[MLX development snapshot at 9c1911c](https://github.com/ml-explore/mlx/tree/9c1911c470ad9bac2d484bb7406a8f05dfba6757).
They run on the packaged 0.33.0 runtime.

```ruby
require "mlx"
mx = MLX::Core
x = mx.array([3.0, 5.0])
mx.hypot(x, mx.array([4.0, 12.0])).to_a   # [5.0, 13.0]
mx.isin(x, mx.array([5.0, 6.0])).to_a     # [false, true]
x.sum(dtype: mx.int32).item               # 8
a = mx.array([[2.0, 0.0], [0.0, 3.0]])
mx::Linalg.svdvals(a).to_a                # [3.0, 2.0]
mx::Linalg.matrix_rank(a).item            # 2
mx::Linalg.matrix_power(a, 2).to_a        # [[4.0, 0.0], [0.0, 9.0]]
```

`sum` and `prod` accept a `dtype:` for the input and result. The singular
value decomposition runs on the CPU in 0.33.0. Pass `stream: mx.cpu` for
negative matrix powers.

`qqmm` and `gather_qqmm` accept independent `mode_x:` and `mode_w:` values
for NVFP4, MXFP4 and MXFP8. Existing `mode:` calls retain the native 0.33.0
path. For packed E4M3 weights with a scale per 128 × 128 tile, use
`mode: "fp8"` with `quantized_matmul` or `gather_qmm`. This path expands
the weights to float32 for multiplication, so allow space for that copy.

## Requirements

- Core build/runtime:
  - Ruby `>= 3.3` (from `mlx.gemspec`)
  - Git with submodule support
  - CMake `>= 3.25`
  - C++20-capable toolchain
  - macOS: Xcode command-line tools + Metal toolchain
  - Linux: standard build tools + BLAS/LAPACK headers (`build-essential cmake
    libopenblas-dev liblapacke-dev`)
- ONNX validation and benchmark helpers:
  - Python 3.11 or newer with packages from `requirements.txt`
  - `onnx` package available for parity/check utilities in tests and tooling
- Web smoke/harness workflows:
  - Node.js + `npm` (for `playwright` and `onnxruntime-web`)
- Docs build:
  - Python 3 + `pip`
  - `doxygen`
  - `make`
  - Python deps from `requirements.txt`

## Installation

### macOS prerequisite: install MetalToolchain

On macOS, install the Apple Metal toolchain before installing the gem:

```bash
xcode-select --install
sudo xcode-select --switch /Applications/Xcode.app/Contents/Developer
xcodebuild -downloadComponent MetalToolchain
```

Optional check:

```bash
xcrun --find metal
```

### Install from RubyGems

```bash
gem install mlx
```

### Install from source (recommended for development)

```bash
git clone --recurse-submodules https://github.com/skryl/mlx-ruby.git
cd mlx-ruby
bundle install
bundle exec rake build
bundle exec rake test
```

If you already cloned without submodules:

```bash
git submodule update --init --recursive
```

Build and install a local gem:

```bash
gem build mlx.gemspec
gem install ./mlx-*.gem
```

Use from another project via local path:

```ruby
gem "mlx", path: "/absolute/path/to/mlx-ruby"
```

### Verify installation

```bash
bundle exec ruby -e 'require "mlx"; puts MLX::VERSION; puts "native=#{MLX.native_available?}"'
```

### Array buffers and native extensions

```ruby
require "mlx"

mx = MLX::Core
x = mx.arange(6).reshape(2, 3).T
values = x.to_buffer { |buffer| buffer.get_string.unpack("l*") }
# => [0, 3, 1, 4, 2, 5]
```

The block receives a read-only `IO::Buffer` and releases it on exit. Strided
views are packed in logical order. Use `writable: true` for copy-on-write
access. Earlier computations keep their original values. Ruby may print
an experimental API warning for `IO::Buffer`.

Use `mx.asarray(buffer)` to read an `IO::Buffer` or binary string as a
one-dimensional `uint8` array. A `dtype:` option converts each byte. Use
`mx.view(bytes, mx.int32)` to interpret groups of four bytes as native
integers. With `copy: false`, MLX must be able to share the storage. This
works with buffers returned by `to_buffer` and with compatible page-aligned
Ruby buffers on Metal. MLX holds the latter buffers locked until it releases
their storage. Use `copy: true` for an independent snapshot.

Run `mlx --version` to check the installed version or `mlx --cmake-dir`
to locate `MLXConfig.cmake`. `MLX::Extension::CMakeBuild` configures CMake
with the bundled MLX library and Ruby headers. `MLX::Extension::BuildExtension`
also supports Metal libraries and optional RBS generation with the `rbs` gem.

For an operation that participates in MLX transformations, include
`<mlx_ruby/array.hpp>` and use `mlx_ruby::unwrap_array` and
`mlx_ruby::wrap_array`. The [C++ example](examples/extensions/axpby)
demonstrates passing lazy arrays across the extension boundary.

For DLPack interop, load `mlx` before the consumer extension, add
`MLX_RUBY_INCLUDE_DIR` to the target's include directories, and include
`<mlx_ruby/dlpack.h>`. The [C API](ext/mlx/include/mlx_ruby/dlpack.h)
documents ownership and thread requirements for legacy and versioned tensors.

### Distributed commands

The gem installs `mlx.launch` and `mlx.distributed_config`. The following
command runs two Ruby workers on the local machine.

```bash
mlx.launch -n 2 --ruby "$(mlx.launch --print-ruby)" -- -rmlx -e 'puts MLX::Core::Distributed.init.rank'
```

Pass a Ruby script directly with `mlx.launch -n 2 train.rb`. For remote
hosts use `--hostfile hosts.json`. The configuration utility accepts
`--ignore-unreachable` to exclude unreachable hosts from the output.
See the [distributed guide](docs/src/usage/launching_distributed.rst)
for details about ring, MPI, JACCL and NCCL.

## Examples

Primary end-to-end examples live in
[`skryl/mlx-ruby-examples`](https://github.com/skryl/mlx-ruby-examples).

- [Transformer](https://github.com/skryl/mlx-ruby-examples/tree/main/transformer_lm)
- [LLaMA](https://github.com/skryl/mlx-ruby-examples/tree/main/llms/llama)
- [LoRA](https://github.com/skryl/mlx-ruby-examples/tree/main/lora)
- [Stable Diffusion](https://github.com/skryl/mlx-ruby-examples/tree/main/stable_diffusion)
- [Whisper](https://github.com/skryl/mlx-ruby-examples/tree/main/whisper)

Web demo model/export scripts in this repo are under:

- `examples/web/`


## Quickstart

### Arrays and lazy execution

```ruby
require "mlx"

mx = MLX::Core
x = mx.array([1.0, 2.0, 3.0], mx.float32)
y = mx.sqrt(x + 1.0)

mx.eval(y)         # force materialization
p y.to_a           # => [1.414..., 1.732..., 2.0]
```

### Minimal trainable module

```ruby
require "mlx"

mx = MLX::Core

class LinearRegressorDsl < MLX::DSL::Model
  option :in_dim, default: 3
  option :out_dim, default: 1
  layer :linear, MLX::NN::Linear, -> { in_dim }, -> { out_dim }

  def call(x)
    linear.call(x)
  end
end

model = LinearRegressorDsl.new
optimizer = MLX::Optimizers::AdamW.new(learning_rate: 1e-2)

step = model.train_step(optimizer: optimizer, sync: :step) do |x:, y:|
  diff = model.call(x) - y
  mx.mean(diff * diff)
end

x = mx.array([[1.0, 2.0, 3.0], [2.0, 1.0, 0.0]], mx.float32)
y = mx.array([[1.0], [0.0]], mx.float32)

5.times do |iter|
  loss = step.call(x: x, y: y)
  puts "step=#{iter} loss=#{loss.item}"
end
```

### Small CNN (single training step)

```ruby
require "mlx"

mx = MLX::Core

class SmallCnnDsl < MLX::DSL::Model
  option :num_classes, default: 10

  layer :features do
    sequential do
      conv2d 1, 16, 3, padding: 1
      relu
      max_pool2d 2, stride: 2
      conv2d 16, 32, 3, padding: 1
      relu
      max_pool2d 2, stride: 2
    end
  end

  layer :classifier do
    sequential do
      fn { |x| MLX::Core.reshape(x, [x.shape[0], 32 * 7 * 7]) }
      linear 32 * 7 * 7, 64
      relu
      linear 64, num_classes
    end
  end

  def call(x)
    classifier.call(features.call(x))
  end
end

model = SmallCnnDsl.new(num_classes: 10)
optimizer = MLX::Optimizers::Adam.new(learning_rate: 1e-3)

step = model.train_step(optimizer: optimizer, sync: :step) do |images:, labels:|
  logits = model.call(images)
  MLX::NN.cross_entropy(logits, labels, reduction: "mean")
end

images = mx.random_uniform([4, 28, 28, 1], 0.0, 1.0, mx.float32)
labels = mx.array([1, 3, 4, 7], mx.int32)

loss = step.call(images: images, labels: labels)
puts "cnn_loss=#{loss.item}"
```

### Karpathy-style nano GPT (single training step)

```ruby
require "mlx"

mx = MLX::Core
vocab_size = 65
seq_len = 32
batch_size = 4
dims = 128
heads = 4
layers = 2

class NanoGptDsl < MLX::DSL::Model
  option :vocab_size
  option :seq_len
  option :dims
  option :heads
  option :layers

  layer :token_embedding, MLX::NN::Embedding, -> { vocab_size }, -> { dims }
  layer :pos_embedding, MLX::NN::Embedding, -> { seq_len }, -> { dims }
  layer :encoder, MLX::NN::TransformerEncoder, -> { layers }, -> { dims }, -> { heads },
    mlp_dims: -> { dims * 4 },
    dropout: 0.0,
    norm_first: true
  layer :head, MLX::NN::Linear, -> { dims }, -> { vocab_size }

  def call(input_ids)
    positions = MLX::Core.arange(0, input_ids.shape[1], 1, MLX::Core.int32)
    hidden = MLX::Core.add(token_embedding.call(input_ids), pos_embedding.call(positions))
    mask = MLX::NN::MultiHeadAttention.create_additive_causal_mask(input_ids.shape[1])
    head.call(encoder.call(hidden, mask))
  end
end

tokens = Array.new(batch_size) { Array.new(seq_len) { rand(vocab_size) } }
targets = tokens.map { |row| row[1..] + [0] }

input_ids = mx.array(tokens, mx.int32)
target_ids = mx.array(targets, mx.int32)

model = NanoGptDsl.new(vocab_size: vocab_size, seq_len: seq_len, dims: dims, heads: heads, layers: layers)
optimizer = MLX::Optimizers::AdamW.new(learning_rate: 1e-3)

step = model.train_step(optimizer: optimizer, sync: :step) do |input_ids:, target_ids:|
  logits = model.call(input_ids)
  logits2d = MLX::Core.reshape(logits, [batch_size * seq_len, vocab_size])
  labels1d = MLX::Core.reshape(target_ids, [batch_size * seq_len])
  MLX::NN.cross_entropy(logits2d, labels1d, reduction: "mean")
end

loss = step.call(input_ids: input_ids, target_ids: target_ids)
puts "nanogpt_loss=#{loss.item}"
```

## Device selection

During `require "mlx"`, the gem checks `MLX_DEFAULT_DEVICE` and then
`DEVICE`. Both accept `cpu`, `gpu`, `metal` or `cuda`. Use `gpu` to select
any available GPU. Requests for an unavailable backend fall back to CPU.

Example:

```bash
MLX_DEFAULT_DEVICE=gpu bundle exec ruby your_script.rb
```

## Onnx/WebGPU Support

MLX Ruby exposes Graph IR/ONNX/WebGPU entrypoints on `MLX::ONNX`.

Architecture boundary:

- Public API (`MLX::ONNX`):
  - `export_onnx`
  - `export_onnx_json`
  - `export_onnx_compatibility_report`
  - `export_graph_ir`
  - `export_graph_ir_json`
  - `graph_ir_to_onnx`
  - `graph_ir_to_onnx_json`
- Internal implementation modules:
  - `MLX::ONNX`
  - `MLX::ONNX::Native`
  - `MLX::ONNX::WebGPUHarness`

End-to-end flow:

1. Export Graph IR hash with `MLX::ONNX.export_graph_ir` (or JSON debug
   payload with `MLX::ONNX.export_graph_ir_json`).
2. Generate ONNX JSON debug stubs with `MLX::ONNX.graph_ir_to_onnx_json`
   or directly with `MLX::ONNX.export_onnx_json`.
3. Run `MLX::ONNX.export_onnx_compatibility_report(fun, *inputs, opset: 18)`
   with the same opset you plan to export. Inspect `unsupported_ops` and
   the `reason` on each unsupported entry in `nodes`. For example, a
   floating-point bit cast needs opset 26.
4. Export binary ONNX with `MLX::ONNX.graph_ir_to_onnx` or directly with
   `MLX::ONNX.export_onnx` (`external_data` options are available for large
   models).
5. Package browser harness assets with
   `MLX::ONNX::WebGPUHarness.export_onnx_webgpu_harness`.
6. Verify runtime behavior with
   `MLX::ONNX::WebGPUHarness.smoke_test_onnx_webgpu_harness`.

Harness artifacts from `MLX::ONNX::WebGPUHarness.export_onnx_webgpu_harness`:

- `model.onnx`
- `harness.manifest.json`
- `inputs.example.json`
- `index.html`
- `harness.js`
- optional external data file (for example `model.data`)

Smoke telemetry from `MLX::ONNX::WebGPUHarness.smoke_test_onnx_webgpu_harness` uses
`onnx_webgpu_telemetry_v1` and reports provider selection/fallback details
(`selected_provider`, `requested_providers`, `fallback_used`) plus timing
fields (`run_timings_ms`, `model_load_latency_ms`,
`first_inference_latency_ms`, `steady_state_inference_latency_ms`).

Operational requirements:

- `MLX::ONNX.export_onnx` and `MLX::ONNX.graph_ir_to_onnx` require a
  path-like target (not IO).
- Browser smoke tests require Node.js + Playwright (`web/`) and optionally
  local `onnxruntime-web` assets.
- Harness execution providers are `webgpu` and `wasm`.
- `web:assets` exports GPT-2, nanoGPT Shakespeare, and Stable Diffusion assets
  each run via Hugging Face checkpoints.

Demo asset workflows:

- Generate browser assets: `bundle exec rake web:assets`
- Start local demo server: `bundle exec rake web:start` (or `bundle exec rake web:serve`)

Web Demo quickstart:

```bash
bundle exec rake web:assets
bundle exec rake web:serve
```

GitHub Pages note: the published demo site includes GPT-2, nanoGPT, and Stable
Diffusion assets. The Stable Diffusion page may take longer to initialize due
to larger model files.

Then open:

- `http://127.0.0.1:3030/`
- `http://127.0.0.1:3030/demo/gpt2/`
- `http://127.0.0.1:3030/demo/nanogpt/`
- `http://127.0.0.1:3030/demo/stable_diffusion/`

API reference:

- `docs/src/ruby/export.rst`

## Development

### Build native extension

```bash
bundle exec rake build
```

### Clean native build artifacts

```bash
bundle exec rake clean
```

### Run tests

```bash
bundle exec rake test
```

To compare directly against the pinned Python bindings, use a Python
environment supported by the MLX wheels. Python 3.12 wheels require
glibc 2.39 on Linux or macOS 15 or newer on Apple silicon.

```bash
python3 -m pip install -r requirements.txt
MLX_TEST_REQUIRE_PYTHON=1 bundle exec ruby -Ilib:test test/core/python_parity_test.rb
```

The comparison checks the public names in each namespace and runs the same
operations, layers and training steps on the selected device in both languages.
LAPACK decompositions use CPU streams. Set `PYTHON` to choose an interpreter.
Without `MLX_TEST_REQUIRE_PYTHON=1` these tests skip when Python MLX is missing.

For the complete Metal run, install the dependencies with `bundle exec rake deps`
and require both the Python reference and a working GPU.

```bash
MLX_REQUIRE_GPU=1 MLX_TEST_REQUIRE_PYTHON=1 MLX_TEST_TIMEOUT=120 bundle exec rake 'test:all[gpu]'
```

Test task shortcuts:

- CPU-only: `bundle exec rake "test[cpu]"`
- GPU-only: `bundle exec rake "test[gpu]"`
- Installed gem artifact test: `bundle exec rake test:gem`

Strict mode (per-file timeout):

```bash
MLX_STRICT_TESTS=1 MLX_TEST_TIMEOUT=30 bundle exec rake test
```

### Benchmarks (Ruby vs Python implementations)

List tasks:

```bash
bundle exec rake -T
```

Run one benchmark lane:

```bash
bundle exec rake "benchmark:cpu[local]"
```

The examples adapter uses the model list and Python dependencies from
the pinned `mlx-ruby-examples` checkout. On the first run it creates a
virtual environment under the examples checkout. To use an existing
environment, install `submodules/mlx-ruby-examples/benchmark/requirements.txt`
there and set `PYTHON_BIN` to its interpreter.

Run the small Flux and Wan 2.1 comparisons in both Ruby styles with

```bash
RUNS=1 WARMUP=0 bundle exec rake "benchmark:cpu[flux,video/wan2.1]"
EXAMPLES_MODE=no_dsl RUNS=1 WARMUP=0 bundle exec rake "benchmark:cpu[flux,video/wan2.1]"
```

Run all benchmark suites:

```bash
bundle exec rake "benchmark:all[local,examples]"
```

Install benchmark Python dependencies into your active Python environment (for asdf users, this is the Python selected by your current shell / `.tool-versions`):

```bash
bundle exec rake benchmark:deps
```

Common benchmark environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `DEVICE` | `gpu` | Compute device (`cpu`, `gpu`, or `metal`) |
| `RUNS` | `50` | Timed iterations (`ITERATIONS` is accepted for compatibility) |
| `WARMUP` | `10` | Warmup iterations |
| `BATCH` | `8` | Batch size |
| `SEQUENCE_LENGTH` | `128` | Source sequence length |
| `TARGET_SEQUENCE_LENGTH` | `64` | Target sequence length |
| `DIMENSIONS` | `256` | Model width |
| `HEADS` | `8` | Attention heads |
| `LAYERS` | `4` | Number of layers |
| `PYTHON` | `python3` | Python executable for cross-language comparison |
| `BENCHMARK_DEVICES` | `cpu,gpu` | Devices for top-level `rake benchmark` |
| `EXAMPLES_MODE` | `dsl` | Examples-submodule mode (`dsl` or `no_dsl`) |
| `WEBGPU_TIMEOUT` | `180` | WebGPU harness timeout seconds |
| `WEBGPU_WARMUP` | benchmark warmup | WebGPU warmup runs |
| `WEBGPU_MEASURE` | benchmark runs | WebGPU measured runs |
| `REQUIRE_WEBGPU` | unset | Fail instead of skip when WebGPU provider is unavailable |

Quick benchmark smoke command:

```bash
bundle exec rake "benchmark:cpu[local]" RUNS=5 WARMUP=1
```

### Build docs

From the repo root:

```bash
# One-time setup
brew install doxygen                    # macOS (or install doxygen via apt on Linux)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bundle install

# Generate docs
bundle exec rake docs:build
```

Docs are written to `docs/build/html`.

```bash
# Quick local preview
ruby -run -e httpd docs/build/html -p 8000
```

Then open `http://localhost:8000/`.

The repo’s Pages workflow builds docs together with the web demo for deployment.

## Repository layout

- `lib/`: Ruby API surface (`core`, `nn`, `optimizers`, `dsl`, distributed
  utilities), with ONNX public facade under `lib/mlx/onnx.rb` and ONNX harness
  helpers under `lib/mlx-onnx/**`.
- `ext/mlx/`: core native extension build bridge (`extconf.rb`, C++ binding
  entry).
- `ext/mlx-onnx/`: ONNX native binding layer loaded by the core extension.
- `submodules/mlx/`: upstream MLX submodule.
- `submodules/mlx-onnx/`: extracted ONNX core library submodule used by Ruby
  bindings.
- `examples/web/`: web demo model/export helpers (GPT-2, nanoGPT, Stable Diffusion).
- `tasks/`: rake task implementations (`build`, `test`, `docs`, `benchmark`,
  `web`, training/assets exporters).
- `web/`: static demo site, generated assets, ONNX WebGPU harness templates.
- `test/`: unit/task/parity suites.
- `test/support/parity/`: coverage/report generators.
- `docs/`: Sphinx + Doxygen documentation sources.

## Troubleshooting

- `missing MLX include dir`: initialize submodules (`git submodule update --init --recursive`).
- `mlx/mlx-onnx revision mismatch detected`: sync the pinned submodules:

```bash
git submodule update --init --recursive submodules/mlx submodules/mlx-onnx
```

- Native extension does not load: rebuild manually:

```bash
cd ext/mlx
ruby extconf.rb
make -j4
```

- ONNX binary export fails checker/runtime loading: regenerate with
  `MLX::ONNX.export_onnx` / `MLX::ONNX.graph_ir_to_onnx` and validate
  with local `onnx.checker` tooling.
- On Apple silicon, verify native architecture:

```bash
ruby -e 'require "rbconfig"; puts RbConfig::CONFIG["host_cpu"]'
```

- Web smoke fails due missing runtime dependencies: run
  `bundle exec rake deps:web` (installs/checks `onnx`, `node`/`npm`/`npx`,
  `playwright`, and `onnxruntime-web`).
- If CMake configure fails intermittently, rerun `ruby extconf.rb`; the build script already includes a clean-retry path.

## Contributing

- Open pull requests against this repository.
- Keep parity snapshots in `test/support/snapshots/parity/` in sync with contract changes.
- Keep generated parity artifacts under `test/reports/` (not source-controlled paths).
- Follow upstream MLX contributor guidance where applicable: [mlx/CONTRIBUTING.md](https://github.com/ml-explore/mlx/blob/main/CONTRIBUTING.md).

The [CPU matrix](.github/workflows/build_and_test.yml) tests Ruby 3.4, 4.0
and 4.1 on Ubuntu 24.04. The [Metal workflow](.github/workflows/gpu.yml)
requires an Apple GPU and tests the same Ruby versions. Pull requests also
run the CPU and Metal suites on macOS 15. The [release workflow](.github/workflows/release.yml)
builds and installs the gem on Ruby 4.1 and defaults to a dry run.

## License

`mlx` gem is distributed under the `MIT` license.
