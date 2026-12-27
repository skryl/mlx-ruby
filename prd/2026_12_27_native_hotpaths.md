# Ruby binding performance for MLX 0.33.0

**Status** In progress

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
- [x] Check lazy construction in an isolated process with and without
  another Ruby thread. On Linux CPU, the original code raised the peak
  from 16 to 20 bytes before evaluation. The revised path needs no
  temporary data buffer. Check values after evaluation and collection.
- [x] Run the targeted array, stream, GVL, allocator, argument and build
  tests. The initial Linux CPU run passed 67 tests and 1,174 assertions.

## Integration

- [ ] Run the full suite against the integrated extension.
- [ ] Compare generation with Python on identical checkpoints, devices
  and inputs. Record prefill and cached decoding separately. Include
  numerical checks before interpreting timing differences.
