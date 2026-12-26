# frozen_string_literal: true

require "open3"
require "rbconfig"
require "tmpdir"
require_relative "../support/test_helper"

class CompileWakeupTest < Minitest::Test
  def self.current_test_timeout_seconds
    [super, 60].max
  end

  # Run the real CPU compiler and make it write a diagnostic even on hosts
  # where this kernel compiles without warnings. A wakeup during compilation
  # must leave the reader connected until the last diagnostic is written.
  COMPILER = <<~'SH'
    #!/bin/sh
    export PATH="$ORIGINAL_PATH"
    if [ "$1" = "--version" ]; then exec g++ "$@"; fi
    touch "$MLX_CPU_CACHE_DIR/started"
    g++ "$@" || exit $?
    echo "compiler diagnostic" >&2
  SH

  EXERCISE = <<~'RB'
    require "mlx"
    mx = MLX::Core
    mx.set_default_device(mx.cpu)
    mx.enable_compile
    dir = ENV.fetch("MLX_CPU_CACHE_DIR")
    started = File.join(dir, "started")
    x = mx.array([1.0, 2.0, 3.0])
    y = mx.compile(->(a) { (a * 2 + 1).square }).call(x)
    worker = Thread.new do
      sleep 0.005 until File.exist?(started)
      Thread.main.wakeup
    end
    begin
      if ARGV.first == "save"
        path = File.join(dir, "output.npy")
        mx.save(path, y)
        y = mx.load(path)
      else
        mx.public_send(ARGV.first, y)
      end
      raise "expected a cold CPU compile" unless File.exist?(started)
      raise "unexpected result" unless y.to_a == [9.0, 25.0, 49.0]
    ensure
      worker.kill.join
    end
  RB

  %w[eval async_eval save].each do |method|
    define_method("test_#{method}_keeps_the_cpu_compiler_pipe_open") do
      TestSupport.build_native_extension!
      Dir.mktmpdir do |dir|
        compiler = File.join(dir, "g++")
        File.write(compiler, COMPILER)
        File.chmod(0o755, compiler)
        env = {
          "MLX_CPU_CACHE_DIR" => dir,
          "ORIGINAL_PATH" => ENV.fetch("PATH"),
          "PATH" => "#{dir}#{File::PATH_SEPARATOR}#{ENV.fetch('PATH')}"
        }
        out, err, status = Open3.capture3(env, RbConfig.ruby, "-I#{RUBY_ROOT}/lib", "-e", EXERCISE, method)
        assert status.success?, "#{method} failed\n#{out}\n#{err}"
      end
    end
  end
end
