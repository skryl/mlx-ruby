#!/usr/bin/env ruby
# frozen_string_literal: true

require "json"
require "pathname"
require "time"
require_relative "report_paths"

REPO_ROOT = ParityReportPaths.repo_root.freeze
EXTCONF = REPO_ROOT.join("ext", "mlx", "extconf.rb").freeze
OUT_FILE = ParityReportPaths.generated_root.join("build_stability.json").freeze

source = File.read(EXTCONF)

checks = {
  "gguf_enabled_by_default" => source.include?("ENV.fetch('MLX_BUILD_GGUF', 'ON')"),
  "safetensors_enabled" => source.include?("-DMLX_BUILD_SAFETENSORS=ON"),
  "configure_retry_present" => source.include?("initial CMake configure failed"),
  "retry_cleans_build_root" => source.include?("FileUtils.rm_rf(build_root)")
}

payload = {
  "generated_at" => Time.now.utc.iso8601,
  "checks" => checks
}

OUT_FILE.dirname.mkpath
OUT_FILE.write(JSON.pretty_generate(payload) + "\n")
puts "wrote #{OUT_FILE}"
