# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class DistributedToolsTest < Minitest::Test
  D = MLX::DistributedUtils
  Result = Data.define(:stdout, :status)
  Status = Data.define(:success?)
  Links = Data.define(:ips) do
    def setup(**)
      # Topology fixture only. No configuration changes.
    end
  end

  def setup
    TestSupport.build_native_extension!
  end

  def test_packaged_commands_and_local_worker_io
    spec = Gem::Specification.load(File.join(RUBY_ROOT, "mlx.gemspec"))
    %w[mlx.launch mlx.distributed_config].each do |command|
      assert_includes spec.executables, command
      assert_includes spec.files, "bin/#{command}"
      script = File.join(RUBY_ROOT, "bin", command)
      assert File.executable?(script)
      _, error, status = Open3.capture3(RbConfig.ruby, "-W0", "-I#{RUBY_ROOT}/lib", script, "--missing")
      assert_equal 2, status.exitstatus, command
      assert_includes error, "--missing", command
    end
    output, _, status = launch("--print-ruby")
    assert status.success?
    assert_equal RbConfig.ruby, output.strip

    Dir.mktmpdir("job with spaces") do |dir|
      code = 'puts [ENV.fetch("MLX_RANK"), STDIN.read, ARGV.first, Dir.pwd].join("|")'
      output, error, status = launch("-n", "2", "--cwd", dir, "--ruby", RbConfig.ruby,
                                     "--", "-e", code, "one arg", input: "shared")
      assert status.success?, error
      assert_equal %w[0 1].map { |rank| "#{rank}|shared|one arg|#{File.realpath(dir)}" }, output.lines.map(&:strip).sort
    end
    _, error, status = launch("ruby", "-e", "STDERR.puts 'stderr retained'; exit 7")
    assert_equal 7, status.exitstatus
    assert_includes error, "stderr retained"
  end

  def test_config_can_filter_unreachable_hosts
    Dir.mktmpdir do |dir|
      path = File.join(dir, "hosts.json")
      args = ["--over", "ethernet", "--hosts", "h0,offline,h2", "--output-hostfile", path]
      runner = lambda do |cmd|
        Result.new(cmd.include?("getifaddr") ? "10.0.0.1" : "", Status.new(!cmd.include?("offline")))
      end
      assert_raises(ArgumentError) { D.config_main(args, runner: runner) }
      assert_equal 0, D.config_main(args + ["--ignore-unreachable"], runner: runner)
      hosts = D::Hostfile.from_file(path).hosts
      assert_equal %w[h0 h2], hosts.map(&:ssh_hostname)
      assert_equal [0, 1], hosts.map(&:rank)
    end
  end

  def test_jaccl_multiple_links_and_reordered_ring
    hosts = D::Hostfile.from_list("h0,h1,h2,h3").hosts
    sshinfo = hosts.map { D::SSHInfo.new(true, true) }
    runner = ->(_) { Result.new("10.0.0.1", Status.new(true)) }
    pairs = [0, 1, 2, 3].permutation(2).to_h do |i, j|
      [[i, j], [["en#{i}#{j}a", "ip"], ["en#{i}#{j}b", "ip"]]]
    end
    pairs[[1, 0]] << ["extra", "ip"]
    links = Links.new(pairs)
    Dir.mktmpdir do |dir|
      path = File.join(dir, "hosts.json")
      args = { output_hostfile: path, auto_setup: true }
      D.configure_jaccl(args, hosts, links, sshinfo, runner: runner)
      mesh = D::Hostfile.from_file(path).hosts
      assert_equal %w[rdma_en10a rdma_en10b], mesh[1].rdma[0]
      assert_nil mesh[2].rdma[2]

      D.configure_jaccl_ring(args, hosts, links, [[2, 0, 3, 1], 1], sshinfo, runner: runner)
      ring = D::Hostfile.from_file(path).hosts
      assert_equal %w[h2 h0 h3 h1], ring.map(&:ssh_hostname)
      assert_equal [nil, "rdma_en20a", nil, "rdma_en21a"], ring[0].rdma
      assert_equal ["rdma_en02a", nil, "rdma_en03a", nil], ring[1].rdma
      error = assert_raises(ArgumentError) { D.launch_jaccl(nil, ring, { backend: "jaccl" }, []) }
      assert_match(/No RDMA device for h2 to h3/, error.message)
    end
  end

  private

  def launch(*args, input: "")
    Open3.capture3(RbConfig.ruby, "-I#{RUBY_ROOT}/lib", File.join(RUBY_ROOT, "bin", "mlx.launch"),
                   *args, stdin_data: input)
  end
end
