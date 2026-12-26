# frozen_string_literal: true

require "socket"
require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class FullyShardedTest < Minitest::Test
  WORKER = <<~'RUBY'
    require "mlx"
    require "json"
    mx = MLX::Core
    nn = MLX::NN
    group = mx.init(strict: true, backend: "ring")
    layer = nn::Linear.new(2, 4)
    layer.weight = mx.arange(8, mx.float32).reshape(4, 2)
    layer.bias = mx.arange(4, mx.float32)
    sharded = nn.fully_shard(layer, group: group)
    raise "expected a sharded module" unless sharded.is_a?(nn::FullyShardedModule)
    raise "double wrapping" unless nn.fully_shard(sharded, group: group).equal?(sharded)
    input = mx.array([[1.0, 2.0]])
    output = sharded.call(input).to_a
    loss, grads = nn.value_and_grad(sharded, ->(x) { sharded.call(x).sum }).call(input)
    gradients = MLX::Utils.tree_flatten(grads).to_h.transform_values(&:to_a)
    averaged = nn.average_gradients([mx.array([group.rank + 1.0])], group: group)
    clipped, norm = nn.clip_grad_norm_sharded([mx.array([group.rank + 3.0])], 2.0, group: group)
    puts JSON.generate(output: output, loss: loss.item, gradients: gradients, shard: layer.weight.to_a,
                       average: averaged.first.item, clipped: clipped.first.item, norm: norm.item)
  RUBY

  def self.current_test_timeout_seconds
    45
  end

  def test_two_local_ranks_gather_and_restore_parameters_and_average_gradients
    skip "MLX ring backend unavailable" unless MLX::Core.distributed_is_available("ring")

    Dir.mktmpdir do |dir|
      hostfile = File.join(dir, "hosts.json")
      File.write(hostfile, JSON.generate(loopback_hosts))
      workers = []
      begin
        2.times do |rank|
          env = { "MLX_HOSTFILE" => hostfile, "MLX_RANK" => rank.to_s, "MLX_DEFAULT_DEVICE" => "cpu",
                  "MLX_RING_SOURCE_IPS" => nil }
          workers << Open3.popen2e(env, RbConfig.ruby, "-I#{RUBY_ROOT}/lib", "-e", WORKER)
        end
        workers.each_with_index do |(_input, output, waiter), rank|
          log = output.read
          assert waiter.value.success?, "rank #{rank} failed\n#{log}"
          result = JSON.parse(log.lines.last)
          assert_equal [[2, 9, 16, 23]], result["output"]
          assert_equal 50, result["loss"]
          assert_equal [[1, 2], [1, 2]], result.dig("gradients", "module.weight")
          assert_equal [1, 1], result.dig("gradients", "module.bias")
          assert_equal (0..3).map { |i| 4 * rank + i }.each_slice(2).to_a, result["shard"]
          assert_in_delta 1.5, result["average"], 1e-6
          assert_in_delta 5.0, result["norm"], 1e-6
          assert_in_delta [1.2, 1.6][rank], result["clipped"], 1e-6
        end
      ensure
        workers.each do |input, output, waiter|
          input.close
          output.close
          Process.kill("KILL", waiter.pid) if waiter.alive?
          waiter.join
        end
      end
    end
  end

  private

  def loopback_hosts
    sockets = []
    2.times { sockets << TCPServer.new("127.0.0.1", 0) }
    sockets.map { |server| ["127.0.0.1:#{server.addr[1]}"] }
  ensure
    sockets.each(&:close)
  end
end
