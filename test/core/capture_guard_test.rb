# frozen_string_literal: true

require_relative "../support/test_helper"
require File.join(RUBY_ROOT, "lib", "mlx")

class CaptureGuardTest < Minitest::Test
  M = MLX::Core

  def test_live_objects_maintain_identity_and_order
    layer = MLX::NN::Linear.new(4, 2)
    inputs = [layer]
    table = {"layer" => inputs, "flag" => false}
    label = +"dense"
    watch = [layer, inputs, table, label, layer.weight, layer.state]
    guard = M.capture_guard(watch)
    assert guard.unchanged?
    GC.start
    GC.compact if GC.respond_to?(:compact)
    assert guard.unchanged?
    inputs[0] = layer.dup
    refute guard.unchanged?
    inputs[0] = layer
    assert guard.unchanged?
    val = table.delete("layer")
    table["layer"] = val
    refute guard.unchanged?
    guard = M.capture_guard(watch)
    label << "%"
    refute guard.unchanged?
    guard = M.capture_guard(watch)
    layer.eval
    refute guard.unchanged?
    guard = M.capture_guard(watch)
    layer.weight = M.ones_like(layer.weight)
    refute guard.unchanged?
    guard = M.capture_guard([layer])
    layer.instance_variable_set(:@extra, 1)
    refute guard.unchanged?
    guard = M.capture_guard([layer])
    layer.define_singleton_method(:call) { |x| x }
    refute guard.unchanged?
    assert_nil M.capture_guard([layer])
  end

  def test_shallow_snapshot_does_not_read_nested_state
    child = [1]
    parent = [child]
    guard = M.capture_guard([parent])
    nested = M.capture_guard([parent, child])
    child.clear
    assert guard.unchanged?
    refute nested.unchanged?
    assert_nil M.capture_guard([1])
    assert_raises(TypeError) { M.capture_guard(nil) }
  end

  def test_tensor_handle_changes_and_traces
    x = M.ones([2, 2])
    guard = M.capture_guard([x])
    assert guard.unchanged?
    M.eval(x)
    assert guard.unchanged?
    x[0, 0] = 2.0
    refute guard.unchanged?
    assert_equal 2.0, x[0, 0].item
    checks = []
    M.grad(->(v) { checks << M.capture_guard([v]); M.sum(v) }).call(x)
    assert_equal [nil], checks
    x.define_singleton_method(:extra) { 1 }
    assert_nil M.capture_guard([x])
  end
end

