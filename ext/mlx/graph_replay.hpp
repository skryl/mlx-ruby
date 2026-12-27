#pragma once

#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeinfo>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "mlx/array.h"
#include "mlx/compile.h"
#include "mlx/primitives.h"
#include "mlx/ops.h"
#include "mlx/stream.h"

namespace mlx_ruby {

// Fixed-shape graph replay preserves eager MLX primitives by default. A
// caller can opt into MLX fusion without changing global compiler settings.
// Each invocation makes fresh nodes.
class GraphReplay {
  using Array = mlx::core::array;
  using Arrays = std::vector<Array>;
  using Function = std::function<Arrays(const Arrays&)>;
  using Stream = mlx::core::Stream;

  struct Spec {
    mlx::core::Shape shape;
    mlx::core::Dtype dtype;
  };

  struct Step {
    std::shared_ptr<mlx::core::Primitive> primitive;
    std::vector<size_t> inputs;
    std::vector<Spec> outputs;
    std::optional<Array> constant;
  };

  // Only replay stateless built-ins. Ruby transforms, custom kernels,
  // random state, I/O and collectives must stay out of the cache.
  static bool supported(std::string_view name) {
    static const std::unordered_set<std::string_view> names{
        "ApplyRMSNorm", "ApplyRotary", "DenseProjection16", "PackedAffine4",
        "Abs", "Add", "AddMM", "And", "Arange", "ArgPartition", "ArgReduce",
        "ArgSort", "AsStrided", "AsType", "BitwiseAnd", "BitwiseInvert",
        "BitwiseOr", "BitwiseXor", "BlockMaskedMM", "Broadcast", "BroadcastAxes",
        "Ceil", "Concatenate", "Contiguous", "Convolution", "Copy", "Cos",
        "CumSum", "Divide", "DivMod", "DynamicSlice", "DynamicSliceUpdate",
        "Equal", "Erf", "ErfInv", "Exp", "ExpandDims", "Expm1", "Flatten", "Floor",
        "FloorDivide", "FromFP8", "Full", "Gather", "GatherAxis", "GatherMM",
        "GatherQMM", "GatherQQMM", "GatedDeltaUpdate", "Greater", "GreaterEqual",
        "GroupedMM", "Hadamard", "LayerNorm", "LeftShift", "Less", "LessEqual",
        "Log", "Log1p", "Log2", "LogAddExp", "LogicalAnd", "LogicalNot",
        "LogicalOr", "LogSumExp", "Matmul", "Max", "Maximum", "Min", "Minimum",
        "Multiply", "NaNEqual", "Negative", "NotEqual", "NumberOfElements", "Or",
        "Pad", "Partition", "Power", "Prod", "QQMatmul", "Quantize",
        "QuantizedMatmul", "RMSNorm", "Remainder", "Reshape", "RightShift",
        "RoPE", "Round", "Rsqrt", "ScaledDotProductAttention", "Scatter",
        "ScatterAxis", "SegmentedMM", "Select", "Sigmoid", "Sign", "Sin",
        "Slice", "SliceUpdate", "Softmax", "Sort", "Split", "Sqrt", "Square",
        "Squeeze", "StopGradient", "Subtract", "Sum", "Tan", "Tanh", "ToFP8",
        "Transpose", "Unflatten"};
    return names.contains(name);
  }

  struct Plan {
    Stream stream;
    std::vector<Spec> signature;
    std::vector<Step> steps;
    std::vector<size_t> returns;
    size_t count = 0;

    bool matches(Stream s, const Arrays& inputs) const {
      if (stream != s || inputs.size() != signature.size()) {
        return false;
      }
      for (size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].dtype() != signature[i].dtype ||
            inputs[i].shape() != signature[i].shape) {
          return false;
        }
      }
      return true;
    }

    // Flatten the DAG once, so replay needs only integer slots. Never hold
    // tracing placeholders, example inputs or input-dependent subgraphs.
    Plan(Stream s, const Arrays& original, const Arrays& traced, const Arrays& outputs,
         bool fused = false)
        : stream(s) {
      std::unordered_map<uintptr_t, size_t> slots;
      std::unordered_set<uintptr_t> uncaptured;
      for (const auto& in : original) {
        uncaptured.insert(in.id());
      }
      for (const auto& in : traced) {
        signature.push_back({in.shape(), in.dtype()});
        slots.emplace(in.id(), count++);
      }

      // Retain just the constant roots consumed by dynamic steps. This
      // lets MLX compute masks and other fixed subgraphs once, lazily, and
      // release their internal nodes after evaluation.
      std::unordered_set<uintptr_t> constants;
      auto slot_for = [&](const Array& value) {
        auto [it, added] = slots.try_emplace(value.id(), count);
        if (added) {
          steps.emplace_back().constant = value;
          ++count;
        }
        return it->second;
      };
      for (const auto& out : outputs) {
        std::vector<std::pair<const Array*, size_t>> stack{{&out, 0}};
        while (!stack.empty()) {
          auto& [node, next] = stack.back();
          if (slots.contains(node->id()) || constants.contains(node->id())) {
            stack.pop_back();
            continue;
          }
          if (uncaptured.contains(node->id())) {
            throw std::invalid_argument("[compile_graph] Captured an input through a closure");
          }
          if (next < node->inputs().size()) {
            const auto* child = &node->inputs()[next++];
            stack.emplace_back(child, 0);
            continue;
          }

          if (node->has_primitive() &&
              !(fused && typeid(node->primitive()) == typeid(mlx::core::Compiled)) &&
              !supported(node->primitive().name())) {
            throw std::invalid_argument(
                std::string("[compile_graph] Unsupported primitive ") + node->primitive().name());
          }
          if (!node->has_primitive() && node->is_tracer()) {
            throw std::invalid_argument("[compile_graph] Unbound tracer");
          }

          const auto& args = node->inputs();
          if (std::all_of(args.begin(), args.end(), [&](const auto& value) {
                return constants.contains(value.id());
              })) {
            constants.insert(node->id());
            for (const auto& sibling : node->siblings()) {
              constants.insert(sibling.id());
            }
          } else {
            Step step;
            step.primitive = node->primitive_ptr();
            for (const auto& input : args) {
              step.inputs.push_back(slot_for(input));
            }
            for (const auto& sibling : node->outputs()) {
              step.outputs.push_back({sibling.shape(), sibling.dtype()});
              slots.emplace(sibling.id(), count++);
            }
            steps.push_back(std::move(step));
          }
          stack.pop_back();
        }
        returns.push_back(slot_for(out));
      }
    }

    Arrays run(const Arrays& inputs) const {
      Arrays values;
      // Input slots already have an owning vector for the entire call.
      // Only store intermediate values and constants here.
      values.reserve(count - inputs.size());
      auto read = [&](size_t slot) -> const Array& {
        return slot < inputs.size() ? inputs[slot] : values[slot - inputs.size()];
      };
      for (const auto& op : steps) {
        if (op.constant) {
          values.push_back(*op.constant);
          continue;
        }
        Arrays args;
        args.reserve(op.inputs.size());
        for (auto i : op.inputs) {
          args.push_back(read(i));
        }
        if (op.outputs.size() == 1) {
          const auto& out = op.outputs[0];
          values.emplace_back(out.shape, out.dtype, op.primitive, std::move(args));
        } else {
          std::vector<mlx::core::Shape> shapes;
          std::vector<mlx::core::Dtype> types;
          for (const auto& out : op.outputs) {
            shapes.push_back(out.shape);
            types.push_back(out.dtype);
          }
          for (auto& value : Array::make_arrays(std::move(shapes), types, op.primitive, args)) {
            values.push_back(std::move(value));
          }
        }
      }
      Arrays result;
      result.reserve(returns.size());
      for (auto i : returns) {
        result.push_back(read(i));
      }
      return result;
    }
  };

 public:
  explicit GraphReplay(Function fn, bool fuse = false)
      : fn_(std::move(fn)), fuse_(fuse) {}

  static bool recording() { return recording_; }

  Arrays operator()(const Arrays& inputs, bool enabled, unsigned long generation) {
    namespace mx = mlx::core;
    if (!enabled || recording_ || inputs.empty() ||
        std::any_of(inputs.begin(), inputs.end(), [](const auto& x) { return x.is_tracer(); })) {
      return fn_(inputs);
    }

    const auto stream = mx::default_stream(mx::default_device());
    if (plan_ && generation == generation_ && plan_->matches(stream, inputs)) {
      return plan_->run(inputs);
    }

    std::shared_ptr<const Plan> recorded;
    if (fuse_ || stream.device == mx::Device::cpu) {
      // Use fresh, lazy copies as input markers. This preserves CPU-only
      // eager primitives such as ApplyRotary, which skip tracing inputs.
      Arrays markers;
      markers.reserve(inputs.size());
      for (const auto& input : inputs) {
        markers.push_back(mx::copy(input, stream));
      }
      Arrays outputs;
      if (fuse_) {
        // Validate the original operations and captured dependencies before
        // simplification or fusion can hide them. Use a temporary compiler
        // so its signature cache never grows with this callable's history.
        auto optimize = mx::compile([&](const Arrays& placeholders) {
          auto result = record(placeholders);
          Plan checked(stream, inputs, placeholders, result);
          return result;
        });
        outputs = optimize(markers);
      } else {
        outputs = record(markers);
      }
      for (const auto& marker : markers) {
        if (marker.status() != Array::Status::unscheduled) {
          throw std::invalid_argument("[compile_graph] Cannot evaluate an input while recording");
        }
      }
      recorded = std::make_shared<Plan>(stream, inputs, markers, outputs, fuse_);
    } else {
      // Ask MLX to run the callable on its own tracing placeholders. Return
      // only an identity to the compiler, so there is no kernel to generate.
      auto trace = mx::compile([&](const Arrays& placeholders) {
        auto outputs = record(placeholders);
        if (!placeholders.front().is_tracer()) {
          return outputs; // MLX compilation disabled or unavailable
        }
        recorded = std::make_shared<Plan>(stream, inputs, placeholders, outputs);
        return Arrays{placeholders.front()};
      });
      auto result = trace(inputs);
      if (!recorded) {
        return result;
      }
    }
    generation_ = generation;
    plan_ = std::move(recorded);
    return plan_->run(inputs);
  }

 private:
  Arrays record(const Arrays& args) {
    struct Recording {
      Recording() { recording_ = true; }
      ~Recording() { recording_ = false; }
    } during;
    return fn_(args);
  }

  inline static thread_local bool recording_ = false;
  unsigned long generation_ = 0;
  Function fn_;
  bool fuse_;
  std::shared_ptr<const Plan> plan_;
};

} // namespace mlx_ruby
