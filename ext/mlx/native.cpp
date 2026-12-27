#include <ruby.h>
#include <ruby/debug.h>
#include <ruby/encoding.h>
#include <ruby/io/buffer.h>
#include <ruby/thread.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <mlx_ruby/array.hpp>
#include <nlohmann/json.hpp>

#include "../mlx-onnx/native.hpp"
#include "dlpack.hpp"
#include "mlx/array.h"
#include "mlx/backend/cuda/cuda.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/compile.h"
#include "mlx/config.h"
#include "mlx/device.h"
#include "mlx/distributed/distributed.h"
#include "mlx/distributed/ops.h"
#include "mlx/dtype.h"
#include "mlx/einsum.h"
#include "mlx/export.h"
#include "mlx/fast.h"
#include "mlx/fft.h"
#include "mlx/graph_utils.h"
#include "mlx/io.h"
#include "mlx/linalg.h"
#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/random.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"
#include "mlx/utils.h"
#include "mlx/version.h"
#include "cpu_rotary.hpp"
#include "cpu_rms_norm.hpp"
#if defined(__linux__) && defined(__x86_64__)
#include "cpu_affine4.hpp"
#include "cpu_projection16.hpp"
#endif
#include "graph_replay.hpp"

namespace mx = mlx::core;
namespace mxfft = mlx::core::fft;
namespace mxfast = mlx::core::fast;
namespace mxlinalg = mlx::core::linalg;
namespace mxmetal = mlx::core::metal;
namespace mxdist = mlx::core::distributed;
using OrderedJson = nlohmann::ordered_json;

static VALUE mMLX;
static VALUE mNative;
static VALUE mCore;
static VALUE cDtype;
static VALUE cArray;
static VALUE cDevice;
static VALUE cStream;
static VALUE cThreadLocalStream;
static VALUE cFunction;
static VALUE cFunctionExporter;
static VALUE cGroup;
static VALUE cKernel;

struct DtypeWrapper {
  mx::Dtype dtype;

  DtypeWrapper() : dtype(mx::bool_) {}
};

struct DeviceWrapper {
  mx::Device device;

  DeviceWrapper() : device(mx::Device::cpu, 0) {}
};

struct ArrayWrapper {
  mx::array array;
  ssize_t accounted_bytes = 0;

  ArrayWrapper() : array(0.0f) {}
  explicit ArrayWrapper(mx::array value) : array(std::move(value)) {}
  ArrayWrapper(const ArrayWrapper&) = delete;
  ArrayWrapper& operator=(const ArrayWrapper&) = delete;

  // Use Ruby's allocator for the wrapper. Ruby considers pressure from
  // external allocations when it next allocates memory of its own.
  static void* operator new(size_t size) { return ruby_xmalloc(size); }
  static void operator delete(void* ptr) noexcept { ruby_xfree(ptr); }

  void reset_usage() {
    if (accounted_bytes) {
      rb_gc_adjust_memory_usage(-std::exchange(accounted_bytes, 0));
    }
  }
  ~ArrayWrapper() { reset_usage(); }

  void replace(mx::array value) {
    if (accounted_bytes && array.id() != value.id()) {
      reset_usage();
    }
    array = std::move(value);
  }

  // Leave small tensors to Ruby's normal object-count heuristics.
  static constexpr size_t memory_threshold = 1 << 20;

  // A single Ruby object can hold a large MLX buffer. Account only for
  // materialized, uniquely owned data. The same buffer may be accessible
  // through several views or be much smaller than its broadcast shape.
  void account_memory() {
    if (accounted_bytes || !array.is_donatable() ||
        array.status() == mx::array::Status::unscheduled || array.is_tracer()) {
      return;
    }
    const size_t size = array.data_size() * array.itemsize();
    if (size >= memory_threshold && size <= std::numeric_limits<ssize_t>::max()) {
      accounted_bytes = static_cast<ssize_t>(size);
      rb_gc_adjust_memory_usage(accounted_bytes);
    }
  }
};

struct StreamWrapper {
  mx::Stream stream;

  StreamWrapper() : stream(0, mx::Device(mx::Device::cpu, 0)) {}
};

struct GroupWrapper {
  std::optional<mxdist::Group> group;
  bool native_sum_scatter = false;
};

struct FunctionWrapper {
  std::function<std::vector<mx::array>(const std::vector<mx::array>&)> vector_fn;
  std::function<std::vector<mx::array>(const mx::Args&, const mx::Kwargs&)> args_kwargs_fn;
  std::function<std::pair<std::vector<mx::array>, std::vector<mx::array>>(
      const std::vector<mx::array>&)>
      value_grad_fn;
  bool accepts_args_kwargs;
  bool returns_value_and_grad;
  bool always_array_output;
  bool release_gvl;
  VALUE refs;

  FunctionWrapper()
      : accepts_args_kwargs(false),
        returns_value_and_grad(false),
        always_array_output(false),
        release_gvl(false),
        refs(Qnil) {}
};

struct FunctionExporterWrapper {
  std::optional<mx::FunctionExporter> exporter;
  VALUE refs;

  FunctionExporterWrapper() : refs(Qnil) {}
};

struct KernelWrapper {
  mxfast::CustomKernelFunction kernel;
  VALUE refs;
};

static void dtype_free(void* ptr) {
  delete static_cast<DtypeWrapper*>(ptr);
}

static size_t dtype_memsize(const void*) {
  return sizeof(DtypeWrapper);
}

static const rb_data_type_t dtype_data_type = {
    "MLX::Core::Dtype",
    {nullptr, dtype_free, dtype_memsize, nullptr, nullptr},
    nullptr,
    nullptr,
    RUBY_TYPED_FREE_IMMEDIATELY,
};

static void array_free(void* ptr) {
  delete static_cast<ArrayWrapper*>(ptr);
}

static size_t array_memsize(const void* ptr) {
  return ptr ? sizeof(ArrayWrapper) + static_cast<const ArrayWrapper*>(ptr)->accounted_bytes : 0;
}

static const rb_data_type_t array_data_type = {
    "MLX::Core::Array",
    {nullptr, array_free, array_memsize, nullptr, nullptr},
    nullptr,
    nullptr,
    RUBY_TYPED_FREE_IMMEDIATELY,
};

static void device_free(void* ptr) {
  delete static_cast<DeviceWrapper*>(ptr);
}

static size_t device_memsize(const void*) {
  return sizeof(DeviceWrapper);
}

static const rb_data_type_t device_data_type = {
    "MLX::Core::Device",
    {nullptr, device_free, device_memsize, nullptr, nullptr},
    nullptr,
    nullptr,
    RUBY_TYPED_FREE_IMMEDIATELY,
};

static void stream_free(void* ptr) {
  delete static_cast<StreamWrapper*>(ptr);
}

static size_t stream_memsize(const void*) {
  return sizeof(StreamWrapper);
}

static const rb_data_type_t stream_data_type = {
    "MLX::Core::Stream",
    {nullptr, stream_free, stream_memsize, nullptr, nullptr},
    nullptr,
    nullptr,
    RUBY_TYPED_FREE_IMMEDIATELY,
};

static void group_free(void* ptr) {
  delete static_cast<GroupWrapper*>(ptr);
}

static size_t group_memsize(const void*) {
  return sizeof(GroupWrapper);
}

static const rb_data_type_t group_data_type = {
    "MLX::Core::Group",
    {nullptr, group_free, group_memsize, nullptr, nullptr},
    nullptr,
    nullptr,
    RUBY_TYPED_FREE_IMMEDIATELY,
};

// Native closures keep the callable's VALUE until the next trace. Marking
// just the container keeps its entries alive but lets GC.compact move them
// without updating those C++ captures. Pin each direct reference as well.
static void mark_function_refs(VALUE refs) {
  rb_gc_mark(refs);
  if (RB_TYPE_P(refs, T_ARRAY)) {
    for (long i = 0; i < RARRAY_LEN(refs); ++i) {
      rb_gc_mark(RARRAY_AREF(refs, i));
    }
  }
}

static void function_mark(void* ptr) {
  auto* wrapper = static_cast<FunctionWrapper*>(ptr);
  if (wrapper != nullptr) {
    mark_function_refs(wrapper->refs);
  }
}

static void function_free(void* ptr) {
  delete static_cast<FunctionWrapper*>(ptr);
}

static size_t function_memsize(const void*) {
  return sizeof(FunctionWrapper);
}

static const rb_data_type_t function_data_type = {
    "MLX::Core::Function",
    {function_mark, function_free, function_memsize, nullptr, nullptr},
    nullptr,
    nullptr,
    RUBY_TYPED_FREE_IMMEDIATELY,
};

static void function_exporter_mark(void* ptr) {
  auto* wrapper = static_cast<FunctionExporterWrapper*>(ptr);
  if (wrapper != nullptr) {
    mark_function_refs(wrapper->refs);
  }
}

static void function_exporter_free(void* ptr) {
  delete static_cast<FunctionExporterWrapper*>(ptr);
}

static size_t function_exporter_memsize(const void*) {
  return sizeof(FunctionExporterWrapper);
}

static const rb_data_type_t function_exporter_data_type = {
    "MLX::Core::FunctionExporter",
    {function_exporter_mark, function_exporter_free, function_exporter_memsize, nullptr, nullptr},
    nullptr,
    nullptr,
    RUBY_TYPED_FREE_IMMEDIATELY,
};

static void kernel_mark(void* ptr) {
  auto* wrapper = static_cast<KernelWrapper*>(ptr);
  if (wrapper != nullptr) {
    rb_gc_mark(wrapper->refs);
  }
}

static void kernel_free(void* ptr) {
  delete static_cast<KernelWrapper*>(ptr);
}

static size_t kernel_memsize(const void*) {
  return sizeof(KernelWrapper);
}

static const rb_data_type_t kernel_data_type = {
    "MLX::Core::Kernel",
    {kernel_mark, kernel_free, kernel_memsize, nullptr, nullptr},
    nullptr,
    nullptr,
    RUBY_TYPED_FREE_IMMEDIATELY,
};

// Forward declarations for helpers with mutually dependent ordering.
static VALUE array_wrap(mx::array array);
static mx::array array_unwrap(VALUE object);
static std::unordered_map<std::string, mx::array> array_map_from_ruby_hash(VALUE value);

static void raise_std_exception(const std::exception& error) {
  rb_raise(rb_eRuntimeError, "%s", error.what());
}

struct SymbolIdCache {
  ID call;
  ID cpu;
  ID gpu;
  ID bool_;
  ID uint8;
  ID uint16;
  ID uint32;
  ID uint64;
  ID int8;
  ID int16;
  ID int32;
  ID int64;
  ID float16;
  ID float32;
  ID float64;
  ID bfloat16;
  ID complex64;
  ID complexfloating;
  ID floating;
  ID inexact;
  ID signedinteger;
  ID unsignedinteger;
  ID integer;
  ID number;
  ID generic;
};

static const SymbolIdCache& symbol_ids() {
  static const SymbolIdCache cache = {
      rb_intern("call"),
      rb_intern("cpu"),
      rb_intern("gpu"),
      rb_intern("bool_"),
      rb_intern("uint8"),
      rb_intern("uint16"),
      rb_intern("uint32"),
      rb_intern("uint64"),
      rb_intern("int8"),
      rb_intern("int16"),
      rb_intern("int32"),
      rb_intern("int64"),
      rb_intern("float16"),
      rb_intern("float32"),
      rb_intern("float64"),
      rb_intern("bfloat16"),
      rb_intern("complex64"),
      rb_intern("complexfloating"),
      rb_intern("floating"),
      rb_intern("inexact"),
      rb_intern("signedinteger"),
      rb_intern("unsignedinteger"),
      rb_intern("integer"),
      rb_intern("number"),
      rb_intern("generic"),
  };
  return cache;
}

static VALUE id_to_symbol(ID id) {
  return ID2SYM(id);
}

static ID cached_intern_id(const char* name) {
  return rb_intern(name);
}

static mx::Device::DeviceType device_type_from_value(VALUE value) {
  const auto& ids = symbol_ids();
  VALUE symbol = value;
  if (RB_TYPE_P(value, T_STRING)) {
    symbol = rb_str_intern(value);
  }

  if (SYMBOL_P(symbol)) {
    const ID sid = SYM2ID(symbol);
    if (sid == ids.cpu) {
      return mx::Device::cpu;
    }
    if (sid == ids.gpu) {
      return mx::Device::gpu;
    }
  }

  rb_raise(rb_eArgError, "device type must be :cpu or :gpu");
  return mx::Device::cpu;
}

static VALUE device_type_to_symbol(mx::Device::DeviceType type) {
  const auto& ids = symbol_ids();
  switch (type) {
    case mx::Device::cpu:
      return id_to_symbol(ids.cpu);
    case mx::Device::gpu:
      return id_to_symbol(ids.gpu);
    default:
      rb_raise(rb_eRuntimeError, "unknown MLX device type");
      return Qnil;
  }
}

static mx::Dtype dtype_from_symbol(VALUE symbol) {
  const auto& ids = symbol_ids();
  if (!SYMBOL_P(symbol)) {
    rb_raise(rb_eArgError, "unsupported dtype symbol");
  }

  const ID sid = SYM2ID(symbol);
  if (sid == ids.bool_) return mx::bool_;
  if (sid == ids.uint8) return mx::uint8;
  if (sid == ids.uint16) return mx::uint16;
  if (sid == ids.uint32) return mx::uint32;
  if (sid == ids.uint64) return mx::uint64;
  if (sid == ids.int8) return mx::int8;
  if (sid == ids.int16) return mx::int16;
  if (sid == ids.int32) return mx::int32;
  if (sid == ids.int64) return mx::int64;
  if (sid == ids.float16) return mx::float16;
  if (sid == ids.float32) return mx::float32;
  if (sid == ids.float64) return mx::float64;
  if (sid == ids.bfloat16) return mx::bfloat16;
  if (sid == ids.complex64) return mx::complex64;

  rb_raise(rb_eArgError, "unsupported dtype symbol");
  return mx::bool_;
}

static bool symbol_is_dtype(VALUE symbol) {
  if (!SYMBOL_P(symbol)) {
    return false;
  }

  const auto& ids = symbol_ids();
  const ID sid = SYM2ID(symbol);
  return sid == ids.bool_ || sid == ids.uint8 || sid == ids.uint16 || sid == ids.uint32 ||
      sid == ids.uint64 || sid == ids.int8 || sid == ids.int16 || sid == ids.int32 ||
      sid == ids.int64 || sid == ids.float16 || sid == ids.float32 || sid == ids.float64 ||
      sid == ids.bfloat16 || sid == ids.complex64;
}

static bool value_looks_like_dtype(VALUE value) {
  if (rb_obj_is_kind_of(value, cDtype)) {
    return true;
  }
  VALUE symbol = value;
  if (RB_TYPE_P(value, T_STRING)) {
    symbol = rb_str_intern(value);
  }
  return symbol_is_dtype(symbol);
}

static VALUE dtype_to_symbol(const mx::Dtype& dtype) {
  const auto& ids = symbol_ids();
  switch (dtype.val()) {
    case mx::Dtype::Val::bool_:
      return id_to_symbol(ids.bool_);
    case mx::Dtype::Val::uint8:
      return id_to_symbol(ids.uint8);
    case mx::Dtype::Val::uint16:
      return id_to_symbol(ids.uint16);
    case mx::Dtype::Val::uint32:
      return id_to_symbol(ids.uint32);
    case mx::Dtype::Val::uint64:
      return id_to_symbol(ids.uint64);
    case mx::Dtype::Val::int8:
      return id_to_symbol(ids.int8);
    case mx::Dtype::Val::int16:
      return id_to_symbol(ids.int16);
    case mx::Dtype::Val::int32:
      return id_to_symbol(ids.int32);
    case mx::Dtype::Val::int64:
      return id_to_symbol(ids.int64);
    case mx::Dtype::Val::float16:
      return id_to_symbol(ids.float16);
    case mx::Dtype::Val::float32:
      return id_to_symbol(ids.float32);
    case mx::Dtype::Val::float64:
      return id_to_symbol(ids.float64);
    case mx::Dtype::Val::bfloat16:
      return id_to_symbol(ids.bfloat16);
    case mx::Dtype::Val::complex64:
      return id_to_symbol(ids.complex64);
    default:
      rb_raise(rb_eRuntimeError, "unknown MLX dtype value");
      return Qnil;
  }
}

static mx::Dtype::Category category_from_symbol(VALUE symbol) {
  const auto& ids = symbol_ids();
  if (!SYMBOL_P(symbol)) {
    rb_raise(rb_eArgError, "unsupported dtype category symbol");
  }

  const ID sid = SYM2ID(symbol);
  if (sid == ids.complexfloating) return mx::complexfloating;
  if (sid == ids.floating) return mx::floating;
  if (sid == ids.inexact) return mx::inexact;
  if (sid == ids.signedinteger) return mx::signedinteger;
  if (sid == ids.unsignedinteger) return mx::unsignedinteger;
  if (sid == ids.integer) return mx::integer;
  if (sid == ids.number) return mx::number;
  if (sid == ids.generic) return mx::generic;

  rb_raise(rb_eArgError, "unsupported dtype category symbol");
  return mx::generic;
}

static VALUE category_to_symbol(mx::Dtype::Category category) {
  const auto& ids = symbol_ids();
  switch (category) {
    case mx::Dtype::Category::complexfloating:
      return id_to_symbol(ids.complexfloating);
    case mx::Dtype::Category::floating:
      return id_to_symbol(ids.floating);
    case mx::Dtype::Category::inexact:
      return id_to_symbol(ids.inexact);
    case mx::Dtype::Category::signedinteger:
      return id_to_symbol(ids.signedinteger);
    case mx::Dtype::Category::unsignedinteger:
      return id_to_symbol(ids.unsignedinteger);
    case mx::Dtype::Category::integer:
      return id_to_symbol(ids.integer);
    case mx::Dtype::Category::number:
      return id_to_symbol(ids.number);
    case mx::Dtype::Category::generic:
      return id_to_symbol(ids.generic);
    default:
      rb_raise(rb_eRuntimeError, "unknown MLX dtype category");
      return Qnil;
  }
}

static VALUE dtype_wrap(const mx::Dtype& dtype) {
  auto* wrapper = new DtypeWrapper();
  wrapper->dtype = dtype;
  return TypedData_Wrap_Struct(cDtype, &dtype_data_type, wrapper);
}

static mx::Dtype dtype_unwrap(VALUE object) {
  if (!rb_obj_is_kind_of(object, cDtype)) {
    rb_raise(rb_eTypeError, "expected MLX::Core::Dtype");
  }

  DtypeWrapper* wrapper = nullptr;
  TypedData_Get_Struct(object, DtypeWrapper, &dtype_data_type, wrapper);
  return wrapper->dtype;
}

static std::optional<mx::Dtype> optional_dtype_from_value(VALUE value) {
  if (NIL_P(value)) {
    return std::nullopt;
  }
  if (rb_obj_is_kind_of(value, cDtype)) {
    return dtype_unwrap(value);
  }

  VALUE symbol = value;
  if (RB_TYPE_P(value, T_STRING)) {
    symbol = rb_str_intern(value);
  }
  if (SYMBOL_P(symbol)) {
    return dtype_from_symbol(symbol);
  }

  rb_raise(rb_eArgError, "dtype must be nil, MLX::Core::Dtype, symbol, or string");
  return std::nullopt;
}

static mx::array cast_if_needed(mx::array a, const std::optional<mx::Dtype>& dtype) {
  if (dtype.has_value() && a.dtype() != dtype.value()) {
    return mx::astype(std::move(a), dtype.value());
  }
  return a;
}

static mx::complex64_t complex_from_ruby(VALUE value) {
  return {
      static_cast<float>(NUM2DBL(rb_complex_real(value))),
      static_cast<float>(NUM2DBL(rb_complex_imag(value)))};
}

static mx::Dtype integer_dtype(VALUE value) {
  if (RB_TYPE_P(value, T_BIGNUM) && RBIGNUM_POSITIVE_P(value) &&
      NUM2ULL(value) > INT64_MAX) {
    return mx::uint64;
  }
  auto n = NUM2LL(value);
  return n < INT32_MIN || n > INT32_MAX ? mx::int64 : mx::int32;
}

static mx::array scalar_array_from_ruby(VALUE value, const std::optional<mx::Dtype>& dtype) {
  if (RB_TYPE_P(value, T_TRUE) || RB_TYPE_P(value, T_FALSE)) {
    return mx::array(value == Qtrue, dtype.value_or(mx::bool_));
  }
  if (RB_INTEGER_TYPE_P(value)) {
    auto type = dtype ? *dtype : integer_dtype(value);
    if (type == mx::uint64)
      return mx::array(static_cast<uint64_t>(NUM2ULL(value)), type);
    return mx::array(static_cast<int64_t>(NUM2LL(value)), type);
  }
  if (RB_FLOAT_TYPE_P(value))
    return mx::array(NUM2DBL(value), dtype.value_or(mx::float32));
  if (RB_TYPE_P(value, T_COMPLEX))
    return mx::array(complex_from_ruby(value), dtype.value_or(mx::complex64));
  rb_raise(rb_eTypeError, "expected boolean, integer, float, or complex value");
}

static mx::array array_from_ruby(VALUE value, const std::optional<mx::Dtype>& dtype);

static bool is_numeric_scalar(VALUE value) {
  return RB_INTEGER_TYPE_P(value) || RB_FLOAT_TYPE_P(value) ||
      RB_TYPE_P(value, T_COMPLEX) || RB_TYPE_P(value, T_TRUE) ||
      RB_TYPE_P(value, T_FALSE);
}

template <typename T>
static T scalar_value_from_ruby(VALUE value) {
  if (RB_TYPE_P(value, T_COMPLEX)) {
    if constexpr (std::is_same_v<T, mx::complex64_t>)
      return complex_from_ruby(value);
    value = rb_complex_real(value);
  }
  if constexpr (std::is_same_v<T, uint64_t>) {
    if (RB_INTEGER_TYPE_P(value))
      return NUM2ULL(value);
  }
  if (RB_INTEGER_TYPE_P(value)) {
    return static_cast<T>(NUM2LL(value));
  }
  if (RB_FLOAT_TYPE_P(value)) {
    return static_cast<T>(NUM2DBL(value));
  }
  if (RB_TYPE_P(value, T_TRUE) || RB_TYPE_P(value, T_FALSE)) {
    return static_cast<T>(value == Qtrue ? 1.0 : 0.0);
  }
  rb_raise(rb_eTypeError, "expected numeric/boolean scalar");
  return static_cast<T>(0);
}

template <typename T>
static void infer_shape_and_flatten_typed(
    VALUE value,
    size_t depth,
    mx::Shape& shape,
    std::vector<T>& flat) {
  if (RB_TYPE_P(value, T_ARRAY)) {
    const long len = RARRAY_LEN(value);
    if (shape.size() == depth) {
      shape.push_back(static_cast<mx::ShapeElem>(len));
    } else if (shape[depth] != len) {
      rb_raise(rb_eArgError, "ragged array input is not supported");
    }

    if (shape.size() > depth + 1) {
      size_t subtree_size = 1;
      for (size_t i = depth + 1; i < shape.size(); ++i) {
        subtree_size *= static_cast<size_t>(shape[i]);
      }
      flat.reserve(flat.size() + static_cast<size_t>(len) * subtree_size);
    }

    for (long i = 0; i < len; ++i) {
      infer_shape_and_flatten_typed<T>(rb_ary_entry(value, i), depth + 1, shape, flat);
    }
    return;
  }

  if (!is_numeric_scalar(value)) {
    rb_raise(rb_eTypeError, "nested arrays must contain only numeric/boolean scalars");
  }
  if (shape.size() != depth) {
    rb_raise(rb_eArgError, "inconsistent nested array depth");
  }
  flat.push_back(scalar_value_from_ruby<T>(value));
}

// A missing type means the list contains an array or array provider. Those
// inputs must stay in the graph instead of being flattened to host scalars.
static std::optional<mx::Dtype> infer_tensor_dtype(
    VALUE value,
    const std::optional<mx::Dtype>& requested) {
  if (RB_TYPE_P(value, T_ARRAY)) {
    if (ruby_stack_check())
      rb_raise(rb_eArgError, "Recursive or excessively deep array input");
    if (RARRAY_LEN(value) == 0)
      return requested.value_or(mx::float32);
    mx::Dtype type = mx::bool_;
    for (long i = 0; i < RARRAY_LEN(value); ++i) {
      auto item = infer_tensor_dtype(rb_ary_entry(value, i), requested);
      if (!item)
        return std::nullopt;
      if (!requested)
        type = mx::promote_types(type, *item);
    }
    return requested.value_or(type);
  }
  if (!is_numeric_scalar(value))
    return std::nullopt;
  if (requested)
    return requested;
  if (RB_TYPE_P(value, T_COMPLEX))
    return mx::complex64;
  if (RB_FLOAT_TYPE_P(value))
    return mx::float32;
  if (RB_INTEGER_TYPE_P(value))
    return integer_dtype(value);
  return mx::bool_;
}

template <typename T>
static mx::array build_tensor(VALUE value, mx::Dtype dtype) {
  mx::Shape shape;
  std::vector<T> data;
  infer_shape_and_flatten_typed<T>(value, 0, shape, data);
  size_t size = 1;
  for (int n : shape)
    size *= n;
  if (size != data.size())
    rb_raise(rb_eArgError, "inconsistent nested array depth");
  return mx::array(data.begin(), shape, dtype);
}

static mx::array tensor_array_from_ruby(
    VALUE value,
    const std::optional<mx::Dtype>& dtype) {
  auto inferred = infer_tensor_dtype(value, dtype);
  if (!inferred) {
    std::vector<mx::array> arrays;
    arrays.reserve(RARRAY_LEN(value));
    for (long i = 0; i < RARRAY_LEN(value); ++i) {
      auto a = array_from_ruby(rb_ary_entry(value, i), dtype);
      if (!arrays.empty() && arrays.front().shape() != a.shape())
        throw std::invalid_argument("Cannot stack arrays of different shapes");
      arrays.push_back(std::move(a));
    }
    return mx::stack(arrays, 0);
  }
  auto type = *inferred;
  if (type == mx::complex64)
    return build_tensor<mx::complex64_t>(value, type);
  if (type == mx::uint64)
    return build_tensor<uint64_t>(value, type);
  if (type == mx::int64)
    return build_tensor<int64_t>(value, type);
  if (type == mx::float32) {
    mx::Shape shape;
    std::vector<float> data;
    infer_shape_and_flatten_typed<float>(value, 0, shape, data);
    size_t size = 1;
    for (int n : shape)
      size *= n;
    if (size != data.size())
      rb_raise(rb_eArgError, "inconsistent nested array depth");
    return mx::array(data.begin(), shape, type);
  }
  return build_tensor<double>(value, type);
}

static mx::array byte_array_from_ruby(
    VALUE value,
    const std::optional<mx::Dtype>& dtype,
    VALUE copy);

// Borrow the typed data only for immediate use under the GVL. Take an
// owning handle before calling Ruby or releasing the GVL.
static const mx::array& array_reference(VALUE object) {
  ArrayWrapper* wrapper = nullptr;
  TypedData_Get_Struct(object, ArrayWrapper, &array_data_type, wrapper);
  return wrapper->array;
}

static mx::array array_handle(VALUE object) {
  return array_reference(object);
}

static mx::array array_from_ruby(VALUE value, const std::optional<mx::Dtype>& dtype) {
  if (rb_obj_is_kind_of(value, cArray)) {
    return cast_if_needed(array_handle(value), dtype);
  }
  if (RB_TYPE_P(value, T_ARRAY)) {
    return tensor_array_from_ruby(value, dtype);
  }
  if ((RB_TYPE_P(value, T_STRING) &&
       rb_enc_get_index(value) == rb_ascii8bit_encindex()) ||
      (RB_TYPE_P(value, T_DATA) && rb_obj_is_kind_of(value, rb_cIOBuffer))) {
    return byte_array_from_ruby(value, dtype, Qnil);
  }
  if (!is_numeric_scalar(value)) {
    for (auto id :
         {cached_intern_id("__mlx_array__"),
          cached_intern_id("__mlx__array__")}) {
      if (rb_respond_to(value, id)) {
        VALUE array = rb_funcall(value, id, 0);
        if (!rb_obj_is_kind_of(array, cArray))
          rb_raise(rb_eTypeError, "array accessor must return an MLX array");
        return array_from_ruby(array, dtype);
      }
    }
    if (rb_respond_to(value, cached_intern_id("__dlpack__"))) {
      VALUE array =
          rb_funcall(mCore, cached_intern_id("from_dlpack"), 1, value);
      return array_from_ruby(array, dtype);
    }
  }
  return scalar_array_from_ruby(value, dtype);
}

static VALUE array_wrap(mx::array array) {
  // Most wrappers come from operations on a lazy graph. Initializing them
  // with a throwaway scalar allocates an MLX buffer even for a simple view.
  auto* wrapper = new ArrayWrapper(std::move(array));
  return TypedData_Wrap_Struct(cArray, &array_data_type, wrapper);
}

static mx::array array_unwrap(VALUE object) {
  if (!rb_obj_is_kind_of(object, cArray)) {
    rb_raise(rb_eTypeError, "expected MLX::Core::Array");
  }

  return array_handle(object);
}

namespace mlx_ruby {
mx::array unwrap_array(VALUE object) {
  if (!rb_typeddata_is_kind_of(object, &array_data_type)) {
    throw std::invalid_argument("expected MLX::Core::Array");
  }
  return array_unwrap(object);
}

VALUE wrap_array(const mx::array& array) {
  return array_wrap(array);
}
} // namespace mlx_ruby

// Ruby scalars are weak operands. Array operands keep their own dtype.
// In particular, adding a Float to a half-precision tensor stays in that
// precision, while a Float combined with an integer tensor promotes it.
static mx::array operand_from_ruby(VALUE value, mx::Dtype dtype) {
  if (!is_numeric_scalar(value) || RB_TYPE_P(value, T_COMPLEX))
    return array_from_ruby(value, std::nullopt);
  if (RB_FLOAT_TYPE_P(value) && !mx::issubdtype(dtype, mx::floating))
    dtype = mx::float32;
  if (RB_INTEGER_TYPE_P(value)) {
    // As in MLX Python, range-check an integer tensor's operands before
    // promoting the special case of a boolean tensor to int32.
    if (mx::issubdtype(dtype, mx::integer) && dtype.size() < 8) {
      const auto info = mx::iinfo(dtype);
      const auto number = NUM2LL(value);
      if (number < info.min || number > static_cast<int64_t>(info.max))
        throw std::invalid_argument("Integer operand outside dtype range");
    }
    if (dtype == mx::bool_)
      dtype = mx::int32;
  }
  return scalar_array_from_ruby(value, dtype);
}

static std::pair<mx::array, mx::array> binary_operands(VALUE a, VALUE b) {
  if (rb_obj_is_kind_of(a, cArray)) {
    auto lhs = array_handle(a);
    if (rb_obj_is_kind_of(b, cArray)) {
      return {std::move(lhs), array_handle(b)};
    }
    const auto dtype = lhs.dtype();
    return {std::move(lhs), operand_from_ruby(b, dtype)};
  }
  if (rb_obj_is_kind_of(b, cArray)) {
    auto rhs = array_handle(b);
    return {operand_from_ruby(a, rhs.dtype()), std::move(rhs)};
  }
  return {array_from_ruby(a, std::nullopt), array_from_ruby(b, std::nullopt)};
}

static mx::Shape shape_from_ruby(VALUE value, bool allow_inferred = false) {
  if (RB_INTEGER_TYPE_P(value)) {
    const int dim = NUM2INT(value);
    if (dim < 0 && !(allow_inferred && dim == -1))
      rb_raise(rb_eArgError, "shape dimensions must be non-negative");
    return mx::Shape{dim};
  }
  if (!RB_TYPE_P(value, T_ARRAY)) {
    rb_raise(rb_eTypeError, "shape must be an integer or an Array of integers");
  }

  const long len = RARRAY_LEN(value);
  mx::Shape shape;
  shape.reserve(static_cast<size_t>(len));
  for (long i = 0; i < len; ++i) {
    VALUE dim = RARRAY_AREF(value, i);
    if (!RB_INTEGER_TYPE_P(dim)) {
      rb_raise(rb_eTypeError, "shape dimensions must be integers");
    }
    const int v = NUM2INT(dim);
    if (v < 0 && !(allow_inferred && v == -1)) {
      rb_raise(rb_eArgError, "shape dimensions must be non-negative");
    }
    shape.push_back(static_cast<mx::ShapeElem>(v));
  }
  return shape;
}

template <typename Container = std::vector<int>>
static Container int_vector_from_ruby(VALUE value) {
  if (!RB_TYPE_P(value, T_ARRAY)) {
    rb_raise(rb_eTypeError, "expected Array of integers");
  }

  const long len = RARRAY_LEN(value);
  Container out;
  out.reserve(static_cast<size_t>(len));
  for (long i = 0; i < len; ++i) {
    VALUE item = RARRAY_AREF(value, i);
    if (!RB_INTEGER_TYPE_P(item)) {
      rb_raise(rb_eTypeError, "array entries must be integers");
    }
    out.push_back(NUM2INT(item));
  }
  return out;
}

static std::optional<std::vector<int>> optional_int_vector_from_value(VALUE value) {
  if (NIL_P(value)) {
    return std::nullopt;
  }
  return int_vector_from_ruby(value);
}

static std::optional<std::vector<int>> optional_axis_vector_from_value(VALUE value) {
  if (NIL_P(value)) {
    return std::nullopt;
  }
  if (RB_INTEGER_TYPE_P(value)) {
    return std::vector<int>{NUM2INT(value)};
  }
  return int_vector_from_ruby(value);
}

static std::vector<int> int_vector_from_ruby_or_scalar(
    VALUE value,
    const std::vector<int>& default_value,
    const char* name) {
  if (NIL_P(value)) {
    return default_value;
  }
  if (RB_INTEGER_TYPE_P(value)) {
    const int v = NUM2INT(value);
    return {v};
  }
  if (RB_TYPE_P(value, T_ARRAY)) {
    return int_vector_from_ruby(value);
  }
  rb_raise(rb_eTypeError, "%s must be an integer or an Array of integers", name);
  return default_value;
}

static std::pair<int, int> int_pair_from_ruby_or_scalar(
    VALUE value,
    std::pair<int, int> default_value,
    const char* name) {
  if (NIL_P(value)) {
    return default_value;
  }
  if (RB_INTEGER_TYPE_P(value)) {
    const int v = NUM2INT(value);
    return {v, v};
  }
  if (!RB_TYPE_P(value, T_ARRAY) || RARRAY_LEN(value) != 2) {
    rb_raise(rb_eTypeError, "%s must be an integer or a 2-element Array", name);
  }

  VALUE first = rb_ary_entry(value, 0);
  VALUE second = rb_ary_entry(value, 1);
  if (!RB_INTEGER_TYPE_P(first) || !RB_INTEGER_TYPE_P(second)) {
    rb_raise(rb_eTypeError, "%s entries must be integers", name);
  }
  return {NUM2INT(first), NUM2INT(second)};
}

static std::tuple<int, int, int> int_triple_from_ruby_or_scalar(
    VALUE value,
    std::tuple<int, int, int> default_value,
    const char* name) {
  if (NIL_P(value)) {
    return default_value;
  }
  if (RB_INTEGER_TYPE_P(value)) {
    const int v = NUM2INT(value);
    return {v, v, v};
  }
  if (!RB_TYPE_P(value, T_ARRAY) || RARRAY_LEN(value) != 3) {
    rb_raise(rb_eTypeError, "%s must be an integer or a 3-element Array", name);
  }

  VALUE x = rb_ary_entry(value, 0);
  VALUE y = rb_ary_entry(value, 1);
  VALUE z = rb_ary_entry(value, 2);
  if (!RB_INTEGER_TYPE_P(x) || !RB_INTEGER_TYPE_P(y) || !RB_INTEGER_TYPE_P(z)) {
    rb_raise(rb_eTypeError, "%s entries must be integers", name);
  }
  return {NUM2INT(x), NUM2INT(y), NUM2INT(z)};
}

static std::pair<std::vector<int>, std::vector<int>>
conv_general_padding_from_ruby(VALUE value) {
  if (NIL_P(value)) {
    return {{0}, {0}};
  }
  if (RB_INTEGER_TYPE_P(value)) {
    const int v = NUM2INT(value);
    return {{v}, {v}};
  }
  if (!RB_TYPE_P(value, T_ARRAY)) {
    rb_raise(
        rb_eTypeError,
        "padding must be an integer, an Array of integers, or [low, high]");
  }

  if (RARRAY_LEN(value) == 2 &&
      RB_TYPE_P(rb_ary_entry(value, 0), T_ARRAY) &&
      RB_TYPE_P(rb_ary_entry(value, 1), T_ARRAY)) {
    return {
        int_vector_from_ruby(rb_ary_entry(value, 0)),
        int_vector_from_ruby(rb_ary_entry(value, 1))};
  }

  auto symmetric = int_vector_from_ruby(value);
  return {symmetric, symmetric};
}

static mx::Strides strides_from_ruby(VALUE value) {
  if (!RB_TYPE_P(value, T_ARRAY)) {
    rb_raise(rb_eTypeError, "expected Array of integers");
  }

  const long len = RARRAY_LEN(value);
  mx::Strides out;
  out.reserve(static_cast<size_t>(len));
  for (long i = 0; i < len; ++i) {
    VALUE item = rb_ary_entry(value, i);
    if (!RB_INTEGER_TYPE_P(item)) {
      rb_raise(rb_eTypeError, "array entries must be integers");
    }
    out.push_back(NUM2LL(item));
  }
  return out;
}

static std::vector<mx::array> array_vector_from_ruby(VALUE value) {
  if (!RB_TYPE_P(value, T_ARRAY)) {
    rb_raise(rb_eTypeError, "expected Array of MLX::Core::Array values");
  }

  const long len = RARRAY_LEN(value);
  std::vector<mx::array> out;
  out.reserve(static_cast<size_t>(len));
  for (long i = 0; i < len; ++i) {
    VALUE item = rb_ary_entry(value, i);
    out.push_back(array_unwrap(item));
  }
  return out;
}

static VALUE ruby_array_of_arrays(const std::vector<mx::array>& arrays) {
  VALUE out = rb_ary_new_capa(static_cast<long>(arrays.size()));
  for (const auto& a : arrays) {
    rb_ary_push(out, array_wrap(a));
  }
  return out;
}

static std::optional<mx::array> optional_array_from_value(VALUE value) {
  if (NIL_P(value)) {
    return std::nullopt;
  }
  return array_from_ruby(value, std::nullopt);
}

static std::string string_from_ruby(VALUE value) {
  VALUE as_string = rb_obj_as_string(value);
  return std::string(StringValueCStr(as_string));
}

static std::vector<mx::array> array_sequence_from_ruby(VALUE value, bool* was_scalar) {
  if (rb_obj_is_kind_of(value, cArray)) {
    if (was_scalar != nullptr) {
      *was_scalar = true;
    }
    return {array_unwrap(value)};
  }

  if (RB_TYPE_P(value, T_ARRAY)) {
    if (was_scalar != nullptr) {
      *was_scalar = false;
    }
    return array_vector_from_ruby(value);
  }

  rb_raise(rb_eTypeError, "expected MLX::Core::Array or Array of MLX::Core::Array");
  return {};
}

static void collect_arrays_from_tree(
    VALUE value,
    std::vector<mx::array>& arrays,
    VALUE* owners = nullptr) {
  if (rb_obj_is_kind_of(value, cArray)) {
    arrays.push_back(array_handle(value));
    if (owners && arrays.back().nbytes() >= ArrayWrapper::memory_threshold) {
      // A nested container can change while eval runs without the GVL.
      // Keep the actual Ruby owners alive and visit only those on return.
      if (NIL_P(*owners)) {
        *owners = rb_ary_new();
      }
      rb_ary_push(*owners, value);
    }
    return;
  }
  // Random.state always refers to the calling thread's key, including
  // when it is nested in a tree passed to eval or get_array_buffer_size.
  if (RB_TYPE_P(value, T_OBJECT) &&
      rb_const_defined_at(mCore, cached_intern_id("RandomState")) &&
      rb_obj_is_kind_of(
          value, rb_const_get_at(mCore, cached_intern_id("RandomState")))) {
    arrays.push_back(
        array_unwrap(rb_funcall(value, cached_intern_id("first"), 0)));
    return;
  }
  // Python Module subclasses dict. Its Ruby counterpart exposes a live
  // state hash which can itself contain nested modules.
  if (RB_TYPE_P(value, T_OBJECT) &&
      rb_const_defined_at(mMLX, cached_intern_id("NN"))) {
    VALUE nn = rb_const_get_at(mMLX, cached_intern_id("NN"));
    ID module_id = cached_intern_id("Module");
    if (rb_const_defined_at(nn, module_id) &&
        rb_obj_is_kind_of(value, rb_const_get_at(nn, module_id))) {
      value = rb_funcall(value, cached_intern_id("state"), 0);
    }
  }
  // Struct and Data are Ruby's named tuple types.
  if (RB_TYPE_P(value, T_STRUCT)) {
    value = rb_funcall(value, cached_intern_id("deconstruct"), 0);
  }
  if (RB_TYPE_P(value, T_ARRAY)) {
    const long len = RARRAY_LEN(value);
    for (long i = 0; i < len; ++i) {
      collect_arrays_from_tree(rb_ary_entry(value, i), arrays, owners);
    }
    return;
  }
  if (RB_TYPE_P(value, T_HASH)) {
    VALUE keys = rb_funcall(value, cached_intern_id("keys"), 0);
    Check_Type(keys, T_ARRAY);
    const long len = RARRAY_LEN(keys);
    for (long i = 0; i < len; ++i) {
      VALUE key = rb_ary_entry(keys, i);
      VALUE hash_value = rb_hash_lookup2(value, key, Qundef);
      if (hash_value == Qundef) {
        continue;
      }
      collect_arrays_from_tree(hash_value, arrays, owners);
    }
  }
}

static void append_array_map(VALUE value, std::unordered_map<std::string, mx::array>& out) {
  if (!RB_TYPE_P(value, T_HASH)) {
    rb_raise(rb_eTypeError, "expected Hash mapping String/Symbol keys to MLX::Core::Array");
  }
  VALUE keys = rb_funcall(value, cached_intern_id("keys"), 0);
  Check_Type(keys, T_ARRAY);
  const long len = RARRAY_LEN(keys);
  out.reserve(static_cast<size_t>(len));
  for (long i = 0; i < len; ++i) {
    VALUE key = rb_ary_entry(keys, i);
    VALUE hash_value = rb_hash_lookup2(value, key, Qundef);
    if (hash_value == Qundef) {
      continue;
    }
    VALUE text = rb_obj_as_string(key);
    const char* name = StringValueCStr(text);
    auto tensor = array_unwrap(hash_value);
    out.insert_or_assign(name, std::move(tensor));
    RB_GC_GUARD(text);
  }
}

static std::unordered_map<std::string, mx::array> array_map_from_ruby_hash(VALUE value) {
  std::unordered_map<std::string, mx::array> out;
  append_array_map(value, out);
  return out;
}

static VALUE ruby_hash_of_arrays(const std::unordered_map<std::string, mx::array>& map) {
  VALUE out = rb_hash_new();
  for (const auto& [key, value] : map) {
    VALUE ruby_key = rb_utf8_str_new(key.c_str(), static_cast<long>(key.size()));
    rb_hash_aset(out, ruby_key, array_wrap(value));
  }
  return out;
}

static VALUE ruby_hash_of_strings(const std::unordered_map<std::string, std::string>& map) {
  VALUE out = rb_hash_new();
  for (const auto& [key, value] : map) {
    VALUE ruby_key = rb_utf8_str_new(key.c_str(), static_cast<long>(key.size()));
    VALUE ruby_value = rb_utf8_str_new(value.c_str(), static_cast<long>(value.size()));
    rb_hash_aset(out, ruby_key, ruby_value);
  }
  return out;
}

static std::unordered_map<std::string, std::string> string_map_from_ruby_hash(VALUE value) {
  if (NIL_P(value)) {
    return {};
  }
  if (!RB_TYPE_P(value, T_HASH)) {
    rb_raise(rb_eTypeError, "expected Hash mapping String/Symbol keys to String values");
  }
  VALUE keys = rb_funcall(value, cached_intern_id("keys"), 0);
  const long len = RARRAY_LEN(keys);
  std::unordered_map<std::string, std::string> out;
  out.reserve(static_cast<size_t>(len));
  for (long i = 0; i < len; ++i) {
    VALUE key = rb_ary_entry(keys, i);
    VALUE hash_value = rb_hash_lookup2(value, key, Qundef);
    if (hash_value == Qundef) {
      continue;
    }
    std::string ruby_key = string_from_ruby(key);
    out.insert_or_assign(ruby_key, string_from_ruby(hash_value));
  }
  return out;
}

static mx::GGUFMetaData gguf_metadata_from_ruby(VALUE value) {
  if (NIL_P(value)) {
    return std::monostate{};
  }
  if (rb_obj_is_kind_of(value, cArray)) {
    return array_unwrap(value);
  }
  if (RB_TYPE_P(value, T_STRING) || SYMBOL_P(value)) {
    return string_from_ruby(value);
  }
  if (RB_TYPE_P(value, T_ARRAY)) {
    const long len = RARRAY_LEN(value);
    std::vector<std::string> out;
    out.reserve(static_cast<size_t>(len));
    for (long i = 0; i < len; ++i) {
      out.push_back(string_from_ruby(rb_ary_entry(value, i)));
    }
    return out;
  }

  rb_raise(
      rb_eTypeError,
      "GGUF metadata values must be nil, MLX::Core::Array, String/Symbol, or Array of strings");
  return std::monostate{};
}

static std::unordered_map<std::string, mx::GGUFMetaData> gguf_meta_map_from_ruby_hash(VALUE value) {
  if (NIL_P(value)) {
    return {};
  }
  if (!RB_TYPE_P(value, T_HASH)) {
    rb_raise(rb_eTypeError, "expected Hash for GGUF metadata");
  }
  VALUE keys = rb_funcall(value, cached_intern_id("keys"), 0);
  const long len = RARRAY_LEN(keys);
  std::unordered_map<std::string, mx::GGUFMetaData> out;
  out.reserve(static_cast<size_t>(len));
  for (long i = 0; i < len; ++i) {
    VALUE key = rb_ary_entry(keys, i);
    VALUE hash_value = rb_hash_lookup2(value, key, Qundef);
    if (hash_value == Qundef) {
      continue;
    }
    std::string ruby_key = string_from_ruby(key);
    out.insert_or_assign(ruby_key, gguf_metadata_from_ruby(hash_value));
  }
  return out;
}

static VALUE gguf_metadata_to_ruby(const mx::GGUFMetaData& value) {
  if (std::holds_alternative<std::monostate>(value)) {
    return Qnil;
  }
  if (std::holds_alternative<mx::array>(value)) {
    return array_wrap(std::get<mx::array>(value));
  }
  if (std::holds_alternative<std::string>(value)) {
    const auto& s = std::get<std::string>(value);
    return rb_utf8_str_new(s.c_str(), static_cast<long>(s.size()));
  }

  const auto& strings = std::get<std::vector<std::string>>(value);
  VALUE out = rb_ary_new_capa(static_cast<long>(strings.size()));
  for (const auto& s : strings) {
    rb_ary_push(out, rb_utf8_str_new(s.c_str(), static_cast<long>(s.size())));
  }
  return out;
}

static VALUE ruby_hash_of_gguf_metadata(const std::unordered_map<std::string, mx::GGUFMetaData>& map) {
  VALUE out = rb_hash_new();
  for (const auto& [key, value] : map) {
    VALUE ruby_key = rb_utf8_str_new(key.c_str(), static_cast<long>(key.size()));
    rb_hash_aset(out, ruby_key, gguf_metadata_to_ruby(value));
  }
  return out;
}

static VALUE device_wrap(const mx::Device& device) {
  auto* wrapper = new DeviceWrapper();
  wrapper->device = device;
  return TypedData_Wrap_Struct(cDevice, &device_data_type, wrapper);
}

static mx::Device device_unwrap(VALUE object) {
  if (!rb_obj_is_kind_of(object, cDevice)) {
    rb_raise(rb_eTypeError, "expected MLX::Core::Device");
  }

  DeviceWrapper* wrapper = nullptr;
  TypedData_Get_Struct(object, DeviceWrapper, &device_data_type, wrapper);
  return wrapper->device;
}

static mx::Device device_from_object_or_type(VALUE object) {
  if (rb_obj_is_kind_of(object, cDevice)) {
    return device_unwrap(object);
  }
  return mx::Device(device_type_from_value(object), 0);
}

static VALUE stream_wrap(const mx::Stream& stream) {
  auto* wrapper = new StreamWrapper();
  wrapper->stream = stream;
  return TypedData_Wrap_Struct(cStream, &stream_data_type, wrapper);
}

static mx::Stream stream_unwrap(VALUE object) {
  if (!rb_obj_is_kind_of(object, cStream)) {
    rb_raise(rb_eTypeError, "expected MLX::Core::Stream");
  }

  StreamWrapper* wrapper = nullptr;
  TypedData_Get_Struct(object, StreamWrapper, &stream_data_type, wrapper);
  if (rb_obj_is_kind_of(object, cThreadLocalStream)) {
    return mx::stream_from_thread_local_stream(
        mx::ThreadLocalStream(wrapper->stream.index, wrapper->stream.device));
  }
  return wrapper->stream;
}

static VALUE group_wrap(const mxdist::Group& group, bool native_sum_scatter) {
  auto* wrapper = new GroupWrapper();
  wrapper->native_sum_scatter = native_sum_scatter;
  wrapper->group = group;
  return TypedData_Wrap_Struct(cGroup, &group_data_type, wrapper);
}

static mxdist::Group group_unwrap(VALUE object) {
  if (!rb_obj_is_kind_of(object, cGroup)) {
    rb_raise(rb_eTypeError, "expected MLX::Core::Group");
  }
  GroupWrapper* wrapper = nullptr;
  TypedData_Get_Struct(object, GroupWrapper, &group_data_type, wrapper);
  if (wrapper == nullptr || !wrapper->group.has_value()) {
    rb_raise(rb_eRuntimeError, "invalid MLX::Core::Group");
  }
  return wrapper->group.value();
}

static std::optional<mxdist::Group> optional_group_from_value(VALUE value) {
  if (NIL_P(value)) {
    return std::nullopt;
  }
  return group_unwrap(value);
}

static mx::StreamOrDevice stream_or_device_from_value(VALUE value) {
  if (NIL_P(value)) {
    return mx::StreamOrDevice{};
  }
  if (rb_obj_is_kind_of(value, cStream)) {
    return stream_unwrap(value);
  }
  return device_from_object_or_type(value);
}

static VALUE function_alloc(VALUE klass) {
  auto* wrapper = new FunctionWrapper();
  return TypedData_Wrap_Struct(klass, &function_data_type, wrapper);
}

// Ruby raises with a non-local jump. Protect conversions that can invoke
// user code so the C++ argument lists release earlier tensors first.
struct FunctionArgumentJump {
  int state;
};

template <typename Convert>
static void convert_function_argument(Convert convert) {
  struct Conversion {
    Convert work;
    std::exception_ptr error;
  } conversion{std::move(convert), nullptr};
  auto perform = [](VALUE ptr) -> VALUE {
    auto& call = *reinterpret_cast<Conversion*>(ptr);
    try {
      call.work();
    } catch (...) {
      call.error = std::current_exception();
    }
    return Qnil;
  };
  int state = 0;
  rb_protect(perform, reinterpret_cast<VALUE>(&conversion), &state);
  if (state) {
    throw FunctionArgumentJump{state};
  }
  if (conversion.error) {
    std::rethrow_exception(conversion.error);
  }
}

// Traversing user-defined state or deconstruct methods can raise or throw.
// Unwind the native handles before resuming the Ruby control flow.
static mx::Args arrays_from_trees(int argc, const VALUE* argv, VALUE* owners = nullptr) {
  int state;
  try {
    mx::Args arrays;
    arrays.reserve(static_cast<size_t>(argc));
    convert_function_argument([&] {
      for (int i = 0; i < argc; ++i) {
        collect_arrays_from_tree(argv[i], arrays, owners);
      }
    });
    return arrays;
  } catch (const FunctionArgumentJump& jump) {
    state = jump.state;
  }
  rb_jump_tag(state);
}

static mx::Args function_inputs(int argc, VALUE* argv) {
  mx::Args inputs;
  inputs.reserve(static_cast<size_t>(argc));
  for (int i = 0; i < argc; ++i) {
    if (rb_class_of(argv[i]) == cArray) {
      inputs.push_back(array_reference(argv[i]));
    } else {
      convert_function_argument([&] {
        inputs.push_back(array_from_ruby(argv[i], std::nullopt));
      });
    }
  }
  return inputs;
}

static VALUE function_outputs(mx::Args&& arrays, bool always_array = false) {
  // These are local return values. Transfer each MLX handle directly
  // to its Ruby wrapper, leaving borrowed arguments untouched.
  if (!always_array && arrays.size() == 1) {
    return array_wrap(std::move(arrays.front()));
  }
  VALUE out = rb_ary_new_capa(static_cast<long>(arrays.size()));
  for (auto& a : arrays) {
    rb_ary_push(out, array_wrap(std::move(a)));
  }
  return out;
}

static void rethrow_captured_exception(const std::exception_ptr& error) {
  if (error) {
    std::rethrow_exception(error);
  }
}

template <typename Fn>
static mx::array call_mx_array_without_gvl(Fn&& fn) {
  // These operations build graph nodes. A lone Ruby thread has no one to
  // yield to. Evaluation and synchronization release the GVL independently.
  if (rb_thread_alone())
    return fn();

  using FnType = std::decay_t<Fn>;
  struct Payload {
    FnType* fn;
    std::optional<mx::array> output;
    std::exception_ptr error;
  };
  auto call_without_gvl = [](void* arg) -> void* {
    auto* payload = reinterpret_cast<Payload*>(arg);
    try {
      payload->output = (*payload->fn)();
    } catch (...) {
      payload->error = std::current_exception();
    }
    return nullptr;
  };

  FnType fn_local = std::forward<Fn>(fn);
  Payload payload{&fn_local, std::nullopt, nullptr};
  rb_thread_call_without_gvl(call_without_gvl, &payload, RUBY_UBF_IO, nullptr);
  rethrow_captured_exception(payload.error);
  return std::move(payload.output.value());
}

struct FunctionVectorCallPayload {
  FunctionWrapper* wrapper;
  const std::vector<mx::array>* inputs;
  std::vector<mx::array>* outputs;
  std::exception_ptr error;
};

static void* function_vector_call_without_gvl(void* arg) {
  auto* payload = reinterpret_cast<FunctionVectorCallPayload*>(arg);
  try {
    *payload->outputs = payload->wrapper->vector_fn(*payload->inputs);
  } catch (...) {
    payload->error = std::current_exception();
  }
  return nullptr;
}

struct FunctionArgsKwCallPayload {
  FunctionWrapper* wrapper;
  const mx::Args* args;
  const mx::Kwargs* kwargs;
  std::vector<mx::array>* outputs;
  std::exception_ptr error;
};

static void* function_args_kwargs_call_without_gvl(void* arg) {
  auto* payload = reinterpret_cast<FunctionArgsKwCallPayload*>(arg);
  try {
    *payload->outputs = payload->wrapper->args_kwargs_fn(*payload->args, *payload->kwargs);
  } catch (...) {
    payload->error = std::current_exception();
  }
  return nullptr;
}

struct FunctionValueGradCallPayload {
  FunctionWrapper* wrapper;
  const std::vector<mx::array>* inputs;
  std::pair<std::vector<mx::array>, std::vector<mx::array>>* outputs;
  std::exception_ptr error;
};

static void* function_value_grad_call_without_gvl(void* arg) {
  auto* payload = reinterpret_cast<FunctionValueGradCallPayload*>(arg);
  try {
    *payload->outputs = payload->wrapper->value_grad_fn(*payload->inputs);
  } catch (...) {
    payload->error = std::current_exception();
  }
  return nullptr;
}

static VALUE function_call(int argc, VALUE* argv, VALUE self) {
  int state = 0;
  VALUE failure = Qnil;
  try {
    FunctionWrapper* wrapper = nullptr;
    TypedData_Get_Struct(self, FunctionWrapper, &function_data_type, wrapper);
    if (wrapper == nullptr) {
      rb_raise(rb_eRuntimeError, "invalid MLX::Core::Function");
    }

    if (wrapper->accepts_args_kwargs) {
      int positional_argc = argc;
      VALUE kwargs_hash = Qnil;
      if (argc > 0 && RB_TYPE_P(argv[argc - 1], T_HASH)) {
        positional_argc = argc - 1;
        kwargs_hash = argv[argc - 1];
      }

      auto args = function_inputs(positional_argc, argv);
      mx::Kwargs kwargs;
      if (!NIL_P(kwargs_hash)) {
        convert_function_argument([&] { append_array_map(kwargs_hash, kwargs); });
      }
      std::vector<mx::array> outputs;
      if (wrapper->release_gvl) {
        FunctionArgsKwCallPayload payload{wrapper, &args, &kwargs, &outputs, nullptr};
        rb_thread_call_without_gvl(
            function_args_kwargs_call_without_gvl,
            &payload,
            RUBY_UBF_IO,
            nullptr);
        rethrow_captured_exception(payload.error);
      } else {
        outputs = wrapper->args_kwargs_fn(args, kwargs);
      }
      return function_outputs(std::move(outputs), wrapper->always_array_output);
    }

    auto inputs = function_inputs(argc, argv);

    if (wrapper->returns_value_and_grad) {
      std::pair<std::vector<mx::array>, std::vector<mx::array>> result;
      if (wrapper->release_gvl) {
        FunctionValueGradCallPayload payload{wrapper, &inputs, &result, nullptr};
        rb_thread_call_without_gvl(
            function_value_grad_call_without_gvl,
            &payload,
            RUBY_UBF_IO,
            nullptr);
        rethrow_captured_exception(payload.error);
      } else {
        result = wrapper->value_grad_fn(inputs);
      }
      VALUE out = rb_ary_new_capa(2);
      rb_ary_push(out, function_outputs(std::move(result.first)));
      rb_ary_push(out, function_outputs(std::move(result.second)));
      return out;
    }

    std::vector<mx::array> outputs;
    if (wrapper->release_gvl) {
      FunctionVectorCallPayload payload{wrapper, &inputs, &outputs, nullptr};
      rb_thread_call_without_gvl(
          function_vector_call_without_gvl,
          &payload,
          RUBY_UBF_IO,
          nullptr);
      rethrow_captured_exception(payload.error);
    } else {
      outputs = wrapper->vector_fn(inputs);
    }

    return function_outputs(std::move(outputs));
  } catch (const FunctionArgumentJump& jump) {
    state = jump.state;
  } catch (const std::exception& error) {
    failure = rb_exc_new_cstr(rb_eRuntimeError, error.what());
  }
  if (state) {
    rb_jump_tag(state);
  }
  rb_exc_raise(failure);
}

static VALUE function_wrap_vector(
    std::function<std::vector<mx::array>(const std::vector<mx::array>&)> fn,
    VALUE refs,
    bool release_gvl = false) {
  VALUE object = function_alloc(cFunction);
  FunctionWrapper* wrapper = nullptr;
  TypedData_Get_Struct(object, FunctionWrapper, &function_data_type, wrapper);
  wrapper->vector_fn = std::move(fn);
  wrapper->accepts_args_kwargs = false;
  wrapper->returns_value_and_grad = false;
  wrapper->always_array_output = false;
  wrapper->release_gvl = release_gvl;
  wrapper->refs = refs;
  return object;
}

static VALUE function_wrap_args_kwargs(
    std::function<std::vector<mx::array>(const mx::Args&, const mx::Kwargs&)> fn,
    VALUE refs,
    bool always_array_output = false,
    bool release_gvl = false) {
  VALUE object = function_alloc(cFunction);
  FunctionWrapper* wrapper = nullptr;
  TypedData_Get_Struct(object, FunctionWrapper, &function_data_type, wrapper);
  wrapper->args_kwargs_fn = std::move(fn);
  wrapper->accepts_args_kwargs = true;
  wrapper->returns_value_and_grad = false;
  wrapper->always_array_output = always_array_output;
  wrapper->release_gvl = release_gvl;
  wrapper->refs = refs;
  return object;
}

static VALUE function_wrap_value_grad(
    std::function<std::pair<std::vector<mx::array>, std::vector<mx::array>>(
        const std::vector<mx::array>&)>
        fn,
    VALUE refs,
    bool release_gvl = false) {
  VALUE object = function_alloc(cFunction);
  FunctionWrapper* wrapper = nullptr;
  TypedData_Get_Struct(object, FunctionWrapper, &function_data_type, wrapper);
  wrapper->value_grad_fn = std::move(fn);
  wrapper->accepts_args_kwargs = false;
  wrapper->returns_value_and_grad = true;
  wrapper->always_array_output = false;
  wrapper->release_gvl = release_gvl;
  wrapper->refs = refs;
  return object;
}

struct RubyCallableCallPayload {
  VALUE callable;
  VALUE args;
  int kw_splat;
};

static VALUE ruby_callable_call_protected(VALUE arg) {
  auto* payload = reinterpret_cast<RubyCallableCallPayload*>(arg);
  return rb_funcallv_kw(
      payload->callable,
      symbol_ids().call,
      static_cast<int>(RARRAY_LEN(payload->args)),
      RARRAY_CONST_PTR(payload->args),
      payload->kw_splat);
}

static VALUE
call_ruby(VALUE callable, VALUE args, int kw_splat = RB_NO_KEYWORDS) {
  // Keep all wrapped arguments in a Ruby array so the GC sees them even if
  // tracing a large tree triggers a collection partway through the call.
  RubyCallableCallPayload payload{callable, args, kw_splat};
  int state = 0;
  VALUE out = rb_protect(
      ruby_callable_call_protected, reinterpret_cast<VALUE>(&payload), &state);
  RB_GC_GUARD(args);
  if (state) {
    VALUE err = rb_errinfo();
    rb_set_errinfo(Qnil);
    throw std::runtime_error(string_from_ruby(err));
  }
  return out;
}

static VALUE ruby_keyword_hash_from_arrays(const mx::Kwargs& kwargs) {
  VALUE out = rb_hash_new();
  for (const auto& [key, value] : kwargs) {
    VALUE ruby_key = id_to_symbol(cached_intern_id(key.c_str()));
    rb_hash_aset(out, ruby_key, array_wrap(value));
  }
  return out;
}

static std::vector<mx::array> call_ruby_callable_as_array_vector(
    VALUE callable,
    const mx::Args& args,
    const mx::Kwargs& kwargs = {}) {
  VALUE ruby_args = ruby_array_of_arrays(args);
  if (!kwargs.empty())
    rb_ary_push(ruby_args, ruby_keyword_hash_from_arrays(kwargs));
  VALUE out = call_ruby(
      callable, ruby_args, kwargs.empty() ? RB_NO_KEYWORDS : RB_PASS_KEYWORDS);
  bool was_scalar = false;
  return array_sequence_from_ruby(out, &was_scalar);
}

static std::function<std::vector<mx::array>(const std::vector<mx::array>&)>
vector_function_from_callable(VALUE callable) {
  if (!rb_respond_to(callable, symbol_ids().call)) {
    rb_raise(rb_eTypeError, "expected callable object");
  }
  return [callable](const std::vector<mx::array>& inputs) {
    return call_ruby_callable_as_array_vector(callable, inputs);
  };
}

static std::function<std::vector<mx::array>(const mx::Args&, const mx::Kwargs&)>
args_kwargs_function_from_callable(VALUE callable) {
  if (!rb_respond_to(callable, symbol_ids().call)) {
    rb_raise(rb_eTypeError, "expected callable object");
  }
  return [callable](const mx::Args& args, const mx::Kwargs& kwargs) {
    return call_ruby_callable_as_array_vector(callable, args, kwargs);
  };
}

mx::array onnx_array_from_ruby(VALUE value) {
  return array_from_ruby(value, std::nullopt);
}

std::vector<mx::array> onnx_array_vector_from_ruby(VALUE value) {
  return array_vector_from_ruby(value);
}

std::unordered_map<std::string, mx::array> onnx_array_map_from_ruby_hash(VALUE value) {
  return array_map_from_ruby_hash(value);
}

std::function<std::vector<mx::array>(const mx::Args&, const mx::Kwargs&)>
onnx_args_kwargs_function_from_callable(VALUE callable) {
  return args_kwargs_function_from_callable(callable);
}

static std::vector<int> argnums_from_value(VALUE value) {
  if (NIL_P(value)) {
    return {0};
  }
  if (RB_INTEGER_TYPE_P(value)) {
    return {NUM2INT(value)};
  }
  return int_vector_from_ruby(value);
}

static std::vector<int> vmap_axes_from_value(VALUE value) {
  if (NIL_P(value)) {
    return {};
  }
  if (RB_INTEGER_TYPE_P(value)) {
    return {NUM2INT(value)};
  }
  return int_vector_from_ruby(value);
}

static VALUE function_exporter_alloc(VALUE klass) {
  auto* wrapper = new FunctionExporterWrapper();
  return TypedData_Wrap_Struct(klass, &function_exporter_data_type, wrapper);
}

static VALUE function_exporter_wrap(mx::FunctionExporter exporter, VALUE refs) {
  VALUE object = function_exporter_alloc(cFunctionExporter);
  FunctionExporterWrapper* wrapper = nullptr;
  TypedData_Get_Struct(object, FunctionExporterWrapper, &function_exporter_data_type, wrapper);
  wrapper->exporter.emplace(std::move(exporter));
  wrapper->refs = refs;
  return object;
}

static VALUE function_exporter_call(int argc, VALUE* argv, VALUE self) {
  try {
    FunctionExporterWrapper* wrapper = nullptr;
    TypedData_Get_Struct(self, FunctionExporterWrapper, &function_exporter_data_type, wrapper);
    if (wrapper == nullptr || !wrapper->exporter.has_value()) {
      rb_raise(rb_eRuntimeError, "invalid MLX::Core::FunctionExporter");
    }

    int positional_argc = argc;
    VALUE kwargs_hash = Qnil;
    if (argc > 0 && RB_TYPE_P(argv[argc - 1], T_HASH)) {
      positional_argc = argc - 1;
      kwargs_hash = argv[argc - 1];
    }

    mx::Args args;
    args.reserve(static_cast<size_t>(positional_argc));
    for (int i = 0; i < positional_argc; ++i) {
      args.push_back(array_from_ruby(argv[i], std::nullopt));
    }
    mx::Kwargs kwargs = NIL_P(kwargs_hash) ? mx::Kwargs{} : array_map_from_ruby_hash(kwargs_hash);
    wrapper->exporter.value()(args, kwargs);
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE function_exporter_close(VALUE self) {
  try {
    FunctionExporterWrapper* wrapper = nullptr;
    TypedData_Get_Struct(self, FunctionExporterWrapper, &function_exporter_data_type, wrapper);
    if (wrapper != nullptr && wrapper->exporter.has_value()) {
      wrapper->exporter.value().close();
    }
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE kernel_alloc(VALUE klass) {
  auto* wrapper = new KernelWrapper();
  wrapper->refs = Qnil;
  return TypedData_Wrap_Struct(klass, &kernel_data_type, wrapper);
}

static VALUE kernel_wrap(mxfast::CustomKernelFunction kernel, VALUE refs) {
  VALUE object = kernel_alloc(cKernel);
  KernelWrapper* wrapper = nullptr;
  TypedData_Get_Struct(object, KernelWrapper, &kernel_data_type, wrapper);
  wrapper->kernel = std::move(kernel);
  wrapper->refs = refs;
  return object;
}

static VALUE hash_fetch_optional(VALUE hash, const char* key) {
  if (!RB_TYPE_P(hash, T_HASH)) {
    rb_raise(rb_eTypeError, "expected Hash");
  }
  VALUE symbol_key = id_to_symbol(cached_intern_id(key));
  VALUE value = rb_hash_lookup2(hash, symbol_key, Qundef);
  if (value != Qundef) {
    return value;
  }
  VALUE string_key = rb_utf8_str_new_cstr(key);
  return rb_hash_lookup2(hash, string_key, Qundef);
}

static VALUE hash_fetch_required(VALUE hash, const char* key) {
  VALUE value = hash_fetch_optional(hash, key);
  if (value == Qundef || NIL_P(value)) {
    rb_raise(rb_eArgError, "missing required keyword: %s", key);
  }
  return value;
}

static std::vector<std::string> string_vector_from_ruby(VALUE value, const char* name) {
  if (!RB_TYPE_P(value, T_ARRAY)) {
    rb_raise(rb_eTypeError, "%s must be an Array of strings", name);
  }
  std::vector<std::string> out;
  const long len = RARRAY_LEN(value);
  out.reserve(static_cast<size_t>(len));
  for (long i = 0; i < len; ++i) {
    out.push_back(string_from_ruby(rb_ary_entry(value, i)));
  }
  return out;
}

static std::vector<mx::Shape> shape_vector_from_ruby(VALUE value) {
  if (!RB_TYPE_P(value, T_ARRAY)) {
    rb_raise(rb_eTypeError, "output_shapes must be an Array of shape Arrays");
  }
  std::vector<mx::Shape> out;
  const long len = RARRAY_LEN(value);
  out.reserve(static_cast<size_t>(len));
  for (long i = 0; i < len; ++i) {
    out.push_back(shape_from_ruby(rb_ary_entry(value, i)));
  }
  return out;
}

static std::vector<mx::Dtype> dtype_vector_from_ruby(VALUE value) {
  if (!RB_TYPE_P(value, T_ARRAY)) {
    rb_raise(rb_eTypeError, "output_dtypes must be an Array of dtypes");
  }
  std::vector<mx::Dtype> out;
  const long len = RARRAY_LEN(value);
  out.reserve(static_cast<size_t>(len));
  for (long i = 0; i < len; ++i) {
    auto dtype = optional_dtype_from_value(rb_ary_entry(value, i));
    if (!dtype.has_value()) {
      rb_raise(rb_eArgError, "dtype entries cannot be nil");
    }
    out.push_back(dtype.value());
  }
  return out;
}

static std::vector<mx::array> array_inputs_from_ruby(VALUE value) {
  if (!RB_TYPE_P(value, T_ARRAY)) {
    rb_raise(rb_eTypeError, "inputs must be an Array");
  }
  std::vector<mx::array> out;
  const long len = RARRAY_LEN(value);
  out.reserve(static_cast<size_t>(len));
  for (long i = 0; i < len; ++i) {
    out.push_back(array_from_ruby(rb_ary_entry(value, i), std::nullopt));
  }
  return out;
}

static std::vector<std::pair<std::string, mxfast::TemplateArg>> template_args_from_ruby(
    VALUE value) {
  if (NIL_P(value) || value == Qundef) {
    return {};
  }
  if (!RB_TYPE_P(value, T_ARRAY)) {
    rb_raise(rb_eTypeError, "template must be an Array of [name, value] pairs");
  }

  std::vector<std::pair<std::string, mxfast::TemplateArg>> out;
  const long len = RARRAY_LEN(value);
  out.reserve(static_cast<size_t>(len));
  for (long i = 0; i < len; ++i) {
    VALUE pair = rb_ary_entry(value, i);
    if (!RB_TYPE_P(pair, T_ARRAY) || RARRAY_LEN(pair) != 2) {
      rb_raise(rb_eTypeError, "template entries must be 2-element Arrays");
    }
    VALUE name = rb_ary_entry(pair, 0);
    VALUE val = rb_ary_entry(pair, 1);

    if (RB_TYPE_P(val, T_TRUE) || RB_TYPE_P(val, T_FALSE)) {
      out.push_back({string_from_ruby(name), RTEST(val)});
      continue;
    }
    if (RB_INTEGER_TYPE_P(val)) {
      out.push_back({string_from_ruby(name), NUM2INT(val)});
      continue;
    }
    auto dtype = optional_dtype_from_value(val);
    if (dtype.has_value()) {
      out.push_back({string_from_ruby(name), dtype.value()});
      continue;
    }
    rb_raise(rb_eTypeError, "template values must be bool, int, or dtype");
  }
  return out;
}

static std::vector<mxfast::ScalarArg> scalar_args_from_ruby(VALUE value) {
  if (NIL_P(value) || value == Qundef) {
    return {};
  }
  if (!RB_TYPE_P(value, T_ARRAY)) {
    rb_raise(rb_eTypeError, "scalars must be an Array");
  }
  std::vector<mxfast::ScalarArg> out;
  const long len = RARRAY_LEN(value);
  out.reserve(static_cast<size_t>(len));
  for (long i = 0; i < len; ++i) {
    VALUE item = rb_ary_entry(value, i);
    if (RB_TYPE_P(item, T_TRUE) || RB_TYPE_P(item, T_FALSE)) {
      out.push_back(RTEST(item));
    } else if (RB_INTEGER_TYPE_P(item)) {
      out.push_back(NUM2INT(item));
    } else if (RB_FLOAT_TYPE_P(item)) {
      out.push_back(static_cast<float>(NUM2DBL(item)));
    } else {
      rb_raise(rb_eTypeError, "scalar args must be bool, int, or float");
    }
  }
  return out;
}

static VALUE kernel_call(int argc, VALUE* argv, VALUE self) {
  try {
    if (argc != 1 || !RB_TYPE_P(argv[0], T_HASH)) {
      rb_raise(rb_eArgError, "Kernel#call expects a single keyword Hash argument");
    }
    VALUE kwargs = argv[0];

    KernelWrapper* wrapper = nullptr;
    TypedData_Get_Struct(self, KernelWrapper, &kernel_data_type, wrapper);
    if (wrapper == nullptr) {
      rb_raise(rb_eRuntimeError, "invalid MLX::Core::Kernel");
    }

    auto inputs = array_inputs_from_ruby(hash_fetch_required(kwargs, "inputs"));
    auto output_shapes = shape_vector_from_ruby(hash_fetch_required(kwargs, "output_shapes"));
    auto output_dtypes = dtype_vector_from_ruby(hash_fetch_required(kwargs, "output_dtypes"));
    auto grid = int_triple_from_ruby_or_scalar(hash_fetch_required(kwargs, "grid"), {1, 1, 1}, "grid");
    auto threadgroup =
        int_triple_from_ruby_or_scalar(hash_fetch_required(kwargs, "threadgroup"), {1, 1, 1}, "threadgroup");
    auto template_args = template_args_from_ruby(hash_fetch_optional(kwargs, "template"));
    VALUE init_value = hash_fetch_optional(kwargs, "init_value");
    VALUE verbose = hash_fetch_optional(kwargs, "verbose");
    VALUE stream = hash_fetch_optional(kwargs, "stream");

    std::optional<float> init_value_v = std::nullopt;
    if (init_value != Qundef && !NIL_P(init_value)) {
      init_value_v = static_cast<float>(NUM2DBL(init_value));
    }
    const bool verbose_v = (verbose != Qundef) && RTEST(verbose);
    auto stream_v = stream == Qundef ? mx::StreamOrDevice{} : stream_or_device_from_value(stream);

    auto outputs = wrapper->kernel(
        inputs,
        output_shapes,
        output_dtypes,
        grid,
        threadgroup,
        template_args,
        init_value_v,
        verbose_v,
        stream_v);
    return ruby_array_of_arrays(outputs);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE dtype_alloc(VALUE klass) {
  auto* wrapper = new DtypeWrapper();
  return TypedData_Wrap_Struct(klass, &dtype_data_type, wrapper);
}

static VALUE dtype_initialize(VALUE self, VALUE value) {
  VALUE symbol = value;
  if (RB_TYPE_P(value, T_STRING)) {
    symbol = rb_str_intern(value);
  }
  if (!SYMBOL_P(symbol)) {
    rb_raise(rb_eArgError, "dtype initializer expects symbol or string");
  }

  DtypeWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, DtypeWrapper, &dtype_data_type, wrapper);
  wrapper->dtype = dtype_from_symbol(symbol);
  return self;
}

static VALUE dtype_size(VALUE self) {
  DtypeWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, DtypeWrapper, &dtype_data_type, wrapper);
  return INT2NUM(wrapper->dtype.size());
}

static VALUE dtype_name(VALUE self) {
  DtypeWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, DtypeWrapper, &dtype_data_type, wrapper);
  return dtype_to_symbol(wrapper->dtype);
}

static VALUE dtype_equal(VALUE self, VALUE other) {
  if (!rb_obj_is_kind_of(other, cDtype)) {
    return Qfalse;
  }

  DtypeWrapper* lhs = nullptr;
  DtypeWrapper* rhs = nullptr;
  TypedData_Get_Struct(self, DtypeWrapper, &dtype_data_type, lhs);
  TypedData_Get_Struct(other, DtypeWrapper, &dtype_data_type, rhs);

  return lhs->dtype == rhs->dtype ? Qtrue : Qfalse;
}

static VALUE dtype_hash(VALUE self) {
  DtypeWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, DtypeWrapper, &dtype_data_type, wrapper);
  return INT2NUM(static_cast<int>(wrapper->dtype.val()));
}

static VALUE dtype_to_s(VALUE self) {
  DtypeWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, DtypeWrapper, &dtype_data_type, wrapper);

  std::ostringstream out;
  out << "#<MLX::Core::Dtype :"
      << rb_id2name(SYM2ID(dtype_to_symbol(wrapper->dtype)))
      << " size=" << static_cast<int>(wrapper->dtype.size())
      << ">";

  const auto value = out.str();
  return rb_utf8_str_new(value.c_str(), static_cast<long>(value.size()));
}

static VALUE device_alloc(VALUE klass) {
  auto* wrapper = new DeviceWrapper();
  return TypedData_Wrap_Struct(klass, &device_data_type, wrapper);
}

static VALUE device_initialize(int argc, VALUE* argv, VALUE self) {
  VALUE type;
  VALUE index;
  rb_scan_args(argc, argv, "11", &type, &index);

  const auto device_type = device_from_object_or_type(type).type;
  const int device_index = NIL_P(index) ? 0 : NUM2INT(index);

  DeviceWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, DeviceWrapper, &device_data_type, wrapper);
  wrapper->device = mx::Device(device_type, device_index);
  return self;
}

static VALUE device_type(VALUE self) {
  DeviceWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, DeviceWrapper, &device_data_type, wrapper);
  return device_type_to_symbol(wrapper->device.type);
}

static VALUE device_index(VALUE self) {
  DeviceWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, DeviceWrapper, &device_data_type, wrapper);
  return INT2NUM(wrapper->device.index);
}

static VALUE device_equal(VALUE self, VALUE other) {
  if (!rb_obj_is_kind_of(other, cDevice)) {
    return Qfalse;
  }

  DeviceWrapper* lhs = nullptr;
  DeviceWrapper* rhs = nullptr;
  TypedData_Get_Struct(self, DeviceWrapper, &device_data_type, lhs);
  TypedData_Get_Struct(other, DeviceWrapper, &device_data_type, rhs);

  return lhs->device == rhs->device ? Qtrue : Qfalse;
}

static VALUE device_to_s(VALUE self) {
  DeviceWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, DeviceWrapper, &device_data_type, wrapper);

  std::ostringstream out;
  out << "#<MLX::Core::Device type=:"
      << (wrapper->device.type == mx::Device::cpu ? "cpu" : "gpu")
      << " index=" << wrapper->device.index << ">";

  const auto value = out.str();
  return rb_utf8_str_new(value.c_str(), static_cast<long>(value.size()));
}

static VALUE stream_alloc(VALUE klass) {
  auto* wrapper = new StreamWrapper();
  return TypedData_Wrap_Struct(klass, &stream_data_type, wrapper);
}

static VALUE stream_initialize(int argc, VALUE* argv, VALUE self) {
  VALUE index;
  VALUE device;
  rb_scan_args(argc, argv, "11", &index, &device);

  const int stream_index = NIL_P(index) ? 0 : NUM2INT(index);
  mx::Device stream_device = NIL_P(device)
      ? mx::Device(mx::Device::cpu, 0)
      : device_from_object_or_type(device);

  StreamWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, StreamWrapper, &stream_data_type, wrapper);
  wrapper->stream = mx::Stream(stream_index, stream_device);
  return self;
}

static VALUE stream_index(VALUE self) {
  StreamWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, StreamWrapper, &stream_data_type, wrapper);
  return INT2NUM(wrapper->stream.index);
}

static VALUE stream_device(VALUE self) {
  StreamWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, StreamWrapper, &stream_data_type, wrapper);
  return device_wrap(wrapper->stream.device);
}

static VALUE stream_equal(VALUE self, VALUE other) {
  if (!rb_obj_is_kind_of(other, cStream) ||
      rb_obj_is_kind_of(self, cThreadLocalStream) !=
          rb_obj_is_kind_of(other, cThreadLocalStream)) {
    return Qfalse;
  }

  StreamWrapper* lhs = nullptr;
  StreamWrapper* rhs = nullptr;
  TypedData_Get_Struct(self, StreamWrapper, &stream_data_type, lhs);
  TypedData_Get_Struct(other, StreamWrapper, &stream_data_type, rhs);

  return lhs->stream == rhs->stream ? Qtrue : Qfalse;
}

static VALUE stream_to_s(VALUE self) {
  StreamWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, StreamWrapper, &stream_data_type, wrapper);

  std::ostringstream out;
  out << "#<MLX::Core::"
      << (rb_obj_is_kind_of(self, cThreadLocalStream) ? "ThreadLocalStream"
                                                      : "Stream")
      << " index=" << wrapper->stream.index << " device=:"
      << (wrapper->stream.device.type == mx::Device::cpu ? "cpu" : "gpu")
      << ">";

  const auto value = out.str();
  return rb_utf8_str_new(value.c_str(), static_cast<long>(value.size()));
}

static VALUE group_alloc(VALUE klass) {
  auto* wrapper = new GroupWrapper();
  return TypedData_Wrap_Struct(klass, &group_data_type, wrapper);
}

static VALUE group_rank(VALUE self) {
  GroupWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, GroupWrapper, &group_data_type, wrapper);
  if (wrapper == nullptr || !wrapper->group.has_value()) {
    rb_raise(rb_eRuntimeError, "invalid MLX::Core::Group");
  }
  return INT2NUM(wrapper->group->rank());
}

static VALUE group_size(VALUE self) {
  GroupWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, GroupWrapper, &group_data_type, wrapper);
  if (wrapper == nullptr || !wrapper->group.has_value()) {
    rb_raise(rb_eRuntimeError, "invalid MLX::Core::Group");
  }
  return INT2NUM(wrapper->group->size());
}

static VALUE group_split(int argc, VALUE* argv, VALUE self) {
  VALUE color;
  VALUE key;
  rb_scan_args(argc, argv, "11", &color, &key);
  const int color_v = NUM2INT(color);
  const int key_v = NIL_P(key) ? -1 : NUM2INT(key);

  GroupWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, GroupWrapper, &group_data_type, wrapper);
  if (wrapper == nullptr || !wrapper->group.has_value()) {
    rb_raise(rb_eRuntimeError, "invalid MLX::Core::Group");
  }
  try {
    return group_wrap(
        wrapper->group->split(color_v, key_v), wrapper->native_sum_scatter);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE group_to_s(VALUE self) {
  GroupWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, GroupWrapper, &group_data_type, wrapper);
  if (wrapper == nullptr || !wrapper->group.has_value()) {
    return rb_utf8_str_new_cstr("#<MLX::Core::Group invalid>");
  }
  std::ostringstream out;
  out << "#<MLX::Core::Group rank=" << wrapper->group->rank()
      << " size=" << wrapper->group->size() << ">";
  const auto value = out.str();
  return rb_utf8_str_new(value.c_str(), static_cast<long>(value.size()));
}

static VALUE array_alloc(VALUE klass) {
  auto* wrapper = new ArrayWrapper();
  return TypedData_Wrap_Struct(klass, &array_data_type, wrapper);
}

static VALUE array_initialize(int argc, VALUE* argv, VALUE self) {
  try {
    VALUE value;
    VALUE dtype;
    VALUE kwargs;
    rb_scan_args(argc, argv, "11:", &value, &dtype, &kwargs);
    if (!NIL_P(kwargs)) {
      ID key = cached_intern_id("dtype");
      VALUE keyword_type;
      if (rb_get_kwargs(kwargs, &key, 0, 1, &keyword_type)) {
        if (!NIL_P(dtype))
          rb_raise(rb_eArgError, "multiple values for dtype");
        dtype = keyword_type;
      }
    }

    ArrayWrapper* wrapper = nullptr;
    TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);
    wrapper->replace(array_from_ruby(value, optional_dtype_from_value(dtype)));
    return self;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE array_ndim(VALUE self) {
  ArrayWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);
  return INT2NUM(static_cast<int>(wrapper->array.ndim()));
}

static VALUE array_tracer_p(VALUE self) {
  ArrayWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);
  return wrapper->array.is_tracer() ? Qtrue : Qfalse;
}

static VALUE array_size(VALUE self) {
  ArrayWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);
  return ULL2NUM(static_cast<unsigned long long>(wrapper->array.size()));
}

static VALUE array_shape(VALUE self) {
  ArrayWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);

  VALUE shape = rb_ary_new_capa(static_cast<long>(wrapper->array.ndim()));
  for (auto dim : wrapper->array.shape()) {
    rb_ary_push(shape, INT2NUM(dim));
  }
  return shape;
}

static VALUE array_shape_at(VALUE self, VALUE index) {
  long axis = NUM2LONG(index);
  ArrayWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);
  const auto& shape = wrapper->array.shape();
  const auto rank = static_cast<long>(shape.size());
  if (axis < 0) {
    axis += rank;
  }
  return axis < 0 || axis >= rank ? Qnil : INT2NUM(shape[axis]);
}

static VALUE array_dtype(VALUE self) {
  ArrayWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);
  return dtype_wrap(wrapper->array.dtype());
}

static VALUE ruby_scalar_from_array(const mx::array& array) {
  switch (array.dtype()) {
    case mx::bool_:
      return array.item<bool>() ? Qtrue : Qfalse;
    case mx::uint8:
      return UINT2NUM(array.item<uint8_t>());
    case mx::uint16:
      return UINT2NUM(array.item<uint16_t>());
    case mx::uint32:
      return UINT2NUM(array.item<uint32_t>());
    case mx::uint64:
      return ULL2NUM(array.item<uint64_t>());
    case mx::int8:
      return INT2NUM(array.item<int8_t>());
    case mx::int16:
      return INT2NUM(array.item<int16_t>());
    case mx::int32:
      return INT2NUM(array.item<int32_t>());
    case mx::int64:
      return LL2NUM(array.item<int64_t>());
    case mx::float16:
      return DBL2NUM(static_cast<double>(array.item<mx::float16_t>()));
    case mx::bfloat16:
      return DBL2NUM(static_cast<double>(array.item<mx::bfloat16_t>()));
    case mx::float32:
      return DBL2NUM(static_cast<double>(array.item<float>()));
    case mx::float64:
      return DBL2NUM(array.item<double>());
    case mx::complex64: {
      auto z = array.item<mx::complex64_t>();
      return rb_complex_new(DBL2NUM(z.real()), DBL2NUM(z.imag()));
    }
    default:
      rb_raise(rb_eTypeError, "unsupported dtype for scalar conversion");
      return Qnil;
  }
}

static VALUE array_item(VALUE self) {
  ArrayWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);
  if (wrapper->array.size() != 1) {
    rb_raise(rb_eRuntimeError, "item is only available for size-1 arrays");
  }

  try {
    wrapper->array.eval();
    return ruby_scalar_from_array(wrapper->array);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

template <typename ValueAt>
static VALUE build_nested_ruby_array(
    const mx::Shape& shape,
    size_t dim,
    size_t& flat_index,
    ValueAt value_at) {
  if (dim == shape.size()) {
    return value_at(flat_index++);
  }

  const long n = static_cast<long>(shape[dim]);
  VALUE out = rb_ary_new_capa(n);
  for (long i = 0; i < n; ++i) {
    rb_ary_push(out, build_nested_ruby_array(shape, dim + 1, flat_index, value_at));
  }
  return out;
}

static VALUE array_to_a(VALUE self) {
  try {
    ArrayWrapper* wrapper = nullptr;
    TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);
    if (wrapper->array.ndim() == 0) {
      wrapper->array.eval();
      return ruby_scalar_from_array(wrapper->array);
    }

    auto flat = wrapper->array;
    if (wrapper->array.ndim() == 1) {
      wrapper->array.eval();
    } else {
      // Ruby reads host memory. A CPU result (e.g. float64) must remain
      // readable even when the caller has switched back to a GPU stream.
      flat = mx::contiguous(flat, false, mx::Device::cpu);
      flat.eval();
    }

    const auto& shape = flat.shape();
    auto build = [&](auto value_at) {
      if (flat.ndim() == 1) {
        const auto stride = flat.strides()[0];
        VALUE out = rb_ary_new_capa(flat.size());
        for (size_t i = 0; i < flat.size(); ++i) {
          rb_ary_store(out, i, value_at(i * stride));
        }
        return out;
      }
      size_t index = 0;
      return build_nested_ruby_array(shape, 0, index, value_at);
    };

    switch (flat.dtype()) {
      case mx::bool_: {
        const bool* data = flat.data<bool>();
        return build([&](size_t i) { return data[i] ? Qtrue : Qfalse; });
      }
      case mx::uint8: {
        const uint8_t* data = flat.data<uint8_t>();
        return build([&](size_t i) { return UINT2NUM(data[i]); });
      }
      case mx::uint16: {
        const uint16_t* data = flat.data<uint16_t>();
        return build([&](size_t i) { return UINT2NUM(data[i]); });
      }
      case mx::uint32: {
        const uint32_t* data = flat.data<uint32_t>();
        return build([&](size_t i) { return UINT2NUM(data[i]); });
      }
      case mx::uint64: {
        const uint64_t* data = flat.data<uint64_t>();
        return build([&](size_t i) { return ULL2NUM(data[i]); });
      }
      case mx::int8: {
        const int8_t* data = flat.data<int8_t>();
        return build([&](size_t i) { return INT2NUM(data[i]); });
      }
      case mx::int16: {
        const int16_t* data = flat.data<int16_t>();
        return build([&](size_t i) { return INT2NUM(data[i]); });
      }
      case mx::int32: {
        const int32_t* data = flat.data<int32_t>();
        return build([&](size_t i) { return INT2NUM(data[i]); });
      }
      case mx::int64: {
        const int64_t* data = flat.data<int64_t>();
        return build([&](size_t i) { return LL2NUM(data[i]); });
      }
      case mx::float16: {
        const mx::float16_t* data = flat.data<mx::float16_t>();
        return build(
            [&](size_t i) { return DBL2NUM(static_cast<double>(data[i])); });
      }
      case mx::bfloat16: {
        const mx::bfloat16_t* data = flat.data<mx::bfloat16_t>();
        return build(
            [&](size_t i) { return DBL2NUM(static_cast<double>(data[i])); });
      }
      case mx::float32: {
        const float* data = flat.data<float>();
        return build(
            [&](size_t i) { return DBL2NUM(static_cast<double>(data[i])); });
      }
      case mx::float64: {
        const double* data = flat.data<double>();
        return build([&](size_t i) { return DBL2NUM(data[i]); });
      }
      case mx::complex64: {
        const auto* data = flat.data<mx::complex64_t>();
        return build([&](size_t i) {
          return rb_complex_new(
              DBL2NUM(data[i].real()), DBL2NUM(data[i].imag()));
        });
      }
      default:
        rb_raise(rb_eTypeError, "unsupported dtype for to_a");
        return Qnil;
    }
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE array_to_s(VALUE self) {
  ArrayWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);

  std::ostringstream out;
  out << "#<MLX::Core::Array shape=[";
  for (size_t i = 0; i < wrapper->array.ndim(); ++i) {
    if (i > 0) {
      out << ",";
    }
    out << wrapper->array.shape(i);
  }
  out << "] dtype=:" << rb_id2name(SYM2ID(dtype_to_symbol(wrapper->array.dtype()))) << ">";

  const auto value = out.str();
  return rb_utf8_str_new(value.c_str(), static_cast<long>(value.size()));
}

static VALUE array_scalar_operand(VALUE self, VALUE other) {
  try {
    return array_wrap(operand_from_ruby(other, array_unwrap(self).dtype()));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

template <typename Op>
static VALUE array_binary_op(VALUE self, VALUE other, Op op) {
  ArrayWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);

  try {
    if (RB_TYPE_P(other, T_DATA) && rb_obj_is_kind_of(other, cArray)) {
      ArrayWrapper* rhs = nullptr;
      TypedData_Get_Struct(other, ArrayWrapper, &array_data_type, rhs);
      return array_wrap(op(wrapper->array, rhs->array));
    }
    auto rhs = operand_from_ruby(other, wrapper->array.dtype());
    return array_wrap(op(wrapper->array, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE array_add(VALUE self, VALUE other) {
  return array_binary_op(self, other, [](const auto& a, const auto& b) { return mx::add(a, b); });
}

static VALUE array_subtract(VALUE self, VALUE other) {
  return array_binary_op(self, other, [](const auto& a, const auto& b) { return mx::subtract(a, b); });
}

static VALUE array_multiply(VALUE self, VALUE other) {
  return array_binary_op(self, other, [](const auto& a, const auto& b) { return mx::multiply(a, b); });
}

static VALUE array_divide(VALUE self, VALUE other) {
  return array_binary_op(self, other, [](const auto& a, const auto& b) { return mx::divide(a, b); });
}

static VALUE array_aref(VALUE self, VALUE index) {
  try {
    ArrayWrapper* wrapper = nullptr;
    TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);

    if (!RB_INTEGER_TYPE_P(index)) {
      rb_raise(rb_eTypeError, "index must be an integer");
    }
    if (wrapper->array.ndim() == 0) {
      rb_raise(rb_eArgError, "cannot index a scalar array");
    }

    int i = NUM2INT(index);
    const int axis_size = wrapper->array.shape(0);
    if (i < 0) {
      i += axis_size;
    }
    if (i < 0 || i >= axis_size) {
      rb_raise(rb_eIndexError, "index out of range");
    }

    mx::Shape start(wrapper->array.ndim(), 0);
    mx::Shape stop = wrapper->array.shape();
    start[0] = i;
    stop[0] = i + 1;

    auto sliced = mx::slice(wrapper->array, start, stop);
    auto squeezed = mx::squeeze(sliced, 0);
    return array_wrap(squeezed);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_array(int argc, VALUE* argv, VALUE) {
  try {
    VALUE value;
    VALUE dtype;
    rb_scan_args(argc, argv, "11", &value, &dtype);
    return array_wrap(array_from_ruby(value, optional_dtype_from_value(dtype)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_broadcast_shapes(int argc, VALUE* argv, VALUE) {
  try {
    if (argc == 0) {
      rb_raise(rb_eArgError, "broadcast_shapes expects at least one shape");
    }

    auto result = shape_from_ruby(argv[0]);
    for (int i = 1; i < argc; ++i) {
      result = mx::broadcast_shapes(result, shape_from_ruby(argv[i]));
    }

    VALUE out = rb_ary_new_capa(static_cast<long>(result.size()));
    for (auto dim : result) {
      rb_ary_push(out, INT2NUM(dim));
    }
    return out;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_add(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(call_mx_array_without_gvl([&]() { return mx::add(lhs, rhs); }));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_subtract(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(call_mx_array_without_gvl([&]() { return mx::subtract(lhs, rhs); }));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_multiply(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(call_mx_array_without_gvl([&]() { return mx::multiply(lhs, rhs); }));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_divide(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(call_mx_array_without_gvl([&]() { return mx::divide(lhs, rhs); }));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_power(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::power(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_remainder(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::remainder(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_divmod(VALUE, VALUE a, VALUE b) {
  try {
    auto result = mx::divmod(array_from_ruby(a, std::nullopt), array_from_ruby(b, std::nullopt));
    VALUE out = rb_ary_new_capa(2);
    if (result.size() != 2) {
      rb_raise(rb_eRuntimeError, "divmod returned unexpected number of outputs");
    }
    rb_ary_push(out, array_wrap(result[0]));
    rb_ary_push(out, array_wrap(result[1]));
    return out;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static mx::Shape slice_vector(VALUE value) {
  return int_vector_from_ruby<mx::Shape>(value);
}

// The general Ruby indexer handles broadcasting, steps, inserted dimensions,
// and tensor indices. A basic rectangular view needs only two shape vectors.
// Return nil to let the general indexer handle anything else (including its
// existing bounds diagnostics and empty assignment semantics).
static VALUE array_basic_slice(VALUE self, VALUE indices, VALUE update) {
  Check_Type(indices, T_ARRAY);
  if (!NIL_P(update) && (RB_OBJ_FROZEN(self) || rb_class_of(self) != cArray)) {
    return Qnil;
  }
  try {
    ArrayWrapper* wrapper = nullptr;
    TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);
    const auto& src = wrapper->array;
    const int ndim = static_cast<int>(src.ndim());
    const auto count = RARRAY_LEN(indices);
    if (ndim == 0 || count > ndim + 1 || count == 0) {
      return Qnil;
    }
    static const VALUE all = ID2SYM(rb_intern("all"));
    static const VALUE ellipsis = ID2SYM(rb_intern("ellipsis"));
    mx::Shape start(ndim, 0);
    mx::Shape stop = src.shape();
    std::vector<int> remove;
    int axis = 0;
    bool expanded = false;
    for (long pos = 0; pos < count; ++pos) {
      const VALUE index = rb_ary_entry(indices, pos);
      if (index == ellipsis) {
        if (expanded) {
          return Qnil;
        }
        expanded = true;
        axis += ndim + 1 - static_cast<int>(count);
        continue;
      }
      if (axis >= ndim) {
        return Qnil;
      }
      const int size = src.shape(axis);
      if (RB_FIXNUM_P(index) && NIL_P(update)) {
        long i = FIX2LONG(index);
        if (i < 0) {
          i += size;
        }
        if (i < 0 || i >= size) {
          return Qnil;
        }
        start[axis] = i;
        stop[axis] = i + 1;
        remove.push_back(axis);
      } else if (CLASS_OF(index) == rb_cRange) {
        VALUE first, last;
        int exclusive;
        if (!rb_range_values(index, &first, &last, &exclusive) ||
            !(NIL_P(first) || RB_FIXNUM_P(first)) ||
            !(NIL_P(last) || RB_FIXNUM_P(last))) {
          return Qnil;
        }
        const auto bound = [size](VALUE v, bool inclusive) {
          long n = FIX2LONG(v);
          n += n < 0 ? size : 0;
          return std::clamp<long>(n + inclusive, 0, size);
        };
        start[axis] = NIL_P(first) ? 0 : bound(first, false);
        stop[axis] = NIL_P(last) ? size : bound(last, !exclusive);
        if (start[axis] >= stop[axis]) {
          return Qnil;
        }
      } else if (index != all) {
        return Qnil;
      }
      ++axis;
    }
    if (!NIL_P(update)) {
      auto values = array_unwrap(update);
      if (values.ndim() > src.ndim() || src.size() == 0) {
        return Qnil;
      }
      // Keep the result on the receiver. A temporary Ruby array would
      // retain an extra MLX handle until collection and prevent reuse of
      // this buffer on the next update. MLX still protects existing views.
      wrapper->replace(mx::slice_update(
          src, values, std::move(start), std::move(stop)));
      return self;
    }
    auto view = mx::slice(src, std::move(start), std::move(stop));
    return array_wrap(remove.empty() ? view : mx::squeeze(view, remove));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_slice(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE start;
    VALUE stop;
    VALUE strides;
    rb_scan_args(argc, argv, "31", &array, &start, &stop, &strides);

    auto a = array_unwrap(array);
    if (rb_obj_is_kind_of(start, cArray)) {
      return array_wrap(
          mx::slice(
              a,
              array_unwrap(start),
              int_vector_from_ruby(stop),
              shape_from_ruby(strides)));
    }
    auto start_shape = slice_vector(start);
    auto stop_shape = slice_vector(stop);

    if (NIL_P(strides)) {
      return array_wrap(mx::slice(a, start_shape, stop_shape));
    }
    auto stride_shape = slice_vector(strides);
    return array_wrap(mx::slice(a, start_shape, stop_shape, stride_shape));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_slice_update(int argc, VALUE* argv, VALUE) {
  try {
    VALUE src;
    VALUE update;
    VALUE start;
    VALUE stop;
    VALUE strides;
    rb_scan_args(argc, argv, "41", &src, &update, &start, &stop, &strides);

    auto src_a = array_unwrap(src);
    auto update_a = array_from_ruby(update, src_a.dtype());
    if (rb_obj_is_kind_of(start, cArray)) {
      if (!NIL_P(strides))
        rb_raise(
            rb_eArgError, "dynamic slice_update takes start_indices and axes");
      return array_wrap(
          mx::slice_update(
              src_a,
              update_a,
              array_unwrap(start),
              int_vector_from_ruby(stop)));
    }
    auto start_shape = slice_vector(start);
    auto stop_shape = slice_vector(stop);
    if (NIL_P(strides)) {
      return array_wrap(mx::slice_update(src_a, update_a, start_shape, stop_shape));
    }
    auto stride_shape = slice_vector(strides);
    return array_wrap(mx::slice_update(src_a, update_a, start_shape, stop_shape, stride_shape));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_take(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE indices;
    VALUE axis;
    rb_scan_args(argc, argv, "21", &array, &indices, &axis);
    auto a = array_unwrap(array);

    if (RB_INTEGER_TYPE_P(indices)) {
      const int idx = NUM2INT(indices);
      if (NIL_P(axis)) {
        return array_wrap(mx::take(a, idx));
      }
      return array_wrap(mx::take(a, idx, NUM2INT(axis)));
    }

    auto idx_array = RB_TYPE_P(indices, T_ARRAY)
        ? array_from_ruby(indices, std::make_optional(mx::int32))
        : array_from_ruby(indices, std::nullopt);
    if (NIL_P(axis)) {
      return array_wrap(mx::take(a, idx_array));
    }
    return array_wrap(mx::take(a, idx_array, NUM2INT(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_take_along_axis(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE indices;
    VALUE axis;
    rb_scan_args(argc, argv, "21", &array, &indices, &axis);

    auto a = array_unwrap(array);
    auto idx = RB_TYPE_P(indices, T_ARRAY)
        ? array_from_ruby(indices, std::make_optional(mx::int32))
        : array_from_ruby(indices, std::nullopt);

    if (NIL_P(axis)) {
      auto flat = mx::reshape(a, mx::Shape{-1});
      return array_wrap(mx::take_along_axis(flat, idx, 0));
    }
    return array_wrap(mx::take_along_axis(a, idx, NUM2INT(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_put_along_axis(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE indices;
    VALUE values;
    VALUE axis;
    rb_scan_args(argc, argv, "31", &array, &indices, &values, &axis);

    auto a = array_unwrap(array);
    auto idx = RB_TYPE_P(indices, T_ARRAY)
        ? array_from_ruby(indices, std::make_optional(mx::int32))
        : array_from_ruby(indices, std::nullopt);
    auto vals = array_from_ruby(values, std::nullopt);

    if (NIL_P(axis)) {
      auto flat = mx::reshape(a, mx::Shape{-1});
      auto updated = mx::put_along_axis(flat, idx, vals, 0);
      return array_wrap(mx::reshape(updated, a.shape()));
    }
    return array_wrap(mx::put_along_axis(a, idx, vals, NUM2INT(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_pad(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE pad_width;
    VALUE mode;
    VALUE constant_values;
    rb_scan_args(argc, argv, "22", &array, &pad_width, &mode, &constant_values);

    auto a = array_unwrap(array);
    auto pad_value = NIL_P(constant_values)
        ? mx::array(0)
        : array_from_ruby(constant_values, std::nullopt);
    const std::string mode_v = NIL_P(mode) ? "constant" : StringValueCStr(mode);

    if (RB_INTEGER_TYPE_P(pad_width)) {
      return array_wrap(mx::pad(a, NUM2INT(pad_width), pad_value, mode_v));
    }

    if (!RB_TYPE_P(pad_width, T_ARRAY)) {
      rb_raise(
          rb_eTypeError,
          "pad_width must be an Integer, [before, after], or [[before, after], ...]");
    }

    const long len = RARRAY_LEN(pad_width);
    if (len == 0) {
      rb_raise(rb_eArgError, "pad_width must not be empty");
    }

    VALUE first = rb_ary_entry(pad_width, 0);
    if (RB_INTEGER_TYPE_P(first)) {
      if (len == 1) {
        return array_wrap(mx::pad(a, NUM2INT(first), pad_value, mode_v));
      }
      if (len != 2 || !RB_INTEGER_TYPE_P(rb_ary_entry(pad_width, 1))) {
        rb_raise(rb_eTypeError, "pad_width array must be [before, after]");
      }
      std::pair<int, int> pair{NUM2INT(first), NUM2INT(rb_ary_entry(pad_width, 1))};
      return array_wrap(mx::pad(a, pair, pad_value, mode_v));
    }

    std::vector<std::pair<int, int>> widths;
    widths.reserve(static_cast<size_t>(len));
    for (long i = 0; i < len; ++i) {
      VALUE entry = rb_ary_entry(pad_width, i);
      if (!RB_TYPE_P(entry, T_ARRAY) || RARRAY_LEN(entry) != 2) {
        rb_raise(
            rb_eTypeError,
            "pad_width nested form must be [[before, after], ...]");
      }
      VALUE lo = rb_ary_entry(entry, 0);
      VALUE hi = rb_ary_entry(entry, 1);
      if (!RB_INTEGER_TYPE_P(lo) || !RB_INTEGER_TYPE_P(hi)) {
        rb_raise(rb_eTypeError, "pad_width entries must be integers");
      }
      widths.push_back({NUM2INT(lo), NUM2INT(hi)});
    }
    if (widths.size() == 1) {
      return array_wrap(mx::pad(a, widths[0], pad_value, mode_v));
    }
    return array_wrap(mx::pad(a, widths, pad_value, mode_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_unflatten(VALUE, VALUE array, VALUE axis, VALUE shape) {
  try {
    return array_wrap(mx::unflatten(
        array_unwrap(array), NUM2INT(axis), shape_from_ruby(shape, true)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_as_strided(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE shape;
    VALUE strides;
    VALUE offset;
    rb_scan_args(argc, argv, "31", &array, &shape, &strides, &offset);
    const size_t offset_v = NIL_P(offset) ? 0 : static_cast<size_t>(NUM2ULL(offset));
    return array_wrap(mx::as_strided(
        array_unwrap(array),
        shape_from_ruby(shape),
        strides_from_ruby(strides),
        offset_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_concatenate(int argc, VALUE* argv, VALUE) {
  try {
    VALUE arrays;
    VALUE axis;
    rb_scan_args(argc, argv, "11", &arrays, &axis);
    auto values = array_vector_from_ruby(arrays);
    if (NIL_P(axis)) {
      return array_wrap(mx::concatenate(std::move(values)));
    }
    return array_wrap(mx::concatenate(std::move(values), NUM2INT(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_concat(int argc, VALUE* argv, VALUE self) {
  return core_concatenate(argc, argv, self);
}

static VALUE core_stack(int argc, VALUE* argv, VALUE) {
  try {
    VALUE arrays;
    VALUE axis;
    rb_scan_args(argc, argv, "11", &arrays, &axis);
    auto values = array_vector_from_ruby(arrays);
    if (NIL_P(axis)) {
      return array_wrap(mx::stack(values));
    }
    return array_wrap(mx::stack(values, NUM2INT(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_split(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE split_spec;
    VALUE axis;
    rb_scan_args(argc, argv, "21", &array, &split_spec, &axis);

    auto a = array_unwrap(array);
    if (RB_INTEGER_TYPE_P(split_spec)) {
      const int parts = NUM2INT(split_spec);
      if (NIL_P(axis)) {
        return ruby_array_of_arrays(mx::split(a, parts));
      }
      return ruby_array_of_arrays(mx::split(a, parts, NUM2INT(axis)));
    }

    auto indices = shape_from_ruby(split_spec);
    if (NIL_P(axis)) {
      return ruby_array_of_arrays(mx::split(a, indices));
    }
    return ruby_array_of_arrays(mx::split(a, indices, NUM2INT(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_repeat(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE repeats;
    VALUE axis;
    rb_scan_args(argc, argv, "21", &array, &repeats, &axis);

    auto a = array_unwrap(array);
    const int repeats_v = NUM2INT(repeats);
    if (NIL_P(axis)) {
      return array_wrap(mx::repeat(a, repeats_v));
    }
    return array_wrap(mx::repeat(a, repeats_v, NUM2INT(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_tile(VALUE, VALUE array, VALUE reps) {
  try {
    auto a = array_unwrap(array);
    std::vector<int> reps_v;
    if (RB_INTEGER_TYPE_P(reps)) {
      reps_v = {NUM2INT(reps)};
    } else {
      reps_v = int_vector_from_ruby(reps);
    }
    return array_wrap(mx::tile(a, reps_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_meshgrid(int argc, VALUE* argv, VALUE) {
  try {
    VALUE arrays;
    VALUE sparse;
    VALUE indexing;
    rb_scan_args(argc, argv, "12", &arrays, &sparse, &indexing);

    auto values = array_vector_from_ruby(arrays);
    const bool sparse_v = NIL_P(sparse) ? false : RTEST(sparse);
    const std::string indexing_v = NIL_P(indexing) ? "xy" : StringValueCStr(indexing);

    return ruby_array_of_arrays(mx::meshgrid(values, sparse_v, indexing_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_roll(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE shift;
    VALUE axis;
    rb_scan_args(argc, argv, "21", &array, &shift, &axis);

    auto a = array_unwrap(array);
    if (RB_INTEGER_TYPE_P(shift)) {
      const int shift_v = NUM2INT(shift);
      if (NIL_P(axis)) {
        return array_wrap(mx::roll(a, shift_v));
      }
      if (RB_INTEGER_TYPE_P(axis)) {
        return array_wrap(mx::roll(a, shift_v, NUM2INT(axis)));
      }
      return array_wrap(mx::roll(a, shift_v, int_vector_from_ruby(axis)));
    }

    auto shifts_i = int_vector_from_ruby(shift);
    mx::Shape shifts;
    shifts.reserve(shifts_i.size());
    for (int value : shifts_i) {
      shifts.push_back(static_cast<mx::ShapeElem>(value));
    }

    if (NIL_P(axis)) {
      return array_wrap(mx::roll(a, shifts));
    }
    if (RB_INTEGER_TYPE_P(axis)) {
      return array_wrap(mx::roll(a, shifts, NUM2INT(axis)));
    }
    return array_wrap(mx::roll(a, shifts, int_vector_from_ruby(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_stop_gradient(VALUE, VALUE array) {
  try {
    return array_wrap(mx::stop_gradient(array_unwrap(array)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_conjugate(VALUE, VALUE array) {
  try {
    return array_wrap(mx::conjugate(array_unwrap(array)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_real(VALUE, VALUE array) {
  try {
    return array_wrap(mx::real(array_unwrap(array)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_imag(VALUE, VALUE array) {
  try {
    return array_wrap(mx::imag(array_unwrap(array)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_contiguous(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE allow_col_major;
    rb_scan_args(argc, argv, "11", &array, &allow_col_major);
    const bool allow_col_major_v = NIL_P(allow_col_major) ? false : RTEST(allow_col_major);
    return array_wrap(mx::contiguous(array_unwrap(array), allow_col_major_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_view(VALUE, VALUE array, VALUE dtype) {
  try {
    auto target_dtype = optional_dtype_from_value(dtype);
    if (!target_dtype.has_value()) {
      rb_raise(rb_eArgError, "view requires a dtype");
    }
    return array_wrap(mx::view(array_unwrap(array), target_dtype.value()));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_matmul(VALUE, VALUE a, VALUE b) {
  try {
    mx::array lhs = array_unwrap(a);
    mx::array rhs = array_unwrap(b);
    return array_wrap(call_mx_array_without_gvl([&]() { return mx::matmul(lhs, rhs); }));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_addmm(int argc, VALUE* argv, VALUE) {
  try {
    VALUE c;
    VALUE a;
    VALUE b;
    VALUE alpha;
    VALUE beta;
    rb_scan_args(argc, argv, "32", &c, &a, &b, &alpha, &beta);

    const float alpha_v = NIL_P(alpha) ? 1.0f : static_cast<float>(NUM2DBL(alpha));
    const float beta_v = NIL_P(beta) ? 1.0f : static_cast<float>(NUM2DBL(beta));
    return array_wrap(mx::addmm(
        array_from_ruby(c, std::nullopt),
        array_from_ruby(a, std::nullopt),
        array_from_ruby(b, std::nullopt),
        alpha_v,
        beta_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_block_masked_mm(int argc, VALUE* argv, VALUE) {
  try {
    if (argc < 2 || argc > 6) {
      rb_raise(rb_eArgError, "block_masked_mm expects 2 to 6 arguments");
    }

    const auto a = array_from_ruby(argv[0], std::nullopt);
    const auto b = array_from_ruby(argv[1], std::nullopt);
    const int block_size =
        (argc >= 3 && !NIL_P(argv[2])) ? NUM2INT(argv[2]) : 64;

    std::optional<mx::array> mask_out = std::nullopt;
    std::optional<mx::array> mask_lhs = std::nullopt;
    std::optional<mx::array> mask_rhs = std::nullopt;

    if (argc >= 4 && !NIL_P(argv[3])) {
      mask_out = array_from_ruby(argv[3], std::nullopt);
    }
    if (argc >= 5 && !NIL_P(argv[4])) {
      mask_lhs = array_from_ruby(argv[4], std::nullopt);
    }
    if (argc >= 6 && !NIL_P(argv[5])) {
      mask_rhs = array_from_ruby(argv[5], std::nullopt);
    }

    return array_wrap(mx::block_masked_mm(
        a,
        b,
        block_size,
        mask_out,
        mask_lhs,
        mask_rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_gather_mm(int argc, VALUE* argv, VALUE) {
  try {
    if (argc < 2 || argc > 5) {
      rb_raise(rb_eArgError, "gather_mm expects 2 to 5 arguments");
    }

    const auto a = array_from_ruby(argv[0], std::nullopt);
    const auto b = array_from_ruby(argv[1], std::nullopt);
    std::optional<mx::array> lhs_indices = std::nullopt;
    std::optional<mx::array> rhs_indices = std::nullopt;

    if (argc >= 3 && !NIL_P(argv[2])) {
      lhs_indices = array_from_ruby(argv[2], std::nullopt);
    }
    if (argc >= 4 && !NIL_P(argv[3])) {
      rhs_indices = array_from_ruby(argv[3], std::nullopt);
    }

    const bool sorted_indices = (argc >= 5) ? RTEST(argv[4]) : false;
    return array_wrap(mx::gather_mm(a, b, lhs_indices, rhs_indices, sorted_indices));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_segmented_mm(VALUE, VALUE a, VALUE b, VALUE segments) {
  try {
    return array_wrap(mx::segmented_mm(
        array_from_ruby(a, std::nullopt),
        array_from_ruby(b, std::nullopt),
        array_from_ruby(segments, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_hadamard_transform(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE scale;
    rb_scan_args(argc, argv, "11", &a, &scale);
    std::optional<float> scale_v = NIL_P(scale)
        ? std::nullopt
        : std::make_optional(static_cast<float>(NUM2DBL(scale)));
    return array_wrap(mx::hadamard_transform(array_from_ruby(a, std::nullopt), scale_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_convolve(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE v;
    VALUE mode;
    rb_scan_args(argc, argv, "21", &a, &v, &mode);

    const std::string mode_v = NIL_P(mode) ? "full" : StringValueCStr(mode);
    auto lhs = array_from_ruby(a, std::nullopt);
    auto rhs = array_from_ruby(v, std::nullopt);
    if (lhs.ndim() != 1 || rhs.ndim() != 1) {
      rb_raise(rb_eArgError, "convolve inputs must be 1D");
    }
    if (lhs.size() == 0 || rhs.size() == 0) {
      rb_raise(rb_eArgError, "convolve inputs cannot be empty");
    }

    mx::array in = lhs.size() < rhs.size() ? rhs : lhs;
    mx::array wt = lhs.size() < rhs.size() ? lhs : rhs;

    const int wt_size = static_cast<int>(wt.shape(0));
    wt = mx::slice(wt, {wt_size - 1}, {-wt_size - 1}, {-1});
    in = mx::reshape(in, {1, -1, 1});
    wt = mx::reshape(wt, {1, -1, 1});

    int padding = 0;
    if (mode_v == "full") {
      padding = static_cast<int>(wt.size()) - 1;
    } else if (mode_v == "valid") {
      padding = 0;
    } else if (mode_v == "same") {
      if ((wt.size() % 2) != 0) {
        padding = static_cast<int>(wt.size() / 2);
      } else {
        const int pad_l = static_cast<int>(wt.size() / 2);
        const int pad_r = std::max(0, pad_l - 1);
        in = mx::pad(
            in,
            std::vector<std::pair<int, int>>{{0, 0}, {pad_l, pad_r}, {0, 0}},
            mx::array(0),
            "constant");
      }
    } else {
      rb_raise(rb_eArgError, "convolve mode must be one of: full, valid, same");
    }

    auto out = mx::conv1d(in, wt, 1, padding, 1, 1);
    return array_wrap(mx::reshape(out, {-1}));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_conv1d(int argc, VALUE* argv, VALUE) {
  try {
    VALUE input;
    VALUE weight;
    VALUE stride;
    VALUE padding;
    VALUE dilation;
    VALUE groups;
    rb_scan_args(argc, argv, "24", &input, &weight, &stride, &padding, &dilation, &groups);

    const int stride_v = NIL_P(stride) ? 1 : NUM2INT(stride);
    const int padding_v = NIL_P(padding) ? 0 : NUM2INT(padding);
    const int dilation_v = NIL_P(dilation) ? 1 : NUM2INT(dilation);
    const int groups_v = NIL_P(groups) ? 1 : NUM2INT(groups);

    return array_wrap(mx::conv1d(
        array_from_ruby(input, std::nullopt),
        array_from_ruby(weight, std::nullopt),
        stride_v,
        padding_v,
        dilation_v,
        groups_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_conv2d(int argc, VALUE* argv, VALUE) {
  try {
    VALUE input;
    VALUE weight;
    VALUE stride;
    VALUE padding;
    VALUE dilation;
    VALUE groups;
    rb_scan_args(argc, argv, "24", &input, &weight, &stride, &padding, &dilation, &groups);

    auto stride_v = int_pair_from_ruby_or_scalar(stride, {1, 1}, "stride");
    auto padding_v = int_pair_from_ruby_or_scalar(padding, {0, 0}, "padding");
    auto dilation_v = int_pair_from_ruby_or_scalar(dilation, {1, 1}, "dilation");
    const int groups_v = NIL_P(groups) ? 1 : NUM2INT(groups);

    return array_wrap(mx::conv2d(
        array_from_ruby(input, std::nullopt),
        array_from_ruby(weight, std::nullopt),
        stride_v,
        padding_v,
        dilation_v,
        groups_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_conv3d(int argc, VALUE* argv, VALUE) {
  try {
    VALUE input;
    VALUE weight;
    VALUE stride;
    VALUE padding;
    VALUE dilation;
    VALUE groups;
    rb_scan_args(argc, argv, "24", &input, &weight, &stride, &padding, &dilation, &groups);

    auto stride_v = int_triple_from_ruby_or_scalar(stride, {1, 1, 1}, "stride");
    auto padding_v = int_triple_from_ruby_or_scalar(padding, {0, 0, 0}, "padding");
    auto dilation_v = int_triple_from_ruby_or_scalar(dilation, {1, 1, 1}, "dilation");
    const int groups_v = NIL_P(groups) ? 1 : NUM2INT(groups);

    return array_wrap(mx::conv3d(
        array_from_ruby(input, std::nullopt),
        array_from_ruby(weight, std::nullopt),
        stride_v,
        padding_v,
        dilation_v,
        groups_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_conv_transpose1d(int argc, VALUE* argv, VALUE) {
  try {
    VALUE input;
    VALUE weight;
    VALUE stride;
    VALUE padding;
    VALUE dilation;
    VALUE output_padding;
    VALUE groups;
    rb_scan_args(
        argc,
        argv,
        "25",
        &input,
        &weight,
        &stride,
        &padding,
        &dilation,
        &output_padding,
        &groups);

    const int stride_v = NIL_P(stride) ? 1 : NUM2INT(stride);
    const int padding_v = NIL_P(padding) ? 0 : NUM2INT(padding);
    const int dilation_v = NIL_P(dilation) ? 1 : NUM2INT(dilation);
    const int output_padding_v = NIL_P(output_padding) ? 0 : NUM2INT(output_padding);
    const int groups_v = NIL_P(groups) ? 1 : NUM2INT(groups);

    return array_wrap(mx::conv_transpose1d(
        array_from_ruby(input, std::nullopt),
        array_from_ruby(weight, std::nullopt),
        stride_v,
        padding_v,
        dilation_v,
        output_padding_v,
        groups_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_conv_transpose2d(int argc, VALUE* argv, VALUE) {
  try {
    VALUE input;
    VALUE weight;
    VALUE stride;
    VALUE padding;
    VALUE dilation;
    VALUE output_padding;
    VALUE groups;
    rb_scan_args(
        argc,
        argv,
        "25",
        &input,
        &weight,
        &stride,
        &padding,
        &dilation,
        &output_padding,
        &groups);

    auto stride_v = int_pair_from_ruby_or_scalar(stride, {1, 1}, "stride");
    auto padding_v = int_pair_from_ruby_or_scalar(padding, {0, 0}, "padding");
    auto dilation_v = int_pair_from_ruby_or_scalar(dilation, {1, 1}, "dilation");
    auto output_padding_v =
        int_pair_from_ruby_or_scalar(output_padding, {0, 0}, "output_padding");
    const int groups_v = NIL_P(groups) ? 1 : NUM2INT(groups);

    return array_wrap(mx::conv_transpose2d(
        array_from_ruby(input, std::nullopt),
        array_from_ruby(weight, std::nullopt),
        stride_v,
        padding_v,
        dilation_v,
        output_padding_v,
        groups_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_conv_transpose3d(int argc, VALUE* argv, VALUE) {
  try {
    VALUE input;
    VALUE weight;
    VALUE stride;
    VALUE padding;
    VALUE dilation;
    VALUE output_padding;
    VALUE groups;
    rb_scan_args(
        argc,
        argv,
        "25",
        &input,
        &weight,
        &stride,
        &padding,
        &dilation,
        &output_padding,
        &groups);

    auto stride_v = int_triple_from_ruby_or_scalar(stride, {1, 1, 1}, "stride");
    auto padding_v = int_triple_from_ruby_or_scalar(padding, {0, 0, 0}, "padding");
    auto dilation_v = int_triple_from_ruby_or_scalar(dilation, {1, 1, 1}, "dilation");
    auto output_padding_v =
        int_triple_from_ruby_or_scalar(output_padding, {0, 0, 0}, "output_padding");
    const int groups_v = NIL_P(groups) ? 1 : NUM2INT(groups);

    return array_wrap(mx::conv_transpose3d(
        array_from_ruby(input, std::nullopt),
        array_from_ruby(weight, std::nullopt),
        stride_v,
        padding_v,
        dilation_v,
        output_padding_v,
        groups_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_conv_general(int argc, VALUE* argv, VALUE) {
  try {
    VALUE input;
    VALUE weight;
    VALUE stride;
    VALUE padding;
    VALUE kernel_dilation;
    VALUE input_dilation;
    VALUE groups;
    VALUE flip;
    rb_scan_args(
        argc,
        argv,
        "26",
        &input,
        &weight,
        &stride,
        &padding,
        &kernel_dilation,
        &input_dilation,
        &groups,
        &flip);

    auto stride_v = int_vector_from_ruby_or_scalar(stride, {1}, "stride");
    auto [padding_lo_v, padding_hi_v] = conv_general_padding_from_ruby(padding);
    auto kernel_dilation_v =
        int_vector_from_ruby_or_scalar(kernel_dilation, {1}, "kernel_dilation");
    auto input_dilation_v =
        int_vector_from_ruby_or_scalar(input_dilation, {1}, "input_dilation");
    const int groups_v = NIL_P(groups) ? 1 : NUM2INT(groups);
    const bool flip_v = NIL_P(flip) ? false : RTEST(flip);

    return array_wrap(mx::conv_general(
        array_from_ruby(input, std::nullopt),
        array_from_ruby(weight, std::nullopt),
        std::move(stride_v),
        std::move(padding_lo_v),
        std::move(padding_hi_v),
        std::move(kernel_dilation_v),
        std::move(input_dilation_v),
        groups_v,
        flip_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_quantized_matmul(int argc, VALUE* argv, VALUE) {
  try {
    if (argc != 10) {
      rb_raise(rb_eArgError, "quantized_matmul expects 3 to 10 arguments");
    }

    const auto x = array_from_ruby(argv[0], std::nullopt);
    const auto w = array_from_ruby(argv[1], std::nullopt);
    const auto scales = array_from_ruby(argv[2], std::nullopt);

    std::optional<mx::array> biases = std::nullopt;
    bool transpose = true;
    std::optional<int> group_size = std::nullopt;
    std::optional<int> bits = std::nullopt;
    std::string mode = "affine";

    if (argc >= 4 && !NIL_P(argv[3])) {
      biases = array_from_ruby(argv[3], std::nullopt);
    }
    if (argc >= 5 && !NIL_P(argv[4])) {
      transpose = RTEST(argv[4]);
    }
    if (argc >= 6 && !NIL_P(argv[5])) {
      group_size = NUM2INT(argv[5]);
    }
    if (argc >= 7 && !NIL_P(argv[6])) {
      bits = NUM2INT(argv[6]);
    }
    if (argc >= 8 && !NIL_P(argv[7])) {
      mode = StringValueCStr(argv[7]);
    }

    auto global_scale = optional_array_from_value(argv[8]);
    auto stream = stream_or_device_from_value(argv[9]);
    return array_wrap(
        mx::quantized_matmul(
            x,
            w,
            scales,
            biases,
            transpose,
            group_size,
            bits,
            mode,
            global_scale,
            stream));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_quantize(int argc, VALUE* argv, VALUE) {
  try {
    if (argc != 6) {
      rb_raise(rb_eArgError, "quantize expects 1 to 6 arguments");
    }

    const auto w = array_from_ruby(argv[0], std::nullopt);
    std::optional<int> group_size = std::nullopt;
    std::optional<int> bits = std::nullopt;
    std::string mode = "affine";

    if (argc >= 2 && !NIL_P(argv[1])) {
      group_size = NUM2INT(argv[1]);
    }
    if (argc >= 3 && !NIL_P(argv[2])) {
      bits = NUM2INT(argv[2]);
    }
    if (argc >= 4 && !NIL_P(argv[3])) {
      mode = StringValueCStr(argv[3]);
    }

    auto global_scale = optional_array_from_value(argv[4]);
    auto stream = stream_or_device_from_value(argv[5]);
    return ruby_array_of_arrays(
        mx::quantize(w, group_size, bits, mode, global_scale, stream));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_dequantize(int argc, VALUE* argv, VALUE) {
  try {
    if (argc != 9) {
      rb_raise(rb_eArgError, "dequantize expects 2 to 9 arguments");
    }

    const auto w = array_from_ruby(argv[0], std::nullopt);
    const auto scales = array_from_ruby(argv[1], std::nullopt);
    std::optional<mx::array> biases = std::nullopt;
    std::optional<int> group_size = std::nullopt;
    std::optional<int> bits = std::nullopt;
    std::string mode = "affine";
    std::optional<mx::Dtype> dtype = std::nullopt;

    if (argc >= 3 && !NIL_P(argv[2])) {
      biases = array_from_ruby(argv[2], std::nullopt);
    }
    if (argc >= 4 && !NIL_P(argv[3])) {
      group_size = NUM2INT(argv[3]);
    }
    if (argc >= 5 && !NIL_P(argv[4])) {
      bits = NUM2INT(argv[4]);
    }
    if (argc >= 6 && !NIL_P(argv[5])) {
      mode = StringValueCStr(argv[5]);
    }
    if (argc >= 7) {
      dtype = optional_dtype_from_value(argv[6]);
    }

    auto global_scale = optional_array_from_value(argv[7]);
    auto stream = stream_or_device_from_value(argv[8]);
    return array_wrap(
        mx::dequantize(
            w,
            scales,
            biases,
            group_size,
            bits,
            mode,
            global_scale,
            dtype,
            stream));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_from_fp8(int argc, VALUE* argv, VALUE) {
  try {
    VALUE x;
    VALUE dtype;
    rb_scan_args(argc, argv, "11", &x, &dtype);
    auto target_dtype = optional_dtype_from_value(dtype).value_or(mx::bfloat16);
    return array_wrap(mx::from_fp8(array_from_ruby(x, std::nullopt), target_dtype));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_to_fp8(VALUE, VALUE x) {
  try {
    return array_wrap(mx::to_fp8(array_from_ruby(x, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_qqmm(int argc, VALUE* argv, VALUE) {
  try {
    if (argc != 9) {
      rb_raise(rb_eArgError, "qqmm expects 2 to 9 arguments");
    }

    const auto x = array_from_ruby(argv[0], std::nullopt);
    const auto w = array_from_ruby(argv[1], std::nullopt);
    std::optional<mx::array> scales = std::nullopt;
    std::optional<int> group_size = std::nullopt;
    std::optional<int> bits = std::nullopt;
    std::string mode = "nvfp4";

    if (argc >= 3 && !NIL_P(argv[2])) {
      scales = array_from_ruby(argv[2], std::nullopt);
    }
    if (argc >= 4 && !NIL_P(argv[3])) {
      group_size = NUM2INT(argv[3]);
    }
    if (argc >= 5 && !NIL_P(argv[4])) {
      bits = NUM2INT(argv[4]);
    }
    if (argc >= 6 && !NIL_P(argv[5])) {
      mode = StringValueCStr(argv[5]);
    }

    auto global_scale = optional_array_from_value(argv[6]);
    auto stream = stream_or_device_from_value(argv[8]);
    return array_wrap(
        mx::qqmm(
            x,
            w,
            scales,
            group_size,
            bits,
            mode,
            global_scale,
            optional_array_from_value(argv[7]),
            stream));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_gather_qmm(int argc, VALUE* argv, VALUE) {
  try {
    if (argc != 13) {
      rb_raise(rb_eArgError, "gather_qmm expects 3 to 13 arguments");
    }

    const auto x = array_from_ruby(argv[0], std::nullopt);
    const auto w = array_from_ruby(argv[1], std::nullopt);
    const auto scales = array_from_ruby(argv[2], std::nullopt);

    std::optional<mx::array> biases = std::nullopt;
    std::optional<mx::array> lhs_indices = std::nullopt;
    std::optional<mx::array> rhs_indices = std::nullopt;
    bool transpose = true;
    std::optional<int> group_size = std::nullopt;
    std::optional<int> bits = std::nullopt;
    std::string mode = "affine";
    bool sorted_indices = false;

    if (argc >= 4 && !NIL_P(argv[3])) {
      biases = array_from_ruby(argv[3], std::nullopt);
    }
    if (argc >= 5 && !NIL_P(argv[4])) {
      lhs_indices = array_from_ruby(argv[4], std::nullopt);
    }
    if (argc >= 6 && !NIL_P(argv[5])) {
      rhs_indices = array_from_ruby(argv[5], std::nullopt);
    }
    if (argc >= 7 && !NIL_P(argv[6])) {
      transpose = RTEST(argv[6]);
    }
    if (argc >= 8 && !NIL_P(argv[7])) {
      group_size = NUM2INT(argv[7]);
    }
    if (argc >= 9 && !NIL_P(argv[8])) {
      bits = NUM2INT(argv[8]);
    }
    if (argc >= 10 && !NIL_P(argv[9])) {
      mode = StringValueCStr(argv[9]);
    }
    if (argc >= 11 && !NIL_P(argv[10])) {
      sorted_indices = RTEST(argv[10]);
    }

    auto global_scale = optional_array_from_value(argv[11]);
    auto stream = stream_or_device_from_value(argv[12]);
    return array_wrap(
        mx::gather_qmm(
            x,
            w,
            scales,
            biases,
            lhs_indices,
            rhs_indices,
            transpose,
            group_size,
            bits,
            mode,
            global_scale,
            sorted_indices,
            stream));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_depends(VALUE, VALUE inputs, VALUE dependencies) {
  try {
    bool return_scalar = false;
    auto input_arrays = array_sequence_from_ruby(inputs, &return_scalar);
    auto dep_arrays = array_sequence_from_ruby(dependencies, nullptr);
    auto out = mx::depends(input_arrays, dep_arrays);
    if (return_scalar) {
      return array_wrap(out.at(0));
    }
    return ruby_array_of_arrays(out);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_save(VALUE, VALUE file, VALUE array) {
  try {
    const std::string file_v = string_from_ruby(file);
    mx::array array_v = array_unwrap(array);

    struct CoreSavePayload {
      const std::string* file;
      const mx::array* array;
      std::exception_ptr error;
    };
    auto core_save_without_gvl = [](void* arg) -> void* {
      auto* payload = reinterpret_cast<CoreSavePayload*>(arg);
      try {
        mx::save(*payload->file, *payload->array);
      } catch (...) {
        payload->error = std::current_exception();
      }
      return nullptr;
    };

    CoreSavePayload payload{&file_v, &array_v, nullptr};
    // Saving a lazy array can invoke the CPU compiler, just like core_eval.
    rb_thread_call_without_gvl(core_save_without_gvl, &payload, nullptr, nullptr);
    rethrow_captured_exception(payload.error);
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static std::string infer_load_format(const std::string& file) {
  auto dot = file.find_last_of('.');
  if (dot == std::string::npos || dot == file.size() - 1) {
    rb_raise(rb_eArgError, "could not infer load format from file extension");
  }
  return file.substr(dot + 1);
}

static VALUE core_load(int argc, VALUE* argv, VALUE) {
  try {
    VALUE file;
    VALUE format;
    VALUE return_metadata;
    rb_scan_args(argc, argv, "12", &file, &format, &return_metadata);

    const std::string file_v = string_from_ruby(file);
    std::string format_v = NIL_P(format) ? infer_load_format(file_v) : string_from_ruby(format);
    const bool return_metadata_v = NIL_P(return_metadata) ? false : RTEST(return_metadata);

    if (format_v == "npy") {
      if (return_metadata_v) {
        rb_raise(rb_eArgError, "metadata not supported for format npy");
      }

      struct CoreLoadNpyPayload {
        const std::string* file;
        mx::array output;
        std::exception_ptr error;
      };
      auto core_load_npy_without_gvl = [](void* arg) -> void* {
        auto* payload = reinterpret_cast<CoreLoadNpyPayload*>(arg);
        try {
          payload->output = mx::load(*payload->file);
        } catch (...) {
          payload->error = std::current_exception();
        }
        return nullptr;
      };

      CoreLoadNpyPayload payload{&file_v, mx::array(0.0f), nullptr};
      rb_thread_call_without_gvl(core_load_npy_without_gvl, &payload, RUBY_UBF_IO, nullptr);
      rethrow_captured_exception(payload.error);
      return array_wrap(payload.output);
    }
    if (format_v == "safetensors") {
      auto [arrays, metadata] = mx::load_safetensors(file_v);
      VALUE ruby_arrays = ruby_hash_of_arrays(arrays);
      if (!return_metadata_v) {
        return ruby_arrays;
      }
      VALUE out = rb_ary_new_capa(2);
      rb_ary_push(out, ruby_arrays);
      rb_ary_push(out, ruby_hash_of_strings(metadata));
      return out;
    }
    if (format_v == "gguf") {
      auto [arrays, metadata] = mx::load_gguf(file_v);
      VALUE ruby_arrays = ruby_hash_of_arrays(arrays);
      if (!return_metadata_v) {
        return ruby_arrays;
      }
      VALUE out = rb_ary_new_capa(2);
      rb_ary_push(out, ruby_arrays);
      rb_ary_push(out, ruby_hash_of_gguf_metadata(metadata));
      return out;
    }

    rb_raise(rb_eArgError, "unknown load format");
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_save_safetensors(int argc, VALUE* argv, VALUE) {
  try {
    VALUE file;
    VALUE arrays;
    VALUE metadata;
    rb_scan_args(argc, argv, "21", &file, &arrays, &metadata);

    mx::save_safetensors(
        string_from_ruby(file),
        array_map_from_ruby_hash(arrays),
        string_map_from_ruby_hash(metadata));
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_save_gguf(int argc, VALUE* argv, VALUE) {
  try {
    VALUE file;
    VALUE arrays;
    VALUE metadata;
    rb_scan_args(argc, argv, "21", &file, &arrays, &metadata);

    mx::save_gguf(
        string_from_ruby(file),
        array_map_from_ruby_hash(arrays),
        gguf_meta_map_from_ruby_hash(metadata));
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_inner(VALUE, VALUE a, VALUE b) {
  try {
    return array_wrap(mx::inner(array_unwrap(a), array_unwrap(b)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_outer(VALUE, VALUE a, VALUE b) {
  try {
    return array_wrap(mx::outer(array_unwrap(a), array_unwrap(b)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_tensordot(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE b;
    VALUE axes;
    rb_scan_args(argc, argv, "21", &a, &b, &axes);

    auto lhs = array_unwrap(a);
    auto rhs = array_unwrap(b);
    if (NIL_P(axes)) {
      return array_wrap(mx::tensordot(lhs, rhs, 2));
    }
    if (RB_INTEGER_TYPE_P(axes)) {
      return array_wrap(mx::tensordot(lhs, rhs, NUM2INT(axes)));
    }
    if (!RB_TYPE_P(axes, T_ARRAY) || RARRAY_LEN(axes) != 2) {
      rb_raise(rb_eTypeError, "axes must be an integer or [lhs_axes, rhs_axes]");
    }
    VALUE lhs_axes = rb_ary_entry(axes, 0);
    VALUE rhs_axes = rb_ary_entry(axes, 1);
    return array_wrap(mx::tensordot(lhs, rhs, int_vector_from_ruby(lhs_axes), int_vector_from_ruby(rhs_axes)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_einsum(int argc, VALUE* argv, VALUE) {
  try {
    if (argc < 2) {
      rb_raise(rb_eArgError, "einsum expects a subscripts string and at least one operand");
    }

    const std::string subscripts = StringValueCStr(argv[0]);
    std::vector<mx::array> operands;
    operands.reserve(static_cast<size_t>(argc - 1));
    for (int i = 1; i < argc; ++i) {
      operands.push_back(array_unwrap(argv[i]));
    }
    return array_wrap(mx::einsum(subscripts, operands));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_einsum_path(int argc, VALUE* argv, VALUE) {
  try {
    if (argc < 2) {
      rb_raise(rb_eArgError, "einsum_path expects a subscripts string and at least one operand");
    }

    const std::string subscripts = StringValueCStr(argv[0]);
    std::vector<mx::array> operands;
    operands.reserve(static_cast<size_t>(argc - 1));
    for (int i = 1; i < argc; ++i) {
      operands.push_back(array_unwrap(argv[i]));
    }

    auto [path, summary] = mx::einsum_path(subscripts, operands);
    VALUE ruby_path = rb_ary_new_capa(static_cast<long>(path.size()));
    for (const auto& step : path) {
      VALUE item = rb_ary_new_capa(static_cast<long>(step.size()));
      for (int index : step) {
        rb_ary_push(item, INT2NUM(index));
      }
      rb_ary_push(ruby_path, item);
    }

    VALUE out = rb_ary_new_capa(2);
    rb_ary_push(out, ruby_path);
    rb_ary_push(out, rb_utf8_str_new(summary.c_str(), static_cast<long>(summary.size())));
    return out;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_kron(VALUE, VALUE a, VALUE b) {
  try {
    return array_wrap(mx::kron(array_unwrap(a), array_unwrap(b)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_diagonal(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE offset;
    VALUE axis1;
    VALUE axis2;
    VALUE stream;
    rb_scan_args(argc, argv, "14", &array, &offset, &axis1, &axis2, &stream);

    const int offset_v = NIL_P(offset) ? 0 : NUM2INT(offset);
    const int axis1_v = NIL_P(axis1) ? 0 : NUM2INT(axis1);
    const int axis2_v = NIL_P(axis2) ? 1 : NUM2INT(axis2);
    return array_wrap(
        mx::diagonal(
            array_unwrap(array),
            offset_v,
            axis1_v,
            axis2_v,
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_diag(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE k;
    rb_scan_args(argc, argv, "11", &array, &k);
    const int k_v = NIL_P(k) ? 0 : NUM2INT(k);
    return array_wrap(mx::diag(array_unwrap(array), k_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_trace(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE offset;
    VALUE axis1;
    VALUE axis2;
    VALUE stream, dtype;
    rb_scan_args(
        argc, argv, "15", &array, &offset, &axis1, &axis2, &dtype, &stream);
    auto a = array_unwrap(array);

    const int offset_v = NIL_P(offset) ? 0 : NUM2INT(offset);
    const int axis1_v = NIL_P(axis1) ? 0 : NUM2INT(axis1);
    const int axis2_v = NIL_P(axis2) ? 1 : NUM2INT(axis2);
    auto s = stream_or_device_from_value(stream);
    auto dt = optional_dtype_from_value(dtype);
    return array_wrap(
        dt ? mx::trace(a, offset_v, axis1_v, axis2_v, *dt, s)
           : mx::trace(a, offset_v, axis1_v, axis2_v, s));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_broadcast_to(VALUE, VALUE array, VALUE shape) {
  try {
    return array_wrap(mx::broadcast_to(array_unwrap(array), shape_from_ruby(shape)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_broadcast_arrays(VALUE, VALUE arrays) {
  try {
    auto values = array_vector_from_ruby(arrays);
    return ruby_array_of_arrays(mx::broadcast_arrays(values));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_reshape(VALUE, VALUE array, VALUE shape) {
  try {
    return array_wrap(
        mx::reshape(array_unwrap(array), shape_from_ruby(shape, true)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_flatten(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE start_axis;
    VALUE end_axis;
    rb_scan_args(argc, argv, "12", &array, &start_axis, &end_axis);

    auto a = array_unwrap(array);
    if (NIL_P(start_axis) && NIL_P(end_axis)) {
      return array_wrap(mx::flatten(a));
    }

    const int start_v = NIL_P(start_axis) ? 0 : NUM2INT(start_axis);
    const int end_v = NIL_P(end_axis) ? -1 : NUM2INT(end_axis);
    return array_wrap(mx::flatten(a, start_v, end_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_transpose(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axes;
    rb_scan_args(argc, argv, "11", &array, &axes);
    auto a = array_unwrap(array);
    if (NIL_P(axes)) {
      return array_wrap(mx::transpose(a));
    }
    return array_wrap(mx::transpose(a, int_vector_from_ruby(axes)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_permute_dims(int argc, VALUE* argv, VALUE self) {
  return core_transpose(argc, argv, self);
}

static VALUE core_squeeze(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    rb_scan_args(argc, argv, "11", &array, &axis);
    auto a = array_unwrap(array);

    if (NIL_P(axis)) {
      return array_wrap(mx::squeeze(a));
    }
    if (RB_INTEGER_TYPE_P(axis)) {
      return array_wrap(mx::squeeze(a, NUM2INT(axis)));
    }
    return array_wrap(mx::squeeze(a, int_vector_from_ruby(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_expand_dims(VALUE, VALUE array, VALUE axis) {
  try {
    auto a = array_unwrap(array);
    if (RB_INTEGER_TYPE_P(axis)) {
      return array_wrap(mx::expand_dims(a, NUM2INT(axis)));
    }
    return array_wrap(mx::expand_dims(a, int_vector_from_ruby(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_atleast_1d(VALUE, VALUE array) {
  try {
    return array_wrap(mx::atleast_1d(array_unwrap(array)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_atleast_2d(VALUE, VALUE array) {
  try {
    return array_wrap(mx::atleast_2d(array_unwrap(array)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_atleast_3d(VALUE, VALUE array) {
  try {
    return array_wrap(mx::atleast_3d(array_unwrap(array)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_moveaxis(VALUE, VALUE array, VALUE source, VALUE destination) {
  try {
    return array_wrap(mx::moveaxis(array_unwrap(array), NUM2INT(source), NUM2INT(destination)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_swapaxes(VALUE, VALUE array, VALUE axis1, VALUE axis2) {
  try {
    return array_wrap(mx::swapaxes(array_unwrap(array), NUM2INT(axis1), NUM2INT(axis2)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_sum(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE keepdims;
    VALUE stream;
    rb_scan_args(argc, argv, "13", &array, &axis, &keepdims, &stream);
    const bool keepdims_v = NIL_P(keepdims) ? false : RTEST(keepdims);

    auto a = array_unwrap(array);
    if (NIL_P(axis)) {
      return array_wrap(
          mx::sum(a, keepdims_v, stream_or_device_from_value(stream)));
    }
    if (RB_INTEGER_TYPE_P(axis)) {
      return array_wrap(
          mx::sum(
              a,
              NUM2INT(axis),
              keepdims_v,
              stream_or_device_from_value(stream)));
    }
    return array_wrap(
        mx::sum(
            a,
            int_vector_from_ruby(axis),
            keepdims_v,
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_mean(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE keepdims;
    VALUE stream;
    rb_scan_args(argc, argv, "13", &array, &axis, &keepdims, &stream);
    auto a = array_unwrap(array);
    auto axes = optional_axis_vector_from_value(axis);
    auto s = stream_or_device_from_value(stream);
    return array_wrap(
        axes ? mx::mean(a, *axes, RTEST(keepdims), s)
             : mx::mean(a, RTEST(keepdims), s));
  } catch (const std::invalid_argument& error) {
    rb_raise(rb_eArgError, "%s", error.what());
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_all(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE keepdims;
    VALUE stream;
    rb_scan_args(argc, argv, "13", &array, &axis, &keepdims, &stream);
    const bool keepdims_v = NIL_P(keepdims) ? false : RTEST(keepdims);

    auto a = array_unwrap(array);
    if (NIL_P(axis)) {
      return array_wrap(
          mx::all(a, keepdims_v, stream_or_device_from_value(stream)));
    }
    if (RB_INTEGER_TYPE_P(axis)) {
      return array_wrap(
          mx::all(
              a,
              NUM2INT(axis),
              keepdims_v,
              stream_or_device_from_value(stream)));
    }
    return array_wrap(
        mx::all(
            a,
            int_vector_from_ruby(axis),
            keepdims_v,
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_any(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE keepdims;
    VALUE stream;
    rb_scan_args(argc, argv, "13", &array, &axis, &keepdims, &stream);
    const bool keepdims_v = NIL_P(keepdims) ? false : RTEST(keepdims);

    auto a = array_unwrap(array);
    if (NIL_P(axis)) {
      return array_wrap(
          mx::any(a, keepdims_v, stream_or_device_from_value(stream)));
    }
    if (RB_INTEGER_TYPE_P(axis)) {
      return array_wrap(
          mx::any(
              a,
              NUM2INT(axis),
              keepdims_v,
              stream_or_device_from_value(stream)));
    }
    return array_wrap(
        mx::any(
            a,
            int_vector_from_ruby(axis),
            keepdims_v,
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_softmax(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE precise;
    VALUE stream;
    rb_scan_args(argc, argv, "13", &array, &axis, &precise, &stream);
    const bool precise_v = NIL_P(precise) ? false : RTEST(precise);
    auto a = array_unwrap(array);

    if (NIL_P(axis)) {
      return array_wrap(
          mx::softmax(a, precise_v, stream_or_device_from_value(stream)));
    }
    if (RB_INTEGER_TYPE_P(axis)) {
      return array_wrap(
          mx::softmax(
              a,
              NUM2INT(axis),
              precise_v,
              stream_or_device_from_value(stream)));
    }
    return array_wrap(
        mx::softmax(
            a,
            int_vector_from_ruby(axis),
            precise_v,
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_sort(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    rb_scan_args(argc, argv, "11", &array, &axis);

    auto a = array_unwrap(array);
    if (NIL_P(axis)) {
      return array_wrap(mx::sort(a));
    }
    return array_wrap(mx::sort(a, NUM2INT(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_argsort(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    rb_scan_args(argc, argv, "11", &array, &axis);

    auto a = array_unwrap(array);
    if (NIL_P(axis)) {
      return array_wrap(mx::argsort(a));
    }
    return array_wrap(mx::argsort(a, NUM2INT(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_topk(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE k;
    VALUE axis;
    rb_scan_args(argc, argv, "21", &array, &k, &axis);

    auto a = array_unwrap(array);
    const int k_v = NUM2INT(k);
    if (NIL_P(axis)) {
      return array_wrap(mx::topk(a, k_v));
    }
    return array_wrap(mx::topk(a, k_v, NUM2INT(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_partition(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE kth;
    VALUE axis;
    rb_scan_args(argc, argv, "21", &array, &kth, &axis);

    auto a = array_unwrap(array);
    const int kth_v = NUM2INT(kth);
    if (NIL_P(axis)) {
      return array_wrap(mx::partition(a, kth_v));
    }
    return array_wrap(mx::partition(a, kth_v, NUM2INT(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_argpartition(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE kth;
    VALUE axis;
    rb_scan_args(argc, argv, "21", &array, &kth, &axis);

    auto a = array_unwrap(array);
    const int kth_v = NUM2INT(kth);
    if (NIL_P(axis)) {
      return array_wrap(mx::argpartition(a, kth_v));
    }
    return array_wrap(mx::argpartition(a, kth_v, NUM2INT(axis)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_max(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE keepdims;
    VALUE stream;
    rb_scan_args(argc, argv, "13", &array, &axis, &keepdims, &stream);
    const bool keepdims_v = NIL_P(keepdims) ? false : RTEST(keepdims);

    auto a = array_unwrap(array);
    if (NIL_P(axis)) {
      return array_wrap(
          mx::max(a, keepdims_v, stream_or_device_from_value(stream)));
    }
    if (RB_INTEGER_TYPE_P(axis)) {
      return array_wrap(
          mx::max(
              a,
              NUM2INT(axis),
              keepdims_v,
              stream_or_device_from_value(stream)));
    }
    return array_wrap(
        mx::max(
            a,
            int_vector_from_ruby(axis),
            keepdims_v,
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_min(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE keepdims;
    VALUE stream;
    rb_scan_args(argc, argv, "13", &array, &axis, &keepdims, &stream);
    const bool keepdims_v = NIL_P(keepdims) ? false : RTEST(keepdims);

    auto a = array_unwrap(array);
    if (NIL_P(axis)) {
      return array_wrap(
          mx::min(a, keepdims_v, stream_or_device_from_value(stream)));
    }
    if (RB_INTEGER_TYPE_P(axis)) {
      return array_wrap(
          mx::min(
              a,
              NUM2INT(axis),
              keepdims_v,
              stream_or_device_from_value(stream)));
    }
    return array_wrap(
        mx::min(
            a,
            int_vector_from_ruby(axis),
            keepdims_v,
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_argmax(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE keepdims;
    VALUE stream;
    rb_scan_args(argc, argv, "13", &array, &axis, &keepdims, &stream);
    const bool keepdims_v = NIL_P(keepdims) ? false : RTEST(keepdims);

    auto a = array_unwrap(array);
    if (NIL_P(axis)) {
      return array_wrap(
          mx::argmax(a, keepdims_v, stream_or_device_from_value(stream)));
    }
    if (!RB_INTEGER_TYPE_P(axis)) {
      rb_raise(rb_eTypeError, "axis must be an integer for argmax");
    }
    return array_wrap(
        mx::argmax(
            a, NUM2INT(axis), keepdims_v, stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_argmin(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE keepdims;
    VALUE stream;
    rb_scan_args(argc, argv, "13", &array, &axis, &keepdims, &stream);
    const bool keepdims_v = NIL_P(keepdims) ? false : RTEST(keepdims);

    auto a = array_unwrap(array);
    if (NIL_P(axis)) {
      return array_wrap(
          mx::argmin(a, keepdims_v, stream_or_device_from_value(stream)));
    }
    if (!RB_INTEGER_TYPE_P(axis)) {
      rb_raise(rb_eTypeError, "axis must be an integer for argmin");
    }
    return array_wrap(
        mx::argmin(
            a, NUM2INT(axis), keepdims_v, stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_prod(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE keepdims;
    VALUE stream;
    rb_scan_args(argc, argv, "13", &array, &axis, &keepdims, &stream);
    const bool keepdims_v = NIL_P(keepdims) ? false : RTEST(keepdims);

    auto a = array_unwrap(array);
    if (NIL_P(axis)) {
      return array_wrap(
          mx::prod(a, keepdims_v, stream_or_device_from_value(stream)));
    }
    if (RB_INTEGER_TYPE_P(axis)) {
      return array_wrap(
          mx::prod(
              a,
              NUM2INT(axis),
              keepdims_v,
              stream_or_device_from_value(stream)));
    }
    return array_wrap(
        mx::prod(
            a,
            int_vector_from_ruby(axis),
            keepdims_v,
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_cumsum(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE reverse;
    VALUE inclusive;
    VALUE dtype, stream;
    rb_scan_args(
        argc, argv, "15", &array, &axis, &reverse, &inclusive, &dtype, &stream);

    const bool reverse_v = NIL_P(reverse) ? false : RTEST(reverse);
    const bool inclusive_v = NIL_P(inclusive) ? true : RTEST(inclusive);
    auto a = array_unwrap(array);

    if (NIL_P(axis)) {
      auto flat =
          mx::reshape(a, mx::Shape{-1}, stream_or_device_from_value(stream));
      return array_wrap(
          mx::cumsum(
              flat,
              0,
              reverse_v,
              inclusive_v,
              optional_dtype_from_value(dtype),
              stream_or_device_from_value(stream)));
    }
    return array_wrap(
        mx::cumsum(
            a,
            NUM2INT(axis),
            reverse_v,
            inclusive_v,
            optional_dtype_from_value(dtype),
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_cumprod(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE reverse;
    VALUE inclusive;
    VALUE dtype, stream;
    rb_scan_args(
        argc, argv, "15", &array, &axis, &reverse, &inclusive, &dtype, &stream);

    const bool reverse_v = NIL_P(reverse) ? false : RTEST(reverse);
    const bool inclusive_v = NIL_P(inclusive) ? true : RTEST(inclusive);
    auto a = array_unwrap(array);

    if (NIL_P(axis)) {
      auto flat =
          mx::reshape(a, mx::Shape{-1}, stream_or_device_from_value(stream));
      return array_wrap(
          mx::cumprod(
              flat,
              0,
              reverse_v,
              inclusive_v,
              optional_dtype_from_value(dtype),
              stream_or_device_from_value(stream)));
    }
    return array_wrap(
        mx::cumprod(
            a,
            NUM2INT(axis),
            reverse_v,
            inclusive_v,
            optional_dtype_from_value(dtype),
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_cummax(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE reverse;
    VALUE inclusive;
    rb_scan_args(argc, argv, "13", &array, &axis, &reverse, &inclusive);

    const bool reverse_v = NIL_P(reverse) ? false : RTEST(reverse);
    const bool inclusive_v = NIL_P(inclusive) ? true : RTEST(inclusive);
    auto a = array_unwrap(array);

    if (NIL_P(axis)) {
      auto flat = mx::reshape(a, mx::Shape{-1});
      return array_wrap(mx::cummax(flat, 0, reverse_v, inclusive_v));
    }
    return array_wrap(mx::cummax(a, NUM2INT(axis), reverse_v, inclusive_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_cummin(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE reverse;
    VALUE inclusive;
    rb_scan_args(argc, argv, "13", &array, &axis, &reverse, &inclusive);

    const bool reverse_v = NIL_P(reverse) ? false : RTEST(reverse);
    const bool inclusive_v = NIL_P(inclusive) ? true : RTEST(inclusive);
    auto a = array_unwrap(array);

    if (NIL_P(axis)) {
      auto flat = mx::reshape(a, mx::Shape{-1});
      return array_wrap(mx::cummin(flat, 0, reverse_v, inclusive_v));
    }
    return array_wrap(mx::cummin(a, NUM2INT(axis), reverse_v, inclusive_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_var(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE keepdims;
    VALUE ddof;
    VALUE stream;
    rb_scan_args(argc, argv, "14", &array, &axis, &keepdims, &ddof, &stream);

    const bool keepdims_v = NIL_P(keepdims) ? false : RTEST(keepdims);
    const int ddof_v = NIL_P(ddof) ? 0 : NUM2INT(ddof);
    auto a = array_unwrap(array);

    if (NIL_P(axis)) {
      return array_wrap(
          mx::var(a, keepdims_v, ddof_v, stream_or_device_from_value(stream)));
    }
    if (RB_INTEGER_TYPE_P(axis)) {
      return array_wrap(
          mx::var(
              a,
              NUM2INT(axis),
              keepdims_v,
              ddof_v,
              stream_or_device_from_value(stream)));
    }
    return array_wrap(
        mx::var(
            a,
            int_vector_from_ruby(axis),
            keepdims_v,
            ddof_v,
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_std(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE keepdims;
    VALUE ddof;
    VALUE stream;
    rb_scan_args(argc, argv, "14", &array, &axis, &keepdims, &ddof, &stream);

    const bool keepdims_v = NIL_P(keepdims) ? false : RTEST(keepdims);
    const int ddof_v = NIL_P(ddof) ? 0 : NUM2INT(ddof);
    auto a = array_unwrap(array);

    if (NIL_P(axis)) {
      return array_wrap(
          mx::std(a, keepdims_v, ddof_v, stream_or_device_from_value(stream)));
    }
    if (RB_INTEGER_TYPE_P(axis)) {
      return array_wrap(
          mx::std(
              a,
              NUM2INT(axis),
              keepdims_v,
              ddof_v,
              stream_or_device_from_value(stream)));
    }
    return array_wrap(
        mx::std(
            a,
            int_vector_from_ruby(axis),
            keepdims_v,
            ddof_v,
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_median(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE keepdims;
    rb_scan_args(argc, argv, "12", &array, &axis, &keepdims);

    const bool keepdims_v = NIL_P(keepdims) ? false : RTEST(keepdims);
    auto a = array_unwrap(array);

    if (NIL_P(axis)) {
      return array_wrap(mx::median(a, keepdims_v));
    }
    if (RB_INTEGER_TYPE_P(axis)) {
      return array_wrap(mx::median(a, NUM2INT(axis), keepdims_v));
    }
    return array_wrap(mx::median(a, int_vector_from_ruby(axis), keepdims_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_random_seed(VALUE, VALUE seed) {
  try {
    mx::random::seed(NUM2ULL(seed));
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_random_uniform(int argc, VALUE* argv, VALUE) {
  try {
    VALUE shape;
    VALUE low;
    VALUE high;
    VALUE dtype;
    rb_scan_args(argc, argv, "13", &shape, &low, &high, &dtype);

    auto target_shape = shape_from_ruby(shape);
    auto target_dtype = optional_dtype_from_value(dtype).value_or(mx::float32);

    if (NIL_P(low) && NIL_P(high)) {
      return array_wrap(mx::random::uniform(target_shape, target_dtype));
    }

    const double lo = NIL_P(low) ? 0.0 : NUM2DBL(low);
    const double hi = NIL_P(high) ? 1.0 : NUM2DBL(high);
    return array_wrap(mx::random::uniform(lo, hi, target_shape, target_dtype));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_seed(VALUE, VALUE seed) {
  try {
    mx::random::seed(NUM2ULL(seed));
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_key(VALUE, VALUE seed) {
  try {
    return array_wrap(mx::random::key(NUM2ULL(seed)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_random_split(int argc, VALUE* argv, VALUE) {
  try {
    VALUE key;
    VALUE num;
    rb_scan_args(argc, argv, "11", &key, &num);
    auto key_v = array_from_ruby(key, std::nullopt);

    if (NIL_P(num)) {
      auto [k1, k2] = mx::random::split(key_v);
      VALUE out = rb_ary_new_capa(2);
      rb_ary_push(out, array_wrap(k1));
      rb_ary_push(out, array_wrap(k2));
      return out;
    }
    return array_wrap(mx::random::split(key_v, NUM2INT(num)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_uniform(int argc, VALUE* argv, VALUE) {
  try {
    VALUE shape;
    VALUE low;
    VALUE high;
    VALUE dtype;
    VALUE key;
    rb_scan_args(argc, argv, "14", &shape, &low, &high, &dtype, &key);

    const auto target_shape = shape_from_ruby(shape);
    const auto target_dtype = optional_dtype_from_value(dtype).value_or(mx::float32);
    const auto key_v = optional_array_from_value(key);

    if (NIL_P(low) && NIL_P(high)) {
      return array_wrap(mx::random::uniform(target_shape, target_dtype, key_v));
    }

    auto low_v = array_from_ruby(NIL_P(low) ? DBL2NUM(0.0) : low, std::nullopt);
    auto high_v = array_from_ruby(NIL_P(high) ? DBL2NUM(1.0) : high, std::nullopt);
    return array_wrap(mx::random::uniform(low_v, high_v, target_shape, target_dtype, key_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_normal(int argc, VALUE* argv, VALUE) {
  try {
    VALUE shape;
    VALUE loc;
    VALUE scale;
    VALUE dtype;
    VALUE key;
    rb_scan_args(argc, argv, "14", &shape, &loc, &scale, &dtype, &key);

    const auto target_shape = shape_from_ruby(shape);
    const auto target_dtype = optional_dtype_from_value(dtype).value_or(mx::float32);
    auto loc_v = optional_array_from_value(loc);
    auto scale_v = optional_array_from_value(scale);
    const auto key_v = optional_array_from_value(key);
    return array_wrap(mx::random::normal(target_shape, target_dtype, loc_v, scale_v, key_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_randint(int argc, VALUE* argv, VALUE) {
  try {
    VALUE low;
    VALUE high;
    VALUE shape;
    VALUE dtype;
    VALUE key;
    rb_scan_args(argc, argv, "32", &low, &high, &shape, &dtype, &key);

    const auto target_shape = shape_from_ruby(shape);
    const auto target_dtype = optional_dtype_from_value(dtype).value_or(mx::int32);
    const auto key_v = optional_array_from_value(key);
    return array_wrap(mx::random::randint(
        array_from_ruby(low, std::nullopt),
        array_from_ruby(high, std::nullopt),
        target_shape,
        target_dtype,
        key_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_bernoulli(int argc, VALUE* argv, VALUE) {
  try {
    VALUE p;
    VALUE shape;
    VALUE key;
    rb_scan_args(argc, argv, "03", &p, &shape, &key);
    const auto key_v = optional_array_from_value(key);

    if (NIL_P(p)) {
      return array_wrap(mx::random::bernoulli(key_v));
    }
    auto p_v = array_from_ruby(p, std::nullopt);
    if (NIL_P(shape)) {
      return array_wrap(mx::random::bernoulli(p_v, key_v));
    }
    return array_wrap(mx::random::bernoulli(p_v, shape_from_ruby(shape), key_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_truncated_normal(int argc, VALUE* argv, VALUE) {
  try {
    VALUE lower;
    VALUE upper;
    VALUE shape;
    VALUE dtype;
    VALUE key;
    rb_scan_args(argc, argv, "23", &lower, &upper, &shape, &dtype, &key);

    const auto lower_v = array_from_ruby(lower, std::nullopt);
    const auto upper_v = array_from_ruby(upper, std::nullopt);
    const auto dtype_v = optional_dtype_from_value(dtype).value_or(mx::float32);
    const auto key_v = optional_array_from_value(key);

    if (NIL_P(shape)) {
      return array_wrap(mx::random::truncated_normal(lower_v, upper_v, dtype_v, key_v));
    }
    return array_wrap(
        mx::random::truncated_normal(lower_v, upper_v, shape_from_ruby(shape), dtype_v, key_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_gumbel(int argc, VALUE* argv, VALUE) {
  try {
    VALUE shape;
    VALUE dtype;
    VALUE key;
    rb_scan_args(argc, argv, "12", &shape, &dtype, &key);
    auto shape_v = shape_from_ruby(shape);
    auto dtype_v = optional_dtype_from_value(dtype).value_or(mx::float32);
    auto key_v = optional_array_from_value(key);
    return array_wrap(mx::random::gumbel(shape_v, dtype_v, key_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_categorical(int argc, VALUE* argv, VALUE) {
  try {
    VALUE logits;
    VALUE axis;
    VALUE shape_or_num;
    VALUE key;
    rb_scan_args(argc, argv, "13", &logits, &axis, &shape_or_num, &key);
    const auto logits_v = array_from_ruby(logits, std::nullopt);
    const int axis_v = NIL_P(axis) ? -1 : NUM2INT(axis);
    const auto key_v = optional_array_from_value(key);

    if (NIL_P(shape_or_num)) {
      return array_wrap(mx::random::categorical(logits_v, axis_v, key_v));
    }
    if (RB_INTEGER_TYPE_P(shape_or_num)) {
      return array_wrap(mx::random::categorical(logits_v, axis_v, NUM2INT(shape_or_num), key_v));
    }
    return array_wrap(
        mx::random::categorical(logits_v, axis_v, shape_from_ruby(shape_or_num), key_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_laplace(int argc, VALUE* argv, VALUE) {
  try {
    VALUE shape;
    VALUE loc;
    VALUE scale;
    VALUE dtype;
    VALUE key;
    rb_scan_args(argc, argv, "14", &shape, &loc, &scale, &dtype, &key);
    auto shape_v = shape_from_ruby(shape);
    auto dtype_v = optional_dtype_from_value(dtype).value_or(mx::float32);
    const float loc_v = NIL_P(loc) ? 0.0f : static_cast<float>(NUM2DBL(loc));
    const float scale_v = NIL_P(scale) ? 1.0f : static_cast<float>(NUM2DBL(scale));
    auto key_v = optional_array_from_value(key);
    return array_wrap(mx::random::laplace(shape_v, dtype_v, loc_v, scale_v, key_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_permutation(int argc, VALUE* argv, VALUE) {
  try {
    VALUE x;
    VALUE axis;
    VALUE key;
    rb_scan_args(argc, argv, "12", &x, &axis, &key);
    auto key_v = optional_array_from_value(key);
    if (RB_INTEGER_TYPE_P(x)) {
      return array_wrap(mx::random::permutation(NUM2INT(x), key_v));
    }
    int axis_v = NIL_P(axis) ? 0 : NUM2INT(axis);
    return array_wrap(mx::random::permutation(array_from_ruby(x, std::nullopt), axis_v, key_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_multivariate_normal(int argc, VALUE* argv, VALUE) {
  try {
    VALUE mean;
    VALUE cov;
    VALUE shape;
    VALUE dtype;
    VALUE key;
    rb_scan_args(argc, argv, "23", &mean, &cov, &shape, &dtype, &key);

    auto mean_v = array_from_ruby(mean, std::nullopt);
    auto cov_v = array_from_ruby(cov, std::nullopt);
    auto shape_v = NIL_P(shape) ? mx::Shape{} : shape_from_ruby(shape);
    auto dtype_v = optional_dtype_from_value(dtype).value_or(mean_v.dtype());
    auto key_v = optional_array_from_value(key);
    return array_wrap(mx::random::multivariate_normal(mean_v, cov_v, shape_v, dtype_v, key_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static mxfft::FFTNorm fft_norm(VALUE value) {
  const auto name = string_from_ruby(value);
  if (name == "backward")
    return mxfft::FFTNorm::Backward;
  if (name == "ortho")
    return mxfft::FFTNorm::Ortho;
  if (name == "forward")
    return mxfft::FFTNorm::Forward;
  rb_raise(rb_eArgError, "norm must be backward, ortho or forward");
}

static std::optional<int> optional_int(VALUE value) {
  if (NIL_P(value))
    return std::nullopt;
  return NUM2INT(value);
}

static std::optional<bool> optional_bool(VALUE value) {
  if (NIL_P(value))
    return std::nullopt;
  return RTEST(value);
}

static VALUE core_fftshift(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE axes;
    VALUE stream;
    rb_scan_args(argc, argv, "12", &a, &axes, &stream);
    auto a_v = array_from_ruby(a, std::nullopt);
    auto stream_v = stream_or_device_from_value(stream);
    if (NIL_P(axes)) {
      return array_wrap(mxfft::fftshift(a_v, stream_v));
    }
    return array_wrap(
        mxfft::fftshift(
            a_v, int_vector_from_ruby_or_scalar(axes, {}, "axes"), stream_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_ifftshift(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE axes;
    VALUE stream;
    rb_scan_args(argc, argv, "12", &a, &axes, &stream);
    auto a_v = array_from_ruby(a, std::nullopt);
    auto stream_v = stream_or_device_from_value(stream);
    if (NIL_P(axes)) {
      return array_wrap(mxfft::ifftshift(a_v, stream_v));
    }
    return array_wrap(
        mxfft::ifftshift(
            a_v, int_vector_from_ruby_or_scalar(axes, {}, "axes"), stream_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_norm(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE ord;
    VALUE axis;
    VALUE keepdims;
    VALUE stream;
    rb_scan_args(argc, argv, "14", &a, &ord, &axis, &keepdims, &stream);

    auto a_v = array_from_ruby(a, std::nullopt);
    auto axis_v = optional_axis_vector_from_value(axis);
    const bool keepdims_v = RTEST(keepdims);
    auto stream_v = stream_or_device_from_value(stream);

    if (NIL_P(ord)) {
      return array_wrap(mxlinalg::norm(a_v, axis_v, keepdims_v, stream_v));
    }
    if (SYMBOL_P(ord) || RB_TYPE_P(ord, T_STRING)) {
      return array_wrap(
          mxlinalg::norm(
              a_v, string_from_ruby(ord), axis_v, keepdims_v, stream_v));
    }
    if (RB_INTEGER_TYPE_P(ord) || RB_FLOAT_TYPE_P(ord)) {
      return array_wrap(
          mxlinalg::norm(a_v, NUM2DBL(ord), axis_v, keepdims_v, stream_v));
    }

    rb_raise(
        rb_eTypeError, "ord must be nil, integer, float, symbol, or string");
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_qr(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE stream;
    rb_scan_args(argc, argv, "11", &a, &stream);
    auto stream_v = stream_or_device_from_value(stream);
    auto result = mxlinalg::qr(array_from_ruby(a, std::nullopt), stream_v);
    VALUE out = rb_ary_new_capa(2);
    rb_ary_push(out, array_wrap(result.first));
    rb_ary_push(out, array_wrap(result.second));
    return out;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_svd(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE compute_uv;
    VALUE stream;
    rb_scan_args(argc, argv, "12", &a, &compute_uv, &stream);
    const bool compute_uv_v = NIL_P(compute_uv) ? true : RTEST(compute_uv);
    auto stream_v = stream_or_device_from_value(stream);
    auto result =
        mxlinalg::svd(array_from_ruby(a, std::nullopt), compute_uv_v, stream_v);
    if (result.size() == 1) {
      return array_wrap(result.at(0));
    }
    return ruby_array_of_arrays(result);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_inv(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE stream;
    rb_scan_args(argc, argv, "11", &a, &stream);
    return array_wrap(
        mxlinalg::inv(array_from_ruby(a, std::nullopt), stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_tri_inv(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE upper;
    VALUE stream;
    rb_scan_args(argc, argv, "12", &a, &upper, &stream);
    const bool upper_v = RTEST(upper);
    return array_wrap(mxlinalg::tri_inv(
        array_from_ruby(a, std::nullopt), upper_v, stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_cholesky(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE upper;
    VALUE stream;
    rb_scan_args(argc, argv, "12", &a, &upper, &stream);
    const bool upper_v = RTEST(upper);
    return array_wrap(mxlinalg::cholesky(
        array_from_ruby(a, std::nullopt), upper_v, stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_cholesky_inv(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE upper;
    VALUE stream;
    rb_scan_args(argc, argv, "12", &a, &upper, &stream);
    const bool upper_v = RTEST(upper);
    return array_wrap(mxlinalg::cholesky_inv(
        array_from_ruby(a, std::nullopt), upper_v, stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_pinv(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE stream;
    rb_scan_args(argc, argv, "11", &a, &stream);
    return array_wrap(
        mxlinalg::pinv(array_from_ruby(a, std::nullopt), stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_lu(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE stream;
    rb_scan_args(argc, argv, "11", &a, &stream);
    auto result =
        mxlinalg::lu(array_from_ruby(a, std::nullopt), stream_or_device_from_value(stream));
    return ruby_array_of_arrays(result);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_lu_factor(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE stream;
    rb_scan_args(argc, argv, "11", &a, &stream);
    auto result = mxlinalg::lu_factor(
        array_from_ruby(a, std::nullopt), stream_or_device_from_value(stream));
    VALUE out = rb_ary_new_capa(2);
    rb_ary_push(out, array_wrap(result.first));
    rb_ary_push(out, array_wrap(result.second));
    return out;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_solve(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE b;
    VALUE stream;
    rb_scan_args(argc, argv, "21", &a, &b, &stream);
    return array_wrap(mxlinalg::solve(
        array_from_ruby(a, std::nullopt),
        array_from_ruby(b, std::nullopt),
        stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_solve_triangular(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE b;
    VALUE upper;
    VALUE stream;
    rb_scan_args(argc, argv, "22", &a, &b, &upper, &stream);
    const bool upper_v = RTEST(upper);
    return array_wrap(mxlinalg::solve_triangular(
        array_from_ruby(a, std::nullopt),
        array_from_ruby(b, std::nullopt),
        upper_v,
        stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_cross(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE b;
    VALUE axis;
    VALUE stream;
    rb_scan_args(argc, argv, "22", &a, &b, &axis, &stream);
    const int axis_v = NIL_P(axis) ? -1 : NUM2INT(axis);
    return array_wrap(mxlinalg::cross(
        array_from_ruby(a, std::nullopt),
        array_from_ruby(b, std::nullopt),
        axis_v,
        stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_eigvals(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE stream;
    rb_scan_args(argc, argv, "11", &a, &stream);
    return array_wrap(mxlinalg::eigvals(
        array_from_ruby(a, std::nullopt), stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_eig(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE stream;
    rb_scan_args(argc, argv, "11", &a, &stream);
    auto result =
        mxlinalg::eig(array_from_ruby(a, std::nullopt), stream_or_device_from_value(stream));
    VALUE out = rb_ary_new_capa(2);
    rb_ary_push(out, array_wrap(result.first));
    rb_ary_push(out, array_wrap(result.second));
    return out;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_eigvalsh(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE uplo;
    VALUE stream;
    rb_scan_args(argc, argv, "12", &a, &uplo, &stream);
    std::string uplo_v = NIL_P(uplo) ? "L" : string_from_ruby(uplo);
    return array_wrap(mxlinalg::eigvalsh(
        array_from_ruby(a, std::nullopt), std::move(uplo_v), stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_eigh(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE uplo;
    VALUE stream;
    rb_scan_args(argc, argv, "12", &a, &uplo, &stream);
    std::string uplo_v = NIL_P(uplo) ? "L" : string_from_ruby(uplo);
    auto result = mxlinalg::eigh(
        array_from_ruby(a, std::nullopt), std::move(uplo_v), stream_or_device_from_value(stream));
    VALUE out = rb_ary_new_capa(2);
    rb_ary_push(out, array_wrap(result.first));
    rb_ary_push(out, array_wrap(result.second));
    return out;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_rms_norm(int argc, VALUE* argv, VALUE) {
  try {
    VALUE x;
    VALUE weight;
    VALUE eps;
    VALUE stream;
    rb_scan_args(argc, argv, "13", &x, &weight, &eps, &stream);
    const float eps_v = NIL_P(eps) ? 1e-5f : static_cast<float>(NUM2DBL(eps));
    auto weight_v = optional_array_from_value(weight);
    return array_wrap(mxfast::rms_norm(
        array_from_ruby(x, std::nullopt), weight_v, eps_v, stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_layer_norm(int argc, VALUE* argv, VALUE) {
  try {
    VALUE x;
    VALUE weight;
    VALUE bias;
    VALUE eps;
    VALUE stream;
    rb_scan_args(argc, argv, "14", &x, &weight, &bias, &eps, &stream);
    const float eps_v = NIL_P(eps) ? 1e-5f : static_cast<float>(NUM2DBL(eps));
    auto weight_v = optional_array_from_value(weight);
    auto bias_v = optional_array_from_value(bias);
    return array_wrap(
        mxfast::layer_norm(
            array_from_ruby(x, std::nullopt),
            weight_v,
            bias_v,
            eps_v,
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_rope(int argc, VALUE* argv, VALUE) {
  try {
    VALUE x;
    VALUE dims;
    VALUE traditional;
    VALUE base;
    VALUE scale;
    VALUE offset;
    VALUE freqs;
    VALUE stream;
    rb_scan_args(
        argc, argv, "26", &x, &dims, &traditional, &base, &scale, &offset, &freqs, &stream);

    auto x_v = array_from_ruby(x, std::nullopt);
    const int dims_v = NUM2INT(dims);
    const bool traditional_v = RTEST(traditional);
    auto base_v = NIL_P(base)
        ? std::optional<float>{}
        : std::optional<float>{static_cast<float>(NUM2DBL(base))};
    const float scale_v = NIL_P(scale) ? 1.0f : static_cast<float>(NUM2DBL(scale));
    auto freqs_v = optional_array_from_value(freqs);
    auto stream_v = stream_or_device_from_value(stream);

    if (NIL_P(offset) || RB_INTEGER_TYPE_P(offset)) {
      const int offset_v = NIL_P(offset) ? 0 : NUM2INT(offset);
      return array_wrap(
          mxfast::rope(x_v, dims_v, traditional_v, base_v, scale_v, offset_v, freqs_v, stream_v));
    }

    return array_wrap(mxfast::rope(
        x_v,
        dims_v,
        traditional_v,
        base_v,
        scale_v,
        array_from_ruby(offset, std::nullopt),
        freqs_v,
        stream_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

struct AttentionAppend {
  VALUE keys;
  VALUE values;
  int offset;
};

static VALUE attention_impl(
    VALUE q,
    VALUE k,
    VALUE v,
    VALUE scale,
    VALUE mask,
    VALUE sinks,
    VALUE stream,
    VALUE window_size,
    VALUE force_fused,
    std::optional<int> length = std::nullopt,
    const AttentionAppend* append = nullptr) {
  try {
    std::string mask_mode;
    std::optional<mx::array> mask_arr = std::nullopt;
    if (!NIL_P(mask)) {
      if (RB_TYPE_P(mask, T_STRING) || SYMBOL_P(mask)) {
        mask_mode = string_from_ruby(mask);
      } else {
        mask_arr = array_from_ruby(mask, std::nullopt);
      }
    }

    auto sinks_v = optional_array_from_value(sinks);
    const float scale_v = NIL_P(scale) ? 1.0f : static_cast<float>(NUM2DBL(scale));
    auto stream_v = stream_or_device_from_value(stream);
    auto query = array_from_ruby(q, std::nullopt);
    auto keys = array_from_ruby(k, std::nullopt);
    auto values = array_from_ruby(v, std::nullopt);

    ArrayWrapper *key_cache = nullptr, *value_cache = nullptr;
    if (append) {
      if (RB_OBJ_FROZEN(append->keys) || RB_OBJ_FROZEN(append->values)) {
        return Qnil;
      }
      TypedData_Get_Struct(append->keys, ArrayWrapper, &array_data_type, key_cache);
      TypedData_Get_Struct(append->values, ArrayWrapper, &array_data_type, value_cache);
      auto fits = [&](const mx::array& data, const mx::array& buffer) {
        return data.ndim() == 4 && buffer.ndim() == 4 && data.size() &&
            !data.is_tracer() && !buffer.is_tracer() &&
            data.shape(0) == buffer.shape(0) && data.shape(1) == buffer.shape(1) &&
            data.shape(3) == buffer.shape(3) &&
            data.shape(2) <= buffer.shape(2) - append->offset;
      };
      if (query.ndim() != 4 || query.is_tracer() || !fits(keys, key_cache->array) ||
          !fits(values, value_cache->array) || keys.shape(2) != values.shape(2)) {
        return Qnil;
      }
      length = append->offset + keys.shape(2);
      auto update = [&](const mx::array& buffer, const mx::array& data) {
        auto stop = buffer.shape();
        stop[2] = *length;
        return mx::slice_update(
            buffer, data, {0, 0, append->offset, 0}, std::move(stop), stream_v);
      };
      keys = update(key_cache->array, keys);
      values = update(value_cache->array, values);
    }

    // Keep prefix views inside the MLX graph. Ruby wrappers for these
    // views would retain the full buffers after evaluation until GC.
    auto kv_input = [&](mx::array& x, const char* name) {
      if (!length) {
        return std::move(x);
      }
      if (x.ndim() != 4) {
        throw std::invalid_argument(
            std::string("prefix_attention expects rank-4 ") + name);
      }
      if (*length > x.shape(2)) {
        throw std::invalid_argument(
            "prefix_attention length " + std::to_string(*length) +
            " exceeds " + name + " capacity " + std::to_string(x.shape(2)));
      }
      auto stop = x.shape();
      stop[2] = *length;
      return mx::slice(x, mx::Shape(4, 0), std::move(stop), stream_v);
    };

    auto output = array_wrap(
        mxfast::scaled_dot_product_attention(
            query,
            kv_input(keys, "keys"),
            kv_input(values, "values"),
            scale_v,
            optional_int(window_size).value_or(-1),
            mask_mode,
            mask_arr,
            sinks_v,
            RTEST(force_fused),
            stream_v));
    if (append) {
      // Commit both updates only after constructing a valid attention
      // graph. Existing slices keep their old handles, just as with []=.
      key_cache->replace(std::move(keys));
      value_cache->replace(std::move(values));
    }
    return output;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_scaled_dot_product_attention(int argc, VALUE* argv, VALUE) {
  VALUE q, k, v, scale, mask, sinks, stream, window_size, force_fused;
  rb_scan_args(
      argc, argv, "36", &q, &k, &v, &scale, &mask, &sinks, &stream, &window_size, &force_fused);
  return attention_impl(q, k, v, scale, mask, sinks, stream, window_size, force_fused);
}

static VALUE core_prefix_attention(
    VALUE, VALUE q, VALUE k, VALUE v, VALUE length, VALUE scale, VALUE mask, VALUE sinks, VALUE stream) {
  if (!RB_INTEGER_TYPE_P(length)) {
    rb_raise(rb_eTypeError, "length must be an integer");
  }
  const int n = NUM2INT(length);
  if (n <= 0) {
    rb_raise(rb_eArgError, "length must be positive");
  }
  return attention_impl(q, k, v, scale, mask, sinks, stream, Qnil, Qfalse, n);
}

static VALUE core_try_prefix_update_attention(
    VALUE, VALUE q, VALUE k, VALUE v, VALUE keys, VALUE values, VALUE offset,
    VALUE scale, VALUE mask, VALUE sinks, VALUE stream) {
  if (!RB_FIXNUM_P(offset) || FIX2LONG(offset) < 0 ||
      FIX2LONG(offset) > std::numeric_limits<int>::max() || keys == values ||
      rb_class_of(keys) != cArray || rb_class_of(values) != cArray ||
      (!NIL_P(mask) && !RB_TYPE_P(mask, T_STRING) && !SYMBOL_P(mask) && rb_class_of(mask) != cArray) ||
      (!NIL_P(sinks) && rb_class_of(sinks) != cArray) ||
      mask == keys || mask == values || sinks == keys || sinks == values ||
      mlx_ruby::GraphReplay::recording()) {
    return Qnil;
  }
  for (VALUE input : {q, k, v}) {
    if (rb_class_of(input) != cArray || input == keys || input == values) {
      return Qnil;
    }
  }
  AttentionAppend append{keys, values, FIX2INT(offset)};
  return attention_impl(q, k, v, scale, mask, sinks, stream, Qnil, Qfalse, std::nullopt, &append);
}

static VALUE core_abs(VALUE, VALUE array) {
  try {
    return array_wrap(mx::abs(array_unwrap(array)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_exp(VALUE, VALUE array) {
  try {
    return array_wrap(mx::exp(array_unwrap(array)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_sigmoid(VALUE, VALUE array) {
  try {
    return array_wrap(mx::sigmoid(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_log(VALUE, VALUE array) {
  try {
    return array_wrap(mx::log(array_unwrap(array)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_logaddexp(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::logaddexp(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_logsumexp(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE keepdims;
    VALUE stream;
    rb_scan_args(argc, argv, "13", &array, &axis, &keepdims, &stream);
    const bool keepdims_v = NIL_P(keepdims) ? false : RTEST(keepdims);
    auto a = array_unwrap(array);

    if (NIL_P(axis)) {
      return array_wrap(
          mx::logsumexp(a, keepdims_v, stream_or_device_from_value(stream)));
    }
    if (RB_INTEGER_TYPE_P(axis)) {
      return array_wrap(
          mx::logsumexp(
              a,
              NUM2INT(axis),
              keepdims_v,
              stream_or_device_from_value(stream)));
    }
    return array_wrap(
        mx::logsumexp(
            a,
            int_vector_from_ruby(axis),
            keepdims_v,
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_logcumsumexp(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE axis;
    VALUE reverse;
    VALUE inclusive;
    rb_scan_args(argc, argv, "13", &array, &axis, &reverse, &inclusive);
    const bool reverse_v = NIL_P(reverse) ? false : RTEST(reverse);
    const bool inclusive_v = NIL_P(inclusive) ? true : RTEST(inclusive);
    auto a = array_unwrap(array);

    if (NIL_P(axis)) {
      auto flat = mx::reshape(a, mx::Shape{-1});
      return array_wrap(mx::logcumsumexp(flat, 0, reverse_v, inclusive_v));
    }
    return array_wrap(mx::logcumsumexp(a, NUM2INT(axis), reverse_v, inclusive_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_sin(VALUE, VALUE array) {
  try {
    return array_wrap(mx::sin(array_unwrap(array)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_cos(VALUE, VALUE array) {
  try {
    return array_wrap(mx::cos(array_unwrap(array)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_tan(VALUE, VALUE array) {
  try {
    return array_wrap(mx::tan(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_arcsin(VALUE, VALUE array) {
  try {
    return array_wrap(mx::arcsin(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_arccos(VALUE, VALUE array) {
  try {
    return array_wrap(mx::arccos(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_arctan(VALUE, VALUE array) {
  try {
    return array_wrap(mx::arctan(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_arcsinh(VALUE, VALUE array) {
  try {
    return array_wrap(mx::arcsinh(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_arccosh(VALUE, VALUE array) {
  try {
    return array_wrap(mx::arccosh(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_arctanh(VALUE, VALUE array) {
  try {
    return array_wrap(mx::arctanh(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_arctan2(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::arctan2(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_degrees(VALUE, VALUE array) {
  try {
    return array_wrap(mx::degrees(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_radians(VALUE, VALUE array) {
  try {
    return array_wrap(mx::radians(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_sinh(VALUE, VALUE array) {
  try {
    return array_wrap(mx::sinh(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_cosh(VALUE, VALUE array) {
  try {
    return array_wrap(mx::cosh(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_tanh(VALUE, VALUE array) {
  try {
    return array_wrap(mx::tanh(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_negative(VALUE, VALUE array) {
  try {
    return array_wrap(mx::negative(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_sign(VALUE, VALUE array) {
  try {
    return array_wrap(mx::sign(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_reciprocal(VALUE, VALUE array) {
  try {
    return array_wrap(mx::reciprocal(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_square(VALUE, VALUE array) {
  try {
    return array_wrap(mx::square(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_log1p(VALUE, VALUE array) {
  try {
    return array_wrap(mx::log1p(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_log2(VALUE, VALUE array) {
  try {
    return array_wrap(mx::log2(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_log10(VALUE, VALUE array) {
  try {
    return array_wrap(mx::log10(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_expm1(VALUE, VALUE array) {
  try {
    return array_wrap(mx::expm1(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_erf(VALUE, VALUE array) {
  try {
    return array_wrap(mx::erf(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_erfinv(VALUE, VALUE array) {
  try {
    return array_wrap(mx::erfinv(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_round(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE decimals;
    rb_scan_args(argc, argv, "11", &array, &decimals);
    const int decimals_v = NIL_P(decimals) ? 0 : NUM2INT(decimals);
    return array_wrap(mx::round(array_from_ruby(array, std::nullopt), decimals_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_sqrt(VALUE, VALUE array) {
  try {
    return array_wrap(mx::sqrt(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_rsqrt(VALUE, VALUE array) {
  try {
    return array_wrap(mx::rsqrt(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_floor_divide(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::floor_divide(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_left_shift(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::left_shift(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_right_shift(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::right_shift(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_isfinite(VALUE, VALUE array) {
  try {
    return array_wrap(mx::isfinite(array_unwrap(array)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_isnan(VALUE, VALUE array) {
  try {
    return array_wrap(mx::isnan(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_isinf(VALUE, VALUE array) {
  try {
    return array_wrap(mx::isinf(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_isposinf(VALUE, VALUE array) {
  try {
    return array_wrap(mx::isposinf(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_isneginf(VALUE, VALUE array) {
  try {
    return array_wrap(mx::isneginf(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_nan_to_num(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE nan;
    VALUE posinf;
    VALUE neginf;
    rb_scan_args(argc, argv, "13", &array, &nan, &posinf, &neginf);

    const float nan_v = NIL_P(nan) ? 0.0f : static_cast<float>(NUM2DBL(nan));
    std::optional<float> posinf_v = NIL_P(posinf)
        ? std::nullopt
        : std::make_optional(static_cast<float>(NUM2DBL(posinf)));
    std::optional<float> neginf_v = NIL_P(neginf)
        ? std::nullopt
        : std::make_optional(static_cast<float>(NUM2DBL(neginf)));

    return array_wrap(mx::nan_to_num(array_unwrap(array), nan_v, posinf_v, neginf_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_minimum(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::minimum(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_maximum(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::maximum(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_floor(VALUE, VALUE array) {
  try {
    return array_wrap(mx::floor(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_ceil(VALUE, VALUE array) {
  try {
    return array_wrap(mx::ceil(array_from_ruby(array, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_clip(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE a_min;
    VALUE a_max;
    rb_scan_args(argc, argv, "12", &array, &a_min, &a_max);

    if (NIL_P(a_min) && NIL_P(a_max)) {
      rb_raise(rb_eArgError, "clip requires at least one bound");
    }

    auto input = array_from_ruby(array, std::nullopt);
    std::optional<mx::array> min_value = NIL_P(a_min)
        ? std::nullopt
        : std::make_optional(operand_from_ruby(a_min, input.dtype()));
    std::optional<mx::array> max_value = NIL_P(a_max)
        ? std::nullopt
        : std::make_optional(operand_from_ruby(a_max, input.dtype()));

    return array_wrap(mx::clip(input, min_value, max_value));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_logical_not(VALUE, VALUE a) {
  try {
    return array_wrap(mx::logical_not(array_from_ruby(a, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_logical_and(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::logical_and(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_logical_or(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::logical_or(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_bitwise_and(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::bitwise_and(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_bitwise_or(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::bitwise_or(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_bitwise_xor(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::bitwise_xor(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_bitwise_invert(VALUE, VALUE a) {
  try {
    return array_wrap(mx::bitwise_invert(array_from_ruby(a, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_allclose(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE b;
    VALUE rtol;
    VALUE atol;
    VALUE equal_nan;
    VALUE as_array;
    rb_scan_args(argc, argv, "24", &a, &b, &rtol, &atol, &equal_nan, &as_array);

    const double rtol_v = NIL_P(rtol) ? 1e-5 : NUM2DBL(rtol);
    const double atol_v = NIL_P(atol) ? 1e-8 : NUM2DBL(atol);
    const bool equal_nan_v = NIL_P(equal_nan) ? false : RTEST(equal_nan);

    auto out = mx::allclose(array_unwrap(a), array_unwrap(b), rtol_v, atol_v, equal_nan_v);
    if (RTEST(as_array) || out.is_tracer()) {
      return array_wrap(out);
    }
    return out.item<bool>() ? Qtrue : Qfalse;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_equal(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::equal(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_not_equal(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::not_equal(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_greater(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::greater(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_greater_equal(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::greater_equal(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_less(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::less(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_less_equal(VALUE, VALUE a, VALUE b) {
  try {
    auto [lhs, rhs] = binary_operands(a, b);
    return array_wrap(mx::less_equal(lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_where(VALUE, VALUE condition, VALUE x, VALUE y) {
  try {
    auto [lhs, rhs] = binary_operands(x, y);
    return array_wrap(
        mx::where(array_from_ruby(condition, std::nullopt), lhs, rhs));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_array_equal(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE b;
    VALUE equal_nan;
    VALUE as_array;
    rb_scan_args(argc, argv, "22", &a, &b, &equal_nan, &as_array);
    const bool equal_nan_v = NIL_P(equal_nan) ? false : RTEST(equal_nan);

    auto out = mx::array_equal(
        array_from_ruby(a, std::nullopt),
        array_from_ruby(b, std::nullopt),
        equal_nan_v);
    if (RTEST(as_array) || out.is_tracer()) {
      return array_wrap(out);
    }
    return out.item<bool>() ? Qtrue : Qfalse;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_isclose(int argc, VALUE* argv, VALUE) {
  try {
    VALUE a;
    VALUE b;
    VALUE rtol;
    VALUE atol;
    VALUE equal_nan;
    rb_scan_args(argc, argv, "23", &a, &b, &rtol, &atol, &equal_nan);

    const double rtol_v = NIL_P(rtol) ? 1e-5 : NUM2DBL(rtol);
    const double atol_v = NIL_P(atol) ? 1e-8 : NUM2DBL(atol);
    const bool equal_nan_v = NIL_P(equal_nan) ? false : RTEST(equal_nan);

    return array_wrap(mx::isclose(
        array_from_ruby(a, std::nullopt),
        array_from_ruby(b, std::nullopt),
        rtol_v,
        atol_v,
        equal_nan_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_arange(int argc, VALUE* argv, VALUE) {
  try {
    if (argc < 1 || argc > 4) {
      rb_raise(rb_eArgError, "arange expects 1 to 4 arguments");
    }

    double start = 0.0;
    double stop = 0.0;
    double step = 1.0;
    mx::Dtype dtype = mx::float32;

    if (argc == 1) {
      stop = NUM2DBL(argv[0]);
    } else if (argc == 2) {
      if (value_looks_like_dtype(argv[1])) {
        stop = NUM2DBL(argv[0]);
        dtype = optional_dtype_from_value(argv[1]).value_or(mx::float32);
      } else {
        start = NUM2DBL(argv[0]);
        stop = NUM2DBL(argv[1]);
      }
    } else if (argc == 3) {
      if (value_looks_like_dtype(argv[2])) {
        start = NUM2DBL(argv[0]);
        stop = NUM2DBL(argv[1]);
        dtype = optional_dtype_from_value(argv[2]).value_or(mx::float32);
      } else {
        start = NUM2DBL(argv[0]);
        stop = NUM2DBL(argv[1]);
        step = NUM2DBL(argv[2]);
      }
    } else {
      start = NUM2DBL(argv[0]);
      stop = NUM2DBL(argv[1]);
      step = NUM2DBL(argv[2]);
      dtype = optional_dtype_from_value(argv[3]).value_or(mx::float32);
    }

    return array_wrap(mx::arange(start, stop, step, dtype));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}


static VALUE core_zeros(int argc, VALUE* argv, VALUE) {
  try {
    VALUE shape;
    VALUE dtype;
    rb_scan_args(argc, argv, "11", &shape, &dtype);
    auto target_shape = shape_from_ruby(shape);
    auto target_dtype = optional_dtype_from_value(dtype).value_or(mx::float32);
    return array_wrap(mx::zeros(target_shape, target_dtype));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_ones(int argc, VALUE* argv, VALUE) {
  try {
    VALUE shape;
    VALUE dtype;
    rb_scan_args(argc, argv, "11", &shape, &dtype);
    auto target_shape = shape_from_ruby(shape);
    auto target_dtype = optional_dtype_from_value(dtype).value_or(mx::float32);
    return array_wrap(mx::ones(target_shape, target_dtype));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_full(int argc, VALUE* argv, VALUE) {
  try {
    VALUE shape;
    VALUE value;
    VALUE dtype;
    rb_scan_args(argc, argv, "21", &shape, &value, &dtype);

    auto target_shape = shape_from_ruby(shape);
    auto target_dtype = optional_dtype_from_value(dtype);
    if (target_dtype.has_value()) {
      return array_wrap(mx::full(
          std::move(target_shape),
          array_from_ruby(value, target_dtype),
          target_dtype.value()));
    }
    return array_wrap(mx::full(std::move(target_shape), array_from_ruby(value, std::nullopt)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}



static VALUE core_eye(int argc, VALUE* argv, VALUE) {
  try {
    if (argc < 1 || argc > 4) {
      rb_raise(rb_eArgError, "eye expects 1 to 4 arguments");
    }

    const int n = NUM2INT(argv[0]);
    int m = n;
    int k = 0;
    mx::Dtype dtype = mx::float32;

    if (argc == 2) {
      if (value_looks_like_dtype(argv[1])) {
        dtype = optional_dtype_from_value(argv[1]).value_or(mx::float32);
      } else {
        m = NUM2INT(argv[1]);
      }
    } else if (argc == 3) {
      if (value_looks_like_dtype(argv[2])) {
        m = NUM2INT(argv[1]);
        dtype = optional_dtype_from_value(argv[2]).value_or(mx::float32);
      } else {
        m = NUM2INT(argv[1]);
        k = NUM2INT(argv[2]);
      }
    } else if (argc == 4) {
      m = NUM2INT(argv[1]);
      k = NUM2INT(argv[2]);
      dtype = optional_dtype_from_value(argv[3]).value_or(mx::float32);
    }

    return array_wrap(mx::eye(n, m, k, dtype));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_identity(int argc, VALUE* argv, VALUE) {
  try {
    VALUE n;
    VALUE dtype;
    rb_scan_args(argc, argv, "11", &n, &dtype);
    auto target_dtype = optional_dtype_from_value(dtype).value_or(mx::float32);
    return array_wrap(mx::identity(NUM2INT(n), target_dtype));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_hanning(int argc, VALUE* argv, VALUE) {
  try {
    VALUE m;
    VALUE stream;
    rb_scan_args(argc, argv, "11", &m, &stream);
    return array_wrap(mx::hanning(NUM2INT(m), stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_hamming(int argc, VALUE* argv, VALUE) {
  try {
    VALUE m;
    VALUE stream;
    rb_scan_args(argc, argv, "11", &m, &stream);
    return array_wrap(mx::hamming(NUM2INT(m), stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_tri(int argc, VALUE* argv, VALUE) {
  try {
    if (argc < 1 || argc > 4) {
      rb_raise(rb_eArgError, "tri expects 1 to 4 arguments");
    }

    const int n = NUM2INT(argv[0]);
    int m = n;
    int k = 0;
    mx::Dtype dtype = mx::float32;

    if (argc == 2) {
      if (value_looks_like_dtype(argv[1])) {
        dtype = optional_dtype_from_value(argv[1]).value_or(mx::float32);
      } else {
        m = NUM2INT(argv[1]);
      }
    } else if (argc == 3) {
      if (value_looks_like_dtype(argv[2])) {
        m = NUM2INT(argv[1]);
        dtype = optional_dtype_from_value(argv[2]).value_or(mx::float32);
      } else {
        m = NUM2INT(argv[1]);
        k = NUM2INT(argv[2]);
      }
    } else if (argc == 4) {
      m = NUM2INT(argv[1]);
      k = NUM2INT(argv[2]);
      dtype = optional_dtype_from_value(argv[3]).value_or(mx::float32);
    }

    return array_wrap(mx::tri(n, m, k, dtype));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_tril(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE k;
    rb_scan_args(argc, argv, "11", &array, &k);
    const int k_v = NIL_P(k) ? 0 : NUM2INT(k);
    return array_wrap(mx::tril(array_unwrap(array), k_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_triu(int argc, VALUE* argv, VALUE) {
  try {
    VALUE array;
    VALUE k;
    rb_scan_args(argc, argv, "11", &array, &k);
    const int k_v = NIL_P(k) ? 0 : NUM2INT(k);
    return array_wrap(mx::triu(array_unwrap(array), k_v));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_astype(VALUE, VALUE array, VALUE dtype, VALUE stream) {
  try {
    auto target_dtype = optional_dtype_from_value(dtype).value_or(mx::float32);
    return array_wrap(
        mx::astype(
            array_unwrap(array),
            target_dtype,
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE native_loaded_p(VALUE) {
  return Qtrue;
}

static VALUE core_version(VALUE) {
  try {
    return rb_utf8_str_new_cstr(mx::version());
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_get_active_memory(VALUE) {
  try {
    return ULL2NUM(static_cast<unsigned long long>(mx::get_active_memory()));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_get_peak_memory(VALUE) {
  try {
    return ULL2NUM(static_cast<unsigned long long>(mx::get_peak_memory()));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_reset_peak_memory(VALUE) {
  try {
    mx::reset_peak_memory();
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_get_cache_memory(VALUE) {
  try {
    return ULL2NUM(static_cast<unsigned long long>(mx::get_cache_memory()));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_set_memory_limit(VALUE, VALUE limit) {
  try {
    const auto previous = mx::set_memory_limit(static_cast<size_t>(NUM2ULL(limit)));
    return ULL2NUM(static_cast<unsigned long long>(previous));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_set_cache_limit(VALUE, VALUE limit) {
  try {
    const auto previous = mx::set_cache_limit(static_cast<size_t>(NUM2ULL(limit)));
    return ULL2NUM(static_cast<unsigned long long>(previous));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_set_wired_limit(VALUE, VALUE limit) {
  try {
    const auto previous = mx::set_wired_limit(static_cast<size_t>(NUM2ULL(limit)));
    return ULL2NUM(static_cast<unsigned long long>(previous));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_clear_cache(VALUE) {
  try {
    mx::clear_cache();
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_metal_is_available(VALUE) {
  try {
    return mxmetal::is_available() ? Qtrue : Qfalse;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_metal_start_capture(VALUE, VALUE path) {
  try {
    mxmetal::start_capture(string_from_ruby(path));
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_metal_stop_capture(VALUE) {
  try {
    mxmetal::stop_capture();
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_metal_device_info(VALUE) {
  try {
    const mx::Device gpu_device(mx::Device::gpu, 0);
    if (!mxmetal::is_available()) {
      rb_raise(rb_eRuntimeError, "[metal_device_info] Metal GPU device is not available");
    }

    const auto& info = mx::device_info(gpu_device);
    VALUE hash = rb_hash_new();
    for (const auto& [key, value] : info) {
      VALUE ruby_key = rb_utf8_str_new(key.c_str(), static_cast<long>(key.size()));
      VALUE ruby_value = Qnil;
      if (std::holds_alternative<std::string>(value)) {
        const auto& s = std::get<std::string>(value);
        ruby_value = rb_utf8_str_new(s.c_str(), static_cast<long>(s.size()));
      } else {
        ruby_value = ULL2NUM(static_cast<unsigned long long>(std::get<size_t>(value)));
      }
      rb_hash_aset(hash, ruby_key, ruby_value);
    }
    return hash;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_distributed_is_available(int argc, VALUE* argv, VALUE) {
  try {
    VALUE backend;
    rb_scan_args(argc, argv, "01", &backend);
    if (NIL_P(backend)) {
      return mxdist::is_available() ? Qtrue : Qfalse;
    }
    return mxdist::is_available(string_from_ruby(backend)) ? Qtrue : Qfalse;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_init(int argc, VALUE* argv, VALUE) {
  try {
    VALUE strict;
    VALUE backend;
    VALUE factory;
    rb_scan_args(argc, argv, "03", &strict, &backend, &factory);
    const bool strict_v = RTEST(strict);
    const std::string backend_v = NIL_P(backend) ? "any" : string_from_ruby(backend);
    if (NIL_P(factory))
      return group_wrap(
          mxdist::init(strict_v, backend_v),
          backend_v == "jaccl" || backend_v == "nccl");
    if (backend_v != "jaccl")
      rb_raise(rb_eArgError, "all_gather_factory requires the jaccl backend");
    if (!rb_respond_to(factory, rb_intern("call")))
      rb_raise(rb_eTypeError, "expected a callable");

    // JACCL invokes the side channel synchronously during initialization.
    // Keep the callable rooted while the backend owns the group.
    auto make_gather = [factory](int rank, int size) -> mxdist::AllGatherFn {
      VALUE fn = call_ruby(
          factory, rb_ary_new_from_args(2, INT2NUM(rank), INT2NUM(size)));
      if (!rb_respond_to(fn, rb_intern("call"))) {
        throw std::invalid_argument(
            "all_gather_factory must return a callable");
      }
      rb_ivar_set(cGroup, rb_intern("@jaccl_side_channel"), fn);
      return [fn, size](const char* src, char* dst, size_t bytes) {
        VALUE result = call_ruby(
            fn,
            rb_ary_new_from_args(2, rb_str_new(src, bytes), SIZET2NUM(bytes)));
        size_t expected = bytes * size;
        if (!RB_TYPE_P(result, T_STRING) ||
            static_cast<size_t>(RSTRING_LEN(result)) != expected) {
          throw std::invalid_argument(
              "all-gather returned an invalid byte string");
        }
        std::memcpy(dst, RSTRING_PTR(result), expected);
      };
    };
    return group_wrap(mxdist::init(strict_v, backend_v, make_gather), true);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_all_sum(int argc, VALUE* argv, VALUE) {
  try {
    VALUE x;
    VALUE group;
    VALUE stream;
    rb_scan_args(argc, argv, "12", &x, &group, &stream);
    return array_wrap(
        mxdist::all_sum(
            array_from_ruby(x, std::nullopt),
            optional_group_from_value(group),
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_all_max(int argc, VALUE* argv, VALUE) {
  try {
    VALUE x;
    VALUE group;
    VALUE stream;
    rb_scan_args(argc, argv, "12", &x, &group, &stream);
    return array_wrap(
        mxdist::all_max(
            array_from_ruby(x, std::nullopt),
            optional_group_from_value(group),
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_all_min(int argc, VALUE* argv, VALUE) {
  try {
    VALUE x;
    VALUE group;
    VALUE stream;
    rb_scan_args(argc, argv, "12", &x, &group, &stream);
    return array_wrap(
        mxdist::all_min(
            array_from_ruby(x, std::nullopt),
            optional_group_from_value(group),
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_all_gather(int argc, VALUE* argv, VALUE) {
  try {
    VALUE x;
    VALUE group;
    VALUE stream;
    rb_scan_args(argc, argv, "12", &x, &group, &stream);
    return array_wrap(
        mxdist::all_gather(
            array_from_ruby(x, std::nullopt),
            optional_group_from_value(group),
            stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

// MLX 0.33 implements sum_scatter on JACCL and NCCL. Ring and MPI
// throw during evaluation. Auto-selected groups do not expose the backend
// name, so use the equivalent all-reduce and local slice there too.
static bool has_native_sum_scatter(VALUE group) {
  if (NIL_P(group))
    return false;
  GroupWrapper* wrapper = nullptr;
  TypedData_Get_Struct(group, GroupWrapper, &group_data_type, wrapper);
  return wrapper->native_sum_scatter;
}

static mx::array reduce_scatter(
    const mx::array& x,
    const mxdist::Group& group,
    bool native,
    mx::StreamOrDevice stream = {}) {
  if (native || group.size() == 1 || !x.ndim() || x.shape(0) % group.size())
    return mxdist::sum_scatter(x, group, stream);
  auto reduced = mxdist::all_sum(x, group, stream);
  return mx::split(reduced, group.size(), 0, stream).at(group.rank());
}

static VALUE core_sum_scatter(int argc, VALUE* argv, VALUE) {
  try {
    VALUE x;
    VALUE group;
    VALUE stream;
    rb_scan_args(argc, argv, "12", &x, &group, &stream);
    auto g = NIL_P(group) ? mxdist::init() : group_unwrap(group);
    return array_wrap(reduce_scatter(
        array_from_ruby(x, std::nullopt),
        g,
        has_native_sum_scatter(group),
        stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_send(int argc, VALUE* argv, VALUE) {
  try {
    VALUE x;
    VALUE dst;
    VALUE group;
    VALUE stream;
    rb_scan_args(argc, argv, "22", &x, &dst, &group, &stream);
    return array_wrap(mxdist::send(
        array_from_ruby(x, std::nullopt),
        NUM2INT(dst),
        optional_group_from_value(group),
        stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_recv(int argc, VALUE* argv, VALUE) {
  try {
    VALUE shape;
    VALUE dtype;
    VALUE src;
    VALUE group;
    VALUE stream;
    rb_scan_args(argc, argv, "32", &shape, &dtype, &src, &group, &stream);
    auto dtype_v = optional_dtype_from_value(dtype);
    if (!dtype_v.has_value()) {
      rb_raise(rb_eArgError, "dtype cannot be nil");
    }
    return array_wrap(mxdist::recv(
        shape_from_ruby(shape),
        dtype_v.value(),
        NUM2INT(src),
        optional_group_from_value(group),
        stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_recv_like(int argc, VALUE* argv, VALUE) {
  try {
    VALUE x;
    VALUE src;
    VALUE group;
    VALUE stream;
    rb_scan_args(argc, argv, "22", &x, &src, &group, &stream);
    return array_wrap(mxdist::recv_like(
        array_from_ruby(x, std::nullopt),
        NUM2INT(src),
        optional_group_from_value(group),
        stream_or_device_from_value(stream)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_default_device(VALUE) {
  try {
    return device_wrap(mx::default_device());
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_set_default_device(VALUE, VALUE device) {
  try {
    mx::set_default_device(device_from_object_or_type(device));
    return device;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_cpu(VALUE) {
  return device_wrap(mx::Device(mx::Device::cpu, 0));
}

static VALUE core_gpu(VALUE) {
  return device_wrap(mx::Device(mx::Device::gpu, 0));
}

static VALUE core_is_available(VALUE, VALUE device_or_type) {
  try {
    const auto device = device_from_object_or_type(device_or_type);
    return mx::is_available(device) ? Qtrue : Qfalse;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_device_count(VALUE, VALUE type) {
  try {
    return INT2NUM(mx::device_count(device_from_object_or_type(type).type));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_device_info(int argc, VALUE* argv, VALUE) {
  try {
    VALUE device_arg;
    rb_scan_args(argc, argv, "01", &device_arg);

    mx::Device device = NIL_P(device_arg)
        ? mx::default_device()
        : device_from_object_or_type(device_arg);

    const auto& info = mx::device_info(device);
    VALUE hash = rb_hash_new();
    for (const auto& [key, value] : info) {
      VALUE ruby_key = rb_utf8_str_new(key.c_str(), static_cast<long>(key.size()));
      VALUE ruby_value = Qnil;
      if (std::holds_alternative<std::string>(value)) {
        const auto& s = std::get<std::string>(value);
        ruby_value = rb_utf8_str_new(s.c_str(), static_cast<long>(s.size()));
      } else {
        ruby_value = ULL2NUM(static_cast<unsigned long long>(std::get<size_t>(value)));
      }
      rb_hash_aset(hash, ruby_key, ruby_value);
    }

    return hash;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_default_stream(VALUE, VALUE device) {
  try {
    return stream_wrap(mx::default_stream(device_from_object_or_type(device)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_set_default_stream(VALUE, VALUE stream) {
  try {
    mx::set_default_stream(stream_unwrap(stream));
    return stream;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_new_stream(VALUE, VALUE device) {
  try {
    return stream_wrap(mx::new_stream(device_from_object_or_type(device)));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_synchronize(int argc, VALUE* argv, VALUE) {
  try {
    VALUE stream;
    rb_scan_args(argc, argv, "01", &stream);

    struct CoreSynchronizePayload {
      bool has_stream;
      mx::Stream stream;
      std::exception_ptr error;
    };
    auto core_synchronize_without_gvl = [](void* arg) -> void* {
      auto* payload = reinterpret_cast<CoreSynchronizePayload*>(arg);
      try {
        if (payload->has_stream) {
          mx::synchronize(payload->stream);
        } else {
          mx::synchronize();
        }
      } catch (...) {
        payload->error = std::current_exception();
      }
      return nullptr;
    };

    CoreSynchronizePayload payload{
        !NIL_P(stream),
        NIL_P(stream) ? mx::default_stream(mx::default_device()) : stream_unwrap(stream),
        nullptr};
    rb_thread_call_without_gvl(core_synchronize_without_gvl, &payload, RUBY_UBF_IO, nullptr);
    rethrow_captured_exception(payload.error);
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

struct StreamRestoreContext {
  mx::Device device;
  mx::Stream stream;
};

static VALUE core_stream_restore(VALUE arg) {
  auto* restore = reinterpret_cast<StreamRestoreContext*>(arg);
  mx::set_default_device(restore->device);
  mx::set_default_stream(restore->stream);
  return Qnil;
}

static VALUE core_stream_yield(VALUE) {
  return rb_yield(Qnil);
}

static VALUE core_stream(VALUE, VALUE stream_or_device) {
  try {
    mx::Device target_device = mx::default_device();
    mx::Stream target_stream = mx::default_stream(target_device);
    if (rb_obj_is_kind_of(stream_or_device, cStream)) {
      target_stream = stream_unwrap(stream_or_device);
      target_device = target_stream.device;
    } else {
      target_device = device_from_object_or_type(stream_or_device);
      target_stream = mx::default_stream(target_device);
    }

    StreamRestoreContext restore{mx::default_device(), mx::default_stream(mx::default_device())};
    mx::set_default_device(target_device);
    mx::set_default_stream(target_stream);

    if (rb_block_given_p()) {
      return rb_ensure(
          core_stream_yield, Qnil, core_stream_restore, reinterpret_cast<VALUE>(&restore));
    }
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_metal_kernel(int argc, VALUE* argv, VALUE) {
  try {
    VALUE name;
    VALUE input_names;
    VALUE output_names;
    VALUE source;
    VALUE header;
    VALUE ensure_row_contiguous;
    VALUE atomic_outputs;
    VALUE math_mode;
    rb_scan_args(
        argc,
        argv,
        "44",
        &name,
        &input_names,
        &output_names,
        &source,
        &header,
        &ensure_row_contiguous,
        &atomic_outputs,
        &math_mode);

    mxfast::CompileOptions options;
    if (!NIL_P(math_mode)) {
      const auto mode = string_from_ruby(math_mode);
      if (mode == "safe")
        options.math_mode = mxfast::MathMode::Safe;
      else if (mode == "relaxed")
        options.math_mode = mxfast::MathMode::Relaxed;
      else if (mode == "fast")
        options.math_mode = mxfast::MathMode::Fast;
      else
        throw std::invalid_argument("math_mode must be safe, relaxed or fast");
    }
    auto kernel = mxfast::metal_kernel(
        string_from_ruby(name),
        string_vector_from_ruby(input_names, "input_names"),
        string_vector_from_ruby(output_names, "output_names"),
        string_from_ruby(source),
        NIL_P(header) ? std::string{} : string_from_ruby(header),
        NIL_P(ensure_row_contiguous) ? true : RTEST(ensure_row_contiguous),
        RTEST(atomic_outputs),
        options);
    VALUE refs = rb_ary_new();
    for (int i = 0; i < argc; ++i) {
      rb_ary_push(refs, argv[i]);
    }
    return kernel_wrap(std::move(kernel), refs);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_cuda_kernel(int argc, VALUE* argv, VALUE) {
  try {
    VALUE name;
    VALUE input_names;
    VALUE output_names;
    VALUE source;
    VALUE header;
    VALUE ensure_row_contiguous;
    VALUE shared_memory;
    rb_scan_args(
        argc,
        argv,
        "43",
        &name,
        &input_names,
        &output_names,
        &source,
        &header,
        &ensure_row_contiguous,
        &shared_memory);

    auto kernel = mxfast::cuda_kernel(
        string_from_ruby(name),
        string_vector_from_ruby(input_names, "input_names"),
        string_vector_from_ruby(output_names, "output_names"),
        string_from_ruby(source),
        NIL_P(header) ? std::string{} : string_from_ruby(header),
        NIL_P(ensure_row_contiguous) ? true : RTEST(ensure_row_contiguous),
        NIL_P(shared_memory) ? 0 : NUM2INT(shared_memory));
    VALUE refs = rb_ary_new();
    for (int i = 0; i < argc; ++i) {
      rb_ary_push(refs, argv[i]);
    }
    return kernel_wrap(std::move(kernel), refs);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_precompiled_cuda_kernel(int argc, VALUE* argv, VALUE) {
  try {
    VALUE name;
    VALUE compiled_source;
    VALUE inputs;
    VALUE output_shapes;
    VALUE output_dtypes;
    VALUE scalars;
    VALUE grid;
    VALUE threadgroup;
    VALUE shared_memory;
    VALUE init_value;
    VALUE ensure_row_contiguous;
    VALUE stream;
    rb_scan_args(
        argc,
        argv,
        "84",
        &name,
        &compiled_source,
        &inputs,
        &output_shapes,
        &output_dtypes,
        &scalars,
        &grid,
        &threadgroup,
        &shared_memory,
        &init_value,
        &ensure_row_contiguous,
        &stream);

    std::optional<float> init_value_v = std::nullopt;
    if (!NIL_P(init_value)) {
      init_value_v = static_cast<float>(NUM2DBL(init_value));
    }

    Check_Type(compiled_source, T_STRING);
    auto outputs = mxfast::precompiled_cuda_kernel(
        string_from_ruby(name),
        std::string(RSTRING_PTR(compiled_source), RSTRING_LEN(compiled_source)),
        array_inputs_from_ruby(inputs),
        shape_vector_from_ruby(output_shapes),
        dtype_vector_from_ruby(output_dtypes),
        scalar_args_from_ruby(scalars),
        int_triple_from_ruby_or_scalar(grid, {1, 1, 1}, "grid"),
        int_triple_from_ruby_or_scalar(threadgroup, {1, 1, 1}, "threadgroup"),
        NIL_P(shared_memory) ? 0 : NUM2INT(shared_memory),
        init_value_v,
        RTEST(ensure_row_contiguous),
        stream_or_device_from_value(stream));
    return ruby_array_of_arrays(outputs);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_eval(int argc, VALUE* argv, VALUE) {
  try {
    VALUE owners = Qnil;
    auto arrays = arrays_from_trees(argc, argv, &owners);

    struct CoreEvalPayload {
      std::vector<mx::array>* arrays;
      std::exception_ptr error;
    };
    auto core_eval_without_gvl = [](void* arg) -> void* {
      auto* payload = reinterpret_cast<CoreEvalPayload*>(arg);
      try {
        mx::eval(std::move(*payload->arrays));
      } catch (...) {
        payload->error = std::current_exception();
      }
      return nullptr;
    };

    CoreEvalPayload payload{&arrays, nullptr};
    // CPU evaluation can run the JIT compiler. Ruby's I/O unblock signal
    // interrupts MLX's read of its diagnostic pipe and can cause SIGPIPE
    // in the compiler. Release the GVL and handle interrupts on return.
    rb_thread_call_without_gvl(core_eval_without_gvl, &payload, nullptr, nullptr);
    rethrow_captured_exception(payload.error);
    if (!NIL_P(owners)) {
      for (long i = 0; i < RARRAY_LEN(owners); ++i) {
        ArrayWrapper* wrapper = nullptr;
        TypedData_Get_Struct(rb_ary_entry(owners, i), ArrayWrapper, &array_data_type, wrapper);
        wrapper->account_memory();
      }
      RB_GC_GUARD(owners);
    }
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_async_eval(int argc, VALUE* argv, VALUE) {
  try {
    auto arrays = arrays_from_trees(argc, argv);

    struct CoreAsyncEvalPayload {
      std::vector<mx::array>* arrays;
      std::exception_ptr error;
    };
    auto core_async_eval_without_gvl = [](void* arg) -> void* {
      auto* payload = reinterpret_cast<CoreAsyncEvalPayload*>(arg);
      try {
        mx::async_eval(std::move(*payload->arrays));
      } catch (...) {
        payload->error = std::current_exception();
      }
      return nullptr;
    };

    CoreAsyncEvalPayload payload{&arrays, nullptr};
    // Scheduling can also compile CPU kernels synchronously (see core_eval).
    rb_thread_call_without_gvl(core_async_eval_without_gvl, &payload, nullptr, nullptr);
    rethrow_captured_exception(payload.error);
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

// MLX chooses the compile mode when it creates a callable. Keep cached
// functions in sync with later explicit mode changes. These
// flags are accessed only by Ruby methods holding the GVL.
static bool compile_enabled = std::getenv("MLX_DISABLE_COMPILE") == nullptr;
static unsigned long compile_generation = 0;

static VALUE core_disable_compile(VALUE) {
  try {
    mx::disable_compile();
    compile_enabled = false;
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_enable_compile(VALUE) {
  try {
    mx::enable_compile();
    compile_enabled = true;
    ++compile_generation;
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_jvp(VALUE, VALUE fun, VALUE primals, VALUE tangents) {
  try {
    auto result = mx::jvp(
        vector_function_from_callable(fun),
        array_vector_from_ruby(primals),
        array_vector_from_ruby(tangents));
    VALUE out = rb_ary_new_capa(2);
    rb_ary_push(out, ruby_array_of_arrays(result.first));
    rb_ary_push(out, ruby_array_of_arrays(result.second));
    return out;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_vjp(VALUE, VALUE fun, VALUE primals, VALUE cotangents) {
  try {
    auto result = mx::vjp(
        vector_function_from_callable(fun),
        array_vector_from_ruby(primals),
        array_vector_from_ruby(cotangents));
    VALUE out = rb_ary_new_capa(2);
    rb_ary_push(out, ruby_array_of_arrays(result.first));
    rb_ary_push(out, ruby_array_of_arrays(result.second));
    return out;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_compile(int argc, VALUE* argv, VALUE) {
  try {
    VALUE fun;
    VALUE inputs;
    VALUE outputs;
    VALUE shapeless;
    rb_scan_args(argc, argv, "13", &fun, &inputs, &outputs, &shapeless);

    auto compiled = mx::compile(vector_function_from_callable(fun), RTEST(shapeless));

    VALUE refs = rb_ary_new();
    rb_ary_push(refs, fun);
    rb_ary_push(refs, inputs);
    rb_ary_push(refs, outputs);
    // Tracing and retracing call the Ruby function. Only imported graphs can
    // run without the GVL for the entire call.
    return function_wrap_vector(std::move(compiled), refs);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_compile_graph(int argc, VALUE* argv, VALUE) {
  VALUE fun, fuse;
  rb_scan_args(argc, argv, "11", &fun, &fuse);
  if (!rb_respond_to(fun, symbol_ids().call)) {
    rb_raise(rb_eTypeError, "expected callable object");
  }
  try {
    // Keep callback failures inside the MLX recording scope. Raising from
    // Ruby here would bypass the destructors that release the trace.
    auto capture = [fun](const mx::Args& inputs) {
      VALUE arguments = ruby_array_of_arrays(inputs);
      VALUE result = call_ruby(fun, arguments);
      if (mlx_ruby::GraphReplay::recording()) {
        for (size_t i = 0; i < inputs.size(); ++i) {
          if (array_handle(RARRAY_AREF(arguments, i)).id() != inputs[i].id()) {
            throw std::invalid_argument("[compile_graph] Cannot modify an input while recording");
          }
        }
      }
      RB_GC_GUARD(arguments);
      mx::Args arrays;
      auto collect = [&](VALUE value) {
        if (!rb_typeddata_is_kind_of(value, &array_data_type)) {
          throw std::invalid_argument("[compile_graph] Expected an MLX array or flat list of arrays");
        }
        arrays.push_back(array_handle(value));
      };
      if (RB_TYPE_P(result, T_ARRAY)) {
        for (long i = 0; i < RARRAY_LEN(result); ++i) {
          collect(RARRAY_AREF(result, i));
        }
      } else {
        collect(result);
      }
      return arrays;
    };
    return function_wrap_vector(
        [graph = mlx_ruby::GraphReplay(std::move(capture), RTEST(fuse))](const mx::Args& inputs) mutable {
          return graph(inputs, compile_enabled, compile_generation);
        },
        fun);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_checkpoint(VALUE, VALUE fun) {
  try {
    auto checkpointed = mx::checkpoint(vector_function_from_callable(fun));
    VALUE refs = rb_ary_new();
    rb_ary_push(refs, fun);
    return function_wrap_vector(std::move(checkpointed), refs);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_grad(int argc, VALUE* argv, VALUE) {
  try {
    VALUE fun;
    VALUE argnums;
    rb_scan_args(argc, argv, "11", &fun, &argnums);

    auto vector_fun = vector_function_from_callable(fun);
    auto scalar_fun = [vector_fun](const std::vector<mx::array>& inputs) {
      auto out = vector_fun(inputs);
      if (out.empty()) {
        throw std::invalid_argument("[grad] callable must return at least one array");
      }
      return out.at(0);
    };
    auto grad_fn = mx::grad(scalar_fun, argnums_from_value(argnums));

    VALUE refs = rb_ary_new();
    rb_ary_push(refs, fun);
    return function_wrap_vector(std::move(grad_fn), refs);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_value_and_grad(int argc, VALUE* argv, VALUE) {
  try {
    VALUE fun;
    VALUE argnums;
    rb_scan_args(argc, argv, "11", &fun, &argnums);

    auto vector_fun = vector_function_from_callable(fun);
    auto scalar_fun = [vector_fun](const std::vector<mx::array>& inputs) {
      auto out = vector_fun(inputs);
      if (out.empty()) {
        throw std::invalid_argument("[value_and_grad] callable must return at least one array");
      }
      return out.at(0);
    };
    auto value_grad_fn = mx::value_and_grad(scalar_fun, argnums_from_value(argnums));

    auto wrapped =
        [value_grad_fn](const std::vector<mx::array>& inputs) -> std::pair<
            std::vector<mx::array>,
            std::vector<mx::array>> {
      auto result = value_grad_fn(inputs);
      return {{result.first}, result.second};
    };

    VALUE refs = rb_ary_new();
    rb_ary_push(refs, fun);
    return function_wrap_value_grad(std::move(wrapped), refs);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_vmap(int argc, VALUE* argv, VALUE) {
  try {
    VALUE fun;
    VALUE in_axes;
    VALUE out_axes;
    rb_scan_args(argc, argv, "12", &fun, &in_axes, &out_axes);

    auto vmapped = mx::vmap(
        vector_function_from_callable(fun),
        vmap_axes_from_value(in_axes),
        vmap_axes_from_value(out_axes));

    VALUE refs = rb_ary_new();
    rb_ary_push(refs, fun);
    return function_wrap_vector(std::move(vmapped), refs);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

// Convert the nested records in ExportCallbackInput without going through
// JSON. Constants remain arrays and input/output descriptors retain dtypes.
template <class T>
static VALUE export_value(const T& value) {
  if constexpr (std::is_same_v<T, std::string>) {
    return rb_utf8_str_new(value.data(), value.size());
  } else if constexpr (std::is_same_v<T, mx::array>) {
    return array_wrap(value);
  } else if constexpr (std::is_same_v<T, mx::Dtype>) {
    return dtype_wrap(value);
  } else if constexpr (std::is_same_v<T, bool>) {
    return value ? Qtrue : Qfalse;
  } else if constexpr (std::is_integral_v<T>) {
    return std::is_signed_v<T> ? LL2NUM(value) : ULL2NUM(value);
  } else if constexpr (std::is_floating_point_v<T>) {
    return DBL2NUM(value);
  } else if constexpr (std::is_same_v<T, std::optional<float>>) {
    return value ? DBL2NUM(*value) : Qnil;
  } else if constexpr (requires { std::variant_size<T>::value; }) {
    return std::visit(
        [](const auto& item) { return export_value(item); }, value);
  } else if constexpr (requires { std::tuple_size<T>::value; }) {
    VALUE tuple = rb_ary_new_capa(std::tuple_size_v<T>);
    std::apply(
        [&](const auto&... item) {
          (rb_ary_push(tuple, export_value(item)), ...);
        },
        value);
    return tuple;
  } else {
    VALUE array = rb_ary_new_capa(value.size());
    for (const auto& item : value)
      rb_ary_push(array, export_value(item));
    return array;
  }
}

static VALUE core_export_function(int argc, VALUE* argv, VALUE) {
  try {
    if (argc < 2) {
      rb_raise(rb_eArgError, "export_function expects at least file and callable");
    }
    VALUE file = argv[0];
    VALUE fun = argv[1];

    bool shapeless = false;
    int end = argc;
    std::string metadata;
    VALUE kwargs_hash = Qnil;
    if (rb_keyword_given_p()) {
      VALUE options = rb_hash_dup(argv[--end]);
      VALUE meta = rb_hash_delete(options, ID2SYM(rb_intern("metadata")));
      if (!NIL_P(meta))
        metadata = string_from_ruby(meta);
      shapeless =
          RTEST(rb_hash_delete(options, ID2SYM(rb_intern("shapeless"))));
      if (RHASH_SIZE(options))
        kwargs_hash = options;
    }
    if (end > 2 && (argv[end - 1] == Qtrue || argv[end - 1] == Qfalse)) {
      shapeless = RTEST(argv[end - 1]);
      end -= 1;
    }

    std::vector<VALUE> extras;
    extras.reserve(static_cast<size_t>(std::max(0, end - 2)));
    for (int i = 2; i < end; ++i) {
      extras.push_back(argv[i]);
    }

    if (!extras.empty() && RB_TYPE_P(extras.back(), T_HASH)) {
      if (!NIL_P(kwargs_hash))
        rb_raise(rb_eArgError, "multiple keyword argument hashes");
      kwargs_hash = extras.back();
      extras.pop_back();
    }

    mx::Args args;
    if (extras.size() == 1) {
      VALUE item = extras[0];
      if (rb_obj_is_kind_of(item, cArray)) {
        args.push_back(array_unwrap(item));
      } else if (RB_TYPE_P(item, T_ARRAY)) {
        args = array_vector_from_ruby(item);
      } else {
        args.push_back(array_from_ruby(item, std::nullopt));
      }
    } else {
      args.reserve(extras.size());
      for (VALUE item : extras) {
        args.push_back(array_from_ruby(item, std::nullopt));
      }
    }
    mx::Kwargs kwargs = NIL_P(kwargs_hash) ? mx::Kwargs{} : array_map_from_ruby_hash(kwargs_hash);
    if (args.empty() && kwargs.empty()) {
      rb_raise(
          rb_eArgError,
          "[export_function] Inputs must include at least one positional or keyword array");
    }

    auto trace = args_kwargs_function_from_callable(fun);
    if (rb_respond_to(file, symbol_ids().call)) {
      if (!metadata.empty())
        throw std::invalid_argument(
            "metadata is only supported when exporting to a file");
      mx::ExportCallback callback =
          [file](const mx::ExportCallbackInput& record) {
            VALUE fields = rb_hash_new();
            for (const auto& [key, value] : record)
              rb_hash_aset(fields, export_value(key), export_value(value));
            call_ruby(file, rb_ary_new_from_args(1, fields));
          };
      mx::export_function(callback, trace, args, kwargs, shapeless);
    } else {
      mx::export_function(
          string_from_ruby(file), trace, args, kwargs, shapeless, metadata);
    }
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_import_function(VALUE, VALUE file, VALUE return_metadata) {
  try {
    auto imported = mx::import_function(string_from_ruby(file));
    auto wrapped = [imported](const mx::Args& args, const mx::Kwargs& kwargs) mutable {
      return imported(args, kwargs);
    };
    VALUE refs = rb_ary_new();
    rb_ary_push(refs, file);
    VALUE function =
        function_wrap_args_kwargs(std::move(wrapped), refs, false, true);
    if (!RTEST(return_metadata))
      return function;
    const auto& metadata = imported.metadata();
    return rb_ary_new_from_args(
        2, function, rb_utf8_str_new(metadata.data(), metadata.size()));
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_exporter(int argc, VALUE* argv, VALUE) {
  try {
    VALUE file;
    VALUE fun;
    VALUE shapeless;
    VALUE metadata;
    rb_scan_args(argc, argv, "22", &file, &fun, &shapeless, &metadata);
    auto exporter = mx::exporter(
        string_from_ruby(file),
        args_kwargs_function_from_callable(fun),
        RTEST(shapeless),
        NIL_P(metadata) ? std::string{} : string_from_ruby(metadata));
    VALUE refs = rb_ary_new();
    rb_ary_push(refs, file);
    rb_ary_push(refs, fun);
    return function_exporter_wrap(std::move(exporter), refs);
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_export_to_dot(int argc, VALUE* argv, VALUE) {
  try {
    if (argc < 2) {
      rb_raise(rb_eArgError, "export_to_dot expects a path and at least one output");
    }

    auto outputs = arrays_from_trees(argc - 1, argv + 1);

    std::ofstream out(string_from_ruby(argv[0]));
    if (!out.is_open()) {
      rb_raise(rb_eRuntimeError, "failed to open output file");
    }
    mx::export_to_dot(out, outputs);
    return Qnil;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_bool_(VALUE) { return dtype_wrap(mx::bool_); }
static VALUE core_uint8(VALUE) { return dtype_wrap(mx::uint8); }
static VALUE core_uint16(VALUE) { return dtype_wrap(mx::uint16); }
static VALUE core_uint32(VALUE) { return dtype_wrap(mx::uint32); }
static VALUE core_uint64(VALUE) { return dtype_wrap(mx::uint64); }
static VALUE core_int8(VALUE) { return dtype_wrap(mx::int8); }
static VALUE core_int16(VALUE) { return dtype_wrap(mx::int16); }
static VALUE core_int32(VALUE) { return dtype_wrap(mx::int32); }
static VALUE core_int64(VALUE) { return dtype_wrap(mx::int64); }
static VALUE core_float16(VALUE) { return dtype_wrap(mx::float16); }
static VALUE core_float32(VALUE) { return dtype_wrap(mx::float32); }
static VALUE core_float64(VALUE) { return dtype_wrap(mx::float64); }
static VALUE core_bfloat16(VALUE) { return dtype_wrap(mx::bfloat16); }
static VALUE core_complex64(VALUE) { return dtype_wrap(mx::complex64); }

static VALUE core_complexfloating(VALUE) { return category_to_symbol(mx::complexfloating); }
static VALUE core_floating(VALUE) { return category_to_symbol(mx::floating); }
static VALUE core_inexact(VALUE) { return category_to_symbol(mx::inexact); }
static VALUE core_signedinteger(VALUE) { return category_to_symbol(mx::signedinteger); }
static VALUE core_unsignedinteger(VALUE) { return category_to_symbol(mx::unsignedinteger); }
static VALUE core_integer(VALUE) { return category_to_symbol(mx::integer); }
static VALUE core_number(VALUE) { return category_to_symbol(mx::number); }
static VALUE core_generic(VALUE) { return category_to_symbol(mx::generic); }

using DtypeOrCategory = std::variant<mx::Dtype, mx::Dtype::Category>;

static DtypeOrCategory dtype_or_category_from_value(VALUE value) {
  if (rb_obj_is_kind_of(value, cDtype)) {
    return dtype_unwrap(value);
  }

  VALUE symbol = value;
  if (RB_TYPE_P(value, T_STRING)) {
    symbol = rb_str_intern(value);
  }
  if (!SYMBOL_P(symbol)) {
    rb_raise(rb_eArgError, "expected dtype or dtype category symbol");
  }

  if (symbol_is_dtype(symbol)) {
    return dtype_from_symbol(symbol);
  }

  return category_from_symbol(symbol);
}

static VALUE core_issubdtype(VALUE, VALUE a, VALUE b) {
  try {
    auto lhs = dtype_or_category_from_value(a);
    auto rhs = dtype_or_category_from_value(b);

    bool result = false;
    if (std::holds_alternative<mx::Dtype>(lhs) && std::holds_alternative<mx::Dtype>(rhs)) {
      result = mx::issubdtype(std::get<mx::Dtype>(lhs), std::get<mx::Dtype>(rhs));
    } else if (std::holds_alternative<mx::Dtype::Category>(lhs) && std::holds_alternative<mx::Dtype>(rhs)) {
      result = mx::issubdtype(std::get<mx::Dtype::Category>(lhs), std::get<mx::Dtype>(rhs));
    } else if (std::holds_alternative<mx::Dtype>(lhs) && std::holds_alternative<mx::Dtype::Category>(rhs)) {
      result = mx::issubdtype(std::get<mx::Dtype>(lhs), std::get<mx::Dtype::Category>(rhs));
    } else {
      result = mx::issubdtype(
          std::get<mx::Dtype::Category>(lhs),
          std::get<mx::Dtype::Category>(rhs));
    }

    return result ? Qtrue : Qfalse;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

static VALUE core_pi(VALUE) {
  return DBL2NUM(3.1415926535897932384626433);
}

static VALUE core_e(VALUE) {
  return DBL2NUM(2.71828182845904523536028747135266249775724709369995);
}

static VALUE core_euler_gamma(VALUE) {
  return DBL2NUM(0.5772156649015328606065120900824024310421);
}

static VALUE core_inf(VALUE) {
  return DBL2NUM(std::numeric_limits<double>::infinity());
}

static VALUE core_nan(VALUE) {
  return DBL2NUM(std::numeric_limits<double>::quiet_NaN());
}

static VALUE core_newaxis(VALUE) {
  return Qnil;
}

template <typename F>
static VALUE with_mlx_errors(F&& fn) {
  try {
    return fn();
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return Qnil;
  }
}

#include "state_guard.hpp"

// Build the usual lazy graphs without passing the intermediate transpose
// or sigmoid through Ruby. A nil result requests normal Ruby dispatch for
// custom operands, including arrays with singleton methods.
static VALUE core_native_linear(int argc, VALUE* argv, VALUE) {
  rb_check_arity(argc, 2, 3);
  for (int i = 0; i < argc; ++i) {
    if (rb_class_of(argv[i]) != cArray) {
      return Qnil;
    }
  }
  return with_mlx_errors([&]() {
    auto input = array_handle(argv[0]);
    auto weight = mx::transpose(array_handle(argv[1]));
    if (argc == 3) {
      return array_wrap(mx::addmm(array_handle(argv[2]), input, weight));
    }
    return array_wrap(call_mx_array_without_gvl([&]() {
#if defined(__linux__) && defined(__x86_64__)
      return mlx_ruby::DenseProjection16::project(input, weight);
#else
      return mx::matmul(input, weight);
#endif
    }));
  });
}

#if defined(__linux__) && defined(__x86_64__)
static VALUE core_native_cpu_affine4(VALUE, VALUE x, VALUE w, VALUE scales, VALUE biases) {
  if (mx::default_device().type != mx::Device::cpu) {
    return Qnil;
  }
  for (VALUE arg : {x, w, scales, biases}) {
    if (rb_class_of(arg) != cArray) {
      return Qnil;
    }
  }
  return with_mlx_errors([&]() {
    auto input = array_handle(x);
    auto weight = array_handle(w);
    auto scale = array_handle(scales);
    auto bias = array_handle(biases);
    if (input.is_tracer() || weight.is_tracer() || scale.is_tracer() || bias.is_tracer() ||
        (input.dtype() != mx::float16 && input.dtype() != mx::bfloat16) ||
        scale.dtype() != input.dtype() || bias.dtype() != input.dtype() ||
        weight.dtype() != mx::uint32 || weight.ndim() != 2 || scale.ndim() != 2 ||
        bias.shape() != scale.shape() || input.ndim() == 0 || !input.size() || !weight.size()) {
      return Qnil;
    }
    // One scale and bias are required for every 64 weights in each row.
    const int k = input.shape(-1);
    if (k % 64 || weight.shape(0) != scale.shape(0) ||
        weight.shape(1) != k / 8 || scale.shape(1) != k / 64) {
      throw std::invalid_argument("[quantized_matmul] Incompatible 4-bit projection dimensions");
    }
    // Use MLX's shape and dtype rules and retain its ordinary implementation
    // for strided views.
    auto result = mx::quantized_matmul(input, weight, scale, bias, true, 64, 4);
    return array_wrap(mx::array(
        result.shape(), result.dtype(),
        std::make_shared<mlx_ruby::PackedAffine4>(result.primitive_ptr()), result.inputs()));
  });
}
#endif

static VALUE core_native_cpu_rms_norm(VALUE, VALUE x, VALUE weight, VALUE eps) {
  if (rb_class_of(x) != cArray || rb_class_of(weight) != cArray) {
    return Qnil;
  }
  return with_mlx_errors([&]() {
    if (mx::default_device().type != mx::Device::cpu) {
      return Qnil;
    }
    const auto input = array_handle(x);
    const auto w = array_handle(weight);
    if (input.is_tracer() || w.is_tracer() || input.ndim() == 0 || input.size() == 0 ||
        w.ndim() != 1 || w.shape(0) != input.shape(-1) || w.dtype() != input.dtype() ||
        (input.dtype() != mx::float32 && input.dtype() != mx::float16 && input.dtype() != mx::bfloat16)) {
      return Qnil;
    }
    const auto stream = mx::to_stream({});
    const auto values = mx::astype(input, mx::float32, stream);
    const auto means = mx::mean(mx::square(values, stream), -1, true, stream);
    const auto epsilon = static_cast<float>(NUM2DBL(eps));
    return array_wrap(mx::array(
        input.shape(), input.dtype(), std::make_shared<mlx_ruby::ApplyRMSNorm>(stream, epsilon),
        {input, means, w}));
  });
}

static VALUE core_native_apply_rotary(VALUE, VALUE x, VALUE phases) {
  if (rb_class_of(x) != cArray || rb_class_of(phases) != cArray) {
    return Qnil;
  }
  return with_mlx_errors([&]() {
    const auto input = array_handle(x);
    const auto table = array_handle(phases);
    const auto stream = mx::to_stream({});
    if (stream.device != mx::Device::cpu || input.is_tracer() || table.is_tracer() ||
        input.ndim() != 4 || input.size() == 0 || input.shape(3) % 2 != 0 ||
        table.ndim() != 3 || table.shape(0) != 1 ||
        table.shape(1) != input.shape(2) || table.shape(2) != input.shape(3) ||
        table.dtype() != input.dtype() ||
        (input.dtype() != mx::float32 && input.dtype() != mx::float16 && input.dtype() != mx::bfloat16)) {
      return Qnil;
    }
    return array_wrap(mx::array(
        input.shape(), input.dtype(), std::make_shared<mlx_ruby::ApplyRotary>(stream),
        {input, table}));
  });
}

static bool can_compile_on_gpu(const mx::array& input) {
  return compile_enabled && !mlx_ruby::GraphReplay::recording() &&
      mx::default_device().type == mx::Device::gpu && !input.is_tracer() &&
      mx::issubdtype(input.dtype(), mx::floating);
}

static VALUE core_native_silu(VALUE, VALUE x) {
  if (rb_class_of(x) != cArray) {
    return Qnil;
  }
  return with_mlx_errors([&]() {
    auto input = array_handle(x);
    if (can_compile_on_gpu(input)) {
      // A captureless function has a stable cache identity in MLX.
      using Arrays = std::vector<mx::array>;
      auto fused = mx::compile(
          [](const Arrays& args) {
            return Arrays{mx::multiply(args[0], mx::sigmoid(args[0]))};
          },
          true);
      auto result = fused({input});
      return array_wrap(std::move(result.front()));
    }
    auto sigmoid = mx::sigmoid(input);
    return array_wrap(call_mx_array_without_gvl(
        [&]() { return mx::multiply(input, sigmoid); }));
  });
}

static VALUE core_compile_key(VALUE, VALUE x) {
  if (!compile_enabled || mlx_ruby::GraphReplay::recording() || rb_class_of(x) != cArray) {
    return Qnil;
  }
  return with_mlx_errors([&]() -> VALUE {
    return array_reference(x).is_tracer() ? Qnil : ULONG2NUM(compile_generation);
  });
}

static VALUE core_gpu_compile_key(VALUE, VALUE x) {
  if (rb_class_of(x) != cArray) {
    return Qnil;
  }
  return with_mlx_errors([&]() -> VALUE {
    return can_compile_on_gpu(array_reference(x)) ? ULONG2NUM(compile_generation) : Qnil;
  });
}

// Custom transforms may survive the Ruby call that produced their graph.
// A primitive can be freed on an MLX worker, where the Ruby GC API cannot
// be used. Only keep weak references here. Ruby marks live callbacks and
// prunes expired entries under the GVL at collection time.
using TransformRoots = std::vector<std::weak_ptr<VALUE>>;
static TransformRoots transform_roots;

static void mark_transform_callbacks(void* ptr) {
  auto& roots = *static_cast<TransformRoots*>(ptr);
  std::erase_if(roots, [](const auto& weak) {
    if (auto callbacks = weak.lock()) {
      rb_gc_mark(*callbacks);
      return false;
    }
    return true;
  });
}

static const rb_data_type_t transform_roots_type = {
    "MLX::Core::TransformRoots",
    {mark_transform_callbacks, nullptr, nullptr, nullptr, nullptr},
    nullptr,
    nullptr,
    0,
};

static VALUE ruby_axis_list(const std::vector<int>& axes) {
  VALUE list = rb_ary_new_capa(axes.size());
  for (int axis : axes)
    rb_ary_push(list, axis < 0 ? Qnil : INT2NUM(axis));
  return list;
}

static VALUE native_custom_apply(VALUE, VALUE inputs, VALUE callbacks) {
  return with_mlx_errors([&]() -> VALUE {
    if (mlx_ruby::GraphReplay::recording()) {
      throw std::invalid_argument("[compile_graph] Unsupported primitive CustomTransforms");
    }
    Check_Type(callbacks, T_ARRAY);
    if (RARRAY_LEN(callbacks) != 4)
      throw std::invalid_argument(
          "expected forward, vjp, jvp and vmap callbacks");
    using Arrays = std::vector<mx::array>;
    using Axes = std::vector<int>;
    auto values = array_vector_from_ruby(inputs);
    auto refs = std::make_shared<VALUE>(callbacks);
    auto invoke = [refs](int index, VALUE args) {
      return call_ruby(rb_ary_entry(*refs, index), args);
    };
    auto forward = [invoke](const Arrays& args) {
      auto result =
          invoke(0, rb_ary_new_from_args(1, ruby_array_of_arrays(args)));
      return array_vector_from_ruby(result);
    };

    if (std::none_of(values.begin(), values.end(), [](const auto& a) {
          return a.is_tracer();
        })) {
      return ruby_array_of_arrays(forward(values));
    }

    transform_roots.emplace_back(refs);
    std::optional<
        std::function<Arrays(const Arrays&, const Arrays&, const Arrays&)>>
        vjp;
    std::optional<
        std::function<Arrays(const Arrays&, const Arrays&, const Axes&)>>
        jvp;
    std::optional<
        std::function<std::pair<Arrays, Axes>(const Arrays&, const Axes&)>>
        vmap;
    if (!NIL_P(rb_ary_entry(callbacks, 1))) {
      vjp = [invoke](
                const Arrays& primals,
                const Arrays& cotangents,
                const Arrays& outputs) {
        VALUE args = rb_ary_new();
        rb_ary_push(args, ruby_array_of_arrays(primals));
        rb_ary_push(args, ruby_array_of_arrays(cotangents));
        rb_ary_push(args, ruby_array_of_arrays(outputs));
        auto result = array_vector_from_ruby(invoke(1, args));
        if (result.size() != primals.size())
          throw std::invalid_argument(
              "custom vjp must return one gradient per input array");
        return result;
      };
    }
    if (!NIL_P(rb_ary_entry(callbacks, 2))) {
      jvp = [invoke](
                const Arrays& primals,
                const Arrays& tangents,
                const Axes& argnums) {
        VALUE args = rb_ary_new();
        rb_ary_push(args, ruby_array_of_arrays(primals));
        rb_ary_push(args, ruby_array_of_arrays(tangents));
        rb_ary_push(args, ruby_axis_list(argnums));
        return array_vector_from_ruby(invoke(2, args));
      };
    }
    if (!NIL_P(rb_ary_entry(callbacks, 3))) {
      vmap = [invoke](const Arrays& primals, const Axes& axes) {
        VALUE args = rb_ary_new();
        rb_ary_push(args, ruby_array_of_arrays(primals));
        rb_ary_push(args, ruby_axis_list(axes));
        VALUE result = invoke(3, args);
        Check_Type(result, T_ARRAY);
        return std::make_pair(
            array_vector_from_ruby(rb_ary_entry(result, 0)),
            int_vector_from_ruby(rb_ary_entry(result, 1)));
      };
    }
    auto fun = mx::custom_function(forward, vjp, jvp, vmap);
    return ruby_array_of_arrays(fun(values));
  });
}

static VALUE
core_fft(VALUE, VALUE input, VALUE n, VALUE axis, VALUE norm, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    auto s = stream_or_device_from_value(stream);
    auto mode = fft_norm(norm);
    int dim = NUM2INT(axis);
    return array_wrap(
        NIL_P(n) ? mxfft::fft(a, dim, mode, s)
                 : mxfft::fft(a, NUM2INT(n), dim, mode, s));
  });
}

static VALUE
core_ifft(VALUE, VALUE input, VALUE n, VALUE axis, VALUE norm, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    auto s = stream_or_device_from_value(stream);
    auto mode = fft_norm(norm);
    int dim = NUM2INT(axis);
    return array_wrap(
        NIL_P(n) ? mxfft::ifft(a, dim, mode, s)
                 : mxfft::ifft(a, NUM2INT(n), dim, mode, s));
  });
}

static VALUE
core_rfft(VALUE, VALUE input, VALUE n, VALUE axis, VALUE norm, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    auto s = stream_or_device_from_value(stream);
    auto mode = fft_norm(norm);
    int dim = NUM2INT(axis);
    return array_wrap(
        NIL_P(n) ? mxfft::rfft(a, dim, mode, s)
                 : mxfft::rfft(a, NUM2INT(n), dim, mode, s));
  });
}

static VALUE
core_irfft(VALUE, VALUE input, VALUE n, VALUE axis, VALUE norm, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    auto s = stream_or_device_from_value(stream);
    auto mode = fft_norm(norm);
    int dim = NUM2INT(axis);
    return array_wrap(
        NIL_P(n) ? mxfft::irfft(a, dim, mode, s)
                 : mxfft::irfft(a, NUM2INT(n), dim, mode, s));
  });
}

static VALUE
core_hfft(VALUE, VALUE input, VALUE n, VALUE axis, VALUE norm, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    auto s = stream_or_device_from_value(stream);
    auto mode = fft_norm(norm);
    int dim = NUM2INT(axis);
    return array_wrap(
        NIL_P(n) ? mxfft::hfft(a, dim, mode, s)
                 : mxfft::hfft(a, NUM2INT(n), dim, mode, s));
  });
}

static VALUE
core_ihfft(VALUE, VALUE input, VALUE n, VALUE axis, VALUE norm, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    auto s = stream_or_device_from_value(stream);
    auto mode = fft_norm(norm);
    int dim = NUM2INT(axis);
    return array_wrap(
        NIL_P(n) ? mxfft::ihfft(a, dim, mode, s)
                 : mxfft::ihfft(a, NUM2INT(n), dim, mode, s));
  });
}

static VALUE
core_fft2(VALUE, VALUE input, VALUE n, VALUE axes, VALUE norm, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    auto s = stream_or_device_from_value(stream);
    auto mode = fft_norm(norm);
    auto dims = optional_axis_vector_from_value(axes);
    if (NIL_P(n)) {
      return array_wrap(
          dims ? mxfft::fftn(a, *dims, mode, s) : mxfft::fftn(a, mode, s));
    }
    auto shape = shape_from_ruby(n);
    if (!dims) {
      dims.emplace();
      for (int i = -static_cast<int>(shape.size()); i < 0; ++i)
        dims->push_back(i);
    }
    return array_wrap(mxfft::fftn(a, shape, *dims, mode, s));
  });
}

static VALUE
core_ifft2(VALUE, VALUE input, VALUE n, VALUE axes, VALUE norm, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    auto s = stream_or_device_from_value(stream);
    auto mode = fft_norm(norm);
    auto dims = optional_axis_vector_from_value(axes);
    if (NIL_P(n)) {
      return array_wrap(
          dims ? mxfft::ifftn(a, *dims, mode, s) : mxfft::ifftn(a, mode, s));
    }
    auto shape = shape_from_ruby(n);
    if (!dims) {
      dims.emplace();
      for (int i = -static_cast<int>(shape.size()); i < 0; ++i)
        dims->push_back(i);
    }
    return array_wrap(mxfft::ifftn(a, shape, *dims, mode, s));
  });
}

static VALUE
core_rfft2(VALUE, VALUE input, VALUE n, VALUE axes, VALUE norm, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    auto s = stream_or_device_from_value(stream);
    auto mode = fft_norm(norm);
    auto dims = optional_axis_vector_from_value(axes);
    if (NIL_P(n)) {
      return array_wrap(
          dims ? mxfft::rfftn(a, *dims, mode, s) : mxfft::rfftn(a, mode, s));
    }
    auto shape = shape_from_ruby(n);
    if (!dims) {
      dims.emplace();
      for (int i = -static_cast<int>(shape.size()); i < 0; ++i)
        dims->push_back(i);
    }
    return array_wrap(mxfft::rfftn(a, shape, *dims, mode, s));
  });
}

static VALUE
core_irfft2(VALUE, VALUE input, VALUE n, VALUE axes, VALUE norm, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    auto s = stream_or_device_from_value(stream);
    auto mode = fft_norm(norm);
    auto dims = optional_axis_vector_from_value(axes);
    if (NIL_P(n)) {
      return array_wrap(
          dims ? mxfft::irfftn(a, *dims, mode, s) : mxfft::irfftn(a, mode, s));
    }
    auto shape = shape_from_ruby(n);
    if (!dims) {
      dims.emplace();
      for (int i = -static_cast<int>(shape.size()); i < 0; ++i)
        dims->push_back(i);
    }
    return array_wrap(mxfft::irfftn(a, shape, *dims, mode, s));
  });
}

static VALUE
core_fftn(VALUE, VALUE input, VALUE n, VALUE axes, VALUE norm, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    auto s = stream_or_device_from_value(stream);
    auto mode = fft_norm(norm);
    auto dims = optional_axis_vector_from_value(axes);
    if (NIL_P(n)) {
      return array_wrap(
          dims ? mxfft::fftn(a, *dims, mode, s) : mxfft::fftn(a, mode, s));
    }
    auto shape = shape_from_ruby(n);
    if (!dims) {
      dims.emplace();
      for (int i = -static_cast<int>(shape.size()); i < 0; ++i)
        dims->push_back(i);
    }
    return array_wrap(mxfft::fftn(a, shape, *dims, mode, s));
  });
}

static VALUE
core_ifftn(VALUE, VALUE input, VALUE n, VALUE axes, VALUE norm, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    auto s = stream_or_device_from_value(stream);
    auto mode = fft_norm(norm);
    auto dims = optional_axis_vector_from_value(axes);
    if (NIL_P(n)) {
      return array_wrap(
          dims ? mxfft::ifftn(a, *dims, mode, s) : mxfft::ifftn(a, mode, s));
    }
    auto shape = shape_from_ruby(n);
    if (!dims) {
      dims.emplace();
      for (int i = -static_cast<int>(shape.size()); i < 0; ++i)
        dims->push_back(i);
    }
    return array_wrap(mxfft::ifftn(a, shape, *dims, mode, s));
  });
}

static VALUE
core_rfftn(VALUE, VALUE input, VALUE n, VALUE axes, VALUE norm, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    auto s = stream_or_device_from_value(stream);
    auto mode = fft_norm(norm);
    auto dims = optional_axis_vector_from_value(axes);
    if (NIL_P(n)) {
      return array_wrap(
          dims ? mxfft::rfftn(a, *dims, mode, s) : mxfft::rfftn(a, mode, s));
    }
    auto shape = shape_from_ruby(n);
    if (!dims) {
      dims.emplace();
      for (int i = -static_cast<int>(shape.size()); i < 0; ++i)
        dims->push_back(i);
    }
    return array_wrap(mxfft::rfftn(a, shape, *dims, mode, s));
  });
}

static VALUE
core_irfftn(VALUE, VALUE input, VALUE n, VALUE axes, VALUE norm, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    auto s = stream_or_device_from_value(stream);
    auto mode = fft_norm(norm);
    auto dims = optional_axis_vector_from_value(axes);
    if (NIL_P(n)) {
      return array_wrap(
          dims ? mxfft::irfftn(a, *dims, mode, s) : mxfft::irfftn(a, mode, s));
    }
    auto shape = shape_from_ruby(n);
    if (!dims) {
      dims.emplace();
      for (int i = -static_cast<int>(shape.size()); i < 0; ++i)
        dims->push_back(i);
    }
    return array_wrap(mxfft::irfftn(a, shape, *dims, mode, s));
  });
}

static VALUE core_fftfreq(VALUE, VALUE n, VALUE d, VALUE dtype, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mxfft::fftfreq(
            NUM2INT(n),
            NUM2DBL(d),
            optional_dtype_from_value(dtype).value_or(mx::float32),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_rfftfreq(VALUE, VALUE n, VALUE d, VALUE dtype, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mxfft::rfftfreq(
            NUM2INT(n),
            NUM2DBL(d),
            optional_dtype_from_value(dtype).value_or(mx::float32),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_stft(
    VALUE,
    VALUE x,
    VALUE n_fft,
    VALUE hop,
    VALUE win,
    VALUE window,
    VALUE center,
    VALUE pad,
    VALUE norm,
    VALUE onesided,
    VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mxfft::stft(
            array_unwrap(x),
            NUM2INT(n_fft),
            optional_int(hop),
            optional_int(win),
            optional_array_from_value(window),
            RTEST(center),
            string_from_ruby(pad),
            fft_norm(norm),
            optional_bool(onesided),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_istft(
    VALUE,
    VALUE x,
    VALUE n_fft,
    VALUE hop,
    VALUE win,
    VALUE window,
    VALUE center,
    VALUE norm,
    VALUE onesided,
    VALUE length,
    VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mxfft::istft(
            array_unwrap(x),
            optional_int(n_fft),
            optional_int(hop),
            optional_int(win),
            optional_array_from_value(window),
            RTEST(center),
            fft_norm(norm),
            optional_bool(onesided),
            optional_int(length),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_trunc(VALUE, VALUE a, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mx::trunc(
            array_from_ruby(a, std::nullopt),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_positive(VALUE, VALUE a, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mx::positive(
            array_from_ruby(a, std::nullopt),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_signbit(VALUE, VALUE a, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mx::signbit(
            array_from_ruby(a, std::nullopt),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_matrix_transpose(VALUE, VALUE a, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mx::matrix_transpose(
            array_from_ruby(a, std::nullopt),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_det(VALUE, VALUE a, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mxlinalg::det(
            array_from_ruby(a, std::nullopt),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_bartlett(VALUE, VALUE n, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mx::bartlett(NUM2INT(n), stream_or_device_from_value(stream)));
  });
}

static VALUE core_blackman(VALUE, VALUE n, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mx::blackman(NUM2INT(n), stream_or_device_from_value(stream)));
  });
}

static VALUE core_ones_like(VALUE, VALUE a, VALUE dtype, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mx::ones_like(
            array_unwrap(a),
            optional_dtype_from_value(dtype).value_or(array_unwrap(a).dtype()),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_zeros_like(VALUE, VALUE a, VALUE dtype, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mx::zeros_like(
            array_unwrap(a),
            optional_dtype_from_value(dtype).value_or(array_unwrap(a).dtype()),
            stream_or_device_from_value(stream)));
  });
}

static VALUE
core_full_like(VALUE, VALUE a, VALUE vals, VALUE dtype, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mx::full_like(
            array_unwrap(a),
            array_from_ruby(vals, std::nullopt),
            optional_dtype_from_value(dtype).value_or(array_unwrap(a).dtype()),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_linspace(
    VALUE,
    VALUE start,
    VALUE stop,
    VALUE num,
    VALUE dtype,
    VALUE endpoint,
    VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mx::linspace(
            NUM2DBL(start),
            NUM2DBL(stop),
            NUM2INT(num),
            RTEST(endpoint),
            optional_dtype_from_value(dtype).value_or(mx::float32),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_vecdot(VALUE, VALUE a, VALUE b, VALUE axis, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mx::vecdot(
            array_from_ruby(a, std::nullopt),
            array_from_ruby(b, std::nullopt),
            NUM2INT(axis),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_logical_xor(VALUE, VALUE a, VALUE b, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mx::logical_xor(
            array_from_ruby(a, std::nullopt),
            array_from_ruby(b, std::nullopt),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_cross_entropy(VALUE, VALUE a, VALUE b, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mxfast::cross_entropy(
            array_from_ruby(a, std::nullopt),
            array_from_ruby(b, std::nullopt),
            stream_or_device_from_value(stream)));
  });
}

static VALUE
core_grouped_mm(VALUE, VALUE a, VALUE b, VALUE offsets, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mx::grouped_mm(
            array_from_ruby(a, std::nullopt),
            array_from_ruby(b, std::nullopt),
            array_unwrap(offsets),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_gather_qqmm(
    VALUE,
    VALUE x,
    VALUE w,
    VALUE scales,
    VALUE lhs,
    VALUE rhs,
    VALUE group_size,
    VALUE bits,
    VALUE mode,
    VALUE scale_x,
    VALUE scale_w,
    VALUE sorted,
    VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mx::gather_qqmm(
            array_unwrap(x),
            array_unwrap(w),
            optional_array_from_value(scales),
            optional_array_from_value(lhs),
            optional_array_from_value(rhs),
            optional_int(group_size),
            optional_int(bits),
            string_from_ruby(mode),
            optional_array_from_value(scale_x),
            optional_array_from_value(scale_w),
            RTEST(sorted),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_gated_delta_update(
    VALUE,
    VALUE q,
    VALUE k,
    VALUE v,
    VALUE gamma,
    VALUE beta,
    VALUE initial,
    VALUE mask,
    VALUE state_at,
    VALUE intermediate,
    VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return ruby_array_of_arrays(
        mxfast::gated_delta_update(
            array_unwrap(q),
            array_unwrap(k),
            array_unwrap(v),
            array_unwrap(gamma),
            array_unwrap(beta),
            optional_array_from_value(initial),
            optional_array_from_value(mask),
            optional_int(state_at),
            RTEST(intermediate),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_unstack(VALUE, VALUE a, VALUE axis, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return ruby_array_of_arrays(
        mx::unstack(
            array_from_ruby(a, std::nullopt),
            NUM2INT(axis),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_vector_norm(
    VALUE,
    VALUE a,
    VALUE ord,
    VALUE axis,
    VALUE keepdims,
    VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        mxlinalg::vector_norm(
            array_from_ruby(a, std::nullopt),
            NUM2DBL(ord),
            optional_axis_vector_from_value(axis),
            RTEST(keepdims),
            stream_or_device_from_value(stream)));
  });
}

static VALUE core_slogdet(VALUE, VALUE a, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto [sign, logdet] = mxlinalg::slogdet(
        array_from_ruby(a, std::nullopt), stream_or_device_from_value(stream));
    return ruby_array_of_arrays({sign, logdet});
  });
}

static VALUE
core_minmax(VALUE, VALUE a, VALUE axis, VALUE keepdims, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto x = array_from_ruby(a, std::nullopt);
    auto s = stream_or_device_from_value(stream);
    auto axes = optional_axis_vector_from_value(axis);
    auto result = axes ? mx::minmax(x, *axes, RTEST(keepdims), s)
                       : mx::minmax(x, RTEST(keepdims), s);
    return ruby_array_of_arrays({std::get<0>(result), std::get<1>(result)});
  });
}

static VALUE
core_count_nonzero(VALUE, VALUE a, VALUE axis, VALUE keepdims, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto x = array_from_ruby(a, std::nullopt);
    auto s = stream_or_device_from_value(stream);
    auto axes = optional_axis_vector_from_value(axis);
    auto result = axes ? mx::count_nonzero(x, *axes, RTEST(keepdims), s)
                       : mx::count_nonzero(x, RTEST(keepdims), s);
    return array_wrap(result);
  });
}

static VALUE core_flip(VALUE, VALUE a, VALUE axis, VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto x = array_from_ruby(a, std::nullopt);
    auto s = stream_or_device_from_value(stream);
    auto axes = optional_axis_vector_from_value(axis);
    auto result = axes ? mx::flip(x, *axes, s) : mx::flip(x, s);
    return array_wrap(result);
  });
}

static VALUE core_searchsorted(
    VALUE,
    VALUE a,
    VALUE b,
    VALUE side,
    VALUE sorter,
    VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto sorted = array_from_ruby(a, std::nullopt);
    auto values = array_from_ruby(b, std::nullopt);
    auto direction = string_from_ruby(side);
    auto s = stream_or_device_from_value(stream);
    return array_wrap(
        NIL_P(sorter)
            ? mx::searchsorted(sorted, values, direction, s)
            : mx::searchsorted(
                  sorted, values, direction, array_unwrap(sorter), s));
  });
}

static VALUE core_diff(
    VALUE,
    VALUE a,
    VALUE n,
    VALUE axis,
    VALUE prepend,
    VALUE append,
    VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    auto s = stream_or_device_from_value(stream);
    std::vector<mx::array> parts;
    if (!NIL_P(prepend))
      parts.push_back(array_unwrap(prepend));
    parts.push_back(array_unwrap(a));
    if (!NIL_P(append))
      parts.push_back(array_unwrap(append));
    int dim = NUM2INT(axis);
    auto x = parts.size() == 1 ? parts.front() : mx::concatenate(parts, dim, s);
    return array_wrap(mx::diff(x, NUM2INT(n), dim, s));
  });
}

static VALUE core_unique(
    VALUE,
    VALUE a,
    VALUE size,
    VALUE index,
    VALUE inverse,
    VALUE counts,
    VALUE fill,
    VALUE stream) {
  return with_mlx_errors([&]() -> VALUE {
    if (NIL_P(size))
      rb_raise(rb_eArgError, "unique requires size");
    auto out = mx::unique(
        array_unwrap(a),
        NUM2INT(size),
        RTEST(index),
        RTEST(inverse),
        RTEST(counts),
        optional_array_from_value(fill),
        stream_or_device_from_value(stream));
    return out.size() == 1 ? array_wrap(out.front())
                           : ruby_array_of_arrays(out);
  });
}

static VALUE core_promote_types(VALUE, VALUE a, VALUE b) {
  return with_mlx_errors([&]() -> VALUE {
    return dtype_wrap(mx::promote_types(dtype_unwrap(a), dtype_unwrap(b)));
  });
}

static VALUE core_get_memory_limit(VALUE) {
  return with_mlx_errors(
      [&]() -> VALUE { return SIZET2NUM(mx::get_memory_limit()); });
}

static VALUE core_get_array_buffer_size(VALUE, VALUE trees) {
  return with_mlx_errors([&]() -> VALUE {
    auto arrays = arrays_from_trees(1, &trees);
    return SIZET2NUM(mx::get_array_buffer_size(arrays));
  });
}

static VALUE core_metal_is_nax_available(VALUE) {
  return with_mlx_errors(
      [&]() -> VALUE { return mxmetal::is_nax_available() ? Qtrue : Qfalse; });
}

static VALUE core_cuda_is_available(VALUE) {
  return with_mlx_errors(
      [&]() -> VALUE { return mx::cu::is_available() ? Qtrue : Qfalse; });
}

static VALUE core_cuda_get_arch_list(VALUE) {
  return with_mlx_errors([&]() -> VALUE {
    VALUE result = rb_ary_new();
    for (const auto& arch : mx::cu::get_arch_list())
      rb_ary_push(result, rb_str_new_cstr(arch.c_str()));
    return result;
  });
}

static VALUE core_new_thread_unsafe_stream(VALUE, VALUE device) {
  return with_mlx_errors([&]() -> VALUE {
    return stream_wrap(
        mx::new_thread_unsafe_stream(device_from_object_or_type(device)));
  });
}

static VALUE core_new_thread_local_stream(VALUE, VALUE device) {
  return with_mlx_errors([&]() -> VALUE {
    auto stream =
        mx::new_thread_local_stream(device_from_object_or_type(device));
    auto* wrapper = new StreamWrapper();
    wrapper->stream = stream;
    return TypedData_Wrap_Struct(
        cThreadLocalStream, &stream_data_type, wrapper);
  });
}

static VALUE core_clear_streams(VALUE) {
  return with_mlx_errors([&]() -> VALUE {
    // Stream destruction can block until outstanding work has finished.
    std::exception_ptr error;
    auto clear_without_gvl = [](void* data) -> void* {
      try {
        mx::clear_streams();
      } catch (...) {
        *static_cast<std::exception_ptr*>(data) = std::current_exception();
      }
      return nullptr;
    };
    rb_thread_call_without_gvl(clear_without_gvl, &error, RUBY_UBF_IO, nullptr);
    rethrow_captured_exception(error);
    return Qnil;
  });
}

static VALUE core_get_printoptions(VALUE) {
  return with_mlx_errors([&]() -> VALUE {
    return INT2NUM(mx::get_global_formatter().format_options.precision);
  });
}

static VALUE core_set_printoptions(VALUE, VALUE precision) {
  return with_mlx_errors([&]() -> VALUE {
    mx::set_printoptions({NUM2INT(precision)});
    return Qnil;
  });
}

static VALUE core_config_get(VALUE, VALUE name, VALUE fallback) {
  return with_mlx_errors([&]() -> VALUE {
    return INT2NUM(
        mx::config::get(string_from_ruby(name).c_str(), NUM2INT(fallback)));
  });
}

static VALUE core_config_update(VALUE, VALUE name, VALUE value) {
  return with_mlx_errors([&]() -> VALUE {
    mx::config::update(string_from_ruby(name).c_str(), NUM2INT(value));
    return Qnil;
  });
}

// A manually entered configuration must be destroyed on its own thread.
// Initialize MLX's thread-local list before this registry so that remaining
// scopes are destroyed before that list on thread exit.
static auto& manual_config_scopes() {
  using Scopes =
      std::unordered_map<uint64_t, std::unique_ptr<mx::config::ScopedUpdate>>;
  thread_local Scopes scopes = [] {
    mx::config::ScopedUpdate initialize(mx::config::ConfigDict{});
    return Scopes{};
  }();
  return scopes;
}

static VALUE core_finish_config_scope(VALUE, VALUE token) {
  auto& scopes = manual_config_scopes();
  if (!scopes.erase(NUM2ULL(token)))
    rb_raise(rb_eRuntimeError, "No configuration scope on this thread");
  return Qnil;
}

static VALUE core_config_scoped_update(VALUE, VALUE configs) {
  int state = 0;
  VALUE result = Qnil;
  try {
    mx::config::ConfigDict values;
    Check_Type(configs, T_ARRAY);
    for (long i = 0; i < RARRAY_LEN(configs); ++i) {
      VALUE pair = rb_ary_entry(configs, i);
      Check_Type(pair, T_ARRAY);
      values.emplace_back(
          string_from_ruby(rb_ary_entry(pair, 0)),
          NUM2INT(rb_ary_entry(pair, 1)));
    }
    if (!rb_block_given_p()) {
      thread_local uint64_t next_token = 0;
      auto token = ++next_token;
      manual_config_scopes().emplace(
          token, std::make_unique<mx::config::ScopedUpdate>(std::move(values)));
      return ULL2NUM(token);
    }
    auto scope = mx::config::scoped_update(std::move(values));
    result = rb_protect(core_stream_yield, Qnil, &state);
  } catch (const std::exception& error) {
    raise_std_exception(error);
  }
  if (state)
    rb_jump_tag(state);
  return result;
}

// Distributed layers use different collectives in their forward and backward
// passes.
static VALUE core_gather_shards(VALUE, VALUE input, VALUE group) {
  return with_mlx_errors([&]() -> VALUE {
    auto g = group_unwrap(group);
    const bool native = has_native_sum_scatter(group);
    auto gather = mx::custom_vjp(
        [g](const mx::Args& args) {
          return mx::Args{mxdist::all_gather(args[0], g)};
        },
        [g, native](
            const mx::Args&, const mx::Args& cotangents, const mx::Args&) {
          auto local = reduce_scatter(cotangents[0], g, native);
          return mx::Args{
              mx::divide(local, mx::array(g.size(), local.dtype()))};
        });
    return array_wrap(gather({array_unwrap(input)}).front());
  });
}

static VALUE core_sum_gradients(VALUE, VALUE input, VALUE group) {
  return with_mlx_errors([&]() -> VALUE {
    auto g = group_unwrap(group);
    auto identity = mx::custom_vjp(
        [](const mx::Args& args) { return args; },
        [g](const mx::Args&, const mx::Args& cotangents, const mx::Args&) {
          return mx::Args{mxdist::all_sum(cotangents[0], g)};
        });
    return array_wrap(identity({array_unwrap(input)}).front());
  });
}

static VALUE array_bytes(VALUE self) {
  return with_mlx_errors([&]() -> VALUE {
    auto data = mx::contiguous(array_unwrap(self), false, mx::Device::cpu);
    data.eval();
    if (!data.nbytes())
      return rb_str_new("", 0);
    return rb_str_new(
        reinterpret_cast<const char*>(data.data<char>()), data.nbytes());
  });
}

// A Ruby IO::Buffer is linear. Pack views into C order if necessary and
// retain an independent descriptor for the lifetime of the external buffer.
// Locking prevents #transfer or #resize from separating the pointer from
// its owner. Ruby keeps a slice's root buffer alive and validates it on use.
static ID buffer_owner_id() {
  static const ID id = rb_intern("__mlx_buffer_owner__");
  return id;
}

// A Metal allocation can be released by an MLX worker without the Ruby VM
// lock. Defer the unlock and removal of the GC root to a Ruby safe point.
struct BufferLease {
  VALUE object;
  BufferLease* next = nullptr;
  static inline std::atomic<BufferLease*> pending{nullptr};

  static void drain(void*) {
    auto* lease = pending.exchange(nullptr);
    while (lease) {
      rb_io_buffer_try_unlock(lease->object);
      rb_gc_unregister_address(&lease->object);
      auto* next = lease->next;
      delete lease;
      lease = next;
    }
  }

  static std::optional<mx::array> share(VALUE value, void* data, int size) {
    static const auto job = rb_postponed_job_preregister(0, drain, nullptr);
    if (job == POSTPONED_JOB_HANDLE_INVALID)
      return std::nullopt;

    auto buffer = mx::allocator::make_buffer(data, size);
    if (!buffer.ptr())
      return std::nullopt;

    auto* lease = new BufferLease{value};
    rb_io_buffer_lock(value);
    rb_gc_register_address(&lease->object);
    auto release = [lease](mx::allocator::Buffer b) {
      mx::allocator::release(b);
      lease->next = pending.load();
      while (!pending.compare_exchange_weak(lease->next, lease)) {
      }
      rb_postponed_job_trigger(job);
    };
    return mx::array(mx::allocator::Data(buffer, release), {size}, mx::uint8);
  }
};

static mx::array byte_array_from_ruby(
    VALUE value,
    const std::optional<mx::Dtype>& dtype,
    VALUE copy) {
  if (copy != Qnil && copy != Qtrue && copy != Qfalse)
    rb_raise(rb_eArgError, "copy must be true, false or nil");

  const void* data;
  size_t size;
  bool string = RB_TYPE_P(value, T_STRING);
  if (string) {
    data = RSTRING_PTR(value);
    size = RSTRING_LEN(value);
  } else {
    rb_io_buffer_get_bytes_for_reading(value, &data, &size);
  }
  if (size > std::numeric_limits<int>::max())
    rb_raise(rb_eArgError, "Byte buffer exceeds the MLX dimension limit");
  auto count = static_cast<int>(size);
  auto type = dtype.value_or(mx::uint8);

  if (!string && type == mx::uint8 && copy != Qtrue) {
    // An exported buffer holds a snapshot even if its Ruby array has since
    // been reassigned. Keep the MLX allocation independently of the buffer.
    VALUE owner = rb_ivar_get(value, buffer_owner_id());
    if (!NIL_P(owner) && rb_ary_entry(owner, 2) == value) {
      auto source = array_unwrap(rb_ary_entry(owner, 1));
      if (source.nbytes() == size && (!size || data == source.data<char>())) {
        mx::array result({count}, type, nullptr, {});
        result.copy_shared_buffer(source, {1}, {true, true, true}, size);
        result.set_status(mx::array::Status::available);
        return result;
      }
    }
    // Only the root of a Ruby-owned allocation can be locked reliably.
    // A slice's parent or an external string could still be resized.
    if (size && mxmetal::is_available()) {
      void* ptr;
      size_t length;
      auto flags = rb_io_buffer_get_bytes(value, &ptr, &length);
      // Ruby 4.1 replaced the lock bit with a reference count on Storage.
#if RUBY_IO_BUFFER_VERSION >= 4
      bool lockable = rb_obj_is_kind_of(value, rb_cIOBufferStorage);
#else
      bool lockable = !(flags & RB_IO_BUFFER_LOCKED);
#endif
      if (lockable && (flags & (RB_IO_BUFFER_INTERNAL | RB_IO_BUFFER_MAPPED))) {
        if (auto shared = BufferLease::share(value, ptr, count))
          return *shared;
      }
    }
  }
  if (copy == Qfalse)
    rb_raise(rb_eArgError, "Cannot import this byte buffer without a copy");
  static const uint8_t empty = 0;
  auto* bytes = size ? static_cast<const uint8_t*>(data) : &empty;
  return mx::array(bytes, {count}, type);
}

static VALUE core_buffer_array(VALUE, VALUE value, VALUE dtype, VALUE copy) {
  return with_mlx_errors([&]() -> VALUE {
    return array_wrap(
        byte_array_from_ruby(value, optional_dtype_from_value(dtype), copy));
  });
}

static VALUE array_buffer(VALUE self, VALUE writable) {
  if (RTEST(writable))
    rb_check_frozen(self);
  return with_mlx_errors([&]() -> VALUE {
    auto data = array_unwrap(self);
    if (RTEST(writable)) {
      // Existing lazy operations may already reference the old storage.
      // Use copy-on-write, just as []= replaces an array descriptor.
      data = mx::astype(data, data.dtype(), true, mx::Device::cpu);
    }
    data = mx::contiguous(data, false, mx::Device::cpu);
    data.eval();
    int flags = RB_IO_BUFFER_EXTERNAL |
        (RTEST(writable) ? 0 : RB_IO_BUFFER_READONLY);
#if RUBY_IO_BUFFER_VERSION >= 4
    auto new_locked = rb_io_buffer_new_locked;
#else
    auto new_locked = rb_io_buffer_new;
    flags |= RB_IO_BUFFER_LOCKED;
#endif
    static char empty;
    VALUE buffer = new_locked(
        data.nbytes() ? data.data<char>() : &empty,
        data.nbytes(),
        static_cast<rb_io_buffer_flags>(flags));
    VALUE owner = rb_ary_new_from_args(3, self, array_wrap(data), buffer);
    rb_ivar_set(buffer, buffer_owner_id(), owner);
    if (RTEST(writable)) {
      ArrayWrapper* wrapper = nullptr;
      TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);
      wrapper->replace(std::move(data));
    }
    return buffer;
  });
}

static VALUE array_release_buffer(VALUE self, VALUE buffer) {
  VALUE owner = rb_ivar_get(buffer, buffer_owner_id());
  if (NIL_P(owner) || rb_ary_entry(owner, 0) != self ||
      rb_ary_entry(owner, 2) != buffer)
    rb_raise(rb_eArgError, "Expected a buffer exported from this array");
#if RUBY_IO_BUFFER_VERSION >= 4
  // free_locked aborts the VM if a slice or an IO operation has a second
  // lock. Drop just our lock and restore it if the storage is still busy.
  rb_io_buffer_unlock(buffer);
  int state = 0;
  rb_protect(rb_io_buffer_free, buffer, &state);
  if (state) {
    rb_io_buffer_lock(buffer);
    rb_jump_tag(state);
  }
#else
  rb_io_buffer_free_locked(buffer);
#endif
  // The buffer itself may be frozen. Clear the private lease in place.
  rb_ary_clear(owner);
  return Qnil;
}

static VALUE array_marshal_load(VALUE self, VALUE state) {
  rb_check_frozen(self);
  Check_Type(state, T_ARRAY);
  if (RARRAY_LEN(state) != 3)
    rb_raise(rb_eArgError, "Expected [shape, dtype, bytes]");
  VALUE bytes = rb_ary_entry(state, 2);
  Check_Type(bytes, T_STRING);
  auto dtype = dtype_from_symbol(rb_ary_entry(state, 1));
  ArrayWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);
  return with_mlx_errors([&]() -> VALUE {
    auto shape = shape_from_ruby(rb_ary_entry(state, 0));
    // Check non-zero extents even for empty arrays so that shape strides
    // cannot overflow when MLX constructs the descriptor.
    int64_t size = dtype.size();
    bool empty = false;
    for (auto dim : shape) {
      if (!dim) {
        empty = true;
      } else {
        if (size > std::numeric_limits<int64_t>::max() / dim)
          throw std::invalid_argument("Array shape overflows storage size");
        size *= dim;
      }
    }
    if (empty)
      size = 0;
    if (RSTRING_LEN(bytes) != size)
      throw std::invalid_argument(
          "Array byte length does not match shape and dtype");
    auto result = mx::array(std::move(shape), dtype, nullptr, {});
    result.set_data(mx::allocator::malloc(size));
    if (size)
      std::memcpy(result.data<char>(), RSTRING_PTR(bytes), size);
    result.set_status(mx::array::Status::available);
    wrapper->replace(std::move(result));
    return self;
  });
}

static VALUE array_format(VALUE self) {
  return with_mlx_errors([&]() -> VALUE {
    std::ostringstream out;
    out << array_unwrap(self);
    return rb_utf8_str_new_cstr(out.str().c_str());
  });
}

template <class T>
static T* export_dlpack(VALUE capsule) {
  auto klass = rb_const_get(mCore, rb_intern("DLPackCapsule"));
  if (!rb_obj_is_kind_of(capsule, klass))
    rb_raise(rb_eTypeError, "Expected MLX::Core::DLPackCapsule");
  auto device = rb_funcall(capsule, rb_intern("device"), 0);
  Check_Type(device, T_ARRAY);
  int type = NUM2INT(rb_ary_entry(device, 0));
  int index = NUM2INT(rb_ary_entry(device, 1));
  if (type != kDLCPU && !(type == kDLMetal && mx::metal::is_available()))
    rb_raise(rb_eArgError, "Unsupported DLPack device");
  bool copied = RTEST(rb_funcall(capsule, rb_intern("copied"), 0));
  auto value = rb_funcall(capsule, rb_intern("array"), 0);
  try {
    auto* result = new mlx_ruby::dlpack::Export<T>(
        array_unwrap(value), {static_cast<DLDeviceType>(type), index}, copied);
    return &result->tensor;
  } catch (const std::exception& error) {
    raise_std_exception(error);
    return nullptr;
  }
}

extern "C" DLManagedTensor* mlx_rb_dlpack_export(VALUE capsule) {
  return export_dlpack<DLManagedTensor>(capsule);
}

extern "C" DLManagedTensorVersioned* mlx_rb_dlpack_export_versioned(
    VALUE capsule) {
  return export_dlpack<DLManagedTensorVersioned>(capsule);
}

extern "C" VALUE mlx_rb_dlpack_import(DLManagedTensor* tensor, VALUE copy) {
  return with_mlx_errors(
      [&] { return array_wrap(mlx_ruby::dlpack::consume(tensor, copy)); });
}

extern "C" VALUE mlx_rb_dlpack_import_versioned(
    DLManagedTensorVersioned* tensor,
    VALUE copy) {
  return with_mlx_errors(
      [&] { return array_wrap(mlx_ruby::dlpack::consume(tensor, copy)); });
}

static VALUE array_same_descriptor(VALUE self, VALUE other) {
  return array_unwrap(self).id() == array_unwrap(other).id() ? Qtrue : Qfalse;
}

static VALUE core_copy(VALUE, VALUE input) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(input);
    return array_wrap(mx::astype(a, a.dtype(), true));
  });
}

static VALUE array_gather(VALUE self, VALUE indices, VALUE axes) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(self);
    auto dims = int_vector_from_ruby(axes);
    mx::Shape sizes = a.shape();
    for (int dim : dims) {
      if (dim < 0 || dim >= static_cast<int>(sizes.size()) || !sizes[dim])
        rb_raise(rb_eIndexError, "invalid gather axis");
      sizes[dim] = 1;
    }
    return array_wrap(
        mx::gather(a, array_vector_from_ruby(indices), dims, sizes));
  });
}

static VALUE array_slice_reduce(
    VALUE self,
    VALUE operation,
    VALUE update,
    VALUE starts,
    VALUE stops,
    VALUE steps) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(self);
    auto values = array_unwrap(update);
    auto start = slice_vector(starts);
    auto stop = slice_vector(stops);
    auto strides = slice_vector(steps);
    auto op = string_from_ruby(operation);
    if (op == "add" || op == "subtract")
      return array_wrap(
          mx::slice_update_add(
              a,
              op == "add" ? values : mx::negative(values),
              start,
              stop,
              strides));
    if (op == "multiply" || op == "divide")
      return array_wrap(
          mx::slice_update_prod(
              a,
              op == "multiply" ? values : mx::reciprocal(values),
              start,
              stop,
              strides));
    if (op == "maximum")
      return array_wrap(mx::slice_update_max(a, values, start, stop, strides));
    if (op == "minimum")
      return array_wrap(mx::slice_update_min(a, values, start, stop, strides));
    throw std::invalid_argument("Unknown slice reduction");
  });
}

static VALUE array_scatter(
    VALUE self,
    VALUE indices,
    VALUE axes,
    VALUE values,
    VALUE operation) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(self);
    auto idx = array_vector_from_ruby(indices);
    auto dims = int_vector_from_ruby(axes);
    auto updates = array_unwrap(values);
    auto op = string_from_ruby(operation);
    if (op == "add" || op == "subtract")
      return array_wrap(
          mx::scatter_add(
              a, idx, op == "add" ? updates : mx::negative(updates), dims));
    if (op == "multiply" || op == "divide")
      return array_wrap(
          mx::scatter_prod(
              a,
              idx,
              op == "multiply" ? updates : mx::reciprocal(updates),
              dims));
    if (op == "maximum")
      return array_wrap(mx::scatter_max(a, idx, updates, dims));
    if (op == "minimum")
      return array_wrap(mx::scatter_min(a, idx, updates, dims));
    return array_wrap(mx::scatter(a, idx, updates, dims));
  });
}

static VALUE array_masked_scatter(VALUE self, VALUE mask, VALUE values) {
  return with_mlx_errors([&]() -> VALUE {
    auto a = array_unwrap(self);
    return array_wrap(
        mx::masked_scatter(
            a, array_unwrap(mask), array_from_ruby(values, a.dtype())));
  });
}

static VALUE array_replace(VALUE self, VALUE other) {
  rb_check_frozen(self);
  ArrayWrapper* wrapper = nullptr;
  TypedData_Get_Struct(self, ArrayWrapper, &array_data_type, wrapper);
  wrapper->replace(array_unwrap(other));
  return self;
}

extern "C" void Init_native(void) {
  mMLX = rb_define_module("MLX");
  mNative = rb_define_module_under(mMLX, "Native");
  rb_define_singleton_method(mNative, "loaded?", RUBY_METHOD_FUNC(native_loaded_p), 0);

  mCore = rb_define_module_under(mMLX, "Core");
  mlx_ruby::state_guard::init(mCore);
  init_onnx_native_bindings(mMLX);
  rb_gc_register_mark_object(TypedData_Wrap_Struct(
      rb_cObject, &transform_roots_type, &transform_roots));
  rb_define_singleton_method(
      mNative, "custom_apply", RUBY_METHOD_FUNC(native_custom_apply), 2);
  rb_define_singleton_method(mCore, "hfft", RUBY_METHOD_FUNC(core_hfft), 5);
  rb_define_singleton_method(mCore, "ihfft", RUBY_METHOD_FUNC(core_ihfft), 5);
  rb_define_singleton_method(
      mCore, "fftfreq", RUBY_METHOD_FUNC(core_fftfreq), 4);
  rb_define_singleton_method(
      mCore, "rfftfreq", RUBY_METHOD_FUNC(core_rfftfreq), 4);
  rb_define_singleton_method(mCore, "stft", RUBY_METHOD_FUNC(core_stft), 10);
  rb_define_singleton_method(mCore, "istft", RUBY_METHOD_FUNC(core_istft), 10);
  rb_define_singleton_method(mCore, "trunc", RUBY_METHOD_FUNC(core_trunc), 2);
  rb_define_singleton_method(
      mCore, "positive", RUBY_METHOD_FUNC(core_positive), 2);
  rb_define_singleton_method(
      mCore, "signbit", RUBY_METHOD_FUNC(core_signbit), 2);
  rb_define_singleton_method(
      mCore, "matrix_transpose", RUBY_METHOD_FUNC(core_matrix_transpose), 2);
  rb_define_singleton_method(mCore, "det", RUBY_METHOD_FUNC(core_det), 2);
  rb_define_singleton_method(
      mCore, "bartlett", RUBY_METHOD_FUNC(core_bartlett), 2);
  rb_define_singleton_method(
      mCore, "blackman", RUBY_METHOD_FUNC(core_blackman), 2);
  rb_define_singleton_method(
      mCore, "full_like", RUBY_METHOD_FUNC(core_full_like), 4);
  rb_define_singleton_method(mCore, "vecdot", RUBY_METHOD_FUNC(core_vecdot), 4);
  rb_define_singleton_method(
      mCore, "logical_xor", RUBY_METHOD_FUNC(core_logical_xor), 3);
  rb_define_singleton_method(
      mCore, "cross_entropy", RUBY_METHOD_FUNC(core_cross_entropy), 3);
  rb_define_singleton_method(
      mCore, "grouped_mm", RUBY_METHOD_FUNC(core_grouped_mm), 4);
  rb_define_singleton_method(
      mCore, "gather_qqmm", RUBY_METHOD_FUNC(core_gather_qqmm), 12);
  rb_define_singleton_method(
      mCore,
      "gated_delta_update",
      RUBY_METHOD_FUNC(core_gated_delta_update),
      10);
  rb_define_singleton_method(
      mCore, "unstack", RUBY_METHOD_FUNC(core_unstack), 3);
  rb_define_singleton_method(
      mCore, "vector_norm", RUBY_METHOD_FUNC(core_vector_norm), 5);
  rb_define_singleton_method(
      mCore, "slogdet", RUBY_METHOD_FUNC(core_slogdet), 2);
  rb_define_singleton_method(mCore, "minmax", RUBY_METHOD_FUNC(core_minmax), 4);
  rb_define_singleton_method(
      mCore, "count_nonzero", RUBY_METHOD_FUNC(core_count_nonzero), 4);
  rb_define_singleton_method(mCore, "flip", RUBY_METHOD_FUNC(core_flip), 3);
  rb_define_singleton_method(
      mCore, "searchsorted", RUBY_METHOD_FUNC(core_searchsorted), 5);
  rb_define_singleton_method(mCore, "diff", RUBY_METHOD_FUNC(core_diff), 6);
  rb_define_singleton_method(mCore, "unique", RUBY_METHOD_FUNC(core_unique), 7);
  rb_define_singleton_method(
      mCore, "promote_types", RUBY_METHOD_FUNC(core_promote_types), 2);
  rb_define_singleton_method(
      mCore, "get_memory_limit", RUBY_METHOD_FUNC(core_get_memory_limit), 0);
  rb_define_singleton_method(
      mCore,
      "get_array_buffer_size",
      RUBY_METHOD_FUNC(core_get_array_buffer_size),
      -2);
  rb_define_singleton_method(
      mCore,
      "metal_is_nax_available",
      RUBY_METHOD_FUNC(core_metal_is_nax_available),
      0);
  rb_define_singleton_method(
      mCore, "cuda_is_available", RUBY_METHOD_FUNC(core_cuda_is_available), 0);
  rb_define_singleton_method(
      mCore,
      "cuda_get_arch_list",
      RUBY_METHOD_FUNC(core_cuda_get_arch_list),
      0);
  rb_define_singleton_method(
      mCore,
      "new_thread_unsafe_stream",
      RUBY_METHOD_FUNC(core_new_thread_unsafe_stream),
      1);
  rb_define_singleton_method(
      mCore,
      "new_thread_local_stream",
      RUBY_METHOD_FUNC(core_new_thread_local_stream),
      1);
  rb_define_singleton_method(
      mCore, "clear_streams", RUBY_METHOD_FUNC(core_clear_streams), 0);
  rb_define_singleton_method(
      mCore, "get_printoptions", RUBY_METHOD_FUNC(core_get_printoptions), 0);
  rb_define_singleton_method(
      mCore, "set_printoptions", RUBY_METHOD_FUNC(core_set_printoptions), 1);
  rb_define_private_method(
      rb_singleton_class(mCore),
      "finish_config_scope",
      RUBY_METHOD_FUNC(core_finish_config_scope),
      1);
  rb_define_private_method(
      rb_singleton_class(mCore), "native_linear", RUBY_METHOD_FUNC(core_native_linear), -1);
#if defined(__linux__) && defined(__x86_64__)
  rb_define_private_method(
      rb_singleton_class(mCore), "native_cpu_affine4", RUBY_METHOD_FUNC(core_native_cpu_affine4), 4);
#endif
  rb_define_private_method(
      rb_singleton_class(mCore), "native_apply_rotary", RUBY_METHOD_FUNC(core_native_apply_rotary), 2);
  rb_define_private_method(
      rb_singleton_class(mCore), "native_cpu_rms_norm", RUBY_METHOD_FUNC(core_native_cpu_rms_norm), 3);
  rb_define_private_method(
      rb_singleton_class(mCore), "native_silu", RUBY_METHOD_FUNC(core_native_silu), 1);
  rb_define_singleton_method(
      mCore, "gpu_compile_key", RUBY_METHOD_FUNC(core_gpu_compile_key), 1);
  rb_define_singleton_method(
      mCore, "config_get", RUBY_METHOD_FUNC(core_config_get), 2);
  rb_define_singleton_method(
      mCore, "config_update", RUBY_METHOD_FUNC(core_config_update), 2);
  rb_define_singleton_method(
      mCore,
      "config_scoped_update",
      RUBY_METHOD_FUNC(core_config_scoped_update),
      1);
  rb_define_singleton_method(mCore, "version", RUBY_METHOD_FUNC(core_version), 0);

  rb_define_singleton_method(mCore, "get_active_memory", RUBY_METHOD_FUNC(core_get_active_memory), 0);
  rb_define_singleton_method(mCore, "get_peak_memory", RUBY_METHOD_FUNC(core_get_peak_memory), 0);
  rb_define_singleton_method(mCore, "reset_peak_memory", RUBY_METHOD_FUNC(core_reset_peak_memory), 0);
  rb_define_singleton_method(mCore, "get_cache_memory", RUBY_METHOD_FUNC(core_get_cache_memory), 0);
  rb_define_singleton_method(mCore, "set_memory_limit", RUBY_METHOD_FUNC(core_set_memory_limit), 1);
  rb_define_singleton_method(mCore, "set_cache_limit", RUBY_METHOD_FUNC(core_set_cache_limit), 1);
  rb_define_singleton_method(mCore, "set_wired_limit", RUBY_METHOD_FUNC(core_set_wired_limit), 1);
  rb_define_singleton_method(mCore, "clear_cache", RUBY_METHOD_FUNC(core_clear_cache), 0);
  rb_define_singleton_method(mCore, "metal_is_available", RUBY_METHOD_FUNC(core_metal_is_available), 0);
  rb_define_singleton_method(mCore, "metal_start_capture", RUBY_METHOD_FUNC(core_metal_start_capture), 1);
  rb_define_singleton_method(mCore, "metal_stop_capture", RUBY_METHOD_FUNC(core_metal_stop_capture), 0);
  rb_define_singleton_method(mCore, "metal_device_info", RUBY_METHOD_FUNC(core_metal_device_info), 0);
  rb_define_singleton_method(
      mCore, "distributed_is_available", RUBY_METHOD_FUNC(core_distributed_is_available), -1);
  rb_define_singleton_method(mCore, "init", RUBY_METHOD_FUNC(core_init), -1);
  rb_define_singleton_method(
      mCore, "gather_shards", RUBY_METHOD_FUNC(core_gather_shards), 2);
  rb_define_singleton_method(
      mCore, "sum_gradients", RUBY_METHOD_FUNC(core_sum_gradients), 2);
  rb_define_singleton_method(mCore, "all_sum", RUBY_METHOD_FUNC(core_all_sum), -1);
  rb_define_singleton_method(mCore, "all_max", RUBY_METHOD_FUNC(core_all_max), -1);
  rb_define_singleton_method(mCore, "all_min", RUBY_METHOD_FUNC(core_all_min), -1);
  rb_define_singleton_method(mCore, "all_gather", RUBY_METHOD_FUNC(core_all_gather), -1);
  rb_define_singleton_method(mCore, "sum_scatter", RUBY_METHOD_FUNC(core_sum_scatter), -1);
  rb_define_singleton_method(mCore, "send", RUBY_METHOD_FUNC(core_send), -1);
  rb_define_singleton_method(mCore, "recv", RUBY_METHOD_FUNC(core_recv), -1);
  rb_define_singleton_method(mCore, "recv_like", RUBY_METHOD_FUNC(core_recv_like), -1);

  cArray = rb_define_class_under(mCore, "Array", rb_cObject);
  rb_define_alloc_func(cArray, array_alloc);
  rb_define_method(cArray, "initialize", RUBY_METHOD_FUNC(array_initialize), -1);
  rb_define_method(cArray, "ndim", RUBY_METHOD_FUNC(array_ndim), 0);
  rb_define_method(cArray, "tracer?", RUBY_METHOD_FUNC(array_tracer_p), 0);
  rb_define_method(cArray, "size", RUBY_METHOD_FUNC(array_size), 0);
  rb_define_method(cArray, "shape", RUBY_METHOD_FUNC(array_shape), 0);
  rb_define_method(cArray, "shape_at", RUBY_METHOD_FUNC(array_shape_at), 1);
  rb_define_method(cArray, "dtype", RUBY_METHOD_FUNC(array_dtype), 0);
  rb_define_method(cArray, "__bytes__", RUBY_METHOD_FUNC(array_bytes), 0);
  rb_define_private_method(
      rb_singleton_class(mCore),
      "native_buffer_array",
      RUBY_METHOD_FUNC(core_buffer_array),
      3);
  rb_define_private_method(
      cArray, "native_buffer", RUBY_METHOD_FUNC(array_buffer), 1);
  rb_define_method(
      cArray, "__release_buffer__", RUBY_METHOD_FUNC(array_release_buffer), 1);
  rb_define_method(
      cArray, "marshal_load", RUBY_METHOD_FUNC(array_marshal_load), 1);
  rb_define_method(cArray, "to_s", RUBY_METHOD_FUNC(array_format), 0);
  rb_define_singleton_method(mCore, "copy", RUBY_METHOD_FUNC(core_copy), 1);
  rb_define_method(cArray, "item", RUBY_METHOD_FUNC(array_item), 0);
  rb_define_method(cArray, "to_a", RUBY_METHOD_FUNC(array_to_a), 0);
  rb_define_private_method(
      cArray, "scalar_operand", RUBY_METHOD_FUNC(array_scalar_operand), 1);
  rb_define_method(cArray, "+", RUBY_METHOD_FUNC(array_add), 1);
  rb_define_method(cArray, "-", RUBY_METHOD_FUNC(array_subtract), 1);
  rb_define_method(cArray, "*", RUBY_METHOD_FUNC(array_multiply), 1);
  rb_define_method(cArray, "/", RUBY_METHOD_FUNC(array_divide), 1);
  rb_define_private_method(
      cArray, "index_first", RUBY_METHOD_FUNC(array_aref), 1);
  rb_define_private_method(
      cArray, "basic_slice", RUBY_METHOD_FUNC(array_basic_slice), 2);
  rb_define_private_method(
      cArray, "gather_indices", RUBY_METHOD_FUNC(array_gather), 2);
  rb_define_private_method(
      cArray, "scatter_indices", RUBY_METHOD_FUNC(array_scatter), 4);
  rb_define_private_method(
      cArray, "slice_reduce", RUBY_METHOD_FUNC(array_slice_reduce), 5);
  rb_define_private_method(
      cArray, "masked_scatter", RUBY_METHOD_FUNC(array_masked_scatter), 2);
  rb_define_private_method(
      cArray, "same_descriptor?", RUBY_METHOD_FUNC(array_same_descriptor), 1);
  rb_define_private_method(
      cArray, "replace_array", RUBY_METHOD_FUNC(array_replace), 1);
  rb_define_method(cArray, "inspect", RUBY_METHOD_FUNC(array_to_s), 0);

  rb_define_singleton_method(mCore, "array", RUBY_METHOD_FUNC(core_array), -1);
  rb_define_singleton_method(mCore, "broadcast_shapes", RUBY_METHOD_FUNC(core_broadcast_shapes), -1);
  rb_define_singleton_method(mCore, "add", RUBY_METHOD_FUNC(core_add), 2);
  rb_define_singleton_method(mCore, "subtract", RUBY_METHOD_FUNC(core_subtract), 2);
  rb_define_singleton_method(mCore, "multiply", RUBY_METHOD_FUNC(core_multiply), 2);
  rb_define_singleton_method(mCore, "divide", RUBY_METHOD_FUNC(core_divide), 2);
  rb_define_singleton_method(mCore, "power", RUBY_METHOD_FUNC(core_power), 2);
  rb_define_singleton_method(mCore, "remainder", RUBY_METHOD_FUNC(core_remainder), 2);
  rb_define_singleton_method(mCore, "divmod", RUBY_METHOD_FUNC(core_divmod), 2);
  rb_define_singleton_method(mCore, "slice", RUBY_METHOD_FUNC(core_slice), -1);
  rb_define_singleton_method(mCore, "slice_update", RUBY_METHOD_FUNC(core_slice_update), -1);
  rb_define_singleton_method(mCore, "as_strided", RUBY_METHOD_FUNC(core_as_strided), -1);
  rb_define_singleton_method(mCore, "take", RUBY_METHOD_FUNC(core_take), -1);
  rb_define_singleton_method(mCore, "take_along_axis", RUBY_METHOD_FUNC(core_take_along_axis), -1);
  rb_define_singleton_method(mCore, "put_along_axis", RUBY_METHOD_FUNC(core_put_along_axis), -1);
  rb_define_singleton_method(mCore, "unflatten", RUBY_METHOD_FUNC(core_unflatten), 3);
  rb_define_singleton_method(mCore, "concatenate", RUBY_METHOD_FUNC(core_concatenate), -1);
  rb_define_singleton_method(mCore, "concat", RUBY_METHOD_FUNC(core_concat), -1);
  rb_define_singleton_method(mCore, "stack", RUBY_METHOD_FUNC(core_stack), -1);
  rb_define_singleton_method(mCore, "random_split", RUBY_METHOD_FUNC(core_random_split), -1);
  rb_define_singleton_method(mCore, "repeat", RUBY_METHOD_FUNC(core_repeat), -1);
  rb_define_singleton_method(mCore, "tile", RUBY_METHOD_FUNC(core_tile), 2);
  rb_define_singleton_method(mCore, "meshgrid", RUBY_METHOD_FUNC(core_meshgrid), -1);
  rb_define_singleton_method(mCore, "roll", RUBY_METHOD_FUNC(core_roll), -1);
  rb_define_singleton_method(mCore, "stop_gradient", RUBY_METHOD_FUNC(core_stop_gradient), 1);
  rb_define_singleton_method(mCore, "conjugate", RUBY_METHOD_FUNC(core_conjugate), 1);
  rb_define_singleton_method(mCore, "conj", RUBY_METHOD_FUNC(core_conjugate), 1);
  rb_define_singleton_method(mCore, "real", RUBY_METHOD_FUNC(core_real), 1);
  rb_define_singleton_method(mCore, "imag", RUBY_METHOD_FUNC(core_imag), 1);
  rb_define_singleton_method(mCore, "contiguous", RUBY_METHOD_FUNC(core_contiguous), -1);
  rb_define_singleton_method(mCore, "view", RUBY_METHOD_FUNC(core_view), 2);
  rb_define_singleton_method(mCore, "matmul", RUBY_METHOD_FUNC(core_matmul), 2);
  rb_define_singleton_method(mCore, "addmm", RUBY_METHOD_FUNC(core_addmm), -1);
  rb_define_singleton_method(mCore, "block_masked_mm", RUBY_METHOD_FUNC(core_block_masked_mm), -1);
  rb_define_singleton_method(mCore, "gather_mm", RUBY_METHOD_FUNC(core_gather_mm), -1);
  rb_define_singleton_method(mCore, "segmented_mm", RUBY_METHOD_FUNC(core_segmented_mm), 3);
  rb_define_singleton_method(mCore, "hadamard_transform", RUBY_METHOD_FUNC(core_hadamard_transform), -1);
  rb_define_singleton_method(mCore, "convolve", RUBY_METHOD_FUNC(core_convolve), -1);
  rb_define_singleton_method(mCore, "conv1d", RUBY_METHOD_FUNC(core_conv1d), -1);
  rb_define_singleton_method(mCore, "conv2d", RUBY_METHOD_FUNC(core_conv2d), -1);
  rb_define_singleton_method(mCore, "conv3d", RUBY_METHOD_FUNC(core_conv3d), -1);
  rb_define_singleton_method(mCore, "conv_transpose1d", RUBY_METHOD_FUNC(core_conv_transpose1d), -1);
  rb_define_singleton_method(mCore, "conv_transpose2d", RUBY_METHOD_FUNC(core_conv_transpose2d), -1);
  rb_define_singleton_method(mCore, "conv_transpose3d", RUBY_METHOD_FUNC(core_conv_transpose3d), -1);
  rb_define_singleton_method(mCore, "conv_general", RUBY_METHOD_FUNC(core_conv_general), -1);
  rb_define_singleton_method(mCore, "quantized_matmul", RUBY_METHOD_FUNC(core_quantized_matmul), -1);
  rb_define_singleton_method(mCore, "quantize", RUBY_METHOD_FUNC(core_quantize), -1);
  rb_define_singleton_method(mCore, "dequantize", RUBY_METHOD_FUNC(core_dequantize), -1);
  rb_define_singleton_method(mCore, "from_fp8", RUBY_METHOD_FUNC(core_from_fp8), -1);
  rb_define_singleton_method(mCore, "to_fp8", RUBY_METHOD_FUNC(core_to_fp8), 1);
  rb_define_singleton_method(mCore, "qqmm", RUBY_METHOD_FUNC(core_qqmm), -1);
  rb_define_singleton_method(mCore, "gather_qmm", RUBY_METHOD_FUNC(core_gather_qmm), -1);
  rb_define_singleton_method(mCore, "depends", RUBY_METHOD_FUNC(core_depends), 2);
  rb_define_singleton_method(mCore, "save", RUBY_METHOD_FUNC(core_save), 2);
  rb_define_singleton_method(mCore, "load", RUBY_METHOD_FUNC(core_load), -1);
  rb_define_singleton_method(mCore, "save_safetensors", RUBY_METHOD_FUNC(core_save_safetensors), -1);
  rb_define_singleton_method(mCore, "save_gguf", RUBY_METHOD_FUNC(core_save_gguf), -1);
  rb_define_singleton_method(mCore, "inner", RUBY_METHOD_FUNC(core_inner), 2);
  rb_define_singleton_method(mCore, "outer", RUBY_METHOD_FUNC(core_outer), 2);
  rb_define_singleton_method(mCore, "tensordot", RUBY_METHOD_FUNC(core_tensordot), -1);
  rb_define_singleton_method(mCore, "einsum", RUBY_METHOD_FUNC(core_einsum), -1);
  rb_define_singleton_method(mCore, "einsum_path", RUBY_METHOD_FUNC(core_einsum_path), -1);
  rb_define_singleton_method(mCore, "kron", RUBY_METHOD_FUNC(core_kron), 2);
  rb_define_singleton_method(mCore, "diagonal", RUBY_METHOD_FUNC(core_diagonal), -1);
  rb_define_singleton_method(mCore, "diag", RUBY_METHOD_FUNC(core_diag), -1);
  rb_define_singleton_method(mCore, "trace", RUBY_METHOD_FUNC(core_trace), -1);
  rb_define_singleton_method(mCore, "broadcast_to", RUBY_METHOD_FUNC(core_broadcast_to), 2);
  rb_define_singleton_method(mCore, "broadcast_arrays", RUBY_METHOD_FUNC(core_broadcast_arrays), 1);
  rb_define_singleton_method(mCore, "reshape", RUBY_METHOD_FUNC(core_reshape), 2);
  rb_define_singleton_method(mCore, "flatten", RUBY_METHOD_FUNC(core_flatten), -1);
  rb_define_singleton_method(mCore, "transpose", RUBY_METHOD_FUNC(core_transpose), -1);
  rb_define_singleton_method(mCore, "permute_dims", RUBY_METHOD_FUNC(core_permute_dims), -1);
  rb_define_singleton_method(mCore, "squeeze", RUBY_METHOD_FUNC(core_squeeze), -1);
  rb_define_singleton_method(mCore, "expand_dims", RUBY_METHOD_FUNC(core_expand_dims), 2);
  rb_define_singleton_method(mCore, "atleast_1d", RUBY_METHOD_FUNC(core_atleast_1d), 1);
  rb_define_singleton_method(mCore, "atleast_2d", RUBY_METHOD_FUNC(core_atleast_2d), 1);
  rb_define_singleton_method(mCore, "atleast_3d", RUBY_METHOD_FUNC(core_atleast_3d), 1);
  rb_define_singleton_method(mCore, "moveaxis", RUBY_METHOD_FUNC(core_moveaxis), 3);
  rb_define_singleton_method(mCore, "swapaxes", RUBY_METHOD_FUNC(core_swapaxes), 3);
  rb_define_singleton_method(mCore, "sum", RUBY_METHOD_FUNC(core_sum), -1);
  rb_define_singleton_method(mCore, "mean", RUBY_METHOD_FUNC(core_mean), -1);
  rb_define_singleton_method(mCore, "all", RUBY_METHOD_FUNC(core_all), -1);
  rb_define_singleton_method(mCore, "any", RUBY_METHOD_FUNC(core_any), -1);
  rb_define_singleton_method(mCore, "softmax", RUBY_METHOD_FUNC(core_softmax), -1);
  rb_define_singleton_method(mCore, "sort", RUBY_METHOD_FUNC(core_sort), -1);
  rb_define_singleton_method(mCore, "argsort", RUBY_METHOD_FUNC(core_argsort), -1);
  rb_define_singleton_method(mCore, "topk", RUBY_METHOD_FUNC(core_topk), -1);
  rb_define_singleton_method(mCore, "partition", RUBY_METHOD_FUNC(core_partition), -1);
  rb_define_singleton_method(mCore, "argpartition", RUBY_METHOD_FUNC(core_argpartition), -1);
  rb_define_singleton_method(mCore, "max", RUBY_METHOD_FUNC(core_max), -1);
  rb_define_singleton_method(mCore, "min", RUBY_METHOD_FUNC(core_min), -1);
  rb_define_singleton_method(mCore, "argmax", RUBY_METHOD_FUNC(core_argmax), -1);
  rb_define_singleton_method(mCore, "argmin", RUBY_METHOD_FUNC(core_argmin), -1);
  rb_define_singleton_method(mCore, "prod", RUBY_METHOD_FUNC(core_prod), -1);
  rb_define_singleton_method(mCore, "cumsum", RUBY_METHOD_FUNC(core_cumsum), -1);
  rb_define_singleton_method(mCore, "cumprod", RUBY_METHOD_FUNC(core_cumprod), -1);
  rb_define_singleton_method(mCore, "cummax", RUBY_METHOD_FUNC(core_cummax), -1);
  rb_define_singleton_method(mCore, "cummin", RUBY_METHOD_FUNC(core_cummin), -1);
  rb_define_singleton_method(mCore, "var", RUBY_METHOD_FUNC(core_var), -1);
  rb_define_singleton_method(mCore, "std", RUBY_METHOD_FUNC(core_std), -1);
  rb_define_singleton_method(mCore, "median", RUBY_METHOD_FUNC(core_median), -1);
  rb_define_singleton_method(mCore, "abs", RUBY_METHOD_FUNC(core_abs), 1);
  rb_define_singleton_method(mCore, "exp", RUBY_METHOD_FUNC(core_exp), 1);
  rb_define_singleton_method(mCore, "sigmoid", RUBY_METHOD_FUNC(core_sigmoid), 1);
  rb_define_singleton_method(mCore, "log", RUBY_METHOD_FUNC(core_log), 1);
  rb_define_singleton_method(mCore, "logaddexp", RUBY_METHOD_FUNC(core_logaddexp), 2);
  rb_define_singleton_method(mCore, "logsumexp", RUBY_METHOD_FUNC(core_logsumexp), -1);
  rb_define_singleton_method(mCore, "logcumsumexp", RUBY_METHOD_FUNC(core_logcumsumexp), -1);
  rb_define_singleton_method(mCore, "sin", RUBY_METHOD_FUNC(core_sin), 1);
  rb_define_singleton_method(mCore, "cos", RUBY_METHOD_FUNC(core_cos), 1);
  rb_define_singleton_method(mCore, "tan", RUBY_METHOD_FUNC(core_tan), 1);
  rb_define_singleton_method(mCore, "arcsin", RUBY_METHOD_FUNC(core_arcsin), 1);
  rb_define_singleton_method(mCore, "arccos", RUBY_METHOD_FUNC(core_arccos), 1);
  rb_define_singleton_method(mCore, "arctan", RUBY_METHOD_FUNC(core_arctan), 1);
  rb_define_singleton_method(mCore, "arcsinh", RUBY_METHOD_FUNC(core_arcsinh), 1);
  rb_define_singleton_method(mCore, "arccosh", RUBY_METHOD_FUNC(core_arccosh), 1);
  rb_define_singleton_method(mCore, "arctanh", RUBY_METHOD_FUNC(core_arctanh), 1);
  rb_define_singleton_method(mCore, "arctan2", RUBY_METHOD_FUNC(core_arctan2), 2);
  rb_define_singleton_method(mCore, "degrees", RUBY_METHOD_FUNC(core_degrees), 1);
  rb_define_singleton_method(mCore, "radians", RUBY_METHOD_FUNC(core_radians), 1);
  rb_define_singleton_method(mCore, "sinh", RUBY_METHOD_FUNC(core_sinh), 1);
  rb_define_singleton_method(mCore, "cosh", RUBY_METHOD_FUNC(core_cosh), 1);
  rb_define_singleton_method(mCore, "tanh", RUBY_METHOD_FUNC(core_tanh), 1);
  rb_define_singleton_method(mCore, "negative", RUBY_METHOD_FUNC(core_negative), 1);
  rb_define_singleton_method(mCore, "sign", RUBY_METHOD_FUNC(core_sign), 1);
  rb_define_singleton_method(mCore, "reciprocal", RUBY_METHOD_FUNC(core_reciprocal), 1);
  rb_define_singleton_method(mCore, "square", RUBY_METHOD_FUNC(core_square), 1);
  rb_define_singleton_method(mCore, "log1p", RUBY_METHOD_FUNC(core_log1p), 1);
  rb_define_singleton_method(mCore, "log2", RUBY_METHOD_FUNC(core_log2), 1);
  rb_define_singleton_method(mCore, "log10", RUBY_METHOD_FUNC(core_log10), 1);
  rb_define_singleton_method(mCore, "expm1", RUBY_METHOD_FUNC(core_expm1), 1);
  rb_define_singleton_method(mCore, "erf", RUBY_METHOD_FUNC(core_erf), 1);
  rb_define_singleton_method(mCore, "erfinv", RUBY_METHOD_FUNC(core_erfinv), 1);
  rb_define_singleton_method(mCore, "round", RUBY_METHOD_FUNC(core_round), -1);
  rb_define_singleton_method(mCore, "sqrt", RUBY_METHOD_FUNC(core_sqrt), 1);
  rb_define_singleton_method(mCore, "rsqrt", RUBY_METHOD_FUNC(core_rsqrt), 1);
  rb_define_singleton_method(mCore, "floor_divide", RUBY_METHOD_FUNC(core_floor_divide), 2);
  rb_define_singleton_method(mCore, "left_shift", RUBY_METHOD_FUNC(core_left_shift), 2);
  rb_define_singleton_method(mCore, "right_shift", RUBY_METHOD_FUNC(core_right_shift), 2);
  rb_define_singleton_method(mCore, "isfinite", RUBY_METHOD_FUNC(core_isfinite), 1);
  rb_define_singleton_method(mCore, "isnan", RUBY_METHOD_FUNC(core_isnan), 1);
  rb_define_singleton_method(mCore, "isinf", RUBY_METHOD_FUNC(core_isinf), 1);
  rb_define_singleton_method(mCore, "isposinf", RUBY_METHOD_FUNC(core_isposinf), 1);
  rb_define_singleton_method(mCore, "isneginf", RUBY_METHOD_FUNC(core_isneginf), 1);
  rb_define_singleton_method(mCore, "nan_to_num", RUBY_METHOD_FUNC(core_nan_to_num), -1);
  rb_define_singleton_method(mCore, "allclose", RUBY_METHOD_FUNC(core_allclose), -1);
  rb_define_singleton_method(mCore, "equal", RUBY_METHOD_FUNC(core_equal), 2);
  rb_define_singleton_method(mCore, "not_equal", RUBY_METHOD_FUNC(core_not_equal), 2);
  rb_define_singleton_method(mCore, "greater", RUBY_METHOD_FUNC(core_greater), 2);
  rb_define_singleton_method(mCore, "greater_equal", RUBY_METHOD_FUNC(core_greater_equal), 2);
  rb_define_singleton_method(mCore, "less", RUBY_METHOD_FUNC(core_less), 2);
  rb_define_singleton_method(mCore, "less_equal", RUBY_METHOD_FUNC(core_less_equal), 2);
  rb_define_singleton_method(mCore, "where", RUBY_METHOD_FUNC(core_where), 3);
  rb_define_singleton_method(mCore, "array_equal", RUBY_METHOD_FUNC(core_array_equal), -1);
  rb_define_singleton_method(mCore, "isclose", RUBY_METHOD_FUNC(core_isclose), -1);
  rb_define_singleton_method(mCore, "minimum", RUBY_METHOD_FUNC(core_minimum), 2);
  rb_define_singleton_method(mCore, "maximum", RUBY_METHOD_FUNC(core_maximum), 2);
  rb_define_singleton_method(mCore, "floor", RUBY_METHOD_FUNC(core_floor), 1);
  rb_define_singleton_method(mCore, "ceil", RUBY_METHOD_FUNC(core_ceil), 1);
  rb_define_singleton_method(mCore, "clip", RUBY_METHOD_FUNC(core_clip), -1);
  rb_define_singleton_method(mCore, "pad", RUBY_METHOD_FUNC(core_pad), -1);
  rb_define_singleton_method(mCore, "logical_not", RUBY_METHOD_FUNC(core_logical_not), 1);
  rb_define_singleton_method(mCore, "logical_and", RUBY_METHOD_FUNC(core_logical_and), 2);
  rb_define_singleton_method(mCore, "logical_or", RUBY_METHOD_FUNC(core_logical_or), 2);
  rb_define_singleton_method(mCore, "bitwise_and", RUBY_METHOD_FUNC(core_bitwise_and), 2);
  rb_define_singleton_method(mCore, "bitwise_or", RUBY_METHOD_FUNC(core_bitwise_or), 2);
  rb_define_singleton_method(mCore, "bitwise_xor", RUBY_METHOD_FUNC(core_bitwise_xor), 2);
  rb_define_singleton_method(mCore, "bitwise_invert", RUBY_METHOD_FUNC(core_bitwise_invert), 1);
  rb_define_singleton_method(mCore, "random_seed", RUBY_METHOD_FUNC(core_random_seed), 1);
  rb_define_singleton_method(mCore, "random_uniform", RUBY_METHOD_FUNC(core_random_uniform), -1);
  rb_define_singleton_method(mCore, "seed", RUBY_METHOD_FUNC(core_seed), 1);
  rb_define_singleton_method(mCore, "key", RUBY_METHOD_FUNC(core_key), 1);
  rb_define_singleton_method(mCore, "split", RUBY_METHOD_FUNC(core_split), -1);
  rb_define_singleton_method(mCore, "uniform", RUBY_METHOD_FUNC(core_uniform), -1);
  rb_define_singleton_method(mCore, "normal", RUBY_METHOD_FUNC(core_normal), -1);
  rb_define_singleton_method(mCore, "randint", RUBY_METHOD_FUNC(core_randint), -1);
  rb_define_singleton_method(mCore, "bernoulli", RUBY_METHOD_FUNC(core_bernoulli), -1);
  rb_define_singleton_method(mCore, "truncated_normal", RUBY_METHOD_FUNC(core_truncated_normal), -1);
  rb_define_singleton_method(mCore, "gumbel", RUBY_METHOD_FUNC(core_gumbel), -1);
  rb_define_singleton_method(mCore, "categorical", RUBY_METHOD_FUNC(core_categorical), -1);
  rb_define_singleton_method(mCore, "laplace", RUBY_METHOD_FUNC(core_laplace), -1);
  rb_define_singleton_method(mCore, "permutation", RUBY_METHOD_FUNC(core_permutation), -1);
  rb_define_singleton_method(mCore, "multivariate_normal", RUBY_METHOD_FUNC(core_multivariate_normal), -1);
  rb_define_singleton_method(mCore, "fft", RUBY_METHOD_FUNC(core_fft), 5);
  rb_define_singleton_method(mCore, "ifft", RUBY_METHOD_FUNC(core_ifft), 5);
  rb_define_singleton_method(mCore, "fft2", RUBY_METHOD_FUNC(core_fft2), 5);
  rb_define_singleton_method(mCore, "ifft2", RUBY_METHOD_FUNC(core_ifft2), 5);
  rb_define_singleton_method(mCore, "fftn", RUBY_METHOD_FUNC(core_fftn), 5);
  rb_define_singleton_method(mCore, "ifftn", RUBY_METHOD_FUNC(core_ifftn), 5);
  rb_define_singleton_method(mCore, "rfft", RUBY_METHOD_FUNC(core_rfft), 5);
  rb_define_singleton_method(mCore, "irfft", RUBY_METHOD_FUNC(core_irfft), 5);
  rb_define_singleton_method(mCore, "rfft2", RUBY_METHOD_FUNC(core_rfft2), 5);
  rb_define_singleton_method(mCore, "irfft2", RUBY_METHOD_FUNC(core_irfft2), 5);
  rb_define_singleton_method(mCore, "rfftn", RUBY_METHOD_FUNC(core_rfftn), 5);
  rb_define_singleton_method(mCore, "irfftn", RUBY_METHOD_FUNC(core_irfftn), 5);
  rb_define_singleton_method(mCore, "fftshift", RUBY_METHOD_FUNC(core_fftshift), -1);
  rb_define_singleton_method(mCore, "ifftshift", RUBY_METHOD_FUNC(core_ifftshift), -1);
  rb_define_singleton_method(mCore, "norm", RUBY_METHOD_FUNC(core_norm), -1);
  rb_define_singleton_method(mCore, "qr", RUBY_METHOD_FUNC(core_qr), -1);
  rb_define_singleton_method(mCore, "svd", RUBY_METHOD_FUNC(core_svd), -1);
  rb_define_singleton_method(mCore, "inv", RUBY_METHOD_FUNC(core_inv), -1);
  rb_define_singleton_method(mCore, "tri_inv", RUBY_METHOD_FUNC(core_tri_inv), -1);
  rb_define_singleton_method(mCore, "cholesky", RUBY_METHOD_FUNC(core_cholesky), -1);
  rb_define_singleton_method(mCore, "cholesky_inv", RUBY_METHOD_FUNC(core_cholesky_inv), -1);
  rb_define_singleton_method(mCore, "pinv", RUBY_METHOD_FUNC(core_pinv), -1);
  rb_define_singleton_method(mCore, "lu", RUBY_METHOD_FUNC(core_lu), -1);
  rb_define_singleton_method(mCore, "lu_factor", RUBY_METHOD_FUNC(core_lu_factor), -1);
  rb_define_singleton_method(mCore, "solve", RUBY_METHOD_FUNC(core_solve), -1);
  rb_define_singleton_method(mCore, "solve_triangular", RUBY_METHOD_FUNC(core_solve_triangular), -1);
  rb_define_singleton_method(mCore, "cross", RUBY_METHOD_FUNC(core_cross), -1);
  rb_define_singleton_method(mCore, "eigvals", RUBY_METHOD_FUNC(core_eigvals), -1);
  rb_define_singleton_method(mCore, "eig", RUBY_METHOD_FUNC(core_eig), -1);
  rb_define_singleton_method(mCore, "eigvalsh", RUBY_METHOD_FUNC(core_eigvalsh), -1);
  rb_define_singleton_method(mCore, "eigh", RUBY_METHOD_FUNC(core_eigh), -1);
  rb_define_singleton_method(mCore, "rms_norm", RUBY_METHOD_FUNC(core_rms_norm), -1);
  rb_define_singleton_method(mCore, "layer_norm", RUBY_METHOD_FUNC(core_layer_norm), -1);
  rb_define_singleton_method(mCore, "rope", RUBY_METHOD_FUNC(core_rope), -1);
  rb_define_singleton_method(
      mCore,
      "scaled_dot_product_attention",
      RUBY_METHOD_FUNC(core_scaled_dot_product_attention),
      -1);
  rb_define_private_method(
      rb_singleton_class(mCore), "native_prefix_attention", RUBY_METHOD_FUNC(core_prefix_attention), 8);
  rb_define_private_method(
      rb_singleton_class(mCore), "native_try_prefix_update_attention",
      RUBY_METHOD_FUNC(core_try_prefix_update_attention), 10);
  rb_define_singleton_method(mCore, "arange", RUBY_METHOD_FUNC(core_arange), -1);
  rb_define_singleton_method(
      mCore, "linspace", RUBY_METHOD_FUNC(core_linspace), 6);
  rb_define_singleton_method(mCore, "zeros", RUBY_METHOD_FUNC(core_zeros), -1);
  rb_define_singleton_method(mCore, "ones", RUBY_METHOD_FUNC(core_ones), -1);
  rb_define_singleton_method(mCore, "full", RUBY_METHOD_FUNC(core_full), -1);
  rb_define_singleton_method(
      mCore, "zeros_like", RUBY_METHOD_FUNC(core_zeros_like), 3);
  rb_define_singleton_method(
      mCore, "ones_like", RUBY_METHOD_FUNC(core_ones_like), 3);
  rb_define_singleton_method(mCore, "eye", RUBY_METHOD_FUNC(core_eye), -1);
  rb_define_singleton_method(mCore, "identity", RUBY_METHOD_FUNC(core_identity), -1);
  rb_define_singleton_method(mCore, "hanning", RUBY_METHOD_FUNC(core_hanning), -1);
  rb_define_singleton_method(mCore, "hamming", RUBY_METHOD_FUNC(core_hamming), -1);
  rb_define_singleton_method(mCore, "tri", RUBY_METHOD_FUNC(core_tri), -1);
  rb_define_singleton_method(mCore, "tril", RUBY_METHOD_FUNC(core_tril), -1);
  rb_define_singleton_method(mCore, "triu", RUBY_METHOD_FUNC(core_triu), -1);
  rb_define_singleton_method(mCore, "astype", RUBY_METHOD_FUNC(core_astype), 3);

  cDtype = rb_define_class_under(mCore, "Dtype", rb_cObject);
  rb_define_alloc_func(cDtype, dtype_alloc);
  rb_define_method(cDtype, "initialize", RUBY_METHOD_FUNC(dtype_initialize), 1);
  rb_define_method(cDtype, "size", RUBY_METHOD_FUNC(dtype_size), 0);
  rb_define_method(cDtype, "name", RUBY_METHOD_FUNC(dtype_name), 0);
  rb_define_method(cDtype, "==", RUBY_METHOD_FUNC(dtype_equal), 1);
  rb_define_method(cDtype, "eql?", RUBY_METHOD_FUNC(dtype_equal), 1);
  rb_define_method(cDtype, "hash", RUBY_METHOD_FUNC(dtype_hash), 0);
  rb_define_method(cDtype, "to_s", RUBY_METHOD_FUNC(dtype_to_s), 0);
  rb_define_method(cDtype, "inspect", RUBY_METHOD_FUNC(dtype_to_s), 0);

  rb_define_singleton_method(mCore, "bool_", RUBY_METHOD_FUNC(core_bool_), 0);
  rb_define_singleton_method(mCore, "uint8", RUBY_METHOD_FUNC(core_uint8), 0);
  rb_define_singleton_method(mCore, "uint16", RUBY_METHOD_FUNC(core_uint16), 0);
  rb_define_singleton_method(mCore, "uint32", RUBY_METHOD_FUNC(core_uint32), 0);
  rb_define_singleton_method(mCore, "uint64", RUBY_METHOD_FUNC(core_uint64), 0);
  rb_define_singleton_method(mCore, "int8", RUBY_METHOD_FUNC(core_int8), 0);
  rb_define_singleton_method(mCore, "int16", RUBY_METHOD_FUNC(core_int16), 0);
  rb_define_singleton_method(mCore, "int32", RUBY_METHOD_FUNC(core_int32), 0);
  rb_define_singleton_method(mCore, "int64", RUBY_METHOD_FUNC(core_int64), 0);
  rb_define_singleton_method(mCore, "float16", RUBY_METHOD_FUNC(core_float16), 0);
  rb_define_singleton_method(mCore, "float32", RUBY_METHOD_FUNC(core_float32), 0);
  rb_define_singleton_method(mCore, "float64", RUBY_METHOD_FUNC(core_float64), 0);
  rb_define_singleton_method(mCore, "bfloat16", RUBY_METHOD_FUNC(core_bfloat16), 0);
  rb_define_singleton_method(mCore, "complex64", RUBY_METHOD_FUNC(core_complex64), 0);

  rb_define_singleton_method(mCore, "complexfloating", RUBY_METHOD_FUNC(core_complexfloating), 0);
  rb_define_singleton_method(mCore, "floating", RUBY_METHOD_FUNC(core_floating), 0);
  rb_define_singleton_method(mCore, "inexact", RUBY_METHOD_FUNC(core_inexact), 0);
  rb_define_singleton_method(mCore, "signedinteger", RUBY_METHOD_FUNC(core_signedinteger), 0);
  rb_define_singleton_method(mCore, "unsignedinteger", RUBY_METHOD_FUNC(core_unsignedinteger), 0);
  rb_define_singleton_method(mCore, "integer", RUBY_METHOD_FUNC(core_integer), 0);
  rb_define_singleton_method(mCore, "number", RUBY_METHOD_FUNC(core_number), 0);
  rb_define_singleton_method(mCore, "generic", RUBY_METHOD_FUNC(core_generic), 0);
  rb_define_singleton_method(mCore, "issubdtype", RUBY_METHOD_FUNC(core_issubdtype), 2);

  rb_define_singleton_method(mCore, "pi", RUBY_METHOD_FUNC(core_pi), 0);
  rb_define_singleton_method(mCore, "e", RUBY_METHOD_FUNC(core_e), 0);
  rb_define_singleton_method(mCore, "euler_gamma", RUBY_METHOD_FUNC(core_euler_gamma), 0);
  rb_define_singleton_method(mCore, "inf", RUBY_METHOD_FUNC(core_inf), 0);
  rb_define_singleton_method(mCore, "nan", RUBY_METHOD_FUNC(core_nan), 0);
  rb_define_singleton_method(mCore, "newaxis", RUBY_METHOD_FUNC(core_newaxis), 0);

  cDevice = rb_define_class_under(mCore, "Device", rb_cObject);
  rb_define_alloc_func(cDevice, device_alloc);
  rb_define_method(cDevice, "initialize", RUBY_METHOD_FUNC(device_initialize), -1);
  rb_define_method(cDevice, "type", RUBY_METHOD_FUNC(device_type), 0);
  rb_define_method(cDevice, "index", RUBY_METHOD_FUNC(device_index), 0);
  rb_define_method(cDevice, "==", RUBY_METHOD_FUNC(device_equal), 1);
  rb_define_method(cDevice, "eql?", RUBY_METHOD_FUNC(device_equal), 1);
  rb_define_method(cDevice, "to_s", RUBY_METHOD_FUNC(device_to_s), 0);
  rb_define_method(cDevice, "inspect", RUBY_METHOD_FUNC(device_to_s), 0);

  rb_define_singleton_method(mCore, "cpu", RUBY_METHOD_FUNC(core_cpu), 0);
  rb_define_singleton_method(mCore, "gpu", RUBY_METHOD_FUNC(core_gpu), 0);
  rb_define_singleton_method(mCore, "default_device", RUBY_METHOD_FUNC(core_default_device), 0);
  rb_define_singleton_method(mCore, "set_default_device", RUBY_METHOD_FUNC(core_set_default_device), 1);
  rb_define_singleton_method(mCore, "is_available", RUBY_METHOD_FUNC(core_is_available), 1);
  rb_define_singleton_method(mCore, "device_count", RUBY_METHOD_FUNC(core_device_count), 1);
  rb_define_singleton_method(mCore, "device_info", RUBY_METHOD_FUNC(core_device_info), -1);

  cGroup = rb_define_class_under(mCore, "Group", rb_cObject);
  rb_define_alloc_func(cGroup, group_alloc);
  rb_define_method(cGroup, "rank", RUBY_METHOD_FUNC(group_rank), 0);
  rb_define_method(cGroup, "size", RUBY_METHOD_FUNC(group_size), 0);
  rb_define_method(cGroup, "split", RUBY_METHOD_FUNC(group_split), -1);
  rb_define_method(cGroup, "to_s", RUBY_METHOD_FUNC(group_to_s), 0);
  rb_define_method(cGroup, "inspect", RUBY_METHOD_FUNC(group_to_s), 0);

  cStream = rb_define_class_under(mCore, "Stream", rb_cObject);
  cThreadLocalStream =
      rb_define_class_under(mCore, "ThreadLocalStream", cStream);
  rb_undef_alloc_func(cThreadLocalStream);
  rb_define_alloc_func(cStream, stream_alloc);
  rb_define_method(cStream, "initialize", RUBY_METHOD_FUNC(stream_initialize), -1);
  rb_define_method(cStream, "index", RUBY_METHOD_FUNC(stream_index), 0);
  rb_define_method(cStream, "device", RUBY_METHOD_FUNC(stream_device), 0);
  rb_define_method(cStream, "==", RUBY_METHOD_FUNC(stream_equal), 1);
  rb_define_method(cStream, "eql?", RUBY_METHOD_FUNC(stream_equal), 1);
  rb_define_method(cStream, "to_s", RUBY_METHOD_FUNC(stream_to_s), 0);
  rb_define_method(cStream, "inspect", RUBY_METHOD_FUNC(stream_to_s), 0);

  cFunction = rb_define_class_under(mCore, "Function", rb_cObject);
  rb_define_alloc_func(cFunction, function_alloc);
  rb_define_method(cFunction, "call", RUBY_METHOD_FUNC(function_call), -1);
  rb_define_method(cFunction, "[]", RUBY_METHOD_FUNC(function_call), -1);

  cFunctionExporter = rb_define_class_under(mCore, "FunctionExporter", rb_cObject);
  rb_define_alloc_func(cFunctionExporter, function_exporter_alloc);
  rb_define_method(cFunctionExporter, "call", RUBY_METHOD_FUNC(function_exporter_call), -1);
  rb_define_method(cFunctionExporter, "[]", RUBY_METHOD_FUNC(function_exporter_call), -1);
  rb_define_method(cFunctionExporter, "close", RUBY_METHOD_FUNC(function_exporter_close), 0);

  cKernel = rb_define_class_under(mCore, "Kernel", rb_cObject);
  rb_define_alloc_func(cKernel, kernel_alloc);
  rb_define_method(cKernel, "call", RUBY_METHOD_FUNC(kernel_call), -1);
  rb_define_method(cKernel, "[]", RUBY_METHOD_FUNC(kernel_call), -1);

  rb_define_singleton_method(mCore, "default_stream", RUBY_METHOD_FUNC(core_default_stream), 1);
  rb_define_singleton_method(mCore, "set_default_stream", RUBY_METHOD_FUNC(core_set_default_stream), 1);
  rb_define_singleton_method(mCore, "new_stream", RUBY_METHOD_FUNC(core_new_stream), 1);
  rb_define_singleton_method(mCore, "stream", RUBY_METHOD_FUNC(core_stream), 1);
  rb_define_singleton_method(mCore, "synchronize", RUBY_METHOD_FUNC(core_synchronize), -1);
  rb_define_singleton_method(mCore, "eval", RUBY_METHOD_FUNC(core_eval), -1);
  rb_define_singleton_method(mCore, "async_eval", RUBY_METHOD_FUNC(core_async_eval), -1);
  rb_define_singleton_method(mCore, "disable_compile", RUBY_METHOD_FUNC(core_disable_compile), 0);
  rb_define_singleton_method(mCore, "enable_compile", RUBY_METHOD_FUNC(core_enable_compile), 0);
  rb_define_singleton_method(mCore, "jvp", RUBY_METHOD_FUNC(core_jvp), 3);
  rb_define_singleton_method(mCore, "vjp", RUBY_METHOD_FUNC(core_vjp), 3);
  rb_define_singleton_method(mCore, "compile", RUBY_METHOD_FUNC(core_compile), -1);
  rb_define_singleton_method(mCore, "compile_key", RUBY_METHOD_FUNC(core_compile_key), 1);
  rb_define_private_method(
      rb_singleton_class(mCore), "native_compile_graph", RUBY_METHOD_FUNC(core_compile_graph), -1);
  rb_define_singleton_method(mCore, "checkpoint", RUBY_METHOD_FUNC(core_checkpoint), 1);
  rb_define_singleton_method(mCore, "grad", RUBY_METHOD_FUNC(core_grad), -1);
  rb_define_singleton_method(mCore, "value_and_grad", RUBY_METHOD_FUNC(core_value_and_grad), -1);
  rb_define_singleton_method(mCore, "vmap", RUBY_METHOD_FUNC(core_vmap), -1);
  rb_define_singleton_method(mCore, "export_function", RUBY_METHOD_FUNC(core_export_function), -1);
  rb_define_singleton_method(
      mCore, "import_function", RUBY_METHOD_FUNC(core_import_function), 2);
  rb_define_singleton_method(mCore, "exporter", RUBY_METHOD_FUNC(core_exporter), -1);
  rb_define_singleton_method(mCore, "export_to_dot", RUBY_METHOD_FUNC(core_export_to_dot), -1);
  rb_define_singleton_method(mCore, "metal_kernel", RUBY_METHOD_FUNC(core_metal_kernel), -1);
  rb_define_singleton_method(mCore, "cuda_kernel", RUBY_METHOD_FUNC(core_cuda_kernel), -1);
  rb_define_singleton_method(
      mCore,
      "precompiled_cuda_kernel",
      RUBY_METHOD_FUNC(core_precompiled_cuda_kernel),
      -1);

}
