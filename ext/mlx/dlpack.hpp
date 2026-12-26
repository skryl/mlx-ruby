#pragma once

#include <mlx_ruby/dlpack.h>

#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "mlx/array.h"
#include "mlx/backend/common/utils.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/ops.h"

// MLX exports this overload for its language bindings. The public copy()
// operation creates a new graph node but still shares the input storage.
namespace mlx::core {
MLX_API array astype(array, Dtype, bool force_copy, StreamOrDevice = {});
}

namespace mlx_ruby::dlpack {
namespace mx = mlx::core;

struct Type {
  mx::Dtype mlx;
  DLDataType dl;
};

constexpr Type types[] = {
    {mx::bool_, {kDLBool, 8, 1}},       {mx::int8, {kDLInt, 8, 1}},
    {mx::int16, {kDLInt, 16, 1}},       {mx::int32, {kDLInt, 32, 1}},
    {mx::int64, {kDLInt, 64, 1}},       {mx::uint8, {kDLUInt, 8, 1}},
    {mx::uint16, {kDLUInt, 16, 1}},     {mx::uint32, {kDLUInt, 32, 1}},
    {mx::uint64, {kDLUInt, 64, 1}},     {mx::float16, {kDLFloat, 16, 1}},
    {mx::float32, {kDLFloat, 32, 1}},   {mx::float64, {kDLFloat, 64, 1}},
    {mx::bfloat16, {kDLBfloat, 16, 1}}, {mx::complex64, {kDLComplex, 64, 1}},
};

inline DLDataType to_dtype(mx::Dtype dtype) {
  for (auto type : types)
    if (type.mlx == dtype) return type.dl;
  throw std::invalid_argument("Cannot export this MLX dtype to DLPack");
}

inline mx::Dtype from_dtype(DLDataType dtype) {
  if (dtype.lanes == 1) {
    // The default DLPack import types in MLX are single precision.
    if (dtype.code == kDLFloat && dtype.bits == 64) return mx::float32;
    if (dtype.code == kDLComplex && dtype.bits == 128) return mx::complex64;
    for (auto type : types)
      if (type.dl.code == dtype.code && type.dl.bits == dtype.bits)
        return type.mlx;
  }
  throw std::invalid_argument("Unsupported DLPack dtype");
}

// Hold a native descriptor rather than a VALUE. Other runtimes can free this
// object after Ruby has collected both the source and the capsule.
template <class T>
struct Export {
  T tensor{};
  mx::array array;
  std::vector<int64_t> shape;
  std::vector<int64_t> strides;

  Export(mx::array a, DLDevice device, bool copied) : array(std::move(a)) {
    array.eval();
    shape.assign(array.shape().begin(), array.shape().end());
    strides.assign(array.strides().begin(), array.strides().end());
    if constexpr (std::is_same_v<T, DLManagedTensorVersioned>) {
      tensor.version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
      tensor.flags = copied ? DLPACK_FLAG_BITMASK_IS_COPIED
                            : DLPACK_FLAG_BITMASK_READ_ONLY;
    }
    tensor.manager_ctx = this;
    tensor.deleter = [](T* t) { delete static_cast<Export*>(t->manager_ctx); };
    auto& dl = tensor.dl_tensor;
    if (array.size()) {
      dl.data = device.device_type == kDLCPU ? array.buffer().raw_ptr()
                                             : array.buffer().ptr();
      dl.byte_offset = array.offset();
    }
    dl.device = device;
    dl.ndim = static_cast<int32_t>(shape.size());
    dl.dtype = to_dtype(array.dtype());
    dl.shape = shape.data();
    dl.strides = strides.data();
  }
};

inline mx::array import_tensor(const DLTensor& dl, std::shared_ptr<void> owner,
                               VALUE copy) {
  if (copy != Qnil && copy != Qfalse && copy != Qtrue)
    throw std::invalid_argument("copy must be true, false or nil");
  if (dl.device.device_type != kDLCPU &&
      !(dl.device.device_type == kDLMetal && mx::metal::is_available()))
    throw std::invalid_argument("Unsupported DLPack device");

  auto dtype = from_dtype(dl.dtype);
  const size_t bytes = dl.dtype.bits / 8;
  const bool convert = bytes != dtype.size();
  constexpr auto limit = std::numeric_limits<int64_t>::max();
  if (dl.ndim < 0 || (dl.ndim > 0 && !dl.shape))
    throw std::invalid_argument("Invalid DLPack rank or shape");
  mx::Shape shape;
  int64_t extent = 1;
  bool empty = false;
  for (int i = 0; i < dl.ndim; ++i) {
    int64_t d = dl.shape[i];
    if (d < 0 || d > std::numeric_limits<int>::max() ||
        (d && extent > limit / d))
      throw std::invalid_argument("Invalid DLPack shape");
    empty |= d == 0;
    if (d) extent *= d;
    shape.push_back(static_cast<int>(d));
  }
  auto strides = mx::make_contiguous_strides(shape);
  int64_t storage = empty ? 0 : 1;
  for (int i = 0; i < dl.ndim; ++i) {
    if (dl.strides) strides[i] = dl.strides[i];
    if (strides[i] < 0 ||
        (shape[i] > 1 && strides[i] > (limit - storage) / (shape[i] - 1)))
      throw std::invalid_argument("Unsupported DLPack stride");
    if (!empty) storage += strides[i] * (shape[i] - 1);
  }
  if ((storage && !dl.data) || dl.byte_offset > limit ||
      static_cast<uint64_t>(storage) > (limit - dl.byte_offset) / bytes)
    throw std::invalid_argument("Invalid DLPack storage");

  auto [size, row, col] = mx::check_contiguity(shape, strides);
  mx::array::Flags flags{size == static_cast<size_t>(storage), row, col};
  mx::array out(shape, dtype, nullptr, {});
  if (dl.device.device_type == kDLMetal) {
    if (convert) throw std::invalid_argument("Unsupported Metal DLPack dtype");
    bool share = mx::allocator::can_reuse_alien_buffer(dl.data);
    if (!share && copy == Qfalse)
      throw std::invalid_argument("Cannot share a private Metal buffer");
    out.set_data(
        mx::allocator::Data(mx::allocator::Buffer(dl.data), [owner](auto) {}),
        storage, std::move(strides), flags, dl.byte_offset);
    out.set_status(mx::array::Status::available);
    if (!share || copy == Qtrue) {
      out = mx::astype(out, dtype, true, mx::Device::gpu);
      out.eval();
    }
    return out;
  }

  // A CPU pointer is shareable only when the active unified memory allocator
  // can wrap it. Incorporate byte_offset once, before asking the allocator.
  auto* data = storage ? static_cast<char*>(dl.data) + dl.byte_offset : nullptr;
  if (data && !convert && copy != Qtrue && mx::metal::is_available() &&
      reinterpret_cast<uintptr_t>(data) % bytes == 0) {
    auto buffer = mx::allocator::make_buffer(data, storage * bytes);
    if (buffer.ptr()) {
      out.set_data(mx::allocator::Data(
                       buffer, [owner](auto b) { mx::allocator::release(b); }),
                   storage, std::move(strides), flags);
      out.set_status(mx::array::Status::available);
      return out;
    }
  }
  if (copy == Qfalse)
    throw std::invalid_argument("Cannot import this CPU tensor without a copy");

  out.set_data(mx::allocator::malloc(storage * dtype.size()), storage,
               std::move(strides), flags);
  if (convert) {
    // Use memcpy for unaligned foreign buffers. Complex values consist of
    // two adjacent real components with the same precision.
    for (size_t i = 0; i < storage * bytes / sizeof(double); ++i) {
      double component;
      std::memcpy(&component, data + i * sizeof(double), sizeof(double));
      out.data<float>()[i] = static_cast<float>(component);
    }
  } else if (storage) {
    std::memcpy(out.data<char>(), data, storage * bytes);
  }
  out.set_status(mx::array::Status::available);
  return out;
}

template <class T>
mx::array consume(T* tensor, VALUE copy) {
  if (!tensor) throw std::invalid_argument("Missing DLPack tensor");
  std::shared_ptr<T> owner(tensor, [](T* t) {
    if (t->deleter) t->deleter(t);
  });
  if constexpr (std::is_same_v<T, DLManagedTensorVersioned>) {
    if (tensor->version.major != DLPACK_MAJOR_VERSION)
      throw std::invalid_argument("Unsupported DLPack major version");
  }
  return import_tensor(tensor->dl_tensor, std::move(owner), copy);
}
}  // namespace mlx_ruby::dlpack
