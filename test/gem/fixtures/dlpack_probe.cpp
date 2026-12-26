#include <mlx_ruby/dlpack.h>

#include <atomic>
#include <cstdint>

static std::atomic<int> released{0};

struct Producer {
  DLManagedTensor tensor{};
  int64_t shape[2] = {3, 2};
  int64_t strides[2] = {1, 3};
  double data[7] = {-1, 1, 2, 3, 4, 5, 6};

  Producer() {
    tensor.manager_ctx = this;
    tensor.deleter = [](DLManagedTensor* t) {
      delete static_cast<Producer*>(t->manager_ctx);
      ++released;
    };
    tensor.dl_tensor = {data, {kDLCPU, 0}, 2, {kDLFloat, 64, 1},
                        shape, strides, sizeof(double)};
  }
};

static VALUE from_foreign(VALUE, VALUE stride, VALUE copy) {
  int64_t step = NUM2LL(stride);
  auto* producer = new Producer();
  producer->strides[0] = step;
  return mlx_rb_dlpack_import(&producer->tensor, copy);
}

static VALUE release_count(VALUE) {
  return INT2NUM(released.load());
}

static VALUE round_trip(VALUE, VALUE capsule) {
  auto* tensor = mlx_rb_dlpack_export_versioned(capsule);
  return mlx_rb_dlpack_import_versioned(tensor, Qtrue);
}

static VALUE shared_storage(VALUE, VALUE left, VALUE right) {
  auto* first = mlx_rb_dlpack_export(left);
  auto* second = mlx_rb_dlpack_export_versioned(right);
  bool same = first->dl_tensor.data == second->dl_tensor.data;
  auto flags = second->flags;
  first->deleter(first);
  second->deleter(second);
  return rb_ary_new_from_args(2, same ? Qtrue : Qfalse, ULL2NUM(flags));
}

extern "C" void Init_dlpack_probe() {
  VALUE probe = rb_define_module("DLPackProbe");
  rb_define_singleton_method(probe, "from_foreign", RUBY_METHOD_FUNC(from_foreign), 2);
  rb_define_singleton_method(probe, "release_count", RUBY_METHOD_FUNC(release_count), 0);
  rb_define_singleton_method(probe, "round_trip", RUBY_METHOD_FUNC(round_trip), 1);
  rb_define_singleton_method(probe, "shared_storage", RUBY_METHOD_FUNC(shared_storage), 2);
}
