#include <mlx_ruby/array.hpp>
#include <mlx/ops.h>
#include <mlx/version.h>

namespace mx = mlx::core;

static VALUE axpby(VALUE, VALUE x, VALUE y, VALUE alpha, VALUE beta) {
  const auto a = static_cast<float>(NUM2DBL(alpha));
  const auto b = static_cast<float>(NUM2DBL(beta));
  VALUE error;
  try {
    auto lhs = mlx_ruby::unwrap_array(x);
    auto rhs = mlx_ruby::unwrap_array(y);
    return mlx_ruby::wrap_array(a * lhs + b * rhs);
  } catch (const std::exception& e) {
    error = rb_exc_new_cstr(rb_eArgError, e.what());
  }
  rb_exc_raise(error);
}

static VALUE version(VALUE) {
  return rb_str_new_cstr(mx::version());
}

extern "C" void Init_axpby() {
  auto mod = rb_define_module("Axpby");
  rb_define_singleton_method(mod, "call", RUBY_METHOD_FUNC(axpby), 4);
  rb_define_singleton_method(mod, "version", RUBY_METHOD_FUNC(version), 0);
}
