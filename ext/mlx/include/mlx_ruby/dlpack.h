/* Ruby C extension interface for MLX's DLPack capsules. Load "mlx" first.
 * All entry points require the Ruby GVL. Errors raise a Ruby exception. */
#ifndef MLX_RUBY_DLPACK_H
#define MLX_RUBY_DLPACK_H

#include <ruby.h>
#include <dlpack/dlpack.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Export an MLX::Core::DLPackCapsule from Array#__dlpack__. The consumer
 * owns the resulting tensor and must invoke its deleter exactly once.
 * Treat shared storage as read-only. Request copy: true to write to it. */
DLManagedTensor* mlx_rb_dlpack_export(VALUE capsule);
struct DLManagedTensorVersioned* mlx_rb_dlpack_export_versioned(VALUE capsule);

/* Consume a managed tensor and return an MLX::Core::Array. Ownership passes
 * to MLX on entry, including on error. copy must be Qtrue (require a copy),
 * Qfalse (require sharing) or Qnil (allow either). The producer's deleter
 * may run on an MLX worker without the GVL and must not call the Ruby API. */
VALUE mlx_rb_dlpack_import(DLManagedTensor* tensor, VALUE copy);
VALUE mlx_rb_dlpack_import_versioned(struct DLManagedTensorVersioned* tensor, VALUE copy);

#ifdef __cplusplus
}
#endif
#endif
