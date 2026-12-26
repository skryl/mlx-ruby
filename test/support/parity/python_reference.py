"""Run the same small array operations against the pinned Python package."""

import json
import math
import sys

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
except ImportError as exc:
    print(exc, file=sys.stderr)
    sys.exit(77)


def operand(value):
    if isinstance(value, list):
        return [operand(item) for item in value]
    if not isinstance(value, dict):
        return value
    dtype = getattr(mx, value["dtype"])
    if "values" in value:
        return mx.array(value["values"], dtype=dtype).reshape(value["shape"])
    return dtype


def scalar(value):
    if isinstance(value, complex):
        return [scalar(value.real), scalar(value.imag)]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def result(value):
    if isinstance(value, (tuple, list)):
        return [result(item) for item in value]
    if isinstance(value, mx.array):
        return {
            "dtype": str(value.dtype).split(".")[-1],
            "shape": value.shape,
            "values": [scalar(x) for x in value.reshape(-1).tolist()],
        }
    return scalar(value)


def training(name, value, gradient, **options):
    if name == "value_and_grad":
        def loss(w, x):
            return mx.mean(nn.silu(x @ w.T).square())
        return mx.value_and_grad(loss, argnums=(0, 1))(value, gradient)
    if name == "clip_grad_norm":
        return optim.clip_grad_norm([value, gradient], max_norm=0.75)
    optimizer = getattr(optim, name)(**options)
    params = {"x": value}
    updates = []
    for grad in (gradient, 0.125 - gradient, -gradient):
        params = optimizer.apply_gradients({"x": grad}, params)
        updates.append(params["x"])
    return updates


def run(module, name, args, options):
    if module is optim:
        return result(training(name, *operand(args), **options))
    function = getattr(module, name)
    return result(function(*operand(args), **{k: operand(v) for k, v in options.items()}))


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    mx.disable_compile()
    modules = {
        "core": mx,
        "linalg": mx.linalg,
        "fft": mx.fft,
        "random": mx.random,
        "fast": mx.fast,
        "training": optim,
        "nn": nn,
        "losses": nn.losses,
    }
    cases = json.load(sys.stdin)
    outputs = []
    for namespace, name, args, options in cases:
        try:
            outputs.append(run(modules[namespace], name, args, options))
        except Exception as exc:
            raise RuntimeError(f"Failed reference case {namespace}.{name}") from exc
    print(json.dumps({"version": mx.__version__, "results": outputs}, allow_nan=False))
