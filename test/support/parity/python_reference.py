"""Run the same small array operations against the pinned Python package."""

import argparse
import inspect
import json
import math
import sys

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
except ImportError as exc:
    print(exc, file=sys.stderr)
    sys.exit(77)


def inventory():
    import mlx.extension as extension
    import mlx.utils as utils

    namespaces = {
        "core": mx, "config": mx.config, "cuda": mx.cuda, "metal": mx.metal,
        "distributed": mx.distributed, "fast": mx.fast, "fft": mx.fft,
        "linalg": mx.linalg, "random": mx.random, "nn": nn, "init": nn.init,
        "losses": nn.losses, "optimizers": optim, "utils": utils, "extension": extension,
        "nn_utils": nn.utils, "nn_distributed": nn.layers.distributed,
        "upsample": nn.layers.upsample,
    }
    api = {}
    for key, module in namespaces.items():
        # Ignore imported Python dependencies (e.g. typing and setuptools)
        # and symbols re-exported from other MLX packages.
        members = {}
        for name, value in vars(module).items():
            if name.startswith("_") or inspect.ismodule(value):
                continue
            if key in ("nn_utils", "nn_distributed", "upsample") and hasattr(nn, name):
                continue  # Already covered by the top-level nn exports.
            if not module.__name__.startswith("mlx.core"):
                owner = getattr(value, "__module__", "")
                if owner != module.__name__ and not owner.startswith(module.__name__ + "."):
                    continue
            if inspect.isclass(value):
                # Inherited setuptools and Python standard library helpers
                # have no bearing on the Ruby builder's public interface.
                members[name] = sorted({
                    member for base in value.__mro__ if base.__module__.startswith("mlx.")
                    for member in vars(base) if not member.startswith("_")
                })
            else:
                members[name] = None
        api[key] = members
    api["random"]["state"] = None  # Provided lazily via module.__getattr__.
    return api


def operand(value):
    if isinstance(value, list):
        return [operand(item) for item in value]
    if not isinstance(value, dict):
        return value
    dtype = getattr(mx, value["dtype"])
    if "values" in value:
        values = value["values"]
        if dtype == mx.complex64:
            values = [complex(*v) for v in values]
        else:
            values = [float(v) if isinstance(v, str) else v for v in values]
        return mx.array(values, dtype=dtype).reshape(value["shape"])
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
    if isinstance(value, mx.Dtype):
        return str(value).split(".")[-1]
    if isinstance(value, mx.array):
        return {
            "dtype": str(value.dtype).split(".")[-1],
            "shape": value.shape,
            "values": [scalar(x) for x in value.reshape(-1).tolist()],
        }
    return scalar(value)


def checkpointed_steps(x, y):
    mx.random.seed(1729)
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2))
    forward = nn.utils.checkpoint(model)
    step = nn.value_and_grad(model, lambda a, b: nn.losses.mse_loss(forward(a), b))
    optimizer = optim.MultiOptimizer(
        [optim.Adam(0.003, bias_correction=True), optim.SGD(0.01, momentum=0.9)],
        filters=[lambda path, _: path.endswith(".weight")],
    )
    results = []
    for _ in range(3):
        value, grads = step(x, y)
        optimizer.update(model, nn.average_gradients(grads))
        trees = (grads, model.parameters(), optimizer.state)
        results.append([value, *(sorted(tree_flatten(tree)) for tree in trees)])
    return results


def training(name, value, gradient, **options):
    if name == "checkpointed_steps":
        return checkpointed_steps(value, gradient)
    if name == "gelu_approx_gradient":
        return mx.grad(lambda x: mx.sum(nn.gelu_approx(x) * gradient))(value)
    if name == "value_and_grad":
        def loss(w, x):
            return mx.mean(nn.silu(x @ w.T).square())
        return mx.value_and_grad(loss, argnums=(0, 1))(value, gradient)
    if name == "clip_grad_norm":
        return optim.clip_grad_norm([value, gradient], max_norm=0.75)
    if name == "MultiOptimizer":
        optimizer = optim.MultiOptimizer(
            [optim.SGD(0.1), optim.SGD(1.0)], filters=[lambda _, g: g.item() > 0]
        )
        params = {"x": value}
        values = []
        for grad in (gradient, -gradient, gradient):
            grads = {"x": grad}
            optimizer.init(grads)
            params = optimizer.apply_gradients(grads, params)
            values.append(params["x"])
        return values
    optimizer = getattr(optim, name)(**options)
    params = {"x": value}
    updates = []
    for grad in (gradient, 0.125 - gradient, -gradient):
        params = optimizer.apply_gradients({"x": grad}, params)
        updates.append(params["x"])
    return updates


def run(module, name, args, options):
    if module is nn.init:
        mx.random.seed(1729)
        return result(getattr(module, name)(**options)(*operand(args)))
    if module is optim.schedulers:
        if name == "join_schedules":
            schedule = optim.join_schedules(
                [optim.linear_schedule(0.25, 1.0, 3), optim.cosine_decay(1.0, 4)], [3]
            )
        else:
            schedule = getattr(module, name)(**options)
        return result(schedule(*operand(args)))
    if module == "layer":
        mx.random.seed(1729)
        if name == "Sequential":
            layer = nn.Sequential(nn.Linear(64, 4), nn.ReLU())
            nn.quantize(layer, mode="mxfp4")
        else:
            layer = getattr(nn, name)(**{k: operand(v) for k, v in options.items()})
        if name == "QQLinear":
            layer.eval()
        output = layer(*operand(args))
        return result((output, sorted(tree_flatten(layer.parameters())), mx.random.state[0]))
    if module is optim:
        return result(training(name, *operand(args), **options))
    function = getattr(module, name)
    return result(function(*operand(args), **{k: operand(v) for k, v in options.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    config = parser.parse_args()
    device = getattr(mx, config.device)
    if not mx.is_available(device):
        raise RuntimeError(f"MLX reference device {config.device} is unavailable")
    mx.set_default_device(device)
    mx.disable_compile()
    modules = {
        "core": mx,
        "linalg": mx.linalg,
        "fft": mx.fft,
        "random": mx.random,
        "fast": mx.fast,
        "training": optim,
        "layer": "layer",
        "init": nn.init,
        "schedule": optim.schedulers,
        "nn": nn,
        "losses": nn.losses,
        "upsample": nn.layers.upsample,
    }
    if config.inventory:
        print(json.dumps({"version": mx.__version__, "results": inventory()}))
        sys.exit()
    cases = json.load(sys.stdin)
    outputs = []
    for namespace, name, args, options in cases:
        try:
            outputs.append(run(modules[namespace], name, args, options))
        except Exception as exc:
            raise RuntimeError(f"Failed reference case {namespace}.{name}") from exc
    print(json.dumps({"version": mx.__version__, "results": outputs}, allow_nan=False))
