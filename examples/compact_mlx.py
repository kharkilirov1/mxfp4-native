"""Train an MXFP4 layer on a fixed synthetic batch (MLX port of examples/compact.py)."""
import argparse
import mlx.core as mx

from mx6_mlx import MX6Linear


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="reference", choices=("reference", "packed", "metal", "metal_fused"))
    args = parser.parse_args()
    mx.random.seed(7)
    layer = MX6Linear(128, 64, integrator=3, compact_state=True, lr=0.03, backend=args.backend)
    x, target = mx.random.normal((16, 128)), mx.random.normal((16, 64))
    initial = layer.codes
    mx.eval(initial)
    for _ in range(12):
        def loss_fn(token):
            return mx.mean(mx.square(layer(x, token) - target))
        loss, grads = mx.value_and_grad(loss_fn)(layer._token)
        mx.eval(loss, grads, layer.state_dict())
        if not bool(mx.isfinite(loss)):
            raise FloatingPointError("Non-finite loss")
    changed = int(mx.sum(initial != layer.codes))
    if not changed:
        raise RuntimeError("No visible weight changes")
    size = layer.persistent_bytes()
    print(f"{changed}/{initial.size} weights changed")
    print(f"{size} persistent bytes ({8 * size / initial.size:.2f} bits/weight)")


if __name__ == "__main__":
    main()
