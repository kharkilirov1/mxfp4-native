"""Train an MXFP4 layer on a fixed synthetic batch."""
import torch

from mx6 import MX6Linear


def main():
    torch.manual_seed(7)
    layer = MX6Linear(128, 64, integrator=3, compact_state=True, lr=0.03)
    x, target = torch.randn(16, 128), torch.randn(16, 64)
    initial = layer.weight().clone()
    for _ in range(12):
        loss = (layer(x) - target).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        loss.backward()
    changed = (initial != layer.weight()).sum().item()
    if not changed:
        raise RuntimeError("No visible weight changes")
    size = layer.persistent_bytes()
    print(f"{changed}/{initial.numel()} weights changed")
    print(f"{size} persistent bytes ({8 * size / initial.numel():.2f} bits/weight)")


if __name__ == "__main__":
    main()
