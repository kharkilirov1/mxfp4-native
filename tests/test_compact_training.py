"""Check the public compact recipe without downloads or GPU dependencies."""
import torch
from mx6 import MX6Linear


def test_compact_training_roundtrip():
    torch.manual_seed(7)
    layer = MX6Linear(128, 64, integrator=3, compact_state=True, lr=0.03)
    state = layer.state_dict()
    assert state["_codes_packed"].numel() == 4096
    assert state["_acc_packed"].numel() == 2048
    assert layer.persistent_bytes() == sum(t.numel() * t.element_size() for t in state.values()) == 6656
    initial = layer.weight().clone()
    x = torch.randn(16, 128)
    target = torch.randn(16, 64)
    for _ in range(12):
        loss = (layer(x) - target).square().mean()
        assert torch.isfinite(loss)
        loss.backward()
    assert not torch.equal(initial, layer.weight())
    restored = MX6Linear(128, 64, integrator=3, compact_state=True, lr=0.03)
    restored.load_state_dict(layer.state_dict())
    with torch.no_grad():
        assert torch.equal(restored(x), layer(x))
