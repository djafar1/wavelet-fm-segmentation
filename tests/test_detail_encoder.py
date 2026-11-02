"""True timm prefixes retain native detail grids without unused deeper stages."""
from io import BytesIO

import pytest
import torch
from torch import nn

from models.detail_encoder import DetailEncoder


FAMILIES = [("resnet18", 1), ("tiny_vit_5m_224", 0)]


@pytest.fixture(autouse=True)
def cpu_budget():
    torch.set_num_threads(2)
    torch.manual_seed(23)


@pytest.mark.parametrize("name,last_level", FAMILIES)
def test_native56_prefix_matches_full_retained_features_and_removes_deeper_stages(name, last_level):
    full = DetailEncoder(name, 9).eval()
    prefix = DetailEncoder(name, 9, last_level=last_level).eval()
    keys = set(prefix.state_dict())
    prefix.load_state_dict({key: value for key, value in full.state_dict().items() if key in keys}, strict=True)
    assert keys < set(full.state_dict())
    retained = list(prefix.encoder.children())
    assert len(retained) < len(list(full.encoder.children()))
    assert list(dict(prefix.encoder.named_children())) == list(dict(full.encoder.named_children()))[:len(retained)]
    deeper = "layer2" if name.startswith("resnet") else "stages_1"
    assert deeper in dict(full.encoder.named_children())
    assert deeper not in dict(prefix.encoder.named_children())
    assert not any(key.startswith("encoder." + deeper + ".") for key in keys)
    calls = []
    hooks = [module.register_forward_hook(lambda module, args, result: calls.append(module))
             for module in retained]
    try:
        image = torch.randn(1, 9, 224, 224)
        with torch.no_grad():
            expected, actual = full(image), prefix(image)
    finally:
        for hook in hooks:
            hook.remove()
    assert calls == retained
    assert len(actual) == last_level + 1
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    assert actual[-1].shape == (1, 64, 56, 56)
    with torch.no_grad():
        rectangle = torch.randn(1, 9, 64, 96)
        assert all(torch.equal(a, b) for a, b in zip(prefix(rectangle), full(rectangle)))
    assert prefix.out_channels == full.out_channels[:last_level + 1]
    assert prefix.reductions == full.reductions[:last_level + 1]
    assert prefix.metadata()["parameters"] == {key: sum(p.numel() for p in prefix.parameters())
                                                for key in ("registered", "active_forward", "trainable")}
    assert prefix.metadata()["window_policy"] is None


@pytest.mark.parametrize("name,last_level", FAMILIES)
@pytest.mark.parametrize("channels,size,grid", [(3, (448, 448), (112, 112)),
                                                (9, (64, 96), (16, 24))])
def test_prefix_rgb_and_rectangular_native_grids(name, last_level, channels, size, grid):
    encoder = DetailEncoder(name, channels, last_level=last_level).eval()
    with torch.no_grad():
        outputs = encoder(torch.randn(1, channels, *size))
    assert outputs[-1].shape == (1, 64, *grid)
    assert all(torch.isfinite(output).all() for output in outputs)


@pytest.mark.parametrize("name,last_level", FAMILIES)
def test_prefix_batchnorm_backward_eval_buffers_and_strict_roundtrip(name, last_level):
    encoder = DetailEncoder(name, 9, last_level=last_level).train()
    norms = [module for module in encoder.modules() if isinstance(module, nn.BatchNorm2d)]
    before = [module.num_batches_tracked.clone() for module in norms]
    image = torch.randn(1, 9, 32, 64, requires_grad=True)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=1e-3)
    encoder(image)[-1].square().mean().backward()
    assert image.grad is not None and torch.isfinite(image.grad).all() and image.grad.abs().sum() > 0
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in encoder.parameters())
    assert all(module.num_batches_tracked == previous + 1 for module, previous in zip(norms, before))
    optimizer.step()
    encoder.eval()
    buffers = {key: value.clone() for key, value in encoder.named_buffers()}
    with torch.no_grad():
        expected = encoder(image.detach())
    assert all(torch.equal(value, dict(encoder.named_buffers())[key]) for key, value in buffers.items())
    stream = BytesIO()
    torch.save(encoder.state_dict(), stream)
    stream.seek(0)
    restored = DetailEncoder(name, 9, last_level=last_level).eval()
    restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
    with torch.no_grad():
        actual = restored(image.detach())
    assert all(torch.equal(a, b) for a, b in zip(expected, actual))
    assert encoder.metadata() == restored.metadata()


@pytest.mark.parametrize("name,last_level", FAMILIES)
def test_explicit_full_preserves_legacy_state_keys_and_outputs(name, last_level):
    legacy = DetailEncoder(name, 3).eval()
    explicit = DetailEncoder(name, 3, last_level=None).eval()
    explicit.load_state_dict(legacy.state_dict(), strict=True)
    assert legacy.metadata() == explicit.metadata()
    assert "execution" not in legacy.metadata()
    with torch.no_grad():
        image = torch.randn(1, 3, 32, 64)
        assert all(torch.equal(a, b) for a, b in zip(legacy(image), explicit(image)))


@pytest.mark.parametrize("last_level", [-1, True, 1.0, "1", 20])
def test_prefix_rejects_invalid_last_level(last_level):
    with pytest.raises(ValueError, match="last_level"):
        DetailEncoder("resnet18", 3, last_level=last_level)
