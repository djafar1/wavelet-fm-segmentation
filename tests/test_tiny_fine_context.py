"""The TinyViT prefix retains native fine evidence and executes attention."""

from io import BytesIO

import pytest
import torch

from models.detail_encoder import DetailEncoder, FineContextReadout


@pytest.fixture(autouse=True)
def cpu_budget():
    torch.set_num_threads(2)
    torch.manual_seed(91)


@pytest.mark.parametrize("channels,size,grids", [
    (9, (224, 224), ((56, 56), (28, 28))),
    (3, (448, 448), ((112, 112), (56, 56))),
    (9, (64, 96), ((16, 24), (8, 12))),
])
def test_native_paths_attention_execution_and_physical_truncation(channels, size, grids):
    encoder = DetailEncoder("tiny_vit_5m_224", channels, last_level=1).eval()
    names = dict(encoder.encoder.named_children())
    assert list(names) == ["patch_embed", "stages_0", "stages_1"]
    assert encoder.out_channels == (64, 128)
    assert encoder.reductions == (4, 8)
    attention_names = encoder.metadata()["attention_modules"]
    assert attention_names == ["stages_1.blocks.0.attn", "stages_1.blocks.1.attn"]
    assert not any(name.startswith(("encoder.stages_2", "encoder.stages_3"))
                   for name in encoder.state_dict())
    executed = []
    modules = dict(encoder.encoder.named_modules())
    hooks = [modules[name].register_forward_hook(
        lambda module, args, result, name=name: executed.append(name)) for name in attention_names]
    try:
        with torch.no_grad():
            features = encoder(torch.randn(1, channels, *size))
            readout = FineContextReadout(64, 128, 64).eval()
            output = readout(features, target_size=(56, 56))
    finally:
        for hook in hooks:
            hook.remove()
    assert executed == attention_names
    assert tuple(tuple(feature.shape[-2:]) for feature in features) == grids
    assert output.shape == (1, 64, 56, 56)
    assert readout.metadata()["grids"] == {"fine_native": list(grids[0]),
                                           "context_native": list(grids[1]), "aligned": [56, 56]}


def test_readout_masks_before_projection_and_aligns_without_invalid_bias():
    readout = FineContextReadout(4, 8, 3).eval()
    with torch.no_grad():
        readout.context_projection.weight.fill_(0.2)
        readout.context_projection.bias.fill_(0.7)
    valid = torch.zeros(1, 32, 48, dtype=torch.bool)
    valid[:, :16, :24] = True
    fine, context = torch.randn(1, 4, 8, 12), torch.randn(1, 8, 4, 6)
    corrupt_fine, corrupt_context = fine.clone(), context.clone()
    corrupt_fine[:, :, 4:, :] = 1e6
    corrupt_fine[:, :, :, 6:] = 1e6
    corrupt_context[:, :, 2:, :] = -1e6
    corrupt_context[:, :, :, 3:] = -1e6
    expected = readout((fine, context), valid, (8, 12))
    actual = readout((corrupt_fine, corrupt_context), valid, (8, 12))
    assert torch.equal(actual, expected)
    assert torch.count_nonzero(actual[:, :, 4:, :]) == 0
    assert torch.count_nonzero(actual[:, :, :, 6:]) == 0
    assert torch.count_nonzero(readout((fine, context), torch.zeros_like(valid), (8, 12))) == 0


def test_context_projection_then_real_attention_receive_later_step_gradients_and_reload():
    encoder = DetailEncoder("tiny_vit_5m_224", 9, last_level=1).train()
    readout = FineContextReadout(64, 128, 16).train()
    assert torch.count_nonzero(readout.context_projection.weight) == 0
    assert torch.count_nonzero(readout.fine_projection.weight) > 0
    optimizer = torch.optim.AdamW([*encoder.parameters(), *readout.parameters()], lr=1e-3)
    image = torch.randn(2, 9, 64, 96)
    target = torch.randn(2, 16, 16, 24)
    attention = encoder.encoder.stages_1.blocks[0].attn.qkv.weight
    original = attention.detach().clone()
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        output = readout(encoder(image), target_size=(16, 24))
        (output - target).square().mean().backward()
        assert torch.isfinite(readout.context_projection.weight.grad).all()
        assert readout.context_projection.weight.grad.abs().sum() > 0
        if step > 0:
            assert attention.grad is not None and torch.isfinite(attention.grad).all()
            assert attention.grad.abs().sum() > 0
        optimizer.step()
    assert not torch.equal(attention, original)
    encoder.eval()
    readout.eval()
    with torch.no_grad():
        expected = readout(encoder(image), target_size=(16, 24))
    stream = BytesIO()
    torch.save({"encoder": encoder.state_dict(), "readout": readout.state_dict()}, stream)
    stream.seek(0)
    saved = torch.load(stream, weights_only=True)
    restored_encoder = DetailEncoder("tiny_vit_5m_224", 9, last_level=1).eval()
    restored_readout = FineContextReadout(64, 128, 16).eval()
    restored_encoder.load_state_dict(saved["encoder"], strict=True)
    restored_readout.load_state_dict(saved["readout"], strict=True)
    with torch.no_grad():
        actual = restored_readout(restored_encoder(image), target_size=(16, 24))
    assert torch.equal(actual, expected)


def test_context_only_stays_zero_initially_and_fine_path_is_direct():
    readout = FineContextReadout(4, 8, 3).eval()
    fine = torch.randn(1, 4, 8, 12)
    context = torch.randn(1, 8, 4, 6)
    with torch.no_grad():
        assert torch.equal(readout((fine, context), target_size=(8, 12)), readout.fine_projection(fine))
        assert torch.equal(readout((fine, context * 100), target_size=(8, 12)), readout.fine_projection(fine))


def test_optional_readout_can_initialize_without_changing_shared_rng():
    before = torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        FineContextReadout(64, 128, 64)
    assert torch.equal(before, torch.get_rng_state())
