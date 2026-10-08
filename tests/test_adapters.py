"""Actual PEFT attention adaptation on both initialized upstream profiles."""

import copy

import pytest
import torch

from models.backbone import Backbone
from third_party.dinov3.layers.attention import LinearKMaskedBias


@pytest.mark.parametrize("profile", ["dinov3", "meddinov3"])
def test_lora_noop_update_base_freeze_and_full_reload(profile, tmp_path):
    torch.manual_seed(7)
    base = Backbone.for_test(profile)
    if profile == "dinov3":
        with torch.no_grad():
            for block in base.encoder.blocks:
                block.attn.qkv.bias.uniform_(-0.2, 0.2)
    base_state = copy.deepcopy(base.encoder.state_dict())
    path = tmp_path / "synthetic-base.pt"
    torch.save(base_state if profile == "dinov3" else {
        "teacher": {f"backbone.{key}": value for key, value in base_state.items()},
    }, path)
    model = Backbone.for_test(profile, checkpoint=path, adapter="lora",
                              lora={"rank": 2, "alpha": 4, "dropout": 0.1})
    images = torch.randn(2, 3, 32, 32)
    assert model.target_names == tuple(f"blocks.{i}.attn.qkv" for i in range(4))
    for name in model.target_names:
        layer = model.encoder.get_submodule(name)
        assert isinstance(layer.base_layer, LinearKMaskedBias)
        assert layer.in_features == 32 and layer.out_features == 96
        if profile == "dinov3":
            projection_input = torch.randn(1, 5, 32)
            expected = torch.nn.functional.linear(
                projection_input, layer.base_layer.weight,
                layer.base_layer.bias * layer.base_layer.bias_mask,
            )
            torch.testing.assert_close(layer(projection_input), expected, rtol=0, atol=0)
            assert not torch.equal(expected, torch.nn.functional.linear(
                projection_input, layer.base_layer.weight, layer.base_layer.bias,
            ))
    base.eval()
    model.eval()
    for expected, actual in zip(base(images), model(images)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    model.train()
    assert not model.encoder.training
    assert all(not model.encoder.get_submodule(name).base_layer.training for name in model.target_names)
    assert all(model.encoder.get_submodule(name).lora_dropout.training for name in model.target_names)
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    assert trainable and all("lora_A" in name or "lora_B" in name for name, _ in trainable)
    frozen = {name: param.detach().clone() for name, param in model.named_parameters() if not param.requires_grad}
    optimizer = torch.optim.Adam([param for _, param in trainable], lr=0.03)
    target = torch.randn(2, 32, 4, 4)
    gradients = []
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(images)[-1] - target).square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        gradients.append({name: float(param.grad.abs().sum()) for name, param in trainable})
        optimizer.step()
    assert any(value > 0 for name, value in gradients[0].items() if "lora_B" in name)
    assert any(value > 0 for name, value in gradients[1].items() if "lora_A" in name)
    for name, param in model.named_parameters():
        if name in frozen:
            torch.testing.assert_close(param, frozen[name], rtol=0, atol=0)
            assert param.grad is None
    model.eval()
    updated = model(images)
    assert any(not torch.equal(a, b) for a, b in zip(base(images), updated))
    saved = tmp_path / "full.pt"
    torch.save(model.state_dict(), saved)
    restored = Backbone.for_test(profile, checkpoint=path, adapter="lora",
                                 lora={"rank": 2, "alpha": 4, "dropout": 0.1})
    restored.load_state_dict(torch.load(saved, weights_only=True), strict=True)
    restored.eval()
    for expected, actual in zip(updated, restored(images)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if profile == "dinov3":
        torch.testing.assert_close(restored.encoder.blocks[0].attn.qkv.base_layer.bias_mask,
                                   model.encoder.blocks[0].attn.qkv.base_layer.bias_mask)


def test_exact_block_selection_and_invalid_settings():
    model = Backbone.for_test(adapter="lora", lora={"blocks": [1, 3]})
    assert model.target_names == ("blocks.1.attn.qkv", "blocks.3.attn.qkv")
    assert not hasattr(model.encoder.blocks[0].attn.qkv, "lora_A")
    for settings in ({"rank": 0}, {"blocks": [4]}, {"blocks": [1, 1]}, {"dropout": 1},
                     {"alpha": float("nan")}, {"unknown": True}):
        with pytest.raises(ValueError):
            Backbone.for_test(adapter="lora", lora=settings)
