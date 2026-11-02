"""Small initialized CPU fixtures; genuine checkpoint/native precision gates are separate."""

import copy
from types import MethodType

import pytest
import torch

from models.backbone import Backbone
from models.deployment import make_deployment_copy
from third_party.dinov3.layers.attention import LinearKMaskedBias


def _legacy_intermediate(self, x, n=1):
    """Pre-change upstream block loop, retained only as a test reference."""
    x, (height, width) = self.prepare_tokens_with_masks(x)
    selected = range(len(self.blocks) - n, len(self.blocks)) if isinstance(n, int) else n
    output = []
    for index, block in enumerate(self.blocks):
        rope = self.rope_embed(H=height, W=width) if self.rope_embed is not None else None
        x = block(x, rope)
        if index in selected:
            output.append(x)
    assert len(output) == len(selected)
    return output


@pytest.mark.parametrize("profile", ["dinov3", "meddinov3"])
@pytest.mark.parametrize("size", [224, 448])
def test_eval_rope_is_local_once_and_preserves_maps_and_gradients(profile, size):
    torch.manual_seed(19)
    optimized = Backbone.for_test(profile, adapter="lora", architecture={"patch_size": 16})
    with torch.no_grad():
        for name, parameter in optimized.named_parameters():
            if "lora_B" in name:
                parameter.normal_(0, 0.02)
    reference = copy.deepcopy(optimized)
    reference.encoder._get_intermediate_layers_not_chunked = MethodType(_legacy_intermediate, reference.encoder)
    optimized.train()
    reference.train()
    assert not optimized.encoder.rope_embed.training
    counts = [0, 0]

    def count(index):
        def hook(*args):
            counts[index] += 1
        return hook

    hooks = [reference.encoder.rope_embed.register_forward_hook(count(0)),
             optimized.encoder.rope_embed.register_forward_hook(count(1))]
    images = torch.randn(1, 3, size, size)
    inputs = [images.clone().requires_grad_(), images.clone().requires_grad_()]
    outputs = [reference(inputs[0]), optimized(inputs[1])]
    for expected, actual in zip(*outputs):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for result in outputs:
        sum(feature.square().mean() for feature in result).backward()
    torch.testing.assert_close(inputs[1].grad, inputs[0].grad, rtol=0, atol=0)
    for (expected_name, expected), (actual_name, actual) in zip(reference.named_parameters(),
                                                              optimized.named_parameters()):
        assert expected_name == actual_name
        if expected.grad is None:
            assert actual.grad is None
        else:
            torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)
    assert counts == [4, 1]
    # A second shape/forward computes a fresh local embedding; there is no stale cache.
    optimized(torch.randn(1, 3, 32, 48))
    assert counts[1] == 2
    for hook in hooks:
        hook.remove()


@pytest.mark.parametrize("profile", ["dinov3", "meddinov3"])
def test_training_rope_keeps_per_block_draws_and_rng(profile):
    torch.manual_seed(21)
    optimized = Backbone.for_test(profile)
    reference = copy.deepcopy(optimized)
    reference.encoder._get_intermediate_layers_not_chunked = MethodType(_legacy_intermediate, reference.encoder)
    recorded = [[], []]
    for model, seen in zip((reference, optimized), recorded):
        rope = model.encoder.rope_embed
        rope.shift_coords, rope.jitter_coords, rope.rescale_coords = 0.2, 1.25, 2.0
        rope.train()
        rope.register_forward_hook(lambda module, args, output, seen=seen: seen.append(output[0].clone()))
    images = torch.randn(1, 3, 32, 48)
    torch.manual_seed(100)
    expected = reference(images)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(100)
    actual = optimized(images)
    assert torch.equal(expected_rng, torch.get_rng_state())
    for wanted, got in zip(expected, actual):
        torch.testing.assert_close(got, wanted, rtol=0, atol=0)
    assert [len(values) for values in recorded] == [4, 4]
    for wanted, got in zip(*recorded):
        torch.testing.assert_close(got, wanted, rtol=0, atol=0)
    assert any(not torch.equal(recorded[1][0], value) for value in recorded[1][1:])


@pytest.mark.parametrize("profile", ["dinov3", "meddinov3"])
def test_deployment_merge_is_isolated_preserves_masked_bias_and_fp32_outputs(profile):
    torch.manual_seed(23)
    source = Backbone.for_test(profile, adapter="lora", lora={"rank": 2, "alpha": 4, "dropout": 0.1})
    with torch.no_grad():
        for name in source.target_names:
            layer = source.encoder.get_submodule(name)
            layer.lora_B["default"].weight.normal_(0, 0.1)
            if layer.base_layer.bias is not None:
                layer.base_layer.bias.uniform_(-0.2, 0.2)
    source.train()
    state = {name: value.clone() for name, value in source.state_dict().items()}
    modes = {name: module.training for name, module in source.named_modules()}
    rng = torch.get_rng_state().clone()
    deployed = make_deployment_copy(source)
    assert torch.equal(rng, torch.get_rng_state())
    assert source.adapter == "lora" and source.training
    assert modes == {name: module.training for name, module in source.named_modules()}
    for name, value in source.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)
    assert not deployed.training and not any(parameter.requires_grad for parameter in deployed.parameters())
    assert deployed._deployment_lora["source_adapter"] == "lora"
    assert deployed._deployment_lora["training_checkpoint_compatible"] is False
    for name in source.target_names:
        original = source.encoder.get_submodule(name)
        merged = deployed.encoder.get_submodule(name)
        assert isinstance(merged, LinearKMaskedBias)
        assert not hasattr(merged, "lora_A")
        assert merged.weight.data_ptr() != original.base_layer.weight.data_ptr()
        torch.testing.assert_close(merged.weight, original.base_layer.weight + original.get_delta_weight("default"),
                                   rtol=0, atol=0)
        if original.base_layer.bias is not None:
            torch.testing.assert_close(merged.bias, original.base_layer.bias, rtol=0, atol=0)
            torch.testing.assert_close(merged.bias_mask, original.base_layer.bias_mask, rtol=0, atol=0)
            tokens = torch.randn(1, 3, merged.in_features)
            masked = torch.nn.functional.linear(tokens, merged.weight, merged.bias * merged.bias_mask)
            torch.testing.assert_close(merged(tokens), masked, rtol=0, atol=0)
            assert not torch.equal(masked, torch.nn.functional.linear(tokens, merged.weight, merged.bias))
        else:
            assert merged.bias is None
    source.eval()
    images = torch.randn(1, 3, 32, 48)
    with torch.no_grad():
        for expected, actual in zip(source(images), deployed(images)):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
    assert not any("lora_" in name for name in deployed.state_dict())
    with pytest.raises(ValueError, match="already"):
        make_deployment_copy(deployed)


def test_deployment_copy_handles_no_adapter_and_rejects_unsupported_state():
    model = Backbone.for_test()
    copied = make_deployment_copy(model)
    assert copied._deployment_lora["merged_targets"] == []
    assert copied is not model
    with pytest.raises(TypeError, match="requires"):
        make_deployment_copy(torch.nn.Linear(4, 4))
    model = Backbone.for_test(adapter="lora")
    model.encoder.get_submodule(model.target_names[0]).enable_adapters(False)
    with pytest.raises(ValueError, match="Unsupported"):
        make_deployment_copy(model)
