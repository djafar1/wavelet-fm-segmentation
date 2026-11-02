"""Pinned-head geometry/parity with synthetic features, without pretrained claims."""

import hashlib
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from models.segdino_v2 import SegDINOv2Head, ResidualDepthwiseBlock
from third_party.segdino_v2.dpt import DPT, TPASADDecoder


ROOT = Path(__file__).resolve().parents[1]


def feature_maps(channels=8, grid=28, requires_grad=False):
    return tuple(torch.randn(1, channels, grid, grid, requires_grad=requires_grad)
                 for _ in range(4))


def test_pinned_source_and_configured_default_width_are_explicit():
    source = ROOT / "third_party/segdino_v2/dpt.py"
    data = source.read_bytes()
    assert hashlib.sha256(data).hexdigest() == "865e14108e1d5fe0037b750e349fce166aa3352c3b5121e496614c5e31fffbbf"
    assert hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == "ccae6ad0569902c5d6b4f84b54fcd369c9777e0a"
    assert "Apache License" in (source.parent / "LICENSE").read_text()
    head = SegDINOv2Head()
    metadata = head.metadata()
    assert metadata["projected_width"] == 256 and metadata["num_classes"] == 1
    assert metadata["normalization"] == "GroupNorm"
    assert metadata["projection_parameters"] == 4 * 768 * 256
    assert metadata["head_parameters"] == sum(p.numel() for p in head.parameters()) - 4 * 768 * 256
    assert all(module.gamma.item() == 0 for module in head.modules()
               if isinstance(module, ResidualDepthwiseBlock))


def test_split_projection_boundary_matches_pinned_upstream_output_and_gradients():
    torch.manual_seed(21)
    original = TPASADDecoder((8,) * 4, decoder_channels=8, num_classes=1,
                             use_group_norm=True)
    # Nonzero fixture scales exercise the complete SAD body as well as its initial identity.
    with torch.no_grad():
        for module in original.modules():
            if isinstance(module, ResidualDepthwiseBlock):
                module.gamma.uniform_(-.3, .3)
    split = SegDINOv2Head((8,) * 4, decoder_channels=8)
    split.load_state_dict(original.state_dict(), strict=True)
    assert split.state_dict().keys() == original.state_dict().keys()
    features = feature_maps(requires_grad=True)
    copied = tuple(feature.detach().clone().requires_grad_() for feature in features)
    # Five prefix/storage tokens are excluded by the genuine backbone's spatial API.
    tokens = tuple(torch.cat((torch.randn(1, 5, 8), feature.flatten(2).transpose(1, 2)), dim=1)
                   for feature in features)
    reference = F.interpolate(original(tokens, 28, 28), size=(448, 448),
                              mode="bilinear", align_corners=False)
    actual = split.forward_projected(split.project_features(copied))
    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-6)
    reference.square().mean().backward()
    actual.square().mean().backward()
    for first, second in zip(features, copied):
        torch.testing.assert_close(first.grad, second.grad, rtol=1e-5, atol=1e-7)
    for first, second in zip(original.parameters(), split.parameters()):
        torch.testing.assert_close(first.grad, second.grad, rtol=1e-5, atol=1e-7)


def test_actual_256_width_projects_at14_then_uses_common28_head_geometry():
    head = SegDINOv2Head((16,) * 4).eval()
    branch_calls = []
    handles = [getattr(head, f"tpa_branch_{index}").register_forward_hook(
        lambda module, inputs, output: branch_calls.append(tuple(output.shape[-2:])))
        for index in range(1, 5)]
    with torch.no_grad():
        projected = head.project_features(feature_maps(channels=16, grid=14))
        assert all(feature.shape == (1, 256, 14, 14) for feature in projected)
        maps = tuple(F.interpolate(feature, scale_factor=2, mode="nearest") for feature in projected)
        output = head.forward_projected(maps, output_size=(448, 448))
    for handle in handles:
        handle.remove()
    assert output.shape == (1, 1, 448, 448) and torch.isfinite(output).all()
    assert branch_calls == [(224, 224), (112, 112), (56, 56), (28, 28)]
    assert head.last_grids == {"input_grids": [(28, 28)] * 4,
                               "branch_grids": branch_calls,
                               "learned_grid": (224, 224), "output_grid": (448, 448)}


@pytest.mark.parametrize("malformed", ["three", "alias", "wrong_grid", "wrong_width"])
def test_projected_boundary_rejects_missing_aliased_or_wrong_features(malformed):
    head = SegDINOv2Head((8,) * 4, decoder_channels=8)
    maps = feature_maps()
    if malformed == "three":
        maps = maps[:3]
    elif malformed == "alias":
        maps = (maps[0],) * 4
    elif malformed == "wrong_grid":
        maps = feature_maps(grid=14)
    else:
        maps = feature_maps(channels=16)
    with pytest.raises(ValueError):
        head.forward_projected(maps)


def test_explicit_working_canvas_is_independent_of_the_projection_grid():
    head = SegDINOv2Head((8,) * 4, decoder_channels=8).eval()
    maps = feature_maps()
    with torch.no_grad():
        output = head.forward_projected(maps, output_size=(448, 448))
    assert output.shape[-2:] == (448, 448)
    with pytest.raises(ValueError, match="28x28"):
        head(feature_maps(grid=14), output_size=(448, 448))
    with pytest.raises(ValueError, match="canvas"):
        head.forward_projected(maps, output_size=(448, 0))


def test_zero_residual_initialization_still_updates_internal_weights_after_steps():
    torch.manual_seed(22)
    block = ResidualDepthwiseBlock(8)
    initial = block.depthwise.weight.detach().clone()
    optimizer = torch.optim.SGD(block.parameters(), lr=.1)
    inputs = torch.randn(1, 8, 28, 28)
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        block(inputs).square().mean().backward()
        if step == 0:
            assert block.depthwise.weight.grad.abs().sum() == 0
            assert block.gamma.grad.abs().sum() > 0
        optimizer.step()
    assert block.gamma.item() != 0
    assert not torch.equal(block.depthwise.weight, initial)


def test_bf16_cpu_projection_split_matches_same_pinned_operations():
    original = TPASADDecoder((8,) * 4, decoder_channels=8, num_classes=1).eval()
    with torch.no_grad():
        for module in original.modules():
            if isinstance(module, ResidualDepthwiseBlock):
                module.gamma.fill_(.1)
    split = SegDINOv2Head((8,) * 4, decoder_channels=8).eval()
    split.load_state_dict(original.state_dict(), strict=True)
    maps = feature_maps()
    tokens = tuple(feature.flatten(2).transpose(1, 2) for feature in maps)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        reference = F.interpolate(original(tokens, 28, 28), size=(448, 448),
                                  mode="bilinear", align_corners=False)
        actual = split(maps)
    assert actual.dtype == torch.bfloat16 and torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_upstream_base_layer_selection_is_four_distinct_intermediate_indices():
    backbone = torch.nn.Module()
    backbone.embed_dim = 8
    original = DPT(encoder_size="base", backbone=backbone,
                   decoder_channels=256, nclass=1, use_bn=False)
    assert original.intermediate_layer_idx["base"] == [2, 5, 8, 11]
