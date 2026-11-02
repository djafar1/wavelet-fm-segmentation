"""Offline checks of explicit decoder geometry, without pretrained evidence."""
from copy import deepcopy
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from config import load_config, saved_config, validate_config
from engine import optimizer_for
from models.backbone import Backbone
from models.decoder import SegmentationDecoder
from models.segmenter import Segmenter


ROOT = Path(__file__).resolve().parents[1]


def historical_mask_forward(decoder, features, size):
    """The preceding backbone-relative mask computation, independently expressed."""
    base_h, base_w = features[-1].shape[-2:]
    count = len(features)
    projected = [F.interpolate(projection(feature),
                               (max(1, round(base_h * 2 ** (count - index - 2))),
                                max(1, round(base_w * 2 ** (count - index - 2)))),
                               mode="bilinear", align_corners=False)
                 for index, (projection, feature) in enumerate(zip(decoder.projections, features))]
    state = None
    for index in reversed(range(count)):
        lateral = projected[index]
        if state is not None:
            lateral = lateral + F.interpolate(state, lateral.shape[-2:], mode="bilinear", align_corners=False)
        state = decoder.refinements[index](lateral)
    return F.interpolate(decoder.classifier(state), size, mode="bilinear", align_corners=False)


@pytest.mark.parametrize("grid,size", [((14, 14), (448, 448)), ((28, 28), (448, 448)),
                                      ((4, 6), (64, 128))])
def test_default_is_exactly_historical_and_has_identical_state_and_rng(grid, size):
    torch.manual_seed(77)
    default = SegmentationDecoder((8,) * 4, 8, 1).eval()
    after_default = torch.get_rng_state()
    torch.manual_seed(77)
    explicit = SegmentationDecoder((8,) * 4, 8, 1, grid_policy="backbone_relative").eval()
    assert torch.equal(after_default, torch.get_rng_state())
    assert default.state_dict().keys() == explicit.state_dict().keys()
    assert all(torch.equal(value, explicit.state_dict()[name]) for name, value in default.state_dict().items())
    features = tuple(torch.randn(1, 8, *grid) for _ in range(4))
    with torch.no_grad():
        actual = default(features, size)
        torch.testing.assert_close(actual, explicit(features, size), rtol=0, atol=0)
        torch.testing.assert_close(actual, historical_mask_forward(default, features, size), rtol=0, atol=0)


@pytest.mark.parametrize("size", [(448, 448), (64, 128)])
def test_ordinary_full_working_foundation_policies_have_exact_output_and_gradient_parity(size):
    grid = tuple(value // 16 for value in size)
    legacy = SegmentationDecoder((8,) * 4, 8, 1, boundary_aux=True).train()
    explicit = SegmentationDecoder((8,) * 4, 8, 1, boundary_aux=True, grid_policy="working_relative").train()
    explicit.load_state_dict(legacy.state_dict(), strict=True)
    assert sum(p.numel() for p in legacy.parameters()) == sum(p.numel() for p in explicit.parameters())
    features = tuple(torch.randn(1, 8, *grid, requires_grad=True) for _ in range(4))
    copied = tuple(feature.detach().clone().requires_grad_() for feature in features)
    legacy_output = legacy(features, size, return_boundary=True)
    explicit_output = explicit(copied, size, return_boundary=True)
    for first, second in zip(legacy_output, explicit_output):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    sum(value.square().mean() for value in legacy_output).backward()
    sum(value.square().mean() for value in explicit_output).backward()
    for first, second in zip(features, copied):
        torch.testing.assert_close(first.grad, second.grad, rtol=0, atol=0)
    for first, second in zip(legacy.parameters(), explicit.parameters()):
        torch.testing.assert_close(first.grad, second.grad, rtol=0, atol=0)


class RecordedCorrection(nn.Module):
    def forward(self, state, *args, **kwargs):
        self.corrected = state + 2
        return self.corrected


@pytest.mark.parametrize("size,foundation_grid", [((448, 448), (14, 14)), ((64, 128), (2, 4))])
def test_native_refinement_and_auxiliary_use_working_eighth_before_final_refinement(size, foundation_grid):
    decoder = SegmentationDecoder((8,) * 4, 8, 1, boundary_aux=True, grid_policy="working_relative").train()
    correction = RecordedCorrection()
    head_input, classifier_input, stages = [], [], []
    decoder.boundary_head.register_forward_pre_hook(lambda module, args: head_input.append(args[0].detach().clone()))
    decoder.classifier.register_forward_pre_hook(lambda module, args: classifier_input.append(tuple(args[0].shape[-2:])))
    for block in decoder.refinements:
        block.register_forward_pre_hook(lambda module, args: stages.append(tuple(args[0].shape[-2:])))
    features = tuple(torch.randn(1, 8, *foundation_grid) for _ in range(4))
    mask, boundary = decoder(features, size, refinement=correction,
                             detail=torch.randn(1, 8, *(value // 8 for value in size)), return_boundary=True)
    grids = [tuple(value // reduction for value in size) for reduction in (4, 8, 16, 32)]
    assert decoder.pyramid_grids(features, size) == grids and stages == list(reversed(grids))
    assert decoder.last_refinement_index == 1 and decoder.last_boundary_grid == grids[1]
    torch.testing.assert_close(head_input[0], correction.corrected, rtol=0, atol=0)
    assert classifier_input == [grids[0]] and mask.shape == boundary.shape == (1, 1, *size)
    decoder.eval()
    with torch.no_grad():
        decoder(features, size, refinement=correction, detail=torch.randn(1, 8, *grids[1]))
    assert len(head_input) == 1  # Auxiliary head is skipped in inference.


def model_config(method="wavelet", profile="dinov3"):
    return load_config(ROOT / "configs/base.yaml", overrides={
        "method": method, "backbone": profile, "adapter": "lora", "feature_layers": [0, 1, 2, 3],
        "working_size": [64, 128], "backbone_size": [32, 64], "fusion_dim": 16, "decoder_dim": 8,
        "decoder_grid_policy": "working_relative", "detail_execution": "full" if method == "baseline" else "prefix",
        "detail_level": -1 if method == "baseline" else 1,
        "refinement": {"kind": "none" if method == "baseline" else "concat" if profile == "dinov3" else "local",
                       "width": 8, "heads": 2},
        "lora": {"rank": 2, "alpha": 4, "dropout": 0.0},
        "boundary_aux": {"coefficient": .1, "pos_weight": 4., "target_convention": "original_image_domain_v1"},
    })


def construct(config):
    return Segmenter(config, Backbone.for_test(config["backbone"], adapter=config["adapter"],
                                               lora=config["lora"], architecture={"patch_size": 16}))


@pytest.mark.parametrize("method", ["baseline", "wavelet", "rgb_detail"])
@pytest.mark.parametrize("profile", ["dinov3", "meddinov3"])
def test_matched_resnet_routes_multistep_gradients_checkpoint_and_geometry(method, profile):
    config = model_config(method, profile)
    torch.manual_seed(93)
    model = construct(config).train()
    initial = {name: value.detach().clone() for name, value in model.named_parameters()}
    optimizer = optimizer_for(model, config)
    image = torch.rand(2, 1, 64, 128)
    valid = torch.ones(2, 64, 128, dtype=torch.bool)
    valid[:, :8] = False
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        mask, boundary = model(image, valid, return_boundary=True)
        (mask.square().mean() + .1 * boundary.square().mean()).backward()
        optimizer.step()
    for prefix in ("decoder.classifier", "decoder.boundary_head", "decoder.refinements.0"):
        assert any(name.startswith(prefix) and parameter.grad is not None and bool(parameter.grad.abs().sum())
                   and not torch.equal(initial[name], parameter) for name, parameter in model.named_parameters())
    if method != "baseline":
        assert model.last_grids["detail_feature"] == ([8, 16] if method == "wavelet" else [16, 32])
        assert model.last_grids["refinement_grid"] == [8, 16] and model.last_grids["refinement_index"] == 1
        assert any(parameter.grad is not None and bool(parameter.grad.abs().sum()) for parameter in model.detail_encoder.parameters())
    assert all(torch.equal(initial[name], parameter) for name, parameter in model.named_parameters()
               if name.startswith("backbone.") and "lora_" not in name)
    assert any("lora_A" in name and parameter.grad is not None and bool(parameter.grad.abs().sum())
               for name, parameter in model.named_parameters())
    assert model.metadata()["decoder_grid_policy"] == "working_relative"
    assert model.last_grids["foundation"] == [[2, 4]] * 4
    model.eval()
    restored = construct(saved_config(config)).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(model(image, valid), restored(image, valid), rtol=0, atol=0)
        torch.testing.assert_close(model(image.masked_fill(~valid[:, None], 1e6), valid),
                                   model(image, valid), rtol=0, atol=0)


@pytest.mark.parametrize("change", [{"decoder_grid_policy": "unknown"},
                                     {"decoder_grid_policy": "working_relative", "feature_layers": [0, 1, 2]},
                                     {"decoder_grid_policy": "working_relative", "working_size": [66, 128]}])
def test_policy_validation_rejects_ambiguous_or_invalid_grids(change):
    config = deepcopy(model_config("baseline"))
    config.update(change)
    with pytest.raises(ValueError, match="decoder"):
        validate_config(config)


def test_decoder_rejects_invalid_policy_and_short_working_pyramid():
    with pytest.raises(ValueError, match="grid_policy"):
        SegmentationDecoder((8,) * 4, 8, 1, grid_policy="unknown")
    with pytest.raises(ValueError, match="four"):
        SegmentationDecoder((8,) * 3, 8, 1, grid_policy="working_relative")
