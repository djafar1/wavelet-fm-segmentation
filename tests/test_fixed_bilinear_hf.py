"""Synthetic CPU contracts; these are not pretrained/CUDA or scientific results."""

from copy import deepcopy
import gc
from pathlib import Path

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from config import load_config, validate_config
from engine import (checkpoint_state, optimizer_for, restore_rng,
                    save_checkpoint, scheduler_for)
from models import build_segmenter
from models.fixed_bilinear_hf import (FixedBilinearHFEncoder,
                                     build_fixed_hf_reference, canonical_hf_inputs,
                                     read_fixed_checkpoint)
from models.wavelet_synthesis import image_band_inputs


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {"direct28": 11868429, "fgrf28": 16323853, "idwt14": 7671053}


class BackboneFixture(nn.Module):
    """Spatial fixture with the exact production LoRA parameter count only.

    Its representation is synthetic. Native genuine-foundation admission is separate.
    12 fused QKV adapters each contain 8*768 + 2304*8 = 24576 weights.
    """
    def __init__(self):
        super().__init__()
        self.out_channels, self.patch_size = [768] * 4, 16
        self.base = nn.Parameter(torch.linspace(-.6, .8, 768 * 3).reshape(768, 3, 1, 1),
                                 requires_grad=False)
        self.adapter = nn.Parameter(torch.zeros(12 * (8 * 768 + 2304 * 8)))
        self.calls, self.last_input = 0, None

    def forward(self, image):
        self.calls += 1
        self.last_input = image.detach().clone()
        weights = self.base + self.adapter[:self.base.numel()].reshape_as(self.base)
        grid = F.conv2d(F.avg_pool2d(image, 16, 16), weights)
        return tuple(grid * (index + 1) + index / 19 for index in range(4))

    def metadata(self):
        return {"test_fixture": True, "checkpoint": {"test_fixture": True},
                "normalization": {"mean": [.485, .456, .406], "std": [.229, .224, .225]}}


def fixed_config(route):
    source = ("wavelet_synthesis_b_cnn_c_idwt.yaml" if route == "idwt14" else
              "wavelet_hf28_cnn_b28_option_a_direct.yaml" if route == "fgrf28" else
              "wavelet_hf28_cnn_c28_option_a_direct.yaml")
    config = load_config(ROOT / "configs" / source)
    config.update(study_version="fixed_bilinear_hf_seed0_v1",
                  architecture_id=f"fixed_bilinear_{route}", detail_encoder="fixed_bilinear",
                  fixed_hf_reference={"direct28": "cnn_c28_option_a_direct",
                                      "fgrf28": "fgrf_cnn_b28_direct",
                                      "idwt14": "b_cnn_c_idwt"}[route],
                  gate_design=None, ungated_reference_architecture_id=None,
                  gate_bias=0.0 if route == "fgrf28" else -2.0)
    return validate_config(config)


def bands_fixture():
    g = torch.Generator().manual_seed(39)
    return tuple(torch.rand(1, 3, 224, 224, generator=g) * scale + offset
                 for scale, offset in ((.6, .1), (.3, .5), (.2, .2)))


def test_original_image_haar_mapping_padding_and_neutral_ll_are_bitexact():
    image = torch.rand(2, 3, 448, 448, generator=torch.Generator().manual_seed(27))
    valid = torch.ones(2, 448, 448, dtype=torch.bool)
    valid[0, :19] = False
    valid[1, :, -23:] = False
    low, high = canonical_hf_inputs(image, valid)
    reference_low, reference_high = image_band_inputs(image, valid)
    torch.testing.assert_close(low, reference_low, atol=0, rtol=0)
    for actual, expected in zip(high, reference_high):
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    neutral_low, neutral_high = canonical_hf_inputs(image, valid, neutral=True)
    torch.testing.assert_close(neutral_low, reference_low, atol=0, rtol=0)
    for band in neutral_high:
        torch.testing.assert_close(band, torch.full_like(band, .5), atol=0, rtol=0)


def test_variant_rejects_wrong_seed_normalization_grid_and_encoder():
    for grid in (0, 7, 56, True, 28.0):
        with pytest.raises(ValueError):
            FixedBilinearHFEncoder(grid)
    for route in EXPECTED:
        original = fixed_config(route)
        for key, value in (("fixed_hf_reference", "cnn_a28_option_a_direct"),
                           ("normalization_policy", "legacy"),
                           ("detail_encoder", "cnn_c28")):
            changed = deepcopy(original)
            changed[key] = value
            with pytest.raises(ValueError):
                validate_config(changed)
        changed = deepcopy(original)
        changed["training"]["seed"] = 1
        with pytest.raises(ValueError):
            validate_config(changed)


@pytest.mark.parametrize("grid", [14, 28])
def test_fixed_encoder_exact_separate_bilinear_repetition_and_dtype(grid):
    encoder = FixedBilinearHFEncoder(grid)
    assert sum(p.numel() for p in encoder.parameters()) == 0
    bands = bands_fixture()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        outputs = encoder(bands)
    assert len(outputs) == 3
    index = torch.arange(256) % 3
    assert torch.bincount(index).tolist() == [86, 85, 85]
    for source, output in zip(bands, outputs):
        reference = F.interpolate(source, size=(grid, grid), mode="bilinear",
                                  align_corners=False, antialias=True)
        assert output.shape == (1, 256, grid, grid)
        assert output.dtype == torch.float32
        torch.testing.assert_close(output, reference[:, index], atol=0, rtol=0)
    assert len({value.data_ptr() for value in outputs}) == 3


@pytest.mark.parametrize("grid", [14, 28])
def test_one_band_change_is_isolated_and_gradients_remain_input_only(grid):
    encoder = FixedBilinearHFEncoder(grid)
    bands = tuple(x.requires_grad_() for x in bands_fixture())
    outputs = encoder(bands)
    changed = encoder((bands[0] + .137, bands[1], bands[2]))
    assert not torch.equal(outputs[0], changed[0])
    for index in (1, 2):
        torch.testing.assert_close(outputs[index], changed[index], atol=0, rtol=0)
    sum(x.square().mean() for x in outputs).backward()
    for source in bands:
        assert source.grad is not None and torch.isfinite(source.grad).all()
        assert source.grad.abs().sum() > 0


@pytest.mark.parametrize("route", EXPECTED)
def test_fresh_shared_state_counts_rng_and_optimizer_coverage(route):
    config = fixed_config(route)
    before = torch.get_rng_state().clone()
    reference = build_fixed_hf_reference(config, BackboneFixture())
    model = build_segmenter(config, BackboneFixture())
    assert torch.equal(before, torch.get_rng_state())
    common = {key: value for key, value in reference.state_dict().items()
              if not key.startswith("detail_encoder.")}
    current = {key: value for key, value in model.state_dict().items()
               if not key.startswith("detail_encoder.")}
    assert current.keys() == common.keys()
    for key, value in current.items():
        torch.testing.assert_close(value, common[key], atol=0, rtol=0)
    counts = model.component_parameter_counts()
    assert counts["hf_encoder"] == {"total": 0, "trainable": 0}
    assert counts["total"]["trainable"] == EXPECTED[route]
    optimizer = optimizer_for(model, config)
    groups = optimizer.param_groups
    assert "detail_encoder" not in {group["name"] for group in groups}
    registered = [p for group in groups for p in group["params"]]
    assert len(registered) == len({id(p) for p in registered})
    assert {id(p) for p in registered} == {id(p) for p in model.parameters() if p.requires_grad}
    assert not model.backbone.base.requires_grad
    assert model.backbone.adapter.requires_grad
    del model, reference, optimizer, groups, registered, common, current
    gc.collect()


@pytest.mark.parametrize("route", EXPECTED)
def test_single_encoder_forward_four_fusions_and_finite_autograd(route):
    config = fixed_config(route)
    model = build_segmenter(config, BackboneFixture()).train()
    image = torch.rand(1, 3, 448, 448, generator=torch.Generator().manual_seed(29))
    valid = torch.ones(1, 448, 448, dtype=torch.bool)
    valid[:, :17] = False
    encoder_calls, fusion_inputs = [], []
    hooks = [model.detail_encoder.register_forward_hook(lambda _, args, out: encoder_calls.append(out))]
    hooks += [level.register_forward_pre_hook(lambda _, args: fusion_inputs.append(args))
              for level in model.fusion]
    logits = model(image, valid)
    for handle in hooks:
        handle.remove()
    assert logits.shape == (1, 1, 448, 448)
    assert model.backbone.calls == 1 and len(encoder_calls) == 1 and len(fusion_inputs) == 4
    grid = 14 if route == "idwt14" else 28
    for band in encoder_calls[0]:
        assert band.shape == (1, 256, grid, grid)
    for band_index in range(3):
        assert len({id(args[1][band_index]) for args in fusion_inputs}) == 1
    loss = F.binary_cross_entropy_with_logits(logits.float(), (image[:, :1] > .5).float())
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
    assert model.backbone.base.grad is None
    assert model.backbone.adapter.grad.abs().sum() > 0
    if route == "fgrf28":
        for level in model.fusion:
            assert level.residual_gate.weight.grad.abs().sum() > 0
            assert level.hf_projection.weight.grad.abs().sum() > 0
    if route == "idwt14":
        for level in model.fusion:
            assert len(level.coefficient_readouts) == 4
            assert all(layer.weight.grad.abs().sum() > 0 for layer in level.coefficient_readouts)
    assert model.last_dtypes
    del model, logits, loss, encoder_calls, fusion_inputs, hooks
    gc.collect()


@pytest.mark.parametrize("route", EXPECTED)
def test_neutral_intervention_is_raw_hf_zero_not_zero_features_or_ll(route):
    model = build_segmenter(fixed_config(route), BackboneFixture()).eval()
    image = torch.rand(1, 3, 448, 448, generator=torch.Generator().manual_seed(42))
    valid = torch.ones(1, 448, 448, dtype=torch.bool)
    valid[:, :19] = False
    original_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    encoder_inputs, encoder_outputs = [], []
    def capture(_, args, out):
        encoder_inputs.append(tuple(x.clone() for x in args[0]))
        encoder_outputs.append(tuple(x.clone() for x in out))
    hook = model.detail_encoder.register_forward_hook(capture)
    with torch.no_grad():
        normal = model(image, valid)
        low = model.backbone.last_input.clone()
        model.set_hf_intervention("neutral")
        neutral = model(image, valid)
        torch.testing.assert_close(low, model.backbone.last_input, atol=0, rtol=0)
    hook.remove()
    assert any(not torch.equal(x, y) for x, y in zip(encoder_inputs[0], encoder_inputs[1]))
    for value in (*encoder_inputs[1], *encoder_outputs[1]):
        torch.testing.assert_close(value, torch.full_like(value, .5), atol=0, rtol=0)
    assert torch.isfinite(normal).all() and torch.isfinite(neutral).all()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, original_state[key], atol=0, rtol=0)
    model.set_hf_intervention("normal")
    with torch.no_grad():
        restored = model(image, valid)
    torch.testing.assert_close(normal, restored, atol=0, rtol=0)
    model.train()
    with pytest.raises(ValueError):
        model.set_hf_intervention("neutral")
    del model, original_state, normal, neutral, restored
    gc.collect()


def test_format3_save_reload_resume_closes_optimizer_scheduler_rng(tmp_path):
    config = fixed_config("direct28")
    model = build_segmenter(config, BackboneFixture()).train()
    optimizer = optimizer_for(model, config)
    scheduler = scheduler_for(optimizer, config)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    image = torch.rand(1, 3, 448, 448, generator=torch.Generator().manual_seed(73))
    target = (image[:, :1] > .5).float()

    def update(network, opt, schedule):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(network(image), target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.)
        opt.step()
        schedule.step()

    update(model, optimizer, scheduler)
    path = tmp_path / "last.pt"
    save_checkpoint(path, model, config, optimizer, scheduler, scaler, 0, 1, .1,
                    {"train": {"fixture": True}, "validation": {"fixture": True}},
                    presentations=1, epoch_record={"epoch": 0, "step": 1})
    saved = checkpoint_state(path)
    assert saved["epoch"] == 0 and saved["step"] == 1 and saved["image_presentations"] == 1
    update(model, optimizer, scheduler)
    resumed = build_segmenter(config, BackboneFixture()).train()
    read_fixed_checkpoint(None, resumed, config, state=saved)
    opt2 = optimizer_for(resumed, config)
    sch2 = scheduler_for(opt2, config)
    opt2.load_state_dict(saved["optimizer"])
    sch2.load_state_dict(saved["scheduler"])
    restore_rng(saved["rng"])
    update(resumed, opt2, sch2)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, resumed.state_dict()[key], atol=0, rtol=0)
    assert scheduler.state_dict() == sch2.state_dict()
    assert optimizer.state_dict()["param_groups"] == opt2.state_dict()["param_groups"]
    for key, state in optimizer.state_dict()["state"].items():
        for field, value in state.items():
            torch.testing.assert_close(value, opt2.state_dict()["state"][key][field], atol=0, rtol=0)
    wrong = deepcopy(saved)
    wrong["model_metadata"]["architecture_id"] = "fixed_bilinear_fgrf28"
    with pytest.raises(ValueError):
        read_fixed_checkpoint(None, resumed, config, state=wrong)
