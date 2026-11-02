"""Synthetic CPU checks; genuine checkpoint/cache admission is separate."""
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from config import load_config, saved_config, validate_config
from engine import (optimizer_for, read_checkpoint, restore_rng, save_checkpoint,
                    scheduler_for, training_step)
from models.backbone import Backbone
from models.distillation import ResolutionProjection, feature_cosine_loss
from models.segmenter import Segmenter


ROOT = Path(__file__).resolve().parents[1]


def configuration(method="baseline", profile="dinov3", enabled=True):
    return load_config(ROOT / "configs/base.yaml", overrides={
        "method": method, "backbone": profile, "adapter": "lora", "image_channels": 3,
        "feature_layers": [0, 1, 2, 3], "working_size": [448, 448], "backbone_size": [224, 224],
        "fusion_dim": 16, "decoder_dim": 8, "detail_size": None if method == "baseline" else [224, 224],
        "detail_execution": "full" if method == "baseline" else "prefix",
        "detail_level": -1 if method == "baseline" else 1,
        "refinement": {"kind": "none" if method == "baseline" else "concat" if profile == "dinov3" else "local",
                       "width": 8, "heads": 2},
        "lora": {"rank": 2, "alpha": 4, "dropout": 0.1},
        "boundary_aux": {"coefficient": 0.1, "pos_weight": 20., "target_convention": "original_image_domain_v1"},
        "distillation": {"enabled": enabled, "teacher_channels": 32},
        "training": {"epochs": 2, "device": "cpu", "precision": "fp32", "grad_clip": 0}})


def construct(config):
    torch.manual_seed(73)
    return Segmenter(config, Backbone.for_test(config["backbone"], adapter=config["adapter"],
                                               lora=config["lora"], architecture={"patch_size": 16}))


def batch():
    generator = torch.Generator().manual_seed(19)
    valid = torch.ones(1, 448, 448, dtype=torch.bool)
    valid[:, :17] = False
    teacher_valid = torch.nn.functional.avg_pool2d(valid[:, None].float(), 16, 16) == 1
    return dict(image=torch.rand(1, 3, 448, 448, generator=generator),
                mask=(torch.rand(1, 448, 448, generator=generator) > .5).long(), valid=valid,
                teacher_feature=torch.randn(1, 32, 28, 28, generator=generator), teacher_valid=teacher_valid)


def test_geometry_weighted_pool_and_masked_fp32_cosine():
    projection = ResolutionProjection(2, 2)
    with torch.no_grad():
        projection.projection.weight.copy_(torch.eye(2)[:, :, None, None])
        projection.projection.bias.zero_()
    feature = torch.arange(2 * 56 * 56, dtype=torch.float32).reshape(1, 2, 56, 56).requires_grad_()
    valid = torch.ones(1, 448, 448, dtype=torch.bool)
    valid[:, :17] = False
    predicted, admitted = projection(feature, valid)
    assert predicted.shape == (1, 2, 28, 28) and admitted[:, :, :2].sum() == 0
    assert admitted[:, :, 2:].all()
    torch.testing.assert_close(predicted[:, :, 2:], torch.nn.functional.avg_pool2d(feature, 2, 2)[:, :, 2:])
    target = predicted.detach().clone()
    target[:, :, :2] = -1e9  # Geometrically excluded targets have no effect.
    loss = feature_cosine_loss(predicted, target, admitted, admitted.clone())
    assert loss.dtype == torch.float32 and abs(loss.item()) < 1e-6
    feature_cosine_loss(predicted, -target, admitted, admitted).backward()
    assert feature.grad is not None and bool(torch.isfinite(feature.grad).all())
    with pytest.raises(ValueError, match="geometry"):
        feature_cosine_loss(predicted, target, admitted, torch.ones_like(admitted))
    with pytest.raises(ValueError, match="detached"):
        feature_cosine_loss(predicted, target.requires_grad_(), admitted, admitted)
    with pytest.raises(ValueError, match="No fully"):
        feature_cosine_loss(predicted, target.detach(), torch.zeros_like(admitted), torch.zeros_like(admitted))


@pytest.mark.parametrize("profile", ["dinov3", "meddinov3"])
@pytest.mark.parametrize("method", ["baseline", "rgb_detail", "wavelet"])
def test_shared_initialization_rng_inference_skip_and_intended_updates(profile, method):
    off_config, on_config = configuration(method, profile, False), configuration(method, profile)
    off = construct(off_config)
    after_off = torch.get_rng_state().clone()
    on = construct(on_config)
    assert torch.equal(torch.get_rng_state(), after_off)
    assert off.distillation_head is None
    for name, value in off.state_dict().items():
        assert torch.equal(value, on.state_dict()[name])
    inputs = batch()
    off.eval(), on.eval()
    calls = []
    on.distillation_head.register_forward_hook(lambda *args: calls.append(True))
    with torch.no_grad():
        torch.testing.assert_close(off(inputs["image"], inputs["valid"]),
                                   on(inputs["image"], inputs["valid"]), rtol=0, atol=0)
    assert calls == []
    with pytest.raises(ValueError, match="training-only"):
        on(inputs["image"], inputs["valid"], return_distillation=True)
    on.train()
    optimizer = optimizer_for(on, on_config)
    group = next(g for g in optimizer.param_groups if g["name"] == "decoder")
    assert all(any(parameter is p for p in group["params"]) for parameter in on.distillation_head.parameters())
    initial = {name: p.detach().clone() for name, p in on.named_parameters()}
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    for _ in range(3):
        loss, count = training_step(on, inputs, on_config, torch.device("cpu"), optimizer, scaler)
        assert torch.isfinite(torch.tensor(loss)) and loss > 0 and count == 1
    assert len(calls) == 3
    for prefix in ("distillation_head.", "decoder.classifier.", "decoder.boundary_head."):
        assert any(name.startswith(prefix) and p.grad is not None and bool(p.grad.abs().sum())
                   and not torch.equal(initial[name], p) for name, p in on.named_parameters())
    assert any("lora_A" in name and p.grad is not None and bool(p.grad.abs().sum())
               and not torch.equal(initial[name], p) for name, p in on.named_parameters())
    if method != "baseline":
        for prefix in ("detail_encoder.", "fusion."):
            assert any(name.startswith(prefix) and p.grad is not None and bool(p.grad.abs().sum())
                       and not torch.equal(initial[name], p) for name, p in on.named_parameters())
    assert all(torch.equal(initial[name], p) for name, p in on.named_parameters()
               if name.startswith("backbone.") and "lora_" not in name)
    assert not any("teacher" in name for name, _ in on.named_parameters())


def test_strict_auxiliary_checkpoint_and_next_update_resume(tmp_path):
    config = configuration("wavelet")
    model = construct(config).train()
    optimizer = optimizer_for(model, config)
    scheduler = scheduler_for(optimizer, config)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    inputs = batch()
    training_step(model, inputs, config, torch.device("cpu"), optimizer, scaler)
    scheduler.step()
    path = tmp_path / "last.pt"
    save_checkpoint(path, model, config, optimizer, scheduler, scaler, 0, 1, .5, {})
    expected_loss, _ = training_step(model, inputs, config, torch.device("cpu"), optimizer, scaler)
    scheduler.step()
    expected_rng = torch.get_rng_state().clone()
    expected = deepcopy(model.state_dict())
    restored = construct(saved_config(config)).train()
    state = read_checkpoint(path, restored, config)
    restored_optimizer = optimizer_for(restored, config)
    restored_scheduler = scheduler_for(restored_optimizer, config)
    restored_optimizer.load_state_dict(state["optimizer"])
    restored_scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"])
    actual_loss, _ = training_step(restored, inputs, config, torch.device("cpu"), restored_optimizer, scaler)
    restored_scheduler.step()
    assert actual_loss == expected_loss and torch.equal(torch.get_rng_state(), expected_rng)
    assert restored_scheduler.state_dict() == scheduler.state_dict()
    for name, value in expected.items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match="Distillation head"):
        read_checkpoint(path, construct(configuration("wavelet", enabled=False)))


def test_legacy_defaults_and_rejected_chassis():
    config = configuration(enabled=False)
    legacy = deepcopy(config)
    del legacy["distillation"]
    assert saved_config(legacy)["distillation"] == config["distillation"] | {"teacher_channels": 768}
    for field, value in (("decoder_grid_policy", "working_relative"), ("backbone_size", [448, 448])):
        changed = configuration()
        changed[field] = value
        with pytest.raises(ValueError, match="decoder56"):
            validate_config(changed)
