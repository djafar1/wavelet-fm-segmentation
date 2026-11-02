"""Late detail refinement preserves the real semantic path and native decoder stage."""
from copy import deepcopy
from pathlib import Path
import json

import pytest
import torch
import torch.nn.functional as F

from config import load_config, saved_config
from data import prepare_sample, restore_logits
from engine import optimizer_for
from models.backbone import Backbone
from models.dwt import haar_dwt
from models.segmenter import Segmenter


ROOT = Path(__file__).resolve().parents[1]


def configuration(profile="dinov3", adapter="none", full_rgb=False):
    return load_config(ROOT / "configs/base.yaml", overrides={
        "backbone": profile, "adapter": adapter, "image_channels": 3,
        "working_size": [64, 128], "backbone_size": [64, 128] if full_rgb else [32, 64],
        "feature_layers": [0, 1, 2, 3], "fusion_dim": 16, "decoder_dim": 8,
        "lora": {"rank": 2, "alpha": 4, "dropout": 0.0},
    })


def construct(config):
    backbone = Backbone.for_test(config["backbone"], adapter=config["adapter"],
                                 lora=config["lora"], architecture={"patch_size": 16})
    return Segmenter(config, backbone)


@pytest.mark.parametrize("profile", ["dinov3", "meddinov3"])
@pytest.mark.parametrize("adapter", ["none", "lora"])
@pytest.mark.parametrize("route", ["wavelet224", "wavelet448", "rgb224", "rgb448"])
def test_zero_refinement_recovers_copied_baseline_and_native_stage(profile, adapter, route):
    torch.set_num_threads(2)
    torch.manual_seed(83)
    full = route == "wavelet448"
    base_config = configuration(profile, adapter, full)
    if route == "wavelet224":
        base_config["method"] = "ll_only"
    config = deepcopy(base_config)
    config.update(method="wavelet" if route.startswith("wavelet") else "rgb_detail",
                  wavelet_lf="rgb" if full else "ll", detail_execution="prefix", detail_level=1,
                  detail_size=[64, 128] if route == "rgb448" else [32, 64])
    config["refinement"]["kind"] = "local"
    refined, baseline = construct(config).eval(), construct(base_config).eval()
    for name in ("backbone", "lf_projection", "decoder"):
        getattr(baseline, name).load_state_dict(getattr(refined, name).state_dict(), strict=True)
    image = torch.rand(2, 3, 64, 128)
    valid = torch.ones(2, 64, 128, dtype=torch.bool)
    valid[:, :8] = False
    with torch.no_grad():
        actual, expected = refined(image, valid), baseline(image, valid)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert refined.last_grids["refinement_grid"] == [8, 16]
    assert refined.last_grids["refinement_index"] == (1 if full else 0)
    assert refined.last_grids["detail_feature"] == ([16, 32] if route == "rgb448" else [8, 16])
    assert refined.metadata()["detail"]["execution"] == "prefix"
    assert "layer2" not in dict(refined.detail_encoder.encoder.named_children())
    reloaded = construct(saved_config(config)).eval()
    reloaded.load_state_dict(refined.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(reloaded(image, valid), actual, rtol=0, atol=0)


def test_refiner_optimizer_covers_output_then_upstream_and_preserves_frozen_base():
    torch.set_num_threads(2)
    config = configuration()
    config.update(method="wavelet", detail_execution="prefix", detail_level=1, detail_size=[32, 64])
    config["refinement"]["kind"] = "local"
    model = construct(config).train()
    frozen = {name: value.detach().clone() for name, value in model.backbone.named_parameters()}
    optimizer = optimizer_for(model, config)
    image = torch.rand(2, 3, 64, 128)
    target = torch.randn(2, 1, 64, 128)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        F.mse_loss(model(image), target).backward()
        if step == 0:
            assert model.fusion.output_projection.weight.grad.abs().sum() > 0
        else:
            assert any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in model.detail_encoder.parameters())
            assert model.fusion.gate.weight.grad.abs().sum() > 0
        optimizer.step()
    for name, value in model.backbone.named_parameters():
        torch.testing.assert_close(value, frozen[name], rtol=0, atol=0)
    assert not model.backbone.encoder.training


def test_current_preprocessing_ll_equality_and_native_restoration():
    torch.set_num_threads(2)
    image = torch.randint(0, 256, (3, 47, 83)).float() / 255
    sample = prepare_sample(image, torch.zeros(47, 83, dtype=torch.long), [448, 448])
    canvas = sample["image"] * sample["valid"][None]
    ll, *_ = haar_dwt(canvas[None])
    ordinary = F.interpolate(canvas[None], size=(224, 224), mode="bilinear", align_corners=False)
    torch.testing.assert_close(ll / 2, ordinary, rtol=1e-6, atol=1e-7)
    restored = restore_logits(torch.zeros(1, 448, 448), sample["geometry"])
    assert restored.shape == (1, 47, 83)


@pytest.mark.parametrize("override", [
    {"detail_execution": "fake"}, {"detail_execution": "prefix", "detail_level": -1},
    {"wavelet_lf": "rgb"}, {"refinement": {"kind": "unknown"}},
    {"refinement": {"kind": "local"}}, {"refinement": {"width": 3}},
    {"refinement": {"gain": -1}}, {"refinement": {"gated": 1}},
])
def test_unknown_or_inapplicable_refinement_settings_fail(override):
    with pytest.raises(ValueError):
        load_config(ROOT / "configs/base.yaml", overrides=override)


def test_old_saved_settings_keep_legacy_execution():
    config = configuration()
    for key in ("refinement", "detail_execution", "wavelet_lf"):
        config.pop(key)
    restored = saved_config(config)
    assert restored["refinement"]["kind"] == "none"
    assert restored["detail_execution"] == "full" and restored["wavelet_lf"] == "ll"


def test_refinement_cli_validates_without_weights(capsys):
    from run import main
    assert main(["validate", "--config", str(ROOT / "configs/refinement.yaml"),
                 "--refinement", "hf_query", "--refinement-gain", "0.5", "--wavelet-lf", "rgb"]) == 0
    config = json.loads(capsys.readouterr().out)
    assert config["refinement"]["kind"] == "hf_query" and config["refinement"]["gain"] == 0.5
    assert config["detail_execution"] == "prefix" and config["wavelet_lf"] == "rgb"
