"""Offline synthetic tests use actual initialized upstream/timm model code."""

import gc
import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from config import load_config
from data import prepare_sample, restore_logits
from models.backbone import Backbone
from models.detail_encoder import DETAIL_ENCODERS, DetailEncoder
from models.dwt import haar_dwt
from models.fusion import FeatureFusion, spatial_valid
from models.segmenter import Segmenter


@pytest.fixture(autouse=True)
def cpu_budget():
    torch.set_num_threads(2)
    torch.manual_seed(11)


def model_config(method="baseline", detail="resnet18", adapter="none", kind="binary"):
    return {"method": method, "backbone": "dinov3", "adapter": adapter,
            "working_size": [128, 128], "backbone_size": [32, 32], "image_channels": 1,
            "detail_encoder": detail, "detail_size": [64, 64], "detail_level": -1,
            "fusion": "gated_cross_attention", "fusion_dim": 16, "decoder_dim": 8,
            "attention_heads": 4, "max_hf_grid": [3, 3],
            "task": {"kind": kind, "num_classes": 1 if kind == "binary" else 3},
            "lora": {"rank": 2, "alpha": 4, "dropout": 0.0}}


@pytest.mark.parametrize("name,channels", [(name, 9 if "tiny" in name else 3) for name in DETAIL_ENCODERS])
def test_advertised_real_detail_variants_spatial_metadata(name, channels):
    encoder = DetailEncoder(name, channels).eval()
    with torch.no_grad():
        features = encoder(torch.randn(1, channels, 32, 64))
    assert len(features) == len(encoder.out_channels)
    for output, width, reduction in zip(features, encoder.out_channels, encoder.reductions):
        assert output.shape == (1, width, 32 // reduction, 64 // reduction)
    assert encoder.metadata()["pretrained"] is False


@pytest.mark.parametrize("name,channels", [("resnet18", 3), ("tiny_vit_5m_224", 9)])
def test_default_real_detail_families_backward_signed_channels(name, channels):
    encoder = DetailEncoder(name, channels).train()
    image = torch.randn(2, channels, 64, 96, requires_grad=True)
    features = encoder(image)
    features[-1].square().mean().backward()
    assert image.grad is not None and image.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.parameters())
    assert image.min() < 0


def test_native_detail_batchnorm_resolution_requirement_is_explicit():
    encoder = DetailEncoder("resnet18", 3).train()
    with pytest.raises(ValueError, match="BatchNorm"):
        encoder(torch.randn(1, 3, 32, 32))


@pytest.mark.parametrize("kind", ["add", "concat", "gated_cross_attention"])
def test_fusion_unequal_grids_masks_and_gradients(kind):
    fusion = FeatureFusion(kind, 5, 7, width=12, heads=3, max_hf_grid=(3, 4))
    lf, hf = torch.randn(2, 5, 3, 5, requires_grad=True), torch.randn(2, 7, 7, 9, requires_grad=True)
    valid_lf = torch.ones(2, 3, 5, dtype=torch.bool)
    valid_hf = torch.ones(2, 7, 9, dtype=torch.bool)
    valid_lf[:, 0, 0], valid_hf[:, :2, :3] = False, False
    output = fusion(lf, hf, valid_lf, valid_hf)
    assert output.shape == (2, 12, 3, 5) and torch.isfinite(output).all()
    assert torch.count_nonzero(output[:, :, 0, 0]) == 0
    changed_lf, changed_hf = lf.detach().clone(), hf.detach().clone()
    changed_lf[:, :, 0, 0] = 10000
    changed_hf[:, :, :2, :3] = -10000
    torch.testing.assert_close(fusion(changed_lf, changed_hf, valid_lf, valid_hf), output)
    output.square().mean().backward()
    assert lf.grad.abs().sum() > 0 and hf.grad.abs().sum() > 0
    for projection in (fusion.lf_projection, fusion.hf_projection):
        assert projection.weight.grad.abs().sum() > 0
    if kind == "gated_cross_attention":
        torch.testing.assert_close(fusion.gate.bias.detach(), torch.full((12,), -2.))
        assert fusion.gate.weight.grad.abs().sum() > 0
        assert fusion.gate.bias.grad.abs().sum() > 0
        assert fusion.attention.out_proj.weight.grad.abs().sum() > 0
        assert fusion.last_token_grids == {"lf": [3, 5], "hf": [3, 4]}


def test_attention_all_invalid_keys_and_queries_are_finite():
    fusion = FeatureFusion("gated_cross_attention", 5, 7, 12, 3)
    lf, hf = torch.randn(2, 5, 3, 5, requires_grad=True), torch.randn(2, 7, 4, 6, requires_grad=True)
    valid_lf = torch.ones(2, 3, 5, dtype=torch.bool)
    valid_lf[1] = False
    valid_hf = torch.zeros(2, 4, 6, dtype=torch.bool)
    output = fusion(lf, hf, valid_lf, valid_hf)
    expected = fusion.lf_projection(lf * valid_lf[:, None]) * valid_lf[:, None]
    torch.testing.assert_close(output, expected)
    output.square().mean().backward()
    assert torch.isfinite(lf.grad).all() and torch.isfinite(hf.grad).all()
    assert torch.count_nonzero(output[1]) == 0


@pytest.mark.parametrize("method,detail,profile,adapter,kind", [
    ("baseline", "resnet18", "dinov3", "none", "binary"),
    ("baseline", "resnet18", "meddinov3", "lora", "multiclass"),
    ("wavelet", "resnet18", "dinov3", "none", "multiclass"),
    ("wavelet", "tiny_vit_5m_224", "meddinov3", "none", "binary"),
    ("wavelet", "resnet18", "dinov3", "lora", "binary"),
    ("rgb_detail", "resnet18", "meddinov3", "none", "binary"),
    ("ll_only", "resnet18", "dinov3", "none", "binary"),
])
def test_production_routes_actual_tiny_backbone(method, detail, profile, adapter, kind):
    config = model_config(method, detail, adapter, kind)
    config["backbone"] = profile
    backbone = Backbone.for_test(profile=profile, adapter=adapter, lora=config["lora"])
    model = Segmenter(config, backbone=backbone).train()
    assert not backbone.encoder.training
    base_before = {name: p.detach().clone() for name, p in backbone.named_parameters() if not p.requires_grad}
    image = torch.rand(2, 1, 128, 128)
    valid = torch.ones(2, 128, 128, dtype=torch.bool)
    valid[:, :10] = False
    output = model(image, valid)
    assert output.shape == (2, config["task"]["num_classes"], 128, 128)
    assert torch.isfinite(output).all()
    target = torch.randint(0, 2 if kind == "binary" else 3, (2, 128, 128))
    loss = (F.binary_cross_entropy_with_logits(output[:, 0], target.float(), reduction="none")
            if kind == "binary" else F.cross_entropy(output, target, reduction="none"))
    loss[valid].mean().backward()
    assert model.decoder.classifier.weight.grad.abs().sum() > 0
    lf_projection = model.lf_projection if model.fusion is None else model.fusion.lf_projection
    assert lf_projection.weight.grad.abs().sum() > 0
    if model.detail_encoder is not None:
        assert model.detail_encoder.training
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.detail_encoder.parameters())
        assert model.fusion.hf_projection.weight.grad.abs().sum() > 0
    if adapter == "lora":
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in backbone.parameters() if p.requires_grad)
    else:
        assert all(p.grad is None for p in backbone.parameters())
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    optimizer.step()
    for name, parameter in backbone.named_parameters():
        if name in base_before:
            assert torch.equal(parameter, base_before[name])
    counts = model.parameter_counts()
    assert counts["total"]["total"] == sum(p.numel() for p in model.parameters())
    assert counts["total"]["trainable"] == sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert model.metadata()["grids"]["foundation"] == [[4, 4]] * 4


@pytest.mark.parametrize("channels", [1, 3])
def test_actual_channel_dwt_before_grayscale_repeat_and_profile_preprocessing(channels):
    config = model_config("wavelet")
    config["image_channels"] = channels
    config["preprocessing"] = {"mean": [0, 0, 0], "std": [1, 1, 1]}
    model = Segmenter(config, backbone=Backbone.for_test()).eval()
    image = torch.linspace(0, 1, channels * 128 * 128).reshape(1, channels, 128, 128)
    captured = {}
    low_hook = model.backbone.register_forward_pre_hook(lambda module, args: captured.update(low=args[0].detach()))
    high_hook = model.detail_encoder.register_forward_pre_hook(lambda module, args: captured.update(high=args[0].detach()))
    with torch.no_grad():
        model(image)
    low_hook.remove()
    high_hook.remove()
    expected_low = F.interpolate(F.avg_pool2d(image, 2), (32, 32), mode="bilinear", align_corners=False)
    if channels == 1:
        expected_low = expected_low.repeat(1, 3, 1, 1)
    torch.testing.assert_close(captured["low"], expected_low)
    assert captured["high"].shape == (1, 3 * channels, 64, 64)
    assert captured["high"].min() < 0
    med = Segmenter(model_config(), backbone=Backbone.for_test(profile="meddinov3"))
    assert med.image_mean.count_nonzero() == 0 and torch.equal(med.image_std, torch.ones_like(med.image_std))


def test_rgb_control_keeps_default_full_canvas_and_bypasses_haar(monkeypatch):
    config = model_config("rgb_detail")
    config["detail_size"] = None
    model = Segmenter(config, backbone=Backbone.for_test()).eval()
    def forbidden_dwt(image):
        raise AssertionError("RGB control called Haar")
    monkeypatch.setattr("models.segmenter.haar_dwt", forbidden_dwt)
    captured = {}
    hook = model.detail_encoder.register_forward_pre_hook(lambda module, args: captured.update(high=args[0].detach()))
    image = torch.rand(1, 1, 128, 128)
    with torch.no_grad():
        model(image)
    hook.remove()
    torch.testing.assert_close(captured["high"], image)
    assert model.metadata()["grids"]["detail_input"] == [128, 128]


@pytest.mark.parametrize("preprocessing", [{"mean": None, "std": [1, 1, 1]},
                                            {"mean": [float("nan"), 0, 0], "std": [1, 1, 1]},
                                            {"mean": [0, 0, 0], "std": [0, 1, 1]}])
def test_invalid_normalization_rejected(preprocessing):
    config = model_config()
    config["preprocessing"] = preprocessing
    with pytest.raises(ValueError, match="preprocessing"):
        Segmenter(config, backbone=Backbone.for_test())


def test_same_decoder_across_routes_and_invalid_geometry():
    baseline = Segmenter(model_config(), backbone=Backbone.for_test())
    wavelet = Segmenter(model_config("wavelet"), backbone=Backbone.for_test())
    assert {k: v.shape for k, v in baseline.decoder.state_dict().items()} == {
        k: v.shape for k, v in wavelet.decoder.state_dict().items()}
    invalid = model_config()
    invalid["backbone_size"] = [33, 32]
    with pytest.raises(ValueError, match="patch size"):
        Segmenter(invalid, backbone=Backbone.for_test())
    invalid = model_config("wavelet")
    invalid["detail_size"] = [63, 64]
    with pytest.raises(ValueError, match="multiple of 32"):
        Segmenter(invalid, backbone=Backbone.for_test())


@pytest.mark.parametrize("method", ["baseline", "wavelet", "rgb_detail"])
@pytest.mark.parametrize("placement,index", [("coarse", 3), ("fine", 0)])
def test_feature_placement_uses_common_decoder_contract(method, placement, index):
    config = model_config(method)
    config.update(fusion_placement=placement, working_size=[64, 128], backbone_size=[32, 48],
                  detail_size=None if method == "baseline" else [32, 64], detail_level=2,
                  hf_gain=2.0, gate_bias=0.0)
    model = Segmenter(config, backbone=Backbone.for_test()).eval()
    inputs = []
    refinement_grids = []
    hooks = [model.decoder.register_forward_pre_hook(
        lambda module, args: inputs.append([list(x.shape[1:]) for x in args[0]]))]
    for refinement in model.decoder.refinements:
        hooks.append(refinement.register_forward_pre_hook(
            lambda module, args: refinement_grids.append(list(args[0].shape[-2:]))))
    try:
        with torch.no_grad():
            logits = model(torch.rand(1, 1, 64, 128))
    finally:
        for hook in hooks:
            hook.remove()
    assert logits.shape == (1, 1, 64, 128)
    expected_channels = list(model.backbone.out_channels)
    expected_channels[index] = config["fusion_dim"]
    assert inputs == [[[channels, 4, 6] for channels in expected_channels]]
    metadata = model.metadata()
    assert metadata["projection_feature_index"] == index
    assert metadata["fusion_placement"] == placement
    assert metadata["grids"]["decoder_inputs"] == inputs[0]
    assert metadata["grids"]["decoder_pyramid"] == [[16, 24], [8, 12], [4, 6], [2, 3]]
    assert refinement_grids == list(reversed(metadata["grids"]["decoder_pyramid"]))
    if model.fusion is not None:
        assert metadata["fusion_feature_index"] == index
        assert metadata["hf_gain"] == 2.0 and metadata["gate_bias_initial"] == 0.0
        assert metadata["grids"]["detail_feature"] == [4, 8]
        assert metadata["grids"]["detail_hierarchy"][2] == [128, 4, 8]
        assert model.fusion.last_token_grids == {"lf": [4, 6], "hf": [3, 3]}


@pytest.mark.parametrize("method", ["baseline", "wavelet", "rgb_detail"])
def test_legacy_segmenter_defaults_strict_state_and_prediction_round_trip(method):
    legacy_config = model_config(method)
    old = Segmenter(legacy_config, backbone=Backbone.for_test()).eval()
    explicit_config = dict(legacy_config, fusion_placement="coarse", hf_gain=1.0, gate_bias=-2.0)
    restored = Segmenter(explicit_config, backbone=Backbone.for_test()).eval()
    restored.load_state_dict(old.state_dict(), strict=True)
    with torch.no_grad():
        image = torch.rand(1, 1, 128, 128)
        torch.testing.assert_close(restored(image), old(image), atol=0, rtol=0)
    assert old.state_dict().keys() == restored.state_dict().keys()


def test_unknown_feature_placement_is_rejected():
    with pytest.raises(ValueError, match="fusion_placement"):
        Segmenter(dict(model_config(), fusion_placement="middle"), backbone=Backbone.for_test())


@pytest.mark.parametrize("detail,level", [("resnet18", 2), ("tiny_vit_5m_224", 1)])
def test_fine_earlier_detail_lora_updates_keep_base_frozen(detail, level):
    config = dict(model_config("wavelet", detail, "lora"), fusion_placement="fine",
                  detail_level=level, hf_gain=2.0, gate_bias=0.0)
    backbone = Backbone.for_test(adapter="lora", lora=config["lora"])
    model = Segmenter(config, backbone=backbone).train()
    assert not backbone.encoder.training and model.detail_encoder.training
    before = {name: parameter.detach().clone() for name, parameter in backbone.named_parameters()}
    image = torch.rand(2, 1, 128, 128)
    valid = torch.ones(2, 128, 128, dtype=torch.bool)
    valid[:, :16] = False
    logits = model(image, valid)
    target = torch.rand_like(logits)
    F.binary_cross_entropy_with_logits(logits, target, reduction="none")[:, 0][valid].mean().backward()
    for parameter in (model.fusion.hf_projection.weight, model.fusion.lf_projection.weight,
                      model.fusion.gate.weight, model.fusion.gate.bias,
                      model.decoder.classifier.weight):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for parameter in model.detail_encoder.parameters())
    optimizer = torch.optim.SGD([parameter for parameter in model.parameters() if parameter.requires_grad], lr=0.01)
    optimizer.step()
    for name, parameter in backbone.named_parameters():
        if not parameter.requires_grad:
            assert parameter.grad is None and torch.equal(parameter, before[name])
    # LoRA A can have zero gradient on the first step while zero-initialized B updates.
    assert any(not torch.equal(parameter, before[name]) for name, parameter in backbone.named_parameters()
               if parameter.requires_grad)


@pytest.mark.parametrize("detail", ["resnet18", "tiny_vit_5m_224"])
@pytest.mark.parametrize("placement", ["coarse", "fine"])
def test_rectangular_padded_routes_ignore_invalid_pixels_and_restore_geometry(detail, placement):
    config = model_config("wavelet", detail)
    config.update(working_size=[64, 128], backbone_size=[32, 48], detail_size=[32, 64],
                  fusion_placement=placement)
    model = Segmenter(config, backbone=Backbone.for_test()).eval()
    original = torch.rand(1, 13, 101)
    sample = prepare_sample(original, None, config["working_size"])
    image, valid = sample["image"][None], sample["valid"][None]
    altered = image.masked_fill(~valid[:, None], 10000)
    fusion_output = []
    hook = model.fusion.register_forward_hook(
        lambda module, inputs, output: fusion_output.append(output.detach()))
    try:
        with torch.no_grad():
            logits = model(image, valid)
            changed = model(altered, valid)
    finally:
        hook.remove()
    torch.testing.assert_close(changed, logits, rtol=0, atol=0)
    assert logits.shape == (1, 1, 64, 128) and torch.isfinite(logits).all()
    assert model.metadata()["grids"]["foundation"] == [[4, 6]] * 4
    assert model.fusion.last_token_grids == {"lf": [4, 6], "hf": [1, 2]}
    query_valid = spatial_valid(valid, (4, 6), 1, image.device)
    assert query_valid.any() and not query_valid.all()
    assert all(torch.count_nonzero(value * ~query_valid[:, None]) == 0 for value in fusion_output)
    restored = restore_logits(logits[0], sample["geometry"])
    assert restored.shape == original.shape and torch.isfinite(restored).all()


@pytest.mark.default_size
@pytest.mark.parametrize("profile", ["dinov3", "meddinov3"])
def test_default_size_initialized_vit_b_and_default_detail_routes(profile, tmp_path):
    if os.environ.get("RUN_DEFAULT_SIZE_CHECKS") != "1":
        pytest.skip("Full initialized ViT-B default-size checks require RUN_DEFAULT_SIZE_CHECKS=1; no weights downloaded")
    full_architecture = {"img_size": 224, "patch_size": 16, "embed_dim": 768,
                         "depth": 12, "num_heads": 12, "ffn_ratio": 4.0}
    backbone = Backbone.for_test(profile, feature_layers=(2, 5, 8, 11), architecture=full_architecture)
    assert backbone.metadata()["test_fixture"] and backbone.patch_size == 16
    assert backbone.out_channels == [768] * 4
    original = torch.rand(1, 301, 509)
    sample = prepare_sample(original, torch.zeros((301, 509), dtype=torch.long), (448, 448))
    image, valid = sample["image"][None], sample["valid"][None]
    assert image.shape == (1, 1, 448, 448) and valid.any() and not valid.all()
    ll, lh, hl, hh = haar_dwt(image)
    records = []
    for name in ("resnet18", "tiny_vit_5m_224"):
        config = load_config(Path(__file__).resolve().parents[1] / "configs/base.yaml", overrides={
            "method": "wavelet", "backbone": profile, "adapter": "none", "detail_encoder": name})
        assert config["working_size"] == [448, 448] and config["backbone_size"] == [224, 224]
        assert config["fusion_dim"] == 256 and config["decoder_dim"] == 128 and config["attention_heads"] == 4
        assert config["feature_layers"] == [2, 5, 8, 11] and config["detail_size"] is None
        model = Segmenter(config, backbone=backbone).eval()
        captured = {}
        def capture_foundation(module, inputs, output):
            captured["foundation_input"] = list(inputs[0].shape)
            captured["selected_layers"] = [list(value.shape) for value in output]
        def capture_detail(module, inputs, output):
            captured["detail_input"] = list(inputs[0].shape)
            captured["detail_layers"] = [list(value.shape) for value in output]
        def capture_decoder(module, inputs):
            captured["decoder_inputs"] = [list(value.shape) for value in inputs[0]]
        def capture_fusion(module, inputs, output):
            low, high = inputs
            low_valid = spatial_valid(valid, tuple(low.shape[-2:]), 1, low.device)
            high_valid = spatial_valid(valid, tuple(high.shape[-2:]), 1, high.device)
            captured["fusion_input"] = {"lf": list(low.shape), "hf": list(high.shape)}
            captured["valid_lf_tokens"] = int(low_valid.sum())
            captured["valid_hf_tokens"] = int(high_valid.sum())
            assert torch.count_nonzero(output * (~low_valid[:, None])) == 0
        hooks = [model.backbone.register_forward_hook(capture_foundation),
                 model.detail_encoder.register_forward_hook(capture_detail),
                 model.decoder.register_forward_pre_hook(capture_decoder),
                 model.fusion.register_forward_hook(capture_fusion)]
        try:
            with torch.no_grad():
                output = model(image, valid)
                restored = restore_logits(output[0], sample["geometry"])
            assert captured["foundation_input"] == [1, 3, 224, 224]
            assert captured["selected_layers"] == [[1, 768, 14, 14]] * 4
            assert captured["detail_input"] == [1, 3, 224, 224]
            assert captured["decoder_inputs"] == [[1, 768, 14, 14]] * 3 + [[1, 256, 14, 14]]
            assert model.fusion.last_token_grids == {"lf": [14, 14], "hf": [7, 7]}
            assert 0 < captured["valid_lf_tokens"] < 196
            assert 0 < captured["valid_hf_tokens"] < 49
            assert output.shape == (1, 1, 448, 448) and torch.isfinite(output).all()
            assert restored.shape == (1, 301, 509) and torch.isfinite(restored).all()
            records.append({"profile": profile, "detail_encoder": name,
                            "initialized_test_fixture": True, "pretrained": False, "forward_only": True,
                            "original": list(original.shape), "working": list(image.shape),
                            "geometry": sample["geometry"], "ll": list(ll.shape),
                            "lh_hl_hh": [list(x.shape) for x in (lh, hl, hh)],
                            "hf_concatenated": [1, 3, 224, 224], "lf_intensity": "LL/2",
                            "lf_resize": {"mode": "bilinear", "align_corners": False, "antialias": False},
                            "feature_layers": [2, 5, 8, 11], **captured,
                            "hf_feature_level": model.detail_level,
                            "attention_token_grids": model.fusion.last_token_grids,
                            "attention_tokens": {"lf": 196, "hf": 49},
                            "output": list(output.shape), "restored_output": list(restored.shape),
                            "parameters": model.parameter_counts(), "model_metadata": model.metadata()})
        finally:
            for hook in hooks:
                hook.remove()
        del model, output, restored
        gc.collect()
    destination = Path(os.environ.get("DEFAULT_SIZE_EVIDENCE_DIR", tmp_path)).resolve()
    source_root = Path(__file__).resolve().parents[1]
    if destination == source_root or source_root in destination.parents:
        raise ValueError("Default-size evidence must remain outside the research repository")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f"default-size-{profile}.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
