"""Random-initialized upstream API and documented checkpoint-layout tests."""

import os
import copy

import pytest
import torch

from models.backbone import Backbone, checkpoint_state
from third_party.dinov3.models.vision_transformer import DinoVisionTransformer


@pytest.mark.parametrize("profile", ["dinov3", "meddinov3"])
def test_actual_upstream_spatial_features_and_prefix_tokens(profile, monkeypatch):
    def forbidden_download(*args, **kwargs):
        raise AssertionError("Unexpected network weight download")

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", forbidden_download)
    backbone = Backbone.for_test(profile)
    assert isinstance(backbone.encoder, DinoVisionTransformer)
    images = torch.randn(2, 3, 32, 48, requires_grad=True)
    outputs = backbone(images)
    assert len(outputs) == 4
    assert all(feature.shape == (2, 32, 4, 6) for feature in outputs)
    assert all(torch.isfinite(feature).all() and not feature.requires_grad for feature in outputs)
    with torch.no_grad():
        tokens = backbone.encoder.get_intermediate_layers(
            images, n=(0, 1, 2, 3), return_class_token=True, return_extra_tokens=True,
        )
    for feature, (patches, cls, storage) in zip(outputs, tokens):
        assert patches.shape == (2, 24, 32)
        assert cls.shape == (2, 32) and storage.shape == (2, 4, 32)
        torch.testing.assert_close(feature.flatten(2).transpose(1, 2), patches)
    head = torch.nn.Conv2d(32, 1, 1)
    head(outputs[-1]).square().mean().backward()
    assert head.weight.grad is not None and images.grad is None
    backbone.train()
    assert backbone.training and not backbone.encoder.training
    assert not any(p.requires_grad for p in backbone.encoder.parameters())


@pytest.mark.parametrize("profile", ["dinov3", "meddinov3"])
def test_strict_checkpoint_roundtrip(profile, tmp_path):
    original = Backbone.for_test(profile)
    state = original.encoder.state_dict()
    checkpoint = state if profile == "dinov3" else {
        "teacher": {**{f"backbone.{key}": value for key, value in state.items()},
                    "dino_head.weight": torch.randn(3), "ibot_head.weight": torch.randn(3)},
    }
    path = tmp_path / "synthetic.pt"
    torch.save(checkpoint, path)
    restored = Backbone.for_test(profile, checkpoint=path)
    images = torch.randn(1, 3, 32, 32)
    for expected, actual in zip(original(images), restored(images)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert restored.metadata()["checkpoint"]["sha256"]
    assert restored.metadata()["test_fixture"] is True


def test_missing_checkpoint_and_incompatible_state_fail(tmp_path):
    with pytest.raises(ValueError, match="local pretrained"):
        Backbone(checkpoint=None)
    with pytest.raises(FileNotFoundError, match="Required local"):
        Backbone(checkpoint=tmp_path / "absent.pt")
    with pytest.raises(ValueError, match="divisible"):
        Backbone.for_test()(torch.randn(1, 3, 33, 32))
    path = tmp_path / "bad.pt"
    state = Backbone.for_test().encoder.state_dict()
    state.pop("cls_token")
    torch.save(state, path)
    with pytest.raises(ValueError, match="missing=.*cls_token"):
        Backbone.for_test(checkpoint=path)
    state = Backbone.for_test().encoder.state_dict()
    state["cls_token"] = torch.randn(1, 1, 8)
    torch.save(state, path)
    with pytest.raises(ValueError, match="checkpoint shapes"):
        Backbone.for_test(checkpoint=path)
    state = Backbone.for_test().encoder.state_dict()
    state["cls_token"].fill_(float("nan"))
    torch.save(state, path)
    with pytest.raises(ValueError, match="Nonfinite"):
        Backbone.for_test(checkpoint=path)
    torch.save({"teacher": {"bogus.weight": torch.ones(1)}}, path)
    with pytest.raises(ValueError, match="Unexpected.*teacher"):
        checkpoint_state(path, "meddinov3")
    torch.save(state, path)
    with pytest.raises(ValueError, match="teacher"):
        checkpoint_state(path, "meddinov3")


def test_verified_profile_settings():
    dino, med = Backbone.for_test(), Backbone.for_test("meddinov3")
    assert dino.encoder.blocks[0].attn.qkv.bias is not None
    assert med.encoder.blocks[0].attn.qkv.bias is None
    assert dino.encoder.norm.eps == 1e-5 and med.encoder.norm.eps == 1e-6
    assert dino.metadata()["normalization"]["mean"] == [0.485, 0.456, 0.406]
    assert med.metadata()["normalization"]["mean"] == [0., 0., 0.]
    bias_mask = dino.encoder.blocks[0].attn.qkv.bias_mask
    torch.testing.assert_close(bias_mask[:32], torch.ones(32))
    torch.testing.assert_close(bias_mask[32:64], torch.zeros(32))
    assert all(torch.isfinite(p).all() for p in dino.encoder.parameters())
    with pytest.raises(ValueError, match="feature_layers"):
        Backbone.for_test(feature_layers=(1, 0))
    with pytest.raises(ValueError, match="Unknown test architecture"):
        Backbone.for_test(architecture={"fake_model": True})


@pytest.mark.parametrize("profile", ["dinov3", "meddinov3"])
@pytest.mark.parametrize("adapter", ["none", "lora"])
def test_saved_metadata_reconstruction_without_original_file(profile, adapter, tmp_path, monkeypatch):
    base = Backbone.for_test(profile)
    state = base.encoder.state_dict()
    path = tmp_path / "temporary-original.pt"
    torch.save(state if profile == "dinov3" else {
        "teacher": {f"backbone.{key}": value for key, value in state.items()},
    }, path)
    original = Backbone.for_test(profile, checkpoint=path, adapter=adapter)
    if adapter == "lora":
        with torch.no_grad():
            for name, parameter in original.named_parameters():
                if "lora_B" in name:
                    parameter.fill_(0.01)
    metadata, full_state = copy.deepcopy(original.metadata()), copy.deepcopy(original.state_dict())
    images = torch.randn(1, 3, 32, 48)
    expected = original(images)
    path.unlink()
    def forbid_weight_read(*args, **kwargs):
        raise AssertionError("Architecture reconstruction reopened an original weight file")
    monkeypatch.setattr(torch, "load", forbid_weight_read)
    reconstructed = Backbone.from_metadata(metadata)
    reconstructed.load_state_dict(full_state, strict=True)
    assert reconstructed.metadata() == metadata
    assert reconstructed.checkpoint_identity["sha256"] == metadata["checkpoint"]["sha256"]
    for actual, wanted in zip(reconstructed(images), expected):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    incomplete = dict(full_state)
    incomplete.pop("encoder.cls_token")
    with pytest.raises(RuntimeError, match="Missing key"):
        reconstructed.load_state_dict(incomplete, strict=True)
    with pytest.raises(FileNotFoundError, match="Required local"):
        Backbone(profile, path)


@pytest.mark.parametrize("field,value", [
    ("test_fixture", False), ("test_fixture", 1), ("adapter", "fake"),
    ("feature_layers", [3, 0]), ("targets", ["blocks.0.attn.v_proj"]),
    ("runtime_source_revision", "unverified-source"), ("patch_size", True),
    ("checkpoint", {"path": "old-location", "sha256": "bad", "bytes": 1}),
])
def test_reconstruction_rejects_inconsistent_metadata(field, value):
    metadata = Backbone.for_test(adapter="lora").metadata()
    metadata[field] = value
    with pytest.raises(ValueError):
        Backbone.from_metadata(metadata)


@pytest.mark.parametrize("field,value", [
    ("qkv_bias", False), ("qkv_bias", 1), ("norm_layer", "other"),
    ("pos_embed_rope_dtype", "fp16"), ("embed_dim", 31), ("num_heads", 0),
    ("ffn_ratio", float("nan")), ("unknown_constructor_option", 42),
])
def test_reconstruction_rejects_unvalidated_architecture(field, value):
    metadata = Backbone.for_test().metadata()
    metadata["architecture"][field] = value
    with pytest.raises(ValueError):
        Backbone.from_metadata(metadata)


def test_reconstruction_requires_complete_metadata_and_explicit_lora_settings():
    metadata = Backbone.for_test("meddinov3").metadata()
    broken = copy.deepcopy(metadata)
    broken.pop("architecture")
    with pytest.raises(ValueError, match="metadata"):
        Backbone.from_metadata(broken)
    broken = copy.deepcopy(metadata)
    broken["lora"]["rank"] = True
    with pytest.raises(ValueError, match="LoRA"):
        Backbone.from_metadata(broken)
    broken = copy.deepcopy(metadata)
    broken["normalization"]["mean"] = [False, False, False]
    with pytest.raises(ValueError, match="derived"):
        Backbone.from_metadata(broken)


@pytest.mark.integration
@pytest.mark.parametrize("profile", ["dinov3", "meddinov3"])
def test_explicit_pretrained_checkpoint_integration(profile):
    path = os.environ.get(f"{profile.upper()}_CHECKPOINT")
    if not path:
        pytest.skip(f"No explicit {profile} pretrained checkpoint supplied; no weights are downloaded")
    backbone = Backbone(profile, path)
    output = backbone(torch.randn(1, 3, 224, 224))
    assert len(output) == 4
    assert all(feature.shape == (1, 768, 14, 14) for feature in output)
    assert all(torch.isfinite(feature).all() for feature in output)
    assert backbone.metadata()["test_fixture"] is False
