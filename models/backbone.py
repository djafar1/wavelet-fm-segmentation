"""Local-checkpoint DINOv3 and MedDINOv3 spatial feature encoders."""

import hashlib
import json
import math
import re
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn

from third_party.dinov3.models.vision_transformer import DinoVisionTransformer
from .adapters import inject_qkv_lora


DINOV3_REVISION = "6876159a11b4df116f30f667f8c9888617df0751"
MEDDINOV3_REVISION = "a2460c2547899283446e520b84523454f7e25608"
PROFILES = {
    "dinov3": dict(
        qkv_bias=True, norm_layer="layernormbf16", pos_embed_rope_dtype="fp32",
        pos_embed_rope_rescale_coords=2, drop_path_rate=0.0,
    ),
    "meddinov3": dict(
        qkv_bias=False, norm_layer="layernorm", pos_embed_rope_dtype="bf16",
        pos_embed_rope_rescale_coords=None, drop_path_rate=0.2,
    ),
}


def profile_settings(profile):
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError(f"Unknown backbone profile: {profile}")
    return dict(img_size=224, patch_size=16, in_chans=3, embed_dim=768, depth=12,
                num_heads=12, ffn_ratio=4.0, layerscale_init=1e-5, n_storage_tokens=4,
                mask_k_bias=True, ffn_layer="mlp", ffn_bias=True, proj_bias=True,
                pos_embed_rope_base=100.0, pos_embed_rope_normalize_coords="separate",
                **PROFILES[profile])


def profile_normalization(profile):
    return (dict(name="imagenet", mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            if profile == "dinov3" else
            dict(name="dataset_preprocessed", mean=[0., 0., 0.], std=[1., 1., 1.]))


def checkpoint_state(path, profile):
    """Read only the two documented encoder checkpoint layouts, with safe loading."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Required local {profile} checkpoint does not exist: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if profile == "dinov3":
        state = checkpoint
    elif profile == "meddinov3":
        if not isinstance(checkpoint, Mapping) or not isinstance(checkpoint.get("teacher"), Mapping):
            raise ValueError("MedDINOv3 checkpoint must contain a 'teacher' state dict")
        teacher = checkpoint["teacher"]
        unexpected = [key for key in teacher if not isinstance(key, str) or not (
            key.startswith("backbone.") or key.startswith("dino_head.") or key.startswith("ibot_head.")
        )]
        if unexpected:
            raise ValueError(f"Unexpected MedDINOv3 teacher keys: {unexpected[:5]}")
        state = {key.removeprefix("backbone."): value for key, value in teacher.items()
                 if key.startswith("backbone.")}
    else:
        raise ValueError(f"Unknown backbone profile: {profile}")
    if not isinstance(state, Mapping) or not state or any(
        not isinstance(key, str) or not isinstance(value, torch.Tensor) for key, value in state.items()
    ):
        raise ValueError(f"{profile} checkpoint must contain a nonempty tensor state dict")
    return state


class Backbone(nn.Module):
    def __init__(self, profile="dinov3", checkpoint=None, feature_layers=(2, 5, 8, 11),
                 adapter="none", lora=None):
        super().__init__()
        if checkpoint is None:
            raise ValueError("A local pretrained encoder checkpoint is required")
        self._configure(profile, feature_layers, adapter, lora, architecture=None,
                        checkpoint=checkpoint, test_fixture=False)

    @classmethod
    def for_test(cls, profile="dinov3", feature_layers=(0, 1, 2, 3), architecture=None,
                 checkpoint=None, adapter="none", lora=None):
        """Explicit initialized upstream CPU fixture; never selected by the CLI."""
        instance = cls.__new__(cls)
        nn.Module.__init__(instance)
        small = dict(img_size=32, patch_size=8, embed_dim=32, depth=4, num_heads=4,
                     ffn_ratio=2.0)
        if architecture:
            small.update(architecture)
        instance._configure(profile, feature_layers, adapter, lora, small, checkpoint, True)
        return instance

    @classmethod
    def from_metadata(cls, metadata):
        """Construct a saved architecture; caller must strictly restore full model state."""
        fields = {"profile", "architecture", "patch_size", "feature_layers", "out_channels",
                  "feature_reductions", "normalization", "adapter", "lora", "targets", "checkpoint",
                  "test_fixture", "runtime_source_revision", "profile_source_revision"}
        if not isinstance(metadata, Mapping) or set(metadata) != fields:
            raise ValueError("Incomplete or unknown backbone reconstruction metadata")
        profile, fixture = metadata["profile"], metadata["test_fixture"]
        settings = profile_settings(profile)
        architecture = metadata["architecture"]
        if type(fixture) is not bool or not isinstance(architecture, Mapping) or set(architecture) != set(settings):
            raise ValueError("Invalid saved backbone architecture or fixture declaration")
        variable = {"img_size", "patch_size", "embed_dim", "depth", "num_heads", "ffn_ratio"} if fixture else set()
        for key, default in settings.items():
            value = architecture[key]
            valid_type = (type(value) is type(default) if not isinstance(default, float) else
                          type(value) in (int, float) and math.isfinite(value))
            if not valid_type or (key not in variable and value != default):
                raise ValueError(f"Unsupported saved {profile} architecture setting: {key}")
        limits = {"img_size": 4096, "patch_size": 64, "embed_dim": 768, "depth": 12, "num_heads": 12}
        if any(not 1 <= architecture[key] <= maximum for key, maximum in limits.items()) or not (
            0 < architecture["ffn_ratio"] <= 8 and architecture["embed_dim"] * architecture["ffn_ratio"] >= 1
            and architecture["embed_dim"] % (4 * architecture["num_heads"]) == 0
            and architecture["img_size"] % architecture["patch_size"] == 0
        ):
            raise ValueError("Invalid saved backbone dimensions")
        layers, lora = metadata["feature_layers"], metadata["lora"]
        if (not isinstance(layers, (list, tuple)) or not layers or
                any(type(i) is not int or not 0 <= i < architecture["depth"] for i in layers) or
                tuple(layers) != tuple(sorted(set(layers)))):
            raise ValueError("Invalid saved feature layers")
        if not isinstance(lora, Mapping) or set(lora) != {"rank", "alpha", "dropout", "blocks"}:
            raise ValueError("Incomplete or unknown saved LoRA settings")
        if (type(lora["rank"]) is not int or lora["rank"] < 1 or
                any(type(lora[key]) not in (int, float) or not math.isfinite(lora[key]) for key in ("alpha", "dropout")) or
                lora["alpha"] <= 0 or not 0 <= lora["dropout"] < 1):
            raise ValueError("Invalid saved LoRA settings")
        blocks = lora["blocks"]
        if blocks is not None and (not isinstance(blocks, (list, tuple)) or not blocks or
                any(type(i) is not int or not 0 <= i < architecture["depth"] for i in blocks) or
                len(blocks) != len(set(blocks))):
            raise ValueError("Invalid saved LoRA blocks")
        adapter = metadata["adapter"]
        if not isinstance(adapter, str) or adapter not in {"none", "lora"}:
            raise ValueError("Unknown saved backbone adapter")
        selected = range(architecture["depth"]) if blocks is None else sorted(blocks)
        expected = dict(
            patch_size=architecture["patch_size"], out_channels=[architecture["embed_dim"]] * len(layers),
            feature_reductions=[architecture["patch_size"]] * len(layers),
            normalization=profile_normalization(profile),
            targets=[f"blocks.{i}.attn.qkv" for i in selected] if adapter == "lora" else [],
            runtime_source_revision=DINOV3_REVISION,
            profile_source_revision=DINOV3_REVISION if profile == "dinov3" else MEDDINOV3_REVISION,
        )
        try:
            consistent = all(json.dumps(metadata[key], sort_keys=True, allow_nan=False) ==
                             json.dumps(value, sort_keys=True, allow_nan=False) for key, value in expected.items())
        except (TypeError, ValueError):
            raise ValueError("Invalid saved backbone derived fields") from None
        if not consistent:
            raise ValueError("Saved backbone derived fields or source identity are inconsistent")
        identity = metadata["checkpoint"]
        if identity is None:
            if not fixture:
                raise ValueError("Production backbone metadata requires checkpoint provenance")
        elif (not isinstance(identity, Mapping) or set(identity) != {"path", "sha256", "bytes"} or
              not isinstance(identity["path"], str) or not identity["path"] or
              not isinstance(identity["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", identity["sha256"]) or
              type(identity["bytes"]) is not int or identity["bytes"] < 1):
            raise ValueError("Invalid saved base checkpoint provenance")
        instance = cls.__new__(cls)
        nn.Module.__init__(instance)
        instance._configure(profile, layers, adapter, dict(lora), dict(architecture), None, fixture)
        instance.checkpoint_identity = dict(identity) if identity is not None else None
        return instance

    def _configure(self, profile, feature_layers, adapter, lora, architecture, checkpoint, test_fixture):
        if profile not in PROFILES:
            raise ValueError(f"Unknown backbone profile: {profile}")
        if adapter not in {"none", "lora"}:
            raise ValueError("adapter must be none or lora")
        self.profile, self.adapter, self.test_fixture = profile, adapter, test_fixture
        settings = profile_settings(profile)
        if architecture:
            unknown = set(architecture) - set(settings)
            if unknown:
                raise ValueError(f"Unknown test architecture settings: {sorted(unknown)}")
            settings.update(architecture)
        self.feature_layers = tuple(feature_layers)
        if not self.feature_layers or any(
            isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < settings["depth"]
            for i in self.feature_layers
        ) or tuple(sorted(set(self.feature_layers))) != self.feature_layers:
            raise ValueError("feature_layers must be unique, increasing valid block indices")
        state = checkpoint_state(checkpoint, profile) if checkpoint is not None else None
        self.encoder = DinoVisionTransformer(**settings)
        self.encoder.init_weights()
        if state is not None:
            expected = self.encoder.state_dict()
            if set(state) != set(expected):
                missing, unexpected = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
                raise ValueError(f"Incompatible {profile} checkpoint: missing={missing[:8]}, unexpected={unexpected[:8]}")
            mismatched = [f"{key}: {tuple(state[key].shape)} != {tuple(expected[key].shape)}"
                          for key in state if state[key].shape != expected[key].shape]
            if mismatched:
                raise ValueError(f"Incompatible {profile} checkpoint shapes: {mismatched[:5]}")
            invalid = [key for key, value in state.items()
                       if not value.is_floating_point() or not bool(torch.isfinite(value).all())]
            if invalid:
                raise ValueError(f"Nonfinite or nonfloating {profile} checkpoint tensors: {invalid[:5]}")
            self.encoder.load_state_dict(state, strict=True)
        self.encoder.requires_grad_(False)
        self.target_names = ()
        self.lora = dict(rank=8, alpha=16, dropout=0.0, blocks=None)
        if lora:
            if set(lora) - set(self.lora):
                raise ValueError(f"Unknown LoRA settings: {sorted(set(lora) - set(self.lora))}")
            self.lora.update(lora)
        if adapter == "lora":
            self.encoder, self.target_names = inject_qkv_lora(self.encoder, **self.lora)
        self.out_channels = [settings["embed_dim"]] * len(self.feature_layers)
        self.patch_size = settings["patch_size"]
        self.settings = settings
        self.checkpoint_identity = None
        if checkpoint is not None:
            path = Path(checkpoint).expanduser().resolve()
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            self.checkpoint_identity = dict(path=str(path), sha256=digest, bytes=path.stat().st_size)
        self.train(False)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        if self.adapter == "lora":
            for name in self.target_names:
                layer = self.encoder.get_submodule(name)
                layer.lora_dropout.train(mode)
                layer.lora_A.train(mode)
                layer.lora_B.train(mode)
        return self

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point():
            raise ValueError("Backbone expects preprocessed floating-point RGB BCHW images")
        if any(size < self.patch_size or size % self.patch_size for size in images.shape[-2:]):
            raise ValueError(f"Backbone image dimensions must be positive multiples divisible by patch size {self.patch_size}")
        context = torch.no_grad() if self.adapter == "none" else nullcontext()
        with context:
            return self.encoder.get_intermediate_layers(images, n=self.feature_layers, reshape=True)

    def metadata(self):
        return dict(profile=self.profile, architecture=dict(self.settings), patch_size=self.patch_size,
                    feature_layers=list(self.feature_layers), out_channels=self.out_channels,
                    feature_reductions=[self.patch_size] * len(self.feature_layers),
                    normalization=profile_normalization(self.profile), adapter=self.adapter, lora=dict(self.lora),
                    targets=list(self.target_names), checkpoint=self.checkpoint_identity,
                    test_fixture=self.test_fixture, runtime_source_revision=DINOV3_REVISION,
                    profile_source_revision=DINOV3_REVISION if self.profile == "dinov3" else MEDDINOV3_REVISION)
