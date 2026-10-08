"""Scratch-initialized timm feature extractors for signed detail inputs."""

import timm
import torch
from torch import nn


DETAIL_ENCODERS = ("resnet18", "resnet34", "resnet50", "tiny_vit_5m_224",
                   "tiny_vit_11m_224", "tiny_vit_21m_224")


class DetailEncoder(nn.Module):
    def __init__(self, name: str, in_channels: int):
        super().__init__()
        if name not in DETAIL_ENCODERS:
            raise ValueError(f"Unsupported detail encoder {name!r}; choose {DETAIL_ENCODERS}")
        if in_channels < 1:
            raise ValueError("Detail input channels must be positive")
        self.name, self.in_channels = name, in_channels
        self.encoder = timm.create_model(name, pretrained=False, features_only=True,
                                         in_chans=in_channels)
        self.out_channels = tuple(self.encoder.feature_info.channels())
        self.reductions = tuple(self.encoder.feature_info.reduction())

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if image.ndim != 4 or image.shape[1] != self.in_channels:
            raise ValueError(f"Detail encoder expects BCHW with {self.in_channels} channels")
        if min(image.shape[-2:]) < 32 or any(s % 32 for s in image.shape[-2:]):
            raise ValueError("Detail input dimensions must be positive multiples of 32")
        reduction = max(self.reductions)
        if self.training and image.shape[0] * (image.shape[-2] // reduction) * (image.shape[-1] // reduction) <= 1:
            raise ValueError("timm detail BatchNorm needs more than one value per channel; enlarge detail_size or batch")
        # TinyViT pads local windows internally; its stage grids stay spatial.
        features = tuple(self.encoder(image))
        if any(x.ndim != 4 or x.shape[1] != c for x, c in zip(features, self.out_channels)):
            raise RuntimeError("Unexpected timm feature metadata/output contract")
        return features

    def metadata(self) -> dict:
        return {"name": self.name, "pretrained": False, "in_channels": self.in_channels,
                "out_channels": list(self.out_channels), "reductions": list(self.reductions),
                "window_policy": "timm internal window padding" if self.name.startswith("tiny") else None}
