"""The four controlled routes share foundation features and one decoder."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import Backbone
from .decoder import SegmentationDecoder
from .detail_encoder import DetailEncoder
from .dwt import haar_dwt
from .fusion import FeatureFusion, spatial_valid


class Segmenter(nn.Module):
    def __init__(self, config: dict, backbone: Backbone | None = None):
        super().__init__()
        self.method = config.get("method", "wavelet")
        if self.method not in ("baseline", "wavelet", "rgb_detail", "ll_only"):
            raise ValueError(f"Unknown method {self.method!r}")
        self.image_channels = config.get("image_channels", 3)
        if self.image_channels not in (1, 3):
            raise ValueError("Images must have one grayscale or three RGB channels")
        self.working_size = tuple(config.get("working_size", (448, 448)))
        self.backbone_size = tuple(config.get("backbone_size", (224, 224)))
        if min(self.working_size) < 2 or any(s % 2 for s in self.working_size):
            raise ValueError("Working canvas dimensions must be positive even integers")
        self.backbone = backbone if backbone is not None else Backbone(
            profile=config.get("backbone", "meddinov3"), checkpoint=config.get("checkpoint"),
            feature_layers=config.get("feature_layers", (2, 5, 8, 11)),
            adapter=config.get("adapter", "none"), lora=config.get("lora", {}))
        patch_size = self.backbone.patch_size
        if any(s < patch_size or s % patch_size for s in self.backbone_size):
            raise ValueError(f"Foundation input dimensions must be multiples of patch size {patch_size}")
        preprocessing = config.get("preprocessing") or {}
        mean, std = preprocessing.get("mean"), preprocessing.get("std")
        if mean is None and std is None:
            preprocessing = self.backbone.metadata()["normalization"]
            mean, std = preprocessing["mean"], preprocessing["std"]
        if (mean is None or std is None or len(mean) != 3 or len(std) != 3
                or not all(math.isfinite(x) for x in (*mean, *std)) or any(s <= 0 for s in std)):
            raise ValueError("Foundation preprocessing requires three means and positive standard deviations")
        self.register_buffer("image_mean", torch.tensor(mean).reshape(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(std).reshape(1, 3, 1, 1))
        self.detail_encoder = None
        self.fusion = None
        self.detail_size = config.get("detail_size")
        self.detail_level = config.get("detail_level", -1)
        width = config.get("fusion_dim", 256)
        # Each route projects LF once to the same decoder channel contract.
        channels = tuple(self.backbone.out_channels)
        self.lf_projection = None
        if self.method in ("wavelet", "rgb_detail"):
            input_channels = self.image_channels * (3 if self.method == "wavelet" else 1)
            self.detail_encoder = DetailEncoder(config.get("detail_encoder", "resnet18"), input_channels)
            if not -len(self.detail_encoder.out_channels) <= self.detail_level < len(self.detail_encoder.out_channels):
                raise ValueError("Detail feature level is outside the timm feature hierarchy")
            self.detail_level %= len(self.detail_encoder.out_channels)
            self.fusion = FeatureFusion(config.get("fusion", "gated_cross_attention"), channels[-1],
                                        self.detail_encoder.out_channels[self.detail_level], width,
                                        config.get("attention_heads", 4),
                                        tuple(config.get("max_hf_grid", (28, 28))))
            if self.detail_size is None:
                self.detail_size = tuple(s // 2 for s in self.working_size) if self.method == "wavelet" else self.working_size
            self.detail_size = tuple(self.detail_size)
            if min(self.detail_size) < 32 or any(s % 32 for s in self.detail_size):
                raise ValueError("Detail size must be a positive multiple of 32 on both axes")
        else:
            self.lf_projection = nn.Conv2d(channels[-1], width, 1)
        task = config.get("task", {})
        kind, num_classes = task.get("kind", "binary"), task.get("num_classes", 1)
        if kind not in ("binary", "multiclass") or (kind == "binary" and num_classes != 1) or (kind == "multiclass" and num_classes < 2):
            raise ValueError("Binary tasks need one logit; multiclass tasks need at least two")
        self.decoder = SegmentationDecoder((*channels[:-1], width), config.get("decoder_dim", 64), num_classes)
        self.last_grids = None

    def forward(self, image: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != self.image_channels or tuple(image.shape[-2:]) != self.working_size:
            raise ValueError(f"Segmenter expects BCHW with {self.image_channels} channels and canvas {self.working_size}")
        if not image.is_floating_point():
            raise TypeError("Segmenter image must be floating point")
        valid_image = spatial_valid(valid, self.working_size, image.shape[0], image.device)
        image = image * valid_image[:, None]
        if self.method in ("wavelet", "ll_only"):
            ll, lh, hl, hh = haar_dwt(image)
            low_image = ll / 2
            detail_image = torch.cat((lh, hl, hh), dim=1)
        else:
            low_image, detail_image = image, image
        if self.image_channels == 1:
            low_image = low_image.repeat(1, 3, 1, 1)
        low_image = F.interpolate(low_image, size=self.backbone_size, mode="bilinear", align_corners=False)
        features = list(self.backbone((low_image - self.image_mean) / self.image_std))
        if self.lf_projection is not None:
            features[-1] = self.lf_projection(features[-1])
        if self.detail_encoder is not None:
            if tuple(detail_image.shape[-2:]) != self.detail_size:
                detail_image = F.interpolate(detail_image, size=self.detail_size, mode="bilinear", align_corners=False)
            detail_features = self.detail_encoder(detail_image)
            high = detail_features[self.detail_level]
            features[-1] = self.fusion(features[-1], high, valid_lf=valid_image, valid_hf=valid_image)
        self.last_grids = {"foundation": [list(x.shape[-2:]) for x in features],
                           "detail_input": list(self.detail_size) if self.detail_encoder is not None else None,
                           "detail_feature": list(high.shape[-2:]) if self.detail_encoder is not None else None}
        return self.decoder(tuple(features), self.working_size)

    def parameter_counts(self) -> dict:
        counts = {}
        for name in ("backbone", "lf_projection", "detail_encoder", "fusion", "decoder"):
            module = getattr(self, name)
            parameters = list(module.parameters()) if module is not None else []
            counts[name] = {"total": sum(p.numel() for p in parameters),
                            "trainable": sum(p.numel() for p in parameters if p.requires_grad)}
        counts["total"] = {key: sum(count[key] for count in counts.values()) for key in ("total", "trainable")}
        return counts

    def metadata(self) -> dict:
        return {"method": self.method, "backbone": self.backbone.metadata(),
                "working_size": list(self.working_size), "backbone_size": list(self.backbone_size),
                "preprocessing": {"mean": self.image_mean.flatten().tolist(),
                                  "std": self.image_std.flatten().tolist()},
                "lf_input": "LL/2 (2x2 local mean)" if self.method in ("wavelet", "ll_only") else "whole image",
                "detail": self.detail_encoder.metadata() if self.detail_encoder is not None else None,
                "detail_level": self.detail_level if self.detail_encoder is not None else None,
                "fusion": self.fusion.kind if self.fusion is not None else None,
                "token_grids": self.fusion.last_token_grids if self.fusion is not None else None,
                "grids": self.last_grids, "parameters": self.parameter_counts()}
