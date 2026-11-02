"""Scratch-initialized timm feature extractors for signed detail inputs."""

import timm
import torch
from torch import nn

from .fusion import _masked_resize, spatial_valid


DETAIL_ENCODERS = ("resnet18", "resnet34", "resnet50", "tiny_vit_5m_224",
                   "tiny_vit_11m_224", "tiny_vit_21m_224")


class DetailEncoder(nn.Module):
    def __init__(self, name: str, in_channels: int, *, last_level: int | None = None):
        super().__init__()
        if name not in DETAIL_ENCODERS:
            raise ValueError(f"Unsupported detail encoder {name!r}; choose {DETAIL_ENCODERS}")
        if in_channels < 1:
            raise ValueError("Detail input channels must be positive")
        if last_level is not None and (type(last_level) is not int or last_level < 0):
            raise ValueError("last_level must be a nonnegative feature index or None")
        self.name, self.in_channels, self.last_level = name, in_channels, last_level
        # timm's FeatureListNet removes modules after its last requested feature.
        extraction = {} if last_level is None else {"out_indices": tuple(range(last_level + 1))}
        try:
            self.encoder = timm.create_model(name, pretrained=False, features_only=True,
                                             in_chans=in_channels, **extraction)
        except IndexError:
            raise ValueError("last_level is outside the encoder feature hierarchy") from None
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
        result = {"name": self.name, "pretrained": False, "in_channels": self.in_channels,
                  "out_channels": list(self.out_channels), "reductions": list(self.reductions),
                  "window_policy": "timm internal window padding" if self.name.startswith("tiny") else None}
        if self.last_level is not None:
            if self.name.startswith("tiny") and self.last_level == 0:
                result["window_policy"] = None
            registered = sum(parameter.numel() for parameter in self.parameters())
            result.update(execution="prefix", last_level=self.last_level,
                          feature_indices=list(range(self.last_level + 1)),
                          parameters={"registered": registered, "active_forward": registered,
                                      "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad)})
            if self.name.startswith("tiny") and self.last_level >= 1:
                result.update(retained_modules=list(dict(self.encoder.named_children())),
                              attention_modules=[name for name, module in self.encoder.named_modules()
                                                 if type(module).__module__ == "timm.models.tiny_vit"
                                                 and type(module).__name__ == "Attention"],
                              first_attention_feature_index=1)
        return result


class FineContextReadout(nn.Module):
    """A native fine path plus a zero-initialized attention-context addition."""

    def __init__(self, fine_channels: int, context_channels: int, width: int):
        super().__init__()
        if any(type(value) is not int or value < 1
               for value in (fine_channels, context_channels, width)):
            raise ValueError("Fine/context channels and width must be positive integers")
        self.in_channels = (fine_channels, context_channels)
        self.width = width
        self.fine_projection = nn.Conv2d(fine_channels, width, 1)
        self.context_projection = nn.Conv2d(context_channels, width, 1)
        # One zero factor leaves a direct fine path and lets the context
        # projection learn on update one, and its encoder on later updates.
        nn.init.zeros_(self.context_projection.weight)
        nn.init.zeros_(self.context_projection.bias)
        self.last_grids = None

    def forward(self, features: tuple[torch.Tensor, torch.Tensor],
                valid: torch.Tensor | None = None,
                target_size: tuple[int, int] = (56, 56)) -> torch.Tensor:
        if len(features) != 2 or any(feature.ndim != 4 for feature in features):
            raise ValueError("Fine/context readout requires exactly two BCHW features")
        fine, context = features
        if fine.shape[0] != context.shape[0] or tuple(feature.shape[1] for feature in features) != self.in_channels:
            raise ValueError("Fine/context feature batch or channels differ from the readout")
        if len(target_size) != 2 or any(type(size) is not int or size < 1 for size in target_size):
            raise ValueError("Fine/context target size must contain two positive integers")
        masks = [spatial_valid(valid, tuple(feature.shape[-2:]), feature.shape[0], feature.device)
                 for feature in features]
        projected = []
        for feature, mask, projection in zip(features, masks, (self.fine_projection, self.context_projection)):
            value = projection(feature * mask[:, None]) * mask[:, None]
            if tuple(value.shape[-2:]) != tuple(target_size):
                pool = all(source >= target for source, target in zip(value.shape[-2:], target_size))
                value, _ = _masked_resize(value, mask, target_size, pool=pool)
            projected.append(value)
        target_valid = spatial_valid(valid, target_size, fine.shape[0], fine.device)
        self.last_grids = {"fine_native": list(fine.shape[-2:]),
                           "context_native": list(context.shape[-2:]),
                           "aligned": list(target_size)}
        return (projected[0] + projected[1]) * target_valid[:, None]

    def metadata(self) -> dict:
        registered = sum(parameter.numel() for parameter in self.parameters())
        return {"kind": "fine_context", "in_channels": list(self.in_channels),
                "width": self.width, "context_initialization": "zero projection; direct fine path",
                "alignment": "validity-weighted resize; average pool when reducing",
                "grids": self.last_grids,
                "parameters": {"registered": registered, "active_forward": registered,
                               "trainable": sum(parameter.numel() for parameter in self.parameters()
                                                if parameter.requires_grad)}}
