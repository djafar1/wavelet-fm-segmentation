"""A shared explicit pyramid and dense segmentation head for ViT features."""

import torch
import torch.nn.functional as F
from torch import nn


def _groups(width: int) -> int:
    # Keep at least two channels per group, including a 1x1 coarsest grid.
    return next(g for g in (8, 4, 2, 1) if width % g == 0 and width // g >= 2)


class Refinement(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False),
                                   nn.GroupNorm(_groups(width), width), nn.GELU(),
                                   nn.Conv2d(width, width, 3, padding=1, bias=False),
                                   nn.GroupNorm(_groups(width), width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.block(x))


class SegmentationDecoder(nn.Module):
    def __init__(self, in_channels: tuple[int, ...], width: int, num_classes: int):
        super().__init__()
        if not in_channels or len(in_channels) > 4 or width < 2 or num_classes < 1:
            raise ValueError("Decoder needs 1-4 features, width >= 2 and positive output classes")
        self.projections = nn.ModuleList(nn.Conv2d(c, width, 1) for c in in_channels)
        self.refinements = nn.ModuleList(Refinement(width) for _ in in_channels)
        self.classifier = nn.Conv2d(width, num_classes, 1)

    def forward(self, features: tuple[torch.Tensor, ...], size: tuple[int, int]) -> torch.Tensor:
        if len(features) != len(self.projections):
            raise ValueError("Decoder feature count does not match its projections")
        base_h, base_w = features[-1].shape[-2:]
        # Four equal-scale ViT layers become explicit [4x, 2x, 1x, 0.5x] grids.
        count = len(features)
        scales = [2 ** (count - i - 2) for i in range(count)]
        pyramid = [F.interpolate(project(x), size=(max(1, round(base_h * scale)),
                                                    max(1, round(base_w * scale))),
                                 mode="bilinear", align_corners=False)
                   for project, x, scale in zip(self.projections, features, scales)]
        state = None
        for index in reversed(range(count)):
            lateral = pyramid[index]
            if state is not None:
                lateral = lateral + F.interpolate(state, size=lateral.shape[-2:],
                                                   mode="bilinear", align_corners=False)
            state = self.refinements[index](lateral)
        return F.interpolate(self.classifier(state), size=size, mode="bilinear", align_corners=False)
