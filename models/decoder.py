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
    def __init__(self, in_channels: tuple[int, ...], width: int, num_classes: int, *,
                 boundary_aux: bool = False, grid_policy: str = "backbone_relative"):
        super().__init__()
        if not in_channels or len(in_channels) > 4 or width < 2 or num_classes < 1:
            raise ValueError("Decoder needs 1-4 features, width >= 2 and positive output classes")
        if not isinstance(grid_policy, str) or grid_policy not in {"backbone_relative", "working_relative"}:
            raise ValueError("Unknown decoder grid_policy")
        if grid_policy == "working_relative" and len(in_channels) != 4:
            raise ValueError("working_relative decoder requires exactly four features")
        self.grid_policy = grid_policy
        self.projections = nn.ModuleList(nn.Conv2d(c, width, 1) for c in in_channels)
        self.refinements = nn.ModuleList(Refinement(width) for _ in in_channels)
        self.classifier = nn.Conv2d(width, num_classes, 1)
        self.boundary_head = None
        if boundary_aux:
            # Head initialization must not perturb paired shared initialization/data RNG.
            with torch.random.fork_rng(devices=[]):
                self.boundary_head = nn.Sequential(nn.Conv2d(width, 16, 3, padding=1),
                                                   nn.GELU(), nn.Conv2d(16, 1, 1))

    def pyramid_grids(self, features: tuple[torch.Tensor, ...], size: tuple[int, int]):
        if self.grid_policy == "working_relative":
            if len(size) != 2 or any(type(v) is not int or v < 32 or v % 32 for v in size):
                raise ValueError("working_relative decoder needs working dimensions divisible by 32")
            return [tuple(v // reduction for v in size) for reduction in (4, 8, 16, 32)]
        base_h, base_w = features[-1].shape[-2:]
        # Four equal-scale ViT layers become explicit [4x, 2x, 1x, 0.5x] grids.
        scales = [2 ** (len(features) - i - 2) for i in range(len(features))]
        return [(max(1, round(base_h * scale)), max(1, round(base_w * scale))) for scale in scales]

    def forward(self, features: tuple[torch.Tensor, ...], size: tuple[int, int], *,
                refinement=None, detail=None, semantic=None, valid=None, valid_detail=None,
                return_boundary: bool = False, return_features: bool = False):
        if len(features) != len(self.projections):
            raise ValueError("Decoder feature count does not match its projections")
        count = len(features)
        grids = self.pyramid_grids(features, size)
        pyramid = [F.interpolate(project(x), size=grid,
                                 mode="bilinear", align_corners=False)
                   for project, x, grid in zip(self.projections, features, grids)]
        self.last_refinement_index = None
        if refinement is not None:
            target = tuple(dimension // 8 for dimension in size)
            grids = [tuple(x.shape[-2:]) for x in pyramid]
            if target not in grids or detail is None:
                raise ValueError("Late refinement requires a native working/8 decoder stage and detail features")
            self.last_refinement_index = grids.index(target)
        boundary_index = None
        if return_boundary:
            if not self.training or self.boundary_head is None:
                raise ValueError("Auxiliary logits require an enabled head in training mode")
            target = tuple(dimension // 8 for dimension in size)
            grids = [tuple(x.shape[-2:]) for x in pyramid]
            if target not in grids:
                raise ValueError("Boundary auxiliary head requires a native working/8 decoder stage")
            boundary_index = grids.index(target)
        boundary_logits = None
        native_feature = None
        state = None
        for index in reversed(range(count)):
            lateral = pyramid[index]
            if state is not None:
                lateral = lateral + F.interpolate(state, size=lateral.shape[-2:],
                                                   mode="bilinear", align_corners=False)
            state = self.refinements[index](lateral)
            if index == self.last_refinement_index:
                state = refinement(state, detail, semantic, valid_u=valid, valid_h=valid_detail,
                                   valid_semantic=valid)
            if return_features and tuple(state.shape[-2:]) == tuple(v // 8 for v in size):
                native_feature = state
            if index == boundary_index:
                self.last_boundary_grid = tuple(state.shape[-2:])
                boundary_logits = self.boundary_head(state)
        logits = F.interpolate(self.classifier(state), size=size, mode="bilinear", align_corners=False)
        if return_features:
            if native_feature is None:
                raise ValueError("Training feature target requires a native working/8 decoder stage")
            output = (logits, F.interpolate(boundary_logits, size=size, mode="bilinear", align_corners=False)) if return_boundary else logits
            return output, native_feature
        if return_boundary:
            return logits, F.interpolate(boundary_logits, size=size, mode="bilinear", align_corners=False)
        return logits
