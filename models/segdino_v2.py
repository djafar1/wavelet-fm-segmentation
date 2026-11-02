"""Projection-boundary adapter for the pinned SegDINO-v2 TPA/SAD head."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from third_party.segdino_v2.dpt import ResidualDepthwiseBlock, TPASADDecoder


UPSTREAM_COMMIT = "0965c799757924f25d5f870c177b5cb655258552"


class SegDINOv2Head(TPASADDecoder):
    """Common four-level head; synthesis precedes its fixed 28-grid boundary."""

    def __init__(self, in_dims=(768,) * 4, decoder_channels=256, num_classes=1,
                 use_group_norm=True):
        if len(in_dims) != 4 or any(type(c) is not int or c < 1 for c in in_dims):
            raise ValueError("SegDINO-v2 requires four positive input channel counts")
        if type(decoder_channels) is not int or decoder_channels < 1:
            raise ValueError("SegDINO-v2 requires a positive projected width")
        if use_group_norm and decoder_channels % min(32, decoder_channels):
            raise ValueError("Projected width must be divisible by its upstream GroupNorm groups")
        if type(num_classes) is not int or num_classes < 1:
            raise ValueError("SegDINO-v2 requires a positive classifier size")
        super().__init__(in_dims, decoder_channels=decoder_channels,
                         num_classes=num_classes, use_group_norm=use_group_norm)
        self.in_dims = tuple(in_dims)
        self.decoder_channels = decoder_channels
        self.num_classes = num_classes
        self.use_group_norm = use_group_norm
        self.grid_policy = "backbone_relative"
        self.boundary_head = None
        self.last_boundary_grid = ()
        self.last_grids = None

    @staticmethod
    def _validate_maps(maps, channels, grid=None):
        if not isinstance(maps, Sequence) or len(maps) != 4:
            raise ValueError("SegDINO-v2 needs exactly four distinct feature maps")
        if any(not isinstance(x, torch.Tensor) or x.ndim != 4 for x in maps):
            raise ValueError("Each SegDINO-v2 feature must be BCHW")
        if len({x.data_ptr() for x in maps}) != 4:
            raise ValueError("The four transformer levels must not alias one feature map")
        reference = maps[0]
        for feature, width in zip(maps, channels):
            if feature.shape[1] != width:
                raise ValueError(f"Expected {width} feature channels, got {feature.shape[1]}")
            if feature.shape[0] != reference.shape[0] or feature.shape[-2:] != reference.shape[-2:]:
                raise ValueError("The four feature maps must have the same batch and spatial grid")
            if feature.device != reference.device or feature.dtype != reference.dtype:
                raise ValueError("The four feature maps must share device and dtype")
            if grid is not None and tuple(feature.shape[-2:]) != grid:
                raise ValueError("SegDINO-v2 projected boundary requires four 28x28 grids")

    def project_features(self, features):
        """Apply the exact upstream four D-to-C projections on each input grid."""
        self._validate_maps(features, self.in_dims)
        return tuple(project(feature) for project, feature in zip(self.token_projections, features))

    def forward_projected(self, maps, output_size=(448, 448), *, hf_features=None):
        """Run unchanged upstream TPA/SAD operations, then resize continuous logits."""
        self._validate_maps(maps, (self.decoder_channels,) * 4, grid=(28, 28))
        if (not isinstance(output_size, Sequence) or len(output_size) != 2
                or any(type(v) is not int or v < 1 for v in output_size)):
            raise ValueError("The working output canvas must be supplied as two positive integers")

        branch_1 = self.tpa_branch_1(maps[0])
        branch_2 = self.tpa_branch_2(maps[1])
        branch_3 = self.tpa_branch_3(maps[2])
        branch_4 = self.tpa_branch_4(maps[3])

        level_1 = self.sad_intra_1(branch_1)
        level_2 = self.sad_intra_2(branch_2)
        level_3 = self.sad_intra_3(branch_3)
        level_4 = self.sad_intra_4(branch_4)

        x4 = self.sad_inter_4(level_4)
        x3_up = F.interpolate(x4, size=level_3.shape[-2:], mode="bilinear", align_corners=False)
        x3 = self.sad_inter_3(x3_up + level_3)
        if hf_features is not None and "56" in self.hf_skips:
            x3 = self.hf_skips["56"](x3, hf_features[56])
        x2_up = F.interpolate(x3, size=level_2.shape[-2:], mode="bilinear", align_corners=False)
        x2 = self.sad_inter_2(x2_up + level_2)
        if hf_features is not None and "112" in self.hf_skips:
            x2 = self.hf_skips["112"](x2, hf_features[112])
        x1_up = F.interpolate(x2, size=level_1.shape[-2:], mode="bilinear", align_corners=False)
        x1 = self.sad_inter_1(x1_up + level_1)
        logits = self.out_conv(x1)
        branch_grids = tuple(tuple(x.shape[-2:]) for x in (branch_1, branch_2, branch_3, branch_4))
        if branch_grids != ((224, 224), (112, 112), (56, 56), (28, 28)):
            raise RuntimeError("Unexpected SegDINO-v2 TPA branch geometry")
        if tuple(logits.shape[-2:]) != (224, 224) or logits.shape[1] != self.num_classes:
            raise RuntimeError("Unexpected SegDINO-v2 learned-logit geometry")
        self.last_grids = {"input_grids": [tuple(x.shape[-2:]) for x in maps],
                           "branch_grids": list(branch_grids),
                           "learned_grid": tuple(logits.shape[-2:]),
                           "output_grid": tuple(output_size)}
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)

    def forward(self, features, output_size=(448, 448)):
        return self.forward_projected(self.project_features(features), output_size)

    def metadata(self):
        projection_parameters = tuple(self.token_projections.parameters())
        projection_ids = {id(parameter) for parameter in projection_parameters}
        head_parameters = tuple(parameter for parameter in self.parameters()
                                if id(parameter) not in projection_ids)
        return {"kind": "segdino_v2", "upstream_commit": UPSTREAM_COMMIT,
                "projected_width": self.decoder_channels, "num_classes": self.num_classes,
                "normalization": "GroupNorm" if self.use_group_norm else "BatchNorm2d",
                "projected_input_grids": [(28, 28)] * 4,
                "tpa_branch_grids": [(224, 224), (112, 112), (56, 56), (28, 28)],
                "learned_logit_grid": (224, 224), "interpolation": "bilinear",
                "align_corners": False, "default_output_grid": (448, 448),
                "projection_parameters": sum(p.numel() for p in projection_parameters),
                "trainable_projection_parameters": sum(p.numel() for p in projection_parameters
                                                        if p.requires_grad),
                "head_parameters": sum(p.numel() for p in head_parameters),
                "trainable_head_parameters": sum(p.numel() for p in head_parameters
                                                  if p.requires_grad),
                "last_grids": self.last_grids}
