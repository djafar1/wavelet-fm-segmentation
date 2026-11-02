"""The four controlled routes share foundation features and one decoder."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import Backbone
from .decoder import SegmentationDecoder
from .detail_encoder import DetailEncoder, FineContextReadout
from .dwt import haar_dwt
from .distillation import ResolutionProjection
from .fusion import FeatureFusion, spatial_valid
from .refinement import DetailRefinement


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
        self.detail_readout = None
        self.detail_readout_kind = config.get("detail_readout", "none")
        if not isinstance(self.detail_readout_kind, str) or self.detail_readout_kind not in {"none", "fine_context"}:
            raise ValueError("detail_readout must be none or fine_context")
        self.fusion = None
        self.detail_size = config.get("detail_size")
        self.detail_level = config.get("detail_level", -1)
        self.detail_execution = config.get("detail_execution", "full")
        if self.detail_execution not in ("full", "prefix"):
            raise ValueError("detail_execution must be full or prefix")
        self.wavelet_lf = config.get("wavelet_lf", "ll")
        if self.wavelet_lf not in ("ll", "rgb") or (self.wavelet_lf == "rgb" and self.method != "wavelet"):
            raise ValueError("wavelet_lf must be ll, or rgb for an explicit wavelet control")
        refinement = config.get("refinement") or {"kind": "none"}
        self.late_refinement = refinement.get("kind", "none") != "none"
        self.fusion_placement = config.get("fusion_placement", "coarse")
        if self.fusion_placement not in ("coarse", "fine"):
            raise ValueError("fusion_placement must be coarse or fine")
        if self.late_refinement and (self.method not in ("wavelet", "rgb_detail")
                                     or self.fusion_placement != "coarse"):
            raise ValueError("Late refinement preserves the baseline's coarse projection and needs a detail branch")
        if self.detail_readout_kind == "fine_context" and (
                config.get("detail_encoder", "resnet18") != "tiny_vit_5m_224"
                or self.detail_execution != "prefix" or self.detail_level != 1 or not self.late_refinement
                or config.get("decoder_grid_policy", "backbone_relative") != "backbone_relative"):
            raise ValueError("fine_context requires TinyViT-5M prefix level1, late refinement and backbone_relative decoder")
        width = config.get("fusion_dim", 256)
        # Each route projects LF once to the same decoder channel contract.
        channels = tuple(self.backbone.out_channels)
        decoder_channels = list(channels)
        self.fusion_index = 0 if self.fusion_placement == "fine" else len(channels) - 1
        self.lf_projection = None
        if self.method in ("wavelet", "rgb_detail"):
            input_channels = self.image_channels * (3 if self.method == "wavelet" else 1)
            if self.detail_execution == "prefix" and self.detail_level < 0:
                raise ValueError("Prefix extraction requires an explicit nonnegative detail_level")
            self.detail_encoder = DetailEncoder(config.get("detail_encoder", "resnet18"), input_channels,
                                                last_level=self.detail_level if self.detail_execution == "prefix" else None)
            if not -len(self.detail_encoder.out_channels) <= self.detail_level < len(self.detail_encoder.out_channels):
                raise ValueError("Detail feature level is outside the timm feature hierarchy")
            self.detail_level %= len(self.detail_encoder.out_channels)
            detail_channels = self.detail_encoder.out_channels[self.detail_level]
            if self.detail_readout_kind == "fine_context":
                # Optional readout initialization must not advance shared module/data RNG.
                with torch.random.fork_rng(devices=[]):
                    self.detail_readout = FineContextReadout(*self.detail_encoder.out_channels,
                                                            refinement.get("width", 64))
                detail_channels = self.detail_readout.width
            if self.late_refinement:
                self.lf_projection = nn.Conv2d(channels[self.fusion_index], width, 1)
                self.fusion = DetailRefinement(refinement["kind"], config.get("decoder_dim", 64),
                                              detail_channels, channels[-1],
                                              **{key: value for key, value in refinement.items() if key != "kind"})
            else:
                self.fusion = FeatureFusion(config.get("fusion", "gated_cross_attention"), channels[self.fusion_index],
                                            self.detail_encoder.out_channels[self.detail_level], width,
                                            config.get("attention_heads", 4),
                                            tuple(config.get("max_hf_grid", (28, 28))),
                                            hf_gain=config.get("hf_gain", 1.0), gate_bias=config.get("gate_bias", -2.0))
            decoder_channels[self.fusion_index] = width
            if self.detail_size is None:
                self.detail_size = tuple(s // 2 for s in self.working_size) if self.method == "wavelet" else self.working_size
            self.detail_size = tuple(self.detail_size)
            if min(self.detail_size) < 32 or any(s % 32 for s in self.detail_size):
                raise ValueError("Detail size must be a positive multiple of 32 on both axes")
        else:
            self.lf_projection = nn.Conv2d(channels[self.fusion_index], width, 1)
            decoder_channels[self.fusion_index] = width
        task = config.get("task", {})
        kind, num_classes = task.get("kind", "binary"), task.get("num_classes", 1)
        if kind not in ("binary", "multiclass") or (kind == "binary" and num_classes != 1) or (kind == "multiclass" and num_classes < 2):
            raise ValueError("Binary tasks need one logit; multiclass tasks need at least two")
        self.boundary_aux = {"coefficient": 0.0, "pos_weight": None, "target_convention": None}
        self.boundary_aux.update(config.get("boundary_aux") or {})
        self.decoder = SegmentationDecoder(tuple(decoder_channels), config.get("decoder_dim", 64), num_classes,
                                           boundary_aux=bool(self.boundary_aux["coefficient"]),
                                           grid_policy=config.get("decoder_grid_policy", "backbone_relative"))
        self.last_grids = None
        self.distillation = dict(config.get("distillation") or {"enabled": False})
        self.distillation_head = None
        if self.distillation.get("enabled", False):
            if (self.decoder.grid_policy != "backbone_relative" or self.backbone_size != (224, 224)
                    or self.working_size != (448, 448) or len(channels) != 4
                    or self.detail_readout_kind != "none"):
                raise ValueError("Resolution distillation preserves the earlier LL224/native decoder56 chassis")
            teacher_channels = self.distillation.get("teacher_channels", channels[-1])
            if teacher_channels != channels[-1]:
                raise ValueError("Teacher channels must match the actual backbone patch features")
            # All shared task modules have already initialized; this head must not consume their/data RNG.
            with torch.random.fork_rng(devices=[]):
                self.distillation_head = ResolutionProjection(config.get("decoder_dim", 64), teacher_channels)

    def forward(self, image: torch.Tensor, valid: torch.Tensor | None = None, *, return_boundary: bool = False,
                return_distillation: bool = False):
        if return_distillation and (not self.training or self.distillation_head is None):
            raise ValueError("Distillation features require an enabled training-only head")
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
            if self.wavelet_lf == "rgb":
                low_image = image
        else:
            low_image, detail_image = image, image
        if self.image_channels == 1:
            low_image = low_image.repeat(1, 3, 1, 1)
        low_image = F.interpolate(low_image, size=self.backbone_size, mode="bilinear", align_corners=False)
        features = list(self.backbone((low_image - self.image_mean) / self.image_std))
        semantic = features[-1]
        if self.lf_projection is not None:
            features[self.fusion_index] = self.lf_projection(features[self.fusion_index])
        if self.detail_encoder is not None:
            detail_valid = valid_image
            if self.late_refinement and self.method == "wavelet":
                # A Haar coefficient is usable only when all four contributing pixels are valid.
                detail_valid = F.avg_pool2d(valid_image[:, None].float(), 2, 2)[:, 0] == 1
                detail_image = detail_image * detail_valid[:, None]
            if tuple(detail_image.shape[-2:]) != self.detail_size:
                detail_image = F.interpolate(detail_image, size=self.detail_size, mode="bilinear", align_corners=False)
            detail_features = self.detail_encoder(detail_image)
            high = detail_features[self.detail_level]
            if self.detail_readout is not None:
                high = self.detail_readout(detail_features, valid=detail_valid,
                                           target_size=tuple(size // 8 for size in self.working_size))
            if not self.late_refinement:
                features[self.fusion_index] = self.fusion(features[self.fusion_index], high,
                                                          valid_lf=valid_image, valid_hf=valid_image)
        self.last_grids = {"foundation": [list(x.shape[-2:]) for x in features],
                           "detail_input": list(self.detail_size) if self.detail_encoder is not None else None,
                           "detail_feature": list(high.shape[-2:]) if self.detail_encoder is not None else None,
                           "detail_hierarchy": [list(x.shape[1:]) for x in detail_features]
                           if self.detail_encoder is not None else None,
                           "decoder_inputs": [list(x.shape[1:]) for x in features],
                           "decoder_pyramid": [list(grid) for grid in self.decoder.pyramid_grids(
                               tuple(features), self.working_size)]}
        if self.late_refinement:
            logits = self.decoder(tuple(features), self.working_size, refinement=self.fusion,
                                  detail=high, semantic=semantic, valid=valid_image, valid_detail=detail_valid,
                                  return_boundary=return_boundary, return_features=return_distillation)
            self.last_grids.update(refinement_index=self.decoder.last_refinement_index,
                                   refinement_grid=list(self.fusion.last_token_grids["u"]))
        else:
            logits = self.decoder(tuple(features), self.working_size, return_boundary=return_boundary,
                                  return_features=return_distillation)
        if return_distillation:
            logits, native_feature = logits
            projected, admitted = self.distillation_head(native_feature, valid_image)
            return logits, projected, admitted
        return logits

    def parameter_counts(self) -> dict:
        counts = {}
        for name in ("backbone", "lf_projection", "detail_encoder", "detail_readout", "fusion", "decoder"):
            module = getattr(self, name)
            parameters = list(module.parameters()) if module is not None else []
            counts[name] = {"total": sum(p.numel() for p in parameters),
                            "trainable": sum(p.numel() for p in parameters if p.requires_grad)}
        if self.distillation_head is not None:
            counts["distillation_head"] = {"total": sum(p.numel() for p in self.distillation_head.parameters()),
                                           "trainable": sum(p.numel() for p in self.distillation_head.parameters()
                                                            if p.requires_grad)}
        counts["total"] = {key: sum(count[key] for count in counts.values()) for key in ("total", "trainable")}
        return counts

    def metadata(self) -> dict:
        return {"method": self.method, "backbone": self.backbone.metadata(),
                "working_size": list(self.working_size), "backbone_size": list(self.backbone_size),
                "decoder_grid_policy": self.decoder.grid_policy,
                "preprocessing": {"mean": self.image_mean.flatten().tolist(),
                                  "std": self.image_std.flatten().tolist()},
                "lf_input": "LL/2 (2x2 local mean)" if self.method in ("wavelet", "ll_only") and self.wavelet_lf == "ll" else "whole image",
                "detail": self.detail_encoder.metadata() if self.detail_encoder is not None else None,
                "detail_readout": self.detail_readout.metadata() if self.detail_readout is not None else None,
                "detail_level": self.detail_level if self.detail_encoder is not None else None,
                "fusion": self.fusion.kind if self.fusion is not None else None,
                "refinement": self.fusion.metadata() if self.late_refinement else None,
                "fusion_placement": self.fusion_placement,
                "projection_feature_index": self.fusion_index,
                "fusion_feature_index": self.fusion_index if self.fusion is not None and not self.late_refinement else None,
                "hf_gain": self.fusion.gain if self.late_refinement else self.fusion.hf_gain if self.fusion is not None else None,
                "gate_bias_initial": self.fusion.gate_bias if self.fusion is not None else None,
                "hf_gain_semantics": "signed fine decoder correction after normalization" if self.late_refinement else ("projected HF block before concat projection" if self.fusion.kind == "concat"
                                      else "HF contribution; LF residual unchanged") if self.fusion is not None else None,
                "token_grids": self.fusion.last_token_grids if self.fusion is not None else None,
                "boundary_aux": {**self.boundary_aux, "native_grid": list(getattr(self.decoder, "last_boundary_grid", ())),
                                 "inference": "head skipped", "parameters": sum(
                                     p.numel() for p in self.decoder.boundary_head.parameters())
                                 if self.decoder.boundary_head is not None else 0},
                "grids": self.last_grids, "parameters": self.parameter_counts()}
