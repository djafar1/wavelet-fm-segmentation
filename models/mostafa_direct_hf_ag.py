"""External raw-Haar residuals around the unchanged SegDINO-v2 head."""
import torch
import torch.nn.functional as F
from torch import nn

from .backbone import Backbone
from .dwt import haar_dwt
from .feature_segmenter import initialization_stream
from .fusion import spatial_valid
from .segdino_v2 import SegDINOv2Head


STUDY_VERSION = "mostafa_direct_hf_ag_v1"
FROZEN_STUDY_VERSION = "mostafa_direct_hf_ag_frozen_v1"
ARCHITECTURES = ("A_rgb448", "B_rgb224", "C_ll_only", "D_early_raw9",
                 "E_early_energy3", "F_late_raw9", "G_late_energy3")


def signed_haar_inputs(image, valid=None):
    """FP32 Haar; zero incomplete raw HF blocks, never normalize HF."""
    if image.ndim != 4 or image.shape[1] != 3 or image.dtype != torch.float32:
        raise ValueError("Signed Haar requires FP32 RGB BCHW")
    with torch.autocast(device_type=image.device.type, enabled=False):
        geometry = spatial_valid(valid, tuple(image.shape[-2:]), image.shape[0], image.device)
        ll, *high = haar_dwt(2.0 * (image * geometry[:, None]).float() - 1.0)
        support = F.avg_pool2d(geometry[:, None].float(), 2, 2) == 1
        high = tuple(value.masked_fill(~support, 0.0) for value in high)
        energy = torch.sqrt(sum(value.square() for value in high) + 1e-6)
        energy = energy.masked_fill(~support, 0.0)
        return ll / 4.0 + 0.5, high, energy, support


class DirectHFResidual(nn.Module):
    """One shared early convolution, or one final-logit correction."""
    def __init__(self, base_channels, hf_channels):
        super().__init__()
        self.conv = nn.Conv2d(base_channels + hf_channels, base_channels, 3, padding=1, bias=True)
        self.lam = nn.Parameter(torch.zeros(()))

    def forward(self, base, high):
        residual = self.conv(torch.cat((base, high), dim=1))
        return base + self.lam * residual


class MostafaDirectHFSegmenter(nn.Module):
    def __init__(self, config, backbone=None):
        super().__init__()
        from config import validate_config
        validate_config(config)
        if config.get("study_version") not in {STUDY_VERSION, FROZEN_STUDY_VERSION} or config.get("architecture_id") not in ARCHITECTURES:
            raise ValueError("Expected the explicit seven-arm direct HF study")
        self.study_version = config["study_version"]
        self.architecture_id = config["architecture_id"]
        self.arm = self.architecture_id[0]
        self.method = config["method"]
        self.normalization_policy = config["normalization_policy"]
        self.hf_input_policy = config["hf_input_policy"]
        self.working_size, self.backbone_size = (448, 448), tuple(config["backbone_size"])
        self.seed = config["training"]["seed"]
        with initialization_stream(self.seed, 11):
            self.backbone = backbone if backbone is not None else Backbone(
                profile=config["backbone"], checkpoint=config["checkpoint"],
                feature_layers=config["feature_layers"], adapter=config["adapter"], lora=config["lora"])
        if tuple(self.backbone.out_channels) != (768,) * 4 or self.backbone.patch_size != 16:
            raise ValueError("Four genuine 768-channel ViT-B/16 taps required")
        normalization = self.backbone.metadata()["normalization"]
        if normalization["mean"] != [.485, .456, .406] or normalization["std"] != [.229, .224, .225]:
            raise ValueError("The original DINO normalization is required")
        self.register_buffer("image_mean", torch.tensor(normalization["mean"]).reshape(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(normalization["std"]).reshape(1, 3, 1, 1))
        with initialization_stream(self.seed, 23):
            self.decoder = SegDINOv2Head((768,) * 4, 256, 1, use_group_norm=True)
        self.fusion = None
        if self.arm in "DEFG":
            with initialization_stream(self.seed, 607):
                self.fusion = DirectHFResidual(768 if self.arm in "DE" else 1,
                                               9 if self.arm in "DF" else 3)
        self.detail_encoder = self.lf_projection = self.detail_readout = self.distillation_head = None
        self.detail_readout_kind = "none"
        self.boundary_aux, self.distillation = dict(config["boundary_aux"]), dict(config["distillation"])
        self.last_grids = self.last_dtypes = None
        self.gradient_callback = None
        self.gradient_steps = 0

    def forward(self, image, valid=None, *, return_boundary=False, return_distillation=False):
        if return_boundary or return_distillation:
            raise ValueError("A-G has exactly one segmentation logit output")
        if image.ndim != 4 or tuple(image.shape[1:]) != (3, 448, 448) or image.dtype != torch.float32:
            raise ValueError("Expected FP32 Bx3x448x448 image canvas")
        geometry = spatial_valid(valid, self.working_size, image.shape[0], image.device)
        with torch.autocast(device_type=image.device.type, enabled=False):
            canvas = image * geometry[:, None]
            high = None
            raw = None
            if self.arm == "A":
                low = canvas
            elif self.arm == "B":
                low = F.interpolate(canvas, size=(224, 224), mode="bilinear",
                                    align_corners=False, antialias=True)
            else:
                low, raw, energy, _ = signed_haar_inputs(canvas, geometry)
                if self.arm in "DE":
                    high = (torch.cat(tuple(F.interpolate(x, size=(14, 14), mode="bilinear",
                             align_corners=False, antialias=True) for x in raw), dim=1)
                            if self.arm == "D" else F.interpolate(energy, size=(14, 14),
                            mode="bilinear", align_corners=False, antialias=True))
                elif self.arm in "FG":
                    high = F.interpolate(torch.cat(raw, dim=1) if self.arm == "F" else energy,
                                         size=(448, 448), mode="bilinear", align_corners=False)
            normalized = (low - self.image_mean) / self.image_std
        features = tuple(self.backbone(normalized))
        grid = 28 if self.arm == "A" else 14
        if len(features) != 4 or any(tuple(x.shape[1:]) != (768, grid, grid) for x in features):
            raise RuntimeError("DINO tap contract differs from the declared arm")
        if self.arm in "DE":
            features = tuple(self.fusion(x, high) for x in features)
        projected = self.decoder.project_features(features)
        if self.arm != "A":
            projected = tuple(F.interpolate(x, size=(28, 28), mode="bilinear", align_corners=False)
                              for x in projected)
        logits = self.decoder.forward_projected(projected, output_size=self.working_size)
        if self.arm in "FG":
            logits = self.fusion(logits, high)
        self.last_grids = dict(dino=[list(x.shape[1:]) for x in features],
                               raw_hf=[list(x.shape[1:]) for x in raw] if raw is not None else None,
                               fusion_hf=list(high.shape[1:]) if high is not None else None,
                               head_inputs=[list(x.shape[1:]) for x in projected],
                               decoder=self.decoder.last_grids, logits=list(logits.shape[1:]))
        self.last_dtypes = dict(image=str(image.dtype), low=str(low.dtype),
                                raw_hf=[str(x.dtype) for x in raw] if raw is not None else None,
                                interpolated_hf=str(high.dtype) if high is not None else None,
                                fusion_base=[str(x.dtype) for x in features] if self.arm in "DE" else None,
                                projected=[str(x.dtype) for x in projected], logits=str(logits.dtype))
        return logits

    def record_skip_gradients(self):
        """Existing engine callback; optional scalar records, no forward changes."""
        self.gradient_steps += 1
        if self.fusion is not None and self.gradient_callback is not None:
            self.gradient_callback(self)

    @staticmethod
    def _counts(parameters):
        parameters = list(parameters)
        return dict(total=sum(p.numel() for p in parameters),
                    trainable=sum(p.numel() for p in parameters if p.requires_grad))

    def component_parameter_counts(self):
        projection = list(self.decoder.token_projections.parameters())
        ids = {id(p) for p in projection}
        groups = dict(foundation_base=[p for p in self.backbone.parameters() if not p.requires_grad],
                      lora=[p for p in self.backbone.parameters() if p.requires_grad],
                      semantic_projections=projection,
                      segdino_head=[p for p in self.decoder.parameters() if id(p) not in ids],
                      external_fusion=list(self.fusion.parameters()) if self.fusion is not None else [])
        all_ids = [id(p) for values in groups.values() for p in values]
        if len(all_ids) != len(set(all_ids)) or set(all_ids) != {id(p) for p in self.parameters()}:
            raise RuntimeError("Component parameter coverage failed")
        result = {key: self._counts(values) for key, values in groups.items()}
        result["total"] = {k: sum(v[k] for v in result.values()) for k in ("total", "trainable")}
        return result

    def parameter_counts(self):
        return self.component_parameter_counts()

    def metadata(self):
        return dict(study_version=self.study_version, architecture_id=self.architecture_id,
                    normalization_policy=self.normalization_policy, hf_input_policy=self.hf_input_policy,
                    method=self.method, head="segdino_v2", synthesis_family="none",
                    backbone=self.backbone.metadata(), decoder=self.decoder.metadata(),
                    working_size=list(self.working_size), backbone_size=list(self.backbone_size),
                    decoder_grid_policy="backbone_relative", boundary_aux=self.boundary_aux,
                    distillation=self.distillation, detail=None,
                    preprocessing=dict(dwt="FP32 signed orthonormal Haar(2*x01-1)" if self.arm not in "AB" else None,
                                       ll="LL_raw/4+0.5", hf="raw signed; no remap/normalization/repetition",
                                       invalid_hf="zero raw incomplete 2x2 blocks; zero energy after sqrt",
                                       energy="sqrt(LH^2+HL^2+HH^2+1e-6), RGB-aligned 3 channels",
                                       mode="bilinear", align_corners=False, downsample_antialias=True),
                    fusion=dict(kind="shared early Conv3x3" if self.arm in "DE" else
                                "single late logit Conv3x3" if self.arm in "FG" else "none",
                                lambda_initial=0.0, lambda_trainable=self.fusion is not None,
                                early_shared_across_four_taps=self.arm in "DE"),
                    initialization=dict(seed=self.seed, backbone=11, common_head=23, external_fusion=607),
                    parameters=self.parameter_counts(), component_parameters=self.component_parameter_counts(),
                    grids=self.last_grids)
