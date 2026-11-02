"""Fresh four-level feature synthesis with one pinned SegDINO-v2 head.

This version is separate from the historical cheap decoder/fusion routes.
Initialization streams consume no global data/augmentation RNG state.
"""
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import Backbone
from .detail_encoder import DetailEncoder
from .dwt import haar_dwt
from .feature_synthesis import PerLevelFeatureSynthesis
from .fusion import spatial_valid
from .segdino_v2 import SegDINOv2Head


@contextmanager
def initialization_stream(seed, offset):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed((seed + offset) % (2 ** 32))
        yield


class SegDINOFeatureSegmenter(nn.Module):
    def __init__(self, config, backbone=None):
        super().__init__()
        self.method = config["method"]
        self.family = config["synthesis_family"]
        self.hf_readout = config.get("hf_readout", "separate")
        self.reduction_stage = config.get("reduction_stage", "early")
        if (not isinstance(self.hf_readout, str) or self.hf_readout not in {"separate", "shared", "direct"}
                or not isinstance(self.reduction_stage, str)
                or self.reduction_stage not in {"early", "late_grouped"}):
            raise ValueError("Invalid HF readout or channel-reduction stage")
        self.projector_variant = self.hf_readout != "separate" or self.reduction_stage != "early"
        if self.projector_variant and (self.method != "wavelet" or self.family != "transpose"):
            raise ValueError("HF projector/reduction variants require observed wavelet transposed synthesis")
        self.working_size = tuple(config["working_size"])
        self.backbone_size = tuple(config["backbone_size"])
        self.image_channels = config["image_channels"]
        self.seed = config["training"]["seed"]
        if self.working_size != (448, 448) or self.image_channels != 3:
            raise ValueError("The bounded SegDINO-v2 version requires the RGB 448 working canvas")
        with initialization_stream(self.seed, 11):
            self.backbone = backbone if backbone is not None else Backbone(
                profile=config["backbone"], checkpoint=config["checkpoint"],
                feature_layers=config["feature_layers"], adapter=config["adapter"], lora=config["lora"])
        if len(self.backbone.out_channels) != 4 or self.backbone.patch_size != 16:
            raise ValueError("Four distinct ViT-B/16 intermediate layers are required")
        preprocessing = config["preprocessing"]
        normalization = self.backbone.metadata()["normalization"]
        mean = preprocessing["mean"] if preprocessing["mean"] is not None else normalization["mean"]
        std = preprocessing["std"] if preprocessing["std"] is not None else normalization["std"]
        self.register_buffer("image_mean", torch.tensor(mean).reshape(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(std).reshape(1, 3, 1, 1))
        # All four projections and the entire common head share one arm-independent stream.
        with initialization_stream(self.seed, 23):
            self.decoder = SegDINOv2Head(tuple(self.backbone.out_channels), decoder_channels=256,
                                         num_classes=1, use_group_norm=True)
        self.detail_encoder = None
        if self.method in {"wavelet", "rgb_detail"}:
            with initialization_stream(self.seed, 37):
                self.detail_encoder = DetailEncoder("resnet18", 9 if self.method == "wavelet" else 3,
                                                     last_level=3)
            if self.detail_encoder.out_channels[-1] != 256 or self.detail_encoder.reductions[-1] != 16:
                raise RuntimeError("ResNet18 layer3 must expose 256 channels at reduction16")
            if any(name.split(".")[-1] in {"layer4", "avgpool", "fc"}
                   for name, _ in self.detail_encoder.named_modules()):
                raise RuntimeError("The detail prefix must not register layer4 or classifier modules")
        self.detail_readout = None
        if self.hf_readout == "shared":
            with initialization_stream(self.seed, 89):
                self.detail_readout = nn.Conv2d(256, 768, kernel_size=1)
        self.fusion = None
        if self.method != "baseline":
            levels = []
            for index in range(4):
                with initialization_stream(self.seed, 101 + index):
                    levels.append(PerLevelFeatureSynthesis(
                        self.family, width=256, hf_readout=self.hf_readout,
                        reduction_stage=self.reduction_stage))
            self.fusion = nn.ModuleList(levels)
        elif self.family != "none" or self.backbone_size != (448, 448):
            raise ValueError("The fresh ordinary448 control bypasses synthesis at native28")
        if self.method != "baseline" and self.backbone_size != (224, 224):
            raise ValueError("Every synthesis arm uses the 224 foundation input")
        # Preserve the trainer's optimizer-group/checkpoint interface without legacy modules.
        self.lf_projection = self.distillation_head = None
        # This legacy checkpoint field describes the older detail-readout recipe.
        # The new shared HF projector is bound separately by hf_readout metadata.
        self.detail_readout_kind = "none"
        self.boundary_aux = dict(config["boundary_aux"])
        self.distillation = dict(config["distillation"])
        if self.boundary_aux["coefficient"] or self.distillation["enabled"]:
            raise ValueError("The new feature study has no auxiliary contour or teacher loss")
        self.last_grids = None

    def forward(self, image, valid=None, *, return_boundary=False, return_distillation=False):
        if return_boundary or return_distillation:
            raise ValueError("SegDINO feature synthesis has one binary task output only")
        if (image.ndim != 4 or image.shape[1] != 3 or tuple(image.shape[-2:]) != self.working_size
                or not image.is_floating_point()):
            raise ValueError("SegDINO expects floating RGB BCHW on the 448 working canvas")
        geometry = spatial_valid(valid, self.working_size, image.shape[0], image.device)
        image = image * geometry[:, None]
        high = None
        detail_native = None
        if self.method in {"wavelet", "ll_only"}:
            ll, lh, hl, hh = haar_dwt(image)
            low = ll / 2  # image-domain local mean, never rescale nonlinear foundation features
            if self.detail_encoder is not None:
                coefficient_valid = F.avg_pool2d(geometry[:, None].float(), 2, 2) == 1
                detail = torch.cat((lh, hl, hh), dim=1) * coefficient_valid
                high = self.detail_encoder(detail)[-1]  # exactly one detail forward
                detail_native = list(high.shape[1:])
        elif self.method == "rgb_detail":
            low = F.avg_pool2d(image, 2, 2)
            high = self.detail_encoder(image)[-1]       # native28 at ordinary448
            detail_native = list(high.shape[1:])
            high = F.avg_pool2d(high, 2, 2)              # the explicit RGB-control alignment
        elif self.method == "baseline":
            low = image
        else:
            raise ValueError("Unknown feature-synthesis route")
        if tuple(low.shape[-2:]) != self.backbone_size:
            raise RuntimeError("Foundation input must already have its declared grid; no hidden resizing")
        features = tuple(self.backbone((low - self.image_mean) / self.image_std))
        native = [list(feature.shape[1:]) for feature in features]
        expected = (28, 28) if self.method == "baseline" else (14, 14)
        if len(features) != 4 or any(tuple(x.shape[-2:]) != expected for x in features):
            raise RuntimeError("Foundation must return four genuine intermediate spatial grids")
        projected = self.decoder.project_features(features)
        if self.fusion is not None:
            if high is not None and tuple(high.shape[1:]) != (256, 14, 14):
                raise RuntimeError("Every observed detail readout must start from native256x14x14")
            # A key covers only working-image pixels: geometry is independent of target masks.
            key_valid = F.adaptive_avg_pool2d(geometry[:, None].float(), (14, 14)) == 1
            if self.detail_readout is not None:
                # One registered readout and one execution, with ordinary four-branch autograd reuse.
                shared = self.detail_readout(high)
                projected = tuple(level(a, detail=high, valid=key_valid, projected_detail=shared)
                                  for level, a in zip(self.fusion, projected))
            else:
                projected = tuple(level(a, detail=high, valid=key_valid)
                                  for level, a in zip(self.fusion, projected))
        if any(tuple(x.shape[1:]) != (256, 28, 28) for x in projected):
            raise RuntimeError("All arms must enter the common head as four256x28x28 maps")
        logits = self.decoder.forward_projected(projected, output_size=self.working_size)
        self.last_grids = dict(foundation=native, detail_native=detail_native,
                               detail_aligned=list(high.shape[1:]) if high is not None else None,
                               decoder_inputs=[list(x.shape[1:]) for x in projected],
                               decoder=self.decoder.last_grids, logits=list(logits.shape[1:]))
        if self.projector_variant:
            self.last_grids["synthesis_levels"] = [level.last_grids for level in self.fusion]
            self.last_grids["shared_hf_readout"] = ([768, 14, 14]
                                                    if self.detail_readout is not None else None)
        return logits

    def parameter_counts(self):
        def count(parameters):
            parameters = list(parameters)
            return dict(total=sum(p.numel() for p in parameters),
                        trainable=sum(p.numel() for p in parameters if p.requires_grad))
        projection = list(self.decoder.token_projections.parameters())
        projection_ids = {id(p) for p in projection}
        result = dict(
            foundation=count(p for p in self.backbone.parameters() if not p.requires_grad),
            lora=count(p for p in self.backbone.parameters() if p.requires_grad),
            projection=count(projection),
            detail_encoder=count(self.detail_encoder.parameters() if self.detail_encoder is not None else []),
            synthesizer=count((list(self.fusion.parameters()) if self.fusion is not None else [])
                              + (list(self.detail_readout.parameters())
                                 if self.detail_readout is not None else [])),
            head=count(p for p in self.decoder.parameters() if id(p) not in projection_ids))
        result["total"] = {key: sum(component[key] for component in result.values())
                           for key in ("total", "trainable")}
        if result["total"]["total"] != sum(p.numel() for p in self.parameters()):
            raise RuntimeError("Component counts must cover every registered parameter exactly once")
        return result

    def component_parameter_counts(self):
        """Actual, disjoint tensor counts for the bounded transposed-synthesis comparison."""
        if self.method != "wavelet" or self.family != "transpose":
            raise ValueError("Detailed projector counts require observed wavelet transposed synthesis")
        projections = list(self.decoder.token_projections.parameters())
        projection_ids = {id(p) for p in projections}
        readouts = ([self.detail_readout] if self.detail_readout is not None else
                    [level.detail_readout for level in self.fusion if level.detail_readout is not None])
        modules = dict(
            foundation_base=[p for p in self.backbone.parameters() if not p.requires_grad],
            lora=[p for p in self.backbone.parameters() if p.requires_grad],
            semantic_projections=projections,
            hf_encoder=list(self.detail_encoder.parameters()),
            hf_readouts=[p for module in readouts for p in module.parameters()],
            mixer=[p for level in self.fusion for p in level.combine.parameters()],
            transposed_convolutions=[p for level in self.fusion for p in level.upsample.parameters()],
            post_refinement=[p for level in self.fusion for p in level.post_refinement.parameters()],
            segdino_head=[p for p in self.decoder.parameters() if id(p) not in projection_ids])
        ids = [id(p) for parameters in modules.values() for p in parameters]
        if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in self.parameters()}:
            raise RuntimeError("Architecture components must cover each shared tensor exactly once")
        result = {name: dict(total=sum(p.numel() for p in parameters),
                             trainable=sum(p.numel() for p in parameters if p.requires_grad))
                  for name, parameters in modules.items()}
        result["total"] = {key: sum(value[key] for value in result.values())
                           for key in ("total", "trainable")}
        return result

    def metadata(self):
        result = dict(method=self.method, head="segdino_v2", synthesis_family=self.family,
                    backbone=self.backbone.metadata(), working_size=list(self.working_size),
                    backbone_size=list(self.backbone_size), decoder_grid_policy=self.decoder.grid_policy,
                    preprocessing=dict(mean=self.image_mean.flatten().tolist(), std=self.image_std.flatten().tolist()),
                    lf_input="ordinary448" if self.method == "baseline" else "LL/2; aligned ordinary224 mean for RGB control",
                    detail=self.detail_encoder.metadata() if self.detail_encoder is not None else None,
                    detail_alignment="average_pool2(native28)" if self.method == "rgb_detail" else None,
                    synthesis=[level.architecture() for level in self.fusion] if self.fusion is not None else None,
                    decoder=self.decoder.metadata(), boundary_aux=self.boundary_aux,
                    initialization=dict(seed=self.seed, policy="isolated CPU RNG streams",
                                        backbone=11, common_head=23, detail=37, synthesis_levels=[101, 102, 103, 104]),
                    grids=self.last_grids, parameters=self.parameter_counts())
        if self.projector_variant:
            result.update(hf_readout=self.hf_readout, reduction_stage=self.reduction_stage,
                          component_parameters=self.component_parameter_counts(),
                          shared_hf_readout=(dict(executions_per_forward=1, bias=True,
                                                 channels=[256, 768], initialization_stream=89)
                                            if self.detail_readout is not None else None))
            result["initialization"].update(
                shared_hf_readout=89 if self.detail_readout is not None else None,
                fusion_policy="existing per-level streams; changed constructors may shift within-level draws")
        return result
