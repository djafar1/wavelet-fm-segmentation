"""Fixed real-band CNN / Option A--B comparison with the pinned SegDINO head.

This explicit study version leaves every historical constructor unchanged.
Image-band affine scaling is never applied to learned IDWT coefficients.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import Backbone
from .dwt import haar_dwt, haar_idwt
from .feature_segmenter import initialization_stream
from .fusion import spatial_valid
from .segdino_v2 import ResidualDepthwiseBlock, SegDINOv2Head


ARCHITECTURES = (
    "rgb448", "ll224_early", "ll224_late",
    "a_cnn_a_early", "a_cnn_a_late", "a_cnn_b_early", "a_cnn_b_late",
    "a_cnn_c_early", "a_cnn_c_late", "b_cnn_a_idwt", "b_cnn_b_idwt", "b_cnn_c_idwt",
)
BAND_NAMES = ("LH", "HL", "HH")
HF_PARAMETER_COUNTS = {"cnn_a": 47104, "cnn_b": 482128, "cnn_c": 1446384}


def image_band_inputs(image, valid=None):
    """Return image-domain LL01 and three real HF01 bands, after zero padding.

    A geometrically incomplete 2x2 block has zero raw HF, hence neutral 0.5
    after remapping. Masking the remapped band to zero would invent detail.
    """
    if image.ndim != 4 or image.shape[1] != 3 or not image.is_floating_point():
        raise ValueError("Image DWT requires floating RGB BCHW")
    geometry = spatial_valid(valid, tuple(image.shape[-2:]), image.shape[0], image.device)
    canvas = image * geometry[:, None]
    ll, lh, hl, hh = haar_dwt(2.0 * canvas - 1.0)
    coefficient_valid = F.avg_pool2d(geometry[:, None].float(), 2, 2) == 1
    return ll / 4.0 + 0.5, tuple(
        band.masked_fill(~coefficient_valid, 0.0) / 4.0 + 0.5 for band in (lh, hl, hh))


def _conv_norm_act(in_channels, out_channels, kernel_size=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                  padding=kernel_size // 2, bias=False),
        nn.GroupNorm(8, out_channels), nn.SiLU())


class BandResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels))
        self.activation = nn.SiLU()

    def forward(self, image):
        return self.activation(image + self.body(image))


class UltralightBandCNN(nn.Module):
    """CNN-A: 47,104 trainable parameters for one shared three-band encoder."""
    def __init__(self):
        super().__init__()
        self.stem = _conv_norm_act(3, 16)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv2d(source, source, 3, stride=2, padding=1, groups=source, bias=False),
            nn.Conv2d(source, target, 1, bias=False),
            nn.GroupNorm(8, target), nn.SiLU())
            for source, target in ((16, 32), (32, 64), (64, 128), (128, 256)))

    def forward(self, image):
        result = self.stem(image)
        for block in self.blocks:
            result = block(result)
        return result


class ResidualBandCNN(nn.Module):
    """CNN-B's exact 482,128-parameter residual recipe, without BatchNorm."""
    def __init__(self):
        super().__init__()
        self.stem = _conv_norm_act(3, 16)
        self.downsamplers = nn.ModuleList(_conv_norm_act(source, target, stride=2)
            for source, target in ((16, 32), (32, 64), (64, 96), (96, 128)))
        self.residuals = nn.ModuleList(BandResidualBlock(channels) for channels in (32, 64, 96))
        self.output = nn.Sequential(nn.Conv2d(128, 256, 1, bias=False), nn.GroupNorm(8, 256))

    def forward(self, image, *, return_intermediates=False):
        result = self.stem(image)
        intermediates = {}
        for index, downsample in enumerate(self.downsamplers):
            result = downsample(result)
            if index < len(self.residuals):
                result = self.residuals[index](result)
            if return_intermediates and index in (0, 1):
                intermediates[112 if index == 0 else 56] = result
        final = self.output(result)
        return (final, intermediates) if return_intermediates else final


class BandSeparatedHFEncoder(nn.Module):
    """Three actual band applications; sharing concerns weights, never activations."""
    def __init__(self, kind):
        super().__init__()
        if kind not in HF_PARAMETER_COUNTS:
            raise ValueError("Expected cnn_a, cnn_b or cnn_c")
        self.kind = kind
        self.shared = (UltralightBandCNN() if kind == "cnn_a" else
                       ResidualBandCNN() if kind == "cnn_b" else None)
        self.branches = (nn.ModuleList(ResidualBandCNN() for _ in BAND_NAMES)
                         if kind == "cnn_c" else None)
        actual = sum(parameter.numel() for parameter in self.parameters())
        if actual != HF_PARAMETER_COUNTS[kind]:
            raise RuntimeError(f"HF CNN parameter contract failed: {actual}")
        self.last_grids = None

    def forward(self, bands):
        if not isinstance(bands, (tuple, list)) or len(bands) != 3:
            raise ValueError("HF encoder requires separate LH, HL and HH tensors")
        reference = bands[0]
        if any(band.ndim != 4 or tuple(band.shape[1:]) != (3, 224, 224)
               or band.shape != reference.shape or band.device != reference.device
               or band.dtype != reference.dtype for band in bands):
            raise ValueError("Each HF input must be a matching Bx3x224x224 band")
        outputs = tuple((self.shared if self.shared is not None else self.branches[index])(band)
                        for index, band in enumerate(bands))
        if (len({value.data_ptr() for value in outputs}) != 3
                or any(tuple(value.shape[1:]) != (256, 14, 14) for value in outputs)):
            raise RuntimeError("HF bands must retain three distinct native feature outputs")
        self.last_grids = dict(inputs=[list(value.shape[1:]) for value in bands],
                               outputs=[list(value.shape[1:]) for value in outputs])
        return outputs

    def metadata(self):
        return dict(kind=self.kind, pretrained=False, band_names=list(BAND_NAMES),
                    input_channels_per_band=3, weight_sharing=self.shared is not None,
                    applications_per_band_per_forward=1, applications_per_level=False,
                    normalization="GroupNorm(8); no additional image mean/std",
                    input_policy="observed raw Haar / 4 + 0.5; raw invalid HF zeroed first",
                    parameters=sum(parameter.numel() for parameter in self.parameters()),
                    branch_parameters=([482128] * 3 if self.branches is not None else None),
                    grids=self.last_grids)


class CommonMix28(nn.Module):
    """Shared architectural contract; each run and DINO level has fresh weights."""
    def __init__(self):
        super().__init__()
        self.spatial_mixer = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, bias=False), nn.GroupNorm(8, 256), nn.GELU())
        self.post_refinement = ResidualDepthwiseBlock(256, use_group_norm=True)

    def forward(self, value):
        return self.post_refinement(self.spatial_mixer(value))


class WaveletSynthesisLevel(nn.Module):
    def __init__(self, option, *, has_hf=True, common_mix=None):
        super().__init__()
        if option not in {"early", "late", "idwt"} or (option == "idwt" and not has_hf):
            raise ValueError("Synthesis is early/late, or observed-HF coefficient IDWT")
        self.option, self.has_hf = option, has_hf
        self.wide_channels = 1024 if has_hf else 256
        self.combine = self.upsample = self.coefficient_readouts = None
        if option == "idwt":
            self.coefficient_readouts = nn.ModuleList(
                nn.Conv2d(256, 256, 1, bias=False) for _ in range(4))
        else:
            self.combine = nn.Sequential(
                nn.Conv2d(self.wide_channels, 256, 1, bias=False),
                nn.GroupNorm(8, 256), nn.GELU())
            channels = self.wide_channels if option == "late" else 256
            # Preserve the previous transpose's affine operation and group layout.
            self.upsample = nn.ConvTranspose2d(channels, channels, 4, stride=2,
                                             padding=1, groups=channels // 256, bias=True)
        self.common_mix = CommonMix28() if common_mix is None else common_mix
        self.last_grids = None

    def forward(self, semantic, bands=None):
        if (semantic.ndim != 4 or tuple(semantic.shape[1:]) != (256, 14, 14)
                or not semantic.is_floating_point()):
            raise ValueError("Semantic input must be Bx256x14x14")
        if self.has_hf:
            if (not isinstance(bands, (tuple, list)) or len(bands) != 3
                    or any(band.shape != semantic.shape or band.device != semantic.device
                           or not band.is_floating_point() for band in bands)):
                raise ValueError("HF synthesis requires three matching observed-band features")
            # Autocast may keep GroupNorm's CNN outputs in FP32 while token
            # projections are BF16. Preserve native promotion/autocast instead
            # of imposing identical input dtypes or forcing extra quantization.
            sources = (semantic, *bands)
        else:
            if bands is not None:
                raise ValueError("True LL-only synthesis has no HF input")
            sources = (semantic,)
        grids = dict(semantic=list(semantic.shape[1:]),
                     observed_hf=[list(value.shape[1:]) for value in sources[1:]])
        if self.option == "idwt":
            coefficients = tuple(layer(value) for layer, value in
                                 zip(self.coefficient_readouts, sources))
            # These are unconstrained learned latent coefficients, not image DWT inputs.
            result = haar_idwt(coefficients)
            grids.update(coefficients=[list(value.shape[1:]) for value in coefficients],
                         idwt=list(result.shape[1:]))
        else:
            wide = torch.cat(sources, dim=1) if self.has_hf else semantic
            grids["concatenated"] = list(wide.shape[1:])
            if self.option == "early":
                reduced = self.combine(wide)
                result = self.upsample(reduced)
                grids.update(reduced=list(reduced.shape[1:]), upsampled=list(result.shape[1:]))
            else:
                upsampled = self.upsample(wide)
                result = self.combine(upsampled)
                grids.update(upsampled=list(upsampled.shape[1:]), reduced=list(result.shape[1:]))
        result = self.common_mix(result)
        if result.shape != (semantic.shape[0], 256, 28, 28):
            raise RuntimeError("Synthesis must deliver Bx256x28x28")
        self.last_grids = dict(**grids, output=list(result.shape[1:]))
        return result

    def architecture(self):
        return dict(option=self.option, has_hf=self.has_hf, wide_channels=self.wide_channels,
                    coefficient_readouts=(dict(count=4, channels=[256, 256], bias=False,
                                               activation=None, normalization=None)
                                          if self.coefficient_readouts is not None else None),
                    transpose=(dict(channels=self.upsample.in_channels, groups=self.upsample.groups,
                                    kernel=4, stride=2, padding=1, bias=True,
                                    weight_shape=list(self.upsample.weight.shape))
                               if self.upsample is not None else None),
                    channel_mixer_bias=False if self.combine is not None else None,
                    channel_mixer_gn_groups=8 if self.combine is not None else None,
                    common_mix="Conv3x3(256,256,bias=False) -> GN8 -> GELU -> unchanged R_i GN32",
                    latent_coefficients_remapped=False, grids=self.last_grids,
                    trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad))


class WaveletSynthesisSegmenter(nn.Module):
    _image_band_inputs = staticmethod(image_band_inputs)

    def __init__(self, config, backbone=None):
        super().__init__()
        self.architecture_id = config.get("architecture_id")
        if config.get("study_version") != "wavelet_synthesis_v1" or self.architecture_id not in ARCHITECTURES:
            raise ValueError("Expected the explicit twelve-architecture wavelet synthesis study")
        self.is_baseline = self.architecture_id == "rgb448"
        self.is_ll_only = self.architecture_id.startswith("ll224_")
        self.method = "baseline" if self.is_baseline else "ll_only" if self.is_ll_only else "wavelet"
        self.option = (None if self.is_baseline else "idwt" if self.architecture_id.startswith("b_")
                       else self.architecture_id.rsplit("_", 1)[1])
        self.family = "none" if self.is_baseline else "idwt" if self.option == "idwt" else "transpose"
        self.normalization_policy = config.get("normalization_policy")
        expected_policy = "rgb01_dino_once_v1" if self.is_baseline else "canonical_allbands01_v1"
        self.working_size = tuple(config["working_size"])
        self.backbone_size = tuple(config["backbone_size"])
        self.image_channels = config["image_channels"]
        self.seed = config["training"]["seed"]
        if (self.normalization_policy != expected_policy or config["method"] != self.method
                or config["synthesis_family"] != self.family or config.get("head") != "segdino_v2"
                or self.working_size != (448, 448) or self.image_channels != 3
                or self.backbone_size != ((448, 448) if self.is_baseline else (224, 224))):
            raise ValueError("Architecture, geometry and image normalization must agree exactly")
        with initialization_stream(self.seed, 11):
            self.backbone = backbone if backbone is not None else Backbone(
                profile=config["backbone"], checkpoint=config["checkpoint"],
                feature_layers=config["feature_layers"], adapter=config["adapter"], lora=config["lora"])
        if len(self.backbone.out_channels) != 4 or self.backbone.patch_size != 16:
            raise ValueError("Four distinct ViT-B/16 intermediate features are required")
        normalization = self.backbone.metadata()["normalization"]
        mean, std = normalization["mean"], normalization["std"]
        if mean != [0.485, 0.456, 0.406] or std != [0.229, 0.224, 0.225]:
            raise ValueError("wavelet synthesis requires the genuine DINOv3 LVD fixed RGB normalization")
        self.register_buffer("image_mean", torch.tensor(mean).reshape(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(std).reshape(1, 3, 1, 1))
        with initialization_stream(self.seed, 23):
            self.decoder = SegDINOv2Head(tuple(self.backbone.out_channels), 256, 1, use_group_norm=True)
        self.detail_encoder = None
        if not (self.is_baseline or self.is_ll_only):
            kind = "cnn_" + self.architecture_id.split("_")[2]
            with initialization_stream(self.seed, 37):
                self.detail_encoder = BandSeparatedHFEncoder(kind)
        self.fusion = None
        if not self.is_baseline:
            levels = []
            for index in range(4):
                # The new shared architectural block starts identically across synthesis routes.
                with initialization_stream(self.seed, 211 + index):
                    common_mix = CommonMix28()
                with initialization_stream(self.seed, 101 + index):
                    levels.append(WaveletSynthesisLevel(self.option, has_hf=not self.is_ll_only,
                                                       common_mix=common_mix))
            self.fusion = nn.ModuleList(levels)
        self.lf_projection = self.detail_readout = self.distillation_head = None
        self.detail_readout_kind = "none"
        self.boundary_aux, self.distillation = dict(config["boundary_aux"]), dict(config["distillation"])
        if self.boundary_aux["coefficient"] or self.distillation["enabled"]:
            raise ValueError("This fixed study has no boundary auxiliary or teacher loss")
        self.last_grids = None

    def forward(self, image, valid=None, *, return_boundary=False, return_distillation=False):
        if return_boundary or return_distillation:
            raise ValueError("wavelet synthesis exposes binary segmentation logits only")
        if (image.ndim != 4 or tuple(image.shape[1:]) != (3, 448, 448)
                or not image.is_floating_point()):
            raise ValueError("Expected floating RGB Bx3x448x448 working canvas")
        geometry = spatial_valid(valid, self.working_size, image.shape[0], image.device)
        canvas = image * geometry[:, None]
        bands = high = None
        if self.is_baseline:
            low = canvas
        else:
            low, observed = self._image_band_inputs(canvas, geometry)
            if self.detail_encoder is not None:
                bands = observed
                high = self.detail_encoder(bands)
        features = tuple(self.backbone((low - self.image_mean) / self.image_std))
        expected_grid = (28, 28) if self.is_baseline else (14, 14)
        if (len(features) != 4 or len({value.data_ptr() for value in features}) != 4
                or any(tuple(value.shape[-2:]) != expected_grid for value in features)):
            raise RuntimeError("Foundation must expose four real distinct declared spatial features")
        projected = self.decoder.project_features(features)
        if self.fusion is not None:
            projected = tuple(level(semantic, high) for level, semantic in zip(self.fusion, projected))
        logits = self.decoder.forward_projected(projected, output_size=self.working_size)
        self.last_grids = dict(foundation=[list(value.shape[1:]) for value in features],
                               observed_hf_inputs=[list(value.shape[1:]) for value in bands] if bands else None,
                               detail_native=[list(value.shape[1:]) for value in high] if high else None,
                               decoder_inputs=[list(value.shape[1:]) for value in projected],
                               synthesis_levels=[level.last_grids for level in self.fusion]
                               if self.fusion is not None else None,
                               decoder=self.decoder.last_grids, logits=list(logits.shape[1:]))
        return logits

    @staticmethod
    def _counts(parameters):
        parameters = list(parameters)
        return dict(total=sum(p.numel() for p in parameters),
                    trainable=sum(p.numel() for p in parameters if p.requires_grad))

    def component_parameter_counts(self):
        projections = list(self.decoder.token_projections.parameters())
        projection_ids = {id(parameter) for parameter in projections}
        levels = [] if self.fusion is None else list(self.fusion)
        components = dict(
            foundation_base=[p for p in self.backbone.parameters() if not p.requires_grad],
            lora=[p for p in self.backbone.parameters() if p.requires_grad],
            semantic_projections=projections,
            hf_encoder=list(self.detail_encoder.parameters()) if self.detail_encoder is not None else [],
            channel_mixers=[p for level in levels if level.combine is not None for p in level.combine.parameters()],
            transposed_convolutions=[p for level in levels if level.upsample is not None
                                     for p in level.upsample.parameters()],
            coefficient_readouts=[p for level in levels if level.coefficient_readouts is not None
                                  for p in level.coefficient_readouts.parameters()],
            spatial_mixers=[p for level in levels for p in level.common_mix.spatial_mixer.parameters()],
            post_refinement=[p for level in levels for p in level.common_mix.post_refinement.parameters()],
            segdino_head=[p for p in self.decoder.parameters() if id(p) not in projection_ids])
        identities = [id(parameter) for parameters in components.values() for parameter in parameters]
        if len(identities) != len(set(identities)) or set(identities) != {id(p) for p in self.parameters()}:
            raise RuntimeError("Components must cover each registered shared parameter exactly once")
        result = {name: self._counts(parameters) for name, parameters in components.items()}
        result["total"] = {key: sum(value[key] for value in result.values())
                           for key in ("total", "trainable")}
        return result

    def parameter_counts(self):
        detailed = self.component_parameter_counts()
        result = {name: detailed[key] for name, key in (
            ("foundation", "foundation_base"), ("lora", "lora"), ("projection", "semantic_projections"),
            ("detail_encoder", "hf_encoder"), ("head", "segdino_head"))}
        result["synthesizer"] = {key: sum(detailed[name][key] for name in (
            "channel_mixers", "transposed_convolutions", "coefficient_readouts", "spatial_mixers", "post_refinement"))
            for key in ("total", "trainable")}
        result["total"] = detailed["total"]
        return result

    def metadata(self):
        has_hf = self.detail_encoder is not None
        return dict(study_version="wavelet_synthesis_v1", architecture_id=self.architecture_id,
                    normalization_policy=self.normalization_policy, method=self.method,
                    head="segdino_v2", synthesis_family=self.family, backbone=self.backbone.metadata(),
                    working_size=list(self.working_size), backbone_size=list(self.backbone_size),
                    decoder_grid_policy=self.decoder.grid_policy,
                    preprocessing=dict(mean=self.image_mean.flatten().tolist(), std=self.image_std.flatten().tolist(),
                                       rgb_scale=255, padding="zero in [0,1] working canvas",
                                       signed_mapping="2*x01-1 after padding" if not self.is_baseline else None,
                                       image_dwt=("signed orthonormal Haar; every image band w/4+0.5"
                                                  if not self.is_baseline else None),
                                       hf_invalid="raw coefficient zero -> mapped neutral 0.5" if has_hf else None,
                                       hf_mean_std=False if has_hf else None,
                                       learned_coefficients_remapped=False if self.option == "idwt" else None),
                    lf_input="ordinary RGB01" if self.is_baseline else "LL01 = LL_raw/4+0.5",
                    detail=self.detail_encoder.metadata() if self.detail_encoder is not None else None,
                    synthesis=[level.architecture() for level in self.fusion] if self.fusion is not None else None,
                    decoder=self.decoder.metadata(), boundary_aux=self.boundary_aux,
                    distillation=self.distillation,
                    initialization=dict(seed=self.seed, policy="isolated CPU RNG streams; data/global RNG preserved",
                                        backbone=11, common_head=23, hf_encoder=37 if has_hf else None,
                                        synthesis_levels=[101, 102, 103, 104] if self.fusion is not None else [],
                                        common_mix=[211, 212, 213, 214] if self.fusion is not None else []),
                    grids=self.last_grids, parameters=self.parameter_counts(),
                    component_parameters=self.component_parameter_counts())
