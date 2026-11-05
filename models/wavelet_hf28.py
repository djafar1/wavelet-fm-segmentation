"""Native HF28 features with LL-only transpose and Direct28 Option A fusion.

The earlier wavelet synthesis implementation is imported without changing its
constructors, normalization, checkpoint metadata or forward semantics.
"""

import torch
from torch import nn

from .backbone import Backbone
from .feature_segmenter import initialization_stream
from .wavelet_synthesis import (
    BAND_NAMES, HF_PARAMETER_COUNTS, BandSeparatedHFEncoder, CommonMix28,
    WaveletSynthesisSegmenter, ResidualBandCNN, UltralightBandCNN, image_band_inputs,
)
from .segdino_v2 import SegDINOv2Head


ARCHITECTURES = (
    "cnn_a28_option_a_direct", "cnn_b28_option_a_direct", "cnn_c28_option_a_direct",
)


class UltralightBandCNN28(UltralightBandCNN):
    """CNN-A14's identical layers/weights; only the final depthwise stride differs."""
    def __init__(self):
        super().__init__()
        self.blocks[-1][0].stride = (1, 1)


class ResidualBandCNN28(ResidualBandCNN):
    """CNN-B14's identical layers/weights; only the final dense stride differs."""
    def __init__(self):
        super().__init__()
        self.downsamplers[-1][0].stride = (1, 1)


class BandSeparatedHF28Encoder(BandSeparatedHFEncoder):
    """Keep three actual band passes and exactly the historical CNN parameter count."""
    def __init__(self, kind):
        nn.Module.__init__(self)
        if kind not in HF_PARAMETER_COUNTS:
            raise ValueError("Expected cnn_a, cnn_b or cnn_c for native HF28")
        self.kind, self.reference_kind = kind + "28", kind
        self.shared = (UltralightBandCNN28() if kind == "cnn_a" else
                       ResidualBandCNN28() if kind == "cnn_b" else None)
        self.branches = (nn.ModuleList(ResidualBandCNN28() for _ in BAND_NAMES)
                         if kind == "cnn_c" else None)
        actual = sum(parameter.numel() for parameter in self.parameters())
        if actual != HF_PARAMETER_COUNTS[kind]:
            raise RuntimeError(f"Native HF28 parameter contract failed: {actual}")
        self.last_grids = None

    def forward(self, bands):
        if not isinstance(bands, (tuple, list)) or len(bands) != 3:
            raise ValueError("HF28 requires separate observed LH, HL and HH tensors")
        reference = bands[0]
        if any(band.ndim != 4 or tuple(band.shape[1:]) != (3, 224, 224)
               or band.shape != reference.shape or band.device != reference.device
               or band.dtype != reference.dtype or not band.is_floating_point()
               for band in bands):
            raise ValueError("Each HF28 input must be a matching floating Bx3x224x224 band")
        outputs = tuple((self.shared if self.shared is not None else self.branches[index])(band)
                        for index, band in enumerate(bands))
        if (len({value.data_ptr() for value in outputs}) != 3
                or any(tuple(value.shape[1:]) != (256, 28, 28) for value in outputs)):
            raise RuntimeError("HF28 must retain three distinct native Bx256x28x28 outputs")
        self.last_grids = dict(inputs=[list(value.shape[1:]) for value in bands],
                               outputs=[list(value.shape[1:]) for value in outputs])
        return outputs

    def metadata(self):
        result = super().metadata()
        result.update(architecture_version="native_hf28_final_stride1_v1",
                      reference_kind=self.reference_kind,
                      reference_encoder_grid=[14, 14], native_output_grid=[28, 28],
                      stage_strides=[2, 2, 2, 1],
                      stage_grids=[[112, 112], [56, 56], [28, 28], [28, 28]],
                      changed_operation="only final downsampler stride2 -> stride1",
                      unchanged_learned_layers_and_parameter_count=True)
        return result


class Direct28SynthesisLevel(nn.Module):
    """Upsample LL only, concatenate actual HF28, reduce at28, then CommonMix28."""
    def __init__(self, common_mix=None):
        super().__init__()
        self.option, self.has_hf, self.wide_channels = "direct28", True, 1024
        # Preserve the A-early construction/RNG order for these same-shaped
        # learned tensors; the forward connectivity is explicitly Direct28.
        self.combine = nn.Sequential(
            nn.Conv2d(1024, 256, 1, bias=False), nn.GroupNorm(8, 256), nn.GELU())
        self.upsample = nn.ConvTranspose2d(256, 256, 4, stride=2, padding=1,
                                         groups=1, bias=True)
        self.coefficient_readouts = None
        self.common_mix = CommonMix28() if common_mix is None else common_mix
        self.last_grids = None

    def forward(self, semantic, bands):
        if (semantic.ndim != 4 or tuple(semantic.shape[1:]) != (256, 14, 14)
                or not semantic.is_floating_point()):
            raise ValueError("Direct28 LL semantic input must be floating Bx256x14x14")
        if (not isinstance(bands, (tuple, list)) or len(bands) != 3
                or any(band.shape != (semantic.shape[0], 256, 28, 28)
                       or band.device != semantic.device or not band.is_floating_point()
                       for band in bands)):
            raise ValueError("Direct28 needs three actual matching native Bx256x28x28 HF features")
        low28 = self.upsample(semantic)
        # Native autocast may yield different floating dtypes in the two
        # branches. Use normal torch promotion; do not force quantization.
        concatenated = torch.cat((low28, *bands), dim=1)
        reduced = self.combine(concatenated)
        result = self.common_mix(reduced)
        if result.shape != (semantic.shape[0], 256, 28, 28):
            raise RuntimeError("Direct28 must deliver Bx256x28x28")
        self.last_grids = dict(semantic=list(semantic.shape[1:]),
                               observed_hf=[list(value.shape[1:]) for value in bands],
                               upsample_scope="LL_ONLY", upsampled=list(low28.shape[1:]),
                               ll_upsampled=list(low28.shape[1:]),
                               concatenated=list(concatenated.shape[1:]),
                               reduced=list(reduced.shape[1:]), output=list(result.shape[1:]))
        return result

    def architecture(self):
        return dict(option="direct28", has_hf=True, wide_channels=1024,
                    observed_hf_grid=[28, 28], semantic_input_grid=[14, 14],
                    operation_order=["transpose_LL_only", "concat_LL_LH_HL_HH_at28",
                                     "channel_reduction_at28", "CommonMix28"],
                    coefficient_readouts=None,
                    transpose=dict(scope="LL_ONLY", channels=256, groups=1, kernel=4,
                                   stride=2, padding=1, bias=True,
                                   weight_shape=list(self.upsample.weight.shape)),
                    channel_mixer=dict(channels=[1024, 256], kernel=1, grid=[28, 28],
                                       bias=False, group_norm_groups=8, activation="GELU"),
                    channel_mixer_bias=False, channel_mixer_gn_groups=8,
                    concatenation_order=["LL", "LH", "HL", "HH"],
                    common_mix="Conv3x3(256,256,bias=False) -> GN8 -> GELU -> unchanged R_i GN32",
                    latent_coefficients_remapped=False, grids=self.last_grids,
                    trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad))


class WaveletHF28Segmenter(WaveletSynthesisSegmenter):
    """New constructor/version; reuse the exact accepted preprocessing/head forward."""
    def __init__(self, config, backbone=None):
        nn.Module.__init__(self)
        self.architecture_id = config.get("architecture_id")
        if config.get("study_version") != "wavelet_hf28_v1" or self.architecture_id not in ARCHITECTURES:
            raise ValueError("Expected exactly the three native-HF28 Direct28 architectures")
        self.is_baseline = self.is_ll_only = False
        self.method, self.option, self.family = "wavelet", "direct28", "transpose"
        self.normalization_policy = config.get("normalization_policy")
        self.working_size, self.backbone_size = tuple(config["working_size"]), tuple(config["backbone_size"])
        self.image_channels, self.seed = config["image_channels"], config["training"]["seed"]
        if (self.normalization_policy != "canonical_allbands01_v1"
                or config["method"] != "wavelet" or config["synthesis_family"] != "transpose"
                or config.get("head") != "segdino_v2" or self.working_size != (448, 448)
                or self.backbone_size != (224, 224) or self.image_channels != 3
                or list(config["feature_layers"]) != [2, 5, 8, 11]):
            raise ValueError("HF28 requires the fixed LL224/DINO, all-band mapping and four-level head geometry")
        with initialization_stream(self.seed, 11):
            self.backbone = backbone if backbone is not None else Backbone(
                profile=config["backbone"], checkpoint=config["checkpoint"],
                feature_layers=config["feature_layers"], adapter=config["adapter"], lora=config["lora"])
        if tuple(self.backbone.out_channels) != (768, 768, 768, 768) or self.backbone.patch_size != 16:
            raise ValueError("HF28 requires four distinct genuine ViT-B/16 intermediate features")
        normalization = self.backbone.metadata()["normalization"]
        mean, std = normalization["mean"], normalization["std"]
        if mean != [0.485, 0.456, 0.406] or std != [0.229, 0.224, 0.225]:
            raise ValueError("HF28 requires the unchanged DINOv3 LVD fixed RGB normalization")
        self.register_buffer("image_mean", torch.tensor(mean).reshape(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(std).reshape(1, 3, 1, 1))
        with initialization_stream(self.seed, 23):
            self.decoder = SegDINOv2Head(tuple(self.backbone.out_channels), 256, 1, use_group_norm=True)
        kind = "cnn_" + self.architecture_id.split("_")[1][0]
        if (config.get("detail_encoder") != kind + "28"
                or config.get("hf_readout") != "direct"
                or config.get("reduction_stage") != "direct28" or self.seed != 0):
            raise ValueError("HF28 requires its explicit native encoder, Direct28 route and seed0")
        with initialization_stream(self.seed, 37):
            self.detail_encoder = BandSeparatedHF28Encoder(kind)
        levels = []
        for index in range(4):
            with initialization_stream(self.seed, 211 + index):
                common_mix = CommonMix28()
            with initialization_stream(self.seed, 101 + index):
                levels.append(Direct28SynthesisLevel(common_mix=common_mix))
        self.fusion = nn.ModuleList(levels)
        self.lf_projection = self.detail_readout = self.distillation_head = None
        self.detail_readout_kind = "none"
        self.boundary_aux, self.distillation = dict(config["boundary_aux"]), dict(config["distillation"])
        if self.boundary_aux["coefficient"] or self.distillation["enabled"]:
            raise ValueError("HF28 has no boundary auxiliary, teacher or extra loss")
        self.last_grids = None

    def metadata(self):
        result = super().metadata()
        result.update(study_version="wavelet_hf28_v1", fusion_option="A_DIRECT28",
                      hf_feature_grid=[28, 28], semantic_feature_grid=[14, 14],
                      reference_study="wavelet_synthesis_v1",
                      historical_models_modified=False,
                      ablation_scope="final CNN stride and fusion location/connectivity differ; not resolution-only")
        return result


__all__ = ["ARCHITECTURES", "UltralightBandCNN28", "ResidualBandCNN28",
           "BandSeparatedHF28Encoder", "Direct28SynthesisLevel", "WaveletHF28Segmenter",
           "image_band_inputs"]
