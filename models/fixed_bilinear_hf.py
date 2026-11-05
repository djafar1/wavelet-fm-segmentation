"""Fixed real-band interpolation ablation; all learned synthesis stays intact."""
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn

from .dwt import haar_dwt
from .feature_segmenter import initialization_stream
from .fusion import spatial_valid
from .wavelet_synthesis import WaveletSynthesisSegmenter
from .wavelet_hf28 import WaveletHF28Segmenter


STUDY_VERSION = "fixed_bilinear_hf_seed0_v1"
REFERENCES = {
    "fixed_bilinear_direct28": "cnn_c28_option_a_direct",
    "fixed_bilinear_fgrf28": "fgrf_cnn_b28_direct",
    "fixed_bilinear_idwt14": "b_cnn_c_idwt",
}


class FixedBilinearHFEncoder(nn.Module):
    """Three separate bands; channel j repeats source channel j modulo three."""
    def __init__(self, grid):
        super().__init__()
        if type(grid) is not int or grid not in (14, 28):
            raise ValueError("Fixed HF grid must be exactly 14 or 28")
        self.grid, self.last_dtypes = grid, None

    def forward(self, bands):
        if (not isinstance(bands, (tuple, list)) or len(bands) != 3
                or any(value.ndim != 4 or tuple(value.shape[1:]) != (3, 224, 224)
                       or value.dtype != torch.float32 for value in bands)
                or any(value.shape[0] != bands[0].shape[0] or value.device != bands[0].device
                       for value in bands)):
            raise ValueError("Fixed HF encoder requires three separate FP32 Bx3x224x224 bands")
        small = tuple(F.interpolate(value, size=(self.grid, self.grid), mode="bilinear",
                                    align_corners=False, antialias=True) for value in bands)
        indices = torch.arange(256, device=bands[0].device) % 3
        output = tuple(value.index_select(1, indices) for value in small)
        self.last_dtypes = dict(mapped=[str(x.dtype) for x in bands],
                                interpolated=[str(x.dtype) for x in small],
                                repeated=[str(x.dtype) for x in output])
        return output

    def metadata(self):
        return dict(kind="fixed_bilinear_repeat_v1", input_channels_per_band=3,
                    output_channels_per_band=256, band_order=["LH", "HL", "HH"],
                    grid=[self.grid, self.grid], mode="bilinear", align_corners=False,
                    antialias=True, channel_rule="output[j] = input[j % 3]",
                    channel_multiplicities=[86, 85, 85], trainable_parameters=0,
                    learned_features=False, normalization=False, activation=False,
                    amplitude_scaling=False, dtype_cast=False)


def canonical_hf_inputs(image, valid=None, *, neutral=False):
    """Zero raw HF, when requested, after FP32 DWT and before its fixed mapping."""
    if image.ndim != 4 or image.shape[1] != 3 or image.dtype != torch.float32:
        raise ValueError("Fixed HF study requires FP32 image-domain Haar inputs")
    with torch.autocast(device_type=image.device.type, enabled=False):
        geometry = spatial_valid(valid, tuple(image.shape[-2:]), image.shape[0], image.device)
        ll, *high = haar_dwt(2.0 * image * geometry[:, None] - 1.0)
        supported = F.avg_pool2d(geometry[:, None].float(), 2, 2) == 1
        high = tuple(value.masked_fill(~supported, 0.0) for value in high)
        if neutral:
            high = tuple(torch.zeros_like(value) for value in high)
        return ll / 4.0 + 0.5, tuple(value / 4.0 + 0.5 for value in high)


class FGRF28SynthesisLevel(nn.Module):
    """Original residual recipe, with the original isolated initialization streams."""
    def __init__(self, original, seed, index):
        super().__init__()
        self.option, self.has_hf, self.wide_channels = "fgrf_residual", True, 1024
        self.combine = self.coefficient_readouts = None
        self.upsample, self.common_mix = original.upsample, original.common_mix
        with initialization_stream(seed, 401 + index):
            self.hf_projection = nn.Conv2d(768, 256, 1, bias=False)
            self.residual_gate = nn.Conv2d(512, 256, 3, padding=1, bias=True)
            nn.init.zeros_(self.residual_gate.bias)
        self.last_grids = None

    def forward(self, semantic, bands):
        if (semantic.ndim != 4 or tuple(semantic.shape[1:]) != (256, 14, 14)
                or not isinstance(bands, (tuple, list)) or len(bands) != 3
                or any(value.shape != (semantic.shape[0], 256, 28, 28) for value in bands)):
            raise ValueError("FGRF28 needs semantic14 and three actual HF28 maps")
        low = self.upsample(semantic)
        detail = self.hf_projection(torch.cat(tuple(bands), dim=1))
        gate = torch.sigmoid(self.residual_gate(torch.cat((low, detail), dim=1)))
        result = self.common_mix(low + gate * detail)
        self.last_grids = dict(semantic=list(semantic.shape[1:]),
                               observed_hf=[list(x.shape[1:]) for x in bands],
                               aligned_low=list(low.shape[1:]),
                               aligned_hf=[list(x.shape[1:]) for x in bands],
                               HF_projection=list(detail.shape[1:]), gate=list(gate.shape[1:]),
                               output=list(result.shape[1:]), upsample_scope="LL_ONLY")
        return result

    def architecture(self):
        return dict(option="FGRF_RESIDUAL", has_hf=True, coefficient_readouts=None,
                    transpose=dict(channels=256, groups=1, kernel=4, stride=2, padding=1,
                                   bias=True, scope="LL_ONLY"),
                    HF_projection=dict(channels=[768, 256], kernel=1, bias=False),
                    residual_gate=dict(channels=[512, 256], kernel=3, padding=1,
                                       bias=True, initial_bias=0.0, activation="sigmoid"),
                    formula="L28 + sigmoid(Conv3x3(cat(L28,D_H))) * D_H",
                    common_mix="UNCHANGED Conv3x3/GN8/GELU -> R_i GN32", grids=self.last_grids)


def reference_config(config):
    """Constructor settings of the frozen CNN reference, not its trained weights."""
    aid = config.get("architecture_id")
    if (config.get("study_version") != STUDY_VERSION or aid not in REFERENCES
            or config.get("fixed_hf_reference") != REFERENCES[aid]
            or config.get("hf_input_policy", "canonical_hf01_v1") != "canonical_hf01_v1"
            or config.get("normalization_policy") != "canonical_allbands01_v1"
            or type(config["training"]["seed"]) is not int or config["training"]["seed"] != 0):
        raise ValueError("Fixed HF requires its explicit seed0 canonical reference identity")
    result = deepcopy(config)
    result.pop("fixed_hf_reference", None)
    result.pop("gate_design", None)
    result.pop("ungated_reference_architecture_id", None)
    idwt = aid == "fixed_bilinear_idwt14"
    fgrf = aid == "fixed_bilinear_fgrf28"
    result.update(study_version="wavelet_synthesis_v1" if idwt else "wavelet_hf28_v1",
                  architecture_id="b_cnn_c_idwt" if idwt else
                  "cnn_b28_option_a_direct" if fgrf else "cnn_c28_option_a_direct",
                  detail_encoder="cnn_c" if idwt else "cnn_b28" if fgrf else "cnn_c28",
                  gate_bias=-2.0)
    return result


def _initialize_reference(model, config, backbone):
    original = reference_config(config)
    (WaveletSynthesisSegmenter if config["architecture_id"] == "fixed_bilinear_idwt14"
     else WaveletHF28Segmenter).__init__(model, original, backbone)
    if config["architecture_id"] == "fixed_bilinear_fgrf28":
        model.fusion = nn.ModuleList(FGRF28SynthesisLevel(level, model.seed, index)
                                    for index, level in enumerate(model.fusion))


class FixedBilinearHFSegmenter(WaveletSynthesisSegmenter):
    def __init__(self, config, backbone=None, *, _keep_reference_encoder=False):
        _initialize_reference(self, config, backbone)
        self.fixed_architecture_id = config["architecture_id"]
        self.reference_architecture_id = config["fixed_hf_reference"]
        self.architecture_id = self.fixed_architecture_id
        self._keep_reference_encoder = _keep_reference_encoder
        self.hf_intervention, self.last_dtypes = "normal", None
        if not _keep_reference_encoder:
            self.detail_encoder = FixedBilinearHFEncoder(
                14 if config["architecture_id"] == "fixed_bilinear_idwt14" else 28)

    def _image_band_inputs(self, image, valid=None):
        if self.training and self.hf_intervention != "normal":
            raise ValueError("HF-neutral intervention is VAL-only")
        result = canonical_hf_inputs(image, valid, neutral=self.hf_intervention == "neutral")
        self._mapped_dtypes = [str(value.dtype) for value in result[1]]
        return result

    def set_hf_intervention(self, mode="normal"):
        if mode not in {"normal", "neutral"} or (self.training and mode != "normal"):
            raise ValueError("Only normal training or explicit evaluation-only HF-neutral is allowed")
        self.hf_intervention = mode
        return self

    def train(self, mode=True):
        if mode and getattr(self, "hf_intervention", "normal") != "normal":
            raise ValueError("Reset HF-neutral intervention before training")
        return super().train(mode)

    def forward(self, image, valid=None, **kwargs):
        seen = []
        def capture(module, args):
            semantic, high = args
            seen.append(dict(semantic=str(semantic.dtype), hf=[str(x.dtype) for x in high]))
        handles = [level.register_forward_pre_hook(capture) for level in self.fusion]
        try:
            result = super().forward(image, valid, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
        encoded = getattr(self.detail_encoder, "last_dtypes", None)
        self.last_dtypes = dict(hf_mapping=self._mapped_dtypes,
                                hf_encoder=encoded, fusion_inputs=seen,
                                hf_intervention=self.hf_intervention)
        return result

    def component_parameter_counts(self):
        if self.fixed_architecture_id != "fixed_bilinear_fgrf28":
            return super().component_parameter_counts()
        projections = list(self.decoder.token_projections.parameters())
        projection_ids = {id(p) for p in projections}
        levels = list(self.fusion)
        components = dict(
            foundation_base=[p for p in self.backbone.parameters() if not p.requires_grad],
            lora=[p for p in self.backbone.parameters() if p.requires_grad],
            semantic_projections=projections, hf_encoder=list(self.detail_encoder.parameters()),
            channel_mixers=[], transposed_convolutions=[p for x in levels for p in x.upsample.parameters()],
            coefficient_readouts=[], spatial_mixers=[p for x in levels for p in x.common_mix.spatial_mixer.parameters()],
            post_refinement=[p for x in levels for p in x.common_mix.post_refinement.parameters()],
            segdino_head=[p for p in self.decoder.parameters() if id(p) not in projection_ids],
            hf_residual_projections=[p for x in levels for p in x.hf_projection.parameters()],
            residual_gates=[p for x in levels for p in x.residual_gate.parameters()])
        ids = [id(p) for values in components.values() for p in values]
        if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in self.parameters()}:
            raise RuntimeError("Each parameter must belong to exactly one component")
        result = {name: self._counts(values) for name, values in components.items()}
        result["total"] = {k: sum(v[k] for v in result.values()) for k in ("total", "trainable")}
        return result

    def parameter_counts(self):
        result = super().parameter_counts()
        if self.fixed_architecture_id == "fixed_bilinear_fgrf28":
            components = self.component_parameter_counts()
            for key in ("total", "trainable"):
                result["synthesizer"][key] += sum(components[name][key] for name in (
                    "hf_residual_projections", "residual_gates"))
        return result

    def metadata(self):
        result = super().metadata()
        result.update(study_version=STUDY_VERSION, architecture_id=self.fixed_architecture_id,
                      fixed_hf_reference=self.reference_architecture_id,
                      hf_input_policy="canonical_hf01_v1", hf_feature_grid=[self.detail_encoder.grid] * 2
                      if not self._keep_reference_encoder else ([14, 14] if self.option == "idwt" else [28, 28]),
                      fusion_option="FGRF_RESIDUAL" if self.fixed_architecture_id == "fixed_bilinear_fgrf28"
                      else "IDWT14" if self.option == "idwt" else "A_DIRECT28",
                      hf_encoder_replacement=not self._keep_reference_encoder,
                      initialization_identity_claim="all non-HF tensors equal a fresh matching CNN reference",
                      historical_models_modified=False)
        result["preprocessing"].update(hf_input_dtype="FP32; no added HF encoder cast",
                                        hf_invalid="raw coefficient zero before canonical remap; neutral 0.5")
        if self.fixed_architecture_id == "fixed_bilinear_fgrf28":
            result["initialization"].update(gates=[401, 402, 403, 404])
        return result


def build_fixed_hf_reference(config, backbone=None):
    """Technical fresh-CNN comparison only; never load a trained segmentation model."""
    return FixedBilinearHFSegmenter(config, backbone, _keep_reference_encoder=True)


def read_fixed_checkpoint(path, model, config=None, state=None):
    """Explicit new-variant identity admission before the unchanged engine loader.

    The operational resume entry point must call this admission before invoking
    the legacy engine's train/resume path; that historical engine is unmodified.
    """
    from engine import checkpoint_state, read_checkpoint, runtime_source_sha256
    state = checkpoint_state(path) if state is None else state
    metadata = model.metadata()
    identities = (metadata, state["model_metadata"], state["config"])
    for key in ("study_version", "architecture_id", "fixed_hf_reference", "normalization_policy"):
        if metadata.get(key) is None or any(value.get(key) != metadata[key] for value in identities[1:]):
            raise ValueError(f"Fixed HF checkpoint {key} differs from the explicit model")
    if (metadata["study_version"] != STUDY_VERSION
            or state["config"].get("detail_encoder") != "fixed_bilinear"
            or state["model_metadata"].get("detail", {}).get("kind") != "fixed_bilinear_repeat_v1"
            or state.get("format_version") != 3
            or state.get("runtime_source_sha256") != runtime_source_sha256()):
        raise ValueError("Fixed HF checkpoint requires its exact variant and runtime source")
    return read_checkpoint(path, model, config=config, state=state)


build_fixed_bilinear_segmenter = FixedBilinearHFSegmenter
