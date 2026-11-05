"""Fresh centered-HF input policy; canonical learned modules remain unchanged."""
from copy import deepcopy

import torch
import torch.nn.functional as F

from .dwt import haar_dwt
from .fusion import spatial_valid
from .wavelet_synthesis import ARCHITECTURES as AB_ARCHITECTURES, WaveletSynthesisSegmenter
from .wavelet_hf28 import ARCHITECTURES as HF28_ARCHITECTURES, WaveletHF28Segmenter

STUDY_VERSION = "wavelet_hf_centered_v1"
NORMALIZATION_POLICY = "ll01_hfcentered_raw_over4_v1"
HF_INPUT_POLICY = "centered_raw_over4_v1"
ARCHITECTURES = tuple(a for a in AB_ARCHITECTURES if a not in {"rgb448", "ll224_early", "ll224_late"}) + HF28_ARCHITECTURES


def centered_image_band_inputs(image, valid=None):
    """Form HF directly from raw FP32 Haar; preserve the canonical LL expression."""
    if image.ndim != 4 or image.shape[1] != 3 or image.dtype != torch.float32:
        raise ValueError("Centered HF requires the genuine FP32 RGB canvas before CNN autocast")
    with torch.autocast(device_type=image.device.type, enabled=False):
        geometry = spatial_valid(valid, tuple(image.shape[-2:]), image.shape[0], image.device)
        canvas = image * geometry[:, None]
        ll, lh, hl, hh = haar_dwt(2.0 * canvas - 1.0)
        coefficient_valid = F.avg_pool2d(geometry[:, None].float(), 2, 2) == 1
        return ll / 4.0 + 0.5, tuple(
            band.masked_fill(~coefficient_valid, 0.0) / 4.0 for band in (lh, hl, hh))


def canonical_reference_config(config):
    """A private construction copy only; never mutates saved scientific settings."""
    if (config.get("study_version") != STUDY_VERSION or config.get("architecture_id") not in ARCHITECTURES
            or config.get("hf_input_policy") != HF_INPUT_POLICY
            or config.get("normalization_policy") != NORMALIZATION_POLICY
            or type(config["training"]["seed"]) is not int or config["training"]["seed"] != 0):
        raise ValueError("Expected the explicit finite centered-HF seed0 policy")
    reference = deepcopy(config)
    reference.update(study_version="wavelet_hf28_v1" if config["architecture_id"] in HF28_ARCHITECTURES else "wavelet_synthesis_v1",
                     normalization_policy="canonical_allbands01_v1", hf_input_policy="canonical_hf01_v1")
    return reference


class _CenteredInputPolicy:
    _image_band_inputs = staticmethod(centered_image_band_inputs)

    def _set_centered_policy(self):
        self.normalization_policy = NORMALIZATION_POLICY
        self.hf_input_policy = HF_INPUT_POLICY

    def metadata(self):
        result = super().metadata()
        reference_study = result["study_version"]
        result.update(study_version=STUDY_VERSION, normalization_policy=NORMALIZATION_POLICY,
                      hf_input_policy=HF_INPUT_POLICY, reference_study=reference_study,
                      historical_models_modified=False,
                      ablation_scope="HF input offset only; unchanged same-architecture canonical topology")
        result["preprocessing"].update(
            image_dwt="signed orthonormal Haar; LL raw/4+0.5; HF raw/4 in FP32",
            hf_input_policy=HF_INPUT_POLICY, hf_invalid="raw coefficient zero -> centered neutral 0",
            hf_mean_std=False, hf_input_dtype="FP32 before native CNN autocast")
        result["detail"]["input_policy"] = "observed raw Haar / 4; raw invalid HF zero -> neutral 0; FP32 before CNN autocast"
        return result


class CenteredWaveletSynthesisSegmenter(_CenteredInputPolicy, WaveletSynthesisSegmenter):
    def __init__(self, config, backbone=None):
        reference = canonical_reference_config(config)
        if config["architecture_id"] in HF28_ARCHITECTURES:
            raise ValueError("Native HF28 requires its exact centered HF28 constructor")
        super().__init__(reference, backbone)
        self._set_centered_policy()


class CenteredWaveletHF28Segmenter(_CenteredInputPolicy, WaveletHF28Segmenter):
    def __init__(self, config, backbone=None):
        reference = canonical_reference_config(config)
        if config["architecture_id"] not in HF28_ARCHITECTURES:
            raise ValueError("HF14 requires its exact centered HF14 constructor")
        super().__init__(reference, backbone)
        self._set_centered_policy()


def build_centered_segmenter(config, backbone=None):
    cls = CenteredWaveletHF28Segmenter if config.get("architecture_id") in HF28_ARCHITECTURES else CenteredWaveletSynthesisSegmenter
    return cls(config, backbone)
