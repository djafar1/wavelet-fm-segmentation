"""Frequency-separated biomedical segmentation models."""

from .segmenter import Segmenter

def build_segmenter(config, backbone=None):
    """Keep historical models unchanged; select the explicit new head version."""
    if config.get("study_version") in {"direct_hf_ag_v1", "direct_hf_ag_frozen_v1"}:
        from .direct_hf_ag import DirectHFSegmenter
        return DirectHFSegmenter(config, backbone)
    if config.get("study_version") == "fgrf28_multiscale_v1":
        from .hf_multiscale import MultiscaleFGRF
        return MultiscaleFGRF(config, backbone)
    if config.get("study_version") == "fixed_bilinear_hf_seed0_v1":
        from .fixed_bilinear_hf import build_fixed_bilinear_segmenter
        return build_fixed_bilinear_segmenter(config, backbone)
    if config.get("study_version") == "wavelet_hf_centered_v1":
        from .wavelet_centered import build_centered_segmenter
        return build_centered_segmenter(config, backbone)
    if config.get("hf_input_policy", "canonical_hf01_v1") != "canonical_hf01_v1":
        raise ValueError("Centered HF input policy requires its explicit centered study")
    if config.get("study_version") == "wavelet_hf28_v1":
        from .wavelet_hf28 import WaveletHF28Segmenter
        return WaveletHF28Segmenter(config, backbone)
    if config.get("study_version") == "wavelet_synthesis_v1":
        from .wavelet_synthesis import WaveletSynthesisSegmenter
        return WaveletSynthesisSegmenter(config, backbone)
    if config.get("head", "legacy") == "segdino_v2":
        from .feature_segmenter import SegDINOFeatureSegmenter
        return SegDINOFeatureSegmenter(config, backbone)
    return Segmenter(config, backbone)


__all__ = ["Segmenter", "build_segmenter"]
