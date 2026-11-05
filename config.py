"""Small, strict YAML configuration and local path overrides."""
from copy import deepcopy
import math
from pathlib import Path

import yaml


WAVELET_SYNTHESIS_ARCHITECTURES = (
    "rgb448", "ll224_early", "ll224_late",
    "a_cnn_a_early", "a_cnn_a_late", "a_cnn_b_early", "a_cnn_b_late",
    "a_cnn_c_early", "a_cnn_c_late", "b_cnn_a_idwt", "b_cnn_b_idwt", "b_cnn_c_idwt",
)
WAVELET_HF28_ARCHITECTURES = (
    "cnn_a28_option_a_direct", "cnn_b28_option_a_direct", "cnn_c28_option_a_direct",
)
_STUDY_DEFAULTS = {"study_version": "legacy", "architecture_id": None,
                   "normalization_policy": "legacy"}


def read_yaml(path):
    with Path(path).open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def merge_config(base, overrides, prefix=""):
    result = deepcopy(base)
    for key, value in overrides.items():
        if key not in result:
            raise ValueError(f"Unknown configuration key: {prefix}{key}")
        if isinstance(result[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"Expected mapping: {prefix}{key}")
            result[key] = merge_config(result[key], value, f"{prefix}{key}.")
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path, paths=None, overrides=None):
    path = Path(path).resolve()
    supplied = read_yaml(path)
    base_name = supplied.pop("base", None)
    defaults = read_yaml(Path(__file__).parent / "configs/base.yaml")
    if base_name:
        base = read_yaml(path.parent / base_name)
        if "base" in base:
            raise ValueError("Only one shared base configuration is supported")
        defaults = merge_config(defaults, base)
    config = merge_config(defaults, supplied)
    if paths:
        config = merge_config(config, read_yaml(paths))
    if overrides:
        config = merge_config(config, overrides)
    validate_config(config)
    return config


def saved_config(values, legacy=False):
    """Resolve saved settings without reinterpreting a legacy metric policy."""
    values = deepcopy(values)
    if legacy:
        values.setdefault("task", {}).setdefault("empty_policy", "include_both_empty")
        values.setdefault("training", {}).setdefault("selection_metric", "dice_include_empty")
    config = merge_config(read_yaml(Path(__file__).parent / "configs/base.yaml"), values)
    return validate_config(config)


def experiment_settings(config):
    """Storage locations do not define an experiment's numerical protocol."""
    result = deepcopy(config)
    result["checkpoint"] = None
    result["data"]["root"] = result["data"]["manifest"] = None
    result["output"]["root"] = None
    if "distillation" in result:
        result["distillation"]["cache_manifest"] = None
    # Omit the canonical new default independently for ALL historical studies.
    if result.get("hf_input_policy", "canonical_hf01_v1") == "canonical_hf01_v1":
        result.pop("hf_input_policy", None)
    for key in ("fixed_hf_reference", "gate_design", "ungated_reference_architecture_id"):
        if result.get(key) is None:
            result.pop(key, None)
    # New schema defaults must not alter historical checkpoint protocol hashes.
    # New studies retain all three fields: their normalization is scientifically distinct.
    if all(result.get(key, default) == default for key, default in _STUDY_DEFAULTS.items()):
        for key in _STUDY_DEFAULTS:
            result.pop(key, None)
    return result


def relocate_config(config, paths=None):
    """Only storage paths, or an explicit missing legacy input declaration."""
    overrides = read_yaml(paths) if isinstance(paths, (str, Path)) else (paths or {})
    for key, value in overrides.items():
        allowed = {"root", "manifest", "input_convention"} if key == "data" else {"root"} if key == "output" else None
        if key not in {"checkpoint", "data", "output"} or (allowed is not None and (
                not isinstance(value, dict) or set(value) - allowed)):
            raise ValueError("Run overrides permit storage paths only, not experimental settings")
        if key == "data" and "input_convention" in value and config["data"]["input_convention"] not in (
                None, value["input_convention"]):
            raise ValueError("Input convention is part of the saved experiment")
    return validate_config(merge_config(config, overrides))


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _positive(value, name, integer=False):
    if _number(value, name) <= 0:
        raise ValueError(f"{name} must be positive")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")


def _validate_wavelet_synthesis(config):
    """Bind each of the twelve routes to the approved fresh 200-epoch protocol."""
    architecture = config["architecture_id"]
    if not isinstance(architecture, str) or architecture not in WAVELET_SYNTHESIS_ARCHITECTURES:
        raise ValueError("wavelet_synthesis_v1 requires one of the twelve fixed architecture_id values")
    rgb = architecture == "rgb448"
    ll_only = architecture.startswith("ll224_")
    expected_method = "baseline" if rgb else "ll_only" if ll_only else "wavelet"
    expected_family = "none" if rgb else "idwt" if architecture.startswith("b_") else "transpose"
    expected_encoder = "none" if rgb or ll_only else "cnn_" + architecture.split("_")[2]
    expected_reduction = "late_grouped" if architecture.endswith("_late") else "early"
    expected_normalization = "rgb01_dino_once_v1" if rgb else "canonical_allbands01_v1"
    fixed = {
        "head": "segdino_v2", "backbone": "dinov3", "adapter": "lora",
        "method": expected_method, "synthesis_family": expected_family,
        "detail_encoder": expected_encoder, "detail_execution": "full", "detail_level": -1,
        "detail_size": [224, 224] if expected_method == "wavelet" else None,
        "normalization_policy": expected_normalization,
        "hf_readout": "separate", "reduction_stage": expected_reduction,
        "fusion": "concat", "fusion_placement": "coarse", "hf_gain": 1.0,
        "max_hf_grid": [28, 28],
    }
    for name, value in fixed.items():
        if config[name] != value:
            raise ValueError(f"wavelet_synthesis_v1 {architecture} requires {name}={value!r}")
    if config["preprocessing"] != {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}:
        raise ValueError("wavelet_synthesis_v1 fixes DINO mean/std once on LL or RGB only")
    task = config["task"]
    if any(task[key] != value for key, value in {
            "kind": "binary", "num_classes": 1, "ignore_index": -1,
            "include_background": False, "threshold": 0.5, "boundary_tolerance": 2,
            "bce_weight": 1.0, "dice_weight": 1.0, "empty_policy": "exclude_both_empty"}.items()):
        raise ValueError("wavelet_synthesis_v1 fixes binary BCE+Dice and native-grid evaluation conventions")
    data = config["data"]
    if any(data[key] != value for key, value in {
            "input_convention": "uint8", "scale": 255, "offset": 0,
            "train_split": "train", "val_split": "validation",
            "augment": {"horizontal_flip": 0.5, "vertical_flip": 0.0, "rotate90": 0.0}}.items()):
        raise ValueError("wavelet_synthesis_v1 fixes uint8/255 inputs, train/validation and horizontal-flip augmentation")
    training = config["training"]
    fixed_training = {
        "batch_size": 8, "epochs": 200, "precision": "bf16", "lr": 0.0003,
        "warmup_epochs": 5, "validation_every": 5, "weight_decay": 0.05,
        "min_lr": 0.000001, "grad_clip": 1.0, "deterministic": True,
        "cpu_threads": 2, "selection_metric": "dice_gt_positive",
    }
    if any(training[key] != value for key, value in fixed_training.items()):
        raise ValueError("wavelet_synthesis_v1 requires the fixed full200/B8/BF16 optimizer/scheduler/validation protocol")
    if type(training["seed"]) is not int or training["seed"] not in {0, 1}:
        raise ValueError("wavelet_synthesis_v1 admits exactly training seeds 0 and 1")
    rates = training["component_lrs"]
    if rates["backbone"] != 0.0001 or any(
            rates[key] not in (None, 0.0003) for key in ("lf_projection", "detail_encoder", "fusion", "decoder")):
        raise ValueError("wavelet_synthesis_v1 fixes LoRA LR1e-4 and external-module LR3e-4")
    if config["refinement"]["kind"] != "none" or config["refinement"]["gated"] is not False:
        raise ValueError("wavelet_synthesis_v1 does not admit additional refinement or gating")


def _validate_wavelet_hf28(config):
    """Admit only three native-HF28 Direct28 routes, with the old fixed recipe.

    The reference copy is used only to validate shared protocol settings. The
    saved HF28 configuration and its experiment identity remain unchanged.
    """
    architecture = config["architecture_id"]
    if not isinstance(architecture, str) or architecture not in WAVELET_HF28_ARCHITECTURES:
        raise ValueError("wavelet_hf28_v1 requires one of the three fixed architecture_id values")
    letter = architecture[4]
    fixed = {"detail_encoder": f"cnn_{letter}28", "hf_readout": "direct",
             "reduction_stage": "direct28", "method": "wavelet",
             "synthesis_family": "transpose", "normalization_policy": "canonical_allbands01_v1"}
    for name, value in fixed.items():
        if config[name] != value:
            raise ValueError(f"wavelet_hf28_v1 {architecture} requires {name}={value!r}")
    if type(config["training"]["seed"]) is not int or config["training"]["seed"] != 0:
        raise ValueError("wavelet_hf28_v1 admits exactly seed 0; seed 1 is not authorized")
    reference = deepcopy(config)
    reference.update(study_version="wavelet_synthesis_v1", architecture_id=f"a_cnn_{letter}_early",
                     detail_encoder=f"cnn_{letter}", hf_readout="separate", reduction_stage="early")
    _validate_wavelet_synthesis(reference)



def _validate_wavelet_centered(config):
    architecture = config["architecture_id"]
    allowed = tuple(a for a in WAVELET_SYNTHESIS_ARCHITECTURES if a not in {"rgb448", "ll224_early", "ll224_late"}) + WAVELET_HF28_ARCHITECTURES
    if (architecture not in allowed or config.get("hf_input_policy") != "centered_raw_over4_v1"
            or config.get("normalization_policy") != "ll01_hfcentered_raw_over4_v1"
            or type(config["training"]["seed"]) is not int or config["training"]["seed"] != 0):
        raise ValueError("Centered HF admits exactly twelve original HF topologies, its explicit policies and seed0")
    reference = deepcopy(config)
    reference.update(normalization_policy="canonical_allbands01_v1", hf_input_policy="canonical_hf01_v1",
                     study_version="wavelet_hf28_v1" if architecture in WAVELET_HF28_ARCHITECTURES else "wavelet_synthesis_v1")
    (_validate_wavelet_hf28 if architecture in WAVELET_HF28_ARCHITECTURES else _validate_wavelet_synthesis)(reference)


def _validate_fixed_bilinear_hf(config):
    references = {"fixed_bilinear_direct28": "cnn_c28_option_a_direct",
                  "fixed_bilinear_fgrf28": "fgrf_cnn_b28_direct",
                  "fixed_bilinear_idwt14": "b_cnn_c_idwt"}
    aid = config.get("architecture_id")
    if (aid not in references or config.get("fixed_hf_reference") != references[aid]
            or config.get("detail_encoder") != "fixed_bilinear"
            or config.get("hf_input_policy") != "canonical_hf01_v1"
            or config.get("normalization_policy") != "canonical_allbands01_v1"
            or type(config["training"]["seed"]) is not int or config["training"]["seed"] != 0):
        raise ValueError("Fixed bilinear HF requires its explicit canonical seed0 reference")
    fgrf, idwt = aid == "fixed_bilinear_fgrf28", aid == "fixed_bilinear_idwt14"
    if fgrf and config.get("gate_bias") != 0.0:
        raise ValueError("Fixed FGRF must retain the original zero gate bias")
    if any(config.get(k) is not None for k in ("gate_design", "ungated_reference_architecture_id")):
        raise ValueError("Historical gated-study fields stay null; the new fixed HF reference binds FGRF")
    reference = deepcopy(config)
    reference.update(study_version="wavelet_synthesis_v1" if idwt else "wavelet_hf28_v1",
                     architecture_id="b_cnn_c_idwt" if idwt else
                     "cnn_b28_option_a_direct" if fgrf else "cnn_c28_option_a_direct",
                     detail_encoder="cnn_c" if idwt else "cnn_b28" if fgrf else "cnn_c28",
                     gate_bias=-2.0, fixed_hf_reference=None, gate_design=None,
                     ungated_reference_architecture_id=None)
    (_validate_wavelet_synthesis if idwt else _validate_wavelet_hf28)(reference)


def _validate_direct_hf_ag(config):
    """Isolated A-G admission; reuse the original strict training recipe."""
    arms = ("A_rgb448", "B_rgb224", "C_ll_only", "D_early_raw9",
            "E_early_energy3", "F_late_raw9", "G_late_energy3")
    aid = config.get("architecture_id")
    frozen = config.get("study_version") == "direct_hf_ag_frozen_v1"
    if config.get("adapter") != ("none" if frozen else "lora"):
        raise ValueError("A-G adaptation must match its explicit study version")
    if aid not in arms or type(config["training"]["seed"]) is not int or config["training"]["seed"] != 0:
        raise ValueError("Direct HF A-G requires one declared arm and seed0")
    rgb = aid[0] in "AB"
    fixed = dict(backbone_size=[448, 448] if aid[0] == "A" else [224, 224],
                 method="baseline" if rgb else "ll_only" if aid[0] == "C" else "wavelet",
                 synthesis_family="none", detail_encoder="none", detail_size=None,
                 normalization_policy="rgb01_dino_once_v1" if rgb else "ll01_hf_signed_raw_v1",
                 hf_input_policy="rgb01_dino_once_v1" if rgb else "ll01_hf_signed_raw_v1",
                 gate_bias=-2.0, fixed_hf_reference=None, gate_design=None,
                 ungated_reference_architecture_id=None)
    for key, value in fixed.items():
        if config.get(key) != value:
            raise ValueError(f"Direct HF {aid} requires {key}={value!r}")
    # Validate all untouched recipe/schema fields against the original RGB arm.
    # Only the declared external architecture and normalization are adapted here.
    reference = deepcopy(config)
    reference.update(study_version="wavelet_synthesis_v1", architecture_id="rgb448",
                     backbone_size=[448, 448], method="baseline", synthesis_family="none",
                     normalization_policy="rgb01_dino_once_v1", hf_input_policy="canonical_hf01_v1")
    if frozen:
        reference["adapter"] = "lora"  # Validate the unchanged external training recipe.
    validate_config(reference)
    if config["training"]["device"] != "cuda":
        raise ValueError("Scientific A-G settings require native CUDA/BF16")


def validate_config(config):
    # Validate schema even for already-resolved configurations loaded from a run.
    defaults = read_yaml(Path(__file__).parent / "configs/base.yaml")
    merge_config(defaults, config)
    study = config.get("study_version", "legacy")
    if study in {"direct_hf_ag_v1", "direct_hf_ag_frozen_v1"}:
        _validate_direct_hf_ag(config)
        return config
    if study == "fgrf28_multiscale_v1":
        from models.hf_multiscale import VARIANTS, constructor_reference
        if config.get("architecture_id") not in VARIANTS or config.get("detail_encoder") != "cnn_b28":
            raise ValueError("Multiscale requires canonical CNN-B28 and an exact skip variant")
        if any(config.get(k) is not None for k in ("fixed_hf_reference", "gate_design", "ungated_reference_architecture_id")):
            raise ValueError("Historical identity fields must stay null")
        validate_config(constructor_reference(config))
        return config
    if not isinstance(study, str) or study not in {"legacy", "wavelet_synthesis_v1", "wavelet_hf28_v1", "wavelet_hf_centered_v1", "fixed_bilinear_hf_seed0_v1"}:
        raise ValueError("Unknown explicit study_version")
    fixed_hf = study == "fixed_bilinear_hf_seed0_v1"
    if not fixed_hf and any(config.get(k) is not None for k in (
            "fixed_hf_reference", "gate_design", "ungated_reference_architecture_id")):
        raise ValueError("Fixed HF identity fields require their explicit study version")
    centered = study == "wavelet_hf_centered_v1"
    policy = config.get("hf_input_policy", "canonical_hf01_v1")
    if not isinstance(policy, str) or policy not in {"canonical_hf01_v1", "centered_raw_over4_v1"} or (not centered and policy != "canonical_hf01_v1"):
        raise ValueError("HF input policy must match its explicit study")
    hf28 = (study == "wavelet_hf28_v1" or (centered and config.get("architecture_id") in WAVELET_HF28_ARCHITECTURES)
            or (fixed_hf and config.get("architecture_id") != "fixed_bilinear_idwt14"))
    wavelet_synthesis = fixed_hf or study in {"wavelet_synthesis_v1", "wavelet_hf28_v1", "wavelet_hf_centered_v1"}
    if fixed_hf:
        _validate_fixed_bilinear_hf(config)
    elif centered:
        _validate_wavelet_centered(config)
    elif hf28:
        _validate_wavelet_hf28(config)
    elif wavelet_synthesis:
        _validate_wavelet_synthesis(config)
    elif any(config.get(key, default) != default for key, default in _STUDY_DEFAULTS.items()):
        raise ValueError("architecture_id and normalization_policy require an explicit Wavelet study")
    head = config.get("head", "legacy")
    family = config.get("synthesis_family", "none")
    hf_readout = config.get("hf_readout", "separate")
    reduction_stage = config.get("reduction_stage", "early")
    if (not isinstance(hf_readout, str) or hf_readout not in {"separate", "shared", "direct"}
            or not isinstance(reduction_stage, str) or reduction_stage not in (
                {"direct28"} if hf28 else {"early", "late_grouped"})):
        raise ValueError("HF readout/reduction stage must match the explicit study version")
    if not wavelet_synthesis and (hf_readout != "separate" or reduction_stage != "early") and (
            head != "segdino_v2" or family != "transpose" or config["method"] != "wavelet"):
        raise ValueError("HF projector/reduction variants require observed wavelet transposed SegDINO-v2 synthesis")
    if not isinstance(head, str) or not isinstance(family, str) or head not in {"legacy", "segdino_v2"} or family not in {
            "none", "pixelshuffle", "transpose", "idwt", "attention_pixelshuffle"}:
        raise ValueError("Unknown head or feature-synthesis family")
    if head == "legacy" and family != "none":
        raise ValueError("Feature synthesis requires the explicitly selected SegDINO-v2 head")
    if head == "segdino_v2":
        ordinary = config["method"] == "baseline"
        if (config["working_size"] != [448, 448] or config["feature_layers"] != [2, 5, 8, 11]
                or config["image_channels"] != 3 or config["decoder_dim"] != 256
                or config["fusion_dim"] != 256 or config["adapter"] != "lora"
                or config["backbone_size"] != ([448, 448] if ordinary else [224, 224])
                or config["decoder_grid_policy"] != "backbone_relative"
                or config["detail_readout"] != "none" or config["refinement"]["kind"] != "none"
                or config["boundary_aux"]["coefficient"] != 0 or config["distillation"]["enabled"]
                or config["wavelet_lf"] != "ll"
                or config["task"]["kind"] != "binary" or config["task"]["num_classes"] != 1
                or config["lora"] != {"rank": 8, "alpha": 16, "dropout": 0.0, "blocks": None}
                or (ordinary and family != "none") or (not ordinary and family == "none")):
            raise ValueError("SegDINO-v2 requires its fixed four-level 448/224, width256, LoRA, no-auxiliary-loss contract")
        if not wavelet_synthesis and config["method"] in {"wavelet", "rgb_detail"} and (
                config["detail_encoder"] != "resnet18" or config["detail_execution"] != "prefix"
                or config["detail_level"] != 3 or config["detail_size"] != (
                    [224, 224] if config["method"] == "wavelet" else [448, 448])):
            raise ValueError("SegDINO-v2 detail uses ResNet18 physically through layer3 at its native input grid")
        if config["method"] == "rgb_detail" and family != "pixelshuffle":
            raise ValueError("The bounded RGB-detail control is pixelshuffle only")
    choices = {
        "method": {"baseline", "wavelet", "rgb_detail", "ll_only"},
        "backbone": {"dinov3", "meddinov3"}, "adapter": {"none", "lora"},
        "detail_encoder": ({"fixed_bilinear"} if fixed_hf else {"cnn_a28", "cnn_b28", "cnn_c28"} if hf28 else
                           {"none", "cnn_a", "cnn_b", "cnn_c"} if wavelet_synthesis else {
            "resnet18", "resnet34", "resnet50", "tiny_vit_5m_224", "tiny_vit_11m_224", "tiny_vit_21m_224"}),
        "fusion": {"add", "concat", "gated_cross_attention"},
        "fusion_placement": {"coarse", "fine"},
        "detail_execution": {"full", "prefix"},
        "wavelet_lf": {"ll", "rgb"},
    }
    for key, allowed in choices.items():
        if not isinstance(config[key], str) or config[key] not in allowed:
            raise ValueError(f"Invalid {key}: {config[key]}; expected {sorted(allowed)}")
    if (not isinstance(config.get("decoder_grid_policy", "backbone_relative"), str)
            or config.get("decoder_grid_policy", "backbone_relative") not in {"backbone_relative", "working_relative"}):
        raise ValueError("decoder_grid_policy must be backbone_relative or working_relative")
    if (not isinstance(config.get("detail_readout", "none"), str)
            or config.get("detail_readout", "none") not in {"none", "fine_context"}):
        raise ValueError("detail_readout must be none or fine_context")
    for key in ("working_size", "backbone_size", "detail_size", "max_hf_grid"):
        value = config[key]
        if key == "detail_size" and value is None:
            continue
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"{key} must contain height and width")
        for dimension in value:
            _positive(dimension, key, integer=True)
    if any(size % 2 for size in config["working_size"]):
        raise ValueError("working_size must be even; paired padding preserves all image content")
    if any(size % 16 for size in config["backbone_size"]):
        raise ValueError("backbone_size must be divisible by the verified 16-pixel patch size")
    if config.get("decoder_grid_policy", "backbone_relative") == "working_relative" and (
            len(config["feature_layers"]) != 4 or any(size % 32 for size in config["working_size"])):
        raise ValueError("working_relative decoder requires four features and working dimensions divisible by 32")
    layers = config["feature_layers"]
    if not isinstance(layers, list) or not 1 <= len(layers) <= 4 or any(type(i) is not int or not 0 <= i < 12 for i in layers):
        raise ValueError("feature_layers must select 1-4 ViT-B blocks in [0,11]")
    if layers != sorted(set(layers)):
        raise ValueError("feature_layers must be distinct and increasing")
    if type(config["image_channels"]) is not int or config["image_channels"] not in (1, 3):
        raise ValueError("image_channels must be 1 or 3")
    for key in ("fusion_dim", "decoder_dim", "attention_heads"):
        _positive(config[key], key, integer=True)
    if config["decoder_dim"] < 2:
        raise ValueError("decoder_dim must be at least 2 for stable GroupNorm")
    if type(config["detail_level"]) is not int:
        raise ValueError("detail_level must be an integer feature index")
    if config["detail_execution"] == "prefix" and config["detail_level"] < 0:
        raise ValueError("Prefix extraction requires an explicit nonnegative detail_level")
    if config["detail_execution"] == "prefix" and config["method"] not in {"wavelet", "rgb_detail"}:
        raise ValueError("Prefix extraction is only meaningful for a detail branch")
    if config["wavelet_lf"] != "ll" and config["method"] != "wavelet":
        raise ValueError("wavelet_lf=rgb is only meaningful for the wavelet route")
    refinement = config["refinement"]
    if not isinstance(refinement["kind"], str) or refinement["kind"] not in {"none", "local", "add", "concat", "hf_query", "lf_query"}:
        raise ValueError("Unknown refinement.kind")
    for key in ("width", "heads"):
        _positive(refinement[key], f"refinement.{key}", integer=True)
    if refinement["width"] < 2 or refinement["width"] % refinement["heads"]:
        raise ValueError("Refinement width must be at least two and divisible by heads")
    if _number(refinement["gain"], "refinement.gain") < 0:
        raise ValueError("refinement.gain must be nonnegative")
    _number(refinement["gate_bias"], "refinement.gate_bias")
    if type(refinement["gated"]) is not bool:
        raise ValueError("refinement.gated must be boolean")
    if refinement["kind"] != "none" and (config["method"] not in {"wavelet", "rgb_detail"}
                                         or config["fusion_placement"] != "coarse"):
        raise ValueError("Late refinement needs a detail route and the baseline's coarse projection")
    if config.get("detail_readout", "none") == "fine_context" and (
            config["detail_encoder"] != "tiny_vit_5m_224" or config["detail_execution"] != "prefix"
            or config["detail_level"] != 1 or refinement["kind"] == "none"
            or config["method"] not in {"wavelet", "rgb_detail"}
            or config.get("decoder_grid_policy", "backbone_relative") != "backbone_relative"):
        raise ValueError("fine_context requires TinyViT-5M prefix level1, late refinement and backbone_relative decoder")
    if config["fusion_dim"] % config["attention_heads"]:
        raise ValueError("fusion_dim must be divisible by attention_heads")
    if _number(config["hf_gain"], "hf_gain") < 0:
        raise ValueError("hf_gain must be nonnegative")
    _number(config["gate_bias"], "gate_bias")
    if config["method"] in {"baseline", "ll_only"} and config["detail_size"] is not None:
        raise ValueError("detail_size is only meaningful for a detail branch")
    if config["method"] in {"wavelet", "rgb_detail"}:
        detail_size = config["detail_size"] or (
            [v // 2 for v in config["working_size"]] if config["method"] == "wavelet" else config["working_size"]
        )
        if any(v % 32 for v in detail_size):
            raise ValueError("Detail input dimensions must be divisible by 32")
    preprocessing = config["preprocessing"]
    if (preprocessing["mean"] is None) != (preprocessing["std"] is None):
        raise ValueError("preprocessing mean and std must both be supplied or both null")
    if preprocessing["mean"] is not None:
        if any(not isinstance(preprocessing[k], list) or len(preprocessing[k]) != 3 for k in ("mean", "std")):
            raise ValueError("Backbone preprocessing requires three-channel mean/std")
        for value in preprocessing["mean"]:
            _number(value, "preprocessing.mean")
        for value in preprocessing["std"]:
            _positive(value, "preprocessing.std")
    lora = config["lora"]
    _positive(lora["rank"], "lora.rank", integer=True)
    _positive(lora["alpha"], "lora.alpha")
    if not 0 <= _number(lora["dropout"], "lora.dropout") < 1:
        raise ValueError("lora.dropout must be in [0,1)")
    if lora["blocks"] is not None and (
        not isinstance(lora["blocks"], list) or not lora["blocks"]
        or any(type(i) is not int or not 0 <= i < 12 for i in lora["blocks"])
        or len(set(lora["blocks"])) != len(lora["blocks"])
    ):
        raise ValueError("lora.blocks must be unique block indices in [0,11]")
    task = config["task"]
    if task["empty_policy"] not in ("exclude_both_empty", "include_both_empty"):
        raise ValueError("task.empty_policy must name the nonempty or include-empty policy")
    if not isinstance(task["kind"], str) or task["kind"] not in {"binary", "multiclass"}:
        raise ValueError("task.kind must be binary or multiclass")
    if type(task["num_classes"]) is not int or (
        task["kind"] == "binary" and task["num_classes"] != 1
    ) or (task["kind"] == "multiclass" and task["num_classes"] < 2):
        raise ValueError("Binary requires one logit; multiclass requires at least two")
    if type(task["ignore_index"]) is not int or 0 <= task["ignore_index"] <= (
        1 if task["kind"] == "binary" else task["num_classes"] - 1
    ):
        raise ValueError("ignore_index must be outside the label set")
    if not 0 < _number(task["threshold"], "task.threshold") < 1 or type(task["boundary_tolerance"]) is not int or task["boundary_tolerance"] < 0:
        raise ValueError("Invalid threshold or pixel boundary tolerance")
    if any(_number(task[k], f"task.{k}") < 0 for k in ("bce_weight", "dice_weight")) or task["bce_weight"] + task["dice_weight"] == 0:
        raise ValueError("Loss weights must be nonnegative with a positive sum")
    boundary = config["boundary_aux"]
    if _number(boundary["coefficient"], "boundary_aux.coefficient") not in (0, 0.1):
        raise ValueError("boundary_aux.coefficient must be 0 or 0.1")
    if boundary["coefficient"]:
        if task["kind"] != "binary":
            raise ValueError("Boundary auxiliary supervision supports binary masks only")
        if boundary.get("target_convention") != "original_image_domain_v1":
            raise ValueError("Boundary ON requires target_convention=original_image_domain_v1")
        if not 1 <= _number(boundary["pos_weight"], "boundary_aux.pos_weight") <= 20:
            raise ValueError("Boundary ON requires a frozen TRAIN-only pos_weight in [1,20]")
        if len(config["feature_layers"]) != 4 or any(size % 8 for size in config["working_size"]):
            raise ValueError("Boundary ON requires four decoder features and a working/8 grid")
    elif boundary["pos_weight"] is not None:
        raise ValueError("Boundary OFF must leave pos_weight null")
    elif boundary.get("target_convention") is not None:
        raise ValueError("Boundary OFF must leave target_convention null")
    distillation = config.get("distillation", defaults["distillation"])
    if type(distillation["enabled"]) is not bool:
        raise ValueError("distillation.enabled must be boolean")
    if distillation["loss"] not in {"cosine", "cosine_hf"}:
        raise ValueError("distillation.loss must be cosine or cosine_hf")
    if (_number(distillation["hf_coefficient"], "distillation.hf_coefficient") != 0.05
            or _number(distillation["hf_energy_floor"], "distillation.hf_energy_floor") != 0.01):
        raise ValueError("Frequency KD fixes HF coefficient0.05 and channel-energy floor0.01")
    if (_number(distillation["coefficient"], "distillation.coefficient") != 0.1
            or _number(distillation["epsilon"], "distillation.epsilon") != 1e-6):
        raise ValueError("The bounded feature pilot fixes coefficient0.1 and FP32 normalization epsilon1e-6")
    _positive(distillation["teacher_channels"], "distillation.teacher_channels", integer=True)
    if distillation["cache_binding"] is not None and not isinstance(distillation["cache_binding"], dict):
        raise ValueError("distillation.cache_binding must be an immutable identity mapping or null")
    if distillation["enabled"] and (config["backbone_size"] != [224, 224]
            or config["working_size"] != [448, 448] or len(layers) != 4
            or config.get("decoder_grid_policy", "backbone_relative") != "backbone_relative"
            or config.get("detail_readout", "none") != "none"
            or config["method"] not in {"baseline", "rgb_detail", "wavelet"}):
        raise ValueError("Feature distillation requires the earlier LL224/native decoder56 student chassis")
    data = config["data"]
    if data["input_convention"] not in (None, "uint8", "unit_float", "preprocessed_float"):
        raise ValueError("data.input_convention must be uint8, unit_float or preprocessed_float")
    if (data["scale"] is None) != (data["offset"] is None):
        raise ValueError("Declare data.scale and data.offset together")
    if data["scale"] is not None:
        _positive(data["scale"], "data.scale")
        _number(data["offset"], "data.offset")
    if data["input_convention"] is not None and data["scale"] is None:
        raise ValueError("Input convention requires explicit scale and offset")
    if data["input_convention"] in ("uint8", "unit_float") and (
            data["scale"] != (255 if data["input_convention"] == "uint8" else 1) or data["offset"] != 0):
        raise ValueError("uint8 requires scale255/offset0; unit_float requires scale1/offset0")
    if (not all(isinstance(config["data"][k], str) and config["data"][k] for k in ("train_split", "val_split"))
            or config["data"]["train_split"] == config["data"]["val_split"]
            or "test" in (config["data"]["train_split"].lower(), config["data"]["val_split"].lower())):
        raise ValueError("Distinct train/validation splits are required; test cannot be used for fitting or selection")
    if type(config["data"]["workers"]) is not int or config["data"]["workers"] < 0:
        raise ValueError("data.workers must be nonnegative")
    for probability in config["data"]["augment"].values():
        if not 0 <= _number(probability, "data.augment") <= 1:
            raise ValueError("Augmentation probabilities must be in [0,1]")
    training = config["training"]
    selection = "dice_nonempty" if task["empty_policy"] == "exclude_both_empty" else "dice_include_empty"
    if training["selection_metric"] != selection and not (
            task["kind"] == "binary" and training["selection_metric"] == "dice_gt_positive"):
        raise ValueError("Fix training.selection_metric to the declared task.empty_policy view")
    for key in ("batch_size", "epochs", "cpu_threads"):
        _positive(training[key], f"training.{key}", integer=True)
    _positive(training["lr"], "training.lr")
    if not 0 <= _number(training["min_lr"], "training.min_lr") <= training["lr"]:
        raise ValueError("training.min_lr must lie between zero and lr")
    for name, value in training["component_lrs"].items():
        if value is not None:
            _positive(value, f"training.component_lrs.{name}")
    if type(training["warmup_epochs"]) is not int or not 0 <= training["warmup_epochs"] < training["epochs"]:
        raise ValueError("training.warmup_epochs must be an integer in [0, epochs)")
    _positive(training["validation_every"], "training.validation_every", integer=True)
    if any(_number(training[k], f"training.{k}") < 0 for k in ("weight_decay", "grad_clip")):
        raise ValueError("weight_decay and grad_clip must be nonnegative")
    if type(training["seed"]) is not int or not 0 <= training["seed"] < 2 ** 32:
        raise ValueError("training.seed must be an integer in [0,2**32)")
    for value, name in ((task["include_background"], "task.include_background"),
                        (training["deterministic"], "training.deterministic"),
                        (config["benchmark"]["backward"], "benchmark.backward")):
        if type(value) is not bool:
            raise ValueError(f"{name} must be boolean")
    if (not isinstance(training["precision"], str) or not isinstance(training["device"], str)
            or training["precision"] not in {"fp32", "fp16", "bf16"} or training["device"] not in {"auto", "cpu", "cuda"}):
        raise ValueError("Invalid training precision/device")
    for key in ("batch_size", "steps"):
        _positive(config["benchmark"][key], f"benchmark.{key}", integer=True)
    if type(config["benchmark"]["warmup"]) is not int or config["benchmark"]["warmup"] < 0:
        raise ValueError("benchmark.warmup must be nonnegative")
    benchmark = config["benchmark"]
    if benchmark["scope"] not in ("model_step", "end_to_end_train", "end_to_end_evaluate"):
        raise ValueError("Unknown benchmark.scope")
    if benchmark["scope"] != "model_step" and benchmark["backward"] != (benchmark["scope"] == "end_to_end_train"):
        raise ValueError("End-to-end scope and benchmark.backward conflict")
    for name, value in (("checkpoint", config["checkpoint"]), ("data.root", data["root"]),
                        ("data.manifest", data["manifest"]), ("output.root", config["output"]["root"]),
                        ("distillation.cache_manifest", distillation["cache_manifest"])):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{name} must be a path string or null")
    return config


def require_intensity(config):
    if config["data"]["input_convention"] is None or config["data"]["scale"] is None:
        raise ValueError("Declare data.input_convention, scale and offset for real input preprocessing")


def require_inputs(config, dataset=True, checkpoint=True):
    paths = [("checkpoint", config["checkpoint"])] if checkpoint else []
    if dataset:
        paths += [("data.root", config["data"]["root"]), ("data.manifest", config["data"]["manifest"])]
    for name, value in paths:
        valid = value and (Path(value).expanduser().is_dir() if name == "data.root" else Path(value).expanduser().is_file())
        if not valid:
            raise FileNotFoundError(f"Required local input {name} is missing: {value!r}")
    if dataset:
        require_intensity(config)


def external_output(path):
    if not path:
        raise ValueError("Set output.root to an external run directory")
    destination = Path(path).expanduser().resolve()
    source_root = Path(__file__).resolve().parent
    if destination == source_root or source_root in destination.parents:
        raise ValueError("Generated output must be outside the research repository")
    return destination
