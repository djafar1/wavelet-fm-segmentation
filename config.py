"""Small, strict YAML configuration and local path overrides."""
from copy import deepcopy
import math
from pathlib import Path

import yaml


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


def validate_config(config):
    # Validate schema even for already-resolved configurations loaded from a run.
    defaults = read_yaml(Path(__file__).parent / "configs/base.yaml")
    merge_config(defaults, config)
    choices = {
        "method": {"baseline", "wavelet", "rgb_detail", "ll_only"},
        "backbone": {"dinov3", "meddinov3"}, "adapter": {"none", "lora"},
        "detail_encoder": {"resnet18", "resnet34", "resnet50", "tiny_vit_5m_224",
                           "tiny_vit_11m_224", "tiny_vit_21m_224"},
        "fusion": {"add", "concat", "gated_cross_attention"},
    }
    for key, allowed in choices.items():
        if not isinstance(config[key], str) or config[key] not in allowed:
            raise ValueError(f"Invalid {key}: {config[key]}; expected {sorted(allowed)}")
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
    if config["fusion_dim"] % config["attention_heads"]:
        raise ValueError("fusion_dim must be divisible by attention_heads")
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
    if training["selection_metric"] != selection:
        raise ValueError("Fix training.selection_metric to the declared task.empty_policy view")
    for key in ("batch_size", "epochs", "cpu_threads"):
        _positive(training[key], f"training.{key}", integer=True)
    _positive(training["lr"], "training.lr")
    if not 0 <= _number(training["min_lr"], "training.min_lr") <= training["lr"]:
        raise ValueError("training.min_lr must lie between zero and lr")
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
                        ("data.manifest", data["manifest"]), ("output.root", config["output"]["root"])):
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
