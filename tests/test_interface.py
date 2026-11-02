"""Strict configuration and offline, missing-input CLI behavior."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from config import external_output, load_config, require_inputs, require_intensity


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["base", "baseline", "wavelet", "rgb_detail", "ll_only", "datasets/example"])
def test_shipped_configs_parse(name):
    assert load_config(ROOT / f"configs/{name}.yaml")["backbone"] in {"dinov3", "meddinov3"}


@pytest.mark.parametrize("override", [
    {"adaptor": "lora"}, {"training": {"learn_rate": 1}},
    {"feature_layers": [0, 1, 2, 3, 4]}, {"feature_layers": [2, 1]},
    {"decoder_dim": 1}, {"fusion_dim": float("nan")}, {"image_channels": True},
    {"detail_level": .5}, {"lora": {"blocks": 3}}, {"preprocessing": {"mean": 1, "std": 1}},
    {"preprocessing": {"mean": [0, float("inf"), 0], "std": [1, 1, 1]}},
    {"task": {"dice_weight": float("nan")}}, {"data": {"offset": float("inf")}},
    {"training": {"grad_clip": float("nan")}}, {"training": {"seed": -1}},
    {"task": {"include_background": 1}}, {"benchmark": {"backward": "yes"}},
    {"data": {"train_split": "test"}}, {"data": {"val_split": "train"}},
    {"method": "baseline", "detail_size": [64, 64]}, {"backbone_size": [225, 224]},
    {"working_size": [447, 448]}, {"adapter": "all"}, {"task": {"num_classes": 2}},
    {"method": []}, {"task": {"kind": []}}, {"training": {"precision": []}},
    {"lora": {"blocks": [[]]}},
    {"data": {"input_convention": "unknown"}},
    {"data": {"input_convention": "unit_float", "scale": 255, "offset": 0}},
    {"data": {"input_convention": "uint8", "scale": 1, "offset": 0}},
    {"task": {"empty_policy": "include_both_empty"}},
    {"training": {"selection_metric": "dice_include_empty"}},
    {"benchmark": {"scope": "end_to_end_evaluate"}},
    {"benchmark": {"scope": "unknown"}},
    {"hf_gain": -1}, {"hf_gain": True}, {"gate_bias": False}, {"gate_bias": float("nan")},
    {"fusion_placement": "both"}, {"training": {"component_lrs": {"all": 1e-4}}},
    {"training": {"component_lrs": {"decoder": 0}}}, {"training": {"warmup_epochs": 50}},
    {"training": {"warmup_epochs": True}}, {"training": {"validation_every": 0}},
    {"training": {"validation_every": False}},
    {"task": {"kind": "multiclass", "num_classes": 3}, "training": {"selection_metric": "dice_gt_positive"}},
])
def test_invalid_unknown_and_conflicting_options(override):
    with pytest.raises(ValueError):
        load_config(ROOT / "configs/base.yaml", overrides=override)


def test_paths_override_and_external_outputs(tmp_path):
    paths = tmp_path / "settings.local.yaml"
    paths.write_text("checkpoint: /weights/example.pth\ntraining:\n  seed: 7\n", encoding="utf-8")
    config = load_config(ROOT / "configs/wavelet.yaml", paths, {"adapter": "lora"})
    assert config["training"]["seed"] == 7 and config["adapter"] == "lora"
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        require_inputs(config)
    with pytest.raises(ValueError, match="outside"):
        external_output(ROOT / "runs")
    for name in ("cpu", "gpu"):
        environment = yaml.safe_load((ROOT / f"environments/{name}.yml").read_text())
        assert "python=3.12" in environment["dependencies"]
        wheels = environment["dependencies"][-1]["pip"]
        assert any("torch==2.8.0+" in wheel for wheel in wheels)
        assert any("torchvision==0.23.0+" in wheel for wheel in wheels)
        requirements = (ROOT / "requirements.txt").read_text().splitlines()[2:]
        assert all(requirement in wheels for requirement in requirements if requirement and not requirement.startswith("#"))


def cli(*arguments):
    return subprocess.run([sys.executable, str(ROOT / "run.py"), *arguments], cwd=ROOT,
                          capture_output=True, text=True, timeout=60, env={**os.environ, "HF_HUB_OFFLINE": "1"})


def test_help_validate_and_real_run_missing_inputs(tmp_path):
    assert cli("--help").returncode == 0
    for command in ("train", "evaluate", "predict", "benchmark", "summarize", "validate"):
        assert cli(command, "--help").returncode == 0
    validation = cli("validate", "--config", "configs/wavelet.yaml", "--adapter", "lora", "--seed", "4")
    assert validation.returncode == 0 and '"seed": 4' in validation.stdout
    ablation = cli("validate", "--config", "configs/wavelet.yaml", "--fusion-placement", "fine",
                   "--hf-gain", "2", "--gate-bias", "0")
    assert ablation.returncode == 0 and '"fusion_placement": "fine"' in ablation.stdout and '"hf_gain": 2.0' in ablation.stdout
    for command in ("train", "benchmark"):
        failure = cli(command, "--config", "configs/baseline.yaml")
        assert failure.returncode == 2 and "Required local input checkpoint" in failure.stderr
    for command, extra in (("evaluate", []), ("predict", ["--input", "absent.png", "--output", str(tmp_path / "absent.png")])):
        failure = cli(command, "--run", str(tmp_path / "absent"), *extra)
        assert failure.returncode == 2 and "best.pt" in failure.stderr


def test_missing_intensity_declaration_requires_user_dataset_settings():
    config = load_config(ROOT / "configs/base.yaml")
    with pytest.raises(ValueError, match="Declare data.input_convention"):
        require_intensity(config)
    explicit = load_config(ROOT / "configs/datasets/example.yaml")
    require_intensity(explicit)
    assert explicit["data"]["input_convention"] == "uint8"
