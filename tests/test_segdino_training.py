"""New-head lifecycle checks use labelled synthetic TRAIN fixtures, never scores."""
import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from config import load_config
from engine import TrainingProgress, checkpoint_state, optimizer_for, read_checkpoint, train
from models import build_segmenter
from models.backbone import Backbone

ROOT = Path(__file__).resolve().parents[1]


def new_config(tmp_path, method="baseline", family="none"):
    overrides = dict(method=method, synthesis_family=family,
                     data=dict(workers=0), output=dict(root=str(tmp_path / "run")))
    if method in {"baseline", "ll_only"}:
        overrides.update(detail_execution="full", detail_size=None)
    if method == "baseline":
        overrides["backbone_size"] = [448, 448]
    if method == "rgb_detail":
        overrides["detail_size"] = [448, 448]
    return load_config(ROOT / "configs/segdino_v2.yaml", overrides=overrides)


@pytest.mark.parametrize("method,family", [("baseline", "none"), ("rgb_detail", "pixelshuffle"), *[
    (method, family) for method in ("ll_only", "wavelet")
    for family in ("pixelshuffle", "transpose", "idwt", "attention_pixelshuffle")]])
def test_ten_scientific_configs_have_fixed_recipe(tmp_path, method, family):
    config = new_config(tmp_path, method, family)
    assert config["head"] == "segdino_v2" and config["decoder_dim"] == 256
    assert config["training"]["epochs"] == 200 and config["training"]["batch_size"] == 8
    assert config["task"]["bce_weight"] == config["task"]["dice_weight"] == 1
    assert not config["boundary_aux"]["coefficient"] and not config["distillation"]["enabled"]


def test_progress_requires_work_and_records_stages(tmp_path):
    progress = TrainingProgress(tmp_path, "a" * 64, enabled=True)
    progress.update("training", 0, 3)
    first = (tmp_path / "progress.json").read_bytes()
    progress.update("training", 0, 4, force=False)
    assert (tmp_path / "progress.json").read_bytes() == first
    progress.update("validation", 0, 4)
    assert json.loads((tmp_path / "progress.json").read_text())["stage"] == "validation"
    assert not (tmp_path / "progress.tmp").exists()


def small_upstream_model(config):
    # Real upstream transformer implementation; small RANDOM fixture is not a genuine checkpoint gate.
    backbone = Backbone.for_test(feature_layers=(2, 5, 8, 11), adapter="lora", lora=config["lora"],
        architecture=dict(img_size=224, patch_size=16, embed_dim=32, depth=12, num_heads=4))
    return build_segmenter(config, backbone)


def test_new_head_exact_epoch_resume_and_invalid_identity(tmp_path):
    config = new_config(tmp_path)
    image_root = tmp_path / "images"
    image_root.mkdir()
    rows = []
    for index, split in enumerate(("train", "validation")):
        image = np.zeros((24, 32, 3), dtype=np.uint8)
        image[4:18, 6:22] = 200
        np.save(image_root / f"image{index}.npy", image)
        np.save(image_root / f"mask{index}.npy", (image[..., 0] > 0).astype(np.uint8))
        rows.append(dict(sample_id=str(index), image=f"image{index}.npy", mask=f"mask{index}.npy",
                         split=split, group_id=str(index)))
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    config["data"].update(root=str(image_root), manifest=str(manifest))
    config["training"].update(device="cpu", batch_size=1)
    initial = small_upstream_model(config)
    initial_state = {k: v.clone() for k, v in initial.state_dict().items()}
    train(config, initial, stop_after_epochs=1)
    first = checkpoint_state(tmp_path / "run/last.pt")
    assert first["epoch_record"]["epoch"] == 0 and first["epoch_record"]["step"] == 1
    # Mimic interruption between atomic LAST replacement and the first CSV row flush.
    history = tmp_path / "run/metrics.csv"
    history.write_text(history.read_text().splitlines()[0] + "\n")
    resumed = build_segmenter(config, Backbone.from_metadata(first["model_metadata"]["backbone"]))
    train(config, resumed, resume=tmp_path / "run/last.pt", stop_after_epochs=2)
    resumed_state = checkpoint_state(tmp_path / "run/last.pt")
    assert (tmp_path / "run/recovered-epoch-records.jsonl").is_file()
    with history.open(newline="") as stream:
        repaired = list(csv.DictReader(stream))
    assert [int(row["epoch"]) for row in repaired] == [0, 1]
    assert repaired[0]["complete_epoch_seconds"] == ""
    full_config = deepcopy(config)
    full_config["output"]["root"] = str(tmp_path / "full")
    # Start from the identical explicit fixture base; new head/LoRA initialization is seeded separately.
    full = build_segmenter(full_config, Backbone.from_metadata(first["model_metadata"]["backbone"]))
    full.load_state_dict(initial_state)
    train(full_config, full, stop_after_epochs=2)
    full_state = checkpoint_state(tmp_path / "full/last.pt")
    for name, value in resumed_state["model"].items():
        torch.testing.assert_close(value, full_state["model"][name], rtol=0, atol=0)
    assert resumed_state["scheduler"] == full_state["scheduler"]
    assert resumed_state["step"] == full_state["step"] == 2
    torch.testing.assert_close(resumed_state["rng"]["torch"], full_state["rng"]["torch"], rtol=0, atol=0)
    for group_a, group_b in zip(resumed_state["optimizer"]["param_groups"], full_state["optimizer"]["param_groups"]):
        assert group_a == group_b
    for key, value in resumed_state["optimizer"]["state"].items():
        for name, tensor in value.items():
            torch.testing.assert_close(tensor, full_state["optimizer"]["state"][key][name], rtol=0, atol=0)
    bad = deepcopy(config)
    bad["synthesis_family"] = "idwt"
    with pytest.raises(ValueError, match="same resolved configuration"):
        read_checkpoint(tmp_path / "run/last.pt", resumed, bad, resumed_state)
