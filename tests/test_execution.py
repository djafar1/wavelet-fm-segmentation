"""Synthetic CSV fixtures exercise the real upstream, detail and run lifecycle."""
import csv
import json
import math
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from config import load_config
from engine import benchmark, evaluate, load_run, optimizer_for, predict, scheduler_for, train, validation_due
from models.backbone import Backbone
from models.segmenter import Segmenter


ROOT = Path(__file__).resolve().parents[1]


def fixture_config(tmp_path, method="wavelet", adapter="lora", classes=1):
    root = tmp_path / "images"
    root.mkdir(exist_ok=True)
    rows = []
    for index, split in enumerate(("train", "train", "validation", "test")):
        image = np.zeros((27 + index, 39 + index), dtype=np.uint8)
        image[5:15, 9:22] = 200
        mask = (image > 0).astype(np.int64)
        if classes > 1:
            mask[7:12, 12:18] = 2
        np.save(root / f"image{index}.npy", image)
        np.save(root / f"mask{index}.npy", mask)
        rows.append(dict(sample_id=f"case{index}", image=f"image{index}.npy", mask=f"mask{index}.npy",
                         split=split, group_id=f"patient{index}"))
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    config = load_config(ROOT / "configs/base.yaml", overrides={
        "method": method, "adapter": adapter, "feature_layers": [0, 1, 2, 3],
        "working_size": [128, 128], "backbone_size": [32, 32], "fusion_dim": 16, "decoder_dim": 8,
        "detail_size": [64, 64] if method in {"wavelet", "rgb_detail"} else None,
        "max_hf_grid": [3, 3], "lora": {"rank": 2, "alpha": 4, "dropout": .1},
        "data": {"root": str(root), "manifest": str(manifest), "input_convention": "uint8", "scale": 255, "offset": 0},
        "training": {"epochs": 2, "batch_size": 2, "seed": 123, "device": "cpu", "grad_clip": 0},
        "task": {"kind": "binary" if classes == 1 else "multiclass", "num_classes": classes},
        "benchmark": {"steps": 2, "warmup": 1, "batch_size": 2},
        "output": {"root": str(tmp_path / "run")}})
    return config


def make_model(config):
    torch.manual_seed(42)
    return Segmenter(config, Backbone.for_test(config["backbone"], adapter=config["adapter"], lora=config["lora"]))


def test_train_restore_predict_and_exact_epoch_resume(tmp_path):
    config = fixture_config(tmp_path)
    original = make_model(config)
    before = {key: value.clone() for key, value in original.state_dict().items()}
    train(config, original, stop_after_epochs=1)
    first = torch.load(tmp_path / "run/last.pt", weights_only=True)
    assert first["epoch"] == 0 and first["step"] == 1
    assert first["model_metadata"]["backbone"]["targets"]
    assert first["model"]["detail_encoder.encoder.bn1.num_batches_tracked"] > 0
    assert not torch.equal(first["model"]["decoder.classifier.weight"], before["decoder.classifier.weight"])
    for key, value in first["model"].items():
        if key.startswith("backbone.") and "lora_" not in key:
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    record = evaluate(tmp_path / "run", model=make_model(config), checkpoint="last")
    assert record["synthetic_test"] and record["metrics"]["cases"] == 1
    assert record["precision"] == "fp32"
    logits = predict(tmp_path / "run", tmp_path / "images/image3.npy", tmp_path / "prediction.png",
                     checkpoint="last", model=make_model(config))
    assert logits.shape == (1, 30, 42)
    restored, _, _ = load_run(tmp_path / "run", "last", make_model(config))
    restored.eval()
    original.eval()
    inputs = torch.randn(1, 1, 128, 128)
    with torch.no_grad():
        torch.testing.assert_close(restored(inputs), original(inputs), rtol=0, atol=0)
    resumed = make_model(config)
    train(config, resumed, resume=tmp_path / "run/last.pt")
    uninterrupted_config = deepcopy(config)
    uninterrupted_config["output"]["root"] = str(tmp_path / "uninterrupted")
    uninterrupted = make_model(uninterrupted_config)
    train(uninterrupted_config, uninterrupted)
    for key, value in resumed.state_dict().items():
        torch.testing.assert_close(value, uninterrupted.state_dict()[key], rtol=0, atol=0)
    resumed_state = torch.load(tmp_path / "run/last.pt", weights_only=True)
    full_state = torch.load(tmp_path / "uninterrupted/last.pt", weights_only=True)
    assert resumed_state["scheduler"] == full_state["scheduler"]
    assert resumed_state["step"] == full_state["step"] == 2
    torch.testing.assert_close(resumed_state["rng"]["torch"], full_state["rng"]["torch"], rtol=0, atol=0)
    with (tmp_path / "run/metrics.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 2


def test_multiclass_baseline_lifecycle_and_measured_benchmark(tmp_path):
    config = fixture_config(tmp_path, method="baseline", adapter="none", classes=3)
    model = make_model(config)
    train(config, model, stop_after_epochs=1)
    record = evaluate(tmp_path / "run", model=make_model(config))
    assert record["metrics"]["dice"] is not None
    prediction = predict(tmp_path / "run", tmp_path / "images/image3.npy", tmp_path / "prediction.npy", model=make_model(config))
    assert prediction.shape == (3, 30, 42) and np.load(tmp_path / "prediction.npy").max() <= 2
    before = model.decoder.classifier.weight.detach().clone()
    measured = benchmark(config, model)
    assert measured["seconds_per_step"] > 0 and measured["warmup_seconds"] > 0
    assert measured["peak_memory_bytes"] is None and measured["synthetic_timing_input"]
    assert not torch.equal(before, model.decoder.classifier.weight)
    config["benchmark"]["backward"] = False
    inference = benchmark(config, model)
    assert inference["seconds_per_step"] > 0 and not model.training


def test_resume_rejects_changed_identity_config_and_manifest(tmp_path):
    config = fixture_config(tmp_path, method="baseline", adapter="none")
    train(config, make_model(config), stop_after_epochs=1)
    changed = deepcopy(config)
    changed["training"]["lr"] *= 2
    with pytest.raises(ValueError, match="same resolved"):
        train(changed, make_model(changed), resume=tmp_path / "run/last.pt")
    incompatible = Segmenter(config, Backbone.for_test(feature_layers=(0, 1, 3), adapter="none"))
    with pytest.raises(ValueError, match="identity"):
        load_run(tmp_path / "run", "last", incompatible)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(ValueError, match="split identity"):
        train(config, make_model(config), resume=tmp_path / "run/last.pt")


def test_ignored_training_batches_do_not_decay_parameters_or_create_results(tmp_path):
    config = fixture_config(tmp_path, method="baseline", adapter="none")
    for index in (0, 1):
        path = tmp_path / f"images/mask{index}.npy"
        np.save(path, np.full_like(np.load(path), -1))
    model = make_model(config)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with pytest.raises(ValueError, match="no supervised pixels"):
        train(config, model)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    assert not (tmp_path / "run/last.pt").exists()
    config["output"]["root"] = str(tmp_path / "mixed")
    config["training"]["batch_size"] = 1
    np.save(tmp_path / "images/mask1.npy", (np.load(tmp_path / "images/image1.npy") > 0).astype(np.int64))
    train(config, make_model(config), stop_after_epochs=1)
    state = torch.load(tmp_path / "mixed/last.pt", weights_only=True)
    assert state["step"] == 1  # Only the supervised sample was optimized.


def test_full_checkpoint_survives_run_data_and_base_file_relocation(tmp_path):
    config = fixture_config(tmp_path)
    base = tmp_path / "temporary-base.pt"
    encoder = Backbone.for_test()
    torch.save(encoder.encoder.state_dict(), base)
    config["checkpoint"] = str(base)

    def initialized_with_base():
        torch.manual_seed(42)
        return Segmenter(config, Backbone.for_test(checkpoint=base, adapter=config["adapter"], lora=config["lora"]))

    original = initialized_with_base()
    train(config, original, stop_after_epochs=1)
    expected = predict(tmp_path / "run", tmp_path / "images/image3.npy", tmp_path / "before.npy", checkpoint="last")
    expected_metrics = evaluate(tmp_path / "run", checkpoint="last")["metrics"]
    full_config = deepcopy(config)
    full_config["output"]["root"] = str(tmp_path / "uninterrupted")
    train(full_config, initialized_with_base())

    moved = tmp_path / "relocated"
    moved.mkdir()
    shutil.move(str(tmp_path / "run"), moved / "run")
    shutil.move(str(tmp_path / "images"), moved / "images")
    shutil.move(str(tmp_path / "manifest.csv"), moved / "manifest.csv")
    base.unlink()
    paths = {"data": {"root": str(moved / "images"), "manifest": str(moved / "manifest.csv")}}
    actual = predict(moved / "run", moved / "images/image3.npy", moved / "after.npy", checkpoint="last", paths=paths)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert evaluate(moved / "run", checkpoint="last", paths=paths)["metrics"] == expected_metrics
    restored, relocated, _ = load_run(moved / "run", "last", paths=paths)
    assert restored.backbone.metadata()["checkpoint"]["path"] == str(base.resolve())
    train(relocated, resume=moved / "run/last.pt")  # No supplied model and no base file.
    resumed = torch.load(moved / "run/last.pt", weights_only=True)
    full = torch.load(tmp_path / "uninterrupted/last.pt", weights_only=True)
    for key, value in resumed["model"].items():
        torch.testing.assert_close(value, full["model"][key], rtol=0, atol=0)
    assert resumed["scheduler"] == full["scheduler"] and resumed["step"] == full["step"]
    assert resumed["optimizer"]["param_groups"] == full["optimizer"]["param_groups"]
    for parameter, values in resumed["optimizer"]["state"].items():
        for name, value in values.items():
            torch.testing.assert_close(value, full["optimizer"]["state"][parameter][name], rtol=0, atol=0)
    assert resumed["rng"]["python"] == full["rng"]["python"]
    assert resumed["rng"]["numpy"] == full["rng"]["numpy"]
    torch.testing.assert_close(resumed["rng"]["torch"], full["rng"]["torch"], rtol=0, atol=0)
    with pytest.raises(ValueError, match="experimental settings"):
        load_run(moved / "run", "last", paths={"training": {"epochs": 5}})
    changed = deepcopy(relocated)
    changed["preprocessing"] = {"mean": [0., 0., 0.], "std": [1., 1., 1.]}
    with pytest.raises(ValueError, match="same resolved"):
        train(changed, resume=moved / "run/last.pt")
    bad = deepcopy(resumed)
    bad["model"]["decoder.classifier.weight"].fill_(float("nan"))
    torch.save(bad, moved / "run/last.pt")
    with pytest.raises(ValueError, match="finite tensors"):
        load_run(moved / "run", "last", paths=paths)
    del resumed["model"]["detail_encoder.encoder.bn1.running_mean"]
    torch.save(resumed, moved / "run/last.pt")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_run(moved / "run", "last", paths=paths)


@pytest.mark.parametrize("scope,backward", [("end_to_end_train", True), ("end_to_end_evaluate", False)])
def test_end_to_end_benchmark_uses_shared_loader_and_operations(tmp_path, scope, backward, monkeypatch):
    import engine
    config = fixture_config(tmp_path, method="baseline", adapter="none")
    config["benchmark"].update(scope=scope, backward=backward, batch_size=1)
    counts = {"training": 0, "evaluation": 0}
    training_operation, evaluation_operation = engine.training_step, engine.evaluate_loader

    def train_step(*args, **kwargs):
        counts["training"] += 1
        return training_operation(*args, **kwargs)

    def eval_loader(*args, **kwargs):
        counts["evaluation"] += 1
        return evaluation_operation(*args, **kwargs)

    monkeypatch.setattr(engine, "training_step", train_step)
    monkeypatch.setattr(engine, "evaluate_loader", eval_loader)
    record = benchmark(config, make_model(config))
    assert record["timing_scope"] == scope and not record["synthetic_timing_input"]
    assert record["measured_steps"] == record["measured_images"] == 2
    assert record["optimizer_steps"] == (2 if backward else 0)
    assert record["loader_settings"]["workers"] == 0
    assert record["precision"] == "fp32" and record["peak_memory_bytes"] is None
    assert record["split"]["input_range"]["raw_max"] == 200
    assert counts == ({"training": 3, "evaluation": 0} if backward else {"training": 0, "evaluation": 2})
    assert "result writing" in record["excluded_operations"]


def test_prediction_and_training_share_declared_input_transform(tmp_path, monkeypatch):
    import engine
    config = fixture_config(tmp_path, method="baseline", adapter="none")
    for index in range(4):
        image = tmp_path / f"images/image{index}.npy"
        np.save(image, np.load(image).astype(np.float32) / 255)
    config["data"].update(input_convention="unit_float", scale=1, offset=0)
    config["preprocessing"] = {"mean": [0., 0., 0.], "std": [1., 1., 1.]}
    train(config, make_model(config), stop_after_epochs=1)
    expected = engine.dataset(config, "test")[0]["image"]
    actual_inputs = []
    original_prepare = engine.prepare_sample

    def capture(*args, **kwargs):
        result = original_prepare(*args, **kwargs)
        actual_inputs.append(result["image"])
        return result

    monkeypatch.setattr(engine, "prepare_sample", capture)
    predict(tmp_path / "run", tmp_path / "images/image3.npy", tmp_path / "float.npy", checkpoint="last")
    torch.testing.assert_close(actual_inputs[0], expected, rtol=0, atol=0)
    record = json.loads((tmp_path / "float.npy.json").read_text())
    summary = record["input_range"]
    assert summary["input_convention"] == "unit_float" and summary["raw_max"] == summary["scaled_max"]
    assert record["backbone_normalization"] == config["preprocessing"]


def test_nonempty_selection_has_no_best_when_validation_has_no_eligible_pairs(tmp_path):
    config = fixture_config(tmp_path, method="baseline", adapter="none")
    np.save(tmp_path / "images/mask2.npy", np.zeros_like(np.load(tmp_path / "images/mask2.npy")))
    model = make_model(config)
    with torch.no_grad():
        model.decoder.classifier.weight.zero_()
        model.decoder.classifier.bias.fill_(-100)
    train(config, model, stop_after_epochs=1)
    assert (tmp_path / "run/last.pt").exists() and not (tmp_path / "run/best.pt").exists()
    metadata = json.loads((tmp_path / "run/metadata.json").read_text())
    assert metadata["selection_metric"] == "dice_nonempty" and metadata["best_selection_value"] is None
    with pytest.raises(FileNotFoundError):
        load_run(tmp_path / "run")


def test_legacy_checkpoint_preserves_former_policy_and_requires_input_declaration(tmp_path):
    config = fixture_config(tmp_path, method="baseline", adapter="none")
    train(config, make_model(config), stop_after_epochs=1)
    path = tmp_path / "run/last.pt"
    state = torch.load(path, weights_only=True)
    state["format_version"] = 1
    del state["config"]["task"]["empty_policy"]
    del state["config"]["training"]["selection_metric"]
    del state["config"]["data"]["input_convention"]
    del state["config"]["benchmark"]["scope"]
    torch.save(state, path)
    _, legacy, _ = load_run(tmp_path / "run", "last")
    assert legacy["task"]["empty_policy"] == "include_both_empty"
    assert legacy["training"]["selection_metric"] == "dice_include_empty"
    with pytest.raises(ValueError, match="Declare data.input_convention"):
        predict(tmp_path / "run", tmp_path / "images/image3.npy", tmp_path / "legacy.npy", checkpoint="last")
    result = predict(tmp_path / "run", tmp_path / "images/image3.npy", tmp_path / "legacy.npy", checkpoint="last",
                     paths={"data": {"input_convention": "uint8"}})
    assert result.shape == (1, 30, 42)


def test_training_benchmark_rejects_loader_only_ignored_activity(tmp_path):
    config = fixture_config(tmp_path, method="baseline", adapter="none")
    config["benchmark"]["scope"] = "end_to_end_train"
    for index in (0, 1):
        path = tmp_path / f"images/mask{index}.npy"
        np.save(path, np.full_like(np.load(path), -1))
    with pytest.raises(ValueError, match="no supervised optimizer steps"):
        benchmark(config, make_model(config))
    assert not (tmp_path / "run/benchmark.json").exists()


def test_legacy_optimizer_membership_and_five_epoch_cosine_are_unchanged(tmp_path):
    config = fixture_config(tmp_path)
    config["training"]["epochs"] = 5
    model = make_model(config)
    optimizer = optimizer_for(model, config)
    scheduler = scheduler_for(optimizer, config)
    assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
    included = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    assert len(included) == len(set(included))
    assert set(included) == {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert all("lora_" in name for name, parameter in model.backbone.named_parameters() if id(parameter) in included)
    for epoch in range(6):
        expected = 1e-6 + (1e-4 - 1e-6) * (1 + math.cos(math.pi * epoch / 5)) / 2
        assert all(group["lr"] == pytest.approx(expected) for group in optimizer.param_groups)
        optimizer.step()
        scheduler.step()


def test_warmup_common_factor_retains_component_lr_ratios_and_floors(tmp_path):
    config = fixture_config(tmp_path)
    settings = config["training"]
    settings.update(epochs=10, lr=3e-4, warmup_epochs=2)
    settings["component_lrs"]["backbone"] = 1e-4
    optimizer = optimizer_for(make_model(config), config)
    scheduler = scheduler_for(optimizer, config)
    assert isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR)
    floor = settings["min_lr"] / settings["lr"]
    for epoch in range(10):
        factor = (epoch + 1) / 2 if epoch < 2 else floor + (1 - floor) * (
            1 + math.cos(math.pi * (epoch - 1) / 8)) / 2
        rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
        assert rates["backbone"] == pytest.approx(1e-4 * factor)
        assert rates["decoder"] == pytest.approx(3e-4 * factor)
        assert rates["decoder"] / rates["backbone"] == pytest.approx(3)
        optimizer.step()
        scheduler.step()
    assert rates["backbone"] == pytest.approx(1e-4 * floor)


def test_group_schedule_cadence_fixed_positive_selection_and_exact_resume(tmp_path):
    config = fixture_config(tmp_path, method="baseline")
    config["training"].update(epochs=6, lr=3e-4, warmup_epochs=2, validation_every=5,
                              selection_metric="dice_gt_positive")
    config["training"]["component_lrs"]["backbone"] = 1e-4
    assert [epoch for epoch in range(6) if validation_due(epoch, config)] == [0, 4, 5]
    train(config, make_model(config), stop_after_epochs=3)
    train(config, make_model(config), resume=tmp_path / "run/last.pt")
    full_config = deepcopy(config)
    full_config["output"]["root"] = str(tmp_path / "full")
    train(full_config, make_model(full_config))
    resumed = torch.load(tmp_path / "run/last.pt", weights_only=True)
    full = torch.load(tmp_path / "full/last.pt", weights_only=True)
    assert resumed["format_version"] == 3 and resumed["step"] == full["step"] == 6
    assert resumed["image_presentations"] == full["image_presentations"] == 12
    assert resumed["scheduler"] == full["scheduler"]
    assert resumed["optimizer"]["param_groups"] == full["optimizer"]["param_groups"]
    for key, value in resumed["model"].items():
        torch.testing.assert_close(value, full["model"][key], rtol=0, atol=0)
    for parameter, values in resumed["optimizer"]["state"].items():
        for name, value in values.items():
            torch.testing.assert_close(value, full["optimizer"]["state"][parameter][name], rtol=0, atol=0)
    assert resumed["rng"]["python"] == full["rng"]["python"]
    assert resumed["rng"]["numpy"] == full["rng"]["numpy"]
    torch.testing.assert_close(resumed["rng"]["torch"], full["rng"]["torch"], rtol=0, atol=0)
    with (tmp_path / "run/metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    for epoch, row in enumerate(rows):
        assert float(row["lr_decoder"]) / float(row["lr_backbone"]) == pytest.approx(3)
        assert int(row["optimizer_steps"]) == 1 and int(row["image_presentations"]) == 2 * (epoch + 1)
        assert float(row["complete_epoch_seconds"]) >= float(row["seconds"]) + float(row["checkpoint_seconds"])
        if epoch in (0, 4, 5):
            assert int(row["gt_positive_cases"]) == 1 and float(row["validation_seconds"]) > 0
        else:
            assert row["val_loss"] == row["dice_gt_positive"] == row["validation_seconds"] == ""
    best = torch.load(tmp_path / "run/best.pt", weights_only=True)
    assert best["epoch"] in (0, 4, 5)
    assert best["best"] == max(float(row["dice_gt_positive"]) for row in rows if row["dice_gt_positive"])


def test_format_two_defaults_and_new_resume_source_guard(tmp_path, monkeypatch):
    import engine
    config = fixture_config(tmp_path, method="baseline", adapter="none")
    train(config, make_model(config), stop_after_epochs=1)
    path = tmp_path / "run/last.pt"
    state = torch.load(path, weights_only=True)
    with monkeypatch.context() as patch:
        patch.setattr(engine, "runtime_source_sha256", lambda: "different-source")
        with pytest.raises(ValueError, match="runtime source identity"):
            train(config, make_model(config), resume=path)
    state["format_version"] = 2
    for key in ("runtime_source_sha256", "image_presentations"):
        del state[key]
    for key in ("hf_gain", "gate_bias", "fusion_placement"):
        del state["config"][key]
    for key in ("component_lrs", "warmup_epochs", "validation_every"):
        del state["config"]["training"][key]
    torch.save(state, path)
    _, restored, _ = load_run(tmp_path / "run", "last")
    assert restored["hf_gain"] == 1 and restored["gate_bias"] == -2 and restored["fusion_placement"] == "coarse"
    assert restored["training"]["warmup_epochs"] == 0 and restored["training"]["validation_every"] == 1
    train(restored, resume=path)
    assert torch.load(path, weights_only=True)["image_presentations"] is None
