"""Synthetic logs validate reporting only; these values are not research results."""
import csv
import json
from copy import deepcopy

import pytest
import yaml

from config import load_config
from report import aggregate, read_runs, summarize, write_csv


def metric_fixture(dice=.8):
    metrics = dict(metric_schema_version=2, empty_policy="exclude_both_empty", dice=dice, iou=None,
                   boundary_f1=None, dice_nonempty=dice, iou_nonempty=None, boundary_f1_nonempty=None,
                   dice_include_empty=(3 * dice + 1) / 4, iou_include_empty=None, boundary_f1_include_empty=None,
                   eligible_pairs=3, excluded_both_empty_pairs=1, ignored_pairs=0, negative_case_pairs=2,
                   false_positive_negative_pairs=1, ground_truth_positive_pairs=2, valid_pixels=100,
                   negative_case_fp_rate=.5, cases=4, valid_cases=4, ignored_cases=0,
                   nonempty_scored_cases=3, include_empty_scored_cases=4)
    metrics["by_class"] = {"1": {key: value for key, value in metrics.items()
                                if key not in {"cases", "valid_cases", "ignored_cases", "nonempty_scored_cases",
                                               "include_empty_scored_cases"}} | {"ground_truth_pixels": 20,
                                                                               "prediction_pixels": 25}}
    return metrics


def recorded(root, name, seed, dataset="dataset-a", dice=.8, hardware="CPU-fixture", overrides=None,
             metrics=None, legacy=False):
    run = root / name
    run.mkdir()
    overrides = deepcopy(overrides or {})
    overrides.setdefault("training", {})["seed"] = seed
    config = load_config("configs/baseline.yaml", overrides=overrides)
    if legacy:
        config["task"].pop("empty_policy")
        config["training"].pop("selection_metric")
        config["benchmark"].pop("scope")
    (run / "resolved.yaml").write_text(yaml.safe_dump(config))
    metadata = {"seed": seed, "synthetic_test": True, "hardware": {"device": hardware},
                "precision": "fp32",
                "splits": {"train": {"manifest_sha256": dataset}},
                "model": {"parameters": {"total": {"total": 100, "trainable": 20}},
                          "backbone": {"checkpoint": None}}}
    if not legacy:
        metadata["metric_schema_version"] = 2
    (run / "metadata.json").write_text(json.dumps(metadata))
    directory = run / "evaluations/test"
    directory.mkdir(parents=True)
    (directory / "best.json").write_text(json.dumps({"split": {"split": "test"}, "checkpoint": "best",
                                                   "precision": "fp32",
                                                   "metrics": metrics if metrics is not None else
                                                       ({"dice": dice, "iou": None, "boundary_f1": None} if legacy
                                                        else metric_fixture(dice))}))
    return run


def test_seed_dataset_hardware_preservation_and_plotting(tmp_path):
    recorded(tmp_path, "a0", 0, dice=.6)
    recorded(tmp_path, "a1", 1, dice=.8)
    recorded(tmp_path, "b0", 0, dataset="dataset-b", dice=.4)
    recorded(tmp_path, "other-hardware", 0, dice=.1, hardware="GPU-fixture")
    rows = aggregate(read_runs([tmp_path]))
    per_dataset = [row for row in rows if row["aggregation"] == "per_dataset"]
    cpu_a = next(row for row in per_dataset if row["dataset"] == "dataset-a" and "CPU-fixture" in row["hardware"])
    assert cpu_a["dice"] == pytest.approx(.7) and cpu_a["n_seeds"] == 2
    assert cpu_a["dice_std"] == pytest.approx(.2 / 2 ** .5)
    assert cpu_a["iou"] is None and cpu_a["iou_n"] == 0
    pooled = [row for row in rows if row["aggregation"] == "pooled_equal_dataset"]
    assert len(pooled) == 1 and pooled[0]["dice"] == pytest.approx(.55) and pooled[0]["n_datasets"] == 2
    assert pooled[0]["n_seeds"] is None
    output = summarize([tmp_path], tmp_path / "report")
    assert (output / "summary.csv").is_file() and list(output.glob("dice_*.png"))
    assert "Synthetic reporting fixture" not in (output / "summary.csv").read_text()  # explicit synthetic_test column
    assert all(row["synthetic_test"] for row in json.loads((output / "summary.json").read_text()))


def test_missing_evaluations_are_blank_and_duplicate_seed_rejected(tmp_path):
    run = recorded(tmp_path, "a0", 0)
    (run / "evaluations/test/best.json").unlink()
    entries = read_runs([tmp_path])
    assert entries[0]["dice"] is None and entries[0]["split"] is None
    assert aggregate(entries)[0]["dice"] is None
    duplicated = [*entries, deepcopy(entries[0])]
    with pytest.raises(ValueError, match="Duplicate seed"):
        aggregate(duplicated)
    with pytest.raises(ValueError, match="No recorded"):
        read_runs([tmp_path / "absent"])


def benchmark_record(run, config, hardware="CPU-fixture", seconds=.25):
    value = {"config": config, "hardware": {"device": hardware}, "synthetic_test": True,
             "synthetic_timing_input": True, "seconds_per_step": seconds, "peak_memory_bytes": None,
             "timing_scope": config["benchmark"]["scope"], "batch_size": config["benchmark"]["batch_size"],
             "precision": "fp32", "measured_steps": config["benchmark"]["steps"],
             "measured_images": config["benchmark"]["steps"] * config["benchmark"]["batch_size"],
             "optimizer_steps": config["benchmark"]["steps"] if config["benchmark"]["backward"] else 0,
             "warmup_steps": config["benchmark"]["warmup"], "loader_settings": None, "split": None,
             "included_operations": "fixture forward, backward and optimizer" if config["benchmark"]["backward"] else "fixture forward",
             "excluded_operations": ["initialization"],
             "model": {"parameters": {"total": {"total": 100, "trainable": 20}},
                       "backbone": {"checkpoint": None}}, "runtime_source_sha256": None, "packages": None}
    (run / "benchmark.json").write_text(json.dumps(value))
    return value


def test_benchmark_timing_cannot_be_relabelled_with_evaluation_hardware(tmp_path):
    run = recorded(tmp_path, "trained", 0)
    config = load_config(run / "resolved.yaml")
    benchmark_record(run, config)
    assert read_runs([tmp_path])[0]["seconds_per_step"] == .25
    evaluation_path = run / "evaluations/test/best.json"
    evaluation = json.loads(evaluation_path.read_text())
    evaluation["hardware"] = {"device": "Other-GPU-fixture"}
    evaluation_path.write_text(json.dumps(evaluation))
    records = read_runs([tmp_path])
    assert "Other-GPU-fixture" in records[0]["hardware"]
    assert records[0]["seconds_per_step"] is None
    assert records[0]["peak_memory_bytes"] is None


def test_standalone_benchmark_preserves_recorded_measurements_without_segmentation(tmp_path):
    run = tmp_path / "benchmark-only"
    run.mkdir()
    config = load_config("configs/wavelet.yaml")
    benchmark_record(run, config, seconds=.125)
    records = read_runs([tmp_path, run])
    assert len(records) == 1
    assert records[0]["record_kind"] == "benchmark" and records[0]["dataset"] is None
    assert records[0]["dice"] is None and records[0]["iou"] is None and records[0]["boundary_f1"] is None
    assert records[0]["seconds_per_step"] == .125
    rows = aggregate(records)
    assert len(rows) == 1 and rows[0]["aggregation"] == "benchmark"
    assert rows[0]["n_seeds"] == 1 and rows[0]["total_parameters"] == 100
    assert rows[0]["seconds_per_step_n"] == 1 and rows[0]["dice_n"] == 0
    output = summarize([run], tmp_path / "summary")
    saved = json.loads((output / "summary.json").read_text())[0]
    assert saved["seconds_per_step"] == .125 and saved["dice"] is None
    assert list(output.glob("timing_*.png")) and not list(output.glob("dice_*.png"))


@pytest.mark.parametrize("field,new_value", [("packages", {"torch": "different-version"}),
                                              ("runtime_source_sha256", "different-code")])
def test_benchmark_provenance_mismatch_excludes_timing(tmp_path, field, new_value):
    run = recorded(tmp_path, "trained", 0)
    config = load_config(run / "resolved.yaml")
    value = benchmark_record(run, config)
    value[field] = new_value
    (run / "benchmark.json").write_text(json.dumps(value))
    assert read_runs([run])[0]["seconds_per_step"] is None


def test_legacy_metrics_keep_original_policy_without_inventing_nonempty_views(tmp_path):
    recorded(tmp_path, "legacy", 0, dice=.9, legacy=True)
    recorded(tmp_path, "current", 0, dice=.4)
    records = read_runs([tmp_path])
    legacy = next(row for row in records if row["metric_schema_version"] == 1)
    assert legacy["empty_policy"] == "include_both_empty"
    assert legacy["selection_metric"] == "dice_include_empty"
    assert legacy["dice"] == .9
    assert legacy["dice_nonempty"] is None and legacy["dice_include_empty"] is None
    assert legacy["eligible_pairs"] is None and legacy["by_class"] is None
    rows = aggregate(records)
    assert len(rows) == 2  # Same seed is safe because schema/policy evidence differs.
    old = next(row for row in rows if row["metric_schema_version"] == 1)
    assert old["dice_nonempty_n"] == 0 and old["dice_include_empty_n"] == 0
    assert old["negative_case_fp_rate"] is None


def test_metric_support_is_exported_and_fp_rate_uses_recorded_counts(tmp_path):
    first, second = metric_fixture(.5), metric_fixture(.7)
    second.update(eligible_pairs=7, excluded_both_empty_pairs=5, negative_case_pairs=6,
                  false_positive_negative_pairs=1, ground_truth_positive_pairs=6,
                  negative_case_fp_rate=1 / 6, valid_pixels=300, cases=12, valid_cases=12,
                  nonempty_scored_cases=7, include_empty_scored_cases=12, dice_include_empty=(7 * .7 + 5) / 12)
    second["by_class"]["1"].update({key: second[key] for key in ("eligible_pairs", "excluded_both_empty_pairs",
                                                               "negative_case_pairs", "false_positive_negative_pairs",
                                                               "ground_truth_positive_pairs", "negative_case_fp_rate",
                                                               "valid_pixels", "dice_include_empty")})
    recorded(tmp_path, "seed0", 0, metrics=first)
    recorded(tmp_path, "seed1", 1, metrics=second)
    row = aggregate(read_runs([tmp_path]))[0]
    assert row["dice_nonempty"] == pytest.approx(.6)
    assert row["dice_include_empty"] == pytest.approx((first["dice_include_empty"] + second["dice_include_empty"]) / 2)
    assert row["eligible_pairs"] == 10 and row["excluded_both_empty_pairs"] == 6
    assert row["negative_case_pairs"] == 8 and row["false_positive_negative_pairs"] == 2
    assert row["negative_case_fp_rate"] == .25 and row["valid_pixels"] == 400
    assert row["by_class"]["1"]["negative_case_fp_rate"] == .25
    assert row["by_class"]["1"]["ground_truth_pixels"] == 40
    path = tmp_path / "table.csv"
    write_csv(path, [row])
    exported = next(csv.DictReader(path.open()))
    assert exported["empty_policy"] == "exclude_both_empty"
    assert json.loads(exported["by_class"])["1"]["eligible_pairs"] == 10
    assert "across runs" in exported["support_aggregation"]


def test_metric_policy_mismatch_is_rejected_and_missing_views_remain_null(tmp_path):
    metrics = metric_fixture()
    metrics["empty_policy"] = "include_both_empty"
    run = recorded(tmp_path, "mismatch", 0, metrics=metrics)
    with pytest.raises(ValueError, match="metric policy"):
        read_runs([run])
    metrics.update(empty_policy="exclude_both_empty", dice=None, dice_nonempty=None)
    (run / "evaluations/test/best.json").write_text(json.dumps({"metrics": metrics}))
    row = aggregate(read_runs([run]))[0]
    assert row["dice"] is None and row["dice_n"] == 0 and row["dice_nonempty_n"] == 0
    assert row["dice_include_empty"] is not None


def test_distinct_current_empty_policies_and_partial_support_are_preserved(tmp_path):
    recorded(tmp_path, "nonempty", 0)
    included = metric_fixture()
    included.update(empty_policy="include_both_empty", dice=included["dice_include_empty"])
    recorded(tmp_path, "include-empty", 0, metrics=included,
             overrides={"task": {"empty_policy": "include_both_empty"},
                        "training": {"selection_metric": "dice_include_empty"}})
    rows = aggregate(read_runs([tmp_path]))
    assert len(rows) == 2 and {row["empty_policy"] for row in rows} == {"exclude_both_empty", "include_both_empty"}
    partial = deepcopy(next(record for record in read_runs([tmp_path]) if record["empty_policy"] == "exclude_both_empty"))
    complete = deepcopy(partial)
    partial.update(seed=1, eligible_pairs=None)
    row = aggregate([complete, partial])[0]
    assert row["eligible_pairs"] is None and row["eligible_pairs_n"] == 1


@pytest.mark.parametrize("missing", ["all_classes", "one_label"])
def test_missing_class_evidence_keeps_support_incomplete_across_runs(tmp_path, missing):
    recorded(tmp_path, "complete", 0)
    metrics = metric_fixture()
    metrics["by_class"] = None if missing == "all_classes" else {"2": metrics["by_class"]["1"]}
    recorded(tmp_path, "missing", 1, metrics=metrics)
    row = aggregate(read_runs([tmp_path]))[0]
    class_result = row["by_class"]["1"]
    assert row["n_seeds"] == 2 and class_result["dice_n"] == 1
    assert class_result["dice"] == .8  # The recorded class value remains usable.
    assert class_result["eligible_pairs"] is None and class_result["eligible_pairs_n"] == 1
    assert class_result["ground_truth_pixels"] is None and class_result["ground_truth_pixels_n"] == 1
    assert class_result["negative_case_pairs"] is None and class_result["negative_case_fp_rate"] is None


def test_timing_attachment_ignores_storage_paths_but_preserves_checkpoint_identity(tmp_path):
    run = recorded(tmp_path, "relocated", 0)
    config = load_config(run / "resolved.yaml")
    relocated = deepcopy(config)
    relocated["checkpoint"] = "E:/weights/relocated.pt"
    relocated["data"].update(root="E:/data", manifest="E:/data/split.csv")
    relocated["output"]["root"] = "E:/runs/benchmark"
    value = benchmark_record(run, relocated)
    assert read_runs([run])[0]["seconds_per_step"] == .25
    value["model"]["backbone"]["checkpoint"] = {"sha256": "another-weight-file", "path": "E:/weights/relocated.pt"}
    (run / "benchmark.json").write_text(json.dumps(value))
    assert read_runs([run])[0]["seconds_per_step"] is None


@pytest.mark.parametrize("field,value", [("timing_scope", "end_to_end_train"), ("batch_size", 2)])
def test_timing_declaration_conflicting_with_saved_protocol_is_not_attached(tmp_path, field, value):
    run = recorded(tmp_path, "conflict", 0)
    timing = benchmark_record(run, load_config(run / "resolved.yaml"))
    timing[field] = value
    (run / "benchmark.json").write_text(json.dumps(timing))
    assert read_runs([run])[0]["seconds_per_step"] is None


@pytest.mark.parametrize("scope,backward", [("model_step", True), ("end_to_end_train", True),
                                          ("end_to_end_evaluate", False)])
def test_standalone_timing_scope_precision_and_dataset_identity_are_explicit(tmp_path, scope, backward):
    run = tmp_path / scope
    run.mkdir()
    config = load_config("configs/baseline.yaml", overrides={"training": {"precision": "bf16"},
                                                           "benchmark": {"scope": scope, "backward": backward}})
    value = benchmark_record(run, config)
    if scope != "model_step":
        value.update(split={"manifest_sha256": "dataset-real-fixture", "split": "train" if backward else "test"},
                     loader_settings={"workers": 0, "augmentation": "fixture" if backward else None},
                     synthetic_timing_input=False)
    (run / "benchmark.json").write_text(json.dumps(value))
    record = read_runs([run])[0]
    assert record["timing_scope"] == scope and record["batch_size"] == 1
    assert record["precision"] == "fp32"  # Recorded effective precision takes precedence over requested bf16.
    assert record["dataset"] == (None if scope == "model_step" else "dataset-real-fixture")
    assert json.loads(record["timing_protocol"])["split"] == value["split"]
    row = aggregate([record])[0]
    assert row["measured_steps"] == 10 and row["measured_images"] == 10
    assert row["timing_scope"] == scope and row["dice"] is None and row["eligible_pairs"] is None


def test_distinct_timing_scopes_batch_sizes_and_effective_precision_are_not_averaged(tmp_path):
    records = []
    for index, (scope, backward, batch) in enumerate((("model_step", True, 1), ("end_to_end_train", True, 1),
                                                    ("end_to_end_evaluate", False, 1), ("model_step", True, 2))):
        run = tmp_path / str(index)
        run.mkdir()
        config = load_config("configs/baseline.yaml", overrides={"benchmark": {"scope": scope, "backward": backward,
                                                                              "batch_size": batch}})
        benchmark_record(run, config, seconds=index + 1)
        records.extend(read_runs([run]))
    other_precision = deepcopy(records[0])
    other_precision["precision"] = "bf16"
    other_precision["seconds_per_step"] = 10
    rows = aggregate([*records, other_precision])
    assert len(rows) == 5 and all(row["seconds_per_step_n"] == 1 for row in rows)
    assert sorted(row["seconds_per_step"] for row in rows) == [1, 2, 3, 4, 10]


def test_end_to_end_attachment_requires_matching_manifest_and_protocol(tmp_path):
    run = recorded(tmp_path, "trained", 0, overrides={"benchmark": {"scope": "end_to_end_evaluate", "backward": False}})
    config = load_config(run / "resolved.yaml")
    value = benchmark_record(run, config)
    value["split"] = {"manifest_sha256": "different-data", "split": "test"}
    (run / "benchmark.json").write_text(json.dumps(value))
    assert read_runs([run])[0]["seconds_per_step"] is None
    value["split"]["manifest_sha256"] = "dataset-a"
    (run / "benchmark.json").write_text(json.dumps(value))
    assert read_runs([run])[0]["seconds_per_step"] == .25
    value["config"]["training"]["lr"] *= 2
    (run / "benchmark.json").write_text(json.dumps(value))
    assert read_runs([run])[0]["seconds_per_step"] is None


def test_evaluation_precision_is_separate_from_attached_timing_precision(tmp_path):
    run = recorded(tmp_path, "precision", 0)
    config = load_config(run / "resolved.yaml")
    value = benchmark_record(run, config)
    value["precision"] = "bf16"  # Explicit reporting fixture, never a GPU execution claim.
    (run / "benchmark.json").write_text(json.dumps(value))
    record = read_runs([run])[0]
    assert record["precision"] == "bf16" and record["segmentation_precision"] == "fp32"
