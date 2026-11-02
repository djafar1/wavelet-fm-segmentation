"""Synthetic logs validate reporting only; these values are not research results."""
import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from config import load_config
from metrics import METRIC_CONVENTIONS
from report import aggregate, read_runs, summarize, write_csv


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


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
    config = load_config(CONFIGS / "baseline.yaml", overrides=overrides)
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
    config = load_config(CONFIGS / "wavelet.yaml")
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


def test_unobservable_boundary_support_is_preserved_in_reports(tmp_path):
    metrics = metric_fixture()
    support = {"boundary_eligible_pairs": 0, "boundary_unobservable_pairs": 3,
               "negative_case_pairs": 1, "false_positive_negative_pairs": 0,
               "negative_case_fp_rate": 0, "ground_truth_positive_pairs": 3}
    metrics.update(support)
    metrics["by_class"]["1"].update(support)
    run = recorded(tmp_path, "boundary-unobservable", 0, metrics=metrics)
    row = aggregate(read_runs([run]))[0]
    assert row["boundary_f1_nonempty"] is None and row["boundary_f1_nonempty_n"] == 0
    assert row["boundary_eligible_pairs"] == 0 and row["boundary_unobservable_pairs"] == 3
    assert row["by_class"]["1"]["boundary_unobservable_pairs"] == 3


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
    config = load_config(CONFIGS / "baseline.yaml", overrides={"training": {"precision": "bf16"},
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
        config = load_config(CONFIGS / "baseline.yaml", overrides={"benchmark": {"scope": scope, "backward": backward,
                                                                              "batch_size": batch}})
        value = benchmark_record(run, config, seconds=index + 1)
        if scope != "model_step":
            value.update(split={"manifest_sha256": "dataset-real-fixture",
                                "split": config["data"]["train_split" if backward else "val_split"]},
                         loader_settings={"workers": 0, "augmentation": "fixture" if backward else None},
                         synthetic_timing_input=False)
            (run / "benchmark.json").write_text(json.dumps(value))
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


@pytest.mark.parametrize("split", [None, {}, {"split": "test"}, {"manifest_sha256": "dataset-a"},
                                    {"manifest_sha256": "dataset-a", "split": " "}])
def test_missing_end_to_end_dataset_provenance_keeps_timing_null(tmp_path, split):
    run = recorded(tmp_path, "trained", 0,
                   overrides={"benchmark": {"scope": "end_to_end_evaluate", "backward": False}})
    value = benchmark_record(run, load_config(run / "resolved.yaml"))
    value["split"] = split
    (run / "benchmark.json").write_text(json.dumps(value))
    record = read_runs([run])[0]
    assert record["seconds_per_step"] is None and record["images_per_second"] is None
    assert record["timing_scope"] is None and record["timing_protocol"] is None


def test_standalone_end_to_end_timing_requires_dataset_provenance(tmp_path):
    run = tmp_path / "benchmark-only"
    run.mkdir()
    config = load_config(CONFIGS / "baseline.yaml",
                         overrides={"benchmark": {"scope": "end_to_end_evaluate", "backward": False}})
    benchmark_record(run, config)
    record = read_runs([run])[0]
    assert record["record_kind"] == "benchmark" and record["dataset"] is None
    assert record["seconds_per_step"] is None and record["measured_images"] is None


def test_evaluation_precision_is_separate_from_attached_timing_precision(tmp_path):
    run = recorded(tmp_path, "precision", 0)
    config = load_config(run / "resolved.yaml")
    value = benchmark_record(run, config)
    value["precision"] = "bf16"  # Explicit reporting fixture, never a GPU execution claim.
    (run / "benchmark.json").write_text(json.dumps(value))
    record = read_runs([run])[0]
    assert record["precision"] == "bf16" and record["segmentation_precision"] == "fp32"


def checkpoint_fixture(run, contents=b"synthetic checkpoint A"):
    """Reporting hashes these bytes without loading a model or real weights."""
    (run / "best.pt").write_bytes(contents)
    path = run / "evaluations/test/best.json"
    evaluation = json.loads(path.read_text())
    digest = hashlib.sha256(contents).hexdigest()
    evaluation["checkpoint_sha256"] = digest
    path.write_text(json.dumps(evaluation))
    return digest


def attached_training_timing(run, config, dataset):
    value = benchmark_record(run, config)
    value.update(split={"manifest_sha256": dataset, "split": "train", "sample_ids": [dataset + "-sample"]},
                 loader_settings={"workers": 0, "shuffle": True}, synthetic_timing_input=False)
    (run / "benchmark.json").write_text(json.dumps(value))
    return value


def test_evaluated_trained_checkpoint_digest_is_retained_and_verified(tmp_path):
    run = recorded(tmp_path, "matching", 0)
    digest = checkpoint_fixture(run)
    record = read_runs([run])[0]
    assert record["checkpoint_sha256"] == digest
    assert record["checkpoint_verification"] == "verified_current"


def test_replaced_named_checkpoint_rejects_stale_evaluation_without_rewriting_it(tmp_path):
    run = recorded(tmp_path, "resumed", 0, dice=.81)
    checkpoint_fixture(run)
    evaluation_path = run / "evaluations/test/best.json"
    original = evaluation_path.read_bytes()
    (run / "best.pt").write_bytes(b"synthetic checkpoint B after resume")
    with pytest.raises(ValueError, match="Stale evaluation.*Re-run evaluate"):
        read_runs([run])
    assert evaluation_path.read_bytes() == original


def test_checkpoint_hashes_do_not_fragment_valid_seed_aggregation(tmp_path):
    digests = []
    for seed, dice in enumerate((.6, .8, 1.)):
        run = recorded(tmp_path, f"seed{seed}", seed, dice=dice)
        digests.append(checkpoint_fixture(run, f"synthetic trained seed {seed}".encode()))
    records = read_runs([tmp_path])
    assert {row["checkpoint_sha256"] for row in records} == set(digests)
    row = aggregate(records)[0]
    assert row["n_seeds"] == row["dice_n"] == 3 and row["dice"] == pytest.approx(.8)
    assert row["checkpoint_verification_counts"] == {"verified_current": 3}


def test_equal_dataset_accuracy_pooling_is_unchanged_by_attached_timing(tmp_path):
    runs = []
    for dataset, dice in (("dataset-a", .8), ("dataset-b", .6)):
        run = recorded(tmp_path, dataset, 0, dataset=dataset, dice=dice,
                       overrides={"benchmark": {"scope": "end_to_end_train", "backward": True}})
        runs.append((run, dataset))
    before = next(row for row in aggregate(read_runs([tmp_path])) if row["aggregation"] == "pooled_equal_dataset")
    for run, dataset in runs:
        attached_training_timing(run, load_config(run / "resolved.yaml"), dataset)
    rows = aggregate(read_runs([tmp_path]))
    after = next(row for row in rows if row["aggregation"] == "pooled_equal_dataset")
    assert before["dice"] == after["dice"] == pytest.approx(.7)
    assert after["n_datasets"] == 2 and set(after["support_by_dataset"]) == {"dataset-a", "dataset-b"}
    assert len([row for row in rows if row["aggregation"] == "benchmark"]) == 2


@pytest.mark.parametrize("timed_seeds", [1, 2])
def test_partial_timing_keeps_three_seed_accuracy_and_actual_timing_support(tmp_path, timed_seeds):
    for seed, dice in enumerate((.4, .6, .8)):
        run = recorded(tmp_path, f"seed{seed}", seed, dice=dice,
                       overrides={"benchmark": {"scope": "end_to_end_train", "backward": True}})
        if seed < timed_seeds:
            attached_training_timing(run, load_config(run / "resolved.yaml"), "dataset-a")
    rows = aggregate(read_runs([tmp_path]))
    accuracy = next(row for row in rows if row["aggregation"] == "per_dataset")
    timing = next(row for row in rows if row["aggregation"] == "benchmark")
    assert accuracy["n_seeds"] == accuracy["dice_n"] == 3 and accuracy["dice"] == pytest.approx(.6)
    assert timing["n_seeds"] == timing["seconds_per_step_n"] == timed_seeds
    assert timing["dice"] is None


@pytest.mark.parametrize("missing,status", [("file", "unverifiable_missing_checkpoint"),
                                           ("digest", "unverifiable_missing_digest")])
def test_summary_archives_and_legacy_digests_are_explicitly_unverifiable(tmp_path, missing, status):
    run = recorded(tmp_path, "archive", 0)
    digest = checkpoint_fixture(run)
    path = run / "evaluations/test/best.json"
    if missing == "file":
        (run / "best.pt").unlink()
    else:
        evaluation = json.loads(path.read_text())
        evaluation.pop("checkpoint_sha256")
        path.write_text(json.dumps(evaluation))
    record = read_runs([run])[0]
    assert record["checkpoint_sha256"] == (digest if missing == "file" else None)
    assert record["checkpoint_verification"] == status
    row = aggregate([record])[0]
    assert row["dice"] == .8 and row["checkpoint_verification_counts"] == {status: 1}


def test_checkpoint_hash_is_cached_across_evaluation_splits_and_exported(tmp_path, monkeypatch):
    run = recorded(tmp_path, "multi-split", 0)
    digest = checkpoint_fixture(run)
    evaluation = json.loads((run / "evaluations/test/best.json").read_text())
    evaluation["split"]["split"] = "validation"
    (run / "evaluations/validation").mkdir()
    (run / "evaluations/validation/best.json").write_text(json.dumps(evaluation))
    original, calls = hashlib.file_digest, []

    def counted(stream, algorithm):
        calls.append(stream.name)
        return original(stream, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", counted)
    output = summarize([run], tmp_path / "summary")
    assert calls == [str(run / "best.pt")]
    with (output / "runs.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 and all(row["checkpoint_sha256"] == digest for row in rows)
    assert all(row["checkpoint_verification"] == "verified_current" for row in rows)
    assert json.loads(rows[0]["experiment"])["base_checkpoint"] is None


def test_timing_variants_of_one_evaluation_count_accuracy_once(tmp_path):
    run = recorded(tmp_path, "two-benchmarks", 0)
    config = load_config(run / "resolved.yaml")
    benchmark_record(run, config)
    first = read_runs([run])[0]
    config["benchmark"].update(batch_size=2, warmup=3)
    (run / "resolved.yaml").write_text(yaml.safe_dump(config))
    benchmark_record(run, config, seconds=.5)
    second = read_runs([run])[0]
    rows = aggregate([first, second])
    accuracy = next(row for row in rows if row["aggregation"] == "per_dataset")
    assert accuracy["n_seeds"] == accuracy["dice_n"] == 1 and accuracy["eligible_pairs"] == 3
    assert "benchmark" not in json.loads(accuracy["experiment"])
    timings = [row for row in rows if row["aggregation"] == "benchmark"]
    assert len(timings) == 2 and {row["batch_size"] for row in timings} == {1, 2}
    with pytest.raises(ValueError, match="Duplicate seed"):
        aggregate([first, second, deepcopy(first)])
    changed_score = deepcopy(second)
    changed_score["dice"] = .1
    with pytest.raises(ValueError, match="Duplicate seed"):
        aggregate([first, changed_score])


def test_different_runs_with_same_seed_fail_despite_different_benchmark_settings(tmp_path):
    recorded(tmp_path, "first", 0)
    recorded(tmp_path, "second", 0, overrides={"benchmark": {"warmup": 3, "batch_size": 2}})
    with pytest.raises(ValueError, match="Duplicate seed"):
        aggregate(read_runs([tmp_path]))


@pytest.mark.parametrize("change", ["training", "runtime", "precision"])
def test_incompatible_scientific_evidence_still_separates_accuracy(tmp_path, change):
    first = recorded(tmp_path, "first", 0)
    second = recorded(tmp_path, "second", 0,
                      overrides={"training": {"lr": .003}} if change == "training" else None)
    if change != "training":
        path = second / "evaluations/test/best.json"
        evaluation = json.loads(path.read_text())
        evaluation.update({"runtime_source_sha256": "other-runtime"} if change == "runtime" else {"precision": "bf16"})
        path.write_text(json.dumps(evaluation))
    rows = aggregate(read_runs([first, second]))
    assert len(rows) == 2 and all(row["dice_n"] == row["n_seeds"] == 1 for row in rows)


def test_one_attached_benchmark_is_not_recounted_for_best_last_and_other_splits(tmp_path):
    run = recorded(tmp_path, "several-evaluations", 0)
    config = load_config(run / "resolved.yaml")
    benchmark_record(run, config)
    evaluation = json.loads((run / "evaluations/test/best.json").read_text())
    evaluation["checkpoint"] = "last"
    (run / "evaluations/test/last.json").write_text(json.dumps(evaluation))
    (run / "evaluations/validation").mkdir()
    evaluation.update(checkpoint="best", split={"split": "validation"})
    (run / "evaluations/validation/best.json").write_text(json.dumps(evaluation))
    rows = aggregate(read_runs([run]))
    assert len([row for row in rows if row["aggregation"] == "per_dataset"]) == 3
    timing = [row for row in rows if row["aggregation"] == "benchmark"]
    assert len(timing) == 1 and timing[0]["seconds_per_step_n"] == timing[0]["n_seeds"] == 1
    assert timing[0]["measured_steps"] == 10 and timing[0]["dice"] is None


@pytest.mark.parametrize("absent", ["split", "evaluation"])
def test_timing_does_not_supply_a_missing_segmentation_split(tmp_path, absent):
    run = recorded(tmp_path, "legacy-split", 0,
                   overrides={"benchmark": {"scope": "end_to_end_train", "backward": True}})
    path = run / "evaluations/test/best.json"
    if absent == "evaluation":
        path.unlink()
    else:
        evaluation = json.loads(path.read_text())
        evaluation.pop("split")
        path.write_text(json.dumps(evaluation))
    before = aggregate(read_runs([run]))[0]
    attached_training_timing(run, load_config(run / "resolved.yaml"), "dataset-a")
    rows = aggregate(read_runs([run]))
    after = next(row for row in rows if row["aggregation"] == "per_dataset")
    assert before["split"] is after["split"] is None
    assert before["dice"] == after["dice"]
    timing = next(row for row in rows if row["aggregation"] == "benchmark")
    assert timing["split"] == "train"


def test_timing_hardware_and_loader_protocols_remain_separate(tmp_path):
    run = tmp_path / "benchmark-only"
    run.mkdir()
    benchmark_record(run, load_config(CONFIGS / "baseline.yaml"))
    original = read_runs([run])[0]
    hardware = deepcopy(original)
    hardware["hardware"] = json.dumps({"device": "Other-CPU-fixture"})
    loader = deepcopy(original)
    protocol = json.loads(loader["timing_protocol"])
    protocol["loader_settings"] = {"workers": 1}
    loader["timing_protocol"] = json.dumps(protocol, sort_keys=True)
    rows = aggregate([original, hardware, loader])
    assert len(rows) == 3 and all(row["seconds_per_step_n"] == 1 for row in rows)


def fixed_positive_fixture(dice, fp_cases=0):
    """Explicit reporting-only observations; no dataset/model result is implied."""
    value = metric_fixture(dice)
    value.update(metric_schema_version=3, metric_conventions=dict(METRIC_CONVENTIONS),
                 dice_gt_positive=dice, iou_gt_positive=dice / 2, boundary_f1_gt_positive=dice / 3,
                 gt_positive_cases=98, gt_negative_cases=20, gt_negative_fp_cases=fp_cases,
                 gt_negative_case_fp_rate=fp_cases / 20, negative_case_foreground_fraction=fp_cases / 200,
                 gt_positive_boundary_scored_cases=98, gt_positive_boundary_unobservable_cases=0,
                 foreground_scored_cases=118, foreground_true_positive_pixels=100,
                 foreground_false_positive_pixels=50, foreground_false_negative_pixels=100,
                 foreground_precision_macro=.4, foreground_recall_macro=.5,
                 foreground_precision_pixel=2 / 3, foreground_recall_pixel=.5,
                 ground_truth_positive_pairs=98, negative_case_pairs=20, false_positive_negative_pairs=fp_cases,
                 eligible_pairs=98 + fp_cases, excluded_both_empty_pairs=20 - fp_cases,
                 cases=118, valid_cases=118, include_empty_scored_cases=118,
                 nonempty_scored_cases=98 + fp_cases, negative_case_fp_rate=fp_cases / 20)
    return value


def test_fixed_positive_seed_mean_std_and_support_are_separate_from_case_support(tmp_path):
    for seed, dice in enumerate((.4, .6, .8)):
        recorded(tmp_path, f"fixed{seed}", seed, metrics=fixed_positive_fixture(dice, fp_cases=seed),
                 overrides={"training": {"selection_metric": "dice_gt_positive"}})
    row = aggregate(read_runs([tmp_path]))[0]
    assert row["selection_metric"] == "dice_gt_positive" and row["metric_schema_version"] == 3
    assert row["dice_gt_positive"] == pytest.approx(.6) and row["dice_gt_positive_std"] == pytest.approx(.2)
    assert row["dice_gt_positive_n"] == row["n_seeds"] == 3
    assert row["gt_positive_cases"] == 294  # Recorded observations across training seeds, not 294 unique cases.
    assert set(row["support_by_seed"]) == {"0", "1", "2"}
    assert all(support["gt_positive_cases"] == 98 and support["gt_negative_cases"] == 20
               for support in row["support_by_seed"].values())
    assert row["negative_case_foreground_fraction"] == pytest.approx(.005)
    assert row["foreground_precision_pixel"] == pytest.approx(2 / 3)
    assert json.loads(row["metric_conventions"]) == METRIC_CONVENTIONS
    output = summarize([tmp_path], tmp_path / "fixed-summary")
    saved = json.loads((output / "summary.json").read_text())[0]
    assert saved["support_by_seed"]["0"]["gt_positive_cases"] == 98


def test_fixed_metrics_do_not_invent_supplementary_legacy_scores_or_pool_semantic_versions(tmp_path):
    recorded(tmp_path, "schema2", 0)
    recorded(tmp_path, "schema3", 0, metrics=fixed_positive_fixture(.7))
    records = read_runs([tmp_path])
    legacy = next(row for row in records if row["metric_schema_version"] == 2)
    assert legacy["dice"] == .8 and legacy["dice_gt_positive"] is None
    assert legacy["foreground_precision_pixel"] is None and legacy["gt_positive_cases"] is None
    rows = aggregate(records)
    assert len(rows) == 2 and all(row["n_seeds"] == 1 for row in rows)
    modern = next(row for row in rows if row["metric_schema_version"] == 3)
    assert modern["dice_gt_positive"] == .7 and modern["gt_positive_cases"] == 98


def test_metric_conventions_and_selection_semantics_separate_accuracy_groups(tmp_path):
    recorded(tmp_path, "fixed-selection", 0, metrics=fixed_positive_fixture(.7),
             overrides={"training": {"selection_metric": "dice_gt_positive"}})
    recorded(tmp_path, "historical-selection", 0, metrics=fixed_positive_fixture(.7))
    rows = aggregate(read_runs([tmp_path]))
    assert len(rows) == 2 and {row["selection_metric"] for row in rows} == {"dice_nonempty", "dice_gt_positive"}
    convention = deepcopy(read_runs([tmp_path / "fixed-selection"])[0])
    convention["metric_conventions"] = json.dumps({**METRIC_CONVENTIONS, "foreground_macro": "different convention"})
    assert len(aggregate([read_runs([tmp_path / "fixed-selection"])[0], convention])) == 2
