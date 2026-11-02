"""Tables and plots from recorded runs; missing evidence remains missing."""
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from config import experiment_settings, external_output, read_yaml, saved_config
from metrics import FOREGROUND_METRICS, FOREGROUND_SUPPORT


PRIMARY_METRICS = ("dice", "iou", "boundary_f1")
METRICS = PRIMARY_METRICS + tuple(f"{score}_{view}" for view in ("nonempty", "include_empty")
                                   for score in PRIMARY_METRICS) + FOREGROUND_METRICS
SUPPORT = ("eligible_pairs", "excluded_both_empty_pairs", "boundary_eligible_pairs", "boundary_unobservable_pairs",
           "ignored_pairs", "negative_case_pairs",
           "false_positive_negative_pairs", "ground_truth_positive_pairs", "valid_pixels", "cases",
           "valid_cases", "ignored_cases", "nonempty_scored_cases", "include_empty_scored_cases") + FOREGROUND_SUPPORT
TIMING_METRICS = ("seconds_per_step", "images_per_second", "peak_memory_bytes")


def _foundation_checkpoint_identity(model):
    identity = model["backbone"].get("checkpoint")
    return {key: value for key, value in identity.items() if key != "path"} if identity else None


def _verify_evaluated_checkpoint(run, evaluation, hashes):
    """Verify current trained bytes, without requiring weights in summary-only archives."""
    if not evaluation:
        return "no_evaluation"
    name, digest = evaluation.get("checkpoint"), evaluation.get("checkpoint_sha256")
    if name not in {"best", "last"}:
        return "unverifiable_checkpoint_name"
    checkpoint = run / f"{name}.pt"
    if not checkpoint.is_file():
        return "unverifiable_missing_checkpoint"
    if not digest:
        return "unverifiable_missing_digest"
    if checkpoint not in hashes:
        with checkpoint.open("rb") as stream:
            hashes[checkpoint] = hashlib.file_digest(stream, "sha256").hexdigest()
    if hashes[checkpoint] != digest:
        raise ValueError(f"Stale evaluation for {checkpoint}: recorded checkpoint_sha256 differs from current bytes. "
                         f"Re-run evaluate for {name} before reporting the current model; the evaluation was preserved.")
    return "verified_current"


def _record(run, config, metadata, evaluation, timing, dataset, kind):
    hardware = evaluation.get("hardware", metadata["hardware"])
    evidence = evaluation or metadata
    timing_config = saved_config(timing["config"], legacy="empty_policy" not in timing["config"].get("task", {})) if timing else None
    timing_scope = timing.get("timing_scope", "model_step")
    timed_split = timing.get("split") or {}
    dataset_compatible = (timed_split.get("manifest_sha256") in (None, dataset) if timing_scope == "model_step"
                          else dataset is not None and timed_split.get("manifest_sha256") == dataset
                          and isinstance(timed_split.get("split"), str) and bool(timed_split["split"].strip()))
    compatible = (bool(timing) and experiment_settings(timing_config) == experiment_settings(config)
                  and timing.get("hardware") == hardware
                  and timing.get("runtime_source_sha256") == evidence.get("runtime_source_sha256")
                  and timing.get("packages") == evidence.get("packages")
                  and _foundation_checkpoint_identity(timing["model"]) == _foundation_checkpoint_identity(metadata["model"])
                  and timing_scope == config["benchmark"]["scope"]
                  and timing.get("batch_size", config["benchmark"]["batch_size"]) == config["benchmark"]["batch_size"]
                  and dataset_compatible)
    parameters = metadata["model"]["parameters"]["total"]
    experiment = experiment_settings(config)
    experiment.pop("benchmark")
    for key in ("seed", "device", "cpu_threads"):
        experiment["training"].pop(key)
    experiment.update(intensity=metadata.get("intensity"),
                      base_checkpoint=_foundation_checkpoint_identity(metadata["model"]),
                      runtime_source_sha256=evidence.get("runtime_source_sha256"), packages=evidence.get("packages"))
    metrics = evaluation.get("metrics", {})
    schema = (metrics.get("metric_schema_version", 1) if metrics else metadata.get("metric_schema_version", 1)) if kind == "segmentation" else None
    empty_policy = metrics.get("empty_policy", config["task"]["empty_policy"])
    if schema in {2, 3} and empty_policy != config["task"]["empty_policy"]:
        raise ValueError("Recorded metric policy differs from saved experiment settings")
    precision = timing.get("precision") if compatible else evidence.get("precision", metadata.get("precision"))
    timing_scope = timing_scope if compatible else None
    batch_size = timing.get("batch_size", config["benchmark"]["batch_size"]) if compatible else None
    protocol = ({key: timing.get(key) for key in ("loader_settings", "included_operations", "excluded_operations", "split",
                                                "synthetic_timing_input")}
                | {"settings": config["benchmark"], "warmup_steps": timing.get("warmup_steps", config["benchmark"]["warmup"])}) if compatible else None
    split = (evaluation.get("split") if kind == "segmentation" else timed_split if compatible else {}) or {}
    return dict(run=str(run), record_kind=kind, dataset=dataset,
                split=split.get("split"), checkpoint=evaluation.get("checkpoint"),
                checkpoint_sha256=evaluation.get("checkpoint_sha256"),
                seed=metadata["seed"], method=config["method"], backbone=config["backbone"], adapter=config["adapter"],
                detail_encoder=config["detail_encoder"] if config["method"] in {"wavelet", "rgb_detail"} else None,
                fusion=config["fusion"] if config["method"] in {"wavelet", "rgb_detail"} else None,
                hardware=json.dumps(hardware, sort_keys=True), experiment=json.dumps(experiment, sort_keys=True),
                metric_schema_version=schema, empty_policy=empty_policy,
                metric_conventions=json.dumps(metrics["metric_conventions"], sort_keys=True) if metrics.get("metric_conventions") else None,
                selection_metric=config["training"]["selection_metric"],
                segmentation_precision=evidence.get("precision", metadata.get("precision")) if kind == "segmentation" else None,
                timing_scope=timing_scope, batch_size=batch_size, precision=precision,
                timing_split=timed_split.get("split") if compatible else None,
                timing_protocol=json.dumps(protocol, sort_keys=True) if protocol is not None else None,
                synthetic_test=metadata["synthetic_test"], total_parameters=parameters["total"],
                trainable_parameters=parameters["trainable"],
                **{metric: timing.get(metric) if compatible else None for metric in TIMING_METRICS},
                **{key: timing.get(key) if compatible else None for key in ("measured_steps", "measured_images", "optimizer_steps")},
                **{metric: metrics.get(metric) for metric in METRICS},
                **{count: metrics.get(count) for count in SUPPORT},
                negative_case_fp_rate=metrics.get("negative_case_fp_rate"), by_class=metrics.get("by_class"))


def read_runs(paths):
    records, found, checkpoint_hashes = [], set(), {}
    for supplied in paths:
        supplied = Path(supplied).resolve()
        for metadata_path in sorted(supplied.rglob("metadata.json")):
            if metadata_path in found:
                continue
            found.add(metadata_path)
            run = metadata_path.parent
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            values = read_yaml(run / "resolved.yaml")
            config = saved_config(values, legacy="empty_policy" not in values.get("task", {}))
            benchmark_path = run / "benchmark.json"
            timing = json.loads(benchmark_path.read_text(encoding="utf-8")) if benchmark_path.exists() else {}
            evaluations = sorted((run / "evaluations").glob("*/*.json")) or [None]
            for evaluation_path in evaluations:
                evaluation = json.loads(evaluation_path.read_text(encoding="utf-8")) if evaluation_path else {}
                status = _verify_evaluated_checkpoint(run, evaluation, checkpoint_hashes)
                record = _record(run, config, metadata, evaluation, timing,
                                 metadata["splits"]["train"]["manifest_sha256"], "segmentation")
                records.append(record | {"checkpoint_verification": status})
        for benchmark_path in sorted(supplied.rglob("benchmark.json")):
            if benchmark_path in found or (benchmark_path.parent / "metadata.json").exists():
                continue
            found.add(benchmark_path)
            timing = json.loads(benchmark_path.read_text(encoding="utf-8"))
            config = saved_config(timing["config"], legacy="empty_policy" not in timing["config"].get("task", {}))
            metadata = dict(timing, seed=config["training"]["seed"],
                            intensity={key: config["data"][key] for key in ("input_convention", "scale", "offset")})
            dataset = (timing.get("split") or {}).get("manifest_sha256")
            records.append(_record(benchmark_path.parent, config, metadata, {}, timing, dataset, "benchmark"))
    if not records:
        raise ValueError("No recorded run metadata or benchmark found; summarize does not generate experiments")
    return records


def _metric_summary(entries, classes=True):
    result = {}
    for metric in METRICS:
        values = [row[metric] for row in entries if row.get(metric) is not None]
        result[metric] = statistics.mean(values) if values else None
        result[f"{metric}_n"] = len(values)
        result[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else None
    for count in (*SUPPORT, "ground_truth_pixels", "prediction_pixels"):
        values = [row[count] for row in entries if row.get(count) is not None]
        result[count] = sum(values) if len(values) == len(entries) else None
        result[f"{count}_n"] = len(values)
    denominator, numerator = result["negative_case_pairs"], result["false_positive_negative_pairs"]
    result["negative_case_fp_rate"] = numerator / denominator if denominator and numerator is not None else None
    if classes:
        labels = sorted({label for row in entries for label in (row.get("by_class") or {})})
        result["by_class"] = {label: _metric_summary([(row.get("by_class") or {}).get(label, {}) for row in entries],
                                                   classes=False)
                              for label in labels} or None
        result["support_aggregation"] = "sum of recorded case/class observations across runs"
    return result


def aggregate(records):
    scientific = ("dataset", "method", "backbone", "adapter", "detail_encoder", "fusion",
                  "hardware", "experiment", "synthetic_test")
    accuracy_grouping = scientific + ("split", "checkpoint", "metric_schema_version", "metric_conventions", "empty_policy",
                                      "selection_metric", "segmentation_precision")
    timing_grouping = scientific + ("timing_split", "timing_scope", "batch_size", "precision", "timing_protocol")
    accuracy_groups, timing_groups = defaultdict(list), defaultdict(list)
    for record in records:
        if record["record_kind"] == "segmentation":
            accuracy_groups[tuple(record[key] for key in accuracy_grouping)].append(record)
        if record["record_kind"] == "benchmark" or record["timing_scope"] is not None:
            timing_groups[tuple(record[key] for key in timing_grouping)].append(record)
    rows = []
    for kind, grouping, groups in (("segmentation", accuracy_grouping, accuracy_groups),
                                   ("benchmark", timing_grouping, timing_groups)):
        for key, candidates in groups.items():
            entries, seen, timing_views = [], {}, defaultdict(set)
            for entry in candidates:
                seed = entry["seed"]
                view = tuple(entry[key] for key in timing_grouping)
                previous = seen.get(seed)
                if previous is not None:
                    evidence_keys = (("checkpoint_sha256", "checkpoint_verification", *METRICS, *SUPPORT,
                                      "negative_case_fp_rate", "metric_conventions", "by_class") if kind == "segmentation" else
                                     (*TIMING_METRICS, "measured_steps", "measured_images", "optimizer_steps"))
                    identical = (entry["run"] == previous["run"] and
                                 all(entry.get(field) == previous.get(field) for field in
                                     (*evidence_keys, "total_parameters", "trainable_parameters")))
                    # One evaluation can have different timing views; one attached benchmark can appear
                    # beside best/last or multiple evaluation splits. Neither is a second observation.
                    shared = (view not in timing_views[seed] if kind == "segmentation" else
                              entry["record_kind"] == previous["record_kind"] == "segmentation")
                    if not identical or not shared:
                        raise ValueError("Duplicate seed within an identical dataset/method/hardware group; select runs explicitly")
                    timing_views[seed].add(view)
                    continue
                seen[seed] = entry
                timing_views[seed].add(view)
                entries.append(entry)
            seeds = [entry["seed"] for entry in entries]
            row = dict.fromkeys((*accuracy_grouping, *timing_grouping))
            row.update(zip(grouping, key))
            row.update(record_kind=kind, aggregation="benchmark" if kind == "benchmark" else "per_dataset",
                   n_seeds=len(seeds), seeds=sorted(seeds))
            if kind == "segmentation":
                row["precision"] = row["segmentation_precision"]
                row["checkpoint_verification_counts"] = dict(Counter(entry["checkpoint_verification"] for entry in entries))
                row["support_by_seed"] = {str(entry["seed"]): {field: entry.get(field) for field in SUPPORT} for entry in entries}
            else:
                row["split"] = row["timing_split"]
            for parameter in ("total_parameters", "trainable_parameters"):
                values = {entry[parameter] for entry in entries}
                if len(values) != 1:
                    raise ValueError("Identical experiment configurations have inconsistent parameter counts")
                row[parameter] = values.pop()
            row.update(_metric_summary(entries if kind == "segmentation" else [{} for _ in entries]))
            for metric in TIMING_METRICS:
                values = [entry[metric] for entry in entries if kind == "benchmark" and entry[metric] is not None]
                row[metric] = statistics.mean(values) if values else None
                row[f"{metric}_n"] = len(values)
                row[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else None
            for count in ("measured_steps", "measured_images", "optimizer_steps"):
                values = [entry[count] for entry in entries if kind == "benchmark" and entry[count] is not None]
                row[count] = sum(values) if len(values) == len(entries) else None
            rows.append(row)
    pooled = defaultdict(list)
    keys = tuple(key for key in accuracy_grouping if key != "dataset")
    for row in rows:
        if row["aggregation"] == "per_dataset" and row["dataset"] is not None:
            pooled[tuple(row[key] for key in keys)].append(row)
    for key, entries in pooled.items():
        if len(entries) < 2:
            continue
        row = dict(zip(keys, key), record_kind="segmentation", dataset="equal_dataset_mean", aggregation="pooled_equal_dataset",
                   n_datasets=len(entries), n_seeds=None, seeds={entry["dataset"]: entry["seeds"] for entry in entries})
        for metric in (*METRICS, "negative_case_fp_rate"):
            values = [entry[metric] for entry in entries if entry[metric] is not None]
            row[metric] = statistics.mean(values) if values else None
            row[f"{metric}_n"] = len(values)
        row["support_by_dataset"] = {entry["dataset"]: {key: entry[key] for key in (*SUPPORT, "negative_case_fp_rate", "by_class",
                                                                                "checkpoint_verification_counts", "support_by_seed")}
                                     for entry in entries}
        for parameter in ("total_parameters", "trainable_parameters"):
            values = {entry[parameter] for entry in entries}
            row[parameter] = values.pop() if len(values) == 1 else None
        rows.append(row)
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                          for key, value in row.items()} for row in rows)


def _selection_value(row):
    value = row.get(row["selection_metric"])
    return row["dice"] if value is None and row["metric_schema_version"] == 1 else value


def summarize(paths, output):
    records = read_runs(paths)
    rows = aggregate(records)
    destination = external_output(output)
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "runs.csv", records)
    write_csv(destination / "summary.csv", rows)
    (destination / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    figures = defaultdict(list)
    for row in rows:
        if row["aggregation"] == "per_dataset" and _selection_value(row) is not None:
            figures[(row["dataset"], row["split"], row["checkpoint"], row["hardware"],
                     row["empty_policy"], row["metric_schema_version"], row["segmentation_precision"],
                     row["selection_metric"], row["metric_conventions"], row["synthetic_test"])].append(row)
    for index, (key, entries) in enumerate(figures.items()):
        labels = [f'{row["backbone"]}\n{row["method"]}/{row["adapter"]}\n{row["detail_encoder"] or ""} {row["fusion"] or ""}\ncfg={hashlib.sha256(row["experiment"].encode()).hexdigest()[:6]} n={row["dice_n"]}' for row in entries]
        fig, axis = plt.subplots(figsize=(max(5, len(entries) * 2), 4))
        axis.bar(range(len(entries)), [_selection_value(row) for row in entries])
        axis.set_xticks(range(len(entries)), labels, fontsize=7)
        axis.set_ylabel(f"{key[7]} ({key[4]})")
        axis.set_ylim(0, 1)
        axis.set_title(f'{"Synthetic reporting fixture — " if key[-1] else ""}{key[0][:12]} / {key[1]} / {key[2]} / schema {key[5]} / {key[6]}')
        fig.tight_layout()
        fig.savefig(destination / f"dice_{index}.png", dpi=150)
        plt.close(fig)
    timings = defaultdict(list)
    for row in rows:
        if row.get("seconds_per_step") is not None:
            key = (row["hardware"], row["timing_scope"], row["batch_size"], row["precision"],
                   row["timing_protocol"], row["synthetic_test"])
            timings[key].append(row)
    for index, (key, entries) in enumerate(timings.items()):
        labels = [f'{row["backbone"]}\n{row["method"]}/{row["adapter"]}\ncfg={hashlib.sha256(row["experiment"].encode()).hexdigest()[:6]} n={row["seconds_per_step_n"]}'
                  for row in entries]
        fig, axis = plt.subplots(figsize=(max(5, len(entries) * 2), 4))
        axis.bar(range(len(entries)), [row["seconds_per_step"] for row in entries])
        axis.set_xticks(range(len(entries)), labels, fontsize=7)
        axis.set_ylabel("Measured seconds per step")
        axis.set_title(f'{"Synthetic fixture — " if key[-1] else ""}{key[1]} / batch {key[2]} / {key[3]}')
        fig.tight_layout()
        fig.savefig(destination / f"timing_{index}.png", dpi=150)
        plt.close(fig)
    return destination
