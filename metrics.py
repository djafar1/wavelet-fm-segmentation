"""Per-case overlap/boundary metrics and shared masked segmentation losses."""

from __future__ import annotations

import math
import torch
from torch.nn import functional as F

from data import validate_labels, validate_task


def segmentation_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    task: dict,
    valid: torch.Tensor | None = None,
    bce_weight: float = 1.0,
    dice_weight: float = 1.0,
) -> torch.Tensor:
    """BCE/CE plus per-image soft Dice, averaging valid cases/classes equally.

    Empty soft masks use epsilon-smoothed Dice; all-ignored batches yield zero.
    bce_weight also weights multiclass cross entropy.
    """
    validate_task(task)
    if logits.ndim != 4 or targets.ndim != 3 or logits.shape[0] != targets.shape[0] or logits.shape[-2:] != targets.shape[-2:]:
        raise ValueError("Expected matching BCHW logits and BHW targets")
    if logits.shape[1] != task["num_classes"] or targets.dtype != torch.long:
        raise ValueError("Logit channels/target dtype do not match the task")
    if not math.isfinite(bce_weight) or not math.isfinite(dice_weight) or bce_weight < 0 or dice_weight < 0 or bce_weight + dice_weight == 0:
        raise ValueError("Loss weights must be nonnegative with a positive sum")
    for target in targets:
        validate_labels(target, task)
    pixel_valid = targets != task.get("ignore_index", -1)
    if valid is not None:
        if valid.shape != targets.shape or valid.dtype != torch.bool:
            raise ValueError("valid must be a boolean BHW tensor matching targets")
        pixel_valid &= valid
    if not bool(pixel_valid.any()):
        return logits.reshape(-1)[:0].sum()
    # FP32 reductions prevent large FP16 segmentation canvases overflowing Dice.
    logits = logits.float()
    safe_target = torch.where(pixel_valid, targets, 0)
    if task["kind"] == "binary":
        probabilities = logits.sigmoid()
        one_hot = safe_target[:, None].to(logits.dtype)
        pixel_loss = F.binary_cross_entropy_with_logits(logits[:, 0], safe_target.to(logits.dtype), reduction="none")
        if task.get("include_background", False):
            probabilities = torch.cat((1 - probabilities, probabilities), dim=1)
            one_hot = torch.cat((1 - one_hot, one_hot), dim=1)
    else:
        probabilities = logits.softmax(dim=1)
        one_hot = F.one_hot(safe_target, logits.shape[1]).permute(0, 3, 1, 2).to(logits.dtype)
        pixel_loss = F.cross_entropy(logits, safe_target, reduction="none")
        if not task.get("include_background", False):
            probabilities, one_hot = probabilities[:, 1:], one_hot[:, 1:]
    weights = pixel_valid[:, None].to(logits.dtype)
    probabilities, one_hot = probabilities * weights, one_hot * weights
    numerator = 2 * (probabilities * one_hot).sum(dim=(-2, -1))
    denominator = (probabilities + one_hot).sum(dim=(-2, -1))
    dice = (numerator + 1e-6) / (denominator + 1e-6)
    valid_cases = pixel_valid.flatten(1).any(1)
    return bce_weight * pixel_loss[pixel_valid].mean() + dice_weight * (1 - dice[valid_cases].mean())


def logits_to_labels(logits: torch.Tensor, task: dict) -> torch.Tensor:
    validate_task(task)
    if logits.ndim not in {3, 4} or logits.shape[-3] != task["num_classes"] or not logits.is_floating_point():
        raise ValueError("Expected CHW or BCHW floating logits with task channels")
    if task["kind"] == "binary":
        return (logits.select(-3, 0).float().sigmoid() >= task.get("threshold", 0.5)).long()
    return logits.argmax(dim=-3)


def _boundary(mask: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Four-neighbor inner boundary; no artificial boundary at ignored pixels."""
    result = torch.zeros_like(mask)
    # Outside the image is background; ignored neighbors do not create boundaries.
    result[0] |= mask[0]
    result[-1] |= mask[-1]
    result[:, 0] |= mask[:, 0]
    result[:, -1] |= mask[:, -1]
    result[1:] |= mask[1:] & ~mask[:-1] & valid[:-1]
    result[:-1] |= mask[:-1] & ~mask[1:] & valid[1:]
    result[:, 1:] |= mask[:, 1:] & ~mask[:, :-1] & valid[:, :-1]
    result[:, :-1] |= mask[:, :-1] & ~mask[:, 1:] & valid[:, 1:]
    return result & valid


def boundary_f1(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, tolerance: int) -> float:
    """Boundary matching with a Euclidean disk of radius tolerance in pixels.

    Both empty boundaries score 1; exactly one empty scores 0.
    """
    prediction_boundary, target_boundary = _boundary(prediction, valid), _boundary(target, valid)
    predicted_count, target_count = int(prediction_boundary.sum()), int(target_boundary.sum())
    if predicted_count == 0 or target_count == 0:
        return 1.0 if predicted_count == target_count else 0.0
    coordinates = torch.arange(-tolerance, tolerance + 1, device=prediction.device)
    yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
    disk = ((xx * xx + yy * yy) <= tolerance * tolerance).to(torch.float32)[None, None]
    prediction_region = F.conv2d(prediction_boundary[None, None].float(), disk, padding=tolerance)[0, 0] > 0
    target_region = F.conv2d(target_boundary[None, None].float(), disk, padding=tolerance)[0, 0] > 0
    precision = float((prediction_boundary & target_region).sum()) / predicted_count
    recall = float((target_boundary & prediction_region).sum()) / target_count
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def per_case_metrics(prediction: torch.Tensor, target: torch.Tensor, task: dict) -> dict:
    """Named per-case class macros, with separate empty/ignored support and FP rates."""
    validate_labels(target, task)
    if prediction.ndim == 3:
        prediction = logits_to_labels(prediction, task)
    if prediction.ndim != 2 or prediction.shape != target.shape or prediction.dtype != torch.long:
        raise ValueError("Predicted labels must match the target HW integer map")
    if prediction.device != target.device:
        target = target.to(prediction.device)
    upper = 2 if task["kind"] == "binary" else task["num_classes"]
    if bool(((prediction < 0) | (prediction >= upper)).any()):
        raise ValueError("Prediction contains invalid class IDs")
    valid = target != task.get("ignore_index", -1)
    valid_pixels = int(valid.sum())
    classes = list(range(0 if task.get("include_background", False) else 1, upper))
    by_class = {}
    for label in classes:
        pred, truth = (prediction == label) & valid, (target == label) & valid
        intersection, pred_size, truth_size = int((pred & truth).sum()), int(pred.sum()), int(truth.sum())
        denominator, union = pred_size + truth_size, pred_size + truth_size - intersection
        both_empty = valid_pixels > 0 and denominator == 0
        eligible = valid_pixels > 0 and not both_empty
        negative = valid_pixels > 0 and truth_size == 0
        false_positive = negative and pred_size > 0
        scores = {
            "dice": (2 * intersection / denominator if denominator else 1.0) if valid_pixels else None,
            "iou": (intersection / union if union else 1.0) if valid_pixels else None,
            "boundary_f1": (
                0.0 if (pred_size == 0) != (truth_size == 0)
                else boundary_f1(pred, truth, valid, task.get("boundary_tolerance", 2))
            ) if valid_pixels else None,
        }
        by_class[str(label)] = {
            **{f"{name}_include_empty": value for name, value in scores.items()},
            **{f"{name}_nonempty": value if eligible else None for name, value in scores.items()},
            "ground_truth_pixels": truth_size, "prediction_pixels": pred_size,
            "eligible_pairs": int(eligible), "excluded_both_empty_pairs": int(both_empty),
            "ignored_pairs": int(valid_pixels == 0),
            "ground_truth_positive_pairs": int(valid_pixels > 0 and truth_size > 0),
            "negative_case_pairs": int(negative), "false_positive_negative_pairs": int(false_positive),
            "negative_case_fp_rate": float(false_positive) if negative else None,
        }
    result = _summarize_observations(list(by_class.values()), task)
    result.update(by_class=by_class, valid_pixels=valid_pixels)
    for values in by_class.values():
        _select_primary(values, task)
    return result


def _select_primary(result: dict, task: dict) -> None:
    policy = task.get("empty_policy", "exclude_both_empty")
    suffix = "nonempty" if policy == "exclude_both_empty" else "include_empty"
    for name in ("dice", "iou", "boundary_f1"):
        result[name] = result[f"{name}_{suffix}"]
    result.update(empty_policy=policy, metric_schema_version=2)


def _summarize_observations(observations: list[dict], task: dict) -> dict:
    result = {}
    for name in ("dice", "iou", "boundary_f1"):
        for view in ("nonempty", "include_empty"):
            key = f"{name}_{view}"
            values = [row[key] for row in observations if row[key] is not None]
            result[key] = sum(values) / len(values) if values else None
    for key in ("eligible_pairs", "excluded_both_empty_pairs", "ignored_pairs", "ground_truth_positive_pairs",
                "negative_case_pairs", "false_positive_negative_pairs"):
        result[key] = sum(row[key] for row in observations)
    denominator = result["negative_case_pairs"]
    result["negative_case_fp_rate"] = result["false_positive_negative_pairs"] / denominator if denominator else None
    _select_primary(result, task)
    return result


def aggregate_case_metrics(cases: list[dict], task: dict) -> dict:
    """Equal case weighting of class macros; support and negative FP counts are pooled."""
    validate_task(task)
    policy = task.get("empty_policy", "exclude_both_empty")
    if any(row.get("metric_schema_version") != 2 or row.get("empty_policy") != policy for row in cases):
        raise ValueError("Cannot aggregate metric cases with different schemas or empty policies")
    upper = 2 if task["kind"] == "binary" else task["num_classes"]
    classes = list(range(0 if task.get("include_background", False) else 1, upper))
    if any(set(row["by_class"]) != {str(label) for label in classes} for row in cases):
        raise ValueError("Cannot aggregate cases with different configured class sets")
    result = _summarize_observations(cases, task)
    result.update(cases=len(cases), valid_cases=sum(row["valid_pixels"] > 0 for row in cases),
                  ignored_cases=sum(row["valid_pixels"] == 0 for row in cases),
                  nonempty_scored_cases=sum(row["eligible_pairs"] > 0 for row in cases),
                  include_empty_scored_cases=sum(row["valid_pixels"] > 0 for row in cases),
                  valid_pixels=sum(row["valid_pixels"] for row in cases))
    result["by_class"] = {}
    for label in classes:
        observations = [row["by_class"][str(label)] for row in cases]
        values = _summarize_observations(observations, task)
        for key in ("ground_truth_pixels", "prediction_pixels"):
            values[key] = sum(row[key] for row in observations)
        result["by_class"][str(label)] = values
    return result
