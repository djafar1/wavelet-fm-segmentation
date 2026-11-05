"""Posthoc binary native-pixel HD95; independent of all training runtimes."""
import math
import statistics

import numpy as np


PROTOCOL_VERSION = "native_pixel_hd95_max_directed95_cross4_numpy_chunked_v2"


ALGORITHM_ID = "numpy_exact_integer_coordinate_minima_chunked256x4096_v2"
PAIR_CHUNK_ROWS = 256
PAIR_CHUNK_COLS = 4096


def directed_contour_distances(prediction_boundary, target_boundary):
    """Exact Euclidean nearest-contour distances, with bounded pair blocks.

    One integer squared-distance matrix block updates both directed minima.
    Blocking changes memory use only, not which contour points are compared.
    No SciPy package or alternate runtime algorithm is used.
    """
    p = np.argwhere(prediction_boundary).astype(np.int64, copy=False)
    g = np.argwhere(target_boundary).astype(np.int64, copy=False)
    if not len(p) or not len(g):
        raise ValueError("Both contours must contain points before distance reduction")
    largest = max(max(prediction_boundary.shape), max(target_boundary.shape))
    if 2 * (largest - 1) ** 2 > np.iinfo(np.int64).max:
        raise ValueError("Image coordinates exceed exact int64 squared-distance range")
    p_min = np.full(len(p), np.iinfo(np.int64).max, dtype=np.int64)
    g_min = np.full(len(g), np.iinfo(np.int64).max, dtype=np.int64)
    for i in range(0, len(p), PAIR_CHUNK_ROWS):
        a = p[i:i + PAIR_CHUNK_ROWS]
        for j in range(0, len(g), PAIR_CHUNK_COLS):
            b = g[j:j + PAIR_CHUNK_COLS]
            dy = a[:, None, 0] - b[None, :, 0]
            dx = a[:, None, 1] - b[None, :, 1]
            np.square(dy, out=dy)
            np.square(dx, out=dx)
            dy += dx
            squared = dy
            p_min[i:i + len(a)] = np.minimum(p_min[i:i + len(a)], squared.min(axis=1))
            g_min[j:j + len(b)] = np.minimum(g_min[j:j + len(b)], squared.min(axis=0))
    return np.sqrt(p_min.astype(np.float64)), np.sqrt(g_min.astype(np.float64))


def _mask(value, name):
    value = np.asarray(value)
    if value.ndim != 2 or min(value.shape) < 1 or value.dtype != np.bool_:
        raise ValueError(name + " must be a nonempty HW boolean mask")
    return value


def inner_boundary(mask, valid=None):
    """Four-connected inner pixel boundary, with ignored neighbors excluded.

    This is binary erosion with a five-pixel cross and background outside the
    image. Ignored pixels are filled for the erosion only, so an ignored hole
    does not create an artificial contour. This matches the frozen BF1 masks.
    """
    mask = _mask(mask, "mask")
    valid = np.ones_like(mask) if valid is None else _mask(valid, "valid")
    if mask.shape != valid.shape:
        raise ValueError("mask and valid shapes differ")
    foreground = mask & valid
    padded = np.pad(foreground | ~valid, 1, mode="constant", constant_values=False)
    eroded = (padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1]
              & padded[1:-1, :-2] & padded[1:-1, 2:])
    return foreground & ~eroded


def hd95_case(prediction, target, valid=None):
    """Maximum of two directed linear 95th-percentile contour distances.

    Inputs are labels already thresholded from native-restored FP32 logits.
    Distances use native image pixels, not millimetres. No NaN/Inf JSON numeric
    values are emitted: absent distances are None and failures use "INF".
    """
    prediction, target = _mask(prediction, "prediction"), _mask(target, "target")
    valid = np.ones_like(target) if valid is None else _mask(valid, "valid")
    if prediction.shape != target.shape or valid.shape != target.shape:
        raise ValueError("prediction, target and valid shapes must match")
    prediction, target = prediction & valid, target & valid
    n_valid, n_pred, n_gt = (int(x.sum()) for x in (valid, prediction, target))
    row = dict(hd95_protocol=PROTOCOL_VERSION, hd95_algorithm=ALGORITHM_ID, hd95_status=None, hd95_pixels=None,
               directed_pred_to_gt_p95_pixels=None, directed_gt_to_pred_p95_pixels=None,
               valid_pixels=n_valid, prediction_foreground_pixels=n_pred,
               ground_truth_foreground_pixels=n_gt, prediction_boundary_pixels=0,
               ground_truth_boundary_pixels=0, gt_positive_case=int(n_gt > 0 and n_valid > 0),
               gt_negative_case=int(n_gt == 0 and n_valid > 0),
               missed_positive_case=int(n_gt > 0 and n_pred == 0),
               normal_false_positive_case=int(n_gt == 0 and n_pred > 0),
               normal_foreground_fraction=n_pred / n_valid if n_valid and n_gt == 0 else None)
    if not n_valid:
        row["hd95_status"] = "NO_VALID_NA"
        return row
    if n_pred == n_gt == 0:
        row["hd95_status"] = "BOTH_EMPTY_NA"
        return row
    if n_pred == 0 or n_gt == 0:
        row.update(hd95_status="ONE_EMPTY_INF", hd95_pixels="INF",
                   directed_pred_to_gt_p95_pixels="INF", directed_gt_to_pred_p95_pixels="INF")
        return row
    p_edge, g_edge = inner_boundary(prediction, valid), inner_boundary(target, valid)
    row.update(prediction_boundary_pixels=int(p_edge.sum()), ground_truth_boundary_pixels=int(g_edge.sum()))
    if not p_edge.any() or not g_edge.any():
        row["hd95_status"] = "UNOBSERVABLE_CONTOUR_NA"
        return row
    pred_to_gt, gt_to_pred = directed_contour_distances(p_edge, g_edge)
    p95 = float(np.quantile(pred_to_gt, 0.95, method="linear"))
    g95 = float(np.quantile(gt_to_pred, 0.95, method="linear"))
    if not math.isfinite(p95) or not math.isfinite(g95):
        raise FloatingPointError("Nonfinite exact distance for two nonempty observable contours")
    row.update(hd95_status="FINITE", hd95_pixels=max(p95, g95),
               directed_pred_to_gt_p95_pixels=p95, directed_gt_to_pred_p95_pixels=g95)
    return row


def aggregate_hd95(rows):
    """Equal-case positive support; never silently average away missed lesions."""
    rows = list(rows)
    if any(row.get("hd95_protocol") != PROTOCOL_VERSION for row in rows):
        raise ValueError("HD95 case protocol mismatch")
    positive = [row for row in rows if row["gt_positive_case"]]
    normal = [row for row in rows if row["gt_negative_case"]]
    finite = [float(row["hd95_pixels"]) for row in positive if row["hd95_status"] == "FINITE"]
    missed = sum(row["missed_positive_case"] for row in positive)
    unobservable = sum(row["hd95_status"] == "UNOBSERVABLE_CONTOUR_NA" for row in positive)
    if missed:
        main, status = "INF", "INF_MISSED_POSITIVE_PRESENT"
    elif not positive:
        main, status = None, "NA_NO_POSITIVE_CASES"
    elif unobservable:
        main, status = None, "NA_UNOBSERVABLE_POSITIVE_CONTOURS"
    elif len(finite) == len(positive):
        main, status = statistics.mean(finite), "FINITE_ALL_POSITIVE_MEAN"
    else:
        raise ValueError("Unaccounted positive HD95 status")
    return dict(hd95_protocol=PROTOCOL_VERSION, hd95_algorithm=ALGORITHM_ID, units="native_image_pixels",
                aggregation="equal-case positive-only; finite subset explicitly separate",
                main_all_positive_hd95_pixels=main, main_all_positive_hd95_status=status,
                positive_cases=len(positive), positive_finite_cases=len(finite),
                positive_missed_empty_prediction_cases=missed,
                positive_unobservable_contour_cases=unobservable,
                positive_finite_hd95_mean_pixels=statistics.mean(finite) if finite else None,
                positive_finite_hd95_median_pixels=statistics.median(finite) if finite else None,
                normal_cases=len(normal),
                normal_false_positive_cases=sum(row["normal_false_positive_case"] for row in normal),
                normal_mean_foreground_fraction=statistics.mean(row["normal_foreground_fraction"] for row in normal)
                if normal else None,
                both_empty_na_cases=sum(row["hd95_status"] == "BOTH_EMPTY_NA" for row in rows),
                one_empty_inf_cases=sum(row["hd95_status"] == "ONE_EMPTY_INF" for row in rows),
                no_valid_na_cases=sum(row["hd95_status"] == "NO_VALID_NA" for row in rows),
                total_cases=len(rows))
