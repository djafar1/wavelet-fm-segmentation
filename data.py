"""Explicit manifest loading and paired aspect-preserving image geometry."""

from __future__ import annotations

import csv
import hashlib
import math
import warnings
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


def validate_task(task: dict) -> None:
    kind, classes = task.get("kind"), task.get("num_classes")
    if kind not in {"binary", "multiclass"}:
        raise ValueError("task.kind must be binary or multiclass")
    if not isinstance(classes, int) or isinstance(classes, bool):
        raise ValueError("task.num_classes must be an integer")
    if (kind == "binary" and classes != 1) or (kind == "multiclass" and classes < 2):
        raise ValueError("Binary requires one logit; multiclass requires at least two")
    ignore = task.get("ignore_index", -1)
    if not isinstance(ignore, int) or isinstance(ignore, bool):
        raise ValueError("task.ignore_index must be an integer")
    labels = 2 if kind == "binary" else classes
    if 0 <= ignore < labels:
        raise ValueError("task.ignore_index must not collide with a class ID")
    if not 0 < task.get("threshold", 0.5) < 1:
        raise ValueError("task.threshold must be between zero and one")
    tolerance = task.get("boundary_tolerance", 2)
    if not isinstance(tolerance, int) or isinstance(tolerance, bool) or tolerance < 0:
        raise ValueError("task.boundary_tolerance must be a nonnegative integer")
    if task.get("empty_policy", "exclude_both_empty") not in {"exclude_both_empty", "include_both_empty"}:
        raise ValueError("task.empty_policy must be exclude_both_empty or include_both_empty")


def validate_labels(mask: torch.Tensor, task: dict) -> None:
    validate_task(task)
    if mask.ndim != 2 or mask.dtype != torch.long:
        raise ValueError("Masks must be 2D integer class maps")
    upper = 2 if task["kind"] == "binary" else task["num_classes"]
    allowed = (mask == task.get("ignore_index", -1)) | ((mask >= 0) & (mask < upper))
    if not bool(allowed.all()):
        bad = mask[~allowed].unique().tolist()
        raise ValueError(f"Mask contains invalid class IDs: {bad}")


def _read_array(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as image:
            array = np.array(image)
    if array.dtype.kind not in "buif" or not np.isfinite(array).all():
        raise ValueError(f"Expected finite real numeric pixels in {path}")
    return array


def load_image(
    path: str | Path,
    image_channels: int = 1,
    normalization: dict | None = None,
    *,
    input_convention: str | None = None,
    return_summary: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict]:
    """Read HW/HWC pixels, then fixed intensity scaling before encoder normalization."""
    path = Path(path).expanduser()
    if isinstance(image_channels, bool) or image_channels not in {1, 3}:
        raise ValueError("image_channels must be 1 or 3")
    array = _read_array(path)
    if array.ndim == 2:
        array = array[..., None]
    if array.ndim != 3 or array.shape[-1] != image_channels or min(array.shape[:2]) < 1:
        raise ValueError(f"Expected HW grayscale or HWC with {image_channels} channels: {path}")
    declared_normalization = normalization
    normalization = {"scale": 255.0, "offset": 0.0} if normalization is None else normalization
    unknown = set(normalization) - {"scale", "offset"}
    if unknown:
        raise ValueError(f"Unknown intensity normalization keys: {sorted(unknown)}")
    scale, offset = float(normalization.get("scale", 255.0)), float(normalization.get("offset", 0.0))
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(offset):
        raise ValueError("Intensity normalization requires a finite positive scale and finite offset")
    if input_convention is not None and (not isinstance(input_convention, str) or input_convention not in {"uint8", "unit_float", "preprocessed_float"}):
        raise ValueError("input_convention must be uint8, unit_float or preprocessed_float")
    raw_min, raw_max = float(array.min()), float(array.max())
    if input_convention == "uint8" and (array.dtype != np.uint8 or scale != 255 or offset != 0):
        raise ValueError("uint8 input requires uint8 pixels, scale=255 and offset=0")
    if input_convention == "unit_float" and (
        array.dtype.kind != "f" or raw_min < 0 or raw_max > 1 or scale != 1 or offset != 0
    ):
        raise ValueError("unit_float input requires floating pixels in [0,1], scale=1 and offset=0")
    if input_convention == "preprocessed_float" and (
        array.dtype.kind != "f" or declared_normalization is None
        or not {"scale", "offset"}.issubset(declared_normalization)
    ):
        raise ValueError("preprocessed_float requires floating pixels and explicit fixed scale/offset")
    if input_convention is None and array.dtype.kind == "f" and 0 <= raw_min <= raw_max <= 1 and scale == 255:
        raise ValueError("Unit-range floating pixels would be divided by 255 again; declare unit_float with scale=1, offset=0")
    result = (torch.from_numpy(array.astype(np.float32)).permute(2, 0, 1) - offset) / scale
    if not bool(torch.isfinite(result).all()):
        raise ValueError(f"Normalization produced nonfinite image values: {path}")
    if not return_summary:
        return result
    summary = {
        "input_convention": input_convention or "undeclared",
        "normalization": {"scale": scale, "offset": offset},
        "samples": 1,
        "values": int(array.size),
        "dtypes": [array.dtype.name],
        "raw_min": raw_min, "raw_max": raw_max,
        "scaled_min": float(result.min()), "scaled_max": float(result.max()),
    }
    return result, summary


def merge_input_summaries(summaries: list[dict]) -> dict:
    """Pool numeric range/count metadata without paths, identifiers or pixel exports."""
    if not summaries:
        raise ValueError("Input summaries require at least one observation")
    first = summaries[0]
    if any(summary["input_convention"] != first["input_convention"] or summary["normalization"] != first["normalization"] for summary in summaries):
        raise ValueError("Cannot merge different intensity conventions")
    return {
        "input_convention": first["input_convention"], "normalization": first["normalization"],
        "samples": sum(summary["samples"] for summary in summaries),
        "values": sum(summary["values"] for summary in summaries),
        "dtypes": sorted({dtype for summary in summaries for dtype in summary["dtypes"]}),
        "raw_min": min(summary["raw_min"] for summary in summaries),
        "raw_max": max(summary["raw_max"] for summary in summaries),
        "scaled_min": min(summary["scaled_min"] for summary in summaries),
        "scaled_max": max(summary["scaled_max"] for summary in summaries),
    }


def load_mask(path: str | Path, task: dict) -> torch.Tensor:
    path = Path(path).expanduser()
    array = _read_array(path)
    if array.ndim != 2 or array.dtype.kind not in "bui":
        raise ValueError(f"Expected a 2D integer class map, not a color mask: {path}")
    if array.dtype.kind == "u" and bool((array > np.iinfo(np.int64).max).any()):
        raise ValueError(f"Mask contains class IDs beyond int64 range: {path}")
    mask = torch.from_numpy(array.astype(np.int64))
    validate_labels(mask, task)
    return mask


def prepare_sample(
    image: torch.Tensor,
    mask: torch.Tensor | None,
    working_size: tuple[int, int] | list[int],
    *,
    ignore_index: int = -1,
    training: bool = False,
    augment: dict | None = None,
    generator: torch.Generator | None = None,
) -> dict:
    """Paired flips/90-degree rotations, then bilinear/nearest resize and center pad.

    Geometry stores enough information to invert the augmentation and restore logits.
    Image padding is zero; padded class labels use ignore_index.
    """
    if image.ndim != 3 or not image.is_floating_point() or not bool(torch.isfinite(image).all()):
        raise ValueError("image must be a finite floating-point CHW tensor")
    if mask is not None and (mask.ndim != 2 or mask.dtype != torch.long or mask.shape != image.shape[-2:]):
        raise ValueError("Image and integer mask must have matching spatial dimensions")
    if len(working_size) != 2 or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in working_size):
        raise ValueError("working_size must contain two positive integers")
    original_size = tuple(image.shape[-2:])
    if min(original_size) < 1:
        raise ValueError("Image dimensions must be positive")
    augment = augment or {}
    unknown = set(augment) - {"horizontal_flip", "vertical_flip", "rotate90"}
    if unknown:
        raise ValueError(f"Unknown augmentation keys: {sorted(unknown)}")
    for name, probability in augment.items():
        if not isinstance(probability, (float, int)) or not 0 <= probability <= 1:
            raise ValueError(f"{name} must be a probability in [0, 1]")
    hflip = training and bool(torch.rand((), generator=generator) < augment.get("horizontal_flip", 0))
    vflip = training and bool(torch.rand((), generator=generator) < augment.get("vertical_flip", 0))
    rotation = int(torch.randint(1, 4, (), generator=generator).item()) if training and bool(torch.rand((), generator=generator) < augment.get("rotate90", 0)) else 0
    for dim, enabled in ((-1, hflip), (-2, vflip)):
        if enabled:
            image = image.flip(dim)
            if mask is not None:
                mask = mask.flip(dim)
    if rotation:
        image = torch.rot90(image, rotation, (-2, -1))
        if mask is not None:
            mask = torch.rot90(mask, rotation, (-2, -1))
    transformed_size = tuple(image.shape[-2:])
    height, width = transformed_size
    canvas_h, canvas_w = working_size
    ratio = min(canvas_h / height, canvas_w / width)
    resized = (min(canvas_h, max(1, round(height * ratio))), min(canvas_w, max(1, round(width * ratio))))
    image = F.interpolate(image[None], size=resized, mode="bilinear", align_corners=False, antialias=True)[0]
    if mask is not None:
        mask = F.interpolate(mask[None, None].to(torch.float64), size=resized, mode="nearest-exact")[0, 0].long()
    top, left = (canvas_h - resized[0]) // 2, (canvas_w - resized[1]) // 2
    padding = (left, canvas_w - resized[1] - left, top, canvas_h - resized[0] - top)
    image = F.pad(image, padding)
    valid = F.pad(torch.ones(resized, dtype=torch.bool, device=image.device), padding, value=False)
    if mask is not None:
        mask = F.pad(mask, padding, value=ignore_index)
    geometry = {
        "original_size": original_size,
        "transformed_size": transformed_size,
        "resized_size": resized,
        "working_size": tuple(working_size),
        "padding": padding,
        "horizontal_flip": hflip,
        "vertical_flip": vflip,
        "rotation": rotation,
    }
    return {"image": image.contiguous(), "mask": mask, "valid": valid, "geometry": geometry}


def restore_logits(logits: torch.Tensor, geometry: dict) -> torch.Tensor:
    """Remove padding and invert geometry on continuous logits before discretization."""
    if logits.ndim != 3 or not logits.is_floating_point():
        raise ValueError("restore_logits requires floating-point CHW logits")
    if tuple(logits.shape[-2:]) != tuple(geometry["working_size"]):
        raise ValueError("Logits do not match their working canvas")
    left, right, top, bottom = geometry["padding"]
    height, width = logits.shape[-2:]
    logits = logits[:, top : height - bottom, left : width - right]
    logits = F.interpolate(logits[None], size=geometry["transformed_size"], mode="bilinear", align_corners=False)[0]
    if geometry["rotation"]:
        logits = torch.rot90(logits, -geometry["rotation"], (-2, -1))
    if geometry["vertical_flip"]:
        logits = logits.flip(-2)
    if geometry["horizontal_flip"]:
        logits = logits.flip(-1)
    return logits


def _relative_path(root: Path, value: str) -> Path:
    value = value.strip().replace("\\", "/")
    path = Path(value)
    if not value or path.is_absolute() or PureWindowsPath(value).drive:
        raise ValueError(f"Manifest paths must be relative to dataset root: {value!r}")
    result = (root / path).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"Manifest path escapes dataset root: {value}")
    if not result.is_file():
        raise FileNotFoundError(f"Manifest file not found: {result}")
    return result


class ManifestDataset(Dataset):
    """CSV sample_id,image,mask,split[,group_id], preserving supplied splits."""

    def __init__(
        self,
        root: str | Path,
        manifest: str | Path,
        split: str,
        working_size: tuple[int, int] | list[int],
        task: dict,
        image_channels: int = 1,
        normalization: dict | None = None,
        augment: dict | None = None,
        training: bool = False,
        augmentation_seed: int | None = None,
        input_convention: str | None = None,
        teacher_cache_manifest: str | Path | None = None,
        teacher_cache_binding: dict | None = None,
    ):
        self.root, self.manifest = Path(root).expanduser().resolve(), Path(manifest).expanduser().resolve()
        self.split, self.working_size, self.task = split, working_size, task
        self.image_channels, self.normalization = image_channels, normalization
        self.input_convention = input_convention
        self.augment = augment or {}
        self.training = training
        if augmentation_seed is not None and (type(augmentation_seed) is not int or augmentation_seed < 0):
            raise ValueError("augmentation_seed must be a nonnegative integer")
        self.augmentation_seed, self.epoch = augmentation_seed, 0
        validate_task(task)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")
        with self.manifest.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            required = {"sample_id", "image", "mask", "split"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Manifest requires columns {sorted(required)}")
            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError("Manifest contains duplicate column names")
            rows = list(reader)
        if not rows:
            raise ValueError("Manifest contains no samples")
        ids, image_splits, mask_splits, groups = set(), {}, {}, {}
        missing_groups = 0
        for row in rows:
            if any(row.get(key) is None or not row[key].strip() for key in required):
                raise ValueError("Every manifest row needs sample_id, image, mask and split")
            row.update({key: row[key].strip() for key in required})
            if row["sample_id"] in ids:
                raise ValueError(f"Duplicate sample_id: {row['sample_id']}")
            ids.add(row["sample_id"])
            row["image_path"], row["mask_path"] = _relative_path(self.root, row["image"]), _relative_path(self.root, row["mask"])
            for path, seen in ((row["image_path"], image_splits), (row["mask_path"], mask_splits)):
                if path in seen:
                    raise ValueError(f"Duplicate image/mask path in manifest: {path}")
                seen[path] = row["split"]
            group = (row.get("group_id") or "").strip()
            if not group:
                missing_groups += 1
            elif group in groups and groups[group] != row["split"]:
                raise ValueError(f"Group {group!r} overlaps splits {groups[group]!r} and {row['split']!r}")
            else:
                groups[group] = row["split"]
        self.rows = [row for row in rows if row["split"] == split]
        if not self.rows:
            raise ValueError(f"Manifest contains no samples for split {split!r}")
        self.metadata = {
            "manifest_sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
            "split": split,
            "sample_ids": [row["sample_id"] for row in self.rows],
            "group_metadata_complete": missing_groups == 0,
            "missing_group_rows": missing_groups,
        }
        if missing_groups:
            warnings.warn(f"{missing_groups} manifest rows have no group_id; patient/study leakage cannot be excluded", stacklevel=2)
        summaries = []
        for row in self.rows:
            image, mask, summary = self._load(row)
            if tuple(image.shape[-2:]) != tuple(mask.shape):
                raise ValueError(f"Image/mask dimensions differ for {row['sample_id']}")
            summaries.append(summary)
        self.metadata["input_range"] = merge_input_summaries(summaries)
        self.teacher_cache = None
        if teacher_cache_manifest is not None:
            from teacher_cache import TeacherFeatureCache
            self.teacher_cache = TeacherFeatureCache(teacher_cache_manifest, teacher_cache_binding, self)
        elif teacher_cache_binding is not None:
            raise ValueError("Teacher cache binding requires its admitted manifest")

    def _load(self, row: dict) -> tuple[torch.Tensor, torch.Tensor, dict]:
        image, summary = load_image(row["image_path"], self.image_channels, self.normalization,
                                   input_convention=self.input_convention, return_summary=True)
        return image, load_mask(row["mask_path"], self.task), summary

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        image, mask, _ = self._load(row)
        generator = None
        if self.training and self.augmentation_seed is not None:
            generator = torch.Generator().manual_seed(self.augmentation_seed + self.epoch * len(self) + index)
        sample = prepare_sample(image, mask, self.working_size, ignore_index=self.task.get("ignore_index", -1), training=self.training, augment=self.augment, generator=generator)
        sample.update({"sample_id": row["sample_id"], "original_mask": mask})
        if self.teacher_cache is not None:
            sample.update(self.teacher_cache.get(row["sample_id"], sample))
        return sample


def collate_samples(samples: list[dict]) -> dict:
    result = {
        "sample_id": [sample["sample_id"] for sample in samples],
        "image": torch.stack([sample["image"] for sample in samples]),
        "mask": torch.stack([sample["mask"] for sample in samples]),
        "valid": torch.stack([sample["valid"] for sample in samples]),
        "geometry": [sample["geometry"] for sample in samples],
        "original_masks": [sample["original_mask"] for sample in samples],
    }
    cached = ["teacher_feature" in sample or "teacher_valid" in sample for sample in samples]
    if any(cached):
        if not all(cached) or any(not {"teacher_feature", "teacher_valid"}.issubset(sample) for sample in samples):
            raise ValueError("A distillation batch requires paired teacher targets for every sample")
        for name in ("teacher_feature", "teacher_valid"):
            result[name] = torch.stack([sample[name] for sample in samples])
    return result
