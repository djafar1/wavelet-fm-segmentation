"""Identity-bound, exact transformed TRAIN-view feature targets."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import torch
from torch.nn import functional as F


CACHE_SCHEMA = "resolution_teacher_features_v1"
FEATURE_LAYER = "last_normalized_backbone_patch_map"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def view_signature(geometry):
    return {"horizontal_flip": bool(geometry["horizontal_flip"]),
            "vertical_flip": bool(geometry["vertical_flip"]), "rotation": int(geometry["rotation"])}


def enabled_views(augment):
    """Enumerate actual discrete decisions, without drawing augmentation RNG."""
    augment = augment or {}
    if set(augment) - {"horizontal_flip", "vertical_flip", "rotate90"}:
        raise ValueError("Teacher cache supports only the existing discrete augmentation API")
    if any(type(p) not in (int, float) or not 0 <= p <= 1 for p in augment.values()):
        raise ValueError("Augmentation probabilities must be in [0,1]")
    def flips(name):
        probability = augment.get(name, 0)
        return [False] if probability == 0 else [True] if probability == 1 else [False, True]
    probability = augment.get("rotate90", 0)
    rotations = [0] if probability == 0 else [1, 2, 3] if probability == 1 else [0, 1, 2, 3]
    return [dict(horizontal_flip=h, vertical_flip=v, rotation=r)
            for h in flips("horizontal_flip") for v in flips("vertical_flip") for r in rotations]


def prepare_exact_view(image, working_size, view):
    """Apply a recorded raw-image transform, then the production resize/padding."""
    from data import prepare_sample

    if (set(view) != {"horizontal_flip", "vertical_flip", "rotation"}
            or type(view["horizontal_flip"]) is not bool or type(view["vertical_flip"]) is not bool
            or type(view["rotation"]) is not int or view["rotation"] not in range(4)):
        raise ValueError("Invalid exact transformed-view signature")
    original_size = tuple(image.shape[-2:])
    if view["horizontal_flip"]:
        image = image.flip(-1)
    if view["vertical_flip"]:
        image = image.flip(-2)
    if view["rotation"]:
        image = torch.rot90(image, view["rotation"], (-2, -1))
    sample = prepare_sample(image, None, working_size)
    sample["geometry"].update(original_size=original_size, **view)
    return sample


def teacher_patch_valid(valid, grid):
    """Admit only locations whose complete geometric patch footprint is real."""
    if valid.ndim != 2 or valid.dtype != torch.bool or len(grid) != 2:
        raise ValueError("Expected boolean HW geometry validity and a two-dimensional feature grid")
    if any(type(size) is not int or size < 1 for size in grid):
        raise ValueError("Teacher feature grid dimensions must be positive integers")
    if any(size % target for size, target in zip(valid.shape, grid)):
        raise ValueError("Teacher patch grid must partition the working canvas exactly")
    kernel = tuple(size // target for size, target in zip(valid.shape, grid))
    return F.avg_pool2d(valid[None, None].float(), kernel, kernel)[0].eq(1)


def cache_entry_key(binding, sample_id, image_sha256, geometry):
    identity = dict(binding=binding, sample_id=sample_id, image_sha256=image_sha256,
                    view=view_signature(geometry), geometry=geometry)
    return hashlib.sha256(canonical(identity).encode()).hexdigest()


class TeacherFeatureCache:
    """Read an admitted immutable cache; never evaluate a teacher in a data step."""

    def __init__(self, manifest, expected_binding, dataset):
        self.path = Path(manifest).expanduser().resolve()
        self.root = self.path.parent
        if not isinstance(expected_binding, dict) or "cache_manifest_sha256" not in expected_binding:
            raise ValueError("Teacher cache requires an explicit immutable manifest binding")
        raw = self.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_binding["cache_manifest_sha256"]:
            raise ValueError("Teacher cache manifest checksum differs")
        value = json.loads(raw)
        if set(value) != {"schema", "binding", "entries"} or value["schema"] != CACHE_SCHEMA:
            raise ValueError("Unknown teacher cache schema")
        binding = dict(expected_binding)
        binding.pop("cache_manifest_sha256")
        if canonical(binding) != canonical(value["binding"]):
            raise ValueError("Teacher cache binding differs from the admitted request")
        required = {"teacher_checkpoint_sha256", "teacher_source_sha256", "cache_source_sha256",
                    "manifest_sha256", "split", "working_size", "normalization", "augmentation", "feature"}
        if set(binding) != required:
            raise ValueError("Teacher cache identity is incomplete or has unknown fields")
        for key in ("teacher_checkpoint_sha256", "teacher_source_sha256", "cache_source_sha256", "manifest_sha256"):
            if not isinstance(binding[key], str) or len(binding[key]) != 64 or any(c not in "0123456789abcdef" for c in binding[key]):
                raise ValueError("Invalid teacher cache source/checkpoint/manifest identity")
        normalization = binding["normalization"]
        expected_normalization = dict(image_channels=dataset.image_channels,
                                      input_convention=dataset.input_convention,
                                      intensity=dataset.normalization)
        if (not isinstance(normalization, dict) or set(normalization) != {*expected_normalization, "backbone"}
                or any(canonical(normalization[key]) != canonical(val) for key, val in expected_normalization.items())):
            raise ValueError("Teacher cache input normalization differs")
        feature = binding["feature"]
        if (set(feature) != {"layer", "block", "shape", "dtype", "autocast"}
                or feature["layer"] != FEATURE_LAYER or type(feature["block"]) is not int
                or feature["block"] < 0 or not isinstance(feature["shape"], list)
                or len(feature["shape"]) != 3 or any(type(v) is not int or v < 1 for v in feature["shape"])
                or feature["dtype"] not in {"bfloat16", "float32"}
                or feature["autocast"] not in {"cuda_bfloat16", "fp32"}):
            raise ValueError("Invalid teacher target feature definition")
        self.binding, self.feature = binding, feature
        if (not dataset.training or dataset.split != binding["split"]
                or dataset.metadata["manifest_sha256"] != binding["manifest_sha256"]
                or canonical(list(dataset.working_size)) != canonical(binding["working_size"])
                or canonical(dataset.augment) != canonical(binding["augmentation"])):
            raise ValueError("Teacher cache is restricted to its exact TRAIN split and transform protocol")
        views = enabled_views(dataset.augment)
        self.entries = {}
        rows = {row["sample_id"]: row for row in dataset.rows}
        image_hashes = {name: hashlib.sha256(row["image_path"].read_bytes()).hexdigest() for name, row in rows.items()}
        for entry in value["entries"]:
            fields = {"key", "sample_id", "image_sha256", "view", "geometry", "path", "sha256", "bytes"}
            if not isinstance(entry, dict) or set(entry) != fields:
                raise ValueError("Invalid teacher cache entry")
            name = entry["sample_id"]
            if (name not in rows or entry["image_sha256"] != image_hashes[name]
                    or entry["view"] not in views or entry["view"] != view_signature(entry["geometry"])
                    or entry["key"] != cache_entry_key(binding, name, image_hashes[name], entry["geometry"])):
                raise ValueError("Teacher cache entry has a cross-split, image, transform or geometry mismatch")
            key = (name, canonical(entry["view"]))
            if key in self.entries:
                raise ValueError("Duplicate teacher cache view")
            path = (self.root / entry["path"]).resolve()
            if not path.is_relative_to(self.root) or not path.is_file() or path.is_symlink():
                raise ValueError("Teacher cache path escapes its immutable root or is absent")
            if type(entry["bytes"]) is not int or entry["bytes"] < 1 or path.stat().st_size != entry["bytes"]:
                raise ValueError("Teacher cache entry byte count differs")
            self.entries[key] = {**entry, "resolved_path": path}
        expected = {(name, canonical(view)) for name in rows for view in views}
        if set(self.entries) != expected:
            raise ValueError("Teacher cache must contain exactly every enabled TRAIN image/view")
        self._verified_files = {}

    def get(self, sample_id, sample):
        entry = self.entries[(sample_id, canonical(view_signature(sample["geometry"])))]
        if canonical(entry["geometry"]) != canonical(sample["geometry"]):
            raise ValueError("Teacher target geometry differs from the actual student augmentation")
        path = entry["resolved_path"]
        stat = path.stat()
        identity = (stat.st_size, stat.st_mtime_ns)
        raw = path.read_bytes()
        if self._verified_files.get(entry["key"]) != identity:
            if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError("Teacher cache tensor checksum differs")
            self._verified_files[entry["key"]] = identity
        value = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if not isinstance(value, dict) or set(value) != {"key", "feature", "valid"} or value["key"] != entry["key"]:
            raise ValueError("Teacher cache tensor has the wrong bound identity")
        feature, valid = value["feature"], value["valid"]
        expected_valid = teacher_patch_valid(sample["valid"], self.feature["shape"][-2:])
        if (not isinstance(feature, torch.Tensor) or list(feature.shape) != self.feature["shape"]
                or feature.dtype != getattr(torch, self.feature["dtype"]) or not bool(torch.isfinite(feature).all())
                or not isinstance(valid, torch.Tensor) or valid.dtype != torch.bool
                or not torch.equal(valid, expected_valid) or not bool(valid.any())):
            raise ValueError("Teacher cache target dtype, feature shape, finiteness or valid geometry differs")
        return {"teacher_feature": feature, "teacher_valid": valid}
