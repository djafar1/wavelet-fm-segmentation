import hashlib
import json

import numpy as np
from PIL import Image
import pytest
import torch

from data import ManifestDataset, collate_samples, prepare_sample
from teacher_cache import (CACHE_SCHEMA, FEATURE_LAYER, cache_entry_key,
                           enabled_views, prepare_exact_view, teacher_patch_valid)


TASK = dict(kind="binary", num_classes=1, ignore_index=-1, threshold=0.5)


def fixture(tmp_path):
    Image.fromarray(np.arange(64, dtype=np.uint8).reshape(8, 8)).save(tmp_path / "image.png")
    Image.fromarray(np.ones((8, 8), dtype=np.uint8)).save(tmp_path / "mask.png")
    manifest = tmp_path / "data.csv"
    manifest.write_text("sample_id,image,mask,split,group_id\none,image.png,mask.png,train,one\n")
    kwargs = dict(root=tmp_path, manifest=manifest, split="train", working_size=[8, 8], task=TASK,
                  image_channels=1, normalization=dict(scale=255.0, offset=0.0), input_convention="uint8",
                  augment=dict(horizontal_flip=0.5, vertical_flip=0.0, rotate90=0.0),
                  training=True, augmentation_seed=13)
    dataset = ManifestDataset(**kwargs)
    binding = dict(teacher_checkpoint_sha256="a" * 64, teacher_source_sha256="b" * 64,
                   cache_source_sha256="c" * 64, manifest_sha256=dataset.metadata["manifest_sha256"],
                   split="train", working_size=[8, 8], augmentation=kwargs["augment"],
                   normalization=dict(image_channels=1, input_convention="uint8", intensity=kwargs["normalization"],
                                      backbone=dict(mean=[0.5] * 3, std=[0.5] * 3)),
                   feature=dict(layer=FEATURE_LAYER, block=11, shape=[3, 2, 2], dtype="bfloat16", autocast="cuda_bfloat16"))
    image, _, _ = dataset._load(dataset.rows[0])
    image_sha = hashlib.sha256((tmp_path / "image.png").read_bytes()).hexdigest()
    entries = []
    for index, view in enumerate(enabled_views(kwargs["augment"])):
        sample = prepare_exact_view(image, [8, 8], view)
        key = cache_entry_key(binding, "one", image_sha, sample["geometry"])
        path = tmp_path / f"feature{index}.pt"
        torch.save(dict(key=key, feature=torch.full((3, 2, 2), index + 1, dtype=torch.bfloat16),
                        valid=teacher_patch_valid(sample["valid"], [2, 2])), path)
        raw = path.read_bytes()
        entries.append(dict(key=key, sample_id="one", image_sha256=image_sha, view=view,
                            geometry=sample["geometry"], path=path.name, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
    cache = tmp_path / "teacher.json"
    cache.write_text(json.dumps(dict(schema=CACHE_SCHEMA, binding=binding, entries=entries)))
    expected = {**binding, "cache_manifest_sha256": hashlib.sha256(cache.read_bytes()).hexdigest()}
    return kwargs, dataset, cache, expected, entries


def test_exact_discrete_views_match_production_without_rng_draws():
    image = torch.arange(3 * 17 * 23).reshape(3, 17, 23).float()
    for seed in range(8):
        produced = prepare_sample(image, None, [64, 64], training=True,
                                  augment=dict(horizontal_flip=0.5, vertical_flip=0.5, rotate90=1.0),
                                  generator=torch.Generator().manual_seed(seed))
        view = {name: produced["geometry"][name] for name in ("horizontal_flip", "vertical_flip", "rotation")}
        state = torch.get_rng_state().clone()
        exact = prepare_exact_view(image, [64, 64], view)
        assert torch.equal(state, torch.get_rng_state())
        assert exact["geometry"] == produced["geometry"]
        assert torch.equal(exact["image"], produced["image"])
        assert torch.equal(exact["valid"], produced["valid"])
    assert len(enabled_views(dict(horizontal_flip=0.5))) == 2
    assert len(enabled_views(dict(horizontal_flip=1.0, rotate90=1.0))) == 3
    with pytest.raises(ValueError, match="discrete"):
        enabled_views(dict(continuous_rotation=1.0))


def test_valid_mask_requires_full_teacher_patch_footprint():
    valid = torch.ones(448, 448, dtype=torch.bool)
    valid[:9] = False
    valid[:, :17] = False
    admitted = teacher_patch_valid(valid, [28, 28])
    assert admitted.shape == (1, 28, 28)
    assert not admitted[:, 0].any() and not admitted[:, :, :2].any()
    assert admitted[:, 1:, 2:].all()


def test_cache_read_matches_actual_epoch_augmentation_and_preserves_rng(tmp_path):
    kwargs, original, cache, binding, entries = fixture(tmp_path)
    cached = ManifestDataset(**kwargs, teacher_cache_manifest=cache, teacher_cache_binding=binding)
    seen = set()
    for epoch in range(8):
        original.epoch = cached.epoch = epoch
        state = torch.get_rng_state().clone()
        item = cached[0]
        assert torch.equal(state, torch.get_rng_state())
        plain = original[0]
        assert plain["geometry"] == item["geometry"] and torch.equal(plain["image"], item["image"])
        seen.add(item["geometry"]["horizontal_flip"])
        assert item["teacher_feature"][0, 0, 0] == (2 if item["geometry"]["horizontal_flip"] else 1)
    assert seen == {False, True}
    batch = collate_samples([cached[0], cached[0]])
    assert batch["teacher_feature"].shape == (2, 3, 2, 2)
    assert batch["teacher_valid"].dtype == torch.bool


@pytest.mark.parametrize("defect", ["manifest", "teacher", "split", "image", "missing_view", "feature_hash", "geometry", "invalid_mask"])
def test_cache_rejects_wrong_identity_split_geometry_or_mutated_tensor(tmp_path, defect):
    kwargs, dataset, cache, binding, entries = fixture(tmp_path)
    value = json.loads(cache.read_bytes())
    if defect == "manifest":
        binding["cache_manifest_sha256"] = "0" * 64
    elif defect == "teacher":
        binding["teacher_checkpoint_sha256"] = "d" * 64
    elif defect == "split":
        kwargs["training"] = False
    elif defect == "image":
        Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(tmp_path / "image.png")
    elif defect == "missing_view":
        value["entries"].pop()
    elif defect == "geometry":
        value["entries"][0]["geometry"]["padding"] = [1, 2, 3, 4]
    else:
        for entry in value["entries"]:
            path = tmp_path / entry["path"]
            if defect == "feature_hash":
                path.write_bytes(path.read_bytes().replace(b"feature", b"Feature", 1))
            else:
                tensor = torch.load(path, weights_only=True)
                tensor["valid"] = torch.zeros_like(tensor["valid"])
                torch.save(tensor, path)
                entry.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
    if defect not in {"manifest", "teacher", "split", "image"}:
        cache.write_text(json.dumps(value))
        binding["cache_manifest_sha256"] = hashlib.sha256(cache.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        cached = ManifestDataset(**kwargs, teacher_cache_manifest=cache, teacher_cache_binding=binding)
        cached[0]


def test_collation_rejects_missing_teacher_half(tmp_path):
    _, dataset, _, _, _ = fixture(tmp_path)
    sample = dataset[0]
    assert "teacher_feature" not in collate_samples([sample])
    with pytest.raises(ValueError, match="paired"):
        collate_samples([{**sample, "teacher_feature": torch.zeros(3, 2, 2)}])
