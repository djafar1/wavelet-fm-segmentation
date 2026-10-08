import csv

import numpy as np
from PIL import Image
import pytest
import torch

from data import ManifestDataset, collate_samples, load_image, load_mask, merge_input_summaries, prepare_sample, restore_logits


TASK = {"kind": "binary", "num_classes": 1, "ignore_index": -1, "include_background": False, "threshold": 0.5, "boundary_tolerance": 1}


def make_manifest(tmp_path, rows):
    path = tmp_path / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "image", "mask", "split", "group_id"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def sample_files(tmp_path, sample_id="one", shape=(3, 6)):
    folder = tmp_path / "images"
    folder.mkdir(exist_ok=True)
    image = np.zeros(shape, dtype=np.uint8)
    image[:, shape[1] // 2 :] = 255
    mask = (image > 0).astype(np.uint8)
    Image.fromarray(image).save(folder / f"{sample_id}.png")
    Image.fromarray(mask).save(folder / f"{sample_id}_mask.png")
    return {"sample_id": sample_id, "image": f"images/{sample_id}.png", "mask": f"images/{sample_id}_mask.png", "split": "train", "group_id": f"patient_{sample_id}"}


def test_geometry_preserves_full_image_labels_and_center_padding():
    image = torch.tensor([[[0., 0., 1., 1.], [0., 0., 1., 1.]]])
    mask = image[0].long()
    sample = prepare_sample(image, mask, [4, 4])
    assert sample["geometry"]["padding"] == (0, 0, 1, 1)
    assert torch.equal(sample["image"][:, 1:3], image)
    assert torch.equal(sample["mask"][1:3], mask)
    assert sample["mask"][[0, 3]].eq(-1).all()
    assert sample["valid"].sum() == 8
    assert torch.equal(restore_logits(sample["image"], sample["geometry"]), image)


def test_nearest_resize_does_not_create_new_labels():
    mask = torch.tensor([[0, 2, 2], [0, 0, 2]])
    sample = prepare_sample(mask[None].float(), mask, [8, 8])
    assert set(sample["mask"].unique().tolist()) == {-1, 0, 2}
    assert sample["geometry"]["resized_size"] == (5, 8)
    assert sample["valid"].sum() == 40


def test_paired_augmentation_and_inverse_geometry():
    torch.manual_seed(9)
    mask = torch.arange(24).reshape(4, 6)
    sample = prepare_sample(mask[None].float(), mask, [6, 6], training=True, augment={"horizontal_flip": 1., "vertical_flip": 1., "rotate90": 1.})
    assert torch.equal(sample["image"][0][sample["valid"]], sample["mask"][sample["valid"]].float())
    assert torch.equal(restore_logits(sample["image"], sample["geometry"])[0], mask.float())


def test_restoration_uses_continuous_logits_then_discretization():
    sample = prepare_sample(torch.zeros(1, 1, 2), None, [2, 4])
    logits = torch.tensor([[[-4., 1., 1., 1.]]]).expand(1, 2, 4)
    restored = restore_logits(logits, sample["geometry"])
    assert restored.shape == (1, 1, 2)
    assert torch.equal(restored[0, 0], torch.tensor([-1.5, 1.]))
    assert (restored.sigmoid() >= 0.5).long().tolist() == [[[0, 1]]]
    discretized_first = restore_logits((logits.sigmoid() >= 0.5).float(), sample["geometry"])
    assert (discretized_first >= 0.5).long().tolist() == [[[1, 1]]]
    assert restored.is_floating_point()


def test_label_ignore_does_not_change_image_attention_validity():
    mask = torch.tensor([[-1, 0], [1, 1]])
    sample = prepare_sample(torch.ones(1, 2, 2), mask, [2, 2])
    assert sample["mask"][0, 0] == -1
    assert sample["valid"].sum() == 4


def test_manifest_windows_paths_and_batch_native_masks(tmp_path):
    first = sample_files(tmp_path)
    second = sample_files(tmp_path, "two", (4, 4))
    first["image"] = first["image"].replace("/", "\\")
    first["mask"] = first["mask"].replace("/", "\\")
    dataset = ManifestDataset(tmp_path, make_manifest(tmp_path, [first, second]), "train", [8, 8], TASK)
    batch = collate_samples([dataset[0], dataset[1]])
    assert batch["image"].shape == (2, 1, 8, 8)
    assert batch["mask"].shape == (2, 8, 8)
    assert batch["original_masks"][0].shape == (3, 6)
    assert dataset.metadata["group_metadata_complete"]
    assert len(dataset.metadata["manifest_sha256"]) == 64


def test_custom_training_split_uses_explicit_augmentation_flag(tmp_path):
    row = sample_files(tmp_path)
    row["split"] = "development"
    manifest = make_manifest(tmp_path, [row])
    options = {"augment": {"horizontal_flip": 1.}}
    training = ManifestDataset(tmp_path, manifest, "development", [8, 8], TASK, training=True, **options)
    evaluation = ManifestDataset(tmp_path, manifest, "development", [8, 8], TASK, training=False, **options)
    assert training[0]["geometry"]["horizontal_flip"]
    assert not evaluation[0]["geometry"]["horizontal_flip"]


def test_augmentation_seed_is_independent_of_model_rng_and_reproducible_per_epoch(tmp_path):
    rows = [sample_files(tmp_path), sample_files(tmp_path, "two")]
    dataset = ManifestDataset(tmp_path, make_manifest(tmp_path, rows), "train", [8, 8], TASK,
                              augment={"horizontal_flip": 0.5, "vertical_flip": 0.5, "rotate90": 1.},
                              training=True, augmentation_seed=42)
    torch.manual_seed(0)
    first = dataset[0]
    torch.manual_seed(987)
    torch.rand(500)
    repeated = dataset[0]
    assert first["geometry"] == repeated["geometry"]
    assert torch.equal(first["image"], repeated["image"])
    geometries = set()
    for epoch in range(8):
        dataset.epoch = epoch
        geometry = dataset[0]["geometry"]
        geometries.add((geometry["horizontal_flip"], geometry["vertical_flip"], geometry["rotation"]))
    assert len(geometries) > 1
    dataset.epoch = 0
    assert torch.equal(dataset[0]["image"], first["image"])


@pytest.mark.parametrize("defect", ["duplicate_id", "group_overlap", "duplicate_image", "duplicate_mask"])
def test_manifest_rejects_split_leakage(tmp_path, defect):
    first, second = sample_files(tmp_path), sample_files(tmp_path, "two")
    second["split"] = "test"
    if defect == "duplicate_id":
        second["sample_id"] = first["sample_id"]
    elif defect == "group_overlap":
        second["group_id"] = first["group_id"]
    elif defect == "duplicate_image":
        second["image"] = first["image"]
    else:
        second["mask"] = first["mask"]
    with pytest.raises(ValueError, match="Duplicate|overlaps"):
        ManifestDataset(tmp_path, make_manifest(tmp_path, [first, second]), "train", [8, 8], TASK)


def test_missing_groups_report_gap(tmp_path):
    row = sample_files(tmp_path)
    row["group_id"] = ""
    with pytest.warns(UserWarning, match="leakage cannot be excluded"):
        dataset = ManifestDataset(tmp_path, make_manifest(tmp_path, [row]), "train", [8, 8], TASK)
    assert not dataset.metadata["group_metadata_complete"]


@pytest.mark.parametrize("path", ["../outside.png", "C:\\images\\one.png", "/images/one.png"])
def test_manifest_rejects_escape_and_absolute_paths(tmp_path, path):
    row = sample_files(tmp_path)
    row["image"] = path
    with pytest.raises(ValueError, match="relative|escapes"):
        ManifestDataset(tmp_path, make_manifest(tmp_path, [row]), "train", [8, 8], TASK)


def test_shape_mismatch_and_color_masks_fail(tmp_path):
    row = sample_files(tmp_path)
    mask_path = tmp_path / row["mask"]
    Image.fromarray(np.zeros((3, 6, 3), dtype=np.uint8)).save(mask_path)
    with pytest.raises(ValueError, match="color mask"):
        ManifestDataset(tmp_path, make_manifest(tmp_path, [row]), "train", [8, 8], TASK)
    Image.fromarray(np.zeros((4, 6), dtype=np.uint8)).save(mask_path)
    with pytest.raises(ValueError, match="dimensions differ"):
        ManifestDataset(tmp_path, make_manifest(tmp_path, [row]), "train", [8, 8], TASK)


def test_npy_explicit_fixed_scaling_and_multiclass_labels(tmp_path):
    image_path, mask_path = tmp_path / "image.npy", tmp_path / "mask.npy"
    np.save(image_path, np.array([[10., 20.], [30., 40.]], dtype=np.float32))
    assert torch.equal(load_image(image_path, 1, {"offset": 10., "scale": 10.}), torch.tensor([[[0., 1.], [2., 3.]]]))
    np.save(mask_path, np.array([[0, 1], [2, -1]], dtype=np.int64))
    multiclass = {**TASK, "kind": "multiclass", "num_classes": 3}
    assert load_mask(mask_path, multiclass).tolist() == [[0, 1], [2, -1]]
    with pytest.raises(ValueError, match="invalid class"):
        load_mask(mask_path, TASK)
    np.save(mask_path, np.array([[np.iinfo(np.uint64).max]], dtype=np.uint64))
    with pytest.raises(ValueError, match="beyond int64"):
        load_mask(mask_path, TASK)


def test_npy_pickle_is_never_loaded(tmp_path):
    path = tmp_path / "object.npy"
    np.save(path, np.array([{"patient": 1}], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        load_image(path)


def test_input_validation_has_no_silent_channel_conversion(tmp_path):
    path = tmp_path / "rgb.png"
    Image.fromarray(np.zeros((3, 5, 3), dtype=np.uint8)).save(path)
    assert load_image(path, 3).shape == (3, 3, 5)
    with pytest.raises(ValueError, match="1 channels"):
        load_image(path, 1)
    with pytest.raises(ValueError, match="positive scale"):
        load_image(path, 3, {"scale": 0.})
    with pytest.raises(ValueError, match="Unknown augmentation"):
        prepare_sample(torch.zeros(1, 3, 3), None, [4, 4], augment={"crop": 1.})


@pytest.mark.parametrize("channels", [1, 3])
def test_uint8_and_explicit_unit_float_have_identical_working_and_lf_scaling(tmp_path, channels):
    from models.dwt import haar_dwt
    from torch.nn import functional as F

    raw = np.arange(24, dtype=np.uint8).reshape(4, 6) * 10
    if channels == 3:
        raw = np.stack((raw, np.flip(raw, 0), np.flip(raw, 1)), axis=-1)
    byte_path, float_path = tmp_path / "byte.npy", tmp_path / "float.npy"
    np.save(byte_path, raw)
    np.save(float_path, raw.astype(np.float32) / 255)
    byte, summary = load_image(byte_path, channels, {"scale": 255., "offset": 0.}, input_convention="uint8", return_summary=True)
    unit = load_image(float_path, channels, {"scale": 1., "offset": 0.}, input_convention="unit_float")
    torch.testing.assert_close(byte, unit, rtol=0, atol=0)
    prepared = prepare_sample(unit, None, [4, 6])["image"]
    ll, *high = haar_dwt(prepared[None])
    baseline = F.interpolate(prepared[None], size=(2, 3), mode="bilinear", align_corners=False)
    torch.testing.assert_close(ll / 2, baseline, rtol=0, atol=1e-7)
    assert torch.cat(high, 1).shape == (1, 3 * channels, 2, 3)
    assert any(bool(band.lt(0).any()) for band in high)
    assert summary["raw_min"] == 0 and summary["raw_max"] == 230
    assert summary["input_convention"] == "uint8" and summary["dtypes"] == ["uint8"]


def test_unit_float_never_silently_divides_by_255(tmp_path):
    path = tmp_path / "unit.npy"
    np.save(path, np.array([[0., 0.25], [0.5, 1.]], dtype=np.float32))
    with pytest.raises(ValueError, match="divided by 255 again"):
        load_image(path)
    with pytest.raises(ValueError, match="unit_float input requires"):
        load_image(path, normalization={"scale": 255., "offset": 0.}, input_convention="unit_float")
    with pytest.raises(ValueError, match="uint8 input requires"):
        load_image(path, input_convention="uint8")
    tensor = load_image(path, normalization={"scale": 1., "offset": 0.}, input_convention="unit_float")
    assert tensor[0].tolist() == [[0., 0.25], [0.5, 1.]]
    np.save(path, np.array([[-0.1, 1.2]], dtype=np.float32))
    with pytest.raises(ValueError, match=r"pixels in \[0,1\]"):
        load_image(path, normalization={"scale": 1., "offset": 0.}, input_convention="unit_float")


def test_preprocessed_float_is_explicit_and_does_not_guess_ct_or_minmax(tmp_path):
    path = tmp_path / "preprocessed.npy"
    np.save(path, np.array([[-100., 0.], [200., 300.]], dtype=np.float32))
    with pytest.raises(ValueError, match="explicit fixed scale/offset"):
        load_image(path, input_convention="preprocessed_float")
    tensor, summary = load_image(path, normalization={"scale": 100., "offset": 0.}, input_convention="preprocessed_float", return_summary=True)
    assert tensor[0].tolist() == [[-1., 0.], [2., 3.]]
    assert summary["raw_min"] == -100 and summary["scaled_max"] == 3
    assert not any(key in summary for key in ("path", "sample_id", "patient_id"))
    np.save(path, np.array([[np.nan, np.inf]], dtype=np.float32))
    with pytest.raises(ValueError, match="finite real numeric"):
        load_image(path, normalization={"scale": 1., "offset": 0.}, input_convention="preprocessed_float")


def test_dataset_and_prediction_loading_agree_and_summary_has_no_identifiers(tmp_path):
    row = sample_files(tmp_path)
    dataset = ManifestDataset(tmp_path, make_manifest(tmp_path, [row]), "train", [8, 8], TASK,
                              normalization={"scale": 255., "offset": 0.}, input_convention="uint8")
    predicted_input, prediction_summary = load_image(tmp_path / row["image"], normalization={"scale": 255., "offset": 0.}, input_convention="uint8", return_summary=True)
    predicted_sample = prepare_sample(predicted_input, None, [8, 8])
    torch.testing.assert_close(dataset[0]["image"], predicted_sample["image"], rtol=0, atol=0)
    torch.testing.assert_close(dataset[0]["valid"], predicted_sample["valid"], rtol=0, atol=0)
    assert dataset.metadata["input_range"] == prediction_summary
    assert merge_input_summaries([prediction_summary, prediction_summary])["samples"] == 2
    assert set(prediction_summary) == {"input_convention", "normalization", "samples", "values", "dtypes", "raw_min", "raw_max", "scaled_min", "scaled_max"}
