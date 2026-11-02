"""Synthetic offline checks of the opt-in training-only contour supervision."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from config import load_config, validate_config
from data import prepare_sample
from engine import (benchmark, checkpoint_state, optimizer_for, read_checkpoint, save_checkpoint,
                    scheduler_for, train, training_step)
from metrics import boundary_loss, boundary_targets, segmentation_loss
from models.backbone import Backbone
from models.decoder import SegmentationDecoder
from models.segmenter import Segmenter


ROOT = Path(__file__).resolve().parents[1]


def settings(method="baseline", size=32, enabled=True):
    return load_config(ROOT / "configs/base.yaml", overrides={
        "method": method, "adapter": "lora", "feature_layers": [0, 1, 2, 3],
        "working_size": [64, 64], "backbone_size": [size, size], "fusion_dim": 16, "decoder_dim": 8,
        "detail_execution": "prefix" if method != "baseline" else "full",
        "detail_level": 1 if method != "baseline" else -1,
        "refinement": {"kind": "concat" if method != "baseline" else "none", "width": 8, "heads": 2},
        "lora": {"rank": 2, "alpha": 4, "dropout": .1},
        "boundary_aux": {"coefficient": .1 if enabled else 0., "pos_weight": 4. if enabled else None,
                         "target_convention": "original_image_domain_v1" if enabled else None},
        "training": {"epochs": 2, "batch_size": 2, "seed": 123, "device": "cpu", "grad_clip": 0},
    })


def make_model(config):
    torch.manual_seed(42)
    return Segmenter(config, Backbone.for_test(config["backbone"], adapter=config["adapter"], lora=config["lora"]))


def fixture_batch():
    targets = torch.zeros(2, 64, 64, dtype=torch.long)
    targets[:, 15:42, 9:43] = 1
    return {"image": torch.rand(2, 1, 64, 64), "mask": targets, "valid": torch.ones_like(targets, dtype=torch.bool)}


def test_rectangle_thin_empty_and_true_canvas_crop_edges():
    target = torch.zeros(1, 9, 9, dtype=torch.long)
    target[:, 2:7, 2:7] = 1
    boundary, eligible = boundary_targets(target)
    expected = torch.zeros_like(target, dtype=torch.bool)
    expected[:, 1:8, 1:8] = True
    expected[:, 4, 4] = False
    assert torch.equal(boundary, expected) and bool(eligible.all())
    target.zero_()
    target[:, 4, 4] = 1
    boundary, _ = boundary_targets(target)
    assert int(boundary.sum()) == 9
    target.zero_()
    assert not bool(boundary_targets(target)[0].any())
    target.fill_(1)
    boundary, eligible = boundary_targets(target)
    assert bool(boundary[:, :2].all()) and bool(boundary[:, -2:].all())
    assert bool(eligible.all()) and not boundary[0, 4, 4]
    target.zero_()
    target[:, :4, 2:7] = 1  # Foreground cropped by a genuine image edge remains supervised.
    boundary, eligible = boundary_targets(target)
    assert boundary[0, 0, 4] and eligible[0, 0, 4]


def test_letterbox_edge_preserved_and_interior_ignore_excludes_complete_radius_two():
    target = torch.ones(1, 11, 11, dtype=torch.long)
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[:, :, :2] = False
    target[:, :, :2] = -1
    boundary, eligible = boundary_targets(target, valid)
    assert not bool(eligible[:, :, :2].any())
    assert bool(eligible[:, :, 2:].all())
    assert bool(boundary[:, :, 2:4].all())  # True original left image edge beside padding.
    assert not bool(boundary[:, 4:7, 4:7].any())
    assert bool(boundary[:, :, -2:].all())  # True right canvas boundary is still present.
    target[0, 5, 6] = -1
    boundary, eligible = boundary_targets(target, valid)
    assert not bool(eligible[0, 3:8, 4:9].any())
    assert not bool((boundary & ~eligible).any())


@pytest.mark.parametrize("shape", [(32, 64), (64, 32), (19, 47)])
@pytest.mark.parametrize("augment", [False, True])
def test_actual_paired_letterboxing_preserves_original_image_domain_contours(shape, augment):
    height, width = shape
    target = torch.zeros(shape, dtype=torch.long)
    target[:max(1, height // 4), width // 4:3 * width // 4] = 1
    sample = prepare_sample(torch.zeros(1, *shape), target, (64, 64), training=augment,
                            augment=dict(horizontal_flip=1., vertical_flip=1., rotate90=1.),
                            generator=torch.Generator().manual_seed(5))
    boundary, eligible = boundary_targets(sample["mask"][None], sample["valid"][None])
    left, right, top, bottom = sample["geometry"]["padding"]
    cropped = sample["mask"][top:64 - bottom, left:64 - right]
    expected, expected_valid = boundary_targets(cropped[None])
    assert torch.equal(boundary[:, top:64 - bottom, left:64 - right], expected)
    assert torch.equal(eligible[:, top:64 - bottom, left:64 - right], expected_valid)
    assert not bool((boundary & ~sample["valid"][None]).any())
    assert not bool((eligible & ~sample["valid"][None]).any())
    assert bool(expected.any()) and bool(expected_valid.all())


def test_thin_original_edge_empty_letterbox_and_interior_validity_hole():
    target = torch.zeros(32, 64, dtype=torch.long)
    target[0, 16:48] = 1
    sample = prepare_sample(torch.zeros(1, 32, 64), target, (64, 64))
    boundary, eligible = boundary_targets(sample["mask"][None], sample["valid"][None])
    assert int(boundary[0, 16].sum()) == 34 and int(boundary[0, 17].sum()) == 34
    assert int(boundary.sum()) == 68 and bool(eligible[0, 16].all())
    sample["mask"].masked_fill_(sample["valid"], 0)
    boundary, eligible = boundary_targets(sample["mask"][None], sample["valid"][None])
    assert not bool(boundary.any()) and int(eligible.sum()) == 32 * 64
    sample["valid"][25, 30] = False  # An interior validity hole cannot become an image edge.
    _, eligible = boundary_targets(sample["mask"][None], sample["valid"][None])
    assert not bool(eligible[0, 23:28, 28:33].any())
    assert bool(eligible[0, 16].all())
    sample["mask"][16, 45] = -1  # A real ignored label at the original image edge still has radius-two exclusion.
    _, eligible = boundary_targets(sample["mask"][None], sample["valid"][None])
    assert not bool(eligible[0, 16:19, 43:48].any())
    assert eligible[0, 16, 20]


def test_wholly_invalid_geometric_support_does_not_invent_an_image_domain():
    target = torch.ones(1, 9, 13, dtype=torch.long)
    boundary, eligible = boundary_targets(target, torch.zeros_like(target, dtype=torch.bool))
    assert not bool(boundary.any()) and not bool(eligible.any())


def test_fp32_boundary_bce_normalization_empty_and_ignored_gradients():
    targets = torch.zeros(2, 256, 256, dtype=torch.long)
    logits = torch.zeros(2, 1, 256, 256, dtype=torch.float16, requires_grad=True)
    loss = boundary_loss(logits, targets, None, 20.)
    assert loss.dtype == torch.float32 and loss.item() == pytest.approx(np.log(2))
    loss.backward()
    assert bool(torch.isfinite(logits.grad).all()) and bool((logits.grad > 0).all())
    targets.fill_(-1)
    ignored = boundary_loss(logits, targets, None, 1.)
    assert ignored.item() == 0 and ignored.requires_grad
    with pytest.raises(ValueError, match="invalid binary labels"):
        boundary_targets(torch.full((1, 3, 3), 2, dtype=torch.long))


@pytest.mark.parametrize("method,size,index", [("baseline", 32, 1), ("baseline", 64, 2),
                                              ("wavelet", 32, 1), ("rgb_detail", 32, 1)])
def test_native_stage_inference_skips_head_and_aux_never_changes_mask(method, size, index):
    config = settings(method, size)
    model = make_model(config)
    batch = fixture_batch()
    observed = []
    hook = model.decoder.boundary_head.register_forward_hook(lambda module, inputs, output: observed.append(inputs[0].shape))
    model.eval()
    with torch.no_grad():
        mask = model(batch["image"], batch["valid"])
    assert not observed and mask.shape == (2, 1, 64, 64)
    with pytest.raises(ValueError, match="training mode"):
        model(batch["image"], batch["valid"], return_boundary=True)
    model.train()
    state = torch.get_rng_state()
    plain = model(batch["image"], batch["valid"])
    torch.set_rng_state(state)
    trained, auxiliary = model(batch["image"], batch["valid"], return_boundary=True)
    torch.testing.assert_close(plain, trained, rtol=0, atol=0)
    assert observed == [torch.Size([2, 8, 8, 8])]
    assert auxiliary.shape == mask.shape and model.decoder.last_boundary_grid == (8, 8)
    assert model.last_grids["decoder_pyramid"].index([8, 8]) == index
    if method != "baseline":
        assert model.decoder.last_refinement_index == index
    hook.remove()


def test_head_rng_isolation_preserves_shared_initialization_and_optimizer_order():
    off_config, on_config = settings(enabled=False), settings(enabled=True)
    off, on = make_model(off_config), make_model(on_config)
    for name, value in off.state_dict().items():
        torch.testing.assert_close(value, on.state_dict()[name], rtol=0, atol=0)
    torch.manual_seed(42)
    make_model(off_config)
    off_rng = torch.get_rng_state()
    make_model(on_config)
    assert torch.equal(off_rng, torch.get_rng_state())
    off_opt, on_opt = optimizer_for(off, off_config), optimizer_for(on, on_config)
    def names(model, opt):
        return [[next(name for name, p in model.named_parameters() if p is value)
                 for value in group["params"]] for group in opt.param_groups]
    off_names, on_names = names(off, off_opt), names(on, on_opt)
    assert off_names[:-1] == on_names[:-1]
    assert off_names[-1] == on_names[-1][:len(off_names[-1])]
    assert all(name.startswith("decoder.boundary_head.") for name in on_names[-1][len(off_names[-1]):])
    assert on.metadata()["boundary_aux"]["parameters"] == 1185


@pytest.mark.parametrize("grid,index", [(14, 0), (28, 1)])
def test_production_patch16_pyramids_find_native_56_after_refinement(grid, index):
    decoder = SegmentationDecoder((8, 8, 8, 8), 8, 1, boundary_aux=True).train()
    features = tuple(torch.randn(1, 8, grid, grid) for _ in range(4))
    observed = []
    decoder.boundary_head.register_forward_hook(lambda module, inputs, output: observed.append(inputs[0].shape))
    mask, boundary = decoder(features, (448, 448), return_boundary=True)
    assert mask.shape == boundary.shape == (1, 1, 448, 448)
    assert observed == [torch.Size([1, 8, 56, 56])]
    assert [round(grid * 2 ** (2 - i)) for i in range(4)].index(56) == index


def test_auxiliary_updates_head_detail_refiner_and_lora_after_zero_residual_lifecycle():
    config = settings("wavelet")
    model = make_model(config).train()
    optimizer = optimizer_for(model, config)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    batch = fixture_batch()
    for _ in range(3):
        loss, count = training_step(model, batch, config, torch.device("cpu"), optimizer, scaler)
        assert np.isfinite(loss) and count == 2
    for prefix in ("decoder.boundary_head.", "detail_encoder.", "fusion."):
        assert any(name.startswith(prefix) and p.grad is not None and bool(p.grad.abs().sum())
                   for name, p in model.named_parameters())
        assert any(name.startswith(prefix) and not torch.equal(initial[name], p)
                   for name, p in model.named_parameters())
    assert any("lora_A" in name and bool(p.grad.abs().sum()) and not torch.equal(initial[name], p)
               for name, p in model.named_parameters())
    assert any("lora_B" in name and bool(p.grad.abs().sum()) and not torch.equal(initial[name], p)
               for name, p in model.named_parameters())
    assert all(torch.equal(initial[name], p) for name, p in model.named_parameters()
               if name.startswith("backbone.") and "lora_" not in name)


def test_exact_loss_formula_and_wholly_ignored_step_skips_forward():
    config = settings()
    model = make_model(config).train()
    batch = fixture_batch()
    optimizer = optimizer_for(model, config)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    rng = torch.get_rng_state()
    logits, auxiliary = model(batch["image"], batch["valid"], return_boundary=True)
    expected = segmentation_loss(logits, batch["mask"], config["task"], batch["valid"]) + .1 * boundary_loss(
        auxiliary, batch["mask"], batch["valid"], 4.)
    torch.set_rng_state(rng)
    actual, _ = training_step(model, batch, config, torch.device("cpu"), optimizer, scaler)
    assert actual == expected.item()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    batch["mask"].fill_(-1)
    assert training_step(model, batch, config, torch.device("cpu"), optimizer, scaler) == (None, 2)
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in before.items())


def test_checkpoint_roundtrip_aux_configuration_and_legacy_off(tmp_path):
    config = settings()
    model = make_model(config).train()
    opt = optimizer_for(model, config)
    scheduler = scheduler_for(opt, config)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    training_step(model, fixture_batch(), config, torch.device("cpu"), opt, scaler)
    path = tmp_path / "boundary.pt"
    save_checkpoint(path, model, config, opt, scheduler, scaler, 0, 1, .5, {})
    restored = make_model(config)
    state = read_checkpoint(path, restored, config)
    assert state["optimizer"]["state"] and any("boundary_head" in name for name in state["model"])
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
    changed = deepcopy(config)
    changed["boundary_aux"]["pos_weight"] = 5.
    with pytest.raises(ValueError, match="Boundary auxiliary configuration"):
        read_checkpoint(path, make_model(changed))
    with pytest.raises(ValueError, match="Boundary auxiliary configuration"):
        read_checkpoint(path, make_model(settings(enabled=False)))
    off = settings(enabled=False)
    model = make_model(off)
    opt = optimizer_for(model, off)
    save_checkpoint(path, model, off, opt, scheduler_for(opt, off), scaler, 0, 0, None, {})
    state = torch.load(path, weights_only=True)
    del state["config"]["boundary_aux"]["target_convention"]  # f119 OFF schema remains loadable.
    torch.save(state, path)
    read_checkpoint(path, make_model(off), off)
    del state["config"]["boundary_aux"]
    torch.save(state, path)
    read_checkpoint(path, make_model(off), off)


def test_old_on_checkpoint_cannot_silently_acquire_new_target_semantics(tmp_path):
    config = settings()
    model = make_model(config)
    opt = optimizer_for(model, config)
    path = tmp_path / "boundary.pt"
    save_checkpoint(path, model, config, opt, scheduler_for(opt, config),
                    torch.amp.GradScaler("cuda", enabled=False), 0, 0, None, {})
    state = torch.load(path, weights_only=True)
    del state["config"]["boundary_aux"]["target_convention"]
    del state["model_metadata"]["boundary_aux"]["target_convention"]
    torch.save(state, path)
    with pytest.raises(ValueError, match="target_convention=original_image_domain_v1"):
        checkpoint_state(path)


@pytest.mark.parametrize("enabled,convention", [(True, None), (True, "strict_padding_v0"),
                                               (False, "original_image_domain_v1")])
def test_target_convention_is_explicit_and_off_remains_null(enabled, convention):
    config = settings(enabled=enabled)
    config["boundary_aux"]["target_convention"] = convention
    with pytest.raises(ValueError, match="target_convention"):
        validate_config(config)


@pytest.mark.parametrize("boundary", [{"coefficient": .01, "pos_weight": 2.},
                                      {"coefficient": .1, "pos_weight": None},
                                      {"coefficient": .1, "pos_weight": 21.},
                                      {"coefficient": 0., "pos_weight": 2.}])
def test_rejects_unplanned_boundary_settings(boundary):
    config = settings(enabled=False)
    config["boundary_aux"] = {**boundary, "target_convention": "original_image_domain_v1" if boundary["coefficient"] else None}
    with pytest.raises(ValueError):
        validate_config(config)


def test_train_resume_exact_aux_state_and_benchmark_overhead(tmp_path):
    from test_execution import fixture_config
    config = fixture_config(tmp_path, method="baseline")
    config.update(working_size=[64, 64], backbone_size=[32, 32])
    config["boundary_aux"] = {"coefficient": .1, "pos_weight": 4., "target_convention": "original_image_domain_v1"}
    train(config, make_model(config), stop_after_epochs=1)
    train(config, make_model(config), resume=tmp_path / "run/last.pt")
    full = deepcopy(config)
    full["output"]["root"] = str(tmp_path / "full")
    train(full, make_model(full))
    resumed = torch.load(tmp_path / "run/last.pt", weights_only=True)
    uninterrupted = torch.load(tmp_path / "full/last.pt", weights_only=True)
    for name, value in resumed["model"].items():
        torch.testing.assert_close(value, uninterrupted["model"][name], rtol=0, atol=0)
    assert resumed["optimizer"]["param_groups"] == uninterrupted["optimizer"]["param_groups"]
    for parameter, values in resumed["optimizer"]["state"].items():
        for name, value in values.items():
            torch.testing.assert_close(value, uninterrupted["optimizer"]["state"][parameter][name], rtol=0, atol=0)
    assert torch.equal(resumed["rng"]["torch"], uninterrupted["rng"]["torch"])
    model = make_model(config)
    observed = []
    model.decoder.boundary_head.register_forward_hook(lambda *args: observed.append(1))
    record = benchmark(config, model)
    assert len(observed) == 3 and record["optimizer_steps"] == 2
    observed.clear()
    config["benchmark"]["backward"] = False
    benchmark(config, model)
    assert not observed
