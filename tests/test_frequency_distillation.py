"""Fixed HF objective checks; genuine native checkpoint admission is separate."""

from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from config import saved_config, validate_config
from engine import optimizer_for, read_checkpoint, restore_rng, save_checkpoint, scheduler_for, training_step
from models.distillation import feature_cosine_loss, feature_hf_loss
from models.dwt import haar_dwt
from test_resolution_distillation import batch, configuration, construct


def inputs(shape=(3, 6, 4, 8)):
    generator = torch.Generator().manual_seed(104)
    s = torch.randn(shape, generator=generator, requires_grad=True)
    t = torch.randn(shape, generator=generator)
    m = torch.ones(shape[0], 1, *shape[-2:], dtype=torch.bool)
    return s, t, m


def independent_reference(s, t, mask):
    u, v = F.normalize(s.float(), dim=1, eps=1e-6), F.normalize(t.float(), dim=1, eps=1e-6)
    # An explicit block matrix is independent of the production slicing helper.
    transform = (
        torch.tensor(
            [[1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0], [1.0, -1.0, -1.0, 1.0]]
        )
        / 2
    )
    def blocks(x):
        return F.unfold(x, (2, 2), stride=2).reshape(x.shape[0], x.shape[1], 4, -1)
    us = torch.einsum("ij,bcjk->bcik", transform, blocks(u))
    vs = torch.einsum("ij,bcjk->bcik", transform, blocks(v))
    valid = blocks(mask.float()).all(dim=2)[:, 0]
    values = []
    for i in range(s.shape[0]):
        if valid[i].any():
            for band in (1, 2, 3):
                error = (us[i, :, band] - vs[i, :, band]).square().sum(0)[valid[i]].mean()
                energy = vs[i, :, band].square().sum(0)[valid[i]].mean()
                values.append(error / energy.detach().clamp_min(0.01))
    return torch.stack(values).mean() if values else s.sum() * 0


def test_identity_gradient_scale_orientation_and_parseval():
    s, _, m = inputs()
    loss, support = feature_hf_loss(s, s.detach().clone(), m, m)
    loss.backward()
    assert loss.item() == 0 and torch.count_nonzero(s.grad) == 0
    assert support["valid_blocks"] == 24 and support["admitted_samples"] == 3
    actual = haar_dwt(torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]]))
    assert [x.item() for x in actual] == [5.0, -1.0, -2.0, 0.0]
    x = torch.randn(2, 4, 6, 8, dtype=torch.float64)
    torch.testing.assert_close(
        sum(v.square().sum() for v in haar_dwt(x)), x.square().sum(), rtol=1e-12, atol=1e-12
    )


def test_independent_reference_gradients_equal_sample_band_mean_and_masking():
    s, t, m = inputs()
    m[0, :, :2] = False  # Unequal supports must not change equal-sample weighting.
    m[1] = False
    actual, support = feature_hf_loss(s, t, m, m)
    expected = independent_reference(s, t, m)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert s.grad.isfinite().all() and s.grad.abs().sum() > 0
    assert support["omitted_samples"] == 1 and support["admitted_samples"] == 2
    changed_s, changed_t = s.detach().clone(), t.clone()
    excluded = ~m.expand_as(s)
    changed_s[excluded] = 12345
    changed_t[excluded] = -54321
    torch.testing.assert_close(
        feature_hf_loss(changed_s, changed_t, m, m)[0], actual.detach(), rtol=0, atol=0
    )


def test_equal_cosine_different_spatial_frequency_and_channel_sum_floor():
    t = torch.zeros(1, 2, 4, 6)
    t[:, 0] = 1
    constant = t.clone()
    constant[:, 0] = 0.8
    constant[:, 1] = 0.6
    alternating = constant.clone()
    alternating[:, 1, :, 1::2] *= -1
    m = torch.ones(1, 1, 4, 6, dtype=torch.bool)
    torch.testing.assert_close(
        feature_cosine_loss(constant, t, m, m), feature_cosine_loss(alternating, t, m, m), rtol=0, atol=0
    )
    assert feature_hf_loss(constant, t, m, m)[0] == 0
    assert feature_hf_loss(alternating, t, m, m)[0] > 0
    target = t.clone()
    target[:, 1, :, ::2] = 0.1
    target[:, 1, :, 1::2] = -0.1
    student = target.clone()
    student[:, 1] *= 2
    a = feature_hf_loss(student, target, m, m)[0]
    b = feature_hf_loss(student.repeat(1, 3, 1, 1), target.repeat(1, 3, 1, 1), m, m)[0]
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_empty_support_constant_tiny_energy_bf16_and_validation():
    s, t, m = inputs()
    m[:] = False
    m[..., 0, 0] = True  # Cosine remains supported, HF has no complete block.
    loss, support = feature_hf_loss(s, t, m, m)
    assert loss == 0 and support["admitted_samples"] == 0
    loss.backward()
    assert torch.count_nonzero(s.grad) == 0
    assert torch.isfinite(feature_cosine_loss(s, t, m, m))
    s, t, m = inputs()
    target = torch.ones_like(t)
    target[..., 0, 0] += 1e-7
    result, _ = feature_hf_loss(s, target, m, m)
    assert result.isfinite()
    bf = s.detach().bfloat16().requires_grad_()
    value, _ = feature_hf_loss(bf, t.bfloat16(), m, m)
    assert value.dtype == torch.float32
    value.backward()
    assert bf.grad.isfinite().all()
    with pytest.raises(ValueError, match="detached"):
        feature_hf_loss(s, t.requires_grad_(), m, m)
    with pytest.raises(ValueError, match="even"):
        feature_hf_loss(s[..., :-1], t.detach()[..., :-1], m[..., :-1], m[..., :-1])
    bad = s.detach().clone()
    bad[0, 0, 0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="Nonfinite"):
        feature_hf_loss(bad, t.detach(), m, m)


@pytest.mark.parametrize("profile", ["dinov3", "meddinov3"])
@pytest.mark.parametrize("method", ["baseline", "rgb_detail", "wavelet"])
def test_same_head_inference_skip_and_actual_fixed_objective_updates(profile, method, monkeypatch):
    cosine = configuration(method, profile)
    hf = deepcopy(cosine)
    hf["distillation"]["loss"] = "cosine_hf"
    a, b = construct(cosine), construct(hf)
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    items = batch()
    a.eval()
    b.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            a(items["image"], items["valid"]), b(items["image"], items["valid"]), rtol=0, atol=0
        )
    b.train()
    opt = optimizer_for(b, hf)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    initial = {k: p.detach().clone() for k, p in b.named_parameters()}
    b.capture_distillation_gradient = True
    for _ in range(4):
        loss, count = training_step(b, items, hf, torch.device("cpu"), opt, scaler)
        task, contour, cos, high = b.step_loss_diagnostics[:4]
        torch.testing.assert_close(torch.tensor(loss), task + 0.1 * contour + 0.1 * cos + 0.05 * high)
        assert count == 1 and high > 0 and b.step_loss_diagnostics[4] > 0
    assert b.first_projection_gradient_norm > 0
    for prefix in ("distillation_head.", "decoder.classifier.", "decoder.boundary_head."):
        assert any(k.startswith(prefix) and not torch.equal(initial[k], p) for k, p in b.named_parameters())
    assert all(
        torch.equal(initial[k], p)
        for k, p in b.named_parameters()
        if k.startswith("backbone.") and "lora_" not in k
    )
    assert not any("teacher" in k for k, _ in b.named_parameters())

    def forbidden(*args, **kwargs):
        raise AssertionError("Training-only frequency objective used at inference")

    monkeypatch.setattr("models.distillation.haar_dwt", forbidden)
    b.distillation_head.register_forward_hook(forbidden)
    b.eval()
    with torch.no_grad():
        b(items["image"], items["valid"])


def test_new_checkpoint_semantics_exact_resume_and_legacy_defaults(tmp_path):
    cfg = configuration("wavelet")
    cfg["distillation"]["loss"] = "cosine_hf"
    model = construct(cfg).train()
    opt = optimizer_for(model, cfg)
    scheduler = scheduler_for(opt, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    items = batch()
    training_step(model, items, cfg, torch.device("cpu"), opt, scaler)
    scheduler.step()
    path = tmp_path / "last.pt"
    save_checkpoint(path, model, cfg, opt, scheduler, scaler, 0, 1, 0.5, {})
    expected_loss, _ = training_step(model, items, cfg, torch.device("cpu"), opt, scaler)
    expected = deepcopy(model.state_dict())
    expected_rng = torch.get_rng_state().clone()
    restored = construct(cfg).train()
    state = read_checkpoint(path, restored, cfg)
    ropt = optimizer_for(restored, cfg)
    ropt.load_state_dict(state["optimizer"])
    restore_rng(state["rng"])
    actual_loss, _ = training_step(restored, items, cfg, torch.device("cpu"), ropt, scaler)
    assert actual_loss == expected_loss and torch.equal(torch.get_rng_state(), expected_rng)
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in expected.items())
    wrong = deepcopy(cfg)
    wrong["distillation"]["loss"] = "cosine"
    with pytest.raises(ValueError):
        read_checkpoint(path, construct(wrong), wrong)
    legacy = deepcopy(cfg)
    for key in ("loss", "hf_coefficient", "hf_energy_floor"):
        legacy["distillation"].pop(key)
    assert saved_config(legacy)["distillation"]["loss"] == "cosine"
    wrong = deepcopy(cfg)
    wrong["distillation"]["hf_coefficient"] = 0.1
    with pytest.raises(ValueError, match="Frequency KD"):
        validate_config(wrong)
