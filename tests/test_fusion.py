"""Contribution scaling preserves LF residuals and legacy fusion state."""

from copy import deepcopy
import os

import pytest
import torch

from models.fusion import FeatureFusion, _masked_resize


@pytest.fixture(autouse=True)
def cpu_budget():
    torch.set_num_threads(2)
    torch.manual_seed(31)


@pytest.mark.parametrize("kind", ["add", "concat", "gated_cross_attention"])
def test_hf_gain_scales_only_the_contribution(kind):
    reference = FeatureFusion(kind, 5, 7, width=12, heads=3, max_hf_grid=(3, 4))
    zero, doubled = deepcopy(reference), deepcopy(reference)
    zero.hf_gain, doubled.hf_gain = 0.0, 2.0
    lf, hf = torch.randn(2, 5, 3, 5), torch.randn(2, 7, 7, 9)
    valid = torch.ones(2, 3, 5, dtype=torch.bool)
    valid[:, 0, 0] = False
    ordinary, without_hf, boosted = (module(lf, hf, valid_lf=valid)
                                   for module in (reference, zero, doubled))
    torch.testing.assert_close(boosted - without_hf, 2 * (ordinary - without_hf),
                               atol=2e-6, rtol=2e-5)
    low = reference.lf_projection(lf * valid[:, None]) * valid[:, None]
    expected = (reference.concat_projection(torch.cat((low, torch.zeros_like(low)), 1))
                * valid[:, None] if kind == "concat" else low)
    torch.testing.assert_close(without_hf, expected, atol=0, rtol=0)
    assert torch.count_nonzero(boosted[:, :, 0, 0]) == 0


@pytest.mark.parametrize("kind", ["add", "concat", "gated_cross_attention"])
def test_legacy_default_state_loads_strictly_and_matches_explicit_defaults(kind):
    legacy = FeatureFusion(kind, 5, 7, width=12, heads=3)
    explicit = FeatureFusion(kind, 5, 7, width=12, heads=3, hf_gain=1, gate_bias=-2)
    assert legacy.state_dict().keys() == explicit.state_dict().keys()
    explicit.load_state_dict(legacy.state_dict(), strict=True)
    lf, hf = torch.randn(2, 5, 3, 5), torch.randn(2, 7, 4, 6)
    torch.testing.assert_close(explicit(lf, hf), legacy(lf, hf), atol=0, rtol=0)


def test_nondefault_gain_bias_have_gradients_and_all_invalid_keys_stay_finite():
    fusion = FeatureFusion("gated_cross_attention", 5, 7, 12, 3, hf_gain=2, gate_bias=0)
    torch.testing.assert_close(fusion.gate.bias.detach(), torch.zeros(12))
    lf = torch.randn(2, 5, 3, 5, requires_grad=True)
    hf = torch.randn(2, 7, 4, 6, requires_grad=True)
    key_valid = torch.ones(2, 4, 6, dtype=torch.bool)
    key_valid[1] = False
    output = fusion(lf, hf, valid_hf=key_valid)
    torch.testing.assert_close(output[1], fusion.lf_projection(lf)[1], atol=0, rtol=0)
    output.square().mean().backward()
    for gradient in (lf.grad, hf.grad, fusion.hf_projection.weight.grad,
                     fusion.gate.weight.grad, fusion.gate.bias.grad):
        assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0
    assert torch.count_nonzero(hf.grad[1]) == 0


@pytest.mark.parametrize("option,value", [("hf_gain", -1), ("hf_gain", float("nan")),
                                           ("hf_gain", True), ("gate_bias", float("inf")),
                                           ("gate_bias", False)])
def test_invalid_gain_and_gate_bias_are_rejected(option, value):
    with pytest.raises(ValueError, match=option):
        FeatureFusion("gated_cross_attention", 5, 7, 12, 3, **{option: value})


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("original,target", [((56, 56), (28, 28)), ((9, 13), (4, 5)),
                                             ((7, 9), (3, 4)), ((8, 9), (8, 4)),
                                             ((3, 5), (3, 5))])
def test_masked_pool_matches_adaptive_average_values_and_gradients(dtype, original, target):
    image = torch.randn(2, 3, *original, dtype=dtype, requires_grad=True)
    reference_image = image.detach().clone().requires_grad_()
    valid = torch.rand(2, *original) > .35
    valid[1] = False
    actual, actual_valid = _masked_resize(image, valid, target, pool=True)
    weights = valid[:, None].to(dtype)
    denominator = torch.nn.functional.adaptive_avg_pool2d(weights, target)
    expected = torch.nn.functional.adaptive_avg_pool2d(reference_image * weights, target) / denominator.clamp_min(1e-6)
    tolerance = 1e-12 if dtype == torch.float64 else 2e-6
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    assert torch.equal(actual_valid, denominator[:, 0] > 0)
    assert torch.count_nonzero(actual[1]) == 0
    probe = torch.randn_like(actual)
    actual_gradient = torch.autograd.grad((actual * probe).sum(), image)[0]
    expected_gradient = torch.autograd.grad((expected * probe).sum(), reference_image)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=tolerance, rtol=tolerance)
    assert torch.isfinite(actual_gradient).all() and torch.count_nonzero(actual_gradient[1]) == 0


@pytest.mark.integration
def test_masked_pool_cuda_backward_is_deterministic():
    if os.environ.get("RUN_GPU_INTEGRATION") != "1":
        pytest.skip("CUDA pooling check requires explicit RUN_GPU_INTEGRATION=1")
    if not torch.cuda.is_available():
        pytest.skip("CUDA pooling check requires a real allocation")
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        for original, target in (((56, 56), (28, 28)), ((9, 13), (4, 5))):
            seed = torch.randn(2, 3, *original, device="cuda")
            valid = torch.rand(2, *original, device="cuda") > .35
            valid[1] = False
            outputs, gradients = [], []
            for repeat in range(2):
                image = seed.detach().clone().requires_grad_()
                output, _ = _masked_resize(image, valid, target, pool=True)
                gradient = torch.autograd.grad(output.square().mean(), image)[0]
                assert torch.isfinite(output).all() and torch.isfinite(gradient).all()
                outputs.append(output.detach())
                gradients.append(gradient)
            torch.cuda.synchronize()
            assert torch.equal(outputs[0], outputs[1]) and torch.equal(gradients[0], gradients[1])
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
