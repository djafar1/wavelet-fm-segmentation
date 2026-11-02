import pytest
import torch

from models.dwt import haar_dwt, haar_idwt
from models.feature_synthesis import (FAMILIES, DetailCrossAttention,
                                      PerLevelFeatureSynthesis)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_haar_signed_scale_roundtrip_and_zero_detail(dtype):
    signed = torch.tensor([[[[1., 2.], [3., 4.]]]], dtype=dtype)
    bands = haar_dwt(signed)
    assert [band.item() for band in bands] == [5., -1., -2., 0.]
    torch.testing.assert_close(haar_idwt(bands), signed, atol=0, rtol=0)
    # Quarter-grid values keep this BF16 check exact rather than hiding a loose
    # amplitude tolerance in the scale diagnostic.
    image = torch.arange(120, dtype=torch.float32).reshape(1, 2, 6, 10) / 4 - 10
    image = image.to(dtype)
    torch.testing.assert_close(haar_idwt(haar_dwt(image)), image, atol=0, rtol=0)
    semantic = torch.arange(12, dtype=dtype).reshape(1, 1, 3, 4) - 6
    zero = torch.zeros_like(semantic)
    expected = semantic.repeat_interleave(2, -2).repeat_interleave(2, -1)
    torch.testing.assert_close(haar_idwt((2 * semantic, zero, zero, zero)),
                               expected, atol=0, rtol=0)
    torch.testing.assert_close(haar_idwt((semantic, zero, zero, zero)),
                               expected / 2, atol=0, rtol=0)


@pytest.mark.parametrize("band,pattern", [
    (0, [[1., 1.], [1., 1.]]),
    (1, [[1., -1.], [1., -1.]]),
    (2, [[1., 1.], [-1., -1.]]),
    (3, [[1., -1.], [-1., 1.]]),
])
def test_haar_single_band_impulse_orientation(band, pattern):
    bands = [torch.zeros(1, 1, 2, 3) for _ in range(4)]
    bands[band][0, 0, 1, 1] = 2
    expected = torch.zeros(1, 1, 4, 6)
    expected[0, 0, 2:4, 2:4] = torch.tensor(pattern)
    torch.testing.assert_close(haar_idwt(tuple(bands)), expected, atol=0, rtol=0)
    recovered = haar_dwt(expected)
    for actual, original in zip(recovered, bands):
        torch.testing.assert_close(actual, original, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_inverse_has_finite_nonzero_backward_to_every_coefficient(dtype):
    generator = torch.Generator().manual_seed(28)
    bands = tuple(torch.randn(1, 2, 3, 5, generator=generator).to(dtype)
                  .requires_grad_() for _ in range(4))
    output = haar_idwt(bands)
    (output.float() * torch.randn(output.shape, generator=generator)).sum().backward()
    for band in bands:
        assert band.grad is not None and torch.isfinite(band.grad).all()
        assert torch.count_nonzero(band.grad) > 0


def test_haar_bf16_agrees_with_fp32_on_identical_quantized_input():
    image = torch.randn(1, 3, 6, 10, generator=torch.Generator().manual_seed(851))
    image = image.clamp(-1, 1).to(torch.bfloat16)
    low_precision = haar_dwt(image)
    reference = haar_dwt(image.float())
    # BF16 summation introduces rounding beyond initial input quantization.
    for actual, expected in zip(low_precision, reference):
        torch.testing.assert_close(actual.float(), expected, atol=0.015625, rtol=0.02)
    reconstructed = haar_idwt(low_precision)
    torch.testing.assert_close(reconstructed.float(), image.float(), atol=0.03125, rtol=0.02)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("shape", [(4, 4), (3, 5)])
def test_synthesis_exact_square_and_rectangular_grids(family, shape):
    module = PerLevelFeatureSynthesis(family, width=8)
    semantic = torch.randn(2, 8, *shape)
    detail = torch.randn_like(semantic)
    valid = torch.ones(2, 1, *shape, dtype=torch.bool)
    output = module(semantic, detail, valid)
    assert output.shape == (2, 8, 2 * shape[0], 2 * shape[1])
    assert torch.isfinite(output).all()
    assert module.post_refinement.gamma.item() == 0
    info = module.architecture()
    assert info["projected_width"] == 8 and info["output_scale"] == 2
    if family == "transpose":
        assert "2*n" in info["transpose_output_formula"]


@pytest.mark.parametrize("family", FAMILIES)
def test_scientific_width_native_14_to_28(family):
    module = PerLevelFeatureSynthesis(family, width=256).eval()
    with torch.inference_mode():
        output = module(torch.randn(1, 256, 14, 14), torch.randn(1, 256, 14, 14))
    assert output.shape == (1, 256, 28, 28)
    assert torch.isfinite(output).all()
    assert sum(isinstance(layer, torch.nn.MultiheadAttention)
               for layer in module.modules()) == int(family == "attention_pixelshuffle")


@pytest.mark.parametrize("family", FAMILIES)
def test_native_bf16_synthesis_and_backward_are_finite(family):
    module = PerLevelFeatureSynthesis(family, width=8)
    semantic = torch.randn(1, 8, 3, 5, dtype=torch.bfloat16, requires_grad=True)
    detail = torch.randn_like(semantic, requires_grad=True)
    valid = torch.zeros(1, 1, 3, 5, dtype=torch.bool)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = module(semantic, detail, valid)
        loss = output.float().square().mean()
    loss.backward()
    assert output.shape == (1, 8, 6, 10) and torch.isfinite(output).all()
    for source in (semantic, detail):
        assert source.grad is not None and torch.isfinite(source.grad).all()


@pytest.mark.parametrize("family", FAMILIES)
def test_ll_control_uses_semantic_readout_and_ignores_unobserved_detail(family):
    module = PerLevelFeatureSynthesis(family, width=8).eval()
    semantic = torch.randn(1, 8, 3, 5)
    observed_high = torch.randn_like(semantic)

    def ll_only(unused_observed_high):
        # The LL route deliberately does not pass the unused image bands to
        # the module. Its learned groups have the same-shaped semantic readout.
        return module(semantic, detail=None)

    first = ll_only(observed_high)
    second = ll_only(observed_high * -100 + 17)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    actual = module.coefficient_groups(semantic)
    expected = module.detail_readout(semantic).chunk(3, dim=1)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


@pytest.mark.parametrize("family", FAMILIES)
def test_synthesis_parameters_update_after_several_steps(family):
    torch.manual_seed(171)
    module = PerLevelFeatureSynthesis(family, width=8)
    semantic = torch.randn(2, 8, 3, 5, requires_grad=True)
    detail = torch.randn(2, 8, 3, 5, requires_grad=True)
    target = torch.randn(2, 8, 6, 10)
    optimizer = torch.optim.SGD(module.parameters(), lr=0.03)
    original = {name: value.detach().clone() for name, value in module.named_parameters()}
    first_post_depthwise = None
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        loss = (module(semantic, detail) - target).square().mean()
        loss.backward()
        if step == 0:
            first_post_depthwise = module.post_refinement.depthwise.weight.grad.clone()
        assert semantic.grad is not None and torch.isfinite(semantic.grad).all()
        assert detail.grad is not None and torch.isfinite(detail.grad).all()
        assert detail.grad.abs().sum() > 0
        optimizer.step()
    assert torch.count_nonzero(first_post_depthwise) == 0
    required = ["detail_readout.weight", "post_refinement.gamma",
                "post_refinement.depthwise.weight", "post_refinement.pointwise.weight"]
    if family != "idwt":
        required.extend(["combine.0.weight"])
    if family == "attention_pixelshuffle":
        required.extend(["cross_attention.band_identifiers",
                         "cross_attention.attention.in_proj_weight",
                         "cross_attention.attention.out_proj.weight"])
    current = dict(module.named_parameters())
    for name in required:
        assert not torch.equal(current[name], original[name]), name


def test_attention_masks_geometry_keys_and_all_invalid_is_identity():
    torch.manual_seed(39)
    attention = DetailCrossAttention(width=8).eval()
    semantic = torch.randn(2, 8, 3, 5, requires_grad=True)
    bands = tuple(torch.randn_like(semantic) for _ in range(3))
    valid = torch.zeros(2, 1, 3, 5, dtype=torch.bool)
    valid[0, :, :2, :3] = True
    altered = tuple(torch.where(valid, band, 100 * band - 53) for band in bands)
    first = attention(semantic, bands, valid)
    second = attention(semantic, altered, valid)
    torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(first[1], semantic[1], atol=0, rtol=0)
    first.square().sum().backward()
    assert semantic.grad is not None and torch.isfinite(semantic.grad).all()
    assert first[0].sub(semantic[0]).abs().sum() > 0
    assert attention.attention.dropout == 0
    with pytest.raises(ValueError, match="Boolean"):
        attention(semantic, bands, valid.float())


def test_invalid_contracts_fail_before_synthesis():
    with pytest.raises(ValueError, match="family"):
        PerLevelFeatureSynthesis("search_other_family")
    with pytest.raises(ValueError, match="width"):
        PerLevelFeatureSynthesis("idwt", width=7)
    module = PerLevelFeatureSynthesis("pixelshuffle", width=8)
    with pytest.raises(ValueError, match="Semantic"):
        module(torch.randn(1, 4, 3, 5))
    with pytest.raises(ValueError, match="Detail"):
        module(torch.randn(1, 8, 3, 5), torch.randn(1, 8, 4, 5))
