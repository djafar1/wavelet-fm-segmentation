import math

import pytest
import torch
import torch.nn.functional as F

from models.dwt import haar_dwt, haar_idwt


def test_haar_known_signed_reference_and_constant():
    image = torch.tensor([[[[1., 2.], [3., 4.]]]])
    assert [band.item() for band in haar_dwt(image)] == [5., -1., -2., 0.]
    ll, *high = haar_dwt(torch.ones(2, 3, 8, 12))
    assert torch.equal(ll, torch.full_like(ll, 2))
    assert all(torch.count_nonzero(band) == 0 for band in high)
    increasing = haar_dwt(image)[1]
    decreasing = haar_dwt(image.flip(-1))[1]
    assert torch.equal(increasing, -decreasing)


def test_haar_independent_matrix_reference_energy_roundtrip_and_average():
    generator = torch.Generator().manual_seed(13)
    image = torch.randn(2, 3, 6, 10, generator=generator, dtype=torch.float64)
    matrix = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.float64) / math.sqrt(2)
    bands = haar_dwt(image)
    reference = [torch.empty_like(band) for band in bands]
    for y in range(0, 6, 2):
        for x in range(0, 10, 2):
            transformed = matrix @ image[..., y:y + 2, x:x + 2] @ matrix.T
            for band, (row, column) in zip(reference, ((0, 0), (0, 1), (1, 0), (1, 1))):
                band[..., y // 2, x // 2] = transformed[..., row, column]
    assert all(band.shape == (2, 3, 3, 5) for band in bands)
    for actual, expected in zip(bands, reference):
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(haar_idwt(bands), image, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(sum(band.square().sum() for band in bands), image.square().sum())
    torch.testing.assert_close(bands[0] / 2, F.avg_pool2d(image, 2), atol=1e-12, rtol=1e-12)


def test_haar_gradients_and_explicit_padding_policy():
    image = torch.randn(1, 2, 4, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(haar_dwt, (image,))
    haar_idwt(haar_dwt(image)).square().sum().backward()
    torch.testing.assert_close(image.grad, 2 * image)
    with pytest.raises(ValueError, match="even"):
        haar_dwt(torch.randn(1, 1, 5, 6))
    with pytest.raises(TypeError, match="floating"):
        haar_dwt(torch.ones(1, 1, 4, 4, dtype=torch.long))
    with pytest.raises(ValueError, match="four"):
        haar_idwt(haar_dwt(image)[:3])


@pytest.mark.parametrize("channels", [1, 3])
def test_aligned_default_bilinear_2x_resize_equals_scaled_ll(channels):
    # This equivalence is specific to aligned 2x reduction without antialiasing.
    image = torch.rand(1, channels, 448, 448, generator=torch.Generator().manual_seed(27))
    baseline = F.interpolate(image, size=(224, 224), mode="bilinear",
                             align_corners=False, antialias=False)
    scaled_ll = haar_dwt(image)[0] / 2
    torch.testing.assert_close(baseline, scaled_ll, rtol=0, atol=1e-7)
