"""Small structural checks; genuine B8/BF16 admission is separate."""
import torch

from models.hf_multiscale import SpatialHFSkip
from models.mostafa_hf28 import ResidualBandCNN28


def test_same_cnn_pass_preserves_final_and_distinct_stage_taps():
    torch.set_num_threads(2)
    cnn = ResidualBandCNN28().eval()
    x = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        expected = cnn(x)
        actual, taps = cnn(x, return_intermediates=True)
    assert torch.equal(expected, actual)
    assert taps[112].shape == (1, 32, 112, 112)
    assert taps[56].shape == (1, 64, 56, 56)


def test_exact_skip_counts_zero_residual_and_delayed_upstream_gradient():
    torch.set_num_threads(2)
    for scale, channels, count in [(56, 192, 23233), (112, 96, 10081)]:
        m = SpatialHFSkip(scale)
        assert sum(p.numel() for p in m.parameters()) == count
        d = torch.rand(1, 256, scale, scale)
        h = torch.rand(1, channels, scale, scale)
        assert torch.equal(m(d, h), d)
        optimizer = torch.optim.AdamW(m.parameters(), lr=3e-4)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            m(d, h).square().mean().backward()
            assert m.output.weight.grad.norm() > 0
            assert (m.gate.weight.grad.norm() == 0) == (step == 0)
            optimizer.step()
