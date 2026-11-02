"""CPU wiring fixtures are explicitly not genuine-checkpoint/GPU evidence."""

import gc
import hashlib
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from config import read_yaml
from models.feature_segmenter import SegDINOFeatureSegmenter
from models.feature_synthesis import FAMILIES


ARMS = [("baseline", "none")]
ARMS += [(method, family) for family in FAMILIES for method in ("ll_only", "wavelet")]
ARMS += [("rgb_detail", "pixelshuffle")]


class SpatialBackboneFixture(nn.Module):
    """Cheap deterministic four-level shape fixture, never a production model."""

    def __init__(self):
        super().__init__()
        self.out_channels = [768] * 4
        self.patch_size = 16
        self.base = nn.Parameter(torch.linspace(-0.7, 0.9, 768 * 3)
                                 .reshape(768, 3, 1, 1), requires_grad=False)
        self.adapter = nn.Parameter(torch.zeros_like(self.base))
        self.calls = 0
        self.last_input = None

    def forward(self, image):
        self.calls += 1
        self.last_input = image.detach().clone()
        grid = F.conv2d(F.avg_pool2d(image, 16, 16), self.base + self.adapter)
        return tuple(grid * (1 + level / 4) + level / 100 for level in range(4))

    def metadata(self):
        return {"test_fixture": True,
                "normalization": {"mean": [0.485, 0.456, 0.406],
                                  "std": [0.229, 0.224, 0.225]}}


def feature_config(method, family, seed=0):
    config = read_yaml(Path(__file__).resolve().parents[1] / "configs" / "base.yaml")
    config.update(head="segdino_v2", method=method, synthesis_family=family,
                  image_channels=3, adapter="lora", decoder_dim=256,
                  backbone_size=[448, 448] if method == "baseline" else [224, 224])
    if method in {"wavelet", "rgb_detail"}:
        config.update(detail_level=3, detail_execution="prefix",
                      detail_size=[224, 224] if method == "wavelet" else [448, 448])
    config["training"]["seed"] = seed
    return config


def digest(module):
    result = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        result.update(name.encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def test_arm_independent_fresh_common_head_and_isolated_global_rng():
    torch.manual_seed(919)
    reference = None
    for method, family in ARMS:
        backbone = SpatialBackboneFixture()
        before = torch.get_rng_state().clone()
        model = SegDINOFeatureSegmenter(feature_config(method, family, seed=2), backbone)
        assert torch.equal(torch.get_rng_state(), before)
        current = digest(model.decoder)
        reference = current if reference is None else reference
        assert current == reference, (method, family)
        if model.fusion is not None:
            assert len({digest(level) for level in model.fusion}) == 4
        del model
    model = SegDINOFeatureSegmenter(feature_config("baseline", "none", seed=1),
                                   SpatialBackboneFixture())
    assert digest(model.decoder) != reference


@pytest.mark.parametrize("method,family", ARMS)
def test_ten_routes_common_actual_head_geometry_and_one_encoder_call(method, family):
    model = SegDINOFeatureSegmenter(feature_config(method, family), SpatialBackboneFixture()).eval()
    detail_calls = []
    hook = (model.detail_encoder.register_forward_hook(
        lambda module, inputs, output: detail_calls.append(tuple(inputs[0].shape)))
        if model.detail_encoder is not None else None)
    image = torch.rand(1, 3, 448, 448, generator=torch.Generator().manual_seed(612))
    valid = torch.ones(1, 448, 448, dtype=torch.bool)
    valid[:, :32] = False
    with torch.inference_mode():
        output = model(image, valid)
    if hook is not None:
        hook.remove()
    assert output.shape == (1, 1, 448, 448) and torch.isfinite(output).all()
    assert model.backbone.calls == 1
    assert model.last_grids["decoder_inputs"] == [[256, 28, 28]] * 4
    assert model.last_grids["decoder"]["branch_grids"] == [
        (224, 224), (112, 112), (56, 56), (28, 28)]
    assert model.last_grids["decoder"]["learned_grid"] == (224, 224)
    assert model.decoder.decoder_channels == 256 and model.decoder.num_classes == 1
    assert model.decoder.use_group_norm
    assert model.parameter_counts()["total"]["total"] == sum(
        parameter.numel() for parameter in model.parameters())
    if method == "baseline":
        assert model.last_grids["foundation"] == [[768, 28, 28]] * 4
        assert model.fusion is None and not detail_calls
    else:
        assert model.last_grids["foundation"] == [[768, 14, 14]] * 4
        assert len(model.fusion) == 4
        if method == "ll_only":
            assert model.detail_encoder is None and not detail_calls
        else:
            expected = (1, 9, 224, 224) if method == "wavelet" else (1, 3, 448, 448)
            assert detail_calls == [expected]
            assert model.last_grids["detail_aligned"] == [256, 14, 14]
            assert model.last_grids["detail_native"] == (
                [256, 14, 14] if method == "wavelet" else [256, 28, 28])
            assert not any(name.split(".")[-1] in {"layer4", "avgpool", "fc"}
                           for name, _ in model.detail_encoder.named_modules())
    del model
    gc.collect()


def test_ll_ignores_unused_observed_bands_and_ll_image_matches_rgb_average(monkeypatch):
    import models.feature_segmenter as module

    model = SegDINOFeatureSegmenter(feature_config("ll_only", "idwt"),
                                   SpatialBackboneFixture()).eval()
    image = torch.rand(1, 3, 448, 448, generator=torch.Generator().manual_seed(98))
    original_dwt = module.haar_dwt
    first_groups = original_dwt(image)

    def changed_detail(value):
        ll, *high = original_dwt(value)
        return (ll, *(band * -90 + 11 for band in high))

    with torch.inference_mode():
        first = model(image)
        expected_input = (F.avg_pool2d(image, 2, 2) - model.image_mean) / model.image_std
        torch.testing.assert_close(model.backbone.last_input, expected_input, atol=1e-6, rtol=1e-6)
        monkeypatch.setattr(module, "haar_dwt", changed_detail)
        second = model(image)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    torch.testing.assert_close(first_groups[0] / 2, F.avg_pool2d(image, 2, 2),
                               atol=1e-7, rtol=0)


def test_observed_wavelet_graph_differentiates_every_signed_band(monkeypatch):
    import models.feature_segmenter as module

    model = SegDINOFeatureSegmenter(feature_config("wavelet", "idwt"),
                                   SpatialBackboneFixture()).eval()
    # Keep the actual ResNet prefix, readouts, inverse and TPA/SAD head. This
    # checks graph wiring only; it neither loads a pretrained model nor fits data.
    bands = tuple(torch.randn(1, 3, 224, 224,
                              generator=torch.Generator().manual_seed(100 + index),
                              requires_grad=True) for index in range(4))
    monkeypatch.setattr(module, "haar_dwt", lambda image: bands)
    image = torch.zeros(1, 3, 448, 448)
    output = model(image)
    output[..., 151:173, 131:161].square().mean().backward()
    for band in bands:
        assert band.grad is not None and torch.isfinite(band.grad).all()
        assert band.grad.abs().sum() > 0
    assert model.detail_encoder.encoder.conv1.weight.grad.abs().sum() > 0
    assert model.backbone.adapter.grad.abs().sum() > 0
    assert model.backbone.base.grad is None


def test_outside_working_canvas_cannot_leak_through_ignored_padding():
    model = SegDINOFeatureSegmenter(feature_config("wavelet", "attention_pixelshuffle"),
                                   SpatialBackboneFixture()).eval()
    image = torch.rand(1, 3, 448, 448, generator=torch.Generator().manual_seed(701))
    valid = torch.zeros(1, 448, 448, dtype=torch.bool)
    valid[:, 64:384, 96:352] = True
    changed = torch.where(valid[:, None], image, image * -100 + 56)
    with torch.inference_mode():
        first = model(image, valid)
        second = model(changed, valid)
        all_invalid = model(image, torch.zeros_like(valid))
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    assert torch.isfinite(all_invalid).all()
