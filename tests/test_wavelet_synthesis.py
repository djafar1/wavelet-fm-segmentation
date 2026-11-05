"""Focused CPU contracts; fixtures never stand for pretrained/GPU evidence."""

import gc
import hashlib
import io
import itertools
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F
from torch import nn

from config import load_config
from engine import optimizer_for, scheduler_for
from models import build_segmenter
from models.dwt import haar_dwt, haar_idwt
from models.feature_segmenter import SegDINOFeatureSegmenter
from models.wavelet_synthesis import (
    ARCHITECTURES, BandSeparatedHFEncoder, CommonMix28, HF_PARAMETER_COUNTS,
    WaveletSynthesisSegmenter, WaveletSynthesisLevel, image_band_inputs,
)


ROOT = Path(__file__).resolve().parents[1]


def study_config(architecture, seed=0):
    return load_config(ROOT / "configs" / f"wavelet_synthesis_{architecture}.yaml",
                       overrides={"training": {"seed": seed}})


class SpatialBackboneFixture(nn.Module):
    """Four deterministic distinct grids; explicitly not a pretrained foundation."""
    def __init__(self):
        super().__init__()
        self.out_channels, self.patch_size = [768] * 4, 16
        self.base = nn.Parameter(torch.linspace(-.6, .8, 768 * 3).reshape(768, 3, 1, 1),
                                 requires_grad=False)
        self.adapter = nn.Parameter(torch.zeros_like(self.base))
        self.calls, self.last_input = 0, None

    def forward(self, image):
        self.calls += 1
        self.last_input = image.detach().clone()
        grid = F.conv2d(F.avg_pool2d(image, 16, 16), self.base + self.adapter)
        return tuple(grid * (index + 1) + index / 19 for index in range(4))

    def metadata(self):
        return {"test_fixture": True, "normalization": {
            "mean": [.485, .456, .406], "std": [.229, .224, .225]}}


def digest(module):
    result = hashlib.sha256()
    for name, value in module.state_dict().items():
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


class TestWaveletImageNormalization(unittest.TestCase):
    def test_exhaustive_corner_ranges_orientation_and_independent_inverse(self):
        corners = torch.tensor(list(itertools.product((0., 1.), repeat=4))).reshape(16, 1, 2, 2)
        image = corners.expand(-1, 3, -1, -1)
        signed = image * 2 - 1
        raw = haar_dwt(signed)
        for band in raw:
            self.assertEqual(float(band.min()), -2.)
            self.assertEqual(float(band.max()), 2.)
        low, high = image_band_inputs(image)
        torch.testing.assert_close(low, image.mean(dim=(-2, -1), keepdim=True), atol=0, rtol=0)
        for actual, expected in zip(high, raw[1:]):
            torch.testing.assert_close(actual, expected / 4 + .5, atol=0, rtol=0)
            self.assertGreaterEqual(float(actual.min()), 0)
            self.assertLessEqual(float(actual.max()), 1)
        # H(row) and H(column) conventions are verified against explicit 2x2 patterns.
        patterns = torch.tensor([[[1., -1.], [1., -1.]],
                                 [[1., 1.], [-1., -1.]],
                                 [[1., -1.], [-1., 1.]]])[:, None]
        bands = haar_dwt(patterns)
        torch.testing.assert_close(torch.stack([value[:, 0, 0, 0] for value in bands[1:]]),
                                   2 * torch.eye(3), atol=0, rtol=0)
        reconstructed = haar_idwt(raw)
        torch.testing.assert_close(reconstructed, signed, atol=0, rtol=0)
        # Independent matrix inverse, rather than using the production inverse as its own oracle.
        matrix = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1],
                               [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.float32) / 2
        coefficients = torch.stack(raw, dim=-1).reshape(16, 3, 4)
        reference = (coefficients @ matrix).reshape_as(signed)
        torch.testing.assert_close(reconstructed, reference, atol=0, rtol=0)

    def test_old_ll_equivalence_and_new_hf_affine_change(self):
        image = torch.rand(2, 3, 24, 38, generator=torch.Generator().manual_seed(928))
        old = haar_dwt(image)
        low, high = image_band_inputs(image)
        torch.testing.assert_close(low, F.avg_pool2d(image, 2, 2), atol=2e-7, rtol=1e-6)
        torch.testing.assert_close(low, old[0] / 2, atol=2e-7, rtol=1e-6)
        for actual, previous in zip(high, old[1:]):
            torch.testing.assert_close(actual, .5 + previous / 2, atol=2e-7, rtol=1e-6)
            self.assertFalse(torch.equal(actual, previous))
        constant = torch.full((1, 3, 8, 10), .2)
        _, constant_high = image_band_inputs(constant)
        for value in constant_high:
            torch.testing.assert_close(value, torch.full_like(value, .5), atol=0, rtol=0)

    def test_invalid_coefficients_are_neutral_half_not_zero(self):
        image = torch.rand(1, 3, 10, 14, generator=torch.Generator().manual_seed(612))
        valid = torch.zeros(1, 10, 14, dtype=torch.bool)
        valid[:, 1:9, 3:12] = True
        low, high = image_band_inputs(image, valid)
        changed = torch.where(valid[:, None], image, image * -100 + 18)
        low_changed, high_changed = image_band_inputs(changed, valid)
        torch.testing.assert_close(low, low_changed, atol=0, rtol=0)
        admitted = F.avg_pool2d(valid[:, None].float(), 2, 2) == 1
        for actual, alternative in zip(high, high_changed):
            torch.testing.assert_close(actual, alternative, atol=0, rtol=0)
            ignored = actual.masked_select((~admitted).expand_as(actual))
            torch.testing.assert_close(ignored, torch.full_like(ignored, .5), atol=0, rtol=0)
        low, high = image_band_inputs(image, torch.zeros_like(valid))
        self.assertEqual(int(torch.count_nonzero(low)), 0)
        for value in high:
            torch.testing.assert_close(value, torch.full_like(value, .5), atol=0, rtol=0)


class TestWaveletBandCNN(unittest.TestCase):
    def test_counts_gn_and_true_band_independence(self):
        bands = tuple(torch.rand(1, 3, 224, 224, generator=torch.Generator().manual_seed(70 + i))
                      for i in range(3))
        changed = (bands[0] * .4 + .3, bands[1], bands[2])
        for kind, expected in HF_PARAMETER_COUNTS.items():
            with self.subTest(kind=kind):
                module = BandSeparatedHFEncoder(kind)
                self.assertEqual(sum(p.numel() for p in module.parameters()), expected)
                self.assertTrue(all(p.requires_grad for p in module.parameters()))
                self.assertFalse(any(isinstance(value, nn.modules.batchnorm._BatchNorm)
                                     for value in module.modules()))
                for value in module.modules():
                    if isinstance(value, nn.GroupNorm):
                        self.assertEqual(value.num_groups, 8)
                    if isinstance(value, nn.Conv2d):
                        self.assertIsNone(value.bias)
                if kind == "cnn_c":
                    ids = [{id(p) for p in branch.parameters()} for branch in module.branches]
                    self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
                    self.assertIsNone(module.shared)
                else:
                    self.assertIsNone(module.branches)
                    self.assertIsNotNone(module.shared)
                for training in (False, True):
                    module.train(training)
                    with torch.no_grad():
                        first, second = module(bands), module(changed)
                    self.assertEqual(len({value.data_ptr() for value in first}), 3)
                    self.assertFalse(torch.equal(first[0], second[0]))
                    for index in (1, 2):
                        torch.testing.assert_close(first[index], second[index], atol=0, rtol=0)
                inputs = tuple(value.clone().requires_grad_() for value in bands)
                outputs = module(inputs)
                sum((value * (i + 1)).square().mean() for i, value in enumerate(outputs)).backward()
                for value in inputs:
                    self.assertTrue(bool(torch.isfinite(value.grad).all()))
                    self.assertGreater(float(value.grad.abs().sum()), 0)
                del module
                gc.collect()


class TestWaveletSynthesis(unittest.TestCase):
    def test_operation_order_group_connectivity_and_counts(self):
        expected_counts = {("early", True): 1970177, ("late", True): 5116673,
                           ("early", False): 1773569, ("late", False): 1773569,
                           ("idwt", True): 920833}
        semantic = torch.randn(1, 256, 14, 14)
        bands = tuple(torch.randn_like(semantic) for _ in range(3))
        for (option, has_hf), count in expected_counts.items():
            with self.subTest(option=option, has_hf=has_hf):
                level = WaveletSynthesisLevel(option, has_hf=has_hf)
                self.assertEqual(sum(p.numel() for p in level.parameters()), count)
                self.assertEqual(level.common_mix.spatial_mixer[1].num_groups, 8)
                self.assertEqual(level.common_mix.post_refinement.norm.num_groups, 32)
                self.assertEqual(level.common_mix.post_refinement.gamma.item(), 0)
                trace, hooks = [], []
                for name, module in (("combine", level.combine), ("upsample", level.upsample),
                                     ("spatial", level.common_mix.spatial_mixer),
                                     ("refine", level.common_mix.post_refinement)):
                    if module is not None:
                        hooks.append(module.register_forward_hook(
                            lambda _, args, result, name=name: trace.append(name)))
                with torch.no_grad():
                    result = level(semantic, bands if has_hf else None)
                for hook in hooks:
                    hook.remove()
                self.assertEqual(tuple(result.shape), (1, 256, 28, 28))
                expected = (["spatial", "refine"] if option == "idwt" else
                            ["combine", "upsample", "spatial", "refine"] if option == "early" else
                            ["upsample", "combine", "spatial", "refine"])
                self.assertEqual(trace, expected)
                if option == "idwt":
                    self.assertIsNone(level.upsample)
                    self.assertIsNone(level.combine)
                    self.assertEqual(len(level.coefficient_readouts), 4)
                    self.assertTrue(all(layer.bias is None for layer in level.coefficient_readouts))
                else:
                    self.assertIsNone(level.coefficient_readouts)
                    self.assertIsNotNone(level.upsample.bias)
                    self.assertIsNone(level.combine[0].bias)
                    expected_channels = 1024 if has_hf and option == "late" else 256
                    self.assertEqual(tuple(level.upsample.weight.shape), (expected_channels, 256, 4, 4))
                    self.assertEqual(level.upsample.groups, expected_channels // 256)
                if option == "late" and has_hf:
                    zero = torch.zeros(1, 1024, 3, 4)
                    change = zero.clone()
                    change[:, 256:512] = 1
                    with torch.no_grad():
                        delta = level.upsample(change) - level.upsample(zero)
                    self.assertGreater(float(delta[:, 256:512].abs().sum()), 0)
                    self.assertEqual(int(torch.count_nonzero(delta[:, :256])), 0)
                    self.assertEqual(int(torch.count_nonzero(delta[:, 512:])), 0)
                if not has_hf:
                    with self.assertRaises(ValueError):
                        level(semantic, bands)
                else:
                    # Real autocast permits FP32 GroupNorm features alongside
                    # BF16 token-projection features. Exercise both directions
                    # without manually casting any registered model weights.
                    for semantic_dtype, band_dtype in ((torch.bfloat16, torch.float32),
                                                       (torch.float32, torch.bfloat16)):
                        mixed_semantic = semantic.to(semantic_dtype).detach().requires_grad_()
                        mixed_bands = tuple(value.to(band_dtype).detach().requires_grad_() for value in bands)
                        level.zero_grad(set_to_none=True)
                        with torch.autocast("cpu", dtype=torch.bfloat16):
                            mixed_output = level(mixed_semantic, mixed_bands)
                            mixed_loss = mixed_output.float().square().mean()
                        self.assertEqual(tuple(mixed_output.shape), (1, 256, 28, 28))
                        self.assertTrue(bool(torch.isfinite(mixed_output).all()))
                        mixed_loss.backward()
                        for value in (mixed_semantic, *mixed_bands):
                            self.assertTrue(bool(torch.isfinite(value.grad).all()))
                            self.assertGreater(float(value.grad.abs().sum()), 0)
                    with self.assertRaises(ValueError):
                        level(semantic, tuple(value.long() for value in bands))

    def test_idwt_readouts_receive_independent_signed_gradients_without_remapping(self):
        level = WaveletSynthesisLevel("idwt")
        captured = []
        hook = level.common_mix.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
        sources = tuple(torch.randn(1, 256, 14, 14, requires_grad=True) for _ in range(4))
        result = level(sources[0], sources[1:])
        coefficients = tuple(layer(value) for layer, value in zip(level.coefficient_readouts, sources))
        reference = torch.empty(1, 256, 28, 28)
        ll, lh, hl, hh = coefficients
        reference[..., 0::2, 0::2] = (ll + lh + hl + hh) / 2
        reference[..., 0::2, 1::2] = (ll - lh + hl - hh) / 2
        reference[..., 1::2, 0::2] = (ll + lh - hl - hh) / 2
        reference[..., 1::2, 1::2] = (ll - lh - hl + hh) / 2
        torch.testing.assert_close(captured[0], reference, atol=0, rtol=0)
        result.square().mean().backward()
        for layer, source in zip(level.coefficient_readouts, sources):
            self.assertTrue(bool(torch.isfinite(layer.weight.grad).all()))
            self.assertGreater(float(layer.weight.grad.abs().sum()), 0)
            self.assertGreater(float(source.grad.abs().sum()), 0)
        hook.remove()


class TestWaveletFullModel(unittest.TestCase):
    def test_twelve_routes_shapes_single_encoders_rng_and_disjoint_optimizer(self):
        common_head = common_mix = None
        image = torch.rand(1, 3, 448, 448, generator=torch.Generator().manual_seed(340))
        valid = torch.ones(1, 448, 448, dtype=torch.bool)
        valid[:, :17] = False
        for architecture in ARCHITECTURES:
            with self.subTest(architecture=architecture):
                config = study_config(architecture)
                torch.manual_seed(184)
                backbone = SpatialBackboneFixture()
                previous = torch.get_rng_state().clone()
                model = build_segmenter(config, backbone).eval()
                self.assertIsInstance(model, WaveletSynthesisSegmenter)
                self.assertTrue(torch.equal(torch.get_rng_state(), previous))
                head_hash = digest(model.decoder)
                common_head = head_hash if common_head is None else common_head
                self.assertEqual(head_hash, common_head)
                if model.fusion is not None:
                    mixer_hash = digest(model.fusion[0].common_mix)
                    common_mix = mixer_hash if common_mix is None else common_mix
                    self.assertEqual(mixer_hash, common_mix)
                calls, outputs, hooks = [], [], []
                if model.detail_encoder is not None:
                    encoder = model.detail_encoder
                    modules = [encoder.shared] if encoder.shared is not None else list(encoder.branches)
                    for module in modules:
                        hooks.append(module.register_forward_hook(
                            lambda _, args, result: calls.append(tuple(args[0].shape))))
                if model.fusion is not None:
                    for level in model.fusion:
                        hooks.append(level.register_forward_hook(lambda _, args, result: outputs.append(result)))
                with torch.inference_mode():
                    logits = model(image, valid)
                for hook in hooks:
                    hook.remove()
                self.assertEqual(backbone.calls, 1)
                self.assertEqual(tuple(logits.shape), (1, 1, 448, 448))
                self.assertTrue(bool(torch.isfinite(logits).all()))
                self.assertEqual(model.last_grids["decoder_inputs"], [[256, 28, 28]] * 4)
                low = image * valid[:, None] if architecture == "rgb448" else image_band_inputs(image, valid)[0]
                torch.testing.assert_close(backbone.last_input, (low - model.image_mean) / model.image_std,
                                           atol=0, rtol=0)
                if architecture.startswith(("rgb", "ll")):
                    self.assertEqual(calls, [])
                    self.assertIsNone(model.detail_encoder)
                    self.assertEqual(model.component_parameter_counts()["hf_encoder"]["total"], 0)
                else:
                    self.assertEqual(calls, [(1, 3, 224, 224)] * 3)
                    self.assertEqual(model.last_grids["detail_native"], [[256, 14, 14]] * 3)
                self.assertIsNone(model.detail_readout)
                if model.fusion is not None:
                    self.assertEqual(len({value.data_ptr() for value in outputs}), 4)
                    self.assertEqual(len({id(level) for level in model.fusion}), 4)
                optimizer = optimizer_for(model, config)
                parameters = [value for group in optimizer.param_groups for value in group["params"]]
                self.assertEqual(len(parameters), len({id(p) for p in parameters}))
                self.assertEqual({id(p) for p in parameters}, {id(p) for p in model.parameters() if p.requires_grad})
                counts = model.component_parameter_counts()
                self.assertEqual(counts["total"]["total"], sum(p.numel() for p in model.parameters()))
                self.assertEqual(counts["total"]["trainable"], sum(p.numel() for p in parameters))
                if architecture == "rgb448":
                    old_config = load_config(ROOT / "configs" / "segdino_v2.yaml", overrides={
                        "method": "baseline", "synthesis_family": "none", "backbone_size": [448, 448],
                        "detail_execution": "full", "detail_size": None})
                    old = SegDINOFeatureSegmenter(old_config, SpatialBackboneFixture()).eval()
                    self.assertEqual(digest(old), digest(model))
                    with torch.inference_mode():
                        torch.testing.assert_close(old(image, valid), logits, atol=0, rtol=0)
                    del old
                del model, optimizer, parameters, outputs, backbone
                gc.collect()

    def test_strict_state_roundtrip_and_deterministic_optimizer_resume(self):
        # Real new band/synthesis/head modules with a labelled cheap backbone wiring fixture.
        config = study_config("b_cnn_a_idwt")
        model = build_segmenter(config, SpatialBackboneFixture()).train()
        optimizer = optimizer_for(model, config)
        scheduler = scheduler_for(optimizer, config)
        image = torch.rand(1, 3, 448, 448, generator=torch.Generator().manual_seed(97))
        target = (image[:, :1] > .5).float()
        base = {name: value.detach().clone() for name, value in model.backbone.named_parameters()
                if not value.requires_grad}

        def update(network, optim, schedule):
            optim.zero_grad(set_to_none=True)
            logits = network(image)
            probability = logits.sigmoid()
            loss = F.binary_cross_entropy_with_logits(logits, target) + 1 - (
                2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
            self.assertTrue(bool(torch.isfinite(loss)))
            loss.backward()
            for value in network.parameters():
                if value.requires_grad:
                    self.assertIsNotNone(value.grad)
                    self.assertTrue(bool(torch.isfinite(value.grad).all()))
            optim.step()
            schedule.step()

        update(model, optimizer, scheduler)
        stream = io.BytesIO()
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), rng=torch.get_rng_state()), stream)
        update(model, optimizer, scheduler)
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)
        resumed = build_segmenter(config, SpatialBackboneFixture()).train()
        resumed.load_state_dict(saved["model"], strict=True)
        resumed_optimizer = optimizer_for(resumed, config)
        resumed_scheduler = scheduler_for(resumed_optimizer, config)
        # Match engine.train: construct both objects before restoring either state.
        # LambdaLR's constructor otherwise resets the already-restored learning rate.
        resumed_optimizer.load_state_dict(saved["optimizer"])
        resumed_scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        update(resumed, resumed_optimizer, resumed_scheduler)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, resumed.state_dict()[name], atol=0, rtol=0)
        self.assertEqual(scheduler.state_dict(), resumed_scheduler.state_dict())
        for name, value in model.backbone.named_parameters():
            if not value.requires_grad:
                self.assertIsNone(value.grad)
                torch.testing.assert_close(value, base[name], atol=0, rtol=0)
        for key, fields in optimizer.state_dict()["state"].items():
            for name, value in fields.items():
                torch.testing.assert_close(value, resumed_optimizer.state_dict()["state"][key][name], atol=0, rtol=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
