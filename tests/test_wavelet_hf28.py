"""CPU contracts for native observed HF28; fixtures are not GPU/weight evidence."""

from copy import deepcopy
import gc
import io
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F
from torch import nn

from config import (WAVELET_SYNTHESIS_ARCHITECTURES, WAVELET_HF28_ARCHITECTURES,
                    experiment_settings, load_config, validate_config)
from engine import optimizer_for, read_checkpoint, scheduler_for
from models import build_segmenter
from models.wavelet_synthesis import (BandSeparatedHFEncoder, WaveletSynthesisSegmenter,
                               ResidualBandCNN, UltralightBandCNN,
                               image_band_inputs as image_band_inputs14)
from models.wavelet_hf28 import (ARCHITECTURES, BandSeparatedHF28Encoder,
                                Direct28SynthesisLevel, WaveletHF28Segmenter,
                                ResidualBandCNN28, UltralightBandCNN28,
                                image_band_inputs)


ROOT = Path(__file__).resolve().parents[1]


def hf28_config(architecture="cnn_a28_option_a_direct"):
    return load_config(ROOT / "configs" / f"wavelet_hf28_{architecture}.yaml")


def reference_config(letter="a", option="early"):
    return load_config(ROOT / "configs" / f"wavelet_synthesis_a_cnn_{letter}_{option}.yaml")


class SpatialBackboneFixture(nn.Module):
    """Four distinct differentiable spatial levels; no pretrained representation."""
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
        return {"test_fixture": True, "checkpoint": {"test_fixture": True},
                "normalization": {"mean": [.485, .456, .406], "std": [.229, .224, .225]}}


class HF28Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_three_exact_configs_preserve_common_recipe_and_identity(self):
        self.assertEqual(ARCHITECTURES, WAVELET_HF28_ARCHITECTURES)
        for letter, architecture in zip("abc", ARCHITECTURES):
            config = hf28_config(architecture)
            old = reference_config(letter)
            mapped = deepcopy(config)
            mapped.update(study_version="wavelet_synthesis_v1", architecture_id=f"a_cnn_{letter}_early",
                          detail_encoder=f"cnn_{letter}", hf_readout="separate", reduction_stage="early")
            self.assertEqual(mapped, old)
            self.assertNotEqual(experiment_settings(config), experiment_settings(old))
            self.assertEqual(config["training"]["seed"], 0)
            self.assertEqual(config["training"]["epochs"], 200)
            self.assertEqual(config["training"]["batch_size"], 8)

    def test_no_extra_seed_route_normalization_or_recipe_is_admitted(self):
        config = hf28_config()
        for key, value in (("study_version", "wavelet_synthesis_v1"),
                           ("architecture_id", "a_cnn_a_early"),
                           ("architecture_id", "cnn_a28_option_b_idwt"),
                           ("detail_encoder", "cnn_a"), ("hf_readout", "shared"),
                           ("reduction_stage", "early"), ("method", "ll_only"),
                           ("normalization_policy", "legacy")):
            changed = deepcopy(config)
            changed[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_config(changed)
        for key, value in (("seed", 1), ("seed", False), ("epochs", 199),
                           ("precision", "fp32"), ("batch_size", 4), ("lr", .001)):
            changed = deepcopy(config)
            changed["training"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_config(changed)
        # Neither historical constructor nor its validator acquires HF28 semantics.
        with self.assertRaises(ValueError):
            WaveletSynthesisSegmenter(config, SpatialBackboneFixture())
        with self.assertRaises(ValueError):
            WaveletHF28Segmenter(reference_config(), SpatialBackboneFixture())
        for architecture in WAVELET_SYNTHESIS_ARCHITECTURES:
            self.assertEqual(load_config(ROOT / "configs" / f"wavelet_synthesis_{architecture}.yaml")
                             ["study_version"], "wavelet_synthesis_v1")

    def test_cnn_layers_weights_counts_identical_only_last_stride_changes(self):
        for old_type, new_type, stages, expected in (
                (UltralightBandCNN, UltralightBandCNN28, "blocks", 47104),
                (ResidualBandCNN, ResidualBandCNN28, "downsamplers", 482128)):
            old, new = old_type(), new_type()
            new.load_state_dict(old.state_dict(), strict=True)
            self.assertEqual(sum(p.numel() for p in new.parameters()), expected)
            self.assertEqual(set(old.state_dict()), set(new.state_dict()))
            for name, value in old.state_dict().items():
                torch.testing.assert_close(value, new.state_dict()[name], atol=0, rtol=0)
            old_modules, new_modules = dict(old.named_modules()), dict(new.named_modules())
            changed = []
            for name, module in old_modules.items():
                other = new_modules[name]
                if name:
                    self.assertIs(type(module), type(other))
                if isinstance(module, nn.Conv2d):
                    self.assertEqual((module.kernel_size, module.padding, module.groups,
                                      module.in_channels, module.out_channels),
                                     (other.kernel_size, other.padding, other.groups,
                                      other.in_channels, other.out_channels))
                    if module.stride != other.stride:
                        changed.append(name)
                        self.assertEqual((module.stride, other.stride), ((2, 2), (1, 1)))
            self.assertEqual(changed, [f"{stages}.3.0"])
            grids, hooks = [], []
            for block in getattr(new, stages):
                hooks.append(block.register_forward_hook(
                    lambda _, args, result: grids.append(tuple(result.shape[-2:]))))
            with torch.inference_mode():
                image = torch.rand(1, 3, 224, 224)
                self.assertEqual(tuple(old(image).shape), (1, 256, 14, 14))
                self.assertEqual(tuple(new(image).shape), (1, 256, 28, 28))
            for hook in hooks:
                hook.remove()
            self.assertEqual(grids, [(112, 112), (56, 56), (28, 28), (28, 28)])

    def test_real_band_independence_sharing_and_each_input_gradient(self):
        for kind, count in (("cnn_a", 47104), ("cnn_b", 482128), ("cnn_c", 1446384)):
            encoder = BandSeparatedHF28Encoder(kind).eval()
            self.assertEqual(sum(p.numel() for p in encoder.parameters()), count)
            bands = tuple(torch.rand(1, 3, 224, 224, requires_grad=True) for _ in range(3))
            calls, hooks = [], []
            modules = [encoder.shared] if encoder.shared is not None else list(encoder.branches)
            for module in modules:
                hooks.append(module.register_forward_pre_hook(lambda _, args: calls.append(args[0])))
            outputs = encoder(bands)
            for hook in hooks:
                hook.remove()
            self.assertEqual([id(value) for value in calls], [id(value) for value in bands])
            self.assertEqual(len({value.data_ptr() for value in outputs}), 3)
            self.assertTrue(all(tuple(value.shape) == (1, 256, 28, 28) for value in outputs))
            sum(value.square().mean() for value in outputs).backward()
            for band in bands:
                self.assertTrue(bool(torch.isfinite(band.grad).all()))
                self.assertGreater(float(band.grad.abs().sum()), 0)
            with torch.inference_mode():
                changed = encoder((bands[0].detach() + .1, bands[1].detach(), bands[2].detach()))
            for index in (1, 2):
                torch.testing.assert_close(changed[index], outputs[index], atol=0, rtol=0)
            if kind == "cnn_c":
                identities = [{id(p) for p in branch.parameters()} for branch in encoder.branches]
                self.assertFalse(identities[0] & identities[1] | identities[0] & identities[2]
                                 | identities[1] & identities[2])
            else:
                self.assertIsNone(encoder.branches)
                self.assertTrue(encoder.metadata()["weight_sharing"])
            del encoder, outputs, changed, bands
            gc.collect()

    def test_normalization_is_exact_existing_function_with_neutral_invalid_hf(self):
        self.assertIs(image_band_inputs, image_band_inputs14)
        image = torch.rand(1, 3, 448, 448)
        valid = torch.ones(1, 448, 448, dtype=torch.bool)
        valid[:, :17] = False
        low, high = image_band_inputs(image, valid)
        expected_low, expected_high = image_band_inputs14(image, valid)
        torch.testing.assert_close(low, expected_low, atol=0, rtol=0)
        incomplete = F.avg_pool2d(valid[:, None].float(), 2, 2) != 1
        for actual, expected in zip(high, expected_high):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertTrue(bool((actual.masked_select(incomplete.expand_as(actual)) == .5).all()))
            self.assertGreaterEqual(float(actual.min()), 0)
            self.assertLessEqual(float(actual.max()), 1)

    def test_direct28_exact_order_only_ll_upsampling_and_signed_gradients(self):
        level = Direct28SynthesisLevel()
        self.assertEqual(sum(p.numel() for p in level.parameters()), 1970177)
        self.assertEqual(tuple(level.upsample.weight.shape), (256, 256, 4, 4))
        self.assertEqual(level.upsample.groups, 1)
        self.assertIsNone(level.coefficient_readouts)
        self.assertIsNone(level.combine[0].bias)
        self.assertEqual(level.combine[1].num_groups, 8)
        self.assertEqual(level.common_mix.post_refinement.norm.num_groups, 32)
        semantic = torch.randn(1, 256, 14, 14, requires_grad=True)
        bands = tuple(torch.randn(1, 256, 28, 28, requires_grad=True) for _ in range(3))
        trace, wide, low = [], [], []
        def capture_low(_, args, result):
            trace.append("LL_transpose")
            self.assertIs(args[0], semantic)
            low.append(result)
        def capture_wide(_, args):
            trace.append("concat_reduce")
            wide.append(args[0])
        hooks = [level.upsample.register_forward_hook(capture_low),
                 level.combine.register_forward_pre_hook(capture_wide),
                 level.common_mix.register_forward_pre_hook(lambda _, args: trace.append("CommonMix28"))]
        result = level(semantic, bands)
        for hook in hooks:
            hook.remove()
        self.assertEqual(trace, ["LL_transpose", "concat_reduce", "CommonMix28"])
        torch.testing.assert_close(wide[0][:, :256], low[0], atol=0, rtol=0)
        for index, band in enumerate(bands, 1):
            torch.testing.assert_close(wide[0][:, index * 256:(index + 1) * 256], band, atol=0, rtol=0)
        result.square().mean().backward()
        for value in (semantic, *bands):
            self.assertTrue(bool(torch.isfinite(value.grad).all()))
            self.assertGreater(float(value.grad.abs().sum()), 0)
        with self.assertRaises(ValueError):
            level(semantic, tuple(value[..., ::2, ::2] for value in bands))
        with self.assertRaises(ValueError):
            level(semantic, tuple(value.long() for value in bands))
        for semantic_dtype, band_dtype in ((torch.bfloat16, torch.float32),
                                           (torch.float32, torch.bfloat16)):
            with torch.autocast("cpu", dtype=torch.bfloat16), torch.no_grad():
                mixed = level(semantic.to(semantic_dtype), tuple(value.to(band_dtype) for value in bands))
            self.assertEqual(tuple(mixed.shape), (1, 256, 28, 28))
            self.assertTrue(bool(torch.isfinite(mixed).all()))

    def test_all_three_full_models_four_real_levels_one_shared_hf_application(self):
        image = torch.rand(1, 3, 448, 448)
        valid = torch.ones(1, 448, 448, dtype=torch.bool)
        valid[:, :17] = False
        for architecture in ARCHITECTURES:
            config = hf28_config(architecture)
            backbone = SpatialBackboneFixture()
            before = torch.get_rng_state().clone()
            model = build_segmenter(config, backbone).eval()
            self.assertIsInstance(model, WaveletHF28Segmenter)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            inputs, outputs, hooks = [], [], []
            for level in model.fusion:
                hooks.append(level.register_forward_pre_hook(lambda _, args: inputs.append(args)))
                hooks.append(level.register_forward_hook(lambda _, args, result: outputs.append(result)))
            with torch.inference_mode():
                logits = model(image, valid)
            for hook in hooks:
                hook.remove()
            self.assertEqual(backbone.calls, 1)
            self.assertEqual(tuple(logits.shape), (1, 1, 448, 448))
            self.assertEqual(model.last_grids["foundation"], [[768, 14, 14]] * 4)
            self.assertEqual(model.last_grids["detail_native"], [[256, 28, 28]] * 3)
            self.assertEqual(model.last_grids["decoder_inputs"], [[256, 28, 28]] * 4)
            self.assertEqual(len({value.data_ptr() for value in outputs}), 4)
            self.assertEqual(len({id(args[0]) for args in inputs}), 4)
            for band_index in range(3):
                self.assertEqual(len({id(args[1][band_index]) for args in inputs}), 1)
            low = image_band_inputs(image, valid)[0]
            torch.testing.assert_close(backbone.last_input, (low - model.image_mean) / model.image_std,
                                       atol=0, rtol=0)
            metadata = model.metadata()
            self.assertEqual(metadata["study_version"], "wavelet_hf28_v1")
            self.assertEqual(metadata["normalization_policy"], "canonical_allbands01_v1")
            self.assertEqual(metadata["hf_feature_grid"], [28, 28])
            self.assertEqual(metadata["detail"]["stage_strides"], [2, 2, 2, 1])
            counts = model.component_parameter_counts()
            self.assertEqual(counts["total"]["total"], sum(p.numel() for p in model.parameters()))
            self.assertEqual(counts["transposed_convolutions"]["trainable"], 4 * 1048832)
            self.assertEqual(counts["channel_mixers"]["trainable"], 4 * 262656)
            self.assertEqual(counts["coefficient_readouts"]["total"], 0)
            optimizer = optimizer_for(model, config)
            registered = [p for group in optimizer.param_groups for p in group["params"]]
            self.assertEqual(len(registered), len({id(p) for p in registered}))
            self.assertEqual({id(p) for p in registered}, {id(p) for p in model.parameters() if p.requires_grad})
            del model, optimizer, backbone, registered, inputs, outputs
            gc.collect()

    def test_unchanged_head_rng_copied_weights_and_historical_forward_grid(self):
        for letter, architecture in zip("abc", ARCHITECTURES):
            old = WaveletSynthesisSegmenter(reference_config(letter), SpatialBackboneFixture()).eval()
            new = WaveletHF28Segmenter(hf28_config(architecture), SpatialBackboneFixture()).eval()
            for component in ("decoder", "detail_encoder", "fusion"):
                old_state = getattr(old, component).state_dict()
                new_state = getattr(new, component).state_dict()
                self.assertEqual(set(old_state), set(new_state))
                for name, value in old_state.items():
                    torch.testing.assert_close(value, new_state[name], atol=0, rtol=0)
            with torch.inference_mode():
                old(torch.rand(1, 3, 448, 448))
            self.assertEqual(old.last_grids["detail_native"], [[256, 14, 14]] * 3)
            self.assertEqual(old.metadata()["study_version"], "wavelet_synthesis_v1")
            del old, new
            gc.collect()

    def test_checkpoint_config_and_metadata_reject_shape_compatible_old_topology(self):
        config = hf28_config()
        model = WaveletHF28Segmenter(config, SpatialBackboneFixture())
        state = {"format_version": 3, "config": config, "model": model.state_dict(),
                 "model_metadata": model.metadata()}
        self.assertIs(read_checkpoint(None, model, config, state=state), state)
        for key, replacement in (("study_version", "wavelet_synthesis_v1"),
                                 ("architecture_id", "a_cnn_a_early"),
                                 ("normalization_policy", "legacy")):
            changed = dict(state, model_metadata=deepcopy(state["model_metadata"]))
            changed["model_metadata"][key] = replacement
            with self.subTest(key=key), self.assertRaises(ValueError):
                read_checkpoint(None, model, config, state=changed)
        changed = dict(state, config=reference_config())
        with self.assertRaises(ValueError):
            read_checkpoint(None, model, config, state=changed)
        old_model = WaveletSynthesisSegmenter(reference_config(), SpatialBackboneFixture())
        # Config is optional in the public API: reject the reciprocal topology
        # mismatch before a shape-compatible old Early14 state can be loaded.
        with self.assertRaises(ValueError):
            read_checkpoint(None, old_model, state=state)
        # New constructor rejects other seeds even if a caller bypasses config validation.
        changed_config = deepcopy(config)
        changed_config["training"]["seed"] = 1
        with self.assertRaises(ValueError):
            WaveletHF28Segmenter(changed_config, SpatialBackboneFixture())

    def test_strict_state_optimizer_scheduler_rng_resume_and_frozen_base(self):
        config = hf28_config()
        model = WaveletHF28Segmenter(config, SpatialBackboneFixture()).train()
        optimizer = optimizer_for(model, config)
        scheduler = scheduler_for(optimizer, config)
        image = torch.rand(1, 3, 448, 448, generator=torch.Generator().manual_seed(73))
        target = (image[:, :1] > .5).float()
        base = model.backbone.base.detach().clone()
        def update(network, optim, schedule):
            optim.zero_grad(set_to_none=True)
            logits = network(image)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            self.assertTrue(bool(torch.isfinite(loss)))
            loss.backward()
            for name, value in network.named_parameters():
                if value.requires_grad:
                    self.assertIsNotNone(value.grad, name)
                    self.assertTrue(bool(torch.isfinite(value.grad).all()), name)
            self.assertGreater(float(network.backbone.adapter.grad.abs().sum()), 0)
            optim.step()
            schedule.step()
        update(model, optimizer, scheduler)
        stream = io.BytesIO()
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), metadata=model.metadata(),
                        rng=torch.get_rng_state()), stream)
        update(model, optimizer, scheduler)
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)
        resumed = WaveletHF28Segmenter(config, SpatialBackboneFixture()).train()
        read_checkpoint(None, resumed, config, state=dict(format_version=3, config=config,
                        model=saved["model"], model_metadata=saved["metadata"]))
        resumed_optimizer = optimizer_for(resumed, config)
        resumed_scheduler = scheduler_for(resumed_optimizer, config)
        resumed_optimizer.load_state_dict(saved["optimizer"])
        resumed_scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        update(resumed, resumed_optimizer, resumed_scheduler)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, resumed.state_dict()[name], atol=0, rtol=0)
        self.assertEqual(scheduler.state_dict(), resumed_scheduler.state_dict())
        for key, fields in optimizer.state_dict()["state"].items():
            for name, value in fields.items():
                torch.testing.assert_close(value, resumed_optimizer.state_dict()["state"][key][name],
                                           atol=0, rtol=0)
        self.assertIsNone(model.backbone.base.grad)
        torch.testing.assert_close(model.backbone.base, base, atol=0, rtol=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
