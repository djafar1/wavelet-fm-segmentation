"""Focused A--E CPU contracts; fixtures are not pretrained/GPU evidence."""

import gc
import hashlib
import os
from pathlib import Path
import types
import zipfile

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from config import load_config
from engine import optimizer_for
from models.backbone import Backbone
from models.feature_segmenter import SegDINOFeatureSegmenter, initialization_stream
from models.feature_synthesis import PerLevelFeatureSynthesis


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = [
    ("A", "direct", "early"),
    ("B", "shared", "early"),
    ("C", "direct", "late_grouped"),
    ("D", "shared", "late_grouped"),
    ("E", "separate", "late_grouped"),
]


def amendment_config(readout, stage, seed=0):
    return load_config(ROOT / "configs/segdino_v2.yaml", overrides={
        "synthesis_family": "transpose", "hf_readout": readout,
        "reduction_stage": stage, "training": {"seed": seed},
    })


class SpatialBackboneFixture(nn.Module):
    """Deterministic four-map wiring fixture, never a production encoder."""

    def __init__(self):
        super().__init__()
        self.out_channels, self.patch_size = [768] * 4, 16
        self.base = nn.Parameter(torch.linspace(-.7, .9, 768 * 3).reshape(768, 3, 1, 1),
                                 requires_grad=False)
        self.adapter = nn.Parameter(torch.zeros_like(self.base))
        self.calls = 0

    def forward(self, image):
        self.calls += 1
        grid = F.conv2d(F.avg_pool2d(image, 16, 16), self.base + self.adapter)
        return tuple(grid * (1 + index / 4) + index / 100 for index in range(4))

    def metadata(self):
        return {"test_fixture": True, "normalization": {
            "mean": [.485, .456, .406], "std": [.229, .224, .225]}}


def digest(module):
    value = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        value.update(name.encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


@pytest.mark.parametrize("name,readout,stage", VARIANTS)
def test_native_width_group_connectivity_and_reduction_order(name, readout, stage):
    module = PerLevelFeatureSynthesis("transpose", 256, hf_readout=readout,
                                      reduction_stage=stage).eval()
    semantic = torch.randn(1, 256, 14, 14)
    high = torch.randn_like(semantic)
    projected = torch.randn(1, 768, 14, 14) if readout == "shared" else None
    trace = []
    hooks = []
    for label, layer in [("mixer", module.combine[0]), ("norm", module.combine[1]),
                         ("activation", module.combine[2]), ("upsample", module.upsample),
                         ("post", module.post_refinement)]:
        hooks.append(layer.register_forward_hook(
            lambda layer, args, result, label=label: trace.append(
                (label, tuple(args[0].shape), tuple(result.shape)))))
    with torch.inference_mode():
        output = module(semantic, high, projected_detail=projected)
    for hook in hooks:
        hook.remove()
    assert output.shape == (1, 256, 28, 28) and torch.isfinite(output).all()
    width = 512 if readout == "direct" else 1024
    early = stage == "early"
    assert [x[0] for x in trace] == (["mixer", "norm", "activation", "upsample", "post"]
                                     if early else ["upsample", "mixer", "norm", "activation", "post"])
    assert module.combine[0].weight.shape == (256, width, 1, 1)
    assert module.combine[0].bias is None
    norm = module.combine[1]
    assert isinstance(norm, nn.GroupNorm) and norm.num_groups == 32
    assert norm.num_channels == 256 and norm.affine and norm.eps == 1e-5
    up = module.upsample
    groups, up_width = (1, 256) if early else (width // 256, width)
    assert isinstance(up, nn.ConvTranspose2d)
    assert (up.in_channels, up.out_channels, up.groups) == (up_width, up_width, groups)
    assert up.weight.shape == (up_width, 256, 4, 4)
    assert up.bias.shape == (up_width,)
    assert up.kernel_size == (4, 4) and up.stride == (2, 2) and up.padding == (1, 1)
    assert up.output_padding == (0, 0) and up.dilation == (1, 1)
    up_trace = next(x for x in trace if x[0] == "upsample")
    assert up_trace[1] == (1, up_width, 14, 14)
    assert up_trace[2] == (1, up_width, 28, 28)
    mixer_trace = next(x for x in trace if x[0] == "mixer")
    assert mixer_trace[1] == (1, width, 14 if early else 28, 14 if early else 28)
    assert module.post_refinement.gamma.item() == 0
    if readout == "separate":
        assert module.detail_readout.weight.shape == (768, 256, 1, 1)
        assert module.detail_readout.bias.shape == (768,)
    else:
        assert module.detail_readout is None
        assert not any("detail_readout" in key for key in module.state_dict())
    if not early:
        base = torch.zeros(1, up_width, 2, 3)
        changed = base.clone()
        changed[:, :256] = 1
        with torch.inference_mode():
            delta = up(changed) - up(base)
        assert delta[:, :256].abs().sum() > 0
        assert torch.count_nonzero(delta[:, 256:]) == 0
        assert not torch.equal(up.weight[:256], up.weight[256:512])


@pytest.mark.parametrize("stage", ["early", "late_grouped"])
def test_shared_projector_gradients_are_sum_of_four_real_branches(stage):
    torch.manual_seed(481)
    high = torch.randn(2, 8, 3, 5, requires_grad=True)
    projector = nn.Conv2d(8, 24, 1)
    levels = nn.ModuleList(PerLevelFeatureSynthesis(
        "transpose", 8, hf_readout="shared", reduction_stage=stage) for _ in range(4))
    calls = []
    hook = projector.register_forward_hook(lambda module, args, result: calls.append(result))
    shared = projector(high)
    losses = []
    for index, level in enumerate(levels):
        semantic = torch.randn_like(high) * (index + 1)
        output = level(semantic, high, projected_detail=shared)
        losses.append((output * (index + 1)).square().mean())
    assert calls == [shared] and shared.grad_fn is not None
    branch_gradients = [torch.autograd.grad(loss, tuple(projector.parameters()), retain_graph=True)
                        for loss in losses]
    combined = torch.autograd.grad(sum(losses), tuple(projector.parameters()), retain_graph=True)
    for slot, actual in enumerate(combined):
        expected = sum(value[slot] for value in branch_gradients)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        assert all(value[slot].abs().sum() > 0 for value in branch_gradients)
    high_gradient, = torch.autograd.grad(sum(losses), (high,))
    assert high_gradient.abs().sum() > 0 and torch.isfinite(high_gradient).all()
    hook.remove()


@pytest.mark.parametrize("name,readout,stage", VARIANTS)
def test_five_full_heads_one_backbone_one_hf_and_distinct_maps(name, readout, stage):
    config = amendment_config(readout, stage)
    model = SegDINOFeatureSegmenter(config, SpatialBackboneFixture()).eval()
    high_calls, outputs, projected_inputs, backbone_outputs = [], [], [], []
    hooks = [model.detail_encoder.register_forward_hook(
        lambda module, args, result: high_calls.append(tuple(args[0].shape))),
        model.backbone.register_forward_hook(
            lambda module, args, result: backbone_outputs.extend(result))]
    for level in model.fusion:
        hooks.append(level.register_forward_pre_hook(
            lambda module, args, kwargs: projected_inputs.append(kwargs.get("projected_detail")),
            with_kwargs=True))
        hooks.append(level.register_forward_hook(lambda module, args, result: outputs.append(result)))
    shared_calls = []
    if readout == "shared":
        hooks.append(model.detail_readout.register_forward_hook(
            lambda module, args, result: shared_calls.append(result)))
    image = torch.rand(1, 3, 448, 448, generator=torch.Generator().manual_seed(814))
    valid = torch.ones(1, 448, 448, dtype=torch.bool)
    valid[:, :32] = False
    with torch.inference_mode():
        result = model(image, valid)
    for hook in hooks:
        hook.remove()
    assert result.shape == (1, 1, 448, 448) and torch.isfinite(result).all()
    assert model.backbone.calls == 1 and high_calls == [(1, 9, 224, 224)]
    assert len(backbone_outputs) == 4 and len({x.data_ptr() for x in backbone_outputs}) == 4
    assert all(not torch.equal(backbone_outputs[0], x) for x in backbone_outputs[1:])
    assert len(outputs) == 4 and len({x.data_ptr() for x in outputs}) == 4
    assert len({id(level) for level in model.fusion}) == 4
    assert model.last_grids["foundation"] == [[768, 14, 14]] * 4
    assert model.last_grids["detail_native"] == [256, 14, 14]
    assert model.last_grids["decoder_inputs"] == [[256, 28, 28]] * 4
    assert model.last_grids["decoder"]["branch_grids"] == [
        (224, 224), (112, 112), (56, 56), (28, 28)]
    assert model.last_grids["decoder"]["learned_grid"] == (224, 224)
    optimizer = optimizer_for(model, config)
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    assert len(parameters) == len({id(p) for p in parameters})
    assert {id(p) for p in parameters} == {id(p) for p in model.parameters() if p.requires_grad}
    if readout == "shared":
        assert len(shared_calls) == 1 and shared_calls[0].shape == (1, 768, 14, 14)
        assert all(x is shared_calls[0] for x in projected_inputs)
        assert all(level.detail_readout is None for level in model.fusion)
        assert sum(id(module) == id(model.detail_readout)
                   for _, module in model.named_modules(remove_duplicate=False)) == 1
        assert all(sum(id(p) == id(q) for q in parameters) == 1
                   for p in model.detail_readout.parameters())
    elif readout == "direct":
        assert model.detail_readout is None
        assert all(level.detail_readout is None for level in model.fusion)
        assert not any("detail_readout" in key for key in model.state_dict())
    else:
        assert model.detail_readout is None
        assert len({id(level.detail_readout) for level in model.fusion}) == 4
    assert model.parameter_counts()["total"]["total"] == sum(p.numel() for p in model.parameters())
    del optimizer, model
    gc.collect()


def test_common_modules_and_global_rng_do_not_depend_on_projector_policy():
    expected = None
    for name, readout, stage in [("reference", "separate", "early"), *VARIANTS]:
        torch.manual_seed(497)
        before = torch.get_rng_state().clone()
        model = SegDINOFeatureSegmenter(amendment_config(readout, stage, seed=2),
                                       SpatialBackboneFixture())
        assert torch.equal(before, torch.get_rng_state()), name
        actual = (digest(model.decoder), digest(model.detail_encoder), digest(model.backbone))
        expected = actual if expected is None else expected
        assert actual == expected, name
        assert len({digest(level) for level in model.fusion}) == 4
        del model
        gc.collect()
    other = SegDINOFeatureSegmenter(amendment_config("direct", "early", seed=1),
                                   SpatialBackboneFixture())
    assert digest(other.decoder) != expected[0]


@pytest.mark.parametrize("name,readout,stage", VARIANTS)
def test_real_lora_hf_fusion_and_head_update_after_three_cpu_steps(name, readout, stage):
    config = amendment_config(readout, stage)
    with initialization_stream(0, 11):
        backbone = Backbone.for_test(feature_layers=(2, 5, 8, 11), adapter="lora",
            lora=config["lora"], architecture={"img_size": 224, "patch_size": 16,
            "embed_dim": 32, "depth": 12, "num_heads": 4})
    model = SegDINOFeatureSegmenter(config, backbone).train()
    optimizer = optimizer_for(model, config)
    frozen = {key: value.detach().clone() for key, value in model.backbone.named_parameters()
              if not value.requires_grad}
    probes = {
        "lora": next(p for key, p in model.backbone.named_parameters() if "lora_B" in key),
        "hf_encoder": model.detail_encoder.encoder.conv1.weight,
        "head": model.decoder.out_conv.weight,
    }
    for index, level in enumerate(model.fusion):
        probes[f"projection{index}"] = model.decoder.token_projections[index].weight
        probes[f"mixer{index}"] = level.combine[0].weight
        probes[f"transpose{index}"] = level.upsample.weight
        probes[f"post{index}"] = level.post_refinement.depthwise.weight
        if readout == "separate":
            probes[f"readout{index}"] = level.detail_readout.weight
    if readout == "shared":
        probes["shared_readout"] = model.detail_readout.weight
    original = {key: value.detach().clone() for key, value in probes.items()}
    gradients_seen = {key: False for key in probes}
    image = torch.rand(1, 3, 448, 448, generator=torch.Generator().manual_seed(844))
    target = (image[:, :1] > .5).float()
    first_post_gradient = None
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        logits = model(image)
        probability = logits.sigmoid()
        dice_loss = 1 - (2 * (probability * target).sum() + 1) / (
            probability.sum() + target.sum() + 1)
        loss = F.binary_cross_entropy_with_logits(logits, target) + dice_loss
        assert torch.isfinite(loss)
        loss.backward()
        for key, value in probes.items():
            assert value.grad is not None and torch.isfinite(value.grad).all(), key
            gradients_seen[key] |= bool(value.grad.abs().sum() > 0)
        if step == 0:
            first_post_gradient = probes["post0"].grad.detach().clone()
        optimizer.step()
    assert torch.count_nonzero(first_post_gradient) == 0
    for key, value in probes.items():
        assert gradients_seen[key] and not torch.equal(original[key], value), (name, key)
    for key, value in model.backbone.named_parameters():
        if not value.requires_grad:
            assert value.grad is None and torch.equal(frozen[key], value), key
    del optimizer, model, backbone
    gc.collect()


def test_archived_separate_early_reference_constructor_state_and_output_unchanged():
    archive = os.environ.get("HF_PROJECTOR_PREEDIT_ARCHIVE")
    expected = os.environ.get("HF_PROJECTOR_PREEDIT_SYNTHESIS_SHA256")
    if not archive or not expected:
        pytest.skip("Supply the preserved pre-edit archive for this bounded compatibility gate")
    with zipfile.ZipFile(archive) as handle:
        members = [key for key in handle.namelist() if key == "models/feature_synthesis.py"
                   or key.endswith("/models/feature_synthesis.py")]
        assert len(members) == 1
        source = handle.read(members[0])
    assert hashlib.sha256(source).hexdigest() == expected
    trusted = types.ModuleType("models._trusted_pre_amendment_synthesis")
    trusted.__package__ = "models"
    exec(compile(source.decode("utf-8"), "<preserved pre-edit synthesis>", "exec"), trusted.__dict__)
    with initialization_stream(0, 101):
        old = trusted.PerLevelFeatureSynthesis("transpose", width=256).eval()
    with initialization_stream(0, 101):
        new = PerLevelFeatureSynthesis("transpose", width=256).eval()
    assert digest(old) == digest(new)
    copied = {key: tensor.detach().clone() for key, tensor in old.state_dict().items()}
    new.load_state_dict(copied, strict=True)
    original = digest(old)
    semantic = torch.randn(1, 256, 14, 14, generator=torch.Generator().manual_seed(865))
    high = torch.randn(1, 256, 14, 14, generator=torch.Generator().manual_seed(866))
    with torch.inference_mode():
        expected_output = old(semantic, high)
        actual_output = new(semantic, high)
    torch.testing.assert_close(actual_output, expected_output, atol=0, rtol=0)
    assert digest(old) == original and all(torch.equal(tensor, old.state_dict()[key])
                                           for key, tensor in copied.items())
