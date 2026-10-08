"""Opt-in pretrained CUDA integration; synthetic images are not research results."""

import os

import pytest
import torch

from metrics import segmentation_loss
from models.segmenter import Segmenter


@pytest.mark.integration
@pytest.mark.parametrize("profile", ["dinov3", "meddinov3"])
def test_explicit_pretrained_wavelet_lora_cuda(profile):
    if os.environ.get("RUN_GPU_INTEGRATION") != "1":
        pytest.skip("GPU integration requires explicit RUN_GPU_INTEGRATION=1")
    path = os.environ.get(f"{profile.upper()}_CHECKPOINT")
    if not path:
        pytest.skip(f"GPU integration requires an explicit {profile} local checkpoint")
    if not torch.cuda.is_available():
        pytest.skip("CUDA hardware/runtime is unavailable")
    task = dict(kind="binary", num_classes=1, ignore_index=-1, include_background=False)
    config = dict(
        method="wavelet", backbone=profile, checkpoint=path, adapter="lora",
        lora=dict(rank=8, alpha=16, dropout=0.1), feature_layers=[2, 5, 8, 11],
        image_channels=1, working_size=[128, 128], backbone_size=[224, 224],
        detail_size=[64, 64], detail_encoder="resnet18", fusion="gated_cross_attention",
        fusion_dim=32, decoder_dim=16, attention_heads=4, max_hf_grid=[8, 8], task=task,
    )
    torch.manual_seed(3)
    model = Segmenter(config).cuda().train()
    assert not model.backbone.encoder.training
    assert model.detail_encoder.training and model.decoder.training
    counts = model.parameter_counts()
    assert 0 < counts["backbone"]["trainable"] < counts["backbone"]["total"]
    frozen = {name: parameter.detach().cpu().clone()
              for name, parameter in model.backbone.named_parameters() if not parameter.requires_grad}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    images = torch.rand(2, 1, 128, 128, device="cuda")
    targets = torch.randint(0, 2, (2, 128, 128), device="cuda")
    valid = torch.ones_like(targets, dtype=torch.bool)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=dtype):
        logits = model(images, valid)
        loss = segmentation_loss(logits, targets, task, valid)
    assert logits.shape == (2, 1, 128, 128) and torch.isfinite(loss)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    assert any(p.grad is not None and bool(torch.count_nonzero(p.grad))
               for name, p in model.backbone.named_parameters() if "lora_B" in name)
    assert any(p.grad is not None and bool(torch.count_nonzero(p.grad))
               for p in model.detail_encoder.parameters() if p.requires_grad)
    assert all(p.grad is None for p in model.backbone.parameters() if not p.requires_grad)
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize()
    for name, parameter in model.backbone.named_parameters():
        if name in frozen:
            torch.testing.assert_close(parameter.detach().cpu(), frozen[name], rtol=0, atol=0)
    assert model.metadata()["backbone"]["test_fixture"] is False
