"""One training-only projection and geometry-masked feature cosine objective."""

import torch
import torch.nn.functional as F
from torch import nn

from .fusion import _average_pool, _masked_resize, spatial_valid
from .dwt import haar_dwt


class ResolutionProjection(nn.Module):
    def __init__(self, decoder_channels: int, teacher_channels: int):
        super().__init__()
        self.projection = nn.Conv2d(decoder_channels, teacher_channels, 1)

    def forward(self, feature: torch.Tensor, valid: torch.Tensor):
        if tuple(feature.shape[-2:]) != (56, 56) or valid.ndim != 3:
            raise ValueError("Resolution distillation requires native decoder56 and BHW geometry")
        native_valid = spatial_valid(valid, (56, 56), feature.shape[0], feature.device)
        pooled, _ = _masked_resize(feature, native_valid, (28, 28), pool=True)
        # Admit only teacher patch footprints entirely inside the real image.
        admitted = _average_pool(valid[:, None].float(), (28, 28)) == 1
        return self.projection(pooled), admitted


def feature_cosine_loss(student: torch.Tensor, teacher: torch.Tensor,
                        student_valid: torch.Tensor, teacher_valid: torch.Tensor):
    if (student.shape != teacher.shape or student.ndim != 4
            or student_valid.shape != (student.shape[0], 1, *student.shape[-2:])
            or teacher_valid.shape != student_valid.shape
            or student_valid.dtype != torch.bool or teacher_valid.dtype != torch.bool):
        raise ValueError("Feature targets and boolean geometric masks must have matching BCHW grids")
    if teacher.requires_grad or not bool(torch.isfinite(teacher).all()):
        raise ValueError("Teacher targets must be finite detached cache tensors")
    if not torch.equal(student_valid, teacher_valid):
        raise ValueError("Teacher and student transformed geometry admission differs")
    admitted = student_valid & teacher_valid
    if not bool(admitted.any()):
        raise ValueError("No fully admitted teacher patch locations")
    # Explicit FP32 outside AMP: channel normalization and accumulation use eps1e-6.
    with torch.autocast(device_type=student.device.type, enabled=False):
        normalized_s = F.normalize(student.float(), dim=1, eps=1e-6)
        normalized_t = F.normalize(teacher.detach().float(), dim=1, eps=1e-6)
        distance = 1 - (normalized_s * normalized_t).sum(1, keepdim=True)
        return distance[admitted].mean()


def feature_hf_loss(student: torch.Tensor, teacher: torch.Tensor,
                    student_valid: torch.Tensor, teacher_valid: torch.Tensor,
                    *, energy_floor: float = 0.01):
    """Equal-sample/band relative Haar HF error after channel normalization.

    The denominator uses squared channel-vector energy, not mean-channel energy.
    Only complete geometrically valid 2x2 blocks contribute; labels are not used.
    Returns the loss and device-resident support counts for epoch-level logging.
    """
    if (student.shape != teacher.shape or student.ndim != 4
            or min(student.shape[-2:]) < 2 or any(n % 2 for n in student.shape[-2:])
            or student_valid.shape != (student.shape[0], 1, *student.shape[-2:])
            or teacher_valid.shape != student_valid.shape
            or student_valid.dtype != torch.bool or teacher_valid.dtype != torch.bool):
        raise ValueError("HF feature targets require equal even BCHW grids and boolean geometry")
    if (not student.is_floating_point() or not teacher.is_floating_point()
            or teacher.requires_grad or teacher.device != student.device or energy_floor != 0.01):
        raise ValueError("HF targets must be detached floating tensors on the student device; floor is0.01")
    # CUDA assertions do not add a host synchronization to each training step.
    torch._assert_async(torch.isfinite(student).all(), "Nonfinite HF student features")
    torch._assert_async(torch.isfinite(teacher).all(), "Nonfinite HF teacher features")
    torch._assert_async((student_valid == teacher_valid).all(), "HF geometry differs")
    with torch.autocast(device_type=student.device.type, enabled=False):
        u = F.normalize(student.float(), dim=1, eps=1e-6)
        v = F.normalize(teacher.detach().float(), dim=1, eps=1e-6)
        mask = (student_valid[..., 0::2, 0::2] & student_valid[..., 0::2, 1::2]
                & student_valid[..., 1::2, 0::2] & student_valid[..., 1::2, 1::2])
        support = mask.sum((1, 2, 3))
        denominator = support.clamp_min(1).float()
        admitted = support > 0
        errors = []
        for predicted, target in zip(haar_dwt(u)[1:], haar_dwt(v)[1:]):
            error = ((predicted - target).square().sum(1, keepdim=True) * mask).sum((1, 2, 3)) / denominator
            energy = (target.square().sum(1, keepdim=True) * mask).sum((1, 2, 3)) / denominator
            errors.append(error / energy.detach().clamp_min(energy_floor))
        per_sample = torch.stack(errors, dim=1).mean(1)
        # This also supplies a differentiable zero when the entire batch has no blocks.
        loss = (per_sample * admitted).sum() / admitted.sum().clamp_min(1)
        return loss, dict(valid_blocks=support.sum(), admitted_samples=admitted.sum(),
                          omitted_samples=(~admitted).sum())
