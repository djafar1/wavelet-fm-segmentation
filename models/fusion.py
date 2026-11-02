"""LF/HF fusion with explicit spatial projections and validity masks."""

import math

import torch
import torch.nn.functional as F
from torch import nn


def spatial_valid(valid: torch.Tensor | None, size: tuple[int, int], batch: int,
                  device: torch.device) -> torch.Tensor:
    """A feature cell is valid if it contains at least one valid image pixel."""
    if valid is None:
        return torch.ones((batch, *size), dtype=torch.bool, device=device)
    if valid.ndim != 3 or valid.shape[0] != batch:
        raise ValueError("Validity mask must be BHW")
    return F.adaptive_max_pool2d(valid[:, None].float(), size)[:, 0].bool()


def _average_pool(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Adaptive-average bins without nondeterministic CUDA adaptive-pool backward."""
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    if all(source % target == 0 for source, target in zip(x.shape[-2:], size)):
        stride = tuple(source // target for source, target in zip(x.shape[-2:], size))
        return F.avg_pool2d(x, kernel_size=stride, stride=stride)
    # Adaptive bins can overlap: [floor(i*n/m), ceil((i+1)*n/m)).
    for axis, target in zip((-2, -1), size):
        source = x.shape[axis]
        if source != target:
            bins = [(i * source // target, ((i + 1) * source + target - 1) // target) for i in range(target)]
            x = torch.cat([x.narrow(axis, start, end - start).mean(axis, keepdim=True)
                           for start, end in bins], dim=axis)
    return x


def _masked_resize(x: torch.Tensor, valid: torch.Tensor, size: tuple[int, int],
                   pool: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    weights = valid[:, None].to(x.dtype)
    if pool:
        numerator = _average_pool(x * weights, size)
        denominator = _average_pool(weights, size)
    else:
        numerator = F.interpolate(x * weights, size=size, mode="bilinear", align_corners=False)
        denominator = F.interpolate(weights, size=size, mode="bilinear", align_corners=False)
    return numerator / denominator.clamp_min(1e-6), denominator[:, 0] > 0


def position_2d(height: int, width: int, channels: int, device: torch.device,
                dtype: torch.dtype) -> torch.Tensor:
    """Fixed sine/cosine positions over normalized image coordinates."""
    quarter = math.ceil(channels / 4)
    frequencies = torch.arange(quarter, device=device, dtype=torch.float32)
    frequencies = torch.exp(-math.log(10000) * frequencies / max(quarter - 1, 1))
    y, x = torch.meshgrid(torch.linspace(0, 2 * math.pi, height, device=device),
                          torch.linspace(0, 2 * math.pi, width, device=device), indexing="ij")
    angles_x, angles_y = x.reshape(-1, 1) * frequencies, y.reshape(-1, 1) * frequencies
    return torch.cat((angles_x.sin(), angles_x.cos(), angles_y.sin(), angles_y.cos()),
                     dim=-1)[None, :, :channels].to(dtype)


class FeatureFusion(nn.Module):
    def __init__(self, kind: str, lf_channels: int, hf_channels: int, width: int = 256,
                 heads: int = 4, max_hf_grid: tuple[int, int] = (28, 28),
                 hf_gain: float = 1.0, gate_bias: float = -2.0):
        super().__init__()
        if kind not in ("add", "concat", "gated_cross_attention"):
            raise ValueError(f"Unknown fusion {kind!r}")
        if width < 1 or heads < 1 or width % heads or min(max_hf_grid) < 1:
            raise ValueError("Fusion width/heads and maximum HF grid are incompatible")
        if isinstance(hf_gain, bool) or not isinstance(hf_gain, (int, float)) or not math.isfinite(hf_gain) or hf_gain < 0:
            raise ValueError("hf_gain must be a nonnegative finite number")
        if isinstance(gate_bias, bool) or not isinstance(gate_bias, (int, float)) or not math.isfinite(gate_bias):
            raise ValueError("gate_bias must be a finite number")
        self.kind, self.width, self.max_hf_grid = kind, width, tuple(max_hf_grid)
        self.hf_gain, self.gate_bias = float(hf_gain), float(gate_bias)
        self.lf_projection = nn.Conv2d(lf_channels, width, 1)
        self.hf_projection = nn.Conv2d(hf_channels, width, 1)
        self.last_token_grids = None
        if kind == "concat":
            self.concat_projection = nn.Conv2d(2 * width, width, 1)
        elif kind == "gated_cross_attention":
            self.lf_norm, self.hf_norm = nn.LayerNorm(width), nn.LayerNorm(width)
            self.attention = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
            self.gate = nn.Linear(2 * width, width)
            nn.init.constant_(self.gate.bias, self.gate_bias)

    def forward(self, lf: torch.Tensor, hf: torch.Tensor,
                valid_lf: torch.Tensor | None = None,
                valid_hf: torch.Tensor | None = None) -> torch.Tensor:
        if lf.ndim != 4 or hf.ndim != 4 or lf.shape[0] != hf.shape[0]:
            raise ValueError("Fusion inputs must be BCHW with equal batch sizes")
        batch, _, height, width = lf.shape
        mask_l = spatial_valid(valid_lf, (height, width), batch, lf.device)
        mask_h = spatial_valid(valid_hf, tuple(hf.shape[-2:]), batch, hf.device)
        low = self.lf_projection(lf * mask_l[:, None]) * mask_l[:, None]
        high = self.hf_projection(hf * mask_h[:, None]) * mask_h[:, None]
        if self.kind != "gated_cross_attention":
            high, _ = _masked_resize(high, mask_h, (height, width))
            self.last_token_grids = {"lf": [height, width], "hf": list(hf.shape[-2:])}
            # Concat scales its HF block before mixing; add preserves the LF residual.
            if self.hf_gain != 1.0:
                high = self.hf_gain * high
            fused = low + high if self.kind == "add" else self.concat_projection(torch.cat((low, high), 1))
            return fused * mask_l[:, None]
        bounded = tuple(min(s, maximum) for s, maximum in zip(high.shape[-2:], self.max_hf_grid))
        if bounded != tuple(high.shape[-2:]):
            high, mask_h = _masked_resize(high, mask_h, bounded, pool=True)
        self.last_token_grids = {"lf": [height, width], "hf": list(bounded)}
        low_tokens, high_tokens = low.flatten(2).transpose(1, 2), high.flatten(2).transpose(1, 2)
        low_normalized, high_normalized = self.lf_norm(low_tokens), self.hf_norm(high_tokens)
        query = low_normalized + position_2d(height, width, self.width, lf.device, lf.dtype)
        key = high_normalized + position_2d(*bounded, self.width, hf.device, hf.dtype)
        key_valid = mask_h.flatten(1)
        has_keys = key_valid.any(1)
        # MHA cannot softmax an entirely masked row. Supply one harmless dummy key,
        # then explicitly remove its output for these samples.
        safe_keys = key_valid.clone()
        safe_keys[~has_keys, 0] = True
        attended, _ = self.attention(query, key, high_normalized,
                                     key_padding_mask=~safe_keys, need_weights=False)
        attended = attended * has_keys[:, None, None]
        gate = self.gate(torch.cat((low_tokens, attended), -1)).sigmoid()
        contribution = gate * attended
        if self.hf_gain != 1.0:
            contribution = self.hf_gain * contribution
        fused = low_tokens + contribution
        return fused.transpose(1, 2).reshape(batch, self.width, height, width) * mask_l[:, None]
