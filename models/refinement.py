"""Baseline-preserving signed detail corrections at a native fine decoder stage."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from .fusion import _masked_resize, position_2d, spatial_valid


def _masked(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return torch.where(valid[:, None], x, 0)


def _normalized(x: torch.Tensor, norm: nn.LayerNorm) -> torch.Tensor:
    # Channel-only normalization does not mix padding into spatial statistics.
    return norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class DetailRefinement(nn.Module):
    def __init__(self, kind: str, decoder_channels: int, hf_channels: int,
                 semantic_channels: int, width: int = 64, heads: int = 4,
                 gain: float = 1, gated: bool = True, gate_bias: float = -2):
        super().__init__()
        if kind not in ("local", "add", "concat", "hf_query", "lf_query"):
            raise ValueError("Unknown detail refinement kind")
        if any(type(value) is not int or value < 1 for value in
               (decoder_channels, hf_channels, semantic_channels, width, heads)) or width % heads:
            raise ValueError("Refinement channels, width and heads are incompatible")
        if (type(gain) not in (int, float) or not math.isfinite(gain) or gain < 0
                or type(gate_bias) not in (int, float) or not math.isfinite(gate_bias)
                or type(gated) is not bool):
            raise ValueError("Refinement gain, gating and gate bias are invalid")
        self.kind, self.width, self.heads = kind, width, heads
        self.gain, self.gated, self.gate_bias = float(gain), gated, float(gate_bias)
        self.attentive = kind in ("hf_query", "lf_query")
        context_channels = semantic_channels if self.attentive else decoder_channels
        self.high_projection = nn.Conv2d(hf_channels, width, 1)
        self.context_projection = nn.Conv2d(context_channels, width, 1)
        self.high_norm, self.context_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        if self.attentive:
            self.attention = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0)
        if kind in ("local", "hf_query", "lf_query"):
            self.depthwise = nn.Conv2d(2 * width, 2 * width, 3, padding=1, groups=2 * width, bias=False)
            self.depthwise_norm = nn.LayerNorm(2 * width)
        if kind != "add":
            self.mix = nn.Conv2d(2 * width, width, 1)
            self.mix_norm = nn.LayerNorm(width)
        if gated:
            self.gate = nn.Conv2d(2 * width, width, 1)
            nn.init.constant_(self.gate.bias, self.gate_bias)
        self.output_projection = nn.Conv2d(width, decoder_channels, 1)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        self.last_token_grids = None
        self.record_diagnostics = False
        self.last_diagnostics = None

    def _attend(self, query, key, query_valid, key_valid):
        query_tokens, key_tokens = (x.flatten(2).transpose(1, 2) for x in (query, key))
        q = query_tokens + position_2d(*query.shape[-2:], self.width, query.device, query.dtype)
        k = key_tokens + position_2d(*key.shape[-2:], self.width, key.device, key.dtype)
        safe_keys = key_valid.flatten(1).clone()
        has_keys = safe_keys.any(1)
        # Softmax needs one finite dummy key for samples whose geometry is empty.
        safe_keys[~has_keys, 0] = True
        attended, _ = self.attention(q, k, key_tokens, key_padding_mask=~safe_keys, need_weights=False)
        attended = attended.transpose(1, 2).reshape_as(query)
        return _masked(attended, query_valid & has_keys[:, None, None])

    def forward(self, u: torch.Tensor, high: torch.Tensor, semantic: torch.Tensor | None = None,
                valid_u: torch.Tensor | None = None, valid_h: torch.Tensor | None = None,
                valid_semantic: torch.Tensor | None = None) -> torch.Tensor:
        context = semantic if self.attentive else u
        if (context is None or any(x.ndim != 4 or x.shape[0] != u.shape[0]
                                  or x.device != u.device for x in (u, high, context))):
            raise ValueError("Refinement requires BCHW features and attention requires semantic context")
        batch, _, height, width = u.shape
        mask_u = spatial_valid(valid_u, (height, width), batch, u.device)
        mask_h = spatial_valid(valid_h, tuple(high.shape[-2:]), batch, high.device)
        mask_c = (spatial_valid(valid_semantic, tuple(context.shape[-2:]), batch, context.device)
                  if self.attentive else mask_u)
        projected_h = _masked(self.high_projection(_masked(high, mask_h)), mask_h)
        aligned_h, aligned_valid = _masked_resize(projected_h, mask_h, (height, width),
            pool=all(a >= b for a, b in zip(high.shape[-2:], (height, width))))
        mask = mask_u & aligned_valid
        h = _masked(_normalized(aligned_h, self.high_norm), mask)
        c = _masked(_normalized(_masked(self.context_projection(_masked(context, mask_c)), mask_c),
                                self.context_norm), mask_c)
        grids = dict(u=[height, width], hf_native=list(high.shape[-2:]), hf_aligned=[height, width],
                     semantic=list(context.shape[-2:]) if self.attentive else None, query=None, key=None)
        native_mask = mask
        if self.attentive:
            # Bound contextual attention; HF-to-HF global self-attention is never used.
            if height * width > 56 * 56 or context.shape[-2] * context.shape[-1] > 28 * 28:
                raise ValueError("Refinement attention exceeds the declared HF56/FM448 token bounds")
            query, key, qm, km = (h, c, mask, mask_c) if self.kind == "hf_query" else (c, h, mask_c, mask)
            attended = self._attend(query, key, qm, km)
            grids.update(query=list(query.shape[-2:]), key=list(key.shape[-2:]),
                         dense_score_elements_per_sample=self.heads * query.shape[-2] * query.shape[-1]
                         * key.shape[-2] * key.shape[-1])
            first, second = query, attended
            native_mask = qm & km.flatten(1).any(1)[:, None, None]
        else:
            first, second = h, c
        joined = _masked(torch.cat((first, second), 1), native_mask)
        if self.kind == "add":
            feature = _masked(first + second, native_mask)
        else:
            feature = joined
            if hasattr(self, "depthwise"):
                feature = _masked(self.depthwise(feature), native_mask)
                feature = _masked(F.gelu(_normalized(feature, self.depthwise_norm)), native_mask)
            feature = _masked(self.mix(feature), native_mask)
            feature = _masked(F.gelu(_normalized(feature, self.mix_norm)), native_mask)
        gate = _masked(self.gate(joined).sigmoid(), native_mask) if self.gated else None
        if gate is not None:
            feature = _masked(feature * gate, native_mask)
        correction_mask = mask & native_mask if tuple(feature.shape[-2:]) == (height, width) else mask
        if tuple(feature.shape[-2:]) != (height, width):
            # LF-query content stays coarse until this explicit fine-stage alignment.
            feature, aligned_context_valid = _masked_resize(feature, native_mask, (height, width))
            correction_mask = mask & aligned_context_valid
        correction = _masked(self.output_projection(_masked(feature, correction_mask)), correction_mask) * self.gain
        self.last_token_grids = grids
        if self.record_diagnostics:
            values = gate.detach().float().permute(0, 2, 3, 1)[native_mask] if gate is not None else None
            self.last_diagnostics = dict(
                gate_mean=values.mean().item() if values is not None and values.numel() else None,
                gate_min=values.min().item() if values is not None and values.numel() else None,
                gate_max=values.max().item() if values is not None and values.numel() else None,
                correction_rms=correction.detach().float().square().mean().sqrt().item(),
                state_rms=_masked(u.detach().float(), mask_u).square().mean().sqrt().item(),
                hf_projected_rms=aligned_h.detach().float().square().mean().sqrt().item())
        return u + correction

    def metadata(self) -> dict:
        return dict(kind=self.kind, width=self.width, heads=self.heads if self.attentive else None,
                    gain=self.gain, gated=self.gated, gate_bias=self.gate_bias if self.gated else None,
                    context="foundation" if self.attentive else "decoder",
                    direct_hf=self.kind != "lf_query", output_initialization="zero weight and bias",
                    gain_location="signed correction after normalization, gating and output projection",
                    token_grids=self.last_token_grids, diagnostics=self.last_diagnostics if self.record_diagnostics else None)
