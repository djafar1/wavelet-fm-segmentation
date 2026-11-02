"""Four fixed-width, per-transformer-level feature synthesis operations."""

import math

import torch
from torch import nn

from .dwt import haar_idwt
from .segdino_v2 import ResidualDepthwiseBlock


FAMILIES = ("pixelshuffle", "transpose", "idwt", "attention_pixelshuffle")


def _position_2d(height: int, width: int, channels: int,
                 reference: torch.Tensor) -> torch.Tensor:
    """Fixed sine/cosine row/column positions, with no fitted image statistics."""
    quarter = channels // 4
    frequency = torch.exp(
        -math.log(10000.0) * torch.arange(quarter, device=reference.device,
                                        dtype=torch.float32) / max(1, quarter)
    )
    row = torch.arange(height, device=reference.device, dtype=torch.float32)
    column = torch.arange(width, device=reference.device, dtype=torch.float32)
    row_phase = row[:, None] * frequency[None]
    column_phase = column[:, None] * frequency[None]
    row_code = torch.cat((row_phase.sin(), row_phase.cos()), dim=-1)
    column_code = torch.cat((column_phase.sin(), column_phase.cos()), dim=-1)
    position = torch.cat((row_code[:, None].expand(-1, width, -1),
                          column_code[None].expand(height, -1, -1)), dim=-1)
    return position.reshape(1, height * width, channels).to(reference.dtype)


class DetailCrossAttention(nn.Module):
    """One semantic-query, three-band key/value attention block at the low grid.

    Only image geometry may enter ``valid``. With no valid key for a sample,
    its attention contribution is exactly zero, leaving the semantic residual.
    """

    def __init__(self, width: int):
        super().__init__()
        self.width = width
        self.query_norm = nn.LayerNorm(width)
        self.detail_norm = nn.LayerNorm(width)
        self.band_identifiers = nn.Parameter(torch.empty(3, 1, width))
        nn.init.normal_(self.band_identifiers, std=0.02)
        self.attention = nn.MultiheadAttention(width, num_heads=4, dropout=0.0,
                                               batch_first=True)

    def forward(self, semantic: torch.Tensor, bands: tuple[torch.Tensor, ...],
                valid: torch.Tensor | None = None) -> torch.Tensor:
        batch, channels, height, width = semantic.shape
        tokens = semantic.flatten(2).transpose(1, 2)
        detail = torch.stack([band.flatten(2).transpose(1, 2) for band in bands], dim=1)
        detail = self.detail_norm(detail)
        position = _position_2d(height, width, channels, semantic)
        query = self.query_norm(tokens) + position
        key = detail + position[:, None] + self.band_identifiers[None].to(detail.dtype)
        key = key.reshape(batch, 3 * height * width, channels)
        value = detail.reshape(batch, 3 * height * width, channels)
        key_padding_mask = None
        all_invalid = torch.zeros(batch, dtype=torch.bool, device=semantic.device)
        if valid is not None:
            if valid.ndim == 4 and valid.shape[1] == 1:
                valid = valid[:, 0]
            if valid.shape != (batch, height, width) or valid.dtype != torch.bool:
                raise ValueError("Attention validity must be a Boolean BHW or B1HW geometry mask")
            if valid.device != semantic.device:
                raise ValueError("Attention validity and features must be on the same device")
            key_padding_mask = ~valid.flatten(1).repeat(1, 3)
            all_invalid = key_padding_mask.all(dim=1)
            # Standard attention cannot softmax an entirely masked row. Supply a
            # finite dummy key and discard the entire contribution for that row.
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_invalid, 0] = False
            value = value.masked_fill((~valid.flatten(1).repeat(1, 3))[..., None], 0)
        attended, _ = self.attention(query, key, value,
                                     key_padding_mask=key_padding_mask,
                                     need_weights=False)
        attended = attended.masked_fill(all_invalid[:, None, None], 0)
        return (tokens + attended).transpose(1, 2).reshape(batch, channels, height, width)


class PerLevelFeatureSynthesis(nn.Module):
    """Synthesize a two-times spatial grid from one projected semantic level.

    The default separate C-to-3C readout produces signed auxiliary groups;
    LL-only controls derive them from ``semantic``. Transposed variants can
    instead consume the observed C-channel map directly, or reuse one shared
    projected map supplied by the segmenter. Four transformer levels retain
    distinct mixers, upsampling and refinement. The decoder starts afterwards.
    """

    def __init__(self, family: str, width: int = 256, *,
                 hf_readout: str = "separate", reduction_stage: str = "early"):
        super().__init__()
        if family not in FAMILIES:
            raise ValueError(f"Unknown feature synthesis family: {family}")
        if width <= 0 or width % 4 or width % min(32, width):
            raise ValueError("Feature width must support four heads and upstream GroupNorm")
        if not isinstance(hf_readout, str) or hf_readout not in {"separate", "shared", "direct"}:
            raise ValueError("HF readout must be separate, shared or direct")
        if not isinstance(reduction_stage, str) or reduction_stage not in {"early", "late_grouped"}:
            raise ValueError("Reduction stage must be early or late_grouped")
        if family != "transpose" and (hf_readout != "separate" or reduction_stage != "early"):
            raise ValueError("HF projector/reduction options apply only to transposed synthesis")
        self.family = family
        self.width = width
        self.hf_readout = hf_readout
        self.reduction_stage = reduction_stage
        self.wide_channels = (2 if hf_readout == "direct" else 4) * width
        self.detail_readout = (nn.Conv2d(width, 3 * width, kernel_size=1)
                               if hf_readout == "separate" else None)
        self.cross_attention = (DetailCrossAttention(width)
                                if family == "attention_pixelshuffle" else None)
        if family != "idwt":
            self.combine = nn.Sequential(
                nn.Conv2d(self.wide_channels, width, kernel_size=1, bias=False),
                nn.GroupNorm(min(32, width), width),
                nn.GELU(),
            )
            if family == "transpose":
                up_width = self.wide_channels if reduction_stage == "late_grouped" else width
                self.upsample = nn.ConvTranspose2d(
                    up_width, up_width, kernel_size=4, stride=2, padding=1,
                    groups=up_width // width)
            else:
                self.upsample = nn.Sequential(
                    nn.Conv2d(width, 4 * width, kernel_size=3, padding=1),
                    nn.PixelShuffle(2),
                )
        self.post_refinement = ResidualDepthwiseBlock(width, use_group_norm=True)
        self.last_grids = None

    def coefficient_groups(self, semantic: torch.Tensor,
                           detail: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        if semantic.ndim != 4 or semantic.shape[1] != self.width:
            raise ValueError("Semantic features must be BCHW at the declared projected width")
        if detail is not None and (detail.shape != semantic.shape or
                                   detail.device != semantic.device):
            raise ValueError("Detail features must match the projected semantic BCHW grid")
        if self.detail_readout is None:
            raise ValueError("This path has no per-level HF projector")
        source = semantic if detail is None else detail
        return self.detail_readout(source).chunk(3, dim=1)

    def forward(self, semantic: torch.Tensor, detail: torch.Tensor | None = None,
                valid: torch.Tensor | None = None, *,
                projected_detail: torch.Tensor | None = None) -> torch.Tensor:
        if self.hf_readout == "separate":
            if projected_detail is not None:
                raise ValueError("Separate readouts do not accept a shared projected feature")
            bands = self.coefficient_groups(semantic, detail)
        else:
            if semantic.ndim != 4 or semantic.shape[1] != self.width:
                raise ValueError("Semantic features must be BCHW at the declared projected width")
            if detail is not None and (detail.shape != semantic.shape or detail.device != semantic.device):
                raise ValueError("Detail features must match the projected semantic BCHW grid")
            if self.hf_readout == "direct":
                if detail is None or projected_detail is not None:
                    raise ValueError("Direct HF needs the observed encoder map and no projector output")
                bands = (detail,)
            else:
                expected = (semantic.shape[0], 3 * self.width, *semantic.shape[-2:])
                if (projected_detail is None or tuple(projected_detail.shape) != expected
                        or projected_detail.device != semantic.device):
                    raise ValueError("Shared HF needs one matching Bx3CxHxW projected encoder map")
                bands = projected_detail.chunk(3, dim=1)
        if self.family == "idwt":
            output = haar_idwt((semantic, *bands))
            grids = {"source": list(semantic.shape[1:])}
        else:
            updated = (self.cross_attention(semantic, bands, valid)
                       if self.cross_attention is not None else semantic)
            wide = torch.cat((updated, *bands), dim=1)
            if self.reduction_stage == "late_grouped":
                upsampled = self.upsample(wide)
                output = self.combine(upsampled)
                grids = dict(source=list(semantic.shape[1:]), concatenated=list(wide.shape[1:]),
                             upsampled=list(upsampled.shape[1:]), reduced=list(output.shape[1:]))
            else:
                reduced = self.combine(wide)
                output = self.upsample(reduced)
                grids = dict(source=list(semantic.shape[1:]), concatenated=list(wide.shape[1:]),
                             reduced=list(reduced.shape[1:]), upsampled=list(output.shape[1:]))
        output = self.post_refinement(output)
        self.last_grids = dict(**grids, output=list(output.shape[1:]))
        expected = (*semantic.shape[:2], 2 * semantic.shape[-2], 2 * semantic.shape[-1])
        if output.shape != expected:
            raise RuntimeError(f"Synthesis violated the exact two-times grid contract: {output.shape}")
        return output

    def architecture(self) -> dict:
        result = {
            "family": self.family,
            "projected_width": self.width,
            "readout": "Conv1x1(C,3C), signed, one distinct readout per transformer level",
            "detail_source": "semantic map for LL-only; once-computed encoder map otherwise",
            "output_scale": 2,
            "transpose_output_formula": ("(n-1)*2 - 2*1 + 1*(4-1) + 1 = 2*n"
                                         if self.family == "transpose" else None),
            "attention_heads": 4 if self.cross_attention is not None else 0,
            "attention_dropout": 0.0,
            "attention_all_invalid": "zero attention contribution; retain semantic residual",
            "post_refinement": "upstream residual depthwise3x3/pointwise1x1, GroupNorm, GELU, gamma=0",
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
        if self.hf_readout != "separate" or self.reduction_stage != "early":
            result.update(
                hf_readout=self.hf_readout, reduction_stage=self.reduction_stage,
                readout=("none; direct observed C-channel encoder map" if self.hf_readout == "direct"
                         else "one shared Conv1x1(C,3C) outside the four levels, computed once"
                         if self.hf_readout == "shared" else result["readout"]),
                concatenated_channels=self.wide_channels,
                transpose_groups=self.upsample.groups,
                transpose_weight_shape=list(self.upsample.weight.shape),
                transpose_bias=self.upsample.bias is not None,
                mixer_bias=False, normalization_groups=self.combine[1].num_groups,
                normalization_eps=self.combine[1].eps, normalization_affine=self.combine[1].affine,
                normalization_grid=28 if self.reduction_stage == "late_grouped" else 14,
                operation_order=("cat -> grouped transpose -> mixer/GN/GELU -> residual"
                                 if self.reduction_stage == "late_grouped"
                                 else "cat -> mixer/GN/GELU -> transpose -> residual"))
        return result
