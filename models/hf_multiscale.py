"""Canonical CNN-B28/FGRF with optional narrow residual decoder skips."""
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn

from .feature_segmenter import initialization_stream
from .fixed_bilinear_hf import FixedBilinearHFSegmenter, canonical_hf_inputs
from .fusion import spatial_valid

STUDY = "fgrf28_multiscale_v1"
VARIANTS = {"fgrf28_base": (), "fgrf28_s56": (56,), "fgrf28_s112": (112,),
            "fgrf28_s56_s112": (56, 112)}


def constructor_reference(config):
    result = deepcopy(config)
    result.update(study_version="fixed_bilinear_hf_seed0_v1",
                  architecture_id="fixed_bilinear_fgrf28", detail_encoder="fixed_bilinear",
                  fixed_hf_reference="mostafa_c_cnn_b28_direct", gate_design=None,
                  ungated_reference_architecture_id=None, gate_bias=0.0)
    return result


class SpatialHFSkip(nn.Module):
    """Spatial scalar gate in a narrow bottleneck; zero initial correction."""
    def __init__(self, scale, seed=0):
        super().__init__()
        self.scale = scale
        channels, rank = {56: (192, 32), 112: (96, 16)}[scale]
        with initialization_stream(seed, 700 + scale):
            self.hf = nn.Sequential(nn.Conv2d(channels, rank, 1, bias=False),
                                    nn.GroupNorm(8, rank), nn.SiLU())
            self.context = nn.Sequential(nn.Conv2d(256, rank, 1, bias=False),
                                         nn.GroupNorm(8, rank), nn.SiLU())
            self.gate = nn.Conv2d(2 * rank, 1, 3, padding=1, bias=True)
            self.output = nn.Conv2d(rank, 256, 1, bias=False)
            nn.init.normal_(self.gate.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.gate.bias)
            nn.init.zeros_(self.output.weight)
        self.enabled = True

    def forward(self, decoder, high):
        if decoder.shape[1:] != (256, self.scale, self.scale):
            raise ValueError("Unexpected decoder insertion grid")
        if not self.enabled:
            return decoder
        h, d = self.hf(high), self.context(decoder)
        gate = torch.sigmoid(self.gate(torch.cat((d, h), dim=1)))
        return decoder + self.output(gate * h)


class MultiscaleFGRF(FixedBilinearHFSegmenter):
    def __init__(self, config, backbone=None):
        if config.get("study_version") != STUDY or config.get("architecture_id") not in VARIANTS:
            raise ValueError("Explicit finite FGRF multiscale variant required")
        super().__init__(constructor_reference(config), backbone, _keep_reference_encoder=True)
        self.multiscale_architecture = config["architecture_id"]
        self.scales = VARIANTS[self.multiscale_architecture]
        # Owned by decoder so the unchanged optimizer gives skips decoder LR.
        self.decoder.hf_skips = nn.ModuleDict({str(s): SpatialHFSkip(s, self.seed) for s in self.scales})
        self.shuffle_seed = None
        self.gradient_step = 0
        self.diagnostic_path = config["output"]["root"]

    def record_skip_gradients(self):
        """Predetermined sparse scalar records, outside timing benchmarks."""
        self.gradient_step += 1
        if self.gradient_step not in (1, 2, 68, 88, 340, 680, 3400, 6800, 13600, 17600):
            return
        import json
        from pathlib import Path
        target = Path(self.diagnostic_path)
        if not target.is_dir():
            return  # Disposable admission/benchmark copies never create science output.
        def grad(module):
            values = [p.grad.detach().float().square().sum() for p in module.parameters() if p.grad is not None]
            return float(torch.stack(values).sum().sqrt()) if values else None
        record = dict(step=self.gradient_step, scope="postclip/preAdamW", groups={
            "cnn": grad(self.detail_encoder), "fgrf": grad(self.fusion),
            "lora": grad(self.backbone), "decoder": grad(self.decoder)}, skips={
            s: dict(hf=grad(m.hf), context=grad(m.context), gate=grad(m.gate),
                    output=grad(m.output), output_weight_norm=float(m.output.weight.detach().float().norm()))
            for s, m in self.decoder.hf_skips.items()})
        with (target / "skip_gradient_diagnostics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")

    def _image_band_inputs(self, image, valid=None):
        low, high = canonical_hf_inputs(image, valid, neutral=self.hf_intervention == "neutral")
        if self.shuffle_seed is not None:
            if self.training:
                raise ValueError("Spatial HF permutations are VAL-only")
            geometry = spatial_valid(valid, self.working_size, image.shape[0], image.device)
            support = F.avg_pool2d(geometry[:, None].float(), 2, 2)[:, 0] == 1
            changed = [x.clone() for x in high]
            for b in range(image.shape[0]):
                ids = support[b].flatten().nonzero().flatten()
                generator = torch.Generator(device="cpu").manual_seed(self.shuffle_seed + b)
                perm = ids[torch.randperm(ids.numel(), generator=generator).to(ids.device)]
                for src, dst in zip(high, changed):
                    dst[b].flatten(1)[:, ids] = src[b].flatten(1)[:, perm]
            high = tuple(changed)
        return low, high

    def forward(self, image, valid=None, *, return_boundary=False, return_distillation=False):
        if return_boundary or return_distillation or tuple(image.shape[1:]) != (3, 448, 448):
            raise ValueError("One binary output on the original 448 canvas required")
        geometry = spatial_valid(valid, self.working_size, image.shape[0], image.device)
        low, bands = self._image_band_inputs(image * geometry[:, None], geometry)
        finals, taps = [], {56: [], 112: []}
        for band in bands:
            final, intermediate = self.detail_encoder.shared(band, return_intermediates=True)
            finals.append(final)
            for scale in self.scales:
                taps[scale].append(intermediate[scale])
        high = tuple(finals)
        early = {s: torch.cat(taps[s], dim=1) for s in self.scales}
        features = tuple(self.backbone((low - self.image_mean) / self.image_std))
        projected = self.decoder.project_features(features)
        fused = tuple(level(x, high) for level, x in zip(self.fusion, projected))
        logits = self.decoder.forward_projected(fused, self.working_size, hf_features=early)
        self.last_grids = dict(hf28=[list(x.shape) for x in high],
                               early={str(s): list(x.shape) for s, x in early.items()},
                               decoder=self.decoder.last_grids, logits=list(logits.shape))
        return logits

    def metadata(self):
        result = super().metadata()
        result.update(study_version=STUDY, architecture_id=self.multiscale_architecture,
                      hf_encoder_replacement=False, skip_scales=list(self.scales),
                      skips={str(s): dict(parameters=sum(p.numel() for p in module.parameters()),
                                         insertion="after sad_inter_3" if s == "56" else "after sad_inter_2",
                                         bottleneck=32 if s == "56" else 16,
                                         zero_output_init=True, spatial_gate=True)
                             for s, module in self.decoder.hf_skips.items()},
                      initialization_identity_claim="all baseline tensors preserved; new skips isolated by scale")
        return result
