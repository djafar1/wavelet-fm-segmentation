"""PEFT fused-QKV LoRA, retaining the original projection's forward."""

import math

from torch import nn


def inject_qkv_lora(encoder: nn.Module, *, rank=8, alpha=16, dropout=0.0, blocks=None):
    from peft import LoraConfig, inject_adapter_in_model

    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError("LoRA rank must be a positive integer")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("LoRA alpha must be finite and positive")
    if not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError("LoRA dropout must be in [0, 1)")
    block_indices = tuple(range(len(encoder.blocks))) if blocks is None else tuple(blocks)
    if not block_indices or len(set(block_indices)) != len(block_indices):
        raise ValueError("LoRA blocks must be nonempty and unique")
    if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(encoder.blocks)
           for i in block_indices):
        raise ValueError("LoRA block index is outside the backbone")
    targets = tuple(f"blocks.{i}.attn.qkv" for i in sorted(block_indices))
    original = {name: encoder.get_submodule(name) for name in targets}
    if any(not isinstance(layer, nn.Linear) for layer in original.values()):
        raise TypeError("Fused-QKV targets must be linear projections")
    encoder.requires_grad_(False)
    encoder = inject_adapter_in_model(
        LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                   target_modules=list(targets), bias="none", init_lora_weights=True),
        encoder,
    )
    for name, base in original.items():
        wrapped = encoder.get_submodule(name)
        if wrapped.base_layer is not base or wrapped.in_features != base.in_features:
            raise RuntimeError(f"PEFT did not preserve the fused-QKV interface at {name}")
    return encoder, targets
