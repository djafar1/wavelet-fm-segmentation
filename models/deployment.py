"""Inference-only copies of the documented fused-QKV PEFT LoRA models.

Training/resume models and their checkpoint layouts are never modified. The copy
keeps each original projection subclass, including DINOv3's masked key bias.
Finite-precision prediction parity must be measured for each deployment precision.
"""

import copy

from torch import nn

from .backbone import Backbone


def make_deployment_copy(model: nn.Module) -> nn.Module:
    """Return a frozen eval copy, merging only the supported vanilla QKV adapters.

    PEFT's versioned LoRA-layer API is used, rather than assuming the raw injected
    encoder is a PeftModel. Unsupported/disabled/already merged adapter state fails
    closed. This helper is never called by the training or resume path.
    """
    from peft.tuners.lora.layer import Linear
    from peft.tuners.tuners_utils import BaseTunerLayer

    source_backbone = model if isinstance(model, Backbone) else getattr(model, "backbone", None)
    if not isinstance(source_backbone, Backbone):
        raise TypeError("Deployment copy requires a Backbone or a model containing one")
    if getattr(model, "_deployment_only", False):
        raise ValueError("Model is already an inference-only deployment copy")
    deployed = copy.deepcopy(model)
    backbone = deployed if isinstance(deployed, Backbone) else deployed.backbone
    deployed.eval()
    merged_targets = []
    if backbone.adapter == "lora":
        for name in backbone.target_names:
            layer = backbone.encoder.get_submodule(name)
            if (not isinstance(layer, Linear) or not isinstance(layer.get_base_layer(), nn.Linear)
                    or layer.disable_adapters or layer.merged or layer.lora_variant
                    or set(layer.active_adapters) != {"default"}
                    or set(layer.lora_A) != {"default"} or set(layer.lora_B) != {"default"}
                    or layer.lora_bias["default"]):
                raise ValueError(f"Unsupported deployment LoRA state at {name}")
            # merge(safe_merge=True) changes weight only on this isolated copy;
            # get_base_layer preserves the actual class, bias, mask and attributes.
            layer.merge(safe_merge=True, adapter_names=["default"])
            parent_name, child_name = name.rsplit(".", 1)
            setattr(backbone.encoder.get_submodule(parent_name), child_name, layer.get_base_layer())
            merged_targets.append(name)
        # Backbone.train() must no longer address removed LoRA wrappers. Original
        # adapter provenance remains explicit below; this is not a resume checkpoint.
        backbone.adapter = "none"
        backbone.target_names = ()
    if any(isinstance(module, BaseTunerLayer) for module in deployed.modules()):
        raise ValueError("Unrecognized PEFT layers remain in the deployment copy")
    deployed._deployment_only = True
    deployed._deployment_lora = {"source_adapter": source_backbone.adapter,
                                 "merged_targets": merged_targets,
                                 "training_checkpoint_compatible": False}
    deployed.requires_grad_(False)
    deployed.eval()
    return deployed
