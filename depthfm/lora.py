"""Minimal LoRA for the frozen DINOv3 linear layers of CHMv2.

LoRALinear(x) = base(x) + scale * B(A(x)), base frozen, A (r x in) Kaiming-
uniform, B (out x r) zero-initialized, so at init the layer equals the base
layer exactly. scale = alpha / r (alpha defaults to r, i.e. scale 1).
"""

import math

import torch
import torch.nn as nn

DINOV3_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float = None):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = (alpha if alpha is not None else rank) / rank
        self.enabled = True

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            out = out + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale
        return out


def apply_lora(layers: nn.ModuleList, rank: int, last_n: int, targets=DINOV3_TARGETS, alpha: float = None) -> int:
    """Wrap the target nn.Linear modules of the last `last_n` transformer
    layers in LoRALinear. Returns the number of LoRA parameters added."""
    n_params = 0
    for layer in layers[len(layers) - last_n:]:
        for parent in list(layer.modules()):
            for name, child in list(parent.named_children()):
                if name in targets and isinstance(child, nn.Linear):
                    lora = LoRALinear(child, rank, alpha).to(child.weight.device, child.weight.dtype)
                    setattr(parent, name, lora)
                    n_params += lora.lora_A.numel() + lora.lora_B.numel()
    return n_params


def set_lora_enabled(module: nn.Module, enabled: bool):
    for m in module.modules():
        if isinstance(m, LoRALinear):
            m.enabled = enabled
