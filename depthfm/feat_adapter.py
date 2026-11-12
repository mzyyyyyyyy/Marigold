"""Feature-space adapter for the frozen DINOv3 tokens of CHMv2 (strategy 2:
SR4IR with the SR moved from pixel space to after the backbone).

One residual block per DPT tap (DINOv3 layers 6, 12, 18, 24):
  f -> f + conv1x1(C->r) GELU conv3x3 GELU conv3x3 GELU conv1x1(r->C)
  c -> c + Linear(C->r) GELU Linear(r->C)          (cls token, DPT readout)
The last layer of each branch is zero-initialized, so at init the adapter is
the identity and the model equals the plain (bilinear) baseline.
"""

import torch
import torch.nn as nn


class TapAdapter(nn.Module):
    def __init__(self, dim: int = 1024, hidden: int = 256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden, dim, 1),
        )
        self.cls = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        for last in (self.body[-1], self.cls[-1]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, f: torch.Tensor, c: torch.Tensor):
        return f + self.body(f), c + self.cls(c)


class FeatAdapter(nn.Module):
    def __init__(self, n_taps: int = 4, dim: int = 1024, hidden: int = 256):
        super().__init__()
        self.taps = nn.ModuleList([TapAdapter(dim, hidden) for _ in range(n_taps)])

    def forward(self, feature_maps, cls_tokens):
        out = [t(f, c) for t, f, c in zip(self.taps, feature_maps, cls_tokens)]
        return [o[0] for o in out], [o[1] for o in out]


def build_feat_adapter(cfg: dict) -> FeatAdapter:
    return FeatAdapter(n_taps=cfg.get("n_taps", 4), dim=cfg.get("dim", 1024), hidden=cfg.get("hidden", 256))
