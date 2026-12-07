"""Exact area averaging from the 4x Landsat grid (ub12's output grid) to the
3x Landsat grid (the ~5 m time-series grid). Both grids share the Landsat
origin, so every 4 fine pixels cover exactly 3 coarse pixels along an axis:

    coarse 0 = 3/4 f0 + 1/4 f1
    coarse 1 = 1/2 f1 + 1/2 f2
    coarse 2 = 1/4 f2 + 3/4 f3

(the fraction of each fine pixel inside the coarse one, normalised). Applied
separably along both axes. All weights are >= 0 and sum to 1, so the operator
keeps h >= 0 and keeps any bound on h_t - h_{t-1} (it is linear). A NaN in a
contributing fine pixel makes the coarse pixel NaN.

Used for the model output in training, for the teacher pseudo-label rasters,
and for the ub12 baseline evaluated on the 5 m grid, so all three see the
same operator.
"""

import numpy as np
import torch

_W = np.array([[0.75, 0.25, 0.0, 0.0],
               [0.0, 0.5, 0.5, 0.0],
               [0.0, 0.0, 0.25, 0.75]])


def down43_np(x: np.ndarray) -> np.ndarray:
    """(..., 4h, 4w) -> (..., 3h, 3w), float64 accumulation, float32 out."""
    *lead, H, W = x.shape
    assert H % 4 == 0 and W % 4 == 0, f"fine shape {H}x{W} not divisible by 4"
    x = x.astype(np.float64, copy=False).reshape(*lead, H // 4, 4, W // 4, 4)
    y = np.einsum("pi,...aibj,qj->...apbq", _W, x, _W, optimize=True)
    return y.reshape(*lead, 3 * (H // 4), 3 * (W // 4)).astype(np.float32)


def down43(x: torch.Tensor) -> torch.Tensor:
    """Torch version of down43_np, differentiable, for (..., 4h, 4w)."""
    *lead, H, W = x.shape
    assert H % 4 == 0 and W % 4 == 0, f"fine shape {H}x{W} not divisible by 4"
    w = torch.as_tensor(_W, dtype=x.dtype, device=x.device)
    x = x.reshape(*lead, H // 4, 4, W // 4, 4)
    y = torch.einsum("pi,...aibj,qj->...apbq", w, x, w)
    return y.reshape(*lead, 3 * (H // 4), 3 * (W // 4))
