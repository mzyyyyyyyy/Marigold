"""Time-series canopy-height model (doc/time_series_chm_design.md section 4).

13 yearly Landsat images in, 13 yearly height maps out, on top of a
CHMv2Height initialised from ub12:

  1. backbone: every year through the same DINOv3 (shared weights), year by
     year under gradient checkpointing -> 4 feature levels (B, T, C, h, w).
  2. temporal mixing, one module per level: each token position is a length-T
     sequence; Linear C->256, + learnable year embedding, Transformer
     (n_layers, 8 heads) along the years only, Linear 256->C zero-initialised,
     added back as a residual (z~ = z + dz). Invalid years are key-padding
     masked. cls tokens unchanged.
  3. shared DPT neck per year: F_t = head.forward_features(z~_t) at the ub12
     output grid (4x Landsat).
  4. height head: h_anchor = ub12's own depth head on F_anchor (same resize
     as CHMv2Height.from_tokens). Its output is a weighted mean of positive
     depth bins, so h >= 0 already.
  5. change head: [F_{t-1}, F_t, F_t - F_{t-1}] -> 3x3 convs + ReLU -> one
     channel a_t per adjacent pair (last conv zero-initialised). a_t > 0 means
     growth from t-1 to t in both directions. With g = g_max (3 m/yr),
     a+ = max(a, 0), a- = min(a, 0):
       after the anchor:  h_t     = h_{t-1} + g (1 - exp(-a+ / g)) - h_{t-1} (1 - exp(a- / h_{t-1}))
       up to the anchor:  h_{t-1} = h_t - m (1 - exp(-a+ / m)) - a-,   m = min(h_t, g)
     so h_t - h_{t-1} <= g and h >= 0 by construction, a_t = 0 gives exactly
     h_t = h_{t-1}, and dh/da = +-1 at a = 0 for every height (user's choice,
     2026-11-24, replacing the doc's sigmoid / softplus form, whose slope at
     a = 0 is ~h for small h, i.e. ~0.01 on bare ground). Growth saturates
     at g; a drop is bounded by the current height going forward and linear
     in a going back (earlier heights may be arbitrarily larger).
  6. output: (B, T, 4h, 4w) on the ub12 grid, and its exact 4->3 area average
     (B, T, 3h, 3w) on the 5 m grid (src/util/ts_grid.py), which keeps both
     constraints (linear, non-negative weights summing to 1).

With both zero-initialised layers, every year equals ub12's prediction for
the anchor year's image.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from depthfm.chmv2 import CHMv2Height
from src.util.ts_grid import down43


class TemporalMixer(nn.Module):
    def __init__(self, channels: int, n_years: int, d_model: int = 256, n_layers: int = 2, n_heads: int = 8):
        super().__init__()
        self.in_proj = nn.Linear(channels, d_model)
        self.year_emb = nn.Parameter(torch.randn(n_years, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4 * d_model, dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, channels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, z: torch.Tensor, pad: torch.Tensor = None) -> torch.Tensor:
        """z: (B, T, C, h, w); pad: (B, T, h, w) bool, True = ignore that year
        at that position. Returns z + dz."""
        B, T, C, h, w = z.shape
        s = z.permute(0, 3, 4, 1, 2).reshape(B * h * w, T, C)
        s = self.in_proj(s) + self.year_emb
        mask = None
        if pad is not None:
            mask = pad.permute(0, 2, 3, 1).reshape(B * h * w, T)
            mask = mask & ~mask.all(1, keepdim=True)  # a fully masked row would give NaN
        s = self.out_proj(self.norm(self.encoder(s, src_key_padding_mask=mask)))
        dz = s.reshape(B, h, w, T, C).permute(0, 3, 4, 1, 2)
        return z + dz


class ChangeHead(nn.Module):
    def __init__(self, channels: int, width: int = 128, n_layers: int = 3):
        super().__init__()
        layers, c = [], 3 * channels
        for i in range(n_layers - 1):
            layers += [nn.Conv2d(c, width, 3, padding=1), nn.ReLU(inplace=True)]
            c = width
        last = nn.Conv2d(c, 1, 3, padding=1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*layers, last)

    def forward(self, f_prev, f_cur):
        return self.net(torch.cat([f_prev, f_cur, f_cur - f_prev], 1))


class TimeSeriesCHM(nn.Module):
    LS_TO_INTERNAL = 4  # ub12's output grid = 4x Landsat

    def __init__(self, base: CHMv2Height, n_years: int, anchor_idx: int, d_model: int = 256,
                 n_layers: int = 2, n_heads: int = 8, change_width: int = 128, change_layers: int = 3,
                 g_max: float = 3.0, eps: float = 1e-4, grad_ckpt: bool = True,
                 change_param: str = "exp", a_bound: float = 0.0):
        super().__init__()
        assert base.upsample_input and base.input_scale == 2 and base.upsample_head is None, \
            "expects ub12's CHMv2Height (upsample_input, input_scale 2, no upsample_head)"
        self.base = base
        self.T, self.anchor = n_years, anchor_idx
        self.g, self.eps, self.grad_ckpt = float(g_max), float(eps), grad_ckpt
        # change_param "exp": the slope-1 form above (default); "doc": the design
        # doc's sigmoid / softplus form (kept for the controlled comparison).
        # a_bound > 0: a = a_bound * tanh(a_raw / a_bound) (|a| < a_bound).
        assert change_param in ("exp", "doc"), change_param
        self.change_param, self.a_bound = change_param, float(a_bound)
        cfg = base.model.config
        c_bb = cfg.backbone_config.hidden_size
        n_levels = len(cfg.backbone_config.out_indices) if hasattr(cfg.backbone_config, "out_indices") else 4
        self.mixers = nn.ModuleList(TemporalMixer(c_bb, n_years, d_model, n_layers, n_heads) for _ in range(n_levels))
        c_neck = base.model.head.conv_depth.head[0].in_channels
        self.change_head = ChangeHead(c_neck, change_width, change_layers)

    # -- pieces (each checkpointed per year / per pair) --
    def _ckpt(self, fn, *args):
        if self.grad_ckpt and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _backbone(self, x01, size):
        fm, cls, meta = self.base.tokens(x01, size)
        return (*fm, *cls)

    def _neck(self, ph, pw, *tensors):
        n = len(tensors) // 2
        return self.base.model.head.forward_features(list(zip(tensors[:n], tensors[n:])), ph, pw)

    def _height(self, feats, H, W, size):
        """ub12's depth head on fused features (CHMv2Height.from_tokens, no pad)."""
        m = self.base.model
        depth = m.features_to_depth(m.head.conv_depth(feats))
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)
        if tuple(depth.shape[-2:]) != (H, W):
            depth = F.interpolate(depth, size=(H, W), mode="bilinear", align_corners=False)
        if tuple(depth.shape[-2:]) != tuple(size):
            depth = F.interpolate(depth, size=size, mode="bilinear", align_corners=False)
        return depth

    # Both branches are written with clamped a (exp arguments <= 0), so the
    # inactive branch never produces inf / NaN in the forward or the gradient.
    def _step_fwd(self, h_prev, a):
        g, e = self.g, self.eps
        ap, an = a.clamp(min=0), a.clamp(max=0)
        grow = g * -torch.expm1(-ap / g)                                   # [0, g)
        drop = h_prev * -torch.expm1(an / h_prev.clamp(min=e))            # [0, h_prev)
        return h_prev + grow - drop

    def _step_bwd(self, h_cur, a):
        g, e = self.g, self.eps
        ap, an = a.clamp(min=0), a.clamp(max=0)
        m = h_cur.clamp(max=g)
        grow = m * -torch.expm1(-ap / m.clamp(min=e))                     # [0, min(h_cur, g))
        return h_cur - grow - an                                           # -an = |drop| >= 0

    def _step_fwd_doc(self, h_prev, a):
        g, e = self.g, self.eps
        r = (h_prev / (h_prev + g)).clamp(e, 1 - e)
        return (h_prev + g) * torch.sigmoid(a + torch.logit(r))

    def _step_bwd_doc(self, h_cur, a):
        g, e = self.g, self.eps
        y = h_cur.clamp(max=g).clamp(min=e)
        return F.relu(h_cur - g) + F.softplus(-a + y + torch.log(-torch.expm1(-y)))  # softplus^-1(y)

    def integrate(self, h_anchor, a):
        """h_anchor (B, 1, H, W), a (B, T-1, H, W) (a[:, t-1] for pair t-1 -> t)
        -> h (B, T, H, W)."""
        fwd, bwd = ((self._step_fwd, self._step_bwd) if self.change_param == "exp"
                    else (self._step_fwd_doc, self._step_bwd_doc))
        hs = [None] * self.T
        hs[self.anchor] = h_anchor[:, 0]
        for t in range(self.anchor, 0, -1):
            hs[t - 1] = bwd(hs[t], a[:, t - 1])
        for t in range(self.anchor + 1, self.T):
            hs[t] = fwd(hs[t - 1], a[:, t - 1])
        return torch.stack(hs, 1)

    def forward(self, x01: torch.Tensor, ls_valid: torch.Tensor = None):
        """x01: (B, T, 3, h, w) Landsat in [0, 1]; ls_valid: (B, T, h, w) bool.
        Returns dict h4 (B, T, 4h, 4w) and h5 (B, T, 3h, 3w), metres."""
        B, T, _, h, w = x01.shape
        assert T == self.T
        size = (self.LS_TO_INTERNAL * h, self.LS_TO_INTERNAL * w)
        H, W = 2 * size[0], 2 * size[1]  # model input (input_scale 2)
        P = CHMv2Height.PATCH
        assert H % P == 0 and W % P == 0, "Landsat patch must be even (token grid)"
        ph, pw = H // P, W // P

        outs = [self._ckpt(self._backbone, x01[:, t], size) for t in range(T)]
        n = len(outs[0]) // 2
        fms = [torch.stack([o[l] for o in outs], 1) for l in range(n)]      # (B, T, C, ph, pw)
        cls = [[o[n + l] for o in outs] for l in range(n)]                  # per level: T x (B, C)

        pad = None
        if ls_valid is not None:  # token = (2 x 2) Landsat px; valid if >= half of them are
            v = F.avg_pool2d(ls_valid.float().flatten(0, 1)[:, None], kernel_size=h // ph).view(B, T, ph, pw)
            pad = v < 0.5
        fms = [self.mixers[l](fms[l], pad) for l in range(n)]

        feats = [self._ckpt(lambda *ts: self._neck(ph, pw, *ts), *[f[:, t] for f in fms], *[c[t] for c in cls])
                 for t in range(T)]
        assert tuple(feats[0].shape[-2:]) == size, f"fused features {tuple(feats[0].shape[-2:])} != {size}"

        h_anchor = self._height(feats[self.anchor], H, W, size)
        a = torch.cat([self._ckpt(self.change_head, feats[t - 1], feats[t]) for t in range(1, T)], 1)
        if self.a_bound > 0:
            a = self.a_bound * torch.tanh(a / self.a_bound)
        h4 = self.integrate(h_anchor, a)
        return {"h4": h4, "h5": down43(h4), "a": a}

    @torch.no_grad()
    def find_unused_trainable_params(self, h: int = 8) -> list:
        """Dummy fwd/bwd (as CHMv2Height's); names of trainable params with no grad."""
        self.zero_grad(set_to_none=True)
        with torch.enable_grad():
            dev = next(self.parameters()).device
            x = torch.rand(1, self.T, 3, h, h, device=dev)
            self(x)["h5"].sum().backward()
        names = [n for n, p in self.named_parameters() if p.requires_grad and p.grad is None]
        self.zero_grad(set_to_none=True)
        return names


class SingleYearCHM(nn.Module):
    """Control for TimeSeriesCHM (model.temporal: false): ub12's CHMv2Height
    fine-tuned on the anchor year only, same data / grid / recipe, no temporal
    modules. Every year's output is the anchor-year map, so the evaluation code
    runs unchanged; train it with loss.pseudo_weight 0 and loss.drop_lambda 0
    (L_lidar only)."""

    LS_TO_INTERNAL = 4

    def __init__(self, base: CHMv2Height, n_years: int, anchor_idx: int):
        super().__init__()
        self.base, self.T, self.anchor = base, n_years, anchor_idx

    def forward(self, x01: torch.Tensor, ls_valid: torch.Tensor = None):
        B, T, _, h, w = x01.shape
        h4 = self.base(x01[:, self.anchor], target_size=(4 * h, 4 * w))           # (B, 1, 4h, 4w)
        h4 = h4.expand(B, T, 4 * h, 4 * w)
        return {"h4": h4, "h5": down43(h4), "a": torch.zeros(B, T - 1, 4 * h, 4 * w, device=x01.device)}

    @torch.no_grad()
    def find_unused_trainable_params(self, h: int = 8) -> list:
        self.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = torch.rand(1, self.T, 3, h, h, device=next(self.parameters()).device)
            self(x)["h5"].sum().backward()
        names = [n for n, p in self.named_parameters() if p.requires_grad and p.grad is None]
        self.zero_grad(set_to_none=True)
        return names


def build_ts_chm(cfg, input_mean, input_std, n_years, anchor_idx, device="cpu"):
    """ub12 CHMv2Height (backbone/neck/head from its best.pth, same freezing as
    its config) wrapped in TimeSeriesCHM."""
    m = cfg.model
    base = CHMv2Height(model_id=m.chmv2_model_id, mean=input_mean, std=input_std, pretrained=False,
                       freeze_backbone=m.get("freeze_backbone", True), upsample_input=True,
                       input_scale=m.get("input_scale", 2), unfreeze_last_n=m.get("unfreeze_last_n", 12))
    ckpt = torch.load(m.init_ckpt, map_location="cpu", weights_only=False)
    base.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    if not m.get("temporal", True):
        return SingleYearCHM(base, n_years, anchor_idx).to(device)
    return TimeSeriesCHM(base, n_years, anchor_idx, d_model=m.get("temporal_dim", 256),
                         n_layers=m.get("temporal_layers", 2), n_heads=m.get("temporal_heads", 8),
                         change_width=m.get("change_width", 128), change_layers=m.get("change_layers", 3),
                         g_max=m.get("g_max", 3.0), eps=m.get("eps", 1e-4),
                         grad_ckpt=m.get("grad_ckpt", True), change_param=m.get("change_param", "exp"),
                         a_bound=m.get("a_bound", 0.0)).to(device)
