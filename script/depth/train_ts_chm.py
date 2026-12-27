"""
Time-series CHM training (doc/time_series_chm_design.md sections 4, 5, 7):
13 yearly Landsat images -> 13 yearly height maps on the 5 m grid, model
depthfm/ts_chm.py initialised from ub12, data from make_dataset_time.py.

  L = lidar_weight * L_lidar + pseudo_weight * L_pseudo + drop_lambda * L_drop
    L_lidar  Huber(delta) on the anchor year (2023) vs the LiDAR label, mean over valid px
    L_pseudo Huber(delta) vs the frozen ub12 teacher on the other 12 years
             (precomputed whole-scene Hann maps), mean over valid px per year, then over years
  Pseudo-label-only training (2026-12-07: the 7,55 label shows the state of
  ~end of 2020, not 2023, see ts_losses): loss.lidar_weight=0
  loss.pseudo_anchor=true loss.pseudo_mode=abs eval.select_metric=loss, i.e.
  L_pseudo on all 13 years and no label anywhere in training or selection.
    L_drop   mean log(1 + D_t / c), D_t = max(h_{t-1} - h_t, 0) over the 12 year pairs

Same training / logging recipe as train_baseline_chmv2.py: SLURM-env DDP, the
same max_iter / period scaling, rank0 wandb + tensorboard, best.pth by the
anchor-year val R2 on a rotating 10% val window, final full test from best.pth
(test_metrics.json), persistent train workers + num_workers=0 evaluation.

Validation metrics (val/*; the same on the test set as test_final/*):
  r2 / rmse / mae              anchor year vs LiDAR (selects the checkpoint when eval.select_metric=r2)
  loss / loss_*                the training objective on the validation patches (selects the checkpoint
                               when eval.select_metric=loss, lowest wins)
  r2_stable / rmse_stable / mae_stable   anchor year vs LiDAR on "stable" px only: teacher within
                               eval.stable_thresh (3 m) of its anchor-year value in every year from
                               anchor - eval.stable_back (4) to the last year, where the label's date
                               does not matter; teacher_*_stable the same for the teacher
  pseudo_rmse                  other 12 years vs the teacher
  pseudo_anchor_rmse           anchor year vs the teacher
  pseudo_delta_rmse            same on the change from the anchor year, (h_t - h_a) vs (T_t - T_a)
  anchor_spike_abs             mean |h_a - (h_a-1 + h_a+1)/2| (anchor-year step; see spike_sums)
  other_spike_abs              same for the interior years not adjacent to the anchor
  anchor_spike_mid / _tall     signed anchor spike for px with neighbour mean 2-15 m / >= 20 m
  flatness                     median over px of std_t(h) / std_t(teacher)
  mean_abs_step                mean |h_t - h_{t-1}|
  rise_gt_gmax_frac            pixel-years rising > g_max (must be 0: code check)
  persist_decline_frac         px with >= 4 consecutive years each dropping > 0.3 m
  sig_decline_frac             px whose total drop (sum of D_t) > 5 m
and the same on the same patches for the references: teacher_* (raw per-year
ub12, Hann whole scene), bma_* (teacher + version B), and ub12_r2/rmse/mae
(ub12 itself run patch-wise on the anchor year, i.e. the same protocol as
the model; enabled by eval.ub12_reference).

Control (model.temporal false, depthfm/ts_chm.py SingleYearCHM): ub12 fine-tuned
on the anchor year only, run with --set model.temporal=false loss.pseudo_weight=0
loss.drop_lambda=0.

Optimizer: ub12's AdamW + cosine schedule and param groups, plus a third group
for the new zero-initialised modules with a linear warmup over
optimizer.new_module_warmup optimizer steps.

Usage (multi-GPU):  RUN_NAME=ts_chm-7-55 sbatch --nodes=8 script/depth/train_ts_chm.sh
Single GPU:         python script/depth/train_ts_chm.py --config config/ts_chm-7-55.yaml --output_dir ...
"""

import argparse
import json
import logging
import os
import pickle
import random
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import wandb
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from depthfm.chmv2 import CHMv2Height
from depthfm.ts_chm import build_ts_chm
from src.util.config_util import recursive_load_config
from src.util.logging_util import config_logging, init_wandb, tb_logger
from src.util.ts_dataset import SizeSyncedSampler, TimeSeriesPatchDataset
from src.util.ts_grid import down43
from train_baseline_chmv2 import (_maybe_no_sync, _raw, compute_metrics, compute_metrics_by_range,
                                  load_checkpoint, save_checkpoint)


def input_mean_std(d):
    with open(d.input_stats_file) as f:
        s = json.load(f)[str(d.stats_year)]
    return s["mean"], s["std"]


def build_ub12(cfg, mean, std, device):
    m = CHMv2Height(model_id=cfg.model.chmv2_model_id, mean=mean, std=std, pretrained=False,
                    freeze_backbone=False, upsample_input=True, input_scale=cfg.model.get("input_scale", 2))
    ckpt = torch.load(cfg.model.init_ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    return m.requires_grad_(False).eval().to(device)


# -------------------------------------------------------------------------
# Losses
# -------------------------------------------------------------------------

def masked_huber(pred, target, mask, delta):
    """Mean Huber over mask (pred, target, mask same shape); 0 if mask empty."""
    e = F.huber_loss(pred, target, reduction="none", delta=delta)
    m = mask.float()
    return (e * m).sum() / m.sum().clamp(min=1.0), m.sum() > 0


def ts_losses(h5, batch, anchor, lc):
    """h5 (B, T, H, W); batch tensors on device. Returns (total, parts).

    loss.pseudo_mode "abs" (default): L_pseudo on levels, h_t vs T_t.
    "delta": L_pseudo on the change from the anchor year, (h_t - h_a) vs
    (T_t - T_a), px valid in both teacher years, so the level is set by LiDAR
    alone and the teacher only supplies the year-to-year changes (fix for the
    2023 step: LiDAR and teacher levels differ by height class, e.g. LiDAR
    ~0.5 m lower at 2-10 m and ~0.5 m higher at 20-25 m on 7,55, which the abs
    loss forces into the 2022->2023 / 2023->2024 changes).

    loss.lidar_weight (default 1) scales L_lidar; loss.pseudo_anchor (default
    false) also puts the anchor year into L_pseudo (abs mode). Both together,
    lidar_weight 0 + pseudo_anchor true, give pseudo-label-only training: the
    7,55 label turned out to show the state of ~end of 2020 (clear-cuts the
    teacher dates 2021-2023 are still forest in it), so the anchor learned to
    output the pre-cut height from the other years' images (7,54, 2026-12-07);
    L_lidar is then still computed and logged, with no gradient."""
    B, T = h5.shape[:2]
    w_lidar = float(lc.get("lidar_weight", 1.0))
    with torch.set_grad_enabled(w_lidar > 0 and torch.is_grad_enabled()):
        l_lidar, _ = masked_huber(h5[:, anchor], batch["chm"][:, 0], batch["chm_valid"][:, 0], lc.huber_delta)
    mode = lc.get("pseudo_mode", "abs")
    assert mode in ("abs", "delta"), mode
    with_anchor = bool(lc.get("pseudo_anchor", False))
    assert mode == "abs" or (w_lidar > 0 and not with_anchor), \
        "delta mode takes its level from the label: needs lidar_weight > 0 and pseudo_anchor false"
    tp, tv = batch["pseudo"], batch["pseudo_valid"]
    per_year = []
    for t in range(T):
        if t == anchor and not with_anchor:
            continue
        if mode == "abs":
            l, ok = masked_huber(h5[:, t], tp[:, t], tv[:, t], lc.huber_delta)
        else:
            l, ok = masked_huber(h5[:, t] - h5[:, anchor], tp[:, t] - tp[:, anchor], tv[:, t] & tv[:, anchor],
                                 lc.huber_delta)
        if ok:
            per_year.append(l)
    l_pseudo = torch.stack(per_year).mean() if per_year else h5.sum() * 0.0
    if T > 1:
        drop = F.relu(h5[:, :-1] - h5[:, 1:])
        l_drop = torch.log1p(drop / float(lc.drop_c)).mean()
    else:  # single year: no year-to-year drop (the mean of an empty tensor would be NaN)
        l_drop = h5.sum() * 0.0
    total = w_lidar * l_lidar + float(lc.pseudo_weight) * l_pseudo + float(lc.drop_lambda) * l_drop
    return total, {"loss_lidar": l_lidar, "loss_pseudo": l_pseudo, "loss_drop": l_drop}


# -------------------------------------------------------------------------
# Temporal monitoring metrics
# -------------------------------------------------------------------------

# trainer.bf16 (default false): bf16 autocast for the time-series model's
# forward, in training and validation (2026-12-25, single RTX 5090: ~2.7x
# faster, 360 px peak 21 -> 14 GiB). Weights, optimizer and losses stay fp32
# (h5 is cast back with .float()); the ub12 reference is always fp32.
BF16 = False


def _amp():
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16)


SPIKE_KEYS = ("sp_a_abs", "sp_a_n", "sp_o_abs", "sp_o_n", "sp_a_mid", "sp_a_mid_n", "sp_a_tall", "sp_a_tall_n")
STAT_KEYS = ("n_px", "abs_step", "n_steps", "rise", "persist", "sig") + SPIKE_KEYS


def spike_sums(h, mask, anchor):
    """Anchor-year step monitor (2026-11-30: on 7,54 the abs-loss model's 2023
    sat ~1 m below its neighbours at 2-15 m and up to +1.2 m above at > 20 m).
    spike_t = h_t - (h_{t-1} + h_{t+1}) / 2 for interior years; sums of |spike|
    at the anchor and at the other years not adjacent to it (the anchor's
    neighbours inherit its step), and of the signed anchor spike for px whose
    neighbour mean is 2-15 m (mid) or >= 20 m (tall)."""
    s = dict.fromkeys(SPIKE_KEYS, 0.0)
    T = h.shape[0]
    if anchor is None or not 0 < anchor < T - 1:
        return s
    nb = ((h[:-2] + h[2:]) / 2)[:, mask]
    sp = h[1:-1][:, mask] - nb
    a = anchor - 1
    oth = [i for i in range(T - 2) if abs(i - a) > 1]
    mid = (nb[a] >= 2) & (nb[a] < 15)
    tall = nb[a] >= 20
    s.update(sp_a_abs=float(sp[a].abs().sum()), sp_a_n=float(sp.shape[1]),
             sp_o_abs=float(sp[oth].abs().sum()), sp_o_n=float(sp[oth].numel()),
             sp_a_mid=float(sp[a][mid].sum()), sp_a_mid_n=float(mid.sum()),
             sp_a_tall=float(sp[a][tall].sum()), sp_a_tall_n=float(tall.sum()))
    return s


def temporal_sums(h, mask, g_max, ref=None, stride=3, anchor=None):
    """h (T, H, W) metres (CPU float), mask (H, W) bool. Additive sums for the
    monitoring metrics, plus per-px std ratios vs ref (subsampled) for the
    flatness median."""
    d = h[1:] - h[:-1]
    dm = d[:, mask]
    drop = F.relu(-dm)
    run = torch.zeros(dm.shape[1])
    maxrun = torch.zeros(dm.shape[1])
    for t in range(dm.shape[0]):
        run = (run + 1) * (dm[t] < -0.3).float()
        maxrun = torch.maximum(maxrun, run)
    s = {"n_px": float(mask.sum()), "abs_step": float(dm.abs().sum()), "n_steps": float(dm.numel()),
         "rise": float((dm > g_max + 1e-3).sum()), "persist": float((maxrun >= 4).sum()),
         "sig": float((drop.sum(0) > 5.0).sum()), **spike_sums(h, mask, anchor)}
    ratios = None
    if ref is not None:
        sub = mask[::stride, ::stride]
        sh = h[:, ::stride, ::stride].std(0, unbiased=False)[sub]
        sr = ref[:, ::stride, ::stride].std(0, unbiased=False)[sub]
        ok = sr > 1e-6
        ratios = (sh[ok] / sr[ok]).numpy()
    return s, ratios


def finish_temporal(sums, ratios, prefix):
    out = {f"{prefix}mean_abs_step": sums["abs_step"] / max(sums["n_steps"], 1),
           f"{prefix}rise_gt_gmax_frac": sums["rise"] / max(sums["n_steps"], 1),
           f"{prefix}persist_decline_frac": sums["persist"] / max(sums["n_px"], 1),
           f"{prefix}sig_decline_frac": sums["sig"] / max(sums["n_px"], 1)}
    if sums.get("sp_a_n"):
        out.update({f"{prefix}anchor_spike_abs": sums["sp_a_abs"] / sums["sp_a_n"],
                    f"{prefix}other_spike_abs": sums["sp_o_abs"] / max(sums["sp_o_n"], 1),
                    f"{prefix}anchor_spike_mid": sums["sp_a_mid"] / max(sums["sp_a_mid_n"], 1),
                    f"{prefix}anchor_spike_tall": sums["sp_a_tall"] / max(sums["sp_a_tall_n"], 1)})
    if ratios is not None and len(ratios):
        out[f"{prefix}flatness"] = float(np.median(np.concatenate(ratios)))
    return out


def _add(acc, s):
    for k in STAT_KEYS:
        acc[k] = acc.get(k, 0.0) + s[k]


# -------------------------------------------------------------------------
# Validation
# -------------------------------------------------------------------------

def _vis_rgb(img):  # (3, h, w) in [-1, 1]
    return ((img.float().cpu().clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy()


def make_vis_figure(samples, years, vmax):
    n = len(samples)
    cols = ["Landsat 2023", "GT 2023", "Pred 2023", f"Pred {years[0]}", f"Pred {years[-1]}", "Patch mean (m)"]
    fig, axes = plt.subplots(n, len(cols), figsize=(4 * len(cols), 4 * n))
    axes = np.atleast_2d(axes)
    for r, s in enumerate(samples):
        for c, key in enumerate(["rgb", "gt", "pred_a", "pred_first", "pred_last"]):
            ax = axes[r, c]
            if key == "rgb":
                ax.imshow(s[key])
            else:
                im = ax.imshow(s[key], cmap="plasma", vmin=0, vmax=vmax)
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.axis("off")
        ax = axes[r, -1]
        for k, style in (("traj_pred", "-o"), ("traj_teacher", "--"), ("traj_bma", ":")):
            if s.get(k) is not None:
                ax.plot(years, s[k], style, label=k[5:], ms=3)
        ax.legend(fontsize=7)
        if r == 0:
            for c, t in enumerate(cols):
                axes[0, c].set_title(t, fontsize=10)
    plt.tight_layout()
    return fig


# Pixel-level anchor-year bias (prediction - label, m) per label height bin
# (2026-12-25): ub12 and TSD compress tall canopy (7,54: label 30-33 m ->
# ub12 22.6 / TSD 24.4 m, 36-40 m -> 23.7 / 25.5 m; no prediction above
# 31.5 m), smoothly from ~22 m up, not a hard clamp. The p75 patch groups of
# compute_metrics_by_range cannot show this; these bins can.
TALL_BINS = ((20.0, 25.0), (25.0, 30.0), (30.0, 35.0), (35.0, 1e9))


def tall_bias(P, gt_all):
    out = {}
    preds = {"": torch.cat(P["pred"])}
    if P["teacher_a"]:
        preds["teacher_"] = torch.cat(P["teacher_a"])
    if P["ub12"]:
        preds["ub12_"] = torch.cat(P["ub12"])
    for lo, hi in TALL_BINS:
        k = (gt_all >= lo) & (gt_all < hi)
        tag = f"gt{int(lo)}-{int(hi)}" if hi < 1e8 else f"gt{int(lo)}+"
        out[f"n_px_{tag}"] = float(k.sum())
        if k.sum() == 0:
            continue
        for n, p in preds.items():
            out[f"{n}bias_{tag}"] = float((p[k] - gt_all[k]).mean())
    for n, p in preds.items():
        out[f"{n}pred_p999"] = float(np.percentile(p.float().numpy(), 99.9))
    out["gt_p999"] = float(np.percentile(gt_all.float().numpy(), 99.9))
    return out


@torch.no_grad()
def validate(model, dataset, device, anchor, g_max, years, ub12=None, val_offset=0, full=False,
             n_vis=4, global_rank=0, world_size=1, is_distributed=False, range_edges=None, flat_stride=3,
             vmax=30.0, group=None, loss_cfg=None, stable_thresh=3.0, stable_back=4):
    raw = _raw(model)
    raw.eval()
    # Without teacher rasters (dataset.load_pseudo false) there are no teacher_*,
    # *_stable, pseudo_* or temporal metrics; with one year no temporal metrics.
    with_teacher = bool(getattr(dataset, "load_pseudo", True))
    temporal_metrics = with_teacher and len(years) > 1
    n_total = len(dataset)
    if full:
        indices = list(range(n_total))
    else:
        k = max(1, n_total // 10)
        indices = [(val_offset + i) % n_total for i in range(k)]
    local = indices[global_rank::world_size] if is_distributed else indices
    loader = DataLoader(Subset(dataset, local), batch_size=1, shuffle=False, num_workers=0)

    P = {k: [] for k in ("pred", "gt", "teacher_a", "bma_a", "ub12", "group", "pred_s", "gt_s", "teacher_s")}
    vloss = {}  # sums of the training objective and its parts over patches, "n" = patch count
    sums = {"": {}, "teacher_": {}, "bma_": {}}
    ratios = {"": [], "bma_": []}
    # squared error, count vs teacher (non-anchor years): levels ("", "bma_")
    # and changes from the anchor year ("d", "bma_d")
    pse = {"": [0.0, 0.0], "bma_": [0.0, 0.0], "d": [0.0, 0.0], "bma_d": [0.0, 0.0], "a": [0.0, 0.0]}
    vis = []
    for batch in tqdm(loader, desc="Validation", leave=False, disable=(global_rank != 0)):
        batch = {k: v.squeeze(0).to(device) for k, v in batch.items()}
        x01 = (batch["image"] + 1) / 2
        with _amp():
            h5 = raw(x01, batch["ls_valid"])["h5"]
        h5 = h5.float()
        if loss_cfg is not None:
            tot, parts = ts_losses(h5, batch, anchor, loss_cfg)
            for k, v in (("loss", tot), *parts.items()):
                vloss[k] = vloss.get(k, 0.0) + float(v)
            vloss["n"] = vloss.get("n", 0.0) + 1.0
        h5 = h5[0].cpu()                                                 # (T, H, W)
        gt, gv = batch["chm"][0, 0].cpu(), batch["chm_valid"][0, 0].cpu()
        teacher = batch["pseudo"][0].cpu()
        pv = batch["pseudo_valid"][0].cpu()
        bma = batch["ref_bma"][0].cpu() if "ref_bma" in batch else None
        P["pred"].append(h5[anchor][gv]); P["gt"].append(gt[gv])
        if with_teacher:
            P["teacher_a"].append(teacher[anchor][gv])
            lo = max(0, anchor - stable_back)
            st = gv & pv[lo:].all(0) & ((teacher[lo:] - teacher[anchor]).abs().amax(0) < stable_thresh)
            P["pred_s"].append(h5[anchor][st]); P["gt_s"].append(gt[st]); P["teacher_s"].append(teacher[anchor][st])
            ma = pv[anchor]
            pse["a"][0] += float(((h5[anchor] - teacher[anchor]) ** 2)[ma].sum())
            pse["a"][1] += float(ma.sum())
        if bma is not None:
            P["bma_a"].append(bma[anchor][gv])
        if ub12 is not None:
            h, w = x01.shape[-2:]
            u = ub12(x01[:, anchor], target_size=(4 * h, 4 * w))
            P["ub12"].append(down43(u)[0, 0].float().cpu()[gv])
        if range_edges is not None:
            p75 = float(np.percentile(gt.numpy(), 75))
            P["group"].append(int(np.digitize([p75], range_edges[1:-1])[0]))
        tmask = pv.all(0)
        others = [t for t in range(len(years)) if t != anchor]
        for name, h in (("", h5), ("bma_", bma)):
            if h is None or not temporal_metrics:
                continue
            m = pv[others] & torch.isfinite(h[others])
            pse[name][0] += float(((h[others] - teacher[others]) ** 2)[m].sum())
            pse[name][1] += float(m.sum())
            md = m & pv[anchor] & torch.isfinite(h[anchor])
            dd = (h[others] - h[anchor]) - (teacher[others] - teacher[anchor])
            pse[name + "d"][0] += float((dd ** 2)[md].sum())
            pse[name + "d"][1] += float(md.sum())
        for name, h, ref in (("", h5, teacher), ("teacher_", teacher, None), ("bma_", bma, teacher)):
            if h is None or not temporal_metrics:
                continue
            mm = tmask & torch.isfinite(h).all(0)
            s, r = temporal_sums(h, mm, g_max, ref, flat_stride, anchor)
            _add(sums[name], s)
            if r is not None:
                ratios[name].append(r)
        if len(vis) < n_vis:
            vis.append({"rgb": _vis_rgb(batch["image"][0, anchor]), "gt": gt.numpy(), "pred_a": h5[anchor].numpy(),
                        "pred_first": h5[0].numpy(), "pred_last": h5[-1].numpy(),
                        "traj_pred": h5.mean((1, 2)).numpy(),
                        "traj_teacher": teacher.mean((1, 2)).numpy() if with_teacher else None,
                        "traj_bma": None if bma is None else bma.mean((1, 2)).numpy()})
    model.train()

    payload = (P, sums, ratios, pse, vis, vloss)
    if is_distributed:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, payload, group=group)
        if global_rank != 0:
            return None, None
    else:
        gathered = [payload]
    P = {k: [x for g in gathered for x in g[0][k]] for k in gathered[0][0]}
    sums = {n: {} for n in gathered[0][1]}
    for g in gathered:
        for n, s in g[1].items():
            if s:
                _add(sums[n], s)
    ratios = {n: [r for g in gathered for r in g[2][n]] for n in gathered[0][2]}
    pse = {n: [sum(g[3][n][0] for g in gathered), sum(g[3][n][1] for g in gathered)] for n in gathered[0][3]}
    vis = [v for g in gathered for v in g[4]][:n_vis]
    vloss = {k: sum(g[5].get(k, 0.0) for g in gathered) for k in gathered[0][5]}

    gt_all = torch.cat(P["gt"])
    metrics = compute_metrics(torch.cat(P["pred"]), gt_all)
    if P["teacher_a"]:
        metrics.update({f"teacher_{k}": v for k, v in compute_metrics(torch.cat(P["teacher_a"]), gt_all).items()})
    if P["bma_a"]:
        metrics.update({f"bma_{k}": v for k, v in compute_metrics(torch.cat(P["bma_a"]), gt_all).items()})
    if P["ub12"]:
        metrics.update({f"ub12_{k}": v for k, v in compute_metrics(torch.cat(P["ub12"]), gt_all).items()})
    gt_s = torch.cat(P["gt_s"]) if P["gt_s"] else torch.zeros(0)
    if gt_s.numel() > 1:
        metrics["stable_frac"] = gt_s.numel() / max(gt_all.numel(), 1)
        metrics.update({f"{k}_stable": v for k, v in compute_metrics(torch.cat(P["pred_s"]), gt_s).items()})
        metrics.update({f"teacher_{k}_stable": v for k, v in compute_metrics(torch.cat(P["teacher_s"]), gt_s).items()})
    if vloss.get("n"):
        metrics.update({k: v / vloss["n"] for k, v in vloss.items() if k != "n"})
    if pse["a"][1]:
        metrics["pseudo_anchor_rmse"] = float(np.sqrt(pse["a"][0] / pse["a"][1]))
    for n in ("", "bma_"):
        if pse[n][1]:
            metrics[f"{n}pseudo_rmse"] = float(np.sqrt(pse[n][0] / pse[n][1]))
        if pse[n + "d"][1]:
            metrics[f"{n}pseudo_delta_rmse"] = float(np.sqrt(pse[n + "d"][0] / pse[n + "d"][1]))
    for n in sums:
        if sums[n]:
            metrics.update(finish_temporal(sums[n], ratios.get(n), n))
    if range_edges is not None:
        metrics.update(compute_metrics_by_range(P["pred"], P["gt"], P["group"], range_edges))
    metrics.update(tall_bias(P, gt_all))
    fig = make_vis_figure(vis, years, vmax) if vis else None
    return metrics, fig


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main():
    t_start = datetime.now()
    ap = argparse.ArgumentParser(description="Time-series CHM training")
    ap.add_argument("--config", default="config/ts_chm-7-55.yaml")
    ap.add_argument("--resume_run", default=None)
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--exit_after", type=int, default=-1, help="exit after X minutes")
    ap.add_argument("--add_datetime_prefix", action="store_true")
    ap.add_argument("--dist_timeout_min", type=float, default=5.0,
                    help="NCCL collective timeout, so a hung collective (e.g. the LUMI first-broadcast "
                         "connection race, job 24006926 attempt 1) fails fast and the launcher retries. Safe "
                         "only with --kernel_warmup: without it the first step's MIOpen tuning exceeded "
                         "ub12's 2 min (job 24004849)")
    ap.add_argument("--startup_timeout_min", type=float, default=10.0,
                    help="timeout of the default process group (startup only). Must cover the skew between "
                         "ranks finishing the kernel warm-up (one rank took 430 s in total on 1 GCD, 2026-11-25), "
                         "not the warm-up itself; logged as min/max warm-up time over ranks")
    ap.add_argument("--no_kernel_warmup", dest="kernel_warmup", action="store_false",
                    help="skip the per-rank MIOpen warm-up before DDP")
    ap.add_argument("--run_name", default=None, help="run dir / wandb name (default: config file name)")
    ap.add_argument("--stop_after_steps", type=int, default=0,
                    help="smoke tests: stop training after this many optimizer steps (the LR schedule still "
                         "follows max_iter), then run the final test as usual")
    ap.add_argument("--set", nargs="*", default=[], help="OmegaConf dotlist overrides, e.g. loss.drop_lambda=10")
    ap.add_argument("--eval_only", default=None,
                    help="checkpoint to score on the full test set (e.g. an earlier run's best.pth): no training, "
                         "writes test_metrics.json to the new run dir, no checkpoint saved")
    args = ap.parse_args()

    global_rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", 0)))
    world_size = int(os.environ.get("SLURM_NTASKS", os.environ.get("WORLD_SIZE", 1)))
    local_rank = int(os.environ.get("SLURM_LOCALID", os.environ.get("LOCAL_RANK", 0)))
    is_distributed = world_size > 1
    is_main = global_rank == 0
    if not is_main:
        sys.stdout = open(os.devnull, "w")
    if is_distributed:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        # Two process groups: the default one (startup: dir creation, wandb,
        # per-rank kernel warm-up skew) with --startup_timeout_min, and a
        # training group with --dist_timeout_min for DDP and every collective
        # of the training loop / evaluation, so a hung collective there fails
        # fast and the launcher retries.
        dist.init_process_group(backend="nccl", rank=global_rank, world_size=world_size,
                                timeout=timedelta(minutes=args.startup_timeout_min))
    torch.cuda.set_device(local_rank % torch.cuda.device_count())
    device = torch.device(f"cuda:{local_rank % torch.cuda.device_count()}")
    print(f"[rank {global_rank}/{world_size}] -> {device} ({torch.cuda.get_device_name(device)})",
          file=sys.stderr, flush=True)

    train_pg = None  # set after the kernel warm-up

    def _barrier():
        dist.barrier(group=train_pg, device_ids=[device.index])

    if is_distributed:
        _barrier()

    # ---- Config (same step scaling as train_baseline_chmv2.py) ----
    if args.resume_run is not None:
        out_dir_run = os.path.dirname(os.path.dirname(args.resume_run))
        cfg = OmegaConf.load(os.path.join(out_dir_run, "config.yaml"))
        job_name = os.path.basename(out_dir_run)
        total_scale = 1
    else:
        cfg = recursive_load_config(args.config)
        if args.set:
            cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.set))
        _REFERENCE_ACCUM_STEPS = 4
        eff = cfg.dataloader.get("effective_batch_size", cfg.dataloader.max_train_batch_size)
        accum = max(1, eff // cfg.dataloader.max_train_batch_size)
        total_scale = max(1, (accum * world_size) // _REFERENCE_ACCUM_STEPS)
        if total_scale > 1:
            cfg.max_iter = max(1, cfg.max_iter // total_scale)
            for k in ("validation_period", "save_period", "log_period"):
                cfg.trainer[k] = max(1, cfg.trainer[k] // total_scale)
        pure = args.run_name or os.path.basename(args.config).split(".")[0]
        job_name = f"{t_start.strftime('%y_%m_%d-%H_%M_%S')}-{pure}" if args.add_datetime_prefix else pure
        out_dir_run = os.path.join(args.output_dir or "./output", job_name)
        if is_main:
            os.makedirs(out_dir_run, exist_ok=False)
    out_dir_ckpt = os.path.join(out_dir_run, "checkpoint")
    global BF16
    BF16 = bool(cfg.trainer.get("bf16", False))

    if is_main:
        os.makedirs(out_dir_ckpt, exist_ok=True)
        config_logging(cfg.logging, out_dir=out_dir_run)
        if args.resume_run is None:
            with open(os.path.join(out_dir_run, "config.yaml"), "w") as f:
                OmegaConf.save(cfg, f)
            if total_scale > 1:
                logging.info(f"[scale] x{total_scale}: max_iter/validation_period/save_period/log_period = "
                             f"{cfg.max_iter}/{cfg.trainer.validation_period}/{cfg.trainer.save_period}/"
                             f"{cfg.trainer.log_period}")
        if not args.no_wandb:
            init_wandb(enable=True, config=OmegaConf.to_container(cfg, resolve=True), name=job_name, mode="online",
                       dir=out_dir_run, **{k: v for k, v in cfg.wandb.items() if k != "name"})
        else:
            init_wandb(enable=False)
        tb_logger.set_dir(os.path.join(out_dir_run, "tensorboard"))
    else:
        logging.basicConfig(level=logging.INFO)
    if is_distributed:
        _barrier()

    base_seed = int(cfg.dataloader.seed)

    def _worker_init_fn(worker_id):
        s = base_seed + 1000 * global_rank + worker_id
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)

    # ---- Data ----
    d = cfg.dataset
    years = [int(y) for y in d.years]
    anchor = years.index(int(d.anchor_year))
    bs = int(cfg.dataloader.max_train_batch_size)
    accum = max(1, int(cfg.dataloader.get("effective_batch_size", bs)) // bs)
    ref_dirs = {"bma": d.bma_dir} if os.path.exists(os.path.join(d.bma_dir, f"chm_{years[-1]}.tif")) else {}
    if is_main:
        logging.info(f"Batch: {bs} sample(s) x {len(years)} years per micro-batch x {accum} accumulation x "
                     f"{world_size} rank(s) = {bs * accum * world_size} samples per optimizer step")
        if not ref_dirs:
            logging.warning(f"no version-B reference in {d.bma_dir}: bma_* metrics skipped")
    train_ds = TimeSeriesPatchDataset(d, d.patch_coord_path, mode="train", batch_size=bs)
    val_ds = TimeSeriesPatchDataset(d, d.val_coord_path, mode="eval", ref_dirs=ref_dirs)
    test_ds = TimeSeriesPatchDataset(d, d.test_coord_path, mode="eval", ref_dirs=ref_dirs)
    random.Random(d.split_seed).shuffle(val_ds.coords)  # rotating 10% window mixes blocks (as ub12)
    range_edges = list(d.target_range_edges)
    if is_main:
        logging.info(f"Patches: train={len(train_ds.coords)} val={len(val_ds)} test={len(test_ds)}")
    # Same patch size on every rank at every step (see SizeSyncedSampler); also
    # used on a single GPU, where it equals the dataset's own random sizes.
    sampler = SizeSyncedSampler(train_ds, num_replicas=world_size, rank=global_rank, seed=base_seed)
    train_loader = DataLoader(train_ds, batch_size=1, sampler=sampler,
                              num_workers=int(d.workers), pin_memory=True, worker_init_fn=_worker_init_fn,
                              persistent_workers=int(d.workers) > 0,
                              generator=torch.Generator().manual_seed(base_seed))

    # ---- Model ----
    mean, std = input_mean_std(d)
    model_raw = build_ts_chm(cfg, mean, std, len(years), anchor, device)
    model_raw.train()
    unused = model_raw.find_unused_trainable_params()
    for n, p in model_raw.named_parameters():
        if n in unused:
            p.requires_grad_(False)
    trainable = [p for p in model_raw.parameters() if p.requires_grad]
    bb = [p for n, p in model_raw.named_parameters() if p.requires_grad and ".backbone." in f".{n}"]
    bb_ids = {id(p) for p in bb}
    rest = [p for p in trainable if id(p) not in bb_ids]
    if is_main:
        new = sum(p.numel() for n, p in model_raw.named_parameters() if n.startswith(("mixers.", "change_head.")))
        logging.info(f"Froze {len(unused)} params with no gradient: {unused}")
        logging.info(f"Trainable {sum(p.numel() for p in trainable) / 1e6:.1f}M / "
                     f"{sum(p.numel() for p in model_raw.parameters()) / 1e6:.1f}M "
                     f"(backbone {sum(p.numel() for p in bb) / 1e6:.1f}M, new modules {new / 1e6:.2f}M)")
    ub12 = build_ub12(cfg, mean, std, device) if cfg.eval.get("ub12_reference", True) else None
    # Local kernel warm-up before any collective: MIOpen tunes every new conv
    # shape on first use (up to ~300 s for a 2 x 13-year 360 px batch), so
    # without this the first train step / first validation could keep a rank
    # away from a collective for minutes, which the short NCCL timeout
    # (--dist_timeout_min, 5 min) must not mistake for a hang.
    warm_s = 0.0
    if args.kernel_warmup:
        t0 = datetime.now()
        k = int(d.out_per_ls)
        for P in sorted({int(s) for s in d.patch_sizes}):
            x = torch.rand(bs, len(years), 3, P // k, P // k, device=device)
            with _amp():
                h = model_raw(x)["h5"]
            h.float().mean().backward()
            model_raw.zero_grad(set_to_none=True)
            with torch.no_grad():
                model_raw.eval()
                with _amp():
                    model_raw(x[:1])
                if ub12 is not None:
                    ub12(x[:1, anchor], target_size=(4 * (P // k), 4 * (P // k)))
                model_raw.train()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        warm_s = (datetime.now() - t0).total_seconds()
        if is_main:
            logging.info(f"Kernel warm-up (train + eval shapes, sizes {list(d.patch_sizes)}) took {warm_s:.0f} s on rank 0")
    if is_distributed:
        _barrier()  # still the default (startup) group: waits for the slowest warm-up
        train_pg = dist.new_group(timeout=timedelta(minutes=args.dist_timeout_min))
        _barrier()  # first collective of the training group
        times = [None] * world_size
        dist.all_gather_object(times, warm_s, group=train_pg)
        if is_main:
            logging.info(f"Training process group ready (timeout {args.dist_timeout_min} min); kernel warm-up "
                         f"over ranks min {min(times):.0f} s / max {max(times):.0f} s")
    model = model_raw
    if is_distributed:
        model = DDP(model_raw, device_ids=[device.index], output_device=device.index, process_group=train_pg,
                    find_unused_parameters=cfg.trainer.get("ddp_find_unused_parameters", False))

    # Param groups: ub12's (neck + head at lr, unfrozen backbone at lr x
    # backbone_lr_mult) plus the new zero-initialised modules (temporal mixers,
    # change head) at lr with a linear warmup over optimizer.new_module_warmup
    # optimizer steps (actual steps, not scaled): without it Adam's first step
    # at full lr blew up the trajectories (smoke run 2026-11-24, pseudo loss
    # 2.6 -> 714). Every group follows ub12's cosine schedule (eta_min).
    new_ids = {id(p) for n, p in model_raw.named_parameters()
               if p.requires_grad and n.startswith(("mixers.", "change_head."))}
    old = [p for p in rest if id(p) not in new_ids]
    new = [p for p in rest if id(p) in new_ids]
    lr0 = float(cfg.optimizer.lr)
    groups = [{"params": old, "lr": lr0, "name": "neck_head"}]
    if bb:
        groups.append({"params": bb, "lr": lr0 * float(cfg.optimizer.get("backbone_lr_mult", 0.1)),
                       "name": "backbone"})
    groups.append({"params": new, "lr": lr0 * float(cfg.optimizer.get("new_module_lr_mult", 1.0)),
                   "name": "new_modules"})
    groups = [g for g in groups if g["params"]]
    optimizer = torch.optim.AdamW(groups, lr=lr0, weight_decay=cfg.optimizer.weight_decay)
    warm = int(cfg.optimizer.get("new_module_warmup", 0))
    eta_min = float(cfg.lr_scheduler.eta_min) if cfg.get("lr_scheduler") is not None else None

    def _lambda(group):
        base = group["lr"]

        def f(s):
            m = 1.0
            if eta_min is not None:  # = CosineAnnealingLR(T_max=max_iter, eta_min), closed form
                m = (eta_min + (base - eta_min) * (1 + np.cos(np.pi * min(s, cfg.max_iter) / cfg.max_iter)) / 2) / base
            if group["name"] == "new_modules" and warm > 0:
                m *= min(1.0, (s + 1) / warm)
            return m
        return f
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [_lambda(g) for g in groups])
    if is_main:
        logging.info("Param groups: " + ", ".join(
            f"{g['name']} {sum(p.numel() for p in g['params']) / 1e6:.2f}M lr {g['initial_lr']:.1e}" for g in groups)
            + f"; new-module warmup {warm} steps; cosine eta_min {eta_min}")
    step = 0
    if args.resume_run is not None:
        step = load_checkpoint(model, optimizer, lr_scheduler, args.resume_run)

    g_max = float(cfg.model.get("g_max", 3.0))
    vmax = float(cfg.trainer.get("target_vis_vmax", 30.0))
    flat_stride = int(cfg.eval.get("flat_stride", 3))
    vkw = dict(anchor=anchor, g_max=g_max, years=years, ub12=ub12, global_rank=global_rank,
               world_size=world_size, is_distributed=is_distributed, flat_stride=flat_stride, vmax=vmax,
               group=train_pg, loss_cfg=cfg.loss, stable_thresh=float(cfg.eval.get("stable_thresh", 3.0)),
               stable_back=int(cfg.eval.get("stable_back", 4)))
    # Checkpoint selection: "r2" = anchor year vs the label (highest), "loss" =
    # the training objective on the validation window (lowest; label-free when
    # loss.lidar_weight is 0).
    sel = cfg.eval.get("select_metric", "r2")
    assert sel in ("r2", "loss"), sel

    def log_eval(metrics, fig, prefix):
        logging.info(f"[step {step}] {prefix}: {json.dumps({k: round(v, 5) for k, v in metrics.items()})}")
        log = {f"{prefix}/{k}": v for k, v in metrics.items()}
        if fig is not None:
            log[f"{prefix}/samples"] = wandb.Image(fig)
            plt.close(fig)
        wandb.log(log, step=step)
        tb_logger.log_dict({f"{prefix}/{k}": v for k, v in metrics.items()}, global_step=step)

    t_end = t_start + timedelta(minutes=args.exit_after) if args.exit_after > 0 else None
    best_r2, val_offset, micro = -1e8, 0, 0
    val_k = max(1, len(val_ds) // 10)
    pbar = tqdm(total=cfg.max_iter, initial=step, desc="Training", dynamic_ncols=True, disable=not is_main)
    optimizer.zero_grad()
    done = step >= cfg.max_iter or args.eval_only is not None
    for epoch in range(cfg.max_epoch):
        if done:
            break
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in train_loader:
            if t_end is not None and datetime.now() >= t_end:
                if is_main:
                    logging.info("Exit after time limit reached.")
                    save_checkpoint(model, optimizer, lr_scheduler, step, out_dir_ckpt, "latest")
                if is_distributed:
                    _barrier()
                    dist.destroy_process_group()
                sys.exit(0)
            batch = {k: v.squeeze(0).to(device, non_blocking=True) for k, v in batch.items()}
            last = micro == accum - 1
            with _maybe_no_sync(model, is_distributed and not last):
                with _amp():
                    out = model((batch["image"] + 1) / 2, batch["ls_valid"])
                loss, parts = ts_losses(out["h5"].float(), batch, anchor, cfg.loss)
                (loss / accum).backward()
            if not last:
                micro += 1
                continue
            micro = 0
            gnorm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            if lr_scheduler is not None:
                lr_scheduler.step()
            optimizer.zero_grad()
            step += 1
            pbar.update(1)

            if is_main and step % cfg.trainer.log_period == 0:
                lr_cur = optimizer.param_groups[0]["lr"]
                mem = torch.cuda.max_memory_allocated(device) / 2 ** 30
                a_abs = out["a"].detach().abs()
                a_mean, a_max = (a_abs.mean().item(), a_abs.max().item()) if a_abs.numel() else (0.0, 0.0)
                log = {"train/loss": loss.item(), "lr": lr_cur, "train/grad_norm": float(gnorm),
                       "train/a_absmean": a_mean, "train/a_absmax": a_max,
                       **{f"lr/{g['name']}": g["lr"] for g in optimizer.param_groups},
                       **{f"train/{k}": v.item() for k, v in parts.items()}}
                logging.info(f"[step {step}] " + " ".join(f"{k}={v:.5f}" for k, v in log.items())
                             + f" peak_mem={mem:.1f}GiB")
                wandb.log(log, step=step)
                tb_logger.log_dict(log, global_step=step)
                pbar.set_postfix(loss=f"{loss.item():.3f}", best=f"{best_r2:.4f}")

            if step % cfg.trainer.validation_period == 0:
                metrics, fig = validate(model, val_ds, device, val_offset=val_offset, **vkw)
                val_offset = (val_offset + val_k) % len(val_ds)
                if is_main:
                    log_eval(metrics, fig, "val")
                    score = metrics["r2"] if sel == "r2" else -metrics["loss"]
                    if score > best_r2:
                        best_r2 = score
                        save_checkpoint(model, optimizer, lr_scheduler, step, out_dir_ckpt, "best")
                        logging.info(f"New best val {sel}={metrics[sel]:.4f} at step {step}")
                if is_distributed:
                    _barrier()
            if is_main and step % cfg.trainer.save_period == 0:
                save_checkpoint(model, optimizer, lr_scheduler, step, out_dir_ckpt, "latest")
            if step >= cfg.max_iter or (args.stop_after_steps and step >= args.stop_after_steps):
                done = True
                break
    pbar.close()

    # ---- Final full test evaluation from best.pth ----
    if is_distributed:
        _barrier()
    best = args.eval_only or os.path.join(out_dir_ckpt, "best.pth")
    if os.path.exists(best):
        load_checkpoint(model, optimizer, lr_scheduler, best)
        if is_main:
            logging.info(f"Loaded {best} for the final test evaluation")
    elif is_main:
        logging.warning("best.pth not found, testing the final weights")
    metrics, fig = validate(model, test_ds, device, full=True, range_edges=range_edges, **vkw)
    if is_main:
        log_eval(metrics, fig, "test_final")
        with open(os.path.join(out_dir_run, "test_metrics.json"), "w") as f:
            json.dump({"step": step, "n_test_patches": len(test_ds), "ckpt": best, "metrics": metrics}, f, indent=1)
        if args.eval_only is None:
            save_checkpoint(model, optimizer, lr_scheduler, step, out_dir_ckpt, "final")
        logging.info(f"Training finished at step {step}. Best val {sel}={best_r2 if sel == 'r2' else -best_r2:.4f}")
    if is_distributed:
        _barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
