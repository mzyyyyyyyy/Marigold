"""
Summary evaluation of the key models on the FULL test split (spatial split,
split_spatial_v1_test.pkl, 2206 patches of 480 x 480 px, 3.75 m per px).

Two stages, both one task per GPU (see eval_summary_test.sh):

infer:   each method's raw height map (metres, NOT clipped) is written as a
         georeferenced float32 GeoTIFF, <out_dir>/tif/<method>/<patch_key>.tif,
         next to tif/gt (dataset targets, metres) and png/landsat, png/ps (RGB
         references). A patch whose files exist is skipped, so a job can resume.
metrics: every metric is computed from those GeoTIFFs, so the numbers describe
         exactly the delivered maps. Also writes png/<method>/<patch_key>.png
         (shared plasma scale, png/colorbar.png) and panels/<patch_key>.png.

Methods: baselines use best.pth. fm_refiner-R-lumi-5-nd-up8-bridge-gt uses its
latest.pth (step 3100; the step 3125 final.pth of its logged test no longer
exists), one draw, no projection, at each --bridge_steps (same per-patch seed
for all step counts). Its frozen coarse model is the up8-h120 method, reused.

All pixels are scored; GT 0 m is valid ground. Metrics (pixel-pooled unless noted):
  accuracy   R2 / MAE / RMSE; by PATCH height group (GT p75, as in the training
             logs' test_metrics.json) and by PIXEL GT height bin
  amount     HF energy ratio, gradient energy and magnitude ratios, edge-pixel
             fraction, per-scale detail energy (ratio 1 = same amount as GT)
  accuracy of detail
             Edge Error (Tolan et al. 2024, App. C.3, as eval_std_metrics.py:
             sum|E(p)-E(g)| / (sum E(p) + sum E(g)), E = Sobel magnitude, 1 px
             border removed; mean over patches, pooled also reported), gradient
             magnitude error, HF correlation, edge precision / recall / F1,
             per-scale detail correlation and detail R2
  scales     LP_B = bilinear upsampling of B x B block means, as scale_decomp.py;
             B = 4 (15 m), 8 (30 m): coarse R2 on LP_B, detail on x - LP_B

Outputs: metrics/summary_metrics.{json,md}, metrics/per_patch.csv

--runs A B ...: evaluate only these CHMv2 baseline runs (best.pth; Landsat or
PS input from each run's model.input_source) on the test split and targets of
A's config.yaml, e.g. the nd2 split:
  sbatch --nodes=1 --export=ALL,EXTRA="--runs baseline_chmv2-lumi-nd2-up8-h120-ub12 \
      --out_dir /flash/project_465002934/Marigold_output/_summary_test_nd2" script/depth/eval_summary_test.sh
"""

import argparse
import csv
import json
import logging
import math
import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import OmegaConf
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from depthfm.chmv2 import CHMv2Height, load_chmv2_baseline
from depthfm.sr_module import build_sr_module
from eval_detail_metrics_nd import HEIGHT_BIN_EDGES, DetailAccumulator, _load_refiner, _rgb, _torch_load
from eval_detail_metrics_nd import finalize as finalize_detail
from precompute_teacher import make_base_dataset
from scale_decomp import PX_M, R2Sums, lowpass
from src.util.ps_lazydataset import LazyPatchDataset
from train_baseline_chmv2 import _input_mean_std, _load_coords, _make_dataset, _model_input
from train_fm_refiner import _denormalize_target, _load_target_stats, _normalize_coarse

OUT_ROOT = "/flash/project_465002934/Marigold_output"
RUN_PS = "baseline_chmv2-lumi-nd-ps1-h1"
RUN_UP8 = "baseline_chmv2-lumi-nd-up8-h120"
RUN_UB12 = "baseline_chmv2-lumi-nd-up8-h120-ub12"
RUN_SR4IR = "baseline_sr4ir-lumi-nd-cqmix"
RUN_BRIDGE = "fm_refiner-R-lumi-5-nd-up8-bridge-gt"
SCALE_BLOCKS = (4, 8)


# -------------------------------------------------------------------------
# Models
# -------------------------------------------------------------------------

def load_baseline(run_dir, device):
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    mean, std = _input_mean_std(cfg)
    return load_chmv2_baseline(
        model_dir=cfg.model.chmv2_model_id, ckpt_path=os.path.join(run_dir, "checkpoint", "best.pth"),
        mean=mean, std=std, out_in_scale_factor=cfg.model.get("out_in_scale_factor", 1),
        upsample_input=cfg.model.get("upsample_input_to_target", False),
        input_scale=cfg.model.get("input_scale", 1), sampled_head=cfg.model.get("sampled_head", False),
    ).to(device).eval()


def load_sr4ir(run_dir, device):
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    assert not cfg.model.get("lora_rank", 0), "this loader is for the run without LoRA"
    sr = build_sr_module(OmegaConf.to_container(cfg.sr_module, resolve=True)).to(device)
    stats = _load_target_stats(cfg.dataset.input_hr_stats_file, cfg.dataset.year)
    reg = CHMv2Height(
        model_id=cfg.model.chmv2_model_id,
        mean=[stats["mean"][i] for i in cfg.dataset.selected_bands_hr],
        std=[stats["std"][i] for i in cfg.dataset.selected_bands_hr],
        pretrained=False, freeze_backbone=False, out_in_scale_factor=1,
    ).to(device)
    ck = _torch_load(os.path.join(run_dir, "checkpoint", "best.pth"))
    sr.load_state_dict(ck["sr_state"])
    reg.load_state_dict(ck["reg_state"])
    return sr.eval(), reg.eval()


def load_models(args, device, log):
    run = lambda n: os.path.join(args.run_root, n)
    if args.runs:  # --runs: only these CHMv2 baselines (best.pth)
        models = {m: load_baseline(run(m), device) for m in args.runs}
        log(f"loaded {args.runs}")
        return models
    fm, cfg_b, step = _load_refiner(run(RUN_BRIDGE), "latest.pth", device)
    up8_ckpt = os.path.join(run(RUN_UP8), "checkpoint", "best.pth")
    assert cfg_b.model.chmv2_ckpt_path == up8_ckpt, f"bridge-gt's coarse model is {cfg_b.model.chmv2_ckpt_path}"
    assert fm.bridge_sigma > 0 and not cfg_b.trainer.get("hf_block", 0)
    cfg_up8 = OmegaConf.load(os.path.join(run(RUN_UP8), "config.yaml"))
    assert (cfg_b.model.chmv2_out_in_scale_factor, cfg_b.model.chmv2_upsample_input, cfg_b.model.chmv2_input_scale) \
        == (cfg_up8.model.out_in_scale_factor, cfg_up8.model.upsample_input_to_target, cfg_up8.model.input_scale)
    log(f"loaded {RUN_BRIDGE} latest.pth (step {step})")
    sr, reg = load_sr4ir(run(RUN_SR4IR), device)
    models = dict(fm=fm, sr=sr, reg=reg, up8=load_baseline(run(RUN_UP8), device),
                  ub12=load_baseline(run(RUN_UB12), device), ps=load_baseline(run(RUN_PS), device),
                  bridge_step=step)
    log("loaded all models")
    return models


# -------------------------------------------------------------------------
# Files
# -------------------------------------------------------------------------

def write_tif(path, arr, crs, transform, tag):
    """Float32 single-band GeoTIFF, atomically (a job killed mid-write leaves no partial file)."""
    tmp = f"{path}.tmp{os.getpid()}"
    with rasterio.open(tmp, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs=crs, transform=transform, compress="deflate", predictor=3) as dst:
        dst.write(arr.astype(np.float32), 1)
        dst.update_tags(height_units="m", source=tag)
    os.replace(tmp, path)


def read_tif(path):
    with rasterio.open(path) as src:
        return src.read(1)


class TileCache:
    """Open GT tiles (georeferencing; main process only: every loader here has num_workers=0)."""

    def __init__(self):
        self.h = {}

    def __call__(self, path):
        if path not in self.h:
            self.h[path] = rasterio.open(path)
        return self.h[path]


def georef_matches(tif_path, gt, tile):
    """The GT GeoTIFF's own georeferencing must point at the same pixels in the source tile."""
    with rasterio.open(tif_path) as src:
        tf, crs = src.transform, src.crs
    col, row = ~tile.transform * (tf.c, tf.f)
    col, row = int(round(col)), int(round(row))
    raw = tile.read(1, window=Window(col, row, gt.shape[1], gt.shape[0]))
    return crs == tile.crs and raw.shape == gt.shape and np.array_equal(raw.astype(np.float32), gt)


# -------------------------------------------------------------------------
# Inference stage
# -------------------------------------------------------------------------

@torch.no_grad()
def run_infer(args, methods, cfg_d, ds, coords, local_idx, device, log, tiles):
    tif = lambda m, key: os.path.join(args.out_dir, "tif", m, key + ".tif")
    png = lambda m, key: os.path.join(args.out_dir, "png", m, key + ".png")
    for m in list(methods) + ["gt"]:
        os.makedirs(os.path.join(args.out_dir, "tif", m), exist_ok=True)
    for m in ("landsat", "ps"):
        os.makedirs(os.path.join(args.out_dir, "png", m), exist_ok=True)

    def missing(i):
        key = LazyPatchDataset.patch_key(coords[i])
        out = [m for m in methods if not os.path.exists(tif(m, key))]
        refs_done = all(os.path.exists(p) for p in (tif("gt", key), png("landsat", key), png("ps", key)))
        return out, refs_done

    todo = [i for i in local_idx if missing(i)[0] or not missing(i)[1]]
    log(f"infer: {len(todo)} of {len(local_idx)} local patches to do")
    if not todo:
        return

    M = load_models(args, device, log)
    target_stats = _load_target_stats(cfg_d.target_stats_file, cfg_d.year)
    n_ls = len(cfg_d.selected_bands)
    loader = DataLoader(Subset(ds, todo), batch_size=1, shuffle=False, num_workers=0)
    bridge = {f"{RUN_BRIDGE}_steps{n}": n for n in args.bridge_steps}

    for i, batch in zip(todo, tqdm(loader, disable=args.rank != 0, desc="infer")):
        inputs_lr, inputs_hr, targets = (t.squeeze(0) if t.dim() == 5 else t for t in batch)
        inputs_lr, inputs_hr, targets = inputs_lr.to(device), inputs_hr.to(device), targets.to(device)
        H, W = targets.shape[-2:]
        size = (H, W)
        landsat = inputs_lr[:, :n_ls]
        landsat01 = (landsat + 1.0) / 2.0
        landsat_hr = F.interpolate(landsat, size=size, mode="bilinear", align_corners=False)
        todo_m, _ = missing(i)
        preds = {}

        if args.runs:
            for m in todo_m:
                preds[m] = M[m](_model_input(inputs_lr, inputs_hr, args.input_source[m], n_ls), target_size=size)
            todo_m = []  # the fixed method set below is not loaded
        if RUN_PS in todo_m:
            preds[RUN_PS] = M["ps"](_model_input(inputs_lr, inputs_hr, "ps", n_ls), target_size=size)
        if RUN_UB12 in todo_m:
            preds[RUN_UB12] = M["ub12"](landsat01, target_size=size)
        if RUN_SR4IR in todo_m:
            img_sr = M["sr"](landsat, target_size=size)
            preds[RUN_SR4IR] = M["reg"]((img_sr + 1.0) / 2.0, target_size=size)
        bridge_todo = [m for m in bridge if m in todo_m]
        if RUN_UP8 in todo_m or bridge_todo:
            mu = M["up8"](landsat01, target_size=size)
            if RUN_UP8 in todo_m:
                preds[RUN_UP8] = mu
            coarse_n = _normalize_coarse(mu, target_stats)
            for m in bridge_todo:
                torch.manual_seed(i * 1000)  # same draw seed for every step count
                h = M["fm"].refine(landsat_hr, coarse_n, n_steps=bridge[m], method="euler")
                preds[m] = _denormalize_target(h, target_stats)

        c = coords[i]
        key = LazyPatchDataset.patch_key(c)
        tile = tiles(c["output_path"])
        tf = window_transform(Window(c["output_crop_x"], c["output_crop_y"], W, H), tile.transform)
        for m, p in preds.items():
            arr = p[0, 0].float().cpu().numpy()
            assert np.isfinite(arr).all(), f"{m} {key}: non-finite prediction"
            write_tif(tif(m, key), arr, tile.crs, tf, m)
        if not os.path.exists(tif("gt", key)):
            write_tif(tif("gt", key), targets[0, 0].float().cpu().numpy(), tile.crs, tf, "gt")
        if not os.path.exists(png("landsat", key)):
            plt.imsave(png("landsat", key), _rgb(landsat_hr[0]))
        if not os.path.exists(png("ps", key)):
            plt.imsave(png("ps", key), _rgb(inputs_hr[0]))


# -------------------------------------------------------------------------
# Metrics stage
# -------------------------------------------------------------------------

class SummaryAccumulator(DetailAccumulator):
    """DetailAccumulator plus Edge Error, patch-group accuracy, pixel-bin R2, scale split and range counts."""

    GROUP_KEYS = ("n", "g", "g2", "e2", "ae", "patches")

    def __init__(self, device, edge_thrs, edge_tols, hf_sigma, group_edges):
        super().__init__(device, edge_thrs, edge_tols, hf_sigma)
        self.group_edges = list(group_edges)
        self.groups = np.zeros((len(group_edges) - 1, len(self.GROUP_KEYS)))
        self.pix_g = np.zeros((2, len(HEIGHT_BIN_EDGES)))
        self.ee_sum, self.ee_n, self.neg, self.over = 0.0, 0, 0.0, 0.0
        self.scales = {b: {"coarse": R2Sums(), "detail": R2Sums()} for b in SCALE_BLOCKS}

    @torch.no_grad()
    def update(self, pred, gt):
        super().update(pred, gt)
        Ep, Eg = self._grad(pred).double(), self._grad(gt).double()
        den = (Ep.sum() + Eg.sum()).item()
        ee = (Ep - Eg).abs().sum().item() / den if den > 0 else 0.0
        self.ee_sum += ee
        self.ee_n += 1
        self.neg += (pred < 0).sum().item()
        self.over += (pred > 50).sum().item()

        p, g = pred.double(), gt.double()
        e = p - g
        p75 = float(np.percentile(gt.cpu().numpy(), 75))
        grp = int(np.digitize([p75], self.group_edges[1:-1])[0])
        self.groups[grp] += [g.numel(), g.sum().item(), (g ** 2).sum().item(), (e ** 2).sum().item(),
                             e.abs().sum().item(), 1]
        b = (torch.bucketize(g.flatten(), self.bin_edges, right=True) - 1).clamp(min=0)
        n_bins = len(HEIGHT_BIN_EDGES)
        self.pix_g[0] += torch.bincount(b, weights=g.flatten(), minlength=n_bins).cpu().numpy()
        self.pix_g[1] += torch.bincount(b, weights=g.flatten() ** 2, minlength=n_bins).cpu().numpy()

        for block, parts in self.scales.items():
            lp, lg = lowpass(pred, block), lowpass(gt, block)
            parts["coarse"].add(lp, lg)
            parts["detail"].add(pred - lp, gt - lg)
        return ee

    def state(self):
        st = super().state()
        st["x"] = {"groups": self.groups, "pix_g": self.pix_g, "ee_sum": self.ee_sum, "ee_n": self.ee_n,
                   "neg": self.neg, "over": self.over,
                   "scales": {b: {k: v.s for k, v in parts.items()} for b, parts in self.scales.items()}}
        return st


def finalize_summary(states, edge_thrs, edge_tols, group_edges):
    out = finalize_detail(states, edge_thrs, edge_tols)
    xs = [st["x"] for st in states]
    s = {k: sum(st["s"][k] for st in states) for k in states[0]["s"]}
    bins = np.array([st["bins"] for st in states]).sum(0)
    out["edge_error"] = sum(x["ee_sum"] for x in xs) / sum(x["ee_n"] for x in xs)
    out["edge_error_pooled"] = s["sum_gdiff"] / (s["sum_gp"] + s["sum_gg"])
    out["frac_below_0"] = sum(x["neg"] for x in xs) / s["n"]
    out["frac_above_50"] = sum(x["over"] for x in xs) / s["n"]

    # R2 inside each pixel bin (the bin's own GT variance is the reference)
    pg = sum(x["pix_g"] for x in xs)
    labels = [f"[{lo:g},{hi:g})" for lo, hi in zip(HEIGHT_BIN_EDGES[:-1], HEIGHT_BIN_EDGES[1:])]
    labels.append(f"[{HEIGHT_BIN_EDGES[-1]:g},inf)")
    for i, lab in enumerate(labels):
        if lab in out["height_bins"]:
            ss = pg[1, i] - pg[0, i] ** 2 / bins[0, i]
            out["height_bins"][lab]["r2"] = 1.0 - bins[3, i] / ss if ss > 0 else float("nan")

    # patch groups by GT p75; the last one holds every p75 >= its lower edge (as the training logs)
    grp = sum(x["groups"] for x in xs)
    out["patch_groups"] = {}
    for i, (lo, hi) in enumerate(zip(group_edges[:-1], group_edges[1:])):
        n, g, g2, e2, ae, patches = grp[i]
        if not n:
            continue
        out["patch_groups"][f"h{lo:g}-{hi:g}m"] = {
            "r2": 1.0 - e2 / (g2 - g ** 2 / n), "mae": ae / n, "rmse": math.sqrt(e2 / n), "n_patches": int(patches)}

    out["scales"] = {}
    for block in SCALE_BLOCKS:
        merged = {}
        for part in ("coarse", "detail"):
            r = R2Sums()
            for k in r.s:
                r.s[k] = sum(x["scales"][block][part][k] for x in xs)
            merged[part] = r.stats()
        out["scales"][f"{block * PX_M:g}m"] = {
            "coarse_r2": merged["coarse"]["r2"], "detail_r2": merged["detail"]["r2"],
            "detail_corr": merged["detail"]["corr"], "detail_energy": merged["detail"]["energy"]}
    return out


def write_tables(results, methods, labels, gt_frac, args, path):
    thr, t1, t2 = f"{args.edge_thr:g}", args.edge_tol, 2 * args.edge_tol
    sc = lambda key, m: lambda r: r["scales"][m][key]
    get = lambda key: lambda r: r[key]

    def table(title, cols):
        L = ["", f"## {title}", "", "| method | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
        for m in methods:
            L.append(f"| {labels[m]} | " + " | ".join(c[2].format(c[1](results[m])) for c in cols) + " |")
        return L

    L = ["# Test-set summary", "",
         f"{args.n_patches} test patches, raw predictions (not clipped), all pixels. "
         f"Edge threshold {thr} m/px; HF sigma {args.hf_sigma:g} px. "
         f"GT edge-pixel fraction at this threshold: {gt_frac:.4f}."]
    L += table("Accuracy", [
        ("R²", get("r2"), "{:.4f}"), ("MAE (m)", get("mae"), "{:.3f}"), ("RMSE (m)", get("rmse"), "{:.3f}"),
        ("coarse R² 15 m", sc("coarse_r2", "15m"), "{:.4f}"), ("coarse R² 30 m", sc("coarse_r2", "30m"), "{:.4f}"),
        ("frac < 0 m", get("frac_below_0"), "{:.5f}"), ("frac > 50 m", get("frac_above_50"), "{:.5f}")])
    L += table("Detail amount (ratios: 1 = same as GT)", [
        ("HF energy", get("hf_energy_ratio"), "{:.3f}"), ("grad energy", get("grad_energy_ratio"), "{:.3f}"),
        ("grad magnitude", get("grad_mag_ratio"), "{:.3f}"),
        ("detail energy 15 m", sc("detail_energy", "15m"), "{:.3f}"),
        ("detail energy 30 m", sc("detail_energy", "30m"), "{:.3f}"),
        ("edge px frac", get(f"edge_pred_frac_thr{thr}"), "{:.4f}")])
    L += table("Detail accuracy", [
        ("Edge Error ↓", get("edge_error"), "{:.4f}"), ("EE pooled ↓", get("edge_error_pooled"), "{:.4f}"),
        ("grad err ↓ (m/px)", get("grad_mag_error"), "{:.3f}"), ("HF corr ↑", get("hf_corr"), "{:.3f}"),
        ("detail corr 15 m ↑", sc("detail_corr", "15m"), "{:.3f}"),
        ("detail R² 15 m ↑", sc("detail_r2", "15m"), "{:.3f}"),
        ("detail corr 30 m ↑", sc("detail_corr", "30m"), "{:.3f}"),
        ("detail R² 30 m ↑", sc("detail_r2", "30m"), "{:.3f}"),
        (f"edge P tol{t1} ↑", get(f"edge_precision_thr{thr}_tol{t1}"), "{:.3f}"),
        (f"edge R tol{t1} ↑", get(f"edge_recall_thr{thr}_tol{t1}"), "{:.3f}"),
        (f"edge F1 tol{t1} ↑", get(f"edge_f1_thr{thr}_tol{t1}"), "{:.3f}"),
        (f"edge F1 tol{t2} ↑", get(f"edge_f1_thr{thr}_tol{t2}"), "{:.3f}")])

    first = results[methods[0]]
    groups = list(first["patch_groups"])
    head = [f"{g[1:]} ({first['patch_groups'][g]['n_patches']})" for g in groups]
    L += ["", "The last patch group holds every patch with GT p75 >= its lower edge, as in the training logs."]
    for title, key, fmt in (("R²", "r2", "{:.4f}"), ("MAE (m)", "mae", "{:.3f}"), ("RMSE (m)", "rmse", "{:.3f}")):
        L += ["", f"## {title} by patch height group (GT p75; patches in brackets)", "",
              "| method | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
        for m in methods:
            L.append(f"| {labels[m]} | " + " | ".join(fmt.format(results[m]["patch_groups"][g][key]) for g in groups) + " |")

    bins = list(first["height_bins"])
    fr = " | ".join(f"{first['height_bins'][b]['pixel_frac']:.3f}" for b in bins)
    for title, key, fmt in (("MAE (m)", "mae", "{:.3f}"), ("RMSE (m)", "rmse", "{:.3f}"), ("bias pred-GT (m)", "bias", "{:+.3f}"),
                            ("R² within the bin", "r2", "{:.3f}"), ("HF correlation", "hf_corr", "{:.3f}"),
                            ("HF energy ratio", "hf_energy_ratio", "{:.3f}")):
        L += ["", f"## {title} by pixel GT height bin (m)", "", "| method | " + " | ".join(bins) + " |",
              "|---|" + "---|" * len(bins), f"| pixel frac | {fr} |"]
        for m in methods:
            L.append(f"| {labels[m]} | " + " | ".join(fmt.format(results[m]["height_bins"][b][key]) for b in bins) + " |")

    L += ["", "## Edge F1 / precision / recall by gradient threshold (m/px) and tolerance (px)", "",
          "| method | " + " | ".join(f"thr {h:g} tol {t}" for h in args.edge_thrs for t in (t1, t2)) + " |",
          "|---|" + "---|" * (2 * len(args.edge_thrs))]
    for m in methods:
        cells = []
        for h in args.edge_thrs:
            for t in (t1, t2):
                k = f"thr{h:g}_tol{t}"
                r = results[m]
                cells.append(f"{r['edge_f1_' + k]:.3f} / {r['edge_precision_' + k]:.3f} / {r['edge_recall_' + k]:.3f}")
        L.append(f"| {labels[m]} | " + " | ".join(cells) + " |")
    text = "\n".join(L)
    with open(path, "w") as f:
        f.write(text + "\n")
    return text


def save_panel(path, landsat, ps, gt, preds, notes, labels, title, vmax):
    """Landsat, PS, GT and every method at a shared height scale, with one colourbar, on two rows."""
    ncols = math.ceil((3 + len(preds) + 1) / 2)
    fig, axes = plt.subplots(2, ncols, figsize=(4 * ncols, 9.2), constrained_layout=True)
    cells = list(axes.flat)
    cells[0].imshow(landsat, interpolation="nearest")
    cells[0].set_title("Landsat (bilinear)", fontsize=11)
    cells[1].imshow(ps, interpolation="nearest")
    cells[1].set_title("PlanetScope", fontsize=11)
    cells[2].imshow(gt, cmap="plasma", vmin=0, vmax=vmax, interpolation="nearest")
    cells[2].set_title("GT height", fontsize=11)
    for ax, m in zip(cells[3:], preds):
        ax.imshow(preds[m], cmap="plasma", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title(f"{labels[m]}\n{notes[m]}", fontsize=10)
    for ax in cells:
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in cells[3 + len(preds):]:
        ax.axis("off")
    fig.colorbar(plt.cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(0, vmax)), ax=cells[-1],
                 fraction=0.5, label="height (m)")
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_colorbar(path, vmax):
    fig, ax = plt.subplots(figsize=(1.4, 5))
    fig.colorbar(plt.cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(0, vmax)), cax=ax, label="height (m)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_metrics(args, methods, labels, cfg_d, coords, local_idx, device, log, is_main, tiles):
    tif = lambda m, key: os.path.join(args.out_dir, "tif", m, key + ".tif")
    target_stats = _load_target_stats(cfg_d.target_stats_file, cfg_d.year)
    vmax = float(target_stats["p99"][0])
    group_edges = list(cfg_d.target_range_edges)
    tols = (args.edge_tol, 2 * args.edge_tol)
    panel_dir = os.path.join(args.out_dir, "panels")
    os.makedirs(panel_dir, exist_ok=True)
    for m in list(methods) + ["gt"]:
        os.makedirs(os.path.join(args.out_dir, "png", m), exist_ok=True)
    acc = {m: SummaryAccumulator(device, args.edge_thrs, tols, args.hf_sigma, group_edges) for m in methods}
    rows, n_georef_bad = [], 0

    def imsave_once(path, arr):
        if not os.path.exists(path):
            plt.imsave(path, arr, cmap="plasma", vmin=0, vmax=vmax)

    for i in tqdm(local_idx, disable=not is_main, desc="metrics"):
        c = coords[i]
        key = LazyPatchDataset.patch_key(c)
        gt = read_tif(tif("gt", key))
        n_georef_bad += not georef_matches(tif("gt", key), gt, tiles(c["output_path"]))
        gt_t = torch.from_numpy(gt)[None, None].to(device)
        preds, notes = {}, {}
        p75 = float(np.percentile(gt, 75))
        row = {"key": key, "test_idx": i, "tile": c["tile_id"], "y": c["output_crop_y"], "x": c["output_crop_x"],
               "gt_p75_m": p75}
        for m in methods:
            arr = read_tif(tif(m, key))
            preds[m] = arr
            ee = acc[m].update(torch.from_numpy(arr)[None, None].to(device), gt_t)
            mae = float(np.abs(arr - gt).mean())
            row[f"mae_{m}"], row[f"rmse_{m}"], row[f"ee_{m}"] = mae, float(np.sqrt(((arr - gt) ** 2).mean())), ee
            notes[m] = f"MAE {mae:.2f} m, EE {ee:.3f}"
            imsave_once(os.path.join(args.out_dir, "png", m, key + ".png"), arr)
        imsave_once(os.path.join(args.out_dir, "png", "gt", key + ".png"), gt)
        panel = os.path.join(panel_dir, key + ".png")
        if args.redo_panels or not os.path.exists(panel):
            landsat = plt.imread(os.path.join(args.out_dir, "png", "landsat", key + ".png"))
            ps = plt.imread(os.path.join(args.out_dir, "png", "ps", key + ".png"))
            save_panel(panel, landsat, ps, gt, preds, notes, labels, f"{key}   (GT p75 = {p75:.1f} m)", vmax)
        rows.append(row)

    payload = ({m: acc[m].state() for m in methods}, rows, n_georef_bad)
    if args.world > 1:
        gathered = [None] * args.world
        dist.all_gather_object(gathered, payload)
    else:
        gathered = [payload]
    if not is_main:
        return

    results = {m: finalize_summary([g[0][m] for g in gathered], args.edge_thrs, tols, group_edges) for m in methods}
    rows = sorted((r for g in gathered for r in g[1]), key=lambda r: r["test_idx"])
    n_bad = sum(g[2] for g in gathered)
    args.n_patches = len(rows)
    out = os.path.join(args.out_dir, "metrics")
    os.makedirs(out, exist_ok=True)
    meta = {"split": f"test ({os.path.basename(cfg_d.test_coord_path)})", "n_patches": len(rows), "px_m": PX_M,
            "predictions": "raw metres, not clipped", "target_dir": cfg_d.output_dir}
    if args.runs:
        meta["checkpoints"] = {m: os.path.join(args.run_root, m, "checkpoint", "best.pth") for m in args.runs}
    else:
        meta.update({"bridge_ckpt": "latest.pth (step 3100)", "bridge_steps": args.bridge_steps,
                     "bridge_draws": 1, "bridge_seed": "test_idx * 1000"})
    meta.update({"hf_sigma_px": args.hf_sigma, "edge_thr_m_per_px": args.edge_thr, "edge_thrs_m_per_px": args.edge_thrs,
            "edge_tols_px": list(tols), "png_range_m": [0.0, vmax], "n_gt_georef_mismatch": int(n_bad)})
    with open(os.path.join(out, "summary_metrics.json"), "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=2)
    with open(os.path.join(out, "per_patch.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    save_colorbar(os.path.join(args.out_dir, "png", "colorbar.png"), vmax)
    gt_frac = results[methods[0]][f"edge_gt_frac_thr{args.edge_thr:g}"]
    print("\n" + write_tables(results, methods, labels, gt_frac, args, os.path.join(out, "summary_metrics.md")))
    log(f"GT tiles whose georeferencing or values mismatch the source tile: {n_bad} of {len(rows)}")


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["infer", "metrics", "all"], default="all")
    ap.add_argument("--run_root", default=OUT_ROOT)
    ap.add_argument("--out_dir", default=f"{OUT_ROOT}/_summary_test_nd")
    ap.add_argument("--bridge_steps", type=int, nargs="+", default=[50, 20, 10])
    ap.add_argument("--redo_panels", action="store_true",
                    help="overwrite existing panels (needed after adding a method; tifs and PNGs are still reused)")
    ap.add_argument("--edge_thr", type=float, default=2.0, help="edge threshold (m/px) of the main table")
    ap.add_argument("--edge_thrs", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    ap.add_argument("--edge_tol", type=int, default=1, help="edge match tolerance in px (also reports 2x)")
    ap.add_argument("--hf_sigma", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N test patches (use >= the number of ranks)")
    ap.add_argument("--runs", nargs="+", default=None,
                    help="evaluate only these CHMv2 baseline runs (best.pth) instead of the fixed nd method set; "
                         "the test split / targets come from the first run's config.yaml")
    args = ap.parse_args()
    if args.edge_thr not in args.edge_thrs:
        args.edge_thrs = sorted(args.edge_thrs + [args.edge_thr])

    args.rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", 0)))
    args.world = int(os.environ.get("SLURM_NTASKS", os.environ.get("WORLD_SIZE", 1)))
    local = int(os.environ.get("SLURM_LOCALID", os.environ.get("LOCAL_RANK", 0)))
    is_main = args.rank == 0
    if not is_main:
        sys.stdout = open(os.devnull, "w")
    logging.basicConfig(level=logging.INFO if is_main else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    log = logging.info if is_main else (lambda msg: None)

    if args.world > 1:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        dist.init_process_group("nccl", rank=args.rank, world_size=args.world, timeout=timedelta(hours=3))
    idx = local % max(1, torch.cuda.device_count())
    torch.cuda.set_device(idx)
    device = torch.device(f"cuda:{idx}")
    # Same as the training scripts (MIOpen find-db write otherwise kills the first conv).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if args.runs:
        methods = list(args.runs)
        labels = {m: m.replace("baseline_chmv2-lumi-", "") for m in methods}
        run_cfgs = {m: OmegaConf.load(os.path.join(args.run_root, m, "config.yaml")) for m in methods}
        args.input_source = {m: c.model.get("input_source", "landsat") for m, c in run_cfgs.items()}
        cfg_d = run_cfgs[methods[0]].dataset
        for m, c in run_cfgs.items():  # all runs must share the test split and targets
            assert (c.dataset.test_coord_path, c.dataset.output_dir) == (cfg_d.test_coord_path, cfg_d.output_dir), m
            assert not c.dataset.get("use_target_minmax") and not c.dataset.get("use_target_norm"), f"{m}: not metres"
    else:
        methods = [RUN_PS, RUN_UP8, RUN_UB12, RUN_SR4IR] + [f"{RUN_BRIDGE}_steps{n}" for n in args.bridge_steps]
        labels = {RUN_PS: "ps1-h1 (PS input)", RUN_UP8: "up8-h120", RUN_UB12: "up8-h120-ub12", RUN_SR4IR: "sr4ir-cqmix",
                  **{f"{RUN_BRIDGE}_steps{n}": f"bridge-gt, {n} steps" for n in args.bridge_steps}}
        cfg_d = OmegaConf.load(os.path.join(args.run_root, RUN_UP8, "config.yaml")).dataset  # targets in metres
    coords = _load_coords(cfg_d.test_coord_path)
    n_total = min(args.limit, len(coords)) if args.limit else len(coords)
    local_idx = list(range(n_total))[args.rank::args.world]
    tiles = TileCache()
    log(f"{n_total} test patches; world size {args.world}; out_dir {args.out_dir}; methods {methods}")

    if args.stage in ("infer", "all"):
        ds = _make_dataset(make_base_dataset(cfg_d), coords, "test", 1)  # no augmentation, item idx == patch idx
        run_infer(args, methods, cfg_d, ds, coords, local_idx, device, log, tiles)
        if args.world > 1:
            dist.barrier()
    if args.stage in ("metrics", "all"):
        run_metrics(args, methods, labels, cfg_d, coords, local_idx, device, log, is_main, tiles)

    if args.world > 1:
        dist.barrier()
        dist.destroy_process_group()
