"""
Gliding-box lacunarity of canopy height maps on the time-series test patches
(Frazer et al. 2005; used on UAV canopy images by Bourgoin et al. 2020).

For a window and a box of size s (metres; rows/cols from the 5 m grid's
pixel size, which is not square), the box glides one pixel at a time, the
"mass" M is the sum of heights inside it, and

    Lambda(s) = E[M^2] / E[M]^2 = 1 + Var(M) / E[M]^2

(1 = the same amount of canopy wherever the box is; large = gaps / patches
at least as big as the box). Each window gives one curve over s.

Stages
  dump  (GPU) run a time-series run's checkpoint on every test patch (same
        protocol as test_final in train_ts_chm.py) and save the 13-year
        predictions, the teacher (ub12 whole-scene pseudo-labels) and the
        2023 LiDAR to <out_dir>/test_patches.npz
  lac   (CPU) Lambda(s) of LiDAR / model / teacher for the anchor year on a
        central crop of every patch -> lacunarity.json + figures

  python script/depth/lacunarity_ts.py --stage dump --run_dir .../ts_chm-7-55-l1 --out_dir .../lac_l1
  python script/depth/lacunarity_ts.py --stage lac --out_dir .../lac_l1
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np

BOX_M = [10, 15, 20, 30, 40, 60, 80, 120, 160, 240, 320]  # box sizes (m)
MARGIN = 20                                                 # px dropped at each patch edge (patch-wise border effects)
FOREST_H = 5.0                                              # m, LiDAR height counted as forest for the window class


def dump(args):
    import torch
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from depthfm.ts_chm import build_ts_chm
    from src.util.ts_dataset import TimeSeriesPatchDataset

    cfg = OmegaConf.load(os.path.join(args.run_dir, "config.yaml"))
    d = cfg.dataset
    with open(d.input_stats_file) as f:
        stats = json.load(f)[str(d.stats_year)]
    years = [int(y) for y in d.years]
    anchor = years.index(int(d.anchor_year))
    device = torch.device("cuda")
    model = build_ts_chm(cfg, stats["mean"], stats["std"], len(years), anchor, device)
    sd = torch.load(os.path.join(args.run_dir, "checkpoint", args.ckpt), map_location="cpu", weights_only=False)
    model.load_state_dict(sd.get("model_state_dict", sd), strict=True)
    model.requires_grad_(False).eval()

    ds = TimeSeriesPatchDataset(d, d.test_coord_path, mode="eval")
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    pred, teacher, lidar, lidar_ok, coords = [], [], [], [], []
    with torch.no_grad():
        for i, b in enumerate(tqdm(loader, desc="test patches")):
            b = {k: v.squeeze(0).to(device) for k, v in b.items()}
            h5 = model((b["image"] + 1) / 2, b["ls_valid"])["h5"][0].float().cpu().numpy()  # (T, H, W)
            pred.append(h5.astype(np.float16))
            teacher.append(b["pseudo"][0].cpu().numpy().astype(np.float16))
            lidar.append(b["chm"][0, 0].cpu().numpy().astype(np.float32))
            lidar_ok.append(b["chm_valid"][0, 0].cpu().numpy())
            c = ds.coords[i]
            coords.append([c["output_crop_y"], c["output_crop_x"]])
    os.makedirs(args.out_dir, exist_ok=True)
    np.savez(os.path.join(args.out_dir, "test_patches.npz"), pred=np.stack(pred), teacher=np.stack(teacher),
             lidar=np.stack(lidar), lidar_ok=np.stack(lidar_ok), coords=np.array(coords), years=np.array(years),
             anchor=anchor, chm_path=str(d.chm_path), run_dir=args.run_dir, ckpt=args.ckpt)
    print(f"saved {len(pred)} patches to {args.out_dir}/test_patches.npz")


def pixel_size_m(chm_path):
    import rasterio
    with rasterio.open(chm_path) as s:
        lat = (s.bounds.top + s.bounds.bottom) / 2
        dy = abs(s.transform.e) * 111_320.0
        dx = abs(s.transform.a) * 111_320.0 * math.cos(math.radians(lat))
    return dy, dx


def lacunarity(h, boxes):
    """h (H, W) >= 0; boxes [(rows, cols)]. Gliding box (step 1 px) via the
    integral image. Returns Lambda per box."""
    S = np.zeros((h.shape[0] + 1, h.shape[1] + 1))
    S[1:, 1:] = h.astype(np.float64).cumsum(0).cumsum(1)
    out = []
    for r, c in boxes:
        M = S[r:, c:] - S[:-r, c:] - S[r:, :-c] + S[:-r, :-c]
        m1 = M.mean()
        out.append(float((M ** 2).mean() / m1 ** 2) if m1 > 0 else float("nan"))
    return out


def lac(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = np.load(os.path.join(args.out_dir, "test_patches.npz"))
    a = int(z["anchor"])
    dy, dx = pixel_size_m(str(z["chm_path"]))
    boxes = [(1, 1)] + [(max(1, round(s / dy)), max(1, round(s / dx))) for s in BOX_M]
    sizes = ["pixel"] + [f"{s} m" for s in BOX_M]
    m = MARGIN
    src = {"LiDAR": z["lidar"], "model": z["pred"][:, a], "teacher": z["teacher"][:, a]}
    L = {k: [] for k in src}
    forest, mean_h, skipped = [], [], 0
    for i in range(len(z["lidar"])):
        ok = z["lidar_ok"][i][m:-m, m:-m]
        if not ok.all():
            skipped += 1
            continue
        crops = {k: np.clip(v[i][m:-m, m:-m].astype(np.float64), 0, None) for k, v in src.items()}
        if crops["LiDAR"].mean() < 0.5:  # (almost) bare window: Lambda undefined / meaningless
            skipped += 1
            continue
        for k, h in crops.items():
            L[k].append(lacunarity(h, boxes))
        forest.append(float((crops["LiDAR"] >= FOREST_H).mean()))
        mean_h.append(float(crops["LiDAR"].mean()))
    L = {k: np.array(v) for k, v in L.items()}
    forest = np.array(forest)
    classes = {"all": np.ones_like(forest, bool), "forest <20%": forest < 0.2,
               "forest 20-80%": (forest >= 0.2) & (forest < 0.8), "forest >=80%": forest >= 0.8}

    res = {"run_dir": str(z["run_dir"]), "ckpt": str(z["ckpt"]), "pixel_m": [dy, dx],
           "window_px": [int(z["lidar"].shape[1] - 2 * m), int(z["lidar"].shape[2] - 2 * m)],
           "window_m": [(z["lidar"].shape[1] - 2 * m) * dy, (z["lidar"].shape[2] - 2 * m) * dx],
           "boxes_px": boxes, "sizes": sizes, "n_windows": int(len(forest)), "skipped": skipped, "classes": {}}
    for cname, sel in classes.items():
        if sel.sum() == 0:
            continue
        c = {"n": int(sel.sum())}
        for k in L:
            c[f"{k}_median"] = np.median(L[k][sel], 0).tolist()
            c[f"{k}_norm_median"] = np.median(L[k][sel] / L[k][sel][:, :1], 0).tolist()
        for k in ("model", "teacher"):
            r = L[k][sel] / L["LiDAR"][sel]
            c[f"{k}_ratio_median"] = np.median(r, 0).tolist()
            c[f"{k}_ratio_q25"] = np.percentile(r, 25, 0).tolist()
            c[f"{k}_ratio_q75"] = np.percentile(r, 75, 0).tolist()
            lx, ly = np.log(L["LiDAR"][sel] - 1 + 1e-9), np.log(L[k][sel] - 1 + 1e-9)
            c[f"{k}_corr_log"] = [float(np.corrcoef(lx[:, j], ly[:, j])[0, 1]) if sel.sum() > 2 else float("nan")
                                  for j in range(len(boxes))]
        res["classes"][cname] = c
    with open(os.path.join(args.out_dir, "lacunarity.json"), "w") as f:
        json.dump(res, f, indent=1)

    s_axis = [min(dy, dx)] + BOX_M
    cols = {"LiDAR": "#222222", "model": "#1f77b4", "teacher": "#ff7f0e"}
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    for j, (cname, sel) in enumerate(classes.items()):
        if sel.sum() == 0:
            continue
        ax = axes[0, j]
        for k in L:
            q = np.percentile(L[k][sel], [25, 50, 75], 0)
            ax.plot(s_axis, q[1], "-o", ms=3, color=cols[k], label=k)
            ax.fill_between(s_axis, q[0], q[2], color=cols[k], alpha=0.12)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"{cname} (n={sel.sum()})")
        ax.set_xlabel("box size s (m)"); ax.set_ylabel("Lambda(s), median + IQR"); ax.legend()
        ax = axes[1, j]
        for k in ("model", "teacher"):
            r = L[k][sel] / L["LiDAR"][sel]
            q = np.percentile(r, [25, 50, 75], 0)
            ax.plot(s_axis, q[1], "-o", ms=3, color=cols[k], label=f"{k} / LiDAR")
            ax.fill_between(s_axis, q[0], q[2], color=cols[k], alpha=0.12)
        ax.axhline(1, color="k", lw=0.8); ax.set_xscale("log")
        ax.set_xlabel("box size s (m)"); ax.set_ylabel("Lambda ratio to LiDAR"); ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "lacunarity_curves.png"), dpi=110)
    print(json.dumps({c: {k: np.round(v, 3).tolist() if isinstance(v, list) else v for k, v in d.items()
                          if k == "n" or "median" in k and "norm" not in k or "corr" in k}
                      for c, d in res["classes"].items()}, indent=None))
    print(f"pixel {dy:.2f} x {dx:.2f} m, window {res['window_px']} px = {res['window_m'][0]:.0f} x "
          f"{res['window_m'][1]:.0f} m, boxes {boxes}, windows {len(forest)}, skipped {skipped}")


def _slope(y, x):
    """OLS slope along the last axis (x 1-D)."""
    xc = x - x.mean()
    return ((y - y.mean(-1, keepdims=True)) * xc).sum(-1) / (xc ** 2).sum()


def ts(args):
    """Spatial and temporal analysis of Lambda(s) on all 13 years (model and
    teacher). Trends are fitted without the anchor year (its level/texture
    jump, see the 2023 analysis, would bias every slope)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    zf = np.load(os.path.join(args.out_dir, "test_patches.npz"))
    z = {k: zf[k] for k in zf.files}  # load each array once (npz access re-reads the whole array)
    a, years = int(z["anchor"]), np.array(z["years"])
    dy, dx = pixel_size_m(str(z["chm_path"]))
    boxes = [(1, 1)] + [(max(1, round(s / dy)), max(1, round(s / dx))) for s in BOX_M]
    names = ["pixel"] + [f"{s} m" for s in BOX_M]
    m = MARGIN
    cache = os.path.join(args.out_dir, "lac_curves.npz")
    if os.path.exists(cache):
        c = np.load(cache)
        sel, Ll, Lm, Lt = c["sel"], c["lidar"], c["model"], c["teacher"]
    else:
        lid, ok = z["lidar"], z["lidar_ok"]
        sel = np.array([i for i in range(len(lid)) if ok[i][m:-m, m:-m].all() and lid[i][m:-m, m:-m].mean() >= 0.5])
        crop = lambda x: np.clip(x[m:-m, m:-m].astype(np.float64), 0, None)
        Ll = np.array([lacunarity(crop(lid[i]), boxes) for i in sel])
        Lm = np.array([[lacunarity(crop(z["pred"][i, t]), boxes) for t in range(len(years))] for i in sel])
        Lt = np.array([[lacunarity(crop(z["teacher"][i, t]), boxes) for t in range(len(years))] for i in sel])
        np.savez(cache, sel=sel, lidar=Ll, model=Lm, teacher=Lt, boxes=np.array(boxes), names=np.array(names))
    lid = np.stack([np.clip(z["lidar"][i][m:-m, m:-m], 0, None) for i in sel])
    forest = (lid >= FOREST_H).mean((1, 2))
    mh = lid.mean((1, 2))
    hm = np.stack([z["pred"][i][:, m:-m, m:-m].astype(np.float32).mean((1, 2)) for i in sel])     # (n, T)
    ht = np.stack([z["teacher"][i][:, m:-m, m:-m].astype(np.float32).mean((1, 2)) for i in sel])
    coords = z["coords"][sel]
    J = {n: j for j, n in enumerate(names)}
    keys = ["pixel", "20 m", "80 m", "240 m"]
    out = {"n_windows": int(len(sel)), "keys": keys}

    # ---------------- spatial ----------------
    X = np.log(Ll - 1)                                   # (n, B) LiDAR 2023
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    ev = S ** 2 / (S ** 2).sum()
    if Vt[0].mean() < 0:
        Vt[0] *= -1                                       # PC1 > 0 = more heterogeneous at all scales
    if Vt[1][-1] < Vt[1][0]:
        Vt[1] *= -1                                       # PC2 > 0 = heterogeneity persisting to large boxes
    sc = (X - mu) @ Vt[:2].T
    scm = (np.log(Lm[:, a] - 1) - mu) @ Vt[:2].T
    sct = (np.log(Lt[:, a] - 1) - mu) @ Vt[:2].T
    D = (Ll[:, J["240 m"]] - 1) / (Ll[:, 0] - 1)          # share of pixel-level heterogeneity left at 240 m
    Dm = (Lm[:, a, J["240 m"]] - 1) / (Lm[:, a, 0] - 1)
    hstd = lid.std((1, 2))
    gap = (lid < 2).mean((1, 2))
    out["spatial"] = {
        "pca_explained": ev[:4].round(4).tolist(),
        "pc1_loadings": Vt[0].round(3).tolist(), "pc2_loadings": Vt[1].round(3).tolist(),
        "corr_pc1": {k: float(np.corrcoef(sc[:, 0], v)[0, 1]) for k, v in
                     (("forest_frac", forest), ("mean_h", mh), ("std_h", hstd), ("gap_frac_lt2m", gap))},
        "corr_pc2": {k: float(np.corrcoef(sc[:, 1], v)[0, 1]) for k, v in
                     (("forest_frac", forest), ("mean_h", mh), ("std_h", hstd), ("gap_frac_lt2m", gap))},
        "pc_score_corr_model_vs_lidar": [float(np.corrcoef(sc[:, k], scm[:, k])[0, 1]) for k in range(2)],
        "pc_score_corr_teacher_vs_lidar": [float(np.corrcoef(sc[:, k], sct[:, k])[0, 1]) for k in range(2)],
        "decay240_lidar_by_class": {}, "decay240_model_by_class": {},
    }
    cls = {"forest <20%": forest < 0.2, "forest 20-80%": (forest >= 0.2) & (forest < 0.8), "forest >=80%": forest >= 0.8}
    for cn, s in cls.items():
        out["spatial"]["decay240_lidar_by_class"][cn] = np.percentile(D[s], [25, 50, 75]).round(3).tolist()
        out["spatial"]["decay240_model_by_class"][cn] = np.percentile(Dm[s], [25, 50, 75]).round(3).tolist()
    out["spatial"]["decay240_corr_model_vs_lidar"] = float(np.corrcoef(D, Dm)[0, 1])

    # ---------------- temporal ----------------
    keep = np.array([t for t in range(len(years)) if t != a])
    yk = years[keep].astype(float)
    tmp = {}
    for name, Lx, hx in (("model", Lm, hm), ("teacher", Lt, ht)):
        r = {}
        hs = _slope(hx[:, keep], yk)                      # m / yr
        r["mean_h_slope_median"] = float(np.median(hs))
        for k in keys:
            y = np.log(Lx[:, keep, J[k]] - 1)
            sl = _slope(y, yk)                            # d log(Lambda-1) / yr
            fit = y.mean(-1, keepdims=True) + sl[:, None] * (yk - yk.mean())
            resid = (y - fit).std(-1)
            jump = np.abs(np.diff(y, axis=1)).mean(-1)
            r[k] = {"slope_pct_per_yr_q": (np.percentile(sl, [10, 25, 50, 75, 90]) * 100).round(2).tolist(),
                    "frac_slope_gt_+2pct": float((sl > 0.02).mean()), "frac_slope_lt_-2pct": float((sl < -0.02).mean()),
                    "resid_std_median": float(np.median(resid)), "mean_abs_yearly_change_median": float(np.median(jump)),
                    "corr_slope_vs_mean_h_slope": float(np.corrcoef(sl, hs)[0, 1]),
                    "change_13_25_pct_median": float(np.median(np.expm1(y[:, -1] - y[:, 0])) * 100)}
            tmp[(name, k)] = sl
        out[name] = r
    out["slope_corr_model_vs_teacher"] = {k: float(np.corrcoef(tmp[("model", k)], tmp[("teacher", k)])[0, 1]) for k in keys}
    # windows with the strongest change at stand scale
    sl80 = tmp[("model", "80 m")]
    order = np.argsort(sl80)
    out["top_increase_80m"] = [{"win": int(i), "coord": coords[i].tolist(), "slope_pct": float(sl80[i] * 100),
                                "dh_2013_2025": float(hm[i, -1] - hm[i, 0]), "forest": float(forest[i])} for i in order[-5:][::-1]]
    out["top_decrease_80m"] = [{"win": int(i), "coord": coords[i].tolist(), "slope_pct": float(sl80[i] * 100),
                                "dh_2013_2025": float(hm[i, -1] - hm[i, 0]), "forest": float(forest[i])} for i in order[:5]]
    with open(os.path.join(args.out_dir, "lacunarity_ts.json"), "w") as f:
        json.dump(out, f, indent=1)

    # ---------------- figures ----------------
    fig, ax = plt.subplots(2, 3, figsize=(18, 11))
    yy, xx = coords[:, 0], coords[:, 1]
    for axi, (v, t, cm) in zip(ax[0], ((sc[:, 0], "LiDAR PC1 (overall heterogeneity)", "viridis"),
                                       (sc[:, 1], "LiDAR PC2 (+ = coarse-grained)", "coolwarm"),
                                       (sl80 * 100, "model trend of Lambda-1 at 80 m (%/yr)", "PuOr_r"))):
        lim = np.percentile(np.abs(v), 95) if cm != "viridis" else None
        im = axi.scatter(xx, yy, c=v, s=28, marker="s", cmap=cm,
                         vmin=-lim if lim else None, vmax=lim if lim else None)
        axi.invert_yaxis(); axi.set_aspect(dy / dx); axi.set_title(t); plt.colorbar(im, ax=axi, fraction=0.04)
    s_axis = [min(dy, dx)] + BOX_M
    axi = ax[1, 0]
    for k, col in ((0, "tab:blue"), (1, "tab:red")):
        axi.plot(s_axis, Vt[k], "-o", color=col, label=f"PC{k + 1} ({ev[k] * 100:.1f}%)")
    axi.axhline(0, color="k", lw=0.7); axi.set_xscale("log"); axi.set_xlabel("box size (m)")
    axi.set_title("PCA loadings of log(Lambda-1), LiDAR"); axi.legend()
    axi = ax[1, 1]
    axi.scatter(tmp[("teacher", "80 m")] * 100, sl80 * 100, s=8)
    axi.axline((0, 0), slope=1, color="k", lw=0.7)
    axi.set_xlabel("teacher trend (%/yr)"); axi.set_ylabel("model trend (%/yr)"); axi.set_title("Lambda-1 trend at 80 m")
    axi = ax[1, 2]
    for i in list(order[-3:]) + list(order[:3]):
        axi.plot(years, Lm[i, :, J["80 m"]] - 1, "-o", ms=3, label=f"win {i}: {sl80[i] * 100:+.1f}%/yr")
    axi.set_yscale("log"); axi.set_title("Lambda-1 at 80 m: strongest trends (model)"); axi.legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "lacunarity_ts.png"), dpi=100)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["dump", "lac", "ts"], required=True)
    ap.add_argument("--run_dir", default="/flash/project_465002934/Marigold_output/ts_chm-7-55-l1")
    ap.add_argument("--ckpt", default="best.pth")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    {"dump": dump, "lac": lac, "ts": ts}[args.stage](args)
