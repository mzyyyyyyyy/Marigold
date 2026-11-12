"""
Scale decomposition of test-set accuracy for runs whose test predictions were
saved by precompute_teacher.py --splits test --save_preds (<pred_root>/<run>/test/
<patch_key>.npy, metres on the target grid).

For each scale B (block of B x B target px), every map x is split into a coarse
part LP_B(x) = bilinear upsampling of the B x B block means and a detail part
x - LP_B(x). Pixel-pooled over all test patches:
  gt_detail_share  1 - R2(LP(GT), GT): share of GT variance below the scale
  coarse_r2        R2(LP(pred), LP(GT))
  detail_r2        R2(pred - LP(pred), GT - LP(GT))
  detail_corr      corr of the detail parts;  detail_energy  their variance ratio
plus the plain R2 / MAE / RMSE of the full maps.

Usage (CPU is enough):
  python script/depth/scale_decomp.py --runs baseline_chmv2-lumi-nd-up8-h120 \
      baseline_chmv2-lumi-nd-ps8-h120 baseline_chmv2-lumi-nd-ps4-h120
"""

import argparse
import json
import math
import os
import pickle
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from rasterio.windows import Window
from tqdm import tqdm

from src.util.ps_lazydataset import LazyPatchDataset

OUT_ROOT = "/flash/project_465002934/Marigold_output"
TEST_COORDS = ("/flash/project_465002934/dataset/CHM_EUR_marigold/train_patch_coord_marigold/"
               "split_spatial_v1_test.pkl")
PX_M = 3.75  # target pixel size (m)


def lowpass(x, b):
    return F.interpolate(F.avg_pool2d(x, b), size=x.shape[-2:], mode="bilinear", align_corners=False)


class R2Sums:
    """Streaming sums for R2 / corr / energy between a prediction p and a reference g."""

    def __init__(self):
        self.s = dict.fromkeys(("n", "g", "g2", "p", "p2", "pg", "e2", "ae"), 0.0)

    def add(self, p, g):
        p, g = p.double(), g.double()
        s = self.s
        s["n"] += g.numel()
        s["g"] += g.sum().item()
        s["g2"] += (g * g).sum().item()
        s["p"] += p.sum().item()
        s["p2"] += (p * p).sum().item()
        s["pg"] += (p * g).sum().item()
        s["e2"] += ((p - g) ** 2).sum().item()
        s["ae"] += (p - g).abs().sum().item()

    def stats(self):
        s = self.s
        n = s["n"]
        vg = s["g2"] / n - (s["g"] / n) ** 2
        vp = s["p2"] / n - (s["p"] / n) ** 2
        cov = s["pg"] / n - s["g"] * s["p"] / n ** 2
        return {"r2": 1 - s["e2"] / n / vg, "corr": cov / math.sqrt(vg * vp), "energy": vp / vg,
                "mae": s["ae"] / n, "rmse": math.sqrt(s["e2"] / n), "var_ref": vg}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--pred_root", default=f"{OUT_ROOT}/_test_eval_same")
    ap.add_argument("--blocks", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--out", default=f"{OUT_ROOT}/_test_eval_same/scale_decomp.json")
    args = ap.parse_args()

    with open(TEST_COORDS, "rb") as f:
        coords = pickle.load(f)
    full = {r: R2Sums() for r in args.runs}
    gt_lp = {b: R2Sums() for b in args.blocks}  # LP(GT) vs GT
    coarse = {(r, b): R2Sums() for r in args.runs for b in args.blocks}
    detail = {(r, b): R2Sums() for r in args.runs for b in args.blocks}

    n_used = 0
    for c in tqdm(coords, desc="scale-decomp"):
        key = LazyPatchDataset.patch_key(c)
        paths = [os.path.join(args.pred_root, r, "test", key + ".npy") for r in args.runs]
        if not all(os.path.exists(p) for p in paths):
            continue
        with rasterio.open(c["output_path"]) as src:
            g = src.read(1, window=Window(c["output_crop_x"], c["output_crop_y"],
                                          c["output_patch_width"], c["output_patch_height"]))
        g = torch.from_numpy(g.astype(np.float32))[None, None]
        g_lps = {b: lowpass(g, b) for b in args.blocks}
        for b in args.blocks:
            gt_lp[b].add(g_lps[b], g)
        for r, p in zip(args.runs, paths):
            p = torch.from_numpy(np.load(p).astype(np.float32))[None, None]
            assert p.shape == g.shape, (key, r, p.shape, g.shape)
            full[r].add(p, g)
            for b in args.blocks:
                p_lp = lowpass(p, b)
                coarse[(r, b)].add(p_lp, g_lps[b])
                detail[(r, b)].add(p - p_lp, g - g_lps[b])
        n_used += 1

    out = {"n_patches": n_used, "runs": args.runs, "full": {r: full[r].stats() for r in args.runs}, "scales": {}}
    for b in args.blocks:
        out["scales"][f"{b * PX_M:g}m"] = {
            "gt_detail_share": 1 - gt_lp[b].stats()["r2"],
            **{r: {"coarse_r2": coarse[(r, b)].stats()["r2"], "detail_r2": detail[(r, b)].stats()["r2"],
                   "detail_corr": detail[(r, b)].stats()["corr"],
                   "detail_energy": detail[(r, b)].stats()["energy"]} for r in args.runs}}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)

    print(f"{n_used} test patches")
    for r in args.runs:
        s = out["full"][r]
        print(f"{r}: R2 {s['r2']:.4f}  MAE {s['mae']:.3f}  RMSE {s['rmse']:.3f}")
    for sc, d in out["scales"].items():
        print(f"\n--- scale {sc}: GT variance below this scale {d['gt_detail_share']:.3f}")
        for r in args.runs:
            x = d[r]
            print(f"  {r:40s} coarse R2 {x['coarse_r2']:.4f} | detail R2 {x['detail_r2']:.3f} "
                  f"corr {x['detail_corr']:.3f} energy {x['detail_energy']:.3f}")
