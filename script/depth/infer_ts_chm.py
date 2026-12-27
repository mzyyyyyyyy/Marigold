"""
Whole-scene inference of a trained time-series CHM model (train_ts_chm.py)
on one Landsat cell: all years at once, 13 yearly canopy-height maps on the
5 m grid (Landsat grid / out_per_ls, same origin; ~5.0 m N-S x 3.2 m E-W in
EPSG:4326).

Same window layout, Hann blending and preprocessing as
infer_tiles_timeseries.py (ub12's whole-scene inference): 120 x 120 Landsat px
windows (the 360 px training patch), stride 60, separable sin^2 weights (0 at
inner window edges, flat at the raster border), per-band min-max with the
training stats (2019) for every year. The 13 years of one window go through
the model together; the blend is done on the 5 m grid. Blending is a convex
combination per pixel, so the blended maps keep h >= 0 and
h_t - h_{t-1} <= g_max.

Years: every landsat_<y>_<cell>_p50.jp2 in --landsat_dir; they must be the
model's years. Grids must share origin and pixel size; the common extent is
used (some composites have an extra row). With --fill_missing a model year
without a file gets the image of the nearest available year (the earlier one
on a tie) so that the 13-year model can run; no map is written for such a
year and info.json lists it under filled_years (user's choice 2026-12-08 for
-18,17: no 2025; 41,-1: no 2015, 2025).

Single-year models (SingleYearCHM, train_ts_chm.py with model.temporal
false and one year): --input_year Y runs the model on landsat_<Y> (it has no
year input) and writes chm_<Y>.tif (2026-12-25: the 7,55 2023 single-year
model on the Denmark 2019 images).

Input scaling: the training p1 / p99 (2019 stats of the training tiles) for
every year. --scene_norm_year Y replaces them by this scene's own p1 / p99 of
year Y (same bands, px with all bands > 0, every 4th px), again one set for
every year: for scenes whose brightness is outside the training range (user's
choice 2026-12-08 for -18,17, Sahel: 97% of the px above the training p99 in
all three bands, i.e. clipped to white). The values go to info.json.

Stages (each rank independent, no collectives; SLURM_PROCID / SLURM_NTASKS):
  infer  windows split contiguously (row-major) over the ranks; each rank
         writes per-year accumulators <out_dir>/.partial/acc_<y>_r<i>of<n>.npy
         and its weight sum wsum_r<i>of<n>.npy (+ row offset)
  merge  years split over the ranks: chm_<y>.tif (float32 m, nodata -9999),
         partials removed afterwards
  plan   print the work summary

  srun python infer_ts_chm.py --stage infer --landsat_dir .../time_test/7,54 --cell 7,54 --out_dir ...
"""

import argparse
import glob
import json
import logging
import os
import re
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import rasterio
import torch
from affine import Affine
from omegaconf import OmegaConf
from rasterio.windows import Window

from depthfm.ts_chm import build_ts_chm
from infer_tiles_timeseries import axis_windows, rank_chunk, to_model_input, window_weights

RUN_ROOT = "/flash/project_465002934/Marigold_output"
NODATA = -9999.0


def build_plan(args, years_model):
    pat = os.path.join(args.landsat_dir, f"landsat_*_{args.cell}_p50.jp2")
    paths = {int(os.path.basename(p).split("_")[1]): p for p in glob.glob(pat)}
    if args.input_year is not None:  # single-year model: one map from this year's image
        assert len(years_model) == 1, f"--input_year needs a single-year model, model years {years_model}"
        assert args.input_year in paths, f"no Landsat {args.input_year} for {args.cell} in {args.landsat_dir}"
        paths, years_model = {args.input_year: paths[args.input_year]}, [args.input_year]
    years = sorted(paths)
    assert years, f"no file matches {pat}"
    assert set(years) <= set(years_model), f"Landsat years {years} not all in the model years {years_model}"
    filled = {y: min(years, key=lambda a: (abs(a - y), a)) for y in years_model if y not in paths}
    assert not filled or args.fill_missing, f"Landsat years {years} != model years {years_model} (--fill_missing?)"
    paths.update({y: paths[src] for y, src in filled.items()})
    # Same grid up to float rounding of the transform (-18,17 / 41,-1: one
    # year differs from the others by ~1e-11 px); the most common one is used.
    grids, sizes = {}, {}
    for y in years:
        with rasterio.open(paths[y]) as src:
            grids[y] = (src.crs, src.transform)
            sizes[y] = src.shape
    tfs = [g[1] for g in grids.values()]
    grid = (grids[years[0]][0], max(set(tfs), key=tfs.count))
    for y, (crs, tf) in grids.items():
        d = [abs(u - v) for u, v in zip(tf, grid[1])]
        ok = (crs == grid[0] and max(d[0], d[4]) <= 1e-9 * abs(grid[1].a) and d[1] == d[3] == 0
              and max(d[2], d[5]) <= 1e-6 * abs(grid[1].a))
        assert ok, f"{paths[y]}: CRS / origin / pixel size differ"
    H, W = min(s[0] for s in sizes.values()), min(s[1] for s in sizes.values())
    for y, s in sizes.items():
        if s != (H, W):
            logging.warning(f"{y}: {s[0]}x{s[1]} px, using the common {H}x{W}")
    roffs, _, _ = axis_windows(H, args.window, args.stride)
    coffs, _, _ = axis_windows(W, args.window, args.stride)
    windows = [(r, c) for r in roffs for c in coffs]
    return dict(paths=paths, years=list(years_model), filled=filled, crs=grid[0], ls_tf=grid[1], H=H, W=W,
                windows=windows)


def load_model(run_dir, ckpt, device):
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    d = cfg.dataset
    with open(d.input_stats_file) as f:
        stats = json.load(f)[str(d.stats_year)]
    years = [int(y) for y in d.years]
    model = build_ts_chm(cfg, stats["mean"], stats["std"], len(years), years.index(int(d.anchor_year)), device)
    sd = torch.load(os.path.join(run_dir, "checkpoint", ckpt), map_location="cpu", weights_only=False)
    model.load_state_dict(sd.get("model_state_dict", sd), strict=True)
    model.requires_grad_(False).eval()
    bands = [int(b) for b in d.selected_bands]
    p1 = np.array([stats["p1"][b] for b in bands], np.float32).reshape(-1, 1, 1)
    p99 = np.array([stats["p99"][b] for b in bands], np.float32).reshape(-1, 1, 1)
    return model, cfg, years, bands, p1, p99


def scene_stats(path, bands, step=4):
    """Per-band p1 / p99 of one Landsat file, shaped like load_model's."""
    with rasterio.open(path) as src:
        a = src.read(indexes=[i + 1 for i in bands])[:, ::step, ::step]
    v = a[:, (a > 0).all(0)].astype(np.float32)
    p = np.percentile(v, [1, 99], axis=1).astype(np.float32)
    return p[0].reshape(-1, 1, 1), p[1].reshape(-1, 1, 1)


@torch.no_grad()
def save_retry(path, arr, tries=5):
    """np.save via tmp + rename, retrying transient Lustre EIO (job 24018039 lost a rank to one)."""
    tmp = f"{path}.tmp{os.getpid()}.npy"
    for i in range(tries):
        try:
            np.save(tmp, arr)
            os.replace(tmp, path)
            return
        except OSError as e:
            logging.warning(f"save {path} failed ({e}), retry {i + 1}/{tries}")
            time.sleep(30)
    raise OSError(f"could not save {path}")


def run_infer(args, plan, model, bands, p1, p99, k, rank, world, device):
    part_dir = os.path.join(args.out_dir, ".partial")
    os.makedirs(part_dir, exist_ok=True)
    tag = f"r{rank}of{world}"
    done = os.path.join(part_dir, f"done_{tag}.json")
    if os.path.exists(done):
        logging.info(f"[rank {rank}] partials exist, skipped")
        return
    a, b = rank_chunk(len(plan["windows"]), rank, world)
    mine = plan["windows"][a:b]
    logging.info(f"[rank {rank}] {len(mine)} of {len(plan['windows'])} windows")
    if not mine:
        return
    win, W, T = args.window, plan["W"], len(plan["years"])
    out = win * k
    weight = window_weights("hann", out, win, plan["H"], W)
    r_min, r_max = min(w[0] for w in mine), max(w[0] for w in mine) + win
    read = {}
    for y in plan["years"]:
        p = plan["paths"][y]
        if p not in read:
            with rasterio.open(p) as src:
                read[p] = src.read(indexes=[i + 1 for i in bands], window=Window(0, r_min, W, r_max - r_min))
    imgs = np.stack([read[plan["paths"][y]] for y in plan["years"]])   # (T, C, rows, W) raw
    del read
    n_invalid = int((imgs == 0).any(1).sum())
    logging.info(f"[rank {rank}] rows {r_min}-{r_max}, Landsat px-years with a 0 band: {n_invalid}")
    acc = np.zeros((T, (r_max - r_min) * k, W * k), np.float32)
    wsum = np.zeros(acc.shape[1:], np.float32)
    t0 = time.time()
    for s in range(0, len(mine), args.batch):
        batch = mine[s:s + args.batch]
        raw = np.stack([imgs[:, :, r - r_min:r - r_min + win, c:c + win] for r, c in batch])  # (B, T, C, win, win)
        x = np.stack([[to_model_input(raw[i, t], p1, p99) for t in range(T)] for i in range(len(batch))])
        valid = torch.from_numpy((raw > 0).all(2)).to(device)
        h5 = model(torch.from_numpy(x).to(device), valid)["h5"].float().cpu().numpy()  # (B, T, out, out)
        assert np.isfinite(h5).all(), f"non-finite prediction in windows {batch}"
        for (r, c), p in zip(batch, h5):
            y0, x0 = (r - r_min) * k, c * k
            wgt = weight(r, c)
            acc[:, y0:y0 + out, x0:x0 + out] += p * wgt
            wsum[y0:y0 + out, x0:x0 + out] += wgt
        if (s // args.batch) % 50 == 0:
            el = time.time() - t0
            logging.info(f"[rank {rank}] {s + len(batch)}/{len(mine)} windows, {el / 60:.1f} min, "
                         f"ETA {el / (s + len(batch)) * (len(mine) - s - len(batch)) / 60:.1f} min")
    for t, y in enumerate(plan["years"]):
        if y not in plan["filled"]:
            save_retry(os.path.join(part_dir, f"acc_{y}_{tag}.npy"), acc[t])
    save_retry(os.path.join(part_dir, f"wsum_{tag}.npy"), wsum)
    with open(done, "w") as f:
        json.dump({"r0": r_min * k, "rows": int(acc.shape[1]), "n_windows": len(mine)}, f)
    logging.info(f"[rank {rank}] infer done in {(time.time() - t0) / 60:.1f} min")


def run_merge(args, plan, k, rank, world, run_name):
    part_dir = os.path.join(args.out_dir, ".partial")
    H, W = plan["H"] * k, plan["W"] * k
    tf = plan["ls_tf"] * Affine.scale(1.0 / k)
    dones = sorted(glob.glob(os.path.join(part_dir, "done_r*of*.json")))
    n_inf = {int(re.search(r"of(\d+)\.json$", p).group(1)) for p in dones}
    assert len(n_inf) == 1, f"partials of different infer runs: {n_inf}"
    n_inf = n_inf.pop()
    need = {r for r in range(n_inf) if rank_chunk(len(plan["windows"]), r, n_inf)[1] >
            rank_chunk(len(plan["windows"]), r, n_inf)[0]}
    have = {int(re.search(r"done_r(\d+)of", p).group(1)) for p in dones}
    assert need <= have, f"missing infer partials of ranks {sorted(need - have)}"
    meta = {r: json.load(open(os.path.join(part_dir, f"done_r{r}of{n_inf}.json"))) for r in need}
    wsum = np.zeros((H, W), np.float32)
    for r, m in meta.items():
        wsum[m["r0"]:m["r0"] + m["rows"]] += np.load(os.path.join(part_dir, f"wsum_r{r}of{n_inf}.npy"))
    valid = wsum > 0
    for y in [y for y in plan["years"] if y not in plan["filled"]][rank::world]:
        path = os.path.join(args.out_dir, f"chm_{y}.tif")
        if os.path.exists(path):
            logging.info(f"{y}: exists, skipped")
            continue
        acc = np.zeros((H, W), np.float32)
        for r, m in meta.items():
            acc[m["r0"]:m["r0"] + m["rows"]] += np.load(os.path.join(part_dir, f"acc_{y}_r{r}of{n_inf}.npy"))
        pred = np.full((H, W), NODATA, np.float32)
        pred[valid] = np.maximum(acc[valid] / wsum[valid], 0.0)
        tmp = f"{path}.tmp{os.getpid()}"
        with rasterio.open(tmp, "w", driver="GTiff", height=H, width=W, count=1, dtype="float32", crs=plan["crs"],
                           transform=tf, nodata=NODATA, compress="deflate", predictor=3, tiled=True,
                           blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER", NUM_THREADS="ALL_CPUS") as dst:
            dst.write(pred, 1)
            dst.update_tags(height_units="m", year=str(y), run=run_name, ckpt=args.ckpt, blend="hann",
                            source=os.path.basename(plan["paths"][y]), grid=f"Landsat / {k}")
        os.replace(tmp, path)
        v = pred[valid]
        logging.info(f"{y}: {path} ({W}x{H}), valid {valid.mean():.4%}, mean {v.mean():.2f} m, "
                     f"p95 {np.percentile(v[::97], 95):.2f} m")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["infer", "merge", "plan"], required=True)
    ap.add_argument("--run_dir", default=os.path.join(RUN_ROOT, "ts_chm-7-55-l1"))
    ap.add_argument("--ckpt", default="best.pth")
    ap.add_argument("--landsat_dir", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--window", type=int, default=120, help="Landsat px (training patch 360 px at 5 m)")
    ap.add_argument("--stride", type=int, default=60, help="Landsat px")
    ap.add_argument("--batch", type=int, default=2, help="windows per forward (each = all years)")
    ap.add_argument("--fill_missing", action="store_true",
                    help="model years without a Landsat file: feed the nearest available year, write no map")
    ap.add_argument("--input_year", type=int, default=None,
                    help="single-year model (model.temporal false, one year): run it on this year's image "
                         "(the model has no year input) and write chm_<input_year>.tif")
    ap.add_argument("--scene_norm_year", type=int, default=None,
                    help="scale the input with this scene's own p1 / p99 of that year instead of the training stats")
    args = ap.parse_args()
    rank = int(os.environ.get("SLURM_PROCID", 0))
    world = int(os.environ.get("SLURM_NTASKS", 1))
    if args.stage == "infer" and "INFER_RANK" in os.environ:  # redo one chunk of an earlier n-rank infer
        rank, world = int(os.environ["INFER_RANK"]), int(os.environ["INFER_WORLD"])
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s [r{rank}] %(levelname)s %(message)s")
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = OmegaConf.load(os.path.join(args.run_dir, "config.yaml"))
    years_model = [int(y) for y in cfg.dataset.years]
    k = int(cfg.dataset.out_per_ls)
    plan = build_plan(args, years_model)
    if rank == 0:
        logging.info(f"{args.cell}: years {plan['years'][0]}-{plan['years'][-1]}, Landsat {plan['H']}x{plan['W']}, "
                     f"{len(plan['windows'])} windows of {args.window} px (stride {args.stride}); output "
                     f"{plan['W'] * k}x{plan['H'] * k} px on Landsat / {k}; run {args.run_dir} ({args.ckpt})")
        if plan["filled"]:
            logging.warning(f"model years without a file, fed with another year's image and not written: {plan['filled']}")
    norm = {"input_norm": "training stats"}
    if args.scene_norm_year is not None:
        assert args.scene_norm_year in plan["years"] and args.scene_norm_year not in plan["filled"]
        s_p1, s_p99 = scene_stats(plan["paths"][args.scene_norm_year], [int(b) for b in cfg.dataset.selected_bands])
        norm = {"input_norm": f"scene p1/p99 of {args.scene_norm_year}", "p1": s_p1.ravel().tolist(),
                "p99": s_p99.ravel().tolist()}
        if rank == 0:
            logging.warning(f"input scaled with the scene's own stats: {norm}")
    if args.stage == "plan":
        return
    if args.stage == "infer":
        n = torch.cuda.device_count()
        local = int(os.environ.get("SLURM_LOCALID", 0))
        device = torch.device(f"cuda:{local % n}")
        torch.cuda.set_device(device)
        model, cfg, years, bands, p1, p99 = load_model(args.run_dir, args.ckpt, device)
        if args.scene_norm_year is not None:
            p1, p99 = s_p1, s_p99
        run_infer(args, plan, model, bands, p1, p99, k, rank, world, device)
    else:
        run_merge(args, plan, k, rank, world, os.path.basename(args.run_dir))
        if rank == 0:
            with open(os.path.join(args.out_dir, "info.json"), "w") as f:
                json.dump({"run": args.run_dir, "ckpt": args.ckpt, "cell": args.cell, "landsat_dir": args.landsat_dir,
                           "years": [y for y in plan["years"] if y not in plan["filled"]],
                           "filled_years": {str(y): src for y, src in plan["filled"].items()}, "window": args.window, "stride": args.stride, "blend": "hann",
                           "grid": f"Landsat / {k}", "nodata": NODATA, "units": "m", **norm}, f, indent=1)


if __name__ == "__main__":
    main()
