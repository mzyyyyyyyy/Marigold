"""
Per-tile, per-year canopy height from a Landsat time series with a CHMv2
baseline run (default baseline_chmv2-lumi-nd2-up8-h120-ub12, best.pth).

Inputs
  --tiles        GeoPackage of tile polygons (any projected CRS) with a "years"
                 attribute, e.g. "2014,2019,2024"
  --landsat_dir  landsat_<year>_<cell>_p50.jp2, one per year, all on the same
                 grid (EPSG:4326, as the training Landsat)

Tile size vs the 480 px model input
  The model was trained on 60/120 Landsat px windows (240/480 output px); it
  accepts other sizes, but those are out of distribution (less context, other
  token count). A 1 km tile is only ~67 x 117 Landsat px (the EPSG:4326 grid
  is 15 m N-S x 8.5 m E-W at 55.5 N), so tiles are NOT predicted on their own.
  For every year the Landsat scene is predicted instead, with the training
  window (120 x 120 Landsat px) on a stride-60 grid, only where a tile of that
  year lies, and every tile is cut out of that mosaic. Each window is
  responsible for its central 60 x 60 px, so every tile pixel lies >= 30
  Landsat px (>= 250 m E-W, 450 m N-S) inside at least one window (except at
  the scene edge), each pixel has one prediction per year, and adjacent tiles
  are seamless.

Blending (--blend)
  hann (default): separable sin^2 weights, 0 at the window edge; at stride =
  window / 2 they sum to exactly 1, so the mosaic is continuous across window
  borders, and the edge predictions (least context) get no weight. Windows at
  the raster edge are flat on their outer half. gaussian: the old
  infer_fm_refiner.py mask, 0.27 at the window edge -> seams every 60 Landsat
  px (240 output px); kept only for comparison.

Whole scene (--whole_scene, no tiles): every year of --cell, the whole scene
(or --region_px), output = mosaic/chm_<year>.tif + a one-row index per year.

Preprocessing is the training/eval one (LazyPatchDataset + CHMv2Height): raw
bands cfg.dataset.selected_bands, per-band min-max with the p1/p99 of
cfg.dataset.input_stats_file[cfg.dataset.year] (the 2019 stats, also for the
other years), clipped to [0, 1]; the model then normalizes with mean/std,
upsamples 8x (input_scale 2 x the 4x target) and predicts metres.

Outputs (<out_dir>)
  mosaic/chm_<year>.tif         float32 metres on the 4x Landsat grid (EPSG:4326,
                                3.75 m N-S x ~2.1 m E-W), nodata -9999 outside
                                the predicted area
  tiles/<year>/<tilekey>_<year>.tif
                                the tile's exact footprint in the tiles' CRS at
                                --res m (bilinear from the mosaic), nodata -9999
  index/<year>.csv              one row per tile: path, mean / p95 height, valid fraction
Heights are clipped at 0 m.

Other regions / label footprints: any GeoPackage of polygons with a "years"
field works; e.g. one output per label shape on the label's own grid, without
the scene mosaic (Open-Canopy-Delta, 1.5 m Lambert-93, Landsat cell 2,54):
  --tiles .../open_canopy_delta_overlap.gpkg --key_field name --landsat_dir .../France
  --cell 2,54 --res 1.5 --mask_geometry --no_mosaic
--res should then divide the polygon's vertex grid (its bounds become the
output's), and --mask_geometry sets pixels outside the polygon to nodata.

Stages (both read SLURM_PROCID / SLURM_NTASKS, see infer_tiles_timeseries.sh)
  infer   all (year, window) items, flattened and split contiguously over the
          ranks; each rank writes its blended sum/weight canvas per year to
          <out_dir>/.partial/ (skipped if present, so a job can resume)
  merge   rank r assembles years[r::world]: mosaic, tile crops, index; then
          deletes that year's partials (a year with an index file is skipped)
"""

import argparse
import csv
import glob
import json
import logging
import math
import os
import re
import sqlite3
import sys
from itertools import groupby

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import rasterio
import torch
from affine import Affine
from omegaconf import OmegaConf
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.warp import reproject
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
from scipy.ndimage import gaussian_filter
from shapely import wkb

from depthfm.chmv2 import load_chmv2_baseline
from train_baseline_chmv2 import _input_mean_std

RUN_ROOT = "/flash/project_465002934/Marigold_output"
RUN = "baseline_chmv2-lumi-nd2-up8-h120-ub12"
NODATA = -9999.0


# -------------------------------------------------------------------------
# Tiles and Landsat grid
# -------------------------------------------------------------------------

def read_gpkg_tiles(path, key_field="tilekey"):
    """Feature records (tilekey = the key_field value, file-name-safe; years;
    geometry; bounds) and the layer CRS, via sqlite + shapely (no GDAL vector
    driver needed)."""
    con = sqlite3.connect(path)
    table, srs_id = con.execute(
        "select table_name, srs_id from gpkg_contents where data_type = 'features'").fetchone()
    cols = [r[1] for r in con.execute(f"pragma table_info('{table}')")]
    geom_col = con.execute(
        "select column_name from gpkg_geometry_columns where table_name = ?", (table,)).fetchone()[0]
    assert key_field in cols and "years" in cols, cols
    tiles = []
    for key, years, blob in con.execute(f"select \"{key_field}\", years, {geom_col} from '{table}' order by fid"):
        blob = bytes(blob)
        assert blob[:2] == b"GP", "not a GeoPackage geometry blob"
        env_len = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 7]
        geom = wkb.loads(blob[8 + env_len:])
        tiles.append({"tilekey": re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key)).strip("_"),
                      "years": sorted(int(y) for y in str(years).split(",") if y.strip()),
                      "geom": geom, "bounds": geom.bounds})
    con.close()
    keys = [t["tilekey"] for t in tiles]
    assert len(set(keys)) == len(keys), f"{key_field} values are not unique (after making them file-name-safe)"
    return tiles, CRS.from_epsg(srs_id)


def landsat_path(landsat_dir, year, cell):
    p = os.path.join(landsat_dir, f"landsat_{year}_{cell}_p50.jp2")
    return p if os.path.exists(p) else None


def tile_pixel_boxes(tiles, tile_crs, ls_crs, ls_transform, height, width):
    """Each tile's bounding box on the Landsat grid (row0, row1, col0, col1),
    from its 4 reprojected corners, clipped to the raster; also whether the
    tile lies fully inside."""
    xs, ys = [], []
    for t in tiles:
        x0, y0, x1, y1 = t["bounds"]
        xs += [x0, x1, x1, x0]
        ys += [y0, y0, y1, y1]
    lon, lat = warp_transform(tile_crs, ls_crs, xs, ys)
    cols, rows = ~ls_transform * (np.asarray(lon), np.asarray(lat))
    cols, rows = cols.reshape(-1, 4), rows.reshape(-1, 4)
    boxes, inside = [], []
    for c, r in zip(cols, rows):
        b = (math.floor(r.min()), math.ceil(r.max()), math.floor(c.min()), math.ceil(c.max()))
        inside.append(b[0] >= 0 and b[2] >= 0 and b[1] <= height and b[3] <= width)
        boxes.append((max(0, b[0]), min(height, b[1]), max(0, b[2]), min(width, b[3])))
    return boxes, inside


def axis_windows(n, win, stride):
    """Window offsets along one axis (last one clamped to n - win) and the
    range each window is responsible for: its central `stride` px, extended to
    the raster edge for the first and last window. The ranges cover [0, n)."""
    offs = list(range(0, n - win + 1, stride))
    if offs[-1] != n - win:
        offs.append(n - win)
    m = (win - stride) // 2
    lo = [0 if i == 0 else o + m for i, o in enumerate(offs)]
    hi = [n if i == len(offs) - 1 else o + m + stride for i, o in enumerate(offs)]
    return offs, lo, hi


def build_plan(args):
    """Deterministic on every rank: tiles, Landsat grid, and the sorted list
    of (year, row, col) windows to predict."""
    if args.whole_scene:  # no tiles: every year of the cell, the whole scene (or --region_px)
        tiles, tile_crs = [], None
        pat = os.path.join(args.landsat_dir, f"landsat_*_{args.cell}_p50.jp2")
        years = sorted(int(os.path.basename(p).split("_")[1]) for p in glob.glob(pat))
    else:
        tiles, tile_crs = read_gpkg_tiles(args.tiles, args.key_field)
        if args.max_tiles:
            tiles = tiles[:args.max_tiles]
        years = sorted({y for t in tiles for y in t["years"]})
    if args.years:
        years = [y for y in years if y in args.years]
    paths = {}
    for y in years:
        p = landsat_path(args.landsat_dir, y, args.cell)
        if p is None:
            logging.warning(f"no Landsat for {y} in {args.landsat_dir}: its tiles are skipped")
        else:
            paths[y] = p
    years = sorted(paths)
    assert years, "nothing to do"

    # All years must share one grid (one mosaic grid, one tile -> pixel mapping):
    # same CRS, origin and pixel size; the extent is the common one (some
    # composites have an extra row or column at the bottom / right).
    grid, sizes = None, {}
    for y in years:
        with rasterio.open(paths[y]) as src:
            g = (src.crs, src.transform)
            sizes[y] = (src.height, src.width)
        assert grid is None or g == grid, f"{paths[y]}: CRS / origin / pixel size differ from {paths[years[0]]}"
        grid = g
    ls_crs, ls_tf = grid
    H, W = min(s[0] for s in sizes.values()), min(s[1] for s in sizes.values())
    for y, s in sizes.items():
        if s != (H, W):
            logging.warning(f"{y}: {s[0]}x{s[1]} px, using the common {H}x{W}")
    if tiles:
        boxes, inside = tile_pixel_boxes(tiles, tile_crs, ls_crs, ls_tf, H, W)
        for t, b, ok in zip(tiles, boxes, inside):
            t["box"] = b
            if not ok:
                logging.warning(f"tile {t['tilekey']} is not fully inside the Landsat scene")

    win, stride = args.window, args.stride
    roffs, rlo, rhi = axis_windows(H, win, stride)
    coffs, clo, chi = axis_windows(W, win, stride)
    windows = []
    for y in years:
        mask = np.zeros((H, W), bool)
        if args.whole_scene:
            r0, r1, c0, c1 = args.region_px or (0, H, 0, W)
            mask[r0:r1, c0:c1] = True
        for t in tiles:
            if y in t["years"]:
                r0, r1, c0, c1 = t["box"]
                mask[max(0, r0 - 1):r1 + 1, max(0, c0 - 1):c1 + 1] = True
        # 2-D prefix sum: does a window's responsibility range touch a tile?
        S = np.pad(mask.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        for ro, a, b in zip(roffs, rlo, rhi):
            for co, c, d in zip(coffs, clo, chi):
                if S[b, d] - S[a, d] - S[b, c] + S[a, c] > 0:
                    windows.append((y, ro, co))
    return dict(tiles=tiles, tile_crs=tile_crs, years=years, paths=paths, ls_crs=ls_crs,
                ls_tf=ls_tf, H=H, W=W, windows=windows)


def rank_chunk(n, rank, world):
    size = -(-n // world)
    return rank * size, min(n, (rank + 1) * size)


# -------------------------------------------------------------------------
# Model and preprocessing
# -------------------------------------------------------------------------

def load_run(run_dir, device):
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    d, m = cfg.dataset, cfg.model
    # the preprocessing below is only the training one for this setup
    assert m.get("input_source", "landsat") == "landsat", "Landsat-input runs only"
    assert d.use_input_minmax and not d.use_input_norm and d.scale_input_to_neg1_1, "unexpected input scaling"
    assert not d.use_target_minmax and not d.use_target_norm, "target is not raw metres"
    mean, std = _input_mean_std(cfg)
    model = load_chmv2_baseline(
        model_dir=m.chmv2_model_id, ckpt_path=os.path.join(run_dir, "checkpoint", "best.pth"),
        mean=mean, std=std, out_in_scale_factor=m.get("out_in_scale_factor", 1),
        upsample_input=m.get("upsample_input_to_target", False),
        input_scale=m.get("input_scale", 1), sampled_head=m.get("sampled_head", False),
    ).to(device).eval()
    with open(d.input_stats_file) as f:
        stats = json.load(f)[str(d.year)]
    bands = list(d.selected_bands)
    p1 = np.array([stats["p1"][b] for b in bands], np.float32).reshape(-1, 1, 1)
    p99 = np.array([stats["p99"][b] for b in bands], np.float32).reshape(-1, 1, 1)
    return model, bands, p1, p99


def to_model_input(raw, p1, p99):
    """(C, h, w) raw Landsat -> the [0, 1] image the model sees in training:
    MinMaxScale (clipped), scale_input_to_neg1_1, then _model_input's (x+1)/2."""
    x = np.clip((raw.astype(np.float32) - p1) / (p99 - p1 + 1e-8), 0.0, 1.0)
    return ((x * 2.0 - 1.0) + 1.0) / 2.0


def blending_mask(size):
    """Same Gaussian weight as infer_fm_refiner.py / predictor_base.py. NOT 0 at
    the window edge (0.27 at mid-edge), so a window's share drops abruptly
    where it ends: visible seams on the stride grid. Kept for comparison."""
    m = np.zeros((size, size), np.float32)
    m[size // 2, size // 2] = 1.0
    m = gaussian_filter(m, sigma=size / 4)
    return m / m.max()


def hann_profile(n, first, last):
    """1-D Hann (sin^2) weight over a window of n px: 0 at both edges, and with
    50 % overlap (stride n/2) neighbouring windows sum to exactly 1, so the
    blend is continuous. A window at the raster edge (first / last along this
    axis) is flat (1) on its outer half, since nothing else covers that side."""
    w = np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2
    if first:
        w[:n // 2] = 1.0
    if last:
        w[n // 2:] = 1.0
    return w.astype(np.float32)


def window_weights(blend, out, win, H, W):
    """weight(row_off, col_off) -> (out, out) blending weight of that window."""
    if blend == "gaussian":
        m = blending_mask(out)
        return lambda r, c: m
    prof = {(f, l): hann_profile(out, f, l) for f in (False, True) for l in (False, True)}
    return lambda r, c: np.outer(prof[(r == 0, r == H - win)], prof[(c == 0, c == W - win)])


# -------------------------------------------------------------------------
# Stages
# -------------------------------------------------------------------------

@torch.no_grad()
def run_infer(args, plan, rank, world, device):
    part_dir = os.path.join(args.out_dir, ".partial")
    os.makedirs(part_dir, exist_ok=True)
    a, b = rank_chunk(len(plan["windows"]), rank, world)
    mine = plan["windows"][a:b]
    logging.info(f"[rank {rank}] {len(mine)} of {len(plan['windows'])} windows")
    if not mine:
        return
    model, bands, p1, p99 = load_run(args.run_dir, device)
    win, k = args.window, args.out_scale
    out = win * k
    W = plan["W"]
    weight = window_weights(args.blend, out, win, plan["H"], W)

    for year, items in groupby(mine, key=lambda w: w[0]):
        items = list(items)
        part = os.path.join(part_dir, f"{year}__r{rank}of{world}.npz")
        if os.path.exists(part):
            continue
        r_min, r_max = min(w[1] for w in items), max(w[1] for w in items) + win
        with rasterio.open(plan["paths"][year]) as src:
            img = src.read(indexes=[i + 1 for i in bands], window=Window(0, r_min, W, r_max - r_min))
        acc = np.zeros(((r_max - r_min) * k, W * k), np.float32)
        wsum = np.zeros_like(acc)
        for s in range(0, len(items), args.batch):
            batch = items[s:s + args.batch]
            x = np.stack([to_model_input(img[:, r - r_min:r - r_min + win, c:c + win], p1, p99)
                          for _, r, c in batch])
            pred = model(torch.from_numpy(x).to(device), target_size=(out, out))[:, 0].float().cpu().numpy()
            assert np.isfinite(pred).all(), f"non-finite prediction in {year} {batch}"
            for (_, r, c), p in zip(batch, pred):
                y0, x0 = (r - r_min) * k, c * k
                wgt = weight(r, c)
                acc[y0:y0 + out, x0:x0 + out] += p * wgt
                wsum[y0:y0 + out, x0:x0 + out] += wgt
        tmp = part + f".tmp{os.getpid()}.npz"
        np.savez(tmp, acc=acc, wsum=wsum, r0=r_min * k)
        os.replace(tmp, part)
        logging.info(f"[rank {rank}] {year}: {len(items)} windows, rows {r_min}-{r_max} -> {part}")


def write_tif(path, arr, crs, transform, big=False, **tags):
    tmp = f"{path}.tmp{os.getpid()}"
    opts = dict(compress="deflate", predictor=3, tiled=True, blockxsize=512, blockysize=512,
                BIGTIFF="IF_SAFER", NUM_THREADS="ALL_CPUS") if big else dict(compress="deflate", predictor=3)
    with rasterio.open(tmp, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs=crs, transform=transform, nodata=NODATA, **opts) as dst:
        dst.write(arr.astype(np.float32), 1)
        dst.update_tags(height_units="m", **tags)
    os.replace(tmp, path)


def run_merge(args, plan, rank, world):
    part_dir = os.path.join(args.out_dir, ".partial")
    k = args.out_scale
    H, W = plan["H"] * k, plan["W"] * k
    mosaic_tf = plan["ls_tf"] * Affine.scale(1.0 / k)
    for d in ("mosaic", "index"):
        os.makedirs(os.path.join(args.out_dir, d), exist_ok=True)

    for year in plan["years"][rank::world]:
        index_path = os.path.join(args.out_dir, "index", f"{year}.csv")
        if os.path.exists(index_path):
            logging.info(f"{year}: done already")
            continue
        parts = sorted(glob.glob(os.path.join(part_dir, f"{year}__r*of*.npz")))
        assert parts, f"{year}: no partials in {part_dir}"
        # the infer stage's world size is in the names: check every rank holding
        # windows of this year wrote its partial
        n_infer = {int(re.search(r"of(\d+)\.npz$", p).group(1)) for p in parts}
        assert len(n_infer) == 1, f"{year}: partials of different runs {n_infer}"
        n_infer = n_infer.pop()
        need = {r for r in range(n_infer)
                if any(w[0] == year for w in plan["windows"][slice(*rank_chunk(len(plan["windows"]), r, n_infer))])}
        have = {int(re.search(r"__r(\d+)of", p).group(1)) for p in parts}
        assert need <= have, f"{year}: missing partials of ranks {sorted(need - have)}"

        acc = np.zeros((H, W), np.float32)
        wsum = np.zeros((H, W), np.float32)
        for p in parts:
            with np.load(p) as z:
                r0, h = int(z["r0"]), z["acc"].shape[0]
                acc[r0:r0 + h] += z["acc"]
                wsum[r0:r0 + h] += z["wsum"]
        valid = wsum > 0
        pred = np.full((H, W), NODATA, np.float32)
        pred[valid] = np.maximum(acc[valid] / wsum[valid], 0.0)
        del acc, wsum
        src_name = os.path.basename(plan["paths"][year])
        mosaic_path = os.path.join(args.out_dir, "mosaic", f"chm_{year}.tif")
        if args.whole_scene or not args.no_mosaic:
            write_tif(mosaic_path, pred, plan["ls_crs"], mosaic_tf, big=True, source=src_name,
                      run=os.path.basename(args.run_dir), blend=args.blend)
            logging.info(f"{year}: mosaic written")

        rows = []
        if args.whole_scene:  # one index row: the predicted region of the mosaic
            r0, r1, c0, c1 = args.region_px or (0, plan["H"], 0, plan["W"])
            v = pred[r0 * k:r1 * k, c0 * k:c1 * k]
            ok = v[v != NODATA]
            rows.append({"tilekey": "scene", "year": year, "path": mosaic_path, "width": W, "height": H,
                         "res_m": "", "valid_frac": ok.size / v.size, "mean_m": float(ok.mean()),
                         "p95_m": float(np.percentile(ok, 95)), "landsat": src_name})
        else:
            tile_dir = os.path.join(args.out_dir, "tiles", str(year))
            os.makedirs(tile_dir, exist_ok=True)
        for t in plan["tiles"]:
            if year not in t["years"]:
                continue
            x0, y0, x1, y1 = t["bounds"]
            n_x, n_y = round((x1 - x0) / args.res), round((y1 - y0) / args.res)
            dst_tf = Affine(args.res, 0, x0, 0, -args.res, y1)
            r0, r1, c0, c1 = t["box"]
            pad = 2  # source margin for the bilinear kernel
            sr0, sr1 = max(0, r0 * k - pad), min(H, r1 * k + pad)
            sc0, sc1 = max(0, c0 * k - pad), min(W, c1 * k + pad)
            src = np.ascontiguousarray(pred[sr0:sr1, sc0:sc1])
            dst = np.full((n_y, n_x), NODATA, np.float32)
            reproject(src, dst, src_transform=mosaic_tf * Affine.translation(sc0, sr0), src_crs=plan["ls_crs"],
                      src_nodata=NODATA, dst_transform=dst_tf, dst_crs=plan["tile_crs"], dst_nodata=NODATA,
                      resampling=Resampling.bilinear)
            inside = np.ones(dst.shape, bool)
            if args.mask_geometry:  # nodata outside the feature's own shape (pixel centres)
                inside = geometry_mask([t["geom"]], out_shape=dst.shape, transform=dst_tf, invert=True)
                dst[~inside] = NODATA
            path = os.path.join(tile_dir, f"{t['tilekey']}_{year}.tif")
            write_tif(path, dst, plan["tile_crs"], dst_tf, big=dst.size > 4096 ** 2, source=src_name,
                      tilekey=t["tilekey"], year=str(year), run=os.path.basename(args.run_dir))
            v = dst[inside & (dst != NODATA)]
            rows.append({"tilekey": t["tilekey"], "year": year, "path": path, "width": n_x, "height": n_y,
                         "res_m": args.res, "valid_frac": v.size / max(1, int(inside.sum())),
                         "mean_m": float(v.mean()) if v.size else float("nan"),
                         "p95_m": float(np.percentile(v, 95)) if v.size else float("nan"),
                         "landsat": src_name})
        tmp = index_path + f".tmp{os.getpid()}"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, index_path)
        n_bad = sum(r["valid_frac"] < 1 for r in rows)
        logging.info(f"{year}: {len(rows)} tiles written ({n_bad} not fully covered)")
        for p in parts:
            os.remove(p)
    logging.info(f"[rank {rank}] merge done")


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["infer", "merge", "plan"], required=True,
                    help="plan: only print the work summary")
    ap.add_argument("--run_dir", default=os.path.join(RUN_ROOT, RUN))
    ap.add_argument("--tiles", default="/flash/project_465002934/dataset_time/subset_LS_13_61/tiles.gpkg")
    ap.add_argument("--landsat_dir", default="/flash/project_465002934/data/Landsat/Denmark")
    ap.add_argument("--cell", default="13,61")
    ap.add_argument("--out_dir", default=os.path.join(RUN_ROOT, f"_tiles_LS_13_61_{RUN}"))
    ap.add_argument("--window", type=int, default=120, help="Landsat px (training patch: 120 -> 480 output px)")
    ap.add_argument("--stride", type=int, default=60, help="Landsat px")
    ap.add_argument("--out_scale", type=int, default=4, help="output px per Landsat px (training target ratio)")
    ap.add_argument("--res", type=float, default=2.5, help="tile output pixel size in the tiles' CRS units (m)")
    ap.add_argument("--key_field", default="tilekey", help="GeoPackage field naming each feature's output")
    ap.add_argument("--mask_geometry", action="store_true",
                    help="nodata outside each feature's polygon (default: its whole bounding box)")
    ap.add_argument("--no_mosaic", action="store_true", help="do not write mosaic/chm_<year>.tif")
    ap.add_argument("--whole_scene", action="store_true",
                    help="no tiles: predict the whole Landsat scene for every year of --cell in --landsat_dir "
                         "(--years to restrict); output = mosaic per year")
    ap.add_argument("--region_px", type=int, nargs=4, default=None, metavar=("ROW0", "ROW1", "COL0", "COL1"),
                    help="with --whole_scene: only this Landsat-pixel box (e.g. a smoke test)")
    ap.add_argument("--blend", choices=["hann", "gaussian"], default="hann",
                    help="window blending weight; gaussian = the old one, which leaves seams")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--years", type=int, nargs="+", default=None, help="only these years")
    ap.add_argument("--max_tiles", type=int, default=0, help="debug: first N tiles of the GeoPackage")
    args = ap.parse_args()
    assert (args.window - args.stride) % 2 == 0 and args.stride <= args.window

    rank = int(os.environ.get("SLURM_PROCID", 0))
    world = int(os.environ.get("SLURM_NTASKS", 1))
    logging.basicConfig(level=logging.INFO if rank == 0 or args.stage != "infer" else logging.WARNING,
                        format=f"%(asctime)s [r{rank}] %(levelname)s %(message)s")

    plan = build_plan(args)
    if rank == 0:
        per_year = {y: sum(w[0] == y for w in plan["windows"]) for y in plan["years"]}
        per_year_t = {y: sum(y in t["years"] for t in plan["tiles"]) for y in plan["years"]}
        logging.info(f"{len(plan['tiles'])} tiles; Landsat {plan['H']}x{plan['W']} px; "
                     f"tiles per year {per_year_t}; windows per year {per_year} (total {len(plan['windows'])})")
    if args.stage == "plan":
        return
    if args.stage == "infer":
        local = int(os.environ.get("SLURM_LOCALID", 0))
        idx = local % max(1, torch.cuda.device_count())
        torch.cuda.set_device(idx)
        # Same as the training scripts (MIOpen find-db write otherwise kills the first conv).
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        run_infer(args, plan, rank, world, torch.device(f"cuda:{idx}"))
    else:
        run_merge(args, plan, rank, world)


if __name__ == "__main__":
    main()
