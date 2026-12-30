"""
Build the time-series CHM dataset for one Landsat cell (config/ts_chm-7-55.yaml,
doc/time_series_chm_design.md section 6). No PlanetScope anywhere.

Stored like nd2: patch coordinates as pkl lists of dicts (pool + train/val/test
+ a json summary), pixels as GeoTIFFs read lazily by window at training time.

Stages (--stages, run in this order; each refuses to overwrite without --force):

  landsat  decode every year's landsat_<y>_<cell>_p50.jp2 once into a tiled
           GeoTIFF (dataset.landsat_dir), re-read it and assert it is
           bit-identical to the JP2. Training then reads GeoTIFF windows
           (fast; no OpenJPEG in forked DataLoader workers).
  chm      the 2023 label (uint16 dm, nodata 65535, not on the Landsat grid)
           -> GDAL 'average' onto the 5 m grid = Landsat grid / out_per_ls
           (same origin), x chm_src_scale -> float32 metres, NaN nodata.
  pool     random-crop pool, the same sampling as LazyPatchDataset._process_tile
           (num_patches_per_tile attempts per patch size, crops >95% zero
           dropped, at most num_patches_per_target_range + 1 crops per p75
           height group), seeded. One change: crops are drawn on whole Landsat
           pixels (output coords multiple of out_per_ls), so the input window
           and the target window cover exactly the same ground.
  split    src/util/spatial_split.build_split, unchanged (whole blocks per
           split, patches inside the margin-shrunk block interior, val/test on
           a non-overlapping eval_patch grid, overlap asserts). Extra checks:
           every patch is Landsat-pixel aligned, and patches of different
           splits are >= 2*margin px apart on the output grid (hence disjoint
           on the Landsat grid too).
  pseudo   ub12's whole-scene per-year mosaics (4x Landsat grid, from
           infer_tiles_timeseries.py --whole_scene) -> exact 4->3 area average
           (src/util/ts_grid.py) -> dataset.pseudo_dir/chm_<y>.tif on the 5 m grid.
           Needs the teacher inference job first (see make_dataset_time.sh).
  bma      version B (landtrendr_bma.py --in_dir <teacher mosaic> --out_dir
           dataset.teacher_bma_dir, GPU) -> same 4->3 average -> dataset.bma_dir.
           Validation reference only ("teacher + version B").
  stats    full-pixel reference statistics (root/stats/{LS,CHM}_<cell>_statistics.json,
           LS_test2_statistics.json format + diagnostics). Diagnostic only:
           training keeps ub12's 2019 nd2 stats.

Coordinates are output (5 m) px for output_*, Landsat px for input_*; the
dicts keep LazyPatchDataset's key names (minus every *_hr key).

  singularity exec --bind /flash/project_465002934:/flash/project_465002934 \
      /flash/project_465002934/env/marigold_env.sif \
      python script/depth/make_dataset_time.py --config config/ts_chm-7-55.yaml --stages landsat chm pool split
"""

import argparse
import collections
import json
import os
import pickle
import random
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window

from src.util.config_util import recursive_load_config
from src.util.spatial_split import SPLITS, build_split, patch_rect
from src.util.ts_grid import down43_np

ZERO_FRAC_MAX = 0.95  # LazyPatchDataset._process_tile / make_spatial_split rule
TEACHER_NODATA = -9999.0


def landsat_src(d, y):
    return os.path.join(d.landsat_src_dir, f"landsat_{y}_{d.cell}_p50.jp2")


def landsat_tif(d, y):
    return os.path.join(d.landsat_dir, f"landsat_{y}_{d.cell}_p50.tif")


def out_grid(d):
    """crs, transform, H, W of the 5 m grid, and the Landsat height/width."""
    k = int(d.out_per_ls)
    with rasterio.open(landsat_src(d, d.anchor_year)) as src:
        return src.crs, src.transform * Affine.scale(1.0 / k), src.height * k, src.width * k, src.height, src.width


def _check_new(paths, force):
    existing = [p for p in paths if os.path.exists(p)]
    if existing and not force:
        sys.exit(f"Refusing to overwrite (use --force): {existing}")


def _float_profile(crs, transform, H, W):
    return dict(driver="GTiff", height=H, width=W, count=1, dtype="float32", crs=crs, transform=transform,
                nodata=np.nan, tiled=True, blockxsize=256, blockysize=256, compress="deflate", predictor=3,
                BIGTIFF="IF_SAFER")


def _atomic_write(path, arr, profile, **tags):
    tmp = path + ".tmp"
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(arr if arr.ndim == 3 else arr[None])
        if tags:
            dst.update_tags(**tags)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------
def stage_landsat(d, force):
    os.makedirs(d.landsat_dir, exist_ok=True)
    _check_new([landsat_tif(d, y) for y in d.years], force)
    ref, report = None, {}
    for y in d.years:
        t0 = time.time()
        with rasterio.open(landsat_src(d, y)) as src:
            a = src.read()
            prof = dict(driver="GTiff", height=src.height, width=src.width, count=src.count,
                        dtype=a.dtype.name, crs=src.crs, transform=src.transform, nodata=None,
                        tiled=True, blockxsize=256, blockysize=256, compress="deflate", predictor=2,
                        BIGTIFF="IF_SAFER")
            grid = (src.crs, src.transform, src.shape)
        ref = ref or grid
        assert grid == ref, f"{y}: grid {grid} differs from {d.years[0]}'s {ref}"
        _atomic_write(landsat_tif(d, y), a, prof, source=os.path.basename(landsat_src(d, y)))
        with rasterio.open(landsat_tif(d, y)) as chk:
            assert np.array_equal(chk.read(), a), f"{y}: GeoTIFF != JP2"
        rgb = a[list(d.selected_bands)]
        invalid = float((rgb == 0).any(0).mean())
        report[y] = {"invalid_frac_rgb0": invalid, "median_rgb": [int(np.median(b)) for b in rgb]}
        print(f"{y}: {a.shape} {a.dtype}, invalid (any RGB == 0) {invalid:.4%}, "
              f"median RGB {report[y]['median_rgb']}, {time.time() - t0:.0f}s, verified", flush=True)
    with open(os.path.join(d.landsat_dir, "landsat_report.json"), "w") as f:
        json.dump(report, f, indent=1)


def stage_chm(d, force):
    _check_new([d.chm_path], force)
    os.makedirs(os.path.dirname(d.chm_path), exist_ok=True)
    crs, transform, H, W, _, _ = out_grid(d)
    dst = np.full((H, W), np.nan, np.float32)
    t0 = time.time()
    with rasterio.open(d.chm_src) as src:
        print(f"label {d.chm_src}: {src.width}x{src.height}, {src.res}, {src.crs}, nodata {src.nodata}")
        assert src.crs == crs
        reproject(rasterio.band(src, 1), dst, src_nodata=float(d.chm_src_nodata), dst_transform=transform,
                  dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.average, num_threads=8,
                  warp_mem_limit=4096)
    dst *= float(d.chm_src_scale)
    v = dst[np.isfinite(dst)]
    print(f"5 m grid {W}x{H}, res {transform.a:.6g} x {-transform.e:.6g} deg, {time.time() - t0:.0f}s")
    print(f"valid {v.size / dst.size:.4%}; metres p0/1/25/50/75/99/100 "
          f"{np.round(np.percentile(v, [0, 1, 25, 50, 75, 99, 100]), 2).tolist()}; zero frac {np.mean(v == 0):.3f}")
    _atomic_write(d.chm_path, dst, _float_profile(crs, transform, H, W), height_units="m",
                  year=str(d.anchor_year), source=os.path.basename(d.chm_src), resampling="average")


def _read_chm(d):
    """Whole 5 m label in memory, NaN -> 0 (the dataset's own NaN rule)."""
    with rasterio.open(d.chm_path) as src:
        return np.nan_to_num(src.read(1), nan=0.0, posinf=0.0, neginf=0.0)


def _coord(d, y_out, x_out, ph, pw):
    k = int(d.out_per_ls)
    assert y_out % k == 0 and x_out % k == 0 and ph % k == 0 and pw % k == 0
    return {
        "tile_id": d.cell,
        "output_path": d.chm_path,
        "input_crop_y": y_out // k, "input_crop_x": x_out // k,
        "input_patch_height": ph // k, "input_patch_width": pw // k,
        "output_crop_y": y_out, "output_crop_x": x_out,
        "output_patch_height": ph, "output_patch_width": pw,
        "scale_factor_x": 1.0 / k, "scale_factor_y": 1.0 / k,
    }


def stage_pool(d, force):
    _check_new([d.pool_coord_path], force)
    k = int(d.out_per_ls)
    _, _, H, W, ls_h, ls_w = out_grid(d)
    chm = _read_chm(d)
    assert chm.shape == (H, W)
    edges = list(d.target_range_edges)
    rng = random.Random(int(d.pool_seed))
    pool = []
    for P in d.patch_sizes:
        ph = pw = int(P)
        quota = {i: 0 for i in range(len(edges) - 1)}  # reset per patch size, as in _process_tile
        max_y, max_x = (H - ph) // k, (W - pw) // k  # in Landsat px
        n_ok = 0
        for _ in range(int(d.num_patches_per_tile)):
            y, x = rng.randint(0, max_y) * k, rng.randint(0, max_x) * k
            if y // k + ph // k > ls_h or x // k + pw // k > ls_w:
                continue
            patch = chm[y:y + ph, x:x + pw]
            if np.mean(patch == 0) > ZERO_FRAC_MAX:
                continue
            g = int(np.digitize([np.percentile(patch, 75)], edges[1:-1])[0])
            if quota[g] > int(d.num_patches_per_target_range):
                continue
            quota[g] += 1
            pool.append(_coord(d, y, x, ph, pw))
            n_ok += 1
        print(f"patch {P}: {n_ok} crops, per height group {list(quota.values())}", flush=True)
    os.makedirs(os.path.dirname(d.pool_coord_path), exist_ok=True)
    with open(d.pool_coord_path + ".tmp", "wb") as f:
        pickle.dump(pool, f)
    os.replace(d.pool_coord_path + ".tmp", d.pool_coord_path)
    print(f"pool: {len(pool)} patches -> {d.pool_coord_path}")


def _assert_split_gap(splits, gap):
    """Every pair of patches from different splits is >= gap px apart
    (Chebyshev distance between the rectangles)."""
    rects = {s: np.array([patch_rect(p) for p in splits[s]]) for s in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            B = rects[b]
            for r in rects[a]:
                dy = np.maximum(0, np.maximum(B[:, 0] - r[2], r[0] - B[:, 2]))
                dx = np.maximum(0, np.maximum(B[:, 1] - r[3], r[1] - B[:, 3]))
                dmin = int(np.min(np.maximum(dy, dx)))
                assert dmin >= gap, f"{a} patch {r.tolist()} is {dmin} px from a {b} patch (< {gap})"


def stage_split(d, force):
    k = int(d.out_per_ls)
    out_dir = os.path.dirname(d.pool_coord_path)
    paths = {"train": d.patch_coord_path, "val": d.val_coord_path, "test": d.test_coord_path}
    json_path = os.path.join(out_dir, f"{d.split_name}.json")
    _check_new([*paths.values(), json_path], force)
    for v in (d.block_size, d.block_margin, d.eval_patch):
        assert int(v) % k == 0, f"{v} not a multiple of out_per_ls={k}"
    with open(d.pool_coord_path, "rb") as f:
        pool = pickle.load(f)
    _, _, H, W, ls_h, ls_w = out_grid(d)
    chm = _read_chm(d)
    edges = list(d.target_range_edges)
    P = int(d.eval_patch)

    def make_eval_patch(t, y, x):
        if y < 0 or x < 0 or y + P > H or x + P > W:
            return None
        patch = chm[y:y + P, x:x + P]
        if np.mean(patch == 0) > ZERO_FRAC_MAX:
            return None
        c = _coord(d, y, x, P, P)
        p75 = float(np.percentile(patch, 75))
        c.update(p75=p75, height_group=int(np.digitize([p75], edges[1:-1])[0]))
        return c

    splits, info = build_split(pool, train_split=float(d.train_split), val_split=float(d.val_split),
                               seed=int(d.split_seed), block_size=int(d.block_size), margin=int(d.block_margin),
                               eval_patch=P, make_eval_patch=make_eval_patch,
                               per_tile_seed=bool(d.get("split_per_tile_seed", False)))
    for s in SPLITS:
        for p in splits[s]:
            assert p["output_crop_y"] % k == 0 and p["output_crop_x"] % k == 0
            assert p["input_crop_y"] * k == p["output_crop_y"] and p["input_crop_x"] * k == p["output_crop_x"]
            assert p["input_crop_y"] + p["input_patch_height"] <= ls_h
            assert p["input_crop_x"] + p["input_patch_width"] <= ls_w
    gap = 2 * int(d.block_margin)
    _assert_split_gap(splits, gap)

    info.update(pool_coord_path=d.pool_coord_path, target_range_edges=edges, out_per_ls=k,
                min_gap_between_splits_px=gap,
                height_group_counts={s: np.bincount([p["height_group"] for p in splits[s]],
                                                    minlength=len(edges) - 1).tolist() for s in ("val", "test")},
                n_patches_by_size={s: dict(collections.Counter(p["output_patch_height"] for p in splits[s]))
                                   for s in SPLITS})
    for s in SPLITS:
        with open(paths[s] + ".tmp", "wb") as f:
            pickle.dump(splits[s], f)
        os.replace(paths[s] + ".tmp", paths[s])
    with open(json_path, "w") as f:
        json.dump(info, f, indent=1)
    print("Overlap checks passed (across splits; within val; within test; "
          f"Landsat-pixel aligned; >= {gap} px gap between splits).")
    print(f"patches: {info['n_patches']}  by size: {info['n_patches_by_size']}")
    print(f"blocks: {info['n_blocks']}")
    print(f"dropped from pool (crossing block border): {info['n_pool_dropped_crossing_block_border']}")
    print(f"eval grid patches rejected (out of tile / mostly empty): {info['n_eval_grid_rejected']}")
    print(f"eval height-group counts: {info['height_group_counts']}")
    print(f"wrote {list(paths.values())} and {json_path}")


def stage_pseudo(d, force):
    _down43_dir(d, d.teacher_mosaic_dir, "chm_{y}.tif", d.pseudo_dir, force)


def stage_bma(d, force):
    """Version B (landtrendr_bma.py run on the teacher mosaics) -> 5 m, the
    'teacher + version B' reference of the validation metrics."""
    _down43_dir(d, d.teacher_bma_dir, "chm_lt_{y}.tif", d.bma_dir, force)


def _down43_dir(d, src_dir, src_name, out_dir, force, strip=512):
    os.makedirs(out_dir, exist_ok=True)
    outs = {y: os.path.join(out_dir, f"chm_{y}.tif") for y in d.years}
    _check_new(list(outs.values()), force)
    crs, transform, H, W, ls_h, ls_w = out_grid(d)
    prof = _float_profile(crs, transform, H, W)
    for y in d.years:
        t0 = time.time()
        src_path = os.path.join(src_dir, src_name.format(y=y))
        tmp = outs[y] + ".tmp"
        n_nan = 0
        with rasterio.open(src_path) as src, rasterio.open(tmp, "w", **prof) as dst:
            assert src.crs == crs and (src.height, src.width) == (4 * ls_h, 4 * ls_w), \
                f"{src_path}: expected the 4x Landsat grid {4 * ls_h}x{4 * ls_w}, got {src.height}x{src.width}"
            ft = src.transform
            assert np.allclose([ft.a * 4, ft.e * 4, ft.c, ft.f],
                               [transform.a * 3, transform.e * 3, transform.c, transform.f]), "grid mismatch"
            for r0 in range(0, ls_h, strip):
                r1 = min(ls_h, r0 + strip)
                a = src.read(1, window=Window(0, 4 * r0, 4 * ls_w, 4 * (r1 - r0))).astype(np.float32)
                a[a == TEACHER_NODATA] = np.nan
                b = down43_np(a)
                n_nan += int(np.isnan(b).sum())
                dst.write(b, 1, window=Window(0, 3 * r0, 3 * ls_w, 3 * (r1 - r0)))
            dst.update_tags(height_units="m", year=str(y), source=src_path, resampling="exact area 4->3")
        os.replace(tmp, outs[y])
        print(f"{y}: -> {outs[y]}, NaN {n_nan / (H * W):.4%}, {time.time() - t0:.0f}s", flush=True)


def _hist_percentile(h, q):
    """np.percentile (linear) of the integers whose counts are h."""
    cs = np.cumsum(h)
    pos = q / 100.0 * (cs[-1] - 1)
    lo = np.searchsorted(cs, np.floor(pos) + 1)
    hi = np.searchsorted(cs, np.ceil(pos) + 1)
    return float(lo + (hi - lo) * (pos - np.floor(pos)))


def stage_stats(d, force):
    """Full-pixel reference statistics of this cell, NOT used by training
    (training keeps ub12's 2019 nd2 stats). Same definition as
    LS_test2_statistics.json (reproduced on the nd2 2019 tiles to 3 decimals):
    p1/p99 of the raw values; mean/std of the values min-max scaled with
    those p1/p99 and clipped to [0, 1]. Pixels with any band == 0 excluded.
    Also: raw mean/std, and the fraction of pixels clipped below p1 / above
    p99 under ub12's stats (what the model actually sees)."""
    out_dir = os.path.join(d.root, "stats")
    tag = d.cell.replace(",", "-")
    paths = {k: os.path.join(out_dir, f"{k}_{tag}_statistics.json") for k in ("LS", "CHM")}
    _check_new(list(paths.values()), force)
    with open(d.input_stats_file) as f:
        ub = json.load(f)[str(d.stats_year)]
    ub_p1, ub_p99 = np.array(ub["p1"]), np.array(ub["p99"])
    ls = {}
    for y in d.years:
        t0 = time.time()
        with rasterio.open(landsat_tif(d, y)) as src:
            a = src.read()
        valid = (a > 0).all(0)
        e = {k: [] for k in ("mean", "std", "p1", "p99", "raw_mean", "raw_std",
                             "frac_below_ub12_p1", "frac_above_ub12_p99")}
        for b in range(a.shape[0]):
            v = a[b][valid]
            h = np.bincount(v, minlength=65536)
            p1, p99 = _hist_percentile(h, 1), _hist_percentile(h, 99)
            vals = np.arange(h.size, dtype=np.float64)
            n = h.sum()
            c = np.clip((vals - p1) / (p99 - p1 + 1e-8), 0, 1)
            m = (h * c).sum() / n
            rm = (h * vals).sum() / n
            e["mean"].append(m)
            e["std"].append(float(np.sqrt((h * c * c).sum() / n - m * m)))
            e["p1"].append(p1)
            e["p99"].append(p99)
            e["raw_mean"].append(rm)
            e["raw_std"].append(float(np.sqrt((h * vals * vals).sum() / n - rm * rm)))
            e["frac_below_ub12_p1"].append(float(h[:int(np.ceil(ub_p1[b]))].sum() / n))
            e["frac_above_ub12_p99"].append(float(h[int(np.floor(ub_p99[b])) + 1:].sum() / n))
        e["n_valid_px"] = int(valid.sum())
        ls[str(y)] = e
        print(f"{y}: p1 {e['p1'][:3]} p99 {e['p99'][:3]} mean(clip) {np.round(e['mean'][:3], 4).tolist()} "
              f"clipped vs ub12 below {np.round(e['frac_below_ub12_p1'][:3], 4).tolist()} "
              f"above {np.round(e['frac_above_ub12_p99'][:3], 4).tolist()} ({time.time() - t0:.0f}s)", flush=True)
    with rasterio.open(d.chm_path) as src:
        v = src.read(1)
    v = v[np.isfinite(v)].astype(np.float64)
    chm = {str(d.anchor_year): {"mean": [float(v.mean())], "std": [float(v.std())],
                                "p1": [float(np.percentile(v, 1))], "p99": [float(np.percentile(v, 99))],
                                "zero_frac": float(np.mean(v == 0)), "n_valid_px": int(v.size),
                                "grid": "5 m (Landsat / out_per_ls)", "units": "m"}}
    print(f"CHM {d.anchor_year}: {chm[str(d.anchor_year)]}")
    os.makedirs(out_dir, exist_ok=True)
    for k, obj in (("LS", ls), ("CHM", chm)):
        with open(paths[k], "w") as f:
            json.dump(obj, f, indent=1)
        print(f"wrote {paths[k]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/ts_chm-7-55.yaml")
    ap.add_argument("--stages", nargs="+", required=True,
                    choices=["landsat", "chm", "pool", "split", "pseudo", "stats", "bma"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    d = recursive_load_config(args.config).dataset
    for s in args.stages:
        print(f"===== stage {s} =====", flush=True)
        {"landsat": stage_landsat, "chm": stage_chm, "pool": stage_pool, "split": stage_split,
         "pseudo": stage_pseudo, "stats": stage_stats, "bma": stage_bma}[s](d, args.force)


if __name__ == "__main__":
    main()
