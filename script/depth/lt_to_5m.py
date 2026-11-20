"""
Standalone: put more years of our LandTrendr maps on the existing 5 m comparison
grid, exactly as compare_echosat.py --stage align did for 2018-2024.

  landtrendr/chm_lt_<year>.tif (4x Landsat grid, EPSG:4326)
    -> mean of the native pixels in each 5 m cell (GDAL 'average')
    -> nodata (-9999) wherever the template is nodata
    -> <out_dir>/ours_<year>.tif (float32 metres, same grid as the template)

The grid (CRS, transform, size) and the valid-pixel mask come from an existing
compare_5m/ours_<year>.tif (the template), so the new years line up pixel for
pixel with the old ones. Needs only rasterio + numpy.

  python lt_to_5m.py --lt_dir landtrendr --template compare_5m/ours_2018.tif \
      --out_dir compare_5m --years 2013 2014 2015 2016 2017 2025

Self-check: --verify 2018 recomputes 2018 and compares it with the template;
it should match exactly (or to float rounding).
"""

import argparse
import os

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

NODATA = -9999.0


def to_grid(lt_path, crs, transform, shape, threads):
    out = np.full(shape, NODATA, np.float32)
    with rasterio.open(lt_path) as src:
        reproject(rasterio.band(src, 1), out, src_nodata=NODATA, dst_transform=transform, dst_crs=crs,
                  dst_nodata=NODATA, resampling=Resampling.average, num_threads=threads)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lt_dir", required=True, help="dir with chm_lt_<year>.tif")
    ap.add_argument("--template", required=True, help="an existing compare_5m/ours_<year>.tif")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--verify", type=int, default=None, help="recompute this year and compare with the template")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    with rasterio.open(args.template) as t:
        crs, transform, shape = t.crs, t.transform, t.shape
        mask = t.read(1) != NODATA
    print(f"template {args.template}: {crs}, {transform.a:g} m, {shape[1]}x{shape[0]} px, valid {mask.mean():.1%}")
    assert mask.any(), "the template has no valid pixels"

    if args.verify is not None:
        a = to_grid(os.path.join(args.lt_dir, f"chm_lt_{args.verify}.tif"), crs, transform, shape, args.threads)
        a[~mask] = NODATA
        with rasterio.open(args.template) as t:
            b = t.read(1)
        same_mask = np.array_equal(a != NODATA, b != NODATA)
        d = np.abs(a[mask].astype(np.float64) - b[mask])
        print(f"verify {args.verify}: same nodata mask {same_mask}, max |diff| {d.max():.2e} m, "
              f"mean |diff| {d.mean():.2e} m")

    os.makedirs(args.out_dir, exist_ok=True)
    for y in args.years:
        path = os.path.join(args.out_dir, f"ours_{y}.tif")
        if os.path.exists(path):
            print(f"{y}: {path} exists, skipped")
            continue
        a = to_grid(os.path.join(args.lt_dir, f"chm_lt_{y}.tif"), crs, transform, shape, args.threads)
        a[~mask] = NODATA
        n_missing = int((mask & (a == NODATA)).sum())
        tmp = path + ".tmp"
        with rasterio.open(tmp, "w", driver="GTiff", height=shape[0], width=shape[1], count=1, dtype="float32",
                           crs=crs, transform=transform, nodata=NODATA, compress="deflate", predictor=3,
                           tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER") as dst:
            dst.write(a, 1)
            dst.update_tags(height_units="m", year=str(y),
                            note=f"ours (ub12 + LandTrendr), mean of native pixels per {transform.a:g} m cell")
        os.replace(tmp, path)
        v = a[a != NODATA]
        print(f"{y}: {path}  mean {v.mean():.2f} m, p95 {np.percentile(v, 95):.2f} m"
              + (f"  WARNING {n_missing} template-valid px without data" if n_missing else ""))


if __name__ == "__main__":
    main()
