"""
ECHOSAT vs our LandTrendr-segmented CHM time series on one Landsat cell.

Stages
  fetch   (needs internet, e.g. a login node) ECHOSAT (https://echosat.uni-muenster.de,
          10 m, UTM, int16 cm, 7 bands = 2018..2024) inside the Landsat cell's
          footprint, read by window over HTTP (no full download):
          <out_dir>/echosat/echosat_<year>.tif, float32 metres, nodata -9999 outside
          the cell or where ECHOSAT has none. Native ECHOSAT grid.
  align   both onto one common --res m grid (default 5 m) in ECHOSAT's UTM CRS,
          aligned to ECHOSAT's 10 m grid (--res must divide 10), over the cell:
          ECHOSAT by nearest neighbour (each 10 m pixel = an exact (10/res)^2 block,
          values unchanged); ours (<lt_dir>/chm_lt_<year>.tif, 4x Landsat, EPSG:4326,
          ~3.75 m N-S x 2.5 m E-W here) by GDAL 'average' (mean of the native pixels
          in each cell). <out_dir>/compare_<res>m/{echosat,ours}_<year>.tif; pixels
          outside the cell or without ECHOSAT are nodata in both.
  fig3    the analysis of ECHOSAT's Fig. 3, for both on that grid, on the pixels
          valid in every year 2018..2024 in both: 2018 vs 2024 height (2-D
          histogram), pixels losing > 5 m from 2018 to 2024 = disturbed; for the
          others, median height change since 2018 per year, by 1 m class of 2018
          height. Streamed over row chunks with histograms (medians to 0.02 m).
          <out_dir>/fig3_<res>m/{fig3_compare.png, medians.csv, summary.json,
          maps_overview.png}

ECHOSAT itself is never processed over time: only cropped (fetch) and resampled (align).

Caveat: ECHOSAT is trained on GEDI rh98 (top-of-canopy height of a ~25 m
footprint, 10 m pixels); ours on 3 m ALS CHMs (pixel heights, gaps included),
so absolute heights differ by construction. The comparison is about the
temporal behaviour.
"""

import argparse
import csv
import glob
import json
import logging
import os

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.warp import reproject
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window, from_bounds
from shapely.geometry import Polygon

NODATA = -9999.0
YEARS = list(range(2018, 2025))
ECHOSAT_URL = "https://echosat.uni-muenster.de/ECHOSAT_{tile}.tif"


def cell_footprint(landsat_dir, cell):
    """Common extent of the cell's yearly Landsat composites (lon/lat polygon, densified)."""
    files = sorted(glob.glob(os.path.join(landsat_dir, f"landsat_*_{cell}_p50.jp2")))
    assert files, landsat_dir
    with rasterio.open(files[0]) as s:
        crs, tf = s.crs, s.transform
    H = W = None
    for f in files:
        with rasterio.open(f) as s:
            assert (s.crs, s.transform) == (crs, tf), f
            H = s.height if H is None else min(H, s.height)
            W = s.width if W is None else min(W, s.width)
    x0, y1 = tf * (0, 0)
    x1, y0 = tf * (W, H)
    n = 200
    xs = list(np.linspace(x0, x1, n)) + [x1] * n + list(np.linspace(x1, x0, n)) + [x0] * n
    ys = [y1] * n + list(np.linspace(y1, y0, n)) + [y0] * n + list(np.linspace(y0, y1, n))
    return crs, xs, ys


def write_tif(path, arr, crs, transform, **tags):
    tmp = f"{path}.tmp{os.getpid()}"
    with rasterio.open(tmp, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype="float32",
                       crs=crs, transform=transform, nodata=NODATA, compress="deflate", predictor=3, tiled=True,
                       blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER") as dst:
        dst.write(arr.astype(np.float32), 1)
        dst.update_tags(height_units="m", **tags)
    os.replace(tmp, path)


def stage_fetch(args):
    out = os.path.join(args.out_dir, "echosat")
    os.makedirs(out, exist_ok=True)
    url = "/vsicurl/" + ECHOSAT_URL.format(tile=args.echosat_tile)
    ls_crs, xs, ys = cell_footprint(args.landsat_dir, args.cell)
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="120", GDAL_HTTP_MAX_RETRY="5",
               GDAL_HTTP_RETRY_DELAY="5", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_HTTP_MULTIPLEX="YES",
               GDAL_HTTP_VERSION="2", CPL_VSIL_CURL_CHUNK_SIZE="4194304")
    with rasterio.Env(**env), rasterio.open(url) as src:
        assert src.count == len(YEARS), f"expected {len(YEARS)} bands (2018..2024), got {src.count}"
        ux, uy = warp_transform(ls_crs, src.crs, xs, ys)
        poly = Polygon(zip(ux, uy))
        b = poly.bounds
        win = from_bounds(*b, transform=src.transform).round_offsets(op="floor").round_lengths(op="ceil")
        tf = src.window_transform(win)
        full = Window(0, 0, src.width, src.height)
        inner = win.intersection(full)
        if (inner.width, inner.height) != (win.width, win.height):
            logging.warning(f"the cell extends beyond {args.echosat_tile}: those pixels are nodata")
        inside = geometry_mask([poly], out_shape=(int(win.height), int(win.width)), transform=tf, invert=True)
        logging.info(f"ECHOSAT {args.echosat_tile} {src.crs}: window {int(win.width)}x{int(win.height)} px, "
                     f"{inside.mean():.1%} inside the cell")
        r_off, c_off = int(inner.row_off - win.row_off), int(inner.col_off - win.col_off)
        for i, y in enumerate(YEARS):
            path = os.path.join(out, f"echosat_{y}.tif")
            if os.path.exists(path):
                continue
            raw = src.read(i + 1, window=inner)
            arr = np.full((int(win.height), int(win.width)), NODATA, np.float32)
            v = np.where(raw == src.nodata, NODATA, raw.astype(np.float32) / 100.0)
            arr[r_off:r_off + raw.shape[0], c_off:c_off + raw.shape[1]] = v
            arr[~inside] = NODATA
            write_tif(path, arr, src.crs, tf, source=ECHOSAT_URL.format(tile=args.echosat_tile), band=str(i + 1),
                      year=str(y), note="ECHOSAT canopy height, cm/100, cropped to Landsat cell " + args.cell)
            logging.info(f"{y}: {path}  valid {np.mean(arr != NODATA):.1%}")


def compare_dir(args, kind):
    return os.path.join(args.out_dir, f"{kind}_{args.res:g}m")


def stage_align(args):
    """Both onto a --res m grid in ECHOSAT's CRS, aligned to its 10 m grid:
    ECHOSAT nearest (exact blocks), ours average."""
    out = compare_dir(args, "compare")
    os.makedirs(out, exist_ok=True)
    k = 10.0 / args.res
    assert abs(k - round(k)) < 1e-9, "--res must divide ECHOSAT's 10 m"
    k = int(round(k))
    with rasterio.open(os.path.join(args.out_dir, "echosat", f"echosat_{YEARS[0]}.tif")) as e:
        crs = e.crs
        tf = e.transform * rasterio.Affine.scale(1.0 / k)  # same origin, res / k
        shape = (e.height * k, e.width * k)
    for y in YEARS:
        p_e, p_o = (os.path.join(out, f"{n}_{y}.tif") for n in ("echosat", "ours"))
        if os.path.exists(p_e) and os.path.exists(p_o):
            continue
        with rasterio.open(os.path.join(args.out_dir, "echosat", f"echosat_{y}.tif")) as e:
            raw = e.read(1)
        ech = np.repeat(np.repeat(raw, k, axis=0), k, axis=1)  # nearest on an aligned grid = exact k x k blocks
        del raw
        ours = np.full(shape, NODATA, np.float32)
        with rasterio.open(os.path.join(args.lt_dir, f"chm_lt_{y}.tif")) as s:
            reproject(rasterio.band(s, 1), ours, src_nodata=NODATA, dst_transform=tf, dst_crs=crs,
                      dst_nodata=NODATA, resampling=Resampling.average, num_threads=8)
        both = (ech != NODATA) & (ours != NODATA)  # inside the cell, ECHOSAT present, ours present
        ech[~both] = NODATA
        ours[~both] = NODATA
        write_tif(p_e, ech, crs, tf, year=str(y),
                  note=f"ECHOSAT raw (cm/100), {args.res:g} m blocks of its 10 m pixels (nearest)")
        write_tif(p_o, ours, crs, tf, year=str(y),
                  note=f"ours (ub12 + LandTrendr), mean of native pixels per {args.res:g} m cell")
        logging.info(f"{y}: {shape[1]}x{shape[0]} px at {args.res:g} m, valid {both.mean():.1%}")
        del ech, ours, both


def stage_fig3(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    out = compare_dir(args, "fig3")
    os.makedirs(out, exist_ok=True)
    cmp = compare_dir(args, "compare")
    methods = {"ECHOSAT": lambda y: os.path.join(cmp, f"echosat_{y}.tif"),
               "Ours (ub12 + LandTrendr)": lambda y: os.path.join(cmp, f"ours_{y}.tif")}
    srcs = {m: [rasterio.open(p(y)) for y in YEARS] for m, p in methods.items()}
    ref = srcs["Ours (ub12 + LandTrendr)"][0]
    for ss in srcs.values():
        for s in ss:
            assert (s.crs, s.transform, s.shape) == (ref.crs, ref.transform, ref.shape), s.name
    H, W = ref.shape
    Y, ncls = len(YEARS), int(args.max_h)
    he = np.arange(0, args.max_h + 1e-6, 0.5)            # 2018 vs 2024 histogram
    de = np.arange(-15.01, 15.01 + 1e-6, 0.02)           # change since 2018 (medians to 0.02 m, 0 = a bin centre)
    se = np.arange(-4, 4 + 1e-6, 0.05)                   # year-to-year steps (plot)
    ae = np.arange(0, 20 + 1e-6, 0.01)                   # |step| (median)
    ve = np.arange(0, 60 + 1e-6, 0.01)                   # heights (median)
    nb = de.size - 1

    def binidx(x, e):
        return np.clip(((x - e[0]) / (e[1] - e[0])).astype(np.int64), 0, e.size - 2)

    acc = {m: dict(h2d=np.zeros((he.size - 1,) * 2), dh=np.zeros(ncls * Y * nb, np.int64),
                   steps=np.zeros(se.size - 1), absstep=np.zeros(ae.size - 1, np.int64),
                   h18=np.zeros(ve.size - 1, np.int64), h24=np.zeros(ve.size - 1, np.int64),
                   n=0, dist=0, nsteps=0, below=0, above=0, sign=0, nsign=0) for m in methods}
    for r0 in range(0, H, args.rows):
        win = Window(0, r0, W, min(args.rows, H - r0))
        st = {m: np.stack([s.read(1, window=win) for s in ss]) for m, ss in srcs.items()}  # (Y, h, W)
        valid = np.ones(st["ECHOSAT"].shape[1:], bool)
        for a in st.values():
            valid &= (a != NODATA).all(0)
        if not valid.any():
            continue
        for m, a in st.items():
            A = acc[m]
            h = a[:, valid]                                   # (Y, N)
            h18, h24 = h[0], h[-1]
            dist = h24 < h18 - 5.0
            A["n"] += h18.size
            A["dist"] += int(dist.sum())
            A["h2d"] += np.histogram2d(h18, h24, bins=[he, he])[0]
            A["h18"] += np.bincount(binidx(h18, ve), minlength=ve.size - 1)
            A["h24"] += np.bincount(binidx(h24, ve), minlength=ve.size - 1)
            hu = h[:, ~dist]
            cls = np.floor(hu[0]).astype(np.int64)
            keep = cls < ncls
            hu, cls = hu[:, keep], cls[keep]
            dh = hu - hu[0]
            flat = (cls[None] * Y + np.arange(Y)[:, None]) * nb + binidx(dh, de)
            A["dh"] += np.bincount(flat.ravel(), minlength=ncls * Y * nb)
            steps = np.diff(hu, axis=0)
            A["steps"] += np.histogram(steps, bins=se)[0]
            A["absstep"] += np.bincount(binidx(np.abs(steps).ravel(), ae), minlength=ae.size - 1)
            A["nsteps"] += steps.size
            A["below"] += int((steps < -2).sum())
            A["above"] += int((steps > 3).sum())
            A["sign"] += int((np.sign(steps[1:]) * np.sign(steps[:-1]) < 0).sum())
            A["nsign"] += steps[1:].size
        if (r0 // args.rows) % 20 == 0:
            logging.info(f"rows {r0 + win.height}/{H}")

    def med(counts, e):  # median of a histogram along the last axis (bin centre); nan if empty
        c = np.cumsum(counts, axis=-1)
        n = c[..., -1]
        i = np.argmax(c >= (n / 2.0)[..., None], axis=-1)
        return np.where(n > 0, (e[i] + e[i + 1]) / 2.0, np.nan)

    n_valid = acc["ECHOSAT"]["n"]
    logging.info(f"{n_valid} pixels of our grid valid in all years in both")
    summary, rows = {"grid": f"{args.res:g} m, {ref.crs}, aligned to ECHOSAT's 10 m grid", "n_pixels": n_valid,
                     "years": YEARS, "disturbance_rule": "h2024 < h2018 - 5 m", "classes": "1 m bins of 2018 height",
                     "min_pixels_per_class": args.min_count,
                     "echosat": "raw maps, 10 m pixels split into exact blocks (nearest)",
                     "ours": "ub12 + LandTrendr, mean of native pixels per cell"}, []
    fig, ax = plt.subplots(2, 3, figsize=(19, 11), gridspec_kw=dict(width_ratios=[1, 1.15, 1]))
    cmap = plt.get_cmap("viridis")
    for i, (m, A) in enumerate(acc.items()):
        hist = np.where(A["h2d"] > 0, A["h2d"], np.nan)
        pm = ax[i, 0].pcolormesh(he, he, hist.T, norm=LogNorm(), cmap="magma_r")
        ax[i, 0].plot([0, args.max_h], [0, args.max_h], "k--", lw=0.8)
        ax[i, 0].plot([5, args.max_h], [0, args.max_h - 5], color="tab:red", lw=0.8)
        ax[i, 0].set(xlabel="height 2018 (m)", ylabel="height 2024 (m)", title=f"{m}: 2018 vs 2024",
                     xlim=(0, args.max_h), ylim=(0, args.max_h), aspect="equal")
        ax[i, 0].text(1, args.max_h - 3, f"disturbed (> 5 m loss, below red line): {A['dist'] / A['n']:.1%}",
                      fontsize=9)
        fig.colorbar(pm, ax=ax[i, 0], label="pixels")
        dh = A["dh"].reshape(ncls, Y, nb)
        meds = med(dh, de)                                   # (ncls, Y)
        ncl = dh[:, 0, :].sum(-1)
        rate = {}
        for c in range(ncls):
            if ncl[c] < args.min_count:
                continue
            ax[i, 1].plot(YEARS, meds[c], color=cmap(c / args.max_h), lw=1.2)
            rate[c] = meds[c, -1] / (YEARS[-1] - YEARS[0])
            rows.append({"method": m, "class_m": c, "n": int(ncl[c]),
                         **{f"dh_{y}": round(float(v), 4) for y, v in zip(YEARS, meds[c])}})
        ax[i, 1].axhline(0, color="k", lw=0.6)
        ax[i, 1].set(xlabel="year", ylabel="median height change since 2018 (m)",
                     title=f"{m}: undisturbed pixels, by 1 m class of 2018 height")
        fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, args.max_h)), ax=ax[i, 1],
                     label="2018 height class (m)")
        ax[0, 2].plot(list(rate), list(rate.values()), "o-", ms=3, label=m)
        ax[1, 2].stairs(A["steps"] / max(1, A["steps"].sum()) / np.diff(se), se, label=m)
        summary[m] = {
            "disturbed_frac": A["dist"] / A["n"],
            "median_h2018_m": float(med(A["h18"], ve)), "median_h2024_m": float(med(A["h24"], ve)),
            "undisturbed_median_change_2018_2024_m": float(med(dh[:, -1, :].sum(0), de)),
            "undisturbed_year_to_year_abs_step_median_m": float(med(A["absstep"], ae)),
            "undisturbed_frac_steps_below_minus2m": A["below"] / A["nsteps"],
            "undisturbed_frac_steps_above_3m": A["above"] / A["nsteps"],
            "undisturbed_frac_sign_changes": A["sign"] / A["nsign"],
        }
    ax[0, 2].axhline(0, color="k", lw=0.6)
    ax[0, 2].set(xlabel="2018 height class (m)", ylabel="median growth 2018-2024 (m/yr)",
                 title="median growth rate of undisturbed pixels")
    ax[0, 2].legend(fontsize=9)
    ax[1, 2].set(xlabel="year-to-year change (m)", ylabel="density", title="year-to-year steps, undisturbed pixels")
    ax[1, 2].legend(fontsize=9)
    fig.suptitle(f"Landsat cell {args.cell}, common {args.res:g} m grid: {n_valid / 1e6:.0f} M pixels, "
                 f"{YEARS[0]}-{YEARS[-1]}", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_compare.png"), dpi=110)
    plt.close(fig)

    with open(os.path.join(out, "medians.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logging.info(json.dumps(summary, indent=2))

    # overview maps (decimated): 2018, 2024, 2024 - 2018 for both
    s = args.overview_step
    shp = (H // s, W // s)
    ov = {m: [ss[0].read(1, out_shape=shp), ss[-1].read(1, out_shape=shp)] for m, ss in srcs.items()}
    v = np.ones(shp, bool)
    for a18, a24 in ov.values():
        v &= (a18 != NODATA) & (a24 != NODATA)
    fig, ax = plt.subplots(2, 3, figsize=(15, 11))
    for i, (m, (a18, a24)) in enumerate(ov.items()):
        a18, a24 = np.where(v, a18, np.nan), np.where(v, a24, np.nan)
        ax[i, 0].imshow(a18, cmap="plasma", vmin=0, vmax=args.max_h); ax[i, 0].set_title(f"{m} 2018")
        ax[i, 1].imshow(a24, cmap="plasma", vmin=0, vmax=args.max_h); ax[i, 1].set_title(f"{m} 2024")
        ax[i, 2].imshow(a24 - a18, cmap="RdBu", vmin=-10, vmax=10); ax[i, 2].set_title(f"{m} 2024 - 2018 (±10 m)")
    for x in ax.flat:
        x.set_xticks([]); x.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(out, "maps_overview.png"), dpi=90)
    plt.close(fig)
    for ss in srcs.values():
        for s_ in ss:
            s_.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["fetch", "align", "fig3"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--landsat_dir", default="/flash/project_465002934/data/Landsat/time_test/7,54")
    ap.add_argument("--cell", default="7,54")
    ap.add_argument("--echosat_tile", default="T32U", help="ECHOSAT file covering the cell (UTM zone + MGRS band)")
    ap.add_argument("--lt_dir", default=None, help="dir with chm_lt_<year>.tif (default <out_dir>/landtrendr)")
    ap.add_argument("--max_h", type=float, default=40.0)
    ap.add_argument("--min_count", type=int, default=2000, help="min pixels for a height class to be plotted")
    ap.add_argument("--overview_step", type=int, default=8)
    ap.add_argument("--rows", type=int, default=512, help="rows per chunk in fig3")
    ap.add_argument("--res", type=float, default=5.0, help="common grid (m) for align / fig3; must divide 10")
    args = ap.parse_args()
    args.lt_dir = args.lt_dir or os.path.join(args.out_dir, "landtrendr")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    {"fetch": stage_fetch, "align": stage_align, "fig3": stage_fig3}[args.stage](args)


if __name__ == "__main__":
    main()
