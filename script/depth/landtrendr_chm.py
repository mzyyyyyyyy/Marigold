"""
LandTrendr-style temporal segmentation of yearly canopy-height maps
(Kennedy et al. 2010), vectorized on the GPU for whole scenes.

Input : <in_dir>/chm_<year>.tif, one map per year on one grid (e.g. the
        mosaics of infer_tiles_timeseries.py --whole_scene), metres.
Output: <out_dir>/chm_lt_<year>.tif, the fitted (segmented) height of every
        year, same grid, float32 metres (>= 0), nodata -9999 where any input
        year is nodata.

Per pixel, as LandTrendr:
  1. despike: an interior year b between a and c is replaced by (a + c) / 2 when
     |a - c| / max(|b - a|, |b - c|) < 1 - spike_threshold (default 0.9), i.e. a
     one-year excursion whose neighbours agree; --despike_passes passes.
  2. segment: connected piecewise-linear fits with 1..max_segments segments,
     vertices at the first and last year plus up to max_segments - 1 interior
     years. LandTrendr searches vertices heuristically (over-fit, then cull);
     here every vertex set is fitted by least squares (each is a fixed linear
     projection), so for each segment count the best fit is found exactly.
     A fit whose any segment rises faster than --max_growth m/yr is not
     allowed (LandTrendr's recovery constraint, in height units).
  3. select: p-value of the fit's F statistic for each segment count (interior
     vertices counted as parameters, since their years are searched); take the
     most complex model whose p <= p_best / best_model_proportion (0.75). If even
     the best p > --pval_threshold (0.05), no significant segmentation: a single
     line with slope capped at --max_growth (mean-centred least squares).
Fitted heights are clipped at 0 m.
"""

import argparse
import glob
import itertools
import logging
import os
import re
import time

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from scipy.special import fdtrc

NODATA = -9999.0


def build_models(years, max_segments):
    """Every vertex set: (vertex indices incl. ends, projection matrix P (T, T))
    of the least-squares connected piecewise-linear (hinge-basis) fit."""
    t = np.asarray(years, np.float64)
    T = len(t)
    models = []
    for k in range(max_segments):  # k interior vertices -> k + 1 segments
        for inner in itertools.combinations(range(1, T - 1), k):
            X = np.stack([np.ones(T), t - t[0]] + [np.maximum(t - t[v], 0.0) for v in inner], 1)
            P = X @ np.linalg.pinv(X)
            models.append(((0,) + inner + (T - 1,), P))
    return models


def despike(y, threshold, passes):
    """(N, T) series; LandTrendr-style one-year spike dampening."""
    for _ in range(passes):
        a, b, c = y[:, :-2], y[:, 1:-1], y[:, 2:]
        big = torch.maximum((b - a).abs(), (b - c).abs())
        spike = (big > 0) & ((a - c).abs() < (1.0 - threshold) * big)
        if not spike.any():
            break
        y = y.clone()
        y[:, 1:-1] = torch.where(spike, (a + c) / 2, b)
    return y


@torch.no_grad()
def segment(y, years, models, args):
    """(N, T) float32 series on the device -> (N, T) fitted heights."""
    N, T = y.shape
    dev = y.device
    t = torch.tensor(years, dtype=torch.float32, device=dev)
    y = despike(y, args.spike_threshold, args.despike_passes)
    n_seg = max(len(v) - 1 for v, _ in models)
    best_sse = torch.full((n_seg, N), float("inf"), device=dev)
    best_idx = torch.full((n_seg, N), -1, dtype=torch.long, device=dev)
    for m, (verts, P) in enumerate(models):
        Pt = torch.tensor(P.T, dtype=torch.float32, device=dev)
        f = y @ Pt
        sse = ((y - f) ** 2).sum(1)
        vi = torch.tensor(verts, device=dev)
        fv = f[:, vi]
        slope = (fv[:, 1:] - fv[:, :-1]) / (t[vi[1:]] - t[vi[:-1]])
        sse = torch.where((slope <= args.max_growth + 1e-4).all(1), sse, torch.full_like(sse, float("inf")))
        k = len(verts) - 2  # segments - 1
        better = sse < best_sse[k]
        best_sse[k] = torch.where(better, sse, best_sse[k])
        best_idx[k] = torch.where(better, torch.full_like(best_idx[k], m), best_idx[k])

    # F-test p-value per segment count. The vertex years are searched, not
    # given, so each interior vertex also counts as a parameter: s segments ->
    # (s + 1) hinge coefficients + (s - 1) vertex positions = 2s parameters,
    # df1 = 2s - 1, df2 = T - 2s (without this, noise gets segmented).
    sst = ((y - y.mean(1, keepdim=True)) ** 2).sum(1).double().cpu().numpy()
    sse = best_sse.double().cpu().numpy()
    p = np.ones((n_seg, N))
    for k in range(n_seg):
        d1, d2 = 2 * (k + 1) - 1, T - 2 * (k + 1)
        if d2 <= 0:
            continue
        ok = np.isfinite(sse[k]) & (sst > 1e-9)
        F = np.full(N, 0.0)
        F[ok] = ((sst[ok] - sse[k][ok]) / d1) / np.maximum(sse[k][ok] / d2, 1e-12)
        p[k] = np.where(ok, fdtrc(d1, d2, np.maximum(F, 0.0)), 1.0)
    p_best = p.min(0)
    eligible = p <= (p_best / args.best_model_proportion)[None]
    k_sel = n_seg - 1 - np.argmax(eligible[::-1], axis=0)  # most segments among eligible
    use_fit = p_best <= args.pval_threshold
    chosen = best_idx.cpu().numpy()[k_sel, np.arange(N)]
    chosen = np.where(use_fit, chosen, -1)

    out = torch.empty_like(y)
    chosen_t = torch.from_numpy(chosen).to(dev)
    for m in np.unique(chosen):
        sel = chosen_t == int(m)
        ys = y[sel]
        if m < 0:  # no significant segmentation: one line, slope capped at max_growth
            tc = t - t.mean()
            s = (ys - ys.mean(1, keepdim=True)) @ tc / (tc @ tc)
            s = s.clamp(max=args.max_growth)
            out[sel] = ys.mean(1, keepdim=True) + s[:, None] * tc[None]
        else:
            out[sel] = ys @ torch.tensor(models[int(m)][1].T, dtype=torch.float32, device=dev)
    return out.clamp(min=0.0), chosen, k_sel + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in_dir", required=True, help="dir with chm_<year>.tif")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_segments", type=int, default=4)
    ap.add_argument("--spike_threshold", type=float, default=0.9)
    ap.add_argument("--despike_passes", type=int, default=3)
    ap.add_argument("--max_growth", type=float, default=3.0, help="m/yr; faster-rising segments are not allowed")
    ap.add_argument("--pval_threshold", type=float, default=0.05)
    ap.add_argument("--best_model_proportion", type=float, default=0.75)
    ap.add_argument("--rows", type=int, default=512, help="rows per chunk (a multiple of the input block height)")
    ap.add_argument("--batch", type=int, default=4_000_000, help="pixels per GPU batch")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    paths = {int(re.search(r"chm_(\d{4})\.tif$", p).group(1)): p for p in glob.glob(os.path.join(args.in_dir, "chm_*.tif"))}
    years = sorted(paths)
    assert len(years) >= 4, years
    srcs = [rasterio.open(paths[y]) for y in years]
    prof = srcs[0].profile
    for s in srcs[1:]:
        assert (s.crs, s.transform, s.shape) == (srcs[0].crs, srcs[0].transform, srcs[0].shape), s.name
    H, W = srcs[0].shape
    models = build_models(years, args.max_segments)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"{len(years)} years {years[0]}-{years[-1]}, {H}x{W} px, {len(models)} vertex sets, device {dev}")

    os.makedirs(args.out_dir, exist_ok=True)
    out_prof = dict(prof, driver="GTiff", count=1, dtype="float32", nodata=NODATA, compress="deflate", predictor=3,
                    tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER", NUM_THREADS="ALL_CPUS")
    tmp = {y: os.path.join(args.out_dir, f"chm_lt_{y}.tif.tmp{os.getpid()}") for y in years}
    dsts = {y: rasterio.open(tmp[y], "w", **out_prof) for y in years}
    hist = np.zeros(args.max_segments + 2, np.int64)  # pixels per selected segment count (0 = no fit)
    t0 = time.time()
    for r0 in range(0, H, args.rows):
        h = min(args.rows, H - r0)
        win = Window(0, r0, W, h)
        stack = np.stack([s.read(1, window=win) for s in srcs], -1).reshape(-1, len(years))  # (N, T)
        valid = (stack != NODATA).all(1) & np.isfinite(stack).all(1)
        fit = np.full(stack.shape, NODATA, np.float32)
        idx = np.flatnonzero(valid)
        for b in range(0, idx.size, args.batch):
            sel = idx[b:b + args.batch]
            y = torch.from_numpy(stack[sel].astype(np.float32)).to(dev)
            f, chosen, nseg = segment(y, years, models, args)
            fit[sel] = f.cpu().numpy()
            hist += np.bincount(np.where(chosen < 0, 0, nseg), minlength=hist.size)[:hist.size]
        fit = fit.reshape(h, W, len(years))
        for i, y in enumerate(years):
            dsts[y].write(fit[..., i], 1, window=win)
        if (r0 // args.rows) % 10 == 0:
            logging.info(f"rows {r0 + h}/{H}  ({time.time() - t0:.0f} s)")
    for y in years:
        dsts[y].update_tags(height_units="m", method="landtrendr-style segmentation",
                            params=str({k: v for k, v in vars(args).items() if k not in ("in_dir", "out_dir")}),
                            source_years=f"{years[0]}-{years[-1]}")
        dsts[y].close()
        os.replace(tmp[y], os.path.join(args.out_dir, f"chm_lt_{y}.tif"))
    for s in srcs:
        s.close()
    tot = max(1, hist.sum())
    logging.info("selected model: " + ", ".join(
        [f"no significant fit {hist[0] / tot:.1%}"] + [f"{k} seg {hist[k] / tot:.1%}" for k in range(1, hist.size)]))
    logging.info(f"done in {time.time() - t0:.0f} s -> {args.out_dir}")


if __name__ == "__main__":
    main()
