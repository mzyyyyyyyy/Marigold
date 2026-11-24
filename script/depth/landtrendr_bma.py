"""
Model-averaged, LandTrendr-style temporal smoothing of yearly canopy-height maps ("version B").

Same candidate fits as script/depth/landtrendr_chm.py (origin/new_base-lumi): connected piecewise-linear
least-squares fits with 1..max_segments segments and every possible set of interior vertex years. But instead of
selecting one fit per pixel (hard switches -> spatial spots), every pixel gets the weighted mean of all fits, so the
output changes continuously with the input series:
  log w_m = log prior(m) - BIC_m / 2 - kappa * sum over segments of max(0, slope - max_growth)
  BIC_m   = T ln(SSE_m / T + eps) + (segments + 1) ln T
  prior   = 1 / max_segments per segment count, split equally among the vertex sets of that count
No despiking; the growth limit is a soft penalty (kappa per m/yr above max_growth), not an exclusion.
Fitted heights are clipped at 0 m.

Input : <in_dir>/chm_<year>.tif (one grid, metres, nodata -9999)
Output: <out_dir>/chm_lt_<year>.tif (same grid, float32 metres, nodata -9999 where any input year is nodata)
"""

import argparse
import glob
import itertools
import logging
import math
import os
import re
import time

import numpy as np
import rasterio
import torch
from rasterio.windows import Window

NODATA = -9999.0


def build_models(years, max_segments):
    t = np.asarray(years, np.float64)
    T = len(t)
    models = []
    for k in range(max_segments):
        for inner in itertools.combinations(range(1, T - 1), k):
            X = np.stack([np.ones(T), t - t[0]] + [np.maximum(t - t[v], 0.0) for v in inner], 1)
            models.append(((0,) + inner + (T - 1,), X @ np.linalg.pinv(X)))
    return models


class Averager:
    def __init__(self, years, args, dev):
        self.T = len(years)
        self.t = torch.tensor(years, dtype=torch.float32, device=dev)
        self.args = args
        models = build_models(years, args.max_segments)
        nsets = {}
        for v, _ in models:
            nsets[len(v) - 1] = nsets.get(len(v) - 1, 0) + 1
        self.models = []
        for verts, P in models:
            s = len(verts) - 1
            vi = torch.tensor(verts, device=dev)
            self.models.append((torch.tensor(P.T, dtype=torch.float32, device=dev), vi,
                                self.t[vi[1:]] - self.t[vi[:-1]],
                                math.log(1.0 / args.max_segments / nsets[s]) - 0.5 * (s + 1) * math.log(self.T)))
        self.n_models = len(models)

    @torch.no_grad()
    def __call__(self, y):
        a, T = self.args, self.T
        N = y.shape[0]
        lw_max = torch.full((N,), -float("inf"), device=y.device)
        wsum = torch.zeros(N, device=y.device)
        acc = torch.zeros_like(y)
        for Pt, vi, dt, lprior in self.models:
            f = y @ Pt
            fv = f[:, vi]
            pen = (((fv[:, 1:] - fv[:, :-1]) / dt) - a.max_growth).clamp(min=0).sum(1)
            sse = ((y - f) ** 2).sum(1)
            lw = lprior - 0.5 * T * torch.log(sse / T + a.eps) - a.kappa * pen
            nm = torch.maximum(lw_max, lw)
            so = torch.exp(lw_max - nm)
            w = torch.exp(lw - nm)
            acc = acc * so[:, None] + w[:, None] * f
            wsum = wsum * so + w
            lw_max = nm
        return (acc / wsum[:, None]).clamp(min=0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in_dir", required=True, help="dir with chm_<year>.tif")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_segments", type=int, default=4)
    ap.add_argument("--max_growth", type=float, default=3.0, help="m/yr; faster rises are penalised")
    ap.add_argument("--kappa", type=float, default=5.0, help="log-weight penalty per m/yr above max_growth")
    ap.add_argument("--eps", type=float, default=1e-3, help="m^2, floor of SSE/T in the BIC")
    ap.add_argument("--rows", type=int, default=512, help="rows per chunk (a multiple of the input block height)")
    ap.add_argument("--batch", type=int, default=2_000_000, help="pixels per GPU batch")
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
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    avg = Averager(years, args, dev)
    logging.info(f"{len(years)} years {years[0]}-{years[-1]}, {H}x{W} px, {avg.n_models} candidate fits, device {dev}")

    os.makedirs(args.out_dir, exist_ok=True)
    out_prof = dict(prof, driver="GTiff", count=1, dtype="float32", nodata=NODATA, compress="deflate", predictor=3,
                    tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER", NUM_THREADS="ALL_CPUS")
    tmp = {y: os.path.join(args.out_dir, f"chm_lt_{y}.tif.tmp{os.getpid()}") for y in years}
    dsts = {y: rasterio.open(tmp[y], "w", **out_prof) for y in years}
    t0 = time.time()
    for r0 in range(0, H, args.rows):
        h = min(args.rows, H - r0)
        win = Window(0, r0, W, h)
        stack = np.stack([s.read(1, window=win) for s in srcs], -1).reshape(-1, len(years))
        valid = (stack != NODATA).all(1) & np.isfinite(stack).all(1)
        fit = np.full(stack.shape, NODATA, np.float32)
        idx = np.flatnonzero(valid)
        for b in range(0, idx.size, args.batch):
            sel = idx[b:b + args.batch]
            fit[sel] = avg(torch.from_numpy(stack[sel].astype(np.float32)).to(dev)).cpu().numpy()
        fit = fit.reshape(h, W, len(years))
        for i, y in enumerate(years):
            dsts[y].write(fit[..., i], 1, window=win)
        logging.info(f"rows {r0 + h}/{H}  ({time.time() - t0:.0f} s)")
    params = {k: v for k, v in vars(args).items() if k not in ("in_dir", "out_dir", "rows", "batch")}
    for y in years:
        dsts[y].update_tags(height_units="m", method="landtrendr-style segmentation, model-averaged (version B)",
                            params=str(params), source_years=f"{years[0]}-{years[-1]}", source=paths[y])
        dsts[y].close()
        os.replace(tmp[y], os.path.join(args.out_dir, f"chm_lt_{y}.tif"))
    for s in srcs:
        s.close()
    logging.info(f"done in {time.time() - t0:.0f} s -> {args.out_dir}")


if __name__ == "__main__":
    main()
