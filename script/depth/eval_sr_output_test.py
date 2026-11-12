"""
Pseudo-PS output of baseline_sr4ir-lumi-nd-cqmix (best.pth, the checkpoint of the
summary evaluation) against the real PlanetScope patch on the FULL test split: does
the generated image add spatial detail that real PS does not have?

Written under --out_dir (the summary evaluation's _summary_test_nd):
  tif/<run>_sr/<patch_key>.tif  georeferenced float32 RGB in PS-minmax [-1, 1], the raw
                                SR output (the space the SR is trained in)
  png/<run>_sr/<patch_key>.png  rendered as png/ps and png/landsat: (x + 1) / 2, clipped
  panels_sr_vs_ps/<patch_key>.png  bilinear / SR / PS: full, centre zoom, detail below 15 m
  metrics/sr_vs_ps.{md,json}, sr_vs_ps_spectrum.png, per_patch_sr_vs_ps.csv

Compared in PS-minmax space, pixel-pooled. Control: Landsat bilinearly upsampled plus
an affine colour map fitted on --n_fit train patches ("bilinear+color", as
eval_sr_vs_ps.py), which adds no spatial detail.
  bands      for block B, detail = x - LP_B(x) as scale_decomp.py; per channel, mean over
             RGB: energy ratio E to PS, correlation r with PS, detail R2. r^2 is the
             share of the image's detail energy that lines up with PS.
  added      a = HP_B(SR) - HP_B(bilinear+color) is what the SR added; t = HP_B(PS) -
             HP_B(bilinear+color) is what bilinear misses. R2(a, t) > 0 means the added
             detail reduces the error of bilinear at this scale, < 0 that it increases it.
  edges      on luminance, Sobel magnitude; thresholds at PS gradient percentiles of the
             fit patches. Precision = share of edge pixels with a PS edge within tol px,
             so 1 - precision is the false-edge rate. Chance = the same against the
             horizontally flipped PS patch (same edge density, unrelated location).
  spectrum   luminance, Hann window, radial bins by wavelength, pooled over patches:
             power relative to PS, and magnitude-squared coherence with PS.

Landsat / PS misregistration also lowers fine-scale agreement, so band, added and edge
results are also given (the spectrum only) after a per-patch integer shift of up to
--max_shift px, the one that maximises the circular cross-correlation with PS of detail
below 60 m. The search can only favour the image being shifted: treat aligned numbers
as an upper bound on its agreement with PS. Positive controls: real PS under a known
(0.5, 0.5) or (1, 1) px shift, to see what the band and spectrum measures still report
for true detail at such a residual misregistration.

Launch (one task per GPU, reuses the summary launcher):
  sbatch -p dev-g --nodes=1 --time=01:00:00 --job-name=sr_vs_ps --output=sr_vs_ps_%j.out \
    --error=sr_vs_ps_%j.err --export=ALL,SCRIPT=$(pwd)/script/depth/eval_sr_output_test.py \
    script/depth/eval_summary_test.sh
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
from tqdm import tqdm

from eval_detail_metrics_nd import _SOBEL_X, _rgb
from eval_sr_vs_ps import apply_color, batches, chan_mean, load_sr, merge_sums, stretch
from eval_summary_test import TileCache
from precompute_teacher import make_base_dataset
from scale_decomp import PX_M, R2Sums, lowpass
from src.util.ps_lazydataset import LazyPatchDataset
from train_baseline_chmv2 import _load_coords, _make_dataset

OUT_ROOT = "/flash/project_465002934/Marigold_output"
RUN = "baseline_sr4ir-lumi-nd-cqmix"
METHODS = {"sr": "SR (sr4ir-cqmix)", "bil": "bilinear+color"}
# Positive controls: real PS under a known misregistration, never aligned. Agreement that
# survives here is what a fine-scale measure can still see of true detail at this residual.
CONTROLS = {"ps_shift0.5": ("real PS shifted (0.5, 0.5) px", 0.5), "ps_shift1": ("real PS shifted (1, 1) px", 1.0)}
C_SR, C_BIL, C_INK, C_MUTED = "#2a78d6", "#eb6834", "#2b2a27", "#6f6e69"  # dataviz reference palette
EDGE_TOLS = (1, 2)
SPEC_EDGES_M = np.geomspace(7.5, 240.0, 11)  # wavelength bin edges


def lum(x):
    return x.mean(1, keepdim=True)


def fourier_shift(x, s):
    """x: (1, C, H, W), circularly shifted by s px along both axes (fractional s allowed)."""
    H, W = x.shape[-2:]
    fy = torch.fft.fftfreq(H)[:, None]
    fx = torch.fft.rfftfreq(W)[None, :]
    phase = torch.exp(-2j * math.pi * s * (fy + fx))
    return torch.fft.irfft2(torch.fft.rfft2(x.cpu()) * phase, s=(H, W)).to(x.device).type_as(x)


class Grad:
    def __init__(self, device):
        self.kx = _SOBEL_X.view(1, 1, 3, 3).to(device)
        self.ky = _SOBEL_X.t().contiguous().view(1, 1, 3, 3).to(device)

    def __call__(self, x):
        return torch.sqrt(F.conv2d(x, self.kx) ** 2 + F.conv2d(x, self.ky) ** 2)


def dilate(m, r):
    return F.max_pool2d(m.float(), kernel_size=2 * r + 1, stride=1, padding=r) > 0


def best_shift(img, ref, m):
    """(dy, dx) such that torch.roll(img, (dy, dx)) best matches ref, |dy|, |dx| <= m (circular
    cross-correlation of luminance detail below 60 m)."""
    a = (lambda x: x - lowpass(x, 16))(lum(img))[0, 0].cpu().numpy()
    b = (lambda x: x - lowpass(x, 16))(lum(ref))[0, 0].cpu().numpy()
    xc = np.fft.irfft2(np.fft.rfft2(b) * np.conj(np.fft.rfft2(a)), s=a.shape)
    idx = np.arange(-m, m + 1)
    win = xc[np.ix_(idx % a.shape[0], idx % a.shape[1])]
    i, j = np.unravel_index(int(np.argmax(win)), win.shape)
    return int(idx[i]), int(idx[j])


def shift_crop(x, s, m):
    return torch.roll(x, shifts=s, dims=(-2, -1))[..., m:-m, m:-m]


def write_rgb_tif(path, arr, crs, transform, tag):
    tmp = f"{path}.tmp{os.getpid()}"
    with rasterio.open(tmp, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=3,
                       dtype="float32", crs=crs, transform=transform, compress="deflate", predictor=3,
                       interleave="pixel") as dst:
        dst.write(arr.astype(np.float32))
        dst.update_tags(value_space="PS-minmax [-1,1]", band_order="R,G,B", source=tag)
    os.replace(tmp, path)


class Spectrum:
    """Pooled radial power and cross-spectrum of luminance against PS for one image source."""

    def __init__(self):
        n = len(SPEC_EDGES_M) - 1
        self.s = {k: np.zeros(n) for k in ("pp", "ss", "re", "im")}
        self.idx, self.win, self.shape = None, None, None

    def _setup(self, shape):
        h, w = shape
        self.shape = shape
        self.win = np.outer(np.hanning(h), np.hanning(w))
        f = np.hypot(*np.meshgrid(np.fft.fftfreq(h), np.fft.rfftfreq(w), indexing="ij"))
        with np.errstate(divide="ignore"):
            wl = PX_M / f
        idx = np.digitize(wl, SPEC_EDGES_M) - 1
        idx[(wl < SPEC_EDGES_M[0]) | (wl >= SPEC_EDGES_M[-1])] = len(SPEC_EDGES_M) - 1  # overflow bin
        self.idx = idx.ravel()

    def add(self, img, ps):
        a, b = lum(img)[0, 0].cpu().numpy(), lum(ps)[0, 0].cpu().numpy()
        if self.shape != a.shape:
            assert self.shape is None, "all patches must have one size"
            self._setup(a.shape)
        A = np.fft.rfft2((a - a.mean()) * self.win).ravel()
        B = np.fft.rfft2((b - b.mean()) * self.win).ravel()
        C = A * np.conj(B)
        n = len(SPEC_EDGES_M)
        for k, v in (("pp", np.abs(B) ** 2), ("ss", np.abs(A) ** 2), ("re", C.real), ("im", C.imag)):
            self.s[k] += np.bincount(self.idx, weights=v, minlength=n)[:n - 1]


def spectrum_table(states):
    s = {k: sum(st[k] for st in states) for k in states[0]}
    return {"power_ratio": (s["ss"] / s["pp"]).tolist(),
            "coherence": ((s["re"] ** 2 + s["im"] ** 2) / (s["ss"] * s["pp"])).tolist()}


def plot_spectrum(spec, path):
    wl = np.sqrt(SPEC_EDGES_M[:-1] * SPEC_EDGES_M[1:])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    panels = (("power_ratio", "Power relative to real PS", "power ratio (1 = same as PS)"),
              ("coherence", "Coherence with real PS (location agreement)", "magnitude-squared coherence"))
    for ax, (key, title, ylabel) in zip(axes, panels):
        for m, c in (("sr", C_SR), ("bil", C_BIL)):
            ax.plot(wl, spec[m][key], "-o", color=c, lw=2, ms=5, mec="white", mew=1, label=METHODS[m])
        if key == "coherence":
            for k, ls in (("ps_shift0.5", "-"), ("ps_shift1", ":")):
                ax.plot(wl, spec[k][key], ls=ls, color=C_MUTED, lw=2, label=CONTROLS[k][0] + ", control")
        ax.axvline(30.0, color=C_MUTED, lw=1, ls="--")
        ax.text(30.0, 1.02, "Landsat grid Nyquist, 30 m", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=8, color=C_MUTED)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xticks([120, 60, 30, 15, 7.5])
        ax.set_xticklabels(["120", "60", "30", "15", "7.5"])
        ax.minorticks_off()
        ax.set_xlabel("wavelength (m), finer detail to the right", color=C_INK)
        ax.set_ylabel(ylabel, color=C_INK)
        ax.set_title(title, fontsize=11, color=C_INK, pad=16)
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_ylim(bottom=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].axhline(1.0, color=C_MUTED, lw=1)
    for ax in axes:  # below the plot: the curves fill the axes
        ax.legend(frameon=False, fontsize=9, labelcolor=C_INK, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    axes[1].set_ylim(0, 1)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_panel(path, bil, sr, ps, title, zoom):
    """(3, H, W) images in [-1, 1]; one per-patch contrast stretch taken from PS."""
    q = torch.quantile(ps.reshape(3, -1).float(), torch.tensor([0.02, 0.98], device=ps.device), dim=1)
    lo, hi = q[0], torch.maximum(q[1], q[0] + 1e-3)
    H, W = ps.shape[-2:]
    y0, x0 = (H - zoom) // 2, (W - zoom) // 2
    detail = lambda x: (lambda v: (v - lowpass(v, 4))[0, 0].cpu().numpy())(lum(x[None]))
    d = {k: detail(v) for k, v in (("bil", bil), ("sr", sr), ("ps", ps))}
    vmax = max(float(np.percentile(np.abs(d["ps"]), 99.5)), 1e-3)
    cols = (("bil", bil, "Landsat bilinear + colour map"), ("sr", sr, "SR output (sr4ir-cqmix)"), ("ps", ps, "real PS"))
    fig, axes = plt.subplots(3, 3, figsize=(12, 12.6), constrained_layout=True)
    for c, (k, img, name) in enumerate(cols):
        full = stretch(img, lo, hi)
        axes[0, c].imshow(full, interpolation="nearest")
        axes[0, c].add_patch(plt.Rectangle((x0, y0), zoom, zoom, fill=False, ec="#eb6834", lw=1))
        axes[0, c].set_title(name, fontsize=11)
        axes[1, c].imshow(full[y0:y0 + zoom, x0:x0 + zoom], interpolation="nearest")
        axes[2, c].imshow(d[k][y0:y0 + zoom, x0:x0 + zoom], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                          interpolation="nearest")
        for r in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
    axes[0, 0].set_ylabel("full patch (1.8 km)")
    axes[1, 0].set_ylabel(f"centre zoom ({zoom * PX_M:g} m)")
    axes[2, 0].set_ylabel("luminance detail below 15 m (zoom)")
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def band_row(sums, name, blocks):
    out = {}
    for b in blocks:
        s = sums[f"{name}|detail{b}"]
        r = chan_mean(s, "corr")
        out[f"{b * PX_M:g}m"] = {"energy": chan_mean(s, "energy"), "corr": r, "detail_r2": chan_mean(s, "r2"),
                                 "aligned_energy_share": r ** 2,
                                 "coarse_r2": chan_mean(sums[f"{name}|coarse{b}"], "r2")}
    return out


def write_tables(R, args, path):
    scales = [f"{b * PX_M:g}m" for b in args.blocks]
    L = ["# SR output vs real PS", "",
         f"{R['n_patches']} test patches, PS-minmax [-1, 1] space. Control: Landsat bilinear + colour map "
         f"fitted on {args.n_fit} train patches. Aligned = per-patch integer shift up to {args.max_shift} px "
         "(an upper bound on agreement with PS).", "",
         f"Median |shift| (dy, dx) px: SR {R['shift']['sr']['median_abs']}, bilinear {R['shift']['bil']['median_abs']}; "
         f"at the search limit: SR {R['shift']['sr']['frac_at_limit']:.3f}, "
         f"bilinear {R['shift']['bil']['frac_at_limit']:.3f}.", "",
         "## Whole image", "", "| image | PSNR (dB) | R² |", "|---|---|---|"]
    for m in METHODS:
        L.append(f"| {METHODS[m]} | {R['whole'][m]['psnr']:.2f} | {R['whole'][m]['r2']:.3f} |")
    for var, head in (("raw", "as output"), ("aligned", "after per-patch alignment")):
        L += ["", f"## Detail against PS, {head}", "",
              "Cells: energy ratio E / correlation r / detail R². r² = share of the detail energy that lines up with PS.",
              "", "| image | " + " | ".join(f"below {s}" for s in scales) + " |", "|---|" + "---|" * len(scales)]
        for m in METHODS:
            row = R["bands"][var][m]
            L.append(f"| {METHODS[m]} | " + " | ".join(
                f"{row[s]['energy']:.3f} / {row[s]['corr']:.3f} / {row[s]['detail_r2']:.3f}" for s in scales) + " |")
        if var == "raw":
            for k, (name, _) in CONTROLS.items():
                row = R["bands"]["raw"][k]
                L.append(f"| {name}, control | " + " | ".join(
                    f"{row[s]['energy']:.3f} / {row[s]['corr']:.3f} / {row[s]['detail_r2']:.3f}" for s in scales) + " |")
    L += ["", "## What the SR added to bilinear, against what bilinear misses", "",
          "Cells: added energy / what bilinear misses, correlation, R² (R² < 0: adding it increases the error).",
          "", "| variant | " + " | ".join(f"below {s}" for s in scales) + " |", "|---|" + "---|" * len(scales)]
    for var in ("raw", "aligned"):
        row = R["added"][var]
        L.append(f"| {var} | " + " | ".join(
            f"{row[s]['energy']:.3f} / {row[s]['corr']:.3f} / {row[s]['r2']:.3f}" for s in scales) + " |")
    L += ["", "## Edges on luminance", "",
          "False-edge rate = 1 - precision; chance = false-edge rate against a horizontally flipped PS (unrelated location).",
          "", "| PS percentile (thr) | tol (px) | variant | image | edge px frac (PS) | false-edge rate | at chance | recall | F1 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for e in R["edges"]:
        L.append(f"| p{e['pct']:g} ({e['thr']:.4f}) | {e['tol']} | {e['variant']} | {METHODS[e['method']]} | "
                 f"{e['pred_frac']:.3f} ({e['ps_frac']:.3f}) | {e['false_rate']:.3f} | {e['false_rate_chance']:.3f} | "
                 f"{e['recall']:.3f} | {e['f1']:.3f} |")
    wl = R["spectrum"]["wavelength_edges_m"]
    L += ["", "## Spectrum on luminance, after alignment (controls: known shift, not aligned)", "",
          "| wavelength (m) | SR power / PS | bilinear power / PS | SR coherence | bilinear coherence | "
          "PS shifted 0.5 px coherence | PS shifted 1 px coherence |", "|---|---|---|---|---|---|---|"]
    n = len(wl) - 1
    sp = R["spectrum"]
    for i in reversed(range(n)):
        L.append(f"| {wl[i]:.1f}–{wl[i + 1]:.1f} | {sp['sr']['power_ratio'][i]:.3f} | "
                 f"{sp['bil']['power_ratio'][i]:.3f} | {sp['sr']['coherence'][i]:.3f} | "
                 f"{sp['bil']['coherence'][i]:.3f} | {sp['ps_shift0.5']['coherence'][i]:.3f} | "
                 f"{sp['ps_shift1']['coherence'][i]:.3f} |")
    text = "\n".join(L)
    with open(path, "w") as f:
        f.write(text + "\n")
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", default=OUT_ROOT)
    ap.add_argument("--out_dir", default=f"{OUT_ROOT}/_summary_test_nd")
    ap.add_argument("--n_fit", type=int, default=512, help="train patches: colour map, edge thresholds")
    ap.add_argument("--blocks", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--max_shift", type=int, default=8, help="px on the 3.75 m grid")
    ap.add_argument("--edge_pcts", type=float, nargs="+", default=[80.0, 90.0, 95.0])
    ap.add_argument("--zoom", type=int, default=120)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N test patches (use >= the number of ranks)")
    args = ap.parse_args()

    rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", 0)))
    world = int(os.environ.get("SLURM_NTASKS", os.environ.get("WORLD_SIZE", 1)))
    local = int(os.environ.get("SLURM_LOCALID", os.environ.get("LOCAL_RANK", 0)))
    is_main = rank == 0
    if not is_main:
        sys.stdout = open(os.devnull, "w")
    logging.basicConfig(level=logging.INFO if is_main else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    if world > 1:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        dist.init_process_group("nccl", rank=rank, world_size=world, timeout=timedelta(hours=1))
    idx = local % max(1, torch.cuda.device_count())
    torch.cuda.set_device(idx)
    device = torch.device(f"cuda:{idx}")
    # Same as the training scripts (MIOpen find-db write otherwise kills the first conv).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    def gather(obj):
        if world == 1:
            return [obj]
        out = [None] * world
        dist.all_gather_object(out, obj)
        return out

    run_dir = os.path.join(args.run_root, RUN)
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    d = cfg.dataset
    n_ls = len(d.selected_bands)
    sr = load_sr(cfg.sr_module, os.path.join(run_dir, "checkpoint", "best.pth"), "sr_state", device)
    base = make_base_dataset(d)
    grad = Grad(device)
    name_sr = f"{RUN}_sr"
    m = args.max_shift

    # ---- fit: bilinear colour map, PS gradient percentiles (num_workers=0: no fork after raster reads) ----
    train_coords = _load_coords(d.patch_coord_path)
    rng = np.random.default_rng(0)
    fit_idx = sorted(rng.choice(len(train_coords), size=min(args.n_fit, len(train_coords)), replace=False).tolist())
    ds_fit = _make_dataset(base, train_coords, "test", 1)
    gram = torch.zeros(4, 4, dtype=torch.float64, device=device)
    cross = torch.zeros(4, 3, dtype=torch.float64, device=device)
    samples, sample_rng = [], np.random.default_rng(rank)
    with torch.no_grad():
        for lr, hr, _ in tqdm(batches(ds_fit, fit_idx[rank::world], 0), disable=not is_main, desc="fit"):
            lr, hr = lr.to(device), hr.to(device)
            x = F.interpolate(lr[:, :n_ls], size=hr.shape[-2:], mode="bilinear", align_corners=False)
            y = hr[0].reshape(3, -1).T.double()
            z = torch.cat([x[0].reshape(3, -1).T.double(), torch.ones_like(y[:, :1])], 1)
            gram += z.T @ z
            cross += z.T @ y
            g = grad(lum(hr)).flatten().cpu().numpy()
            samples.append(sample_rng.choice(g, size=min(2000, g.size), replace=False))
    if world > 1:
        dist.all_reduce(gram)
        dist.all_reduce(cross)
    color = torch.linalg.solve(gram, cross).float()
    pooled = np.concatenate([s for part in gather(samples) for s in part])
    thrs = {float(p): float(np.percentile(pooled, p)) for p in args.edge_pcts}
    logging.info(f"PS gradient thresholds {thrs}")

    # ---- test ----
    coords = _load_coords(d.test_coord_path)
    ds = _make_dataset(base, coords, "test", 1)
    n_total = min(args.limit, len(ds)) if args.limit else len(ds)
    my_idx = list(range(n_total))[rank::world]
    tif_dir = os.path.join(args.out_dir, "tif", name_sr)
    png_dir = os.path.join(args.out_dir, "png", name_sr)
    panel_dir = os.path.join(args.out_dir, "panels_sr_vs_ps")
    metric_dir = os.path.join(args.out_dir, "metrics")
    for p in (tif_dir, png_dir, panel_dir, metric_dir):
        os.makedirs(p, exist_ok=True)
    tiles = TileCache()
    sums = {}
    edges = {}
    spec = {k: Spectrum() for k in list(METHODS) + list(CONTROLS)}
    rows, shifts = [], {"sr": [], "bil": []}

    def add(name, p, g):
        s = sums.setdefault(name, [R2Sums() for _ in range(3)])
        for c in range(3):
            s[c].add(p[:, c:c + 1], g[:, c:c + 1])

    def add_bands(name, img, ps):
        add(f"{name}|full", img, ps)
        for b in args.blocks:
            lp, gp = lowpass(img, b), lowpass(ps, b)
            add(f"{name}|coarse{b}", lp, gp)
            add(f"{name}|detail{b}", img - lp, ps - gp)

    def add_added(var, img, ref, ps):
        for b in args.blocks:
            hp_i, hp_r, hp_p = (x - lowpass(x, b) for x in (img, ref, ps))
            add(f"added_{var}|{b}", hp_i - hp_r, hp_p - hp_r)

    def add_edges(var, method, img, ps):
        gi, gp = grad(lum(img)), grad(lum(ps))
        for pct, thr in thrs.items():
            ei, ep = gi >= thr, gp >= thr
            ef = torch.flip(ep, dims=(-1,))
            for tol in EDGE_TOLS:
                k = (var, method, pct, tol)
                e = edges.setdefault(k, np.zeros(6))
                e += [ei.sum().item(), ep.sum().item(), (ei & dilate(ep, tol)).sum().item(),
                      (ep & dilate(ei, tol)).sum().item(), (ei & dilate(ef, tol)).sum().item(), ei.numel()]

    with torch.no_grad():
        for i, (lr, hr, _) in zip(my_idx, tqdm(batches(ds, my_idx, 0), disable=not is_main, total=len(my_idx), desc="test")):
            lr, hr = lr.to(device), hr.to(device)
            size = tuple(hr.shape[-2:])
            ls = lr[:, :n_ls]
            img_sr = sr(ls, target_size=size)
            img_bil = apply_color(F.interpolate(ls, size=size, mode="bilinear", align_corners=False), color)
            imgs = {"sr": img_sr, "bil": img_bil}

            s_sr, s_bil = best_shift(img_sr, hr, m), best_shift(img_bil, hr, m)
            shifts["sr"].append(s_sr)
            shifts["bil"].append(s_bil)
            ps_c = hr[..., m:-m, m:-m]
            aligned = {"sr": shift_crop(img_sr, s_sr, m), "bil": shift_crop(img_bil, s_bil, m)}
            for k in METHODS:
                add_bands(f"{k}_raw", imgs[k], hr)
                add_bands(f"{k}_aligned", aligned[k], ps_c)
                add_edges("raw", k, imgs[k], hr)
                add_edges("aligned", k, aligned[k], ps_c)
                spec[k].add(aligned[k], ps_c)
            add_added("raw", img_sr, img_bil, hr)
            add_added("aligned", aligned["sr"], shift_crop(img_bil, s_sr, m), ps_c)
            for k, (_, s) in CONTROLS.items():
                ctrl = fourier_shift(hr, s)
                add_bands(f"{k}_raw", ctrl, hr)
                spec[k].add(ctrl[..., m:-m, m:-m], ps_c)

            c = coords[i]
            key = LazyPatchDataset.patch_key(c)
            arr = img_sr[0].float().cpu().numpy()
            assert np.isfinite(arr).all(), key
            tile = tiles(c["output_path"])
            tf = window_transform(Window(c["output_crop_x"], c["output_crop_y"], size[1], size[0]), tile.transform)
            write_rgb_tif(os.path.join(tif_dir, key + ".tif"), arr, tile.crs, tf, name_sr)
            plt.imsave(os.path.join(png_dir, key + ".png"), _rgb(img_sr[0]))

            hp = lambda x: (lambda v: v - lowpass(v, 4))(lum(x)).flatten()
            corr = lambda a, b: torch.corrcoef(torch.stack([a, b]))[0, 1].item()
            psnr = lambda x: 10 * math.log10(4.0 / ((x - hr) ** 2).mean().item())
            cs, cb = corr(hp(img_sr), hp(hr)), corr(hp(img_bil), hp(hr))
            rows.append({"key": key, "test_idx": i, "tile": c["tile_id"], "y": c["output_crop_y"], "x": c["output_crop_x"],
                         "psnr_sr": psnr(img_sr), "psnr_bil": psnr(img_bil), "detail15m_corr_sr": cs,
                         "detail15m_corr_bil": cb, "shift_sr_dy": s_sr[0], "shift_sr_dx": s_sr[1],
                         "shift_bil_dy": s_bil[0], "shift_bil_dx": s_bil[1]})
            save_panel(os.path.join(panel_dir, key + ".png"), img_bil[0], img_sr[0], hr[0],
                       f"{key}   detail below 15 m, r with PS: SR {cs:.2f}, bilinear {cb:.2f}", args.zoom)

    merged = merge_sums(sums)
    got = gather(({k: v.s for k, v in spec.items()}, edges, rows, shifts))

    if is_main:
        R = {"n_patches": n_total, "run": RUN, "ckpt": "best.pth", "n_fit": len(fit_idx), "max_shift_px": m,
             "space": "PS-minmax [-1,1]", "edge_thresholds": thrs, "whole": {}, "bands": {"raw": {}, "aligned": {}},
             "added": {"raw": {}, "aligned": {}}, "edges": [], "shift": {}}
        for k in METHODS:
            full = merged[f"{k}_raw|full"]
            mse = float(np.mean([s.stats()["rmse"] ** 2 for s in full]))
            R["whole"][k] = {"psnr": 10 * math.log10(4.0 / mse), "r2": chan_mean(full, "r2")}
            for var in ("raw", "aligned"):
                R["bands"][var][k] = band_row(merged, f"{k}_{var}", args.blocks)
        for k in CONTROLS:
            R["bands"]["raw"][k] = band_row(merged, f"{k}_raw", args.blocks)
        for var in ("raw", "aligned"):
            for b in args.blocks:
                s = merged[f"added_{var}|{b}"]
                R["added"][var][f"{b * PX_M:g}m"] = {"energy": chan_mean(s, "energy"), "corr": chan_mean(s, "corr"),
                                                     "r2": chan_mean(s, "r2")}
        allk = sorted({k for g in got for k in g[1]}, key=str)
        for var, method, pct, tol in allk:
            e = sum(g[1][(var, method, pct, tol)] for g in got)
            prec, rec = e[2] / max(e[0], 1), e[3] / max(e[1], 1)
            R["edges"].append({"variant": var, "method": method, "pct": pct, "thr": thrs[pct], "tol": tol,
                               "pred_frac": e[0] / e[5], "ps_frac": e[1] / e[5], "false_rate": 1 - prec,
                               "false_rate_chance": 1 - e[4] / max(e[0], 1), "recall": rec,
                               "f1": 2 * prec * rec / max(prec + rec, 1e-12)})
        R["edges"].sort(key=lambda e: (e["pct"], e["tol"], e["variant"], e["method"] != "sr"))
        for k in METHODS:
            s = np.array([x for g in got for x in g[3][k]])
            R["shift"][k] = {"median_abs": np.median(np.abs(s), axis=0).tolist(),
                             "frac_at_limit": float((np.abs(s).max(axis=1) == m).mean())}
        R["spectrum"] = {"wavelength_edges_m": SPEC_EDGES_M.tolist(),
                         **{k: spectrum_table([g[0][k] for g in got]) for k in list(METHODS) + list(CONTROLS)}}
        with open(os.path.join(metric_dir, "sr_vs_ps.json"), "w") as f:
            json.dump(R, f, indent=1)
        rows = sorted((r for g in got for r in g[2]), key=lambda r: r["test_idx"])
        with open(os.path.join(metric_dir, "per_patch_sr_vs_ps.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        plot_spectrum(R["spectrum"], os.path.join(metric_dir, "sr_vs_ps_spectrum.png"))
        print("\n" + write_tables(R, args, os.path.join(metric_dir, "sr_vs_ps.md")))

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
