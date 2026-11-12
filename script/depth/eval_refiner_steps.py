"""
How much detail can a trained FM refiner generate? One draw per test patch (no
averaging over draws, which washes detail out) for several step counts and
sampler stochasticities, scored with eval_detail_metrics_nd.py's metric
definitions (DetailAccumulator / finalize) against the refiner's own frozen
coarse model mu.

Sampler (sample_eta): the refiner was trained on the bridge
  z_t = (1-t) z_c + t z_1 + (1-t) sigma eps,   v = z_1 - z_c - sigma eps,
so from z_t and the predicted v each step recovers z1_hat = z_t - (1-t) z_c +
(1-t)(v + z_c) and eps_hat = (z1_hat - v - z_c) / sigma, then moves to t' on the
same bridge with eps' = sqrt(1 - eta^2) eps_hat + eta * fresh noise. eta = 0 is
exactly the Euler ODE of FMRefiner.refine(sample_noise_mode="init_only"); eta = 1
redraws all the noise at every step, keeping the training marginals. temp
(--temps) scales the initial and every fresh noise; 1 = the training level.

Each patch uses the same initial noise for every configuration (seed test_idx *
1000). The amount of detail is read off hf_energy_ratio / grad_energy_ratio
(1 = GT's) at HF sigma --hf_sigma and --hf_sigma_fine, and the predicted edge
fraction / edge recall; R2 and HF corr are reported too.

Outputs under --out_dir: steps_metrics.{json,md} and images/<id>.png panels for
every vis_every-th test patch.

Launch (one task per GPU), e.g. one dev-g node:
  sbatch -p dev-g --nodes=1 --time=01:00:00 \
    --export=ALL,SCRIPT=$(pwd)/script/depth/eval_refiner_steps.py,EXTRA="--limit 200 --out_dir ..." \
    script/depth/eval_detail_metrics_nd.sh
"""

import argparse
import json
import logging
import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from eval_detail_metrics_nd import (OUT_ROOT, DetailAccumulator, _load_coarse, _load_refiner, _rgb, finalize,
                                    make_test_dataset)
from train_fm_refiner import _denormalize_target, _load_target_stats, _normalize_coarse, _p_hf


def _control_input(fm, landsat_hr):
    """The ControlNet condition FMRefiner.refine() builds (null PS token in the PS slot)."""
    if not fm.use_controlnet:
        return None
    if fm.controlnet_cond_mode == "landsat_only":
        return landsat_hr
    B, _, H, W = landsat_hr.shape
    null_ps = fm._null_ps.expand(B, -1, H, W).to(landsat_hr.device, landsat_hr.dtype)
    return null_ps if fm.controlnet_cond_mode == "ps_only" else torch.cat([landsat_hr, null_ps], dim=1)


@torch.no_grad()
def sample(fm, landsat_hr, coarse_n, n_steps, eta, temp=1.0):
    """One draw on the training bridge (see module docstring); eta = 0 is refine()'s Euler ODE.
    temp scales the initial and every fresh noise (1 = the training noise level)."""
    z_c = fm.encode(coarse_n)
    sigma = fm.sample_sigma
    z = z_c + temp * sigma * torch.randn_like(z_c)
    ci = _control_input(fm, landsat_hr)
    te = fm.empty_text_embed.to(z.device, z.dtype).expand(z.shape[0], -1, -1)
    for i in range(n_steps):
        t, t_next = i / n_steps, (i + 1) / n_steps
        v = fm._vel(z, t, ci, te)
        z1 = z - (1 - t) * z_c + (1 - t) * (v + z_c)
        if i == n_steps - 1:
            z = z1
            break
        eps = (z1 - v - z_c) / sigma
        if eta > 0:
            eps = (1 - eta ** 2) ** 0.5 * eps + eta * temp * torch.randn_like(eps)
        z = (1 - t_next) * z_c + t_next * z1 + (1 - t_next) * sigma * eps
    return fm.decode(z)


@torch.no_grad()
def bridge_sample(fm, landsat_hr, coarse_n, n_steps, eps_mode="hybrid", eta=1.0):
    """One draw of a bridge-noise refiner. eps_mode "hybrid" with eta = 1 is exactly
    FMRefiner.refine()'s bridge SDE: the eps behind v is the noise xi this z was built with
    for t < 0.5 and solved from z for t >= 0.5; "xi" uses xi throughout. The next z is
    rebuilt on the training path with noise sqrt(1 - eta^2) * eps + eta * fresh noise
    (eta = 1: all fresh; the first step is always all fresh, since z_coarse has no noise)."""
    z_c = fm.encode(coarse_n)
    s = fm.bridge_sigma
    ci = _control_input(fm, landsat_hr)
    te = fm.empty_text_embed.to(z_c.device, z_c.dtype).expand(z_c.shape[0], -1, -1)
    z, xi = z_c, torch.zeros_like(z_c)
    for i in range(n_steps):
        t, t_next = i / n_steps, (i + 1) / n_steps
        v = fm._vel(z, t, ci, te)
        if eps_mode == "hybrid" and t >= 0.5:
            eps = (z - (1 - t) * z_c - t * (v + z_c)) / (s * t ** 2)
        else:
            eps = xi
        z1 = v + z_c - s * (1 - 2 * t) * eps
        if i == n_steps - 1:
            z = z1
            break
        e = 1.0 if i == 0 else eta
        xi = (1 - e ** 2) ** 0.5 * eps + e * torch.randn_like(eps)
        z = (1 - t_next) * z_c + t_next * z1 + s * t_next * (1 - t_next) * xi
    return fm.decode(z)


def save_panel(path, landsat, gt, preds, maes, title, vmax, zoom=120):
    """Landsat, GT, then one panel per method (mu + each step count). Row 1: the
    whole patch; row 2: its central zoom x zoom px (box in row 1) at full
    resolution, where the per-pixel detail is visible."""
    n = 2 + len(preds)
    imgs = [(landsat, "Landsat (bilinear)", {})]
    imgs.append((gt, "GT height (m)", dict(cmap="plasma", vmin=0, vmax=vmax)))
    imgs += [(preds[k], f"{k}\nMAE {maes[k]:.2f} m", dict(cmap="plasma", vmin=0, vmax=vmax)) for k in preds]
    H, W = gt.shape
    y0, x0 = (H - zoom) // 2, (W - zoom) // 2
    fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 7.4))
    for j, (img, label, kw) in enumerate(imgs):
        axes[0, j].imshow(img, interpolation="nearest", **kw)
        axes[0, j].add_patch(plt.Rectangle((x0, y0), zoom, zoom, fill=False, ec="white", lw=1))
        axes[0, j].set_title(label, fontsize=9)
        axes[1, j].imshow(img[y0:y0 + zoom, x0:x0 + zoom], interpolation="nearest", **kw)
        axes[1, j].set_title(f"center {zoom}x{zoom} px", fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)  # ~480 px per panel: a 480 px patch is not downsampled
    plt.close(fig)


def write_table(results, names, args, path):
    thr, tol = args.edge_thr, args.edge_tol
    s, sf = f"{args.hf_sigma:g}", f"{args.hf_sigma_fine:g}"
    lines = [f"# {args.run}: one draw per patch, eta<e>_s<steps> ({results['_n']} test patches)", "",
             f"eta = sampler stochasticity (0 = Euler ODE); HF at sigma {s} and {sf} px; edge threshold "
             f"{thr:g} m/px, tolerance {tol} px. Amount of detail: HF energy, grad energy, edge frac "
             "(pred vs GT), edge recall.", "",
             f"| method | R2 | MAE | HF energy σ{s} →1 | HF energy σ{sf} →1 | grad energy →1 | edge frac (GT "
             f"{results[names[0]][f'edge_gt_frac_thr{thr:g}']:.3f}) | edge recall | edge precision | "
             f"HF corr σ{s} | HF corr σ{sf} |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        r, rf = results[n], results[n + "@fine"]
        lines.append(f"| {n} | {r['r2']:.4f} | {r['mae']:.3f} | {r['hf_energy_ratio']:.3f} | "
                     f"{rf['hf_energy_ratio']:.3f} | {r['grad_energy_ratio']:.3f} | "
                     f"{r[f'edge_pred_frac_thr{thr:g}']:.3f} | {r[f'edge_recall_thr{thr:g}_tol{tol}']:.3f} | "
                     f"{r[f'edge_precision_thr{thr:g}_tol{tol}']:.3f} | {r['hf_corr']:.3f} | "
                     f"{rf['hf_corr']:.3f} |")
    text = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(text)
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", default=OUT_ROOT)
    ap.add_argument("--run", default="fm_refiner-R-lumi-5-nd", help="refiner run dir under --run_root")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--out_dir", default=f"{OUT_ROOT}/_refiner_steps_fm_old")
    ap.add_argument("--steps", type=int, nargs="+", default=[25, 50, 100])
    ap.add_argument("--etas", type=float, nargs="+", default=[0.0, 0.5, 1.0],
                    help="sampler stochasticity, 0 = Euler ODE (see module docstring)")
    ap.add_argument("--temps", type=float, nargs="+", default=[1.0],
                    help="noise temperature: scales the initial and every fresh noise (1 = training level)")
    ap.add_argument("--edge_thr", type=float, default=2.0, help="edge threshold (m/px) of the table")
    ap.add_argument("--edge_thrs", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    ap.add_argument("--edge_tol", type=int, default=1, help="edge match tolerance in px (also reports 2x)")
    ap.add_argument("--hf_sigma", type=float, default=2.0)
    ap.add_argument("--hf_sigma_fine", type=float, default=1.0, help="second, finer HF scale")
    ap.add_argument("--limit", type=int, default=0, help="only the first N test samples (0: all)")
    ap.add_argument("--vis_every", type=int, default=10, help="save a panel for every N-th test patch (0: none)")
    ap.add_argument("--bridge_modes", nargs="+", default=["hybrid:1"],
                    help="bridge-noise runs: <eps_mode>:<eta> sampler variants (see bridge_sample)")
    ap.add_argument("--vis_all", action="store_true", help="panels show every configuration, not only max steps")
    ap.add_argument("--no_project", action="store_true", help="skip the hf_block projection of hf_block runs")
    args = ap.parse_args()
    if args.edge_thr not in args.edge_thrs:
        args.edge_thrs = sorted(args.edge_thrs + [args.edge_thr])

    rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", 0)))
    world = int(os.environ.get("SLURM_NTASKS", os.environ.get("WORLD_SIZE", 1)))
    local = int(os.environ.get("SLURM_LOCALID", os.environ.get("LOCAL_RANK", 0)))
    is_main = rank == 0
    if not is_main:
        sys.stdout = open(os.devnull, "w")
    logging.basicConfig(level=logging.INFO if is_main else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    log = logging.info if is_main else (lambda msg: None)

    if world > 1:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        dist.init_process_group("nccl", rank=rank, world_size=world, timeout=timedelta(minutes=30))
    idx = local % max(1, torch.cuda.device_count())
    torch.cuda.set_device(idx)
    device = torch.device(f"cuda:{idx}")
    # Same as the training scripts (MIOpen find-db write otherwise kills the first conv).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    fm, cfg, step = _load_refiner(os.path.join(args.run_root, args.run), f"{args.ckpt}.pth", device)
    mu = _load_coarse(cfg, device)
    # Bridge-noise runs sample with bridge_sample() for each --bridge_modes variant
    # (--etas/--temps do not apply); runs trained with trainer.hf_block get their
    # predictions projected the same way.
    bridge = fm.bridge_sigma > 0.0
    if bridge:
        args.etas = [(m.split(":")[0], float(m.split(":")[1])) for m in args.bridge_modes]
        args.temps = [1.0]
    hf_block = int(cfg.trainer.get("hf_block", 0))
    log(f"loaded {args.run} (step={step}, bridge_sigma={fm.bridge_sigma}, hf_block={hf_block}, "
        f"sample_noise_mode={fm.sample_noise_mode}, "
        f"sample_sigma={fm.sample_sigma}) and its coarse model {cfg.model.chmv2_ckpt_path}")

    cfg_d = cfg.dataset
    target_stats = _load_target_stats(cfg_d.target_stats_file, cfg_d.year)
    p1, p99 = float(target_stats["p1"][0]), float(target_stats["p99"][0])
    n_ls = len(cfg_d.selected_bands)
    test_ds, test_coords = make_test_dataset(cfg_d)
    n_total = min(args.limit, len(test_ds)) if args.limit else len(test_ds)
    log(f"test samples: {n_total}; world size {world}; steps={args.steps} etas={args.etas} temps={args.temps}")
    local_idx = list(range(n_total))[rank::world]
    loader = DataLoader(Subset(test_ds, local_idx), batch_size=1, shuffle=False,
                        num_workers=cfg_d.workers, pin_memory=True)

    def cname(e, s, t):
        if bridge:
            return f"bridge_{e[0]}{e[1]:g}_s{s}"
        return f"eta{e:g}_s{s}" + (f"_T{t:g}" if t != 1.0 else "")
    configs = [(e, s, t) for t in args.temps for e in args.etas for s in args.steps]
    names = ["mu"] + [cname(*c) for c in configs]
    vis_names = ["mu"] + ([cname(*c) for c in configs] if args.vis_all
                          else [cname(e, max(args.steps), t) for t in args.temps for e in args.etas])
    tols = (args.edge_tol, 2 * args.edge_tol)
    acc = {n: DetailAccumulator(device, args.edge_thrs, tols, args.hf_sigma) for n in names}
    acc.update({n + "@fine": DetailAccumulator(device, args.edge_thrs, tols, args.hf_sigma_fine) for n in names})
    img_dir = os.path.join(args.out_dir, "images")
    if args.vis_every and is_main:
        os.makedirs(img_dir, exist_ok=True)

    for sample_i, batch in zip(local_idx, tqdm(loader, disable=not is_main, desc="refiner-steps")):
        inputs_lr, inputs_hr, targets = (t.squeeze(0) if t.dim() == 5 else t for t in batch)
        inputs_lr, targets = inputs_lr.to(device), targets.to(device)
        H, W = targets.shape[-2:]
        landsat = inputs_lr[:, :n_ls]
        landsat_hr = F.interpolate(landsat, size=(H, W), mode="bilinear", align_corners=False)
        preds = {}
        with torch.no_grad():
            gt_m = _denormalize_target(targets, target_stats)
            mu_m = mu((landsat + 1.0) / 2.0, target_size=(H, W))
            preds["mu"] = mu_m.clamp(p1, p99)
            coarse_n = _normalize_coarse(mu_m, target_stats)
            for e, s, t in configs:
                torch.manual_seed(sample_i * 1000)  # same initial noise for every configuration
                if bridge:
                    h = bridge_sample(fm, landsat_hr, coarse_n, n_steps=s, eps_mode=e[0], eta=e[1])
                else:
                    h = sample(fm, landsat_hr, coarse_n, n_steps=s, eta=e, temp=t)
                if hf_block and not args.no_project:
                    h = coarse_n + _p_hf(h - coarse_n, hf_block)
                preds[cname(e, s, t)] = _denormalize_target(h, target_stats).clamp(p1, p99)
            maes = {}
            for n in names:
                acc[n].update(preds[n].float(), gt_m.float())
                acc[n + "@fine"].update(preds[n].float(), gt_m.float())
                maes[n] = (preds[n].float() - gt_m.float()).abs().mean().item()

        if args.vis_every and sample_i % args.vis_every == 0:
            c = test_coords[sample_i]
            pid = f"{sample_i:05d}_{c['tile_id'].replace(',', '-')}_y{c['output_crop_y']}_x{c['output_crop_x']}"
            gt_p75 = float(np.percentile(gt_m.cpu().numpy(), 75))
            save_panel(os.path.join(img_dir, pid + ".png"), _rgb(landsat_hr[0]), gt_m[0, 0].cpu().numpy(),
                       {n: preds[n][0, 0].cpu().numpy() for n in vis_names}, maes,
                       f"{pid}   (GT p75 = {gt_p75:.1f} m)", vmax=p99)

    payload = {n: a.state() for n, a in acc.items()}
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, payload)
    else:
        gathered = [payload]

    if is_main:
        results = {n: finalize([g[n] for g in gathered], args.edge_thrs, tols) for n in acc}
        os.makedirs(args.out_dir, exist_ok=True)
        meta = {"run": args.run, "ckpt": args.ckpt, "step": step, "split": "test (split_spatial_v1_test.pkl)",
                "n_test_samples": n_total, "steps": args.steps, "etas": args.etas, "temps": args.temps,
                "draws_per_patch": 1,
                "sample_sigma": fm.sample_sigma, "coarse_model": cfg.model.chmv2_ckpt_path,
                "hf_sigma_px": args.hf_sigma, "hf_sigma_fine_px": args.hf_sigma_fine,
                "edge_thrs_m_per_px": args.edge_thrs, "edge_tols_px": list(tols), "range_m": [p1, p99]}
        with open(os.path.join(args.out_dir, "steps_metrics.json"), "w") as f:
            json.dump({"meta": meta, "results": results}, f, indent=2)
        print("\n" + write_table({**results, "_n": n_total}, names, args,
                                 os.path.join(args.out_dir, "steps_metrics.md")))

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
