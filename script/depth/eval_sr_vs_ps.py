"""
How PS-like is a trained Landsat -> PS SR output? Compares, on the test split and
against the real PlanetScope patch (PS-minmax [-1, 1] space, the space the SR
was trained in with L1):

  bilinear+color   Landsat bilinearly upsampled to the target grid, then a
                   per-patch-independent affine colour map (3x3 + bias) fitted
                   on --n_fit train patches (Landsat and PS radiometry differ;
                   the map removes that so only spatial content is compared)
  bicubic+color    same with bicubic upsampling
  swinir_div2k+color  the DIV2K (natural-image) SwinIR-M x4 the runs start
                   from, no remote-sensing training, + colour map
  <run>            SR of each finished run in --sr_runs (its checkpoint's
                   sr_state), raw output and + colour map
  ps_lp<k>         oracle: PS block-averaged by k and bilinearly upsampled
                   (perfect coarse content, no detail below k target px)

Metrics (per channel, then averaged over the 3 channels; pixel-pooled over
all test patches): PSNR (peak-to-peak 2), R2 vs PS, and for each scale B
(block of B target px, 3.75 m each) the coarse R2 and detail R2 / corr /
energy as in scale_decomp.py. Also saves a figure of a few test patches (full
and centre zoom, one common per-patch contrast stretch taken from PS).

Launch (one task per GPU): script/depth/eval_sr_vs_ps.sh
"""

import argparse
import json
import logging
import math
import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from depthfm.chmv2 import CHMv2Height
from depthfm.sr_module import build_sr_module
from precompute_teacher import make_base_dataset
from scale_decomp import PX_M, R2Sums, lowpass
from train_baseline_chmv2 import _load_coords, _make_dataset

OUT_ROOT = "/flash/project_465002934/Marigold_output"
DIV2K = "/flash/project_465002934/model/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"


def load_sr(cfg_sr, ckpt_path, key, device):
    net = build_sr_module(OmegaConf.to_container(cfg_sr, resolve=True))
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)[key]
    if key == "params":  # raw SwinIR weights (non-strict, as the training scripts load them)
        missing, unexpected = net.swinir.load_state_dict(state, strict=False)
        assert not [k for k in missing if "attn_mask" not in k and "relative_position_index" not in k], missing
        logging.info(f"DIV2K SwinIR: missing {len(missing)} (buffers), unexpected {len(unexpected)}")
    else:  # SRModule state dict of a training run
        net.load_state_dict(state, strict=True)
    return net.to(device).eval()


def batches(ds, idx, workers):
    loader = DataLoader(Subset(ds, idx), batch_size=1, shuffle=False, num_workers=workers, pin_memory=True)
    for b in loader:
        yield (t.squeeze(0) if t.dim() == 5 else t for t in b)


def apply_color(x, w):
    """x: (1, 3, H, W); w: (4, 3) affine map [r, g, b, 1] -> 3 channels."""
    return torch.einsum("bchw,cd->bdhw", x, w[:3]) + w[3].view(1, 3, 1, 1)


def all_sum(t):
    if dist.is_initialized():
        dist.all_reduce(t)
    return t


def merge_sums(local):
    """Sum R2Sums dicts {name: [R2Sums per channel]} across ranks."""
    flat = {k: [s.s for s in v] for k, v in local.items()}
    if dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, flat)
    else:
        gathered = [flat]
    out = {}
    for k in flat:
        out[k] = []
        for c in range(len(flat[k])):
            r = R2Sums()
            for g in gathered:
                for f in r.s:
                    r.s[f] += g[k][c][f]
            out[k].append(r)
    return out


def chan_mean(sums, field):
    return float(np.mean([s.stats()[field] for s in sums]))


def stretch(img, lo, hi):
    """(3, H, W) [-1,1] -> (H, W, 3) [0,1] with per-channel limits lo/hi."""
    x = (img - lo[:, None, None]) / (hi - lo)[:, None, None]
    return x.clamp(0, 1).permute(1, 2, 0).cpu().numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_run", default=f"{OUT_ROOT}/baseline_swt-lumi-nd",
                    help="run whose config.yaml gives the dataset / sr_module settings")
    ap.add_argument("--sr_runs", nargs="+",
                    default=["baseline_swt-lumi-nd", "sr_fm_refiner_v13-srft-pix-lumi-nd"])
    ap.add_argument("--n_fit", type=int, default=512, help="train patches for the colour maps")
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N test patches")
    ap.add_argument("--blocks", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--lp_oracle", type=int, nargs="+", default=[4])
    ap.add_argument("--n_vis", type=int, default=6)
    ap.add_argument("--zoom", type=int, default=120, help="centre crop (target px) shown enlarged")
    ap.add_argument("--out_dir", default=f"{OUT_ROOT}/_sr_vs_ps")
    ap.add_argument("--feat_rulers", nargs="*", default=[],
                    help="fixed CHMv2 networks for the task-feature gap: 'pretrained' (the snapshot) "
                         "and/or SR4IR run names (their best.pth reg_state)")
    ap.add_argument("--feat_methods", nargs="*", default=None,
                    help="images whose feature gap to PS is measured (default: bilinear+color, "
                         "the --sr_runs raw outputs, the ps_lp oracles)")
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
        dist.init_process_group("nccl", rank=rank, world_size=world, timeout=timedelta(minutes=60))
    idx = local % max(1, torch.cuda.device_count())
    torch.cuda.set_device(idx)
    device = torch.device(f"cuda:{idx}")

    cfg = OmegaConf.load(os.path.join(args.data_run, "config.yaml"))
    d = cfg.dataset
    for r in args.sr_runs:  # same inputs / normalisation / SR architecture as the data run
        c = OmegaConf.load(os.path.join(OUT_ROOT, r, "config.yaml"))
        for k in ("input_dir", "input_dir_hr", "selected_bands", "selected_bands_hr", "input_stats_file",
                  "input_hr_stats_file", "use_input_minmax", "use_input_hr_minmax", "test_coord_path"):
            assert c.dataset[k] == d[k], (r, k, c.dataset[k], d[k])
        assert c.sr_module == cfg.sr_module, r

    n_ls = len(d.selected_bands)
    srs = {"swinir_div2k": load_sr(cfg.sr_module, DIV2K, "params", device)}
    for r in args.sr_runs:
        srs[r] = load_sr(cfg.sr_module, os.path.join(OUT_ROOT, r, "checkpoint", "best.pth"), "sr_state", device)
    base = make_base_dataset(d)

    # Fixed "rulers" for the task-feature gap (normalized TDP measured with a
    # network that does not move): CHMv2 at 1x on the PS-space image, PS stats,
    # exactly as net_reg in train_baseline_sr4ir_reg.py.
    with open(d.input_hr_stats_file) as f:
        ps_stats = json.load(f)[str(d.year)]
    ps_mean = [ps_stats["mean"][i] for i in d.selected_bands_hr]
    ps_std = [ps_stats["std"][i] for i in d.selected_bands_hr]
    rulers = {}
    for rn in args.feat_rulers:
        net = CHMv2Height(model_id=cfg.model.chmv2_model_id, mean=ps_mean, std=ps_std,
                          pretrained=True, freeze_backbone=True, out_in_scale_factor=1)
        if rn != "pretrained":
            sd = torch.load(os.path.join(OUT_ROOT, rn, "checkpoint", "best.pth"),
                            map_location="cpu", weights_only=False)["reg_state"]
            net.load_state_dict(sd, strict=True)
        rulers[rn] = net.to(device).eval().requires_grad_(False)
    feat_methods = args.feat_methods if args.feat_methods is not None else (
        ["bilinear+color"] + list(args.sr_runs) + [f"ps_lp{k}" for k in args.lp_oracle])

    def task_feats(net, x, size):
        """For a [-1,1] PS-space image: the 4 DPT fusion-layer outputs, then the
        depth head's last hidden layer (ReLU before the 1x1 bin-logit conv,
        128 ch at input size), and the predicted height map (metres)."""
        feats = []
        hidden = net.model.head.conv_depth.head[3]
        assert isinstance(hidden, torch.nn.ReLU), type(hidden)
        hooks = [m.register_forward_hook(lambda _m, _i, o: feats.append(o)) for m in net.model.head.fusion_layers]
        hooks.append(hidden.register_forward_hook(lambda _m, _i, o: feats.append(o)))
        try:
            pred = net((x + 1.0) / 2.0, target_size=size)
        finally:
            for h in hooks:
                h.remove()
        return feats, pred

    n_layers = 5  # 4 fusion layers + head hidden layer
    # fsum[r, m, l] = [sum |f_x - f_ps|, sum |f_ps|]  (gap = ratio, as tdp_normalize)
    fsum = torch.zeros(len(rulers), len(feat_methods), n_layers, 2, dtype=torch.float64, device=device)
    # psum[r, m, k] = [sum (p_x - y)^2, sum y, sum y^2, n] with y = the ruler's
    # prediction on real PS (k=0) or the GT (k=1); method index M = real PS itself
    psum = torch.zeros(len(rulers), len(feat_methods) + 1, 2, 4, dtype=torch.float64, device=device)
    feat_shapes = {}

    def add_pred(r, m, k, p, y):
        p, y = p.double(), y.double()
        psum[r, m, k] += torch.stack([((p - y) ** 2).sum(), y.sum(), (y * y).sum(),
                                      torch.tensor(float(y.numel()), dtype=torch.float64, device=device)])

    def candidates(lr, hr):
        """Uncoloured candidate images (1, 3, H, W) in their own space."""
        size = tuple(hr.shape[-2:])
        ls = lr[:, :n_ls]
        out = {"bilinear": F.interpolate(ls, size=size, mode="bilinear", align_corners=False),
               "bicubic": F.interpolate(ls, size=size, mode="bicubic", align_corners=False)}
        for name, net in srs.items():
            out[name] = net(ls, target_size=size)
        return out

    # ---- pass 1: affine colour maps, least squares on train patches ----
    train_coords = _load_coords(d.patch_coord_path)
    rng = np.random.default_rng(0)
    fit_idx = sorted(rng.choice(len(train_coords), size=min(args.n_fit, len(train_coords)), replace=False).tolist())
    ds_fit = _make_dataset(base, train_coords, "test", 1)
    gram, cross = None, None
    with torch.no_grad():
        for lr, hr, _ in tqdm(batches(ds_fit, fit_idx[rank::world], d.workers), disable=not is_main, desc="fit"):
            lr, hr = lr.to(device), hr.to(device)
            y = hr[0].reshape(3, -1).T.double()
            cand = candidates(lr, hr)
            if gram is None:
                gram = {k: torch.zeros(4, 4, dtype=torch.float64, device=device) for k in cand}
                cross = {k: torch.zeros(4, 3, dtype=torch.float64, device=device) for k in cand}
            for k, x in cand.items():
                z = torch.cat([x[0].reshape(3, -1).T.double(), torch.ones_like(y[:, :1])], 1)
                gram[k] += z.T @ z
                cross[k] += z.T @ y
    color = {k: torch.linalg.solve(all_sum(gram[k]), all_sum(cross[k])).float() for k in gram}
    if is_main:
        for k, w in color.items():
            logging.info(f"colour map {k}:\n{w.cpu().numpy().round(3)}")

    # ---- pass 2: test metrics ----
    test_coords = _load_coords(d.test_coord_path)
    ds_test = _make_dataset(base, test_coords, "test", 1)
    n_total = min(args.limit, len(ds_test)) if args.limit else len(ds_test)
    my_idx = list(range(n_total))[rank::world]
    vis_at = set(my_idx[:: max(1, len(my_idx) // args.n_vis)][: args.n_vis]) if is_main else set()

    sums = {}

    def add(name, p, g):
        if name not in sums:
            sums[name] = [R2Sums() for _ in range(3)]
        for c in range(3):
            sums[name][c].add(p[:, c:c + 1], g[:, c:c + 1])

    vis = []
    shape_checked = False
    with torch.no_grad():
        for i, (lr, hr, tgt) in zip(my_idx, tqdm(batches(ds_test, my_idx, d.workers), disable=not is_main,
                                                 total=len(my_idx), desc="test")):
            lr, hr = lr.to(device), hr.to(device)
            if not shape_checked and is_main:
                logging.info(f"shapes: landsat {tuple(lr.shape)}, ps {tuple(hr.shape)}, target {tuple(tgt.shape)}")
                shape_checked = True
            assert hr.shape[-2:] == tgt.shape[-2:], (hr.shape, tgt.shape)
            cand = candidates(lr, hr)
            imgs = {}
            for k, x in cand.items():
                imgs[f"{k}+color"] = apply_color(x, color[k])
                if k in args.sr_runs:
                    imgs[k] = x
            for k in args.lp_oracle:
                imgs[f"ps_lp{k}"] = lowpass(hr, k)

            g_lp = {b: lowpass(hr, b) for b in args.blocks}
            for b in args.blocks:
                add(f"_gt_lp{b}", g_lp[b], hr)
            for name, p in imgs.items():
                add(f"{name}|full", p, hr)
                for b in args.blocks:
                    p_lp = lowpass(p, b)
                    add(f"{name}|coarse{b}", p_lp, g_lp[b])
                    add(f"{name}|detail{b}", p - p_lp, hr - g_lp[b])

            size = tuple(hr.shape[-2:])
            gt = tgt.to(device).float()
            for ri, net in enumerate(rulers.values()):
                f_ps, p_ps = task_feats(net, hr, size)
                assert len(f_ps) == n_layers, len(f_ps)
                if size[0] == 480 and not feat_shapes:
                    feat_shapes = {li: tuple(f.shape[-2:]) for li, f in enumerate(f_ps)}
                add_pred(ri, len(feat_methods), 1, p_ps, gt)
                for mi, name in enumerate(feat_methods):
                    f_x, p_x = task_feats(net, imgs[name], size)
                    for li, (a, b) in enumerate(zip(f_x, f_ps)):
                        fsum[ri, mi, li, 0] += (a - b).abs().sum().double()
                        fsum[ri, mi, li, 1] += b.abs().sum().double()
                    add_pred(ri, mi, 0, p_x, p_ps)
                    add_pred(ri, mi, 1, p_x, gt)

            if i in vis_at:
                q = torch.quantile(hr[0].reshape(3, -1).float(), torch.tensor([0.02, 0.98], device=device), dim=1)
                lo, hi = q[0], torch.maximum(q[1], q[0] + 1e-3)
                show = {"bicubic+color": imgs["bicubic+color"], "swinir_div2k+color": imgs["swinir_div2k+color"],
                        **{r: imgs[r] for r in args.sr_runs}, "PS (real)": hr}
                vis.append({"key": i, "imgs": {k: stretch(v[0], lo, hi) for k, v in show.items()},
                            "gt": tgt[0, 0].numpy()})

    sums = merge_sums(sums)
    if rulers:
        all_sum(fsum)
        all_sum(psum)

    if is_main:
        out = {"n_test_patches": n_total, "n_fit_patches": len(fit_idx), "sr_runs": args.sr_runs,
               "space": "PS-minmax [-1,1]; per-channel metrics averaged over RGB",
               "color_maps": {k: w.cpu().tolist() for k, w in color.items()}, "methods": {}}
        names = sorted({k.split("|")[0] for k in sums if "|" in k})
        for name in names:
            full = sums[f"{name}|full"]
            mse = float(np.mean([s.stats()["rmse"] ** 2 for s in full]))
            m = {"psnr": 10 * math.log10(4.0 / mse), "r2": chan_mean(full, "r2"), "scales": {}}
            for b in args.blocks:
                m["scales"][f"{b * PX_M:g}m"] = {
                    "coarse_r2": chan_mean(sums[f"{name}|coarse{b}"], "r2"),
                    "detail_r2": chan_mean(sums[f"{name}|detail{b}"], "r2"),
                    "detail_corr": chan_mean(sums[f"{name}|detail{b}"], "corr"),
                    "detail_energy": chan_mean(sums[f"{name}|detail{b}"], "energy")}
            out["methods"][name] = m
        out["ps_detail_share"] = {f"{b * PX_M:g}m": 1 - chan_mean(sums[f"_gt_lp{b}"], "r2") for b in args.blocks}
        if rulers:
            gap = (fsum[..., 0] / fsum[..., 1]).cpu().numpy()  # (R, M, L)
            ps_ = psum.cpu().numpy()
            # R2 of p_x against y: 1 - SSE / (sum y^2 - (sum y)^2 / n)
            pr2 = 1.0 - ps_[..., 0] / (ps_[..., 2] - ps_[..., 1] ** 2 / ps_[..., 3])  # (R, M+1, 2)
            out["feature_gap"] = {
                "def": "layers 0-3: DPT fusion layers, layer 4: depth-head last hidden (ReLU); "
                       "gap = sum|f_x - f_ps| / sum|f_ps| (normalized TDP), fixed network; "
                       "pred_r2_vs_ps_pred: R2 of the ruler's height on x vs its height on real PS; "
                       "pred_r2_vs_gt: R2 of the ruler's height on x vs GT",
                "layer_shapes_480px": {str(k): v for k, v in feat_shapes.items()},
                **{rn: {**{m: {"layers": gap[ri, mi].tolist(), "fusion_sum": float(gap[ri, mi, :4].sum()),
                               "pred_r2_vs_ps_pred": float(pr2[ri, mi, 0]), "pred_r2_vs_gt": float(pr2[ri, mi, 1])}
                           for mi, m in enumerate(feat_methods)},
                        "real_ps": {"pred_r2_vs_gt": float(pr2[ri, len(feat_methods), 1])}}
                   for ri, rn in enumerate(rulers)}}
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
            json.dump(out, f, indent=1)

        print(f"\n{n_total} test patches; colour maps from {len(fit_idx)} train patches")
        print(f"PS variance below scale: " + ", ".join(f"{k} {v:.3f}" for k, v in out["ps_detail_share"].items()))
        hdr = f"{'method':42s} {'PSNR':>6s} {'R2':>6s} | " + " | ".join(
            f"{b * PX_M:g}m coarseR2 detR2 corr energy" for b in args.blocks)
        print(hdr)
        for name, m in out["methods"].items():
            row = " | ".join(f"{s['coarse_r2']:.3f} {s['detail_r2']:6.3f} {s['detail_corr']:.3f} {s['detail_energy']:.3f}"
                             for s in m["scales"].values())
            print(f"{name:42s} {m['psnr']:6.2f} {m['r2']:6.3f} | {row}")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = list(vis[0]["imgs"]) + ["GT height"]
        z = args.zoom
        fig, axes = plt.subplots(2 * len(vis), len(cols), figsize=(3.2 * len(cols), 6.4 * len(vis)))
        for r, v in enumerate(vis):
            h, w = v["gt"].shape
            y0, x0 = (h - z) // 2, (w - z) // 2
            for c, col in enumerate(cols):
                for zr, crop in enumerate([False, True]):
                    ax = axes[2 * r + zr, c]
                    if col == "GT height":
                        im = v["gt"][y0:y0 + z, x0:x0 + z] if crop else v["gt"]
                        ax.imshow(im, cmap="viridis", vmin=0, vmax=30, interpolation="nearest")
                    else:
                        im = v["imgs"][col]
                        ax.imshow(im[y0:y0 + z, x0:x0 + z] if crop else im, interpolation="nearest")
                    if not crop:
                        ax.add_patch(plt.Rectangle((x0, y0), z, z, fill=False, ec="red", lw=0.8))
                    if r == 0 and zr == 0:
                        ax.set_title(col, fontsize=9)
                    ax.axis("off")
            axes[2 * r, 0].text(0, -8, f"test #{v['key']} ({h} px)", fontsize=8)
        plt.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "sr_vs_ps.png"), dpi=110)
        if rulers:
            print(f"\nTask-feature gap to real PS (normalized L1; L0-L3 DPT fusion layers, H = depth-head "
                  f"last hidden layer; map sizes at 480 px: {feat_shapes}); fusion sum = normalized TDP "
                  f"as in training. predR2(PS) = ruler's height on x vs on real PS; R2(GT) = vs GT")
            for ri, rn in enumerate(rulers):
                print(f"  ruler: {rn}   (real PS itself: R2(GT) {pr2[ri, len(feat_methods), 1]:.4f})")
                for mi, m in enumerate(feat_methods):
                    g = gap[ri, mi]
                    print(f"    {m:42s} " + " ".join(f"L{li} {v:.3f}" for li, v in enumerate(g[:4]))
                          + f" | fusion sum {g[:4].sum():.3f} | H {g[4]:.3f}"
                          + f" | predR2(PS) {pr2[ri, mi, 0]:.4f} | R2(GT) {pr2[ri, mi, 1]:.4f}")
        print(f"saved {args.out_dir}/summary.json and sr_vs_ps.png")

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
