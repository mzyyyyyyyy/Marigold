"""
ub12 tall-canopy experiment (2026-12-25): does a height-weighted loss reduce
ub12's underestimation of tall canopy?

ub12 (baseline_chmv2-lumi-nd2-up8-h120-ub12) underestimates tall canopy even
on its own test set: GT 25-30 m -> 23.0 m, 30-33 m -> 24.3 m, 36-40 m -> 24.7 m
(predictions plateau at ~25 m). Two short fine-tunes from ub12's best.pth,
identical except for the loss, separate the two explanations:
  --weight none   ub12's loss (Huber delta 120 = MSE, mean over all px):
                  the control for the fine-tune itself
  --weight lin    w = 1 + w_slope * max(0, GT - w_start) per pixel,
                  loss = sum(w * huber) / sum(w); default 20 m, 0.2 / m:
                  w = 1, 2, 3, 4, 5 at 20, 25, 30, 35, 40 m
If the weighted run lifts the tall bins clearly with little cost in overall
RMSE, the plateau is mostly the loss/sampling (worth retraining ub12); if
not, it is the Landsat signal.

Everything else is ub12's: data (nd2 split, local copies of the LUMI
coordinate lists with the paths remapped), preprocessing, model and freezing
(DINOv3 layers 13-24 at lr x backbone_lr_mult). Fine-tune: lr (head) cosine
to 0 over --steps, --accum single-sample micro-batches per step, bf16
autocast (weights, optimizer, loss fp32).

Evaluation = ub12's test metric (compute_metrics over every test pixel,
as test_metrics.json) + mean bias per GT height bin + prediction p99.9,
written to <out_dir>/<name>/eval_step<k>.json. --eval_only evaluates the
unchanged ub12 (step 0) with the same code: must reproduce r2 0.8768 / rmse 3.524.

  python script/depth/ub12_tall_finetune.py --name ctrl --weight none
  python script/depth/ub12_tall_finetune.py --name wlin --weight lin
  python script/depth/ub12_tall_finetune.py --name ub12 --eval_only
  python script/depth/ub12_tall_finetune.py --name edge40 --weight none \
      --extra_coords .../split_spatial_v2_train_extra_tall30.pkl
--extra_coords emulates target_range_edges [0,5,...,40]: 352 new train crops
with p75 >= 30 m, fully inside train blocks, capped at the train share of the
501 pool quota per (tile, size) (none has p75 >= 35 m). --extra_repeat 7
oversamples them to about the size of one height group (upper bound).
"""

import argparse
import json
import os
import pickle
import random
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from depthfm.chmv2 import CHMv2Height
from src.util.ps_lazydataset import LazyPatchDataset
from train_baseline_chmv2 import _input_mean_std, _make_dataset, _model_input, compute_metrics

LUMI = "/flash/project_465002934"
REMAP = [  # LUMI prefix -> local, for the coordinate lists
    (f"{LUMI}/data/Landsat/", "/mnt/data/data/Landsat/"),
    (f"{LUMI}/data/EUR_crop_area_test2_LSgrid/", "/mnt/data/data/PlanetScope/EUR_crop_area_test2_LSgrid/"),
    (f"{LUMI}/dataset/CHM_EUR_3m_area_test_ls_v2_LSgrid/", "/mnt/data/dataset/CHM_EUR_3m_area_test_ls_v2_LSgrid/"),
]
SRC_COORDS = "/mnt/data/lumi_backup/dataset/CHM_EUR_marigold/train_patch_coord_v2"
LOCAL_COORDS = "/mnt/data/dataset/CHM_EUR_marigold_local/train_patch_coord_v2"
BINS = ((0, 5), (15, 20), (20, 25), (25, 30), (30, 33), (33, 36), (36, 40), (40, 1e9))


def local_coords(split):
    """The LUMI split_spatial_v2_<split>.pkl with local paths (written once)."""
    dst = os.path.join(LOCAL_COORDS, f"split_spatial_v2_{split}.pkl")
    if not os.path.exists(dst):
        with open(os.path.join(SRC_COORDS, f"split_spatial_v2_{split}.pkl"), "rb") as f:
            coords = pickle.load(f)
        for c in coords:
            for k in ("input_path", "input_path_hr", "output_path"):
                for a, b in REMAP:
                    if c[k].startswith(a):
                        c[k] = b + c[k][len(a):]
                        break
                assert os.path.exists(c[k]), c[k]
        os.makedirs(LOCAL_COORDS, exist_ok=True)
        with open(dst + ".tmp", "wb") as f:
            pickle.dump(coords, f)
        os.replace(dst + ".tmp", dst)
    return dst


def localize(cfg):
    d = cfg.dataset
    d.input_dir = "/mnt/data/data/Landsat/eur_test2/2019"
    d.input_dir_hr = "/mnt/data/data/PlanetScope/EUR_crop_area_test2_LSgrid"
    d.output_dir = "/mnt/data/dataset/CHM_EUR_3m_area_test_ls_v2_LSgrid"
    d.input_hr_stats_file = "/mnt/data/dataset/CHM_EUR/PS_test2_statistics_v2.json"
    d.target_stats_file = "/mnt/data/dataset/CHM_EUR/EUR_CHM_test_statistics_v2.json"
    d.patch_coord_path = local_coords("train")
    d.test_coord_path = local_coords("test")
    return cfg


def build_data(cfg, extra_coords="", extra_repeat=1):
    d = cfg.dataset
    base = LazyPatchDataset({
        "input_dir": d.input_dir, "input_dir_hr": d.input_dir_hr, "output_dir": d.output_dir,
        "selected_bands": d.selected_bands, "selected_bands_hr": d.selected_bands_hr,
        "file_type_input": d.file_type_input, "file_type_output": d.file_type_output,
        "patch_sizes": [(s, s) for s in d.patch_sizes], "patch_coord_path": d.patch_coord_path,
        "num_patches_per_tile": d.num_patches_per_tile, "tile_emphasis": d.tile_emphasis,
        "correlation_cleaning": d.correlation_cleaning, "target_range_edges": d.target_range_edges,
        "num_patches_per_target_range": d.num_patches_per_target_range,
        "selected_percentile": d.selected_percentile, "year": d.year, "batch_size": 1, "mode": "train",
        "use_input_minmax": d.use_input_minmax, "use_input_norm": d.use_input_norm,
        "input_stats_file": d.input_stats_file, "use_input_hr_minmax": d.use_input_hr_minmax,
        "use_input_hr_norm": d.use_input_hr_norm, "input_hr_stats_file": d.input_hr_stats_file,
        "use_target_minmax": d.use_target_minmax, "use_target_norm": d.use_target_norm,
        "target_stats_file": d.target_stats_file, "unit_scale_ratio": d.unit_scale_ratio,
        "scale_input_to_neg1_1": d.get("scale_input_to_neg1_1", False),
        "scale_input_hr_to_neg1_1": d.get("scale_input_hr_to_neg1_1", False),
        "scale_target_to_neg1_1": d.get("scale_target_to_neg1_1", False),
    })
    with open(d.test_coord_path, "rb") as f:
        test_coords = pickle.load(f)
    coords = list(base.patch_coords)
    if extra_coords:  # extra train crops appended to the split (e.g. emulating more target_range_edges)
        with open(extra_coords, "rb") as f:
            extra = pickle.load(f)
        print(f"train: {len(coords)} + {len(extra)} extra x{extra_repeat} from {extra_coords}", flush=True)
        coords += extra * extra_repeat
    train = _make_dataset(base, coords, "train", 1)
    test = _make_dataset(base, test_coords, "test", 1)
    return train, test


def build_model(cfg, ckpt_path, device):
    mean, std = _input_mean_std(cfg)
    m = cfg.model
    model = CHMv2Height(model_id=m.chmv2_model_id, mean=mean, std=std, pretrained=False,
                        freeze_backbone=m.get("freeze_backbone", True),
                        upsample_input=m.get("upsample_input_to_target", False),
                        out_in_scale_factor=m.get("out_in_scale_factor", 1), input_scale=m.get("input_scale", 1),
                        unfreeze_last_n=m.get("unfreeze_last_n", 0))
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck.get("model_state_dict", ck), strict=True)
    return model.to(device)


def pixel_loss(pred, gt, mode, start, slope, delta):
    e = pred - gt
    a = e.abs()
    hub = torch.where(a <= delta, 0.5 * e ** 2, delta * (a - 0.5 * delta))  # = nn.HuberLoss elementwise
    if mode == "none":
        return hub.mean()
    w = 1.0 + slope * (gt - start).clamp(min=0)
    return (w * hub).sum() / w.sum()


@torch.no_grad()
def evaluate(model, test, device, n_landsat, bf16, max_patches=0):
    model.eval()
    idx = list(range(len(test)))
    if max_patches:
        idx = idx[::max(1, len(idx) // max_patches)][:max_patches]
    loader = DataLoader(Subset(test, idx), batch_size=1, shuffle=False, num_workers=6, pin_memory=True)
    P, G = [], []
    for batch in tqdm(loader, desc="test", leave=False):
        lr, hr, t = (x.squeeze(0) if x.dim() == 5 else x for x in batch)
        lr, hr, t = lr.to(device), hr.to(device), t.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            p = model(_model_input(lr, hr, "landsat", n_landsat), target_size=tuple(t.shape[-2:]))
        P.append(p.float().cpu().flatten())
        G.append(t.float().cpu().flatten())
    model.train()
    P, G = torch.cat(P), torch.cat(G)
    out = compute_metrics(P, G)
    out["n_patches"] = len(idx)
    for lo, hi in BINS:
        k = (G >= lo) & (G < hi)
        tag = f"{lo}-{hi}" if hi < 1e8 else f"{lo}+"
        out[f"n_px_{tag}"] = int(k.sum())
        if k.any():
            out[f"pred_{tag}"] = float(P[k].mean())
            out[f"bias_{tag}"] = float((P[k] - G[k]).mean())
    sub = P[::13].numpy()
    out["pred_p999"] = float(np.percentile(sub, 99.9))
    out["gt_p999"] = float(np.percentile(G[::13].numpy(), 99.9))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="/mnt/data/Marigold_output/baseline_chmv2-lumi-nd2-up8-h120-ub12")
    ap.add_argument("--out_dir", default="/mnt/data/Marigold_output/ub12_tall_exp")
    ap.add_argument("--name", required=True)
    ap.add_argument("--weight", choices=["none", "lin"], default="none")
    ap.add_argument("--w_start", type=float, default=20.0)
    ap.add_argument("--w_slope", type=float, default=0.2)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval_every", type=int, default=0, help="0: only at the end")
    ap.add_argument("--eval_max_patches", type=int, default=0, help="0: the whole test list")
    ap.add_argument("--no_bf16", dest="bf16", action="store_false")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--extra_coords", default="", help="pkl of extra train crops appended to the train split")
    ap.add_argument("--extra_repeat", type=int, default=1, help="oversample the extra crops this many times")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    cfg = OmegaConf.load(os.path.join(args.run_dir, "config.yaml"))
    cfg = localize(cfg)
    out = os.path.join(args.out_dir, args.name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    n_landsat = len(cfg.dataset.selected_bands)
    train, test = build_data(cfg, args.extra_coords, args.extra_repeat)
    model = build_model(cfg, os.path.join(args.run_dir, "checkpoint", "best.pth"), device)

    def run_eval(step):
        t0 = time.time()
        r = evaluate(model, test, device, n_landsat, args.bf16, args.eval_max_patches)
        r.update(step=step, eval_s=round(time.time() - t0))
        with open(os.path.join(out, f"eval_step{step}.json"), "w") as f:
            json.dump(r, f, indent=1)
        print(f"[eval step {step}] " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                                   for k, v in r.items()}), flush=True)

    if args.eval_only:
        run_eval(0)
        return

    unused = set(model.find_unused_trainable_params())
    for n, p in model.named_parameters():
        if n in unused:
            p.requires_grad_(False)
    bb = [p for n, p in model.named_parameters() if p.requires_grad and ".backbone." in f".{n}"]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and ".backbone." not in f".{n}"]
    mult = float(cfg.optimizer.get("backbone_lr_mult", 0.1))
    opt = torch.optim.AdamW([{"params": rest, "lr": args.lr}, {"params": bb, "lr": args.lr * mult}],
                            weight_decay=cfg.optimizer.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + np.cos(np.pi * min(s, args.steps) / args.steps)))
    trainable = rest + bb
    print(f"trainable {sum(p.numel() for p in trainable) / 1e6:.1f}M (backbone {sum(p.numel() for p in bb) / 1e6:.1f}M); "
          f"{args.steps} steps x {args.accum} samples, weight={args.weight}", flush=True)

    def _wif(i):
        s = args.seed + i
        random.seed(s); np.random.seed(s); torch.manual_seed(s)

    loader = DataLoader(train, batch_size=1, shuffle=True, num_workers=args.workers, pin_memory=True,
                        worker_init_fn=_wif, persistent_workers=True,
                        generator=torch.Generator().manual_seed(args.seed))
    delta = float(cfg.trainer.huber_delta)
    model.train()
    step, micro, t0, log = 0, 0, time.time(), []
    it = iter(loader)
    pbar = tqdm(total=args.steps, desc=args.name)
    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        lr, hr, t = (x.squeeze(0) if x.dim() == 5 else x for x in batch)
        lr, hr, t = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True), t.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            pred = model(_model_input(lr, hr, "landsat", n_landsat), target_size=tuple(t.shape[-2:]))
        loss = pixel_loss(pred.float(), t, args.weight, args.w_start, args.w_slope, delta)
        (loss / args.accum).backward()
        log.append(loss.item())
        micro += 1
        if micro < args.accum:
            continue
        micro = 0
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        pbar.update(1)
        if step % 10 == 0:
            print(f"[step {step}] loss {np.mean(log):.3f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"{(time.time() - t0) / step:.1f} s/step", flush=True)
            log = []
        if args.eval_every and step % args.eval_every == 0 and step < args.steps:
            run_eval(step)
    torch.save({"model_state_dict": model.state_dict(), "step": step}, os.path.join(out, "last.pth"))
    run_eval(step)


if __name__ == "__main__":
    main()
