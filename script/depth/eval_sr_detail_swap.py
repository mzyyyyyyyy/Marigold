"""
Does an SR output carry *location-specific* height information, or only a
PS-like appearance? Detail-swap test with fixed "ruler" networks.

Every image x is split at 15 m (block of 4 target px, 3.75 m each) into
coarse LP(x) = bilinear upsampling of the 4x4 block means, and detail x - LP(x).
With bil = Landsat bilinear + colour map (into PS space), S = the SR output of
--sr_run, PS = the real PlanetScope patch:

  T2    = LP(bil) + detail(S)     S's detail on the bilinear coarse part
  T2*   = LP(bil) + detail(PS)    the real PS detail on it (ceiling for T2)

plus references PS, bil, S, the --extra_sr_runs outputs and the PS-LP4 oracle
LP(PS). Main readout: the detail-scale R2 of the ruler's height (below 15 m /
30 m) for S, T2, T2* relative to bil, with block-bootstrap CIs.

"Appearance-only" controls (detail from a donor patch; phase-randomized
detail) were tried and dropped: both fall far below bil even for the real PS
detail, because where texture appears encodes land cover, so scrambling it
injects misinformation instead of isolating appearance.

Rulers (fixed networks, inference only): baseline_chmv2 runs (e.g. the PS-only
baseline_chmv2-lumi-nd-ps1-h1, "P"), SR4IR runs (their reg_state), or
"pretrained" (the CHMv2 snapshot). Per ruler and input:
  - R2 / MAE / RMSE of the ruler's height vs GT (pixel-pooled); 95%
    block-bootstrap CIs for S / T2 / T2* minus bil (overall and detail R2)
  - R2 of the ruler's height on x vs its height on real PS
  - coarse / detail R2 of the predicted height vs GT at 15 m and 30 m
  - task-feature gap to PS: normalized L1 per DPT fusion layer + depth-head
    last hidden layer (as eval_sr_vs_ps.py)

Launch (one task per GPU): script/depth/eval_sr_detail_swap.sh
"""

import argparse
import json
import logging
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
from tqdm import tqdm

from depthfm.chmv2 import CHMv2Height, load_chmv2_baseline
from eval_sr_vs_ps import apply_color, batches, load_sr
from precompute_teacher import make_base_dataset
from scale_decomp import lowpass
from train_baseline_chmv2 import _load_coords, _make_dataset

OUT_ROOT = "/flash/project_465002934/Marigold_output"
SPLIT_B = 4          # 15 m coarse/detail split for the swap
BLOCK_PX = 3000      # spatial block size of the split (output px)
N_LAYERS = 5         # 4 DPT fusion layers + depth-head last hidden layer
SCALES = (4, 8)      # predicted-height decomposition at 15 m and 30 m
# per-patch record per (ruler, input): see REC
REC = ["sse", "sae", "n", "sg", "sg2",                 # vs GT
       "sse_ps", "sq", "sq2"]                          # vs the ruler's height on real PS
for _b in SCALES:
    REC += [f"c{_b}_sse", f"c{_b}_sg", f"c{_b}_sg2", f"d{_b}_sse", f"d{_b}_sg", f"d{_b}_sg2"]
REC += [f"f{_l}_{_k}" for _l in range(N_LAYERS) for _k in ("diff", "ref")]
RI = {k: i for i, k in enumerate(REC)}


def build_ruler(name, cfg, ps_mean, ps_std):
    if name == "pretrained":
        return CHMv2Height(model_id=cfg.model.chmv2_model_id, mean=ps_mean, std=ps_std,
                           pretrained=True, freeze_backbone=True, out_in_scale_factor=1)
    run = os.path.join(OUT_ROOT, name)
    ckpt = os.path.join(run, "checkpoint", "best.pth")
    rcfg = OmegaConf.load(os.path.join(run, "config.yaml"))
    keys = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "reg_state" in keys:  # SR4IR / SwT run: CHMv2 at 1x on the SR output
        net = CHMv2Height(model_id=cfg.model.chmv2_model_id, mean=ps_mean, std=ps_std,
                          pretrained=True, freeze_backbone=True, out_in_scale_factor=1)
        net.load_state_dict(keys["reg_state"], strict=True)
        return net
    # baseline_chmv2 run: must have been trained on PS input (PS-space images here)
    assert rcfg.model.get("input_source", "landsat") == "ps", f"{name}: ruler must be a PS-input run"
    assert rcfg.model.get("input_scale", 1) == 1 and rcfg.model.get("out_in_scale_factor", 1) == 1, name
    return load_chmv2_baseline(model_dir=cfg.model.chmv2_model_id, ckpt_path=ckpt, mean=ps_mean, std=ps_std,
                               out_in_scale_factor=1,
                               upsample_input=rcfg.model.get("upsample_input_to_target", False), input_scale=1)


def task_feats(net, x, size):
    """[-1,1] PS-space image -> (fusion-layer outputs + depth-head hidden, height)."""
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
    assert len(feats) == N_LAYERS, len(feats)
    return feats, pred


def r2_from(s, sse, sg, sg2, n):
    return 1.0 - s[sse] / (s[sg2] - s[sg] ** 2 / s[n])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_run", default=f"{OUT_ROOT}/baseline_swt-lumi-nd")
    ap.add_argument("--sr_run", default="baseline_sr4ir-lumi-nd-cqmix", help="S: the SR whose detail is tested")
    ap.add_argument("--extra_sr_runs", nargs="*", default=["baseline_sr4ir-lumi-nd-notdp"])
    ap.add_argument("--rulers", nargs="+", default=["baseline_chmv2-lumi-nd-ps1-h1", "pretrained"])
    ap.add_argument("--n_fit", type=int, default=512, help="train patches for the bilinear colour map")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", default=f"{OUT_ROOT}/_sr_detail_swap")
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
        dist.init_process_group("nccl", rank=rank, world_size=world, timeout=timedelta(minutes=90))
    idx = local % max(1, torch.cuda.device_count())
    torch.cuda.set_device(idx)
    device = torch.device(f"cuda:{idx}")

    cfg = OmegaConf.load(os.path.join(args.data_run, "config.yaml"))
    d = cfg.dataset
    n_ls = len(d.selected_bands)
    with open(d.input_hr_stats_file) as f:
        ps_stats = json.load(f)[str(d.year)]
    ps_mean = [ps_stats["mean"][i] for i in d.selected_bands_hr]
    ps_std = [ps_stats["std"][i] for i in d.selected_bands_hr]

    srs = {r: load_sr(cfg.sr_module, os.path.join(OUT_ROOT, r, "checkpoint", "best.pth"), "sr_state", device)
           for r in [args.sr_run] + list(args.extra_sr_runs)}
    rulers = {rn: build_ruler(rn, cfg, ps_mean, ps_std).to(device).eval().requires_grad_(False)
              for rn in args.rulers}
    base = make_base_dataset(d)

    # ---- bilinear colour map (Landsat -> PS space), least squares on train patches ----
    train_coords = _load_coords(d.patch_coord_path)
    rng = np.random.default_rng(0)
    fit_idx = sorted(rng.choice(len(train_coords), size=min(args.n_fit, len(train_coords)), replace=False).tolist())
    gram = torch.zeros(4, 4, dtype=torch.float64, device=device)
    cross = torch.zeros(4, 3, dtype=torch.float64, device=device)
    with torch.no_grad():
        for lr, hr, _ in tqdm(batches(_make_dataset(base, train_coords, "test", 1), fit_idx[rank::world], d.workers),
                              disable=not is_main, desc="colour fit"):
            lr, hr = lr.to(device), hr.to(device)
            x = F.interpolate(lr[:, :n_ls], size=tuple(hr.shape[-2:]), mode="bilinear", align_corners=False)
            y = hr[0].reshape(3, -1).T.double()
            z = torch.cat([x[0].reshape(3, -1).T.double(), torch.ones_like(y[:, :1])], 1)
            gram += z.T @ z
            cross += z.T @ y
    if world > 1:
        dist.all_reduce(gram)
        dist.all_reduce(cross)
    color = torch.linalg.solve(gram, cross).float()

    # ---- pass 1: cache this rank's test patches (CPU, fp16) ----
    coords = _load_coords(d.test_coord_path)
    n_total = min(args.limit, len(coords)) if args.limit else len(coords)
    my_idx = list(range(n_total))[rank::world]
    cache = []
    with torch.no_grad():
        for i, (lr, hr, tgt) in zip(my_idx, tqdm(batches(_make_dataset(base, coords, "test", 1), my_idx, d.workers),
                                                 total=len(my_idx), disable=not is_main, desc="cache")):
            lr, hr = lr.to(device), hr.to(device)
            size = tuple(hr.shape[-2:])
            bil = apply_color(F.interpolate(lr[:, :n_ls], size=size, mode="bilinear", align_corners=False), color)
            item = {"i": i, "size": size, "hr": hr.half().cpu(), "bil": bil.half().cpu(), "gt": tgt.float(),
                    "block": (coords[i]["tile_id"], coords[i]["output_crop_y"] // BLOCK_PX,
                              coords[i]["output_crop_x"] // BLOCK_PX)}
            for r, net in srs.items():
                item[r] = net(lr[:, :n_ls], target_size=size).half().cpu()
            cache.append(item)

    def detail(x):
        return x - lowpass(x, SPLIT_B)

    inputs = ["PS", "bil", "S", *args.extra_sr_runs, "PS_LP4", "T2", "T2*"]
    rec = torch.zeros(len(cache), len(rulers), len(inputs), len(REC), dtype=torch.float64)

    # ---- pass 2: build inputs, run the rulers ----
    with torch.no_grad():
        for pi, a in enumerate(tqdm(cache, disable=not is_main, desc="rulers")):
            g = lambda t: t.to(device).float()
            hr, bil, S, gt = g(a["hr"]), g(a["bil"]), g(a[args.sr_run]), a["gt"].to(device)
            lp_bil = lowpass(bil, SPLIT_B)
            imgs = {"PS": hr, "bil": bil, "S": S, "PS_LP4": lowpass(hr, SPLIT_B),
                    "T2": lp_bil + detail(S), "T2*": lp_bil + detail(hr)}
            for r in args.extra_sr_runs:
                imgs[r] = g(a[r])
            size = a["size"]
            gt_c = {b: lowpass(gt, b) for b in SCALES}
            for ri, net in enumerate(rulers.values()):
                f_ps, p_ps = task_feats(net, hr, size)
                for ii, name in enumerate(inputs):
                    f_x, p_x = (f_ps, p_ps) if name == "PS" else task_feats(net, imgs[name], size)
                    p, y, q = p_x.double(), gt.double(), p_ps.double()
                    v = {"sse": ((p - y) ** 2).sum(), "sae": (p - y).abs().sum(), "n": float(y.numel()),
                         "sg": y.sum(), "sg2": (y * y).sum(),
                         "sse_ps": ((p - q) ** 2).sum(), "sq": q.sum(), "sq2": (q * q).sum()}
                    for b in SCALES:
                        pc, yc = lowpass(p, b), gt_c[b].double()
                        pd, yd = p - pc, y - yc
                        v.update({f"c{b}_sse": ((pc - yc) ** 2).sum(), f"c{b}_sg": yc.sum(), f"c{b}_sg2": (yc * yc).sum(),
                                  f"d{b}_sse": ((pd - yd) ** 2).sum(), f"d{b}_sg": yd.sum(), f"d{b}_sg2": (yd * yd).sum()})
                    for li, (fa, fb) in enumerate(zip(f_x, f_ps)):
                        v[f"f{li}_diff"] = (fa - fb).abs().sum()
                        v[f"f{li}_ref"] = fb.abs().sum()
                    rec[pi, ri, ii] = torch.tensor([float(v[k]) for k in REC], dtype=torch.float64)

    # ---- gather per-patch records + block ids on rank 0 ----
    local = {"rec": rec.numpy(), "block": [a["block"] for a in cache]}
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local)
    else:
        gathered = [local]

    if is_main:
        R = np.concatenate([x["rec"] for x in gathered], 0)            # (P, rulers, inputs, REC)
        blocks = [b for x in gathered for b in x["block"]]
        ub = sorted(set(blocks))
        bidx = np.array([ub.index(b) for b in blocks])
        Bsum = np.zeros((len(ub),) + R.shape[1:])
        np.add.at(Bsum, bidx, R)                                        # per-block sums
        n_inp = {n: k for k, n in enumerate(inputs)}

        def metrics(S_):  # S_: (rulers, inputs, REC) summed -> overall R2 (rulers, inputs)
            return r2_from(S_.transpose(2, 0, 1), RI["sse"], RI["sg"], RI["sg2"], RI["n"])

        def r2_detail(S_, b):
            return r2_from(S_.transpose(2, 0, 1), RI[f"d{b}_sse"], RI[f"d{b}_sg"], RI[f"d{b}_sg2"], RI["n"])

        def contrasts(S_):
            out_c = {}
            for tag, r2 in [("R2", metrics(S_))] + [(f"detailR2_{b * 3.75:g}m", r2_detail(S_, b)) for b in SCALES]:
                for x in ["S", "T2", "T2*"]:
                    out_c[f"{tag}: {x}-bil"] = r2[:, n_inp[x]] - r2[:, n_inp["bil"]]
            return out_c

        tot = R.sum(0)
        point = contrasts(tot)
        rs = np.random.default_rng(0)
        boot = {k: [] for k in point}
        for _ in range(args.n_boot):
            pick = rs.integers(0, len(ub), len(ub))
            c = contrasts(Bsum[pick].sum(0))
            for k in boot:
                boot[k].append(c[k])
        ci = {k: np.percentile(np.stack(v), [2.5, 97.5], axis=0) for k, v in boot.items()}

        out = {"n_patches": int(R.shape[0]), "n_blocks": len(ub), "sr_run": args.sr_run, "rulers": args.rulers,
               "inputs": inputs, "per_ruler": {}}
        T = tot.transpose(2, 0, 1)  # (REC, rulers, inputs)
        r2 = metrics(tot)
        for ri, rn in enumerate(args.rulers):
            rows = {}
            for ii, name in enumerate(inputs):
                s = tot[ri, ii]
                row = {"r2": float(r2[ri, ii]), "mae": float(s[RI["sae"]] / s[RI["n"]]),
                       "rmse": float(np.sqrt(s[RI["sse"]] / s[RI["n"]])),
                       "r2_vs_ps_pred": float(1 - s[RI["sse_ps"]] / (s[RI["sq2"]] - s[RI["sq"]] ** 2 / s[RI["n"]])),
                       "feat_gap": [float(s[RI[f"f{l}_diff"]] / s[RI[f"f{l}_ref"]]) for l in range(N_LAYERS)]}
                for b in SCALES:
                    row[f"coarse_r2_{b * 3.75:g}m"] = float(1 - s[RI[f"c{b}_sse"]] / (s[RI[f"c{b}_sg2"]] - s[RI[f"c{b}_sg"]] ** 2 / s[RI["n"]]))
                    row[f"detail_r2_{b * 3.75:g}m"] = float(1 - s[RI[f"d{b}_sse"]] / (s[RI[f"d{b}_sg2"]] - s[RI[f"d{b}_sg"]] ** 2 / s[RI["n"]]))
                rows[name] = row
            out["per_ruler"][rn] = {"inputs": rows,
                                    "contrasts": {k: {"value": float(point[k][ri]),
                                                      "ci95": [float(ci[k][0][ri]), float(ci[k][1][ri])]}
                                                  for k in point}}
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
            json.dump(out, f, indent=1)

        print(f"\n{out['n_patches']} test patches, {len(ub)} spatial blocks; S = {args.sr_run}; "
              f"split at {SPLIT_B * 3.75:g} m")
        for rn, pr in out["per_ruler"].items():
            print(f"\n=== ruler: {rn}")
            print(f"  {'input':32s} {'R2':>7s} {'MAE':>6s} {'R2vsPS':>7s} {'c15 R2':>7s} {'d15 R2':>7s} "
                  f"{'c30 R2':>7s} {'d30 R2':>7s} | feat gap L0..L3 H")
            for name, row in pr["inputs"].items():
                print(f"  {name:32s} {row['r2']:7.4f} {row['mae']:6.3f} {row['r2_vs_ps_pred']:7.4f} "
                      f"{row['coarse_r2_15m']:7.4f} {row['detail_r2_15m']:7.4f} {row['coarse_r2_30m']:7.4f} "
                      f"{row['detail_r2_30m']:7.4f} | " + " ".join(f"{v:.3f}" for v in row["feat_gap"]))
            for k, c in pr["contrasts"].items():
                print(f"  {k:24s} {c['value']:+.4f}  95% block-bootstrap CI [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]")
        print(f"saved {args.out_dir}/summary.json")

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
