"""Emulate target_range_edges [0,5,...,40] for ub12's train split: new crops with
p75 >= 30 m, fully inside a train block (same rule as split_spatial_v2), capped
per (tile, size) at the train share of the 501 pool quota (501 * 14782/36072)."""
import json, pickle, random, numpy as np, rasterio
from rasterio.windows import Window
from multiprocessing import Pool
D = "/mnt/data/dataset/CHM_EUR_marigold_local/train_patch_coord_v2"
d = json.load(open("/mnt/data/lumi_backup/dataset/CHM_EUR_marigold/train_patch_coord_v2/split_spatial_v2.json"))
c = pickle.load(open(f"{D}/split_spatial_v2_train.pkl", "rb"))
B, SIZES, CAP = d["block_size"], (240, 480), round(501 * 14782 / 36072)
ref = {e["tile_id"]: e for e in c}

def scan(job):
    t, (by, bx) = job
    e = ref[t]
    with rasterio.open(e["output_path"]) as s:
        H, W = s.shape
        h, w = min(B, H - by * B), min(B, W - bx * B)
        a = s.read(1, window=Window(bx * B, by * B, w, h))
    out = []
    for S in SIZES:
        st = S // 4
        for y in range(0, h - S + 1, st):
            for x in range(0, w - S + 1, st):
                p = a[y:y + S, x:x + S]
                if (p == 0).mean() > 0.95:
                    continue
                q = np.percentile(p, 75)
                if q >= 30:
                    out.append((t, S, by * B + y, bx * B + x, float(q)))
    return out

jobs = [(t, tuple(b)) for t in d["blocks"] for b in d["blocks"][t]["train"]]
with Pool(16) as p:
    cand = [r for rs in p.map(scan, jobs) for r in rs]
random.seed(0)
extra = []
for t in sorted(ref):
    for S in SIZES:
        cs = [r for r in cand if r[0] == t and r[1] == S]
        pick = random.sample(cs, min(CAP, len(cs)))
        print(t, S, "candidates", len(cs), "picked", len(pick), "p75>=35:", sum(r[4] >= 35 for r in cs))
        e = ref[t]
        for _, _, y, x, q in pick:
            n = dict(e)
            sy, sx = e["scale_factor_y"], e["scale_factor_x"]
            n.update(output_crop_y=y, output_crop_x=x, output_patch_height=S, output_patch_width=S,
                     input_crop_y_hr=y, input_crop_x_hr=x, input_patch_height_hr=S, input_patch_width_hr=S,
                     input_crop_y=round(y * sy), input_crop_x=round(x * sx),
                     input_patch_height=round(S * sy), input_patch_width=round(S * sx))
            extra.append(n)
print("total extra", len(extra), "cap", CAP)
pickle.dump(extra, open(f"{D}/split_spatial_v2_train_extra_tall30.pkl", "wb"))
