"""
Build the random-crop patch pool (step 1 of the spatial split) for the rasters
named in a config's dataset section. Step 2 is make_spatial_split.py, which
reads this pool (dataset.pool_coord_path).

Same sampling as LazyPatchDataset's directory mode (which produced the
original save_20260609.pkl): tile ids = Landsat / PS / CHM intersection, and
per tile LazyPatchDataset._process_tile, unchanged (num_patches_per_tile random
crops per patch size, >95%-zero crops dropped, at most
num_patches_per_target_range + 1 crops per p75 height group). The only
difference is that each tile's sampler is seeded (seed + tile index), so the
pool is reproducible.

Writes dataset.pool_coord_path (refuses to overwrite without --force).

Needs rasterio: run inside the sif, e.g.
  singularity exec --bind /flash/project_465002934:/flash/project_465002934 \
      /flash/project_465002934/env/marigold_env.sif \
      python script/depth/make_patch_pool.py --config config/baseline_chmv2-lumi-nd2-up8-h120-ub12.yaml
"""

import argparse
import collections
import concurrent.futures
import os
import pickle
import random
import sys
import types

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np

from src.util.config_util import recursive_load_config
from src.util.ps_lazydataset import LazyPatchDataset


class _Counter:
    """Stand-in for the Manager().Value progress counter _process_tile bumps."""
    value = 0


def _sample_tile(seed, tile_id, d):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    coords = LazyPatchDataset._process_tile(
        tile_id, d["input_dir"], d["input_dir_hr"], d["output_dir"], d["selected_percentile"],
        d["file_type_input"], d["patch_sizes"], d["num_patches_per_tile"], _Counter(),
        d["tile_emphasis"], d["selected_bands"], d["correlation_cleaning"],
        d["target_range_edges"], d["num_patches_per_target_range"],
    )
    print(f"tile {tile_id}: {len(coords)} patches", flush=True)
    return tile_id, coords


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--force", action="store_true", help="overwrite an existing pool")
    args = parser.parse_args()

    cfg = recursive_load_config(args.config).dataset
    out = cfg.pool_coord_path
    if os.path.exists(out) and not args.force:
        sys.exit(f"Refusing to overwrite (use --force): {out}")

    keys = ["input_dir", "input_dir_hr", "output_dir", "selected_percentile", "file_type_input",
            "file_type_output", "patch_sizes", "num_patches_per_tile", "tile_emphasis", "selected_bands",
            "correlation_cleaning", "target_range_edges", "num_patches_per_target_range", "year"]
    d = {k: cfg[k] for k in keys}
    d["patch_sizes"] = [tuple(s) if isinstance(s, (list, tuple)) else (int(s), int(s)) for s in d["patch_sizes"]]
    for k in ("selected_percentile", "tile_emphasis", "selected_bands", "target_range_edges"):
        d[k] = list(d[k])

    tile_ids = sorted(LazyPatchDataset._gather_tile_ids(types.SimpleNamespace(**d)))
    print(f"tiles: {tile_ids}")

    pool = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tile_ids)) as ex:
        futs = [ex.submit(_sample_tile, args.seed + i, t, d) for i, t in enumerate(tile_ids)]
        for f in concurrent.futures.as_completed(futs):
            t, coords = f.result()
            if not coords:
                raise RuntimeError(f"tile {t} produced no patches (see errors above)")
            pool[t] = coords
    pool = [p for t in tile_ids for p in pool[t]]

    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(pool, f)
    os.replace(tmp, out)

    print(f"pool: {len(pool)} patches")
    print(collections.Counter((p["tile_id"], p["output_patch_height"]) for p in pool))
    print(sorted({(p["tile_id"], p["scale_factor_x"], p["scale_factor_y"]) for p in pool}))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
