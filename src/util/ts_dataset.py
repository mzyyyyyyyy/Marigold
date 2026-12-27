"""Time-series CHM patches (doc/time_series_chm_design.md section 6), built by
script/depth/make_dataset_time.py. One cell, no PlanetScope.

A sample is one patch-coordinate dict (pkl, LazyPatchDataset key names) read
for every year:

  image        (B, T, C, h, w)  Landsat, ub12 preprocessing: per-band min-max
                                with the stats_year (2019) p1/p99, clipped to
                                [0, 1], [train] RandomBrightnessContrast(p=0.5)
                                + RandomGamma(p=0.5) drawn independently per
                                year, then x*2-1, nan->0, clamp [-1, 1]
  ls_valid     (B, T, h, w)     bool, all selected bands > 0 (Landsat grid)
  year_valid   (B, T)           bool, the year has any valid pixel in the patch
  chm          (B, 1, H, W)     2023 label, metres, nan->0, clamp [0, 50] (as ub12)
  chm_valid    (B, 1, H, W)     bool, label finite
  pseudo       (B, T, H, W)     ub12 teacher per year, metres, nan->0
  pseudo_valid (B, T, H, W)     bool, teacher finite and that year's Landsat
                                pixel valid (H = out_per_ls * h)

dataset.load_pseudo (default true): false skips the teacher rasters entirely
(single-year model trained on the label only, 2026-12-25): pseudo is 0 and
pseudo_valid all false, so the pseudo loss and teacher metrics have no pixels.

Batching follows LazyPatchDataset: in train mode every item is a batch of
batch_size patches of one randomly chosen patch size (DataLoader batch_size
must then be 1 / None); in eval mode (deterministic_eval) item idx is exactly
coords[idx], batch size 1.
"""

import collections
import json
import os
import pickle
import random
import sys
import time

import albumentations as A
import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from torch.utils.data import Dataset

_cache: "collections.OrderedDict[str, rasterio.io.DatasetReader]" = collections.OrderedDict()
_CACHE_MAX = 64  # 13 Landsat + 13 pseudo + 1 label per cell; never thrash


def _open(path):
    if path in _cache:
        _cache.move_to_end(path)
        return _cache[path]
    if len(_cache) >= _CACHE_MAX:
        _, old = _cache.popitem(last=False)
        try:
            old.close()
        except Exception:
            pass
    src = rasterio.open(path)
    _cache[path] = src
    return src


def read_window(path, window, indexes=None, max_retries=3, backoff=0.5):
    """Window read with LazyPatchDataset._read_window_with_retry's retry rule
    (fresh handle after a transient RasterioIOError under heavy DDP load)."""
    last = None
    for attempt in range(max_retries):
        try:
            return _open(path).read(indexes=indexes, window=window)
        except rasterio.errors.RasterioIOError as e:
            last = e
            print(f"[ts_dataset] read failure {path} {window} ({attempt + 1}/{max_retries}): {e}",
                  file=sys.stderr, flush=True)
            stale = _cache.pop(path, None)
            if stale is not None:
                try:
                    stale.close()
                except Exception:
                    pass
            time.sleep(backoff * (attempt + 1))
    raise last


class TimeSeriesPatchDataset(Dataset):
    def __init__(self, d, coord_path, mode="train", batch_size=1, ref_dirs=None):
        """ref_dirs: optional {name: dir of chm_<y>.tif on the 5 m grid}; each
        adds 'ref_<name>' (B, T, H, W), metres, NaN kept (evaluation references)."""
        assert mode in ("train", "eval")
        self.d = d
        self.mode = mode
        self.batch_size = batch_size if mode == "train" else 1
        with open(coord_path, "rb") as f:
            self.coords = pickle.load(f)
        self.years = [int(y) for y in d.years]
        self.T = len(self.years)
        self.anchor_idx = self.years.index(int(d.anchor_year))
        self.k = int(d.out_per_ls)
        self.bands = [int(b) for b in d.selected_bands]
        with open(d.input_stats_file) as f:
            stats = json.load(f)[str(d.stats_year)]
        self.p1 = np.array([stats["p1"][b] for b in self.bands], np.float32)
        self.p99 = np.array([stats["p99"][b] for b in self.bands], np.float32)
        self.scale_to_neg1_1 = bool(d.scale_input_to_neg1_1)
        self.ls_paths = [os.path.join(d.landsat_dir, f"landsat_{y}_{d.cell}_p50.tif") for y in self.years]
        self.load_pseudo = bool(d.get("load_pseudo", True))
        self.pseudo_paths = [os.path.join(d.pseudo_dir, f"chm_{y}.tif") for y in self.years]
        self.chm_path = d.chm_path
        self.ref_paths = {k: [os.path.join(v, f"chm_{y}.tif") for y in self.years] for k, v in (ref_dirs or {}).items()}
        augment = d.get("augment", "per_year")
        assert augment in ("per_year", "none"), augment
        self.aug = (A.Compose([A.RandomBrightnessContrast(p=0.5), A.RandomGamma(p=0.5)])
                    if mode == "train" and augment == "per_year" else None)
        self.patches_by_size = collections.defaultdict(list)
        for c in self.coords:
            self.patches_by_size[c["output_patch_height"]].append(c)
        self.sizes = sorted(self.patches_by_size)

    def __len__(self):
        return len(self.coords) // self.batch_size if self.mode == "train" else len(self.coords)

    def _batch_coords(self, idx):
        if self.mode == "eval":
            return [self.coords[idx]]
        if isinstance(idx, (tuple, list)):  # from SizeSyncedSampler: explicit patch indices of one size
            size, members = idx
            return [self.patches_by_size[size][j] for j in members]
        patches = self.patches_by_size[random.choice(self.sizes)]
        start = (idx * self.batch_size) % len(patches)
        out = patches[start:start + self.batch_size]
        if len(out) < self.batch_size:
            out = out + patches[:self.batch_size - len(out)]
        return out

    def _preprocess(self, raw):
        """(C, h, w) raw uint16 -> (C, h, w) float32, ub12's input pipeline."""
        x = raw.transpose(1, 2, 0).astype(np.float32)
        x = np.clip((x - self.p1) / (self.p99 - self.p1 + 1e-8), 0, 1)  # MinMaxScale
        if self.aug is not None:
            x = self.aug(image=x)["image"]
        if self.scale_to_neg1_1:
            x = x * 2.0 - 1.0
        return x.astype(np.float32).transpose(2, 0, 1)

    def load_patch(self, c):
        k = self.k
        win_in = Window(c["input_crop_x"], c["input_crop_y"], c["input_patch_width"], c["input_patch_height"])
        win_out = Window(c["output_crop_x"], c["output_crop_y"], c["output_patch_width"], c["output_patch_height"])
        imgs, ls_valid, pseudo = [], [], []
        for t in range(self.T):
            raw = read_window(self.ls_paths[t], win_in, indexes=[b + 1 for b in self.bands])
            ls_valid.append((raw > 0).all(0))
            imgs.append(self._preprocess(raw))
            if self.load_pseudo:
                pseudo.append(read_window(self.pseudo_paths[t], win_out, indexes=1))
            else:
                pseudo.append(np.full((int(win_out.height), int(win_out.width)), np.nan, np.float32))
        chm = read_window(self.chm_path, win_out, indexes=1)
        ls_valid = np.stack(ls_valid)
        pseudo = np.stack(pseudo).astype(np.float32)
        ls_valid_out = ls_valid.repeat(k, 1).repeat(k, 2)
        pseudo_valid = np.isfinite(pseudo) & ls_valid_out
        chm_valid = np.isfinite(chm)
        image = torch.from_numpy(np.stack(imgs))
        image = torch.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        if self.scale_to_neg1_1:
            image = image.clamp(-1.0, 1.0)
        refs = {f"ref_{k}": torch.from_numpy(np.stack([read_window(p, win_out, indexes=1) for p in paths])
                                             .astype(np.float32)) for k, paths in self.ref_paths.items()}
        return {
            **refs,
            "image": image,
            "ls_valid": torch.from_numpy(ls_valid),
            "year_valid": torch.from_numpy(ls_valid.reshape(self.T, -1).any(1)),
            "chm": torch.from_numpy(np.nan_to_num(chm, nan=0.0, posinf=0.0, neginf=0.0)).clamp(0.0, 50.0)[None],
            "chm_valid": torch.from_numpy(chm_valid)[None],
            "pseudo": torch.from_numpy(np.nan_to_num(pseudo, nan=0.0, posinf=0.0, neginf=0.0)),
            "pseudo_valid": torch.from_numpy(pseudo_valid),
        }

    def __getitem__(self, idx):
        items = [self.load_patch(c) for c in self._batch_coords(idx)]
        return {key: torch.stack([it[key] for it in items]) for key in items[0]}


class SizeSyncedSampler(torch.utils.data.Sampler):
    """Training sampler for TimeSeriesPatchDataset under DDP: at every position
    of the epoch all ranks get a batch of the SAME patch size, so no rank waits
    for another rank's 360 px batch at the gradient all-reduce (with
    independent sizes nearly every step had one, ~18.5 s/step instead of ~11 s
    on 8 GPUs, smoke job 24004934).

    Same distribution as the dataset's own sampling (each batch's size uniform
    over the patch sizes, batch_size patches of that size), drawn from a
    generator seeded by (seed, epoch) and identical on every rank: per epoch
    and size the patches are shuffled; each group of world_size consecutive
    positions gets one random size, and its world_size batches are dealt to the
    ranks in order. Yields (size, [patch indices within that size]) per item.
    Epoch length per rank = len(dataset) // world_size items."""

    def __init__(self, dataset, num_replicas=1, rank=0, seed=0):
        self.ds, self.world, self.rank, self.seed = dataset, num_replicas, rank, seed
        self.epoch = 0
        self.n_local = max(1, len(dataset) // num_replicas)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.n_local

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + 1000003 * self.epoch)
        bs, sizes = self.ds.batch_size, self.ds.sizes
        perm = {s: torch.randperm(len(self.ds.patches_by_size[s]), generator=g).tolist() for s in sizes}
        ptr = {s: 0 for s in sizes}
        for _ in range(self.n_local):
            s = sizes[int(torch.randint(len(sizes), (1,), generator=g))]
            n = len(perm[s])
            for r in range(self.world):
                members = [perm[s][(ptr[s] + i) % n] for i in range(bs)]
                ptr[s] += bs
                if r == self.rank:
                    yield (s, members)
