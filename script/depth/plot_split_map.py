"""
Map of the spatial train/val/test split (split_spatial_v1): a Europe overview with
the six tiles, and one panel per tile with its 3000 px blocks coloured by split over
the GT canopy height (decimated). Block assignment from <split>.json.

  python script/depth/plot_split_map.py --countries <ne_50m_admin_0_countries.geojson>
"""

import argparse
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Patch, Rectangle
from shapely.geometry import Point, shape

SPLIT_DIR = "/flash/project_465002934/dataset/CHM_EUR_marigold/train_patch_coord_marigold"
COLORS = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}  # dataviz reference palette, slots 1-3
INK, MUTED = "#2b2a27", "#6f6e69"


def country_shapes(path):
    with open(path) as f:
        feats = json.load(f)["features"]
    return [(ft["properties"].get("NAME", ""), shape(ft["geometry"])) for ft in feats]


def draw_geom(ax, geom, **kw):
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    for p in polys:
        x, y = p.exterior.xy
        ax.fill(x, y, **kw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split_spatial_v1")
    ap.add_argument("--countries", required=True)
    ap.add_argument("--out", default="/flash/project_465002934/Marigold_output/_dataset_map/split_map.png")
    ap.add_argument("--decim", type=int, default=600, help="background raster size per tile (px)")
    args = ap.parse_args()

    with open(os.path.join(SPLIT_DIR, args.split + ".json")) as f:
        info = json.load(f)
    bs = info["block_size"]
    coords = {s: pickle.load(open(os.path.join(SPLIT_DIR, f"{args.split}_{s}.pkl"), "rb")) for s in COLORS}
    tile_path = {}
    for s in COLORS:
        for c in coords[s]:
            tile_path.setdefault(c["tile_id"], c["output_path"])
    tiles = sorted(tile_path, key=lambda t: tuple(int(v) for v in t.split(",")))
    countries = country_shapes(args.countries)

    meta = {}
    for t in tiles:
        with rasterio.open(tile_path[t]) as src:
            b, tf = src.bounds, src.transform
            img = src.read(1, out_shape=(args.decim, args.decim), resampling=rasterio.enums.Resampling.average)
        centre = Point((b.left + b.right) / 2, (b.bottom + b.top) / 2)
        name = next((n for n, g in countries if g.contains(centre)), "")
        meta[t] = dict(bounds=b, tf=tf, img=img, country=name)
        print(t, name, [round(v, 3) for v in b])

    fig = plt.figure(figsize=(16, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.35, 1, 1, 1])
    ax0 = fig.add_subplot(gs[:, 0])
    lons = [v for t in tiles for v in (meta[t]["bounds"].left, meta[t]["bounds"].right)]
    lats = [v for t in tiles for v in (meta[t]["bounds"].bottom, meta[t]["bounds"].top)]
    x0, x1, y0, y1 = min(lons) - 6, max(lons) + 6, min(lats) - 5, max(lats) + 5
    for _, g in countries:
        if g.intersects(shape({"type": "Polygon", "coordinates": [[(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]]})):
            draw_geom(ax0, g, facecolor="#ecebe7", edgecolor="#b9b7b0", linewidth=0.6)
    for t in tiles:
        b = meta[t]["bounds"]
        ax0.add_patch(Rectangle((b.left, b.bottom), b.right - b.left, b.top - b.bottom, facecolor=INK, edgecolor=INK))
        ax0.annotate(f"{t}\n{meta[t]['country']}", ((b.left + b.right) / 2, b.top), xytext=(0, 4),
                     textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax0.set_xlim(x0, x1)
    ax0.set_ylim(y0, y1)
    ax0.set_aspect(1 / np.cos(np.radians((y0 + y1) / 2)))
    ax0.set_title("Six tiles (each about 0.9° × 0.9°)", fontsize=11, color=INK)
    ax0.set_xlabel("longitude (°E)", color=MUTED)
    ax0.set_ylabel("latitude (°N)", color=MUTED)

    for i, t in enumerate(tiles):
        ax = fig.add_subplot(gs[i // 3, 1 + i % 3])
        m, b, tf = meta[t], meta[t]["bounds"], meta[t]["tf"]
        ax.imshow(m["img"], cmap="Greys", vmin=0, vmax=30, extent=(b.left, b.right, b.bottom, b.top),
                  interpolation="nearest")
        for s, blocks in info["blocks"][t].items():
            for by, bx in blocks:
                lx, ty = tf * (bx * bs, by * bs)
                rx, byy = tf * ((bx + 1) * bs, (by + 1) * bs)
                ax.add_patch(Rectangle((lx, byy), rx - lx, ty - byy, facecolor=COLORS[s], alpha=0.45,
                                       edgecolor="white", linewidth=0.8))
        n = {s: info["n_patches_by_tile"][s][t] for s in COLORS}
        ax.set_title(f"{t} ({m['country']})\ntrain {n['train']}, val {n['val']}, test {n['test']} patches",
                     fontsize=9.5, color=INK)
        ax.set_aspect(1 / np.cos(np.radians((b.bottom + b.top) / 2)))
        ax.tick_params(labelsize=7, colors=MUTED)
    fig.legend(handles=[Patch(facecolor=c, alpha=0.6, label=f"{s} blocks ({info['n_blocks'][s]})") for s, c in COLORS.items()]
               + [Patch(facecolor="#555555", label="background: GT canopy height (dark = tall)")],
               loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.6, -0.03))
    fig.suptitle(f"Spatial split {args.split}: blocks of {bs} px (~11 km N–S) assigned per tile to "
                 f"train/val/test ({info['train_split']:.0%}/{info['val_split']:.0%}/"
                 f"{1 - info['train_split'] - info['val_split']:.0%}); {info['margin']} px gap inside every block edge",
                 fontsize=11, color=INK)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print("saved", args.out)
