#!/bin/bash
#SBATCH --job-name=make_dataset_nd2
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-08:00:00
#SBATCH --account=project_465002934
#SBATCH --output=make_dataset_%j.out
#SBATCH --error=make_dataset_%j.err

# Build the leak-free spatial split for a config, same recipe as the nd split:
#   1. make_patch_pool.py   -> dataset.pool_coord_path (random crops, height quota)
#   2. make_spatial_split.py -> <split name>_{train,val,test}.pkl + .json
# e.g. sbatch --export=ALL,CONFIG=config/baseline_chmv2-lumi-nd2-up8-h120-ub12.yaml script/depth/make_dataset_nd2.sh
set -euo pipefail

CONFIG=${CONFIG:-config/baseline_chmv2-lumi-nd2-up8-h120-ub12.yaml}
SPLIT_NAME=${SPLIT_NAME:-split_spatial_v2}
SIF=/flash/project_465002934/env/marigold_env.sif
BIND="--bind /flash/project_465002934:/flash/project_465002934"

# One pool worker per tile (6), each re-reading random windows of one ~2.8 GB
# (uncompressed) CHM tile hundreds of thousands of times: a block cache large
# enough to hold the whole tile turns most reads into memory hits.
# 4096 MB x 6 workers = 24 GB, inside --mem.
export GDAL_CACHEMAX=4096

singularity exec $BIND $SIF python -u script/depth/make_patch_pool.py --config "$CONFIG"
singularity exec $BIND $SIF python -u script/depth/make_spatial_split.py --config "$CONFIG" --name "$SPLIT_NAME"
