#!/bin/bash
#SBATCH --job-name=make_dataset_time
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-04:00:00
#SBATCH --account=project_465002934
#SBATCH --output=make_dataset_time_%j.out
#SBATCH --error=make_dataset_time_%j.err

# Time-series CHM dataset for one cell (script/depth/make_dataset_time.py).
# Full build = two CPU runs of this script around one GPU teacher job:
#
#   1. rasters + split (CPU):
#        sbatch script/depth/make_dataset_time.sh            # STAGES="landsat chm pool split"
#   2. ub12 whole-scene inference of all 13 years (GPU, 1 node), independent of 1:
#        EXTRA="--whole_scene --cell 7,55 --landsat_dir /flash/project_465002934/data/Landsat/time_trainer/7,55 \
#               --out_dir /flash/project_465002934/Marigold_output/_ts_7-55_teacher_baseline_chmv2-lumi-nd2-up8-h120-ub12" \
#          sbatch script/depth/infer_tiles_timeseries.sh
#      (EXTRA must come from the environment: --export splits on the comma in 7,55)
#   3. pseudo-labels on the 5 m grid (CPU), after 2:
#        STAGES=pseudo sbatch --dependency=afterok:<job 2> script/depth/make_dataset_time.sh
set -euo pipefail

CONFIG=${CONFIG:-config/ts_chm-7-55.yaml}
STAGES=${STAGES:-landsat chm pool split}
FORCE=${FORCE:-}   # set FORCE=--force to overwrite existing outputs
SIF=/flash/project_465002934/env/marigold_env.sif
BIND="--bind /flash/project_465002934:/flash/project_465002934"
export GDAL_CACHEMAX=4096

singularity exec $BIND $SIF python -u script/depth/make_dataset_time.py --config "$CONFIG" --stages $STAGES $FORCE
