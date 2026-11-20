#!/bin/bash
#SBATCH --job-name=tiles_ts
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --mem=480G
#SBATCH --time=0-03:00:00
#SBATCH --account=project_465002934
#SBATCH --output=tiles_ts_%j.out
#SBATCH --error=tiles_ts_%j.err

# Per-tile, per-year CHM from the Landsat time series; see
# script/depth/infer_tiles_timeseries.py. Defaults: run
# baseline_chmv2-lumi-nd2-up8-h120-ub12, tiles of subset_LS_13_61, Landsat
# cell 13,61, out_dir /flash/project_465002934/Marigold_output/_tiles_LS_13_61_<run>.
#   sbatch script/depth/infer_tiles_timeseries.sh
# Extra arguments for both stages via EXTRA, e.g. a smoke test:
#   sbatch -p dev-g --time=00:45:00 \
#     --export=ALL,EXTRA="--max_tiles 40 --out_dir $(pwd)/_smoke_tiles" \
#     script/depth/infer_tiles_timeseries.sh
# --export splits on commas, so arguments containing one (e.g. --cell 2,54)
# must come from the environment instead:
#   EXTRA="--cell 2,54 ..." sbatch script/depth/infer_tiles_timeseries.sh
# Both stages resume: finished partials / years are skipped.
EXTRA=${EXTRA:-}

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export GDAL_CACHEMAX=512

BIND="--bind /var/spool/slurmd,/opt/cray,/usr/lib64/libcxi.so.1,/usr/lib64/libjansson.so.4 \
      --bind /scratch/project_465002934:/scratch/project_465002934 \
      --bind /flash/project_465002934:/flash/project_465002934"
SIF=/flash/project_465002934/env/marigold_env.sif
OVERLAY=/flash/project_465002934/env/py_overlay_tf517   # transformers 5.17 (CHMv2)
SCRIPT=/users/mazhanyu/Projects/Marigold/script/depth/infer_tiles_timeseries.py
export BIND SIF SCRIPT OVERLAY EXTRA

# Step 1: every GPU predicts its contiguous share of the (year, window) list.
srun bash -c '
  ulimit -c 0
  singularity exec $BIND --env PYTHONPATH=$OVERLAY $SIF python -u $SCRIPT --stage infer $EXTRA
' || exit 1

# Step 2: one task per year assembles the mosaic and cuts the tiles (CPU only).
srun --ntasks=5 bash -c '
  ulimit -c 0
  singularity exec $BIND --env PYTHONPATH=$OVERLAY $SIF python -u $SCRIPT --stage merge $EXTRA
'
