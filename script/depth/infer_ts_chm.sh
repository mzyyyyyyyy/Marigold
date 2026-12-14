#!/bin/bash
#SBATCH --job-name=infer_ts
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --mem=480G
#SBATCH --time=0-03:00:00
#SBATCH --account=project_465002934
#SBATCH --output=infer_ts_%j.out
#SBATCH --error=infer_ts_%j.err

# Whole-scene inference of a time-series CHM run (script/depth/infer_ts_chm.py):
# 13 yearly 5 m maps <OUT_DIR>/chm_<year>.tif. Ranks are independent (no NCCL).
#   CELL=7,54 LANDSAT_DIR=/flash/project_465002934/data/Landsat/time_test/7,54 sbatch script/depth/infer_ts_chm.sh
# (CELL / LANDSAT_DIR from the environment: sbatch --export splits on commas.)
# Cells with missing years: EXTRA=--fill_missing (see infer_ts_chm.py); one map per Landsat file.
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GDAL_CACHEMAX=512
CELL=${CELL:?set CELL, e.g. 7,54}
LANDSAT_DIR=${LANDSAT_DIR:?set LANDSAT_DIR}
RUN=${RUN:-ts_chm-7-55-l1}
CKPT=${CKPT:-best.pth}
OUT_DIR=${OUT_DIR:-/flash/project_465002934/Marigold_output/_ts_${CELL/,/-}_${RUN}}
BIND="--bind /flash/project_465002934:/flash/project_465002934"
SIF=/flash/project_465002934/env/marigold_env.sif
OVERLAY=/flash/project_465002934/env/py_overlay_tf517
ARGS="--run_dir /flash/project_465002934/Marigold_output/$RUN --ckpt $CKPT --landsat_dir $LANDSAT_DIR --cell=$CELL --out_dir $OUT_DIR ${EXTRA:-}"
export BIND SIF OVERLAY ARGS

srun bash -c 'ulimit -c 0; singularity exec $BIND --env PYTHONPATH=$OVERLAY $SIF python -u script/depth/infer_ts_chm.py --stage infer $ARGS' || exit 1
srun --ntasks=8 bash -c 'ulimit -c 0; singularity exec $BIND --env PYTHONPATH=$OVERLAY $SIF python -u script/depth/infer_ts_chm.py --stage merge $ARGS' || exit 1
n=$(ls "$OUT_DIR"/chm_*.tif 2>/dev/null | wc -l)
n_in=$(ls "$LANDSAT_DIR"/landsat_*_"$CELL"_p50.jp2 2>/dev/null | wc -l)
if [ "$n" -eq "$n_in" ] && [ "$n" -gt 0 ]; then rm -rf "$OUT_DIR/.partial"; echo "=== done: $n maps in $OUT_DIR ==="; else echo "=== only $n maps, partials kept ==="; exit 1; fi
