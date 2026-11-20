#!/bin/bash
#SBATCH --job-name=lt_ours_vs_echosat
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --account=project_465002934
#SBATCH --output=lt_echosat_%j.out
#SBATCH --error=lt_echosat_%j.err

# After infer_tiles_timeseries.sh --whole_scene: LandTrendr-style segmentation of
# OUR yearly mosaics only (script/depth/landtrendr_chm.py), then the comparison
# with ECHOSAT's RAW maps (no temporal processing of ECHOSAT; script/depth/
# compare_echosat.py align + fig3; its fetch stage needs internet and is run
# beforehand on a login node).
#   OUT=<infer out_dir> sbatch [--dependency=afterok:<infer job>] script/depth/timeseries_lt_echosat.sh
OUT=${OUT:?set OUT to the infer_tiles_timeseries.py out_dir}
LT_EXTRA=${LT_EXTRA:-}
CMP_EXTRA=${CMP_EXTRA:-}

export GDAL_CACHEMAX=2048
BIND="--bind /var/spool/slurmd,/opt/cray,/usr/lib64/libcxi.so.1,/usr/lib64/libjansson.so.4 \
      --bind /flash/project_465002934:/flash/project_465002934"
SIF=/flash/project_465002934/env/marigold_env.sif
DIR=/users/mazhanyu/Projects/Marigold/script/depth
run() { srun singularity exec $BIND $SIF python -u "$@" || exit 1; }

run $DIR/landtrendr_chm.py --in_dir $OUT/mosaic --out_dir $OUT/landtrendr $LT_EXTRA
run $DIR/compare_echosat.py --stage align --out_dir $OUT $CMP_EXTRA
run $DIR/compare_echosat.py --stage fig3 --out_dir $OUT $CMP_EXTRA
