#!/bin/bash
#SBATCH --job-name=bma_ref_time
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --account=project_465002934
#SBATCH --output=bma_ref_time_%j.out
#SBATCH --error=bma_ref_time_%j.err

# "teacher + version B" validation reference for the time-series CHM model:
# landtrendr_bma.py on the ub12 teacher mosaics (4x Landsat grid), then the same
# exact 4->3 average as the pseudo-labels (make_dataset_time.py --stages bma).
#   sbatch script/depth/make_bma_ref_time.sh
set -euo pipefail
CONFIG=${CONFIG:-config/ts_chm-7-55.yaml}
SIF=/flash/project_465002934/env/marigold_env.sif
BIND="--bind /flash/project_465002934:/flash/project_465002934"
TEACHER=/flash/project_465002934/Marigold_output/_ts_7-55_teacher_baseline_chmv2-lumi-nd2-up8-h120-ub12
export GDAL_CACHEMAX=4096

srun singularity exec $BIND $SIF python -u script/depth/landtrendr_bma.py \
    --in_dir "$TEACHER/mosaic" --out_dir "$TEACHER/landtrendr_bma"
srun singularity exec $BIND $SIF python -u script/depth/make_dataset_time.py --config "$CONFIG" --stages bma
