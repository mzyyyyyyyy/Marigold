#!/bin/bash
#SBATCH --job-name=summary_test
#SBATCH --partition=standard-g
#SBATCH --nodes=4
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --mem=256G
#SBATCH --time=0-03:00:00
#SBATCH --account=project_465002934
#SBATCH --output=summary_test_%j.out
#SBATCH --error=summary_test_%j.err

# Full-test-set metrics, GeoTIFFs and PNGs of the key models; see
# script/depth/eval_summary_test.py. Finished patches are skipped on a rerun.
#   sbatch script/depth/eval_summary_test.sh
# Smoke test (same script, one dev-g node, a few patches):
#   sbatch -p dev-g --nodes=1 --time=00:45:00 \
#     --export=ALL,EXTRA="--limit 16 --out_dir $(pwd)/_smoke_summary_test" \
#     script/depth/eval_summary_test.sh
EXTRA=${EXTRA:-}

export MASTER_ADDR=$(scontrol show hostname "$SLURM_NODELIST" | head -n1)
export MASTER_PORT=29500
export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3
export NCCL_NET_GDR_LEVEL=3
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export GDAL_CACHEMAX=512

BIND="--bind /var/spool/slurmd,/opt/cray,/usr/lib64/libcxi.so.1,/usr/lib64/libjansson.so.4 \
      --bind /scratch/project_465002934:/scratch/project_465002934 \
      --bind /flash/project_465002934:/flash/project_465002934"
SIF=/flash/project_465002934/env/marigold_env.sif
OVERLAY=/flash/project_465002934/env/py_overlay_tf517   # transformers 5.17 (CHMv2)
SCRIPT=${SCRIPT:-/users/mazhanyu/Projects/Marigold/script/depth/eval_summary_test.py}
export BIND SIF SCRIPT OVERLAY EXTRA

srun bash -c '
  ulimit -c 0
  singularity exec $BIND --env PYTHONPATH=$OVERLAY $SIF python -u $SCRIPT $EXTRA
'
