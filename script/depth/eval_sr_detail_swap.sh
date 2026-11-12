#!/bin/bash
#SBATCH --job-name=eval_sr_detail_swap
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --mem=256G
#SBATCH --time=0-01:30:00
#SBATCH --account=project_465002934
#SBATCH --output=eval_sr_detail_swap_%j.out
#SBATCH --error=eval_sr_detail_swap_%j.err

# Detail-swap test: does an SR output carry location-specific height information?
# SwinIR, and a PS low-pass oracle)? See script/depth/eval_sr_detail_swap.py.
#   sbatch script/depth/eval_sr_detail_swap.sh
# Smoke test:
#   sbatch --time=00:30:00 --export=ALL,EXTRA="--limit 32 --n_fit 32 --out_dir $(pwd)/_smoke_sr_vs_ps" \
#     script/depth/eval_sr_detail_swap.sh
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
OVERLAY=/flash/project_465002934/env/py_overlay_tf517
SCRIPT=/users/mazhanyu/Projects/Marigold/script/depth/eval_sr_detail_swap.py
export BIND SIF SCRIPT OVERLAY EXTRA

srun bash -c '
  ulimit -c 0
  singularity exec $BIND --env PYTHONPATH=$OVERLAY $SIF python -u $SCRIPT $EXTRA
'
