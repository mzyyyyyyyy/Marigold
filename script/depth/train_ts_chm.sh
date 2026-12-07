#!/bin/bash
#SBATCH --job-name=ts_chm
#SBATCH --partition=standard-g
#SBATCH --nodes=8
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --mem=480G
#SBATCH --time=0-08:00:00
#SBATCH --account=project_465002934
#SBATCH --output=train_ts_%j.out
#SBATCH --error=train_ts_%j.err

# Time-series CHM training (script/depth/train_ts_chm.py), one srun task per GPU.
# Same LUMI setup as train_baseline_chmv2.sh (Slingshot NIC pinning, offline HF,
# GDAL cache cap, transformers 5.17 overlay, in-allocation retries + resubmits),
# with two differences that broke the smoke run 24004849 under that script:
#   - the run dir cleared before a retry is OUTPUT_DIR/RUN_NAME (--run_name),
#     not the config file name;
#   - a resubmission keeps this job's node count and time limit (the old one
#     re-read the #SBATCH defaults: 8 nodes, even for a 1-node test).
#
#   RUN_NAME=ts_chm-7-55-l1 sbatch script/depth/train_ts_chm.sh
#   RUN_NAME=ts_chm-7-55-l10 EXTRA="--set loss.drop_lambda=10" sbatch script/depth/train_ts_chm.sh
#   1-node smoke without resubmits:
#   RUN_NAME=smoke_ddp MAX_RESUBMITS=0 EXTRA="--stop_after_steps 200 ..." sbatch --nodes=1 --time=01:30:00 script/depth/train_ts_chm.sh
# EXTRA is passed through the environment (sbatch --export splits on commas).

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
SCRIPT=$(pwd)/script/depth/train_ts_chm.py
CONFIG=${CONFIG:-config/ts_chm-7-55.yaml}
RUN_NAME=${RUN_NAME:-$(basename "$CONFIG" .yaml)}
OUTPUT_DIR=/flash/project_465002934/Marigold_output
RUN_DIR="$OUTPUT_DIR/$RUN_NAME"
EXTRA=${EXTRA:-}
export BIND SIF SCRIPT CONFIG RUN_NAME OUTPUT_DIR OVERLAY EXTRA

MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}
MAX_RESUBMITS=${MAX_RESUBMITS:-2}
export RESUBMIT_COUNT=${RESUBMIT_COUNT:-0}

for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  if [ "$attempt" -gt 1 ] || [ "$RESUBMIT_COUNT" -gt 0 ]; then
    echo "=== clearing incomplete output dir from previous attempt: $RUN_DIR ==="
    rm -rf "$RUN_DIR"
  fi
  echo "=== srun attempt ${attempt}/${MAX_ATTEMPTS} (resubmit ${RESUBMIT_COUNT}/${MAX_RESUBMITS}, $(date)) ==="
  srun bash -c '
    ulimit -c 0
    singularity exec $BIND --env PYTHONPATH=$OVERLAY $SIF python -u $SCRIPT --config $CONFIG \
      --output_dir $OUTPUT_DIR --run_name $RUN_NAME $EXTRA
  '
  status=$?
  if [ "$status" -eq 0 ]; then
    echo "=== attempt ${attempt} succeeded ==="
    exit 0
  fi
  echo "=== attempt ${attempt} failed with exit code ${status} ==="
done

echo "=== all ${MAX_ATTEMPTS} in-allocation attempts failed ==="
if [ "$RESUBMIT_COUNT" -lt "$MAX_RESUBMITS" ]; then
  TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l)
  echo "=== resubmitting on ${SLURM_JOB_NUM_NODES} node(s), time ${TL} ($((RESUBMIT_COUNT + 1))/${MAX_RESUBMITS}) ==="
  RESUBMIT_COUNT=$((RESUBMIT_COUNT + 1)) sbatch --nodes="$SLURM_JOB_NUM_NODES" --time="$TL" \
    --job-name="$SLURM_JOB_NAME" "$0"
  exit 1
fi
echo "=== reached MAX_RESUBMITS (${MAX_RESUBMITS}), giving up ==="
exit "$status"
