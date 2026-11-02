#!/bin/bash
#SBATCH --job-name=w16_h200
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=1-00:00:00
#SBATCH --partition=gpu-h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=6

# FAST + STABLE week-16 train: gpu-h200 (non-preemptible, no restart churn) + fast GPU
# + num_workers=2 (CONFIRMED to avoid the shm crash, unlike 8). Should finish ~4-5h,
# beating nw0 683018's remaining ~9h. Writes to cesnet_mm_repro_w16_nw2 exp dir.
# nw0 (683018) keeps running on killable as the reliable fallback until this wins.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_w16_h200_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_w16_h200_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export TMPDIR="/dev/shm/${USER}_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
ulimit -n 1048576 2>/dev/null || true

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export CESNET_LR_SCHED=cosine
echo "w16 H200 fast: clipmask+cosine, batch64, frac0.1, 100ep, num_workers=2 | node=$(hostname) | TMPDIR=$TMPDIR"

set -e

$PYTHON scripts/train/train_per_week_cesnet.py \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --week 16 \
    --multimodal \
    --mlp_shared_size 600 \
    --batch_size 64 \
    --train_data_frac 1.0 \
    --train_per_epoch_data_frac 0.1 \
    --val_data_frac 0.1 \
    --num_epochs 100 \
    --learning_rate 0.003 \
    --num_workers 2 \
    --seed 42 \
    --exp_name "cesnet_mm_repro_w16_nw2/{}" \
    --override

test -f exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16/weights/best_model.pth
echo "Completed w16 H200 fast"
