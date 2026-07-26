#!/bin/bash
#SBATCH --job-name=repro_w16
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8

# Production week-16 source model for figure reproduction. Arm-A recipe:
# clip+mask normalization (upstream parity) + cosine LR schedule. Week-16 is the
# source for 9 of the 12 paper figures, so this is the priority model.
# Runs on H200 (fresh node); prior attempt (682860) crashed on n-802 with a
# torch_shm_manager socket error -> give DataLoader workers a writable tmpfs TMPDIR.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_repro_w16_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_repro_w16_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

# Writable per-job tmpdir on node-local tmpfs for torch_shm_manager sockets.
export TMPDIR="/dev/shm/${USER}_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export CESNET_LR_SCHED=cosine
echo "repro w16: clipmask + cosine, batch 64, frac 0.1, 100ep | TMPDIR=$TMPDIR | node=$(hostname)"

set -e  # crash -> non-zero exit -> SLURM FAILED (so afterok inference won't fire on a phantom success)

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
    --num_workers 0 \
    --seed 42 \
    --exp_name "cesnet_mm_repro_w16/{}" \
    --override

# Guard: only declare success if the best model actually exists.
test -f exps/cesnet_mm_repro_w16/WEEK-2022-16/weights/best_model.pth
echo "Completed repro w16"
