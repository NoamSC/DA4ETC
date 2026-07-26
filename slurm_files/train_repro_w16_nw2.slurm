#!/bin/bash
#SBATCH --job-name=repro_w16nw2
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4

# PARALLEL speed experiment: same arm-A recipe as 683018 but num_workers=2 (vs 0),
# to test whether a small worker count runs faster WITHOUT re-triggering the
# torch_shm_manager crash. SEPARATE exp dir so it never collides with 683018.
# 683018 (num_workers=0) keeps running as the reliable fallback.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_repro_w16nw2_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_repro_w16nw2_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export TMPDIR="/dev/shm/${USER}_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
ulimit -n 1048576 2>/dev/null || true   # headroom for shm fds

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export CESNET_LR_SCHED=cosine
echo "repro w16 nw2: clipmask + cosine, batch 64, frac 0.1, 100ep, num_workers=2 | TMPDIR=$TMPDIR | node=$(hostname)"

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
echo "Completed repro w16 nw2"
