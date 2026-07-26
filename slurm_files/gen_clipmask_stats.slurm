#!/bin/bash
#SBATCH --job-name=gen_clipmask
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=01:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8

# Regenerate the upstream-parity clip+mask normalization stats (fit on all weeks,
# 1% sample -- matches legacy normalization_stats.npz). Writes to repo root.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_gen_clipmask_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_gen_clipmask_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

$PYTHON scripts/data_prep/compute_normalization_stats_clipmask.py \
    --dataset-root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --sample-frac 0.01 \
    --output /home/anatbr/dataset/CESNET-TLS-Year22_v2/normalization_stats_clipmask.npz

echo "Completed clipmask stats generation"
