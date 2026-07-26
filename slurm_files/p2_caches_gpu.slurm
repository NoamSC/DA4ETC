#!/bin/bash
#SBATCH --job-name=p2_iso
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=02:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

# P2 GPU cache: isolation scores (loads the NEW wk16 checkpoint for per-class
# feature importance). Reads new inference dir, reference week 16, writes cache
# + fig into figs_repro so the original figs/ caches are untouched.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs figs_repro

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_p2_iso_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_p2_iso_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export TMPDIR="/dev/shm/${USER}_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
echo "P2 isolation cache (wk16 repro) | node=$(hostname)"
set -e

$PYTHON scripts/analysis/precision_isolation_ablation.py \
    --inference_dir results/inference/cesnet_mm_repro_w16_vanilla \
    --checkpoint exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16/weights/best_model.pth \
    --reference_week 16 \
    --output_dir figs_repro

echo "Completed P2 isolation cache"
