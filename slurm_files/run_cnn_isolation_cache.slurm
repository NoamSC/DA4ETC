#!/bin/bash
#SBATCH --job-name=cnn_iso_cache
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-1

# Build the isolation monitor caches (isolation_scores_cache.npz: R_corr / F1_true /
# Ntrue / f1_ref ...) for the CNN backbone, from the existing frozen CNN inference.
# Task 0 -> week-16 regime (figs/isolation_w16_cnn), task 1 -> week-1 (figs/isolation_cnn).
# Mirrors the multimodal no-suffix builds (all weeks; the maintenance figure and the
# repair scripts filter forward weeks themselves). CPU-only -> cpu-killable, NO gres.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

REFS=(16 1)
SRCS=(16 01)
OUTS=(figs/isolation_w16_cnn figs/isolation_cnn)
REF=${REFS[$SLURM_ARRAY_TASK_ID]}
SRC=${SRCS[$SLURM_ARRAY_TASK_ID]}
OUT=${OUTS[$SLURM_ARRAY_TASK_ID]}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_cnn_iso_cache_w${SRC}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_cnn_iso_cache_w${SRC}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== CNN isolation cache: reference week ${REF} -> ${OUT} ==="
$PYTHON -u scripts/analysis/precision_isolation_ablation.py \
    --inference_dir "results/inference/cesnet-tls-year22/cnn/train_week_${SRC}" \
    --reference_week "$REF" \
    --checkpoint "exps/cesnet_cnn/WEEK-2022-${SRC}/weights/best_model.pth" \
    --output_dir "$OUT"
STATUS=$?
echo "=== exit ${STATUS}; cache -> ${OUT}/isolation_scores_cache.npz ==="
exit $STATUS
