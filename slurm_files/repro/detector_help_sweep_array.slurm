#!/bin/bash
#SBATCH --job-name=re_dethelp_arr
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=06:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=6
#SBATCH --array=0-23

# PARALLEL (tau x K) detector-help sweep: 24 independent cells, one per array task.
# Port of the sequential scripts/scratch/detector_help_sweep_repro.py. Each task
# computes ONE cell (narrow_fq / uniform_const_fq / uniform_matched_fq + detector-
# value decomposition) and writes results/critics_repro/detector_help_sweep/cell_<id>.json.
# CPU-only (cpu-killable, NO --gres). n_jobs matched to --cpus-per-task so 24
# concurrent tasks don't oversubscribe nodes.
# Writes ONLY under results/critics_repro/ (constraint-safe).
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro/detector_help_sweep figs_repro
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_dethelp_arr_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_dethelp_arr_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"
set -e

export CESNET_NORM_STATS=normalization_stats_clipmask.npz   # convention only
export REPAIR_INF_DIR="$PWD/results/inference/cesnet_mm_repro_w16_vanilla"
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs_repro/isolation_scores_cache.npz"
export MEDIC_EST_CACHE="$PWD/figs_repro/estimator_variants_cache.npz"

echo "=== detector-help cell ${SLURM_ARRAY_TASK_ID}/23 (tau x K) wk16 backbone | node=$(hostname) ==="
$PYTHON scripts/scratch/detector_help_sweep_cell_repro.py \
    --cell "$SLURM_ARRAY_TASK_ID" --n_jobs 6
echo "=== done cell ${SLURM_ARRAY_TASK_ID}: results/critics_repro/detector_help_sweep/cell_${SLURM_ARRAY_TASK_ID}.json ==="
