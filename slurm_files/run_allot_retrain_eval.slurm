#!/bin/bash
#SBATCH --job-name=allot_rt_eval
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=20:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-3

# Evaluate the retrain models for the maintenance figure (APPROVED SPARSE design).
#   task 0 -> early_eq   sparse pairs (train w-1 -> deploy w, every 4th window)
#   task 1 -> quarter_eq sparse pairs (same models, eval windows > 13)
#   task 2 -> early_eq   fixed mid-timeline retrain (window 26, fwd)
#   task 3 -> quarter_eq fixed mid-timeline retrain (window 32, fwd)
# Submit with --dependency=afterany:<train array job id>.
# Skip-existing per window + atomic writes; missing models are skipped with a
# message (rerun later; requeue-safe).

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

EARLY_PAIRS="1:2,5:6,9:10,13:14,17:18,25:26,29:30,33:34,37:38,41:42,45:46,49:50"
QUARTER_PAIRS="13:14,17:18,25:26,29:30,33:34,37:38,41:42,45:46,49:50"

TS=$(date +%Y%m%d_%H%M%S)
OUT="logs/${TS}_allot_rt_eval_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"
exec 2>>"${OUT%.out}.err"

case $SLURM_ARRAY_TASK_ID in
  0) echo "=== sparse pairs eval: early_eq ==="
     $PY scripts/inference/run_allot_retrain_eval.py --panel early_eq --mode pairs --pairs "$EARLY_PAIRS" ;;
  1) echo "=== sparse pairs eval: quarter_eq ==="
     $PY scripts/inference/run_allot_retrain_eval.py --panel quarter_eq --mode pairs --pairs "$QUARTER_PAIRS" ;;
  2) echo "=== mid-timeline eval: early_eq (window 26) ==="
     $PY scripts/inference/run_allot_retrain_eval.py --panel early_eq --mode fixed --fixed-window 26 ;;
  3) echo "=== mid-timeline eval: quarter_eq (window 32) ==="
     $PY scripts/inference/run_allot_retrain_eval.py --panel quarter_eq --mode fixed --fixed-window 32 ;;
esac
STATUS=$?
echo "=== exit $STATUS ==="
exit $STATUS
