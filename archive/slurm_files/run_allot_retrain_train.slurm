#!/bin/bash
#SBATCH --job-name=allot_rt_train
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=10:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --array=1-50%12

# Per-window supervised retrain models for the Allot maintenance-strategies
# figure ("retrain weekly" + mid-timeline retrain curves).
# Array index = window index (1..50). Windows 21/22/36 are empty -> skipped.
# Union (116-class) label mapping; training rows capped at ~2.4M (~= the early
# source budget); config otherwise mirrors the source models (30 ep, bs 256,
# Adam lr 3e-3 wd 1e-4). Skip-existing via <out>/DONE (requeue-safe).

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

W=$SLURM_ARRAY_TASK_ID
TS=$(date +%Y%m%d_%H%M%S)
OUT="logs/${TS}_allot_rt_train_w${W}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"
exec 2>>"${OUT%.out}.err"

case $W in
  21|22|36)
    echo "window $W is empty (no inference npz) - nothing to train"; exit 0;;
esac

echo "=== retrain-window training: window $W ==="
$PY scripts/train/train_allot_window.py --window "$W" \
    --label-mapping results/allot_maintenance/retrain_models/label_mapping_union.json \
    --out-root exps/allot_retrain_windows
STATUS=$?
echo "=== exit $STATUS ==="
exit $STATUS
