#!/bin/bash
#SBATCH --job-name=ctrl_hybrid
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=10:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-1
# Hybrid purchase schedule "flags-first, spill flat" through the cell-D
# bank-refit machinery (scripts/baselines/hybrid_flags_spill_ctrl.py):
#   task 0 = sel_seed 42, task 1 = sel_seed 7.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_ctrlhybrid_task${SLURM_ARRAY_TASK_ID}_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

case "$SLURM_ARRAY_TASK_ID" in
  0)
    echo "=== HYBRID flags-first/spill-flat sel_seed=42 ==="
    $PY scripts/baselines/hybrid_flags_spill_ctrl.py --sel_seed 42
    ;;
  1)
    echo "=== HYBRID flags-first/spill-flat sel_seed=7 ==="
    $PY scripts/baselines/hybrid_flags_spill_ctrl.py --sel_seed 7
    ;;
esac
echo "=== exit $? ==="
