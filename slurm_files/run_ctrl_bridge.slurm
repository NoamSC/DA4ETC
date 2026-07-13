#!/bin/bash
#SBATCH --job-name=ctrl_bridge
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=10:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-2
# Schedule-x-machinery bridge cells (decompose the flat-vs-targeted result):
#   task 0 = CELL C "targeted + continual-CE": detv5 flag-driven purchases feeding
#            the OWAD-port continual CE update; sel seeds 42 then 7 (fast, ~10 min).
#   task 1 = CELL D "flat + bank-refit" sel_seed 42: 900 random flows/week (cell A's
#            exact buy) feeding MEDIC's detv5 multinomial bank-refit head.
#   task 2 = CELL D sel_seed 7.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_ctrlbridge_task${SLURM_ARRAY_TASK_ID}_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

case "$SLURM_ARRAY_TASK_ID" in
  0)
    echo "=== CELL C targeted+continual-CE sel_seed=42 ==="
    $PY scripts/baselines/targeted_continual_ctrl.py --sel_seed 42
    echo "=== CELL C targeted+continual-CE sel_seed=7 ==="
    $PY scripts/baselines/targeted_continual_ctrl.py --sel_seed 7
    ;;
  1)
    echo "=== CELL D flat+bank-refit sel_seed=42 ==="
    $PY scripts/baselines/flat_bankrefit_ctrl.py --sel_seed 42
    ;;
  2)
    echo "=== CELL D flat+bank-refit sel_seed=7 ==="
    $PY scripts/baselines/flat_bankrefit_ctrl.py --sel_seed 7
    ;;
esac
echo "=== exit $? ==="
