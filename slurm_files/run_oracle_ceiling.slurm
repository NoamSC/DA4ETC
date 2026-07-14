#!/bin/bash
#SBATCH --job-name=oracle_ceiling
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=8:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-5
# Oracle-detection CEILING of targeted repair on REAL full-year CESNET-TLS W16,
# through the SAME bank-refit machinery (scripts/scratch/oracle_repair_runner.py;
# parents unmodified). CPU-only analysis -> cpu-killable, NO --gres.
#   task 0 : ARM 1  oracle_drift  (perfect which-app, MEDIC K=10, budget floats)
#   task 1 : ARM 2  oracle_budgetmatched (~900/wk over the truly-drifted apps)
#   task 2 : ARM 3  oracle_confusers (drifted+confusers, budget-matched ~900/wk)
#   task 3 : ARM 4  oracle_errors  (flow-level: label misclassified flows, <=900/wk)
#   task 4 : flat   re-anchor (0.728) on this exact machinery, sel42
#   task 5 : flat   re-anchor, sel7 (selection-noise band)
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export REPAIR_INF_DIR=results/inference_auditfix/week_16_vanilla_bs64
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_oracle_task${SLURM_ARRAY_TASK_ID}_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

DRIFT=results/detection_round2/oracle_drift_week16.npz
CONF=results/detection_round2/oracle_drift_confusers_week16.npz

case "$SLURM_ARRAY_TASK_ID" in
  0) $PY scripts/scratch/oracle_repair_runner.py --arm oracle_drift         --flags $DRIFT ;;
  1) $PY scripts/scratch/oracle_repair_runner.py --arm oracle_budgetmatched --flags $DRIFT --budget 900 ;;
  2) $PY scripts/scratch/oracle_repair_runner.py --arm oracle_confusers     --flags $CONF  --budget 900 ;;
  3) $PY scripts/scratch/oracle_repair_runner.py --arm oracle_errors        --budget 900 --sel_seed 42 ;;
  4) $PY scripts/scratch/oracle_repair_runner.py --arm flat                 --budget 900 --sel_seed 42 ;;
  5) $PY scripts/scratch/oracle_repair_runner.py --arm flat                 --budget 900 --sel_seed 7 ;;
esac
echo "=== exit $? ==="
