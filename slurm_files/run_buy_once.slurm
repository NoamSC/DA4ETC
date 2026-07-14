#!/bin/bash
#SBATCH --job-name=buy_once
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=8:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-7
# BUY-ONCE-AT-ONSET repair on REAL full-year CESNET-TLS W16, SAME bank-refit
# machinery (scripts/scratch/buy_once_runner.py; parents unmodified). CPU-only
# -> cpu-killable, NO --gres.
#   task 0 : ARM 1  buy_once_oracle    (oracle onsets, K=10 once, ~1285 labels)
#   task 1 : ARM 2  buy_once_confusers (oracle onsets + top-2 ref confusers, ~1419)
#   task 5 : ARM 5  buy_once_detector  (MEDIC first-flag onsets, ~1648)
#   task 2 : ARM 3  flat @ arm1 budget (1285), sel42
#   task 3 : ARM 3  flat @ arm1 budget (1285), sel7
#   task 4 : ARM 4  flat @ arm2 budget (1419), sel42
#   task 6 : ARM 4  flat @ arm2 budget (1419), sel7
#   task 7 : reserved / detector-budget flat (1648) sel42 -- context anchor
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export REPAIR_INF_DIR=results/inference_auditfix/week_16_vanilla_bs64
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_buyonce_task${SLURM_ARRAY_TASK_ID}_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

PLAN=results/critics/buy_once_plan.npz
R="$PY scripts/scratch/buy_once_runner.py --plan $PLAN"

case "$SLURM_ARRAY_TASK_ID" in
  0) $R --arm buy_once_oracle    --onset_src oracle ;;
  1) $R --arm buy_once_confusers --onset_src oracle ;;
  5) $R --arm buy_once_detector  --onset_src detector ;;
  2) $R --arm flat --flat_total 1285 --sel_seed 42 ;;
  3) $R --arm flat --flat_total 1285 --sel_seed 7 ;;
  4) $R --arm flat --flat_total 1419 --sel_seed 42 ;;
  6) $R --arm flat --flat_total 1419 --sel_seed 7 ;;
  7) $R --arm flat --flat_total 1648 --sel_seed 42 ;;
esac
echo "=== exit $? ==="
