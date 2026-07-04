#!/bin/bash
#SBATCH --job-name=allot_ours_sig
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=14:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-1

# PASS A of the Allot "ours" pipeline: frozen-source forward pass over every
# window -> detector-v5 signals + labeled embedding sample stores.
# task 0 -> early_eq, task 1 -> quarter_eq.
# Skip-existing per window + atomic writes (requeue-safe).

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

PANELS=(early_eq quarter_eq)
PANEL=${PANELS[$SLURM_ARRAY_TASK_ID]}
TS=$(date +%Y%m%d_%H%M%S)
OUT="logs/${TS}_allot_ours_sig_${PANEL}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"
exec 2>>"${OUT%.out}.err"

echo "=== ours pass A (signals): panel=$PANEL ==="
$PY scripts/analysis/allot_ours_signals.py --panel "$PANEL"
STATUS=$?
echo "=== exit $STATUS ==="
exit $STATUS
