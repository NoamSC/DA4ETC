#!/bin/bash
#SBATCH --job-name=medic_cost
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=08:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=14
#SBATCH --array=0-1
# Depends on run_medic_fullrlls_critics.slurm (needs the two maintenance JSONs).
# Submit with: sbatch --dependency=afterok:<criticsJobID> run_medic_cost_table.slurm
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs results/critics
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_mediccost_${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# One regime per array task (repair_core caches env at import). Merge after both.
case $SLURM_ARRAY_TASK_ID in
  0) $PY scripts/analysis/medic_cost_table.py --tag w16 --n_jobs 14 ;;
  1) $PY scripts/analysis/medic_cost_table.py --tag w1  --n_jobs 14 ;;
esac
RC=$?
echo "=== task exit $RC ==="
# Task 0 also merges once both per-tag JSONs exist (poll briefly for task 1).
if [ "$SLURM_ARRAY_TASK_ID" = "0" ]; then
  for i in $(seq 1 120); do
    [ -f results/critics/medic_cost_table_w1.json ] && [ -f results/critics/medic_cost_table_w16.json ] && break
    sleep 30
  done
  $PY scripts/analysis/medic_cost_table.py --merge
  echo "=== merge exit $? ==="
fi
