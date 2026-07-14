#!/bin/bash
#SBATCH --job-name=sparse_repair
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=8:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-17
# Sparse-drift crossover: TARGETED vs FLAT vs UNTOUCHED through the SAME bank-refit
# machinery (scripts/scratch/sparse_repair_runner.py; parents unmodified), on the
# synthetic sparse-drift streams (scripts/scratch/build_synth_sparse.py).
# CPU-only analysis -> cpu-killable, NO --gres.
#   tasks 0-3   : k=5   {untouched, targeted, flat sel42, flat sel7}
#   tasks 4-7   : k=15  {  "  }
#   tasks 8-11  : k=30  {  "  }
#   tasks 12-15 : k=60  {  "  }
#   task 16     : k=full untouched (sanity: reproduces real degradation ~0.573)
#   task 17     : k=0    untouched (sanity: flat-high, no drift)
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_sparse_task${SLURM_ARRAY_TASK_ID}_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

run() {  # $1=k  $2=arm  [$3=sel_seed]
  local k="$1" arm="$2" sel="${3:-42}"
  export REPAIR_INF_DIR="results/inference/synth_sparse_k${k}"
  echo "=== k=$k arm=$arm sel=$sel  (REPAIR_INF_DIR=$REPAIR_INF_DIR) ==="
  $PY scripts/scratch/sparse_repair_runner.py --k "$k" --arm "$arm" --sel_seed "$sel"
}

case "$SLURM_ARRAY_TASK_ID" in
  0)  run 5   untouched ;;
  1)  run 5   targeted ;;
  2)  run 5   flat 42 ;;
  3)  run 5   flat 7 ;;
  4)  run 15  untouched ;;
  5)  run 15  targeted ;;
  6)  run 15  flat 42 ;;
  7)  run 15  flat 7 ;;
  8)  run 30  untouched ;;
  9)  run 30  targeted ;;
  10) run 30  flat 42 ;;
  11) run 30  flat 7 ;;
  12) run 60  untouched ;;
  13) run 60  targeted ;;
  14) run 60  flat 42 ;;
  15) run 60  flat 7 ;;
  16) run full untouched ;;
  17) run 0    untouched ;;
esac
echo "=== exit $? ==="
