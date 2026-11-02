#!/bin/bash
#SBATCH --job-name=ctrl_hparam
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=10:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-5
# Hyperparameter-sweep proxy: the allocation strategies NOT covered by the
# tau x K grid (SLURM 661110), all at matched ~32.5k budget, all full-year
# (weeks 17-52) real runs through the cell-D bank-refit machinery.
#   task 0 = ADAPTIVE resid   (allocate 900/wk prop. to max(R_corr,0))
#   task 1 = ADAPTIVE region  (allocate 900/wk prop. to predicted-region volume)
#   task 2 = FLAG-EVERYONE    (~5 shots per present class, class-uniform)
#   task 3 = HYBRID flag-K=3  (flags-first, spill flat)
#   task 4 = HYBRID flag-K=5
#   task 5 = HYBRID flag-K=15
# CPU-only (cpu-killable, NO --gres). sel_seed 42 (the canonical convention).
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_ctrlhparam_task${SLURM_ARRAY_TASK_ID}_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

case "$SLURM_ARRAY_TASK_ID" in
  0)
    echo "=== ADAPTIVE resid sel_seed=42 ==="
    $PY scripts/baselines/adaptive_alloc_ctrl.py --weight resid --sel_seed 42
    ;;
  1)
    echo "=== ADAPTIVE region sel_seed=42 ==="
    $PY scripts/baselines/adaptive_alloc_ctrl.py --weight region --sel_seed 42
    ;;
  2)
    echo "=== FLAG-EVERYONE sel_seed=42 ==="
    $PY scripts/baselines/flag_everyone_ctrl.py --sel_seed 42
    ;;
  3)
    echo "=== HYBRID flag-K=3 sel_seed=42 ==="
    $PY scripts/baselines/hybrid_flags_spill_K_ctrl.py --K 3 --sel_seed 42
    ;;
  4)
    echo "=== HYBRID flag-K=5 sel_seed=42 ==="
    $PY scripts/baselines/hybrid_flags_spill_K_ctrl.py --K 5 --sel_seed 42
    ;;
  5)
    echo "=== HYBRID flag-K=15 sel_seed=42 ==="
    $PY scripts/baselines/hybrid_flags_spill_K_ctrl.py --K 15 --sel_seed 42
    ;;
esac
echo "=== exit $? ==="
