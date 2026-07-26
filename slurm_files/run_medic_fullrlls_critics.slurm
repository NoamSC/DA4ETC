#!/bin/bash
#SBATCH --job-name=medic_critics
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=10:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=14
#SBATCH --array=0-2
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs results/critics figs/critics
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_mediccritics_${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

case $SLURM_ARRAY_TASK_ID in
  0)
    echo "=== (#4) maintenance W16 ==="
    export REPAIR_INF_DIR="$PWD/results/inference_auditfix/week_16_vanilla_bs64"
    export JR_REF_WEEK=16
    export JR_PANEL="$PWD/figs/isolation_w16/isolation_scores_cache.npz"
    export JR_THR=0.21595234348064105
    export MEDIC_EST_CACHE="$PWD/figs/isolation_w16/estimator_variants_cache.npz"
    $PY scripts/analysis/medic_fullrlls_maintenance.py --tag w16 --n_jobs 14
    echo "=== w16 maintenance exit $? ==="
    # once the W1 panel (task 1) also lands, build the combined two-panel figure.
    for i in $(seq 1 240); do
      [ -f results/critics/medic_fullrlls_maintenance_w1.json ] && \
      [ -f results/critics/medic_fullrlls_maintenance_w16.json ] && break
      sleep 30
    done
    $PY scripts/analysis/medic_fullrlls_maintenance.py --combine
    echo "=== combine-figure exit $? ==="
    ;;
  1)
    echo "=== (#4) maintenance W1 ==="
    export REPAIR_INF_DIR="$PWD/results/inference_auditfix/week_1_vanilla_bs64"
    export JR_REF_WEEK=1
    export JR_PANEL="$PWD/figs/isolation/isolation_scores_cache.npz"
    export JR_THR=0.3536258632788629
    export MEDIC_EST_CACHE="$PWD/figs/isolation/estimator_variants_cache.npz"
    $PY scripts/analysis/medic_fullrlls_maintenance.py --tag w1 --n_jobs 14
    ;;
  2)
    echo "=== (#17) K crossover to 1000 (W16) ==="
    export REPAIR_INF_DIR="$PWD/results/inference_auditfix/week_16_vanilla_bs64"
    export JR_REF_WEEK=16
    export JR_PANEL="$PWD/figs/isolation_w16/isolation_scores_cache.npz"
    export JR_THR=0.21595234348064105
    export MEDIC_EST_CACHE="$PWD/figs/isolation_w16/estimator_variants_cache.npz"
    $PY scripts/analysis/medic_k_crossover.py --n_jobs 14
    ;;
esac
echo "=== exit $? ==="
