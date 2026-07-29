#!/bin/bash
#SBATCH --job-name=stk_bm
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=16
# BUDGET-MATCHED sticky-flag ablation. Sweeps K on the RE-EVALUATED (non-sticky)
# narrow panel using the SAME capped held-shot accounting as the sticky harness,
# to test whether re-evaluation matches/beats sticky FQ (0.7857) at sticky's
# 38,659 labels/yr. CPU-only -> cpu-killable, NO --gres (repo policy).
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs results/critics_repro
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export REPAIR_INF_DIR=results/inference/cesnet_mm_repro_w16_vanilla
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs_repro/isolation_scores_cache.npz"
export MEDIC_EST_CACHE="$PWD/figs_repro/estimator_variants_cache.npz"
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_stk_bm_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

$PY scripts/scratch/sticky_budget_matched_ksweep.py --n_jobs 16 --kmax 25
echo "=== exit $? ==="
