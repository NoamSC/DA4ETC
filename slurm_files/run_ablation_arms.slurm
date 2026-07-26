#!/bin/bash
#SBATCH --job-name=abl_arms
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=6:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=60G
#SBATCH --cpus-per-task=14
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs results/critics/ablation
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_ablarms_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "=== ablation arms on canonical full-RLLS base (anchor must reproduce 0.7184) ==="
export REPAIR_INF_DIR="$PWD/results/inference_auditfix/week_16_vanilla_bs64"
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs/isolation_w16/isolation_scores_cache.npz"
export JR_THR=0.21595234348064105
export MEDIC_EST_CACHE="$PWD/figs/isolation_w16/estimator_variants_cache.npz"
$PY scripts/analysis/ablation_arms.py --n_jobs 14
echo "=== exit $? ==="
