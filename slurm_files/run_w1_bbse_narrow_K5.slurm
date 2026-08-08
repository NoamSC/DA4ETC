#!/bin/bash
#SBATCH --job-name=w1_k5
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=02:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export REPAIR_INF_DIR=/home/anatbr/students/noamshakedc/da4etc/results/inference_repro/week_1_vanilla
export JR_REF_WEEK=1
export JR_PANEL=/home/anatbr/students/noamshakedc/da4etc/figs_repro/isolation_w1/isolation_scores_cache.npz
export JR_THR=0.25739818846752
export MEDIC_EST_CACHE=/home/anatbr/students/noamshakedc/da4etc/figs_repro/isolation_w1/estimator_variants_cache.npz
export W1_K=5
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_w1_k5_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
echo "=== w1 BBSE narrow K=5 ==="
$PY scripts/scratch/w1_bbse_narrow_K2_repro.py
echo "=== exit $? ==="
