#!/bin/bash
#SBATCH --job-name=regen_medic_k5
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_regen_medic_k5_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export REPAIR_INF_DIR=$PWD/results/inference/cesnet_mm_repro_w16_vanilla
export JR_REF_WEEK=16
export JR_PANEL=$PWD/figs_repro/isolation_scores_cache.npz
export MEDIC_EST_CACHE=$PWD/figs_repro/estimator_variants_cache.npz
export RETRAIN_DIR=results/inference_repro/weekly_retrain_diagonal
echo "=== regen medic softmax K5-degraded + wide ==="
$PY scripts/scratch/flip_controller/regen_medic_softmax_K5_repro.py
echo "=== exit $? ==="
