#!/bin/bash
#SBATCH --job-name=de_pp
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=36:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_droidevolver_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export DROID_VANILLA_DIR=results/inference/cesnet_mm_repro_w16_vanilla
echo "=== DroidEvolver++ baseline, weeks 17..52, source week 16 (repro backbone) ==="
$PY scripts/baselines/droidevolver_pp.py \
    --output_dir results/inference_repro/baseline_droidevolver_w16
echo "=== exit $? ==="
