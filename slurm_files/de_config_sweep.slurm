#!/bin/bash
#SBATCH --job-name=de_sweep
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
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_de_sweep_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export DROID_VANILLA_DIR=results/inference/cesnet_mm_repro_w16_vanilla
BASE=results/inference_repro/de_config_sweep

# Bracket the DE++ threshold family over the full year (weeks 17-52), repro backbone.
# Default (published) already lives in baseline_droidevolver_w16 (0.299/0.157 whole/FQ).
# The no-update pool control (static_pool_*) is logged inside every run's summary.json.

echo "=== cfg=stricter: accept only high-confidence, high-agreement pseudo-labels (conf=0.8, unc=0.05) ==="
$PY scripts/baselines/droidevolver_pp.py --conf_threshold 0.8 --unc_threshold 0.05 \
    --no_resume --output_dir ${BASE}_stricter
echo "=== exit $? ==="

echo "=== cfg=nearfrozen: accept almost nothing (conf=0.95, unc=0.02) -> should approach no-update pool ==="
$PY scripts/baselines/droidevolver_pp.py --conf_threshold 0.95 --unc_threshold 0.02 \
    --no_resume --output_dir ${BASE}_nearfrozen
echo "=== exit $? ==="

echo "=== cfg=moreaging: lower aging bar so more models update (ji_lower=0.5) ==="
$PY scripts/baselines/droidevolver_pp.py --ji_lower 0.5 \
    --no_resume --output_dir ${BASE}_moreaging
echo "=== exit $? ==="

echo "=== ALL DONE ==="
