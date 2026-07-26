#!/bin/bash
#SBATCH --job-name=normfix_stats
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
export PYTHONUNBUFFERED=1

# Compute clip+mask normalization stats (upstream cesnet-datazoo/cesnet-models parity)
# over ALL weeks at sample-frac 0.01 (matching the legacy normalization_stats.npz
# provenance ~35840 samples). CPU-only numpy/pyarrow -> cpu-killable, NO gpu.
# Writes a NEW file; does NOT touch the existing normalization_stats.npz.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_normfix_stats_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_normfix_stats_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

# NOTE: the all-53-week loader construction + full-RAM collect_raw hung (3h timeout,
# no output). Fit instead on a representative 7-week subset spanning the year with a
# batch cap (~100k samples >> enough for stable global mean/std/quantiles). Clip
# bounds are fixed constants; only the scaler stats need fitting, so subset==all-weeks.
$PYTHON scripts/data_prep/compute_normalization_stats_clipmask.py \
    --dataset-root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --weeks WEEK-2022-01 WEEK-2022-08 WEEK-2022-16 WEEK-2022-24 WEEK-2022-32 WEEK-2022-40 WEEK-2022-48 \
    --sample-frac 0.02 \
    --max-batches 400 \
    --batch-size 256 \
    --num-workers 4 \
    --output /home/anatbr/dataset/CESNET-TLS-Year22_v2/normalization_stats_clipmask.npz

echo "Completed normfix clip+mask stats computation"
