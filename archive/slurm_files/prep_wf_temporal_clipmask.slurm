#!/bin/bash
#SBATCH --job-name=prep_wfcm
#SBATCH --partition=cpu-killable
#SBATCH --time=3:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/prep_wfcm_%j.out
#SBATCH --error=logs/prep_wfcm_%j.err

# Build the CLIP+MASK (normfix-parity) WF TemporalDrift cache: clip the heavy-tailed
# IAT channel + flowstats to the train 0.99 quantile before fitting stats, RobustScaler
# (median/IQR) for flowstats. Writes to a SEPARATE cache dir; legacy cache untouched.
set -e
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python \
    scripts/data_prep/prepare_wf_temporal.py --split all --seq_len 5000 \
    --clipmask --out_cache /home/anatbr/dataset/wf_temporal/cache_clipmask
echo "Completed WF clip+mask cache build"
