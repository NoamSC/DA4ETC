#!/bin/bash
#SBATCH --job-name=normfix_smoke
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=01:00:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

# SMOKE: 1 epoch, 2% data, WEEK-2022-01 multimodal with the NEW clip+mask stats.
# Verifies the clipmask stats file + dataloader clip/mask path + training run end
# to end on GPU BEFORE the full 100-epoch train. Writes to a THROWAWAY exp dir.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# Use the clip+mask normfix stats (relative to dataset root). Default path is untouched.
export CESNET_NORM_STATS=normalization_stats_clipmask.npz

EXP_NAME_FULL="cesnet_multimodal_normfix_smoke_v01/week_1"
EXPNAME=$(echo "$EXP_NAME_FULL" | sed 's/\//_/g' | sed 's/[{}]//g')
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_${EXPNAME}_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_${EXPNAME}_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "CESNET_NORM_STATS=$CESNET_NORM_STATS"

$PYTHON scripts/train/train_per_week_cesnet.py \
    --week 1 \
    --val_week 40 \
    --exp_name "$EXP_NAME_FULL" \
    --lambda_rgl 0.0 \
    --lambda_dann 0.0 \
    --train_data_frac 0.02 \
    --train_per_epoch_data_frac 1.0 \
    --num_epochs 1 \
    --override \
    --multimodal \
    --dataset_root '/home/anatbr/dataset/CESNET-TLS-Year22_v2'

echo "Completed normfix SMOKE training for week 1"
