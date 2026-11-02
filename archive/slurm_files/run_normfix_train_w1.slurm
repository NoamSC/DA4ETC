#!/bin/bash
#SBATCH --job-name=normfix_w1
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=16:30:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

# FULL normfix source model: WEEK-2022-01 multimodal, clip+mask normalization.
# IDENTICAL settings to the 600-d baseline (run_cesnet_multimodal_array.slurm week 1):
#   --lambda_rgl 0 --lambda_dann 0 --train_data_frac 1.0 --train_per_epoch_data_frac 0.1
#   --num_epochs 100 --multimodal, seed 42, batch 64, lr 3e-3, val_week 40.
# ONLY difference: CESNET_NORM_STATS points at the clip+mask stats. NEW exp dir; the
# default normalization_stats.npz and the baseline model are left untouched.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export SKIP_TSNE=1   # skip per-epoch t-SNE dumps (pure overhead; ~3x faster)

EXP_NAME_FULL="cesnet_multimodal_normfix_v01/week_1"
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
    --train_data_frac 1.0 \
    --train_per_epoch_data_frac 0.1 \
    --num_epochs 100 \
    --multimodal \
    --dataset_root '/home/anatbr/dataset/CESNET-TLS-Year22_v2'

echo "Completed normfix FULL training for week 1"
