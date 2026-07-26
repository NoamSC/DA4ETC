#!/bin/bash
#SBATCH --job-name=cesnet_mm_rpl_w16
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

# Train the week-16 multimodal source model with a Reciprocal Point Learning
# (RPL/ARPL) open-space-reserving loss instead of softmax cross-entropy. Recipe is
# IDENTICAL to the canonical per-week run (and to the ArcFace run) except for the
# loss/head: --rpl replaces the linear head with a reciprocal-point head and the
# RPL open-space margin term, so it is a controlled swap of the loss only. Unlike
# ArcFace (a metric loss that only incidentally leaves margin), RPL EXPLICITLY
# reserves an open region beyond the learnable radius R for what a class is NOT, so
# drifted flows may fall into that reserved region and become detectable.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

EXP_NAME_FULL="cesnet_multimodal_rpl_w16_v01/week_16"
EXPNAME=$(echo "$EXP_NAME_FULL" | sed 's/\//_/g' | sed 's/[{}]//g')

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_${EXPNAME}_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_${EXPNAME}_${SLURM_JOB_ID}.err"

mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true

exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

$PYTHON scripts/train/train_per_week_cesnet.py \
    --week 16 \
    --val_week 40 \
    --exp_name "$EXP_NAME_FULL" \
    --lambda_rgl 0.0 \
    --lambda_dann 0.0 \
    --train_data_frac 1.0 \
    --train_per_epoch_data_frac 0.1 \
    --num_epochs 60 \
    --batch_size 64 \
    --multimodal \
    --rpl \
    --rpl_lambda 0.1 \
    --rpl_gamma 1.0 \
    --rpl_adversarial \
    --dataset_root '/home/anatbr/dataset/CESNET-TLS-Year22_v2'

echo "Completed RPL/ARPL multimodal training for week 16"
