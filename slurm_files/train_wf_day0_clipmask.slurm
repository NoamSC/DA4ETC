#!/bin/bash
#SBATCH --job-name=wf_day0_cm
#SBATCH --output=logs/wf_day0_cm_%j.out
#SBATCH --error=logs/wf_day0_cm_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

# Retrain the WF day-0 source model on the CLIP+MASK cache. IDENTICAL settings to
# train_wf_day0.slurm (40ep, lr 2e-3, batch 256, seq 5000, seed 42); ONLY difference
# is --cache pointing at cache_clipmask. New exp dir; baseline day0_source untouched.
# Baseline (legacy z-score) val macro-F1 = 0.853.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs exps/wf_temporal
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

$PYTHON scripts/train/train_wf_temporal.py \
    --mode plain --source train --val valid \
    --epochs 40 --lr 2e-3 --batch_size 256 --seq_len 5000 \
    --cache /home/anatbr/dataset/wf_temporal/cache_clipmask \
    --out exps/wf_temporal/day0_source_clipmask/best_model.pth

echo "Completed WF day-0 clip+mask source training"
