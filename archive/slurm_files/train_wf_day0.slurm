#!/bin/bash
#SBATCH --job-name=wf_day0
#SBATCH --output=logs/wf_day0_%j.out
#SBATCH --error=logs/wf_day0_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs exps/wf_temporal
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

$PYTHON scripts/train/train_wf_temporal.py \
    --mode plain --source train --val valid \
    --epochs 40 --lr 2e-3 --batch_size 256 --seq_len 5000 \
    --out exps/wf_temporal/day0_source/best_model.pth

echo "Completed WF day-0 source training"
