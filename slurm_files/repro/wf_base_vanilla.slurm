#!/bin/bash
#SBATCH --job-name=repro_wf_day0
#SBATCH --output=logs/repro_wf_day0_%j.out
#SBATCH --error=logs/repro_wf_day0_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

# CLONE OF: slurm_files/train_wf_day0.slurm
# Trains the WF day-0 vanilla source model into the repro namespace.
# NOTE: exps/wf_temporal/day0_source/best_model.pth ALREADY EXISTS on disk.
#       This retrain is only needed for a from-scratch reproduction; otherwise
#       reuse the existing checkpoint and skip straight to wf_infer.slurm.
# Recipe (mode/lr/epochs/seq_len) preserved verbatim from the WF template.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs exps/repro/wf_temporal
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

$PYTHON scripts/train/train_wf_temporal.py \
    --mode plain --source train --val valid \
    --epochs 40 --lr 2e-3 --batch_size 256 --seq_len 5000 \
    --out exps/repro/wf_temporal/day0_source/best_model.pth

echo "Completed WF day-0 source training (repro)"
