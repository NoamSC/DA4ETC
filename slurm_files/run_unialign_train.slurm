#!/bin/bash
#SBATCH --job-name=unialign_w16
#SBATCH --output=logs/unialign_train_%j.out
#SBATCH --error=logs/unialign_train_%j.err
#SBATCH --open-mode=append
#SBATCH --time=23:59:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=6

# UniAlign (wang2026unialign) train-better-once baseline: retrain the week-16
# source model with domain-alignment fine-tuning (7 day domains) + stable
# model ensembling. Resumes automatically from unialign_state.pth on requeue.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

export CESNET_NORM_STATS=normalization_stats_clipmask.npz

$PYTHON scripts/baselines/unialign_train.py \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --week 16 \
    --exp_name repro/baseline_unialign_w16/week_16 \
    --num_epochs 100

echo "Completed UniAlign week-16 training"
