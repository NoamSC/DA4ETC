#!/bin/bash
#SBATCH --job-name=gru_train_src16
#SBATCH --output=logs/gru_train_%j.out
#SBATCH --error=logs/gru_train_%j.err
#SBATCH --time=8:00:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# GRU BiGRU (FS-Net-inspired) source-week train on WEEK-2022-16 (healthy source),
# SEED 42, best-on-val checkpoint. PPI-only by default.
$PY scripts/train/train_gru_cesnet.py \
    --week 16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --train_data_frac 0.25 \
    --num_epochs 25 \
    --batch_size 128 \
    --learning_rate 1e-3 \
    --num_workers 4 \
    --exp_name cesnet_gru_src16 \
    --override

echo "gru train done"
