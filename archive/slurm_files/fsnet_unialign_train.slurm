#!/bin/bash
#SBATCH --job-name=fsnet_unialign_train
#SBATCH --output=logs/fsnet_unialign_train_%j.out
#SBATCH --error=logs/fsnet_unialign_train_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=4

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# ── UniAlign (wang2026unialign) train-time robust baseline ON FS-NET ──
# Source week WEEK-2022-16, S=7 day-domains from TIME_FIRST in train.parquet.
# UniAlign alignment (L_mean+L_cov) on FS-Net's 256-d shared embedding, kept
# ALONGSIDE FS-Net's own task loss (label-smoothed CE + reconstruction CE);
# stable-model-ensembling checkpoint selection. NUM_CLASSES=180, seed 42.
# Writes exps/baseline_unialign_fsnet_w16/week_16/{weights/best_model.pth,config.json}.

echo "=== FS-Net UniAlign TRAIN (100 epochs) ==="
$PY scripts/baselines/unialign_fsnet_train.py \
    --week 16 --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --exp_name baseline_unialign_fsnet_w16/week_16 \
    --ref_config exps/cesnet_fsnet_src16/week_16/config.json \
    --num_epochs 100 --num_workers 4 \
    || { echo "TRAIN FAILED"; exit 1; }
echo "=== fsnet unialign train done ==="
