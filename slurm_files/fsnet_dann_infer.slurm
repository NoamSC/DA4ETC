#!/bin/bash
#SBATCH --job-name=fsnet_dann_infer
#SBATCH --output=logs/fsnet_dann_infer_%j.out
#SBATCH --error=logs/fsnet_dann_infer_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

# ── FS-Net DANN diagonal frozen inference ──
# For each target week N (17..52), load THAT week's DANN-adapted FS-Net
# (exps/cesnet_fsnet_dann_fwd_w16_v01/week_N) and evaluate it frozen on
# WEEK-2022-N's test split, writing the canonical FS-Net NPZ schema
# (true_labels, pred_labels, softmax, embeddings, embedding_indices) with the
# shared protocol loader (data_sample_frac=0.1, seed=42). Submit as a dependency
# of the training array (afterok) or as a follow-up once training lands.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

$PY scripts/inference/run_fsnet_dann_diagonal.py \
    --experiment_dir exps/cesnet_fsnet_dann_fwd_w16_v01 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/fsnet_dann_fwd_w16_diagonal \
    --batch_size 256 --num_workers 4 --min_week_index 17 \
    || { echo "DANN DIAGONAL INFERENCE FAILED"; exit 1; }
echo "fsnet dann diagonal inference done"
