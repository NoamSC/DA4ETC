#!/bin/bash
#SBATCH --job-name=df_train_h200_src16
#SBATCH --output=logs/df_train_h200_%j.out
#SBATCH --error=logs/df_train_h200_%j.err
#SBATCH --time=8:00:00
#SBATCH --partition=gpu-h200-killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4

# H200 FALLBACK for the Deep Fingerprinting (DF) model-agnosticism backbone.
# Mirrors run_df_train.slurm + run_df_inference.slurm end-to-end on the
# gpu-h200-killable partition (--gres=gpu:h200:1; node advertises gpu:h200:8).
# DO NOT submit unless the non-H200 DF run FAILS backbone_sanity_check.py.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# Deep Fingerprinting (DF, Sirinam et al. CCS 2018) deep 1D-CNN source-week train
# on WEEK-2022-16 (healthy source), SEED 42, best-on-val checkpoint. Direction-only
# (canonical DF input); no raw packets/payload.
echo "=== [1/2] FULL TRAIN ==="
$PY scripts/train/train_df_cesnet.py \
    --week 16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --train_data_frac 0.25 \
    --num_epochs 30 \
    --batch_size 128 \
    --learning_rate 1e-3 \
    --num_workers 4 \
    --exp_name cesnet_df_src16 \
    --override \
    || { echo "TRAIN FAILED"; exit 1; }
echo "=== train done ==="

echo "=== [2/2] FROZEN FORWARD INFERENCE weeks 16..52 ==="
$PY scripts/inference/run_df_inference.py \
    --exp_dir exps/cesnet_df_src16 --train_week week_16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/df_source16 \
    --batch_size 256 --num_workers 4 --min_week_index 16 \
    || { echo "INFERENCE FAILED"; exit 1; }

echo "df train+inference (H200) done"
