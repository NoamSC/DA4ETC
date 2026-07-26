#!/bin/bash
#SBATCH --job-name=attn_train_h200_src16
#SBATCH --output=logs/attn_train_h200_%j.out
#SBATCH --error=logs/attn_train_h200_%j.err
#SBATCH --time=8:00:00
#SBATCH --partition=gpu-h200-killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4

# H200 FALLBACK for the Attn_ETC Transformer model-agnosticism backbone.
# Mirrors run_attn_train.slurm + run_attn_inference.slurm end-to-end on the
# gpu-h200-killable partition (--gres=gpu:h200:1; node advertises gpu:h200:8).
# DO NOT submit unless the non-H200 Attn run FAILS backbone_sanity_check.py.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# Attn_ETC Transformer-encoder (ATTENTION backbone family; ARES / mainstream ETC
# Transformer, deng2023ares) source-week train on WEEK-2022-16 (healthy source),
# SEED 42, best-on-val checkpoint, early stop. Metadata-only (size/dir/IAT +
# flowstats); no raw packets/payload.
echo "=== [1/2] FULL TRAIN ==="
$PY scripts/train/train_attn_cesnet.py \
    --week 16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --train_data_frac 0.25 \
    --num_epochs 40 \
    --patience 6 \
    --batch_size 128 \
    --learning_rate 3e-4 \
    --num_workers 4 \
    --exp_name cesnet_attn_src16 \
    --override \
    || { echo "TRAIN FAILED"; exit 1; }
echo "=== train done ==="

echo "=== [2/2] FROZEN FORWARD INFERENCE weeks 16..52 ==="
$PY scripts/inference/run_attn_inference.py \
    --experiment_dir exps/cesnet_attn_src16 --train_week week_16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/attn_source16 \
    --batch_size 128 --num_workers 4 --min_week_index 16 \
    || { echo "INFERENCE FAILED"; exit 1; }

echo "attn train+inference (H200) done"
