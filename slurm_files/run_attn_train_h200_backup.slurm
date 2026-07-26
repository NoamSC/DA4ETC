#!/bin/bash
#SBATCH --job-name=attn_h200bak_src16
#SBATCH --output=logs/attn_train_h200bak_%j.out
#SBATCH --error=logs/attn_train_h200bak_%j.err
#SBATCH --time=8:00:00
#SBATCH --partition=gpu-h200-killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4

# BACKUP copy of the Attn_ETC Transformer/ARES model-agnosticism backbone, on H200.
# Writes to a SEPARATE _h200 namespace (exp dir + inference dir) so it does NOT
# collide with the running primary (job 665952 -> exps/cesnet_attn_src16,
# results/inference/attn_source16). Identical settings otherwise.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

echo "=== [1/2] FULL TRAIN (H200 backup) ==="
$PY scripts/train/train_attn_cesnet.py \
    --week 16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --train_data_frac 0.25 \
    --num_epochs 40 \
    --patience 6 \
    --batch_size 128 \
    --learning_rate 3e-4 \
    --num_workers 4 \
    --exp_name cesnet_attn_src16_h200 \
    --override \
    || { echo "TRAIN FAILED"; exit 1; }
echo "=== train done ==="

echo "=== [2/2] FROZEN FORWARD INFERENCE weeks 16..52 (H200 backup) ==="
$PY scripts/inference/run_attn_inference.py \
    --experiment_dir exps/cesnet_attn_src16_h200 --train_week week_16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/attn_source16_h200 \
    --batch_size 128 --num_workers 4 --min_week_index 16 \
    || { echo "INFERENCE FAILED"; exit 1; }

echo "attn train+inference (H200 backup) done"
