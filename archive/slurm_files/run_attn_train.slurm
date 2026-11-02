#!/bin/bash
#SBATCH --job-name=attn_train_src16
#SBATCH --output=logs/attn_train_%j.out
#SBATCH --error=logs/attn_train_%j.err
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

# Attn_ETC Transformer-encoder (ATTENTION backbone family; ARES / mainstream ETC
# Transformer, deng2023ares) source-week train on WEEK-2022-16 (healthy source),
# SEED 42, best-on-val checkpoint, early stop. Metadata-only (size/dir/IAT +
# flowstats); no raw packets/payload.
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
    --override

echo "attn train done"
