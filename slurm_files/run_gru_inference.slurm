#!/bin/bash
#SBATCH --job-name=gru_infer_src16
#SBATCH --output=logs/gru_infer_%j.out
#SBATCH --error=logs/gru_infer_%j.err
#SBATCH --time=4:00:00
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

# Frozen GRU forward inference over weeks 16..52 (protocol frac=0.1, seed=42,
# shared normalization). GPU inference -> killable + gres per repo rule.
$PY scripts/inference/run_gru_inference.py \
    --exp_dir exps/cesnet_gru_src16 --train_week week_16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/gru_source16 \
    --batch_size 256 --num_workers 4 --min_week_index 16

echo "gru inference done"
