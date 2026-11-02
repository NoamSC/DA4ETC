#!/bin/bash
#SBATCH --job-name=attn_smoke
#SBATCH --output=logs/attn_smoke_%j.out
#SBATCH --error=logs/attn_smoke_%j.err
#SBATCH --time=1:00:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

echo "=== 1-epoch tiny GPU train smoke ==="
$PY scripts/train/train_attn_cesnet.py --week 16 --smoke --exp_name cesnet_attn_smoke --override --num_workers 4

echo "=== 2-week frozen inference smoke ==="
$PY scripts/inference/run_attn_inference.py --experiment_dir exps/cesnet_attn_smoke \
    --train_week week_16 --output_dir results/inference/attn_smoke --smoke --num_workers 4

echo "=== smoke done ==="
