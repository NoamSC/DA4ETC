#!/bin/bash
#SBATCH --job-name=df_smoke
#SBATCH --output=logs/df_smoke_%j.out
#SBATCH --error=logs/df_smoke_%j.err
#SBATCH --time=0:30:00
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

# 1-epoch tiny GPU smoke: real data path (frac<=0.02, 1 epoch), writes a
# best_model.pth we can smoke inference + 2-week maintenance against.
$PY scripts/train/train_df_cesnet.py \
    --week 16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --smoke \
    --batch_size 128 \
    --num_workers 4 \
    --exp_name cesnet_df_smoke \
    --override

echo "=== smoke train done, running smoke inference (2 weeks) ==="
$PY scripts/inference/run_df_inference.py \
    --exp_dir exps/cesnet_df_smoke --train_week week_16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/df_smoke16 \
    --batch_size 256 --num_workers 4 --min_week_index 16 --smoke

echo "df smoke pipeline done"
