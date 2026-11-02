#!/bin/bash
#SBATCH --job-name=infer_w01_wk47
#SBATCH --output=logs/infer_w01_wk47_%j.out
#SBATCH --error=logs/infer_w01_wk47_%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4

# Backfill the single missing week (47) of the wk1 vanilla repro inference.
# Same model/args as array job 689493 (shard 47 of 53).
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
echo "wk1 vanilla inference backfill week 47  stats=$CESNET_NORM_STATS  node=$(hostname)"

$PYTHON scripts/inference/run_inference.py \
    --method vanilla \
    --experiment_dir exps/cesnet_mm_abl_cmsched \
    --train_week WEEK-2022-01 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference_repro/week_1_vanilla \
    --data_sample_frac 0.1 \
    --seed 42 \
    --batch_size 64 \
    --num_workers 2 \
    --num_jobs 53 \
    --job_id 47

echo "Completed wk1 vanilla week 47 backfill"
