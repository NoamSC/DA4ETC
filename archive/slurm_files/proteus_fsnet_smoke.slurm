#!/bin/bash
#SBATCH --job-name=proteus_fsnet_smoke
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err
#SBATCH --time=0:40:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
echo "smoke node=$(hostname)"
$PYTHON scripts/baselines/proteus_fsnet_maintenance.py \
    --exp_dir exps/cesnet_fsnet_src16 \
    --train_week week_16 \
    --source_week_dir WEEK-2022-16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/_smoke_proteus_fsnet \
    --data_sample_frac 0.1 --seed 42 --embed_seed 0 \
    --batch_size 256 --num_workers 4 --epochs 6 \
    --gmm_threshold 0.6 --smoke --device cuda:0
echo "smoke done"
