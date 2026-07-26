#!/bin/bash
#SBATCH --job-name=bmretrain
#SBATCH --output=logs/bmretrain_%j.out
#SBATCH --error=logs/bmretrain_%j.err
#SBATCH --time=8:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
echo "[slurm] bmretrain week=$WEEK"
$PY scripts/critics/budget_matched_retrain_scratch.py --weeks "$WEEK" \
    --buy_mode budget --device cuda:0 --epochs 60 --patience 8 --lr 1e-3
