#!/bin/bash
#SBATCH --job-name=repro_wf_retrain
#SBATCH --output=logs/repro_wf_retrain_%A_%a.out
#SBATCH --error=logs/repro_wf_retrain_%A_%a.err
#SBATCH --time=4:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-4

# CLONE OF: slurm_files/wf_retrain_diagonal.slurm
# Per-day retrain oracle -> dumps diagonal npz to results/inference_repro/wf_retrain_diagonal.
# Recipe (train_frac 0.7 / lr / epochs / seq_len) preserved verbatim.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/inference_repro/wf_retrain_diagonal exps/repro/wf_temporal
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
DAYS=(day14 day30 day90 day150 day270)
D=${DAYS[$SLURM_ARRAY_TASK_ID]}

# retrain on 70% of the day's labeled data, eval + dump on the held-out 30%
$PYTHON scripts/train/train_wf_temporal.py \
    --mode plain --source $D --train_frac 0.7 \
    --epochs 40 --lr 2e-3 --batch_size 256 --seq_len 5000 \
    --out exps/repro/wf_temporal/retrain_$D/best_model.pth \
    --dump_val_npz results/inference_repro/wf_retrain_diagonal/$D.npz

echo "Completed WF retrain $D (repro)"
