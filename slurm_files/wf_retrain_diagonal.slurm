#!/bin/bash
#SBATCH --job-name=wf_retrain
#SBATCH --output=logs/wf_retrain_%A_%a.out
#SBATCH --error=logs/wf_retrain_%A_%a.err
#SBATCH --time=4:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-4

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
DAYS=(day14 day30 day90 day150 day270)
D=${DAYS[$SLURM_ARRAY_TASK_ID]}

# retrain on 70% of the day's labeled data, eval + dump on the held-out 30%
$PYTHON scripts/train/train_wf_temporal.py \
    --mode plain --source $D --train_frac 0.7 \
    --epochs 40 --lr 2e-3 --batch_size 256 --seq_len 5000 \
    --out exps/wf_temporal/retrain_$D/best_model.pth \
    --dump_val_npz results/inference/wf_retrain_diagonal/$D.npz

echo "Completed WF retrain $D"
