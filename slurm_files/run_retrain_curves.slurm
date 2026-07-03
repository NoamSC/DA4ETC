#!/bin/bash
#SBATCH --job-name=retrain_curves
#SBATCH --output=logs/retrain_curves_%A_%a.out
#SBATCH --error=logs/retrain_curves_%A_%a.err
#SBATCH --time=6:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-3
#
# Real retrain curves (weekly diagonal + 6-month forwards) for the
# maintenance-strategies figure. GPU inference -> killable + gres per repo rule.
# Skip-existing + atomic writes: safe to requeue/rerun.

cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

$PYTHON scripts/inference/run_retrain_curves.py \
    --num-shards 4 --shard-id "$SLURM_ARRAY_TASK_ID"
