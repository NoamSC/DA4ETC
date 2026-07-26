#!/bin/bash
#SBATCH --job-name=retrain_budget
#SBATCH --output=logs/retrain_budget_%A_%a.out
#SBATCH --error=logs/retrain_budget_%A_%a.err
#SBATCH --time=8:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=6
#SBATCH --array=0-4

# Retrain-vs-label-budget scaling curve: for each FQ week (array index -> week),
# train a fresh (from-scratch) Multimodal_CESNET on N flows/app (N sweep) from that
# week's train.parquet and frozen-infer on the same week's benchmark subsample
# (diagonal), so we can read off how many TESTBED flows a retrain needs to match
# MEDIC on the ECH-honest common cost axis. GPU (killable + gres) per repo policy.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export CLAUDE_JOB_DIR=/home/anatbr/students/noamshakedc/env/claude/config/jobs/8761449d

WEEKS=(41 44 47 50 52)
W=${WEEKS[$SLURM_ARRAY_TASK_ID]}

echo "=== retrain-budget-curve: week $W (task $SLURM_ARRAY_TASK_ID) ==="
$PYTHON scripts/critics/retrain_budget_curve.py \
    --week $W \
    --budgets 100,250,500,1000,2000 \
    --device cuda:0 --epochs 60 --patience 8 --lr 1e-3 \
    --batch_size 64 --num_workers 6 --seed 42
echo "=== done week $W ==="
