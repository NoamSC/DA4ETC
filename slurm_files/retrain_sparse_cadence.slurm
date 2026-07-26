#!/bin/bash
#SBATCH --job-name=retrain_sparse
#SBATCH --output=logs/retrain_sparse_%j.out
#SBATCH --error=logs/retrain_sparse_%j.err
#SBATCH --time=6:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=6

# Sparse-cadence budget retrain: train ONE fresh model per budget at the FQ-onset
# week (41), hold it frozen, and infer forward across the FQ weeks. Gives the
# honest "retrain every ~6 months on a testbed budget" number (degradation
# included), on the same testbed-flow axis as MEDIC. GPU per repo policy.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export CLAUDE_JOB_DIR=/home/anatbr/students/noamshakedc/env/claude/config/jobs/8761449d

$PYTHON scripts/critics/retrain_sparse_cadence.py \
    --train_week 41 --eval_weeks 41,44,47,50,52 \
    --budgets 100,250,500,1000,2000 \
    --device cuda:0 --epochs 60 --patience 8 --lr 1e-3 \
    --batch_size 64 --num_workers 6 --seed 42
echo "=== sparse-cadence done ==="
