#!/bin/bash
#SBATCH --job-name=re_ftbudget_agg
#SBATCH --output=logs/re_ftbudget_agg_%j.out
#SBATCH --error=logs/re_ftbudget_agg_%j.err
#SBATCH --time=0:20:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#
# Merge the 25 FT-budget cells into results/critics_repro/ft_budget_curve_repro.json
# (schema matches retrain_budget_curve.json). Submit with
#   --dependency=afterok:<array job id>
# so it runs only after all cells land. CPU-only -> cpu-killable, NO --gres.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
echo "=== aggregate FT budget curve ==="
$PYTHON scripts/scratch/aggregate_ft_budget_curve.py
echo "=== done ==="
