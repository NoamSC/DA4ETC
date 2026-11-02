#!/bin/bash
#SBATCH --job-name=soft_budget
#SBATCH --output=logs/soft_budget_%j.out
#SBATCH --error=logs/soft_budget_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=16

# Soft-budgeting experiment: severity-weighted (SMOOTH) label allocation vs
# HARD (equal-split over flagged) vs UNIFORM (volume) at matched budget.
# CPU-only (final-layer LR refits on cached embeddings). SMOOTH NaN-residual
# bug fixed 2026-07-23; the previous saved json had labels_smooth=0 (arm never
# fired). Denser budget grid to locate any crossover.

cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

$PYTHON scripts/analysis/detector_allocation_value.py \
    --B 50,80,150,300,500,700,900 --n_jobs 14

echo "Completed soft-budget allocation experiment"
