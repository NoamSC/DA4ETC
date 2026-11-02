#!/bin/bash
#SBATCH --job-name=det_alloc
#SBATCH --output=logs/det_alloc_%j.out
#SBATCH --error=logs/det_alloc_%j.err
#SBATCH --time=2:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16

# Detector-allocation-value experiment: at matched per-week label budget, compare
# UNIFORM (no detector) vs HARD (all budget on flagged apps) vs SMOOTH (budget
# proportional to severity R_corr). Same cold LR head, no prior correction, so
# only the allocation differs -- isolates what the detector buys. CPU-only.

cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

$PYTHON scripts/analysis/detector_allocation_value.py \
    --B 80,200,500,900 --n_jobs 16 --head_max_iter 200

echo "Completed detector_allocation_value"
