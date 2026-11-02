#!/bin/bash
#SBATCH --job-name=e10_wf_agg
#SBATCH --output=logs/e10_wf_agg_%j.out
#SBATCH --error=logs/e10_wf_agg_%j.err
#SBATCH --time=8:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=16

# E10 aggregation: per-seed repair curves (analysis seeds 1..5) for
# ours_bbse / osr_entropy / deployed on the canonical run + 4 seed-retrained
# source models. CPU-only (LR refits on cached embeddings).

cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

$PYTHON scripts/analysis/e10_wf_seeds.py \
    --canonical wf_day0_vanilla --seed_runs 43,44,45,46 \
    --out results/critics/e10_wf_seeds.json

echo "Completed E10 WF seeds aggregation"
