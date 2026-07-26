#!/bin/bash
#SBATCH --job-name=e3_macrof1
#SBATCH --output=logs/slurm-%A.out.tmp
#SBATCH --error=logs/slurm-%A.err.tmp
#SBATCH --time=4:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

# E3-lite: per-week macro-F1 for adaptation baselines (vanilla/bnstats/tent/
# cotta/DANN) from cached inference npz. CPU-only.
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
mkdir -p results/critics

$PY scripts/analysis/e3_baseline_macrof1.py
