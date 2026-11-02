#!/bin/bash
#SBATCH --job-name=attn_maint
#SBATCH --output=logs/attn_maint_%j.out
#SBATCH --error=logs/attn_maint_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# MEDIC maintenance (detect+repair) on the Attn_ETC Transformer backbone inference.
# CPU-only sklearn LR refits -> cpu-killable, NO --gres per repo rule.
$PY scripts/analysis/attn_backbone_maintenance.py

echo "attn maintenance done"
