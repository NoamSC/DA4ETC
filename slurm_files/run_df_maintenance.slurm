#!/bin/bash
#SBATCH --job-name=df_maint
#SBATCH --output=logs/df_maint_%j.out
#SBATCH --error=logs/df_maint_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# MEDIC maintenance (detect+repair) on the DF backbone inference. CPU-only
# sklearn LR refits -> cpu-killable, NO --gres per repo rule.
$PY scripts/analysis/df_backbone_maintenance.py

echo "df maintenance done"
