#!/bin/bash
#SBATCH --job-name=wf_ft
#SBATCH --output=logs/wf_ft_%j.out
#SBATCH --error=logs/wf_ft_%j.err
#SBATCH --time=3:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
echo "[slurm] wf_ft day=$DAY budget=$BUDGET"
$PY scripts/critics/wf_budget_finetune.py --day "$DAY" --budget "$BUDGET" --device cuda:0
