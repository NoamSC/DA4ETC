#!/bin/bash
#SBATCH --job-name=retrain_shift
#SBATCH --output=logs/retrain_shift_%j.out
#SBATCH --error=logs/retrain_shift_%j.err
#SBATCH --time=6:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#
# Forward inference for retrain-week-shift figure study (model_41 on 42..52,
# model_43 on 44..52). GPU inference -> killable + gres per repo rule.
# Skip-existing + atomic writes: safe to requeue/rerun.

cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

$PYTHON scripts/scratch/run_retrain_shift_infer.py
