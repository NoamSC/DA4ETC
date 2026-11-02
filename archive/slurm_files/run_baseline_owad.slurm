#!/bin/bash
#SBATCH --job-name=owad_w16
#SBATCH --partition=cpu-killable
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/owad_w16_%j.out
#SBATCH --error=logs/owad_w16_%j.err

PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
cd /home/anatbr/students/noamshakedc/da4etc

$PY scripts/baselines/owad_port.py --weeks 17 52
