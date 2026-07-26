#!/bin/bash
#SBATCH --job-name=flat_src_abl
#SBATCH --partition=cpu-killable
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
cd /home/anatbr/students/noamshakedc/da4etc
$PY scripts/analysis/flat_bbse_repair.py --only flat_src,flat_src_pred --n_jobs 12
echo "EXIT_CODE=$?"
