#!/bin/bash
#SBATCH --job-name=fig_dart
#SBATCH --output=logs/fig_medic_legend_%j.out
#SBATCH --error=logs/fig_medic_legend_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
$PY scripts/scratch/fig_single_medic_legend.py
