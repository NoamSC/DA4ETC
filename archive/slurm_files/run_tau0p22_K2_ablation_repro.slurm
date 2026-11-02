#!/bin/bash
#SBATCH --job-name=tau22_K2_abl
#SBATCH --output=logs/tau22_K2_abl_%j.out
#SBATCH --error=logs/tau22_K2_abl_%j.err
#SBATCH --time=6:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
# Table IV narrow-block ablation + detector-value decomposition at the NEW
# operating point (tau=0.22, K=2 scarce regime): the no-detector row now shows
# the detector HELPING (+~0.027).
$PY scripts/scratch/tau0p22_K2_ablation_repro.py --n_jobs 16
echo "tau0p22 K2 ablation done"
