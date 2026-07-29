#!/bin/bash
#SBATCH --job-name=tau22_decomp
#SBATCH --output=logs/tau22_decomp_%j.out
#SBATCH --error=logs/tau22_decomp_%j.err
#SBATCH --time=6:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
# tau=0.22 component-ablation + detector-value decomposition (temporal vs within-week)
# so the SecVI decomposition + Table IV numbers have a matched-tau source.
$PY scripts/scratch/tau0p22_ablation_detector_repro.py --n_jobs 16
echo "tau0p22 decomp done"
