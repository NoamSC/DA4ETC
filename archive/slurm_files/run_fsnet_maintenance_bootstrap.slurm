#!/bin/bash
#SBATCH --job-name=fsnet_boot
#SBATCH --output=logs/fsnet_boot_%j.out
#SBATCH --error=logs/fsnet_boot_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# MEDIC maintenance with BOOTSTRAP tau-null (bug fix). Writes to a _bootstrap json
# so the old-calibration job (666320) output is never overwritten. CPU-only.
$PY scripts/analysis/fsnet_medic_maintenance.py --tau_null bootstrap \
    --out results/critics/backbone_fsnet_maintenance_bootstrap.json

echo "fsnet bootstrap maintenance done"
