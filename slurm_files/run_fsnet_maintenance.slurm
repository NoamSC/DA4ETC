#!/bin/bash
#SBATCH --job-name=fsnet_maint
#SBATCH --output=logs/fsnet_maint_%j.out
#SBATCH --error=logs/fsnet_maint_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# MEDIC detect+repair maintenance on the FS-Net backbone inference. CPU-only
# sklearn LR refits + numpy -> cpu-killable, NO --gres per repo rule.
$PY scripts/analysis/fsnet_medic_maintenance.py --weeks 17-52 --tau_z 2.0 \
    || { echo "MAINTENANCE FAILED"; exit 1; }

$PY scripts/viz/fsnet_maintenance_report.py \
    || { echo "REPORT FAILED"; exit 1; }

echo "fsnet maintenance done"
