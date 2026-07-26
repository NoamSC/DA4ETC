#!/bin/bash
#SBATCH --job-name=attn_boot
#SBATCH --output=logs/attn_boot_%j.out
#SBATCH --error=logs/attn_boot_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# MEDIC maintenance with BOOTSTRAP tau-null (bug fix). Writes to _bootstrap outputs
# so the old-calibration jobs' outputs are never overwritten. CPU-only -> cpu-killable.
$PY scripts/analysis/attn_backbone_maintenance.py --tau_null bootstrap --out_tag _bootstrap

echo "attn bootstrap maintenance done"
