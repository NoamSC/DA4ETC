#!/bin/bash
#SBATCH --job-name=fsnet_6mo
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=02:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8

# FS-Net "Retrain every 6 months" tab:maint row + weekly-recipe reproduction check.
# CPU-only (sklearn LR heads); writes results/critics/fsnet_sixmonth_row.json and
# appends a section to results/critics/multimodal_empty_cells.md.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_fsnet_6mo_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_fsnet_6mo_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

$PYTHON scripts/analysis/fsnet_sixmonth_compute.py
echo "Completed fsnet sixmonth compute"
