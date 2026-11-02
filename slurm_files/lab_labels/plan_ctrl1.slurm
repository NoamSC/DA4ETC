#!/bin/bash
#SBATCH --job-name=ll_planC
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=1
# Lab-labels Phase 2: E1 confound-control subset plan -> CPU-hour estimate + task plan (CPU only).
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TS}_ll_planC_${SLURM_JOB_ID}.out"; ERRFILE="logs/${TS}_ll_planC_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"
$PYTHON scripts/analysis/lab_labels_grid.py --plan --cost_from_quick --subset ctrl1 --ntasks 8 --plan_file results/critics_repro/lab_labels/plan_ctrl1.json
