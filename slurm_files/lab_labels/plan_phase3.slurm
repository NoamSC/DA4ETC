#!/bin/bash
#SBATCH --job-name=ll_planP3
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=08:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=1
# Lab-labels Phase 2: Phase 3 plan: bank sizes per config (K up to max, S 1 and 4), dense pool (cost model = GPU fit time) -> CPU-hour estimate + task plan (CPU only).
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TS}_ll_planP3_${SLURM_JOB_ID}.out"; ERRFILE="logs/${TS}_ll_planP3_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"
$PYTHON scripts/analysis/lab_labels_grid.py --plan --cost_a 10 --cost_b 12e-6 --subset phase3 --pool dense --ntasks 2 --plan_file results/critics_repro/lab_labels/plan_phase3.json
