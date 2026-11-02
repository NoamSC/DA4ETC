#!/bin/bash
#SBATCH --job-name=re_dethelp_agg
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=00:30:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1

# Aggregate the 24 (tau x K) detector-help cells into the full-grid JSON + figure.
# Submitted with --dependency=afterok:<arrayjobid> so it runs only after all cells
# succeed. CPU-only, 1 CPU. Writes ONLY results/critics_repro/ + figs_repro/.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro figs_repro
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_dethelp_agg_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_dethelp_agg_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"
set -e

echo "=== aggregate detector-help sweep (tau x K) | node=$(hostname) ==="
$PYTHON scripts/scratch/detector_help_sweep_aggregate_repro.py
echo "=== done: results/critics_repro/detector_help_sweep_repro.json + figs_repro/fig_detector_help_sweep.png ==="
