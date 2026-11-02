#!/bin/bash
#SBATCH --job-name=oracle_corr
#SBATCH --output=logs/slurm-%A.out.tmp
#SBATCH --error=logs/slurm-%A.err.tmp
#SBATCH --time=00:30:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#
# Recompute corrected weekly-retrain oracle FQ + gap-closed after 44-52 fix.
# CPU-only (loads npz, computes macro-F1). Depends on the re-inference job.
# Output: results/critics_repro/oracle_corrected_repro.json
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_oracle_corr_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_oracle_corr_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== recompute corrected oracle FQ + gap-closed | node=$(hostname) ==="
$PYTHON scripts/critics/compute_oracle_corrected_repro.py
STATUS=$?
echo "=== oracle-corrected exit ${STATUS} ==="
exit $STATUS
