#!/bin/bash
#SBATCH --job-name=re_tab2op
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=00:20:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#
# PIPELINE 1: Table II (tab:detection) recall/false-flag operating points on the
# NEW wk16 backbone. Pure numpy over the repro isolation cache; CPU-only.
# Output: results/critics_repro/detection_operating_points_repro.json
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_tab2op_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_tab2op_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"
set -e

echo "=== tab:detection operating points (ref wk16, new backbone) | node=$(hostname) ==="
$PYTHON scripts/scratch/detection_operating_points_repro.py \
    --cache figs_repro/isolation_scores_cache.npz \
    --reference_week 16 \
    --taus 0.05 0.10 0.15 0.22 \
    --out results/critics_repro/detection_operating_points_repro.json
echo "=== done -> results/critics_repro/detection_operating_points_repro.json ==="
