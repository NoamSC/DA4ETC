#!/bin/bash
#SBATCH --job-name=repro_tplus
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=01:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

# Eval existing source-week models on T+0..T+8 with MICRO-ACC (paper's metric)
# to compare against hynek2024cesnet's per-week T+1 96.3% -> T+8 90.5%.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_repro_tplus_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_repro_tplus_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

$PYTHON /home/anatbr/students/noamshakedc/env/claude/config/jobs/f5f24991/tmp/repro_tplus_eval.py

echo "Completed repro T+ eval"
