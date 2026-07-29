#!/bin/bash
#SBATCH --job-name=fsnet_mfwdd
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=01:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUT="logs/${TS}_fsnet_mfwdd_${SLURM_JOB_ID}.out"
mv logs/slurm-${SLURM_JOB_ID}.out.tmp "$OUT" 2>/dev/null || true
mv logs/slurm-${SLURM_JOB_ID}.err.tmp "logs/${TS}_fsnet_mfwdd_${SLURM_JOB_ID}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"logs/${TS}_fsnet_mfwdd_${SLURM_JOB_ID}.err"
echo "fsnet mfwdd row  node=$(hostname)"
$PYTHON scripts/analysis/fsnet_mfwdd_row.py
echo "done"
