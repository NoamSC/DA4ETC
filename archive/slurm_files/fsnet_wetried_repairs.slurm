#!/bin/bash
#SBATCH --job-name=fsnet_wetried
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8

# FS-Net "we tried" repair rows (prototype few-shot NCM + open-set-triggered NCM)
# for tab:maint. CPU-only (cached FS-Net embeddings/softmax).
# Writes results/critics_repro/fsnet_wetried_repairs.json.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUT="logs/${TS}_fsnet_wetried_${SLURM_JOB_ID}.out"
mv logs/slurm-${SLURM_JOB_ID}.out.tmp "$OUT" 2>/dev/null || true
mv logs/slurm-${SLURM_JOB_ID}.err.tmp "logs/${TS}_fsnet_wetried_${SLURM_JOB_ID}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"logs/${TS}_fsnet_wetried_${SLURM_JOB_ID}.err"

echo "fsnet we-tried repairs  node=$(hostname)"
$PYTHON scripts/analysis/fsnet_wetried_repairs.py
echo "done"
