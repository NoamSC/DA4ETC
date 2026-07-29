#!/bin/bash
#SBATCH --job-name=abl_zerorecall
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16

# Zero-recall direct-flag ablation for tab:ablation (multimodal, tau=0.10).
# Writes results/critics_repro/ablation_zero_recall_flag.json.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUT="logs/${TS}_abl_zerorecall_${SLURM_JOB_ID}.out"
mv logs/slurm-${SLURM_JOB_ID}.out.tmp "$OUT" 2>/dev/null || true
mv logs/slurm-${SLURM_JOB_ID}.err.tmp "logs/${TS}_abl_zerorecall_${SLURM_JOB_ID}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"logs/${TS}_abl_zerorecall_${SLURM_JOB_ID}.err"

echo "zero-recall ablation  node=$(hostname)"
$PYTHON scripts/scratch/tau0p10_ablation_zero_recall_flag.py --n_jobs 16
echo "done"
