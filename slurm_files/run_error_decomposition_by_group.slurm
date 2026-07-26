#!/bin/bash
#SBATCH --job-name=err_decomp
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=14:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
# Error decomposition by group: does TARGETED repair win on the DEGRADED
# applications while flat wins the all-180 aggregate via stable-app gains?
# Warm-start canonical fit (reproduces flat FQ ~0.695), K=5 only. CPU only.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_err_decomp_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
echo "host $(hostname) start $(date)"
$PY scripts/analysis/error_decomposition_by_group.py --fit warm --k 5 --weeks 17 52
echo "end $(date)"
