#!/bin/bash
#SBATCH --job-name=decouple_arc
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
# Decouple: ArcFace energy detector -> targeted repair (CE/ArcFace space) vs FLAT
# at matched total label budget, K in {5,10,20}. CPU only (LR head refits).
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_decouple_arc_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
echo "host $(hostname) start $(date)"
$PY scripts/analysis/decouple_arcface_detector.py --ks 5 10 20
echo "end $(date)"
