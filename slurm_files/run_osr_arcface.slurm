#!/bin/bash
#SBATCH --job-name=osr_arcface
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_osr_arcface_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8

echo "=== ArcFace OSR sweep (Part A detectors + Part B repair heads) ==="
$PY scripts/analysis/osr_methods.py \
  --arcface \
  --inference_dir results/inference_auditfix/week_16_arcface_bs64 \
  --checkpoint exps/cesnet_multimodal_arcface_w16_v01/week_16/weights/best_model.pth \
  --reference_week 16 \
  --suffix _w16arc \
  --part both \
  --recompute
echo "=== exit $? ==="
