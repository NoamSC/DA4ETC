#!/bin/bash
#SBATCH --job-name=arcface_maint
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=06:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
# ArcFace maintenance figure: untouched / targeted (MEDIC-style) / flat ArcFace
# curves on the canonical all-180 macro-F1 protocol, overlaid on the CE reference.
# CPU-only (numpy/sklearn head fits, joblib-parallel across the 36 forward weeks).
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_arcface_maint_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

echo "=== ArcFace maintenance (full 36 forward weeks) ==="
$PY scripts/analysis/arcface_maintenance.py --n_jobs 16
echo "=== arcface exit $? ==="

echo "=== CE-cold control (same cold recipe on the CE embedder; isolates the"
echo "    embedder from the warm/cold head-design confound) ==="
REPAIR_INF_DIR=/home/anatbr/students/noamshakedc/da4etc/results/inference_auditfix/week_16_vanilla_bs64 \
  $PY scripts/analysis/arcface_maintenance.py --n_jobs 16 \
  --out_json results/critics/ce_cold_maintenance.json \
  --out_md results/critics/ce_cold_maintenance.md \
  --fig_tag _ce_cold --label CE-cold
echo "=== ce-cold exit $? ==="
