#!/bin/bash
#SBATCH --job-name=decouple_arc
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=08:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-2
# Decouple experiment, split by K so the three K values run in PARALLEL and each
# writes its own JSON (a timeout loses at most one K, not all). Task i -> K = KS[i].
# ArcFace energy detector -> targeted repair (CE + ArcFace space) vs FLAT at matched
# total label budget. CPU only (LR head refits) -> cpu-killable, NO --gres.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
KS=(5 10 20)
K=${KS[$SLURM_ARRAY_TASK_ID]}
TS=$(date +%Y%m%d_%H%M%S)
OUT="logs/${TS}_decouple_arc_k${K}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
echo "host $(hostname) start $(date)  K=$K"
$PY scripts/analysis/decouple_arcface_detector.py --ks "$K" \
    --out_json "results/critics/decouple_arcface_detector_k${K}.json" \
    --out_md   "results/critics/decouple_arcface_detector_k${K}.md" \
    --out_fig  "figs/critics/fig_decouple_arcface_vs_flat_k${K}.png"
echo "end $(date)  K=$K"
