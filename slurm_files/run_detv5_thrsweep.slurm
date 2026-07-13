#!/bin/bash
#SBATCH --job-name=detv5_thrsweep
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-3
# Threshold-sensitivity sweep with the PURE detector (residual thr + region
# death + latch, exactly as Sec. III describes), K=10. Tests whether the
# paper can drop the legacy v3/v4 auxiliary flag rules and whether the
# operating point is insensitive to the threshold choice.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TAGS=(005 010 015 022)
TAG=${TAGS[$SLURM_ARRAY_TASK_ID]}
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_discdetv5thr${TAG}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
echo "=== w16 pure-detector repair, flags thr tag $TAG, K=10 ==="
$PY scripts/analysis/joint_repair_discriminative.py --decision multinomial --bank paid --fast --shots current --holdout --K 10 --head_cap 150 \
    --flags results/detection_round2/flags_pure_thr${TAG}_week16.npz \
    --out results/repair/thrsweep_w16/thr${TAG}/metrics.json
echo "=== exit $? ==="
